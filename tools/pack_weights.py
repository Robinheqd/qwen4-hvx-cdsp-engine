#!/usr/bin/env python3
"""
tools/pack_weights.py - Offline Qwen4-35B-A3B safetensors -> 128B-aligned .q4bin packer.

Supports:
  1. --synthetic   : Generates a complete 4-layer hybrid (3 DeltaNet + 1 GQA + MoE + L2 Engram)
                     test .q4bin exercising FP16, Q6_K, Q4_0, Q2_MIX across PINNED_RPCMEM,
                     UFS_MMAP_COLD_EXPERT, and UFS_MMAP_ENGRAM tiers.
  2. --input <dir> : Streams Hugging Face safetensors shards + config.json into .q4bin with
                     mixed-precision routing and optional --imatrix importance calibration.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import shutil
import struct
import sys
import tempfile
import time
import zlib
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

# -----------------------------------------------------------------------------
# Binary Format Constants (must match host/model_loader.h byte-for-byte)
# -----------------------------------------------------------------------------
Q4BIN_MAGIC = b"Q4NPU01\x00"
Q4BIN_VERSION = 1
Q4BIN_HEADER_SIZE = 256
Q4BIN_ENTRY_SIZE = 128
Q4BIN_HVX_ALIGN = 128
Q4BIN_PAGE_ALIGN = 16384
Q4BIN_GLOBAL_ID = 0xFFFFFFFF

Q4BIN_FLAG_SYNTHETIC = 1 << 0
Q4BIN_FLAG_HAS_ENGRAM = 1 << 1
Q4BIN_FLAG_IMATRIX = 1 << 2

DTYPE_FP16 = 0
DTYPE_FP32 = 1
DTYPE_Q6_K = 2
DTYPE_Q4_0 = 3
DTYPE_Q2_MIX = 4
DTYPE_INT8 = 5

DTYPE_NAMES = {
    DTYPE_FP16: "FP16",
    DTYPE_FP32: "FP32",
    DTYPE_Q6_K: "Q6_K",
    DTYPE_Q4_0: "Q4_0",
    DTYPE_Q2_MIX: "Q2_MIX",
    DTYPE_INT8: "INT8",
}

TIER_PINNED_RPCMEM = 0
TIER_UFS_MMAP_COLD_EXPERT = 1
TIER_UFS_MMAP_ENGRAM = 2

TIER_NAMES = {
    TIER_PINNED_RPCMEM: "PINNED_RPCMEM",
    TIER_UFS_MMAP_COLD_EXPERT: "UFS_MMAP_COLD",
    TIER_UFS_MMAP_ENGRAM: "UFS_MMAP_ENGRAM",
}

HEADER_FMT = "<8s20IQ2I6Q7IfI68s"
ENTRY_FMT = "<64s4I2H5I3Q"
assert struct.calcsize(HEADER_FMT) == Q4BIN_HEADER_SIZE
assert struct.calcsize(ENTRY_FMT) == Q4BIN_ENTRY_SIZE


def align_up(n: int, align: int) -> int:
    return (n + align - 1) & ~(align - 1)


def pad_bytes(data: bytes, align: int = Q4BIN_HVX_ALIGN) -> bytes:
    rem = len(data) % align
    return data if rem == 0 else data + (b"\x00" * (align - rem))


def crc32_u32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def compute_snr_db(orig: np.ndarray, recon: np.ndarray) -> float:
    o = orig.reshape(-1)
    r = recon.reshape(-1)
    n = o.size
    if n == 0:
        return 99.9
    step = 4 * 1024 * 1024  # 4M elements (~32 MB float64 chunk)
    sig_sum = 0.0
    err_sum = 0.0
    for i in range(0, n, step):
        oc = o[i : i + step].astype(np.float64)
        rc = r[i : i + step].astype(np.float64)
        sig_sum += float(np.dot(oc, oc))
        diff = oc - rc
        err_sum += float(np.dot(diff, diff))
    if not np.isfinite(err_sum) or not np.isfinite(sig_sum):
        return 0.0
    if err_sum <= 1e-18:
        return 99.9
    if sig_sum <= 1e-18:
        return 0.0
    return 10.0 * float(np.log10(sig_sum / err_sum))


# -----------------------------------------------------------------------------
# HVX-Native 128B-Aligned Split-Plane Quantizers
# -----------------------------------------------------------------------------
def _reshape_2d_padded(w: np.ndarray, k_mult: int) -> Tuple[np.ndarray, int, int]:
    w_f32 = np.asarray(w, dtype=np.float32)
    if w_f32.ndim == 1:
        w_f32 = w_f32[None, :]
    elif w_f32.ndim > 2:
        w_f32 = w_f32.reshape(-1, w_f32.shape[-1])
    rows, cols = w_f32.shape
    cols_pad = align_up(cols, k_mult)
    if cols_pad != cols:
        w_f32 = np.pad(w_f32, ((0, 0), (0, cols_pad - cols)), mode="constant")
    return w_f32, rows, cols_pad


def quantize_fp16(w: np.ndarray) -> Tuple[bytes, float]:
    w_f32 = np.asarray(w, dtype=np.float32)
    w_f16 = np.clip(w_f32, -65504.0, 65504.0).astype(np.float16)
    raw = pad_bytes(w_f16.tobytes(), Q4BIN_HVX_ALIGN)
    snr = compute_snr_db(w_f32, w_f16.astype(np.float32))
    return raw, snr


def quantize_q4_0(w: np.ndarray, block_size: int = 32) -> Tuple[bytes, float]:
    """
    HVX-aligned Q4_0 split-plane layout:
      Plane 0 (qdata) : [R, K_pad/2] uint8 (low nibble=even, high nibble=odd, unsigned q+8)
      Plane 1 (scales): [R, K_pad/32] float16 (padded to 128B boundary between planes)
    """
    assert block_size == 32
    w2d, rows, k_pad = _reshape_2d_padded(w, 256)
    n_groups = k_pad // 32
    packed = np.empty((rows, k_pad // 2), dtype=np.uint8)
    scales_f16 = np.empty((rows, n_groups), dtype=np.float16)
    sig_sum = 0.0
    err_sum = 0.0
    chunk = 4096
    for r0 in range(0, rows, chunk):
        r1 = min(rows, r0 + chunk)
        wc = w2d[r0:r1]
        wg = wc.reshape(r1 - r0, n_groups, 32)
        amax = np.max(np.abs(wg), axis=-1)
        sf16 = np.where(amax > 0.0, amax / 7.0, 0.0).astype(np.float16)
        sf32 = sf16.astype(np.float32)
        inv_s = np.where(sf32 > 0.0, 1.0 / sf32, 0.0)[..., None]
        q_signed = np.clip(np.rint(wg * inv_s), -8, 7).astype(np.int8)
        q_u8 = (q_signed + 8).astype(np.uint8).reshape(r1 - r0, k_pad)
        packed[r0:r1] = (q_u8[:, 0::2] & 0x0F) | ((q_u8[:, 1::2] & 0x0F) << 4)
        scales_f16[r0:r1] = sf16
        recon = (q_signed.astype(np.float32) * sf32[..., None]).reshape(r1 - r0, k_pad)
        oc = wc.reshape(-1).astype(np.float64)
        diff = oc - recon.reshape(-1).astype(np.float64)
        sig_sum += float(np.dot(oc, oc))
        err_sum += float(np.dot(diff, diff))

    plane_q = pad_bytes(packed.tobytes(), Q4BIN_HVX_ALIGN)
    plane_s = pad_bytes(scales_f16.tobytes(), Q4BIN_HVX_ALIGN)
    snr = 99.9 if err_sum <= 1e-18 else (0.0 if sig_sum <= 1e-18 else 10.0 * float(np.log10(sig_sum / err_sum)))
    return plane_q + plane_s, snr


def quantize_q2_mix(
    w: np.ndarray,
    block_size: int = 32,
    imatrix: Optional[np.ndarray] = None,
) -> Tuple[bytes, float]:
    """
    HVX-aligned Q2_MIX asymmetric 2-bit split-plane layout:
      Plane 0 (qdata)       : [R, K_pad/4] uint8 (4 x 2-bit unsigned codes per byte)
      Plane 1 (scales_zeros): [R, K_pad/block_size, 2] float16 ([scale, zero] interleaved)
    """
    assert block_size in (32, 64)
    w2d, rows, k_pad = _reshape_2d_padded(w, 512)
    n_groups = k_pad // block_size
    packed = np.empty((rows, k_pad // 4), dtype=np.uint8)
    sz = np.empty((rows, n_groups, 2), dtype=np.float16)

    imp_g = None
    if imatrix is not None and imatrix.size >= w.shape[-1]:
        imp = np.ones(k_pad, dtype=np.float32)
        imp[: w.shape[-1]] = np.maximum(imatrix[: w.shape[-1]].astype(np.float32), 1e-4)
        imp_g = imp.reshape(1, n_groups, block_size)

    sig_sum = 0.0
    err_sum = 0.0
    chunk = 4096
    for r0 in range(0, rows, chunk):
        r1 = min(rows, r0 + chunk)
        wc = w2d[r0:r1]
        wg = wc.reshape(r1 - r0, n_groups, block_size)
        if imp_g is not None:
            mean_w = np.sum(wg * imp_g, axis=-1, keepdims=True) / np.sum(imp_g, axis=-1, keepdims=True)
            var_w = np.sum(imp_g * ((wg - mean_w) ** 2), axis=-1, keepdims=True) / np.sum(imp_g, axis=-1, keepdims=True)
            std_w = np.sqrt(np.maximum(var_w, 1e-12))
            lo = np.maximum(np.min(wg, axis=-1), (mean_w - 2.6 * std_w)[..., 0])
            hi = np.minimum(np.max(wg, axis=-1), (mean_w + 2.6 * std_w)[..., 0])
        else:
            lo = np.min(wg, axis=-1)
            hi = np.max(wg, axis=-1)

        zeros_f16 = lo.astype(np.float16)
        zeros_f32 = zeros_f16.astype(np.float32)
        span = np.maximum(hi - zeros_f32, 0.0)
        scales_f16 = np.where(span > 0.0, span / 3.0, 0.0).astype(np.float16)
        scales_f32 = scales_f16.astype(np.float32)
        inv_scales = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)[..., None]

        q_u8 = np.clip(np.rint((wg - zeros_f32[..., None]) * inv_scales), 0, 3).astype(np.uint8)
        q_flat = q_u8.reshape(r1 - r0, k_pad)
        packed[r0:r1] = (
            (q_flat[:, 0::4] & 0x03)
            | ((q_flat[:, 1::4] & 0x03) << 2)
            | ((q_flat[:, 2::4] & 0x03) << 4)
            | ((q_flat[:, 3::4] & 0x03) << 6)
        )
        sz[r0:r1, :, 0] = scales_f16
        sz[r0:r1, :, 1] = zeros_f16

        recon = (q_u8.astype(np.float32) * scales_f32[..., None] + zeros_f32[..., None]).reshape(r1 - r0, k_pad)
        oc = wc.reshape(-1).astype(np.float64)
        diff = oc - recon.reshape(-1).astype(np.float64)
        sig_sum += float(np.dot(oc, oc))
        err_sum += float(np.dot(diff, diff))

    plane_q = pad_bytes(packed.tobytes(), Q4BIN_HVX_ALIGN)
    plane_sz = pad_bytes(sz.tobytes(), Q4BIN_HVX_ALIGN)
    snr = 99.9 if err_sum <= 1e-18 else (0.0 if sig_sum <= 1e-18 else 10.0 * float(np.log10(sig_sum / err_sum)))
    return plane_q + plane_sz, snr


def quantize_q6_k(w: np.ndarray, block_size: int = 256) -> Tuple[bytes, float]:
    """
    HVX-aligned Q6_K symmetric 6-bit split-plane layout (256-weight super-blocks, 16-weight sub-blocks):
      Plane 0 (ql)       : [R, K_pad/2] uint8 (lower 4 bits, 2 per byte)
      Plane 1 (qh)       : [R, K_pad/4] uint8 (upper 2 bits, 4 per byte)
      Plane 2 (scales_i8): [R, K_pad/16] int8 (sub-block scales relative to super_d)
      Plane 3 (super_d)  : [R, K_pad/256] float16 (super-block scale)
    """
    assert block_size == 256
    w2d, rows, k_pad = _reshape_2d_padded(w, 256)
    n_sb = k_pad // 256
    ql = np.empty((rows, k_pad // 2), dtype=np.uint8)
    qh = np.empty((rows, k_pad // 4), dtype=np.uint8)
    sc_i8 = np.empty((rows, n_sb, 16), dtype=np.int8)
    d_f16 = np.empty((rows, n_sb), dtype=np.float16)

    sig_sum = 0.0
    err_sum = 0.0
    chunk = 4096
    for r0 in range(0, rows, chunk):
        r1 = min(rows, r0 + chunk)
        wc = w2d[r0:r1]
        wsb = wc.reshape(r1 - r0, n_sb, 16, 16)
        sub_amax = np.max(np.abs(wsb), axis=-1)
        sub_scale = sub_amax / 31.0
        sb_max_scale = np.max(sub_scale, axis=-1)
        df16 = np.where(sb_max_scale > 0.0, sb_max_scale / 127.0, 0.0).astype(np.float16)
        df32 = df16.astype(np.float32)
        inv_d = np.where(df32 > 0.0, 1.0 / df32, 0.0)[..., None]
        sci8 = np.clip(np.rint(sub_scale * inv_d), -127, 127).astype(np.int8)
        eff_scale = (sci8.astype(np.float32) * df32[..., None])[..., None]
        inv_eff = np.where(eff_scale > 0.0, 1.0 / eff_scale, 0.0)
        q_signed = np.clip(np.rint(wsb * inv_eff), -32, 31).astype(np.int8)
        q_u8 = (q_signed + 32).astype(np.uint8).reshape(r1 - r0, k_pad)

        ql_vals = q_u8 & 0x0F
        qh_vals = (q_u8 >> 4) & 0x03
        ql[r0:r1] = (ql_vals[:, 0::2] & 0x0F) | ((ql_vals[:, 1::2] & 0x0F) << 4)
        qh[r0:r1] = (
            (qh_vals[:, 0::4] & 0x03)
            | ((qh_vals[:, 1::4] & 0x03) << 2)
            | ((qh_vals[:, 2::4] & 0x03) << 4)
            | ((qh_vals[:, 3::4] & 0x03) << 6)
        )
        sc_i8[r0:r1] = sci8
        d_f16[r0:r1] = df16

        recon = (q_signed.astype(np.float32) * eff_scale).reshape(r1 - r0, k_pad)
        oc = wc.reshape(-1).astype(np.float64)
        diff = oc - recon.reshape(-1).astype(np.float64)
        sig_sum += float(np.dot(oc, oc))
        err_sum += float(np.dot(diff, diff))

    p_ql = pad_bytes(ql.tobytes(), Q4BIN_HVX_ALIGN)
    p_qh = pad_bytes(qh.tobytes(), Q4BIN_HVX_ALIGN)
    p_sc = pad_bytes(sc_i8.tobytes(), Q4BIN_HVX_ALIGN)
    p_d = pad_bytes(d_f16.tobytes(), Q4BIN_HVX_ALIGN)
    snr = 99.9 if err_sum <= 1e-18 else (0.0 if sig_sum <= 1e-18 else 10.0 * float(np.log10(sig_sum / err_sum)))
    return p_ql + p_qh + p_sc + p_d, snr


# -----------------------------------------------------------------------------
# Qwen4-35B-A3B Tensor-Name Router (DType + Storage Tier Assignment)
# -----------------------------------------------------------------------------
@dataclass
class TensorMeta:
    name: str
    dtype: int
    tier: int
    layer_id: int
    expert_id: int
    ndims: int
    block_size: int
    shape: Tuple[int, int, int, int]
    data_crc32: int
    region_offset: int
    nbytes: int
    file_offset: int = 0


LAYER_RE = re.compile(r"(?:layers|blk)\.(\d+)\.")
EXPERT_RE = re.compile(r"(?:experts|exp)\.(\d+)\.")


def route_tensor(
    name: str,
    n_layers: int,
    hot_experts: int,
    hot_expert_set: Optional[Dict[int, set]] = None,
) -> Tuple[int, int, int, int, int]:
    """
    Returns (dtype, tier, block_size, layer_id, expert_id).
    """
    m_layer = LAYER_RE.search(name)
    layer_id = int(m_layer.group(1)) if m_layer else Q4BIN_GLOBAL_ID

    m_exp = EXPERT_RE.search(name)
    expert_id = int(m_exp.group(1)) if m_exp else Q4BIN_GLOBAL_ID

    low = name.lower()

    # 1. Layer-1/2 Static PLE / Engram Table & Sub-modules
    if "ngram_embedding" in low or "ple.ngram." in low or "engram" in low:
        return DTYPE_Q4_0, TIER_UFS_MMAP_ENGRAM, 32, layer_id, Q4BIN_GLOBAL_ID
    if ".ple." in low or low.startswith("ple."):
        if "key_proj" in low or "value_proj" in low:
            return DTYPE_Q4_0, TIER_PINNED_RPCMEM, 32, layer_id, Q4BIN_GLOBAL_ID
        return DTYPE_FP16, TIER_PINNED_RPCMEM, 1, layer_id, Q4BIN_GLOBAL_ID

    # 2. Global embeddings / lm_head
    if "embed_tokens" in low or "lm_head" in low:
        return DTYPE_Q6_K, TIER_PINNED_RPCMEM, 256, Q4BIN_GLOBAL_ID, Q4BIN_GLOBAL_ID

    # 3. Hyper-Connections, Norms, Biases, 1D Convs, DeltaNet decay/dt, Router & Shared Gate -> FP16 pinned
    if (
        "hyper_connection" in low
        or "shared_expert_gate" in low
        or "norm" in low
        or "bias" in low
        or "conv1d" in low
        or "a_log" in low
        or "dt_bias" in low
        or (low.endswith("mlp.gate.weight") or ".router." in low)
    ):
        return DTYPE_FP16, TIER_PINNED_RPCMEM, 1, layer_id, expert_id

    # 3b. Sparse Attention Indexer projection -> Q4_0 pinned
    if "self_attn.indexer." in low:
        return DTYPE_Q4_0, TIER_PINNED_RPCMEM, 32, layer_id, Q4BIN_GLOBAL_ID

    # 4. Shared experts -> Q4_0 pinned
    if "shared_expert" in low:
        return DTYPE_Q4_0, TIER_PINNED_RPCMEM, 32, layer_id, Q4BIN_GLOBAL_ID

    # 5. Routed MoE experts
    edge_lo = 1 if n_layers > 4 else 0
    edge_hi = (n_layers - 2) if n_layers > 4 else (n_layers - 1)
    if expert_id != Q4BIN_GLOBAL_ID:
        # Edge layers (0-1 and 38-39 on 40L; 0 and 3 on 4L synthetic) stay Q4_0 pinned
        if layer_id <= edge_lo or layer_id >= edge_hi:
            return DTYPE_Q4_0, TIER_PINNED_RPCMEM, 32, layer_id, expert_id
        # Middle layers: hot experts pinned Q2_MIX(32), cold tail UFS mmap Q2_MIX(64)
        is_hot = (
            (expert_id in hot_expert_set[layer_id])
            if (hot_expert_set is not None and layer_id in hot_expert_set)
            else (expert_id < hot_experts)
        )
        if is_hot:
            return DTYPE_Q2_MIX, TIER_PINNED_RPCMEM, 32, layer_id, expert_id
        return DTYPE_Q2_MIX, TIER_UFS_MMAP_COLD_EXPERT, 64, layer_id, expert_id

    # 6. Gated DeltaNet recurrent projections -> Q4_0 pinned
    if "linear_attn" in low or "deltanet" in low:
        return DTYPE_Q4_0, TIER_PINNED_RPCMEM, 32, layer_id, Q4BIN_GLOBAL_ID

    # 7. Sparse GQA Attention projections -> Q6_K on edge layers, Q4_0 in middle
    if "self_attn" in low:
        if layer_id <= edge_lo or layer_id >= edge_hi:
            return DTYPE_Q6_K, TIER_PINNED_RPCMEM, 256, layer_id, Q4BIN_GLOBAL_ID
        return DTYPE_Q4_0, TIER_PINNED_RPCMEM, 32, layer_id, Q4BIN_GLOBAL_ID

    # Default fallback -> Q4_0 pinned
    return DTYPE_Q4_0, TIER_PINNED_RPCMEM, 32, layer_id, expert_id


def quantize_tensor(
    w: np.ndarray,
    dtype: int,
    block_size: int,
    imatrix: Optional[np.ndarray] = None,
) -> Tuple[bytes, float]:
    if dtype == DTYPE_FP16:
        return quantize_fp16(w)
    if dtype == DTYPE_Q4_0:
        return quantize_q4_0(w, block_size=32)
    if dtype == DTYPE_Q2_MIX:
        return quantize_q2_mix(w, block_size=block_size, imatrix=imatrix)
    if dtype == DTYPE_Q6_K:
        return quantize_q6_k(w, block_size=256)
    raise ValueError(f"Unsupported dtype {dtype}")


# -----------------------------------------------------------------------------
# Model Sources: Synthetic Generator & Hugging Face Safetensors Streamer
# -----------------------------------------------------------------------------
def synthetic_model_spec() -> Tuple[dict, Iterator[Tuple[str, np.ndarray]]]:
    cfg = {
        "n_layers": 4,
        "n_deltanet_layers": 3,
        "n_gqa_layers": 1,
        "hidden_size": 1024,
        "moe_intermediate_size": 512,
        "shared_intermediate_size": 1024,
        "n_routed_experts": 8,
        "n_active_experts": 2,
        "hot_experts": 4,
        "n_heads": 8,
        "n_kv_heads": 2,
        "head_dim": 128,
        "vocab_size": 4096,
        "engram_layer_idx": 2,
        "engram_rows": 4096,
        "engram_dim": 1024,
        "max_ctx_len": 16384,
        "layer_type_mask": (1 << 3),  # L0,L1,L2 = DeltaNet; L3 = GQA
        "flags": Q4BIN_FLAG_SYNTHETIC | Q4BIN_FLAG_HAS_ENGRAM,
    }

    def gen() -> Iterator[Tuple[str, np.ndarray]]:
        rng = np.random.default_rng(20261214)
        h = cfg["hidden_size"]
        mi = cfg["moe_intermediate_size"]
        si = cfg["shared_intermediate_size"]
        v = cfg["vocab_size"]
        ne = cfg["n_routed_experts"]
        kv_dim = cfg["n_kv_heads"] * cfg["head_dim"]

        def rand_w(shape: Tuple[int, ...], scale: float = 0.04) -> np.ndarray:
            return (rng.standard_normal(shape, dtype=np.float32) * scale).astype(np.float32)

        yield "model.embed_tokens.weight", rand_w((v, h), scale=0.50)
        yield "model.norm.weight", np.ones((h,), dtype=np.float32)
        yield "lm_head.weight", rand_w((v, h), scale=0.04)

        for l in range(cfg["n_layers"]):
            p = f"model.layers.{l}"
            yield f"{p}.input_layernorm.weight", np.ones((h,), dtype=np.float32)
            yield f"{p}.post_attention_layernorm.weight", np.ones((h,), dtype=np.float32)

            if (cfg["layer_type_mask"] >> l) & 1:
                # Sparse GQA Attention layer
                yield f"{p}.self_attn.q_proj.weight", rand_w((h, h), scale=0.025)
                yield f"{p}.self_attn.k_proj.weight", rand_w((kv_dim, h), scale=0.025)
                yield f"{p}.self_attn.v_proj.weight", rand_w((kv_dim, h), scale=0.025)
                yield f"{p}.self_attn.o_proj.weight", rand_w((h, h), scale=0.015)
            else:
                # Gated DeltaNet recurrent layer
                yield f"{p}.linear_attn.in_proj_qkvz.weight", rand_w((h * 2, h), scale=0.025)
                yield f"{p}.linear_attn.in_proj_ba.weight", rand_w((256, h), scale=0.025)
                yield f"{p}.linear_attn.conv1d.weight", rand_w((h, 4), scale=0.04)
                yield f"{p}.linear_attn.A_log", rand_w((cfg["n_heads"],), scale=0.04)
                yield f"{p}.linear_attn.dt_bias", rand_w((cfg["n_heads"],), scale=0.04)
                yield f"{p}.linear_attn.out_proj.weight", rand_w((h, h), scale=0.015)

            # Layer-2 static Engram table (UFS mmap)
            if l == cfg["engram_layer_idx"]:
                yield f"{p}.engram.table.weight", rand_w((cfg["engram_rows"], cfg["engram_dim"]), scale=0.04)

            # Shared expert (Q4_0 pinned)
            yield f"{p}.mlp.shared_expert.gate_proj.weight", rand_w((si, h), scale=0.025)
            yield f"{p}.mlp.shared_expert.up_proj.weight", rand_w((si, h), scale=0.025)
            yield f"{p}.mlp.shared_expert.down_proj.weight", rand_w((h, si), scale=0.012)

            # MoE router gate (FP16 pinned) with trained-like separation so Top-2 routing
            # exercises both hot pinned and cold UFS experts without flipping on 2-bit noise
            router_w = rand_w((ne, h), scale=0.04)
            hot_pick = l % 4
            cold_pick = 4 + (l % 4)
            router_w[hot_pick, :64] += 0.35
            router_w[cold_pick, :64] += 0.30
            yield f"{p}.mlp.gate.weight", router_w

            # Routed experts (L1-L2 exercise hot pinned Q2_MIX(32) + cold UFS mmap Q2_MIX(64))
            for e in range(ne):
                yield f"{p}.mlp.experts.{e}.gate_proj.weight", rand_w((mi, h), scale=0.02)
                yield f"{p}.mlp.experts.{e}.up_proj.weight", rand_w((mi, h), scale=0.02)
                yield f"{p}.mlp.experts.{e}.down_proj.weight", rand_w((h, mi), scale=0.01)

    return cfg, gen()


def is_vision_key(key: str) -> bool:
    return key.startswith("visual.") or key.startswith("model.visual.")


def is_mtp_key(key: str) -> bool:
    return key.startswith("mtp.") or key.startswith("model.mtp.")


def normalize_hf_key(key: str) -> str:
    """Normalize HF multimodal/PLE tensor names to canonical <= 63-byte .q4bin names."""
    if key.startswith("model.language_model."):
        key = "model." + key[len("model.language_model."):]
    elif key.startswith("language_model."):
        key = key[len("language_model."):]

    # Shorten long Layer-1 PLE / ngram shard names so they stay well under 63 bytes
    m_ng = re.search(r"ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$", key)
    if m_ng:
        return f"ple.ngram.shard_{m_ng.group(1)}"
    if ".ple.ple_embedding.layer_multipliers" in key:
        return "ple.layer_multipliers"
    m_ple = re.search(r"layers\.(\d+)\.ple\.(.+)$", key)
    if m_ple:
        return f"blk.{m_ple.group(1)}.ple.{m_ple.group(2)}"

    # Shorten long hyper_connection names to stay well under 63 bytes
    key = key.replace("attn_hyper_connection.", "attn_hc.")
    key = key.replace("mlp_hyper_connection.", "mlp_hc.")
    key = key.replace("hyper_connection_mixer.", "hc_mixer.")
    key = key.replace("input_mix_weight_down", "mix_down")
    key = key.replace("input_mix_weight_up", "mix_up")
    key = key.replace("block_inject_weight", "inject")
    return key


def parse_hf_config(raw_cfg: dict, weight_map: Optional[Dict[str, str]], hot_experts: int) -> dict:
    # Multimodal Qwen3.5/Qwen4 checkpoints nest LLM fields under "text_config"
    tcfg = raw_cfg.get("text_config", raw_cfg) if isinstance(raw_cfg.get("text_config"), dict) else raw_cfg

    def get_field(keys: Tuple[str, ...], default):
        for k in keys:
            if k in tcfg and tcfg[k] is not None:
                return tcfg[k]
            if k in raw_cfg and raw_cfg[k] is not None:
                return raw_cfg[k]
        return default

    n_layers = int(get_field(("num_hidden_layers", "n_layers"), 40))
    layer_types = get_field(("layer_types",), [])
    full_interval = int(get_field(("full_attention_interval",), 4))
    layer_type_mask = 0
    n_gqa = 0
    for l in range(n_layers):
        if layer_types and l < len(layer_types):
            lt = str(layer_types[l]).lower()
            is_gqa = ("full" in lt) or (lt == "attention") or ("gqa" in lt)
        else:
            is_gqa = ((l + 1) % full_interval == 0)
        if is_gqa:
            layer_type_mask |= 1 << l
            n_gqa += 1

    # Auto-detect Engram / PLE n-gram layer index & shard count from weight_map
    engram_layer_idx = Q4BIN_GLOBAL_ID
    ple_n_shards = 0
    engram_keys: List[str] = []
    if weight_map:
        for k in weight_map.keys():
            kl = k.lower()
            if "engram" in kl or "ngram" in kl:
                engram_keys.append(k)
                if "ngram_embedding.shard_" in kl:
                    ple_n_shards += 1
                ml = LAYER_RE.search(k)
                if ml and engram_layer_idx == Q4BIN_GLOBAL_ID:
                    engram_layer_idx = int(ml.group(1))

    hidden_size = int(get_field(("hidden_size",), 2048))
    n_heads = int(get_field(("num_attention_heads",), 16))
    head_dim = int(get_field(("head_dim",), hidden_size // max(1, n_heads)))
    partial_rotary = float(get_field(("partial_rotary_factor",), 1.0))
    rope_params = get_field(("rope_parameters",), {}) or {}
    rope_theta = float(rope_params.get("rope_theta", get_field(("rope_theta",), 1000000.0)))
    rot_dim = int(round(head_dim * partial_rotary))

    cfg = {
        "n_layers": n_layers,
        "n_deltanet_layers": n_layers - n_gqa,
        "n_gqa_layers": n_gqa,
        "hidden_size": hidden_size,
        "moe_intermediate_size": int(get_field(("moe_intermediate_size", "intermediate_size"), 512)),
        "shared_intermediate_size": int(
            get_field(("shared_expert_intermediate_size", "intermediate_size"), 2048)
        ),
        "n_routed_experts": int(get_field(("num_experts", "n_routed_experts"), 256)),
        "n_active_experts": int(get_field(("num_experts_per_tok", "num_experts_per_token"), 8)),
        "hot_experts": hot_experts,
        "n_heads": n_heads,
        "n_kv_heads": int(get_field(("num_key_value_heads",), 2)),
        "head_dim": head_dim,
        "vocab_size": int(get_field(("vocab_size",), 151936)),
        "tie_word_embeddings": bool(get_field(("tie_word_embeddings",), False)),
        "engram_layer_idx": engram_layer_idx,
        "engram_keys": engram_keys,
        "engram_rows": int(get_field(("ngram_vocab_size_base",), 0)) if ple_n_shards > 0 else 0,
        "engram_dim": int(get_field(("ple_embed_dim",), 0)) if ple_n_shards > 0 else 0,
        "max_ctx_len": 16384,
        "layer_type_mask": layer_type_mask,
        "flags": 0,
        "model_type": str(get_field(("model_type",), "unknown")),
        "architectures": raw_cfg.get("architectures", []),
        "n_hc_streams": int(get_field(("hc_count",), 1)),
        "hc_lowrank": int(get_field(("hc_lowrank",), 0)),
        "linear_k_heads": int(get_field(("linear_num_key_heads",), n_heads)),
        "linear_v_heads": int(get_field(("linear_num_value_heads",), n_heads)),
        "linear_k_dim": int(get_field(("linear_key_head_dim",), head_dim // 2)),
        "linear_v_dim": int(get_field(("linear_value_head_dim",), head_dim // 2)),
        "linear_conv_kernel_dim": int(get_field(("linear_conv_kernel_dim",), 4)),
        "rot_dim": rot_dim,
        "rope_theta": rope_theta,
        "ple_n_shards": ple_n_shards,
    }
    return cfg


def _is_known_dsp_key(canon_key: str) -> bool:
    known_substrings = (
        "embed_tokens",
        "lm_head",
        "model.norm",
        "input_layernorm",
        "post_attention_layernorm",
        "hc_mixer.",
        "attn_hc.",
        "mlp_hc.",
        "in_proj_qkvz",
        "in_proj_ba",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_a",
        "in_proj_b",
        "conv1d",
        "A_log",
        "dt_bias",
        "linear_attn.norm",
        "linear_attn.out_proj",
        "self_attn.q_norm",
        "self_attn.k_norm",
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "self_attn.indexer.",
        "ple.",
        "engram",
        "shared_expert.",
        "shared_expert_gate",
        "mlp.gate.weight",
        ".experts.",
    )
    return any(s in canon_key for s in known_substrings)


def _synthesize_tokenizer_json(repo_id: str, meta_dir: str, dst_tok: str) -> bool:
    """Fallback when tokenizer.json is 404: fetch vocab.json + merges.txt + tokenizer_config.json."""
    from huggingface_hub import hf_hub_download

    try:
        vocab_p = hf_hub_download(repo_id=repo_id, filename="vocab.json", local_dir=meta_dir)
        merges_p = hf_hub_download(repo_id=repo_id, filename="merges.txt", local_dir=meta_dir)
    except Exception as e:
        print(f"[hf]   WARN: could not fetch vocab.json/merges.txt ({e})")
        return False

    with open(vocab_p, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    merges: List[str] = []
    with open(merges_p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line or line.startswith("#version"):
                continue
            merges.append(line)

    added_tokens: List[dict] = []
    try:
        tcfg_p = hf_hub_download(repo_id=repo_id, filename="tokenizer_config.json", local_dir=meta_dir)
        with open(tcfg_p, "r", encoding="utf-8") as f:
            tcfg = json.load(f)
        at_dec = tcfg.get("added_tokens_decoder", {})
        for tid_str, info in at_dec.items():
            if isinstance(info, dict) and "content" in info:
                added_tokens.append({
                    "id": int(tid_str),
                    "content": info["content"],
                    "special": bool(info.get("special", True)),
                })
    except Exception:
        pass

    synth = {
        "version": "1.0",
        "added_tokens": added_tokens,
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": merges,
        },
    }
    with open(dst_tok, "w", encoding="utf-8") as f:
        json.dump(synth, f, ensure_ascii=False)
    print(f"[hf]   Synthesized tokenizer.json -> {dst_tok} (vocab={len(vocab)}, merges={len(merges)}, added={len(added_tokens)})")
    return True


def _fetch_hf_metadata(repo_id: str, repo_root: str) -> Tuple[dict, Dict[str, str], List[str]]:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required for --dry-run-hf / --stream-hf. Install with: pip install huggingface_hub"
        ) from exc

    meta_dir = os.path.join(repo_root, "build", "hf_meta")
    os.makedirs(meta_dir, exist_ok=True)

    cfg_path = hf_hub_download(repo_id=repo_id, filename="config.json", local_dir=meta_dir)
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw_cfg = json.load(f)

    # Fetch tokenizer.json (or tokenizer-compat/tokenizer.json, else synthesize from vocab.json + merges.txt)
    dst_tok = os.path.join(repo_root, "tokenizer.json")
    fetched_tok = False
    for tok_candidate in ("tokenizer.json", "tokenizer-compat/tokenizer.json"):
        try:
            tok_path = hf_hub_download(repo_id=repo_id, filename=tok_candidate, local_dir=meta_dir)
            shutil.copy2(tok_path, dst_tok)
            print(f"[hf]   Fetched {tok_candidate} -> {dst_tok}")
            fetched_tok = True
            break
        except Exception:
            continue
    if not fetched_tok:
        _synthesize_tokenizer_json(repo_id, meta_dir, dst_tok)

    # Fetch model.safetensors.index.json (or fall back to single-shard model.safetensors)
    weight_map: Dict[str, str] = {}
    all_shards: List[str] = []
    try:
        idx_path = hf_hub_download(
            repo_id=repo_id, filename="model.safetensors.index.json", local_dir=meta_dir
        )
        with open(idx_path, "r", encoding="utf-8") as f:
            idx_obj = json.load(f)
        weight_map = idx_obj.get("weight_map", {})
        all_shards = sorted(set(weight_map.values()))
    except Exception as e:
        print(f"[hf]   WARN: model.safetensors.index.json not found ({e}); assuming single model.safetensors")
        all_shards = ["model.safetensors"]

    return raw_cfg, weight_map, all_shards


def run_dry_run_hf(repo_id: str, hot_experts: int) -> int:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print("=================================================================")
    print(f"[hf]   Dry-Run Inspection: {repo_id}")
    print("=================================================================")
    raw_cfg, weight_map, all_shards = _fetch_hf_metadata(repo_id, repo_root)
    cfg = parse_hf_config(raw_cfg, weight_map, hot_experts=hot_experts)

    print("[cfg]  Detected Architecture Fields:")
    print(f"       architectures           : {cfg['architectures']}")
    print(f"       model_type              : {cfg['model_type']}")
    print(f"       n_layers                : {cfg['n_layers']} (DeltaNet={cfg['n_deltanet_layers']}, GQA={cfg['n_gqa_layers']})")
    print(f"       hidden_size             : {cfg['hidden_size']} (hc_streams={cfg['n_hc_streams']}, hc_lowrank={cfg['hc_lowrank']})")
    print(f"       moe_intermediate_size   : {cfg['moe_intermediate_size']}")
    print(f"       shared_intermediate_size: {cfg['shared_intermediate_size']}")
    print(f"       n_routed_experts        : {cfg['n_routed_experts']} (active={cfg['n_active_experts']}, hot_pinned={hot_experts})")
    print(f"       n_heads / n_kv_heads    : {cfg['n_heads']} / {cfg['n_kv_heads']} (head_dim={cfg['head_dim']}, rot_dim={cfg['rot_dim']}, theta={cfg['rope_theta']:.0f})")
    print(f"       vocab_size              : {cfg['vocab_size']} (tie_word_embeddings={cfg['tie_word_embeddings']})")
    print(f"       engram/PLE layer        : {cfg['engram_layer_idx'] if cfg['engram_layer_idx'] != Q4BIN_GLOBAL_ID else 'NONE'} (ngram_shards={cfg['ple_n_shards']})")
    print(
        f"       linear_attn heads/dims  : k_heads={cfg['linear_k_heads']} "
        f"v_heads={cfg['linear_v_heads']} k_dim={cfg['linear_k_dim']} "
        f"v_dim={cfg['linear_v_dim']} conv_k={cfg['linear_conv_kernel_dim']}"
    )

    shard_to_keys: Dict[str, List[str]] = collections.defaultdict(list)
    vision_keys = 0
    mtp_keys = 0
    retained_keys = 0
    patterns: Dict[str, int] = collections.Counter()
    unknown_patterns: Dict[str, int] = collections.Counter()
    long_names = 0

    for key, shard in weight_map.items():
        if is_vision_key(key):
            vision_keys += 1
            continue
        if is_mtp_key(key):
            mtp_keys += 1
            continue
        retained_keys += 1
        shard_to_keys[shard].append(key)
        ck = normalize_hf_key(key)
        if len(ck.encode("utf-8")) >= 64:
            long_names += 1
        pat = re.sub(r"\.\d+\.", ".<N>.", ck)
        pat = re.sub(r"shard_\d+$", "shard_<S>", pat)
        patterns[pat] += 1
        if not _is_known_dsp_key(ck):
            unknown_patterns[pat] += 1

    retained_shards = sorted(shard_to_keys.keys())
    skipped_shards = sorted(set(all_shards) - set(retained_shards))

    print("-----------------------------------------------------------------")
    print(f"[idx]  Total Keys: {len(weight_map)} | Retained (text): {retained_keys} | Skipped: vision={vision_keys}, mtp={mtp_keys}")
    print(f"[idx]  Total Shards: {len(all_shards)} | Retained: {len(retained_shards)} | Skipped (100% vision/mtp): {len(skipped_shards)}")
    print(f"[idx]  Names >= 64 bytes after aliasing: {long_names}")

    print("-----------------------------------------------------------------")
    print(f"[pat]  Unique Retained Tensor Patterns ({len(patterns)}):")
    for pat, cnt in sorted(patterns.items()):
        tag = "  [UNMAPPED!]" if pat in unknown_patterns else ""
        print(f"       {cnt:5d}x  {pat}{tag}")

    if unknown_patterns or long_names > 0:
        print("-----------------------------------------------------------------")
        print(f"[WARN] {len(unknown_patterns)} unmapped pattern(s), {long_names} overlong name(s)!")
    else:
        print("[OK]   0 unmapped tensor warnings; all retained keys map cleanly and fit <= 63 bytes.")

    # Analytical memory-tier budget estimate from config.json
    h = cfg["hidden_size"]
    mi = cfg["moe_intermediate_size"]
    si = cfg["shared_intermediate_size"]
    nl = cfg["n_layers"]
    ne = cfg["n_routed_experts"]
    v = cfg["vocab_size"]
    hot = min(hot_experts, ne)
    cold = max(0, ne - hot)
    edge_layers = min(4, nl)
    mid_layers = max(0, nl - edge_layers)

    emb_b = v * h * 6.56 / 8.0
    lm_b = 0.0 if cfg["tie_word_embeddings"] else emb_b
    attn_b = nl * (4.0 * h * h) * 4.50 / 8.0
    shared_b = nl * (3.0 * h * si) * 4.50 / 8.0
    edge_exp_b = edge_layers * ne * (3.0 * h * mi) * 4.50 / 8.0
    hot_exp_b = mid_layers * hot * (3.0 * h * mi) * 3.00 / 8.0
    cold_exp_b = mid_layers * cold * (3.0 * h * mi) * 2.50 / 8.0
    engram_b = (cfg["engram_rows"] * cfg["engram_dim"] * 4.50 / 8.0) if cfg["ple_n_shards"] > 0 else 0.0

    pinned_gb = (emb_b + lm_b + attn_b + shared_b + edge_exp_b + hot_exp_b) / (1024.0 ** 3)
    cold_gb = cold_exp_b / (1024.0 ** 3)
    engram_gb = engram_b / (1024.0 ** 3)
    print("-----------------------------------------------------------------")
    print(f"[mem]  Estimated .q4bin Budget (hot_experts={hot}/{ne}):")
    print(f"       PINNED_RPCMEM (RAM)    : ~{pinned_gb:.2f} GB  (target <= 6.2 GB)")
    print(f"       UFS_MMAP_COLD (UFS)    : ~{cold_gb:.2f} GB  (demand-paged from UFS 4.0)")
    print(f"       UFS_MMAP_ENGRAM (UFS)  : ~{engram_gb:.2f} GB  (Layer-{cfg['engram_layer_idx']} PLE ngram shards)")
    print(f"       Total .q4bin on UFS    : ~{pinned_gb + cold_gb + engram_gb:.2f} GB")
    print("=================================================================")
    return 0 if (len(unknown_patterns) == 0 and long_names == 0) else 1


def _quantized_nbytes(shape: Tuple[int, ...], dtype: int, bsz: int) -> int:
    nelem = 1
    for d in shape:
        nelem *= int(d)
    if dtype == DTYPE_FP16:
        return align_up(nelem * 2, Q4BIN_HVX_ALIGN)
    rows = 1
    for d in shape[:-1]:
        rows *= int(d)
    k = int(shape[-1])
    if dtype == DTYPE_Q4_0:
        k_pad = align_up(k, 256)
        return align_up(rows * (k_pad // 2), Q4BIN_HVX_ALIGN) + align_up(
            rows * (k_pad // bsz) * 2, Q4BIN_HVX_ALIGN
        )
    if dtype == DTYPE_Q2_MIX:
        k_pad = align_up(k, 512)
        return align_up(rows * (k_pad // 4), Q4BIN_HVX_ALIGN) + align_up(
            rows * (k_pad // bsz) * 4, Q4BIN_HVX_ALIGN
        )
    if dtype == DTYPE_Q6_K:
        k_pad = align_up(k, 256)
        return (
            align_up(rows * (k_pad // 2), Q4BIN_HVX_ALIGN)
            + align_up(rows * (k_pad // 4), Q4BIN_HVX_ALIGN)
            + align_up(rows * (k_pad // 16), Q4BIN_HVX_ALIGN)
            + align_up(rows * (k_pad // 256) * 2, Q4BIN_HVX_ALIGN)
        )
    raise ValueError(f"Unsupported dtype: {dtype}")


_ST_DTYPE_BYTES = {
    "F64": 8, "I64": 8, "U64": 8,
    "F32": 4, "I32": 4, "U32": 4,
    "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
    "I8": 1, "U8": 1, "BOOL": 1,
}


def _decode_safetensors_bytes(raw: bytes, st_dtype: str, shape: Tuple[int, ...]) -> np.ndarray:
    if st_dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        f32 = (u16.astype(np.uint32) << 16).view(np.float32)
        return f32.reshape(shape)
    if st_dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    if st_dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if st_dtype == "I64":
        return np.frombuffer(raw, dtype=np.int64).astype(np.float32).reshape(shape)
    if st_dtype == "I32":
        return np.frombuffer(raw, dtype=np.int32).astype(np.float32).reshape(shape)
    if st_dtype == "U8":
        return np.frombuffer(raw, dtype=np.uint8).astype(np.float32).reshape(shape)
    if st_dtype == "I8":
        return np.frombuffer(raw, dtype=np.int8).astype(np.float32).reshape(shape)
    raise ValueError(f"Unsupported safetensors dtype: {st_dtype}")


def _range_get(session, url: str, start: int, end: int, headers: dict, retries: int = 8) -> bytes:
    expected = end - start
    if expected <= 0:
        return b""
    req_headers = dict(headers)
    req_headers["Range"] = f"bytes={start}-{end - 1}"
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            with session.get(url, headers=req_headers, stream=True, timeout=(30, 120)) as resp:
                if resp.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status_code} for {url} [{start}:{end}]")
                buf = bytearray(expected)
                mv = memoryview(buf)
                got = 0
                for chunk in resp.iter_content(chunk_size=2 * 1024 * 1024):
                    if not chunk:
                        continue
                    n = len(chunk)
                    if got + n > expected:
                        n = expected - got
                    mv[got : got + n] = chunk[:n]
                    got += n
                    if got == expected:
                        break
                if got != expected:
                    raise IOError(f"Short Range-GET read: got {got}, expected {expected}")
                return bytes(buf)
        except Exception as exc:
            last_err = exc
            wait = min(30.0, 1.5 * (2 ** attempt))
            print(f"[hf]   WARN: Range-GET retry {attempt + 1}/{retries} after {exc}; sleeping {wait:.1f}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Range-GET failed after {retries} retries: {last_err}") from last_err


def _fetch_remote_st_header(session, url: str, headers: dict) -> Tuple[int, dict]:
    hdr_len_b = _range_get(session, url, 0, 8, headers)
    hdr_len = struct.unpack("<Q", hdr_len_b)[0]
    hdr_json = _range_get(session, url, 8, 8 + hdr_len, headers)
    return 8 + hdr_len, json.loads(hdr_json.decode("utf-8"))


def pack_stream_hf_direct(
    repo_id: str,
    out_path: str,
    hot_experts: int,
    imatrix_map: Dict[str, np.ndarray],
) -> None:
    """
    Zero-temp-disk HTTP Range-GET streaming packer:
    - Fetches only the tiny safetensors headers (<200 KB total) to plan exact
      128B-aligned file offsets for PINNED_RPCMEM and UFS_MMAP regions upfront.
    - Streams only retained text tensor byte-ranges (skipping all vision/MTP bytes
      over the wire), quantizes on-the-fly, and writes directly into out_path.
    - Peak disk usage = ONLY the final .q4bin file (~22.5 GB), zero temp files!
    """
    import requests

    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if imatrix_map:
        pass

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_cfg, weight_map, all_shards = _fetch_hf_metadata(repo_id, repo_root)
    cfg = parse_hf_config(raw_cfg, weight_map, hot_experts=hot_experts)
    if imatrix_map:
        cfg["flags"] |= Q4BIN_FLAG_IMATRIX

    shard_to_keys: Dict[str, List[str]] = collections.defaultdict(list)
    if weight_map:
        for key, shard in weight_map.items():
            if not is_vision_key(key) and not is_mtp_key(key):
                shard_to_keys[shard].append(key)
        retained_shards = sorted(shard_to_keys.keys())
    else:
        retained_shards = all_shards

    headers: Dict[str, str] = {"User-Agent": "qwen4-npu-engine/1.0"}
    hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_tok:
        headers["Authorization"] = f"Bearer {hf_tok}"

    session = requests.Session()
    base_url = f"https://huggingface.co/{repo_id}/resolve/main"

    print(f"[hf]   Fetching safetensors headers for {len(retained_shards)}/{len(all_shards)} retained shards...", flush=True)
    shard_headers: Dict[str, Tuple[int, dict]] = {}
    for sname in retained_shards:
        url = f"{base_url}/{sname}"
        shard_headers[sname] = _fetch_remote_st_header(session, url, headers)
        print(f"[hf]     {sname}: header ok ({len(shard_headers[sname][1])} entries)", flush=True)

    # Plan exact TensorMeta list and source fetch jobs
    pinned_metas: List[TensorMeta] = []
    mmap_metas: List[TensorMeta] = []
    meta_by_name: Dict[str, TensorMeta] = {}
    # Each fetch job: (shard_name, raw_key, st_dtype, shape, byte_start, byte_end, kind, ck)
    fetch_jobs: List[Tuple[str, str, str, Tuple[int, ...], int, int, str, str]] = []

    pinned_off = 0
    mmap_off = 0
    total_wire_bytes = 0

    def register_meta(name: str, shape: Tuple[int, ...]) -> TensorMeta:
        nonlocal pinned_off, mmap_off
        if len(name.encode("utf-8")) >= 64:
            raise ValueError(f"Tensor name exceeds 63 bytes: {name}")
        dtype, tier, bsz, layer_id, expert_id = route_tensor(
            name, cfg["n_layers"], cfg["hot_experts"]
        )
        if tier == TIER_UFS_MMAP_ENGRAM:
            cfg["flags"] |= Q4BIN_FLAG_HAS_ENGRAM
            if len(shape) >= 2:
                cfg["engram_rows"] = int(shape[0])
                cfg["engram_dim"] = int(shape[1])
        nbytes = _quantized_nbytes(shape, dtype, bsz)
        dims = list(shape) + [1] * (4 - len(shape))
        if tier == TIER_PINNED_RPCMEM:
            off = pinned_off
            pinned_off += nbytes
        else:
            off = mmap_off
            mmap_off += nbytes
        m = TensorMeta(
            name=name,
            dtype=dtype,
            tier=tier,
            layer_id=layer_id,
            expert_id=expert_id,
            ndims=len(shape),
            block_size=bsz,
            shape=(dims[0], dims[1], dims[2], dims[3]),
            data_crc32=0,
            region_offset=off,
            nbytes=nbytes,
        )
        if tier == TIER_PINNED_RPCMEM:
            pinned_metas.append(m)
        else:
            mmap_metas.append(m)
        meta_by_name[name] = m
        return m

    for sname in retained_shards:
        data_base, st_hdr = shard_headers[sname]
        allowed = set(shard_to_keys[sname]) if weight_map else None
        # Sort by file offset in remote shard for sequential CDN reads
        items = []
        for key, info in st_hdr.items():
            if key == "__metadata__":
                continue
            if is_vision_key(key) or is_mtp_key(key):
                continue
            if allowed is not None and key not in allowed:
                continue
            s_off, e_off = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            items.append((s_off, e_off, key, info["dtype"], tuple(int(x) for x in info["shape"])))
        items.sort(key=lambda x: x[0])

        for s_off, e_off, key, st_dtype, shape in items:
            ck = normalize_hf_key(key)
            total_wire_bytes += (e_off - s_off)
            if len(shape) == 3 and ".experts." in ck:
                prefix = ck.split(".experts.")[0] + ".experts"
                if ck.endswith("gate_up_proj") or ck.endswith("gate_up_proj.weight"):
                    mid = shape[1] // 2
                    for e in range(shape[0]):
                        register_meta(f"{prefix}.{e}.gate_proj.weight", (mid, shape[2]))
                        register_meta(f"{prefix}.{e}.up_proj.weight", (shape[1] - mid, shape[2]))
                    fetch_jobs.append((sname, key, st_dtype, shape, data_base + s_off, data_base + e_off, "gate_up_3d", prefix))
                    continue
                if ck.endswith("down_proj") or ck.endswith("down_proj.weight"):
                    for e in range(shape[0]):
                        register_meta(f"{prefix}.{e}.down_proj.weight", (shape[1], shape[2]))
                    fetch_jobs.append((sname, key, st_dtype, shape, data_base + s_off, data_base + e_off, "down_3d", prefix))
                    continue
            register_meta(ck, shape)
            fetch_jobs.append((sname, key, st_dtype, shape, data_base + s_off, data_base + e_off, "plain", ck))

    all_metas = pinned_metas + mmap_metas
    n_tensors = len(all_metas)
    dir_offset = Q4BIN_HEADER_SIZE
    dir_bytes = n_tensors * Q4BIN_ENTRY_SIZE
    pinned_region_offset = align_up(dir_offset + dir_bytes, Q4BIN_PAGE_ALIGN)
    pinned_region_bytes = pinned_off
    mmap_region_offset = align_up(pinned_region_offset + pinned_region_bytes, Q4BIN_PAGE_ALIGN)
    mmap_region_bytes = mmap_off
    file_total_bytes = mmap_region_offset + mmap_region_bytes

    for m in pinned_metas:
        m.file_offset = pinned_region_offset + m.region_offset
    for m in mmap_metas:
        m.file_offset = mmap_region_offset + m.region_offset

    print(
        f"[hf]   Planned {n_tensors} tensors | Wire download: {total_wire_bytes / (1024**3):.2f} GB | "
        f"Output .q4bin: {file_total_bytes / (1024**3):.2f} GB "
        f"(pinned={pinned_region_bytes / (1024**3):.2f} GB, mmap={mmap_region_bytes / (1024**3):.2f} GB)",
        flush=True,
    )

    dtype_bytes: Dict[int, int] = {k: 0 for k in DTYPE_NAMES}
    dtype_elems: Dict[int, int] = {k: 0 for k in DTYPE_NAMES}
    dtype_min_snr: Dict[int, float] = {k: 999.0 for k in DTYPE_NAMES}
    tier_bytes: Dict[int, int] = {k: 0 for k in TIER_NAMES}

    def write_one(fout, name: str, arr: np.ndarray) -> None:
        m = meta_by_name[name]
        imp = imatrix_map.get(name)
        blob, snr = quantize_tensor(arr, m.dtype, m.block_size, imatrix=imp)
        if len(blob) != m.nbytes:
            raise AssertionError(f"Size mismatch for {name}: got {len(blob)}, planned {m.nbytes}")
        m.data_crc32 = crc32_u32(blob)
        fout.seek(m.file_offset)
        fout.write(blob)
        dtype_bytes[m.dtype] += m.nbytes
        dtype_elems[m.dtype] += int(arr.size)
        dtype_min_snr[m.dtype] = min(dtype_min_snr[m.dtype], snr)
        tier_bytes[m.tier] += m.nbytes

    done_wire = 0
    with open(out_path, "wb") as fout:
        # Reserve full file length (zero-filled sparse/contiguous)
        fout.seek(file_total_bytes - 1)
        fout.write(b"\x00")
        fout.flush()

        for j_idx, (sname, key, st_dtype, shape, b_start, b_end, kind, ck_or_prefix) in enumerate(fetch_jobs, 1):
            url = f"{base_url}/{sname}"
            elem_b = _ST_DTYPE_BYTES[st_dtype]

            if kind in ("gate_up_3d", "down_3d"):
                n_exp = shape[0]
                exp_elems = shape[1] * shape[2]
                exp_bytes = exp_elems * elem_b
                batch = max(1, min(n_exp, (64 * 1024 * 1024) // max(1, exp_bytes)))
                for e0 in range(0, n_exp, batch):
                    e1 = min(n_exp, e0 + batch)
                    s0 = b_start + e0 * exp_bytes
                    s1 = b_start + e1 * exp_bytes
                    raw = _range_get(session, url, s0, s1, headers)
                    done_wire += len(raw)
                    arr = _decode_safetensors_bytes(raw, st_dtype, (e1 - e0, shape[1], shape[2]))
                    if kind == "gate_up_3d":
                        mid = shape[1] // 2
                        for bi, e in enumerate(range(e0, e1)):
                            write_one(fout, f"{ck_or_prefix}.{e}.gate_proj.weight", arr[bi, :mid, :])
                            write_one(fout, f"{ck_or_prefix}.{e}.up_proj.weight", arr[bi, mid:, :])
                    else:
                        for bi, e in enumerate(range(e0, e1)):
                            write_one(fout, f"{ck_or_prefix}.{e}.down_proj.weight", arr[bi])
            else:
                raw = _range_get(session, url, b_start, b_end, headers)
                done_wire += len(raw)
                arr = _decode_safetensors_bytes(raw, st_dtype, shape)
                del raw
                write_one(fout, ck_or_prefix, arr)
                del arr

            if j_idx % 10 == 0 or (b_end - b_start) >= 128 * 1024 * 1024 or j_idx == len(fetch_jobs):
                elapsed = max(0.001, time.perf_counter() - t0)
                mb_s = (done_wire / (1024 * 1024)) / elapsed
                pct = 100.0 * done_wire / max(1, total_wire_bytes)
                eta_s = (total_wire_bytes - done_wire) / max(1.0, done_wire / elapsed)
                print(
                    f"[hf]   [{j_idx:4d}/{len(fetch_jobs)}] {pct:5.1f}% "
                    f"({done_wire / (1024**3):.2f}/{total_wire_bytes / (1024**3):.2f} GB) "
                    f"@ {mb_s:.1f} MB/s | ETA {eta_s / 60.0:.1f} min",
                    flush=True,
                )

        # Finalize directory + header at offset 0
        dir_buf = bytearray()
        for m in all_metas:
            name_b = m.name.encode("utf-8").ljust(64, b"\x00")
            dir_buf += struct.pack(
                ENTRY_FMT,
                name_b,
                m.dtype,
                m.tier,
                m.layer_id,
                m.expert_id,
                m.ndims,
                m.block_size,
                m.shape[0],
                m.shape[1],
                m.shape[2],
                m.shape[3],
                m.data_crc32,
                m.file_offset,
                m.region_offset,
                m.nbytes,
            )
        dir_blob = bytes(dir_buf)
        dir_crc = crc32_u32(dir_blob)

        def build_header(hdr_crc: int) -> bytes:
            return struct.pack(
                HEADER_FMT,
                Q4BIN_MAGIC,
                Q4BIN_VERSION,
                Q4BIN_HEADER_SIZE,
                hdr_crc,
                dir_crc,
                cfg["n_layers"],
                cfg["n_deltanet_layers"],
                cfg["n_gqa_layers"],
                cfg["hidden_size"],
                cfg["moe_intermediate_size"],
                cfg["shared_intermediate_size"],
                cfg["n_routed_experts"],
                cfg["n_active_experts"],
                cfg["n_heads"],
                cfg["n_kv_heads"],
                cfg["head_dim"],
                cfg["vocab_size"],
                cfg["engram_layer_idx"],
                cfg["engram_rows"],
                cfg["engram_dim"],
                cfg["max_ctx_len"],
                cfg["layer_type_mask"],
                n_tensors,
                cfg["flags"],
                dir_offset,
                pinned_region_offset,
                pinned_region_bytes,
                mmap_region_offset,
                mmap_region_bytes,
                file_total_bytes,
                int(cfg.get("n_hc_streams", 1)),
                int(cfg.get("hc_lowrank", 0)),
                int(cfg.get("linear_k_heads", cfg["n_heads"])),
                int(cfg.get("linear_v_heads", cfg["n_heads"])),
                int(cfg.get("linear_k_dim", cfg["head_dim"] // 2)),
                int(cfg.get("linear_v_dim", cfg["head_dim"] // 2)),
                int(cfg.get("rot_dim", cfg["head_dim"])),
                float(cfg.get("rope_theta", 1000000.0)),
                int(cfg.get("ple_n_shards", 0)),
                b"\x00" * 68,
            )

        hdr_crc = crc32_u32(build_header(0))
        header_blob = build_header(hdr_crc)

        fout.seek(0)
        fout.write(header_blob)
        fout.write(dir_blob)
        fout.flush()

    dt = time.perf_counter() - t0
    total_elems = sum(dtype_elems.values())
    total_data_b = pinned_region_bytes + mmap_region_bytes
    avg_bpw = (total_data_b * 8.0 / total_elems) if total_elems else 0.0

    print("=================================================================")
    print(f"[pack] Wrote {out_path} ({file_total_bytes / (1024 * 1024):.2f} MB) in {dt:.2f}s")
    print(f"[pack] Tensors: {n_tensors} | Avg bpw: {avg_bpw:.2f} | hdr_crc=0x{hdr_crc:08x} dir_crc=0x{dir_crc:08x}")
    print(f"[pack] Regions: pinned=0x{pinned_region_offset:x} ({pinned_region_bytes / (1024 * 1024):.2f} MB) | "
          f"mmap=0x{mmap_region_offset:x} ({mmap_region_bytes / (1024 * 1024):.2f} MB)")
    for d, name in DTYPE_NAMES.items():
        if dtype_bytes[d] > 0:
            bpw = dtype_bytes[d] * 8.0 / max(1, dtype_elems[d])
            print(f"[pack]   DType {name:6s}: {dtype_bytes[d] / (1024 * 1024):7.2f} MB | {bpw:4.2f} bpw | min SNR={dtype_min_snr[d]:5.1f} dB")
    for t, name in TIER_NAMES.items():
        if tier_bytes[t] > 0:
            print(f"[pack]   Tier  {name:15s}: {tier_bytes[t] / (1024 * 1024):7.2f} MB")
    print("=================================================================")


def hf_safetensors_spec(
    input_dir: str,
    hot_experts: int,
) -> Tuple[dict, Iterator[Tuple[str, np.ndarray]]]:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError("safetensors package is required for --input mode") from exc

    cfg_path = os.path.join(input_dir, "config.json")
    raw_cfg: dict = {}
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw_cfg = json.load(f)

    weight_map: Dict[str, str] = {}
    idx_path = os.path.join(input_dir, "model.safetensors.index.json")
    if os.path.isfile(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map", {})

    cfg = parse_hf_config(raw_cfg, weight_map, hot_experts=hot_experts)

    shards = sorted(glob.glob(os.path.join(input_dir, "*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {input_dir}")

    def gen() -> Iterator[Tuple[str, np.ndarray]]:
        for shard in shards:
            with safe_open(shard, framework="pt", device="cpu") as sf:
                for key in sf.keys():
                    if is_vision_key(key):
                        continue
                    ck = normalize_hf_key(key)
                    arr = sf.get_tensor(key).float().numpy()
                    if arr.ndim == 3 and ".experts." in ck:
                        prefix = ck.split(".experts.")[0] + ".experts"
                        if ck.endswith("gate_up_proj") or ck.endswith("gate_up_proj.weight"):
                            mid = arr.shape[1] // 2
                            for e in range(arr.shape[0]):
                                yield f"{prefix}.{e}.gate_proj.weight", arr[e, :mid, :]
                                yield f"{prefix}.{e}.up_proj.weight", arr[e, mid:, :]
                            continue
                        if ck.endswith("down_proj") or ck.endswith("down_proj.weight"):
                            for e in range(arr.shape[0]):
                                yield f"{prefix}.{e}.down_proj.weight", arr[e]
                            continue
                    yield ck, arr

    return cfg, gen()


def load_imatrix(path: Optional[str]) -> Dict[str, np.ndarray]:
    if not path:
        return {}
    if path.endswith(".npz"):
        data = np.load(path)
        return {k: np.asarray(data[k], dtype=np.float32) for k in data.files}
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return {k: np.asarray(v, dtype=np.float32) for k, v in obj.items()}


# -----------------------------------------------------------------------------
# Main Two-Region Streaming Writer
# -----------------------------------------------------------------------------
def pack_to_q4bin(
    out_path: str,
    cfg: dict,
    tensor_iter: Iterator[Tuple[str, np.ndarray]],
    imatrix_map: Dict[str, np.ndarray],
) -> None:
    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    if imatrix_map:
        cfg["flags"] |= Q4BIN_FLAG_IMATRIX

    pinned_metas: List[TensorMeta] = []
    mmap_metas: List[TensorMeta] = []

    dtype_bytes: Dict[int, int] = {k: 0 for k in DTYPE_NAMES}
    dtype_elems: Dict[int, int] = {k: 0 for k in DTYPE_NAMES}
    dtype_min_snr: Dict[int, float] = {k: 999.0 for k in DTYPE_NAMES}
    tier_bytes: Dict[int, int] = {k: 0 for k in TIER_NAMES}

    pinned_off = 0
    mmap_off = 0

    with tempfile.NamedTemporaryFile(delete=False) as tf_pinned, \
         tempfile.NamedTemporaryFile(delete=False) as tf_mmap:
        pinned_tmp = tf_pinned.name
        mmap_tmp = tf_mmap.name

        try:
            for name, arr in tensor_iter:
                if len(name.encode("utf-8")) >= 64:
                    raise ValueError(f"Tensor name exceeds 63 bytes: {name}")

                dtype, tier, bsz, layer_id, expert_id = route_tensor(
                    name, cfg["n_layers"], cfg["hot_experts"]
                )
                if tier == TIER_UFS_MMAP_ENGRAM:
                    cfg["flags"] |= Q4BIN_FLAG_HAS_ENGRAM
                    if arr.ndim >= 2:
                        cfg["engram_rows"] = int(arr.shape[0])
                        cfg["engram_dim"] = int(arr.shape[1])

                imp = imatrix_map.get(name)
                blob, snr = quantize_tensor(arr, dtype, bsz, imatrix=imp)
                assert len(blob) % Q4BIN_HVX_ALIGN == 0

                crc = crc32_u32(blob)
                shape = tuple(int(arr.shape[i]) if i < arr.ndim else 1 for i in range(4))

                dtype_bytes[dtype] += len(blob)
                dtype_elems[dtype] += int(arr.size)
                dtype_min_snr[dtype] = min(dtype_min_snr[dtype], snr)
                tier_bytes[tier] += len(blob)

                if tier == TIER_PINNED_RPCMEM:
                    tf_pinned.write(blob)
                    pinned_metas.append(
                        TensorMeta(
                            name=name,
                            dtype=dtype,
                            tier=tier,
                            layer_id=layer_id,
                            expert_id=expert_id,
                            ndims=int(arr.ndim),
                            block_size=bsz,
                            shape=shape,
                            data_crc32=crc,
                            region_offset=pinned_off,
                            nbytes=len(blob),
                        )
                    )
                    pinned_off += len(blob)
                else:
                    tf_mmap.write(blob)
                    mmap_metas.append(
                        TensorMeta(
                            name=name,
                            dtype=dtype,
                            tier=tier,
                            layer_id=layer_id,
                            expert_id=expert_id,
                            ndims=int(arr.ndim),
                            block_size=bsz,
                            shape=shape,
                            data_crc32=crc,
                            region_offset=mmap_off,
                            nbytes=len(blob),
                        )
                    )
                    mmap_off += len(blob)

            tf_pinned.flush()
            tf_mmap.flush()
        except Exception:
            tf_pinned.close()
            tf_mmap.close()
            os.unlink(pinned_tmp)
            os.unlink(mmap_tmp)
            raise

    all_metas = pinned_metas + mmap_metas
    n_tensors = len(all_metas)

    dir_offset = Q4BIN_HEADER_SIZE
    dir_bytes_len = n_tensors * Q4BIN_ENTRY_SIZE
    pinned_region_offset = align_up(dir_offset + dir_bytes_len, Q4BIN_PAGE_ALIGN)
    pinned_region_bytes = pinned_off
    mmap_region_offset = align_up(pinned_region_offset + pinned_region_bytes, Q4BIN_PAGE_ALIGN)
    mmap_region_bytes = mmap_off
    file_total_bytes = mmap_region_offset + mmap_region_bytes

    # Patch absolute file offsets & serialize tensor directory
    dir_chunks: List[bytes] = []
    for m in all_metas:
        m.file_offset = (
            pinned_region_offset + m.region_offset
            if m.tier == TIER_PINNED_RPCMEM
            else mmap_region_offset + m.region_offset
        )
        assert m.file_offset % Q4BIN_HVX_ALIGN == 0
        name_b = m.name.encode("utf-8").ljust(64, b"\x00")
        dir_chunks.append(
            struct.pack(
                ENTRY_FMT,
                name_b,
                m.dtype,
                m.tier,
                m.layer_id,
                m.expert_id,
                m.ndims,
                m.block_size,
                m.shape[0],
                m.shape[1],
                m.shape[2],
                m.shape[3],
                m.data_crc32,
                m.file_offset,
                m.region_offset,
                m.nbytes,
            )
        )
    dir_blob = b"".join(dir_chunks)
    dir_crc = crc32_u32(dir_blob)

    def build_header(hdr_crc: int) -> bytes:
        return struct.pack(
            HEADER_FMT,
            Q4BIN_MAGIC,
            Q4BIN_VERSION,
            Q4BIN_HEADER_SIZE,
            hdr_crc,
            dir_crc,
            cfg["n_layers"],
            cfg["n_deltanet_layers"],
            cfg["n_gqa_layers"],
            cfg["hidden_size"],
            cfg["moe_intermediate_size"],
            cfg["shared_intermediate_size"],
            cfg["n_routed_experts"],
            cfg["n_active_experts"],
            cfg["n_heads"],
            cfg["n_kv_heads"],
            cfg["head_dim"],
            cfg["vocab_size"],
            cfg["engram_layer_idx"],
            cfg["engram_rows"],
            cfg["engram_dim"],
            cfg["max_ctx_len"],
            cfg["layer_type_mask"],
            n_tensors,
            cfg["flags"],
            dir_offset,
            pinned_region_offset,
            pinned_region_bytes,
            mmap_region_offset,
            mmap_region_bytes,
            file_total_bytes,
            int(cfg.get("n_hc_streams", 1)),
            int(cfg.get("hc_lowrank", 0)),
            int(cfg.get("linear_k_heads", cfg["n_heads"])),
            int(cfg.get("linear_v_heads", cfg["n_heads"])),
            int(cfg.get("linear_k_dim", cfg["head_dim"] // 2)),
            int(cfg.get("linear_v_dim", cfg["head_dim"] // 2)),
            int(cfg.get("rot_dim", cfg["head_dim"])),
            float(cfg.get("rope_theta", 1000000.0)),
            int(cfg.get("ple_n_shards", 0)),
            b"\x00" * 68,
        )

    hdr_crc = crc32_u32(build_header(0))
    header_blob = build_header(hdr_crc)

    # Assemble final .q4bin file
    try:
        with open(out_path, "wb") as fout:
            fout.write(header_blob)
            fout.write(dir_blob)
            fout.write(b"\x00" * (pinned_region_offset - fout.tell()))

            with open(pinned_tmp, "rb") as fp:
                while chunk := fp.read(4 * 1024 * 1024):
                    fout.write(chunk)

            fout.write(b"\x00" * (mmap_region_offset - fout.tell()))

            with open(mmap_tmp, "rb") as fm:
                while chunk := fm.read(4 * 1024 * 1024):
                    fout.write(chunk)

            assert fout.tell() == file_total_bytes
    finally:
        os.unlink(pinned_tmp)
        os.unlink(mmap_tmp)

    dt = time.perf_counter() - t0
    total_elems = sum(dtype_elems.values())
    total_data_b = pinned_region_bytes + mmap_region_bytes
    avg_bpw = (total_data_b * 8.0 / total_elems) if total_elems else 0.0

    print("=================================================================")
    print(f"[pack] Wrote {out_path} ({file_total_bytes / (1024 * 1024):.2f} MB) in {dt:.2f}s")
    print(f"[pack] Tensors: {n_tensors} | Avg bpw: {avg_bpw:.2f} | hdr_crc=0x{hdr_crc:08x} dir_crc=0x{dir_crc:08x}")
    print(f"[pack] Regions: pinned=0x{pinned_region_offset:x} ({pinned_region_bytes / (1024 * 1024):.2f} MB) | "
          f"mmap=0x{mmap_region_offset:x} ({mmap_region_bytes / (1024 * 1024):.2f} MB)")
    for d, name in DTYPE_NAMES.items():
        if dtype_bytes[d] > 0:
            bpw = dtype_bytes[d] * 8.0 / max(1, dtype_elems[d])
            print(f"[pack]   DType {name:6s}: {dtype_bytes[d] / (1024 * 1024):7.2f} MB | {bpw:4.2f} bpw | min SNR={dtype_min_snr[d]:5.1f} dB")
    for t, name in TIER_NAMES.items():
        if tier_bytes[t] > 0:
            print(f"[pack]   Tier  {name:15s}: {tier_bytes[t] / (1024 * 1024):7.2f} MB")
    print("=================================================================")


def main() -> int:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B mixed-precision .q4bin weight packer")
    ap.add_argument("--synthetic", action="store_true", help="Generate deterministic 4-layer hybrid test .q4bin")
    ap.add_argument("--input", type=str, default=None, help="Path to local Hugging Face safetensors directory")
    ap.add_argument("--stream-hf", type=str, default=None, help="HF repo ID to stream 1 shard at a time (e.g. OBLITERATUS/Qwen4-35B-A3B-OBLITERATED)")
    ap.add_argument("--dry-run-hf", type=str, default=None, help="Inspect HF repo config/index/tiers without downloading shards")
    ap.add_argument("--out", type=str, default="build/weights.q4bin", help="Output .q4bin path")
    ap.add_argument("--imatrix", type=str, default=None, help="Optional importance matrix (.npz or .json)")
    ap.add_argument("--hot-experts", type=int, default=64, help="Number of hot routed experts/layer pinned in rpcmem")
    args = ap.parse_args()

    if args.dry_run_hf:
        return run_dry_run_hf(args.dry_run_hf, hot_experts=args.hot_experts)

    if not args.synthetic and not args.input and not args.stream_hf:
        ap.error("Specify --synthetic, --input <dir>, --stream-hf <repo-id>, or --dry-run-hf <repo-id>")

    imatrix_map = load_imatrix(args.imatrix)
    if args.stream_hf:
        pack_stream_hf_direct(args.stream_hf, args.out, hot_experts=args.hot_experts, imatrix_map=imatrix_map)
        return 0

    if args.synthetic:
        cfg, it = synthetic_model_spec()
    else:
        cfg, it = hf_safetensors_spec(args.input, hot_experts=args.hot_experts)

    pack_to_q4bin(args.out, cfg, it, imatrix_map)
    return 0


if __name__ == "__main__":
    sys.exit(main())
