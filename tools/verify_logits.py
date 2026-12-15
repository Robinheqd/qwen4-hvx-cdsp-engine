#!/usr/bin/env python3
"""
tools/verify_logits.py - PyTorch FP16 & dequantized .q4bin reference verifier
for Milestone 3 Hexagon v79 cDSP forward pass.

Modes:
  --export-ref --q4bin build\\weights.q4bin --out build\\ref_logits.bin
  --compare build\\ref_logits.bin build\\dsp_logits.bin
"""

from __future__ import annotations

import argparse
import math
import os
import struct
import sys
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_weights import (
    DTYPE_FP16,
    DTYPE_Q2_MIX,
    DTYPE_Q4_0,
    DTYPE_Q6_K,
    ENTRY_FMT,
    HEADER_FMT,
    Q4BIN_ENTRY_SIZE,
    Q4BIN_HEADER_SIZE,
    Q4BIN_HVX_ALIGN,
    align_up,
    synthetic_model_spec,
)

PROMPT_TOKENS = [1, 42, 137, 512]


# -----------------------------------------------------------------------------
# Dequantizers matching dsp/hvx_gemv.c & tools/pack_weights.py byte-for-byte
# -----------------------------------------------------------------------------
def dequant_fp16(blob: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    n = int(np.prod(shape))
    arr = np.frombuffer(blob[: n * 2], dtype=np.float16).astype(np.float32)
    return arr.reshape(shape)


def dequant_q4_0(blob: bytes, rows: int, cols: int) -> np.ndarray:
    k_pad = align_up(cols, 256)
    q_stride = k_pad // 2
    s_stride = k_pad // 32
    plane_q_sz = align_up(rows * q_stride, Q4BIN_HVX_ALIGN)

    q_bytes = np.frombuffer(blob[: rows * q_stride], dtype=np.uint8).reshape(rows, q_stride)
    scales = np.frombuffer(
        blob[plane_q_sz : plane_q_sz + rows * s_stride * 2], dtype=np.float16
    ).astype(np.float32).reshape(rows, s_stride)

    q_u8 = np.empty((rows, k_pad), dtype=np.uint8)
    q_u8[:, 0::2] = q_bytes & 0x0F
    q_u8[:, 1::2] = (q_bytes >> 4) & 0x0F
    q_signed = q_u8.astype(np.float32) - 8.0
    out = (q_signed.reshape(rows, s_stride, 32) * scales[..., None]).reshape(rows, k_pad)
    return out[:, :cols]


def dequant_q2_mix(blob: bytes, rows: int, cols: int, block_size: int) -> np.ndarray:
    k_pad = align_up(cols, 512)
    q_stride = k_pad // 4
    n_grp = k_pad // block_size
    plane_q_sz = align_up(rows * q_stride, Q4BIN_HVX_ALIGN)

    q_bytes = np.frombuffer(blob[: rows * q_stride], dtype=np.uint8).reshape(rows, q_stride)
    sz = np.frombuffer(
        blob[plane_q_sz : plane_q_sz + rows * n_grp * 4], dtype=np.float16
    ).astype(np.float32).reshape(rows, n_grp, 2)

    q_u8 = np.empty((rows, k_pad), dtype=np.uint8)
    q_u8[:, 0::4] = q_bytes & 0x03
    q_u8[:, 1::4] = (q_bytes >> 2) & 0x03
    q_u8[:, 2::4] = (q_bytes >> 4) & 0x03
    q_u8[:, 3::4] = (q_bytes >> 6) & 0x03

    out = (q_u8.astype(np.float32).reshape(rows, n_grp, block_size) * sz[..., 0:1] + sz[..., 1:2]).reshape(rows, k_pad)
    return out[:, :cols]


def dequant_q6_k(blob: bytes, rows: int, cols: int) -> np.ndarray:
    k_pad = align_up(cols, 256)
    ql_stride = k_pad // 2
    qh_stride = k_pad // 4
    sc_stride = k_pad // 16
    d_stride = k_pad // 256

    p_ql = align_up(rows * ql_stride, Q4BIN_HVX_ALIGN)
    p_qh = align_up(rows * qh_stride, Q4BIN_HVX_ALIGN)
    p_sc = align_up(rows * sc_stride, Q4BIN_HVX_ALIGN)

    ql = np.frombuffer(blob[: rows * ql_stride], dtype=np.uint8).reshape(rows, ql_stride)
    qh = np.frombuffer(blob[p_ql : p_ql + rows * qh_stride], dtype=np.uint8).reshape(rows, qh_stride)
    sc = np.frombuffer(blob[p_ql + p_qh : p_ql + p_qh + rows * sc_stride], dtype=np.int8).astype(np.float32).reshape(rows, k_pad // 256, 16)
    d = np.frombuffer(blob[p_ql + p_qh + p_sc : p_ql + p_qh + p_sc + rows * d_stride * 2], dtype=np.float16).astype(np.float32).reshape(rows, d_stride, 1)

    ql_u8 = np.empty((rows, k_pad), dtype=np.uint8)
    ql_u8[:, 0::2] = ql & 0x0F
    ql_u8[:, 1::2] = (ql >> 4) & 0x0F

    qh_u8 = np.empty((rows, k_pad), dtype=np.uint8)
    qh_u8[:, 0::4] = qh & 0x03
    qh_u8[:, 1::4] = (qh >> 2) & 0x03
    qh_u8[:, 2::4] = (qh >> 4) & 0x03
    qh_u8[:, 3::4] = (qh >> 6) & 0x03

    q_signed = (ql_u8 | (qh_u8 << 4)).astype(np.float32) - 32.0
    eff_sc = (sc * d)[..., None]  # [rows, n_sb, 16, 1]
    out = (q_signed.reshape(rows, k_pad // 256, 16, 16) * eff_sc).reshape(rows, k_pad)
    return out[:, :cols]


def load_dequantized_q4bin(q4bin_path: str) -> Tuple[dict, Dict[str, torch.Tensor]]:
    with open(q4bin_path, "rb") as f:
        hdr_raw = f.read(Q4BIN_HEADER_SIZE)
        unpacked = struct.unpack(HEADER_FMT, hdr_raw)
        cfg = {
            "n_layers": unpacked[5],
            "n_deltanet_layers": unpacked[6],
            "n_gqa_layers": unpacked[7],
            "hidden_size": unpacked[8],
            "moe_intermediate_size": unpacked[9],
            "shared_intermediate_size": unpacked[10],
            "n_routed_experts": unpacked[11],
            "n_active_experts": unpacked[12],
            "n_heads": unpacked[13],
            "n_kv_heads": unpacked[14],
            "head_dim": unpacked[15],
            "vocab_size": unpacked[16],
            "engram_layer_idx": unpacked[17],
            "engram_rows": unpacked[18],
            "engram_dim": unpacked[19],
            "max_ctx_len": unpacked[20],
            "layer_type_mask": unpacked[21],
            "n_tensors": unpacked[22],
        }

        f.seek(unpacked[24])  # dir_offset
        dir_raw = f.read(cfg["n_tensors"] * Q4BIN_ENTRY_SIZE)
        tensors: Dict[str, torch.Tensor] = {}

        for i in range(cfg["n_tensors"]):
            e = struct.unpack(ENTRY_FMT, dir_raw[i * Q4BIN_ENTRY_SIZE : (i + 1) * Q4BIN_ENTRY_SIZE])
            name = e[0].split(b"\x00", 1)[0].decode("utf-8")
            dtype, _tier, _lid, _eid, ndims, bsz = e[1], e[2], e[3], e[4], e[5], e[6]
            shape = tuple(e[7 + k] for k in range(ndims))
            file_off, nbytes = e[12], e[14]

            f.seek(file_off)
            blob = f.read(nbytes)
            if dtype == DTYPE_FP16:
                arr = dequant_fp16(blob, shape)
            elif dtype == DTYPE_Q4_0:
                arr = dequant_q4_0(blob, shape[0], shape[1])
            elif dtype == DTYPE_Q2_MIX:
                arr = dequant_q2_mix(blob, shape[0], shape[1], bsz)
            elif dtype == DTYPE_Q6_K:
                arr = dequant_q6_k(blob, shape[0], shape[1])
            else:
                raise ValueError(f"Unsupported dtype {dtype}")
            tensors[name] = torch.from_numpy(arr.copy())

    return cfg, tensors


# -----------------------------------------------------------------------------
# Exact PyTorch Reference Forward Pass (matches dsp/qwen4_dsp_imp.c)
# -----------------------------------------------------------------------------
def rmsnorm_pt(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(torch.mean(x * x) + eps) * w


def rope_apply_pt(vec: torch.Tensor, n_heads: int, head_dim: int, pos: int, theta: float = 1000000.0) -> torch.Tensor:
    v = vec.view(n_heads, head_dim).clone()
    half = head_dim // 2
    idx = torch.arange(half, dtype=torch.float32)
    freqs = 1.0 / (theta ** (2.0 * idx / float(head_dim)))
    angles = float(pos) * freqs
    c = torch.cos(angles)
    s = torch.sin(angles)
    x0 = v[:, :half]
    x1 = v[:, half:]
    out = torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1)
    return out.view(-1)


def run_reference_forward(cfg: dict, W: Dict[str, torch.Tensor], tokens: list[int]) -> np.ndarray:
    h = cfg["hidden_size"]
    nh = cfg["n_heads"]
    nkv = cfg["n_kv_heads"]
    hd = cfg["head_dim"]
    dk = hd // 2
    dv = hd // 2
    nl = cfg["n_layers"]
    top_k = cfg["n_active_experts"]

    conv_states: Dict[int, torch.Tensor] = {}
    rec_states: Dict[int, torch.Tensor] = {}
    kv_k: Dict[int, list[torch.Tensor]] = {}
    kv_v: Dict[int, list[torch.Tensor]] = {}

    for l in range(nl):
        if (cfg["layer_type_mask"] >> l) & 1:
            kv_k[l] = []
            kv_v[l] = []
        else:
            conv_states[l] = torch.zeros((h, 4), dtype=torch.float32)
            rec_states[l] = torch.zeros((nh, dk, dv), dtype=torch.float32)

    all_logits = []
    for pos, tok in enumerate(tokens):
        x = W["model.embed_tokens.weight"][tok].clone()

        for l in range(nl):
            p = f"model.layers.{l}"
            xn = rmsnorm_pt(x, W[f"{p}.input_layernorm.weight"])

            if (cfg["layer_type_mask"] >> l) & 1:
                # Sparse GQA Attention
                q = F.linear(xn, W[f"{p}.self_attn.q_proj.weight"])
                k = F.linear(xn, W[f"{p}.self_attn.k_proj.weight"])
                v = F.linear(xn, W[f"{p}.self_attn.v_proj.weight"])

                q = rope_apply_pt(q, nh, hd, pos)
                k = rope_apply_pt(k, nkv, hd, pos)
                kv_k[l].append(k.view(nkv, hd))
                kv_v[l].append(v.view(nkv, hd))

                K_cat = torch.stack(kv_k[l], dim=0)  # [T, nkv, hd]
                V_cat = torch.stack(kv_v[l], dim=0)  # [T, nkv, hd]
                qh = q.view(nh, hd)
                group = nh // nkv
                attn_o = torch.zeros((nh, hd), dtype=torch.float32)
                scale = 1.0 / math.sqrt(hd)
                for hi in range(nh):
                    kvh = hi // group
                    scores = torch.matmul(K_cat[:, kvh, :], qh[hi]) * scale
                    probs = torch.softmax(scores, dim=0)
                    attn_o[hi] = torch.matmul(probs, V_cat[:, kvh, :])
                out = F.linear(attn_o.view(-1), W[f"{p}.self_attn.o_proj.weight"])
            else:
                # Gated DeltaNet
                qkvz = F.linear(xn, W[f"{p}.linear_attn.in_proj_qkvz.weight"])
                ba = F.linear(xn, W[f"{p}.linear_attn.in_proj_ba.weight"])
                cw = W[f"{p}.linear_attn.conv1d.weight"]
                a_log = W[f"{p}.linear_attn.A_log"]
                dt_bias = W[f"{p}.linear_attn.dt_bias"]

                cs = conv_states[l]
                cs[:, :3] = cs[:, 1:].clone()
                cs[:, 3] = qkvz[:h]
                u = F.silu(torch.sum(cs * cw, dim=-1))

                attn_o = torch.zeros((h,), dtype=torch.float32)
                S = rec_states[l]
                for hi in range(nh):
                    base = hi * hd
                    uh = u[base : base + hd]
                    q_h = uh[:dk] / torch.sqrt(torch.sum(uh[:dk] ** 2) + 1e-6)
                    k_h = uh[dk:] / torch.sqrt(torch.sum(uh[dk:] ** 2) + 1e-6)
                    v_h = qkvz[h + base : h + base + dv]
                    z_h = qkvz[h + base + dv : h + base + hd]

                    beta_h = torch.sigmoid(ba[2 * hi])
                    alpha_h = torch.exp(-torch.exp(a_log[hi]) * F.softplus(ba[2 * hi + 1] + dt_bias[hi]))

                    v_pred = torch.matmul(S[hi].t(), k_h)
                    delta = beta_h * (v_h - v_pred)
                    S[hi] = alpha_h * S[hi] + torch.outer(k_h, delta)
                    o_h = torch.matmul(S[hi].t(), q_h)

                    gz = F.silu(z_h)
                    attn_o[base : base + dv] = o_h * gz
                    attn_o[base + dv : base + hd] = v_h * gz

                out = F.linear(attn_o, W[f"{p}.linear_attn.out_proj.weight"])

            x = x + out

            # Layer-2 static Engram residual
            if l == cfg["engram_layer_idx"] and cfg["engram_rows"] > 0:
                row = W[f"{p}.engram.table.weight"][tok % cfg["engram_rows"]]
                x = x + 0.1 * row

            # Shared expert + Top-K MoE
            xn2 = rmsnorm_pt(x, W[f"{p}.post_attention_layernorm.weight"])
            sh_g = F.linear(xn2, W[f"{p}.mlp.shared_expert.gate_proj.weight"])
            sh_u = F.linear(xn2, W[f"{p}.mlp.shared_expert.up_proj.weight"])
            ffn = F.linear(F.silu(sh_g) * sh_u, W[f"{p}.mlp.shared_expert.down_proj.weight"])

            r_logits = F.linear(xn2, W[f"{p}.mlp.gate.weight"])
            probs = torch.softmax(r_logits, dim=-1)
            top_vals, top_idx = torch.topk(probs, k=top_k)
            top_vals = top_vals / torch.sum(top_vals)

            for k_i in range(top_k):
                eid = int(top_idx[k_i].item())
                ew = float(top_vals[k_i].item())
                eg = F.linear(xn2, W[f"{p}.mlp.experts.{eid}.gate_proj.weight"])
                eu = F.linear(xn2, W[f"{p}.mlp.experts.{eid}.up_proj.weight"])
                ed = F.linear(F.silu(eg) * eu, W[f"{p}.mlp.experts.{eid}.down_proj.weight"])
                ffn = ffn + ew * ed

            x = x + ffn

        xf = rmsnorm_pt(x, W["model.norm.weight"])
        logits = F.linear(xf, W["lm_head.weight"])
        all_logits.append(logits.numpy().astype(np.float32))

    return np.stack(all_logits, axis=0)  # [4, vocab_size]


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    return float(np.dot(a64, b64) / denom) if denom > 0.0 else 0.0


def cmd_export_ref(q4bin_path: str, out_path: str) -> int:
    # 1. Dequantized .q4bin PyTorch reference
    cfg, w_deq = load_dequantized_q4bin(q4bin_path)
    logits_deq = run_reference_forward(cfg, w_deq, PROMPT_TOKENS)

    # 2. Unquantized FP16 synthetic PyTorch reference (same RNG seed as pack_weights.py)
    syn_cfg, syn_iter = synthetic_model_spec()
    w_fp16 = {k: torch.from_numpy(v.astype(np.float16).astype(np.float32)) for k, v in syn_iter}
    logits_fp16 = run_reference_forward(syn_cfg, w_fp16, PROMPT_TOKENS)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    # Binary format: [magic "Q4RF" | n_steps u32 | vocab u32 | logits_fp16 | logits_deq]
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sII", b"Q4RF", len(PROMPT_TOKENS), cfg["vocab_size"]))
        f.write(logits_fp16.tobytes())
        f.write(logits_deq.tobytes())

    print(f"[ref] Exported PyTorch FP16 + dequantized reference logits to {out_path} ({len(PROMPT_TOKENS)} x {cfg['vocab_size']})")
    for s in range(len(PROMPT_TOKENS)):
        cs = cosine_sim(logits_fp16[s], logits_deq[s])
        t1_f = int(np.argmax(logits_fp16[s]))
        t1_d = int(np.argmax(logits_deq[s]))
        print(f"[ref]   Step {s}: FP16 vs Deq-q4bin cosine={cs:.6f} | top1(FP16)={t1_f} top1(Deq)={t1_d}")
    return 0


def cmd_compare(ref_path: str, dsp_path: str) -> int:
    with open(ref_path, "rb") as f:
        magic, n_steps, vocab = struct.unpack("<4sII", f.read(12))
        assert magic == b"Q4RF"
        sz = n_steps * vocab * 4
        logits_fp16 = np.frombuffer(f.read(sz), dtype=np.float32).reshape(n_steps, vocab)
        logits_deq = np.frombuffer(f.read(sz), dtype=np.float32).reshape(n_steps, vocab)

    with open(dsp_path, "rb") as f:
        dsp_raw = f.read()
    logits_dsp = np.frombuffer(dsp_raw, dtype=np.float32).reshape(n_steps, vocab)

    print("=================================================================")
    print(" Milestone 3 Logit Verification: Hexagon v79 cDSP vs PyTorch Ref")
    print("=================================================================")
    all_ok = True
    for s in range(n_steps):
        cos_fp16 = cosine_sim(logits_dsp[s], logits_fp16[s])
        cos_deq = cosine_sim(logits_dsp[s], logits_deq[s])
        max_err = float(np.max(np.abs(logits_dsp[s] - logits_deq[s])))

        top1_dsp = int(np.argmax(logits_dsp[s]))
        top1_fp16 = int(np.argmax(logits_fp16[s]))
        top1_deq = int(np.argmax(logits_deq[s]))

        top5_dsp = set(np.argsort(logits_dsp[s])[-5:].tolist())
        top5_deq = set(np.argsort(logits_deq[s])[-5:].tolist())
        top5_overlap = len(top5_dsp & top5_deq)

        step_ok = (cos_deq >= 0.995) and (cos_fp16 >= 0.985) and (top1_dsp == top1_deq)
        if not step_ok:
            all_ok = False

        print(
            f"[cmp] Step {s} (tok={PROMPT_TOKENS[s]:3d}): "
            f"cos(DSP,Deq)={cos_deq:.6f} | cos(DSP,FP16)={cos_fp16:.6f} | max_err={max_err:.5f} | "
            f"top1(DSP={top1_dsp}, Deq={top1_deq}, FP16={top1_fp16}) | top5={top5_overlap}/5 -> "
            f"{'PASS' if step_ok else 'FAIL'}"
        )

    print("=================================================================")
    if not all_ok:
        print("[FAIL] Logit verification did not meet thresholds (cos_fp16 >= 0.985, cos_deq >= 0.995, top1 match).")
        return 1
    print("[PASS] All 4 steps passed cosine similarity & Top-1 agreement!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Milestone 3 PyTorch vs Hexagon v79 cDSP logit verifier")
    ap.add_argument("--export-ref", action="store_true")
    ap.add_argument("--q4bin", type=str, default="build/weights.q4bin")
    ap.add_argument("--out", type=str, default="build/ref_logits.bin")
    ap.add_argument("--compare", nargs=2, metavar=("REF_BIN", "DSP_BIN"))
    args = ap.parse_args()

    if args.export_ref:
        return cmd_export_ref(args.q4bin, args.out)
    if args.compare:
        return cmd_compare(args.compare[0], args.compare[1])
    ap.error("Specify --export-ref or --compare REF_BIN DSP_BIN")
    return 1


if __name__ == "__main__":
    sys.exit(main())
