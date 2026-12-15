#!/usr/bin/env python3
"""
Pack Qwen4-35B-A3B native 1-layer MTP drafter (model-mtp.safetensors) into a
compact standalone mtp.q4bin file (~270 MB: ~28 MB pinned dense + ~242 MB UFS experts).
"""
import os
import struct
import sys
import time
import numpy as np
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pack_weights as pw


def bf16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    u32 = raw_u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def load_st_f32(st, key: str) -> np.ndarray:
    arr = st.get_tensor(key)
    if str(arr.dtype) == "bfloat16" or arr.dtype == np.uint16:
        # safetensors numpy framework returns bfloat16 via ml_dtypes or uint16
        return arr.astype(np.float32)
    return arr.astype(np.float32)


def pack_mtp(src_path: str, out_path: str) -> None:
    t0 = time.time()
    print(f"[mtp] Packing {src_path} -> {out_path}")

    # Collect (canon_name, dtype, tier, bsz, shape, payload_bytes)
    pinned_items = []
    cold_items = []

    with safe_open(src_path, framework="pt") as st:
        keys = sorted(st.keys())
        for k in keys:
            if ".indexer." in k:
                continue  # skip unused sparse indexer
            t = st.get_tensor(k).float().numpy()

            if k == "mtp.layers.0.mlp.experts.gate_up_proj":
                # [256, 1024, 2048] -> 256 gate [512, 2048] + 256 up [512, 2048] in Q2_MIX bs=64
                n_exp = t.shape[0]
                half = t.shape[1] // 2
                for e in range(n_exp):
                    for sub_name, sub_w in (("gate_proj", t[e, :half, :]), ("up_proj", t[e, half:, :])):
                        blob, _ = pw.quantize_q2_mix(sub_w, block_size=64)
                        cname = f"mtp.exp.{e}.{sub_name}"
                        cold_items.append((cname, pw.DTYPE_Q2_MIX, pw.TIER_UFS_MMAP_COLD_EXPERT,
                                           64, list(sub_w.shape), pw.pad_bytes(blob, 128), e))
            elif k == "mtp.layers.0.mlp.experts.down_proj":
                # [256, 2048, 512] -> 256 down [2048, 512] in Q2_MIX bs=64
                n_exp = t.shape[0]
                for e in range(n_exp):
                    sub_w = t[e]
                    blob, _ = pw.quantize_q2_mix(sub_w, block_size=64)
                    cname = f"mtp.exp.{e}.down_proj"
                    cold_items.append((cname, pw.DTYPE_Q2_MIX, pw.TIER_UFS_MMAP_COLD_EXPERT,
                                       64, list(sub_w.shape), pw.pad_bytes(blob, 128), e))
            else:
                # Dense MTP tensors -> pinned rpcmem (~28 MB total)
                # Keep norms, 1D vectors, small gates/injects in FP16; 2D matmuls in Q4_0
                if t.ndim == 1 or t.shape[0] <= 4 or "norm" in k or "shared_expert_gate" in k or "mlp.gate.weight" in k:
                    blob, _ = pw.quantize_fp16(t)
                    dtype, bsz = pw.DTYPE_FP16, 1
                else:
                    blob, _ = pw.quantize_q4_0(t, block_size=32)
                    dtype, bsz = pw.DTYPE_Q4_0, 32
                # Shorten canonical name to fit 63 chars
                cname = k.replace("mtp.layers.0.", "mtp.l0.")
                cname = cname.replace("attn_hyper_connection", "attn_hc")
                cname = cname.replace("mlp_hyper_connection", "mlp_hc")
                cname = cname.replace("hyper_connection_mixer", "hc_mix")
                cname = cname.replace("input_mix_weight_down", "mix_down")
                cname = cname.replace("input_mix_weight_up", "mix_up")
                cname = cname.replace("block_inject_weight", "inject")
                assert len(cname) < 64, f"Name too long ({len(cname)}): {cname}"
                pinned_items.append((cname, dtype, pw.TIER_PINNED_RPCMEM,
                                     bsz, list(t.shape), pw.pad_bytes(blob, 128), 0xFFFFFFFF))

    all_items = pinned_items + cold_items
    n_tensors = len(all_items)
    dir_off = pw.align_up(pw.Q4BIN_HEADER_SIZE, 128)
    dir_bytes = n_tensors * pw.Q4BIN_ENTRY_SIZE
    pinned_off = pw.align_up(dir_off + dir_bytes, 4096)
    pinned_bytes = sum(len(x[5]) for x in pinned_items)
    mmap_off = pw.align_up(pinned_off + pinned_bytes, 4096)
    mmap_bytes = sum(len(x[5]) for x in cold_items)

    entries_raw = bytearray()
    cur_p = 0
    cur_m = 0
    for cname, dtype, tier, bsz, shape, payload, exp_id in all_items:
        nb = len(payload)
        if tier == pw.TIER_PINNED_RPCMEM:
            reg_off = cur_p
            file_off = pinned_off + cur_p
            cur_p += nb
        else:
            reg_off = cur_m
            file_off = mmap_off + cur_m
            cur_m += nb
        sh4 = (shape + [1, 1, 1, 1])[:4]
        name_b = cname.encode("ascii")[:63].ljust(64, b"\x00")
        entries_raw += struct.pack(
            pw.ENTRY_FMT,
            name_b,
            dtype,
            tier,
            0,          # layer_id
            exp_id,
            len(shape),
            bsz,
            sh4[0], sh4[1], sh4[2], sh4[3],
            0,          # crc32 (skip for speed)
            file_off,
            reg_off,
            nb,
        )

    dir_crc = pw.crc32_u32(bytes(entries_raw))
    file_total_bytes = mmap_off + mmap_bytes

    def build_header(hdr_crc: int) -> bytes:
        return struct.pack(
            pw.HEADER_FMT,
            pw.Q4BIN_MAGIC,
            pw.Q4BIN_VERSION,
            pw.Q4BIN_HEADER_SIZE,
            hdr_crc,
            dir_crc,
            1,                  # n_layers
            0,                  # n_deltanet_layers
            1,                  # n_gqa_layers
            2048,               # hidden_size
            512,                # moe_intermediate_size
            512,                # shared_intermediate_size
            256,                # n_routed_experts
            8,                  # n_active_experts
            16,                 # n_heads
            2,                  # n_kv_heads
            256,                # head_dim
            248077,             # vocab_size
            0,                  # engram_layer_idx
            0,                  # engram_rows
            0,                  # engram_dim
            8192,               # max_ctx_len
            0,                  # layer_type_mask
            n_tensors,
            0,                  # flags
            dir_off,
            pinned_off,
            pinned_bytes,
            mmap_off,
            mmap_bytes,
            file_total_bytes,
            4,                  # n_hc_streams
            256,                # hc_lowrank
            16,                 # linear_k_heads
            32,                 # linear_v_heads
            128,                # linear_k_dim
            128,                # linear_v_dim
            64,                 # rot_dim
            10000000.0,         # rope_theta
            0,                  # ple_n_shards
            b"\x00" * 68,
        )

    hdr_crc = pw.crc32_u32(build_header(0))
    hdr = build_header(hdr_crc)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr)
        f.seek(dir_off)
        f.write(entries_raw)
        f.seek(pinned_off)
        for item in pinned_items:
            f.write(item[5])
        f.seek(mmap_off)
        for item in cold_items:
            f.write(item[5])

    total_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[mtp] Done in {time.time()-t0:.1f}s: {n_tensors} tensors | "
          f"pinned={pinned_bytes/(1024*1024):.2f} MB | cold_experts={mmap_bytes/(1024*1024):.2f} MB | "
          f"total={total_mb:.2f} MB")


if __name__ == "__main__":
    pack_mtp("build/tmp_mtp/model-mtp.safetensors", "build/mtp.q4bin")
