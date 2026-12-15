# qwen4-npu-engine

A zero-framework C11 + Hexagon v79 HVX inference engine and technical benchmark study for running a **35B-parameter hybrid MoE + Gated DeltaNet + Hyper-Connections model** (`Qwen4-35B-A3B`, 40 layers, 256 experts / 8 active, 248K vocabulary) natively on a **Qualcomm Snapdragon 8 Elite (Hexagon v79 cDSP)** inside an unrooted **12 GB Android 15 smartphone** (`2.86 GiB` pinned `DMA-BUF` + UFS 4.0 expert streaming).

> **Note on Proprietary Dependencies:** This repository contains **zero** proprietary Qualcomm Hexagon SDK headers, libraries, `qaic` binaries, Android NDK binaries, or model weights. You must obtain and accept the upstream licenses for the Qualcomm Hexagon SDK, Android NDK, and Hugging Face model checkpoints separately (see [Prerequisites & Licensing](#prerequisites--licensing)).

---

## Architecture Overview

- **Target Hardware:** Snapdragon 8 Elite (Hexagon v79 cDSP with `6 × 128-byte` HVX units, `8192 KB` single-page VTCM, `2112 MHz` `TURBO_L5` corner, 8-core Oryon CPU, 12 GB LPDDR5X, UFS 4.0).
- **Zero-Framework Runtime:** Pure C11 ARM64 host (`host/`) + Hexagon v79 HVX skeleton (`dsp/`) communicating via Qualcomm FastRPC Unsigned PD (`DSPRPC_CONTROL_UNSIGNED_MODULE`) over a single persistent 4 KB uncached `rpcmem` doorbell page.
- **Memory-Tier Partitioning (`2.86 GiB` `DMA-BUF`):**
  - **Static Pinned `rpcmem` Slabs (`2,543.5 MB`):** `embed_tokens`, `lm_head` (`Q6_K`), and dense attention/Hyper-Connection/shared-expert layers `0..19` statically mapped onto the cDSP SMMU (`remote_mem_map`).
  - **4-Bit Quantized GQA KV Cache + DeltaNet State Spill (`180.0 MB`):** Supports up to 8K–16K context with constant $O(1)$ recurrent state memory across the 30 Gated DeltaNet layers.
  - **Zero-Copy Staging Ring (`2 × 64 MB = 128 MB`):** Permanently SMMU-mapped ring partitioned into `8 × 16 MB` sub-windows for pipelined async next-layer dense prefetch (`layers 20..39`) and Stage 2 routed-expert staging (`28.45 GB` cold experts + 128-shard Layer-1 PLE 3-gram table streamed from UFS 4.0).
- **OpenAI-Compatible Server:** Zero-dependency POSIX HTTP/1.1 + chunked SSE server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions` with `<think>` reasoning separation, `enable_thinking` / `thinking_budget`, and `<tool_call>` JSON parsing).

---

## Empirical Performance Progression (Galaxy S25 Ultra, 12 GB RAM)

Measured on the full 40-layer Qwen4-35B-A3B checkpoint (`31,742` tensors, `33.77 GiB` `.q4bin`, 128-token streaming decode, `prompt=42`, `temp=0.2, top_p=0.9, rep=1.08, enable_thinking=false`):

| Stage / Milestone | Sustained `M=1` Decode | TTFT (42 tok) | `layers 0..39` | `lm_head` | `pread` | `rpc + L2 inv` | `DMA-BUF` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial coherent HVX baseline | `0.23 tok/s` | — | `2889.6 ms` | `529.3 ms` | `890.6 ms` | — | `3.15 GiB` |
| DCVS v3 + HVX `vrmpy` + batched Stage 2 + PLE | `1.00 tok/s` | `38.9 s` | `785.0 ms` | `144.9 ms` | `130.2 ms` | `25.2 ms` | `2.86 GiB` |
| Pure-HVX `Q6_K` (`24 GB/s` bus proof) | `1.17 tok/s` | `34.62 s` | `730.0 ms` | `17.3 ms` | `110.0 ms` | `26.0 ms` | `2.86 GiB` |
| Pure-HVX `Q2_MIX bs=64` + `Q4_0 cols=512` | `1.98 tok/s` | `20.77 s` | `332.0 ms` | `17.6 ms` | `95.4 ms` | `60.5 ms` | `2.86 GiB` |
| Pure-HVX `GQA_Q4` + zero scalar fallbacks | `2.25 tok/s` | `20.31 s` | `270.2 ms` | `17.6 ms` | `130.2 ms` | `26.2 ms` | `2.86 GiB` |
| `TURBO_L5` (`2112 MHz`) + Oryon Prime pinning + parallel L2 inv | `2.33 tok/s` | `18.68 s` | `253.6 ms` | `20.0 ms` | `107.3 ms` | `48.0 ms` | `2.86 GiB` |
| **Persistent Single-Invoke cDSP Doorbell Queue** | **`2.57 tok/s`** | **`18.60 s`** | **`252.2 ms`** | **`20.0 ms`** | **`98.5 ms`** | **`18.1 ms`** | **`2.86 GiB`** |

**Current `M=1` Per-Token Breakdown (`388.8 ms/tok` = `2.57 tok/s`, `fallbacks = 0`, `nsphvx-0 = 52.3°C`):**
- `layers 0..39`: **`252.2 ms`** (`hc=61.6 ms`, `attn=91.6 ms [dn_p=28.1, dn_s=17.9, gqa=40.1]`, `moe_sh=20.5 ms`, `moe_rt=77.4 ms`)
- `pread` (UFS 4.0 + Linux page cache): **`98.5 ms`** (`~377 MB/tok` routed experts + deferred dense)
- `lm_head` (`248,077 × 2,048` `Q6_K`, `416 MB`): **`20.0 ms`** (`15.9 ms` cool = `26.2 GB/s` effective LPDDR5X bandwidth)
- `rpc + L2 inv` (1 FastRPC invoke/tok + 6-thread `qurt_mem_cache_clean`): **`18.1 ms`**

### Key Systems Findings
1. **cDSP LPDDR5X Bandwidth & `TURBO_L5` (`2112 MHz`):** Vectorizing `Q6_K` (`lm_head`) proved **`24–26 GB/s`** sustained LPDDR5X bandwidth from Unsigned PD HVX. Voting `HAP_DCVS_VCORNER_TURBO_L5` (`corner=11`) with `dcvs_enable=FALSE`, `sleep_disable=HAP_DCVS_LPM_LEVEL1`, and `dcvs_v3.latency=10` µs (note: `latency=1` is rejected on Unsigned PD) lifted cDSP clock from `1939 MHz` to `2112 MHz` (`-20.3 ms/tok` on layers).
2. **SMMU Zero-Copy Coherency:** Passing a statically `remote_mem_map`-ped staging ring via raw `uint64` bypasses FastRPC buffer invalidation. Even when rotating across `8 × 16 MB` non-overlapping windows (`~64 MB` between reuses), Hexagon's L2/system cache retains stale lines; explicit `qurt_mem_cache_clean(..., QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE)` is mandatory for bit-exact outputs.
3. **Android `lmkd` Watermark & Page Cache vs `O_DIRECT`:** Pinning `> 3.5 GiB` `DMA-BUF` breaches the cDSP SMMU aperture (`0x80000600`) and triggers `lmkd` OOM kills on 12 GB devices. Capping `DMA-BUF` at **`2.86 GiB`** leaves `~3.0–3.8 GiB` free RAM for Linux's page cache, which caches ~55% of hot routed experts (`98.5 ms/tok` buffered vs `217.3 ms` with `POSIX_FADV_DONTNEED` and `228.9 ms` with `O_DIRECT`).
4. **Oryon Prime Core Pinning:** Without affinity hints, Android parked all 13 threads on `cpu0/1/4/5` (`3.53 GHz`) while leaving `cpu6/7` (`4.47 GHz`) idle. Pinning the doorbell RPC + async prefetch threads to `{6, 7}` and spreading `Q4_IO_WORKERS` across `{0..7}` eliminated migration jitter.
5. **MoE Union-Routing Roofline on Speculative Decoding:** Native 1-layer `mtp.*` (`mtp.q4bin`, `28.76 MB` pinned dense + `240 MB` cold experts) drafts in **`34.4 ms/token`**, but `M=3` verification over 256 experts union-routes ~19 unique experts (`2.10×` UFS `pread` + `3.07×` HVX compute = `1065 ms/round`), making single-token `M=1` doorbell (`2.57 tok/s`) faster than naive `M=3` verification (`1.19 tok/s`).

---

## Prerequisites & Licensing

Before building, install the following external toolchains and accept their respective licenses:

1. **Qualcomm Hexagon SDK (6.x, tested with `6.7.0.1`)**
   - Download via [Qualcomm Package Manager (QPM)](https://qpm.qualcomm.com/) / [Qualcomm Developer Portal](https://developer.qualcomm.com/) (requires accepting the Qualcomm Hexagon SDK License Agreement).
   - Provides `qaic.exe`, `hexagon-clang.exe` (`-mv79 -mhvx -mhvx-length=128B`), and the FastRPC/QuRT/HAP headers (`HAP_power.h`, `qurt.h`, `remote.h`, `rpcmem.h`, `AEEStdDef.h`).
   - Set environment variable:
     ```bat
     set HEXAGON_SDK_ROOT=C:\path\to\Hexagon_SDK\6.7.0.1
     ```
2. **Android NDK (r27+, tested with `27.1.12297006`, API 35)**
   - Download via Android Studio SDK Manager or [Google Android NDK Downloads](https://developer.android.com/ndk/downloads) (Apache 2.0 / NDK license).
   - Set environment variable:
     ```bat
     set ANDROID_NDK_HOME=C:\path\to\Android\Sdk\ndk\27.1.12297006
     ```
3. **Android Platform Tools (`adb`) & Python 3.10+**
   - Ensure `adb` is on `PATH` and USB/Wireless Debugging is enabled on your Snapdragon 8 Elite device.
   - Python packages for weight packing & verification: `pip install numpy safetensors torch huggingface_hub hf_transfer`.
4. **Qwen4-35B-A3B Model Weights (Optional for real inference)**
   - Obtain a Qwen4-35B-A3B safetensors checkpoint from [Hugging Face](https://huggingface.co/) in accordance with the upstream Qwen / model checkpoint license.
   - You can also run end-to-end verification without downloading 70 GB of weights using `--synthetic` mode.

---

## Build, Verification & Usage

### 1. HVX Kernel Parity Audit (21/21 Bit-Exact Checks)
Build and deploy the host binary (`qwen4_host`) and cDSP skeleton (`libqwen4_dsp_skel.so`), then run the on-device scalar-vs-HVX parity audit covering `Q4_0`, `Q2_MIX` (`bs=32` & `bs=64`), `Q6_K`, `FP16`, `RMSNorm+1`, asymmetric `Gated DeltaNet`, `GQA_Q4`, and `M=4` vs `4×M=1` batched kernels:

```bat
scripts\m4_serve.bat --test
adb shell "cd /data/local/tmp/qwen4_engine && DSP_LIBRARY_PATH=/data/local/tmp/qwen4_engine ./qwen4_host --parity-audit"
```
Expected result: **21/21 `[PASS]`** with `cos=1.000000` (and `max_err=0.000000e+00` on all `M=4` vs `4×M=1` checks).

### 2. Pack Model Weights (`.q4bin`)
- **Synthetic 4-layer test model (fast end-to-end verification):**
  ```bat
  scripts\m2_pack.bat
  ```
- **Real Hugging Face checkpoint (streaming 1 shard at a time, < 5 GB peak temp disk):**
  ```bat
  python tools\pack_weights.py --dry-run-hf <org/qwen4-35b-a3b-repo>
  scripts\m2_pack.bat <org/qwen4-35b-a3b-repo>
  ```
- **Optional standalone 1-layer MTP drafter (`mtp.q4bin`):**
  ```bat
  python tools\pack_mtp.py
  adb push build\mtp.q4bin /data/local/tmp/qwen4_engine/mtp.q4bin
  ```

### 3. Launch Server & Query OpenAI-Compatible API
Start the detached server on the device and forward port `8080`:
```bat
adb forward tcp:8080 tcp:8080
adb shell "cd /data/local/tmp/qwen4_engine && setsid env DSP_LIBRARY_PATH=/data/local/tmp/qwen4_engine ./qwen4_host --model weights.q4bin --serve </dev/null >live_server.log 2>&1 &"
```
Check health and run a streaming completion:
```bash
curl http://127.0.0.1:8080/health

curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Explain how FastRPC works on Snapdragon in two sentences."}],
    "max_tokens": 128,
    "temperature": 0.2,
    "top_p": 0.9,
    "repetition_penalty": 1.08,
    "enable_thinking": false,
    "stream": true
  }'
```

Optional runtime environment variables on the device:
- `Q4_USE_ODIRECT=1`: Bypass Linux page cache for cold expert reads (`0` direct reclaim; slower than buffered on repeated experts).
- `Q4_DONTNEED_COLD=1`: Call `madvise`/`posix_fadvise(DONTNEED)` immediately after staging cold experts.
- `Q4_LRU_CACHE_MB=<N>`: Enable optional user-space `malloc` LRU cache (default `0`, relying on Linux page cache).
- `Q4_MTP_K=<1..3>`: Draft horizon when `"speculative": true` is requested with `mtp.q4bin` present.

---

## Repository Layout

```text
dsp/
  qwen4_dsp.idl        # FastRPC IDL interface (caps, init, doorbell, batch, MTP, parity)
  qwen4_dsp_imp.c      # Hexagon v79 cDSP skeleton, 8 MB VTCM allocator, 6-thread HVX pool
  hvx_gemv.c           # 1024-bit HVX GEMV/GEMM kernels (Q4_0, Q2_MIX, Q6_K, FP16, M=1..4)
  hvx_deltanet.c       # HVX RMSNorm, RoPE, SwiGLU, MoE router, Gated DeltaNet & GQA_Q4
  hvx_kernels.h        # Shared cDSP kernel prototypes
host/
  main.c               # CLI entry point (--serve, --parity-audit, --verify-model, --bench-tokens)
  fastrpc_bridge.c/h   # Dynamic libcdsprpc.so loader, Unsigned PD, rpcmem & SMMU mapping
  model_loader.c/h     # .q4bin parser, CRC32 verifier, slab budget & UFS mmap manager
  forward.c/h          # Persistent doorbell queue, async prefetch, 8-worker pread pool, PLE/MTP
  tokenizer.c/h        # Zero-dependency HF tokenizer.json BPE + Qwen4 ChatML/tool parser
  http_server.c/h      # POSIX HTTP/1.1 + chunked SSE server & sampling pipeline
tools/
  pack_weights.py      # Mixed-precision .q4bin packer (synthetic, local, & streaming HF)
  pack_mtp.py          # Standalone 1-layer MTP drafter packer (mtp.q4bin)
  verify_logits.py     # Reference forward-pass exporter & cosine/top-k verifier
  qwen4_launcher.pyw   # Optional dark-mode tkinter desktop controller for USB/Wireless ADB
scripts/
  m1_run.bat           # Milestone 1: HVX probe build & run
  m2_pack.bat          # Milestone 2: Weight packing & on-device loader verification
  m3_run.bat           # Milestone 3: End-to-end logit verification & benchmark
  m4_serve.bat         # Milestone 4: Full build, parser self-test & HTTP/SSE server
```

## License
This project's source code is released under the [Apache License 2.0](LICENSE). Third-party toolchains (Qualcomm Hexagon SDK, Android NDK) and model weights are governed by their own respective licenses.
