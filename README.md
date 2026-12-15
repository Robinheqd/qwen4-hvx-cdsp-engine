# Qwen4-35B-A3B Hexagon v79 HVX cDSP Inference Engine

A native C and Qualcomm Hexagon HVX cDSP inference runtime built from scratch to execute **Qwen4-35B-A3B** (35B total parameters, ~3.5B active per token; hybrid Gated DeltaNet + Grouped-Query Attention + 256-expert MoE + 4-stream Hyper-Connections) directly on an **unrooted Snapdragon 8 Elite** smartphone (Samsung Galaxy S25 Ultra, 12 GB RAM) inside an Unsigned PD `DMA-BUF` ceiling of **2.86 GiB**.

---

## Development Transparency & AI Disclosure

This repository was developed through an **AI-assisted systems engineering workflow**: the author defined the target architecture, hardware constraints, memory budgets, profiling methodology, and acceptance criteria, while AI coding agents generated and iterated on the C, Hexagon HVX intrinsic, IDL, and Python implementation under iterative human review and on-device measurement.

Every kernel and pipeline stage in this repository is verified against an FP32 CPU reference via `--parity-audit` (**21/21 checks passing at `cos = 1.000000`**) and benchmarked directly on physical Snapdragon 8 Elite hardware (`SM8750`). Rather than presenting a turnkey consumer runtime, this project serves as an empirical systems study and architectural blueprint for memory-constrained MoE inference.

---

## Key Empirical Results (Galaxy S25 Ultra, `SM8750`)

128-token streaming decode benchmark (`prompt = 42 tokens`, `gen = 128 tokens`, `temperature = 0.2`, `top_p = 0.9`, `repetition_penalty = 1.08`, `enable_thinking = false`):

| Metric | Multi-RPC `M=1` | **Persistent Doorbell `M=1` (Default)** | Native 1-Layer MTP `K=2` (`M=3` verify) |
| :--- | ---: | ---: | ---: |
| **Sustained Decode (`tok/s`)** | `2.33` | **`2.57`** | `1.19` |
| **TTFT (42-tok prefill)** | `18.68 s` | `18.60 s` | **`17.81 s`** |
| **Total Wall Time (128 tok)** | `73.64 s` | **`68.42 s`** | `125.75 s` |
| `rpc + L2 inv` (`ms/tok` or `/round`) | `48.0 ms` | **`18.1 ms`** (`-29.9 ms`) | `41.3 ms/r` |
| `pread` UFS streaming (`ms/tok` or `/round`) | `107.3 ms` | **`98.5 ms`** | `207.3 ms/r` (`2.10x`) |
| `layers 0..39` cDSP compute | `253.6 ms` | **`252.2 ms`** | `775.5 ms/r` (`3.07x`) |
| `lm_head` (`Q6_K`, `248,320 x 2,048`) | `20.0 ms` | `20.0 ms` (`15.9 ms` cool) | `35.0 ms/r` |
| CPU scalar fallbacks | `0` | **`0`** | `0` |
| `DMA-BUF` mapped footprint | `2.86 GiB` | **`2.86 GiB`** (`2,997,420 KB`) | `2.89 GiB` (`3,029,648 KB`) |
| `nsphvx-0` thermal sensor | `44.6°C` | `52.3°C` | `48.0°C` |

### Optimization Progression (`1.00 -> 2.57 tok/s`)

1. **Initial End-to-End Baseline (`~1.00 tok/s`):** Full 40-layer execution with unvectorized C fallbacks in hot paths.
2. **Eliminating Silent Scalar Fallbacks + HVX `Q2_MIX bs=64` & `Q4_0` (`~1.85 tok/s`):** Vectorized the 256-expert `Q2_MIX bs=64` unpacker and `512`-element `Q4_0` dot products across 6 HVX threads using `Q6_l2fetch_AP` software prefetching.
3. **Vectorized HVX `GQA_Q4` + `TURBO_L5` (`2112 MHz`) Clock Vote (`2.33 tok/s`):** Replaced scalar GQA attention with HVX 128-byte vector kernels and unlocked `HAP_DCVS_VCORNER_TURBO_L5` (`corner = 11`, `2112 MHz` vs `1939 MHz` default), pinning host orchestration threads to Oryon Prime cores (`cpu6`/`cpu7`).
4. **Persistent Single-Invoke cDSP Doorbell Queue (`2.57 tok/s`):** Replaced ~60 per-layer `remote_handle64_invoke` round-trips and HVX lock/unlock cycles per token with a single persistent cDSP invoke synchronized via a 4 KB uncached `rpcmem` doorbell page, cutting `rpc + L2 inv` overhead by `2.65x` (`48.0 ms -> 18.1 ms/tok`).

---

## Core Systems & Hardware Findings

* **Unsigned PD `DMA-BUF` Ceiling (`~2.86 GiB`):** On an unrooted Snapdragon 8 Elite, FastRPC Unsigned PD mapping hits an SMMU/DMA-BUF ceiling just under `3.00 GiB` (`2.86 GiB` mapped for the pinned dense core, KV/DeltaNet states, and rotating expert staging windows).
* **True Bus Bandwidth vs. Driver Queries:** `HAP_power_get_max_bus_bw` reports conservative driver limits, whereas empirical measurement on the `Q6_K` `lm_head` (`383.5 MB` read in `15.9 ms`) proves **`~24.0 GB/s`** sustained cDSP memory bandwidth.
* **Buffered Linux Page Cache Beats `O_DIRECT` by `2.1x`:** Bypassing the OS page cache with `O_DIRECT` eliminated page reclaim (`0` direct reclaim pages) but doubled UFS read latency (`228.9 ms` vs `98.5 ms/tok`). Keeping buffered `pread` allows Linux's ~2.5 GB page cache to retain ~55% of hot routed experts in RAM with zero extra `DMA-BUF` cost.
* **Mandatory SMMU L2 Cache Invalidation on Zero-Copy Staging:** Even across 8 non-overlapping `16 MB` rotating `rpcmem` windows, skipping `qurt_mem_cache_clean` causes stale cDSP L2 reads across `remote_mem_map` boundaries. Running 6-thread parallel L2 invalidation over the exact staged byte slice preserves bit-exact parity at `~12 ms/tok`.
* **Why MoE Union-Routing Caps Speculative Decoding on Storage-Bound Devices:** With top-8 routing over 256 experts, verifying `M=3` tokens (`K=2` drafts) union-routes **~19 unique experts per layer** instead of 8—more than doubling UFS `pread` (`207.3 ms/round`) and scaling HVX compute `3.07x` (`775.5 ms/round`). Even at 100% theoretical acceptance (`3.0 tok/round`), `1167 ms / 3.0 = 389 ms/tok` (`2.57 tok/s`), proving `M=1` with a persistent doorbell already sits at the physical storage/compute roofline.

---

## Architecture Overview

```text
ARM64 Host (Oryon Prime cpu6/cpu7)                 Hexagon v79 cDSP (2112 MHz TURBO_L5)
----------------------------------                 ------------------------------------
[weights.q4bin on UFS 4.0]                         [SMMU / DMA-BUF: 2.86 GiB]
  |-- Pinned Dense Core (2.43 GiB) -------------->   |-- Pinned Dense + Shared Weights
  |-- Cold Routed Experts (13.4 GiB)                 |-- KV Cache + DeltaNet State
        |  (async pf_kick + buffered pread)          |-- 8 x 16 MB Rotating Staging Windows
        v                                            |
[8 x 16 MB rpcmem Staging Buffers] --------------> [6-Thread Parallel SMMU L2 Invalidate]
[4 KB Uncached rpcmem Doorbell Page] <===========> [Persistent Doorbell Loop + 6 HVX Workers]
                                                     |-- 8,192 KB VTCM (4-stream HC scratch)
                                                     |-- 21 Bit-Exact HVX Kernels (cos=1.0)
```

### Repository Layout

* `dsp/` — Hexagon v79 cDSP skeleton, FastRPC IDL interface (`qwen4_dsp.idl`), persistent doorbell dispatcher (`qwen4_dsp_imp.c`), HVX GEMV/quantization kernels (`hvx_gemv.c`), and Gated DeltaNet state kernels (`hvx_deltanet.c`).
* `host/` — ARM64 Android host runtime (`main.c`), model/mmap loader (`model_loader.c`), FastRPC bridge (`fastrpc_bridge.c`), async prefetch & token loop (`forward.c`), BPE tokenizer (`tokenizer.c`), and OpenAI-compatible HTTP/SSE server (`http_server.c`).
* `tools/` — Offline safetensors-to-`.q4bin` quantizer/packer (`pack_weights.py`), standalone 1-layer MTP packer (`pack_mtp.py`), FP32 reference logit verifier (`verify_logits.py`), and desktop ADB launcher (`qwen4_launcher.pyw`).
* `scripts/` — Windows build, weight-packing, parity/benchmark, and server launch batch scripts (`m1_run.bat` through `m4_serve.bat`).
* `Makefile` — Cross-platform GNU Make build configuration for Unix/macOS/WSL environments using `$HEXAGON_SDK_ROOT` and `$ANDROID_NDK_HOME`.

---

## Expandability & Broader Applications of Custom Inference Engines

While this codebase targets Qwen4-35B-A3B on Hexagon v79, the underlying **two-tier residency + zero-copy doorbell architecture** generalizes directly to other models and hardware targets:

### 1. The 12B–16B MoE Sweet Spot on Mobile SoCs (`~12–20+ tok/s`)
On a 12 GB smartphone (`2.86 GiB` `DMA-BUF` + `~2.5–3.5 GB` Linux page cache = `~5.5–6.3 GB` hot RAM), a **12B–16B MoE** (`~5–7 GB` quantized, ~1.5B–2.5B active parameters per token) fits almost entirely in RAM:
* Cold UFS `pread` stalls drop from `~98.5 ms/tok` to near zero.
* Active HVX compute drops by `~2.5x` across fewer layers and smaller hidden dimensions.
* Without UFS union-routing bottlenecks, native 1-layer `mtp.*` speculative decoding becomes net-positive rather than I/O-bound.

### 2. Constrained Desktops & Laptops Running Oversized MoEs (`70B–235B+`)
The exact same bottlenecks reappear 10x larger on consumer PCs (e.g., 32 GB RAM laptops with integrated graphics or 8–12 GB VRAM desktops) running 70B–235B MoEs off PCIe Gen4/Gen5 NVMe SSDs:
* **Pinned Core + OS Page-Cache Tail:** Pinning attention, routers, shared experts, and hot expert slices in fast VRAM/locked RAM prevents OS page-cache thrashing when total model size exceeds physical memory.
* **Async Sequential Expert Prefetch (`pf_kick`):** Overlaps contiguous multi-hundred-kilobyte NVMe `pread` operations with dense layer compute.
* **Union-Routing Roofline Awareness:** Avoids oversized speculative draft trees when active expert fetches are storage-bound.

### 3. Why Purpose-Built Co-Design Matters
Generic inference runtimes and vendor graph compilers (such as static NPU delegates) frequently reject novel hybrid layer topologies (Gated DeltaNet + MoE + Hyper-Connections), clamp power/clock governors, or fail on single-buffer allocation limits. Purpose-built engines unlock:
* **Immediate Day-1 Architecture Support:** Custom SIMD/VLIW kernels for new attention, state-space, or quantization layouts without waiting months for vendor compiler updates.
* **Deterministic Latency & Thermal Control:** Explicit clock/voltage domain voting (`TURBO_L5`), core affinity pinning, and zero-allocation steady-state execution.
* **Full Hardware Utilization on Edge & Embedded Silicon:** Extracting near-roofline bandwidth from DSPs, integrated GPUs, and embedded accelerators that would otherwise sit idle or fall back to CPU execution.

---

## Prerequisites & Third-Party SDK Setup

No proprietary Qualcomm SDK headers, libraries, or model weights are redistributed in this repository. To build and run the engine, install the following external toolchains under their respective licenses:

1. **Qualcomm Hexagon SDK (v5.x / v6.x with Hexagon v79 toolchain & `qaic`):**
   * Available via the [Qualcomm Software Center / Qualcomm Package Manager (QPM)](https://qpm.qualcomm.com/) under the Qualcomm Technologies, Inc. SDK License Agreement.
   * Set `HEXAGON_SDK_ROOT` to your installation path (e.g., `/opt/Qualcomm/Hexagon_SDK/6.x.x.x` or `C:\Qualcomm\Hexagon_SDK\6.x.x.x`).
2. **Android NDK (r26+ with `aarch64-linux-android34-clang`):**
   * Available via [Android Studio SDK Manager or Android NDK Downloads](https://developer.android.com/ndk/downloads) under the Android Software Development Kit License.
   * Set `ANDROID_NDK_HOME` to your NDK root directory.
3. **Android Debug Bridge (`adb`):**
   * Available via [Android SDK Platform-Tools](https://developer.android.com/tools/releases/platform-tools). Enable **USB Debugging** on your Snapdragon 8 Elite device.
4. **Python 3.10+ (for offline weight packing & parity verification):**
   * Install dependencies: `pip install numpy safetensors torch transformers huggingface_hub`
5. **Qwen4-35B-A3B Model Weights:**
   * Download the upstream checkpoint from Hugging Face under the model's upstream license and pack it offline using `tools/pack_weights.py`.

---

## Building & Running

### Option A: Unix / macOS / WSL (`Makefile`)

```bash
export HEXAGON_SDK_ROOT=/path/to/Hexagon_SDK/6.x.x.x
export ANDROID_NDK_HOME=/path/to/android-ndk-r27

# Build ARM64 host binary (build/qwen4_host) and Hexagon v79 cDSP skeleton (build/libqwen4_dsp_skel.so)
make all

# Push binaries and packed weights to device
make push
```

### Option B: Windows (`scripts/`)

Set `HEXAGON_SDK_ROOT` and `ANDROID_NDK_HOME` in your environment, then run the milestone scripts in `scripts/`:
* `scripts\m2_pack.bat` — Quantize and pack safetensors weights into `build\weights.q4bin`.
* `scripts\m3_run.bat` — Build host + cDSP binaries, push to device, and run parity/benchmark checks.
* `scripts\m4_serve.bat` — Launch the detached OpenAI-compatible HTTP server on device port `8080`.

### Parity Audit & API Verification

Run the 21-kernel bit-exact audit (`cos >= 0.999999`) against FP32 reference vectors on device:

```bash
adb shell "cd /data/local/tmp/qwen4_engine && LD_LIBRARY_PATH=. ADSP_LIBRARY_PATH=. ./qwen4_host --parity-audit"
```

Forward port `8080` and test streaming generation via `curl`:

```bash
adb forward tcp:8080 tcp:8080
curl -N -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Explain how FastRPC works on Snapdragon in two sentences."}],"max_tokens":64,"temperature":0.2,"top_p":0.9,"repetition_penalty":1.08,"stream":true,"chat_template_kwargs":{"enable_thinking":false}}'
```

---

## License

This repository's original source code is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) for full terms. Third-party toolchains (Qualcomm Hexagon SDK, Android NDK) and upstream model weights remain subject to their respective licenses.
