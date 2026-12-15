# Bare-Metal Qwen4-35B-A3B Inference Engine (`qwen4-npu-engine`)

## 1. Mission & System Architecture
Build a self-contained, zero-framework, bare-metal C11 + Hexagon v79 HVX inference engine for **Qwen4-35B-A3B** (or any architecturally identical abliterated/fine-tuned Qwen4-35B-A3B safetensors checkpoint) running locally on a **Samsung Galaxy S25 Ultra** (Snapdragon 8 Elite, 12 GB LPDDR5X RAM, Hexagon v79 cDSP, UFS 4.0 storage).

* **Target Performance Envelope:** ~20–50 tok/s decode, ~6.2–6.8 GB active RAM footprint (leaving ~5.2+ GB headroom for Android OS and optional tools), ~8 W sustained envelope.
* **Host-Device Decoupling ("Phone-as-Server"):**
  * **Phone (Inference Brain):** Runs an ARM64 C11 host daemon communicating with the Hexagon v79 cDSP via Qualcomm FastRPC (`libcdsprpc.so`), exposing a standard OpenAI-compatible HTTP/SSE API (`/v1/models`, `/v1/chat/completions` with streaming and structured tool-call support) over `adb forward tcp:8080 tcp:8080` (or ZeroTier).
  * **Laptop (Agentic Lab & Verifier):** Runs agent harnesses (OpenCode or custom harness), MCP servers, compilation/execution sandboxes, and deterministic verifiers.

---

## 2. Host Toolchain & Environment Variables (Windows `cmd.exe`)
All build, conversion, and deployment scripts use native Windows Batch (`.bat`) and resolve toolchains via environment variables:

* **Project Root:** repository root (`.`)
* **Android NDK (`ANDROID_NDK_HOME`):** Android NDK r27+ (`27.1.12297006` tested)
  * Compiler: `%ANDROID_NDK_HOME%\toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android35-clang.cmd`
* **Hexagon SDK (`HEXAGON_SDK_ROOT`):** Qualcomm Hexagon SDK 6.x (`6.7.0.1` tested)
  * QAIC IDL Compiler: `%HEXAGON_SDK_ROOT%\ipc\fastrpc\qaic\WinNT\qaic.exe`
  * Hexagon Tools (`HEXAGON_TOOLS_ROOT`): `%HEXAGON_SDK_ROOT%\tools\HEXAGON_Tools\<version>\Tools`
  * Hexagon Compiler: `%HEXAGON_TOOLS_ROOT%\bin\hexagon-clang.exe` (compile with `-mv79 -mhvx -mhvx-length=128B -O3`)
* **Python Runtime:** Python 3.10+ (`numpy`, `safetensors`, `torch`, `huggingface_hub`)
* **On-Device Workspace (`DEVICE_DIR`):** `/data/local/tmp/qwen4_engine`

---

## 3. Target Model & Research Foundations
The engine design synthesizes four core architectural and systems techniques rather than naive uniform quantization:

1. **Qwen4-35B-A3B Hybrid Architecture:**
   * 40 total layers: **30 Gated DeltaNet** (linear-time recurrent delta-rule state-space layers with constant O(1) per-token state memory) + **10 Qwen Sparse Attention (GQA)** layers.
   * **Sparse MoE:** 256 routed experts + shared expert(s) per layer, ~3B active parameters per token.
   * **Native Low-Bit KV Cache & Layer-2 Engram Table:** Supports native 4-bit quantized KV cache on the 10 attention layers and a static N-gram/embedding Engram lookup table at Layer 2 that can be memory-mapped (`mmap`) directly from UFS 4.0 storage instead of occupying pinned LPDDR5X RAM.
2. **Mixed-Precision Asymmetric Sensitivity Packing (inspired by *LittleBit-2* / *IQ2* / *AWQ/GPTQ*):**
   * Uniform 2-bit quantization destroys routing accuracy and sensitive projections.
   * **Precision Allocation:**
     * Embeddings, `lm_head`, LayerNorm/RMSNorm, MoE router gates, and Layers 0–1 & 38–39: **FP16 / Q6_K / Q4_0** (4–6 bit).
     * Shared experts & Gated DeltaNet recurrent projections: **4-bit (`Q4_0` / group-32)**.
     * Routed MoE expert FFN weights (Layers 2–37): **~2.0–2.5 bit mixed-precision block-packed** with per-group FP16 scales/zeros and importance-matrix (imatrix) calibration.
   * **128-Byte HVX Alignment:** Every packed weight tile and activation buffer MUST be padded and aligned to 128-byte boundaries (`__attribute__((aligned(128)))`) for single-cycle `vmem` loads into Hexagon v79 1024-bit HVX vector registers.
3. **Storage-Tiered Expert & Engram Streaming (inspired by *InferSSD* / *PowerInfer-2*):**
   * Pin dense layers, shared experts, routers, and hot/frequent routed experts in `rpcmem` ION/DMA-BUF shared memory (~5.2 GB).
   * Memory-map (`mmap`) the Layer-2 Engram table and cold tail routed experts from `/data/local/tmp/qwen4_engine/weights.q4bin` on UFS 4.0 with `madvise(MADV_WILLNEED)` prefetching overlapped with layer execution.
4. **Structured State-Handoff Compaction & Test-Time Scaling (inspired by *NVIDIA Context Compaction* & *DeepConf*):**
   * Keep live context window tight (**12K–16K tokens**) on the S25 Ultra to bound KV cache RAM and prefill latency.
   * Implement structured state-handoff compaction in the server/harness so long agentic coding and physics trajectories periodically distill conversation history into a compact canonical state block (`GOAL`, `VERIFIED_FACTS`, `ACTIVE_FILES`, `FAILED_ATTEMPTS`, `NEXT_STEP`) without losing trajectory coherence.

---

## 4. Repository Layout
```text
C:\dev\qwen4-npu-engine\
├── spec.md                  # This specification
├── updates.md               # Deferred roadmap & optional feature branches
├── dsp\
│   ├── qwen4_dsp.idl        # FastRPC interface definition (ARM64 <-> cDSP)
│   ├── qwen4_dsp_imp.c      # cDSP entrypoints, VTCM scratchpad manager, worker thread pool
│   ├── hvx_gemv.c           # Hexagon v79 128B HVX dequant + dot-product kernels (2-bit, 4-bit, 6-bit)
│   └── hvx_deltanet.c       # HVX Gated DeltaNet recurrent state update & RMSNorm/RoPE/SwiGLU
├── host\
│   ├── main.c               # CLI entrypoint, CLI flags (--model, --port, --ctx, --threads)
│   ├── fastrpc_bridge.c     # libcdsprpc.so dynamic loader, unsigned PD setup, rpcmem allocator
│   ├── model_loader.c       # Custom .q4bin binary reader, mmap manager, tensor table
│   ├── forward.c            # Token decode loop, MoE top-k routing, DeltaNet/GQA orchestration
│   ├── tokenizer.c          # BPE tokenizer + Qwen4 chat/tool-call template formatter
│   └── http_server.c        # POSIX socket HTTP/1.1 + SSE server (/v1/models, /v1/chat/completions)
├── tools\
│   ├── pack_weights.py      # Offline safetensors -> 128B-aligned mixed-precision .q4bin packer
│   └── verify_logits.py     # PyTorch FP16 reference vs. C/HVX layer-by-layer cosine similarity check
└── scripts\
    ├── m1_run.bat           # Build & run Milestone 1 (FastRPC + HVX probe on S25 Ultra)
    ├── m2_pack.bat          # Run offline weight conversion & push .q4bin to device
    ├── m3_run.bat           # Build & run Milestone 3 (single-token forward pass verification)
    └── m4_serve.bat         # Build, push, forward tcp:8080, and start OpenAI API server