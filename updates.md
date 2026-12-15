---

### `updates.md`

```markdown
# Roadmap & Post-Baseline Upgrades (`updates.md`)

Do **not** implement these during Milestones 1–4. Keep the baseline engine minimal until Milestone 4 passes end-to-end OpenCode tool-calling tests. Once stable, implement these upgrades as isolated branches in priority order.

---

## UP-01: Native Multi-Token Prediction (MTP) Speculative Decoding
* **Paper / Basis:** *DeepSeek-V3 / Qwen4 Native MTP Heads* & *Medusa / Eagle Speculative Decoding*.
* **Mechanism:** `Qwen4-35B-A3B` includes a lightweight Multi-Token Prediction (MTP) draft head trained alongside the main model (preserved intact in checkpoints like `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`).
* **Implementation:**
  1. Pack the MTP head weights at `Q4_0` in `tools\pack_weights.py`.
  2. After each main forward pass, run 2–3 lightweight MTP draft steps on the cDSP (~1.5 ms each) to propose candidate tokens `[t+1, t+2, t+3]`.
  3. Verify all candidate tokens in a single batched target forward pass (Gated DeltaNet supports parallel chunked state updates, and MoE amortizes expert weight loads across the 3–4 candidate tokens).
* **Expected Gain:** **1.6x–2.2x decode speedup** (pushing ~25 tok/s toward ~45–55 tok/s) with mathematically identical output distribution.

---

## UP-02: Native Vision Encoder Branch (Multimodal Screenshots & Camera)
* **Paper / Basis:** *Qwen4-VL Native Dynamic-Resolution Vision Encoder*.
* **Mechanism:** Wire the decoupled ViT / spatial-merger vision tower so the phone server accepts OpenAI `image_url` (`data:image/png;base64,...`) content blocks.
* **Implementation:**
  1. Export vision encoder weights to a separate optional file (`vision.q4bin`, ~600 MB `Q4_0`) loaded on demand or pinned only when `--vision` is passed.
  2. Run patch embedding + ViT blocks on Hexagon v79 HVX (FP16/INT8) to emit visual tokens into the standard text decoder prefix.
* **Use Case:** Allows the laptop's headless browser (Playwright), CAD renderer, or physics simulator to send rendered UI/3D screenshots directly to the phone model for visual debugging.

---

## UP-03: Confidence-Gated Early Stopping & Parallel Rollout Voting (*DeepConf*)
* **Paper / Basis:** *DeepConf (Deep Think with Confidence)* & *Test-Time Compute Scaling*.
* **Mechanism:** Monitor token-level Shannon entropy / top-k logprob confidence inside `<think>...</think>` blocks on the phone server.
* **Implementation:**
  1. When `reasoning_effort` is set to `auto`, track sliding-window token entropy during `<think>` generation.
  2. Terminate redundant reflection loops early once confidence crosses threshold, or—for high-stakes math/physics/code—run 2–4 short rollouts and select the consensus answer via confidence-weighted voting.
* **Expected Gain:** Cuts average thinking token count by **30%–45%** on routine coding/tutoring queries without sacrificing ~87% GPQA-class accuracy on hard problems.

---

## UP-04: Server-Side Canonical State-Handoff Compaction (*NVIDIA Context Compaction*)
* **Paper / Basis:** *NVIDIA Agentic Context Compaction / Structured Trajectory Compression*.
* **Mechanism:** Prevent long coding or physics-simulation runs from degrading once context approaches the 12K–16K RAM limit on the S25 Ultra.
* **Implementation:**
  1. Add a `/v1/compact` helper endpoint (or automatic middleware trigger at 80% of `--ctx`) in `host\http_server.c`.
  2. Before resetting the KV cache and DeltaNet recurrent states, run a single structured extraction pass that compresses older turns into a fixed schema (`GOAL`, `CONSTRAINTS`, `VERIFIED_STATE`, `CODE_DIFFS`, `OPEN_ERRORS`), then reseeds the fresh context with system prompt + canonical state + last 2 turns.

---

## UP-05: Sub-2-Bit Dynamic Expert Routing & Frequency-Aware RAM Pinning (*PowerInfer-2* / *InferSSD*)
* **Paper / Basis:** *PowerInfer-2: Fast Large Language Model Inference on a Smartphone* & *InferSSD*.
* **Mechanism:** Exploit power-law skewness in MoE expert activation (~15%–20% of experts handle >70% of activations in coding/STEM domains).
* **Implementation:**
  1. Log per-layer expert activation histograms during typical coding/physics workloads.
  2. Promote the hottest experts to `Q3_K` / `Q4_0` pinned in `rpcmem`, while demoting rarely triggered tail experts to 1.58-bit / 2-bit stored on UFS 4.0 and fetched asynchronously via `io_uring` / `pread` overlapped with shared-expert HVX execution.
* **Expected Gain:** Higher effective accuracy per byte of LPDDR5X RAM and higher sustained throughput under thermal limits.

---

## UP-06: Android Foreground Service Wrapper + ZeroTier Personal Cloud Mode
* **Mechanism:** Package `qwen4_host` + `libqwen4_skel.so` inside a lightweight native Android APK (`NativeActivity` / foreground service with persistent notification and `PARTIAL_WAKE_LOCK`) alongside USB-C `adb forward`.
* **Use Case:** Prevents Android's background process killer from suspending the server when the phone screen is off, and lets the laptop reach the phone over ZeroTier from anywhere without a USB cable.