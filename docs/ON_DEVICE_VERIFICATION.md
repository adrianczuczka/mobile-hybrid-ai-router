# Physical Android On-Device Verification & Telemetry Profiling Guide

> **Provenance Guarantee**: All numbers collected by following this guide on a real physical Android device are tagged **`[LIVE_MEASURED]`** by `evals/src/router_evals/benchmark/android_import.py`. They never overwrite `[MODELED FROM PROFILE]` estimates silently; instead, they produce dedicated real-hardware reports alongside them.

---

## 1. Prerequisites

- **Physical Android device** (Android 10+ / API 29+ recommended for `PowerManager.getThermalStatus()`; Android 11+ / API 30+ for `PowerManager.getThermalHeadroom(10)`; Snapdragon 8 Gen 2/3/Elite or Pixel Tensor G3/G4 recommended for GPU OpenCL acceleration).
- **USB Debugging enabled** (`adb devices` lists your phone as `device`).
- **JDK 21 + Android SDK** (`ANDROID_HOME` with `platforms;android-35` and `build-tools;35.0.0`).
- **Python 3.12 virtual environment** (`.venv` initialized via `make setup`).
- **LiteRT-LM `.litertlm` model weight file** (never committed to git and never bundled inside APK `assets/`).

---

## 2. Build & Install the Android Reference Client (`:app`)

```bash
# Run all 4 Android module unit/Robolectric/parity tests and build app-debug.apk
cd android
./gradlew :router-core:test :telemetry:testDebugUnitTest :ondevice-llm:testDebugUnitTest :app:testDebugUnitTest :app:assembleDebug --no-daemon

# Install onto your USB-connected phone
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

Verify the APK contains zero bundled LLM weights:

```bash
unzip -l app/build/outputs/apk/debug/app-debug.apk | grep -E '\.(litertlm|gguf|task|tflite|onnx)$' || echo "OK: zero bundled weights"
```

---

## 3. Provision a `.litertlm` Model Weight File

You have two options to install an on-device LiteRT-LM (`0.18.0`) model (for example `qwen3-0.6b` or `gemma3-1b-it` from `ModelCatalog`):

### Option A — In-App Resumable Download (Recommended)
1. Launch **Hybrid AI Router** on the device.
2. Open **Settings & Models** (top-right sheet).
3. Tap **Download** on a catalog model (for gated Hugging Face models, enter your read-only HF token in the Settings sheet first).
4. `ModelManager` checks free RAM & disk headroom, supports HTTP `206` resumable downloads, verifies SHA-256 integrity, and atomically installs the `.litertlm` file into `context.filesDir/models/`.
5. Select **GPU** (or **CPU** to compare backends) and tap **Load**. If OpenCL GPU initialization fails on a given chipset, `LiteRtLmEngine` automatically falls back to `Backend.CPU()`.

### Option B — Sideload via `adb push`
If you already have a `.litertlm` file on your workstation:

```bash
# Push into app-accessible external storage or debuggable app filesDir
adb push qwen3-0.6b-int4.litertlm /sdcard/Download/qwen3-0.6b-int4.litertlm

# Or directly into debuggable app internal filesDir/models/
adb shell run-as com.hybridai.router.app mkdir -p files/models
adb push qwen3-0.6b-int4.litertlm /data/local/tmp/qwen3-0.6b-int4.litertlm
adb shell "cat /data/local/tmp/qwen3-0.6b-int4.litertlm | run-as com.hybridai.router.app sh -c 'cat > files/models/qwen3-0.6b-int4.litertlm'"
adb shell rm /data/local/tmp/qwen3-0.6b-int4.litertlm
```

Then open **Settings & Models → Sideload Local `.litertlm`** and register the path.

---

## 4. Connect the Local FastAPI Research Backend Over USB (`adb reverse`)

To run end-to-end hybrid queries (local on-device + live cloud web-research agent) over USB without exposing ports on Wi-Fi:

```bash
# Terminal 1: Start FastAPI backend with your OpenRouter / OpenAI / Gemini key
export LLM_API_KEY="sk-or-..."
export LLM_BASE_URL="https://openrouter.ai/api/v1"
export LLM_MODEL="google/gemini-2.5-flash"
export TAVILY_API_KEY="tvly-..."   # Optional: keyless Wikipedia/arXiv/HN search works even without Tavily
make backend-dev

# Terminal 2: Forward phone localhost:8000 -> workstation localhost:8000
adb reverse tcp:8000 tcp:8000
```

In the Android app's **Settings & Models** sheet:
- Set **Backend URL** to `http://127.0.0.1:8000` (allowed in debug builds via `network_security_config.xml`).
- Tap **Check Health** and confirm `llm_configured: true`.

---

## 5. Run a Stratified Profiling Session & Export Telemetry JSONL

1. Ensure the **Demo Simulator** toggle is **OFF** so every recorded trace reflects genuine hardware sensors (never `[SIMULATED]`).
2. Run a balanced set of prompts (e.g., 15–30 queries spanning local rewrites/summaries, static QA, live web freshness, complex multi-step research, PII prompts under `strict_local` and `redact_then_cloud`, and Airplane Mode / offline fallback).
3. **Live Strategy A/B Testing (In-App 8-Strategy Switcher)**: Tap between the 8 strategy chips right above the chat feed (`v1 Static ML`, `v2 Utility`, `v3 Full Stack`, `Co-Gen Split`, `Local-First`, `Firebase-Style`, `Always Local`, `Always Cloud`) on the same tricky prompts (e.g., a pasted code block, a live-news question, or a 3-turn follow-up) and watch the Routing Badge, `Why?` panel (cloud tier `Direct LLM` vs. `Web Research`, KV-cache HIT/MISS, prewarm hint), TTFT, and cost change live. Every turn automatically tags `routing_strategy` in the exported JSONL trace!
4. **Live `Co-Gen Split` & Parallel Speculative KV-Cache Prefill Walkthrough**:
   - Make sure a `.litertlm` model is loaded in **Settings & Models** AND the FastAPI backend is reachable via `adb reverse`.
   - Select the **`Co-Gen Split`** strategy chip and tap the 1-tap **`Co-Gen Privacy Split`** sample chip (or enter a `>= 32`-token prompt mixing private details like an email, IBAN, or `$4.2M` deal amount with a live public fact such as today's ECB deposit rate or SFO FAA delays).
   - Observe the **`Privacy Split · Hybrid`** badge and the auditable **Privacy Split Card** directly above the answer showing:
     - `🔒 Private context kept on-device · 🌐 Sent to cloud (XX% smaller) · Verified clean`
     - The exact minimal public sub-query string(s) sent over the wire — confirm zero PII or quasi-identifiers appear on the FastAPI backend logs, and that each call uses an independent `ephemeral_<12 hex>` `request_id` / `X-Request-ID` with `device_context: null`, `route_context: null`, and constant `privacy_mode: redact_then_cloud`.
     - **`Parallel KV-cache prefill overlapped with cloud (XX ms hidden)`** (when the prompt is `>= 32` tokens and the phone is cool, charged `>= 20%`, and not in Power Save mode) — tap **`Why?`** to inspect exact `Speculative KV-cache prefill: XX ms (overlapped XX ms with cloud)`.
     - The final response synthesized locally by LiteRT-LM with the cloud citations attached.
   - Try toggling the **Demo Simulator → Thermal Moderate** or **Power Save** preset and re-running the same prompt: confirm speculative prefill is automatically skipped while Co-Gen Split still completes cleanly!
   - Try unloading the local model and submitting the same mixed prompt under `Co-Gen Split`: confirm it fails closed to **`Blocked`** (`BLOCKED_PRIVACY_NO_LOCAL`) with zero cloud requests!
5. Optionally repeat a local subset with **Backend = GPU** vs **Backend = CPU** to capture real hardware acceleration ratios.
6. Open **Settings & Models → Export Telemetry JSONL**. `TelemetryExporter` writes a privacy-safe JSONL file (zero raw prompts, zero PII redaction maps) into the app's `filesDir/exports/` directory.

---

## 6. Pull JSONL Traces via `adb` & Import with `android_import.py`

Pull the exported session trace off the device:

```bash
# List exported telemetry JSONL files on the debuggable build
adb shell run-as com.hybridai.router.app ls -la files/exports/

# Pull the JSONL trace to your workstation
adb exec-out run-as com.hybridai.router.app cat files/exports/hybrid_router_telemetry_<SESSION_ID>.jsonl > android_session.jsonl
```

Run the Mode 3 importer (`evals/src/router_evals/benchmark/android_import.py`) to validate bounds and generate `[LIVE_MEASURED]` quantile reports:

```bash
.venv/bin/python evals/src/router_evals/benchmark/android_import.py \
  --input android_session.jsonl \
  --output-dir evals/results/android_live
```

This generates:
- `evals/results/android_live/android_telemetry_summary.json` (`[LIVE_MEASURED]` P50/P95 router latency, TTFT, total latency, decode tok/s, PSS memory MB, grouped by `LOCAL` vs `CLOUD`, `GPU` vs `CPU`, and `by_strategy` across the in-app Strategy Switcher modes including `cogen_privacy_split`)
- `evals/results/android_live/android_telemetry_summary.md` (including a `By Routing Strategy ([LIVE_MEASURED])` comparison table ready to compare directly against `evals/results/strategy_arena_report.md` and `evals/results/router_eval_summary.md`)

---

## 7. Real Hardware Metrics Checklist

When comparing physical-device `[LIVE_MEASURED]` traces against `[MODELED FROM PROFILE]` projections:
- **Router Overhead**: Verify Kotlin `:router-core` P95 remains `< 5 ms` on-device (measured `< 0.7 ms` on JVM for v1/v3 and `~1.25 ms` average for `SubQueryCoGenPlanner`).
- **Strategy Comparison (`by_strategy`)**: Compare real phone TTFT, local/cloud split, and cost across `v3_full_stack_session_aware`, `cogen_privacy_split`, `v2_utility_3tier_early_abort`, `v1_static_ml`, `local_first_early_abort_cascade`, and `availability_hybrid` (Firebase-style).
- **TTFT (Monotonic)**: Compare local prefill TTFT (LiteRT-LM GPU vs CPU) against cloud SSE first-`delta` TTFT.
- **Decode Throughput (`decode_tps`)**: Check GPU vs CPU tokens/second and thermal drift as `PowerManager.getThermalHeadroom(10)` climbs past `0.85` (`LIGHT`) and `0.95` (`MODERATE`).
- **Memory Footprint (`process_pss_mb`)**: Monitor PSS before and after model load via `Debug.MemoryInfo.totalPss` (verified safe on Android 14+ where `TRIM_MEMORY_RUNNING_*` is deprecated).
- **Privacy Integrity**: Confirm exported JSONL files contain zero raw prompt text and zero raw PII values (and zero raw PII/quasi-IDs appear in FastAPI logs under `cogen_privacy_split`).
