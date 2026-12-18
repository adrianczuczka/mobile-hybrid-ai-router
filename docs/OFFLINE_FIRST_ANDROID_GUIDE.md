# Running Offline-First Qwen3-4B v1.2 on Your Android Phone

This guide explains how to install and use the fine-tuned `offline-first-llm` `v1.2` model (`qwen3_4b_offline_first_v12_grpo-imatrix-Q4_K_M.gguf`, `2.4 GB`) inside the **Hybrid AI Router** Android app.

## Plain-English overview

The Android app builds as a normal single APK with native `llama.cpp` JNI (`libllama_offline_jni.so`, pinned to `b13465`) included automatically – no Gradle flags and no manual setup scripts. Every offline draft uses native GBNF JSON Schema decoding, live UTF-8-safe token streaming, real per-token Shannon entropy fed into the `< 1 ms` calibrated uncertainty scorer, a fail-closed Privacy Firewall, a persistent SQLite queue, and live DuckDuckGo/Wikipedia reconciliation with a visual before/after diff.

---

## Install on your phone (normal Android workflow)

### Option A: Download the ready-to-install APK from GitHub Actions (zero local build)

1. Open the latest green run of **CI** in `adrianczuczka/mobile-hybrid-ai-router` -> **Artifacts** -> download **`hybrid-ai-router-offline-first-debug-apk`**.
2. Unzip `app-debug.apk` on your phone (or install via `adb install -r app-debug.apk`).

### Option B: Build from Android Studio or Gradle (zero flags)

Open `mobile-hybrid-ai-router/android` in Android Studio and press **Run**, or run:

```bash
cd mobile-hybrid-ai-router/android
./gradlew :app:installDebug
```

Gradle automatically syncs pinned `llama.cpp` `b13465` (`42d85ab`) into `android/third_party/llama.cpp` and compiles `libllama_offline_jni.so` into the APK. *(Optional flags: `-PenableLlamaVulkan=true` for Vulkan GPU, or `-PenableLlamaJni=false` to skip native compilation.)*

---

## Load the `v1.2` GGUF model on your phone

Because Android APKs cannot bundle `2.4 GB` model files inside the `.apk`, load the `v1.2` GGUF once on your phone:

1. **One-tap In-App Download (recommended – zero USB, zero tokens):**
   - Open **Settings** (gear icon) -> tap **Download** on **Offline-First Qwen3 4B v1.2 (GGUF Q4_K_M)** -> tap **Load**.
   - Downloads directly from `https://huggingface.co/adriczuczka/offline-first-qwen3-4b-v1.2-gguf` with pause/resume and verifies the exact SHA-256 (`8f98a43ad21a1c1c7823a50c376288d8edcc7ee5bf0e0c232cd46645272825cc`).
   - Tapping **Load** automatically switches the engine to `llama.cpp JNI (.gguf)` for `.gguf` files (and back to `LiteRT-LM` if you load a `.litertlm` file).
2. **Or local USB copy (no hosting required):**
   ```bash
   scp hetzner:/home/adrian/vol/offline-first-llm/gguf_v12/qwen3_4b_offline_first_v12_grpo-imatrix-Q4_K_M.gguf ~/models/
   adb push ~/models/qwen3_4b_offline_first_v12_grpo-imatrix-Q4_K_M.gguf /sdcard/Download/
   ```
   Then open **Settings** -> **Sideload Local .litertlm or .gguf File** -> Model ID `offline-first-qwen3-4b-v12-q4km`, path `/sdcard/Download/qwen3_4b_offline_first_v12_grpo-imatrix-Q4_K_M.gguf` -> **Register** -> **Load**.

---

## Use anywhere (including real airplane mode)

1. Select the **`Offline-First`** chip at the top of the screen.
2. Turn on real **Airplane Mode** (or pick **`Offline`** in the Telemetry HUD) and ask any question (or tap **`Offline-First (Private + Live)`**).
   - Watch live token progress as the phone drafts locally with `{{check:c1}}` slots, calibrated `p_needs_check`, and **Privacy Firewall** screening.
   - Pending drafts persist in SQLite (`offline_first_queue.db`) across app restarts.
3. When back online (or when you flip the HUD back to **Live Device**), the app **automatically reconciles queued drafts asynchronously in the background** – fetching only privacy-approved public facts via DuckDuckGo/Wikipedia, updating the draft locally, and opening the color-coded **Before / After Diff** with zero button taps.
4. Tap **Test Premise Flip** on any card with checks if you want to manually inject a contradicting fact to test `rewritten_premise_changed` rewrites on-device.

---

## Optional: Fast Mac desk loop (`llama-server` + `adb reverse`)

If you want `30–60 tok/s` Apple Silicon decode while iterating on new checkpoints without copying `2.4 GB` to the phone:

```bash
llama-server -m ~/models/qwen3_4b_offline_first_v12_grpo-imatrix-Q4_K_M.gguf --host 127.0.0.1 --port 8080 --ctx-size 4096 --reasoning-budget 0
adb reverse tcp:8080 tcp:8080
```

Then open **Settings** -> pick **`llama-server (HTTP / ADB)`** -> tap **Connect llama-server**.
