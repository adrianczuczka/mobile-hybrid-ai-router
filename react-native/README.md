# Offline-First Mobile (React Native for iOS and Android)

This React Native app runs an offline-first AI assistant on iOS and Android. When your phone has no internet connection, an on-device language model drafts an answer locally and records any time-sensitive or unverified facts as blinded checks in a local SQLite queue. A fail-closed privacy firewall blocks personal or private details from leaving your device before any search runs. When you reconnect, the app fetches public evidence for allowed checks and rewrites the draft locally on your phone, highlighting changes and warning you clearly if a live fact invalidates the original premise.

## Architecture overview

The mobile client mirrors the Material 3 Android H1.3 architecture while sharing a zero-dependency TypeScript core:

- **Shared core (`../packages/offline-first-core-ts`)**: Contract validators (`OfflineDraftV1` and `ReconciliationResultV1`), `< 1 ms` dual-branch uncertainty calibrator, fail-closed Privacy Firewall, LCS line diff builder, 3-state claim renderer (`Pending check`, `Verified`, `Blocked by privacy`), and 24-hour TTL staleness check.
- **Runtime layer (`src/engine`, `src/storage`, `src/search`, `src/coordinator`)**:
  - `LlamaRnLocalLlmEngine`: On-device GGUF inference through `llama.rn` using Metal on iOS and Vulkan on Android, with automatic CPU fallback.
  - `OpenAiCompatLocalLlmEngine`: HTTP client for local `llama-server` development and benchmarking, extracting top-5 token entropy and falling back to `json_object` if a server returns HTTP 400 on `json_schema`.
  - `ExpoSqliteOfflineDraftStore`: Persistent `expo-sqlite` queue (`offline_first_queue.db`) so pending drafts survive app restarts and starting a new chat.
  - `LiveOfflineCheckSearchGateway`: Direct DuckDuckGo Instant Answer and Wikipedia Search API lookup (with an optional clean-extraction backend URL) that runs only after the Privacy Firewall approves each blinded check query.
- **UI layer (`App.tsx`, `src/ui/*`)**: Calm light and dark theme, borderless assistant prose that never renders raw `{{check:cN}}` placeholders, interactive claim chips, unverified-memory accent bar, premise-flip warning banner with before/after diff, opt-in `"Review checks before sending"` approval bar, and `"Test Premise Flip"` local override testing.

## Prerequisites

- Node.js 22 LTS (with `npm` and native TypeScript test support)
- For iOS builds: macOS with Xcode 16+ and CocoaPods (`pod install`)
- For Android builds: Android Studio with Android SDK 34+ and NDK installed
- An Expo Dev Client build (standard Expo Go does not include the native `llama.rn` Metal/Vulkan C++ bindings)

## Expo Dev Client setup (iOS Metal and Android Vulkan)

`app.json` enables React Native New Architecture (`"newArchEnabled": true`), registers `expo-sqlite`, and declares the iOS background sync identifier (`com.hybridai.offlinefirst.sync`).

1. Install dependencies:

   ```bash
   cd react-native
   npm install
   ```

2. Generate native iOS and Android projects:

   ```bash
   npx expo prebuild
   ```

3. Build and launch the native Dev Client:

   - **iOS (Metal GPU offload)**:

     ```bash
     npx expo run:ios
     ```

   - **Android (Vulkan GPU offload)**:

     ```bash
     npx expo run:android
     ```

4. Download or sideload a GGUF model onto the device (weights are never bundled in the app binary), open **Settings**, select **llama.rn Metal/Vulkan**, enter the local `.gguf` file path, and tap **Load**.

## Quick simulator workflow with `llama-server`

You can test the full draft, privacy firewall, search, and reconciliation flow in the iOS Simulator or Android Emulator without copying a multi-gigabyte GGUF file into the simulator container.

1. Start `llama-server` on your development machine with thinking disabled (`--reasoning-budget 0`):

   ```bash
   llama-server \
     -m /path/to/qwen3_4b_offline_first_v12_grpo-imatrix-Q4_K_M.gguf \
     --host 127.0.0.1 \
     --port 8080 \
     --ctx-size 4096 \
     --reasoning-budget 0
   ```

2. Forward the port if you are testing on an Android device or emulator:

   ```bash
   adb reverse tcp:8080 tcp:8080
   ```

   On the iOS Simulator, `http://127.0.0.1:8080/v1` reaches your Mac directly. On a physical iPhone on the same Wi-Fi network, use your host LAN IP (for example `http://192.168.1.42:8080/v1`).

3. In the app, open **Settings**, choose **llama-server HTTP**, confirm the URL (`http://127.0.0.1:8080/v1`), and tap **Connect llama-server**.

Because `llama-server` returns `top_logprobs: 5`, `OpenAiCompatLocalLlmEngine` computes exact top-5 renormalized Shannon entropy (`maxTokenEntropy` and `prefix8TokenEntropy`) and activates the calibrator's full 13-feature branch.

## Cloud builds via Expo EAS Build (QR-code install)

`eas.json` defines `development`, `preview` (installable Android `.apk` and internal iOS `.ipa`), `ios-simulator`, and `production` profiles with `android.minSdkVersion = 24` and `ios.deploymentTarget = 15.1` configured via `expo-build-properties`.

```bash
cd react-native
npx eas-cli login

# Direct QR-code installable Android APK (free Expo tier, bundles llama.rn + Vulkan/CPU)
npx eas-cli build --platform android --profile preview

# iOS internal build (requires Apple Developer account) or free Mac iOS Simulator build
npx eas-cli build --platform ios --profile preview
npx eas-cli build --platform ios --profile ios-simulator
```

Once installed on your phone, open **Settings** and tap **Download (1.0 GB)** on **Offline-First Qwen3 1.7B v1.4** to fetch the GGUF directly into app storage, then tap **Load**.

## Model RAM footprint (`1.7B` vs `4B`)

Choose the model that fits your target device's available memory:

| Model | Quantization | File size | Minimum free RAM | Recommended target |
| --- | --- | --- | --- | --- |
| `Qwen3-1.7B` (`offline-first-qwen3-1.7b-v14-q4km`) | `imatrix-Q4_K_M` | 1.03 GB | 1536 MB | Default for iOS Metal (6 GB iPhones) and fast Android devices |
| `Qwen3-4B` (`offline-first-qwen3-4b-v12-q4km`) | `imatrix-Q4_K_M` | 2.38 GB | 1792 MB | Higher recall on 8 GB+ devices and host `llama-server` |

On iOS, Jetsam terminates apps that exceed per-process memory limits (typically ~2.5–3.5 GB on 6 GB iPhones, even with `use_mlock: false`). Keep `Qwen3-1.7B` as the default for physical iPhones with 6 GB total RAM, and reserve `Qwen3-4B` for 8 GB+ iPhones (iPhone 15 Pro / 16 series), iPads, 8 GB+ Android phones, or `llama-server`.

## iOS background sync and privacy notes

- **Foreground reconnect sync**: `ChatScreen` subscribes to `@react-native-community/netinfo`. When connectivity transitions from offline to online, it sweeps queued SQLite drafts and reconciles eligible pending checks asynchronously.
- **No infinite retry loops**: Checks that return `no_results` or are `blocked_privacy` are skipped during automatic background sweeps. You can still trigger **Retry Sync** manually from **Message Details**.
- **Opt-in approval**: Enable **Review checks before sending** in **Settings** to pause automatic syncing and display every blinded query inline with an **Approve & Sync** button before any network request fires.
- **24-hour staleness guard**: Unreconciled drafts containing `live_fact` or `external_status` checks older than 24 hours display a `Stale (>24h) · refresh when online` badge.
- **iOS background execution**: `app.json` registers `BGTaskSchedulerPermittedIdentifiers` (`com.hybridai.offlinefirst.sync`) for future `BGProcessingTask` wiring. While iOS limits background GPU/Metal work when the app is suspended, queued SQLite drafts persist safely and reconcile automatically as soon as the app returns to the foreground with connectivity.
- **Calibrator upgrade seam**: Upstream `llama.rn` does not yet expose per-token top-5 logits, so `LlamaRnLocalLlmEngine` passes `null` entropies directly to the dual-branch `v12_grpo_q4km` calibrator – selecting its validated 10-feature no-entropy branch instead of an ad-hoc heuristic. `LlamaRnTokenData` and `LlamaRnCompletionResult` preserve typed `top_logprobs` and entropy fields so a custom C++ JSI TurboModule can drop in later without changing callers.

## 3-way golden parity (Python, Kotlin, TypeScript)

The TypeScript core in `../packages/offline-first-core-ts` is verified against the shared golden vectors at `../shared/offline_first/golden_vectors_v1.json` and the bundled calibrator weights at `../shared/offline_first/v12_grpo_q4km_calibrator.json` – matching the Python reference implementation and Kotlin Android module within `<= 1e-12` on both entropy-present and entropy-absent calibrator branches.

Run both pure-Node test suites (no simulator or native build required):

```bash
# 1. Core golden parity tests (calibrator <= 1e-12, privacy firewall, reconciliation, diff, claim renderer)
cd ../packages/offline-first-core-ts
node --test test/*.test.ts

# 2. React Native coordinator, SQLite store, search gateway, and engine adapter tests
cd ../../react-native
node --test test/*.test.ts
```
