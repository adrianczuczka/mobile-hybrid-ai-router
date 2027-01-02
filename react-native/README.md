# Offline-First Mobile (React Native for iOS and Android)

This React Native app (Expo SDK 58, React Native `0.88.2`, React `19.3`) runs an offline-first AI assistant on iOS and Android powered by **Offline-First Qwen3-1.7B v3.0** (`1.03 GB` GGUF `imatrix-Q4_K_M`). When your phone has no internet connection, the on-device model drafts a provisional answer immediately and records any time-sensitive or unverified facts as blinded checks in a local SQLite queue. A fail-closed Privacy Firewall screens every outgoing query against both the current prompt and prior conversation turns so personal details never leave your device. When you reconnect, the app fetches public evidence for allowed checks and appends a borderless **`Checked online:`** follow-up paragraph (or a red-accent **`Correction:`** when a live fact invalidates the offline premise).

## Architecture overview

The mobile client mirrors the Material 3 Android architecture while sharing a zero-dependency TypeScript core:

- **Shared core (`../packages/offline-first-core-ts`)**: Contract validators (`OfflineDraftV1` with Plan-First conditional `anyOf` online fast-path, constrained 1-field `ONLINE_SYNTHESIS_JSON_SCHEMA`, and `ReconciliationResultV1`), `< 1 ms` dual-branch uncertainty calibrator, fail-closed Privacy Firewall, LCS line diff builder, 3-state claim renderer (`Checking online`, `Verified`, `Held privately`), and 24-hour TTL staleness check.
- **Runtime layer (`src/engine`, `src/storage`, `src/search`, `src/coordinator`)**:
  - `LlamaRnLocalLlmEngine`: On-device GGUF inference through `llama.rn` (`^0.13.0`) using Metal on iOS and Vulkan on Android, with automatic CPU fallback, `sanitizeJsonSchemaForLlamaCpp()` GBNF float-bound sanitization, cached 3-tier completion fallback, and multi-turn ChatML history support.
  - `OpenAiCompatLocalLlmEngine`: HTTP client for local `llama-server` development and benchmarking, extracting top-5 token entropy, forwarding bounded multi-turn history, and falling back to `json_object` if a server returns HTTP 400 on `json_schema`.
  - `BackgroundModelDownloader`: OS-native background GGUF downloads via `@kesha-antonov/react-native-background-downloader` (Android 14+ User-Initiated Data Transfer jobs and iOS `NSURLSession` with `AppState` re-attachment) plus atomic `.part` HTTP status and minimum-size validation.
  - `ExpoSqliteOfflineDraftStore`: Persistent `expo-sqlite` queue (`offline_first_queue.db`) so pending drafts survive app restarts and starting a new chat.
  - `LiveOfflineCheckSearchGateway`: Direct Google Search (Answer Box + Knowledge Graph + organic snippets) via a user-supplied Serper.dev API key in **Settings** (persisted locally on-device via SQLite, zero proxy server needed), falling back to keyless DuckDuckGo and Wikipedia search when blank – running only after the Privacy Firewall approves each blinded query.
  - `OfflineFirstCoordinator`: Orchestrates Plan-First online fast-path (`anyOf` early exit + constrained `{"answer_markdown": "..."}` streaming), bounded 3-turn sliding conversation history (`buildBoundedConversationHistory`), and cross-turn Privacy Firewall screening (folding Turn-1 user prompts into Turn-2 privacy checks).
- **UI layer (`App.tsx`, `src/ui/*`)**: Apple HIG, Material Design 3, and WCAG 2.2 AA design system (`theme.ts`, `primitives.tsx`, enforced by `test/design_system.test.ts`), borderless newspaper-style editorial follow-up paragraphs (**`Checked online:`** / red-rule **`Correction:`**), Reanimated keyboard bottom spacer (`useReanimatedKeyboardAnimation()` + `useSafeAreaInsets()`), opt-in `"Review checks before sending"` approval bar, and `"Test Premise Flip"` local override testing.

## Prerequisites

- Node.js 22 LTS (with `npm` and native TypeScript test support)
- For iOS builds: macOS with Xcode 16+ and CocoaPods (`pod install`)
- For Android builds: Android Studio with Android SDK 34+ and NDK installed
- An Expo Dev Client or EAS `preview` build (standard Expo Go does not include the native `llama.rn` Metal/Vulkan C++ bindings)

## Expo Dev Client setup (iOS Metal and Android Vulkan)

`app.json` targets Expo SDK 58 (New Architecture enabled by default), registers `expo-sqlite`, `llama.rn`, and `@kesha-antonov/react-native-background-downloader`, and declares the iOS background sync identifier (`com.hybridai.offlinefirst.sync`).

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
     -m /path/to/qwen3_1_7b_offline_first_v30_grpo-imatrix-Q4_K_M.gguf \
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

`eas.json` defines `development`, `preview` (installable Android `.apk` and internal iOS `.ipa`), `ios-simulator`, and `production` profiles with `android.minSdkVersion = 24` and `ios.deploymentTarget = 16.4` configured via `expo-build-properties`.

```bash
cd react-native
npx eas-cli login

# Direct QR-code installable Android APK (free Expo tier, bundles llama.rn + Vulkan/CPU)
npx eas-cli build --platform android --profile preview

# iOS internal build (requires Apple Developer account) or free Mac iOS Simulator build
npx eas-cli build --platform ios --profile preview
npx eas-cli build --platform ios --profile ios-simulator
```

Once installed on your phone, open **Settings** and tap **Download (1.03 GB)** on **Offline-First Qwen3 1.7B v3.0 (GGUF Q4_K_M)** to fetch the GGUF directly into app storage via OS background downloads, then tap **Load**.

## Model RAM footprint (`1.7B v3.0` vs `4B v1.2`)

Choose the model that fits your target device's available memory (defined in single-source [`../shared/offline_first/models_manifest.json`](../shared/offline_first/models_manifest.json), verified in CI against TS `ModelCatalog` and Kotlin `ModelCatalog.kt`):

| Model | Quantization | File size | Minimum free RAM | Recommended target |
| --- | --- | --- | --- | --- |
| `Qwen3-1.7B v3.0` (`offline-first-qwen3-1.7b-v30-q4km`) | `imatrix-Q4_K_M` | 1.03 GB | 1536 MB | Default for iOS Metal (6 GB iPhones) and Android Vulkan; Plan-First + multi-turn |
| `Qwen3-4B v1.2` (`offline-first-qwen3-4b-v12-q4km`) | `imatrix-Q4_K_M` | 2.38 GB | 1792 MB | Higher recall on 8 GB+ devices and host `llama-server` |

On iOS, Jetsam terminates apps that exceed per-process memory limits (typically ~2.5–3.5 GB on 6 GB iPhones, even with `use_mlock: false`). Keep `Qwen3-1.7B` as the default for physical iPhones with 6 GB total RAM, and reserve `Qwen3-4B` for 8 GB+ iPhones (iPhone 15 Pro / 16 series), iPads, 8 GB+ Android phones, or `llama-server`.

## iOS background sync and privacy notes

- **Foreground reconnect sync**: `ChatScreen` subscribes to `@react-native-community/netinfo`. When connectivity transitions from offline to online, it sweeps queued SQLite drafts and reconciles eligible pending checks asynchronously.
- **No infinite retry loops**: Checks that return `no_results` or are `blocked_privacy` are skipped during automatic background sweeps. You can still trigger **Retry Sync** manually from **Message Details**.
- **Opt-in approval**: Enable **Review checks before sending** in **Settings** to pause automatic syncing and display every blinded query inline with an **Approve & Sync** button before any network request fires.
- **24-hour staleness guard**: Unreconciled drafts containing `live_fact` or `external_status` checks older than 24 hours display a `Stale (>24h) · refresh when online` badge.
- **iOS background execution**: `app.json` registers `BGTaskSchedulerPermittedIdentifiers` (`com.hybridai.offlinefirst.sync`) for future `BGProcessingTask` wiring. While iOS limits background GPU/Metal work when the app is suspended, queued SQLite drafts persist safely and reconcile automatically as soon as the app returns to the foreground with connectivity.
- **Calibrator (`v30_1_7b_grpo_q4km`)**: `ChatScreen` bundles [`../shared/offline_first/v30_1_7b_grpo_q4km_calibrator.json`](../shared/offline_first/v30_1_7b_grpo_q4km_calibrator.json) (`0.0008` OOF Adaptive ECE, `1.0000` AUROC, `< 1 ms` on-device, guarded against near-constant Plan-First `prefix8_entropy` variance). When a backend does not expose per-token top-5 logits, `OfflineUncertaintyCalibrator` automatically selects its validated 10-feature no-entropy branch instead of an ad-hoc heuristic. `LlamaRnTokenData` and `LlamaRnCompletionResult` preserve typed `top_logprobs` and entropy fields so a custom C++ JSI TurboModule can drop in later without changing callers.

## 3-way golden parity (Python, Kotlin, TypeScript)

The TypeScript core in `../packages/offline-first-core-ts` is verified against the shared golden vectors at `../shared/offline_first/golden_vectors_v1.json` (and reference `v12_grpo_q4km_calibrator.json` weights) – matching the Python reference implementation and Kotlin Android module within `<= 1e-12` on both entropy-present and entropy-absent calibrator branches.

Run both pure-Node test suites (no simulator or native build required):

```bash
# 1. Core golden parity tests (12 tests: calibrator <= 1e-12, privacy firewall, Plan-First, online synthesis, diff, claim renderer)
cd ../packages/offline-first-core-ts
npm test

# 2. React Native coordinator, multi-turn + cross-turn PII, manifest parity, SQLite store, search gateway, and HIG/WCAG design-system tests (33 tests)
cd ../../react-native
npm test && npm run typecheck
```
