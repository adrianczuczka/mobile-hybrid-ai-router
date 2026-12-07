# Android-to-AI Systems Learning Guide (`mobile-hybrid-ai-router`)

> **Who this guide is for**: An Android engineer transitioning into **applied AI / mobile AI systems engineering** (targeting teams like Google DeepMind, Meta Reality Labs / GenAI, Apple, or edge-AI startups) who **doesn't have an ML background yet**. Every single ML and AI term—like *TF-IDF*, *logistic regression*, *ablation*, *logits*, *temperature scaling*, *ECE*, *Jaccard*, *Pareto frontier*, *quantization*, *TTFT*, *SSE*, and *SSRF*—is explained from scratch in plain English using Android analogies, concrete mini-examples, real files in this repo, and interview-ready explanations.

---

## 1. Plain-English Glossary (Start Here If ML Terms Feel Foreign)

Before looking at code, here is a cheat sheet of the AI/ML words used throughout this repo—no math degree required:

| Term | Plain-English Meaning | Android / Everyday Analogy |
|---|---|---|
| **Feature** | A number you extract from text so math can work on it (e.g., word count = `14`, has a `?` = `1`). | Fields in a Kotlin `data class` extracted from a raw `String`. |
| **TF-IDF** *(Term Frequency – Inverse Document Frequency)* | A classic way to turn text into numbers that scores **how informative each word is**. Common filler words (`"the"`, `"is"`) get a tiny score; distinctive words (`"benchmark"`, `"summarize"`, `"today"`) get a high score. | Like search ranking: `"the"` appears everywhere so it tells you nothing; `"RecyclerView"` is rare so it strongly signals an Android question. |
| **n-gram** *(word 1–2g, char 3–4g)* | Chunks of `n` words or characters in a row. Word 2-grams of `"stock price today"` are `["stock price", "price today"]`. Char 3-grams of `"price"` include `"pri"`, `"ric"`, `"ice"` (helps with typos/plurals). | Sliding window `.windowed(2)` over a list of words or characters. |
| **Multinomial Logistic Regression** | A fast, simple ML classifier: for each of our 4 categories, it multiplies each feature by a learned **weight**, adds them up into a score, and picks the highest probability. | A weighted scoring function (`score = sum(feature * weight) + bias`) whose weights were tuned automatically on labeled examples instead of guessed by hand. |
| **Logit** | The raw, unnormalized score a model outputs for each class before turning them into percentages (e.g. `[-1.2, 0.3, 2.8, 0.1]`). | Raw points before converting to percentages out of 100%. |
| **Softmax** | The formula that converts raw scores (**logits**) into clean probabilities that are all between `0` and `1` and sum to `100%`. | Normalizing a list of positive scores so they add up to `1.0`. |
| **Calibration & Temperature Scaling** | Making sure a model's confidence matches reality (if it says "80% sure," it should actually be right ~80% of the time). **Temperature scaling** divides all logits by one tuned number `T` to calm down overconfident scores. | Fixing a weather app that says "99% chance of rain" on days it only rains 70% of the time. |
| **ECE & Brier Score** | Two error scores measuring how honest a model's probabilities are. **Lower is better** (`0.0` = perfectly calibrated). | Like measuring how far off a thermometer is from the real temperature. |
| **Macro-F1** | An accuracy-like score (`0.0` to `1.0`, higher is better) that grades all 4 classes equally so a model can't cheat by only getting easy classes right. | Averaging your test grade across all 4 subjects equally instead of letting one easy class hide a failing one. |
| **Ablation** | A controlled experiment where you **change or swap ONE piece** of your system (e.g., swapping our simple linear model for a neural network) while keeping everything else identical, to prove whether that piece actually helps. | Running an A/B benchmark in Android (e.g., swapping RecyclerView vs Compose on the exact same dataset) to prove which one is faster with data instead of opinions. |
| **Train / Validation / Held-Out Eval Split** | Splitting your labeled prompts into 3 strictly separate buckets: **Train** (the model studies these), **Validation** (you tune knobs like `T` here), and **Held-Out Eval** (locked in a vault until the very end to grade honestly). | Practice problems (Train), mock exam (Validation), and the real final exam you never peeked at (Held-Out Eval). |
| **Data Leakage & Jaccard Similarity** | **Data leakage** = accidentally having test questions (or near-copies) in your training set, which fakes high scores. **Jaccard** measures word-chunk overlap (`0.0` = totally different, `1.0` = identical). | Memorizing leaked exam questions instead of actually learning the subject. |
| **Pareto Frontier** | The curve of best possible trade-offs when two goals fight each other (here: **higher accuracy** vs **lower cloud cost & latency**). Every point on the curve means you can't improve one metric without paying in the other. | Phone battery vs screen brightness slider—there's no free lunch, only the best curve of trade-offs. |
| **Quantization (`INT4` / `INT8`)** | Shrinking an LLM's weights from 16-bit/32-bit floats down to 4-bit or 8-bit integers so a model fits inside phone RAM and runs much faster, with only a small quality drop. | Compressing a 4K PNG into WebP so it loads fast on mobile without looking blurry. |
| **Prefill, Decode & TTFT** | Running an LLM has two phases: **Prefill** reads your whole prompt at once → produces token #1 (**TTFT** = Time-To-First-Token, how snappy it feels). **Decode** generates the answer one token at a time (**tok/s**). | Waiting for the first video frame to appear (TTFT) vs smooth playback frame rate (decode tok/s). |
| **Cascading Router** | When the router isn't sure (`p_cloud` in the middle zone), it **tries the free local model first**, inspects the answer for signs of struggle (refusal, looping, gibberish), and only calls the cloud if needed. | Trying your local Room cache first, and only calling Retrofit if the local result is stale or incomplete. |
| **SSE (Server-Sent Events)** | A simple one-way HTTP streaming format (`text/event-stream`) where the server pushes chunks as they're ready instead of waiting for the full response. | Like a Kotlin `Flow<String>` coming straight over an OkHttp HTTP response body. |
| **SSRF (Server-Side Request Forgery)** | A security attack where someone tricks your backend server into fetching an internal/private URL (like `127.0.0.1` or cloud metadata `169.254.169.254`) to steal secrets. | Like an app blindly opening a `file://` or internal `intent://` link from untrusted user input. |

---

## 2. The Big-Picture Mental Model (Android Dev → Applied AI)

If you have built an offline-first Android app with **Room** (local cache) + **Retrofit/OkHttp** (remote API), you already understand 70% of hybrid AI architecture:

- **On-device LLM (`LiteRtLmEngine`)** ≈ Local cache: `$0.00` API cost, works offline, keeps private user data on-device, fast Time-to-First-Token (**TTFT**), limited world knowledge and context window.
- **Cloud Research Agent (`backend/`)** ≈ Remote network call: deep multi-step reasoning + live web search + verified citations, but adds network RTT, search/LLM API cost, and privacy surface area.
- **The Hybrid Router (`:router-core` / `router_core/`)** ≈ Smart traffic controller: replaces a naive cache TTL check with a **calibrated lightweight ML classifier** wrapped inside **deterministic privacy, connectivity, thermal, battery, and memory guardrails**.

---

## 3. Complete 6-Hop End-to-End Request Walkthrough

Follow one user prompt from tapping **Send** on an Android phone all the way to how we benchmark the whole system:

```text
[Hop 1] Jetpack Compose UI (:app)
   RouterViewModel + HybridQueryOrchestrator
        │
        ▼
[Hop 2] Live Android Device Sensors (:telemetry)
   BatteryManager + PowerManager ADPF Thermal + ConnectivityManager + ActivityManager/PSS
        │  produces DeviceContext snapshot
        ▼
[Hop 3] Pure Kotlin KMP-Ready Router (:router-core, parity <= 1e-6 with Python router_core)
   L1 Input → L2 PII Checksum Scanner → L3 Network → L4 Thermal/Battery/RAM
   → L5 Context Window → L6 Calibrated ML Classifier (<1 ms) → L7 Post-Local Cascade
        │
        ├── LOCAL / LOCAL_THEN_CASCADE ───────────────────────┐
        │                                                     ▼
        │                                        [Hop 4] On-Device LiteRT-LM (:ondevice-llm)
        │                                          LiteRtLmEngine (0.18.0 GPU/CPU)
        │                                          .litertlm weights in filesDir/models/
        │                                          (optional L7 CascadeEvaluator check)
        │
        └── CLOUD / CASCADED / USER_DEEPENED ─────────────────┐
                                                              ▼
                                                 [Hop 5] FastAPI Cloud Research Agent (backend/)
                                                   POST /v1/research/stream (SSE)
                                                   Planner → Async Search → SSRF-Safe Fetcher
                                                   → OpenAI-Compat Stream → Citation Verifier
        │
        ▼
[Hop 6] Zero-Leakage Evaluation, Pareto Frontier & On-Device Telemetry Import (evals/)
   150 held-out prompts (benchmark_prompts.jsonl) × hardware_profiles.json → Pareto plots
   + TelemetryExporter JSONL → android_import.py ([LIVE_MEASURED])
```

### Step-by-Step Code Map Across All 5 Subsystems

| Hop | Subsystem | Concrete Files to Read | What You Learn Here |
|---|---|---|---|
| **Hop 1** | `android/` (`:app`) | [`HybridQueryOrchestrator.kt`](../android/app/src/main/kotlin/com/hybridai/router/app/orchestrator/HybridQueryOrchestrator.kt), [`RouterViewModel.kt`](../android/app/src/main/kotlin/com/hybridai/router/app/ui/RouterViewModel.kt) | Orchestrating streaming `Flow`s, single-lock concurrency for native C++ cancellation, Routing Badge + rationale UI, and "Deepen in Cloud" |
| **Hop 2** | `android/` (`:telemetry`) | [`ThermalTelemetryProvider.kt`](../android/telemetry/src/main/kotlin/com/hybridai/router/telemetry/ThermalTelemetryProvider.kt), [`NetworkTelemetryProvider.kt`](../android/telemetry/src/main/kotlin/com/hybridai/router/telemetry/NetworkTelemetryProvider.kt), [`TelemetryExporter.kt`](../android/telemetry/src/main/kotlin/com/hybridai/router/telemetry/TelemetryExporter.kt) | Real Android ADPF thermal throttling, captive-portal detection, monotonic `elapsedRealtimeNanos()` TTFT/TPS timing, privacy-safe JSONL export |
| **Hop 3** | `shared/`, `router_core/`, `android/` | [`router_model_v1.json`](../shared/router_model/router_model_v1.json), [`features.py`](../router_core/src/router_core/features.py), [`classifier.py`](../router_core/src/router_core/classifier.py), [`pii.py`](../router_core/src/router_core/pii.py), [`policy.py`](../router_core/src/router_core/policy.py), [`cascade.py`](../router_core/src/router_core/cascade.py), [`MlRouterClassifier.kt`](../android/router-core/src/main/kotlin/com/hybridai/router/core/MlRouterClassifier.kt), [`RoutingPolicyEngine.kt`](../android/router-core/src/main/kotlin/com/hybridai/router/core/RoutingPolicyEngine.kt) | Single-source-of-truth JSON model export, calibrated linear classification, checksum-validated PII redaction, and `<= 1e-6` Python↔Kotlin numerical parity |
| **Hop 4** | `android/` (`:ondevice-llm`) | [`LiteRtLmEngine.kt`](../android/ondevice-llm/src/main/kotlin/com/hybridai/router/ondevice/LiteRtLmEngine.kt), [`ModelManager.kt`](../android/ondevice-llm/src/main/kotlin/com/hybridai/router/ondevice/ModelManager.kt) | Real Google AI Edge LiteRT-LM `0.18.0` GPU/CPU inference, JNI lifecycle ownership, INT4 memory budgets, and resumable `.litertlm` downloads |
| **Hop 5** | `backend/` | [`main.py`](../backend/src/research_backend/main.py), [`agent.py`](../backend/src/research_backend/agent.py), [`fetcher.py`](../backend/src/research_backend/fetcher.py), [`http_bounds.py`](../backend/src/research_backend/http_bounds.py), [`citations.py`](../backend/src/research_backend/citations.py), [`accounting.py`](../backend/src/research_backend/accounting.py) | FastAPI SSE streaming over POST, SSRF + DNS-pinning defense, decompression-bomb capping, CommonMark-safe citation verification, and LLM + search cost accounting |
| **Hop 6** | `evals/` | [`train_router.py`](../evals/src/router_evals/training/train_router.py), [`run_benchmarks.py`](../evals/src/router_evals/benchmark/run_benchmarks.py), [`e2e_live_bench.py`](../evals/src/router_evals/benchmark/e2e_live_bench.py), [`android_import.py`](../evals/src/router_evals/benchmark/android_import.py) | Zero-leakage dataset splits, post-hoc temperature scaling, MLP ablations, threshold sweeps, Pareto frontiers, and honest provenance reporting |

---

## 4. Applied ML & Evaluation Concepts — Step-by-Step With Mini-Examples

### 4.1 How the ML Router Actually Turns a Prompt Into a Decision (TF-IDF + 18 Dense Features)
Computers can't multiply strings, so before our classifier can decide **Local vs. Cloud**, `router_core/src/router_core/features.py` converts your prompt into a big array of numbers in two parts:

1. **Part A — TF-IDF (Word & Character Scores, 3,500 slots):**
   - Suppose a user types: `"Compare 2026 GPU benchmarks with citations"`.
   - First, we break it into **word 1–2 grams** (`"compare"`, `"2026"`, `"gpu"`, `"compare 2026"`, `"with citations"`, ...) and **character 3–4 grams** (`"comp"`, `"mpar"`, `"2026"`, `"cita"`, ...).
   - **TF (Term Frequency)** asks: *How often does this chunk appear in THIS prompt?* (using `1 + ln(count)` so repeating one word 20 times doesn't hijack the score).
   - **IDF (Inverse Document Frequency)** asks: *How rare is this chunk across all training prompts?* Words like `"the"` or `"this"` appear everywhere → low IDF. Words like `"citations"` or `"summarize"` appear mainly in one type of prompt → high IDF.
   - Multiplying `TF * IDF` and normalizing the vector to length `1.0` (L2 norm) gives a clean fingerprint of the prompt's wording.

2. **Part B — 18 Hand-Crafted Structural ("Dense") Features:**
   - Words alone can get fooled! For example: *"Summarize this 2026 article comparing two GPUs: [pasted paragraph]"* contains `"2026"` and `"comparing"`, which tricks naive keyword rules into calling the cloud.
   - So we also compute **18 simple numeric clues**: prompt length, word count, sentence count, question-mark count, code ratio, whether there's a pasted block of text (`embedded_block_indicator`), URL count, recent year count (`2024–2029`), recency cue count, comparative cue count, citation cue count, whether it starts with a local command like `"summarize"`/`"rewrite"` (`local_transform_prefix`), and estimated token ratio.

3. **Part C — Weighted Sum + Softmax (Multinomial Logistic Regression):**
   - Our classifier predicts 4 intent buckets: `LOCAL_TRANSFORM`, `LOCAL_SIMPLE_QA`, `CLOUD_FRESHNESS`, and `CLOUD_COMPLEX_RESEARCH`.
   - For each of the 4 buckets, `router_core/src/router_core/classifier.py` multiplies every active feature by a learned weight from `shared/router_model/router_model_v1.json`, sums them up + a bias = 4 raw scores (**logits**), divides by temperature `T`, and runs **softmax** to turn them into 4 probabilities that add to `100%`.
   - Finally, `p_cloud = p(CLOUD_FRESHNESS) + p(CLOUD_COMPLEX_RESEARCH)`.
   - **Bonus superpower:** Because it's just a weighted sum, we can sort the features with the largest positive/negative `feature * weight` and show the user *exact* reasons in the Android "Why?" card!

### 4.2 Why Our Simple Model Beat a Neural Network (What an "Ablation" Proves)
In ML engineering, an **ablation study** means changing *one* design choice while holding the dataset and test setup fixed, so you can prove your choice with numbers instead of hand-waving.

In `evals/src/router_evals/training/train_router.py` (results in `evals/results/training_report.json`), we ran an ablation comparing:
- **Our Linear Model (Multinomial Logistic Regression):** `14,076` weights → validation Macro-F1 = **`0.9412`**
- **A Neural Network (`MLP(32)` — 1 hidden layer of 32 neurons):** `112,740` weights (**8.01× larger**) → validation Macro-F1 = **`0.8961`** (*worse!*)

**Why did the simpler model win?** With ~680 labeled training prompts, a big neural network has too many knobs and starts memorizing quirks of the training set (**overfitting**). The simpler linear model generalizes better, runs in **`0.62 ms` P95 on Kotlin JVM** (`2.26 ms` in pure Python), needs zero ML libraries on Android just to route, and beats a strong keyword/length heuristic by **+10.67 percentage points** (`97.33%` vs `86.67%` overall; **`84.0%` vs `52.0%`** on tricky `edge_cases`).

### 4.3 Probability Calibration, Temperature Scaling & Cascading
Imagine a classifier outputs `p_cloud = 0.92`, yet when you check 100 prompts where it said `0.92`, only 70 actually needed the cloud. That model is **overconfident** (poorly calibrated).

- **Temperature scaling** fixes this with a single number `T > 0` fitted on the validation set (`136` prompts) by minimizing log-loss (NLL): we compute `softmax(logits / T)`.
  - If `T > 1` (ours is `T = 1.0543`), it gently softens overly sharp scores.
  - Because dividing all logits by the same positive number never changes which class is #1, **accuracy stays identical while probabilities become honest** (`ECE = 0.0366`, `Brier = 0.0272` on the 150 held-out prompts).
- Honest probabilities unlock our **3-zone cascading router** (`shared/router_model/policy_defaults_v1.json`):
  - `p_cloud <= 0.38` → confidently **LOCAL**
  - `p_cloud >= 0.62` → confidently **CLOUD**
  - `0.38 < p_cloud < 0.62` → **uncertain ("try local first, then cascade")**: run the free on-device model, then let `CascadeEvaluator` (`router_core/src/router_core/cascade.py`) check the answer for refusals (*"As an AI I don't have live info..."*), 4-gram repetition loops, degenerate shortness, or low token confidence — escalating to the cloud at most once if the local model struggled.

### 4.4 Zero-Leakage Train / Validation / Eval Splits
Think of this like exam integrity:
- **Train + Validation (`evals/datasets/router_train_val.jsonl`, 680 prompts):** Used to learn vocabulary, feature weights, regularization (`C = 2.0`), and temperature `T` (stratified 80/20 split, `seed = 42`).
- **Held-Out Eval (`evals/datasets/benchmark_prompts.jsonl`, 150 prompts = 25 × 6 strata):** Completely untouched during training.
- **Automated Leakage Guard (`evals/tests/test_no_data_leakage.py`):** Checks every single one of the `680 × 150 = 102,000` prompt pairs to verify **0 exact overlaps** and **max word-trigram Jaccard `< 0.50`** (ours is `0.2273`). Even `shared/router_model/router_model_v1.json` stores `train_dataset_sha256` so anyone can verify which file trained the model.

### 4.5 Pareto Frontiers & Honest Provenance
In real AI systems, you never optimize just one number—you balance **Accuracy** vs **Cost per 1,000 queries (USD)** vs **P95 Latency (ms)**.

- In `evals/src/router_evals/benchmark/run_benchmarks.py`, we sweep the cloud threshold `tau` from `0.05` (send almost everything to cloud) up to `0.95` (keep almost everything local) and plot the resulting **Pareto frontier** (`evals/results/pareto_frontier.svg` and `evals/results/pareto_frontier.png`).
- **Zero Fabrication (3 Explicit Provenance Labels):** We never mix real measurements with estimates silently:
  1. **`[MEASURED]`**: Computed directly by executing `router_core` / Kotlin `:router-core` on all 150 held-out prompts (routing accuracy, FPR, FNR, Macro-F1, ECE, Brier score, router latency, zero-leakage checks).
  2. **`[MODELED FROM PROFILE]`**: Combines `[MEASURED]` routing decisions with transparent mobile/cloud timing assumptions in `evals/datasets/hardware_profiles.json` and `shared/router_model/pricing_v1.json` (counting **both** LLM token cost and web-search API cost—revealing that Tavily web search accounts for `$11.36` of the `$11.61/1k` Always-Cloud bill!).
  3. **`[LIVE_MEASURED]`**: Real measurements from a live backend (`evals/src/router_evals/benchmark/e2e_live_bench.py`) or physical Android phone traces (`evals/src/router_evals/benchmark/android_import.py`; see [ON_DEVICE_VERIFICATION.md](./ON_DEVICE_VERIFICATION.md)).

---

## 5. Mobile & Android Systems Engineering Meets AI

### 5.1 LiteRT-LM (`0.18.0`), Quantization & Memory Budgets
- **Why LiteRT-LM instead of MediaPipe `tasks-genai`**: MediaPipe `tasks-genai` is deprecated; **Google AI Edge LiteRT-LM (`com.google.ai.edge.litertlm:litertlm-android:0.18.0`)** is Google's modern Android on-device LLM runtime supporting INT4/INT8 quantized `.litertlm` models on GPU (OpenCL) and CPU.
- **Why weights live in `filesDir/models/`, never APK `assets/`**: Even a small 0.6B–1B INT4 quantized model is `400–800 MB`. Bundling it inside APK `assets/` breaks Play Store size caps and wastes every user's storage. `android/ondevice-llm/src/main/kotlin/com/hybridai/router/ondevice/ModelManager.kt` handles HTTP `206` resumable downloads, atomic renames, SHA-256 verification, and RAM/disk preflight checks.
- **Native C++ Lifecycle Safety (`LiteRtLmEngine.kt`)**: Unlike stateless Retrofit calls, an on-device LLM holds native C++ KV-cache and GPU buffers on a single active session. `android/ondevice-llm/src/main/kotlin/com/hybridai/router/ondevice/LiteRtLmEngine.kt` serializes native calls on a single-thread executor with automatic `Backend.GPU() → Backend.CPU()` fallback and enforces `cancelProcess() → settle → conversation.close() → engine.close()` so rapid cancellations in `RouterViewModel.kt` never cause JNI double-close crashes.

### 5.2 TTFT vs. Total Latency & Decode Throughput (`tok/s`)
- **Prefill → Time-to-First-Token (TTFT):** Processing all prompt tokens before printing the first word. On-device models shine here (~235 ms P50 modeled vs ~873 ms for a cloud research agent that must plan, search, and fetch web pages before streaming).
- **Decode → Total Latency & `decode_tps`:** Generating words one token at a time (limited by phone memory bandwidth). Timed strictly with monotonic `SystemClock.elapsedRealtimeNanos()` (never wall-clock `System.currentTimeMillis()`, which can jump on clock sync).

### 5.3 Real Android Sensor Gotchas (`ADPF`, Captive Portals, Memory)
- **ADPF Thermal Headroom (`PowerManager.getThermalHeadroom(10)`):** `ThermalTelemetryProvider.kt` caches calls at `>= 10s` monotonic intervals (calling faster returns `NaN`), ignores `NaN`/`0f`, and handles IEEE-754 `Float` widening (`0.95f` widens to `0.949999988...` as a `Double`!). When the phone gets hot (`SEVERE`, or `MODERATE` on cloud-leaning prompts), L4 offloads work to the cloud to protect battery and prevent OS throttling.
- **Captive Portals (`ConnectivityManager`):** Hotel/airport Wi-Fi sets `NET_CAPABILITY_INTERNET` *without* `NET_CAPABILITY_VALIDATED`. `NetworkTelemetryProvider.kt` checks **both** so L3 immediately falls back to local instead of hanging for 15 seconds.
- **Android 14+ Memory:** `TRIM_MEMORY_RUNNING_*` callbacks stopped firing reliably on Android 14+, so we check `ActivityManager.MemoryInfo` + `Debug.MemoryInfo.totalPss` directly and offload if free RAM drops below `512 MB`.

### 5.4 Pure Kotlin KMP-Ready `:router-core` & Cross-Language Parity
- `android/router-core/` is pure `kotlin("jvm")` with **zero `android.*` imports** (ready for Kotlin Multiplatform / iOS later).
- Python `router_core/` and Kotlin `:router-core` agree to **`max |Δp| <= 1e-16`** across all **90 golden vectors** (`shared/conformance/golden_routing_cases.json`) and all **150 held-out prompts** (far tighter than the `1e-6` contract).
- Two subtle traps we fixed: (1) Python counts **Unicode code points** (`🚀` = 1) while JVM `String.length` counts **UTF-16 code units** (`🚀` = 2), so Kotlin uses `codePointCount` for PII spans; (2) Kotlin's `RegexOption.IGNORE_CASE` enables `UNICODE_CASE`, so we use `Pattern.compile(pat, Pattern.CASE_INSENSITIVE)` to match Python `re.ASCII`.

---

## 6. Cloud Research Agent, Security & Privacy-by-Design

### 6.1 FastAPI SSE Streaming Over `POST` (`/v1/research/stream`)
Because LLM tokens flow one-way (server → phone) after sending a JSON prompt, **SSE (`text/event-stream`) over `POST`** works cleanly through mobile carrier HTTP/2 proxies, emits typed progress stages (`status → sources → delta* → done | error`), lets Android OkHttp measure exact client TTFT on the first `delta`, and keeps pre-stream failures (`503 LLM_PROVIDER_UNCONFIGURED` when keys are unset—zero fake demo answers) as standard HTTP JSON errors (see [API_CONTRACT.md](./API_CONTRACT.md)).

### 6.2 SSRF-Safe Fetching, Compression Bombs & Citation Verification
- **SSRF & DNS Rebinding (`backend/src/research_backend/fetcher.py`):** Because a research agent fetches *untrusted URLs* from web search, our fetcher resolves DNS first, blocks private RFC 1918 networks, loopback (`127.0.0.1`, `::1`), and cloud metadata (`169.254.169.254`, `fe80::/10`), re-validates every HTTP redirect hop, and pins the resolved public IP at the socket layer so DNS cannot flip mid-request.
- **Bounded Incremental Decompression (`backend/src/research_backend/http_bounds.py`):** Caps compressed and decompressed bytes incrementally across the fetcher, all 6 search adapters, and the LLM client to stop `gzip, gzip` memory bombs.
- **Citation Verification (`backend/src/research_backend/citations.py`):** Linear-time CommonMark-aware scanner strips hallucinated out-of-range `[99]` citations without breaking code blocks (`arr[1]`) or Markdown links (`[1](url)`).

### 6.3 On-Device PII Detection & The 3 Privacy Routing Modes
`router_core/src/router_core/pii.py` and Kotlin `:router-core` run checksum-validated detectors (Luhn credit cards, 79-country ISO 7064 Mod-97-10 IBAN, Mod-10 ABA routing, SSA SSN, emails, phones, API keys/JWT/PEM) on-device using `O(K log K)` overlap resolution and `-Xss256k` stack-safe regexes.

L2 Privacy Policy enforces three explicit modes (`shared/router_model/policy_defaults_v1.json`):
1. **`strict_local` (default):** High-risk PII is forced `LOCAL`, or returns `BLOCKED_PRIVACY_NO_LOCAL` if no local model is loaded—zero cloud leaks.
2. **`redact_then_cloud`:** Replaces sensitive spans on-device with `[REDACTED_<TYPE>_<N>]` (raw redaction map stays in device RAM only, never written to telemetry JSONL) and strips placeholders from web-search sub-queries in the backend planner.
3. **`allow_cloud`:** Explicit user opt-in with a clear UI warning badge.

---

## 7. Applied AI Interview Talking Points & Q&A (Android Dev → AI Systems)

Use these concrete, jargon-free talking points when talking to recruiters, hiring managers, or systems interviewers at Meta, DeepMind, Apple, or edge-AI teams:

1. **Q: Why didn't you use an LLM or neural network to route queries?**
   - *Answer*: Routing runs before token #1 on every request. In our controlled **ablation** (`evals/results/training_report.json`), a simple calibrated 4-class linear model over TF-IDF + 18 structural clues actually *beat* a neural `MLP(32)` (`0.9412` vs `0.8961` Macro-F1) using **8× fewer weights**, ran in **`0.62 ms` P95 on Kotlin JVM**, required zero extra ML runtimes, and exposed exact per-feature explanations in the Android UI.
2. **Q: How did you make sure your benchmark wasn't cheating?**
   - *Answer*: Strict zero-leakage separation between training (`680` prompts) and held-out evaluation (`150` prompts across 6 buckets), enforced by automated exact + trigram Jaccard tests (`max Jaccard = 0.2273 < 0.50`), SHA-256 dataset binding in `router_model_v1.json`, a fair non-strawman keyword/length baseline (`86.67%` vs our `97.33%`), and explicit `[MEASURED]` vs `[MODELED FROM PROFILE]` vs `[LIVE_MEASURED]` provenance tags.
3. **Q: What surprised you most about hybrid mobile AI cost and latency?**
   - *Answer*: Web-search API calls (`$11.36/1k`) dwarfed fast cloud LLM token cost (`$0.25/1k`) by ~45×! Routing ~61% of prompts locally cuts total cost by **45.4%** (`$6.34/1k`) while cutting median TTFT by **3.2×** (`273 ms` vs `873 ms` modeled).
4. **Q: What Android-specific systems challenges come up when shipping real on-device LLMs?**
   - *Answer*: Four concrete ones we engineered around: (a) native C++ LiteRT-LM session lifecycle & coroutine-cancellation race safety (`LiteRtLmEngine.kt` + `RouterViewModel.kt`), (b) keeping `.litertlm` weights out of APK `assets/` via resumable SHA-256 downloads into `filesDir/models/`, (c) real sensor gotchas (`PowerManager.getThermalHeadroom` 10s throttle & `0.95f` Float widening, `NET_CAPABILITY_VALIDATED` captive portals, Android 14+ PSS memory), and (d) JVM `-Xss256k` stack-safe regexes + UTF-16 vs Unicode code-point parity with Python.
5. **Q: How does privacy work when a prompt contains PII and still needs live web search?**
   - *Answer*: L2 privacy runs strictly before the ML classifier: `strict_local` (default) pins PII locally (or blocks if no local model is loaded), while `redact_then_cloud` replaces checksum-validated PII on-device with `[REDACTED_<TYPE>_<N>]`, keeps the raw mapping solely in device RAM (excluded from `TelemetryExporter` JSONL), and strips placeholders before hitting external search engines.
6. **Q: Why does a web-research backend need SSRF and compression-bomb protection?**
   - *Answer*: Any AI agent that fetches URLs from search results is an untrusted-URL fetcher—an attacker can redirect it to cloud metadata (`169.254.169.254`), use DNS rebinding, or send a 300-byte double-gzip bomb expanding to 200 MB. Socket-level IP pinning and bounded incremental decompression make the agent safe for real production traffic.

---

## 8. Hands-On Self-Study Path (Try These Yourself!)

1. **See TF-IDF & routing decisions live**: Run `make eval` (via [`Makefile`](../Makefile)) and open `evals/results/per_prompt_results.csv`—filter for `bucket == edge_cases` to see the exact tricky prompts where keyword rules fail (`52%`) and our calibrated ML model succeeds (`84%`).
2. **Read Python & Kotlin side-by-side**: Compare `router_core/src/router_core/classifier.py` with `android/router-core/src/main/kotlin/com/hybridai/router/core/MlRouterClassifier.kt` (alongside [ARCHITECTURE.md](./ARCHITECTURE.md) and [API_CONTRACT.md](./API_CONTRACT.md)) to see how both run the exact same JSON weights in under 2 ms.
3. **Test on your own Android phone**: Follow [ON_DEVICE_VERIFICATION.md](./ON_DEVICE_VERIFICATION.md) to install `app-debug.apk`, load a `.litertlm` model, toggle GPU vs CPU, export session JSONL, and import `[LIVE_MEASURED]` traces with `android_import.py`.
