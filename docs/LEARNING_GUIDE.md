# Android-to-AI Systems Learning Guide (`mobile-hybrid-ai-router`)

> **Who this guide is for**: An Android engineer transitioning into **applied AI / mobile AI systems engineering** (targeting teams such as Google DeepMind, Meta Reality Labs / GenAI, Apple, or edge-AI startups). This learning guide walks through every machine-learning, systems, backend, and evaluation concept implemented in this repository—translating AI jargon into Android mental models, mapping every concept to concrete code files, and giving you interview-ready explanations grounded in real measured numbers.

---

## 1. The Big-Picture Mental Model (Android Dev → Applied AI)

If you have built an offline-first Android app with **Room** (local cache) + **Retrofit/OkHttp** (remote API), you already understand 70% of hybrid AI architecture:

- **On-device LLM (`LiteRtLmEngine`)** ≈ Local cache: `$0.00` API cost, works offline, keeps private user data on-device, fast Time-to-First-Token (**TTFT**), limited world knowledge and context window.
- **Cloud Research Agent (`backend/`)** ≈ Remote network call: high reasoning depth + live web search + verified citations, but adds network RTT, search/LLM API cost, and privacy surface area.
- **The Hybrid Router (`:router-core` / `router_core/`)** ≈ Smart traffic controller: replaces a naive TTL cache check with a **calibrated lightweight ML classifier** wrapped inside **deterministic privacy, connectivity, thermal, battery, and memory guardrails**.

---

## 2. Complete 6-Hop End-to-End Request Walkthrough

Trace what happens from the moment a user taps **Send** on an Android phone to how the system is scientifically benchmarked:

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

## 3. Applied ML & Evaluation Concepts (Zero Jargon Left Unexplained)

### 3.1 Why TF-IDF + 18 Dense Structural Features Beat a Neural Network Here
A common beginner instinct is to call a cloud LLM—or bundle a 100 MB neural encoder—just to decide where to route a query. That destroys latency and battery savings before generation even starts.

Instead, `evals/src/router_evals/training/train_router.py` trains a **4-class Multinomial Logistic Regression** (`LOCAL_TRANSFORM`, `LOCAL_SIMPLE_QA`, `CLOUD_FRESHNESS`, `CLOUD_COMPLEX_RESEARCH`) over:
1. **Explicit TF-IDF n-grams** (`3,500` terms: `2,000` word 1–2 grams + `1,500` character 3–4 grams) with sublinear term frequency `1 + ln(count)` and L2 normalization—capturing phrasing nuances and morphological clues quickly.
2. **18 standardized dense structural features** (`router_core/src/router_core/features.py`): log char/word lengths, sentence/list/newline counts, code-markup ratio, embedded text-block indicators (which tell the router *"Summarize this 2026 article..."* is a local transform rather than a live web lookup!), URL counts, recent years (`2024–2029`), recency cues, comparative research cues, citation cues, local-transform prefixes, and estimated token ratio.

**The empirical ablation proof** (`evals/results/training_report.json`):
- We trained a 1-hidden-layer neural `MLP(32)` on the exact same features. It needed **8.01× more parameters** (`112,740` vs `14,076`) and scored *lower* on validation Macro-F1 (**`0.8961`** vs **`0.9412`**).
- On the 150 held-out prompts (`evals/results/router_eval_summary.md`), our calibrated linear router hits **`97.33%`** routing accuracy vs **`86.67%`** for a strong keyword/length heuristic (**`84.0%`** vs **`52.0%`** on the hardest `edge_cases` bucket), runs in **`0.62 ms` P95 on Kotlin JVM** (`2.26 ms` P95 in pure Python), needs zero ML runtime dependencies just to route, and gives exact additive feature weights for the Android "Why?" rationale card.

### 3.2 Probability Calibration & Temperature Scaling (`ECE` & `Brier Score`)
Raw classifier outputs are often miscalibrated—predicting `p_cloud = 0.95` when the true error rate is 25%. If your probabilities lie, any routing threshold `tau` or cascading confidence band becomes guesswork.

- **Temperature scaling** divides every raw class logit `z_k` by a single learned scalar `T > 0` before applying softmax: `softmax(z / T)`. We fit `T = 1.0543` strictly on the held-out validation split (`136` prompts) by minimizing Negative Log-Likelihood (NLL) so class rankings never change while probabilities align with reality.
- **Expected Calibration Error (ECE)** bins predictions by confidence and measures the average gap between predicted probability and observed frequency (`ECE = 0.0366` on the 150 held-out prompts—meaning probabilities are accurate within ~3.7 percentage points).
- **Brier score** measures mean squared probability error (`0.0272` binary on held-out prompts; lower is better).
- Because `p_cloud` is well-calibrated, our **tri-zone cascading policy** (`tau_low = 0.38`, `tau_high = 0.62` in `shared/router_model/policy_defaults_v1.json`) works cleanly: confident local (`<= 0.38`) stays local, confident cloud (`>= 0.62`) escalates immediately, and uncertain prompts (`0.38 < p_cloud < 0.62`) attempt local first and pass the generated text through `CascadeEvaluator` (`router_core/src/router_core/cascade.py`) to catch refusals, 4-gram repetition loops, degenerate shortness, or low token logprobs before escalating once to cloud.

### 3.3 Zero-Leakage Train / Validation / Eval Splits
If you tune vocabulary, regexes, or thresholds on your benchmark set, your accuracy is inflated and fails in production.

- We enforce strict separation between `evals/datasets/router_train_val.jsonl` (`680` prompts, stratified 80/20 split, `seed = 42`) and `evals/datasets/benchmark_prompts.jsonl` (`150` held-out prompts = 25 × 6 strata).
- `evals/tests/test_no_data_leakage.py` checks all `102,000` `(train_val, benchmark)` pairs for **0 exact normalized overlaps**, **0 identical token sequences**, and **max word-trigram Jaccard `< 0.50`** (measured **`0.2273`**).
- `shared/router_model/router_model_v1.json` records `train_dataset_sha256` proving cryptographically which file trained the model.

### 3.4 Pareto Frontiers & Provenance Honesty
In applied AI systems, there is rarely one "best" setting—there is a **Pareto frontier** trading off **accuracy** against **cost per 1,000 queries (USD)** and **P95 latency (ms)**.

- By sweeping the routing threshold `tau` from `0.05` to `0.95` (`evals/src/router_evals/benchmark/run_benchmarks.py`), we trace the entire trade-off curve in `evals/results/pareto_frontier.svg` and `evals/results/pareto_frontier.png`: lower `tau` reduces missed cloud escalations (FNR) at higher cost; higher `tau` saves money and keeps more traffic on-device at the cost of higher FNR.
- **Honest Benchmark Provenance (Zero Fabrication)**: Every artifact separates three provenance tiers clearly:
  1. **`[MEASURED]`**: Direct execution of `router_core` / Kotlin `:router-core` (150-prompt routing accuracy, FPR, FNR, Macro-F1, ECE, Brier score, router latency, zero-leakage checks).
  2. **`[MODELED FROM PROFILE]`**: Combines `[MEASURED]` routing decisions with transparent mobile/cloud timing assumptions in `evals/datasets/hardware_profiles.json` and `shared/router_model/pricing_v1.json` (explicitly counting **both** LLM token cost and web-search API cost, since Tavily/Brave search dominates `$11.36` of the `$11.61/1k` Always-Cloud spend!).
  3. **`[LIVE_MEASURED]`**: Real runtime numbers collected from a live backend (`evals/src/router_evals/benchmark/e2e_live_bench.py`) or physical Android phone traces (`evals/src/router_evals/benchmark/android_import.py`; see [ON_DEVICE_VERIFICATION.md](./ON_DEVICE_VERIFICATION.md)).

---

## 4. Mobile & Android Systems Engineering Meets AI

### 4.1 LiteRT-LM (`0.18.0`), Quantization & Memory Constraints
- **Why LiteRT-LM instead of MediaPipe `tasks-genai`**: MediaPipe `tasks-genai` is deprecated in favor of **Google AI Edge LiteRT-LM (`com.google.ai.edge.litertlm:litertlm-android:0.18.0`)**, which runs INT4/INT8 quantized `.litertlm` weights directly on mobile GPU (OpenCL) or CPU.
- **Why weights live in `filesDir/models/`, never APK `assets/`**: Even a quantized 0.6B–1B INT4 model is `400–800 MB`. Packing weights inside APK `assets/` exceeds Play Store limits and bloats install size for every user. `android/ondevice-llm/src/main/kotlin/com/hybridai/router/ondevice/ModelManager.kt` manages resumable HTTP `206` downloads, atomic temp-to-final renames, SHA-256 verification, and free RAM/disk preflight checks.
- **Native C++ Lifecycle & Concurrency (`LiteRtLmEngine.kt`)**: Unlike stateless REST calls, an on-device LLM holds native C++ KV-cache and GPU buffers on a single session. `android/ondevice-llm/src/main/kotlin/com/hybridai/router/ondevice/LiteRtLmEngine.kt` binds the native `Engine` + `Conversation` to a single-thread executor with automatic `Backend.GPU() → Backend.CPU()` fallback and enforces `cancelProcess() → settle → conversation.close() → engine.close()` so rapid coroutine cancellations in `RouterViewModel.kt` never cause JNI double-close crashes.

### 4.2 TTFT vs. Total Latency & Decode Throughput (`tok/s`)
LLM latency has two distinct phases users *feel* differently:
- **Prefill → Time-to-First-Token (TTFT)**: Processing all input prompt tokens in parallel before emitting token #1. On-device models shine here (~235 ms P50 modeled vs ~873 ms for a multi-step cloud web-research agent that must plan, search, and fetch pages before streaming).
- **Decode → Total Latency & `decode_tps` (tokens/sec)**: Autoregressive token-by-token generation, memory-bandwidth bound on mobile RAM/GPU. Measured strictly with monotonic `SystemClock.elapsedRealtimeNanos()` (never wall-clock `System.currentTimeMillis()`, which jumps on NTP sync).

### 4.3 Android Telemetry Gotchas (`ADPF`, Captive Portals, Memory)
- **ADPF Thermal Headroom (`PowerManager.getThermalHeadroom(10)`)**: `ThermalTelemetryProvider.kt` polls thermal headroom on a `>= 10s` monotonic cache (calling more often returns `NaN`), guards `NaN`/`0f`, and avoids the IEEE-754 `Float`-to-`Double` trap (`0.95f` widens to `0.949999988...`, which would silently miss `>= 0.95` without decimal normalization!). When thermal status hits `SEVERE` (or `MODERATE` on cloud-leaning prompts), L4 offloads heavy inference off the hot phone to the cloud.
- **Captive Portals (`ConnectivityManager`)**: Hotel and airport Wi-Fi report `NET_CAPABILITY_INTERNET` *without* `NET_CAPABILITY_VALIDATED`. `NetworkTelemetryProvider.kt` requires **both** capabilities; otherwise L3 immediately routes locally instead of hanging for a 15-second HTTP timeout.
- **Android 14+ Memory Pressure**: `TRIM_MEMORY_RUNNING_*` callbacks stopped firing reliably on Android 14+, so we read `ActivityManager.MemoryInfo` + `Debug.MemoryInfo.totalPss` directly and offload when available RAM drops below `512 MB`.

### 4.4 Pure Kotlin KMP-Ready `:router-core` & Cross-Language Parity
- `android/router-core/` is a pure `kotlin("jvm")` module with **zero `android.*` imports**, ready for Kotlin Multiplatform (iOS/Desktop) reuse.
- Both Python `router_core/` and Kotlin `:router-core` pass all **90 golden conformance vectors** (`shared/conformance/golden_routing_cases.json`) and all **150 held-out prompts** with **`max |Δp| <= 1e-16`** (10 orders of magnitude tighter than the `1e-6` contract!).
- Two cross-language traps we explicitly solved: (1) Python counts **Unicode code points** while JVM `String.length` counts **UTF-16 code units** (emojis shift PII spans without `codePointCount`), and (2) Kotlin's `RegexOption.IGNORE_CASE` enables `UNICODE_CASE`, diverging from Python `re.ASCII` unless compiled with `Pattern.CASE_INSENSITIVE`.

---

## 5. Cloud Research Agent, Security & Privacy-by-Design

### 5.1 FastAPI SSE Streaming Over `POST` (`/v1/research/stream`)
- Because LLM output flows unidirectionally server→client after submitting a JSON prompt, **Server-Sent Events (`text/event-stream`) over `POST`** beats WebSockets and polling: it traverses mobile carrier HTTP/2 proxies cleanly, emits structured stage events (`status → sources → delta* → done | error`), lets Android OkHttp measure exact client TTFT on the first `delta`, and keeps pre-stream failures (`503 LLM_PROVIDER_UNCONFIGURED` when keys are unset—zero fake answers!) as standard HTTP JSON envelopes (see [API_CONTRACT.md](./API_CONTRACT.md)).

### 5.2 SSRF-Safe Fetching, Compression Bombs & Citation Verification
- **SSRF & DNS Rebinding (`backend/src/research_backend/fetcher.py`)**: A web-research agent fetches *untrusted URLs* from search results or prompt-injected text. Our fetcher resolves DNS up front, blocks private RFC 1918 networks, loopback (`127.0.0.0/8`, `::1`), and cloud metadata endpoints (`169.254.169.254`, `fe80::/10`), re-validates every HTTP redirect hop, and pins the resolved IP at the socket layer so DNS cannot flip mid-request.
- **Bounded Incremental Decompression (`backend/src/research_backend/http_bounds.py`)**: Caps raw and decompressed bytes incrementally across the page fetcher, all 6 search adapters, and the LLM client to block `gzip, gzip` decompression bombs.
- **Citation Verification (`backend/src/research_backend/citations.py`)**: Uses a linear-time CommonMark-aware scanner to strip hallucinated out-of-range `[n]` markers while preserving code blocks (`arr[1]`) and Markdown links (`[1](url)`).

### 5.3 On-Device PII Protection & The 3 Privacy Routing Modes
`router_core/src/router_core/pii.py` and Kotlin `:router-core` run portable, checksum-validated detectors (Luhn credit cards, ISO 7064 Mod-97-10 IBAN across 79 countries, Mod-10 ABA routing, SSA-rule SSN, emails, phones, API keys/JWT/PEM) strictly on-device using `O(K log K)` overlap resolution and `-Xss256k` stack-safe regexes.

L2 Privacy Policy enforces three explicit modes (`shared/router_model/policy_defaults_v1.json`):
1. **`strict_local` (default)**: High-risk PII is hard-pinned to `LOCAL`, or returns `BLOCKED_PRIVACY_NO_LOCAL` if no local model is loaded—guaranteeing zero raw PII ever touches the network.
2. **`redact_then_cloud`**: Deterministically replaces sensitive spans with `[REDACTED_<TYPE>_<N>]` (keeping the raw redaction map strictly in-memory on device, never persisted to telemetry JSONL) and strips placeholders from web-search sub-queries in the backend planner.
3. **`allow_cloud`**: Explicit user opt-in with an unmistakable UI warning badge.

---

## 6. Applied AI Interview Talking Points & Q&A (Android Dev → AI Systems)

Use these concrete talking points when explaining this project to recruiters, hiring managers, or systems interviewers at Meta, DeepMind, or edge-AI teams:

1. **Q: Why didn't you use an LLM (or a neural transformer) to route queries?**
   - *Answer*: Routing sits on the critical path of every query—calling a cloud LLM or heavy neural encoder burns latency and battery before token #1. Our ablation (`evals/results/training_report.json`) proved calibrated 4-class Multinomial Logistic Regression over word+char TF-IDF and 18 engineered signals outperformed an `MLP(32)` (`0.9412` vs `0.8961` Macro-F1) with **8× fewer parameters**, **`0.62 ms` P95 on Kotlin JVM**, additive UI explainability, and zero runtime ML dependencies.
2. **Q: How did you prevent your benchmark from gaming itself?**
   - *Answer*: Strict zero-leakage separation between `router_train_val.jsonl` (`680` prompts) and `benchmark_prompts.jsonl` (`150` prompts across 6 buckets), enforced by automated exact + trigram Jaccard tests (`max Jaccard = 0.2273 < 0.50`), SHA-256 dataset binding in `router_model_v1.json`, an honest non-strawman heuristic baseline (`86.67%` vs our `97.33%`), and explicit `[MEASURED]` vs `[MODELED FROM PROFILE]` vs `[LIVE_MEASURED]` provenance labels.
3. **Q: What surprised you most about hybrid mobile AI cost and latency?**
   - *Answer*: Web-search API calls (`$0.008`/query × 2 queries = `$11.36/1k` out of `$11.61/1k` Always-Cloud total) dwarf fast cloud LLM token cost (`$0.25/1k`)! Routing 61.3% of queries locally cuts total spend by **45.4%** (`$6.34/1k`) while improving median TTFT by **3.2×** (`273 ms` vs `873 ms` modeled).
4. **Q: What Android-specific systems challenges come up when shipping real on-device LLMs?**
   - *Answer*: Four concrete ones we engineered around: (a) native C++ LiteRT-LM session lifecycle & coroutine-cancellation race safety (`LiteRtLmEngine.kt` + `RouterViewModel.kt`), (b) keeping `.litertlm` weights out of APK `assets/` via resumable SHA-256-verified downloads into `filesDir/models/`, (c) real sensor gotchas (`PowerManager.getThermalHeadroom` 10s throttle & `0.95f` Float widening, `NET_CAPABILITY_VALIDATED` captive portals, Android 14+ PSS memory), and (d) JVM `-Xss256k` stack-safe regexes + UTF-16 vs Unicode code-point parity with Python.
5. **Q: How does privacy work when a query contains PII and still needs live web research?**
   - *Answer*: L2 privacy runs strictly before the ML classifier: `strict_local` (default) never lets PII leave the device (blocking rather than leaking if no local model is loaded), while `redact_then_cloud` replaces checksum-validated PII on-device with `[REDACTED_<TYPE>_<N>]` and strips those tokens before web search—while keeping the raw mapping solely in device RAM and excluded from `TelemetryExporter` JSONL files.
6. **Q: Why is your web-research backend hardened against SSRF and decompression bombs?**
   - *Answer*: Any LLM agent that fetches web pages from search results is an untrusted-URL fetcher—an attacker can serve redirects to `169.254.169.254` (cloud metadata), exploit DNS rebinding, or return a 300-byte double-gzip bomb expanding to 200 MB. Pinning resolved public IPs at the socket layer and bounding incremental decompression turns a portfolio demo into production-grade agent infrastructure.

---

## 7. Suggested Self-Study Path (Hands-On Exercises)

1. **Trace one prompt in Python**: Run `make eval` (via [`Makefile`](../Makefile)) and inspect a few rows of `evals/results/per_prompt_results.csv`—especially the `edge_cases` bucket where the heuristic fails (`52%`) and the ML router succeeds (`84%`).
2. **Inspect the architecture trade-offs**: Read [ARCHITECTURE.md](./ARCHITECTURE.md) and [API_CONTRACT.md](./API_CONTRACT.md) alongside `router_core/src/router_core/policy.py` and `android/router-core/src/main/kotlin/com/hybridai/router/core/RoutingPolicyEngine.kt` side-by-side to see how identical Python and Kotlin implementations stay within `1e-17` probability parity.
3. **Profile on your own Android phone**: Follow [ON_DEVICE_VERIFICATION.md](./ON_DEVICE_VERIFICATION.md) to install `app-debug.apk`, load a `.litertlm` model, toggle GPU vs CPU, export session JSONL, and import `[LIVE_MEASURED]` traces with `android_import.py`.
