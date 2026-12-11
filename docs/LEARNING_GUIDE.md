# Android-to-AI Systems Learning Guide (`mobile-hybrid-ai-router`)

> **The 2-Sentence Plain-English Summary**: This app acts like a smart traffic controller on your Android phone—it handles easy or private questions locally for free using an on-device AI, and only calls a slower, paid cloud research assistant when a question needs live internet facts or deep multi-step reasoning. This learning walkthrough is written specifically for **Android engineers transitioning into applied AI / mobile AI systems engineering** (targeting teams at Google DeepMind, Meta, Apple, or edge-AI startups) who have **zero ML background yet**—every single concept is explained from scratch using Android analogies, 3-line numerical toy examples, exact repo files, and interview-ready explanations.

> **Want the deep architectural comparison with Apple, Google, OpenAI & Anthropic?** Read our companion **[Hybrid Routing Deep-Think Guide](./ROUTING_DEEP_THINK.md)** right after finishing Section 4!

---

## 1. Plain-English Glossary (Start Here If ML Terms Feel Foreign)

Before looking at code, here is a cheat sheet of every AI/ML and systems word used throughout this repo—no math degree required:

| Term | Plain-English Meaning | Android / Everyday Analogy |
|---|---|---|
| **Feature** | A number extracted from text so math can work on it (e.g., word count = `14`, has a `?` = `1`). | Fields in a Kotlin `data class` parsed out of a raw `String`. |
| **TF-IDF** *(Term Frequency – Inverse Document Frequency)* | A classic recipe that scores **how informative each word is**. Filler words (`"the"`, `"is"`) get tiny scores; distinctive words (`"benchmark"`, `"summarize"`, `"today"`) get high scores. | Like search ranking: `"the"` appears everywhere so it tells you nothing; `"RecyclerView"` is rare so it screams "Android question." |
| **n-gram & Trigram** *(word 1–2g, char 3–4g)* | Chunks of `n` consecutive words or characters. A **trigram** is a 3-word chunk (e.g., `"stock price today"`). Word 2-grams of `"stock price today"` are `["stock price", "price today"]`. Char 3-grams of `"price"` include `"pri"`, `"ric"`, `"ice"` (helps with typos/plurals). | Kotlin's sliding window `.windowed(2)` or `.windowed(3)` over words or characters. |
| **Multinomial Logistic Regression** | A fast, lightweight ML classifier: for each of our 4 categories, it multiplies every feature by a learned **weight**, adds them up into a score, and converts the 4 scores into percentages. | A weighted scoring function (`score = sum(feature * weight) + bias`) whose weights were tuned automatically from labeled examples instead of hand-guessed `if` statements. |
| **Logit** | The raw, unnormalized score a model computes for each class *before* converting them into percentages (e.g., `[-1.2, 0.3, 2.8, 0.1]`). | Raw game points before converting them to win-probability percentages out of `100%`. |
| **Softmax** | The formula (`exp(score) / sum(exp(all_scores))`) that turns raw scores (**logits**) into clean probabilities between `0` and `1` that add up to `100%`. | Normalizing positive scores so they form a clean percentage breakdown summing to `1.0`. |
| **Calibration & Temperature Scaling** | Making sure a model's stated confidence matches reality (when it says "80% sure," it should actually be right ~80% of the time). **Temperature scaling** divides all logits by one tuned number `T` to calm overconfident scores without changing which class wins. | Fixing a weather app that predicts "99% chance of rain" on days it only rains 70% of the time. |
| **Log-Loss (NLL — Negative Log-Likelihood)** | A strict scoring formula used during training and calibration that punishes **confident wrong answers** exponentially harder than hesitant ones (`-ln(prob_of_true_class)`). | A tough exam grader who deducts `-0.1` for a cautious miss (`55%`) but `-4.6` for being `99%` sure of the wrong answer. |
| **ECE & Brier Score** | Two error metrics measuring how honest a model's probabilities are (**lower is better**; `0.0` = perfectly calibrated). **ECE** compares predicted vs. actual accuracy across confidence buckets; **Brier** averages squared error `(pred_prob - actual)^2`. | Checking how far off a thermometer is from real room temperature across cold, mild, and hot days. |
| **Macro-F1** | A score from `0.0` to `1.0` (higher is better) that grades **all 4 classes equally**, so a classifier can't cheat by acing easy classes while failing a hard class. | Averaging your GPA equally across all 4 subjects instead of letting one easy class mask a failing grade. |
| **FPR vs. FNR** *(False Positive / False Negative Rate)* | **FPR** = fraction of truly local prompts wrongly escalated to cloud (**wasted cloud money + extra latency**). **FNR** = fraction of truly cloud prompts wrongly kept local (**stale or hallucinated local answers for the user**). | FPR is calling an expensive specialist for a paper cut; FNR is sending a heart-attack patient home with a Band-Aid. |
| **Ablation** | A controlled experiment where you **change or swap ONE piece** of your system (e.g., replacing linear weights with a neural network, or turning off dense features) while holding everything else identical to prove whether that piece actually helps. | Running an Android Macrobenchmark swapping `RecyclerView` vs. `LazyColumn` on the exact same dataset so numbers—not opinions—decide. |
| **MLP (Multi-Layer Perceptron)** | A classic small neural network with one or more "hidden layers" of neurons (each computing a weighted sum followed by a bend like `ReLU(x) = max(0, x)`), able to learn nonlinear patterns but needing far more data to avoid memorizing noise. | Stacking multiple weighted scoring stages in series instead of one flat formula. |
| **Overfitting & Regularization (`C`)** | **Overfitting** happens when a model memorizes quirks of its training examples instead of general rules (aces practice tests, bombs the real exam). **Regularization** (controlled by `C = 2.0` in scikit-learn—smaller `C` = stronger leash) penalizes huge weights so no single word hijacks decisions. | Preventing a student from memorizing exact question numbers instead of learning the underlying concept. |
| **Train / Validation / Held-Out Eval Split (Stratified, `seed = 42`)** | Splitting labeled prompts into 3 strictly separate buckets: **Train** (80%, model learns weights), **Validation** (20%, tune `C` and temperature `T`), and **Held-Out Eval** (locked in a vault until final grading). **Stratified** keeps the exact same class percentages in each split; **`seed = 42`** locks the random shuffler so results are 100% reproducible. | Practice workbook (Train), mock exam (Validation), and sealed final exam (Held-Out Eval), with every subject represented equally in each. |
| **Data Leakage & Jaccard Similarity** | **Data leakage** = accidentally putting test questions (or near-copies) inside your training data, creating fake high scores. **Jaccard** measures word-chunk overlap (`shared_chunks / total_unique_chunks`; `0.0` = no overlap, `1.0` = identical). | Accidentally studying from leaked final exam questions. |
| **Pareto Frontier** | The curve of best possible trade-offs when two goals fight each other (here: **higher answer quality / accuracy** vs. **lower cloud cost & latency**). Every point on the curve means you cannot improve one metric without paying in the other. | Your phone's brightness vs. battery-life slider—there is no free lunch, only the sharpest curve of trade-offs. |
| **Quantization (`INT4` / `INT8`)** | Shrinking an LLM's weights from 16-bit/32-bit floats down to 4-bit or 8-bit integers so a billion-parameter model fits inside phone RAM and runs faster, with only a small quality trade-off. | Compressing a huge RAW photo into WebP so it loads fast on mobile without looking blurry. |
| **Prefill, Decode, TTFT & KV-Cache** | Running an LLM has two phases: **Prefill** reads your whole prompt at once and fills an in-RAM scratchpad called the **KV-cache** (storing past token math so it isn't recomputed every step) → prints token #1 (**TTFT** = Time-To-First-Token). **Decode** generates one token at a time (**tok/s**). | Waiting for the first video frame to appear (TTFT) vs. smooth playback frame rate (decode tok/s), backed by a RAM frame buffer (KV-cache). |
| **Cascading Router** | When the router is unsure, it **tries the free local model first**, watches for signs of struggle (refusal, looping, gibberish), and escalates to cloud only if needed. In **v2**, `StreamingCascadeMonitor` aborts struggling local streams *mid-generation*! | Checking your local Room cache first and calling Retrofit only if the cached data is stale or incomplete. |
| **Expected Utility & Split Conformal Calibration** | **Expected Utility** scores each action (`LOCAL`, `CASCADE`, `CLOUD`) by `Expected Quality − Cost Penalty − Latency Penalty − Phone Stress` instead of a rigid `0.50` cutoff. **Split Conformal** picks a mathematically bounded threshold on the validation split to cap missed cloud calls (`FNR <= alpha`). | Choosing between walking, biking, or Uber using total comfort, cost, and rain—instead of a rigid "if > 1 mile, always Uber" rule. |
| **SSE (Server-Sent Events)** | A lightweight one-way HTTP streaming format (`text/event-stream`) where the server pushes typed events (`status`, `sources`, `delta`, `done`) as they happen. | Like a Kotlin `Flow<String>` arriving directly over an OkHttp HTTP response body. |
| **SSRF & DNS Rebinding** | **SSRF** (Server-Side Request Forgery) tricks a backend server into fetching private internal IPs (`127.0.0.1`, cloud metadata `169.254.169.254`). **DNS rebinding** is a sneaky variant where a domain points to a public IP during safety checks, then flips to `127.0.0.1` milliseconds later when you actually open the socket. | Like an app blindly opening a `file://` or internal `intent://` deep link from untrusted user text. |
| **Neuro-Symbolic Architecture** | Putting a fuzzy learned ML/neural model inside a strict deterministic code cage — the neural model understands messy phrasing while deterministic code enforces hard zero-leak security invariants. | Letting a junior dev write a feature while the Kotlin type checker + lint refuse to compile unless every safety rule passes. |
| **Non-Interference & Taint Tracking** | **Taint Tracking** marks private words with "neon ink" so code rejects any outbound string carrying them. **Dual-View Non-Interference** goes further: the neural sub-query proposer runs *only* on a blinded view (`x_blind`) with all secrets swapped for opaque tags, making it mathematically impossible for it to leak or paraphrase secrets even under prompt injection (`I(S; Q \| X_blind) = 0`). | Passing a redacted ViewModel DTO instead of the raw `UserAccount` entity — the UI can never leak fields it never received. |
| **Parallel Speculative KV-Cache Prefill** | While a small public sub-query travels over the network to the cloud (`~400–900 ms`), the phone's LiteRT-LM engine (`prefillPrefaceOnInit = true`) prefills the user's private prompt into the on-device KV-cache *at the exact same time*, hiding local prefill wait behind network RTT (guarded by thermal/battery/RAM checks). | Pre-warming an image cache or RecyclerView layout on a background coroutine while waiting for a Retrofit API response. |
| **Open-Vocabulary Privacy & PUPA** | Real-world privacy goes far beyond regex-formatted SSNs or credit cards — users leak arbitrary names, schools, employers, and visa/medical details. **PUPA** (from Columbia/Stanford's *PAPILLON*, NAACL 2025) is a real WildChat benchmark of 875+ messy private user prompts showing why regex alone misses `~96%` of real PII units and why a `< 1 ms` statistical open-vocabulary privacy gate is needed. | Like Android spam filtering: blocking `"free money"` regexes misses 96% of real spam, so you need a fast statistical classifier trained on real messy messages. |
| **Prior Art (`PAPILLON` & `Minions`)** | Two landmark 2025 papers on local–cloud LLM collaboration: **PAPILLON** (NAACL '25) uses a local 7–8B LLM to rewrite private prompts for cloud APIs (`85.5%` quality, `~7.5%` leakage on PUPA); **Minions** (ICML '25) lets a cloud model coordinate local models over long documents (`5.7×` cheaper). Our mobile stack builds honestly on both — trading slow LLM rewriting for `< 1 ms` fail-closed blinding, open-vocab gating, and overlapped LiteRT-LM prefill. | Standing on Retrofit & OkHttp's shoulders instead of pretending we invented HTTP — citing prior work honestly is what interviewers look for. |

---

## 2. The Big-Picture Mental Model (Android Dev → Applied AI)

If you have built an offline-first Android app with **Room** (local cache) + **Retrofit/OkHttp** (remote API), you already understand 70% of hybrid AI architecture:

- **On-device LLM (`LiteRtLmEngine`)** ≈ Local cache: `$0.00` API cost, works offline, keeps private user data on-device, snappy Time-to-First-Token (**TTFT**), limited world knowledge and context window.
- **Cloud Research Agent (`backend/`)** ≈ Remote network call: deep multi-step reasoning + live web search + verified citations, but adds network RTT, search/LLM API cost, and privacy surface area.
- **The Hybrid Router (`:router-core` / `router_core/`)** ≈ Smart traffic controller: replaces a naive cache TTL check with a **calibrated lightweight ML classifier** wrapped inside **deterministic privacy, connectivity, thermal, battery, and memory guardrails**—plus v2's opt-in **Expected-Utility Bayes Optimizer** and **Streaming Early-Abort Cascade**.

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
   → L5 Context Window → L6 Calibrated ML Classifier (<1 ms) + v2 ExpectedUtilityRouter
   → L7 CascadeEvaluator / v2 StreamingCascadeMonitor + F24 3-Tier Cloud Mode
        │
        ├── LOCAL / LOCAL_THEN_CASCADE ───────────────────────┐
        │                                                     ▼
        │                                        [Hop 4] On-Device LiteRT-LM (:ondevice-llm)
        │                                          LiteRtLmEngine (0.18.0 GPU/CPU)
        │                                          LiteRtEmbeddingProvider (v2 seam)
        │                                          .litertlm weights in filesDir/models/
        │                                          (early-abort cancelActiveGeneration on struggle)
        │
        └── CLOUD (DIRECT_LLM or WEB_RESEARCH) / USER_DEEPENED ┐
                                                               ▼
                                                 [Hop 5] FastAPI Cloud Research Agent (backend/)
                                                   POST /v1/research/stream (SSE)
                                                   Planner → Async Search (skipped on DIRECT_LLM!)
                                                   → SSRF-Safe Fetcher → OpenAI-Compat Stream
                                                   → Citation Verifier & Cost Accounting
        │
        ▼
[Hop 6] Zero-Leakage Evaluation, Pareto Frontier & On-Device Telemetry Import (evals/)
   150 held-out prompts (benchmark_prompts.jsonl) + 60 zero-keyword OOD prompts
   (ood_paraphrase_stress.jsonl) × hardware_profiles.json → v1 & v2 Pareto plots
   + TelemetryExporter JSONL → android_import.py ([LIVE_MEASURED])
```

### Step-by-Step Code Map Across All 5 Subsystems

| Hop | Subsystem | Concrete Files to Read | What You Learn Here |
|---|---|---|---|
| **Hop 1** | `android/` (`:app`) | [`HybridQueryOrchestrator.kt`](../android/app/src/main/kotlin/com/hybridai/router/app/orchestrator/HybridQueryOrchestrator.kt), [`RouterViewModel.kt`](../android/app/src/main/kotlin/com/hybridai/router/app/ui/RouterViewModel.kt) | Orchestrating streaming `Flow`s, single-lock concurrency for native C++ cancellation, F24 `enableWebSearch` toggle, F25 mid-stream early abort, Routing Badge UI, and "Deepen in Cloud" |
| **Hop 2** | `android/` (`:telemetry`) | [`ThermalTelemetryProvider.kt`](../android/telemetry/src/main/kotlin/com/hybridai/router/telemetry/ThermalTelemetryProvider.kt), [`NetworkTelemetryProvider.kt`](../android/telemetry/src/main/kotlin/com/hybridai/router/telemetry/NetworkTelemetryProvider.kt), [`TelemetryExporter.kt`](../android/telemetry/src/main/kotlin/com/hybridai/router/telemetry/TelemetryExporter.kt) | Real Android ADPF thermal throttling, captive-portal detection, monotonic `elapsedRealtimeNanos()` TTFT/TPS timing, privacy-safe JSONL export |
| **Hop 3** | `shared/`, `router_core/`, `android/` | [`router_model_v1.json`](../shared/router_model/router_model_v1.json), [`features.py`](../router_core/src/router_core/features.py), [`classifier.py`](../router_core/src/router_core/classifier.py), [`pii.py`](../router_core/src/router_core/pii.py), [`policy.py`](../router_core/src/router_core/policy.py), [`cascade.py`](../router_core/src/router_core/cascade.py), [`utility.py`](../router_core/src/router_core/utility.py), [`streaming_cascade.py`](../router_core/src/router_core/streaming_cascade.py), [`MlRouterClassifier.kt`](../android/router-core/src/main/kotlin/com/hybridai/router/core/MlRouterClassifier.kt), [`RoutingPolicyEngine.kt`](../android/router-core/src/main/kotlin/com/hybridai/router/core/RoutingPolicyEngine.kt), [`ExpectedUtilityRouter.kt`](../android/router-core/src/main/kotlin/com/hybridai/router/core/ExpectedUtilityRouter.kt) | Single-source-of-truth JSON model export, calibrated linear classification, checksum-validated PII redaction, Expected-Utility optimization, streaming prefix monitoring, and `<= 1e-6` Python↔Kotlin numerical parity |
| **Hop 4** | `android/` (`:ondevice-llm`) | [`LiteRtLmEngine.kt`](../android/ondevice-llm/src/main/kotlin/com/hybridai/router/ondevice/LiteRtLmEngine.kt), [`LiteRtEmbeddingProvider.kt`](../android/ondevice-llm/src/main/kotlin/com/hybridai/router/ondevice/LiteRtEmbeddingProvider.kt), [`ModelManager.kt`](../android/ondevice-llm/src/main/kotlin/com/hybridai/router/ondevice/ModelManager.kt) | Real Google AI Edge LiteRT-LM `0.18.0` GPU/CPU inference, bundled `EmbeddingEngine` adapter seam, JNI lifecycle ownership, INT4 memory budgets, and resumable `.litertlm` downloads |
| **Hop 5** | `backend/` | [`main.py`](../backend/src/research_backend/main.py), [`agent.py`](../backend/src/research_backend/agent.py), [`fetcher.py`](../backend/src/research_backend/fetcher.py), [`http_bounds.py`](../backend/src/research_backend/http_bounds.py), [`citations.py`](../backend/src/research_backend/citations.py), [`accounting.py`](../backend/src/research_backend/accounting.py) | FastAPI SSE streaming over POST, SSRF + DNS-pinning defense, decompression-bomb capping, CommonMark-safe citation verification, and LLM + search cost accounting |
| **Hop 6** | `evals/` | [`train_router.py`](../evals/src/router_evals/training/train_router.py), [`run_benchmarks.py`](../evals/src/router_evals/benchmark/run_benchmarks.py), [`v2_optimizations_eval.py`](../evals/src/router_evals/benchmark/v2_optimizations_eval.py), [`e2e_live_bench.py`](../evals/src/router_evals/benchmark/e2e_live_bench.py), [`android_import.py`](../evals/src/router_evals/benchmark/android_import.py) | Zero-leakage dataset splits, post-hoc temperature scaling, multi-architecture OOD ablations, split conformal bounds, Pareto frontiers, and honest provenance reporting |

---

## 4. Applied ML & Evaluation Concepts — Worked 3-Line Toy Examples

### 4.1 How the ML Router Turns Text Into Numbers (TF-IDF + 18 Dense Features)

Computers cannot multiply strings, so `router_core/src/router_core/features.py` converts your prompt into numbers in two parts:

#### Part A — TF-IDF (3,500 Word & Character Slots): 3-Line Toy Example
Suppose our tiny training set has just 3 prompts:
1. `"Summarize the note"`
2. `"Explain the water cycle"`
3. `"Bitcoin price today"`

- **IDF (rarity weight)**: `"the"` appears in 2 of 3 prompts → low IDF (`~1.29`); `"today"` appears in only 1 of 3 prompts → high IDF (`~1.69`). Rare topic words carry more signal than filler words.
- **Sublinear TF (spam-damping `1 + ln(count)`)**: If someone writes `"today"` once, `TF = 1 + ln(1) = 1.0`. If someone spams `"today"` 20 times, `TF = 1 + ln(20) = 4.0` (only `4×` higher, not `20×`!), stopping keyword stuffing from hijacking the score.
- **L2 Normalization (length fairness)**: Suppose prompt A gets raw `[TF*IDF]` vector `[3.0, 4.0]` (length `sqrt(3^2 + 4^2) = 5.0`). Dividing by `5.0` yields `[0.6, 0.8]` (total length = `1.0`). Now a 5-word prompt and a 500-word prompt compete on equal footing!
- We extract **word 1–2 grams** (`"compare"`, `"2026"`, `"compare 2026"`) and **character 3–4 grams** (`"comp"`, `"cita"`) across 3,500 vocabulary slots.

#### Part B — 18 Hand-Crafted Structural ("Dense") Features
Words alone can be tricked! For example, *"Summarize this 2026 article comparing two GPUs: [pasted paragraph]"* contains `"2026"` and `"comparing"`, which fools naive keyword rules. So we also extract **18 numeric clues**: prompt length, word count, sentence count, question-mark count, code ratio, whether there is a pasted block (`embedded_block_indicator`), URL count, recent year count (`2024–2029`), recency cue count, comparative cue count, citation cue count, whether it starts with a local command (`local_transform_prefix`), and estimated token ratio.

#### Part C — Logistic Regression + Softmax: 3-Line Toy Example
Our classifier predicts 4 buckets: `LOCAL_TRANSFORM`, `LOCAL_SIMPLE_QA`, `CLOUD_FRESHNESS`, and `CLOUD_COMPLEX_RESEARCH`. Imagine a simplified 2-bucket version (`LOCAL` vs. `CLOUD`) on the prompt `"Bitcoin price today"` (`has_today = 1`, `starts_with_summarize = 0`):
1. **Weighted sum (Logits)**:
   - `logit_LOCAL = (-1.5 * 1) + (+2.0 * 0) + 0.1 = -1.4`
   - `logit_CLOUD = (+2.1 * 1) + (-1.8 * 0) - 0.2 = +1.9`
2. **Exponentiate (`exp`)**: `exp(-1.4) = 0.247`, `exp(+1.9) = 6.686` (sum = `6.933`).
3. **Softmax percentages**: `p_LOCAL = 0.247 / 6.933 = 3.6%`, `p_CLOUD = 6.686 / 6.933 = 96.4%`!

In real `router_core/src/router_core/classifier.py`, we run this across all 4 buckets using weights from `shared/router_model/router_model_v1.json`, set `p_cloud = p(CLOUD_FRESHNESS) + p(CLOUD_COMPLEX_RESEARCH)`, and sort the largest `feature * weight` terms to power the Android "Why?" rationale card.

### 4.2 Why Our Simple Model Beat a Neural Network (What an "Ablation" Proves)
An **ablation study** swaps *one* design choice while holding the dataset and test setup fixed so data—not hype—decides.

In `evals/src/router_evals/training/train_router.py` (`evals/results/training_report.json`), we compared:
- **Linear Model (Multinomial Logistic Regression):** `14,076` weights → validation Macro-F1 = **`0.9412`**
- **Neural Network (`MLP(32)` — Multi-Layer Perceptron with 1 hidden layer of 32 neurons):** `112,740` weights (**8.01× larger**) → validation Macro-F1 = **`0.8961`** (*worse!*)

**Why did the simpler model win?** With 544 training prompts, 112,740 neural weights is **207 knobs per training prompt**, so the neural net **overfits** (memorizes training quirks instead of general patterns). The simpler linear model generalizes better, runs in **`0.62 ms` P95 on Kotlin JVM** (`2.26 ms` in pure Python), needs zero ML libraries just to route, and beats a strong keyword/length heuristic by **+10.67 percentage points** (`97.33%` vs. `86.67%` overall; **`84.0%` vs. `52.0%`** on `edge_cases`).

### 4.3 Probability Calibration, Temperature Scaling, ECE/Brier & Cascading

#### Temperature Scaling: 3-Line Toy Example
Suppose a model outputs sharp logits `[0.0, 4.0]` for `[LOCAL, CLOUD]`:
1. **Before scaling (`T = 1.0`)**: `softmax([0.0, 4.0])` = `[1.8%, 98.2%]` (extremely overconfident!).
2. **Divide by `T = 2.0`**: new logits = `[0.0, 2.0]` → `softmax([0.0, 2.0])` = `[11.9%, 88.1%]`.
3. **Result**: `CLOUD` is still #1 (**accuracy never changes!**), but the confidence matches real-world error rates much more honestly.

#### ECE & Brier Score: 3-Line Toy Example
Suppose on 2 prompts our model says `p_cloud = 0.90`, and in reality prompt #1 is `CLOUD (1)` while prompt #2 is `LOCAL (0)`:
1. **Average predicted vs. actual**: Predicted `0.90`, actual `0.50` → **ECE** for this bin = `|0.50 - 0.90| = 0.40` (poorly calibrated; `0.00` is perfect).
2. **Squared errors**: `((0.90 - 1)^2 + (0.90 - 0)^2) / 2 = (0.01 + 0.81) / 2 = 0.41` (**Brier score**; `0.00` is perfect).
3. **Our real model**: Fitting `T = 1.0543` on the validation set (`136` prompts) by minimizing **log-loss (NLL)** yields honest held-out calibration (**`ECE = 0.0366`**, **`Brier = 0.0272`** on 150 prompts)!

Honest probabilities unlock our **3-zone cascading router** (`shared/router_model/policy_defaults_v1.json`):
- `p_cloud <= 0.38` → confidently **LOCAL**
- `p_cloud >= 0.62` → confidently **CLOUD**
- `0.38 < p_cloud < 0.62` → **borderline (`LOCAL_THEN_CASCADE`)**: attempt the free local model first, inspect the stream/output (`CascadeEvaluator` / `StreamingCascadeMonitor`) for refusals, 4-gram loops, or degenerate spam, and auto-escalate once if needed.

### 4.4 Zero-Leakage Splits, Jaccard Trigrams & FPR vs. FNR

#### Jaccard 3-Word Trigram Overlap: 3-Line Toy Example
Compare prompt A (`"summarize this meeting note quickly"`) vs. prompt B (`"summarize this meeting note carefully"`):
1. **3-word trigrams of A**: `{("summarize","this","meeting"), ("this","meeting","note"), ("meeting","note","quickly")}` (3 chunks).
2. **3-word trigrams of B**: `{("summarize","this","meeting"), ("this","meeting","note"), ("meeting","note","carefully")}` (3 chunks).
3. **Jaccard**: `2 shared / 4 unique total = 0.50` — flagged as too similar (`>= 0.50`)!

- **Train + Validation (`evals/datasets/router_train_val.jsonl`, 680 prompts):** Stratified 80/20 split (`544` train / `136` val, fixed `seed = 42` for reproducibility) used to learn vocabulary, weights, regularization (`C = 2.0`), and temperature `T`.
- **Held-Out Eval (`evals/datasets/benchmark_prompts.jsonl`, 150 prompts = 25 × 6 strata):** Completely untouched during training. `evals/tests/test_no_data_leakage.py` checks all `680 × 150 = 102,000` pairs (`0` exact matches, max word-trigram Jaccard **`0.2273 < 0.50`**) and binds `train_dataset_sha256` inside `shared/router_model/router_model_v1.json`.
- **Why FPR and FNR feel very different to phone users**:
  - **FPR (False Positive Rate, ours = `0.00%` on held-out 150)** = sending a local prompt to the cloud → user pays ~$0.016 and waits ~870 ms longer, *but still gets a good answer*.
  - **FNR (False Negative Rate, ours = `6.45%` on held-out 150)** = keeping a live/complex prompt on-device → user gets a **stale or hallucinated answer**! That asymmetry is why v2 adds Expected-Utility routing and Split Conformal FNR bounds.

### 4.5 Pareto Frontiers & Honest Provenance
In real AI systems, you balance **Accuracy / Quality** vs. **Cost per 1,000 queries (USD)** vs. **P95 Latency (ms)**.

- `evals/src/router_evals/benchmark/run_benchmarks.py` sweeps `tau` from `0.05` to `0.95` and plots the **Pareto frontier** (`evals/results/pareto_frontier.svg` and `evals/results/pareto_frontier.png`).
- **Zero Fabrication (3 Explicit Provenance Labels):** We never mix real measurements with projections silently:
  1. **`[MEASURED]`**: Computed directly by executing `router_core` / Kotlin `:router-core` (routing accuracy, FPR, FNR, Macro-F1, ECE, Brier score, router latency, zero-leakage checks, OOD ablations).
  2. **`[MODELED FROM PROFILE]`**: Combines `[MEASURED]` routing decisions with transparent hardware/pricing constants in `evals/datasets/hardware_profiles.json` and `shared/router_model/pricing_v1.json` (counting **both** LLM token cost and web-search API cost—revealing that Tavily search accounts for `$11.36` of the `$11.61/1k` Always-Cloud bill!).
  3. **`[LIVE_MEASURED]`**: Real measurements from a live backend (`evals/src/router_evals/benchmark/e2e_live_bench.py`) or physical Android phone traces (`evals/src/router_evals/benchmark/android_import.py`; see [ON_DEVICE_VERIFICATION.md](./ON_DEVICE_VERIFICATION.md)).

### 4.6 v2 Deep-Think & Decision-System Optimizations (Going Beyond v1)
After shipping v1, we researched how Apple, Google, OpenAI, Anthropic, and 2024–2026 ML papers structure hybrid routing—and built **5 additive, opt-in v2 optimizations** (keeping 100% of v1 contracts untouched; full details in **[ROUTING_DEEP_THINK.md](./ROUTING_DEEP_THINK.md)** and **[v2_optimization_report.md](../evals/results/v2_optimization_report.md)**):

1. **Expected-Utility Bayes Routing (`F23`, `utility.py` ↔ `ExpectedUtilityRouter.kt`)**: Instead of a rigid `0.50` threshold and sudden battery/thermal cliffs, scores `LOCAL`, `LOCAL_THEN_CASCADE`, and `CLOUD` using expected quality minus cost, latency, and smooth continuous phone stress (`BUDGET_SAVER` reaches **`92.87%`** expected quality at **`$6.23/1k`** vs. v1 `tau = 0.50`'s `92.85%` at `$6.34/1k` `[MODELED FROM PROFILE]`), verified at **`0.0` float delta** across `51/51` v2 golden vectors (`shared/conformance/golden_v2_optimizations.json`).
2. **3-Tier `CLOUD_DIRECT_LLM` vs. `CLOUD_WEB_RESEARCH` (`F24`)**: When a phone offloads a local task (e.g., summarizing a note while overheating or on low RAM), skipping paid web search (`enable_web_search = false`) slashes offloaded query cost by **`99.4%`** (`$16.29 → $0.09/1k`) and cuts Avg TTFT by **`888 ms`** `[MODELED FROM PROFILE]`!
3. **Streaming Early-Abort Prefix Cascade (`F25`, `streaming_cascade.py` ↔ `StreamingCascadeMonitor.kt`)**: Inspects streamed local chunks on-the-fly (`~10 µs/chunk` P50 `[MEASURED]`) and calls `LiteRtLmEngine.cancelActiveGeneration()` mid-stream on refusals, 4-gram loops, spam, or stalls—saving **`80.6%–86.9%`** of wasted local decode latency (`1.5–10.8 seconds` `[MODELED FROM PROFILE]`).
4. **Honest Zero-Keyword OOD Stress Testing (`F27`, `evals/datasets/ood_paraphrase_stress.jsonl`)**: On 60 strictly disjoint prompts with zero standard cue words (`max Jaccard = 0.1739` vs. train, `0.1071` vs. benchmark `[MEASURED]`), v1 drops from `97.3%` in-domain to **`63.3%`** because unclipped dense features held **`83.6%`** of L1 attribution. Clipping & norm-balancing dense features (`clip(z, -3, 3) / sqrt(18)`) recovers **`+15.0 pp`** (`78.3%`), while `TF-IDF Only` hits **`85.0%`**—and reveals why unseen mutable world facts still need pretrained embeddings!
5. **Pluggable `LiteRtEmbeddingProvider` Seam (`F26`)**: Wraps `litertlm-android:0.18.0`'s already-bundled `EmbeddingEngine` (zero APK bloat!) behind `SemanticEmbeddingProvider` + `EmbeddingLinearRouterClassifier` so sideloading `EmbeddingGemma` unlocks true semantic routing without rewriting the policy engine.

---

## 5. Mobile & Android Systems Engineering Meets AI

### 5.1 LiteRT-LM (`0.18.0`), Quantization & Memory Budgets
- **Why LiteRT-LM instead of MediaPipe `tasks-genai`**: MediaPipe `tasks-genai` is deprecated; **Google AI Edge LiteRT-LM (`com.google.ai.edge.litertlm:litertlm-android:0.18.0`)** is Google's modern Android on-device LLM runtime supporting INT4/INT8 quantized `.litertlm` models on GPU (OpenCL) and CPU—and already bundles `EmbeddingEngine` inside the same AAR.
- **Why weights live in `filesDir/models/`, never APK `assets/`**: Even a compact 0.6B–1B INT4 quantized model is `400–800 MB`. Bundling it inside APK `assets/` breaks Play Store size limits and wastes every user's storage. `android/ondevice-llm/src/main/kotlin/com/hybridai/router/ondevice/ModelManager.kt` handles HTTP `206` resumable downloads, atomic renames, SHA-256 verification, and RAM/disk preflight checks.
- **Native C++ Lifecycle Safety (`LiteRtLmEngine.kt`)**: Unlike stateless Retrofit calls, an on-device LLM holds native C++ **KV-cache** (its in-RAM token scratchpad) and GPU buffers on a single active session. `android/ondevice-llm/src/main/kotlin/com/hybridai/router/ondevice/LiteRtLmEngine.kt` serializes native calls on a single-thread executor with automatic `Backend.GPU() → Backend.CPU()` fallback and enforces `cancelProcess() → settle → conversation.close() → engine.close()` so rapid cancellations in `RouterViewModel.kt` or F25 early-aborts never cause JNI double-close crashes.

### 5.2 TTFT vs. Total Latency & Decode Throughput (`tok/s`)
- **Prefill → Time-to-First-Token (TTFT):** Processing all prompt tokens before printing token #1. On-device models shine here (`235.3 ms` P50 modeled vs. `873.0 ms` for a cloud research agent that must plan, search, and fetch pages before streaming).
- **Decode → Total Latency & `decode_tps`:** Generating words one token at a time (limited by phone memory bandwidth). Timed strictly with monotonic `SystemClock.elapsedRealtimeNanos()` (never wall-clock `System.currentTimeMillis()`, which can jump backward on NTP sync).

### 5.3 Real Android Sensor Gotchas (`ADPF`, Captive Portals, Memory)
- **ADPF Thermal Headroom (`PowerManager.getThermalHeadroom(10)`):** `ThermalTelemetryProvider.kt` caches calls at `>= 10s` monotonic intervals (calling faster returns `NaN`), ignores `NaN`/`0f`, and guards against **IEEE-754 Float widening** (converting Kotlin `0.95f` into a 64-bit `Double` produces `0.949999988...`, which would silently fail `>= 0.95` without epsilon/Float-aware handling!). When the phone gets hot (`SEVERE`, or `MODERATE` on cloud-leaning prompts), L4 offloads work to the cloud to protect battery and prevent OS throttling.
- **Captive Portals (`ConnectivityManager`):** Hotel/airport Wi-Fi sets `NET_CAPABILITY_INTERNET` *without* `NET_CAPABILITY_VALIDATED`. `NetworkTelemetryProvider.kt` checks **both** so L3 immediately falls back to local instead of hanging for 15 seconds.
- **Android 14+ Memory (`PSS`):** `TRIM_MEMORY_RUNNING_*` callbacks stopped firing reliably on Android 14+, so we read `ActivityManager.MemoryInfo` + `Debug.MemoryInfo.totalPss` (**PSS** = Proportional Set Size, Android's fair RAM measure splitting shared libraries across apps) directly and offload if free RAM drops below `512 MB`.

### 5.4 Pure Kotlin KMP-Ready `:router-core` & Cross-Language Parity
- `android/router-core/` is pure `kotlin("jvm")` with **zero `android.*` imports** (ready for Kotlin Multiplatform / iOS later).
- Python `router_core/` and Kotlin `:router-core` agree to **`max |Δp| = 6.78e-21`** across all **90 v1 golden vectors** (`shared/conformance/golden_routing_cases.json`), **`1.39e-17`** across all **150 held-out prompts**, and **`0.0`** across all **51 v2 golden vectors** (`shared/conformance/golden_v2_optimizations.json`)—far tighter than the `1e-6` contract.
- Two subtle traps we fixed: (1) Python counts **Unicode code points** (`🚀` = 1) while JVM `String.length` counts **UTF-16 code units** (`🚀` = 2), so Kotlin uses `codePointCount` for PII spans; (2) Kotlin's `RegexOption.IGNORE_CASE` enables `UNICODE_CASE`, so we use `Pattern.compile(pat, Pattern.CASE_INSENSITIVE)` to match Python `re.ASCII`.

---

## 6. Cloud Research Agent, Security & Privacy-by-Design

### 6.1 FastAPI SSE Streaming Over `POST` (`/v1/research/stream`)
Because LLM tokens flow one-way (server → phone) after sending a JSON prompt, **SSE (`text/event-stream`) over `POST`** works cleanly through mobile carrier HTTP/2 proxies, emits typed progress stages (`status → sources → delta* → done | error`), lets Android OkHttp measure exact client TTFT on the first `delta`, and keeps pre-stream failures (`503 LLM_PROVIDER_UNCONFIGURED` when keys are unset—zero fake demo answers) as standard HTTP JSON errors (see [API_CONTRACT.md](./API_CONTRACT.md)).

### 6.2 SSRF-Safe Fetching, Compression Bombs & Citation Verification
- **SSRF & DNS Rebinding (`backend/src/research_backend/fetcher.py`):** Because a research agent fetches *untrusted URLs* from web search, our fetcher resolves DNS up front, blocks private RFC 1918 networks, loopback (`127.0.0.1`, `::1`), and cloud metadata (`169.254.169.254`, `fe80::/10`), re-validates every HTTP redirect hop, and pins the resolved public IP at the socket layer so **DNS rebinding** (flipping a domain to `127.0.0.1` right after validation) cannot bypass SSRF checks.
- **Bounded Incremental Decompression (`backend/src/research_backend/http_bounds.py`):** Caps compressed and decompressed bytes incrementally across the fetcher, all 6 search adapters, and the LLM client to stop `gzip, gzip` memory bombs.
- **Citation Verification (`backend/src/research_backend/citations.py`):** Linear-time CommonMark-aware scanner strips hallucinated out-of-range `[99]` citations without breaking code blocks (`arr[1]`) or Markdown links (`[1](url)`).

### 6.3 On-Device PII Detection & The 3 Privacy Routing Modes
`router_core/src/router_core/pii.py` and Kotlin `:router-core` run checksum-validated detectors (Luhn credit cards, 79-country ISO 7064 Mod-97-10 IBAN, Mod-10 ABA routing, SSA SSN, emails, phones, API keys/JWT/PEM) on-device using fast **`O(K log K)`** sorting overlap resolution (scaling cleanly with `K` detected spans) and **`-Xss256k`** stack-safe regexes (guaranteed never to blow Android's tight 256 KB background thread stack with `StackOverflowError`).

L2 Privacy Policy enforces three explicit modes (`shared/router_model/policy_defaults_v1.json`):
1. **`strict_local` (default):** High-risk PII is forced `LOCAL`, or returns `BLOCKED_PRIVACY_NO_LOCAL` if no local model is loaded—zero cloud leaks.
2. **`redact_then_cloud`:** Replaces sensitive spans on-device with `[REDACTED_<TYPE>_<N>]` (raw redaction map stays in device RAM only, never written to telemetry JSONL) and strips placeholders from web-search sub-queries in the backend planner.
3. **`allow_cloud`:** Explicit user opt-in with a clear UI warning badge.

---

## 7. Applied AI Interview Talking Points & Q&A (Android Dev → AI Systems)

Use these concrete, jargon-free talking points when talking to recruiters, hiring managers, or systems interviewers at Meta, DeepMind, Apple, or edge-AI teams:

1. **Q: Why didn't you use an LLM or neural network to route queries?**
   - *Answer*: Routing runs before token #1 on every request, and asking a tiny local LLM to self-route hits 4 proven traps (RLHF/Dunning-Kruger overconfidence, `250–1,000 ms` prefill/battery tax, cold-start/OOM/thermal catch-22, and prompt-injection fragility). In our controlled **ablation** (`evals/results/training_report.json`), a calibrated 4-class linear model over TF-IDF + 18 clues beat a neural `MLP(32)` (`0.9412` vs. `0.8961` Macro-F1) using **8× fewer weights**, ran in **`0.62 ms` P95 on Kotlin JVM**, and exposed exact per-feature explanations in the Android UI.
2. **Q: How did you make sure your benchmark wasn't cheating—and where does your router actually break?**
   - *Answer*: Strict zero-leakage separation between training (`680` prompts), held-out evaluation (`150` prompts, `max Jaccard = 0.2273 < 0.50`), and our v2 zero-keyword OOD stress suite (`60` prompts, `max Jaccard = 0.1739` vs. train and `0.1071` vs. benchmark). While v1 hit `97.33%` in-domain (vs. `86.67%` heuristic), our OOD stress test honestly exposed a drop to `63.3%` caused by unclipped dense features (`83.6%` L1 share) and `42.9%` OOV—which we diagnosed with a 7-model ablation (clipping & norm-balancing recovered `+15.0 pp` to `78.3%`) and addressed architecturally via `LiteRtEmbeddingProvider` (`F26`).
3. **Q: What surprised you most about hybrid mobile AI cost and latency?**
   - *Answer*: Web-search API calls (`$11.36/1k`) dwarfed fast cloud LLM token cost (`$0.25/1k`) by ~45×! Routing ~61% of prompts locally cuts v1 total cost by **45.4%** (`$6.34/1k`) and median TTFT by **3.2×** (`273.3 ms` vs. `873.0 ms` modeled). In v2, adding **3-tier `CLOUD_DIRECT_LLM` (`F24`)** skips web search on thermal/RAM/battery/CPU offloads of local tasks—cutting offloaded query cost by **`99.4%`** (`$16.29 → $0.09/1k`) and saving **`888 ms`** TTFT!
4. **Q: How did you optimize cascading beyond waiting for the full local answer?**
   - *Answer*: In v2 we built **`ExpectedUtilityRouter` (`F23`)** (smooth cost-quality-device optimization beating static thresholds on the Pareto curve) paired with **`StreamingCascadeMonitor` (`F25`)**, which inspects local chunks incrementally (`~10 µs/chunk`) and invokes `LiteRtLmEngine.cancelActiveGeneration()` mid-stream on refusals, 4-gram loops, spam, or stalls—saving **`80.6%–86.9%`** of wasted local decode time while guaranteeing user-initiated cancel always wins.
5. **Q: What Android-specific systems challenges come up when shipping real on-device LLMs?**
   - *Answer*: Four concrete ones we engineered around: (a) native C++ LiteRT-LM session lifecycle & coroutine-cancellation race safety (`LiteRtLmEngine.kt` + `RouterViewModel.kt`), (b) keeping `.litertlm` weights out of APK `assets/` via resumable SHA-256 downloads into `filesDir/models/`, (c) real sensor gotchas (`PowerManager.getThermalHeadroom` 10s throttle & `0.95f` Float widening, `NET_CAPABILITY_VALIDATED` captive portals, Android 14+ PSS memory), and (d) JVM `-Xss256k` stack-safe regexes + UTF-16 vs. Unicode code-point parity with Python.
6. **Q: How does privacy work when a prompt contains PII and still needs live web search?**
   - *Answer*: L2 privacy runs strictly before the ML classifier: `strict_local` (default) pins PII locally (or blocks if no local model is loaded), while `redact_then_cloud` replaces checksum-validated PII on-device with `[REDACTED_<TYPE>_<N>]`, keeps the raw mapping solely in device RAM (excluded from `TelemetryExporter` JSONL), and strips placeholders before hitting external search engines.
7. **Q: Why does a web-research backend need SSRF and compression-bomb protection?**
   - *Answer*: Any AI agent that fetches URLs from search results is an untrusted-URL fetcher—an attacker can redirect it to cloud metadata (`169.254.169.254`), use DNS rebinding, or send a 300-byte double-gzip bomb expanding to 200 MB. Socket-level IP pinning and bounded incremental decompression make the agent safe for real production traffic.

---

## 8. Hands-On Self-Study Path (Try These Yourself!)

1. **See TF-IDF & OOD routing live**: Run `make eval` (via [`Makefile`](../Makefile)) and `.venv/bin/python -m router_evals.benchmark.v2_optimizations_eval`, then open `evals/results/per_prompt_results.csv` and [v2_optimization_report.md](../evals/results/v2_optimization_report.md) to compare in-domain vs. zero-keyword OOD behavior side by side.
2. **Read the Industry Deep Think**: Open [ROUTING_DEEP_THINK.md](./ROUTING_DEEP_THINK.md) to see how Apple (`modelmanagerd` / PCC), Google (`AICore` / `MediaPipe Decision Maker` / `EmbeddingGemma`), OpenAI (`GPT-5 Auto`), and Anthropic (`Adaptive Thinking` / Prompt Caching) shape our 5-layer v2 design.
3. **Read Python & Kotlin side-by-side**: Compare `router_core/src/router_core/utility.py` with `android/router-core/src/main/kotlin/com/hybridai/router/core/ExpectedUtilityRouter.kt` (alongside [ARCHITECTURE.md](./ARCHITECTURE.md) and [API_CONTRACT.md](./API_CONTRACT.md)) to see exact `0.0`-delta IEEE-754 parity across Python and Kotlin.
4. **Test on your own Android phone**: Follow [ON_DEVICE_VERIFICATION.md](./ON_DEVICE_VERIFICATION.md) to install `app-debug.apk`, load a `.litertlm` model, toggle GPU vs. CPU, export session JSONL, and import `[LIVE_MEASURED]` traces with `android_import.py`.
