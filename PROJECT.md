# Project: mobile-hybrid-ai-router

> **Mobile Hybrid On-Device & Cloud AI Router** — Platform-agnostic hybrid AI routing architecture, calibrated lightweight ML router (`<5 ms`), async FastAPI web-research agent, zero-leakage 150-prompt benchmark suite, and deep Android reference client powered by Google AI Edge LiteRT-LM.

---

## 1. Architecture

### System Overview & Data Flow

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                     Android Reference Client (android/)                     │
│  ┌─────────────────────┐  ┌──────────────────────┐  ┌───────────────────┐  │
│  │ :app (Compose UI)   │  │ :telemetry (Android) │  │ :ondevice-llm     │  │
│  │ - Minimal Chat UI   │  │ - BatteryManager     │  │ - LocalLlmEngine  │  │
│  │ - Routing Badge+Why │  │ - PowerManager (ADPF)│  │ - LiteRtLmEngine  │  │
│  │ - Telemetry HUD     │  │ - ConnectivityMgr    │  │   (0.18.0, GPU/CPU│  │
│  │ - Deepen in Cloud   │  │ - ActivityMgr Memory │  │    single-thread) │  │
│  │ - Citations & Model │  │ - Monotonic Nanos    │  │ - ModelCatalog    │  │
│  │   Manager Sheet     │  │ - JSONL Exporter     │  │ - ModelManager    │  │
│  └──────────┬──────────┘  └──────────┬───────────┘  └─────────┬─────────┘  │
│             └────────────────────────┼────────────────────────┘            │
│                                      ▼                                     │
│             ┌─────────────────────────────────────────────────┐            │
│             │ :router-core (Pure Kotlin JVM — KMP-Ready,      │            │
│             │  ZERO android.* imports)                        │            │
│             │  PiiDetector/Redactor → MlRouterClassifier      │            │
│             │  → RoutingPolicyEngine → CascadeEvaluator       │            │
│             │  → CostLatencyEstimator                         │            │
│             └──────────┬─────────────────────────┬────────────┘            │
└────────────────────────┼─────────────────────────┼─────────────────────────┘
                         │ LOCAL / CASCADED        │ CLOUD (HTTPS JSON / SSE)
                         ▼                         ▼
             On-Device LiteRT-LM       ┌────────────────────────────────────┐
             (.litertlm in filesDir)   │ FastAPI Research Backend (backend/)│
                                       │ POST /v1/research & /research/stream│
                                       │ POST /v1/route/explain (router_core)│
                                       │ GET  /v1/health & /v1/models       │
                                       │  Planner → Async Composite Search  │
                                       │  → SSRF-Safe Fetcher → OpenAI-Comp │
                                       │  SSE LLM (OpenRouter/OpenAI/Gemini)│
                                       │  → Citation Verifier & Accounting  │
                                       └────────────────────────────────────┘
                                                   ▲
                         ┌─────────────────────────┴────────────────────────┐
                         │ Single Source of Truth (shared/) + Evals (evals/)│
                         │ - shared/router_model/router_model_v1.json       │
                         │ - shared/router_model/{pii_rules,policy,pricing} │
                         │ - shared/conformance/golden_routing_cases.json   │
                         │ - router_core/ (Python mirror, parity <= 1e-6)   │
                         │ - evals/ (640+ train/val, 150 held-out, Pareto)  │
                         └──────────────────────────────────────────────────┘
```

### Design Principles
1. **True On-Device Inference (Zero Faking)**: Real Android local LLM runtime via **Google AI Edge LiteRT-LM (`com.google.ai.edge.litertlm:litertlm-android:0.18.0`)** (official successor to deprecated MediaPipe `tasks-genai`), behind a pluggable `LocalLlmEngine` interface (`llama.cpp` JNI / ML Kit Gemini Nano extension seam). Zero fake/canned LLM responses in production `src/main/` code.
2. **Principled, Ultra-Fast Cross-Language ML Router (`< 5 ms` target, `< 20 ms` P95 SLA)**: Temperature-calibrated 4-class Multinomial Logistic Regression over explicit trained word (1–2g) + char (3–4g) TF-IDF vocabulary + 18 standardized structural/linguistic features, serialized in `shared/router_model/router_model_v1.json` and executed with `<= 1e-6` numerical parity in Python (`router_core`) and pure KMP-ready Kotlin (`android/router-core`).
3. **Device-, Network-, & Privacy-Aware Routing**: Deterministic 7-level policy precedence combining real Android telemetry (with verified ADPF/Connectivity/Memory API gotchas handled) and checksum-validated on-device PII detection/redaction (`strict_local`, `redact_then_cloud`, `allow_cloud`).
4. **Platform-Agnostic Core, Deep Android Reference Client**: FastAPI backend, versioned `/v1` REST+SSE JSON contract, shared model/policy/PII/pricing artifacts, eval harness, and pure Kotlin `:router-core` are 100% platform-agnostic (iOS skipped in v1).
5. **Scientific Benchmark Integrity**: Zero train/eval data leakage enforced by automated tests (`0` exact overlap, max word-trigram Jaccard `< 0.50`) on a 150-prompt 6-bucket held-out set, beating a rule-based heuristic baseline, with explicit `[MEASURED]` vs `[MODELED FROM PROFILE]` vs `[LIVE_MEASURED]` provenance on every table, JSON artifact, and Pareto plot.

---

## 2. Feature Inventory

Every feature discovered during Step 0 Survey is assigned to an owning milestone (zero unassigned features).

| # | Feature | Description | Milestone | Source |
|---|---------|-------------|-----------|--------|
| F1 | Hybrid On-Device + Cloud Query Routing | End-to-end traffic controller routing simple queries locally and escalating complex/fresh queries to cloud research agent with graceful fallback | M1, M4, M6 | ORIGINAL_REQUEST, Survey 2/3 |
| F2 | True Android On-Device LLM Runtime (`LiteRtLmEngine`) | Real `com.google.ai.edge.litertlm:litertlm-android:0.18.0` CPU/GPU streaming engine with single-thread executor, `Mutex`, `cancelProcess()`, close-once lifecycle, GPU→CPU fallback, and OpenCL/VNDK manifest entries | M3 | ORIGINAL_REQUEST (Trap 1), Survey 1/2/3 |
| F3 | External Model Lifecycle & Download/Sideload Manager | `ModelCatalog` + `ModelManager` managing `.litertlm` files in `filesDir/models/` (never APK `assets/`), resumable download, atomic rename, SHA-256 & RAM/disk verification, warm `cacheDir` | M3 | ORIGINAL_REQUEST (Trap 1), Survey 2/3 |
| F4 | Pluggable `LocalLlmEngine` Seam | Clean interface supporting LiteRT-LM primary runtime and future `llama.cpp` JNI / ML Kit Gemini Nano adapters without touching router/UI; test doubles strictly in `src/test/` | M3 | ORIGINAL_REQUEST (Trap 1), Survey 2/3 |
| F5 | Portable Lightweight ML Classifier (`<20 ms`) | Calibrated 4-class Multinomial LogReg (`LOCAL_TRANSFORM`, `LOCAL_SIMPLE_QA`, `CLOUD_FRESHNESS`, `CLOUD_COMPLEX_RESEARCH`) over explicit word+char TF-IDF + 18 dense features in `shared/router_model/router_model_v1.json` (plus MLP ablation in training report) | M1 | ORIGINAL_REQUEST (Trap 2), Survey 2/3 |
| F6 | Cross-Language Python ↔ Kotlin Router Parity | Single-source-of-truth artifacts + 60+ golden conformance vectors (`shared/conformance/golden_routing_cases.json`) proving exact decision equality and `\|Δp\| <= 1e-6` between Python and Kotlin (plus full 150-prompt parity in E2E) | M1, M3, M6 | ORIGINAL_REQUEST, Survey 2/3 |
| F7 | Cascading Router & Multi-Signal Confidence Inspector | Tri-zone routing (`tau_low`, `tau_high`) attempting local first for borderline prompts, then evaluating output quality (refusal/cutoff/uncertainty cues, 4-gram repetition loop, degenerate shortness, optional runtime logprob) to auto-escalate (max 1 hop) | M1, M3, M4 | ORIGINAL_REQUEST (Trap 2), Survey 2/3 |
| F8 | Explicit User "Deepen in Cloud" Escalation | One-tap action on local answers escalating the query to the cloud web-research agent (respecting offline & privacy rules), logged as `USER_DEEPENED` | M4 | ORIGINAL_REQUEST (Trap 2), Survey 2/3 |
| F9 | Real Android Hardware & Network Telemetry Collector | Live `BatteryManager`, `PowerManager` (thermal status + ≥10s throttled cached `getThermalHeadroom`), `ConnectivityManager` (`INTERNET` + `VALIDATED` captive-portal check, metered, bandwidth), `ActivityManager.MemoryInfo` + `Debug.MemoryInfo` PSS, monotonic `SystemClock.elapsedRealtimeNanos()` | M3 | ORIGINAL_REQUEST (Elevated 1), Survey 2/3 |
| F10 | Telemetry-Aware Routing Policy Engine | Strict 7-level deterministic policy precedence handling offline/captive-portal local fallback, poor-network local bias, low-battery/power-save offload, severe/moderate thermal offload, low-RAM/context-window offload with full reason codes & explanations | M1, M3 | ORIGINAL_REQUEST (Elevated 1), Survey 2/3 |
| F11 | On-Device Checksum-Validated PII Detector | Portable Python/Kotlin regex + checksum scanner (`<2 ms`): Email, Phone (timestamp-safe), US SSN (SSA area/group/serial rules), Credit Card (Luhn mod-10), IBAN (ISO 7064 Mod-97-10), US ABA Routing (mod-10), API Keys/Secrets (`sk-`/`ghp_`/`AKIA`/JWT/PEM), IPv4/IPv6, labeled DOB/Address heuristics | M1, M3 | ORIGINAL_REQUEST (Elevated 2), Survey 2/3 |
| F12 | Deterministic Indexed PII Redaction | Replaces detected spans with `[REDACTED_<TYPE>_<N>]` keeping redaction map strictly in-memory on device; idempotent; cloud sub-query planner strips `[REDACTED_*]` placeholders before web search | M1, M2, M3 | ORIGINAL_REQUEST (Elevated 2), Survey 2/3 |
| F13 | Configurable Privacy Routing Modes | `strict_local` (default: hard-pins PII to local or `BLOCKED_PRIVACY_NO_LOCAL` — zero cloud leak), `redact_then_cloud` (sanitizes before cloud), `allow_cloud` (opt-in with explicit warning badge) | M1, M3, M4 | ORIGINAL_REQUEST (Elevated 2), Survey 2/3 |
| F14 | Platform-Agnostic FastAPI Service & `/v1` REST/SSE API | FastAPI backend exposing `GET /v1/health`, `GET /v1/models`, `POST /v1/route/explain`, `POST /v1/research`, `POST /v1/research/stream` (SSE over POST), `X-Request-ID`, structured error envelopes, HTTP 503 when LLM provider unconfigured (zero fake answers) | M2 | ORIGINAL_REQUEST, Survey 1/2/3 |
| F15 | Async Web-Search, SSRF-Safe Fetcher & Cited Synthesis | Concurrent async query planner → `CompositeSearchProvider` (dedupe/rank/circuit-breaker) → SSRF-hardened page fetcher (blocks private/loopback/metadata IPs + redirects, `trafilatura`/`bs4`) → streamed synthesis with verified inline `[n]` citations & hallucinated-ID stripping | M2 | ORIGINAL_REQUEST, Survey 2/3 |
| F16 | Pluggable Cloud LLM & Web Search Providers | Env-driven OpenAI-compatible async SSE client (OpenRouter, OpenAI, Gemini OpenAI-compat, Anthropic via OpenRouter/native, Ollama/`litert-lm serve`) with `stream_options: {"include_usage": true}` + Search adapters: Tavily, Brave, Wikipedia, arXiv, HN Algolia, DuckDuckGo (best-effort timeout), plus injectable test Protocol | M2 | ORIGINAL_REQUEST, Survey 1/2/3 |
| F17 | Stratified 150-Prompt Eval Set + Disjoint Train/Val Set | Disjoint `router_train_val.jsonl` (~640+ prompts across 4 classes + tricky negatives) and held-out `benchmark_prompts.jsonl` (150 prompts = 25 × 6 strata) with automated zero-leakage test (`0` exact overlap, max word-trigram Jaccard `< 0.50`) | M1 | ORIGINAL_REQUEST (Trap 3), Survey 2/3 |
| F18 | 3-Setup Comparative Benchmark Harness & Pareto Plots | Benchmarks `Always-Local`, `Always-Cloud`, `Heuristic Baseline`, and `Hybrid ML Router (+ Cascade)` across 150 prompts + threshold sweep `τ ∈ [0.05, 0.95]`, reporting routing accuracy, FPR/FNR, ECE/Brier, TTFT/total P50/P95, cost/1k (LLM + web search), Markdown/JSON/CSV outputs, Matplotlib SVG/PNG Pareto frontier & diagnostic charts with explicit provenance tags + Mode 2 live runner | M5 | ORIGINAL_REQUEST (Trap 3), Survey 2/3 |
| F19 | On-Device Android Telemetry Export & Importer | In-app JSONL session telemetry exporter (`TelemetryExporter`), `evals/src/router_evals/benchmark/android_import.py` ingestion script, and `docs/ON_DEVICE_VERIFICATION.md` physical-device profiling guide | M3, M4, M5 | ORIGINAL_REQUEST (Trap 1 & 3), Survey 2/3 |
| F20 | Lean Jetpack Compose Reference Client (`:app`) | Minimal Material 3 single-screen UI: prompt bar, Privacy Mode pill, live Telemetry Bar (+ demo simulator toggle), message cards with prominent Routing Badge + expandable rationale/features/TTFT/latency/cost, clickable citations, "Deepen in Cloud", Settings & Model Manager sheet; manual `AppContainer` DI (no Hilt) | M4 | ORIGINAL_REQUEST (Trap 4), Survey 2/3 |
| F21 | KMP-Ready Pure Kotlin `:router-core` Module | Pure `kotlin("jvm")` module with zero `android.*` dependencies + `RouterCliMain` CLI runner for automated Python↔Kotlin parity checks | M3 | ORIGINAL_REQUEST, Survey 2/3 |
| F22 | Android-to-AI Systems Learning Guide (`docs/LEARNING_GUIDE.md`) | Structured walkthrough & study guide linked from `README.md` / `docs/`, mapping every AI/ML/systems concept (calibrated classification, temperature scaling, zero-leakage train/val/eval splits, Pareto frontiers, TTFT vs total latency, LiteRT-LM on-device constraints, ADPF/connectivity telemetry, SSE streaming, SSRF-safe web research agents) directly to actual repo files, data flows, and interview-ready talking points | M5 | ORIGINAL_REQUEST Follow-up (`2026-11-28T15:27:58Z`) |

---

## 3. Milestones

| # | Name | Scope & Exclusive File Ownership | Dependencies | Status | Sub-Orch Conv ID |
|---|------|----------------------------------|--------------|--------|------------------|
| M1 | Shared Contracts, Python `router_core`, Disjoint Datasets & ML Training | `.gitignore`, `LICENSE`, `pyproject.toml`, `shared/**`, `router_core/**`, `evals/pyproject.toml`, `evals/datasets/{router_train_val,benchmark_prompts}.jsonl`, `evals/src/router_evals/{__init__.py,dataset.py,training/**}`, `evals/tests/test_{no_data_leakage,training_pipeline}.py`, `evals/results/training_report.json` | none | DONE (`81/81` pass, `val F1=0.9412`, `P95=1.57ms`, `90` golden vectors, `0` leakage) | `68e6cf3e7908a4658e9aa0b2c32c38dc` |
| M2 | Platform-Agnostic FastAPI Cloud Research Agent | `backend/**`, `docs/API_CONTRACT.md` (+ root `pyproject.toml` workspace member) | M1 | DONE (`124/124` offline + `2/2` live pass, `ruff`/`mypy` 0, `141/141` adversarial probes, SSRF/gzip/SSE hardened) | `2df6149c3858eebf7490307d4c59ac50` |
| M3 | Android Core (`:router-core`), Telemetry (`:telemetry`) & LiteRT-LM (`:ondevice-llm`) | `android/{settings,build}.gradle.kts`, `android/gradle.properties`, `android/gradle/**`, `android/gradlew*`, `android/router-core/**`, `android/telemetry/**`, `android/ondevice-llm/**` | M1 | DONE (`79/79` Gradle tests `2/2` uncached, `90/90` golden `6.78e-21`, `150/150` bench `1.39e-17`, Kotlin CPU `P95=0.62ms`, real `litertlm-android:0.18.0`) | `ba5c897353ddc3f451b8d1cc50abef04` |
| M4 | Android Compose Reference Client (`:app`) | `android/app/**` | M2, M3 | DONE (`47/47` `:app` tests, `126/126` 4-module Gradle tests, `0` warnings, `app-debug.apk` built, unified `queryStateLock` + `pendingCleanupJobs` hardened) | `5ef6eb66f9e3df9201e19d4ac7f629bc` |
| M5 | Benchmark Suite, Pareto Plots, CI, Docs & Learning Guide | `evals/datasets/hardware_profiles.json`, `evals/src/router_evals/{baselines.py,benchmark/**,reports/**}`, `evals/tests/test_{benchmark_and_reports,android_import}.py`, `evals/results/{router_eval_summary.md,router_eval_metrics.json,per_prompt_results.csv,pareto_frontier.svg,pareto_frontier.png,routing_diagnostics.png}`, `Makefile`, `.github/workflows/ci.yml`, `README.md`, `docs/{ARCHITECTURE,ON_DEVICE_VERIFICATION,LEARNING_GUIDE}.md` | M1, M2, M3, M4 | DONE (`97.33%` vs `86.67%` heuristic, `$6.34` vs `$11.61/1k`, Pareto SVG/PNG, Mode 2/3 CLIs, CI, `README.md`, `docs/LEARNING_GUIDE.md` F22) | direct |
| E2E | E2E Testing Track (Parallel, Requirement-Driven Opaque-Box) | `TEST_INFRA.md`, `TEST_READY.md`, `tests/e2e/**` | none (runs parallel to M1–M5; tests target `PROJECT.md` contracts) | DONE (`295` tests across `F1`–`F22`, `TEST_READY.md` published) | `b135d4028932598123f8fe021bafb784` |
| M6 | Final Milestone: Full 4-Tier E2E Verification & Integration Hardening | Cross-cutting integration fixes across backend, evals, and Android | M1–M5, E2E (`TEST_READY.md`) | DONE (`295/295` E2E pass, `210/210` Python pass, `126/126` Android pass + `app-debug.apk`, `ruff`/`mypy` 0 errors) | direct |

---

## 4. Environment & Build Toolchain Mandates (Verified in Step 0 Survey)

1. **Python Virtual Environment (`.venv`)**:
   - System has active pyenv **Python 3.12.16** and **`uv 0.13.9`** (`/opt/pipx/bin/uv`).
   - Do **NOT** use `/opt/pipx/bin/pytest` (isolated pipx venv). Workers MUST initialize and use a repo-local `.venv` via `uv venv .venv --python 3.12` and install workspace packages (`router_core`, `backend`, `evals`) + dev/test deps (`fastapi`, `uvicorn[standard]`, `httpx`, `pydantic`, `pydantic-settings`, `pytest`, `pytest-asyncio`, `scikit-learn`, `numpy`, `scipy`, `matplotlib`, `trafilatura`, `beautifulsoup4`, `jsonschema`, `respx`). Always invoke `.venv/bin/pytest` / `.venv/bin/python`.
2. **CRITICAL — Android Gradle Repository Order (Maven Central HTTP 429 Bypass)**:
   - `repo1.maven.org` and `repo.maven.apache.org` return Cloudflare **HTTP 429** from this VM's egress IP.
   - **Google's official Maven Central mirror (`https://maven-central.storage-download.googleapis.com/maven2/`)** and **Google Maven (`https://dl.google.com/dl/android/maven2/`)** return **HTTP 200** in <100 ms.
   - `android/settings.gradle.kts` **MUST** configure repositories in this exact order in BOTH `pluginManagement.repositories` and `dependencyResolutionManagement.repositories`:
     ```kotlin
     google()
     maven("https://maven-central.storage-download.googleapis.com/maven2/")
     gradlePluginPortal() // in pluginManagement only
     mavenCentral()       // fallback only
     ```
3. **Android Toolchain Matrix (Pre-installed JDK 21 + `/opt/android-sdk`)**:
   - `ANDROID_HOME=/opt/android-sdk` (platforms `android-34`, `android-35`, `android-36`; `build-tools` `33.0.2`, `34.0.0`, `35.0.0`; licenses pre-accepted; no NDK/emulator/`/dev/kvm`).
   - Pin: **Gradle Wrapper `8.13`**, **AGP `8.13.2`**, **Kotlin `2.4.21`**, **`compileSdk = 35`**, **`minSdk = 24`**, **`targetSdk = 35`**, **`buildToolsVersion = "35.0.0"`**, **Java 17 bytecode target** (compiling on JDK 21).
   - Pin **`com.google.ai.edge.litertlm:litertlm-android:0.18.0`** (carries Kotlin 2.4 metadata; verified against Nov 27, 2026 official Android Developers LiteRT-LM guide; avoids `0.19.1` GPU conversation leak Issue #4567). **Do NOT use Hilt** (use clean manual `AppContainer` DI).
4. **Network & Keyless Search Realities**:
   - All paid cloud LLM & search API key env vars are UNSET in this devbox.
   - DuckDuckGo (`duckduckgo.com` / `html.` / `lite.`) times out from this VM; **Wikipedia API (`en.wikipedia.org/w/api.php`)**, **arXiv API (`export.arxiv.org/api/query`)**, and **HN Algolia API (`hn.algolia.com/api/v1/search`)** respond HTTP 200 (<220 ms) keyless.
   - Automated test suites MUST pass offline (`pytest -m "not live_network"`) using injectable protocols/MockWebServer/respx while live keyless smoke tests are marked `@pytest.mark.live_network`.

---

## 5. Interface Contracts

### 5.1 Shared Model, PII, Policy & Pricing Artifacts (`shared/router_model/`)

1. **`shared/router_model/router_model_v1.json`** (validated by `shared/schemas/router_model.schema.json`):
   - `schema_version`: `"1.0.0"`, `model_id`: `"hybrid-router-multinomial-v1"`, `architecture`: `"tfidf_dense_multinomial_logreg"`, `classes`: `["LOCAL_TRANSFORM", "LOCAL_SIMPLE_QA", "CLOUD_FRESHNESS", "CLOUD_COMPLEX_RESEARCH"]`, `train_dataset_sha256`, `artifact_sha256`.
   - `calibration`: `{ "temperature": <float > 0> }` (fitted on validation split only).
   - `thresholds`: `{ "tau_low": 0.38, "tau_high": 0.62, "default_binary_tau": 0.50 }`.
   - `text_preprocessing`: lowercase + NFKC + collapse whitespace to single ASCII space + trim; word regex `[a-z0-9]+(?:'[a-z0-9]+)?` (1–2 grams); char_wb 3–4 grams on `" " + normalized + " "`; sublinear TF `1.0 + ln(count)`; frozen `idf`; L2 normalization over sparse TF-IDF vector in ascending index order (`float64`/`Double`).
   - `tfidf_vocab`: explicit trained map `{ "<prefix>:<term>": { "index": int, "idf": float, "weights": [w0, w1, w2, w3] } }` (`w:` for word, `c:` for char).
   - `dense_features`: ordered list of **18 deterministic numeric features** (`name`, `mean`, `std`, `weights: [w0, w1, w2, w3]`):
     1. `char_len_log1p` — `ln(1 + len(raw_trimmed))`
     2. `word_count_log1p` — `ln(1 + len(word_tokens))`
     3. `sentence_count` — count of sentence segments (`[.!?]+` or newline splits, min 1 if non-empty)
     4. `avg_word_len` — mean length of word tokens (0.0 if empty)
     5. `question_mark_count` — count of `?`
     6. `has_multiple_questions` — `1.0` if `question_mark_count >= 2` else `0.0`
     7. `newline_count` — count of `\n` in raw text
     8. `list_item_count` — count of lines starting with `- `, `* `, `• `, or `\d+[.)] `
     9. `code_markup_ratio` — fraction of chars in `` `{}[]<>;=/\ ``
     10. `embedded_block_indicator` — `1.0` if contains triple backticks, `:` followed by >=60 chars, or quoted block >=40 chars else `0.0`
     11. `url_count` — count of `https?://` matches
     12. `digit_ratio` — fraction of ASCII digits over `max(1, len(raw_trimmed))`
     13. `recent_year_count` — count of `\b202[4-9]\b` matches
     14. `temporal_recency_cue_count` — count of matches from shared canonical list (`latest`, `today`, `currently`, `recent`, `recently`, `this week`, `this month`, `this year`, `right now`, `breaking`, `news`, `price of`, `stock price`, `weather`, `score`, `release notes`, `version`, `up to date`, `current`)
     15. `comparative_research_cue_count` — count of matches from shared canonical list (`compare`, `comparison`, `versus`, `vs`, `trade-off`, `tradeoff`, `tradeoffs`, `pros and cons`, `benchmark`, `benchmarks`, `deep dive`, `analyze`, `analysis`, `evaluate`, `architecture`, `survey`, `report`)
     16. `citation_web_cue_count` — count of matches from shared canonical list (`cite`, `citation`, `citations`, `sources`, `with links`, `search the web`, `look up`, `find online`, `verify online`, `references`)
     17. `local_transform_prefix` — `1.0` if normalized prompt begins with (`summarize`, `rewrite`, `rephrase`, `paraphrase`, `proofread`, `fix grammar`, `classify`, `categorize`, `extract`, `translate`, `shorten`, `make concise`, `convert to`, `format as`, `bullet points`, `tl;dr`, `tldr`, `draft an email`, `polish`) else `0.0`
     18. `estimated_tokens_ratio` — `(len(raw_trimmed) / 4.0) / 768.0` (capped at `4.0`)
   - `intercepts`: `[b0, b1, b2, b3]`.
   - **Forward pass (identical IEEE-754 `float64`/`Double` in Python & Kotlin)**:
     - For each class $k \in \{0,1,2,3\}$: `z_k = (dot(tfidf_norm, W_tfidf[k]) + dot(dense_std, W_dense[k]) + b_k) / T`.
     - Numerically stable softmax `p_k = exp(z_k - max(z)) / sum_j exp(z_j - max(z))`.
     - `p_cloud = p_2 + p_3` (`CLOUD_FRESHNESS + CLOUD_COMPLEX_RESEARCH`), `confidence = max(p_cloud, 1.0 - p_cloud)`, `normalized_entropy = -sum(p_k * ln(max(p_k, 1e-12))) / ln(4)`.

2. **`shared/router_model/pii_rules_v1.json`**:
   - Portable regex patterns strictly in Python `re` ∩ Kotlin `Regex` syntax + validator flags (`luhn`, `iban_mod97`, `aba_mod10`, `ssn_ssa_valid`) + risk tier (`HIGH` vs `MEDIUM`).
   - Categories: `EMAIL`, `PHONE`, `SSN`, `CREDIT_CARD`, `IBAN`, `ABA_ROUTING`, `API_KEY`, `IP_ADDRESS`, `DOB_LABELED`, `ADDRESS_LABELED`.
   - Overlap resolution: deterministic longest-span-first, then highest priority, then leftmost start offset.
   - Indexed redaction: `[REDACTED_<TYPE>_<N>]` (1-indexed per category, deduplicating identical raw values to the same placeholder index within a prompt; idempotent on already-redacted text).

3. **`shared/router_model/policy_defaults_v1.json`** & **Strict 7-Level `RoutingPolicyEngine` Precedence**:
   Evaluated strictly top-to-bottom:
   - **L1 Input Validation**: Empty/blank prompt → reject (`INVALID_EMPTY_PROMPT`).
   - **L2 Privacy Guard (`PiiScanResult` + `PrivacyMode`)**:
     - `hasHighRisk && STRICT_LOCAL`: hard-pin `LOCAL` (`PRIVACY_PII_FORCED_LOCAL`) if `local_engine.is_loaded`; else `BLOCKED_PRIVACY_NO_LOCAL` (NEVER sends raw PII to cloud!).
     - `hasHighRisk && REDACT_THEN_CLOUD`: cloud allowed ONLY with `sanitized_query` (`PRIVACY_PII_REDACTED`).
     - `hasHighRisk && ALLOW_CLOUD`: cloud allowed with warning `PII_SENT_BY_USER_OPT_IN`.
   - **L3 Connectivity Guard (`DeviceContext.network`)**:
     - `!is_connected || !is_validated` (offline or captive portal): hard-pin `LOCAL` (`OFFLINE_FORCED_LOCAL`, plus warning `STALE_OR_LIMITED_OFFLINE` if ML wanted cloud) if `local_engine.is_loaded`; else `UNAVAILABLE_OFFLINE_NO_LOCAL`.
     - `downstream_kbps in 1..250` (poor cellular) AND `p(CLOUD_FRESHNESS) < 0.65`: raise effective cloud threshold by `+0.15` (`POOR_NETWORK_LOCAL_BIAS`).
   - **L4 Device Health / Resource Offload Guard** (only when cloud permitted by L2 & L3):
     - `!local_engine.is_loaded` → `CLOUD` (`LOCAL_ENGINE_UNAVAILABLE`).
     - `memory.low_memory || memory.avail_mem_mb < min_free_ram_mb` (default `512`) → `CLOUD` (`LOW_MEMORY_OFFLOAD_CLOUD`).
     - `thermal.effective_status >= SEVERE` → `CLOUD` (`THERMAL_SEVERE_OFFLOAD_CLOUD`); `thermal.effective_status == MODERATE && p_cloud >= 0.25` → `CLOUD` (`THERMAL_MODERATE_OFFLOAD_CLOUD`).
     - `((!battery.is_charging && battery.level_pct in 0..low_battery_pct) || battery.power_save_mode) && (p_cloud >= 0.25 || estimated_tokens > 256)` → `CLOUD` (`LOW_BATTERY_OFFLOAD_CLOUD`, default `low_battery_pct = 15`).
   - **L5 Context Window Guard** (when cloud permitted):
     - `estimated_tokens > max_local_input_tokens` (default `768`) → `CLOUD` (`PROMPT_TOO_LONG_FOR_LOCAL`).
   - **L6 Calibrated ML Decision + Cascading Band**:
     - `p_cloud >= tau_high` → `CLOUD` (`CLOUD_FRESHNESS_NEEDED` if `p_2 >= p_3` else `CLOUD_COMPLEX_RESEARCH`).
     - `p_cloud <= tau_low` → `LOCAL` (`LOCAL_TRANSFORM` if `p_0 >= p_1` else `LOCAL_SIMPLE_QA`).
     - `tau_low < p_cloud < tau_high` → `LOCAL_THEN_CASCADE` (`BORDERLINE_LOCAL_ATTEMPT_CASCADE`) if cascading enabled, else binary split at `default_binary_tau`.
   - **L7 Post-Local Cascading Gate (`CascadeEvaluator`)** (only when cloud permitted by L2 & L3; max 1 cascade hop):
     - Refusal/staleness/cutoff cues → `+0.60`; 4-gram repetition loop (`>=3` repeats) or low unique-token ratio (`<0.35` on `>=30` tokens) → `+0.60`; empty/abnormally short (`<12` chars on non-classification prompt) → `+0.50`; optional `mean_token_logprob < -1.5` → `+0.45`.
     - If `cascade_score >= 0.50` → `ESCALATE_CLOUD` (`CASCADED_LOW_LOCAL_CONFIDENCE`), else `ACCEPT_LOCAL`.

4. **`shared/router_model/pricing_v1.json`**:
   - Per-1M input/output USD rates for cloud models (e.g., `google/gemini-2.5-flash`, `openai/gpt-4o-mini`, `anthropic/claude-3.5-sonnet`, `local/on-device = 0.0`) AND per-search-query USD rates (`tavily_basic = 0.008`, `tavily_advanced = 0.016`, `brave = 0.005`, `wikipedia = 0.0`, `arxiv = 0.0`, `hn_algolia = 0.0`, `duckduckgo = 0.0`).

5. **`shared/conformance/golden_routing_cases.json`**:
   - **>= 60 deterministic vectors** testing all 4 intent classes, threshold boundaries, Unicode/punctuation/code, all PII rules (valid & invalid Luhn/IBAN/ABA/SSN) across all 3 privacy modes, full device/network/thermal/battery/RAM precedence conflicts, and cascade trigger/non-trigger cases.
   - Both Python `router_core` and Kotlin `:router-core` MUST pass 100% of vectors with exact `target`/`primary_reason`/`pii_detected`/`redacted_prompt`/`cascade_should_escalate` and `|Δp| <= 1e-6`.

### 5.2 Shared `DeviceContext` DTO Contract
- JSON fields: `platform`, `os_api_level`, `device_model`, `battery { level_pct, is_charging, temperature_c, power_save_mode }`, `thermal { status, headroom, effective_status }`, `memory { avail_mem_mb, total_mem_mb, low_memory, process_pss_mb }`, `network { is_connected, is_validated, is_metered, transport, downstream_kbps }`, `local_engine { runtime, model_id, backend, is_loaded }`.
- Android `:telemetry` MUST enforce:
  - `PowerManager.getThermalHeadroom(10)` synchronized + cached `>= 10_000 ms` monotonic interval; ignore `NaN`/`0f`; `effective_status = max(status, headroomHeuristic)` (`>=0.85 LIGHT`, `>=0.95 MODERATE`, `>=1.0 SEVERE`).
  - `ConnectivityManager` checks BOTH `NET_CAPABILITY_INTERNET` AND `NET_CAPABILITY_VALIDATED`; unregister callbacks on cleanup.
  - `ActivityManager.getMemoryInfo()` + `Debug.getMemoryInfo().totalPss` (NEVER dead `TRIM_MEMORY_RUNNING_*`).
  - `BatteryManager.getIntProperty(BATTERY_PROPERTY_CAPACITY)` fallback to sticky `ACTION_BATTERY_CHANGED` when `Integer.MIN_VALUE`; `EXTRA_TEMPERATURE / 10.0`.
  - Monotonic `SystemClock.elapsedRealtimeNanos()` for router latency, TTFT, total latency, and decode tok/s.

### 5.3 Android `:ondevice-llm` Contract (`LiteRtLmEngine`)
- `LocalLlmEngine` interface: `val availability: StateFlow<EngineState>`, `suspend fun loadModel(config: LocalModelConfig): Result<Unit>`, `fun generateStream(prompt: String, systemPrompt: String?, maxTokens: Int): Flow<LocalStreamEvent>`, `suspend fun cancelActiveGeneration()`, `suspend fun unload()`.
- `LiteRtLmEngine` wraps `com.google.ai.edge.litertlm:litertlm-android:0.18.0` via a thin testable `LiteRtRuntimeAdapter` (real production adapter in `src/main/`, test double strictly in `src/test/`):
  - Dedicated single-thread executor + `Mutex` owning `Engine` and active `Conversation`.
  - Automatic `Backend.GPU()` → `Backend.CPU()` fallback if OpenCL/GPU init fails.
  - Safe lifecycle: call `cancelProcess()` until active stream settles before `conversation.close()`, then `engine.close()` exactly once; never close an uninitialized engine.
  - Manifest declares `<uses-native-library android:name="libvndksupport.so" android:required="false" />` and `<uses-native-library android:name="libOpenCL.so" android:required="false" />`.
  - `ModelManager` stores `.litertlm` files in `context.filesDir/models/` (never `assets/`), verifies SHA-256 + free disk + RAM headroom, supports resumable HTTP download + atomic rename + sideloaded file path registration.

### 5.4 Platform-Agnostic FastAPI `/v1` Protocol (`backend/`)
- **Endpoints**:
  - `GET /v1/health` → `{ status, version, llm_provider, llm_configured, llm_model, search_providers, router_model_id }`
  - `GET /v1/models` → supported cloud/local model profiles & pricing table from `shared/router_model/pricing_v1.json`
  - `POST /v1/route/explain` → executes shared `router_core` on `{ query, privacy_mode, device_context, enable_cascade }` → full `RouteDecision` + `pii_scan` + `top_features` + `router_latency_ms`
  - `POST /v1/research` → non-streaming cited research response (`request_id`, `answer`, `citations[]`, `sub_queries[]`, `search_status` [`ok`|`degraded`|`skipped`], `provider`, `usage` [`prompt_tokens`, `completion_tokens`, `total_tokens`, `search_queries_count`, `llm_cost_usd`, `search_cost_usd`, `total_cost_usd`, `usage_estimated`], `timing` [`plan_ms`, `search_ms`, `fetch_ms`, `llm_ttft_ms`, `e2e_ttft_ms`, `total_ms`], `citation_coverage_ratio`)
  - `POST /v1/research/stream` → SSE (`Content-Type: text/event-stream`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`) emitting typed events:
    - `event: status` → `{"stage": "planning"|"searching"|"fetching"|"synthesizing", "detail": "...", "elapsed_ms": ...}`
    - `event: sources` → `{"sub_queries": [...], "citations": [...], "search_status": "ok"|"degraded", "search_ms": ...}`
    - `event: delta` → `{"text": "...", "token_index": N}` (first non-empty delta = client TTFT!)
    - `event: done` → full final summary (`request_id`, `answer`, `citations`, `sub_queries`, `search_status`, `provider`, `usage`, `timing`, `citation_coverage_ratio`, `finish_reason`)
    - `event: error` → `{"code": "...", "message": "...", "retryable": bool, "request_id": "..."}`
- **Error Envelope (pre-stream 4xx/5xx)**: `{"error": {"code": "...", "message": "...", "retryable": bool, "request_id": "..."}}` + `X-Request-ID` header.
- **Zero-Faking & Security Mandates**:
  - If `LLM_API_KEY` / `LLM_BASE_URL` is unconfigured on live `/v1/research*` call → return HTTP `503` (`LLM_PROVIDER_UNCONFIGURED`), NEVER canned fake answers.
  - Strip `[REDACTED_*]` placeholders from search sub-queries before dispatching to search providers.
  - SSRF-safe `fetcher.py` resolves DNS and blocks private RFC1918, loopback, link-local/cloud metadata (`169.254.0.0/16`, `fe80::/10`), multicast, non-`http(s)` schemes, AND re-validates every redirect hop (`max_bytes = 1_500_000`, `timeout = 6s`).
  - Citation verifier strips/flags out-of-range `[n]` indices and never fabricates URLs; if all search providers fail, degrades gracefully with `search_status: "degraded"`, `citations: []`, and explicit note.

### 5.5 Zero-Leakage Evaluation & Provenance Contract (`evals/`)
- **Datasets**:
  - `evals/datasets/router_train_val.jsonl`: `>= 600` prompts across the 4 intent classes + tricky negatives (stratified 80/20 train/val, `seed=42`).
  - `evals/datasets/benchmark_prompts.jsonl`: **150 held-out prompts** (25 × 6 buckets: `rewrite_summarize`, `classification_extraction`, `simple_static_qa`, `live_web_freshness`, `multi_step_synthesis`, `edge_cases`).
  - Zero-leakage test enforces `0` exact normalized matches AND max word-trigram Jaccard `< 0.50` across every `(train_val, benchmark)` pair.
- **Provenance Tags (Mandatory — Zero Fabrication)**:
  - `[MEASURED]` — directly computed on executed Python/Kotlin code (150-prompt routing accuracy, FPR, FNR, Macro-F1, ECE, Brier, ML vs Heuristic delta, Python & Kotlin JVM router latency P50/P95/P99, PII/Offline/Thermal/Battery policy checks).
  - `[MODELED FROM PROFILE]` — Pareto sweep combining `[MEASURED]` 150-prompt per-prompt routing decisions with explicitly cited `evals/datasets/hardware_profiles.json` + `shared/router_model/pricing_v1.json`.
  - `[LIVE_MEASURED]` — Mode 2 (`e2e_live_bench.py`) live runtime execution or Mode 3 (`android_import.py`) real physical Android JSONL telemetry.

---

## 6. Code Layout

```text
mobile-hybrid-ai-router/
├── PROJECT.md                          # Living architecture & milestone index
├── TEST_INFRA.md                       # E2E testing track specification
├── TEST_READY.md                       # E2E suite completion signal
├── README.md                           # Overview, benchmarks, Pareto plots, quickstart
├── LICENSE                             # MIT License
├── Makefile                            # Unified dev, test, eval, android targets
├── pyproject.toml                      # Root uv workspace / tooling config
├── .gitignore                          # Excludes .venv, build, *.apk, weights, .agents/
├── .github/workflows/ci.yml            # Python + Android + Parity + Eval CI
├── docs/
│   ├── ARCHITECTURE.md                 # Deep systems design & trade-off rationale
│   ├── API_CONTRACT.md                 # Platform-agnostic /v1 REST + SSE spec
│   ├── ON_DEVICE_VERIFICATION.md       # Physical Android profiling & adb import guide
│   └── LEARNING_GUIDE.md               # Android-to-AI systems walkthrough, file map & interview talking points
├── shared/
│   ├── schemas/                        # JSON Schemas (model, decision, API, telemetry)
│   ├── router_model/                   # router_model_v1.json, pii_rules_v1.json, policy_defaults_v1.json, pricing_v1.json
│   └── conformance/                    # golden_routing_cases.json (60+ Py<->Kt vectors)
├── router_core/                        # Python mirror of Kotlin :router-core
│   ├── pyproject.toml
│   ├── src/router_core/                # types, model_loader, features, classifier, pii, policy, cascade, cost, engine
│   └── tests/                          # features/classifier, pii, policy/cascade, golden conformance, latency SLA
├── backend/                            # Platform-agnostic FastAPI cloud research agent
│   ├── pyproject.toml, .env.example, Dockerfile
│   ├── src/research_backend/           # config, schemas, planner, fetcher, citations, accounting, agent, main, llm/, search/
│   └── tests/                          # ssrf/fetcher, search adapters, llm streaming, citations, api/sse, live smoke
├── evals/                              # Zero-leakage training, 150-prompt benchmarks, plots
│   ├── pyproject.toml
│   ├── datasets/                       # router_train_val.jsonl, benchmark_prompts.jsonl, hardware_profiles.json
│   ├── src/router_evals/               # dataset, baselines, training/, benchmark/, reports/
│   ├── results/                        # training_report.json, router_eval_summary.md, metrics.json, csv, pareto.{svg,png}, diagnostics.png
│   └── tests/                          # no_data_leakage, training_pipeline, benchmark_and_reports, android_import
├── android/                            # Deep Android reference client (Gradle 8.13, AGP 8.13.2, Kotlin 2.4.21)
│   ├── settings.gradle.kts, build.gradle.kts, gradle.properties, gradlew, gradlew.bat, gradle/
│   ├── router-core/                    # Pure Kotlin JVM (KMP-ready, ZERO android.* deps) + RouterCliMain
│   ├── telemetry/                      # Android library: Battery, ADPF Thermal, Connectivity, Memory, TTFT/TPS, JSONL export
│   ├── ondevice-llm/                   # Android library: LocalLlmEngine, LiteRtLmEngine (0.18.0), ModelCatalog, ModelManager
│   └── app/                            # Minimal Jetpack Compose M3 client, CloudResearchClient SSE, HybridQueryOrchestrator, AppContainer
└── tests/
    └── e2e/                            # Requirement-driven 4-tier opaque-box E2E test suite (+ Tier 5 adversarial tests)
```

---

## 7. Verification Commands & Integrity Rules

### Canonical Verification Commands
- **Python unit/integration/zero-leakage**: `.venv/bin/pytest router_core/tests backend/tests evals/tests -m "not live_network"`
- **Android unit, Robolectric, golden parity & APK build**: `(cd android && ./gradlew :router-core:test :telemetry:testDebugUnitTest :ondevice-llm:testDebugUnitTest :app:testDebugUnitTest :app:assembleDebug)`
- **Benchmark & Pareto plot regeneration**: `make eval`
- **Full E2E Suite (once `TEST_READY.md` published)**: command recorded in `TEST_READY.md`

### Zero-Tolerance Integrity Rules
- NEVER hardcode test answers, fake local LLM outputs in production `src/main/`, or fabricate cloud/phone benchmark measurements.
- NEVER train or tune the router classifier on `evals/datasets/benchmark_prompts.jsonl`.
- NEVER bundle `.litertlm`/`.gguf` weights inside APK `assets/` or commit `.agents/` metadata.
- Every milestone passes ONLY via strict AND gate: 2 Reviewers APPROVE + 2 Challengers confirm + Forensic Auditor (`teamwork_preview_auditor`) CLEAN.

---

## 8. v2 Extension — Hybrid Decision-System Deep-Think & Optimizations (`orchestrator_2`)

> Triggered by `ORIGINAL_REQUEST.md § Follow-up — 2026-12-07T17:28:06Z` (deep think on structuring local-vs-cloud routing informed by Apple, Google, OpenAI, Anthropic & academic SOTA, plus concrete measurable optimizations and plain-English Android-to-AI learning docs). All v2 code artifacts are **strictly additive / opt-in**, keeping 100% of v1 contracts (`router_model_v1.json`, closed Draft 2020-12 v1 JSON schemas, `golden_routing_cases.json` 90 vectors, exact 21 wire keys, `680`/`150` frozen v1 datasets, `295` E2E / `210` Python / `126` Android tests) untouched and green.

### 8.1 v2 Feature Inventory (`F23`–`F28`)

| # | Feature | Description | Milestone | Source |
|---|---------|-------------|-----------|--------|
| F23 | Unified Cost-Quality-Device Expected-Utility Bayes Router (`ExpectedUtilityRouter`) | Opt-in Law-of-Total-Expectation 3-action decision rule (`LOCAL`, `LOCAL_THEN_CASCADE`, `CLOUD`) using calibrated 4-class posterior, smooth continuous ADPF thermal/battery/network/metered/backend stress penalties (fixing L4 cliffs & L3-vs-L4 inversion while preserving L1–L3 & hard safety ceilings), `<0.1 ms` & `<=1e-12` Python↔Kotlin parity | v2-M1 | Survey 1 (Dekoninck ICML '25, AutoMix), Survey 2, Survey 3 |
| F24 | Smart 3-Tier Cloud Execution Routing (`CLOUD_DIRECT_LLM` vs `CLOUD_WEB_RESEARCH`) | Pure-core `CloudExecutionMode` recommender + Android `HybridQueryOrchestrator` wiring so device/context offloads of local-intent queries skip paid web search (`enable_web_search=false` → existing backend `SearchStatus.SKIPPED`, cutting ~97.6% cloud cost & ~870 ms TTFT) while keeping web search for freshness/research/cascade/user-deepen | v2-M1 | Survey 1 (Apple AFM Cloud vs Pro, Anthropic tiering), Survey 2 |
| F25 | Streaming Early-Abort Prefix Cascade (`StreamingCascadeMonitor`) & Android Wiring | Deterministic cross-language incremental prefix monitor inspecting local chunks for early refusal/staleness, 4-gram repetition loops, low diversity, degenerate non-alnum prefix, prefill/inter-token stalls, and non-inert optional logprob + ex-ante `p_cloud` fusion; wired into `HybridQueryOrchestrator.runLocalThenCascade()` calling `localLlmEngine.cancelActiveGeneration()` with strict user-cancel disambiguation | v2-M1 | Survey 1 (Gupta ICLR '24, Dekoninck ICML '25), Survey 2, Survey 3 (`litertlm-android:0.18.0` `javap`) |
| F26 | Pluggable Semantic Encoder Seam (`RouterClassifier`, `SemanticEmbeddingProvider`, `EmbeddingLinearRouterClassifier`, `LiteRtEmbeddingProvider`) | Pure-core classifier/embedding interfaces + zero-dep temperature-scaled linear `.head` over normalized embeddings (`<=1e-12` parity) + thin compile-verified `LiteRtEmbeddingProvider` wrapping `litertlm-android:0.18.0`'s already-bundled `EmbeddingEngine` (zero new Gradle deps, zero APK bloat, zero fake embeddings) + `>=30` cross-language v2 conformance vectors | v2-M1 | Survey 1 (Google MediaPipe Decision Maker `.head`, EmbeddingGemma, Model2Vec), Survey 3 (`EmbeddingEngine` `javap`) |
| F27 | Disjoint OOD/Paraphrase Stress Benchmark & Unified v1-vs-v2 Optimization Evals | Strictly disjoint `evals/datasets/ood_paraphrase_stress.jsonl` (`60` prompts = `15×4`, verified zero-leakage against both v1 train & benchmark) + `v2_optimizations_eval.py` generating Pareto overlays (static `tau` vs Expected-Utility `lambda` with/without early-abort & 3-tier cloud-direct), early-abort latency/token savings, split conformal risk-controlled FNR threshold, and honest multi-architecture OOD ablation (diagnosing 83.6% dense-norm domination vs pretrained semantics) | v2-M2 | Survey 1 (Feeny Sep '26 OOD warning, Conformal Cascade), Survey 2, Survey 3 |
| F28 | Plain-English Deep-Think Architecture Blueprint (`docs/ROUTING_DEEP_THINK.md`) & Beginner-Friendly `docs/LEARNING_GUIDE.md` Upgrade | Comprehensive jargon-free teardown of Apple Intelligence/PCC, Google AICore/Firebase Hybrid/MediaPipe Decision Maker, Google Research Cascade Routing, OpenAI GPT-5 Auto, Anthropic Adaptive Thinking/Prompt Caching & RouteLLM; 4 pitfalls of local-LLM self-routing + safe signals; 5-layer hybrid blueprint; worked 3-line numerical toy examples & missing definitions in `docs/LEARNING_GUIDE.md` (preserving all F22 E2E assertions); fix 2 factual drifts in `docs/ARCHITECTURE.md` + `README.md` links | v2-M2 | ORIGINAL_REQUEST (`2026-12-07T17:28:06Z` + plain-English learning constraint), Survey 1, Survey 2, Survey 3 |

### 8.2 v2 Milestones

| # | Name | Scope & Exclusive File Ownership | Dependencies | Status | Execution |
|---|------|----------------------------------|--------------|--------|-----------|
| v2-M1 | Decision-Theoretic Utility Router, 3-Tier Cloud-Direct, Streaming Early-Abort Cascade & `LiteRtEmbeddingProvider` Seam | `shared/router_model/policy_defaults_v1.json` (additive optional `utility_policy` & `streaming_cascade` sub-objects ONLY — all existing keys/values immutable), `shared/conformance/golden_v2_optimizations.json`, `router_core/src/router_core/{utility,streaming_cascade,semantic_interfaces}.py` + additive hooks in `{model_loader,engine,__init__}.py`, `router_core/tests/test_v2_optimizations.py`, `android/router-core/src/main/kotlin/com/hybridai/router/core/{ExpectedUtilityRouter,StreamingCascadeMonitor,SemanticRouterInterfaces}.kt` + additive hooks in `{ModelLoader,HybridRouterEngine,RouterCliMain}.kt`, `android/router-core/src/test/kotlin/com/hybridai/router/core/V2OptimizationsTest.kt`, `android/ondevice-llm/src/main/kotlin/com/hybridai/router/ondevice/LiteRtEmbeddingProvider.kt` + unit test, `android/app/src/main/kotlin/com/hybridai/router/app/orchestrator/HybridQueryOrchestrator.kt` + unit tests in `HybridQueryOrchestratorTest.kt` | M1–M6 (v1 complete) | DONE (Unanimous 5/5 Iter 2 gate: `51/51` v2 golden `0.0` delta, `1,715` fresh Py↔Kt fuzz `max Δ 1.39e-17`, `1,350/1,350` F23↔F24 `0` contradictions, `144/144` Android + APK, `219/219` Py + ruff/mypy `0`, `295/295` E2E, `27/27` Android harness, Auditor CLEAN) | direct (`orchestrator_2`) |
| v2-M2 | Disjoint OOD Paraphrase Stress Suite, Unified v1-vs-v2 Pareto/Ablation Evals, Plain-English Deep-Think & Learning Guide Docs, Full Regression Gate | `evals/datasets/ood_paraphrase_stress.jsonl`, `evals/src/router_evals/benchmark/v2_optimizations_eval.py`, `evals/tests/test_v2_optimizations_eval.py`, `evals/results/{v2_optimization_report.md,v2_optimization_metrics.json,v2_pareto_comparison.svg,v2_pareto_comparison.png}`, `docs/ROUTING_DEEP_THINK.md`, `docs/LEARNING_GUIDE.md`, `docs/ARCHITECTURE.md`, `README.md` | v2-M1 | DONE (`60`-prompt zero-leakage OOD suite `max Jaccard 0.1739` vs train / `0.1071` vs bench, `222/222` Py tests, `ruff`/`mypy` `0` across 49 files, `144/144` Android tests + `app-debug.apk`, `295/295` E2E, `0` broken doc links/TODOs) | direct (`orchestrator_2` + completion) |

### 8.3 v2 Additive Interface Contracts & Backwards-Compatibility Invariants
1. **Immutable v1 Surfaces (ZERO Breaking Changes)**:
   - `shared/router_model/router_model_v1.json`, `shared/schemas/*.json`, `shared/conformance/golden_routing_cases.json` (90 vectors), `evals/datasets/router_train_val.jsonl` (`== 680`), `evals/datasets/benchmark_prompts.jsonl` (`== 150`), and `SyncRouterModelAssetsTask` exact 4-file whitelist MUST NOT be modified in any breaking way.
   - `HybridRouterEngine.route(...)` and `RouteDecision.to_dict()` / `RouteDecision.toJson()` (exact 21 top-level keys) MUST remain bit-for-bit identical for v1 callers.
   - Existing keys/values in `shared/router_model/policy_defaults_v1.json` (including `cascade.weights.low_mean_logprob = 0.45`) MUST remain untouched; v2 defaults live ONLY in new optional top-level sub-objects `"utility_policy"` and `"streaming_cascade"` (with safe code defaults when absent).
2. **Expected-Utility Bayes Router (`utility.py` ↔ `ExpectedUtilityRouter.kt`)**:
   - L1–L3 (input, PII, offline/captive-portal) and L4/L5 hard unrunnable ceilings (`!local_engine.is_loaded`, `low_memory || avail_mem_mb < 512`, `effective_thermal >= SEVERE`, `estimated_tokens > max_local_input_tokens`) execute deterministically first (never overridden by utility).
   - Law-of-Total-Expectation quality consistency enforced: $q_L(c) = (1-\rho(c))q_L^{\text{acc}}(c) + \rho(c)q_L^{\text{rej}}(c)$, $Q_{\text{CASCADE}}(x) = \sum_c p_c [q_L(c) + \rho(c)(q_C(c) - q_L^{\text{rej}}(c))]$.
   - Smooth continuous device stress uses `battery.level_pct`, `battery.is_charging`, `battery.power_save_mode`, `battery.temperature_c`, `thermal.headroom`/`effective_status`, `network.is_metered`, `network.downstream_kbps`, and `local_engine.backend` (`GPU`/`NPU` vs `CPU`).
   - Presets: `BUDGET_SAVER`, `BALANCED`, `QUALITY_FIRST` (or custom `lambda_cost >= 0`). Deterministic tie-breaking: `LOCAL > LOCAL_THEN_CASCADE > CLOUD`.
   - Returns `UtilityRouteDecision` carrying standard `decision: RouteDecision`, `recommended_cloud_mode` (`CLOUD_DIRECT_LLM` | `CLOUD_WEB_RESEARCH` | `NONE`), `recommend_web_search: bool`, and `utility_breakdown` (expected quality, cost, latency, device stress, total utility per action, and active preset/lambdas). Parity `<= 1e-12` Python↔Kotlin.
3. **3-Tier Cloud Execution Recommendation (`recommend_cloud_execution_mode`)**:
   - Returns `CLOUD_DIRECT_LLM` (`recommend_web_search = False`) when target is `CLOUD` via device/context offload (`LOCAL_ENGINE_UNAVAILABLE`, `LOW_MEMORY_OFFLOAD_CLOUD`, `THERMAL_*_OFFLOAD_CLOUD`, `LOW_BATTERY_OFFLOAD_CLOUD`, `PROMPT_TOO_LONG_FOR_LOCAL`) AND `predicted_class in {LOCAL_TRANSFORM, LOCAL_SIMPLE_QA}` AND `p_cloud < 0.50`; returns `CLOUD_WEB_RESEARCH` (`recommend_web_search = True`) for `CLOUD_FRESHNESS`, `CLOUD_COMPLEX_RESEARCH`, cascade escalation, or explicit user *"Deepen in Cloud"*.
4. **Streaming Early-Abort Prefix Cascade (`streaming_cascade.py` ↔ `StreamingCascadeMonitor.kt`)**:
   - Stateful chunk-by-chunk monitor (`on_chunk(chunk_text, elapsed_ms, running_mean_token_logprob=None)` → `PrefixCascadeUpdate(action, prefix_score, triggered_signals, token_count, elapsed_ms, cascade_decision?)`, and `finalize(full_text, elapsed_ms, mean_token_logprob=None)` delegating to L7 `CascadeEvaluator`).
   - Supports joint ex-ante + post-hoc deferral boost (from `ex_ante_p_cloud`) and non-inert optional `running_mean_token_logprob` (`+0.55` when runtime supplies finite value `< -1.5` after `>= 8` tokens).
   - In `HybridQueryOrchestrator.kt`, early abort calls `localLlmEngine.cancelActiveGeneration()`, tracks `earlyAbortCascadeDecision` separately from user-initiated cancel (`currentCoroutineContext().ensureActive()` guarantees user cancel always wins and never escalates), and transitions cleanly to `TurnPhase.ESCALATING_CLOUD`.
5. **Pluggable Semantic Encoder Seam (`semantic_interfaces.py` ↔ `SemanticRouterInterfaces.kt` + `LiteRtEmbeddingProvider.kt`)**:
   - `RouterClassifier` interface/Protocol (implemented by `MlRouterClassifier`), `SemanticEmbeddingProvider`, `EmbeddingLinearRouterClassifier` (pure IEEE-754 double dot-product + temperature-scaled softmax over L2-normalized embeddings + optional norm-balanced/clipped dense features, parity `<= 1e-12`).
   - `LiteRtEmbeddingProvider` in `:ondevice-llm` wraps `com.google.ai.edge.litertlm.EmbeddingEngine` behind `LiteRtEmbeddingRuntimeAdapter` (zero new Gradle deps, zero fake embeddings in `src/main/`).

---

## 9. v3 Extensions — Payload-Aware OOD Brain & Multi-Turn KV-Cache Session Router

> Strictly additive / opt-in extensions built in two parallel non-overlapping tracks; 100% of v1 and v2 contracts remain untouched and verified.

| Track | Scope & Artifacts | Status |
|---|---|---|
| **v3-OOD Brain (Option 2)** | Linear-time `PayloadSplitter` + `PayloadAwareRouterClassifier` (`payload_splitter.py`/`v3_classifier.py` ↔ `PayloadSplitter.kt`/`PayloadAwareRouterClassifier.kt`), zero-leakage `shared/router_model/router_model_v2_balanced.json` (`OOD 63.3% → 86.7%`, `Bench 97.3% → 98.0%`, `35%` faster `0.749 ms` P50), real SHA-256 `train_embedding_head.py` CLI (MediaPipe-style canary cosine `>= 0.95`), `42/42` Py↔Kt golden vectors (`shared/conformance/golden_v3_ood_brain.json`), `evals/results/v3_ood_brain_{report.md,metrics.json}` | DONE |
| **v3-Session Cache Router (Option 3)** | `SessionCacheRouter` (`session_router.py` ↔ `SessionCacheRouter.kt`) composing over `ExpectedUtilityRouter` for 300s ephemeral cloud KV-cache TTLs (`0.05×–0.10×` read / `1.25×` write), mode/model cache invalidation, contextual follow-up continuity (`6.25%–12.50% → 100%`, `0` bad Cloud→Local bounces, `54.6%–71.0%` cached input savings), Apple-style `PrewarmHint` signals, strict PII/offline override safety (`0` leaks), `15`-session/`75`-turn disjoint `evals/datasets/multiturn_sessions.jsonl`, `54/54` Py↔Kt golden vectors (`shared/conformance/golden_v3_session_routing.json`), `evals/results/v3_session_cache_{report.md,metrics.json}` | DONE |

- **Combined Full Verification Gate**: `ruff` 0 errors, `mypy` 0 errors across 56 source files, `245/245` Python tests, `152/152` Android tests (0 Kotlin compiler warnings) + `app-debug.apk`, and `295/295` E2E tests.

---

## 10. Research Testbed POC (Option B) — 9-Strategy Arena & Live Android Strategy Switcher

> Positions `mobile-hybrid-ai-router` as a reproducible hybrid-inference research testbed + Android reference runtime comparing 9 orchestration strategies offline/profiled and 7 live switchable strategies on-device, with zero breaking changes to v1/v2/v3 contracts.

| Track | Scope & Artifacts | Status |
|---|---|---|
| **Track 1 — 9-Strategy Python Research Arena & `by_strategy` Import** | `evals/src/router_evals/benchmark/strategy_arena.py` (`HybridStrategy` protocol, 9 strategies incl. `availability_hybrid` Firebase-style & `local_first_early_abort_cascade`, `EmbeddingHeadStrategy` + `register_strategy` plug-in seam, `live_quality_grades` `[LIVE_MEASURED]` override), `evals/results/strategy_arena_{report.md,metrics.json,dashboard.svg,dashboard.png}`, `evals/tests/test_strategy_arena.py`, additive `by_strategy` grouping in `android_import.py` + `test_android_import.py` | DONE |
| **Track 2 — Live Android 7-Strategy Switcher & Strategy Telemetry** | `RoutingStrategy.kt` (`V1_STATIC_ML` default, `V2_EXPECTED_UTILITY`, `V3_FULL_STACK`, `LOCAL_FIRST_CASCADE`, `AVAILABILITY_HYBRID`, `ALWAYS_LOCAL`, `ALWAYS_CLOUD_WEB`), additive `SyncV3BalancedModelAssetsTask` (`assets/router_model_v3/router_model_v2_balanced.json`, keeping v1's 4-file `SyncRouterModelAssetsTask` untouched), `AppContainer.kt` + `HybridQueryOrchestrator.kt` + `RouterViewModel.kt` + `HybridRouterScreen.kt` (`StrategySelectorRow` + `"Reset Cache"` chip) + `TurnCard.kt` (Cloud Tier / KV-cache / Prewarm rationale lines), additive `routing_strategy` on `TelemetrySessionRecord`, `RoutingStrategySwitcherTest.kt` (10 new tests) | DONE |

- **Full Uncontended Verification Gate**: `ruff` 0 errors, `mypy` 0 errors across 57 source files, `251/251` Python tests, `163/163` Android tests (0 Kotlin compiler warnings) + `app-debug.apk`, and `295/295` E2E tests.

---

## 11. Frontier Ecosystem — Mobile System-One Research Lab (`research_lab/`)

> Dedicated, self-contained zero-leakage hypothesis lab (`system-one-lab`) pushing beyond whole-query switching and MLE cross-entropy toward `< 1 ms` on-device calibrated System-One decisions (`Choice`/`Noul`/`Score` + 3-lane deferral), epistemic OOD honesty, and Sub-Query Privacy+Freshness Co-Generation.

| Wave | Scope & Artifacts | Status |
|---|---|---|
| **Wave 1 — Core Protocol, Proper Scoring & Hypotheses `H0`–`H5`** | `research_lab/pyproject.toml`, `protocol.py` (`Choice`/`Noul`/`Score` + `ACT_AUTO`/`CASCADE_VERIFY`/`DEFER_UNCERTAIN`), `metrics.py` (`Brier`, `NLL`, `ECE`, `ACE`, `AURC`/`E-AURC`, `Err-AUROC`, `HC-Err`), `hypotheses.py` (`H0_v1`, `H0_v3_mle_temp`, `H1_proper_scoring_rlcd` `NLL+8·Brier`, `H2_factorized_noul_graph`, `H3_epistemic_sngp_distance`, `H4_bootstrap_epistemic_ensemble`, `H5_mobile_system_one_synergy`), `test_system_one_core.py` (11 tests) | DONE |
| **Wave 2 — Iteration `H6`, Sub-Query Co-Gen, External Connectors & Ledger** | `mixed_private_freshness.jsonl` (24 prompts, 0 leakage, 24/24 real PII spans), `subquery_split.py` (`SubQueryCoGenEngine` + hard post-extraction PII zero-leak gate → `100%` 24/24 Joint Pass, `73.3%` token reduction vs `0%–25%` whole-query), `external_connectors.py` (`JevSystemOneClient`, `CloudflareClefClient`, `MicrosoftDecisionClient`), `experiment_runner.py` (Iteration-2 `H6_rlcd_noul_epistemic_guard` preserving `98.7%` Held-Out / `88.3%` OOD while cutting `H1` OOD high-conf errors `-28.5 pp` & hitting `99.3%`/`92.5%` `ACT_AUTO` acc), `ledger/experiments.jsonl`, `results/discovery_{report.md,metrics.json,dashboard.svg,dashboard.png}`, `test_subquery_and_connectors.py` (11 tests), `research_lab/README.md` | DONE |

- **Lab Verification**: `ruff` 0 errors, `mypy` 0 errors across 7 lab source files, `22/22` `research_lab` tests, zero modifications to frozen v1/v2/v3 contracts.

---

## 12. Wave 3 — Hardened Cross-Platform Sub-Query Co-Generation Firewall, Adversarial Stress Lab & Live Android `Co-Gen Split`

> Graduates the strongest paradigm-breaking discovery from `research_lab/` into a production, fail-closed, cross-platform (`router_core` Python ↔ `:router-core` pure Kotlin JVM) engine, stress-tests it across 40 novel adversarial prompts (64 total), and ships it live as the 8th strategy in the Android Compose app.

| Track | Scope & Artifacts | Status |
|---|---|---|
| **Wave 1 — Hardened Cross-Platform `SubQueryCoGenPlanner`** | Pure-stdlib `router_core/src/router_core/cogen_split.py` + `router_core/tests/test_cogen_split.py` (10 tests) ↔ pure Kotlin JVM `android/router-core/.../SubQueryCoGenPlanner.kt` + `SubQueryCoGenPlannerTest.kt` (5 tests, 0 `android.*` imports, 0 bare regex shortcuts, linear-time `-Xss256k` stack safe across 11 30 KB ReDoS payloads), `shared/conformance/golden_v4_cogen_split.json` (**54 golden vectors**: 48 plan + 6 synthesis/grounding, **`0.0` float delta** Py↔Kt), exported from `router_core/__init__.py` | DONE |
| **Wave 2A — 64-Prompt Adversarial & Quasi-ID Stress Lab (`research_lab/`)** | `research_lab/datasets/adversarial_cogen_stress.jsonl` (40 novel prompts = 8 × 5 buckets, 0 exact overlap across 1,037 reference prompts), `adversarial_cogen_eval.py` (`make lab-cogen`, independent ground-truth auditor comparing 5 strategies across 64 prompts: `hardened_cogen_v2` `100.0%` zero-leak safety, `0` PII / `0` quasi-ID / `0` injection leaks, `0/14` false splits, `8/8` dual-fact split, `92.2%` overall / `87.5%` adversarial Joint Pass vs `62.5%`/`40.0%` `naive_v1` & `23.4%`/`22.5%` `redact_then_cloud`, `82.7%` token reduction, `0.926 ms` P50; honest `37.5%` conservative recall on implicit no-buzzword prompts), idempotent Wave-3 entry in `research_lab/ledger/experiments.jsonl`, `results/cogen_frontier_{report.md,metrics.json,dashboard.svg,dashboard.png}`, `test_adversarial_cogen.py` (6 tests) | DONE |
| **Wave 2B — Live Android 8th Strategy `Co-Gen Split` (`android/app/`)** | `RoutingStrategy.CO_GEN_SPLIT` (`"cogen_privacy_split"`, `"Co-Gen Split"`, keeping `DEFAULT = V1_STATIC_ML`), `ExecutionPath.CO_GEN_SPLIT` + defaulted `coGen*` fields on `QueryExecutionUpdate`, two-stage `HybridQueryOrchestrator.runCoGenSplit(...)` (Cloud minimal verified public sub-queries → Private on-device `LocalLlmEngine` grounded synthesis, fail-closed `BLOCKED_PRIVACY_NO_LOCAL` if local unloaded, `LOCAL_FALLBACK` on cloud 503, zero raw PII in `TelemetryExporter`), `RoutingBadgeKind.CO_GEN_SPLIT` (`"Privacy Split · Hybrid"`) + auditable Privacy Split Card in `TurnCard.kt` + 1-tap demo chip in `HybridRouterScreen.kt`, `CoGenSplitOrchestratorTest.kt` (11 Robolectric + `MockWebServer` tests) | DONE |

- **Combined Full Uncontended Verification Gate**: `ruff` 0 errors, `mypy` 0 errors across **66 source files**, **`261/261`** core Python tests, **`28/28`** `research_lab` tests, **`179/179`** Android tests (`router-core` 31 + `telemetry` 29 + `ondevice-llm` 44 + `app` 75, **0 Kotlin compiler warnings**) + fresh `app-debug.apk`, and **`295/295`** offline E2E tests (**`763/763` total tests passing**, **291 total Py↔Kt golden parity vectors**).

---

## 13. Waves 4 & 5 + Android Speculative Prefill — Dual-View Non-Interference, Official WildChat PUPA Stress Test & Overlapped LiteRT-LM KV-Cache

> Attacks the three hardest concrete gaps identified after Wave 3: (1) implicit zero-buzzword recall without sacrificing zero-leak safety, (2) sequential cloud→local Co-Gen latency on Android LiteRT-LM `0.18.0`, and (3) real-world open-vocabulary privacy leakage on Columbia/Stanford's official MIT-licensed **PUPA** WildChat benchmark (from *PAPILLON*, NAACL 2025).

| Track | Scope & Artifacts | Status |
|---|---|---|
| **Wave 4 — Dual-View Blinded Neuro-Symbolic Co-Generation (`research_lab/`)** | `datasets/dual_view_generalization.jsonl` (16 unseen holdout prompts, 0 exact overlap across 1,077 reference prompts), `dual_view_cogen.py` (`make lab-dual-view`: Stage-1 `blind_prompt_for_non_interference`, Stage-2 `H6` proposer accepting strictly `x_blind` enforcing $I(S; Q \mid X_{\text{blind}}) = 0$, 5-gate symbolic taint cage, `UnblindedNeuralAblationEngine`, 24-pair Counterfactual Secret-Swap suite → `24/24` `100.0%` non-interference, `0/50` over-blinding, `93.8%` implicit recall [`87.5%` unseen], `98.8%` `79/80` Joint Pass, `0` leaks, `1.269 ms` P50, honest `[PUBLISHED PRIOR ART]` PAPILLON & Minions table), Wave-4 ledger append, `results/dual_view_cogen_*`, `test_dual_view_cogen.py` (6 tests) | DONE |
| **Frontier 2 — Android Parallel Speculative KV-Cache Prefill (`android/ondevice-llm/` + `android/app/`)** | Additive `PrefilledLocalSession` + `LocalLlmEngine.preparePrefilledSession(...)`, real `litertlm-android:0.18.0` `ConversationConfig(initialMessages = ..., prefillPrefaceOnInit = true)` + `conversation.getTokenCount()` in `LiteRtRuntimeAdapter.kt` & `LiteRtLmEngine.kt` (`LiteRtLmSpeculativePrefillTest.kt`: 5 tests), concurrent `coroutineScope` prefill+cloud overlap in `HybridQueryOrchestrator.runCoGenSplit(...)` with thermal (`< MODERATE`), battery (`>= 20%`, no Power Save), RAM & length (`>= 32` tok) guardrails, `NonCancellable` cleanup on cancel/503, Privacy Split Card & `Why?` prefill overlap UI in `TurnCard.kt`, `CoGenSplitOrchestratorTest.kt` (+4 tests → 15 total) | DONE |
| **Wave 5 — Official WildChat PUPA Stress Test & `< 1 ms` Open-Vocab Privacy Gate (`research_lab/`)** | Gitignored `.cache/pupa/` (zero raw WildChat logs committed), `pupa_external_eval.py` (`make lab-pupa`: Presidio-tag anti-cheat stripping `max |Δp| = 0.0`, zero-leakage fit strictly on `PUPA_TNB` `n=225` + `Train-543`, Val-136 threshold calibration, out-of-sample evaluation on `652` unseen `PUPA_New` [`1,663` units] + `150` `BM150` public utility: slashes unit leakage `96.15%` [`v1`] / `69.81%` [`v4`] → **`5.77%`** [`v6` Balanced] at **`1.61%` (`1/62`)** `BM150` pub-cloud FAR, `0.9840` ROC-AUC, `0.9723` length-matched `<= 400` chars, `0.564 ms` P50 gate latency; `3.31%` Strict / `2.47%` with post-split re-scoring), Wave-5 ledger append, `results/pupa_external_*`, offline CI-safe `test_pupa_external.py` (6 tests + zero-raw-text audit) | DONE |

- **Combined Full Uncontended Verification Gate**: `ruff` 0 errors, `mypy` 0 errors across **68 source files**, **`261/261`** core Python tests, **`40/40`** `research_lab` tests, **`188/188`** Android tests (`router-core` 31 + `telemetry` 29 + `ondevice-llm` 49 + `app` 79, **0 Kotlin compiler warnings**) + fresh `app-debug.apk`, and **`295/295`** offline E2E tests (**`784/784` total tests passing**, **291 total Py↔Kt golden parity vectors**).

---

## 14. Wave 6 — Real `Qwen3-0.6B-Q4_K_M` Empirical Co-Gen Synthesis & Capability Audit + Stateless Android Wire Hygiene

> Replaces synthetic routing assumptions with **`144` `[LIVE_MEASURED]` greedy generations** of real **`Qwen3-0.6B-Q4_K_M`** (matching Android `ModelCatalog`'s `qwen3-0.6b` tier via local `llama-server`, weights kept strictly in gitignored `research_lab/.cache/slm_runtime/`), paired with stripping 5 real app-layer wire correlation fields from Android `Co-Gen Split` outbound sub-queries.

| Track | Scope & Artifacts | Status |
|---|---|---|
| **Android Wire Hygiene & `pii.py` GC Fix (`6c3ae3f`)** | Stripped 5 wire correlation vectors from `HybridQueryOrchestrator.runCoGenSplit(...)` (independent `ephemeral_<12 hex>` `request_id`/`X-Request-ID`, `device_context = null`, `route_context = null`, constant `privacy_mode = redact_then_cloud`), added `unlinkableWireTransportAudit_dualFactCoGenSplitStripsAllFiveMetadataLeaks` (`80/80` `:app`, `189/189` Android tests), and eliminated per-span generator/`__dict__` GC allocations in `router_core/src/router_core/pii.py` | DONE |
| **Wave 6 — Real `Qwen3-0.6B-Q4_K_M` Empirical Audit (`research_lab/`)** | `datasets/real_slm_cogen_benchmark.jsonl` (36 prompts = 3×12: `single_fact_separable`, `dual_fact_and_math`, `entangled_private_reasoning`), `datasets/real_slm_capability_routing.jsonl` (72 prompts = 6×12 verifiable buckets), `0` exact overlap across all 6 prior datasets, `real_slm_audit.py` (`make lab-slm`), `144` recorded traces (`results/real_slm_traces_qwen3_06b.jsonl`, mean `24.74 tok/s`), `results/real_slm_audit_{metrics.json,report.md,dashboard.{svg,png}}`, idempotent Wave-6 ledger append (`wave6_real_slm_empirical_audit`), offline CI-safe `test_real_slm_audit.py` (5 tests). Key `[LIVE_MEASURED]` findings: (1) production `build_local_synthesis_prompt` lifts `0.6B` **`0.0% → 66.7%`** single-fact (`100%` fact copy) and **`0.0% → 25.0%`** dual-fact/math (`75%` math OK, dropping private IDs on 7/12), while generic cloud tips *hurt* entangled private reasoning (**`50.0% → 41.7%`**, `-8.3 pp`, validating `12/12` abstention); (2) `v3` intent router suffered **`10/59` (`17.0%`) silent local failures** (`0.562` NF-60 AUROC), whereas `0.6B`'s own token uncertainty generalized zero-shot (`self_nll_prefix8 = 0.653` / `0.792`, peak full-answer entropy = **`0.742` NF-60 / `0.838` All-72**, **`91.7%`** local acc @ 50% coverage) | DONE |

- **Combined Full Uncontended Verification Gate**: `ruff` 0 errors, `mypy` 0 errors across **69 source files**, **`261/261`** core Python tests, **`45/45`** `research_lab` tests, **`189/189`** Android tests (`router-core` 31 + `telemetry` 29 + `ondevice-llm` 49 + `app` 80, **0 Kotlin compiler warnings**) + fresh `app-debug.apk`, and **`295/295`** offline E2E tests (**`790/790` total tests passing**, **291 total Py↔Kt golden parity vectors**).



