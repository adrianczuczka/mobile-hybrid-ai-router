# Mobile Hybrid On-Device & Cloud AI Router (`mobile-hybrid-ai-router`)

> **Platform-agnostic hybrid AI routing architecture, calibrated `< 2 ms` ML router, SSRF-hardened async FastAPI web-research agent, zero-leakage 150-prompt benchmark suite, and deep Android reference client powered by Google AI Edge LiteRT-LM (`0.18.0`).**

Simple queries (summaries, rewrites, classification, static Q&A, and private PII prompts) run **locally on Android** at `$0.00` API cost and low TTFT; complex multi-step or real-time freshness queries escalate over SSE to a **Python FastAPI research agent** that performs async multi-provider web search and returns a verified, cited report.

**New to applied AI from Android engineering?** Start with the **[Android-to-AI Systems Learning Guide](docs/LEARNING_GUIDE.md)** — a guided 6-hop walkthrough mapping every ML, telemetry, LiteRT-LM, SSE/SSRF, and evaluation concept directly to repo files and interview talking points.

---

## 1. Benchmark Results (150 Stratified Zero-Leakage Prompts)

> **Provenance Honesty**: **`[MEASURED]`** metrics execute the real trained `router_core` / Kotlin `:router-core` engine on 150 untouched held-out prompts (`0` exact overlap across `102,000` train/eval pairs, max word-trigram Jaccard `0.2273 < 0.50`). **`[MODELED FROM PROFILE]`** combines `[MEASURED]` routing decisions with [`evals/datasets/hardware_profiles.json`](evals/datasets/hardware_profiles.json) (Pixel 9 Pro LiteRT-LM GPU INT4 + OpenRouter Gemini 2.5 Flash + Tavily Basic) and [`shared/router_model/pricing_v1.json`](shared/router_model/pricing_v1.json) (counting **both** LLM token cost and web-search API cost). For real physical-phone **`[LIVE_MEASURED]`** traces, see [`docs/ON_DEVICE_VERIFICATION.md`](docs/ON_DEVICE_VERIFICATION.md).

| Setup | Routing Acc `[MEASURED]` | FPR (False Cloud) `[MEASURED]` | FNR (Missed Cloud) `[MEASURED]` | Cloud Rate `[MEASURED]` | P50 TTFT ms `[MODELED FROM PROFILE]` | P95 Total ms `[MODELED FROM PROFILE]` | Total $/1k Queries `[MODELED FROM PROFILE]` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always-Local (On-Device) | 58.67% | 0.00% | 100.00% | 0.0% | 235.3 ms | 2,761.9 ms | **$0.00** |
| Always-Cloud (Web Research) | 41.33% | 100.00% | 0.00% | 100.0% | 873.0 ms | 5,112.5 ms | **$11.61** |
| Heuristic Baseline (Keywords + Length) | 86.67% | 12.50% | 14.52% | 42.7% | 277.2 ms | 5,112.6 ms | **$6.39** |
| **Hybrid ML Router (Calibrated + Policy)** | **97.33%** | **0.00%** | **6.45%** | **38.7%** | **273.3 ms** | **5,114.2 ms** | **$6.34** |

### Key Verified Highlights
- **+10.67 pp over Heuristic Baseline `[MEASURED]`**: `97.33%` vs `86.67%` overall (`84.0%` vs `52.0%` on `edge_cases`), with **0.00% false cloud escalations (FPR)** and calibrated **`ECE = 0.0366` / `Brier = 0.0272`** (`T = 1.0543`).
- **45.4% Cloud Cost Reduction & 3.2× Faster P50 TTFT `[MODELED FROM PROFILE]`**: Cuts combined LLM + web-search spend from `$11.61/1k` → `$6.34/1k` while cutting median TTFT from `873.0 ms` → `273.3 ms`.
- **Sub-Millisecond On-Device Routing & Exact Cross-Language Parity `[MEASURED]`**: Pure Kotlin JVM `:router-core` runs at **`P50 = 0.40 ms, P95 = 0.62 ms`** (Python `P95 = 2.26 ms`), passing **90/90 golden conformance vectors** (`max |Δp| = 6.78e-21`) and **150/150 held-out prompts** (`max |Δp| = 1.39e-17`) with zero `android.*` imports (KMP-ready).
- **MLP Ablation `[MEASURED]`**: Calibrated Multinomial LogReg (`14,076` weights) outperformed a 1-hidden-layer `MLP(32)` (`112,740` weights, **8.01× larger**) on validation Macro-F1 (`0.9412` vs `0.8961`).

![Hybrid AI Router Pareto Frontier](evals/results/pareto_frontier.svg)

Full report & diagnostic plots: [`evals/results/router_eval_summary.md`](evals/results/router_eval_summary.md) | [`evals/results/routing_diagnostics.png`](evals/results/routing_diagnostics.png).

### v2 Deep-Think & Additive Decision-System Optimizations (`F23`–`F28`)
Informed by Apple Intelligence / PCC, Google AICore / MediaPipe Decision Maker / EmbeddingGemma, OpenAI GPT-5 Auto, Anthropic tiering/prompt-caching, and 2024–2026 cascade-routing research (see **[Hybrid Routing Deep-Think Guide](docs/ROUTING_DEEP_THINK.md)** and **[v2 Optimization & OOD Stress Report](evals/results/v2_optimization_report.md)**), v2 adds five strictly opt-in optimizations while keeping 100% of v1 schemas, wire keys, and 90 golden vectors untouched:

- **3-Tier `CLOUD_DIRECT_LLM` vs. `CLOUD_WEB_RESEARCH` (`F24`, `[MEASURED]` eligibility × `[MODELED FROM PROFILE]` cost/TTFT)**: When local-intent queries offload to cloud due to thermal/RAM/battery/CPU constraints, skipping paid web search (`enable_web_search = false`) cuts offloaded query cost by **`99.4%`** (`$16.29 → $0.09/1k`) and Avg TTFT by **`888 ms`** (all-150 total bill `$16.01 → $6.40/1k`, **`-60.0%`**).
- **Streaming Early-Abort Prefix Cascade (`F25`, `[MEASURED]` abort chunk × `[MODELED FROM PROFILE]` latency)**: `StreamingCascadeMonitor` inspects local chunks in **`9.96 µs/chunk` P50** and calls `LiteRtLmEngine.cancelActiveGeneration()` mid-stream on refusals, 4-gram loops, or degenerate prefixes — saving **`80.6%–86.9%`** of wasted local decode latency (`1.5–10.8 s`) and **`86.5%–93.8%`** of wasted decode tokens.
- **Expected-Utility Bayes Router + Split Conformal Bounds (`F23`, `[MEASURED]` routing × `[MODELED FROM PROFILE]` Pareto)**: Smooth continuous ADPF thermal/battery/metered-cellular/GPU-vs-CPU stress replaces brittle L4 step-cliffs (`+36.2 µs` mean Python overhead; `BUDGET_SAVER` beats v1 default on **both** quality and cost: `92.87%` at `$6.23/1k` vs. `92.85%` at `$6.34/1k`; Split Conformal `alpha = 0.05` cuts held-out FNR in half from `6.35% → 3.17%`), verified at **`0.0` float delta** across **51/51 v2 golden vectors**.
- **Honest Zero-Keyword OOD Stress Suite & 7-Model Ablation (`F27`, `[MEASURED]`)**: On `evals/datasets/ood_paraphrase_stress.jsonl` (`60` strictly disjoint prompts, `max Jaccard = 0.1739` vs. train, `0.1071` vs. benchmark), v1 drops from `97.3% → 63.3%` because unclipped dense features held **`83.6%`** of L1 attribution. Clipping & norm-balancing recovers **`+15.0 pp`** (`78.3%`), while `TF-IDF Only` hits **`85.0%`** — proving why unseen mutable entities need pretrained embeddings.
- **Zero-Bloat `LiteRtEmbeddingProvider` Seam (`F26`)**: Wraps `com.google.ai.edge.litertlm.EmbeddingEngine` already bundled inside `litertlm-android:0.18.0` behind `SemanticEmbeddingProvider` + `EmbeddingLinearRouterClassifier` (zero new Gradle deps, zero APK bloat).

![v2 Unified Pareto Overlay & Zero-Keyword OOD Ablation](evals/results/v2_pareto_comparison.svg)

### v3 Additive Extensions — Payload-Aware OOD Brain & Multi-Turn KV-Cache Session Router
Building directly on v2's OOD diagnosis and Anthropic/Apple multi-turn systems findings (strictly opt-in; 100% of frozen v1/v2 contracts untouched):

- **Payload-Aware Norm-Balanced Router Brain (`PayloadSplitter` + `PayloadAwareRouterClassifier` → `shared/router_model/router_model_v2_balanced.json`)**: Linear-time separation of user instructions from pasted code blocks, long quotes, and pasted multi-line text plus clipped, norm-balanced (`1/sqrt(15)`) dense clues — trained strictly on `router_train_val.jsonl` (`seed=42`, zero leakage). Lifts zero-keyword OOD (60 prompts) accuracy from **`63.3% → 86.7%`** (**+23.4 pp**; Macro-F1 `0.568 → 0.836`, FPR `20.0% → 0.0%`, `code_block_research` `0% → 100%`, `quoted_cue_local_transform` `50% → 100%`, `homonym_trap_static_qa` `20% → 100%`) AND lifts held-out 150-prompt accuracy from **`97.3% → 98.0%`** (FNR `6.3% → 3.2%`) while running **~35% faster** (`0.749 ms` vs. `1.150 ms` Python P50 `[MEASURED]`). Includes a real SHA-256-verified **`train_embedding_head.py`** CLI ready for external `EmbeddingGemma` / `Model2Vec` JSONL exports and **42 cross-language golden parity vectors** (`shared/conformance/golden_v3_ood_brain.json`). See [`evals/results/v3_ood_brain_report.md`](evals/results/v3_ood_brain_report.md).
- **Multi-Turn KV-Cache-Aware & Speculative Session Router (`SessionCacheRouter`)**: Models 300s ephemeral cloud prompt-cache TTLs (`0.05×–0.10×` cache reads vs. `1.25×` re-writes), cloud mode/model cache invalidation, contextual follow-up continuity, and Apple-style speculative prewarm hints (`PREWARM_LOCAL_ENGINE`, `PREWARM_CLOUD_TLS`, `KEEP_CLOUD_CACHE_WARM`) — while strictly preserving `strict_local` PII and offline overrides (`0` leaks). Across `15` disjoint multi-turn conversations (`75` turns, `evals/datasets/multiturn_sessions.jsonl`), boosts follow-up continuity from **`6.25%–12.50% → 100.00%`** (`0` bad `Cloud → Local` bounces vs. `28–30` stateless), retains `100%` standalone local turns (`21/21`), achieves **`91.43%`** eligible KV-cache hit rate, and cuts cloud LLM input spend by **`54.62%–55.67%`** (up to **`70.96%`** on deep-research threads `[MODELED FROM PROFILE]`) at `+0.086 ms` P50 overhead `[MEASURED]`, verified on **54 cross-language golden vectors** (`shared/conformance/golden_v3_session_routing.json`). See [`evals/results/v3_session_cache_report.md`](evals/results/v3_session_cache_report.md).

---

## 2. Architecture Overview

```text
Android Reference Client (android/)
 ├── :app            Minimal Jetpack Compose UI (Routing Badge + Why, Telemetry HUD,
 │                   Citations, Privacy Modes, Deepen in Cloud, Model Manager Sheet,
 │                   F24 3-Tier Cloud Direct toggle & F25 Streaming Early-Abort wiring)
 ├── :telemetry      Battery, ADPF Thermal Headroom (10s cache), ConnectivityManager
 │                   (INTERNET + VALIDATED captive portal), Memory/PSS, JSONL Exporter
 ├── :ondevice-llm   LocalLlmEngine + real LiteRT-LM 0.18.0 (GPU/CPU fallback,
 │                   single-thread native lifecycle) + LiteRtEmbeddingProvider (v2)
 │                   + ModelCatalog / ModelManager
 └── :router-core    Pure Kotlin JVM (KMP-ready, ZERO android.* imports; v1 + v2
                     ExpectedUtilityRouter, StreamingCascadeMonitor, Semantic seams +
                     v3 PayloadSplitter, PayloadAwareRouterClassifier, SessionCacheRouter)

Platform-Agnostic Core, Cloud Agent & Evals
 ├── shared/         Single-source-of-truth router_model_v1.json, router_model_v2_balanced.json,
 │                   pii_rules_v1.json, policy_defaults_v1.json, pricing_v1.json, JSON schemas,
 │                   90 v1 + 51 v2 + 42 v3-OOD + 54 v3-session golden conformance vectors
 ├── router_core/    Pure-stdlib Python mirror of Kotlin :router-core (0 runtime deps)
 ├── backend/        FastAPI /v1 REST + SSE cloud research agent (async multi-provider
 │                   search, optional CLOUD_DIRECT_LLM mode, SSRF + DNS-pinned fetcher,
 │                   gzip-bomb caps, verified citations)
 └── evals/          Zero-leakage training (v1, v3 balanced, embedding .head CLI), 150-prompt
                     benchmark, 60-prompt OOD stress, 15-session multi-turn benchmark, Pareto
                     plots, Mode 2 live runner, Mode 3 Android importer
```

---

## 3. Quickstart

### 3.1 Python Setup, Tests & Reproducible Benchmarks
```bash
# 1. Create .venv and install router_core, backend, and evals
make setup

# 2. Run offline Python unit, backend security, and zero-leakage tests
make test

# 3. Regenerate the 150-prompt benchmark table, CSV, JSON, and Pareto SVG/PNG plots
make eval

# 4. Regenerate the v2 Pareto, F24/F25 savings, Conformal & 60-prompt OOD ablation report
.venv/bin/python -m router_evals.benchmark.v2_optimizations_eval

# 5. Regenerate the v3 OOD Router Brain & Multi-Turn KV-Cache Session reports
.venv/bin/python -m router_evals.benchmark.v3_ood_brain_eval
.venv/bin/python -m router_evals.benchmark.v3_session_cache_eval

# 6. Run the full 4-tier offline opaque-box E2E suite (295 tests across F1-F22)
make e2e
```

### 3.2 Run the FastAPI Cloud Research Backend
```bash
cp backend/.env.example backend/.env
# Configure LLM_API_KEY (OpenRouter/OpenAI/Gemini/Ollama) and optional TAVILY_API_KEY / BRAVE_API_KEY
# (Keyless Wikipedia, arXiv, and HN Algolia search adapters work out of the box!)
make backend-dev
```

Without `LLM_API_KEY`, `/v1/research` and `/v1/research/stream` honestly return HTTP `503 LLM_PROVIDER_UNCONFIGURED` (zero fake demo answers), while `/v1/health`, `/v1/models`, and `/v1/route/explain` work immediately.

### 3.3 Build & Test the Android Client (4 Modules + Real `app-debug.apk`)
```bash
# Runs unit/Robolectric/cross-language parity tests across :router-core, :telemetry, :ondevice-llm, :app
make android-test

# Assembles android/app/build/outputs/apk/debug/app-debug.apk (zero bundled model weights)
make android-apk
```

To profile on a physical Android phone with real `.litertlm` weights and import `[LIVE_MEASURED]` traces, follow [`docs/ON_DEVICE_VERIFICATION.md`](docs/ON_DEVICE_VERIFICATION.md).

---

## 4. Documentation Index

- **[Android-to-AI Systems Learning Guide](docs/LEARNING_GUIDE.md)** — Beginner-friendly plain-English glossary with 3-line numerical toy examples, 6-hop code walkthrough, and applied-AI interview talking points.
- **[Hybrid Routing Deep-Think Guide](docs/ROUTING_DEEP_THINK.md)** — Industry teardown (Apple PCC, Google AICore/MediaPipe/EmbeddingGemma, OpenAI GPT-5 Auto, Anthropic tiering), why local LLMs shouldn't self-route alone, OOD reality check, and our 5-layer v2/v3 design.
- **[System Architecture & Design Decisions](docs/ARCHITECTURE.md)** — 7-level policy precedence, additive v2/v3 optimizations, cross-language parity, LiteRT-LM threading, and SSRF security architecture.
- **[Platform-Agnostic `/v1` API Contract](docs/API_CONTRACT.md)** — REST & SSE wire specification for Android, iOS, or CLI clients.
- **[Physical Android On-Device Verification Guide](docs/ON_DEVICE_VERIFICATION.md)** — `adb` install, `.litertlm` sideloading, session JSONL export, and `android_import.py`.
- **[150-Prompt v1 Benchmark Report](evals/results/router_eval_summary.md)** — Frozen v1 comparative tables, per-bucket breakdown, threshold sweep, and guardrail audit.
- **[v2 Optimization & Zero-Keyword OOD Stress Report](evals/results/v2_optimization_report.md)** — Expected-Utility Pareto tables, F24 3-tier cost savings, F25 early-abort latency savings, Split Conformal FNR bounds, and 7-model OOD ablation.
- **[v3 OOD Router Brain Report](evals/results/v3_ood_brain_report.md)** — Instruction/Payload separation + norm-balanced classifier (`63.3% → 86.7%` OOD, `35%` faster) & `train_embedding_head.py`.
- **[v3 Multi-Turn KV-Cache Session Router Report](evals/results/v3_session_cache_report.md)** — 15-session / 75-turn prompt-cache continuity, TTL bounce elimination, speculative prewarming, and `54.6%–71.0%` cached input savings.
