# Mobile Hybrid On-Device & Cloud AI Router (`mobile-hybrid-ai-router`)

> **A reproducible mobile-hybrid AI research testbed & Android reference runtime (Google AI Edge LiteRT-LM `0.18.0`) comparing 9 distinct methods of combining on-device + cloud inference across cost, latency, zero-keyword OOD robustness, multi-turn KV-cache economics, thermal/battery stress, and strict privacy.**

Instead of guessing how to combine local phone LLMs with cloud models, this repo benchmarks **9 orchestration paradigms head-to-head** on the exact same zero-leakage datasets (`150` held-out + `60` zero-keyword OOD + `15` multi-turn sessions / `75` turns + `5` degraded mobile profiles) **and** lets you flip live between **8 strategies directly inside the Android Jetpack Compose app** (`v1 Static ML`, `v2 Utility`, `v3 Full Stack`, `Co-Gen Split`, `Local-First Cascade`, `Firebase-Style`, `Always Local`, `Always Cloud`) while exporting per-strategy `[LIVE_MEASURED]` JSONL telemetry.

**New to applied AI from Android engineering?** Start with the **[Android-to-AI Systems Learning Guide](docs/LEARNING_GUIDE.md)** — a plain-English walkthrough with 3-line numerical toy examples mapping every ML, telemetry, LiteRT-LM, SSE/SSRF, and evaluation concept directly to repo files and interview talking points.

---

## 1. Research Testbed: 9-Strategy Hybrid AI Arena

> **Provenance Honesty**: **`[MEASURED]`** executes the real Python/Kotlin routing engines across all 3 disjoint datasets (`0` exact overlap across train/eval/OOD/multi-turn pairs) under `PrivacyMode.STRICT_LOCAL` (`0` PII leaks, `0` offline leaks across all 9 strategies). **`[MODELED FROM PROFILE]`** combines `[MEASURED]` routing actions with [`evals/datasets/hardware_profiles.json`](evals/datasets/hardware_profiles.json), [`shared/router_model/pricing_v1.json`](shared/router_model/pricing_v1.json), and [`shared/router_model/policy_defaults_v1.json`](shared/router_model/policy_defaults_v1.json). Plug in real **`[LIVE_MEASURED]`** LLM-judge grades (`live_quality_grades`) or physical-phone `by_strategy` JSONL traces via [`docs/ON_DEVICE_VERIFICATION.md`](docs/ON_DEVICE_VERIFICATION.md).

| Strategy | Pareto (BM150) | Held-Out 150 Acc `[MEASURED]` | Exp. Quality `[MODELED FROM PROFILE]` | Total $/1k `[MODELED FROM PROFILE]` | GPU / CPU TTFT ms `[MODELED FROM PROFILE]` | Zero-Keyword OOD 60 Acc `[MEASURED]` | Multi-Turn Follow-Up Cont. (32) `[MEASURED]` | Moderate Thermal Local Load `[MEASURED]` |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| `always_local` | YES | 58.7% | 63.36% | **$0.00** | 228 / 857 | 50.0% | 0.0% | 98.7% |
| `always_cloud_direct` | YES | 43.3% | 69.39% | **$0.13** | 432 / 562 | 50.0% | 100.0% | 2.0% |
| `always_cloud_web` | YES | 43.3% | 96.39% | **$16.01** | 1302 / 1544 | 50.0% | 100.0% | 2.0% |
| `availability_hybrid` *(Firebase-style)* | No | 60.0% | 64.65% | **$0.22** | 246 / 878 | 50.0% | 0.0% | 98.7% |
| `local_first_early_abort_cascade` | YES | 60.0% *(82.0% res.)* | 88.39% | **$4.81** | 748 / **1962** | 50.0% | 0.0% *(32 bounces)* | 98.7% |
| `keyword_heuristic` | No | 86.7% | 90.53% | **$6.99** | 698 / 1165 | 38.3% | 28.1% | 57.3% |
| `v1_static_ml_posthoc` | YES | 97.3% | 93.10% | **$6.35** | 682 / 1257 | 63.3% | 6.2% | 57.3% |
| `v2_utility_3tier_early_abort` | YES | 97.3% | 93.68% | **$6.48** | 678 / 1200 | 63.3% | 6.2% | **4.7%** (`$6.57/1k`) |
| **`v3_full_stack_session_aware`** | **YES** | **98.0%** | **94.38%** | **$6.69** | **684 / 1181** | **86.7%** | **81.2% (`0` bounces)** | **2.7%** (`$6.80/1k`) |

### Key Research Takeaways
- **Availability-Only Hybrid (`Firebase-Style`) Is Strictly Dominated**: Keeps 98.7% load on an overheating phone, misses live freshness (`64.65%` quality), and drops to `0%` multi-turn follow-up continuity.
- **Why `< 1 ms` Pre-Routing Beats "Always Try Local & Cascade"**: `local_first_early_abort_cascade` hits a low `$4.81/1k` budget point on GPU, but spikes Mid-Range Android CPU TTFT to **`1,962 ms`** vs. **`1,181 ms`** for `v3_full_stack_session_aware` (**-781 ms faster TTFT**) and causes `32` bad `Cloud → Local` multi-turn bounces.
- **v3 Full Stack Wins Across Every Axis**: Hits the sharpest Pareto knee (**`98.0%`** held-out, **`94.38%`** quality at **`$6.69/1k`**, `-58.2%` vs Always Cloud Web), jumps zero-keyword OOD to **`86.7%`** (`100%` on `code_block_research`, `quoted_cue_local_transform`, and `homonym_trap_static_qa`), delivers **`89.7%`** eligible KV-cache hits (**`50.6%`** Anthropic cached input savings, `0` bad bounces), and sheds thermal load to **`2.7%`** via 3-tier `CLOUD_DIRECT_LLM` offloading (`$6.80/1k` vs `$16.01/1k`).

![9-Strategy Hybrid AI Research Arena Dashboard](evals/results/strategy_arena_dashboard.svg)

Full 9-strategy report, 5-profile hardware stress matrix & live-judge plug-in guide: [`evals/results/strategy_arena_report.md`](evals/results/strategy_arena_report.md) | [`evals/results/strategy_arena_metrics.json`](evals/results/strategy_arena_metrics.json).

### 1.1 Frontier Ecosystem: Mobile System-One Research Lab & Hardened Sub-Query Co-Generation
To push *beyond* whole-query switching and standard cross-entropy classifiers, [`research_lab/`](research_lab/README.md) provides a zero-leakage mathematical hypothesis lab (inspired by late-2026 System One decision models like TypeSafe Jev / Cloudflare Clef / Microsoft Decision-1) with an append-only SHA-256 experiment ledger ([`research_lab/ledger/experiments.jsonl`](research_lab/ledger/experiments.jsonl)), live external System-One HTTP connectors, and a **production cross-platform Sub-Query Privacy+Freshness Co-Generation Firewall** (`router_core/src/router_core/cogen_split.py` ↔ `android/router-core/.../SubQueryCoGenPlanner.kt`, wired live as the 8th Android strategy `Co-Gen Split`):

- **Proper-Scoring Optimization Beats MLE+Temp (`H1_proper_scoring_rlcd`, `[MEASURED]`)**: Directly optimizing `NLL + 8·Brier + L2` (Clef/RLCD style) beats standard MLE + temperature scaling on **both** Held-Out (`98.7%` vs. `98.0%`) and Zero-Keyword OOD (`88.3%` vs. `86.7%`, cutting OOD Brier `-14.6%`, OOD NLL `-19.9%`, and OOD Selective Risk `AURC` `-13.0%` at `0.51 ms` P50).
- **Decoupled Epistemic Guard (`H2 → H6_rlcd_noul_epistemic_guard`, `[MEASURED]`)**: Pairing `H1`'s calibrated decision head with `H2`'s orthogonal-`Noul` graph-inconsistency signal + `H3`'s SNGP manifold distance preserves top accuracy (`98.7%` Held-Out, `88.3%` OOD) while cutting OOD high-confidence errors on wrong predictions by **`-28.5 pp`** (`71.4% → 42.9%`) and reaching **`99.3%` Held-Out / `92.5%` OOD** autonomous accuracy in `ACT_AUTO` (`0.90 ms` P50).
- **Hardened Sub-Query Co-Generation Firewall Under Adversarial Stress (`SubQueryCoGenPlanner`, `[MEASURED]` across `N=64` prompts = `24` Wave-2 + `40` novel adversarial prompts)**:
  - Breaks the whole-query Privacy+Freshness impossibility wall by executing **Cloud Minimal Public Sub-Query Lookup (`0..2` verified-clean facts) → Private On-Device LiteRT-LM Synthesis** with an auditable Privacy Split card in the Android app (`🔒 Private context kept on-device · 🌐 Sent to cloud (XX% smaller)`).
  - Achieves **`100.0%` Zero-Leak Safety** (`0` structured PII leaks, `0` quasi-identifier leaks across `$4.2M` / `INV-2026-991` / `Dr. Lin` / `HIPAA` / `NDA`, `0` prompt-injection exfiltration leaks), **`0.0%` (`0/14`) false splits** on private-only decoy traps, **`100.0%` (`8/8`) dual-fact decomposition**, **`92.2%` (`59/64`)** overall Joint Pass (**`87.5%` `35/40`** on adversarial stress vs. **`62.5%` / `40.0%`** for unhardened Wave-2 `naive_v1` and **`23.4%` / `22.5%`** for `whole_query_redact_then_cloud`), **`82.7%`** mean outbound token reduction (`75.3%` on live prompts), at **`0.926 ms` P50** (`1.563 ms` P95) — while honestly reporting **`37.5%` (`3/8`, `0` leaks)** conservative fail-closed recall on zero-buzzword implicit prompts.

![Adversarial Sub-Query Co-Generation Frontier Dashboard](research_lab/results/cogen_frontier_dashboard.svg)

Full scientific lab notebooks & reproducible ledger: [`research_lab/results/cogen_frontier_report.md`](research_lab/results/cogen_frontier_report.md) | [`research_lab/results/discovery_report.md`](research_lab/results/discovery_report.md) | [`research_lab/README.md`](research_lab/README.md).

---

## 2. Detailed Milestone Benchmarks (Frozen v1 Baseline + v2/v3 Deep-Dives)

### 2.1 Frozen v1 Baseline (150 Stratified Zero-Leakage Prompts)

| Setup | Routing Acc `[MEASURED]` | FPR (False Cloud) `[MEASURED]` | FNR (Missed Cloud) `[MEASURED]` | Cloud Rate `[MEASURED]` | P50 TTFT ms `[MODELED FROM PROFILE]` | P95 Total ms `[MODELED FROM PROFILE]` | Total $/1k Queries `[MODELED FROM PROFILE]` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always-Local (On-Device) | 58.67% | 0.00% | 100.00% | 0.0% | 235.3 ms | 2,761.9 ms | **$0.00** |
| Always-Cloud (Web Research) | 41.33% | 100.00% | 0.00% | 100.0% | 873.0 ms | 5,112.5 ms | **$11.61** |
| Heuristic Baseline (Keywords + Length) | 86.67% | 12.50% | 14.52% | 42.7% | 277.2 ms | 5,112.6 ms | **$6.39** |
| **Hybrid ML Router (Calibrated + Policy)** | **97.33%** | **0.00%** | **6.45%** | **38.7%** | **273.3 ms** | **5,114.2 ms** | **$6.34** |

- **+10.67 pp over Heuristic Baseline `[MEASURED]`**: `97.33%` vs `86.67%` overall (`84.0%` vs `52.0%` on `edge_cases`), **0.00% FPR**, calibrated **`ECE = 0.0366` / `Brier = 0.0272`** (`T = 1.0543`).
- **Sub-Millisecond Kotlin Parity `[MEASURED]`**: Pure Kotlin JVM `:router-core` runs at **`P50 = 0.40 ms, P95 = 0.62 ms`** (Python `P95 = 2.26 ms`), passing **291 total golden conformance vectors** (`90` v1 `max |Δp| = 6.78e-21`, `51` v2 `0.0` delta, `42` v3-OOD `<= 1e-12`, `54` v3-session `<= 1e-12`, `54` v4-cogen `0.0` delta) with zero `android.*` imports (KMP-ready).
- **MLP Ablation `[MEASURED]`**: Calibrated Multinomial LogReg (`14,076` weights) outperformed a 1-hidden-layer `MLP(32)` (`112,740` weights, **8.01× larger**) on validation Macro-F1 (`0.9412` vs `0.8961`).

![Hybrid AI Router Pareto Frontier](evals/results/pareto_frontier.svg)

Full v1 report & diagnostics: [`evals/results/router_eval_summary.md`](evals/results/router_eval_summary.md) | [`evals/results/routing_diagnostics.png`](evals/results/routing_diagnostics.png).

### 2.2 v2 Deep-Think & v3 Additive Extensions (`F23`–`F28` + v3 OOD Brain & Session Router)
- **v2 Optimizations ([`docs/ROUTING_DEEP_THINK.md`](docs/ROUTING_DEEP_THINK.md) | [`evals/results/v2_optimization_report.md`](evals/results/v2_optimization_report.md))**: 3-tier `CLOUD_DIRECT_LLM` offload (`-99.4%` offloaded cost, `-888 ms` TTFT), `StreamingCascadeMonitor` mid-stream `cancelActiveGeneration()` (`-80.6%` to `-86.9%` wasted local latency), Expected-Utility Bayes router + Split Conformal FNR bounds (`6.35% → 3.17%`), 60-prompt zero-keyword OOD stress suite, and zero-bloat `LiteRtEmbeddingProvider` wrapping `litertlm-android:0.18.0`'s bundled `EmbeddingEngine`.
- **v3 Extensions ([`evals/results/v3_ood_brain_report.md`](evals/results/v3_ood_brain_report.md) | [`evals/results/v3_session_cache_report.md`](evals/results/v3_session_cache_report.md))**: Linear-time `PayloadSplitter` + norm-balanced `PayloadAwareRouterClassifier` (`router_model_v2_balanced.json`, OOD `63.3% → 86.7%`, `~35%` faster) + `train_embedding_head.py` CLI for `EmbeddingGemma`/`Model2Vec` exports + `SessionCacheRouter` (300s KV-cache TTLs, `54.6%–71.0%` cached input savings, Apple-style speculative `PrewarmHint`).

![v2 Unified Pareto Overlay & Zero-Keyword OOD Ablation](evals/results/v2_pareto_comparison.svg)

---

## 3. Architecture Overview

```text
Android Reference Client & Live Strategy Testbed (android/)
 ├── :app            Jetpack Compose UI with Live 8-Strategy Switcher (v1 Static ML,
 │                   v2 Utility, v3 Full Stack, Co-Gen Split, Local-First, Firebase-Style,
 │                   Always Local, Always Cloud), Auditable Privacy Split Card, Routing
 │                   Badge + Why (Cloud Tier, KV-Cache HIT/MISS, Prewarm Hint), Telemetry
 │                   HUD, Privacy Modes, Deepen in Cloud, Model Manager Sheet & v3 asset
 ├── :telemetry      Battery, ADPF Thermal Headroom (10s cache), ConnectivityManager
 │                   (INTERNET + VALIDATED captive portal), Memory/PSS, JSONL Exporter
 │                   (tags routing_strategy incl. cogen_privacy_split with zero raw PII)
 ├── :ondevice-llm   LocalLlmEngine + real LiteRT-LM 0.18.0 (GPU/CPU fallback,
 │                   single-thread native lifecycle) + LiteRtEmbeddingProvider (v2)
 │                   + ModelCatalog / ModelManager
 └── :router-core    Pure Kotlin JVM (KMP-ready, ZERO android.* imports; v1 + v2
                     ExpectedUtilityRouter, StreamingCascadeMonitor, Semantic seams +
                     v3 PayloadSplitter, PayloadAwareRouterClassifier, SessionCacheRouter +
                     v4 SubQueryCoGenPlanner fail-closed privacy+freshness firewall)

Platform-Agnostic Core, Cloud Agent, Evals & Frontier Lab
 ├── shared/         Single-source-of-truth router_model_v1.json, router_model_v2_balanced.json,
 │                   pii_rules_v1.json, policy_defaults_v1.json, pricing_v1.json, JSON schemas,
 │                   291 total cross-language golden conformance vectors
 ├── router_core/    Pure-stdlib Python mirror of Kotlin :router-core (0 runtime deps)
 ├── backend/        FastAPI /v1 REST + SSE cloud research agent (async multi-provider
 │                   search, optional CLOUD_DIRECT_LLM mode, SSRF + DNS-pinned fetcher,
 │                   gzip-bomb caps, verified citations)
 ├── evals/          9-Strategy Research Arena (strategy_arena.py), zero-leakage training
 │                   (v1, v3 balanced, embedding .head CLI), 150-prompt benchmark, 60-prompt
 │                   OOD stress, 15-session multi-turn benchmark, Mode 2 live runner,
 │                   Mode 3 Android importer (with by_strategy grouping)
 └── research_lab/   Mobile System-One Research Lab (Choice/Noul/Score protocol, H0-H6
                     proper-scoring & epistemic OOD experiments, 64-prompt Adversarial
                     Sub-Query Co-Gen Stress Suite, Jev/Clef/Decision-1 connectors, ledger)
```

---

## 4. Quickstart

### 4.1 Python Setup, Tests & Reproducible Research Arena
```bash
# 1. Create .venv and install router_core, backend, evals, and research_lab
make setup

# 2. Run offline Python unit, backend security, and zero-leakage tests
make test

# 3. Run the unified 9-Strategy Hybrid AI Research Arena & 4-panel dashboard
.venv/bin/python -m router_evals.benchmark.strategy_arena

# 4. Run the Mobile System-One Research Lab (H0-H6), Adversarial Co-Gen Stress Eval & lab tests
make lab
make lab-cogen
make lab-test

# 5. Regenerate individual v1 / v2 / v3 milestone reports & plots
make eval
.venv/bin/python -m router_evals.benchmark.v2_optimizations_eval
.venv/bin/python -m router_evals.benchmark.v3_ood_brain_eval
.venv/bin/python -m router_evals.benchmark.v3_session_cache_eval

# 6. Run the full 4-tier offline opaque-box E2E suite (295 tests across F1-F22)
make e2e
```

### 4.2 Run the FastAPI Cloud Research Backend
```bash
cp backend/.env.example backend/.env
# Configure LLM_API_KEY (OpenRouter/OpenAI/Gemini/Ollama) and optional TAVILY_API_KEY / BRAVE_API_KEY
# (Keyless Wikipedia, arXiv, and HN Algolia search adapters work out of the box!)
make backend-dev
```

Without `LLM_API_KEY`, `/v1/research` and `/v1/research/stream` honestly return HTTP `503 LLM_PROVIDER_UNCONFIGURED` (zero fake demo answers), while `/v1/health`, `/v1/models`, and `/v1/route/explain` work immediately.

### 4.3 Build & Test the Android Client (4 Modules + Real `app-debug.apk`)
```bash
# Runs 179 unit/Robolectric/cross-language parity tests across :router-core, :telemetry, :ondevice-llm, :app
make android-test

# Assembles android/app/build/outputs/apk/debug/app-debug.apk (zero bundled binary weights)
make android-apk
```

To profile all 8 live strategies (including **`Co-Gen Split`**) on a physical Android phone with real `.litertlm` weights and generate `[LIVE_MEASURED]` `by_strategy` tables, follow [`docs/ON_DEVICE_VERIFICATION.md`](docs/ON_DEVICE_VERIFICATION.md).

---

## 5. Documentation Index

- **[Adversarial Sub-Query Co-Generation Frontier Report](research_lab/results/cogen_frontier_report.md)** — 64-prompt adversarial stress audit (`quasi_id`, `multi_fact_dual_split`, `prompt_injection`, `implicit_no_buzzword`, `hard_private_only_traps`) showing `100.0%` zero-leak safety, `92.2%` overall / `87.5%` adversarial Joint Pass, and `0.926 ms` P50.
- **[9-Strategy Hybrid AI Research Arena Report](evals/results/strategy_arena_report.md)** — Flagship apples-to-apples comparison across all 9 methods, 4 axes, 5 hardware profiles, constraint winner matrix & live-judge plug-in guide.
- **[Mobile System-One Research Lab & Discovery Report](research_lab/results/discovery_report.md)** — Mathematical hypothesis lab (`H0`–`H6`), proper-scoring RLCD, orthogonal-`Noul` epistemic guard, and live Jev/Clef/Decision-1 connectors ([`research_lab/README.md`](research_lab/README.md)).
- **[Android-to-AI Systems Learning Guide](docs/LEARNING_GUIDE.md)** — Beginner-friendly plain-English glossary with 3-line numerical toy examples, 6-hop code walkthrough, and applied-AI interview talking points.
- **[Hybrid Routing Deep-Think Guide](docs/ROUTING_DEEP_THINK.md)** — Industry teardown (Apple PCC, Google AICore/MediaPipe/EmbeddingGemma, OpenAI GPT-5 Auto, Anthropic tiering), why local LLMs shouldn't self-route alone, OOD reality check, and our 5-layer v2/v3 design.
- **[System Architecture & Design Decisions](docs/ARCHITECTURE.md)** — 7-level policy precedence, additive v2/v3/v4 optimizations, live Android 8-Strategy Switcher & Co-Gen Split execution, cross-language parity, LiteRT-LM threading, and SSRF security architecture.
- **[Platform-Agnostic `/v1` API Contract](docs/API_CONTRACT.md)** — REST & SSE wire specification for Android, iOS, or CLI clients.
- **[Physical Android On-Device Verification Guide](docs/ON_DEVICE_VERIFICATION.md)** — `adb` install, `.litertlm` sideloading, live 8-Strategy Switcher & `Co-Gen Split` A/B testing, session JSONL export, and `android_import.py`.
- **[150-Prompt v1 Benchmark Report](evals/results/router_eval_summary.md)** — Frozen v1 comparative tables, per-bucket breakdown, threshold sweep, and guardrail audit.
- **[v2 Optimization & Zero-Keyword OOD Stress Report](evals/results/v2_optimization_report.md)** — Expected-Utility Pareto tables, F24 3-tier cost savings, F25 early-abort latency savings, Split Conformal FNR bounds, and 7-model OOD ablation.
- **[v3 OOD Router Brain Report](evals/results/v3_ood_brain_report.md)** — Instruction/Payload separation + norm-balanced classifier (`63.3% → 86.7%` OOD, `35%` faster) & `train_embedding_head.py`.
- **[v3 Multi-Turn KV-Cache Session Router Report](evals/results/v3_session_cache_report.md)** — 15-session / 75-turn prompt-cache continuity, TTL bounce elimination, speculative prewarming, and `54.6%–71.0%` cached input savings.
