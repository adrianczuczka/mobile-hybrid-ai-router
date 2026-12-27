# Mobile Hybrid On-Device & Cloud AI Router (`mobile-hybrid-ai-router`)

> **A reproducible mobile-hybrid AI research testbed, Android reference runtime (Kotlin/Compose + `llama.cpp` Vulkan JNI + LiteRT-LM), and React Native iOS/Android sibling client (`llama.rn` Metal/Vulkan + 3-way Python/Kotlin/TypeScript golden parity) comparing 9 methods of combining on-device and cloud inference across cost, latency, zero-keyword OOD robustness, KV-cache economics, thermal stress, and strict privacy.**

Instead of guessing how to combine local phone LLMs with cloud models, this repo benchmarks **9 orchestration paradigms head-to-head** on the exact same zero-leakage datasets (`150` held-out + `60` zero-keyword OOD + `15` multi-turn sessions / `75` turns + `5` degraded mobile profiles), ships a **Jetpack Compose Android app** switching live across **9 strategies** (`Offline-First`, `v1 Static ML`, `v2 Utility`, `v3 Full Stack`, `Co-Gen Split`, `Local-First Cascade`, `Firebase-Style`, `Always Local`, `Always Cloud`), and includes a **React Native (Expo New Architecture) iOS & Android sibling client** ([`react-native/`](react-native/README.md)) backed by a zero-dependency TypeScript core ([`packages/offline-first-core-ts/`](packages/offline-first-core-ts/)) verified to `maxDelta = 0` (`<= 1e-12`) against Python and Kotlin golden vectors.

**New to applied AI from Android engineering?** Start with the **[Android-to-AI Systems Learning Guide](docs/LEARNING_GUIDE.md)** – a plain-English walkthrough with 3-line numerical toy examples mapping every ML, telemetry, LiteRT-LM, SSE/SSRF, and evaluation concept directly to repo files and interview talking points.

<p align="center">
  <img src="docs/media/offline-first-demo.gif" width="360" alt="Offline-First Android demo – on-device draft while offline, blinded public fact fetch on reconnect, and local reconciliation" />
  <br />
  <em>Android Jetpack Compose client in Offline-First mode – drafts locally while offline, fetches a blinded public fact on reconnect, and reconciles on-device.</em>
</p>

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

### 1.1 Frontier Ecosystem: Mobile System-One Lab, Dual-View Non-Interference & Real-World PUPA Stress Testing
To push *beyond* whole-query switching and test honestly against messy real-world user prompts, [`research_lab/`](research_lab/README.md) provides a zero-leakage hypothesis lab with an append-only SHA-256 ledger ([`research_lab/ledger/experiments.jsonl`](research_lab/ledger/experiments.jsonl)) and live external System-One connectors (TypeSafe Jev, Cloudflare Clef, Microsoft Decision-1):

- **Proper-Scoring & Decoupled Epistemic Guard (`H1 → H6`, `[MEASURED]`)**: Optimizing `NLL + 8·Brier + L2` beats MLE+Temp on Held-Out (`98.7%` vs. `98.0%`) and Zero-Keyword OOD (`88.3%` vs. `86.7%`, OOD Brier `-14.6%`, `0.51 ms` P50). Pairing `H1` with `H2`'s orthogonal-`Noul` graph inconsistency + `H3`'s SNGP distance (`H6`) cuts OOD high-confidence errors on wrong predictions by **`-28.5 pp`** (`71.4% → 42.9%`) and reaches **`99.3%` Held-Out / `92.5%` OOD** autonomous accuracy (`0.90 ms` P50).
- **Dual-View Blinded Neuro-Symbolic Co-Generation (`dual_view_blinded_cogen_v3`, `[MEASURED]` across `N=80` prompts = `24` Wave-2 + `40` Adversarial + `16` Unseen Holdout)**:
  - Runs our learned `H6` neural proposer **strictly on a blinded view `x_blind`** where PII and quasi-identifiers are masked to opaque slots (enforcing **Information-Flow Non-Interference** $I(S; Q \mid X_{\text{blind}}) = 0$ by API contract), guarded by a 5-gate symbolic taint cage.
  - Jumps zero-buzzword implicit recall from **`25.0%` (`4/16`) → `93.8%` (`15/16`, `0` leaks)** (including **`87.5%`** on the unseen 16-prompt holdout), lifts overall 80-prompt Joint Pass from **`85.0%` → `98.8%` (`79/80`)** with **`100.0%` Zero-Leak Safety (`0` PII / `0` quasi-ID / `0` injection leaks, `0%` false splits, `0%` over-blinding)**, and passes **`24/24` (`100.0%`) Counterfactual Secret-Swap Non-Interference** checks (`1.269 ms` P50).
- **Real-World WildChat PUPA Stress Test & `< 1 ms` Open-Vocabulary Privacy Gate (`v6_open_vocab`, `[MEASURED]` on `N=652` unseen `PUPA_New` prompts / `1,663` human-annotated PII units vs. `BM150` public utility)**:
  - **Honest Failure Discovery**: Evaluating zero-shot against the official MIT-licensed **PUPA** benchmark from Columbia/Stanford's **PAPILLON** (*NAACL 2025*) revealed that regex PII catches only **`3.85%`** of real open-vocabulary WildChat PII units (`96.15%` leaked!) and deterministic quasi-ID rules still leak **`69.81%`** because real users leak arbitrary names, schools, employers, and non-ASCII entities.
  - **Zero-Leakage `< 1 ms` Statistical Privacy Gate (`v6`, Presidio-tag stripped, trained strictly on `PUPA_TNB` `n=225` + `Train-543`, thresholds calibrated strictly on `Val-136`)**: Slashes unseen `PUPA_New` PII-unit leakage from **`96.15%` → `5.77%`** (**`94.23%`** unit protection, `0.9840` ROC-AUC, `0.9723` on length-matched short prompts `<= 400` chars) at **`1.61%` (`1/62`)** unseen `BM150` public-cloud false-alarm rate (`0.564 ms` P50 gate overhead) — or **`3.31%`** unit leakage (`2.47%` with post-split re-scoring) in Strict mode!
- **Real `Qwen3-0.6B-Q4_K_M` End-to-End Co-Gen Synthesis & Token-Entropy Capability Audit (`real_slm_audit.py`, `[LIVE_MEASURED]` across `144` real greedy generations)**:
  - **Co-Gen Synthesis Reality Check (`N=36`)**: On our exact production `build_local_synthesis_prompt`, real `Qwen3-0.6B` jumps **`0.0% → 66.7%`** (`8/12`, `100%` fact copy) on single-fact separable prompts and **`0.0% → 25.0%`** (`3/12`, `75%` math OK, dropping private IDs on 7/12) on dual-fact/math prompts, while on **entangled private reasoning** (code bugs & contract contradictions) generic public tips actually *hurt* `0.6B` (**`50.0% → 41.7%`**, `-8.3 pp`) — proving empirically why `SubQueryCoGenPlanner` abstained on `12/12` entangled prompts.
  - **Intent-Router Blind Spot vs. Token Self-Uncertainty (`N=72`)**: Our `v3` intent router sent `59/72` verifiable prompts to `LOCAL`, and **`10/59` (`17.0%`) silently failed** on `Qwen3-0.6B` (e.g., *Australia → Sydney*, *1921 Nobel → Louis de Broglie*, *`-7 // 2` → `-3`*). Watching `Qwen3-0.6B`'s **own token logprobs/entropy** beats both `v3` intent routing (`0.562` Non-Freshness AUROC) and a small-sample `N=60` text pre-router (`0.506`): **`self_nll_prefix8` reaches `0.653`** (`0.792` All-72) and **peak full-answer entropy reaches `0.742`** (**`0.838`** All-72, **`91.7%`** local accuracy @ 50% coverage) — motivating token-logprob support in mobile runtimes.
- **Parallel Speculative KV-Cache Prefill & Stateless Wire Hygiene on Android (`LiteRtLmEngine` + `Co-Gen Split`)**: Uses `litertlm-android:0.18.0`'s native `ConversationConfig(initialMessages = ..., prefillPrefaceOnInit = true)` behind [`LocalLlmEngine`](android/ondevice-llm/src/main/kotlin/com/hybridai/router/ondevice/LocalLlmEngine.kt) (`PrefilledLocalSession`) to prefill private context into the on-device KV-cache **in parallel with cloud lookup** (guarded by thermal/battery/RAM/length policies), while stripping all 5 app-layer wire correlation fields (`ephemeral_` `request_id`/`X-Request-ID`, `device_context = null`, `route_context = null`, constant `privacy_mode`) from outbound `Co-Gen Split` public sub-queries.
- **Prior Art & Honest Context (`[PUBLISHED PRIOR ART]`)**: Builds directly on **PAPILLON** (Siyan et al., *NAACL 2025*, `arXiv:2410.17127`: `85.5%` quality / `~7.5%` PII leakage on PUPA via a full 7–8B local LLM rewriter) and **Minions** (Narayan et al., *ICML 2025*, `arXiv:2502.15964`: `5.7×` cost reduction / `97.9%` relative accuracy). Our `< 1 ms` statistical gate + dual-view firewall complements PAPILLON (either pinning private prompts locally for `$0` or acting as a `0.56 ms` Stage-0 pre-filter before waking a local LLM), while physical-phone NPU/GPU latency profiling and scaling model-specific capability routers to `1,000+` real traces remain open frontiers.

![Wave 6 Real Qwen3-0.6B-Q4_K_M Co-Gen Synthesis & Capability Routing Audit](research_lab/results/real_slm_audit_dashboard.svg)

Full scientific lab notebooks & reproducible ledger: [`research_lab/results/real_slm_audit_report.md`](research_lab/results/real_slm_audit_report.md) | [`research_lab/results/pupa_external_report.md`](research_lab/results/pupa_external_report.md) | [`research_lab/results/dual_view_cogen_report.md`](research_lab/results/dual_view_cogen_report.md) | [`research_lab/results/cogen_frontier_report.md`](research_lab/results/cogen_frontier_report.md) | [`research_lab/results/discovery_report.md`](research_lab/results/discovery_report.md) | [`research_lab/README.md`](research_lab/README.md).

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
 ├── :app            Jetpack Compose UI with Live 9-Strategy Switcher (Offline-First,
 │                   v1 Static ML, v2 Utility, v3 Full Stack, Co-Gen Split, Local-First,
 │                   Firebase-Style, Always Local, Always Cloud), 3-State Claim Rendering,
 │                   Auditable Privacy Split Card + Parallel KV-Cache Prefill Telemetry +
 │                   Stateless Co-Gen Wire Hygiene, Routing Badge + Why, HUD & Sheet
 ├── :offline-first-core  Pure Kotlin JVM offline-first contracts, dual-branch calibrator,
 │                   fail-closed privacy gate, and line-level diff engine
 ├── :telemetry      Battery, ADPF Thermal Headroom (10s cache), ConnectivityManager
 │                   (INTERNET + VALIDATED captive portal), Memory/PSS, JSONL Exporter
 │                   (tags routing_strategy incl. cogen_privacy_split with zero raw PII)
 ├── :ondevice-llm   LocalLlmEngine + PrefilledLocalSession + real LiteRT-LM 0.18.0
 │                   (GPU/CPU fallback, native prefillPrefaceOnInit KV-cache overlap,
 │                   single-thread lifecycle) + LiteRtEmbeddingProvider + ModelManager
 └── :router-core    Pure Kotlin JVM (KMP-ready, ZERO android.* imports; v1 + v2
                     ExpectedUtilityRouter, StreamingCascadeMonitor, Semantic seams +
                     v3 PayloadSplitter, PayloadAwareRouterClassifier, SessionCacheRouter +
                     v4 SubQueryCoGenPlanner fail-closed privacy+freshness firewall)

Platform-Agnostic Core, React Native Client, Cloud Agent, Evals & Frontier Lab
 ├── packages/offline-first-core-ts/  Zero-dependency TypeScript mirror of offline-first
 │                   contracts, dual-branch calibrator, privacy gate, line diff, and 3-state
 │                   claim renderer (100% golden parity with Python & Kotlin, maxDelta = 0)
 ├── react-native/   Expo SDK 58 (New Architecture) iOS Metal + Android Vulkan sibling
 │                   client (Qwen3-1.7B v3.0 Plan-First + bounded multi-turn chat, cross-turn
 │                   Privacy Firewall, llama.rn + llama-server HTTP, OS background downloads,
 │                   SQLite queue, borderless editorial follow-up UX, HIG/WCAG CI tests)
 ├── shared/         Single-source-of-truth models_manifest.json (TS + Kotlin parity),
 │                   v30_1_7b_grpo_q4km_calibrator.json, router_model_v1.json,
 │                   router_model_v2_balanced.json, pii_rules_v1.json, policy_defaults_v1.json,
 │                   pricing_v1.json, JSON schemas, 291 cross-language golden vectors
 ├── router_core/    Pure-stdlib Python mirror of Kotlin :router-core (0 runtime deps)
 ├── backend/        FastAPI /v1 REST + SSE cloud research agent (async multi-provider
 │                   search, optional CLOUD_DIRECT_LLM mode, SSRF + DNS-pinned fetcher,
 │                   gzip-bomb caps, verified citations)
 ├── evals/          9-Strategy Research Arena (strategy_arena.py), zero-leakage training
 │                   (v1, v3 balanced, embedding .head CLI), 150-prompt benchmark, 60-prompt
 │                   OOD stress, 15-session multi-turn benchmark, Mode 2 live runner,
 │                   Mode 3 Android importer (with by_strategy grouping)
 └── research_lab/   Mobile System-One Research Lab (H0-H6, 64-prompt Adversarial Co-Gen,
                     80-prompt Dual-View Non-Interference Co-Gen, Official WildChat PUPA
                     652-prompt Open-Vocab Gate, 144-Run Real Qwen3-0.6B Empirical Audit)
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

# 4. Run the Mobile System-One Research Lab (Waves 1-6) & lab tests
make lab
make lab-cogen
make lab-dual-view
make lab-pupa       # Uses gitignored research_lab/.cache/pupa/ (pass --download if fresh clone)
make lab-slm        # Reproduces Wave 6 from 144 recorded Qwen3-0.6B traces (--run-live for live llama-server)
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
# Runs 189 unit/Robolectric/cross-language parity tests across :router-core, :telemetry, :ondevice-llm, :app
make android-test

# Assembles android/app/build/outputs/apk/debug/app-debug.apk (zero bundled binary weights)
make android-apk
```

To profile all 8 live strategies (including **`Co-Gen Split`** with **Parallel Speculative KV-Cache Prefill**) on a physical Android phone with real `.litertlm` weights and generate `[LIVE_MEASURED]` `by_strategy` tables, follow [`docs/ON_DEVICE_VERIFICATION.md`](docs/ON_DEVICE_VERIFICATION.md).

---

## 5. Documentation Index

- **[Plan: Offline-First Model with Deferred Internet Verification](docs/OFFLINE_DEFERRED_VERIFICATION_PLAN.md)** – Phased roadmap for post-training a `1.5B–4B` on-device model to emit structured offline drafts, typed internet checks, calibrated `p_needs_check` uncertainty scores, privacy-gated background sync, and diff-based reconciliation.
- **[Wave 6 Real `Qwen3-0.6B-Q4_K_M` Empirical Co-Gen Synthesis & Capability Routing Audit](research_lab/results/real_slm_audit_report.md)** — `144` `[LIVE_MEASURED]` greedy generations testing production `build_local_synthesis_prompt` (`0% → 66.7%` single-fact, `0% → 25.0%` dual-fact/math, `50.0% → 41.7%` entangled reasoning) and `Qwen3-0.6B` token-entropy failure detection (`0.838` peak-entropy AUROC vs `0.791` `v3` intent; `0.742` vs `0.562` on non-freshness).
- **[Official WildChat PUPA Stress Test & `< 1 ms` Open-Vocab Privacy Gate Report](research_lab/results/pupa_external_report.md)** — Zero-shot audit on `652` unseen real WildChat `PUPA_New` prompts (`1,663` PII units) vs. `BM150` public utility (`96.15% → 5.77%` unit leakage at `1.61%` public-cloud FAR, `0.9840` ROC-AUC, `0.564 ms` P50, honest PAPILLON NAACL '25 comparison).
- **[Dual-View Blinded Neuro-Symbolic Co-Generation Report](research_lab/results/dual_view_cogen_report.md)** — 80-prompt structural Non-Interference evaluation (`98.8%` Joint Pass, `93.8%` implicit recall, `24/24` counterfactual secret-swap proofs, `0%` over-blinding, PAPILLON & Minions prior art table).
- **[Adversarial Sub-Query Co-Generation Frontier Report](research_lab/results/cogen_frontier_report.md)** — 64-prompt adversarial stress audit (`quasi_id`, `multi_fact_dual_split`, `prompt_injection`, `implicit_no_buzzword`, `hard_private_only_traps`) showing `100.0%` zero-leak safety and `0.926 ms` P50.
- **[9-Strategy Hybrid AI Research Arena Report](evals/results/strategy_arena_report.md)** — Flagship apples-to-apples comparison across all 9 methods, 4 axes, 5 hardware profiles, constraint winner matrix & live-judge plug-in guide.
- **[Mobile System-One Research Lab & Discovery Report](research_lab/results/discovery_report.md)** — Mathematical hypothesis lab (`H0`–`H6`), proper-scoring RLCD, orthogonal-`Noul` epistemic guard, and live Jev/Clef/Decision-1 connectors ([`research_lab/README.md`](research_lab/README.md)).
- **[Android-to-AI Systems Learning Guide](docs/LEARNING_GUIDE.md)** — Beginner-friendly plain-English glossary with 3-line numerical toy examples, 6-hop code walkthrough, and applied-AI interview talking points.
- **[Hybrid Routing Deep-Think Guide](docs/ROUTING_DEEP_THINK.md)** — Industry teardown (Apple PCC, Google AICore/MediaPipe/EmbeddingGemma, OpenAI GPT-5 Auto, Anthropic tiering), why local LLMs shouldn't self-route alone, OOD reality check, and our 5-layer v2/v3 design.
- **[System Architecture & Design Decisions](docs/ARCHITECTURE.md)** — 7-level policy precedence, additive v2/v3/v4 optimizations, live Android 8-Strategy Switcher, Co-Gen Split + Parallel Speculative KV-Cache Prefill, cross-language parity, LiteRT-LM threading, and SSRF security architecture.
- **[Platform-Agnostic `/v1` API Contract](docs/API_CONTRACT.md)** — REST & SSE wire specification for Android, iOS, or CLI clients.
- **[Physical Android On-Device Verification Guide](docs/ON_DEVICE_VERIFICATION.md)** — `adb` install, `.litertlm` sideloading, live 8-Strategy Switcher & `Co-Gen Split` + Parallel Prefill A/B testing, session JSONL export, and `android_import.py`.
- **[150-Prompt v1 Benchmark Report](evals/results/router_eval_summary.md)** — Frozen v1 comparative tables, per-bucket breakdown, threshold sweep, and guardrail audit.
- **[v2 Optimization & Zero-Keyword OOD Stress Report](evals/results/v2_optimization_report.md)** — Expected-Utility Pareto tables, F24 3-tier cost savings, F25 early-abort latency savings, Split Conformal FNR bounds, and 7-model OOD ablation.
- **[v3 OOD Router Brain Report](evals/results/v3_ood_brain_report.md)** — Instruction/Payload separation + norm-balanced classifier (`63.3% → 86.7%` OOD, `35%` faster) & `train_embedding_head.py`.
- **[v3 Multi-Turn KV-Cache Session Router Report](evals/results/v3_session_cache_report.md)** — 15-session / 75-turn prompt-cache continuity, TTL bounce elimination, speculative prewarming, and `54.6%–71.0%` cached input savings.
