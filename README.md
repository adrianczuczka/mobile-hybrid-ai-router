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

---

## 2. Architecture Overview

```text
Android Reference Client (android/)
 ├── :app            Minimal Jetpack Compose UI (Routing Badge + Why, Telemetry HUD,
 │                   Citations, Privacy Modes, Deepen in Cloud, Model Manager Sheet)
 ├── :telemetry      Battery, ADPF Thermal Headroom (10s cache), ConnectivityManager
 │                   (INTERNET + VALIDATED captive portal), Memory/PSS, JSONL Exporter
 ├── :ondevice-llm   LocalLlmEngine + real LiteRT-LM 0.18.0 (GPU/CPU fallback,
 │                   single-thread native lifecycle) + ModelCatalog / ModelManager
 └── :router-core    Pure Kotlin JVM (KMP-ready, ZERO android.* imports)

Platform-Agnostic Core, Cloud Agent & Evals
 ├── shared/         Single-source-of-truth router_model_v1.json, pii_rules_v1.json,
 │                   policy_defaults_v1.json, pricing_v1.json, JSON schemas, 90 golden vectors
 ├── router_core/    Pure-stdlib Python mirror of Kotlin :router-core (0 runtime deps)
 ├── backend/        FastAPI /v1 REST + SSE cloud research agent (async multi-provider
 │                   search, SSRF + DNS-pinned fetcher, gzip-bomb caps, verified citations)
 └── evals/          Zero-leakage training, 150-prompt benchmark, Pareto plots, Mode 2 live
                     runner (e2e_live_bench.py), Mode 3 Android importer (android_import.py)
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

# 4. Run the full 4-tier offline opaque-box E2E suite (295 tests across F1-F22)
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
# Runs 126 unit/Robolectric/conformance tests across :router-core, :telemetry, :ondevice-llm, :app
make android-test

# Assembles android/app/build/outputs/apk/debug/app-debug.apk (zero bundled model weights)
make android-apk
```

To profile on a physical Android phone with real `.litertlm` weights and import `[LIVE_MEASURED]` traces, follow [`docs/ON_DEVICE_VERIFICATION.md`](docs/ON_DEVICE_VERIFICATION.md).

---

## 4. Documentation Index

- **[Android-to-AI Systems Learning Guide](docs/LEARNING_GUIDE.md)** — Guided 6-hop walkthrough, ML & Android systems deep-dives, and applied-AI interview talking points.
- **[System Architecture & Design Decisions](docs/ARCHITECTURE.md)** — 7-level policy precedence, cross-language parity, LiteRT-LM threading, and SSRF security architecture.
- **[Platform-Agnostic `/v1` API Contract](docs/API_CONTRACT.md)** — REST & SSE wire specification for Android, iOS, or CLI clients.
- **[Physical Android On-Device Verification Guide](docs/ON_DEVICE_VERIFICATION.md)** — `adb` install, `.litertlm` sideloading, session JSONL export, and `android_import.py`.
- **[150-Prompt Benchmark Report](evals/results/router_eval_summary.md)** — Full comparative tables, per-bucket breakdown, threshold sweep, and guardrail audit.
