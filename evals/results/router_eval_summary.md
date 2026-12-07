# Mobile Hybrid On-Device + Cloud AI Router — 150-Prompt Benchmark Summary

> **Provenance Discipline (Zero Fabrication)**
> - **`[MEASURED]`**: Computed directly by executing `router_core` on all 150 zero-leakage held-out prompts (`evals/datasets/benchmark_prompts.jsonl`) — routing accuracy, FPR, FNR, Macro-F1, ECE, Brier score, router P50/P95/P99 latency, and policy guardrails.
> - **`[MODELED FROM PROFILE]`**: Combines `[MEASURED]` per-prompt routing decisions with `Pixel 9 Pro (LiteRT-LM GPU INT4) + OpenRouter Gemini 2.5 Flash + Tavily Basic` (`evals/datasets/hardware_profiles.json`) and `shared/router_model/pricing_v1.json` (both LLM token cost and web-search API cost).
> - **`[LIVE_MEASURED]`**: Obtained on live runtimes via `evals/src/router_evals/benchmark/e2e_live_bench.py` or physical Android JSONL traces via `android_import.py` (`docs/ON_DEVICE_VERIFICATION.md`).

## 1. Comparative Setup Table (150 Stratified Held-Out Prompts)

| Setup | Routing Acc `[MEASURED]` | FPR (False Cloud) `[MEASURED]` | FNR (Missed Cloud) `[MEASURED]` | Cloud Rate `[MEASURED]` | P50 TTFT ms `[MODELED FROM PROFILE]` | P95 TTFT ms `[MODELED FROM PROFILE]` | P50 Total ms `[MODELED FROM PROFILE]` | P95 Total ms `[MODELED FROM PROFILE]` | LLM $/1k `[MODELED FROM PROFILE]` | Search $/1k `[MODELED FROM PROFILE]` | Total $/1k `[MODELED FROM PROFILE]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always-Local (On-Device) | 58.67% | 0.00% | 100.00% | 0.0% | 235.3 | 290.6 | 2053.2 | 2761.9 | $0.00 | $0.00 | **$0.00** |
| Always-Cloud (Web Research) | 41.33% | 100.00% | 0.00% | 100.0% | 873.0 | 1323.0 | 2583.5 | 5112.5 | $0.25 | $11.36 | **$11.61** |
| Heuristic Baseline (Rules) | 86.67% | 12.50% | 14.52% | 42.7% | 277.2 | 1323.1 | 2060.2 | 5112.6 | $0.15 | $6.24 | **$6.39** |
| **Hybrid ML Router (Calibrated)** | 97.33% | 0.00% | 6.45% | 38.7% | 273.3 | 1324.9 | 2059.7 | 5114.2 | $0.15 | $6.19 | **$6.34** |

### Headline Takeaways
- **ML beats Rule-Based Heuristic `[MEASURED]`**: Hybrid ML Router achieves **97.33%** routing accuracy vs **86.67%** for the keyword/length heuristic (**+10.67 pp**), with **FPR = 0.00%** and **FNR = 6.45%**.
- **Cloud Cost Reduction `[MODELED FROM PROFILE]`**: Cuts combined LLM + web-search spend from **$11.61/1k** (Always-Cloud) down to **$6.34/1k** (**45.4% savings**).
- **Ultra-Fast Router Overhead `[MEASURED]`**: Python `router_core` inference runs in **P50 = 1.426 ms**, **P95 = 2.261 ms**, **P99 = 12.205 ms** (well under the 20 ms SLA).
- **Probability Calibration `[MEASURED]`**: Post-hoc temperature scaling (`T = 1.0543`) yields **ECE = 0.0366** and **Brier = 0.0272** on held-out prompts; **5/150** (3.3%) fall inside the cascading band `(0.38, 0.62)`.
- **Zero-Leakage Integrity `[MEASURED]`**: `0` exact overlaps across `102,000` `(train_val, benchmark)` pairs; max word-trigram Jaccard = `0.2273` (`< 0.50` cap).

## 2. Per-Bucket Breakdown (25 Prompts per Stratum) `[MEASURED]`

| Benchmark Bucket | Prompts | Heuristic Acc | Hybrid ML Acc | Hybrid Cloud Rate | Mean `p_cloud` |
|---|---:|---:|---:|---:|---:|
| `rewrite_summarize` | 25 | 96.0% | **100.0%** | 0.0% | 0.034 |
| `classification_extraction` | 25 | 84.0% | **100.0%** | 0.0% | 0.014 |
| `simple_static_qa` | 25 | 96.0% | **100.0%** | 0.0% | 0.139 |
| `live_web_freshness` | 25 | 92.0% | **100.0%** | 100.0% | 0.950 |
| `multi_step_synthesis` | 25 | 100.0% | **100.0%** | 100.0% | 0.997 |
| `edge_cases` | 25 | 52.0% | **84.0%** | 32.0% | 0.354 |

## 3. Threshold Sweep Highlights (`tau` in `[0.05, 0.95]`) — `[MEASURED]` Routing × `[MODELED FROM PROFILE]` Cost/Latency

| `tau` | Routing Acc `[MEASURED]` | FPR `[MEASURED]` | FNR `[MEASURED]` | Cloud Rate `[MEASURED]` | P95 Total ms `[MODELED FROM PROFILE]` | Cost/1k USD `[MODELED FROM PROFILE]` |
|---:|---:|---:|---:|---:|---:|---:|
| `0.05` | 80.00% | 32.95% | 1.61% | 60.0% | 5114.2 | $8.25 |
| `0.20` | 94.67% | 7.95% | 1.61% | 45.3% | 5114.2 | $7.05 |
| `0.35` | 97.33% | 2.27% | 3.23% | 41.3% | 5114.2 | $6.67 |
| `0.50` | 97.33% | 0.00% | 6.45% | 38.7% | 5114.2 | $6.34 |
| `0.65` | 96.00% | 0.00% | 9.68% | 37.3% | 5114.2 | $6.12 |
| `0.80` | 94.00% | 0.00% | 14.52% | 35.3% | 5114.2 | $5.80 |
| `0.95` | 88.00% | 0.00% | 29.03% | 29.3% | 5114.2 | $4.81 |

## 4. Deterministic Policy Guardrail Audit `[MEASURED]`

| Guardrail Scenario | Expected Target | Observed Target | Primary Reason | Passed |
|---|---|---|---|---|
| L2 Strict-Local PII Pinning (SSN + Cloud Query) | `LOCAL` | `LOCAL` | `PRIVACY_PII_FORCED_LOCAL` | PASS |
| L2 Strict-Local PII Block When Local Unloaded | `BLOCKED_PRIVACY_NO_LOCAL` | `BLOCKED_PRIVACY_NO_LOCAL` | `BLOCKED_PRIVACY_NO_LOCAL` | PASS |
| L2 Redact-Then-Cloud Sanitization | `CLOUD` | `CLOUD` | `CLOUD_FRESHNESS_NEEDED` | PASS |
| L3 Offline Forced Local Fallback | `LOCAL` | `LOCAL` | `OFFLINE_FORCED_LOCAL` | PASS |
| L3 Captive Portal (Connected, Unvalidated) Local Fallback | `LOCAL` | `LOCAL` | `OFFLINE_FORCED_LOCAL` | PASS |
| L4 Severe Thermal Headroom Cloud Offload | `CLOUD` | `CLOUD` | `THERMAL_SEVERE_OFFLOAD_CLOUD` | PASS |
| L4 Low Battery + Power Save Cloud Offload | `CLOUD` | `CLOUD` | `LOW_BATTERY_OFFLOAD_CLOUD` | PASS |
| L4 Low Memory (<512 MB) Cloud Offload | `CLOUD` | `CLOUD` | `LOW_MEMORY_OFFLOAD_CLOUD` | PASS |

## 5. Generated Plots

- Pareto Frontier (Vector): `pareto_frontier.svg`
- Pareto Frontier (Raster): `pareto_frontier.png`
- Reliability, Confusion Matrix & Per-Bucket Diagnostics: `routing_diagnostics.png`
