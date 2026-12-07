# Mobile Hybrid On-Device & Cloud AI Router — v2 Optimization & OOD Stress Evaluation Report

> **Provenance Discipline (Zero Fabrication)**
> - **`[MEASURED]`**: Directly computed by executing Python `router_core` (`HybridRouterEngine`, `ExpectedUtilityRouter`, `StreamingCascadeMonitor`), scikit-learn zero-leakage ablation models (fitted strictly on `router_train_val.jsonl` 80% train / calibrated on 20% val, `seed=42`), and `gc.collect()`-guarded live microbenchmarks.
> - **`[MODELED FROM PROFILE]`**: Combines `[MEASURED]` per-prompt routing decisions and `[MEASURED]` streaming early-abort token indices with `evals/datasets/hardware_profiles.json`, `shared/router_model/pricing_v1.json`, and `shared/router_model/policy_defaults_v1.json` (`utility_policy`).

---

## 1. Zero-Leakage & Disjoint OOD Stress Dataset Verification `[MEASURED]`

- **OOD Stress Dataset**: `evals/datasets/ood_paraphrase_stress.jsonl` (`N = 60` balanced `15 × 4` prompts; SHA-256 `0baed956cfbb3694...`).
- **Zero Internal Duplicates**: `0` normalized duplicates; max intra-dataset word-trigram Jaccard = `0.0333` (`< 0.50`).
- **Disjoint vs `router_train_val.jsonl` (`40,800` pairs)**: `0` exact matches, `0` token-seq matches, max word-trigram Jaccard = **`0.1739`** (`< 0.50`, PASS).
- **Disjoint vs `benchmark_prompts.jsonl` (`9,000` pairs)**: `0` exact matches, `0` token-seq matches, max word-trigram Jaccard = **`0.1071`** (`< 0.50`, PASS).

---

## 2. Unified Cost-Quality-Device Pareto & 3-Tier `CLOUD_DIRECT_LLM` Analysis

### 2.1 Healthy Pixel 9 Pro GPU Operating Points (150 Held-Out Prompts)

| Policy / Operating Point | Local Rate `[MEASURED]` | Cascade Rate `[MEASURED]` | Cloud Direct `[MEASURED]` | Cloud Web `[MEASURED]` | Expected Quality `[MODELED FROM PROFILE]` | Total $/1k `[MODELED FROM PROFILE]` | Avg TTFT ms `[MODELED FROM PROFILE]` | P95 Total ms `[MODELED FROM PROFILE]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 Static `tau = 0.20` (no cascade) | 54.7% | 0.0% | 0.0% | 45.3% | **94.67%** | **$7.43** | 731.3 | 5113.5 |
| v1 Default `tau = 0.50` (no cascade) | 61.3% | 0.0% | 0.0% | 38.7% | **92.85%** | **$6.34** | 656.0 | 5113.5 |
| v1 Static `tau = 0.80` (no cascade) | 64.7% | 0.0% | 0.0% | 35.3% | **90.23%** | **$5.80** | 619.0 | 5113.5 |
| v2 `QUALITY_FIRST` (early-abort ON) | 46.7% | 14.7% | 0.0% | 38.7% | **94.47%** | **$6.72** | 695.3 | 5113.5 |
| v2 `BALANCED` (early-abort ON) | 55.3% | 7.3% | 0.0% | 37.3% | **93.68%** | **$6.48** | 677.7 | 5113.5 |
| v2 `BUDGET_SAVER` (early-abort ON) | 60.7% | 4.0% | 0.0% | 35.3% | **92.87%** | **$6.23** | 664.1 | 5113.5 |
| v2 `BALANCED` (early-abort OFF, `alpha=1.0`) | 55.3% | 7.3% | 0.0% | 37.3% | **93.68%** | **$6.48** | 705.2 | 5113.5 |

### 2.2 Multi-Device Profile Comparison: v1 Policy (Hardcoded Web Search) vs v2 Expected-Utility (`BALANCED` + F24 3-Tier)

| Device Profile | Policy | Local `[MEASURED]` | Cascade `[MEASURED]` | Cloud Direct `[MEASURED]` | Cloud Web `[MEASURED]` | Expected Quality `[MODELED FROM PROFILE]` | Total $/1k `[MODELED FROM PROFILE]` | Avg TTFT ms `[MODELED FROM PROFILE]` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `healthy_gpu` | v1 Policy (always web) | 61.3% | 0.0% | 0.0% | 38.7% | 92.85% | **$6.34** | 656.0 |
| `healthy_gpu` | v2 Expected-Utility `BALANCED` | 55.3% | 7.3% | 0.0% | 37.3% | 93.68% | **$6.48** | 677.7 |
| `healthy_cpu` | v1 Policy (always web) | 61.3% | 0.0% | 0.0% | 38.7% | 92.85% | **$4.02** | 1145.3 |
| `healthy_cpu` | v2 Expected-Utility `BALANCED` | 50.0% | 6.7% | 4.7% | 38.7% | 94.15% | **$4.17** | 1179.1 |
| `moderate_thermal_gpu` | v1 Policy (always web) | 57.3% | 0.0% | 0.0% | 42.7% | 94.15% | **$6.99** | 701.1 |
| `moderate_thermal_gpu` | v2 Expected-Utility `BALANCED` | 2.0% | 2.7% | 56.7% | 38.7% | 94.73% | **$6.57** | 787.0 |
| `low_battery_unplugged_gpu` | v1 Policy (always web) | 57.3% | 0.0% | 0.0% | 42.7% | 94.15% | **$6.99** | 701.1 |
| `low_battery_unplugged_gpu` | v2 Expected-Utility `BALANCED` | 2.0% | 2.7% | 56.7% | 38.7% | 94.73% | **$6.57** | 787.0 |
| `poor_metered_cellular_gpu` | v1 Policy (always web) | 57.3% | 0.0% | 0.0% | 42.7% | 94.15% | **$6.99** | 1227.3 |
| `poor_metered_cellular_gpu` | v2 Expected-Utility `BALANCED` | 58.0% | 5.3% | 0.0% | 36.7% | 93.47% | **$6.39** | 1153.5 |

### 2.3 F24 3-Tier `CLOUD_DIRECT_LLM` vs `CLOUD_WEB_RESEARCH` Savings on Offloaded Local Queries

| Offload Scenario | Offloaded Local Queries `[MEASURED]` | v1 Web Search $/1k (Offloaded) `[MODELED FROM PROFILE]` | v2 Direct LLM $/1k (Offloaded) `[MODELED FROM PROFILE]` | Offloaded Cost Saved `[MODELED FROM PROFILE]` | Avg TTFT Saved `[MODELED FROM PROFILE]` | All-150 Total $/1k (v1 → v2) `[MODELED FROM PROFILE]` |
|---|---:|---:|---:|---:|---:|---:|
| `local_engine_unloaded_gpu` | 89 | $16.29 | $0.09 | **99.4%** | **888 ms** | $16.01 → **$6.40** (-60.0%) |
| `low_ram_384mb_gpu` | 89 | $16.29 | $0.09 | **99.4%** | **888 ms** | $16.01 → **$6.40** (-60.0%) |
| `severe_thermal_gpu` | 89 | $16.29 | $0.09 | **99.4%** | **888 ms** | $16.01 → **$6.40** (-60.0%) |
| `low_battery_12pct_unplugged_gpu` | 89 | $16.29 | $0.09 | **99.4%** | **888 ms** | $16.01 → **$6.40** (-60.0%) |
| `healthy_cpu_utility_balanced` | 17 | $10.31 | $0.11 | **98.9%** | **1002 ms** | $5.19 → **$4.03** (-22.3%) |

### 2.4 Split Conformal Risk-Controlled Thresholds (Calibrated Strictly on Validation `N=136`, `68` Cloud Prompts)

| Operating Point | `tau` | Val (`N=136`) FNR / FPR `[MEASURED]` | Held-Out (`N=150`) FNR / FPR / Acc `[MEASURED]` | OOD Stress (`N=60`) FNR / FPR / Acc `[MEASURED]` | Held-Out $/1k `[MODELED FROM PROFILE]` |
|---|---:|---|---|---|---|
| v1 Default `tau = 0.50` | `0.5000` | 7.35% / 4.41% | 6.35% / 0.00% / 97.33% | 53.33% / 20.00% / 63.33% | $6.34 |
| Split Conformal `alpha = 0.05` (`k=66/68`) | `0.3545` | 2.94% / 7.35% | **3.17%** / 2.30% / 97.33% | 36.67% / 26.67% / 68.33% | $6.78 |
| Split Conformal `alpha = 0.02` (`k=68/68`) | `0.0114` | 1.47% / 38.24% | **1.59%** / 44.83% / 73.33% | 26.67% / 90.00% / 41.67% | $10.90 |

> **Exchangeability Caveat**: Split conformal calibration bounds held-out in-domain FNR cleanly at the target level (`alpha=0.05` / `alpha=0.02`), whereas on the zero-keyword OOD stress suite (`N=60`), FNR exceeds `alpha` because OOD paraphrasing violates the i.i.d. exchangeability assumption — confirming why semantic embeddings + streaming cascade remain essential.

---

## 3. F25 Streaming Early-Abort Savings & Live Python Microbenchmarks

### 3.1 Streaming Early-Abort Prefix Savings (`[MEASURED]` Abort Position × `[MODELED FROM PROFILE]` Latency/Tokens)

| Failure Mode | Hardware Profile | Abort Chunk `[MEASURED]` | Triggered Signals `[MEASURED]` | Full Local ms `[MODELED FROM PROFILE]` | Early-Abort ms `[MODELED FROM PROFILE]` | Latency Saved `[MODELED FROM PROFILE]` | Decode Tokens Saved `[MODELED FROM PROFILE]` |
|---|---|---:|---|---:|---:|---:|---:|
| Early Refusal / Staleness Disclaimer | `pixel9pro_gpu` | chunk #5 | `EARLY_REFUSAL_OR_STALENESS, EX_ANTE_UNCERTAINTY_BOOST` | 2267.7 | 314.6 | **1953.1 ms (86.1%)** | **93.8%** |
| Early Refusal / Staleness Disclaimer | `midrange_cpu` | chunk #5 | `EARLY_REFUSAL_OR_STALENESS, EX_ANTE_UNCERTAINTY_BOOST` | 9377.7 | 1225.5 | **8152.2 ms (86.9%)** | **93.8%** |
| 4-Gram Repetition Loop | `pixel9pro_gpu` | chunk #13 | `EARLY_REPETITION_LOOP, EX_ANTE_UNCERTAINTY_BOOST` | 2678.9 | 517.5 | **2161.5 ms (80.7%)** | **86.5%** |
| 4-Gram Repetition Loop | `midrange_cpu` | chunk #13 | `EARLY_REPETITION_LOOP, EX_ANTE_UNCERTAINTY_BOOST` | 12833.7 | 2072.9 | **10760.9 ms (83.8%)** | **88.4%** |
| Degenerate Non-Alphanumeric Prefix | `pixel9pro_gpu` | chunk #7 | `EARLY_DEGENERATE_NON_ALNUM_PREFIX, EX_ANTE_UNCERTAINTY_BOOST` | 1841.9 | 357.6 | **1484.4 ms (80.6%)** | **89.1%** |
| Degenerate Non-Alphanumeric Prefix | `midrange_cpu` | chunk #7 | `EARLY_DEGENERATE_NON_ALNUM_PREFIX, EX_ANTE_UNCERTAINTY_BOOST` | 7601.5 | 1405.9 | **6195.7 ms (81.5%)** | **89.1%** |

### 3.2 Live Python Timing Microbenchmarks (`[MEASURED]`, `gc.collect()` Before Each Loop)

- `HybridRouterEngine.route` (v1, `N=450`): P50 = **`1.396 ms`**, P95 = **`2.031 ms`**, mean = `1.492 ms`.
- `HybridRouterEngine.route_with_utility` (v2, `N=450`): P50 = **`1.447 ms`**, P95 = **`2.045 ms`**, mean = `1.528 ms` (incremental utility overhead: mean **`+36.2 µs`**, P50 `+51.4 µs`).
- `StreamingCascadeMonitor.on_chunk` (`N=6400` chunks): P50 = **`9.96 µs/chunk`**, P95 = **`77.59 µs/chunk`**; per-checkpoint (`N=2000`): P50 = **`52.12 µs`**, P95 = **`96.64 µs`**.

---

## 4. Honest Multi-Architecture OOD & Feature-Balance Ablation `[MEASURED]`

### 4.1 Root-Cause Diagnostics on v1 Production Router (`router_model_v1.json`) `[MEASURED]`

- **150 Held-Out Benchmark (`benchmark_prompts.jsonl`)**: Mean dense-feature L1 attribution share = **`83.6%`** (median `84.1%`); mean word-unigram OOV rate = **`40.6%`** (max `68.2%`).
- **60 Zero-Keyword OOD Stress (`ood_paraphrase_stress.jsonl`)**: Mean dense-feature L1 attribution share = **`80.9%`** (median `79.6%`); mean word-unigram OOV rate = **`42.9%`** (max `73.3%`).
- **Clipped & Norm-Balanced (`clip(z, -3, 3) / sqrt(18)`) Dense Share**: Reduced dense-feature L1 share from `83.6%` → **`60.9%`** on `benchmark_150` and from `80.9%` → **`56.3%`** on `ood_60`.

### 4.2 Side-by-Side Architecture Table (Trained Strictly on `router_train_val.jsonl` 80% Train / Calibrated on 20% Val, `seed=42`) `[MEASURED]`

| Architecture | Val (136) Macro-F1 / Bin Acc | Bench (150) Macro-F1 / Bin Acc (Strict-Local) | OOD (60) Macro-F1 / Bin Acc | OOD FPR / FNR | OOD `CloudFresh` Recall | OOD `CloudRes` Recall | OOD Bin ECE |
|---|---|---|---|---|---:|---:|---:|
| 1. Heuristic Baseline (Rules) | N/A / 81.6% | N/A / 86.7% (86.7%) | **N/A / 38.3%** | 23.3% / 100.0% | 0.0% | 0.0% | 0.4650 |
| 2. v1 Production (`TF-IDF + 18d LR`) | 0.941 / 94.1% | 0.969 / 97.3% (97.3%) | **0.568 / 63.3%** | 20.0% / 53.3% | 13.3% | 73.3% | 0.2703 |
| 3. `TF-IDF Only` LogReg | 0.978 / 97.8% | 0.979 / 99.3% (99.3%) | **0.795 / 85.0%** | 3.3% / 26.7% | 40.0% | 93.3% | 0.1432 |
| 4. `Clipped & Norm-Balanced TF-IDF + 18d` LR | 0.971 / 97.1% | 0.980 / 98.0% (98.0%) | **0.766 / 78.3%** | 10.0% / 33.3% | 60.0% | 73.3% | 0.2088 |
| 5. `LSA(k=64) + 18d` LogReg | 0.963 / 96.3% | 0.969 / 97.3% (97.3%) | **0.685 / 76.7%** | 3.3% / 43.3% | 26.7% | 73.3% | 0.1806 |
| 6. `LSA(k=64) + 18d` MLP(32) | 0.941 / 94.9% | 0.950 / 96.0% (96.7%) | **0.628 / 66.7%** | 26.7% / 40.0% | 40.0% | 73.3% | 0.2671 |
| 7. `LSA(k=64)` Prototype Cosine | 0.918 / 94.1% | 0.927 / 94.7% (94.7%) | **0.629 / 76.7%** | 6.7% / 40.0% | 20.0% | 73.3% | 0.2038 |

### 4.3 v1 Production Router Breakdown by OOD Stress Category `[MEASURED]`

| OOD Stress Category | Prompts | v1 Binary Acc | v1 4-Class Acc | Clipped+NormBal Binary Acc |
|---|---:|---:|---:|---:|
| `code_block_freshness` | 4 | 0.0% | 0.0% | **0.0%** |
| `code_block_research` | 4 | 0.0% | 0.0% | **0.0%** |
| `conversational_local_transform` | 11 | 100.0% | 90.9% | **90.9%** |
| `homonym_trap_static_qa` | 5 | 20.0% | 20.0% | **100.0%** |
| `implicit_freshness_market_status` | 3 | 0.0% | 0.0% | **66.7%** |
| `implicit_freshness_officeholder` | 4 | 25.0% | 25.0% | **100.0%** |
| `implicit_freshness_software_rollout` | 4 | 50.0% | 25.0% | **75.0%** |
| `implicit_research_science` | 5 | 100.0% | 100.0% | **100.0%** |
| `implicit_research_systems` | 6 | 100.0% | 100.0% | **100.0%** |
| `quoted_cue_local_transform` | 4 | 50.0% | 50.0% | **50.0%** |
| `static_fundamentals_qa` | 10 | 100.0% | 100.0% | **100.0%** |

---

## 5. Generated Artifacts

- Metrics JSON: `evals/results/v2_optimization_metrics.json`
- Report Markdown: `evals/results/v2_optimization_report.md`
- Dual-Panel Figure (Vector): `evals/results/v2_pareto_comparison.svg`
- Dual-Panel Figure (Raster): `evals/results/v2_pareto_comparison.png`
