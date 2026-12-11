# Mobile Hybrid On-Device & Cloud AI Router — 9-Strategy Research Arena Report

> **Provenance Discipline (Zero Fabrication)**
> - **`[MEASURED]`**: Exact deterministic routing decisions, binary routing accuracy / FPR / FNR, per-category Zero-Keyword OOD stress scores, multi-turn continuity / bounces / standalone local retention / PII & offline hard safety / KV-cache hits, and `gc.collect()`-guarded live Python decision overhead (P50 / P95 ms).
> - **`[MODELED FROM PROFILE]`**: Law-of-Total-Expectation quality, USD cost/1k, TTFT, P95 latency, and multi-turn KV-cache input cost savings combining `[MEASURED]` routing actions with `evals/datasets/hardware_profiles.json`, `shared/router_model/pricing_v1.json`, and `shared/router_model/policy_defaults_v1.json` (`utility_policy`).
> - **`[LIVE_MEASURED]`**: Supported via `live_quality_grades` overrides in `run_strategy_arena(...)` or physical Android telemetry imports via `router-android-import` (`android_import.py`).

## Methodology & Fair Comparison Notes

- **Datasets**: Held-Out Benchmark (`N=150`, SHA-256 `4b732f06fa8f6299...`), Zero-Keyword OOD Stress (`N=60`, SHA-256 `0baed956cfbb3694...`), Multi-Turn Conversations (`15` sessions / `75` turns, SHA-256 `0facfcf61803671a...`).
- **Privacy & Offline Parity**: All 9 strategies are evaluated under `PrivacyMode.STRICT_LOCAL`. `always_local` is 100% offline/private (`$0.00`, zero outbound network traffic). To ensure an apples-to-apples mobile safety comparison, `always_cloud_direct` and `always_cloud_web` honor L1 empty input, L2 `strict_local` PII -> `LOCAL`, and L3 offline -> `LOCAL` (whereas an unguarded cloud-only app would leak all 3 benchmark PII prompts & 6 multi-turn PII turns and fail completely offline).
- **Binary Routing Accuracy Definition for `LOCAL_THEN_CASCADE`**: A strategy's pre-route binary prediction is `CLOUD` iff `target == CLOUD` OR (`target == LOCAL_THEN_CASCADE` and ex-ante `p_cloud >= 0.50`). Thus ML strategies resolve borderline cascades via calibrated `p_cloud`, while cascade-only `local_first_early_abort_cascade` (which skips ML pre-routing, `p_cloud = 0.0`) reports `60.0%` pre-route accuracy (`[MEASURED]`) alongside its Law-of-Total-Expectation post-cascade resolved accuracy (`expected_resolved_accuracy` via `rho(c)`, `[MODELED FROM PROFILE]`).

---

## 1. Axis 1 — Held-Out 150 Prompts (Healthy Pixel 9 Pro GPU + Gemini 2.5 Flash + Tavily)

| Strategy | Pareto | Bin Acc `[MEASURED]` | FPR / FNR `[MEASURED]` | Local / Cas / Dir / Web `[MEASURED]` | Exp. Quality `[MODELED FROM PROFILE]` | Total $/1k `[MODELED FROM PROFILE]` | Avg TTFT ms `[MODELED FROM PROFILE]` | P95 Total ms `[MODELED FROM PROFILE]` | Router P50 / P95 ms `[MEASURED]` |
|---|:---:|---:|---|---|---:|---:|---:|---:|---|
| `always_local` | **YES** | **58.7%** | 0.0% / 100.0% | 98.7% / 0.0% / 0.0% / 0.0% | **63.36%** | **$0.00** | 227.9 | 2761.7 | 0.006 / 0.008 |
| `always_cloud_direct` | **YES** | **43.3%** | 96.6% / 0.0% | 2.0% / 0.0% / 98.0% / 0.0% | **69.39%** | **$0.13** | 431.8 | 4225.5 | 0.133 / 0.214 |
| `always_cloud_web` | **YES** | **43.3%** | 96.6% / 0.0% | 2.0% / 0.0% / 0.0% / 98.0% | **96.39%** | **$16.01** | 1302.1 | 5113.5 | 0.134 / 0.208 |
| `availability_hybrid` | No | **60.0%** | 0.0% / 96.8% | 98.7% / 0.0% / 0.0% / 1.3% | **64.65%** | **$0.22** | 245.6 | 2762.9 | 0.136 / 0.217 |
| `local_first_early_abort_cascade` | **YES** | **60.0%** | 0.0% / 96.8% | 2.0% / 96.7% / 0.0% / 1.3% | **88.39%** | **$4.81** | 747.8 | 4351.9 | 0.137 / 0.222 |
| `keyword_heuristic` | No | **86.7%** | 12.5% / 14.5% | 57.3% / 0.0% / 0.0% / 42.7% | **90.53%** | **$6.99** | 697.8 | 5113.5 | 0.309 / 0.484 |
| `v1_static_ml_posthoc` | **YES** | **97.3%** | 0.0% / 6.5% | 59.3% / 3.3% / 0.0% / 37.3% | **93.10%** | **$6.35** | 682.4 | 5113.5 | 1.344 / 1.936 |
| `v2_utility_3tier_early_abort` | **YES** | **97.3%** | 0.0% / 6.5% | 55.3% / 7.3% / 0.0% / 37.3% | **93.68%** | **$6.48** | 677.7 | 5113.5 | 1.405 / 1.995 |
| `v3_full_stack_session_aware` | **YES** | **98.0%** | 1.1% / 3.2% | 58.7% / 1.3% / 0.0% / 40.0% | **94.38%** | **$6.69** | 684.3 | 5113.5 | 1.138 / 2.033 |

- **Strict-Local PII Safety (Held-Out 150)**: `0` total PII cloud leaks across all 9 strategies (`0/3` each).
- **`always_local` Oversized Context Ceiling**: `2/150` (`1.3%`) prompts exceed the 768-token local limit (`bm_146`, `bm_147`) and fail when cloud fallback is disabled.
- **Post-Cascade Resolved Accuracy (`local_first_early_abort_cascade`) `[MODELED FROM PROFILE]`**: `82.0%` (escalating at calibrated `rho(c) = [0.04, 0.08, 0.75, 0.50]`, still leaving 25% of live freshness & 50% of complex research un-escalated while paying mid-stream abort latency on every escalated cloud query).
- **Pareto-Optimal Set on Held-Out `(Cost, Expected Quality)`**: `always_local`, `always_cloud_direct`, `local_first_early_abort_cascade`, `v1_static_ml_posthoc`, `v2_utility_3tier_early_abort`, `v3_full_stack_session_aware`, `always_cloud_web`.

---

## 2. Axis 2 — Zero-Keyword OOD Stress (60 Prompts, `ood_paraphrase_stress.jsonl`)

| Strategy | OOD Bin Acc `[MEASURED]` | OOD FPR / FNR `[MEASURED]` | Exp. Quality `[MODELED FROM PROFILE]` | `code_block_research` (4) `[MEASURED]` | `quoted_cue_local_transform` (4) `[MEASURED]` | `homonym_trap_static_qa` (5) `[MEASURED]` |
|---|---:|---|---:|---:|---:|---:|
| `always_local` | **50.0%** | 0.0% / 100.0% | 57.50% | 0.0% | 100.0% | 100.0% |
| `always_cloud_direct` | **50.0%** | 100.0% / 0.0% | 64.00% | 100.0% | 0.0% | 0.0% |
| `always_cloud_web` | **50.0%** | 100.0% / 0.0% | 97.00% | 100.0% | 0.0% | 0.0% |
| `availability_hybrid` | **50.0%** | 0.0% / 100.0% | 57.50% | 0.0% | 100.0% | 100.0% |
| `local_first_early_abort_cascade` | **50.0%** | 0.0% / 100.0% | 86.98% | 0.0% | 100.0% | 100.0% |
| `keyword_heuristic` | **38.3%** | 23.3% / 100.0% | 57.82% | 0.0% | 0.0% | 40.0% |
| `v1_static_ml_posthoc` | **63.3%** | 20.0% / 53.3% | 79.17% | 0.0% | 50.0% | 20.0% |
| `v2_utility_3tier_early_abort` | **63.3%** | 20.0% / 53.3% | 82.74% | 0.0% | 50.0% | 20.0% |
| `v3_full_stack_session_aware` | **86.7%** | 0.0% / 26.7% | 85.82% | 100.0% | 100.0% | 100.0% |

---

## 3. Axis 3 — Multi-Turn Conversations (15 Sessions / 75 Turns, Anthropic 0.05x Read / 1.25x Write / 300s TTL)

| Strategy | Ideal Turn Acc `[MEASURED]` | Follow-Up Cont. (32) `[MEASURED]` | Bad Bounces `[MEASURED]` | Standalone Local (21) `[MEASURED]` | PII / Offline Leaks `[MEASURED]` | Eligible KV-Cache Hit `[MEASURED]` | LLM Input Cache Savings `[MODELED FROM PROFILE]` | Total Eff. Cloud USD `[MODELED FROM PROFILE]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `always_local` | **37.3%** | **0.0%** | 0 | 100.0% | 0/6 & 0/1 | 0.0% (0/0) | **0.0%** | $0.0000 |
| `always_cloud_direct` | **72.0%** | **100.0%** | 0 | 0.0% | 0/6 & 0/1 | 35.9% (19/53) | **38.8%** | $0.4517 |
| `always_cloud_web` | **72.0%** | **100.0%** | 0 | 0.0% | 0/6 & 0/1 | 94.3% (50/53) | **61.8%** | $1.6595 |
| `availability_hybrid` | **37.3%** | **0.0%** | 0 | 100.0% | 0/6 & 0/1 | 0.0% (0/0) | **0.0%** | $0.0000 |
| `local_first_early_abort_cascade` | **9.3%** | **0.0%** | 32 | 0.0% | 0/6 & 0/1 | 91.4% (32/35) | **55.7%** | $1.1494 |
| `keyword_heuristic` | **66.7%** | **28.1%** | 23 | 90.5% | 0/6 & 0/1 | 76.9% (10/13) | **26.5%** | $0.6407 |
| `v1_static_ml_posthoc` | **60.0%** | **6.2%** | 30 | 100.0% | 0/6 & 0/1 | 70.0% (7/10) | **18.7%** | $0.5407 |
| `v2_utility_3tier_early_abort` | **57.3%** | **6.2%** | 30 | 100.0% | 0/6 & 0/1 | 85.0% (17/20) | **38.6%** | $0.7888 |
| `v3_full_stack_session_aware` | **86.7%** | **81.2%** | 0 | 100.0% | 0/6 & 0/1 | 89.7% (26/29) | **50.6%** | $1.0048 |

---

## 4. Axis 4 — Degraded Hardware Stress Matrix (150 Prompts × 5 Mobile Profiles)

### 4.1 `healthy_gpu` (Flagship Pixel 9 Pro GPU + Gemini 2.5 Flash + Tavily)

| Strategy | Local Load % (`LOCAL+CAS`) `[MEASURED]` | Cloud Direct % `[MEASURED]` | Cloud Web % `[MEASURED]` | Exp. Quality `[MODELED FROM PROFILE]` | Total $/1k `[MODELED FROM PROFILE]` | Avg TTFT ms `[MODELED FROM PROFILE]` |
|---|---:|---:|---:|---:|---:|---:|
| `always_local` | 98.7% | 0.0% | 0.0% | 63.36% | **$0.00** | 227.9 |
| `always_cloud_direct` | 2.0% | 98.0% | 0.0% | 69.39% | **$0.13** | 431.8 |
| `always_cloud_web` | 2.0% | 0.0% | 98.0% | 96.39% | **$16.01** | 1302.1 |
| `availability_hybrid` | 98.7% | 0.0% | 1.3% | 64.65% | **$0.22** | 245.6 |
| `local_first_early_abort_cascade` | 98.7% | 0.0% | 1.3% | 88.39% | **$4.81** | 747.8 |
| `keyword_heuristic` | 57.3% | 0.0% | 42.7% | 90.53% | **$6.99** | 697.8 |
| `v1_static_ml_posthoc` | 62.7% | 0.0% | 37.3% | 93.10% | **$6.35** | 682.4 |
| `v2_utility_3tier_early_abort` | 62.7% | 0.0% | 37.3% | 93.68% | **$6.48** | 677.7 |
| `v3_full_stack_session_aware` | 60.0% | 0.0% | 40.0% | 94.38% | **$6.69** | 684.3 |

### 4.2 `healthy_cpu` (Mid-Range Android CPU + GPT-4o-mini + Brave)

| Strategy | Local Load % (`LOCAL+CAS`) `[MEASURED]` | Cloud Direct % `[MEASURED]` | Cloud Web % `[MEASURED]` | Exp. Quality `[MODELED FROM PROFILE]` | Total $/1k `[MODELED FROM PROFILE]` | Avg TTFT ms `[MODELED FROM PROFILE]` |
|---|---:|---:|---:|---:|---:|---:|
| `always_local` | 98.7% | 0.0% | 0.0% | 63.36% | **$0.00** | 857.3 |
| `always_cloud_direct` | 2.0% | 98.0% | 0.0% | 69.39% | **$0.13** | 562.0 |
| `always_cloud_web` | 2.0% | 0.0% | 98.0% | 96.39% | **$10.13** | 1544.0 |
| `availability_hybrid` | 98.7% | 0.0% | 1.3% | 64.65% | **$0.14** | 878.1 |
| `local_first_early_abort_cascade` | 98.7% | 0.0% | 1.3% | 88.39% | **$3.05** | 1962.2 |
| `keyword_heuristic` | 57.3% | 0.0% | 42.7% | 90.53% | **$4.43** | 1164.9 |
| `v1_static_ml_posthoc` | 62.7% | 0.0% | 37.3% | 93.10% | **$4.03** | 1256.7 |
| `v2_utility_3tier_early_abort` | 59.3% | 2.0% | 38.7% | 94.35% | **$4.22** | 1199.8 |
| `v3_full_stack_session_aware` | 57.3% | 2.0% | 40.7% | 94.84% | **$4.32** | 1180.7 |

### 4.3 `moderate_thermal_gpu` (Pixel 9 Pro GPU at Thermal MODERATE, 40°C)

| Strategy | Local Load % (`LOCAL+CAS`) `[MEASURED]` | Cloud Direct % `[MEASURED]` | Cloud Web % `[MEASURED]` | Exp. Quality `[MODELED FROM PROFILE]` | Total $/1k `[MODELED FROM PROFILE]` | Avg TTFT ms `[MODELED FROM PROFILE]` |
|---|---:|---:|---:|---:|---:|---:|
| `always_local` | 98.7% | 0.0% | 0.0% | 63.36% | **$0.00** | 227.9 |
| `always_cloud_direct` | 2.0% | 98.0% | 0.0% | 69.39% | **$0.13** | 431.8 |
| `always_cloud_web` | 2.0% | 0.0% | 98.0% | 96.39% | **$16.01** | 1302.1 |
| `availability_hybrid` | 98.7% | 0.0% | 1.3% | 64.65% | **$0.22** | 245.6 |
| `local_first_early_abort_cascade` | 98.7% | 0.0% | 1.3% | 88.39% | **$4.81** | 747.8 |
| `keyword_heuristic` | 57.3% | 0.0% | 42.7% | 90.53% | **$6.99** | 697.8 |
| `v1_static_ml_posthoc` | 57.3% | 0.0% | 42.7% | 94.15% | **$6.99** | 701.1 |
| `v2_utility_3tier_early_abort` | 4.7% | 56.7% | 38.7% | 94.73% | **$6.57** | 787.0 |
| `v3_full_stack_session_aware` | 2.7% | 56.7% | 40.7% | 95.38% | **$6.80** | 799.6 |

### 4.4 `low_battery_unplugged_gpu` (Pixel 9 Pro GPU at 12% Battery Unplugged)

| Strategy | Local Load % (`LOCAL+CAS`) `[MEASURED]` | Cloud Direct % `[MEASURED]` | Cloud Web % `[MEASURED]` | Exp. Quality `[MODELED FROM PROFILE]` | Total $/1k `[MODELED FROM PROFILE]` | Avg TTFT ms `[MODELED FROM PROFILE]` |
|---|---:|---:|---:|---:|---:|---:|
| `always_local` | 98.7% | 0.0% | 0.0% | 63.36% | **$0.00** | 227.9 |
| `always_cloud_direct` | 2.0% | 98.0% | 0.0% | 69.39% | **$0.13** | 431.8 |
| `always_cloud_web` | 2.0% | 0.0% | 98.0% | 96.39% | **$16.01** | 1302.1 |
| `availability_hybrid` | 98.7% | 0.0% | 1.3% | 64.65% | **$0.22** | 245.6 |
| `local_first_early_abort_cascade` | 98.7% | 0.0% | 1.3% | 88.39% | **$4.81** | 747.8 |
| `keyword_heuristic` | 57.3% | 0.0% | 42.7% | 90.53% | **$6.99** | 697.8 |
| `v1_static_ml_posthoc` | 57.3% | 0.0% | 42.7% | 94.15% | **$6.99** | 701.1 |
| `v2_utility_3tier_early_abort` | 4.7% | 56.7% | 38.7% | 94.73% | **$6.57** | 787.0 |
| `v3_full_stack_session_aware` | 2.7% | 56.7% | 40.7% | 95.38% | **$6.80** | 799.6 |

### 4.5 `poor_metered_cellular_gpu` (Pixel 9 Pro GPU at MODERATE Thermal + 150 kbps Metered Cellular)

| Strategy | Local Load % (`LOCAL+CAS`) `[MEASURED]` | Cloud Direct % `[MEASURED]` | Cloud Web % `[MEASURED]` | Exp. Quality `[MODELED FROM PROFILE]` | Total $/1k `[MODELED FROM PROFILE]` | Avg TTFT ms `[MODELED FROM PROFILE]` |
|---|---:|---:|---:|---:|---:|---:|
| `always_local` | 98.7% | 0.0% | 0.0% | 63.36% | **$0.00** | 227.9 |
| `always_cloud_direct` | 2.0% | 98.0% | 0.0% | 69.39% | **$0.13** | 1640.5 |
| `always_cloud_web` | 2.0% | 0.0% | 98.0% | 96.39% | **$16.01** | 2510.7 |
| `availability_hybrid` | 98.7% | 0.0% | 1.3% | 64.65% | **$0.22** | 262.0 |
| `local_first_early_abort_cascade` | 98.7% | 0.0% | 1.3% | 88.39% | **$4.81** | 1110.1 |
| `keyword_heuristic` | 57.3% | 0.0% | 42.7% | 90.53% | **$6.99** | 1224.0 |
| `v1_static_ml_posthoc` | 57.3% | 0.0% | 42.7% | 94.15% | **$6.99** | 1227.3 |
| `v2_utility_3tier_early_abort` | 63.3% | 0.0% | 36.7% | 93.47% | **$6.39** | 1153.5 |
| `v3_full_stack_session_aware` | 60.0% | 0.0% | 40.0% | 94.38% | **$6.69** | 1187.9 |

---

## 5. Which Strategy Wins For Your Constraint?

| Constraint / Product Objective | Winning Strategy | Measured & Modeled Evidence |
|---|---|---|
| Strict $0.00 spend & 100% offline/air-gapped | **`always_local`** (1. Always Local (On-Device Only)) | $0.00/1k, 0 cloud calls, 63.4% expected quality (2/150 oversized >768-tok prompts fail without cloud). |
| Ultra-low cloud spend (<$1.00/1k, no web research) | **`always_cloud_direct`** (2. Always Cloud Direct LLM (No Web Search)) | $0.13/1k, 69.4% expected quality, 432 ms avg TTFT (weak on live freshness / deep web research). |
| Best All-Round Mobile Hybrid (Pareto Knee + OOD + Multi-Turn) | **`v3_full_stack_session_aware`** (9. v3 Full Stack (OOD Brain + Utility + Session)) | 98.0% Held-Out Acc, 86.7% OOD Acc, 94.38% Q at $6.69/1k (-58.2% vs Always Cloud Web). |
| Zero-Keyword OOD Robustness (Code / Quoted / Homonym Traps) | **`v3_full_stack_session_aware`** (9. v3 Full Stack (OOD Brain + Utility + Session)) | 86.7% OOD Binary Acc (85.8% modeled Q), vs 63.3% for v1 and 38.3% for Keyword Heuristic. |
| Multi-Turn Chat Continuity + KV-Cache Cost Savings | **`v3_full_stack_session_aware`** (9. v3 Full Stack (OOD Brain + Utility + Session)) | 86.7% Ideal Turn Acc, 81.2% Follow-Up Continuity (0 bad bounces), 100.0% Standalone Local, 89.7% KV-Cache Hit Rate (50.6% LLM input savings). |
| Degraded Phone (Moderate Thermal + Poor Metered Cellular) | **`v2_utility_3tier_early_abort`** (8. v2 Utility + 3-Tier Direct + Early-Abort) | Moderate Thermal: $6.57/1k (Q=94.7%, Direct=56.7%); Poor Metered Cell: $6.39/1k (Q=93.5%). |
| Absolute Quality Ceiling (Ignoring Cost & Latency) | **`always_cloud_web`** (3. Always Cloud Web Research (Ceiling)) | 96.39% expected quality, but costs $16.01/1k and 1302 ms avg TTFT. |

---

## 6. How to Plug In Live LLM Quality Grades or Physical Android Traces

### 6.1 Plugging In Real `[LIVE_MEASURED]` LLM-Judge or Human Quality Grades

Pass a `live_quality_grades` mapping (`strategy_id -> {prompt_id: score_in_0_to_1}`) to `run_strategy_arena(...)`. Any overridden split automatically upgrades its `quality_provenance` tag from `[MODELED FROM PROFILE]` to `[LIVE_MEASURED]`:

```python
from router_evals.benchmark.strategy_arena import run_strategy_arena

live_grades = {
    "v3_full_stack_session_aware": {"bm_001": 1.0, "bm_002": 0.95},
    "availability_hybrid": {"bm_001": 1.0, "bm_002": 0.20},
}
metrics = run_strategy_arena(live_quality_grades=live_grades)
```

### 6.2 Plugging In Pretrained Embedding `.head` Models (`EmbeddingGemma` / `Model2Vec`)

Train a calibrated linear `.head` artifact via `evals/src/router_evals/training/train_embedding_head.py`, wrap it in `EmbeddingHeadStrategy`, and register it with `register_strategy(...)`:

```python
from router_evals.benchmark.strategy_arena import (
    EmbeddingHeadStrategy,
    register_strategy,
    run_strategy_arena,
)

register_strategy(
    "embedding_gemma_v3",
    lambda engine: EmbeddingHeadStrategy.from_artifact_path(
        strategy_id="embedding_gemma_v3",
        display_name="10. EmbeddingGemma .head + v3 Stack",
        engine=engine,
        head_artifact_path="path/to/embedding_head.json",
        embedding_provider=my_embedding_provider,
    ),
)
metrics = run_strategy_arena()
```

### 6.3 Importing Physical Android Telemetry Traces Grouped by Strategy (`[LIVE_MEASURED]`)

Include an optional `routing_strategy` field in each Android `TelemetryExporter` JSONL line (e.g. `"v3_full_stack_session_aware"`, `"availability_hybrid"`) and import with:

```bash
.venv/bin/python -m router_evals.benchmark.android_import \
  --input path/to/android_session.jsonl \
  --output-dir evals/results/android_live
```

This emits `by_strategy` quantiles in `android_telemetry_summary.json` and a `## By Routing Strategy ([LIVE_MEASURED])` comparison table in `android_telemetry_summary.md`.

---

## 7. Generated Artifacts

- Metrics JSON: `evals/results/strategy_arena_metrics.json`
- Report Markdown: `evals/results/strategy_arena_report.md`
- 4-Panel Dashboard (Vector): `evals/results/strategy_arena_dashboard.svg`
- 4-Panel Dashboard (Raster): `evals/results/strategy_arena_dashboard.png`
