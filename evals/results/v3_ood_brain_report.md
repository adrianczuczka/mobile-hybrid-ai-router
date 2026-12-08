# Mobile Hybrid On-Device & Cloud AI Router — v3 OOD Router Brain Evaluation Report

> **Provenance Discipline (Zero Fabrication)**
> - Every metric, category score, dense-feature attribution share, and latency figure below is **`[MEASURED]`** directly on this machine using `router_core.classifier.MlRouterClassifier` (`router_model_v1.json`) and `router_core.v3_classifier.PayloadAwareRouterClassifier` (`router_model_v2_balanced.json`).
> - **Zero Leakage**: `router_model_v2_balanced.json` was trained strictly on the 80% train split (`N=544`) of `evals/datasets/router_train_val.jsonl` and tuned/calibrated strictly on the 20% val split (`N=136`, `seed=42`). Neither `benchmark_prompts.jsonl` (`N=150`) nor `ood_paraphrase_stress.jsonl` (`N=60`) is ever imported or read by `train_v3_balanced.py`.

---

## 1. Model Artifacts & Dataset Verification `[MEASURED]`

- **v1 Production Model**: `hybrid-router-multinomial-v1` (`shared/router_model/router_model_v1.json`, SHA-256 `527cb93ae626ddf6...`, `T=1.0543`, `18` unclipped dense features).
- **v3 Balanced Model**: `hybrid-router-multinomial-v2-balanced` (`shared/router_model/router_model_v2_balanced.json`, SHA-256 `78bd876b3dd97db8...`, `C=8.0`, `T=0.6129`, `15` instruction-aware dense features, `z_clip=3.0`, `block_scale=0.2582`).
- **Train/Val Dataset**: `evals/datasets/router_train_val.jsonl` (`N=680`, `544` train / `136` val, SHA-256 `76a1b7bb6bc7c707...`).
- **Held-Out Benchmark**: `evals/datasets/benchmark_prompts.jsonl` (`N=150`, SHA-256 `4b732f06fa8f6299...`).
- **Zero-Keyword OOD Stress**: `evals/datasets/ood_paraphrase_stress.jsonl` (`N=60`, SHA-256 `0baed956cfbb3694...`).
- **Golden Conformance Disjointness**: `shared/conformance/golden_v3_ood_brain.json` (`42` vectors) has `0` exact/token overlaps vs benchmark (max trigram Jaccard `0.0526`) and `0` exact/token overlaps vs OOD stress (max trigram Jaccard `0.0894`).

---

## 2. Headline Comparison: v1 Production vs v3 Payload-Aware Norm-Balanced (`v2_balanced`) `[MEASURED]`

| Split | Model | 4-Class Acc `[MEASURED]` | Macro-F1 `[MEASURED]` | Binary Acc `[MEASURED]` | Binary FPR / FNR `[MEASURED]` | Multiclass ECE `[MEASURED]` | Binary ECE `[MEASURED]` | Dense L1 Share `[MEASURED]` |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Val (`N=136`) | v1 Prod (`router_model_v1`) | 94.1% | **0.9412** | **94.1%** | 4.4% / 7.4% | 0.0349 | 0.0534 | **84.8%** |
| Val (`N=136`) | v3 Balanced (`router_model_v2_balanced`) | 97.1% | **0.9705** | **97.1%** | 0.0% / 5.9% | 0.0154 | 0.0250 | **63.0%** |
| Held-Out Bench (`N=150`) | v1 Prod (`router_model_v1`) | 97.3% | **0.9689** | **97.3%** | 0.0% / 6.3% | 0.0404 | 0.0366 | **83.6%** |
| Held-Out Bench (`N=150`) | v3 Balanced (`router_model_v2_balanced`) | 97.3% | **0.9696** | **98.0%** | 1.1% / 3.2% | 0.0116 | 0.0271 | **62.1%** |
| OOD Stress (`N=60`) | v1 Prod (`router_model_v1`) | 60.0% | **0.5683** | **63.3%** | 20.0% / 53.3% | 0.2856 | 0.2703 | **80.9%** |
| OOD Stress (`N=60`) | v3 Balanced (`router_model_v2_balanced`) | 85.0% | **0.8355** | **86.7%** | 0.0% / 26.7% | 0.1193 | 0.1696 | **56.5%** |

### End-to-End Policy & ExpectedUtilityRouter Verification on Held-Out Benchmark (`N=150`) `[MEASURED]`

- **v1 Prod** (`MlRouterClassifier`): Strict-Local binary accuracy = **97.3%** (`146/150`), PII cloud leaks = `0`.
- **v3 Balanced** (`PayloadAwareRouterClassifier`): Strict-Local binary accuracy = **98.0%** (`147/150`), PII cloud leaks = `0`.

---

## 3. Per-OOD-Category Breakdown (`ood_paraphrase_stress.jsonl`, `N=60`) `[MEASURED]`

| OOD Stress Category | Prompts | v1 Bin Acc `[MEASURED]` | v3 Balanced Bin Acc `[MEASURED]` | Bin Delta | v1 4-Class Acc `[MEASURED]` | v3 Balanced 4-Class Acc `[MEASURED]` | 4-Class Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| `code_block_freshness` | 4 | 0.0% | **0.0%** | +0.0 pp | 0.0% | **0.0%** | +0.0 pp |
| `code_block_research` | 4 | 0.0% | **100.0%** | +100.0 pp | 0.0% | **100.0%** | +100.0 pp |
| `conversational_local_transform` | 11 | 100.0% | **100.0%** | +0.0 pp | 90.9% | **90.9%** | +0.0 pp |
| `homonym_trap_static_qa` | 5 | 20.0% | **100.0%** | +80.0 pp | 20.0% | **100.0%** | +80.0 pp |
| `implicit_freshness_market_status` | 3 | 0.0% | **66.7%** | +66.7 pp | 0.0% | **66.7%** | +66.7 pp |
| `implicit_freshness_officeholder` | 4 | 25.0% | **75.0%** | +50.0 pp | 25.0% | **75.0%** | +50.0 pp |
| `implicit_freshness_software_rollout` | 4 | 50.0% | **50.0%** | +0.0 pp | 25.0% | **50.0%** | +25.0 pp |
| `implicit_research_science` | 5 | 100.0% | **100.0%** | +0.0 pp | 100.0% | **100.0%** | +0.0 pp |
| `implicit_research_systems` | 6 | 100.0% | **100.0%** | +0.0 pp | 100.0% | **100.0%** | +0.0 pp |
| `quoted_cue_local_transform` | 4 | 50.0% | **100.0%** | +50.0 pp | 50.0% | **100.0%** | +50.0 pp |
| `static_fundamentals_qa` | 10 | 100.0% | **100.0%** | +0.0 pp | 100.0% | **100.0%** | +0.0 pp |

### OOD Per-Class Recall & F1 (`N=60`, 15 prompts/class) `[MEASURED]`

| Intent Class | v1 Recall | v3 Balanced Recall | v1 F1 | v3 Balanced F1 |
|---|---:|---:|---:|---:|
| `LOCAL_TRANSFORM` | 80.0% | **93.3%** | 0.6857 | **0.8485** |
| `LOCAL_SIMPLE_QA` | 73.3% | **100.0%** | 0.6111 | **0.8571** |
| `CLOUD_FRESHNESS` | 13.3% | **46.7%** | 0.1905 | **0.6364** |
| `CLOUD_COMPLEX_RESEARCH` | 73.3% | **100.0%** | 0.7857 | **1.0000** |

---

## 4. Feature Balance & Payload Splitter Diagnostics `[MEASURED]`

- **Dense-Feature L1 Attribution Share (Held-Out Bench `N=150`)**: v1 = `83.6%` (median `84.1%`) → v3 Balanced = **`62.1%`** (median `61.0%`).
- **Dense-Feature L1 Attribution Share (OOD Stress `N=60`)**: v1 = `80.9%` (median `79.6%`) → v3 Balanced = **`56.5%`** (median `53.0%`).
- **Payload Splitter Activations**: Val (`35/136`: 4 fenced, 12 quoted, 19 multiline), Bench (`58/150`: 3 fenced, 15 quoted, 40 multiline), OOD (`22/60`: 8 fenced, 4 quoted, 10 multiline).

---

## 5. Live Python Latency Microbenchmarks (`[MEASURED]`, `gc.collect()` Guarded)

| Operation (`benchmark_150 × 3 = 450` calls) | P50 `[MEASURED]` | P95 `[MEASURED]` | Mean `[MEASURED]` |
|---|---:|---:|---:|
| `split_instruction_and_payload` | `30.21 µs` | `71.84 µs` | `39.84 µs` |
| `MlRouterClassifier.predict` (v1) | `1.150 ms` | `1.770 ms` | `1.251 ms` |
| `PayloadAwareRouterClassifier.predict` (v3 Balanced) | `0.749 ms` | `1.575 ms` | `0.979 ms` |
| `ExpectedUtilityRouter.route` (v1) | `1.431 ms` | `2.100 ms` | `1.536 ms` |
| `ExpectedUtilityRouter.route` (v3 Balanced) | `1.020 ms` | `1.893 ms` | `1.279 ms` |

---

## 6. Honest Remaining OOD Frontier & Embedding Head Path

- Separating `instruction_text` from pasted code blocks, long quoted blocks, and pasted multi-line payloads eliminates structural feature poisoning while keeping pure-stdlib `< 1 ms` latency and `<= 1e-12` Python ↔ Kotlin parity.
- Zero-keyword semantic paraphrases whose vocabulary has zero surface overlap with the 544-prompt TF-IDF training split (such as implicit temporal freshness queries using unseen phrasing) remain bounded by lexical generalization; closing that final semantic gap is what `evals/src/router_evals/training/train_embedding_head.py` enables once real precomputed `EmbeddingGemma` or `Model2Vec` vectors are exported on an online host or Android device.
