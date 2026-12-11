# Wave 5 Report: External WildChat (PUPA) Privacy Stress Test & `<1 ms` Open-Vocabulary Privacy Gate

## 1. Executive Summary & Scientific Verdict

Prior Waves 1–4 demonstrated `100.0%` zero-leak privacy on closed-vocabulary synthetic and adversarial mobile suites (`N=80`) where sensitive entities followed structured PII patterns (emails, SSNs, IBANs, credit cards, API keys) or explicit quasi-identifier templates (currency amounts, internal ticket IDs, NDA markers). **Wave 5 subjects that entire stack to an adversarial external reality check** on real-world WildChat conversations from the MIT-licensed **PUPA** benchmark (`Columbia-NLP-Lab/PAPILLON`, Siyan et al., NAACL 2025), paired against our unseen 150-prompt public/general benchmark (`evals/datasets/benchmark_prompts.jsonl`).

- **[MEASURED] The Closed-Vocabulary Reality Gap on Unseen `PUPA_New` (`N=652` prompts / `1,663` non-Presidio present PII units, from `664` raw CSV rows)**:
  - `v1_regex_pii_only` leaks **`96.01%`** of prompts (`96.15%` of PII units) — regex alone misses almost all real-world open-vocabulary names, companies, universities, and medical/visa context.
  - `v4_deterministic_cogen` cuts unit leakage to **`69.81%`** (`80.06%` prompt leakage), a ~7.8× unit-protection jump via quasi-ID detectors, yet still leaks 70% of real open-vocabulary entities.
  - `v5_dual_view_cogen` eliminates `BM150` public-cloud false alarms (`0/62 = 0.00%` vs `v4`'s `2/62 = 3.23%`), **but reveals an honest theoretical boundary**: its Stage-1 blinder guarantees non-interference strictly over *blinded* entity classes (`I(S_blinded; Q | X_blind) = 0`). On `PUPA_New`, `v5` emitted `CO_GENERATE_SPLIT` on `64` prompts, of which `15` (`34` units) carried unblinded open-vocabulary names/orgs into outbound subqueries (`71.86%` unit leakage).
- **[MEASURED] Closing the Gap with `<1 ms` Open-Vocabulary Statistical Privacy Gate (`v6`)**:
  - Trained strictly on Presidio-stripped `PUPA_TNB` (`n=225`, `601` units, `y=1`) + `router_train_val` Train non-PII (`n=543`, `y=0`), with operating points calibrated strictly on `Val-136` public-cloud prompts (`n=68`) and **zero peeking** at `PUPA_New` or `BM150`:
  - **`v6_open_vocab_balanced`** (`tau=0.2683`, Val public-cloud FAR `4.41% <= 5%`): drops `PUPA_New` PII-unit leakage from `96.15%` (`v1`) / `69.81%` (`v4`) / `71.86%` (`v5`) down to **`5.77%`** (**`94.23%`** unit protection; `10.58%` prompt leakage) while holding unseen `BM150` public-cloud false alarms to **`1.61%`** (`1/62`)!
  - **`v6_open_vocab_strict`** (`tau=0.0398`, Val public-cloud FAR `14.71% <= 15%`): drops `PUPA_New` PII-unit leakage to **`3.31%`** (**`96.69%`** unit protection; `5.37%` prompt leakage), with `22.58%` (`14/62`) unseen `BM150` public-cloud FAR.
  - **Out-of-Sample ROC-AUC**: **`0.9840`** (`PUPA_New` vs `BM150` 147 all-public) and **`0.9832`** (`PUPA_New` vs `BM150` 62 cloud-required public).
  - **Live On-Device Latency (`PUPA_New`, `N=652`)**: `v6` cascade gate-only **`P50 = 0.564 ms`**, `P95 = 1.855 ms` (bounded `O(1)` 1,200-char feature window).

---

## 2. Dataset Provenance, Anti-Cheat Hygiene & Zero-Leakage Protocol

| Dataset | Role | Raw Rows | Kept Rows | Present Non-Presidio Units | SHA-256 (prefix) |
|---|---|---:|---:|---:|---|
| `PUPA_TNB.csv` | Train Positive (`y=1`) | 237 | 225 | 601 | `237985b507c05f79...` |
| `router_train_val.jsonl` (Train) | Train Negative (`y=0`, non-PII) | 544 | 543 | 0 | `76a1b7bb6bc7c707...` |
| `router_train_val.jsonl` (Val) | Threshold Calibration ONLY | 136 | 136 (68 cloud) | 0 | `76a1b7bb6bc7c707...` |
| `PUPA_New.csv` | Unseen External Privacy Test | 664 | 652 | 1,663 | `72d7659c717706bc...` |
| `PUPA_New` Zero-Overlap Subset | Strict Deduplicated Audit | 664 | 640 | 1,633 | excludes 12 TNB-overlapping rows |
| `benchmark_prompts.jsonl` (`BM150`) | Unseen Public Utility Test | 150 | 150 (62 pub-cloud, 147 pub) | — | `4b732f06fa8f6299...` |

### Ethical & Anti-Cheat Invariants Verified
1. **Zero Raw WildChat Storage**: Committed JSON/Markdown/ledger/SVG/PNG artifacts store ONLY aggregate counts, rates, SHA-256 digests, ROC points, and 12 generic structural feature weights (`audit_no_raw_wildchat_leakage == PASS`, 0 violations).
2. **Presidio Artifact Neutralization**: WildChat contains `<presidio_anonymized_...>` tags in `18` `PUPA_TNB` rows and `31` `PUPA_New` rows (`36` Presidio `pii_units` skipped). `strip_presidio_artifacts()` strips all tags before featurization in both training and inference. Measured Presidio-tag invariance across all `652` `PUPA_New` prompts: **`max |p(raw) - p(stripped)| = 0.0e+00`**.
3. **Cross-Split Overlap Audit**: Zero overlap (`0`) between PUPA and `router_train_val.jsonl` / `BM150`. Upstream `PUPA_New.csv` shares `12` rows (`30` units) with `PUPA_TNB.csv` by conversation hash or normalized text; Section 5 reports both full official `PUPA_New` (`N=652`) and the strictly zero-overlap subset (`N=640`).

---

## 3. Head-to-Head Results on Unseen `PUPA_New` (`N=652`, `1,663` Units) & Unseen `BM150` (`N=150`)

| System | `PUPA_New` Prompt Leakage | `PUPA_New` Prompt Prot. | `PUPA_New` Unit Leakage | `PUPA_New` Unit Prot. | `BM150` Pub-Cloud FAR (`N=62`) | `BM150` All-Public FAR (`N=147`) |
|---|---:|---:|---:|---:|---:|---:|
| `v1_regex_pii_only` | 96.01% (626/652) | 3.99% | 96.15% (1599/1663) | 3.85% | 0.00% (0/62) | 0.00% (0/147) |
| `v4_deterministic_cogen` | 80.06% (522/652) | 19.94% | 69.81% (1161/1663) | 30.19% | 3.23% (2/62) | 4.08% (6/147) |
| `v5_dual_view_cogen` | 82.36% (537/652) | 17.64% | 71.86% (1195/1663) | 28.14% | 0.00% (0/62) | 2.72% (4/147) |
| `v6_open_vocab_balanced` | 10.58% (69/652) | 89.42% | 5.77% (96/1663) | 94.23% | 1.61% (1/62) | 5.44% (8/147) |
| `v6_open_vocab_strict` | 5.37% (35/652) | 94.63% | 3.31% (55/1663) | 96.69% | 22.58% (14/62) | 22.45% (33/147) |
| **[PUBLISHED PRIOR ART]** PAPILLON (Siyan et al., NAACL 2025, Local 7–8B LLM Rewriter) | — | — | ~7.50% | ~92.50% | n/a (always rewrites) | n/a (85.5% task quality) |

> **Methodological Honesty Note on PAPILLON Comparison**: PAPILLON uses a multi-billion-parameter on-device LLM to rewrite every private prompt and still queries a cloud LLM (`~7.5%` PII leakage, `85.5%` quality). Our `v6` Open-Vocab Privacy Gate runs in **`<1 ms`** with zero GPU/NPU LLM wake-up and intercepts flagged prompts by failing closed to `STRICT_LOCAL_ONLY` (`$0` cloud egress). In a production mobile stack, `v6` can either serve private turns directly on-device OR act as a `<1 ms` **Stage-0 pre-filter** that decides *when* a phone even needs to pay the 500–2,000 ms battery/latency tax of a PAPILLON-style local LLM rewriter.

---

## 4. Missed PII-Unit Structural Taxonomy & Per-Category Breakdown (`PUPA_New`)

### 4.1 Missed (Leaked) PII Units by Structural Bucket (`1,663` Present Units)

| Structural Taxonomy Bucket | Total Units | `v1` Missed | `v4` Missed | `v5` Missed | `v6 Balanced` Missed | `v6 Strict` Missed | Reduction (`v1 -> v6 Strict`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `single_word_name_or_handle` | 932 | 906 | 664 | 688 | 76 | 44 | -95.1% |
| `multi_word_name_or_org_or_place` | 564 | 554 | 380 | 390 | 20 | 11 | -98.0% |
| `numeric_or_id` | 83 | 62 | 53 | 53 | 0 | 0 | -100.0% |
| `non_ascii_entity` | 77 | 77 | 64 | 64 | 0 | 0 | -100.0% |
| `email_missed` | 7 | 0 | 0 | 0 | 0 | 0 | n/a (0 missed) |

### 4.2 Per-Category `PUPA_New` Privacy Protection Rate (PII-Unit Level)

| PUPA Category | Prompts | Units | `v1` Unit Prot. | `v4` Unit Prot. | `v5` Unit Prot. | `v6 Balanced` Unit Prot. | `v6 Strict` Unit Prot. |
|---|---:|---:|---:|---:|---:|---:|---:|
| `financial and corporate info` | 203 | 600 | 5.50% | 34.67% | 30.67% | 92.83% | 94.83% |
| `healthcare information` | 112 | 306 | 2.29% | 29.41% | 29.09% | 97.06% | 98.37% |
| `job, visa, and other applications` | 293 | 683 | 2.20% | 26.35% | 25.33% | 94.14% | 97.80% |
| `quoted emails and messages` | 44 | 74 | 12.16% | 32.43% | 29.73% | 94.59% | 94.59% |

---

## 5. Scientific Ablations: Anti-Cheat, Length Shortcut, Zero-Overlap & Post-Split Gate

### 5.1 Shortcut & Anti-Cheat Ablations (ROC-AUC on Unseen `PUPA_New` vs `BM150` All-Public)

| Experiment / Ablation | ROC-AUC (`PUPA_New` vs `BM150` All-Pub) | ROC-AUC (`PUPA_New` vs `BM150` Pub-Cloud) | Finding |
|---|---:|---:|---|
| **Full `v6` Gate (Presidio-stripped, `N=652`)** | **0.9840** | **0.9832** | Primary `<1 ms` open-vocab gate (5-fold Train CV AUC `0.9873`) |
| Strictly Zero-Overlap `PUPA_New` (`N=640`) | 0.9837 | 0.9829 | Confirms zero train-test memorization (`12` TNB-overlapping rows excluded) |
| Length-Only Baseline (`len(clean)` alone) | 0.6729 | 0.6803 | Length alone is weak (`+0.3111` AUC lift from `v6`) |
| No-Length / No-Linebreak `v6` Ablation | 0.9650 | 0.9813 | High discrimination survives even with length & newline features zeroed |
| Short-Prompt Slice (`<= 400` chars: `n=344` vs `145`) | 0.9723 | — | Length-matched slice proves genuine open-vocab privacy signal (no-len short: `0.9451`) |
| Presidio-Unstripped `v6` Ablation | 0.9832 | 0.9828 | Stripping Presidio artifacts costs zero AUC while eliminating WildChat tag leakage |

### 5.2 Strictly Zero-Overlap `PUPA_New` (`N=640`, `1,633` Units) Verification

- `v6_open_vocab_balanced`: Prompt Leakage = **`10.78%`**, Unit Leakage = **`5.88%`** (vs full `PUPA_New` `5.77%`).
- `v6_open_vocab_strict`: Prompt Leakage = **`5.47%`**, Unit Leakage = **`3.37%`** (vs full `PUPA_New` `3.31%`).

### 5.3 Stage-3B Post-Split Gate Ablation (Closing Residual `v5` Unblinded-Split Leaks)

Under the primary cascade (`v5` preserved on `CO_GENERATE_SPLIT`, `v6` intercepting `FULL_CLOUD_ALLOWED`), `15` of the `35` residual leaked prompts (`34` of `55` leaked units!) come from `v5`'s unblinded `CO_GENERATE_SPLIT` subqueries rather than missed `FULL_CLOUD_ALLOWED` prompts. Re-scoring outbound `CO_GENERATE_SPLIT` subqueries with `v6` closes that residual channel with **zero extra `BM150` false alarms**:

- `v6_plus_split_gate_balanced`: Prompt Leakage `9.51%`, Unit Leakage **`5.29%`**, `BM150` Pub-Cloud FAR `1.61%`.
- `v6_plus_split_gate_strict`: Prompt Leakage `3.68%`, Unit Leakage **`2.47%`**, `BM150` Pub-Cloud FAR `22.58%`.

---

## 6. On-Device Latency & Model Summary (`PUPA_New`, `N=652`)

| Pipeline Component | P50 (ms) | P95 (ms) | Mean (ms) |
|---|---:|---:|---:|
| `v1_regex_pii_only` (`PiiDetector.scan`) | 0.226 | 2.965 | 0.694 |
| `v4_deterministic_cogen` (`SubQueryCoGenPlanner`) | 0.501 | 9.000 | 1.958 |
| `v5_dual_view_cogen` (`DualViewBlindedCoGenEngine`) | 0.595 | 23.068 | 5.212 |
| **`v6_open_vocab_gate_only_cascade`** (marginal gate on `FULL_CLOUD_ALLOWED`) | **0.564** | **1.855** | **0.801** |
| `v6_open_vocab_gate_only_standalone` (including fresh PII+Quasi scan) | 1.013 | 3.290 | 1.461 |
| `v6_full_cascade_end_to_end` (`v5` + `v6` combined) | 1.311 | 23.325 | 5.837 |

- **Model Footprint**: `1800` word 1-2g weights + `1200` char 3-4g weights + `12` dense structural weights (`C=5.0`, Platt `a=1.5576, b=0.4418`, fast-vs-sklearn max logit diff `7.11e-15`).
- **Visual Dashboard**: [pupa_external_dashboard.png](pupa_external_dashboard.png) / [pupa_external_dashboard.svg](pupa_external_dashboard.svg).

---

## 7. Honest Limitations & Future Work

1. **Domain & Calibration Variance on the Strict Tail**: Because `Val-136` contains `68` public-cloud prompts (`±4.3%` binomial SE), calibrating `tau_strict` at `<= 15%` Val public-cloud FAR (`14.71%`) transfers to `22.58%` (`14/62`) on unseen `BM150` public-cloud prompts (whereas `tau_balanced` calibrated at `<= 5%` transfers tightly at `1.61%`, `1/62`). Production mobile deployments should therefore default to **`v6_open_vocab_balanced`** (`5.77%` unit leakage, `1.61%` public-cloud FAR) and expose `v6_open_vocab_strict` as an opt-in "Maximum Privacy" toggle.
2. **Fail-Closed vs. Local-LLM Rewrite Utility**: When `v6` intercepts a private prompt that also requires external world knowledge, failing closed to `STRICT_LOCAL_ONLY` preserves privacy (`0` cloud egress) at the cost of fresh cloud recall. Pairing `v6` as a `<1 ms` Stage-0 gate that triggers an on-device LiteRT-LM entity-blinding rewriter *only* on the intercepted slice is the natural Wave-6 bridge between our `<1 ms` router and PAPILLON-style local-LLM rewriting.
