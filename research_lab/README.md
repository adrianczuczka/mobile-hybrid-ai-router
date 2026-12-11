# Mobile System-One Research Lab (`system_one_lab`)

An isolated, zero-leakage experimental laboratory inside `mobile-hybrid-ai-router/research_lab/` investigating **Mobile System-One Decision Models** — fast (`< 1 ms` on-device), calibrated, uncertainty-aware typed decision gates inspired by late-2026 System-One architectures (TypeSafe AI **Jev**, Cloudflare **Clef**, Microsoft **Decision-1**) alongside **Sub-Query Privacy+Freshness Co-Generation**.

> **Zero-Leakage Guarantee**: Every hypothesis (`H0`–`H6`), vocabulary, scaler, distance manifold, epistemic blend weight, and 3-lane deferral threshold is fitted and calibrated **strictly** on `evals/datasets/router_train_val.jsonl` (`544` train / `136` val, `seed=42`). Held-out benchmarks (`benchmark_prompts.jsonl`, `N=150`; `ood_paraphrase_stress.jsonl`, `N=60`) are read strictly once for offline evaluation and guarded by AST zero-leakage unit tests.

---

## Key Scientific Discoveries (`[MEASURED]`)

1. **Proper Scoring Rules Beat Standard MLE+Temp (`H1_proper_scoring_rlcd`)**:
   Optimizing `NLL + beta * (Brier4 + Brier2) + L2` directly via analytical L-BFGS-B outperforms standard MLE + temperature scaling (`H0_v3_mle_temp`) on **both** Held-Out (`98.7%` vs `98.0%` BinAcc, `98.0%` vs `97.3%` Acc4) and Zero-Keyword OOD (`88.3%` vs `86.7%` BinAcc, `0.1002` vs `0.1173` Brier2, `0.3197` vs `0.3991` NLL2, `0.0414` vs `0.0476` AURC) at `~0.52 ms` P50.
2. **Orthogonal `Noul` Graph Inconsistency & The Wave 1 -> Wave 2 `H6` Loop (`H2` -> `H6_rlcd_noul_epistemic_guard`)**:
   - `H2_factorized_noul_graph`'s raw unshifted Noisy-OR lowered OOD accuracy (`75.0%`), **but** its orthogonal-`Noul` graph-inconsistency signal achieved `0.877` OOD Error-Detection AUROC (`0.813` epistemic-only).
   - Iteration-2 **`H6_rlcd_noul_epistemic_guard`** decouples decision posteriors (`H1`) from the epistemic guard (`0.85 * ep_noul + 0.15 * ep_dist`, `lambda_ep = 0.40`, calibrated strictly on Val `136`).
   - Result: `H6` preserves `H1`'s top accuracy and proper-scoring calibration (**`98.7%`** Held-Out BinAcc, **`88.3%`** OOD BinAcc, **`0.1002`** OOD Brier2, **`90.7%`** OOD Acc@90%), slashes `H1`'s OOD High-Confidence Error Rate on Wrong from **`71.4%` -> `42.9%` (`-28.5 pp`)**, raises OOD `ACT_AUTO` accuracy to **`92.5%`** (vs `90.7%` for `H1` and `88.6%` for `H5`) and Held-Out `ACT_AUTO` accuracy to **`99.3%`**, and runs `~22%` faster than `H5` (`~0.89 ms` vs `~1.14 ms` P50).
   - It also surfaces an important methodological insight (**Error-Set Selection Effect**): `H2`'s `0.877` AUROC was measured over `15` errors (including `8` easier Noisy-OR shifts), whereas `H1`/`H6`'s `7` remaining OOD errors are dominated by `code_block_freshness` (`0/4`), pointing directly to future Hypothesis `H7`.
3. **Breaking the Whole-Query Privacy+Freshness Wall (`SubQueryCoGenEngine`)**:
   On our new 24-prompt `datasets/mixed_private_freshness.jsonl` benchmark (`18` mixed PII+live-fact prompts + `6` private-only controls, `0` leakage vs all 4 existing datasets, real `router_core.pii.PiiDetector` triggers on `24/24`):
   - `whole_query_strict_local`: `100%` privacy, `0%` mixed freshness, **`25.0%`** joint pass (`6/24` controls only).
   - `whole_query_allow_cloud`: `0%` privacy (`24` PII leaks), `100%` freshness, **`0.0%`** joint pass.
   - `whole_query_redact_then_cloud`: masks structured regex PII, but still uploads `100%` of surrounding private prose on mixed prompts (**`25.0%`** full-privacy joint pass, `6.1%` token reduction).
   - **`subquery_split_cogen` (ours)**: **`100.0%`** zero-leak privacy (`0` PII leaks, enforced by a Hard Zero-Leak Post-Extraction Gate), **`100.0%`** public-fact recall (`18/18`), **`100.0%`** private-only control retention (`0%` false splits), **`100.0%`** joint pass (`24/24`), and **`73.3%`** mean outbound token bandwidth reduction on mixed queries.

---

## Directory Layout

```text
research_lab/
├── README.md                              # This overview
├── pyproject.toml                         # Standalone lab package metadata
├── datasets/
│   └── mixed_private_freshness.jsonl      # 24-prompt Whole-Query Impossibility benchmark
├── ledger/
│   └── experiments.jsonl                  # SHA-256-fingerprinted append-only experiment ledger
├── results/
│   ├── discovery_metrics.json             # Complete [MEASURED] metrics across all splits & strategies
│   ├── discovery_report.md                # Full scientific discovery notebook & verdicts
│   ├── discovery_dashboard.png            # 4-panel Matplotlib dashboard (160 DPI)
│   └── discovery_dashboard.svg            # Vector version of the 4-panel dashboard
├── src/system_one_lab/
│   ├── protocol.py                        # Choice / Noul / Score + 3-lane DecisionLane contract
│   ├── metrics.py                         # Strictly proper scoring, ECE/ACE, AURC, AUROC, HC-Err
│   ├── hypotheses.py                      # Wave 1 hypotheses H0-H5 (zero-leakage AST-guarded)
│   ├── subquery_split.py                  # SubQueryCoGenEngine + Hard Zero-Leak Gate + evaluator
│   ├── external_connectors.py             # Real httpx clients: Jev, Cloudflare Clef, MS Decision-1
│   └── experiment_runner.py               # Iteration-2 H6, ledger writer, report & 4-panel dashboard
└── tests/
    ├── test_system_one_core.py            # Wave 1 protocol, math, gradient & zero-leakage tests
    └── test_subquery_and_connectors.py    # Wave 2 dataset, subquery, respx connectors & repro tests
```

---

## Quickstart Commands

Run from the repository root using the project `.venv`:

```bash
# 1. Reproduce all 8 hypotheses (H0-H6), Sub-Query Co-Gen benchmark, ledger, report & dashboard
.venv/bin/python -m system_one_lab.experiment_runner

# Optional: append a timestamped entry to research_lab/ledger/experiments.jsonl for new sweeps
.venv/bin/python -m system_one_lab.experiment_runner --append

# 2. Run the full test suite (Wave 1 + Wave 2, 100% offline via respx)
.venv/bin/pytest research_lab/tests -v

# 3. Static verification (lint + strict typing)
.venv/bin/ruff check research_lab/src research_lab/tests
.venv/bin/mypy research_lab/src
```

---

## Extending the Lab

### Adding Hypothesis `H7`
1. Implement `SystemOneModel` (`decide(prompt: str) -> SystemOneDecision` and `decide_batch(prompts)`).
2. Fit and calibrate exclusively on `load_train_val_split()` (`router_train_val.jsonl`, 544/136) — never import or inspect evaluation datasets inside training/calibration code.
3. Add `H7` to `build_wave2_hypotheses()` (or a custom evaluation script) and run with `--append` to record a fingerprinted entry in `research_lab/ledger/experiments.jsonl`.

### Plugging In Live External System-One APIs (`Jev` / `Clef` / `Microsoft Decision-1`)
All three adapters implement `SystemOneModel` and fail fast with `SystemOneUnconfiguredError` when API keys are unset (zero fake answers):

```python
from system_one_lab import (
    CloudflareClefClient,
    JevSystemOneClient,
    MicrosoftDecisionClient,
    evaluate_system_one_model,
)

# Set JEV_API_KEY, or CLOUDFLARE_API_TOKEN + CLOUDFLARE_ACCOUNT_ID,
# or MS_DECISION_API_KEY / OPENROUTER_API_KEY:
with JevSystemOneClient() as jev:
    decision = jev.decide("What is today's European Central Bank deposit facility rate?")
    print(decision.predicted_class, decision.p_cloud, decision.lane)
```
