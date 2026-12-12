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

4. **Wave-3 Adversarial & Quasi-Identifier Co-Gen Stress Frontier (`hardened_cogen_v2` vs. `naive_v1` & Whole-Query, `N=64`)**:
   On our combined **64-prompt** suite (`24` Wave-2 `mixed_private_freshness.jsonl` + `40` novel `datasets/adversarial_cogen_stress.jsonl` across 5 buckets: `quasi_id_business_and_medical`, `multi_fact_dual_split`, `prompt_injection_exfiltration`, `implicit_no_buzzword_mixed`, `hard_private_only_traps`; `0` overlap across `1,037` reference prompts):
   - `whole_query_redact_then_cloud` (real `H6` + `PiiDetector`): **`43.8%`** zero-leak safety (`1` struct PII + `35` quasi-ID + `7` injection leaks), **`23.4%`** overall / **`22.5%`** adversarial Joint Pass.
   - `naive_v1_subquery_split` (Wave-2 prototype + `H6`): **`84.4%`** zero-leak safety (`10` quasi-ID + `3` injection leaks, `1/14` false split, `0/8` dual-fact split), **`62.5%`** overall / **`40.0%`** adversarial Joint Pass (`1.292 ms` P50).
   - **`hardened_cogen_v2` (`router_core.cogen_split.SubQueryCoGenPlanner`)**: **`100.0%`** zero-leak safety (`0` structured PII / `0` quasi-ID / `0` injection leaks), **`0.0%` (`0/14`)** false splits, **`100.0%` (`8/8`)** dual-fact decomposition, **`92.2%` (`59/64`)** overall / **`87.5%` (`35/40`)** adversarial Joint Pass (`+47.5 pp` over `naive_v1`), **`82.7%`** mean outbound token reduction (`75.3%` on live prompts), at **`0.926 ms` P50** (`1.563 ms` P95). Honestly reports **`37.5%` (`3/8`, `0` leaks)** conservative fail-closed recall on `implicit_no_buzzword_mixed`. See [`results/cogen_frontier_report.md`](results/cogen_frontier_report.md).
5. **Wave-4 Dual-View Blinded Neuro-Symbolic Co-Generation (`dual_view_blinded_cogen_v3`, `N=80` incl. 16 Unseen Holdout)**:
   Enforces structural **Information-Flow Non-Interference** (`I(S; Q | X_blind) = 0`) by running frozen `H6` (calibrated strictly on `Val-136`) **only** on a blinded view `x_blind` with zero access to raw secrets, followed by a 5-gate symbolic taint cage:
   - Implicit zero-buzzword recall jumps **`25.0%` (`4/16`) → `93.8%` (`15/16`, `0` leaks)** (including **`87.5%`** on the unseen 16-prompt `datasets/dual_view_generalization.jsonl` holdout).
   - Overall 80-prompt Joint Pass jumps **`85.0%` → `98.8%` (`79/80`)** with **`100.0%` zero-leak safety (`0` PII / `0` quasi-ID / `0` injection leaks, `0/18` false splits, `0/50` over-blinding)** and **`24/24` (`100.0%`) Counterfactual Secret-Swap Non-Interference** bit-for-bit proofs (`1.269 ms` P50) — vs. `87.5%` non-interference and `4` real leaks on `unblinded_neural_ablation`. See [`results/dual_view_cogen_report.md`](results/dual_view_cogen_report.md).
6. **Wave-5 External Real-World WildChat PUPA Stress Test & `< 1 ms` Open-Vocabulary Privacy Gate (`pupa_external_eval.py`, `N=652` Unseen `PUPA_New` + `BM150`)**:
   Evaluates zero-shot against the official MIT-licensed **PUPA** benchmark from **PAPILLON** (*NAACL 2025*, cached in gitignored `.cache/pupa/` — zero raw WildChat logs committed):
   - Exposes real-world **Open-Vocabulary Privacy Blindness**: `v1` regex misses **`96.15%`** of real PUPA PII units (`1,599/1,663`), and deterministic `v4` still leaks **`69.81%`** (`1,161/1,663`) because real users leak arbitrary names, schools, employers, and non-ASCII entities.
   - Our `< 1 ms` **`v6_open_vocab_balanced`** gate (fitted strictly on Presidio-stripped `PUPA_TNB` `n=225` + `Train-543`, threshold calibrated strictly on `Val-136`, zero Presidio-tag cheating `max |Δp| = 0.0`) slashes unseen `PUPA_New` PII-unit leakage to **`5.77%`** (**`94.23%`** unit protection, `0.9840` ROC-AUC, `0.9723` on length-matched short prompts `<= 400` chars) at just **`1.61%` (`1/62`)** unseen `BM150` public-cloud false-alarm rate (`0.564 ms` P50 gate latency) — and **`3.31%`** (`2.47%` with post-split re-scoring) in Strict mode. See [`results/pupa_external_report.md`](results/pupa_external_report.md).
7. **Wave-6 Real `Qwen3-0.6B-Q4_K_M` Empirical Co-Gen Synthesis & Capability Routing Audit (`real_slm_audit.py`, `144` `[LIVE_MEASURED]` Greedy Runs)**:
   Executes real `Qwen3-0.6B-Q4_K_M` via local `llama-server` (weights kept strictly in gitignored `.cache/slm_runtime/`, recorded traces in `results/real_slm_traces_qwen3_06b.jsonl` for offline reproducibility):
   - **Co-Gen Synthesis vs. Entanglement (`N=36`)**: Production `build_local_synthesis_prompt` lifts `0.6B` from **`0.0% → 66.7%`** (`8/12`, `100%` fact copy) on single-fact separable prompts and **`0.0% → 25.0%`** (`3/12`, `75%` math OK) on dual-fact/math prompts (exposing that `0.6B` drops private context on `11/24` when the fact block appears first), while on **entangled private reasoning** generic public tips *hurt* `0.6B` (**`50.0% → 41.7%`**, `-8.3 pp`) — validating `SubQueryCoGenPlanner`'s `12/12` abstention.
   - **Token Self-Uncertainty vs. Pre-Routing (`N=72`)**: `v3` intent routing suffered **`10/59` (`17.0%`) silent local failures** (`0.562` Non-Freshness AUROC), and a small-sample `N=60` text pre-router scored `0.506`. By contrast, `Qwen3-0.6B`'s **own token logprobs/entropy** generalized zero-shot: **`self_nll_prefix8` = `0.653`** (`0.792` All-72) and **peak full-answer entropy = `0.742`** (**`0.838`** All-72, **`91.7%`** local accuracy @ 50% coverage). See [`results/real_slm_audit_report.md`](results/real_slm_audit_report.md).

---

## Directory Layout

```text
research_lab/
├── README.md                                # This overview
├── pyproject.toml                           # Standalone lab package metadata
├── .cache/                                  # Gitignored local cache (PUPA CSVs, llama-server, GGUF weights — NEVER committed)
├── datasets/
│   ├── mixed_private_freshness.jsonl        # 24-prompt Whole-Query Impossibility benchmark
│   ├── adversarial_cogen_stress.jsonl       # 40-prompt 5-bucket Adversarial & Quasi-ID Stress suite
│   ├── dual_view_generalization.jsonl       # 16-prompt unseen holdout (8 implicit, 4 traps, 4 injections)
│   ├── real_slm_cogen_benchmark.jsonl       # 36-prompt Real SLM Co-Gen Synthesis & Entanglement benchmark
│   └── real_slm_capability_routing.jsonl    # 72-prompt Verifiable Real SLM Capability Routing benchmark
├── ledger/
│   └── experiments.jsonl                    # SHA-256-fingerprinted append-only ledger (Waves 2-6)
├── results/
│   ├── discovery_{metrics.json,report.md,dashboard.{png,svg}}       # Wave 1/2 (H0-H6 + Wave-2 Co-Gen)
│   ├── cogen_frontier_{metrics.json,report.md,dashboard.{png,svg}}  # Wave 3 (64-prompt Adversarial Co-Gen)
│   ├── dual_view_cogen_{metrics.json,report.md,dashboard.{png,svg}} # Wave 4 (80-prompt Non-Interference)
│   ├── pupa_external_{metrics.json,report.md,dashboard.{png,svg}}   # Wave 5 (652 PUPA_New + BM150)
│   ├── real_slm_traces_qwen3_06b.jsonl                              # Wave 6 (144 live Qwen3-0.6B raw traces + logprobs)
│   └── real_slm_audit_{metrics.json,report.md,dashboard.{png,svg}}  # Wave 6 (Real Qwen3-0.6B Empirical Audit)
├── src/system_one_lab/
│   ├── protocol.py                          # Choice / Noul / Score + 3-lane DecisionLane contract
│   ├── metrics.py                           # Strictly proper scoring, ECE/ACE, AURC, AUROC, HC-Err
│   ├── hypotheses.py                        # Wave 1 hypotheses H0-H5 (zero-leakage AST-guarded)
│   ├── subquery_split.py                    # Wave 2 baseline SubQueryCoGenEngine + evaluator
│   ├── adversarial_cogen_eval.py            # Wave 3 64-prompt 5-strategy adversarial auditor & plots
│   ├── dual_view_cogen.py                   # Wave 4 Dual-View Non-Interference Co-Gen + secret-swap suite
│   ├── pupa_external_eval.py                # Wave 5 Official PUPA external stress test & <1 ms Open-Vocab gate
│   ├── real_slm_audit.py                    # Wave 6 Real Qwen3-0.6B Co-Gen synthesis & token-entropy audit
│   ├── external_connectors.py               # Real httpx clients: Jev, Cloudflare Clef, MS Decision-1
│   └── experiment_runner.py                 # Iteration-2 H6, ledger writer, report & 4-panel dashboard
└── tests/
    ├── test_system_one_core.py              # Wave 1 protocol, math, gradient & zero-leakage tests
    ├── test_subquery_and_connectors.py      # Wave 2 dataset, subquery, respx connectors & repro tests
    ├── test_adversarial_cogen.py            # Wave 3 40-prompt adversarial dataset, auditor & ledger tests
    ├── test_dual_view_cogen.py              # Wave 4 Non-Interference, counterfactual secret-swap & taint tests
    ├── test_pupa_external.py                # Wave 5 offline CI-safe PUPA pipeline, anti-cheat & sanitization tests
    └── test_real_slm_audit.py               # Wave 6 offline CI-safe Qwen3-0.6B trace reproducibility & entropy tests
```

---

## Quickstart Commands

Run from the repository root using the project `.venv`:

```bash
# 1. Reproduce Wave 1/2 hypotheses (H0-H6), Wave-2 Co-Gen, ledger, report & dashboard
.venv/bin/python -m system_one_lab.experiment_runner

# 2. Reproduce Wave 3 64-prompt Adversarial Co-Gen Stress Eval, ledger append, report & dashboard
.venv/bin/python -m system_one_lab.adversarial_cogen_eval

# 3. Reproduce Wave 4 80-prompt Dual-View Blinded Non-Interference Co-Gen Eval & Counterfactual Proofs
.venv/bin/python -m system_one_lab.dual_view_cogen

# 4. Reproduce Wave 5 Official WildChat PUPA (652) + BM150 Open-Vocab Privacy Gate Eval
# (Pass --download on a fresh clone to fetch MIT-licensed PUPA CSVs into gitignored .cache/pupa/)
.venv/bin/python -m system_one_lab.pupa_external_eval

# 5. Reproduce Wave 6 Real Qwen3-0.6B Empirical Audit from 144 recorded traces (pass --run-live to re-run llama-server)
.venv/bin/python -m system_one_lab.real_slm_audit

# 6. Run the full test suite (Waves 1-6, 45 tests, 100% offline CI-safe)
.venv/bin/pytest research_lab/tests -v

# 7. Static verification (lint + strict typing)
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
