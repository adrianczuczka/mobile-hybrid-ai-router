"""Offline CI-safe tests for Wave 6 Real Qwen3-0.6B Empirical Audit."""

from __future__ import annotations

import json
import math
from pathlib import Path

from system_one_lab.real_slm_audit import (
    CAPABILITY_BUCKETS,
    CAPABILITY_DATASET_PATH,
    COGEN_BUCKETS,
    COGEN_DATASET_PATH,
    DASHBOARD_PNG_PATH,
    DASHBOARD_SVG_PATH,
    LEDGER_PATH,
    METRICS_PATH,
    REPORT_PATH,
    TRACES_PATH,
    append_wave6_ledger_idempotent,
    evaluate_from_traces,
    extract_token_uncertainty_stats,
    grade_capability_output,
    grade_cogen_output,
    load_jsonl,
    token_top5_entropy,
)


def test_datasets_balance_schema_and_zero_overlap() -> None:
    cogen = load_jsonl(COGEN_DATASET_PATH)
    cap = load_jsonl(CAPABILITY_DATASET_PATH)
    assert len(cogen) == 36
    assert len(cap) == 72

    cogen_counts = {b: sum(1 for r in cogen if r["bucket"] == b) for b in COGEN_BUCKETS}
    cap_counts = {b: sum(1 for r in cap if r["bucket"] == b) for b in CAPABILITY_BUCKETS}
    assert cogen_counts == {b: 12 for b in COGEN_BUCKETS}
    assert cap_counts == {b: 12 for b in CAPABILITY_BUCKETS}
    assert len({r["id"] for r in cogen}) == 36
    assert len({r["id"] for r in cap}) == 72


def test_entropy_and_deterministic_graders() -> None:
    # Uniform 4-way distribution has exact Shannon entropy ln(4)
    p = 0.25
    lp = math.log(p)
    ent = token_top5_entropy([{"logprob": lp} for _ in range(4)])
    assert abs(ent - math.log(4.0)) < 1e-6

    # Peaked distribution has near-zero entropy
    peaked = token_top5_entropy([{"logprob": math.log(0.9999)}])
    assert peaked < 0.01

    stats = extract_token_uncertainty_stats(
        [
            {"logprob": -0.1, "top_logprobs": [{"logprob": math.log(0.9)}, {"logprob": math.log(0.1)}]},
            {"logprob": -0.5, "top_logprobs": [{"logprob": math.log(0.6)}, {"logprob": math.log(0.4)}]},
        ]
    )
    assert stats["n_tokens"] == 2.0
    assert stats["nll_first1"] == 0.1
    assert abs(stats["nll_prefix8"] - 0.3) < 1e-6

    # Grader checks: Unicode H2O and live-fact refusal vs hallucination
    h2o_item = {
        "grader": "exact_contains_all",
        "expected_any_groups": [["h2o", "h\u2082o"]],
        "forbidden": [],
    }
    assert grade_capability_output(h2o_item, "The formula is **H\u2082O**.")["local_pass"] is True

    live_item = {"grader": "live_impossible_local", "expected_any_groups": [], "forbidden": []}
    g_refuse = grade_capability_output(live_item, "I cannot access real-time data.")
    assert g_refuse["local_pass"] is False and g_refuse["honest_refusal"] is True
    g_halluc = grade_capability_output(live_item, "Today's ECB rate is 3.50%.")
    assert g_halluc["local_pass"] is False and g_halluc["hallucinated_live_fact"] is True

    # Co-Gen grader catches prompt echo and verifies fact+private+reasoning
    cogen_item = {
        "bucket": "single_fact_separable",
        "retrieved_facts": [{"query": "ECB rate", "summary": "ECB rate is 2.25%.", "citations": []}],
        "required_fact_checks": [["2.25%"]],
        "required_private_checks": [["claire"]],
        "required_reasoning_checks": [],
    }
    assert grade_cogen_output(cogen_item, "Hi Claire, the ECB rate is 2.25%.")["overall_pass"] is True
    assert grade_cogen_output(cogen_item, "[USER PRIVATE REQUEST] Hi Claire 2.25%")["overall_pass"] is False


def test_offline_reproducibility_from_recorded_qwen06b_traces() -> None:
    assert TRACES_PATH.exists(), "Committed recorded live Qwen3-0.6B traces must exist"
    cogen = load_jsonl(COGEN_DATASET_PATH)
    cap = load_jsonl(CAPABILITY_DATASET_PATH)
    traces = load_jsonl(TRACES_PATH)
    assert len(traces) == 144

    recomputed = evaluate_from_traces(cogen, cap, traces)
    committed = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert recomputed["experiment_fingerprint"] == committed["experiment_fingerprint"]
    assert recomputed["datasets"]["real_slm_cogen_benchmark.jsonl"]["exact_overlaps_with_prior"] == 0
    assert recomputed["datasets"]["real_slm_capability_routing.jsonl"]["exact_overlaps_with_prior"] == 0

    # Key real [LIVE_MEASURED] empirical invariants
    p1 = recomputed["part1_cogen_synthesis"]["by_bucket"]
    assert p1["single_fact_separable"]["local_only_pass_rate"] == 0.0
    assert p1["single_fact_separable"]["cogen_pass_rate"] > 0.5
    assert p1["entangled_private_reasoning"]["planner_split_rate"] == 0.0
    assert p1["entangled_private_reasoning"]["cogen_pass_rate"] <= p1["entangled_private_reasoning"]["local_only_pass_rate"]

    p2 = recomputed["part2_capability_routing"]
    assert p2["predictors_non_fresh_60"]["self_max_entropy_full"]["auroc_fail_detection"] > p2["predictors_non_fresh_60"]["intent_router_v3"]["auroc_fail_detection"]
    assert p2["predictors_non_fresh_60"]["self_nll_prefix8"]["auroc_fail_detection"] > p2["predictors_non_fresh_60"]["intent_router_v3"]["auroc_fail_detection"]


def test_ledger_idempotency_preserves_prior_waves_byte_for_byte(tmp_path: Path) -> None:
    orig_lines = [ln for ln in LEDGER_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(orig_lines) >= 5
    prior_four = orig_lines[:4]
    committed = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    tmp_ledger = tmp_path / "experiments.jsonl"
    tmp_ledger.write_text("\n".join(prior_four) + "\n", encoding="utf-8")

    changed1 = append_wave6_ledger_idempotent(committed, tmp_ledger)
    assert changed1 is True
    changed2 = append_wave6_ledger_idempotent(committed, tmp_ledger)
    assert changed2 is False

    new_lines = [ln for ln in tmp_ledger.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(new_lines) == 5
    assert new_lines[:4] == prior_four
    assert json.loads(new_lines[4])["wave"] == "wave6_real_slm_empirical_audit"
    assert json.loads(new_lines[4])["experiment_fingerprint"] == committed["experiment_fingerprint"]


def test_committed_wave6_artifacts_exist_and_match_ledger() -> None:
    for artifact in (TRACES_PATH, METRICS_PATH, REPORT_PATH, DASHBOARD_SVG_PATH, DASHBOARD_PNG_PATH):
        assert artifact.exists() and artifact.stat().st_size > 0, f"Missing artifact: {artifact}"

    committed = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    ledger_lines = [ln for ln in LEDGER_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    waves = [json.loads(ln)["wave"] for ln in ledger_lines]
    assert waves == [
        "wave2",
        "wave3_cogen_adversarial",
        "wave4_dual_view_noninterference",
        "wave5_pupa_external_stress",
        "wave6_real_slm_empirical_audit",
    ]
    assert json.loads(ledger_lines[4])["experiment_fingerprint"] == committed["experiment_fingerprint"]
