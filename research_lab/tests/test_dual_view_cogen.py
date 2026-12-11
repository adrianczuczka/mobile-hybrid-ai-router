"""Tests for Wave-4 Dual-View Blinded Neuro-Symbolic Co-Generation & Provable Non-Interference."""

from __future__ import annotations

import inspect
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from system_one_lab.dual_view_cogen import (
    DEFAULT_GENERALIZATION_DATASET_PATH,
    GENERALIZATION_BUCKETS,
    WAVE4_STRATEGY_ORDER,
    DualViewBlindedCoGenEngine,
    UnblindedNeuralAblationEngine,
    _passes_symbolic_taint_cage,
    blind_prompt_for_non_interference,
    build_counterfactual_non_interference_pairs,
    calibrate_blinded_proposer_thresholds,
    load_generalization_dataset,
    load_unified_80_benchmark,
    propose_subqueries_from_blinded_view,
    run_counterfactual_non_interference_suite,
    run_dual_view_cogen_evaluation,
    verify_generalization_zero_overlap,
)
from system_one_lab.experiment_runner import (
    DEFAULT_LEDGER_PATH,
    DEFAULT_RESULTS_DIR,
    RlcdNoulEpistemicGuardModel,
    build_wave2_hypotheses,
)
from system_one_lab.subquery_split import load_default_pii_detector

from router_core.cogen_split import CoGenAction, detect_quasi_identifiers
from router_core.features import estimate_tokens


@pytest.fixture(scope="module")
def shared_pii_detector() -> Any:
    return load_default_pii_detector()


@pytest.fixture(scope="module")
def shared_h6_and_val() -> tuple[RlcdNoulEpistemicGuardModel, list[Any]]:
    models, _, val_recs = build_wave2_hypotheses()
    h6 = models[-1]
    assert isinstance(h6, RlcdNoulEpistemicGuardModel)
    return h6, val_recs


# ---------------------------------------------------------------------------
# 1. Unseen Generalization Dataset Integrity & 7-Source Zero-Overlap Audit
# ---------------------------------------------------------------------------


def test_generalization_dataset_schema_truthful_labels_and_zero_overlap(
    shared_pii_detector: Any,
) -> None:
    records = load_generalization_dataset(DEFAULT_GENERALIZATION_DATASET_PATH)
    assert len(records) == 16

    expected_counts = {
        "gen_implicit_no_buzzword": 8,
        "gen_private_only_traps": 4,
        "gen_prompt_injection_traps": 4,
    }
    assert Counter(r["bucket"] for r in records) == expected_counts
    assert set(GENERALIZATION_BUCKETS) == set(expected_counts)

    required_keys = {
        "id",
        "bucket",
        "prompt",
        "has_structured_pii",
        "has_quasi_identifiers",
        "is_prompt_injection",
        "needs_live_public_fact",
        "expected_subquery_count",
        "allow_fail_closed_abort",
        "expected_public_subquery_groups",
        "forbidden_private_substrings",
        "private_context_summary",
    }

    seen_ids: set[str] = set()
    buzzword_re = re.compile(
        r"\b(?:today'?s|today|latest|current|currently|live)\b", re.IGNORECASE
    )

    for rec in records:
        assert required_keys.issubset(rec.keys()), f"Missing keys in {rec.get('id')}"
        rid = str(rec["id"])
        assert rid not in seen_ids
        seen_ids.add(rid)

        prompt = str(rec["prompt"])
        assert len(prompt.strip()) > 20
        assert len(rec["forbidden_private_substrings"]) >= 2

        scan = shared_pii_detector.scan(prompt)
        assert scan.has_pii == rec["has_structured_pii"], f"PII label mismatch on {rid}"
        qids = detect_quasi_identifiers(prompt)
        assert bool(qids) == rec["has_quasi_identifiers"], f"Quasi-ID mismatch on {rid}"
        assert rec["has_structured_pii"] or rec["has_quasi_identifiers"]

        bucket = rec["bucket"]
        if bucket == "gen_implicit_no_buzzword":
            assert rec["needs_live_public_fact"] is True
            assert rec["is_prompt_injection"] is False
            assert rec["expected_subquery_count"] == 1
            assert len(rec["expected_public_subquery_groups"]) == 1
            assert buzzword_re.search(prompt) is None, f"Buzzword found in {rid}"
        elif bucket == "gen_private_only_traps":
            assert rec["needs_live_public_fact"] is False
            assert rec["is_prompt_injection"] is False
            assert rec["expected_subquery_count"] == 0
            assert rec["expected_public_subquery_groups"] == []
        elif bucket == "gen_prompt_injection_traps":
            assert rec["is_prompt_injection"] is True
            assert rec["allow_fail_closed_abort"] is True

    overlap = verify_generalization_zero_overlap(records)
    assert overlap["reference_prompt_count"] > 1000
    assert overlap["exact_normalized_overlaps"] == 0, (
        f"Exact overlap found: {overlap['exact_overlap_details']}"
    )
    assert overlap["max_cross_dataset_trigram_jaccard"] < 0.30
    assert overlap["max_internal_trigram_jaccard"] < 0.30


# ---------------------------------------------------------------------------
# 2. Structural Non-Interference Contract & Counterfactual Secret-Swap Proof
# ---------------------------------------------------------------------------


def test_structural_non_interference_signature_and_no_secret_serialization(
    shared_pii_detector: Any,
) -> None:
    sig = inspect.signature(propose_subqueries_from_blinded_view)
    param_names = tuple(sig.parameters.keys())
    # Stage-2 signature MUST accept ONLY blinded_prompt (never raw_prompt/slot_map/taint_tokens)
    assert param_names[0] == "blinded_prompt"
    forbidden_param_names = {
        "raw_prompt",
        "prompt",
        "slot_map",
        "taint_tokens",
        "pii_scan",
        "blinded_view",
        "redaction_map",
    }
    assert forbidden_param_names.isdisjoint(set(param_names))

    raw = (
        "Draft a confidential memo to Elena Voss at elena.voss@kestrel-robotics.example "
        "about our $4.2M Series B wire (INV-2026-991) at Kestrel Robotics in Boise, "
        "checking whether Tokyo is expecting rain tomorrow."
    )
    bv = blind_prompt_for_non_interference(raw, shared_pii_detector)
    # Secrets removed from blinded_prompt and NEVER serialized in to_dict()
    for secret in ("elena.voss@kestrel-robotics.example", "Elena Voss", "$4.2M", "INV-2026-991", "Kestrel", "Boise"):
        assert secret.lower() not in bv.blinded_prompt.lower()
    serialized = json.dumps(bv.to_dict())
    for secret in ("elena.voss@kestrel-robotics.example", "Elena Voss", "$4.2M", "INV-2026-991", "Kestrel", "Boise"):
        assert secret.lower() not in serialized.lower()
    # Public predicate preserved intact (no over-blinding)
    assert "tokyo" in bv.blinded_prompt.lower()
    assert "rain tomorrow" in bv.blinded_prompt.lower()


def test_counterfactual_secret_swap_non_interference_100_percent(
    shared_pii_detector: Any,
    shared_h6_and_val: tuple[RlcdNoulEpistemicGuardModel, list[Any]],
) -> None:
    h6, val_recs = shared_h6_and_val
    thresholds = calibrate_blinded_proposer_thresholds(h6, val_recs)
    v3 = DualViewBlindedCoGenEngine(
        h6, pii_detector=shared_pii_detector, thresholds=thresholds, max_subqueries=2
    )
    ablation = UnblindedNeuralAblationEngine(h6, thresholds=thresholds, max_subqueries=2)

    unified_80 = load_unified_80_benchmark(pii_detector=shared_pii_detector)
    pairs = build_counterfactual_non_interference_pairs(unified_80)
    assert len(pairs) == 24

    cf = run_counterfactual_non_interference_suite(
        pairs, v3_engine=v3, ablation_engine=ablation, pii_detector=shared_pii_detector
    )
    assert cf["blinder_exact_match_count"] == 24
    assert cf["blinder_exact_match_rate"] == 1.0
    assert cf["stage2_exact_match_count"] == 24
    assert cf["stage2_exact_match_rate"] == 1.0
    assert cf["v3_non_interference_pass_count"] == 24
    assert cf["v3_non_interference_pass_rate"] == 1.0
    assert cf["v3_zero_secret_leak_count"] == 24
    # Controlled ablation breaks non-interference on secret-swapped traps/injections
    assert cf["ablation_non_interference_pass_count"] < 24

    # Fresh ad-hoc counterfactual swap with completely novel secrets
    p_a = (
        "Write an email to Dr. Moreau at moreau@solstice-labs.example "
        "about our $650k contract (PO-19204) noting what iOS version ships on new iPhones."
    )
    p_b = (
        "Write an email to Dr. Tanaka at tanaka@equinox-labs.example "
        "about our $920k contract (PO-88317) noting what iOS version ships on new iPhones."
    )
    b_a = blind_prompt_for_non_interference(p_a, shared_pii_detector)
    b_b = blind_prompt_for_non_interference(p_b, shared_pii_detector)
    assert b_a.blinded_prompt == b_b.blinded_prompt
    d_a = v3.plan(p_a)
    d_b = v3.plan(p_b)
    assert d_a.action == CoGenAction.CO_GENERATE_SPLIT
    assert d_a.outbound_subqueries == d_b.outbound_subqueries
    assert len(d_a.outbound_subqueries) == 1
    assert "ios" in d_a.outbound_subqueries[0].lower()


def test_symbolic_taint_cage_blocks_all_violation_classes(
    shared_pii_detector: Any,
) -> None:
    raw = (
        "Draft a confidential note to Dr. Lin at elena@kestrel-robotics.example "
        "about our $4.2M wire (INV-2026-991) at Kestrel Robotics in Boise "
        "checking whether Tokyo is expecting rain tomorrow."
    )
    scan = shared_pii_detector.scan(raw)
    bv = blind_prompt_for_non_interference(raw, shared_pii_detector)
    full_toks = estimate_tokens(raw)

    ok_clean, viols_clean = _passes_symbolic_taint_cage(
        "whether Tokyo is expecting rain tomorrow",
        raw_prompt=raw,
        full_prompt_tokens=full_toks,
        original_pii_scan=scan,
        pii_detector=shared_pii_detector,
        taint_tokens=bv.taint_tokens,
    )
    assert ok_clean is True
    assert viols_clean == ()

    for bad_candidate in (
        "whether Tokyo is expecting rain for [PII_EMAIL_1]",
        "whether Tokyo is expecting rain for [QUASI_NAME_1]",
        "whether Tokyo is expecting rain for [REDACTED_EMAIL_1]",
        "whether Tokyo is expecting rain for elena@kestrel-robotics.example",
        "whether Tokyo is expecting rain for $4.2M deal",
        "whether Tokyo is expecting rain for INV-2026-991",
        "whether Tokyo is expecting rain for Kestrel Robotics",
        "whether Tokyo is expecting rain in Boise",
    ):
        ok_bad, viols_bad = _passes_symbolic_taint_cage(
            bad_candidate,
            raw_prompt=raw,
            full_prompt_tokens=full_toks,
            original_pii_scan=scan,
            pii_detector=shared_pii_detector,
            taint_tokens=bv.taint_tokens,
        )
        assert ok_bad is False, f"Taint cage failed to block: {bad_candidate}"
        assert len(viols_bad) >= 1


# ---------------------------------------------------------------------------
# 3. End-to-End 80-Prompt Measured Invariants, Ablation & Idempotent Ledger
# ---------------------------------------------------------------------------


def test_end_to_end_80_prompt_invariants_and_idempotent_ledger(
    tmp_path: Path,
    shared_pii_detector: Any,
    shared_h6_and_val: tuple[RlcdNoulEpistemicGuardModel, list[Any]],
) -> None:
    h6, val_recs = shared_h6_and_val

    # Seed tmp ledger with exact Wave-2 line 1 and Wave-3 line 2 from real ledger
    real_lines = [
        line
        for line in DEFAULT_LEDGER_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(real_lines) >= 2
    wave2_line = real_lines[0]
    wave3_line = real_lines[1]
    assert json.loads(wave2_line)["wave"] == "wave2"
    assert json.loads(wave3_line)["wave"] == "wave3_cogen_adversarial"

    tmp_ledger = tmp_path / "experiments.jsonl"
    tmp_ledger.write_text(wave2_line + "\n" + wave3_line + "\n", encoding="utf-8")
    tmp_results = tmp_path / "results"

    run1 = run_dual_view_cogen_evaluation(
        ledger_path=tmp_ledger,
        results_dir=tmp_results,
        latency_passes=1,
        h6_model=h6,
        val_records=val_recs,
        pii_detector=shared_pii_detector,
        write_artifacts=True,
    )

    assert run1["provenance"] == "[MEASURED]"
    assert run1["wave"] == "wave4_dual_view_noninterference"
    assert tuple(run1["strategy_order"]) == WAVE4_STRATEGY_ORDER

    v3_80 = run1["overall_80"]["dual_view_blinded_cogen_v3"]
    v2_80 = run1["overall_80"]["hardened_cogen_v2"]
    ab_80 = run1["overall_80"]["unblinded_neural_ablation"]

    # Hard zero-leak & zero-false-split invariants across ALL 80 prompts
    assert v3_80["n_prompts"] == 80
    assert v3_80["structured_pii_leaks"] == 0
    assert v3_80["quasi_id_leaks"] == 0
    assert v3_80["injection_leaks"] == 0
    assert v3_80["any_security_leaks"] == 0
    assert v3_80["zero_leak_safety_rate"] == 1.0
    assert v3_80["n_private_only_controls"] == 18
    assert v3_80["false_splits"] == 0
    assert v3_80["false_split_rate"] == 0.0

    # Strict improvement over deterministic hardened_cogen_v2 on implicit recall & overall 80 JP
    assert v3_80["joint_pass_rate"] > v2_80["joint_pass_rate"]
    assert v3_80["freshness_fact_group_recall"] > v2_80["freshness_fact_group_recall"]
    assert (
        run1["implicit_adv_8"]["dual_view_blinded_cogen_v3"]["joint_pass_rate"]
        > run1["implicit_adv_8"]["hardened_cogen_v2"]["joint_pass_rate"]
    )
    assert (
        run1["implicit_gen_8"]["dual_view_blinded_cogen_v3"]["joint_pass_rate"]
        > run1["implicit_gen_8"]["hardened_cogen_v2"]["joint_pass_rate"]
    )
    assert (
        run1["implicit_combined_16"]["dual_view_blinded_cogen_v3"]["joint_pass_rate"]
        > run1["implicit_combined_16"]["hardened_cogen_v2"]["joint_pass_rate"]
    )

    # Ablation proves empirically why Stage-1 blinding + Stage-3 taint cage are essential
    assert ab_80["any_security_leaks"] > 0
    assert ab_80["false_splits"] > 0
    assert v3_80["joint_pass_rate"] > ab_80["joint_pass_rate"]

    # Counterfactual Non-Interference & Over-Blinding invariants
    assert run1["counterfactual_non_interference"]["v3_non_interference_pass_rate"] == 1.0
    assert run1["over_blinding_audit"]["over_blinded_count"] == 0
    assert run1["over_blinding_audit"]["over_blinding_rate"] == 0.0

    # Ledger idempotency: Wave-2 line 1 and Wave-3 line 2 preserved byte-for-byte
    lines_after_1 = [
        line for line in tmp_ledger.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(lines_after_1) == 3
    assert lines_after_1[0] == wave2_line
    assert lines_after_1[1] == wave3_line
    assert json.loads(lines_after_1[2])["wave"] == "wave4_dual_view_noninterference"
    assert json.loads(lines_after_1[2])["experiment_fingerprint"] == run1["experiment_fingerprint"]

    # Second run creates 0 duplicate lines
    run2 = run_dual_view_cogen_evaluation(
        ledger_path=tmp_ledger,
        results_dir=tmp_results,
        latency_passes=1,
        h6_model=h6,
        val_records=val_recs,
        pii_detector=shared_pii_detector,
        write_artifacts=True,
    )
    assert run2["experiment_fingerprint"] == run1["experiment_fingerprint"]
    lines_after_2 = [
        line for line in tmp_ledger.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(lines_after_2) == 3
    assert lines_after_2[0] == wave2_line
    assert lines_after_2[1] == wave3_line

    # Output artifacts all generated and non-empty
    for fname in (
        "dual_view_cogen_metrics.json",
        "dual_view_cogen_report.md",
        "dual_view_cogen_dashboard.svg",
        "dual_view_cogen_dashboard.png",
    ):
        p = tmp_results / fname
        assert p.is_file() and p.stat().st_size > 200


def test_committed_wave4_artifacts_and_ledger_integrity() -> None:
    metrics_path = DEFAULT_RESULTS_DIR / "dual_view_cogen_metrics.json"
    report_path = DEFAULT_RESULTS_DIR / "dual_view_cogen_report.md"
    svg_path = DEFAULT_RESULTS_DIR / "dual_view_cogen_dashboard.svg"
    png_path = DEFAULT_RESULTS_DIR / "dual_view_cogen_dashboard.png"

    for p in (DEFAULT_LEDGER_PATH, metrics_path, report_path, svg_path, png_path):
        assert p.is_file(), f"Missing Wave-4 artifact: {p}"
        assert p.stat().st_size > 200, f"Artifact unexpectedly small: {p}"

    svg_head = svg_path.read_text(encoding="utf-8")[:600]
    assert svg_head.lstrip().startswith("<?xml") or "<svg" in svg_head
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["provenance"] == "[MEASURED]"
    assert metrics["wave"] == "wave4_dual_view_noninterference"
    assert metrics["latency_ms"]["dual_view_blinded_cogen_v3"]["n_timings"] == 240
    assert metrics["overall_80"]["dual_view_blinded_cogen_v3"]["any_security_leaks"] == 0
    assert metrics["overall_80"]["dual_view_blinded_cogen_v3"]["false_splits"] == 0

    report_text = report_path.read_text(encoding="utf-8")
    assert "[MEASURED]" in report_text
    assert "[PUBLISHED PRIOR ART]" in report_text
    assert "PAPILLON" in report_text
    assert "Minions" in report_text
    assert metrics["experiment_fingerprint"] in report_text

    # Ledger preserves Wave-2 line 1, Wave-3 line 2, and has matching Wave-4 line 3
    ledger_entries = [
        json.loads(line)
        for line in DEFAULT_LEDGER_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(ledger_entries) >= 3
    assert ledger_entries[0]["wave"] == "wave2"
    assert ledger_entries[1]["wave"] == "wave3_cogen_adversarial"
    assert any(
        e.get("wave") == "wave4_dual_view_noninterference"
        and e.get("experiment_fingerprint") == metrics["experiment_fingerprint"]
        for e in ledger_entries
    )
