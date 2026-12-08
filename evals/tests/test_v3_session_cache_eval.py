"""Unit, zero-leakage, provenance, and reproducibility tests for v3 multi-turn session cache evals."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from router_core.engine import HybridRouterEngine
from router_core.session_router import detect_contextual_followup
from router_evals.benchmark.v3_session_cache_eval import (
    DEFAULT_MULTITURN_DATASET_PATH,
    DEFAULT_OOD_DATASET_PATH,
    DEFAULT_OUTPUT_DIR,
    VALID_ARCHETYPES,
    check_cross_dataset_leakage,
    load_multiturn_sessions,
    run_v3_session_cache_eval,
)
from router_evals.dataset import (
    DEFAULT_BENCHMARK_PATH,
    DEFAULT_TRAIN_VAL_PATH,
    load_benchmark_dataset,
    load_train_val_dataset,
    max_intra_dataset_jaccard,
    normalize_for_leakage,
)


def test_multiturn_sessions_dataset_schema_balance_pii_and_zero_leakage() -> None:
    """Verify 15 sessions (~75 turns) across 5 archetypes, PII/followup integrity & zero leakage."""
    sessions = load_multiturn_sessions(DEFAULT_MULTITURN_DATASET_PATH)
    assert len(sessions) == 15
    assert [s.session_id for s in sessions] == [f"mt_{i:02d}" for i in range(1, 16)]

    arch_counts = Counter(s.archetype for s in sessions)
    assert set(arch_counts.keys()) == set(VALID_ARCHETYPES)
    for arch in VALID_ARCHETYPES:
        assert arch_counts[arch] == 3, f"{arch} has {arch_counts[arch]} != 3 sessions"

    all_turns = [(t.turn_id, t.prompt) for s in sessions for t in s.turns]
    assert len(all_turns) == 75
    for s in sessions:
        assert 4 <= len(s.turns) <= 6

    # Verify PII labels and contextual follow-up labels against real router_core detectors
    engine = HybridRouterEngine.default()
    pii_turn_count = 0
    followup_turn_count = 0
    for s in sessions:
        for t in s.turns:
            scan = engine.scan_pii(t.prompt)
            if t.has_pii:
                pii_turn_count += 1
                assert scan.has_high_risk, f"{t.turn_id} expected high-risk PII"
            else:
                assert not scan.has_pii, f"{t.turn_id} unexpected PII: {scan.categories_detected}"
            assert detect_contextual_followup(t.prompt) is t.is_followup_expected, t.turn_id
            if t.is_followup_expected:
                followup_turn_count += 1
    assert pii_turn_count >= 6
    assert followup_turn_count >= 30

    # Zero duplicate prompts & intra-dataset max Jaccard < 0.50
    norms = [normalize_for_leakage(p) for _, p in all_turns]
    assert len(set(norms)) == len(all_turns)
    intra_max, intra_pair = max_intra_dataset_jaccard(all_turns)
    assert intra_max < 0.50, f"Intra-dataset Jaccard {intra_max:.4f} on {intra_pair}"

    # Strictly disjoint from router_train_val.jsonl, benchmark_prompts.jsonl & ood_paraphrase_stress.jsonl
    tv_items = [(r.id, r.prompt) for r in load_train_val_dataset(DEFAULT_TRAIN_VAL_PATH)]
    bm_items = [(r.id, r.prompt) for r in load_benchmark_dataset(DEFAULT_BENCHMARK_PATH)]
    ood_rows = [
        json.loads(line)
        for line in DEFAULT_OOD_DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ood_items = [(str(r["id"]), str(r["prompt"])) for r in ood_rows]

    for label, ref in (
        ("router_train_val", tv_items),
        ("benchmark_prompts", bm_items),
        ("ood_paraphrase_stress", ood_items),
    ):
        rep = check_cross_dataset_leakage(ref, all_turns, max_jaccard_threshold=0.50)
        assert rep["exact_overlaps"] == 0, label
        assert rep["token_seq_overlaps"] == 0, label
        assert rep["violations_above_threshold"] == 0, label
        assert rep["max_trigram_jaccard"] < 0.50, label
        assert rep["passed"] is True, label


def _assert_nested_equal_ignoring_timings(
    actual: Any, expected: Any, *, path: str = "root"
) -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"Type mismatch at {path}"
        assert set(actual.keys()) == set(expected.keys()), f"Key mismatch at {path}"
        for k in expected:
            if k == "live_python_microbenchmarks":
                continue
            _assert_nested_equal_ignoring_timings(actual[k], expected[k], path=f"{path}.{k}")
    elif isinstance(expected, list):
        assert isinstance(actual, list), f"List mismatch at {path}"
        assert len(actual) == len(expected), f"Length mismatch at {path}"
        for idx, (a_i, e_i) in enumerate(zip(actual, expected, strict=True)):
            _assert_nested_equal_ignoring_timings(a_i, e_i, path=f"{path}[{idx}]")
    elif isinstance(expected, float):
        assert isinstance(actual, (int, float)), f"Float mismatch at {path}"
        assert float(actual) == pytest.approx(expected, abs=1e-12), f"Value mismatch at {path}"
    else:
        assert actual == expected, f"Value mismatch at {path}: {actual!r} != {expected!r}"


def test_v3_session_cache_eval_end_to_end_provenance_and_reproducibility(
    tmp_path: Path,
) -> None:
    """Run v3_session_cache_eval end-to-end into tmp_path and verify artifacts & safety invariants."""
    metrics = run_v3_session_cache_eval(output_dir=tmp_path, latency_passes=2)

    json_path = tmp_path / "v3_session_cache_metrics.json"
    md_path = tmp_path / "v3_session_cache_report.md"
    assert json_path.is_file() and json_path.stat().st_size > 1000
    assert md_path.is_file() and md_path.stat().st_size > 1000

    md_text = md_path.read_text(encoding="utf-8")
    assert "[MEASURED]" in md_text
    assert "[MODELED FROM PROFILE]" in md_text
    for bad in ("TODO", "TBD", "FIXME", "XXX"):
        assert bad not in md_text

    # Zero leakage verified in metrics output
    ds = metrics["dataset"]
    assert ds["total_sessions"] == 15
    assert ds["total_turns"] == 75
    assert ds["leakage_vs_train_val"]["passed"] is True
    assert ds["leakage_vs_benchmark"]["passed"] is True
    assert ds["leakage_vs_ood"]["passed"] is True

    # Both cache profiles verified
    assert set(metrics["profiles"].keys()) == {
        "standard_openrouter_gemini",
        "anthropic_claude_ephemeral",
    }

    for pid, pdata in metrics["profiles"].items():
        routers = pdata["routers"]
        assert set(routers.keys()) == {"v1_policy", "v2_utility_balanced", "v3_session_balanced"}

        v1_m = routers["v1_policy"]["measured"]
        v2_m = routers["v2_utility_balanced"]["measured"]
        v3_m = routers["v3_session_balanced"]["measured"]
        v3_mod = routers["v3_session_balanced"]["modeled_from_profile"]

        # Hard zero-leakage safety across ALL routers
        for rname, rdata in routers.items():
            rm = rdata["measured"]
            assert rm["pii_cloud_leaks"] == 0, (pid, rname)
            assert rm["pii_cloud_prewarm_violations"] == 0, (pid, rname)
            assert rm["offline_cloud_leaks"] == 0, (pid, rname)
            assert rm["offline_cloud_prewarm_violations"] == 0, (pid, rname)

        # Clear standalone local tasks NEVER trapped on cloud
        assert v3_m["standalone_local_retention_pct"] == 100.0, pid

        # v3 substantially outperforms stateless v1 and v2 on continuity & bounces
        assert v3_m["followup_continuity_rate_pct"] > v2_m["followup_continuity_rate_pct"], pid
        assert v3_m["followup_continuity_rate_pct"] > v1_m["followup_continuity_rate_pct"], pid
        assert (
            v3_m["bad_cloud_to_local_or_cascade_bounces"]
            < v2_m["bad_cloud_to_local_or_cascade_bounces"]
        ), pid
        assert v3_m["ideal_target_accuracy_pct"] > v2_m["ideal_target_accuracy_pct"], pid

        # High KV cache hit rate & substantial modeled input cost savings
        assert v3_m["cache_hit_rate_on_eligible_pct"] >= 85.0, pid
        assert v3_mod["kv_cache_input_savings_pct"] >= 50.0, pid
        assert v3_mod["kv_cache_input_savings_usd"] > 0.0, pid

        # All 4 PrewarmHint states exercised across the benchmark
        assert set(v3_m["prewarm_hint_counts"].keys()) == {
            "NONE",
            "PREWARM_LOCAL_ENGINE",
            "PREWARM_CLOUD_TLS",
            "KEEP_CLOUD_CACHE_WARM",
        }, pid

    # Positive live Python latency measurements
    mb = metrics["live_python_microbenchmarks"]
    assert mb["provenance"] == "[MEASURED]"
    assert mb["v1_route_p50_ms"] > 0.0
    assert mb["v2_utility_p50_ms"] > 0.0
    assert mb["v3_session_p50_ms"] > 0.0

    # Committed artifacts in evals/results/ match fresh execution deterministically
    committed_json = DEFAULT_OUTPUT_DIR / "v3_session_cache_metrics.json"
    committed_md = DEFAULT_OUTPUT_DIR / "v3_session_cache_report.md"
    assert committed_json.is_file()
    assert committed_md.is_file()
    committed_metrics = json.loads(committed_json.read_text(encoding="utf-8"))
    _assert_nested_equal_ignoring_timings(metrics, committed_metrics)
