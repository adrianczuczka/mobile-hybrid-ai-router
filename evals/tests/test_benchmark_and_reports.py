"""Unit & integration tests for Mode 1 comparative benchmarks, Pareto sweep, and plots."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from router_evals.baselines import (
    route_always_cloud,
    route_always_local,
    route_heuristic_baseline,
)
from router_evals.benchmark.run_benchmarks import run_benchmark_suite


def test_baselines_basic_behavior() -> None:
    assert route_always_local("Compare 2026 chips").target == "LOCAL"
    assert route_always_cloud("Summarize this note").target == "CLOUD"
    assert route_heuristic_baseline("What are today's latest 2026 benchmarks?").target == "CLOUD"
    assert route_heuristic_baseline("Rewrite this sentence nicely.").target == "LOCAL"


def test_benchmark_suite_generates_all_artifacts_and_beats_heuristic(tmp_path: Path) -> None:
    metrics = run_benchmark_suite(output_dir=tmp_path, latency_repeats=1)

    for fname in (
        "router_eval_metrics.json",
        "router_eval_summary.md",
        "per_prompt_results.csv",
        "pareto_frontier.svg",
        "pareto_frontier.png",
        "routing_diagnostics.png",
    ):
        fpath = tmp_path / fname
        assert fpath.is_file() and fpath.stat().st_size > 100, f"Missing or empty {fname}"

    setups = metrics["setups"]
    hyb = setups["hybrid_ml_router"]
    heur = setups["heuristic_baseline"]
    loc = setups["always_local"]
    cld = setups["always_cloud"]

    assert hyb["routing_accuracy"] > heur["routing_accuracy"]
    assert hyb["routing_accuracy"] > loc["routing_accuracy"]
    assert loc["cost_per_1k_usd"] == pytest.approx(0.0, abs=1e-9)
    assert 0.0 < hyb["cost_per_1k_usd"] < cld["cost_per_1k_usd"]
    assert cld["cost_per_1k_usd"] == pytest.approx(
        cld["llm_cost_per_1k_usd"] + cld["search_cost_per_1k_usd"], abs=1e-6
    )
    assert 0.0 < metrics["router_latency_ms"]["p95_ms"] < 20.0

    # Threshold sweep monotonicity across [0.05, 0.95]
    sweep = metrics["threshold_sweep"]
    assert len(sweep) == 19
    assert sweep[0]["tau"] == pytest.approx(0.05)
    assert sweep[-1]["tau"] == pytest.approx(0.95)
    for prev_pt, cur_pt in zip(sweep, sweep[1:], strict=False):
        assert cur_pt["cloud_rate"] <= prev_pt["cloud_rate"] + 1e-9
        assert cur_pt["cost_per_1k_usd"] <= prev_pt["cost_per_1k_usd"] + 1e-9

    # Exact 150-row CSV reconciliation
    with (tmp_path / "per_prompt_results.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 150
    correct = sum(1 for r in rows if r["hybrid_final_target"] == r["expected_target_strict_local"])
    assert correct / 150.0 == pytest.approx(hyb["routing_accuracy"], abs=1e-9)

    # Mandatory provenance tags
    md_text = (tmp_path / "router_eval_summary.md").read_text(encoding="utf-8")
    raw_json = json.dumps(metrics)
    for tag in ("[MEASURED]", "[MODELED FROM PROFILE]"):
        assert tag in md_text
        assert tag in raw_json

    svg_text = (tmp_path / "pareto_frontier.svg").read_text(encoding="utf-8")
    assert "<svg" in svg_text and "MEASURED" in svg_text.upper()
    assert (tmp_path / "pareto_frontier.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert (tmp_path / "routing_diagnostics.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
