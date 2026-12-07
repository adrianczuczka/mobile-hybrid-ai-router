"""Unit, zero-leakage, AST isolation, and reproducibility tests for v2 optimization evals (F27)."""

from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from router_core.features import DENSE_FEATURE_NAMES, extract_dense_features
from router_evals.benchmark import v2_optimizations_eval as v2_eval_mod
from router_evals.benchmark.v2_optimizations_eval import (
    DEFAULT_OOD_DATASET_PATH,
    DEFAULT_OUTPUT_DIR,
    check_cross_dataset_leakage,
    load_ood_stress_dataset,
    run_v2_optimizations_eval,
)
from router_evals.dataset import (
    CANONICAL_CLASSES,
    DEFAULT_BENCHMARK_PATH,
    DEFAULT_TRAIN_VAL_PATH,
    load_benchmark_dataset,
    load_train_val_dataset,
    max_intra_dataset_jaccard,
    normalize_for_leakage,
)


def test_ood_paraphrase_stress_dataset_schema_balance_and_zero_leakage() -> None:
    """Verify OOD dataset has 60 balanced 15x4 prompts, zero dupes, cue purity & zero leakage."""
    ood_records = load_ood_stress_dataset(DEFAULT_OOD_DATASET_PATH)
    assert len(ood_records) == 60

    # Exact sequential IDs and 15x4 class balance
    assert [r.id for r in ood_records] == [f"ood_{i:03d}" for i in range(1, 61)]
    class_counts = Counter(r.intent_class for r in ood_records)
    assert set(class_counts.keys()) == set(CANONICAL_CLASSES)
    for cls_name in CANONICAL_CLASSES:
        assert class_counts[cls_name] == 15, f"{cls_name} has {class_counts[cls_name]} != 15"

    # Stress subcategory coverage
    cat_counts = Counter(r.category for r in ood_records)
    assert cat_counts["code_block_freshness"] >= 3
    assert cat_counts["code_block_research"] >= 3
    assert cat_counts["quoted_cue_local_transform"] >= 3
    assert cat_counts["homonym_trap_static_qa"] >= 3

    # Cue-word purity on zero-keyword stress classes
    idx = {name: i for i, name in enumerate(DENSE_FEATURE_NAMES)}
    for rec in ood_records:
        df = extract_dense_features(rec.prompt)
        if rec.intent_class == "CLOUD_FRESHNESS":
            assert df[idx["temporal_recency_cue_count"]] == 0.0, f"Cue leak in {rec.id}"
            assert df[idx["recent_year_count"]] == 0.0, f"Year leak in {rec.id}"
        elif rec.intent_class == "CLOUD_COMPLEX_RESEARCH":
            assert df[idx["comparative_research_cue_count"]] == 0.0, f"Research cue leak in {rec.id}"
            assert df[idx["citation_web_cue_count"]] == 0.0, f"Citation cue leak in {rec.id}"
        elif rec.intent_class == "LOCAL_TRANSFORM":
            assert df[idx["local_transform_prefix"]] == 0.0, f"Prefix leak in {rec.id}"

    # Zero internal duplicates & intra-dataset max Jaccard < 0.50
    norms = [normalize_for_leakage(r.prompt) for r in ood_records]
    assert len(set(norms)) == len(ood_records)
    intra_max, intra_pair = max_intra_dataset_jaccard([(r.id, r.prompt) for r in ood_records])
    assert intra_max < 0.50, f"Intra-OOD Jaccard {intra_max:.4f} on {intra_pair}"

    # Zero leakage against BOTH router_train_val.jsonl AND benchmark_prompts.jsonl
    train_records = load_train_val_dataset(DEFAULT_TRAIN_VAL_PATH)
    bench_records = load_benchmark_dataset(DEFAULT_BENCHMARK_PATH)

    rep_tv = check_cross_dataset_leakage(
        [(r.id, r.prompt) for r in train_records],
        [(r.id, r.prompt) for r in ood_records],
        max_jaccard_threshold=0.50,
    )
    assert rep_tv["exact_overlaps"] == 0
    assert rep_tv["token_seq_overlaps"] == 0
    assert rep_tv["violations_above_threshold"] == 0
    assert rep_tv["max_trigram_jaccard"] < 0.50
    assert rep_tv["passed"] is True

    rep_bm = check_cross_dataset_leakage(
        [(r.id, r.prompt) for r in bench_records],
        [(r.id, r.prompt) for r in ood_records],
        max_jaccard_threshold=0.50,
    )
    assert rep_bm["exact_overlaps"] == 0
    assert rep_bm["token_seq_overlaps"] == 0
    assert rep_bm["violations_above_threshold"] == 0
    assert rep_bm["max_trigram_jaccard"] < 0.50
    assert rep_bm["passed"] is True


def test_v2_eval_ablation_and_conformal_ast_zero_leakage_guard() -> None:
    """Static AST guard ensuring training/calibration helpers NEVER touch benchmark or OOD data."""
    source_path = Path(v2_eval_mod.__file__).resolve()
    source_text = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source_text, filename=str(source_path))

    isolated_funcs = {
        "_fit_ablation_models",
        "_select_logreg_c_cv",
        "_calibrate_split_conformal_thresholds",
    }
    forbidden_substrings = (
        "benchmark",
        "bench_",
        "ood_paraphrase",
        "ood_records",
        "ood_prompts",
        "y_ood",
        "y_bench",
        "load_benchmark",
        "load_ood",
    )

    found_funcs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in isolated_funcs:
            found_funcs.add(node.name)
            for child in ast.walk(node):
                if isinstance(child, ast.Name):
                    low = child.id.lower()
                    for bad in forbidden_substrings:
                        assert bad not in low, (
                            f"Forbidden test/OOD reference {child.id!r} inside {node.name}"
                        )
                elif isinstance(child, ast.Attribute):
                    low = child.attr.lower()
                    for bad in forbidden_substrings:
                        assert bad not in low, (
                            f"Forbidden test/OOD attribute {child.attr!r} inside {node.name}"
                        )
                elif isinstance(child, ast.Constant) and isinstance(child.value, str):
                    low = child.value.lower()
                    for bad in forbidden_substrings:
                        assert bad not in low, (
                            f"Forbidden test/OOD constant {child.value!r} inside {node.name}"
                        )

    assert found_funcs == isolated_funcs, f"Missing guarded functions: {isolated_funcs - found_funcs}"

    # Verify run_v2_optimizations_eval invokes _fit_ablation_models & conformal strictly on train/val
    fit_calls: list[ast.Call] = []
    conf_calls: list[ast.Call] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "_fit_ablation_models":
                fit_calls.append(node)
            elif node.func.id == "_calibrate_split_conformal_thresholds":
                conf_calls.append(node)

    assert len(fit_calls) == 1
    fit_arg_names = [a.id for a in fit_calls[0].args if isinstance(a, ast.Name)]
    assert fit_arg_names == ["train_prompts", "y_train", "val_prompts", "y_val"]

    assert len(conf_calls) == 1
    conf_arg_names = [a.id for a in conf_calls[0].args if isinstance(a, ast.Name)]
    assert conf_arg_names == ["val_p_cloud", "y_val"]


def _assert_nested_approx_equal(actual: Any, expected: Any, *, path: str = "root") -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"Type mismatch at {path}"
        assert set(actual.keys()) == set(expected.keys()), f"Key mismatch at {path}"
        for key in expected:
            if key == "live_python_microbenchmarks":
                continue
            _assert_nested_approx_equal(actual[key], expected[key], path=f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list), f"List mismatch at {path}"
        assert len(actual) == len(expected), f"Length mismatch at {path}"
        for idx, (a_item, e_item) in enumerate(zip(actual, expected, strict=True)):
            _assert_nested_approx_equal(a_item, e_item, path=f"{path}[{idx}]")
    elif isinstance(expected, float):
        assert isinstance(actual, (int, float)), f"Float mismatch at {path}"
        assert float(actual) == pytest.approx(expected, abs=1e-12), f"Value mismatch at {path}"
    else:
        assert actual == expected, f"Value mismatch at {path}: {actual!r} != {expected!r}"


def test_v2_optimizations_eval_end_to_end_reproducibility_and_provenance(tmp_path: Path) -> None:
    """Run v2_optimizations_eval end-to-end into tmp_path and verify artifacts & reproducibility."""
    metrics = run_v2_optimizations_eval(output_dir=tmp_path)

    for fname in (
        "v2_optimization_metrics.json",
        "v2_optimization_report.md",
        "v2_pareto_comparison.svg",
        "v2_pareto_comparison.png",
    ):
        fpath = tmp_path / fname
        assert fpath.is_file() and fpath.stat().st_size > 200, f"Missing or empty {fname}"

    # Verify SVG/PNG validity and provenance markers
    svg_text = (tmp_path / "v2_pareto_comparison.svg").read_text(encoding="utf-8")
    assert "<svg" in svg_text
    assert "MEASURED" in svg_text.upper()
    assert "MODELED FROM PROFILE" in svg_text.upper()
    assert (tmp_path / "v2_pareto_comparison.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    # Verify Markdown provenance & cleanliness
    md_text = (tmp_path / "v2_optimization_report.md").read_text(encoding="utf-8")
    assert "[MEASURED]" in md_text
    assert "[MODELED FROM PROFILE]" in md_text
    for bad_marker in ("TODO", "TBD", "FIXME", "XXX"):
        assert bad_marker not in md_text

    # Verify all 4 concrete analyses are populated accurately
    assert metrics["datasets"]["leakage_vs_train_val"]["passed"] is True
    assert metrics["datasets"]["leakage_vs_benchmark"]["passed"] is True

    pareto_gpu = metrics["pareto_analysis"]["healthy_gpu"]
    assert len(pareto_gpu["v1_static_tau_sweep"]) == 19
    assert len(pareto_gpu["v2_utility_lambda_sweep_early_abort_on"]) == 13
    assert len(pareto_gpu["v2_utility_lambda_sweep_early_abort_off"]) == 13
    assert set(metrics["pareto_analysis"]["device_profile_matrix"].keys()) == {
        "healthy_gpu",
        "healthy_cpu",
        "moderate_thermal_gpu",
        "low_battery_unplugged_gpu",
        "poor_metered_cellular_gpu",
    }

    # F24 direct-LLM savings > 90% on offloaded flagship local queries
    gpu_unit = metrics["f24_cloud_direct_savings"]["unit_economics_per_offloaded_local_query"][
        "pixel9pro_gpu_flash_tavily"
    ]
    assert gpu_unit["cost_saved_pct"] > 90.0
    assert gpu_unit["ttft_saved_ms"] > 800.0

    # Split conformal monotonicity: tighter alpha=0.02 yields <= threshold vs alpha=0.05
    conf = metrics["conformal_risk_control"]
    assert conf["alpha_0.02"]["calibrated_tau"] <= conf["alpha_0.05"]["calibrated_tau"] + 1e-12
    assert conf["alpha_0.05"]["calibrated_tau"] <= 0.50

    # F25 early-abort savings & positive live microbenchmarks
    f25 = metrics["f25_early_abort_and_microbenchmarks"]
    assert len(f25["early_abort_savings"]) == 6
    for row in f25["early_abort_savings"]:
        assert row["modeled_latency_saved_pct"] > 50.0
        assert row["modeled_decode_tokens_saved_pct"] > 50.0
    mb = f25["live_python_microbenchmarks"]
    assert mb["v1_route_p50_ms"] > 0.0
    assert mb["v2_route_with_utility_p50_ms"] > 0.0
    assert mb["streaming_on_chunk_p50_us"] > 0.0

    # OOD ablation covers all 7 architectures across all 3 splits
    expected_models = {
        "heuristic_baseline",
        "v1_production_logreg",
        "tfidf_only_logreg",
        "clipped_norm_balanced_logreg",
        "lsa64_dense_logreg",
        "lsa64_dense_mlp32",
        "lsa64_prototype_cosine",
    }
    assert set(metrics["ood_ablation"]["models"].keys()) == expected_models
    for m_stats in metrics["ood_ablation"]["models"].values():
        assert set(m_stats.keys()) >= {"val_136", "benchmark_150", "ood_60"}

    # Verify deterministic equality against committed evals/results/v2_optimization_metrics.json
    committed_json_path = DEFAULT_OUTPUT_DIR / "v2_optimization_metrics.json"
    assert committed_json_path.is_file(), "Committed v2_optimization_metrics.json must exist."
    committed = json.loads(committed_json_path.read_text(encoding="utf-8"))
    fresh = json.loads((tmp_path / "v2_optimization_metrics.json").read_text(encoding="utf-8"))
    _assert_nested_approx_equal(fresh, committed)
