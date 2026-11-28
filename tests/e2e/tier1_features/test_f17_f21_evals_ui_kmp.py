"""Tier 1 Feature Coverage Tests: F17 (Datasets), F18 (Benchmarks/Pareto), F19 (Android Telemetry Import), F20 (Compose UI), F21 (Pure Kotlin JVM).

26 opaque-box happy-path contract tests:
- F17: 5 tests
- F18: 6 tests
- F19: 5 tests
- F20: 5 tests
- F21: 5 tests
"""

from __future__ import annotations

import collections
import csv
import json
import pathlib
import re
import struct
import time
import zipfile
from typing import Any

import pytest

from tests.e2e.harness import (
    EXPECTED_BENCHMARK_BUCKETS,
    ROUTER_CLASSES,
    AndroidSourceContractInspector,
    ApkInspector,
    EvalCliRunner,
    GradleRunner,
    KotlinRouterRunner,
    LiveBackendProcess,
    MockOpenAIServer,
    MockSearchAndSsrfServer,
    RouterCoreAdapter,
    compute_quantile,
    extract_eval_metric_float,
    extract_eval_router_p95_ms,
    extract_eval_setups_map,
    find_eval_setup,
    load_json,
    load_jsonl,
    oracle_normalize_prompt,
    oracle_word_trigram_jaccard,
    parse_junit_xml_dir,
    require_path,
    sha256_file,
    unwrap_golden_case,
    validate_png_file,
    validate_svg_file,
)


_extract_setups_map = extract_eval_setups_map
_find_setup = find_eval_setup
_metric_float = extract_eval_metric_float


def _extract_sweep(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("threshold_sweep", "pareto_sweep", "sweep"):
        val = metrics.get(key)
        if isinstance(val, list) and val:
            return [x for x in val if isinstance(x, dict)]
    raise AssertionError(f"Threshold sweep array missing in router_eval_metrics.json keys: {list(metrics.keys())}")


def _read_output_artifacts(path: pathlib.Path) -> tuple[str, list[pathlib.Path]]:
    """Read text from either a single output file (`--output`) or all files under `--output-dir`."""
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = sorted(p for p in path.rglob("*") if p.is_file())
    else:
        files = []
    combined = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in files)
    return combined, files


def _find_exact_key_values(obj: Any, target_keys: frozenset[str]) -> list[Any]:
    found: list[Any] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in target_keys:
                found.append(v)
            found.extend(_find_exact_key_values(v, target_keys))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_find_exact_key_values(item, target_keys))
    return found


def _parse_first_json_artifact(files: list[pathlib.Path], stdout: str) -> Any | None:
    json_files = [p for p in files if p.suffix.lower() == ".json"]
    for jf in json_files:
        try:
            return load_json(jf)
        except Exception:
            continue
    for f in files:
        txt = f.read_text(encoding="utf-8", errors="replace").strip()
        if txt.startswith(("{", "[")):
            try:
                return json.loads(txt)
            except Exception:
                continue
    s = stdout.strip()
    if s.startswith(("{", "[")):
        try:
            return json.loads(s)
        except Exception:
            pass
    return None


def _extract_structured_counts(parsed: Any) -> list[int]:
    vals = _find_exact_key_values(
        parsed,
        frozenset(
            {
                "count",
                "total_records",
                "record_count",
                "valid_records",
                "valid_count",
                "num_records",
                "n_records",
                "sample_count",
                "n",
                "total",
            }
        ),
    )
    return [v for v in vals if isinstance(v, int) and not isinstance(v, bool)]


def _extract_ttft_quantiles(parsed: Any) -> tuple[list[float], list[float]]:
    p50_vals: list[float] = []
    p95_vals: list[float] = []

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                kl = str(k).lower()
                if "ttft" in kl and isinstance(v, dict):
                    for sk, sv in v.items():
                        skl = str(sk).lower()
                        if isinstance(sv, (int, float)) and not isinstance(sv, bool):
                            if "p50" in skl or "median" in skl:
                                p50_vals.append(float(sv))
                            elif "p95" in skl:
                                p95_vals.append(float(sv))
                elif "ttft" in kl and isinstance(v, (int, float)) and not isinstance(v, bool):
                    if "p50" in kl or "median" in kl:
                        p50_vals.append(float(v))
                    elif "p95" in kl:
                        p95_vals.append(float(v))
                _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(parsed)
    return p50_vals, p95_vals


def _collect_schema_field_names(schema_obj: Any) -> tuple[set[str], set[str]]:
    req_names: set[str] = set()
    prop_names: set[str] = set()

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            req = obj.get("required")
            if isinstance(req, list):
                req_names.update(str(x) for x in req)
            props = obj.get("properties")
            if isinstance(props, dict):
                prop_names.update(str(k) for k in props.keys())
                for v in props.values():
                    _walk(v)
            for k, v in obj.items():
                if k not in ("required", "properties"):
                    _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(schema_obj)
    return req_names, prop_names


# =============================================================================
# Feature F17: Stratified 150-Prompt Eval Set + Disjoint Train/Val Set (5 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F17")
def test_f17_benchmark_dataset_has_exact_150_prompts_25_per_6_buckets(
    evals_dir: pathlib.Path,
) -> None:
    bench_path = require_path(
        evals_dir / "datasets" / "benchmark_prompts.jsonl",
        "F17",
        "evals/datasets/benchmark_prompts.jsonl",
    )
    rows = load_jsonl(bench_path)
    assert len(rows) == 150, f"Expected exactly 150 held-out prompts, got {len(rows)}"

    counts = collections.Counter(str(r.get("bucket") or r.get("stratum") or "") for r in rows)
    expected = {b: 25 for b in EXPECTED_BENCHMARK_BUCKETS}
    assert dict(counts) == expected, f"Bucket distribution mismatch: got {dict(counts)}, expected {expected}"

    ids = [str(r.get("id") or "").strip() for r in rows]
    assert all(ids) and len(set(ids)) == 150, "Benchmark prompt IDs must be 150 unique non-empty strings"
    for r in rows:
        prompt = str(r.get("prompt") or r.get("query") or r.get("text") or "").strip()
        assert prompt, f"Empty prompt in benchmark row {r}"
        label = str(
            r.get("expected_target") or r.get("expected_route") or r.get("expected_class") or r.get("label") or ""
        ).upper()
        assert label, f"Missing expected ground-truth route/class label in benchmark row {r}"


@pytest.mark.tier1
@pytest.mark.feature("F17")
def test_f17_train_val_dataset_exceeds_600_prompts_across_all_4_classes(
    evals_dir: pathlib.Path,
) -> None:
    train_path = require_path(
        evals_dir / "datasets" / "router_train_val.jsonl",
        "F17",
        "evals/datasets/router_train_val.jsonl",
    )
    bench_path = require_path(
        evals_dir / "datasets" / "benchmark_prompts.jsonl",
        "F17",
        "evals/datasets/benchmark_prompts.jsonl",
    )
    rows = load_jsonl(train_path)
    bench_rows = load_jsonl(bench_path)
    assert len(rows) >= 600, f"Expected >= 600 train/val prompts, got {len(rows)}"

    class_counts = collections.Counter(
        str(r.get("intent_class") or r.get("label") or r.get("class") or "").upper()
        for r in rows
    )
    assert set(class_counts.keys()) == set(ROUTER_CLASSES), (
        f"Expected exact 4 intent classes {ROUTER_CLASSES}, got {dict(class_counts)}"
    )
    for cls_name in ROUTER_CLASSES:
        assert class_counts[cls_name] >= 100, (
            f"Class {cls_name} has only {class_counts[cls_name]} samples (expected >= 100)"
        )

    train_ids = [str(r.get("id") or "").strip() for r in rows]
    bench_ids = {str(r.get("id") or "").strip() for r in bench_rows}
    assert all(train_ids) and len(set(train_ids)) == len(train_ids)
    assert not (set(train_ids) & bench_ids), "Train/val IDs must be disjoint from benchmark IDs"
    assert all(str(r.get("prompt") or r.get("query") or r.get("text") or "").strip() for r in rows)


@pytest.mark.tier1
@pytest.mark.feature("F17")
def test_f17_zero_exact_normalized_overlap_between_train_val_and_benchmark(
    evals_dir: pathlib.Path,
) -> None:
    train_rows = load_jsonl(
        require_path(evals_dir / "datasets" / "router_train_val.jsonl", "F17", "router_train_val.jsonl")
    )
    bench_rows = load_jsonl(
        require_path(evals_dir / "datasets" / "benchmark_prompts.jsonl", "F17", "benchmark_prompts.jsonl")
    )
    norm_train = {
        oracle_normalize_prompt(str(r.get("prompt") or r.get("query") or r.get("text") or ""))
        for r in train_rows
    }
    norm_bench = {
        oracle_normalize_prompt(str(r.get("prompt") or r.get("query") or r.get("text") or ""))
        for r in bench_rows
    }
    overlap = norm_train & norm_bench
    assert len(overlap) == 0, f"DATA LEAKAGE [F17]: {len(overlap)} exact normalized overlaps: {list(overlap)[:3]}"
    assert len(norm_bench) == 150, (
        f"Expected 150 mutually distinct normalized benchmark prompts, got {len(norm_bench)}"
    )


@pytest.mark.tier1
@pytest.mark.feature("F17")
def test_f17_max_word_trigram_jaccard_strictly_below_0_50_across_all_pairs(
    evals_dir: pathlib.Path,
) -> None:
    train_rows = load_jsonl(
        require_path(evals_dir / "datasets" / "router_train_val.jsonl", "F17", "router_train_val.jsonl")
    )
    bench_rows = load_jsonl(
        require_path(evals_dir / "datasets" / "benchmark_prompts.jsonl", "F17", "benchmark_prompts.jsonl")
    )

    max_score = 0.0
    worst_pair: tuple[str, str, float] | None = None
    for tr in train_rows:
        tr_text = str(tr.get("prompt") or tr.get("query") or tr.get("text") or "")
        tr_id = str(tr.get("id", ""))
        for br in bench_rows:
            br_text = str(br.get("prompt") or br.get("query") or br.get("text") or "")
            score = oracle_word_trigram_jaccard(tr_text, br_text)
            if score > max_score:
                max_score = score
                worst_pair = (tr_id, str(br.get("id", "")), score)

    assert max_score < 0.50, (
        f"DATA LEAKAGE [F17]: Max word-trigram Jaccard {max_score:.4f} >= 0.50 on pair {worst_pair}"
    )


@pytest.mark.tier1
@pytest.mark.feature("F17")
def test_f17_model_artifact_sha256_binds_to_train_val_not_benchmark(
    shared_dir: pathlib.Path,
    evals_dir: pathlib.Path,
) -> None:
    model = load_json(
        require_path(shared_dir / "router_model" / "router_model_v1.json", "F17", "router_model_v1.json")
    )
    report = load_json(
        require_path(evals_dir / "results" / "training_report.json", "F17", "training_report.json")
    )
    train_sha = sha256_file(
        require_path(evals_dir / "datasets" / "router_train_val.jsonl", "F17", "router_train_val.jsonl")
    )
    bench_sha = sha256_file(
        require_path(evals_dir / "datasets" / "benchmark_prompts.jsonl", "F17", "benchmark_prompts.jsonl")
    )

    assert model["train_dataset_sha256"] == train_sha
    assert model["train_dataset_sha256"] != bench_sha
    if "train_dataset_sha256" in report:
        assert report["train_dataset_sha256"] == train_sha

    seed_vals = _find_exact_key_values(report, frozenset({"seed", "random_seed", "split_seed"}))
    assert any(isinstance(v, int) and not isinstance(v, bool) and v == 42 for v in seed_vals), (
        f"training_report.json must record integer seed=42 under seed/random_seed; found {seed_vals!r}"
    )
    strat_vals = _find_exact_key_values(report, frozenset({"stratified"}))
    if strat_vals:
        assert True in strat_vals, f"training_report.json must record stratified split: {strat_vals!r}"
    val_frac_vals = _find_exact_key_values(report, frozenset({"val_fraction", "val_ratio", "test_size"}))
    if val_frac_vals:
        assert any(
            isinstance(v, (int, float)) and not isinstance(v, bool) and abs(float(v) - 0.2) <= 0.05
            for v in val_frac_vals
        ), f"training_report.json must record ~80/20 split; found {val_frac_vals!r}"
    report_blob = json.dumps(report).lower()
    assert "temperature" in report_blob
    assert "mlp" in report_blob


# =============================================================================
# Feature F18: 3-Setup Comparative Benchmark Harness & Pareto Plots (6 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F18")
def test_f18_benchmark_artifacts_exist_and_contain_all_four_setups(
    evals_dir: pathlib.Path,
) -> None:
    results_dir = evals_dir / "results"
    metrics_path = require_path(results_dir / "router_eval_metrics.json", "F18", "router_eval_metrics.json")
    summary_path = require_path(results_dir / "router_eval_summary.md", "F18", "router_eval_summary.md")
    csv_path = require_path(results_dir / "per_prompt_results.csv", "F18", "per_prompt_results.csv")
    bench_rows = load_jsonl(
        require_path(evals_dir / "datasets" / "benchmark_prompts.jsonl", "F18", "benchmark_prompts.jsonl")
    )

    metrics = load_json(metrics_path)
    setups = _extract_setups_map(metrics)
    _find_setup(setups, "local")
    _find_setup(setups, "cloud")
    _find_setup(setups, "heuristic")
    _find_setup(setups, "hybrid")

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 150
    bench_ids = {str(r["id"]) for r in bench_rows}
    csv_ids = {str(r.get("id") or r.get("prompt_id") or "") for r in csv_rows}
    assert csv_ids == bench_ids

    md = summary_path.read_text(encoding="utf-8")
    assert "|" in md and "---" in md, "router_eval_summary.md must include a Markdown table"
    for keyword in ("local", "cloud", "heuristic", "hybrid", "p95", "cost"):
        assert keyword in md.lower(), f"router_eval_summary.md missing `{keyword}`"


@pytest.mark.tier1
@pytest.mark.feature("F18")
def test_f18_ml_router_beats_heuristic_baseline_and_reports_calibration_metrics(
    evals_dir: pathlib.Path,
) -> None:
    metrics = load_json(
        require_path(evals_dir / "results" / "router_eval_metrics.json", "F18", "router_eval_metrics.json")
    )
    setups = _extract_setups_map(metrics)
    always_local = _find_setup(setups, "local")
    always_cloud = _find_setup(setups, "cloud")
    heuristic = _find_setup(setups, "heuristic")
    hybrid = _find_setup(setups, "hybrid")

    acc_hybrid = _metric_float(hybrid, "routing_accuracy", "accuracy")
    acc_heur = _metric_float(heuristic, "routing_accuracy", "accuracy")
    acc_local = _metric_float(always_local, "routing_accuracy", "accuracy")
    assert acc_hybrid > acc_heur, (
        f"Contract violation [F18]: Hybrid ML accuracy ({acc_hybrid:.4f}) must beat Heuristic ({acc_heur:.4f})"
    )
    assert acc_hybrid > acc_local

    for key_opts in (
        ("fpr", "false_positive_rate", "false_escalation_rate"),
        ("fnr", "false_negative_rate", "missed_escalation_rate"),
    ):
        val = _metric_float(hybrid, *key_opts)
        assert 0.0 <= val <= 1.0

    # Calibration metrics (ECE / Brier) at top level, inside metrics['calibration'], or inside hybrid
    ece = _metric_float(
        hybrid, "ece", "expected_calibration_error", fallback_containers=(metrics,)
    )
    brier = _metric_float(hybrid, "brier", "brier_score", fallback_containers=(metrics,))
    assert 0.0 <= ece <= 1.0
    assert 0.0 <= brier <= 1.0

    cost_local = _metric_float(always_local, "cost_per_1k_usd", "total_cost_per_1k_usd", "cost_per_1k")
    cost_cloud = _metric_float(always_cloud, "cost_per_1k_usd", "total_cost_per_1k_usd", "cost_per_1k")
    cost_hybrid = _metric_float(hybrid, "cost_per_1k_usd", "total_cost_per_1k_usd", "cost_per_1k")
    assert cost_local == pytest.approx(0.0, abs=1e-9)
    assert cost_hybrid < cost_cloud

    # Router inference latency P95 < 20ms
    router_p95 = extract_eval_router_p95_ms(metrics, hybrid)
    assert 0.0 <= router_p95 < 20.0


@pytest.mark.tier1
@pytest.mark.feature("F18")
def test_f18_threshold_sweep_covers_0_05_to_0_95_and_pareto_plots_valid(
    evals_dir: pathlib.Path,
) -> None:
    results_dir = evals_dir / "results"
    metrics = load_json(
        require_path(results_dir / "router_eval_metrics.json", "F18", "router_eval_metrics.json")
    )
    sweep = _extract_sweep(metrics)
    assert len(sweep) >= 10
    taus = [_metric_float(pt, "tau", "threshold") for pt in sweep]
    assert min(taus) <= 0.05 + 1e-9
    assert max(taus) >= 0.95 - 1e-9

    svg_info = validate_svg_file(results_dir / "pareto_frontier.svg", feature="F18")
    assert any(tag in svg_info["text"].upper() for tag in ("MEASURED", "MODELED")), (
        "pareto_frontier.svg must carry explicit MEASURED/MODELED provenance labeling"
    )
    validate_png_file(results_dir / "pareto_frontier.png", feature="F18")
    validate_png_file(results_dir / "routing_diagnostics.png", feature="F18")


@pytest.mark.tier1
@pytest.mark.feature("F18")
def test_f18_explicit_provenance_tags_enforced_in_reports_and_json(
    evals_dir: pathlib.Path,
) -> None:
    summary_md = require_path(
        evals_dir / "results" / "router_eval_summary.md", "F18", "router_eval_summary.md"
    ).read_text(encoding="utf-8")
    metrics_raw = require_path(
        evals_dir / "results" / "router_eval_metrics.json", "F18", "router_eval_metrics.json"
    ).read_text(encoding="utf-8")
    hw_path = require_path(
        evals_dir / "datasets" / "hardware_profiles.json", "F18", "hardware_profiles.json"
    )

    for tag in ("[MEASURED]", "[MODELED FROM PROFILE]"):
        assert tag in summary_md, f"Missing mandatory provenance tag {tag} in router_eval_summary.md"
        assert tag in metrics_raw, f"Missing mandatory provenance tag {tag} in router_eval_metrics.json"

    hw = load_json(hw_path)
    assert isinstance(hw, (dict, list)) and len(hw) >= 1


@pytest.mark.tier1
@pytest.mark.feature("F18")
def test_f18_benchmark_cli_reproducible_in_isolated_output_dir(
    eval_cli_runner: EvalCliRunner,
    evals_dir: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    out_dir = tmp_path / "eval_out"
    res = eval_cli_runner.run_benchmark_to_dir(out_dir)
    assert res.returncode == 0, f"Benchmark CLI failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"

    expected_files = (
        "router_eval_metrics.json",
        "router_eval_summary.md",
        "per_prompt_results.csv",
        "pareto_frontier.svg",
        "pareto_frontier.png",
        "routing_diagnostics.png",
    )
    for fname in expected_files:
        require_path(out_dir / fname, "F18", f"regenerated {fname}")

    ref_metrics = load_json(
        require_path(evals_dir / "results" / "router_eval_metrics.json", "F18", "checked-in router_eval_metrics.json")
    )
    new_metrics = load_json(out_dir / "router_eval_metrics.json")
    ref_hybrid = _find_setup(_extract_setups_map(ref_metrics), "hybrid")
    new_hybrid = _find_setup(_extract_setups_map(new_metrics), "hybrid")

    for keys in (
        ("routing_accuracy", "accuracy"),
        ("fpr", "false_positive_rate", "false_escalation_rate"),
        ("fnr", "false_negative_rate", "missed_escalation_rate"),
    ):
        assert _metric_float(new_hybrid, *keys) == pytest.approx(
            _metric_float(ref_hybrid, *keys), abs=1e-9
        )


@pytest.mark.tier1
@pytest.mark.feature("F18")
def test_f18_mode2_live_runner_executes_against_loopback_backend_with_live_measured_tag(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    eval_cli_runner: EvalCliRunner,
    evals_dir: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    backend, mock_openai, _mock_search = clean_backend_mocks
    bench_rows = load_jsonl(
        require_path(evals_dir / "datasets" / "benchmark_prompts.jsonl", "F18", "benchmark_prompts.jsonl")
    )
    # Pick 1 prompt from each of the 6 strata
    subset: list[dict[str, Any]] = []
    seen_buckets: set[str] = set()
    for row in bench_rows:
        b = str(row.get("bucket") or row.get("stratum") or "")
        if b and b not in seen_buckets:
            seen_buckets.add(b)
            subset.append(row)
        if len(subset) == 6:
            break
    assert len(subset) == 6

    subset_path = tmp_path / "subset_6.jsonl"
    subset_path.write_text("\n".join(json.dumps(r) for r in subset) + "\n", encoding="utf-8")
    out_dir = tmp_path / "live_out"

    res = eval_cli_runner.run_live_benchmark(backend.base_url, subset_path, out_dir)
    assert res.returncode == 0, f"Mode 2 e2e_live_bench failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    assert len(mock_openai.captured_requests) >= 1, (
        "Mode 2 live runner must hit the live loopback backend for cloud-routed prompts"
    )
    artifact_text, _ = _read_output_artifacts(out_dir)
    combined = artifact_text + "\n" + res.stdout
    assert "[LIVE_MEASURED]" in combined, "Mode 2 live runner output must carry `[LIVE_MEASURED]` provenance tag"


# =============================================================================
# Feature F19: On-Device Android Telemetry Export & Importer (5 tests)
# =============================================================================


def _make_telemetry_record(
    idx: int,
    *,
    target: str = "LOCAL",
    backend: str | None = "GPU",
    ttft_ms: float = 120.0,
    total_latency_ms: float = 550.0,
    router_latency_ms: float = 1.5,
    decode_tps: float | None = 15.0,
    device_model: str = "Pixel 9 Pro",
) -> dict[str, Any]:
    return {
        "session_id": f"sess-e2e-{idx}",
        "timestamp_utc": f"2026-11-28T15:{idx:02d}:00Z",
        "device_model": device_model,
        "os_api_level": 35,
        "target": target,
        "primary_reason": "LOCAL_TRANSFORM" if target == "LOCAL" else "CLOUD_COMPLEX_RESEARCH",
        "backend": backend,
        "router_latency_ms": router_latency_ms,
        "ttft_ms": ttft_ms,
        "total_latency_ms": total_latency_ms,
        "decode_tps": decode_tps,
        "process_pss_mb": 410,
        "battery_level_pct": 80,
        "thermal_effective_status": "NONE",
        "estimated_cost_usd": 0.0 if target == "LOCAL" else 0.004,
    }


@pytest.mark.tier1
@pytest.mark.feature("F19")
def test_f19_android_import_ingests_valid_jsonl_and_computes_exact_quantiles(
    eval_cli_runner: EvalCliRunner,
    tmp_path: pathlib.Path,
) -> None:
    records = [
        _make_telemetry_record(
            i,
            ttft_ms=100.0 + 10.0 * i,
            total_latency_ms=500.0 + 50.0 * i,
            router_latency_ms=1.0 + 0.2 * i,
            decode_tps=12.0 + 0.5 * i,
        )
        for i in range(20)
    ]
    in_path = tmp_path / "session.jsonl"
    in_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    out_dir = tmp_path / "import_out"

    res = eval_cli_runner.run_android_import(in_path, out_dir)
    assert res.returncode == 0, f"android_import.py failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"

    artifact_text, files = _read_output_artifacts(out_dir)
    combined = artifact_text + "\n" + res.stdout
    assert "[LIVE_MEASURED]" in combined, "android_import.py output must carry `[LIVE_MEASURED]` provenance tag"

    expected_ttft_p50 = compute_quantile([r["ttft_ms"] for r in records], 0.50)
    expected_ttft_p95 = compute_quantile([r["ttft_ms"] for r in records], 0.95)
    parsed = _parse_first_json_artifact(files, res.stdout)
    if parsed is not None:
        counts = _extract_structured_counts(parsed)
        assert 20 in counts, (
            f"Expected structured record count == 20 in imported JSON, found counts={counts} in {parsed}"
        )
        p50_vals, p95_vals = _extract_ttft_quantiles(parsed)
        assert p50_vals and any(abs(v - expected_ttft_p50) <= 5.5 for v in p50_vals), (
            f"Expected structured TTFT P50 ~{expected_ttft_p50} in imported metrics; got p50_vals={p50_vals} ({parsed})"
        )
        assert p95_vals and any(abs(v - expected_ttft_p95) <= 10.5 for v in p95_vals), (
            f"Expected structured TTFT P95 ~{expected_ttft_p95} in imported metrics; got p95_vals={p95_vals} ({parsed})"
        )
    else:
        count_lines = [
            ln
            for ln in combined.splitlines()
            if re.search(r"\b(count|records?|samples?|total)\b", ln, re.IGNORECASE)
        ]
        assert any(re.search(r"(?<!\d)20(?!\d)", ln) for ln in count_lines), (
            f"Expected record count 20 in count/records summary lines: {count_lines}"
        )
        ttft_lines = [ln for ln in combined.splitlines() if "ttft" in ln.lower()]
        ttft_nums = [
            float(x) for ln in ttft_lines for x in re.findall(r"\b\d+(?:\.\d+)?\b", ln)
        ]
        assert any(abs(n - expected_ttft_p50) <= 5.5 for n in ttft_nums), (
            f"Expected TTFT P50 ~{expected_ttft_p50} on TTFT summary lines: {ttft_lines}"
        )
        assert any(abs(n - expected_ttft_p95) <= 10.5 for n in ttft_nums), (
            f"Expected TTFT P95 ~{expected_ttft_p95} on TTFT summary lines: {ttft_lines}"
        )


@pytest.mark.tier1
@pytest.mark.feature("F19")
def test_f19_telemetry_schema_and_kotlin_exporter_unit_tests_pass(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    shared_dir: pathlib.Path,
    android_dir: pathlib.Path,
) -> None:
    schemas_dir = require_path(shared_dir / "schemas", "F19", "shared/schemas directory")
    tel_schemas = sorted(schemas_dir.glob("*telemetry*.json"))
    dc_schema = schemas_dir / "device_context.schema.json"
    if not tel_schemas and dc_schema.is_file():
        tel_schemas = [dc_schema]
    assert tel_schemas, f"No telemetry or device_context JSON Schema found in {schemas_dir}"
    schema_path = tel_schemas[0]
    schema_text = schema_path.read_text(encoding="utf-8")
    schema_obj = load_json(schema_path)
    assert isinstance(schema_obj, dict) and isinstance(schema_obj.get("properties"), dict)
    if "telemetry" in schema_path.name.lower():
        for field in ("router_latency_ms", "ttft_ms", "total_latency_ms"):
            assert field in schema_text, f"Telemetry schema missing `{field}`"
    else:
        for field in ("battery", "thermal", "memory", "network", "local_engine"):
            assert field in schema_obj["properties"], (
                f"device_context.schema.json missing `{field}`"
            )

    tel_sources = android_static_inspector.read_module_sources("telemetry", "main")
    exporter_texts = [
        txt
        for p, txt in tel_sources.items()
        if "TelemetryExporter" in p.name or "TelemetryExporter" in txt
    ]
    assert exporter_texts, (
        "Contract violation [F19]: `TelemetryExporter` missing in android/telemetry/src/main"
    )
    exporter_combined = "\n".join(exporter_texts)
    for snake, camel in (
        ("router_latency_ms", "routerLatencyMs"),
        ("ttft_ms", "ttftMs"),
        ("total_latency_ms", "totalLatencyMs"),
    ):
        assert snake in exporter_combined or camel in exporter_combined, (
            f"Contract violation [F19]: TelemetryExporter missing `{snake}`/`{camel}` timing field"
        )

    gradle_runner.ensure_full_android_verification()
    summary = parse_junit_xml_dir(
        android_dir / "telemetry" / "build" / "test-results" / "testDebugUnitTest",
        feature="F19",
    )
    assert summary.total_tests > 0 and summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    assert summary.matching_testcases(r"(export|jsonl|serializ|telemetry.?record)"), (
        f"Contract violation [F19]: Expected passing TelemetryExporter unit test in `:telemetry`; saw {[tc.name for tc in summary.testcases]}"
    )


@pytest.mark.tier1
@pytest.mark.feature("F19")
def test_f19_android_import_groups_by_target_and_backend_gpu_vs_cpu(
    eval_cli_runner: EvalCliRunner,
    tmp_path: pathlib.Path,
) -> None:
    records = (
        [_make_telemetry_record(i, target="LOCAL", backend="GPU") for i in range(5)]
        + [_make_telemetry_record(5 + i, target="LOCAL", backend="CPU") for i in range(5)]
        + [_make_telemetry_record(10 + i, target="CLOUD", backend=None, decode_tps=None) for i in range(5)]
    )
    in_path = tmp_path / "mixed_backends.jsonl"
    in_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    out_dir = tmp_path / "mixed_out"

    res = eval_cli_runner.run_android_import(in_path, out_dir)
    assert res.returncode == 0, f"android_import.py failed: {res.stderr}"
    artifact_text, files = _read_output_artifacts(out_dir)
    combined = artifact_text + "\n" + res.stdout
    assert "[LIVE_MEASURED]" in combined

    parsed = _parse_first_json_artifact(files, res.stdout)
    if parsed is not None:
        counts = _extract_structured_counts(parsed)
        assert 15 in counts, f"Expected structured record count == 15, got counts={counts} in {parsed}"
    else:
        count_lines = [
            ln
            for ln in combined.splitlines()
            if re.search(r"\b(count|records?|samples?|total)\b", ln, re.IGNORECASE)
        ]
        assert any(re.search(r"(?<!\d)15(?!\d)", ln) for ln in count_lines), (
            f"Expected record count 15 in summary lines: {count_lines}"
        )
    upper = combined.upper()
    for token in ("LOCAL", "CLOUD", "GPU", "CPU"):
        assert token in upper, f"Expected grouping token `{token}` in android_import output"


@pytest.mark.tier1
@pytest.mark.feature("F19")
def test_f19_telemetry_exporter_excludes_raw_pii_fields(
    shared_dir: pathlib.Path,
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    schemas_dir = require_path(shared_dir / "schemas", "F19", "shared/schemas")
    candidate_schemas = sorted(schemas_dir.glob("*telemetry*.json"))
    dc_schema = schemas_dir / "device_context.schema.json"
    if dc_schema.is_file() and dc_schema not in candidate_schemas:
        candidate_schemas.append(dc_schema)
    assert candidate_schemas, f"No telemetry or device_context JSON Schema found in {schemas_dir}"

    forbidden_pii_fields = {"raw_prompt", "redaction_map", "raw_pii", "pii_values"}
    for schema_path in candidate_schemas:
        schema = load_json(schema_path)
        req_names, prop_names = _collect_schema_field_names(schema)
        leaked_req = forbidden_pii_fields & req_names
        leaked_props = forbidden_pii_fields & prop_names
        assert not leaked_req and not leaked_props, (
            f"Contract violation [F19]: Schema {schema_path.name} exposes forbidden raw PII fields "
            f"(required={leaked_req}, properties={leaked_props})"
        )

    tel_sources = android_static_inspector.read_module_sources("telemetry", "main")
    exporter_texts = [
        txt
        for p, txt in tel_sources.items()
        if "TelemetryExporter" in p.name or "TelemetryExporter" in txt
    ]
    assert exporter_texts, (
        "Contract violation [F19]: `TelemetryExporter` missing in android/telemetry/src/main"
    )
    combined = "\n".join(exporter_texts)
    for forbidden_ident in ("redactionMap", "redaction_map", "rawPrompt", "raw_prompt"):
        assert forbidden_ident not in combined, (
            f"Contract violation [F19]: `TelemetryExporter` references forbidden raw PII field `{forbidden_ident}`"
        )


@pytest.mark.tier1
@pytest.mark.feature("F19")
def test_f19_on_device_verification_guide_documents_full_adb_and_import_workflow(
    repo_root: pathlib.Path,
) -> None:
    guide = require_path(
        repo_root / "docs" / "ON_DEVICE_VERIFICATION.md",
        "F19",
        "docs/ON_DEVICE_VERIFICATION.md",
    )
    content = guide.read_text(encoding="utf-8")
    assert len(content) > 1_000, f"ON_DEVICE_VERIFICATION.md too short ({len(content)} chars)"
    for token in ("adb", ".litertlm", "android_import.py", "[LIVE_MEASURED]"):
        assert token in content, f"docs/ON_DEVICE_VERIFICATION.md missing `{token}`"
    assert "jsonl" in content.lower()


# =============================================================================
# Feature F20: Lean Jetpack Compose Reference Client (`:app`) (5 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F20")
def test_f20_gradle_settings_enforces_google_maven_mirror_before_maven_central(
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    info = android_static_inspector.check_settings_gradle_repo_order()
    assert "pluginManagement" in info and "dependencyResolutionManagement" in info


@pytest.mark.tier1
@pytest.mark.feature("F20")
def test_f20_app_uses_manual_appcontainer_di_with_zero_hilt(
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    app_sources = android_static_inspector.read_module_sources("app", "main")
    assert any("AppContainer" in txt for txt in app_sources.values()), (
        "Contract violation [F20]: Manual `AppContainer` DI class missing in android/app/src/main"
    )
    hilt_hits = android_static_inspector.find_hilt_references()
    assert not hilt_hits, f"Contract violation [F20]: Forbidden Hilt references found: {hilt_hits}"


@pytest.mark.tier1
@pytest.mark.feature("F20")
def test_f20_app_unit_tests_and_debug_apk_assemble_cleanly(
    gradle_runner: GradleRunner,
    apk_inspector: ApkInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    summary = parse_junit_xml_dir(
        android_dir / "app" / "build" / "test-results" / "testDebugUnitTest",
        feature="F20",
    )
    assert summary.total_tests > 0 and summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    apk_path = apk_inspector.resolve_apk()
    assert apk_path.stat().st_size > 100_000
    assert zipfile.is_zipfile(apk_path)


@pytest.mark.tier1
@pytest.mark.feature("F20")
def test_f20_debug_apk_manifest_declares_launcher_activity_permissions_and_sdk_levels(
    gradle_runner: GradleRunner,
    apk_inspector: ApkInspector,
) -> None:
    gradle_runner.ensure_full_android_verification()
    badging = apk_inspector.dump_badging()
    assert "package: name=" in badging, "APK badging missing package declaration"
    assert "launchable-activity:" in badging, (
        "Contract violation [F20]: Debug APK must declare a launchable MainActivity"
    )
    xmltree = apk_inspector.dump_manifest_xmltree()
    assert "android.intent.action.MAIN" in xmltree
    assert "android.intent.category.LAUNCHER" in xmltree
    sdks = apk_inspector.parse_sdk_versions()
    assert sdks["minSdk"] == 24
    assert sdks["targetSdk"] == 35
    perms = apk_inspector.parse_permissions()
    assert "android.permission.INTERNET" in perms
    assert "android.permission.ACCESS_NETWORK_STATE" in perms


@pytest.mark.tier1
@pytest.mark.feature("F20")
def test_f20_app_ui_contract_exposes_all_required_minimal_compose_surfaces(
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    app_sources = android_static_inspector.read_module_sources("app", "main")
    combined = "\n".join(app_sources.values())
    assert "material3" in combined.lower(), "App UI must use Jetpack Compose Material 3"
    assert "Deepen in Cloud" in combined
    assert re.search(r"privacy", combined, re.IGNORECASE)
    assert re.search(r"telemetry|simulator|demo", combined, re.IGNORECASE)
    assert re.search(r"citation", combined, re.IGNORECASE)
    assert re.search(r"model", combined, re.IGNORECASE)

    toolchain = android_static_inspector.check_toolchain_versions()
    assert "material3" in toolchain["combined_gradle"].lower(), (
        "Contract violation [F20]: `:app` Gradle dependencies must include Compose Material 3."
    )
    assert "2.4.21" in toolchain["combined_gradle"]
    assert "8.13.2" in toolchain["combined_gradle"]
    assert android_static_inspector.check_litert_dependency_pin()["has_0_18_0_pin"]


# =============================================================================
# Feature F21: KMP-Ready Pure Kotlin `:router-core` Module (5 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F21")
def test_f21_router_core_is_pure_kotlin_jvm_module_with_zero_android_plugins_or_deps(
    android_dir: pathlib.Path,
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    build_kts_raw = require_path(
        android_dir / "router-core" / "build.gradle.kts",
        "F21",
        "android/router-core/build.gradle.kts",
    ).read_text(encoding="utf-8")
    build_kts = android_static_inspector.strip_kotlin_comments(build_kts_raw)
    toml_path = android_dir / "gradle" / "libs.versions.toml"
    toml_text = (
        android_static_inspector.strip_config_comments(
            toml_path.read_text(encoding="utf-8"), ".toml"
        )
        if toml_path.is_file()
        else ""
    )
    has_jvm_plugin = (
        'kotlin("jvm")' in build_kts
        or "org.jetbrains.kotlin.jvm" in build_kts
        or (
            re.search(
                r"alias\s*\(\s*libs\.plugins\.[A-Za-z0-9_.]*jvm[A-Za-z0-9_.]*\s*\)",
                build_kts,
                re.IGNORECASE,
            )
            is not None
            and "org.jetbrains.kotlin.jvm" in toml_text
        )
    )
    assert has_jvm_plugin, (
        "Contract violation [F21]: `:router-core` build.gradle.kts must apply Kotlin JVM plugin "
        '(either `kotlin("jvm")`, `org.jetbrains.kotlin.jvm`, or a `libs.plugins.*jvm*` catalog alias).'
    )
    for forbidden in (
        "com.android.library",
        "com.android.application",
        'kotlin("android")',
        "libs.plugins.android",
        "androidx.",
        "com.google.android.",
        "litertlm",
    ):
        assert forbidden not in build_kts, (
            f"Contract violation [F21]: Pure JVM `:router-core` build.gradle.kts references `{forbidden}`"
        )


@pytest.mark.tier1
@pytest.mark.feature("F21")
def test_f21_router_core_has_zero_android_or_androidx_imports(
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    main_sources = android_static_inspector.read_module_sources("router-core", "main")
    assert len(main_sources) >= 5, f"Expected >= 5 Kotlin source files in :router-core, found {len(main_sources)}"
    violations = android_static_inspector.find_android_imports_in_router_core()
    assert not violations, f"Contract violation [F21]: Forbidden android/androidx imports in :router-core: {violations}"


@pytest.mark.tier1
@pytest.mark.feature("F21")
def test_f21_router_core_builds_standalone_pure_jvm_jar_with_core_components_and_zero_android_bytecode(
    gradle_runner: GradleRunner,
    android_dir: pathlib.Path,
) -> None:
    res = gradle_runner.run_tasks(":router-core:jar", use_cache=True, timeout=300.0)
    assert res.returncode == 0, (
        f"Contract violation [F21]: `:router-core:jar` failed (rc={res.returncode}).\n"
        f"{res.stderr[-1500:]}"
    )
    libs_dir = require_path(
        android_dir / "router-core" / "build" / "libs",
        "F21",
        "android/router-core/build/libs",
    )
    jars = [
        p
        for p in sorted(libs_dir.glob("*.jar"))
        if not p.name.endswith(("-sources.jar", "-javadoc.jar"))
    ]
    assert jars, f"Contract violation [F21]: No compiled `:router-core` JAR found in {libs_dir}"
    jar_path = jars[0]
    assert zipfile.is_zipfile(jar_path) and jar_path.stat().st_size > 1_000

    class_entries: list[str] = []
    android_bytecode_hits: list[str] = []
    invalid_major_versions: list[str] = []
    forbidden_descriptors = (
        b"Landroid/",
        b"Landroidx/",
        b"Lcom/google/android/",
        b"Lcom/google/ai/edge/litertlm/",
    )

    with zipfile.ZipFile(jar_path, "r") as zf:
        for name in zf.namelist():
            if not name.endswith(".class"):
                continue
            class_entries.append(name)
            if name.startswith(("android/", "androidx/")):
                android_bytecode_hits.append(f"entry:{name}")
            data = zf.read(name)
            assert data[:4] == b"\xca\xfe\xba\xbe" and len(data) >= 8, (
                f"Corrupt JVM classfile header in {jar_path.name}:{name}"
            )
            major_version = struct.unpack(">H", data[6:8])[0]
            # Java 17 bytecode major version == 61 (PROJECT.md § 4 Java 17 target on JDK 21)
            if major_version > 61:
                invalid_major_versions.append(f"{name} (major={major_version} > 61/Java17)")
            for desc in forbidden_descriptors:
                if desc in data:
                    android_bytecode_hits.append(f"{name}:{desc.decode('ascii')}")

    assert len(class_entries) >= 5, (
        f"Contract violation [F21]: Expected >= 5 compiled classes in {jar_path.name}, found {len(class_entries)}"
    )
    assert not android_bytecode_hits, (
        f"Contract violation [F21]: Pure JVM JAR leaks Android bytecode descriptors: {android_bytecode_hits[:10]}"
    )
    assert not invalid_major_versions, (
        f"Contract violation [F21]: `:router-core` bytecode exceeds Java 17 (major 61): {invalid_major_versions[:5]}"
    )

    joined_classes = "\n".join(class_entries)
    for comp_label, pattern in (
        ("PiiDetector/PiiScanner", r"(?:PiiDetector|PiiScanner|PiiRedactor)"),
        ("MlRouterClassifier", r"MlRouterClassifier"),
        ("RoutingPolicyEngine", r"RoutingPolicyEngine"),
        ("CascadeEvaluator", r"CascadeEvaluator"),
        ("CostLatencyEstimator", r"CostLatencyEstimator"),
        ("RouterCliMain", r"RouterCliMain"),
    ):
        assert re.search(pattern, joined_classes), (
            f"Contract violation [F21]: Compiled `:router-core` JAR missing `{comp_label}` bytecode; "
            f"saw {class_entries[:25]}"
        )


@pytest.mark.tier1
@pytest.mark.feature("F21")
def test_f21_router_cli_main_executes_single_prompt_and_matches_python_router(
    router_adapter: RouterCoreAdapter,
    kotlin_router_runner: KotlinRouterRunner,
    healthy_device_context: dict[str, Any],
) -> None:
    prompts = [
        "Summarize in 2 bullet points: Kotlin Multiplatform enables sharing pure business logic across mobile platforms.",
        "Compare 2026 mobile NPU benchmarks for LiteRT-LM vs llama.cpp with official citations.",
    ]
    for prompt in prompts:
        py = router_adapter.route(
            prompt, privacy_mode="strict_local", device_context=healthy_device_context
        )
        kt = kotlin_router_runner.run_single(
            prompt, privacy_mode="strict_local", device_context=healthy_device_context
        )
        assert kt["target"] == py["target"]
        assert kt["primary_reason"] == py["primary_reason"]
        assert kt["pii_detected"] is py["pii_detected"]
        if py["redacted_prompt"] is not None and kt["redacted_prompt"] is not None:
            assert kt["redacted_prompt"] == py["redacted_prompt"]
        for cls_name in ROUTER_CLASSES:
            assert abs(kt["probabilities"][cls_name] - py["probabilities"][cls_name]) <= 1e-6
        assert abs(kt["p_cloud"] - py["p_cloud"]) <= 1e-6


@pytest.mark.tier1
@pytest.mark.feature("F21")
def test_f21_router_cli_main_batch_mode_processes_golden_vectors_within_latency_sla(
    router_adapter: RouterCoreAdapter,
    kotlin_router_runner: KotlinRouterRunner,
    shared_dir: pathlib.Path,
) -> None:
    golden_doc = load_json(
        require_path(
            shared_dir / "conformance" / "golden_routing_cases.json",
            "F21",
            "shared/conformance/golden_routing_cases.json",
        )
    )
    cases = golden_doc if isinstance(golden_doc, list) else golden_doc.get("cases", [])
    assert len(cases) >= 60

    unwrapped = [unwrap_golden_case(c) for c in cases]
    batch: list[dict[str, Any]] = []
    for u in unwrapped:
        entry: dict[str, Any] = {
            "id": u["id"],
            "prompt": u["prompt"],
            "query": u["query"],
            "privacy_mode": u["privacy_mode"],
            "device_context": u["device_context"],
            "enable_cascade": u["enable_cascade"],
        }
        if u["cascade_local_output"] is not None:
            entry["local_output"] = u["cascade_local_output"]
            entry["local_response"] = u["cascade_local_output"]
            entry["hop_count"] = u["cascade_hop_count"]
            entry["is_classification"] = u["cascade_is_classification"]
            if u["cascade_mean_token_logprob"] is not None:
                entry["mean_token_logprob"] = u["cascade_mean_token_logprob"]
        batch.append(entry)

    t0_ns = time.perf_counter_ns()
    kt_results = kotlin_router_runner.run_batch(batch)
    batch_wall_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
    latencies: list[float] = []
    for u, kt in zip(unwrapped, kt_results):
        py = router_adapter.route(
            u["prompt"],
            privacy_mode=u["privacy_mode"],
            device_context=u["device_context"],
            enable_cascade=u["enable_cascade"],
        )
        assert kt["target"] == py["target"], (
            f"[{u['id']}] target mismatch: kt={kt['target']} vs py={py['target']}"
        )
        assert kt["primary_reason"] == py["primary_reason"], (
            f"[{u['id']}] reason mismatch: kt={kt['primary_reason']} vs py={py['primary_reason']}"
        )
        assert kt["pii_detected"] is py["pii_detected"], f"[{u['id']}] pii_detected mismatch"
        if py["redacted_prompt"] is not None and kt["redacted_prompt"] is not None:
            assert kt["redacted_prompt"] == py["redacted_prompt"], (
                f"[{u['id']}] redacted_prompt mismatch"
            )
        if not py["rejected"]:
            assert py["probabilities"] and kt["probabilities"], (
                f"[{u['id']}] missing probabilities on non-rejected vector: "
                f"py={py['probabilities']} kt={kt['probabilities']}"
            )
            for cls_name in ROUTER_CLASSES:
                assert abs(kt["probabilities"][cls_name] - py["probabilities"][cls_name]) <= 1e-6, (
                    f"[{u['id']}] prob[{cls_name}] drift > 1e-6"
                )
            assert abs(kt["p_cloud"] - py["p_cloud"]) <= 1e-6
        if u["cascade_local_output"] is not None and u["expected_cascade_should_escalate"] is not None:
            if "cascade" in kt:
                assert kt["cascade"]["should_escalate"] is bool(
                    u["expected_cascade_should_escalate"]
                ), f"[{u['id']}] Kotlin cascade_should_escalate mismatch: {kt['cascade']}"
        if kt["router_latency_ms"] is not None:
            latencies.append(kt["router_latency_ms"])

    if len(latencies) >= 10:
        warm_p95 = compute_quantile(latencies[5:], 0.95)
        assert warm_p95 < 20.0, (
            f"Kotlin warm P95 router latency {warm_p95:.2f} ms violated <20 ms SLA"
        )
    else:
        # Unconditional fallback when RouterCliMain omits per-vector router_latency_ms:
        # measure steady-state incremental cost via 2x batch delta (canceling JVM startup)
        # or per-vector wall-clock average, enforcing the <20 ms/query SLA.
        t1_ns = time.perf_counter_ns()
        kotlin_router_runner.run_batch(batch + batch)
        double_wall_ms = (time.perf_counter_ns() - t1_ns) / 1_000_000.0
        incremental_avg_ms = (double_wall_ms - batch_wall_ms) / float(len(batch))
        per_vector_wall_ms = batch_wall_ms / float(len(batch))
        measured_ms = incremental_avg_ms if incremental_avg_ms > 0.0 else per_vector_wall_ms
        assert measured_ms < 20.0, (
            f"Kotlin batch router latency fallback {measured_ms:.2f} ms/query "
            f"(wall_avg={per_vector_wall_ms:.2f} ms, 2x_delta={incremental_avg_ms:.2f} ms) "
            f"violated <20 ms SLA (RouterCliMain omitted router_latency_ms)"
        )
