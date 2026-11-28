"""Tier 4 Real-World E2E Scenarios — Module 4: Benchmarks, Mode 2 Live, Mode 3 Import & Docs (S10-S12).

Exercises the complete scientific evaluation pipeline end-to-end:
- S10: Dual-oracle zero-leakage audit, isolated benchmark CLI regeneration, 4-setup comparative
  metrics (ML > Heuristic), threshold sweep monotonicity, exact CSV<->JSON reconciliation, and plots.
- S11: Mode 2 live runtime benchmark (`e2e_live_bench.py`) against live loopback backend + unconfigured 503 audit.
- S12: Mode 3 Android 24-record telemetry import (`android_import.py`) + `ON_DEVICE_VERIFICATION.md`,
  `LEARNING_GUIDE.md` (`F22`), and `README.md` continuity audit.
"""

from __future__ import annotations

import collections
import csv
import json
import math
import pathlib
import re
from typing import Any, Callable

import pytest

from tests.e2e.harness import (
    EXPECTED_BENCHMARK_BUCKETS,
    ROUTER_CLASSES,
    EvalCliRunner,
    LiveBackendProcess,
    MockOpenAIServer,
    MockSearchAndSsrfServer,
    compute_quantile,
    extract_eval_metric_float,
    extract_eval_router_p95_ms,
    extract_eval_setups_map,
    extract_markdown_links,
    find_eval_setup,
    load_json,
    load_jsonl,
    oracle_normalize_prompt,
    oracle_word_trigram_jaccard,
    reconcile_per_prompt_csv_with_hybrid_metrics,
    require_path,
    sha256_file,
    validate_png_file,
    validate_svg_file,
)

_extract_setups_map = extract_eval_setups_map
_find_setup = find_eval_setup
_metric_float = extract_eval_metric_float

_LATENCY_KEY_RX = re.compile(r"(?:ttft|latency|duration|timing|_ms\b|\bms$)", re.IGNORECASE)
_NONNEG_KEY_RX = re.compile(
    r"(?:ttft|latency|duration|timing|_ms\b|\bms$|cost|usd|count|tokens)",
    re.IGNORECASE,
)
_SIGNED_DELTA_KEY_RX = re.compile(r"(?:delta|diff|saving|logprob|bias|offset)", re.IGNORECASE)


def _read_output_artifacts(path: pathlib.Path) -> dict[pathlib.Path, str]:
    files: dict[pathlib.Path, str] = {}
    if path.is_file():
        files[path] = path.read_text(encoding="utf-8", errors="replace")
    elif path.is_dir():
        for p in sorted(path.rglob("*")):
            if p.is_file():
                files[p] = p.read_text(encoding="utf-8", errors="replace")
    return files


def _parse_first_json_artifact(files: dict[pathlib.Path, str], stdout: str) -> Any:
    for p, txt in files.items():
        if p.suffix.lower() == ".json":
            try:
                return json.loads(txt)
            except Exception:
                continue
    for _, txt in files.items():
        if txt.lstrip().startswith(("{", "[")):
            try:
                return json.loads(txt)
            except Exception:
                continue
    if stdout.lstrip().startswith(("{", "[")):
        try:
            return json.loads(stdout)
        except Exception:
            return None
    return None


def _collect_finite_numbers(obj: Any) -> list[float]:
    vals: list[float] = []
    if isinstance(obj, dict):
        for v in obj.values():
            vals.extend(_collect_finite_numbers(v))
    elif isinstance(obj, list):
        for item in obj:
            vals.extend(_collect_finite_numbers(item))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        f = float(obj)
        if math.isfinite(f):
            vals.append(f)
    return vals


def _collect_keyed_finite_numbers(
    obj: Any,
    key_rx: re.Pattern[str],
    *,
    inherited_match: bool = False,
    parent_path: str = "",
) -> list[tuple[str, float]]:
    found: list[tuple[str, float]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            k_str = str(k)
            full_path = f"{parent_path}.{k_str}" if parent_path else k_str
            is_signed = bool(_SIGNED_DELTA_KEY_RX.search(k_str))
            matched = (not is_signed) and (inherited_match or bool(key_rx.search(k_str)))
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                f = float(v)
                if matched and math.isfinite(f):
                    found.append((full_path, f))
            elif isinstance(v, (dict, list)):
                found.extend(
                    _collect_keyed_finite_numbers(
                        v, key_rx, inherited_match=matched, parent_path=full_path
                    )
                )
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            found.extend(
                _collect_keyed_finite_numbers(
                    item,
                    key_rx,
                    inherited_match=inherited_match,
                    parent_path=f"{parent_path}[{idx}]",
                )
            )
    return found


@pytest.mark.tier4
@pytest.mark.feature("F5")
@pytest.mark.feature("F7")
@pytest.mark.feature("F17")
@pytest.mark.feature("F18")
def test_scenario_s10_reproducible_benchmark_zero_leakage_pareto_and_reconciliation(
    eval_cli_runner: EvalCliRunner,
    shared_dir: pathlib.Path,
    evals_dir: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """S10: Dual-oracle zero-leakage audit, isolated benchmark regen, sweep monotonicity, CSV<->JSON reconciliation, plots."""
    train_path = require_path(evals_dir / "datasets" / "router_train_val.jsonl", "F17", "router_train_val.jsonl")
    bench_path = require_path(evals_dir / "datasets" / "benchmark_prompts.jsonl", "F17", "benchmark_prompts.jsonl")
    model_json = load_json(
        require_path(shared_dir / "router_model" / "router_model_v1.json", "F5", "router_model_v1.json")
    )

    # 1. Dataset stratification & dual-oracle zero-leakage audit
    train_rows = load_jsonl(train_path)
    bench_rows = load_jsonl(bench_path)
    assert len(bench_rows) == 150
    bench_buckets = collections.Counter(str(r["bucket"]) for r in bench_rows)
    assert set(bench_buckets.keys()) == set(EXPECTED_BENCHMARK_BUCKETS)
    assert all(bench_buckets[b] == 25 for b in EXPECTED_BENCHMARK_BUCKETS)
    bench_ids = {str(r["id"]) for r in bench_rows}
    assert len(bench_ids) == 150

    assert len(train_rows) >= 600
    train_ids = {str(r.get("id", f"tr_{i}")) for i, r in enumerate(train_rows)}
    assert train_ids.isdisjoint(bench_ids)
    train_class_counts = collections.Counter(
        str(
            r.get("intent_class")
            or r.get("label")
            or r.get("intent")
            or r.get("class")
            or r.get("expected_intent")
            or ""
        ).upper()
        for r in train_rows
    )
    assert set(train_class_counts.keys()) == set(ROUTER_CLASSES)
    assert all(train_class_counts[c] >= 100 for c in ROUTER_CLASSES)

    train_norms = [oracle_normalize_prompt(str(r["prompt"])) for r in train_rows]
    bench_norms = [oracle_normalize_prompt(str(r["prompt"])) for r in bench_rows]
    assert len(set(train_norms) & set(bench_norms)) == 0
    max_oracle_j = 0.0
    for bp in bench_norms:
        for tp in train_norms:
            j = oracle_word_trigram_jaccard(tp, bp)
            if j > max_oracle_j:
                max_oracle_j = j
    assert max_oracle_j < 0.50, f"Oracle detected leakage: max trigram Jaccard={max_oracle_j:.4f}"

    sut_leak = eval_cli_runner.run_leakage_validator_on_pair(train_path, bench_path)
    assert sut_leak.get("leakage_detected") is False
    assert int(sut_leak.get("exact_overlaps", -1)) == 0
    assert float(sut_leak.get("max_jaccard", 1.0)) < 0.50

    assert model_json["train_dataset_sha256"] == sha256_file(train_path)
    assert model_json["train_dataset_sha256"] != sha256_file(bench_path)

    # 2. Isolated benchmark CLI regeneration into tmp_path
    out_dir = tmp_path / "bench_isolated"
    run_res = eval_cli_runner.run_benchmark_to_dir(out_dir)
    assert run_res.returncode == 0, (
        f"Benchmark CLI failed (rc={run_res.returncode}):\nSTDOUT:\n{run_res.stdout}\nSTDERR:\n{run_res.stderr}"
    )
    regen_files = {
        name: require_path(out_dir / name, "F18", f"regenerated {name}")
        for name in (
            "router_eval_metrics.json",
            "router_eval_summary.md",
            "per_prompt_results.csv",
            "pareto_frontier.svg",
            "pareto_frontier.png",
            "routing_diagnostics.png",
        )
    }

    # 3. 4-setup comparative metrics & ML > Heuristic verification
    regen_metrics = load_json(regen_files["router_eval_metrics.json"])
    checked_in_metrics = load_json(
        require_path(evals_dir / "results" / "router_eval_metrics.json", "F18", "checked-in router_eval_metrics.json")
    )
    setups = _extract_setups_map(regen_metrics)
    s_local = _find_setup(setups, "local")
    s_cloud = _find_setup(setups, "cloud")
    s_heur = _find_setup(setups, "heuristic")
    s_hybrid = _find_setup(setups, "hybrid")

    acc_hybrid = _metric_float(s_hybrid, "routing_accuracy", "accuracy")
    acc_heur = _metric_float(s_heur, "routing_accuracy", "accuracy")
    acc_local = _metric_float(s_local, "routing_accuracy", "accuracy")
    assert acc_hybrid > acc_heur and acc_hybrid > acc_local

    cost_local = _metric_float(s_local, "cost_per_1k_usd", "cost_per_1k", "total_cost_per_1k_usd")
    cost_hybrid = _metric_float(s_hybrid, "cost_per_1k_usd", "cost_per_1k", "total_cost_per_1k_usd")
    cost_cloud = _metric_float(s_cloud, "cost_per_1k_usd", "cost_per_1k", "total_cost_per_1k_usd")
    assert cost_local == pytest.approx(0.0, abs=1e-9)
    assert cost_local < cost_hybrid < cost_cloud

    fpr = _metric_float(s_hybrid, "fpr", "false_positive_rate", "false_escalation_rate")
    fnr = _metric_float(s_hybrid, "fnr", "false_negative_rate", "missed_escalation_rate")
    ece = _metric_float(
        s_hybrid, "ece", "expected_calibration_error", fallback_containers=(regen_metrics,)
    )
    brier = _metric_float(
        s_hybrid, "brier", "brier_score", fallback_containers=(regen_metrics,)
    )
    assert all(0.0 <= v <= 1.0 for v in (fpr, fnr, ece, brier))
    router_p95 = extract_eval_router_p95_ms(regen_metrics, s_hybrid)
    assert 0.0 <= router_p95 < 20.0

    # 4. Threshold sweep monotonicity (tau in [0.05, 0.95])
    sweep = (
        regen_metrics.get("threshold_sweep")
        or regen_metrics.get("pareto_sweep")
        or regen_metrics.get("sweep")
        or []
    )
    assert isinstance(sweep, list) and len(sweep) >= 10
    sweep_sorted = sorted(sweep, key=lambda pt: float(pt.get("tau", pt.get("threshold", 0.0))))
    taus = [float(pt.get("tau", pt.get("threshold"))) for pt in sweep_sorted]
    assert taus[0] <= 0.05 + 1e-9 and taus[-1] >= 0.95 - 1e-9
    for prev_pt, cur_pt in zip(sweep_sorted, sweep_sorted[1:]):
        prev_rate = _metric_float(prev_pt, "cloud_rate", "cloud_escalation_rate", "escalation_rate", "cloud_fraction")
        cur_rate = _metric_float(cur_pt, "cloud_rate", "cloud_escalation_rate", "escalation_rate", "cloud_fraction")
        prev_cost = _metric_float(prev_pt, "cost_per_1k_usd", "cost_per_1k", "total_cost_per_1k_usd")
        cur_cost = _metric_float(cur_pt, "cost_per_1k_usd", "cost_per_1k", "total_cost_per_1k_usd")
        assert cur_rate <= prev_rate + 1e-9
        assert cur_cost <= prev_cost + 1e-6

    # 5. Exact CSV <-> JSON reconciliation (regenerated & checked-in)
    with regen_files["per_prompt_results.csv"].open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 150
    assert {str(r.get("id") or r.get("prompt_id")) for r in csv_rows} == bench_ids

    rec = reconcile_per_prompt_csv_with_hybrid_metrics(csv_rows, s_hybrid, tol=1e-6)
    csv_acc = rec["accuracy"]
    assert csv_acc == pytest.approx(acc_hybrid, abs=1e-6)
    assert rec["fpr"] == pytest.approx(fpr, abs=1e-6)
    assert rec["fnr"] == pytest.approx(fnr, abs=1e-6)

    checked_hybrid = _find_setup(_extract_setups_map(checked_in_metrics), "hybrid")
    assert _metric_float(checked_hybrid, "routing_accuracy", "accuracy") == pytest.approx(csv_acc, abs=1e-6)

    # 6. Provenance & visual plot validation
    summary_text = regen_files["router_eval_summary.md"].read_text(encoding="utf-8")
    metrics_dump = json.dumps(regen_metrics)
    for tag in ("[MEASURED]", "[MODELED FROM PROFILE]"):
        assert tag in summary_text and tag in metrics_dump
    svg_info = validate_svg_file(regen_files["pareto_frontier.svg"], feature="F18")
    assert "MEASURED" in svg_info["text"].upper() or "MODELED" in svg_info["text"].upper()
    validate_png_file(regen_files["pareto_frontier.png"], feature="F18")
    validate_png_file(regen_files["routing_diagnostics.png"], feature="F18")


@pytest.mark.tier4
@pytest.mark.feature("F1")
@pytest.mark.feature("F14")
@pytest.mark.feature("F16")
@pytest.mark.feature("F18")
def test_scenario_s11_mode2_live_runtime_benchmark_and_503_fault_accounting(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    backend_server_factory: Callable[..., LiveBackendProcess],
    eval_cli_runner: EvalCliRunner,
    evals_dir: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """S11: Mode 2 live runtime benchmark (e2e_live_bench.py) over 12 stratified prompts + 503 unconfigured fault handling."""
    backend, mock_openai, mock_search = clean_backend_mocks
    bench_rows = load_jsonl(
        require_path(evals_dir / "datasets" / "benchmark_prompts.jsonl", "F17", "benchmark_prompts.jsonl")
    )

    # 1. Stratified 12-prompt subset (2 per each of 6 buckets)
    per_bucket: dict[str, list[dict[str, Any]]] = {b: [] for b in EXPECTED_BENCHMARK_BUCKETS}
    for row in bench_rows:
        b = str(row["bucket"])
        if len(per_bucket[b]) < 2:
            per_bucket[b].append(row)
    subset_12 = [row for b in EXPECTED_BENCHMARK_BUCKETS for row in per_bucket[b]]
    assert len(subset_12) == 12
    subset_path = tmp_path / "stratified_12.jsonl"
    subset_path.write_text("\n".join(json.dumps(r) for r in subset_12) + "\n", encoding="utf-8")

    mock_openai.config.first_chunk_delay_s = 0.02
    mock_openai.config.include_usage = True
    mock_openai.config.prompt_tokens = 850
    mock_openai.config.completion_tokens = 180

    out_ok = tmp_path / "mode2_ok"
    res_ok = eval_cli_runner.run_live_benchmark(backend.base_url, subset_path, out_ok)
    assert res_ok.returncode == 0, (
        f"Mode 2 e2e_live_bench.py failed (rc={res_ok.returncode}):\n{res_ok.stdout}\n{res_ok.stderr}"
    )
    assert len(mock_openai.captured_requests) >= 4, (
        f"Expected >= 4 live cloud LLM calls in Mode 2, captured {len(mock_openai.captured_requests)}"
    )
    assert len(mock_search.captured_requests) >= 2

    ok_files = _read_output_artifacts(out_ok)
    ok_combined = "\n".join([res_ok.stdout, *ok_files.values()])
    assert "[LIVE_MEASURED]" in ok_combined, "Mode 2 output missing mandatory [LIVE_MEASURED] provenance tag"
    parsed_ok = _parse_first_json_artifact(ok_files, res_ok.stdout)
    if parsed_ok is not None:
        latency_vals = _collect_keyed_finite_numbers(parsed_ok, _LATENCY_KEY_RX)
        nonneg_vals = _collect_keyed_finite_numbers(parsed_ok, _NONNEG_KEY_RX)
        assert latency_vals, (
            f"Mode 2 live benchmark JSON missing latency/TTFT numeric fields: {parsed_ok!r}"
        )
        assert any(v > 0.0 for _, v in latency_vals), (
            f"Mode 2 live benchmark output reported no positive latency/TTFT values: {latency_vals}"
        )
        neg_violations = [(k, v) for k, v in nonneg_vals if v < 0.0]
        assert not neg_violations, (
            f"Mode 2 live benchmark output reported negative latency/cost/count fields: {neg_violations}"
        )
    else:
        lat_matches = [
            float(m.group(1))
            for m in re.finditer(
                r"(?:ttft|latency|total_ms|p50|p95)[^0-9\-\n]{0,20}(-?\d+(?:\.\d+)?)",
                ok_combined,
                re.IGNORECASE,
            )
        ]
        assert any(v > 0.0 for v in lat_matches), (
            f"Mode 2 live benchmark output reported no positive latency/TTFT values: {ok_combined[:400]!r}"
        )
        assert all(v >= 0.0 for v in lat_matches), (
            f"Mode 2 live benchmark output reported negative latency values: {lat_matches}"
        )

    # 2. Unconfigured 503 backend fault accounting (no unhandled traceback, no fabricated cloud success)
    unconf = backend_server_factory(configured=False)
    cloud_3 = [r for r in bench_rows if r["bucket"] in ("live_web_freshness", "multi_step_synthesis")][:3]
    cloud_subset_path = tmp_path / "cloud_3.jsonl"
    cloud_subset_path.write_text("\n".join(json.dumps(r) for r in cloud_3) + "\n", encoding="utf-8")

    out_503 = tmp_path / "mode2_503"
    res_503 = eval_cli_runner.run_live_benchmark(unconf.base_url, cloud_subset_path, out_503)
    fault_files = _read_output_artifacts(out_503)
    fault_combined = "\n".join([res_503.stdout, res_503.stderr, *fault_files.values()])
    assert "Traceback (most recent call last)" not in fault_combined, (
        f"Mode 2 crashed with unhandled Python traceback on HTTP 503:\n{fault_combined}"
    )
    assert re.search(r"503|LLM_PROVIDER_UNCONFIGURED|error|fail|unconfigured", fault_combined, re.IGNORECASE), (
        f"Mode 2 did not explicitly record 503 / LLM_PROVIDER_UNCONFIGURED failures:\n{fault_combined}"
    )


@pytest.mark.tier4
@pytest.mark.feature("F8")
@pytest.mark.feature("F9")
@pytest.mark.feature("F19")
@pytest.mark.feature("F22")
def test_scenario_s12_mode3_android_telemetry_import_and_docs_learning_continuity(
    eval_cli_runner: EvalCliRunner,
    repo_root: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """S12: Mode 3 24-record Android JSONL telemetry import + ON_DEVICE_VERIFICATION, LEARNING_GUIDE (F22), and README continuity."""
    # 1. Generate 24-record Android JSONL telemetry session across 4 operational profiles
    records: list[dict[str, Any]] = []
    turn = 0
    for i in range(6):
        turn += 1
        records.append(
            {
                "session_id": "s12-device-session",
                "turn_id": f"t-{turn:02d}",
                "timestamp_ms": 1764349200000 + turn * 1500,
                "device_model": "Pixel 9 Pro",
                "os_api_level": 35,
                "target": "LOCAL",
                "backend": "GPU",
                "primary_reason": "LOCAL_TRANSFORM",
                "router_latency_ms": 2.9,
                "ttft_ms": 95.0 + i * 10.0,
                "total_latency_ms": 320.0 + i * 40.0,
                "decode_tps": 24.0 + i * 1.0,
                "battery_level_pct": 88 - i,
                "thermal_effective_status": "NONE",
                "process_pss_mb": 420 + i * 5,
                "estimated_cost_usd": 0.0,
            }
        )
    for i in range(6):
        turn += 1
        records.append(
            {
                "session_id": "s12-device-session",
                "turn_id": f"t-{turn:02d}",
                "timestamp_ms": 1764349200000 + turn * 1500,
                "device_model": "Pixel 9 Pro",
                "os_api_level": 35,
                "target": "LOCAL",
                "backend": "CPU",
                "primary_reason": "LOCAL_SIMPLE_QA",
                "router_latency_ms": 3.4,
                "ttft_ms": 210.0 + i * 20.0,
                "total_latency_ms": 780.0 + i * 60.0,
                "decode_tps": 9.5 + i * 0.5,
                "battery_level_pct": 78 - i,
                "thermal_effective_status": "LIGHT",
                "process_pss_mb": 380 + i * 5,
                "estimated_cost_usd": 0.0,
            }
        )
    for i in range(6):
        turn += 1
        records.append(
            {
                "session_id": "s12-device-session",
                "turn_id": f"t-{turn:02d}",
                "timestamp_ms": 1764349200000 + turn * 1500,
                "device_model": "Pixel 9 Pro",
                "os_api_level": 35,
                "target": "CLOUD",
                "backend": None,
                "primary_reason": "CLOUD_COMPLEX_RESEARCH",
                "router_latency_ms": 3.1,
                "ttft_ms": 460.0 + i * 30.0,
                "total_latency_ms": 1650.0 + i * 100.0,
                "decode_tps": None,
                "battery_level_pct": 68 - i,
                "thermal_effective_status": "MODERATE",
                "process_pss_mb": 210 + i * 5,
                "estimated_cost_usd": 0.0085,
            }
        )
    for i in range(6):
        turn += 1
        records.append(
            {
                "session_id": "s12-device-session",
                "turn_id": f"t-{turn:02d}",
                "timestamp_ms": 1764349200000 + turn * 1500,
                "device_model": "Pixel 9 Pro",
                "os_api_level": 35,
                "target": "CLOUD",
                "backend": None,
                "primary_reason": "USER_DEEPENED",
                "router_latency_ms": 3.0,
                "ttft_ms": 500.0 + i * 30.0,
                "total_latency_ms": 1800.0 + i * 100.0,
                "decode_tps": None,
                "battery_level_pct": 60 - i,
                "thermal_effective_status": "NONE",
                "process_pss_mb": 225 + i * 5,
                "estimated_cost_usd": 0.0092,
            }
        )

    jsonl_path = tmp_path / "android_session_24.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    out_dir = tmp_path / "mode3_import"
    res = eval_cli_runner.run_android_import(jsonl_path, out_dir)
    assert res.returncode == 0, f"Mode 3 android_import.py failed (rc={res.returncode}):\n{res.stderr}"

    imp_files = _read_output_artifacts(out_dir)
    imp_combined = "\n".join([res.stdout, *imp_files.values()])
    assert "[LIVE_MEASURED]" in imp_combined
    for tok in ("LOCAL", "CLOUD", "GPU", "CPU"):
        assert tok in imp_combined.upper()
    assert "24" in imp_combined

    all_ttfts = [float(r["ttft_ms"]) for r in records]
    exp_p50 = compute_quantile(all_ttfts, 0.50)
    exp_p95 = compute_quantile(all_ttfts, 0.95)
    parsed_imp = _parse_first_json_artifact(imp_files, res.stdout)
    nums_imp = _collect_finite_numbers(parsed_imp) if parsed_imp is not None else [
        float(m.group(0)) for m in re.finditer(r"\b\d+(?:\.\d+)?\b", imp_combined)
    ]
    assert any(abs(v - exp_p50) <= 15.0 for v in nums_imp), f"TTFT P50 near {exp_p50:.1f} ms not found in importer output"
    assert any(abs(v - exp_p95) <= 25.0 for v in nums_imp), f"TTFT P95 near {exp_p95:.1f} ms not found in importer output"

    # 2. Documentation & Learning Continuity Audit (F19 + F22)
    ondev_doc_path = require_path(
        repo_root / "docs" / "ON_DEVICE_VERIFICATION.md", "F19", "docs/ON_DEVICE_VERIFICATION.md"
    )
    guide_path = require_path(repo_root / "docs" / "LEARNING_GUIDE.md", "F22", "docs/LEARNING_GUIDE.md")
    readme_path = require_path(repo_root / "README.md", "F22", "README.md")

    ondev_text = ondev_doc_path.read_text(encoding="utf-8")
    guide_text = guide_path.read_text(encoding="utf-8")
    readme_text = readme_path.read_text(encoding="utf-8")

    assert len(ondev_text) > 1_000 and len(guide_text) > 2_500 and len(readme_text) > 1_500
    for kw in ("adb", ".litertlm", "android_import.py", "jsonl", "[live_measured]"):
        assert kw in ondev_text.lower(), f"docs/ON_DEVICE_VERIFICATION.md missing `{kw}`"

    guide_low = guide_text.lower()
    for concept_group in (
        ("calibrat", "temperature"),
        ("leakage", "jaccard"),
        ("pareto",),
        ("ttft",),
        ("litert",),
        ("thermal", "adpf"),
        ("sse",),
        ("ssrf",),
        ("interview",),
    ):
        assert any(tok in guide_low for tok in concept_group), (
            f"docs/LEARNING_GUIDE.md missing concept group {concept_group}"
        )
    for subsystem in ("router_core", "backend", "evals", "android", "shared"):
        assert subsystem in guide_text

    # Zero broken relative Markdown links inside docs/LEARNING_GUIDE.md
    repo_resolved = repo_root.resolve()
    for lk in extract_markdown_links(guide_text):
        if lk["kind"] == "relative" and lk["clean_target"]:
            target = (guide_path.parent / lk["clean_target"]).resolve()
            assert target.is_relative_to(repo_resolved) and target.exists(), (
                f"docs/LEARNING_GUIDE.md:{lk['lineno']} broken link `{lk['raw_target']}`"
            )

    assert "docs/ON_DEVICE_VERIFICATION.md" in readme_text
    assert "docs/LEARNING_GUIDE.md" in readme_text
    assert "pareto_frontier" in readme_text.lower() or "make eval" in readme_text.lower()
