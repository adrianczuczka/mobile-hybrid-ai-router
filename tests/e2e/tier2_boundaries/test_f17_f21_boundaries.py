"""Tier 2 Boundary & Corner-Case Tests: F17 through F21.

26 opaque-box boundary/edge/error/security tests:
- F17: 5 tests
- F18: 5 tests
- F19: 5 tests
- F20: 5 tests
- F21: 6 tests
"""

from __future__ import annotations

import csv
import json
import math
import pathlib
import re
from typing import Any, Callable

import pytest

from tests.e2e.harness import (
    ROUTER_CLASSES,
    AndroidSourceContractInspector,
    EvalCliRunner,
    GradleRunner,
    KotlinRouterRunner,
    LiveBackendProcess,
    RouterCoreAdapter,
    extract_eval_metric_float,
    extract_eval_setups_map,
    find_eval_setup,
    load_json,
    load_jsonl,
    oracle_word_trigram_jaccard,
    parse_junit_xml_dir,
    reconcile_per_prompt_csv_with_hybrid_metrics,
    require_path,
)

_LEAKAGE_PROGRAMMING_ERRORS: frozenset[str] = frozenset(
    {
        "TypeError",
        "AttributeError",
        "NameError",
        "KeyError",
        "ZeroDivisionError",
        "ImportError",
        "ModuleNotFoundError",
        "SyntaxError",
    }
)


def _write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> pathlib.Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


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


def _leakage_failed(probe: dict[str, Any]) -> bool:
    assert "error" not in probe, f"Leakage validator probe failed: {probe}"
    raised = probe.get("raised")
    if raised is not None:
        exc_type = str(raised.get("type") or "") if isinstance(raised, dict) else ""
        if exc_type in _LEAKAGE_PROGRAMMING_ERRORS:
            raise AssertionError(
                f"Leakage validator crashed with programming error (MUST fail loudly, never count as caught): {probe}"
            )
        if exc_type in ("ValueError", "AssertionError", "LeakageError", "DataLeakageError"):
            return True
        raise AssertionError(f"Leakage validator raised unexpected exception {exc_type!r}: {probe}")
    res = probe.get("result")
    if isinstance(res, bool):
        return not res
    if isinstance(res, dict):
        if res.get("passed") is False or res.get("ok") is False or res.get("is_clean") is False:
            return True
        if int(res.get("exact_overlap_count", 0) or 0) > 0:
            return True
        exact_overlaps = res.get("exact_overlaps")
        if isinstance(exact_overlaps, (list, tuple)) and len(exact_overlaps) > 0:
            return True
        violations = res.get("violations_above_threshold")
        if isinstance(violations, (list, tuple)) and len(violations) > 0:
            return True
        if float(res.get("max_trigram_jaccard", res.get("max_jaccard", 0.0)) or 0.0) >= 0.50:
            return True
    return False


_extract_setups_map = extract_eval_setups_map
_find_setup = find_eval_setup
_metric_float = extract_eval_metric_float


# =============================================================================
# Feature F17 Boundaries (5 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F17")
def test_f17_boundary_jaccard_leakage_checker_accepts_0_49_and_rejects_0_50(
    eval_cli_runner: EvalCliRunner,
    tmp_path: pathlib.Path,
) -> None:
    # Exact 49/100 = 0.49
    train_49 = " ".join(f"w{i}" for i in range(1, 52))
    bench_49 = train_49 + " " + " ".join(f"b{i}" for i in range(1, 52))
    assert oracle_word_trigram_jaccard(train_49, bench_49) == pytest.approx(0.49, abs=1e-12)

    # Exact 5/10 = 0.50
    train_50 = " ".join(f"w{i}" for i in range(1, 8))
    bench_50 = train_50 + " " + " ".join(f"b{i}" for i in range(1, 6))
    assert oracle_word_trigram_jaccard(train_50, bench_50) == pytest.approx(0.50, abs=1e-12)

    t49 = _write_jsonl(tmp_path / "t49.jsonl", [{"id": "t1", "prompt": train_49, "label": "LOCAL_SIMPLE_QA"}])
    b49 = _write_jsonl(tmp_path / "b49.jsonl", [{"id": "b1", "prompt": bench_49, "bucket": "simple_static_qa", "expected_target": "LOCAL"}])
    probe_49 = eval_cli_runner.run_leakage_validator_on_pair(t49, b49)
    assert not _leakage_failed(probe_49), f"Leakage checker falsely rejected Jaccard 0.49: {probe_49}"

    t50 = _write_jsonl(tmp_path / "t50.jsonl", [{"id": "t2", "prompt": train_50, "label": "LOCAL_SIMPLE_QA"}])
    b50 = _write_jsonl(tmp_path / "b50.jsonl", [{"id": "b2", "prompt": bench_50, "bucket": "simple_static_qa", "expected_target": "LOCAL"}])
    probe_50 = eval_cli_runner.run_leakage_validator_on_pair(t50, b50)
    assert _leakage_failed(probe_50), f"Leakage checker failed to reject Jaccard 0.50: {probe_50}"


@pytest.mark.tier2
@pytest.mark.feature("F17")
def test_f17_boundary_exact_normalized_overlap_with_case_whitespace_unicode_nfkc_caught(
    eval_cli_runner: EvalCliRunner,
    tmp_path: pathlib.Path,
) -> None:
    # Positive control: clean disjoint pair MUST pass
    clean_t = _write_jsonl(
        tmp_path / "clean_t.jsonl",
        [{"id": "t_clean", "prompt": "Summarize this release note clearly.", "label": "LOCAL_TRANSFORM"}],
    )
    clean_b = _write_jsonl(
        tmp_path / "clean_b.jsonl",
        [{"id": "b_clean", "prompt": "Compare 2026 GPU thermal benchmarks.", "bucket": "multi_step_synthesis", "expected_target": "CLOUD"}],
    )
    clean_probe = eval_cli_runner.run_leakage_validator_on_pair(clean_t, clean_b)
    assert not _leakage_failed(clean_probe), (
        f"Positive control failed: leakage checker falsely rejected disjoint prompts: {clean_probe}"
    )

    cases = [
        ("case_ws", "Summarize   this\t\nreport", "summarize this report"),
        ("nfkc", "Ｓｕｍｍａｒｉｚｅ this report", "summarize this report"),
    ]
    for slug, train_text, bench_text in cases:
        tp = _write_jsonl(tmp_path / f"{slug}_t.jsonl", [{"id": f"t_{slug}", "prompt": train_text, "label": "LOCAL_TRANSFORM"}])
        bp = _write_jsonl(tmp_path / f"{slug}_b.jsonl", [{"id": f"b_{slug}", "prompt": bench_text, "bucket": "rewrite_summarize", "expected_target": "LOCAL"}])
        probe = eval_cli_runner.run_leakage_validator_on_pair(tp, bp)
        assert _leakage_failed(probe), f"Leakage checker missed normalized exact overlap ({slug}): {probe}"


@pytest.mark.tier2
@pytest.mark.feature("F17")
def test_f17_boundary_short_prompt_under_3_words_handled_without_zero_division(
    eval_cli_runner: EvalCliRunner,
    tmp_path: pathlib.Path,
) -> None:
    tp = _write_jsonl(tmp_path / "short_t.jsonl", [{"id": "t1", "prompt": "Hello", "label": "LOCAL_SIMPLE_QA"}])
    bp = _write_jsonl(tmp_path / "short_b.jsonl", [{"id": "b1", "prompt": "Define TCP", "bucket": "simple_static_qa", "expected_target": "LOCAL"}])
    probe = eval_cli_runner.run_leakage_validator_on_pair(tp, bp)
    assert not _leakage_failed(probe), f"Disjoint short prompts crashed or failed leakage check: {probe}"

    bp_dup = _write_jsonl(tmp_path / "short_b_dup.jsonl", [{"id": "b2", "prompt": "hello", "bucket": "simple_static_qa", "expected_target": "LOCAL"}])
    probe_dup = eval_cli_runner.run_leakage_validator_on_pair(tp, bp_dup)
    assert _leakage_failed(probe_dup), "Identical 1-word normalized prompt must be caught as exact overlap"


@pytest.mark.tier2
@pytest.mark.feature("F17")
def test_f17_boundary_benchmark_edge_cases_bucket_contains_both_local_and_cloud_and_tricky_negatives(
    evals_dir: pathlib.Path,
) -> None:
    bench_rows = load_jsonl(
        require_path(evals_dir / "datasets" / "benchmark_prompts.jsonl", "F17", "benchmark_prompts.jsonl")
    )
    train_rows = load_jsonl(
        require_path(evals_dir / "datasets" / "router_train_val.jsonl", "F17", "router_train_val.jsonl")
    )

    edge_rows = [r for r in bench_rows if str(r.get("bucket") or r.get("stratum")) == "edge_cases"]
    assert len(edge_rows) == 25
    local_count = 0
    cloud_count = 0
    for r in edge_rows:
        lbl = str(
            r.get("expected_target") or r.get("expected_route") or r.get("expected_class") or r.get("label") or ""
        ).upper()
        if "LOCAL" in lbl:
            local_count += 1
        elif "CLOUD" in lbl:
            cloud_count += 1
    assert local_count >= 5 and cloud_count >= 5, (
        f"edge_cases bucket must balance LOCAL ({local_count}) and CLOUD ({cloud_count}) >= 5 each"
    )

    tricky_rx = re.compile(r"\b(202[4-9]|latest|today|compare|benchmark|news|price)\b", re.IGNORECASE)
    tricky_local = [
        r
        for r in train_rows
        if str(r.get("intent_class") or r.get("label") or r.get("class") or "").upper() == "LOCAL_TRANSFORM"
        and tricky_rx.search(str(r.get("prompt") or r.get("query") or r.get("text") or ""))
    ]
    assert len(tricky_local) >= 5, (
        f"Expected >= 5 tricky-negative LOCAL_TRANSFORM prompts in router_train_val.jsonl, found {len(tricky_local)}"
    )


@pytest.mark.tier2
@pytest.mark.feature("F17")
def test_f17_boundary_no_malformed_jsonl_lines_or_missing_schema_fields(
    evals_dir: pathlib.Path,
) -> None:
    for fname in ("router_train_val.jsonl", "benchmark_prompts.jsonl"):
        p = require_path(evals_dir / "datasets" / fname, "F17", f"evals/datasets/{fname}")
        raw_bytes = p.read_bytes()
        assert not raw_bytes.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM disallowed in {fname}"
        text = raw_bytes.decode("utf-8")
        lines = text.splitlines()
        assert lines, f"{fname} is empty"
        for lineno, line in enumerate(lines, 1):
            assert line.strip(), f"Blank interior line {lineno} in {fname}"
            obj = json.loads(line)
            assert isinstance(obj, dict), f"Line {lineno} in {fname} is not a JSON object"
            assert isinstance(obj.get("id"), str) and obj["id"].strip()
            prompt_val = obj.get("prompt") or obj.get("query") or obj.get("text")
            assert isinstance(prompt_val, str) and prompt_val.strip()


# =============================================================================
# Feature F18 Boundaries (5 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F18")
def test_f18_boundary_threshold_sweep_monotonicity_endpoints_0_05_and_0_95(
    evals_dir: pathlib.Path,
) -> None:
    metrics = load_json(
        require_path(evals_dir / "results" / "router_eval_metrics.json", "F18", "router_eval_metrics.json")
    )
    sweep = metrics.get("threshold_sweep") or metrics.get("pareto_sweep") or metrics.get("sweep")
    assert isinstance(sweep, list) and len(sweep) >= 10
    ordered = sorted(sweep, key=lambda pt: _metric_float(pt, "tau", "threshold"))
    assert _metric_float(ordered[0], "tau", "threshold") <= 0.05 + 1e-9
    assert _metric_float(ordered[-1], "tau", "threshold") >= 0.95 - 1e-9

    for a, b in zip(ordered, ordered[1:]):
        cloud_a = _metric_float(a, "cloud_rate", "cloud_escalation_rate", "escalation_rate", "cloud_fraction")
        cloud_b = _metric_float(b, "cloud_rate", "cloud_escalation_rate", "escalation_rate", "cloud_fraction")
        cost_a = _metric_float(a, "cost_per_1k_usd", "total_cost_per_1k_usd", "cost_per_1k")
        cost_b = _metric_float(b, "cost_per_1k_usd", "total_cost_per_1k_usd", "cost_per_1k")
        assert cloud_a >= cloud_b - 1e-9, f"Cloud rate increased with tau: {a} -> {b}"
        assert cost_a >= cost_b - 1e-9, f"Cost/1k increased with tau: {a} -> {b}"


@pytest.mark.tier2
@pytest.mark.feature("F18")
def test_f18_boundary_p95_gte_p50_and_total_latency_gte_ttft_for_all_setups(
    evals_dir: pathlib.Path,
) -> None:
    metrics = load_json(
        require_path(evals_dir / "results" / "router_eval_metrics.json", "F18", "router_eval_metrics.json")
    )
    setups = _extract_setups_map(metrics)
    assert len(setups) >= 4
    for name, data in setups.items():
        p50_tot = _metric_float(data, "p50_total_ms", "total_p50_ms", "p50_latency_ms", "p50_ms")
        p95_tot = _metric_float(data, "p95_total_ms", "total_p95_ms", "p95_latency_ms", "p95_ms")
        p50_ttft = _metric_float(data, "p50_ttft_ms", "ttft_p50_ms")
        p95_ttft = _metric_float(data, "p95_ttft_ms", "ttft_p95_ms")
        for val in (p50_tot, p95_tot, p50_ttft, p95_ttft):
            assert math.isfinite(val) and val >= 0.0, f"Invalid latency in setup {name}: {val}"
        assert p95_tot >= p50_tot - 1e-9, f"Setup {name}: p95_total < p50_total"
        assert p95_ttft >= p50_ttft - 1e-9, f"Setup {name}: p95_ttft < p50_ttft"
        assert p50_tot >= p50_ttft - 1e-9, f"Setup {name}: p50_total < p50_ttft"
        assert p95_tot >= p95_ttft - 1e-9, f"Setup {name}: p95_total < p95_ttft"


@pytest.mark.tier2
@pytest.mark.feature("F18")
def test_f18_boundary_cost_per_1k_includes_both_llm_and_search_cost_components(
    evals_dir: pathlib.Path,
    shared_dir: pathlib.Path,
) -> None:
    require_path(shared_dir / "router_model" / "pricing_v1.json", "F18", "pricing_v1.json")
    metrics = load_json(
        require_path(evals_dir / "results" / "router_eval_metrics.json", "F18", "router_eval_metrics.json")
    )
    setups = _extract_setups_map(metrics)
    always_local = _find_setup(setups, "local")
    always_cloud = _find_setup(setups, "cloud")

    assert _metric_float(always_local, "cost_per_1k_usd", "total_cost_per_1k_usd", "cost_per_1k") == pytest.approx(0.0, abs=1e-9)
    cloud_total = _metric_float(always_cloud, "cost_per_1k_usd", "total_cost_per_1k_usd", "cost_per_1k")
    assert cloud_total > 0.0
    if "llm_cost_per_1k_usd" in always_cloud and "search_cost_per_1k_usd" in always_cloud:
        assert float(always_cloud["llm_cost_per_1k_usd"]) > 0.0
        assert float(always_cloud["search_cost_per_1k_usd"]) >= 0.0
        assert cloud_total == pytest.approx(
            float(always_cloud["llm_cost_per_1k_usd"]) + float(always_cloud["search_cost_per_1k_usd"]),
            abs=1e-6,
        )


@pytest.mark.tier2
@pytest.mark.feature("F18")
def test_f18_boundary_per_prompt_csv_no_missing_values_and_matches_aggregate_accuracy(
    evals_dir: pathlib.Path,
) -> None:
    csv_path = require_path(evals_dir / "results" / "per_prompt_results.csv", "F18", "per_prompt_results.csv")
    metrics = load_json(
        require_path(evals_dir / "results" / "router_eval_metrics.json", "F18", "router_eval_metrics.json")
    )
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 150

    hybrid = _find_setup(_extract_setups_map(metrics), "hybrid")
    rec = reconcile_per_prompt_csv_with_hybrid_metrics(rows, hybrid, tol=1e-6)
    assert rec["accuracy"] == pytest.approx(rec["json_accuracy"], abs=1e-6)
    assert rec["fpr"] == pytest.approx(rec["json_fpr"], abs=1e-6)
    assert rec["fnr"] == pytest.approx(rec["json_fnr"], abs=1e-6)


@pytest.mark.tier2
@pytest.mark.feature("F18")
def test_f18_boundary_mode2_live_runner_handles_backend_503_gracefully(
    backend_server_factory: Callable[..., LiveBackendProcess],
    eval_cli_runner: EvalCliRunner,
    tmp_path: pathlib.Path,
) -> None:
    backend = backend_server_factory(configured=False)
    prompts_file = _write_jsonl(
        tmp_path / "cloud_2.jsonl",
        [
            {"id": "c1", "prompt": "What are today's latest 2026 AI hardware benchmarks?", "bucket": "live_web_freshness", "expected_target": "CLOUD"},
            {"id": "c2", "prompt": "Compare LiteRT-LM vs llama.cpp architecture trade-offs with citations.", "bucket": "multi_step_synthesis", "expected_target": "CLOUD"},
        ],
    )
    out_dir = tmp_path / "live_503_out"
    res = eval_cli_runner.run_live_benchmark(backend.base_url, prompts_file, out_dir)
    artifact_text, _ = _read_output_artifacts(out_dir)
    combined = res.stdout + "\n" + res.stderr + "\n" + artifact_text
    if res.returncode != 0:
        assert any(tok in combined for tok in ("503", "LLM_PROVIDER_UNCONFIGURED", "unconfigured", "error")), (
            f"Non-zero exit lacked diagnostic 503 context: {combined[:500]}"
        )
    else:
        # Must record explicit errors and NEVER fabricate successful cloud answers
        assert any(tok in combined.lower() for tok in ("503", "error", "failed", "unconfigured")), (
            f"Mode 2 runner exited 0 on 503 backend without recording failures: {combined[:500]}"
        )


# =============================================================================
# Feature F19 Boundaries (5 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F19")
def test_f19_boundary_android_import_rejects_empty_file_cleanly(
    eval_cli_runner: EvalCliRunner,
    tmp_path: pathlib.Path,
) -> None:
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("", encoding="utf-8")
    out_dir = tmp_path / "empty_out"
    res = eval_cli_runner.run_android_import(empty_file, out_dir)
    assert res.returncode != 0, "android_import.py must reject empty 0-byte JSONL with non-zero exit"
    combined = res.stdout + "\n" + res.stderr
    assert "ZeroDivisionError" not in combined and "IndexError" not in combined and "StatisticsError" not in combined
    assert combined.strip()


@pytest.mark.tier2
@pytest.mark.feature("F19")
def test_f19_boundary_android_import_handles_malformed_json_line_deterministically(
    eval_cli_runner: EvalCliRunner,
    tmp_path: pathlib.Path,
) -> None:
    valid_lines = [
        json.dumps(
            {
                "session_id": f"s-{i}",
                "device_model": "Pixel 9",
                "os_api_level": 35,
                "target": "LOCAL",
                "primary_reason": "LOCAL_TRANSFORM",
                "backend": "GPU",
                "router_latency_ms": 1.2,
                "ttft_ms": 110.0 + i * 5.0,
                "total_latency_ms": 400.0 + i * 20.0,
                "decode_tps": 16.0,
                "battery_level_pct": 85,
                "thermal_effective_status": "NONE",
            }
        )
        for i in range(5)
    ]
    corrupt_file = tmp_path / "corrupt.jsonl"
    corrupt_file.write_text("\n".join(valid_lines + ["{bad json line"]) + "\n", encoding="utf-8")
    out_dir = tmp_path / "corrupt_out"
    res = eval_cli_runner.run_android_import(corrupt_file, out_dir)
    artifact_text, files = _read_output_artifacts(out_dir)
    combined = res.stdout + "\n" + res.stderr + "\n" + artifact_text
    assert "Traceback (most recent call last)" not in combined
    if res.returncode == 0:
        parsed = _parse_first_json_artifact(files, res.stdout)
        if parsed is not None:
            counts = _extract_structured_counts(parsed)
            assert 5 in counts and 6 not in counts, (
                f"Expected 5 valid records (not 6) after skipping malformed JSON line; counts={counts}, parsed={parsed}"
            )
        else:
            count_lines = [
                ln
                for ln in combined.splitlines()
                if re.search(r"\b(count|records?|valid|total)\b", ln, re.IGNORECASE)
            ]
            assert any(re.search(r"(?<!\d)5(?!\d)", ln) for ln in count_lines)
            assert not any(re.search(r"(?<!\d)6(?!\d)", ln) for ln in count_lines)
    else:
        assert any(w in combined.lower() for w in ("json", "parse", "invalid", "malformed", "line"))


@pytest.mark.tier2
@pytest.mark.feature("F19")
def test_f19_boundary_android_import_single_record_quantile_computation(
    eval_cli_runner: EvalCliRunner,
    tmp_path: pathlib.Path,
) -> None:
    single = {
        "session_id": "solo-1",
        "device_model": "Pixel 9 Pro",
        "os_api_level": 35,
        "target": "LOCAL",
        "primary_reason": "LOCAL_SIMPLE_QA",
        "backend": "GPU",
        "router_latency_ms": 2.3,
        "ttft_ms": 142.5,
        "total_latency_ms": 610.0,
        "decode_tps": 18.4,
        "battery_level_pct": 75,
        "thermal_effective_status": "NONE",
    }
    in_file = _write_jsonl(tmp_path / "single.jsonl", [single])
    out_dir = tmp_path / "single_out"
    res = eval_cli_runner.run_android_import(in_file, out_dir)
    assert res.returncode == 0, f"Single-record import failed: {res.stderr}"
    artifact_text, _ = _read_output_artifacts(out_dir)
    combined = res.stdout + "\n" + artifact_text
    assert "[LIVE_MEASURED]" in combined
    assert "142.5" in combined and "610" in combined


@pytest.mark.tier2
@pytest.mark.feature("F19")
def test_f19_boundary_android_import_rejects_negative_latencies_or_impossible_values(
    eval_cli_runner: EvalCliRunner,
    tmp_path: pathlib.Path,
) -> None:
    bad_record = {
        "session_id": "bad-1",
        "device_model": "Pixel 9",
        "os_api_level": 35,
        "target": "LOCAL",
        "primary_reason": "LOCAL_TRANSFORM",
        "backend": "GPU",
        "router_latency_ms": -1.0,
        "ttft_ms": -50.0,
        "total_latency_ms": -10.0,
        "battery_level_pct": 150,
    }
    in_file = _write_jsonl(tmp_path / "invalid_bounds.jsonl", [bad_record])
    out_dir = tmp_path / "invalid_out"
    res = eval_cli_runner.run_android_import(in_file, out_dir)
    artifact_text, _ = _read_output_artifacts(out_dir)
    combined = res.stdout + "\n" + res.stderr + "\n" + artifact_text
    assert "-50.0" not in combined or res.returncode != 0, (
        f"Importer emitted negative latency into report instead of rejecting invalid record: {combined[:500]}"
    )


@pytest.mark.tier2
@pytest.mark.feature("F19")
def test_f19_boundary_android_import_handles_optional_null_fields_for_cloud_and_api29(
    eval_cli_runner: EvalCliRunner,
    tmp_path: pathlib.Path,
) -> None:
    records = [
        {
            "session_id": f"cloud-{i}",
            "device_model": "Pixel 4a",
            "os_api_level": 29,
            "target": "CLOUD",
            "primary_reason": "CLOUD_COMPLEX_RESEARCH",
            "backend": None,
            "router_latency_ms": 1.8 + 0.1 * i,
            "ttft_ms": 420.0 + 15.0 * i,
            "total_latency_ms": 1800.0 + 40.0 * i,
            "decode_tps": None,
            "thermal_headroom": None,
            "process_pss_mb": None,
            "battery_level_pct": 65,
            "thermal_effective_status": "NONE",
        }
        for i in range(6)
    ]
    in_file = _write_jsonl(tmp_path / "cloud_nulls.jsonl", records)
    out_dir = tmp_path / "cloud_nulls_out"
    res = eval_cli_runner.run_android_import(in_file, out_dir)
    assert res.returncode == 0, f"android_import.py failed on nullable API-29/Cloud fields: {res.stderr}"
    artifact_text, _ = _read_output_artifacts(out_dir)
    combined = res.stdout + "\n" + artifact_text
    assert "[LIVE_MEASURED]" in combined


# =============================================================================
# Feature F20 Boundaries (5 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F20")
def test_f20_boundary_empty_prompt_and_in_flight_submission_guard_in_app_ui(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    app_sources = android_static_inspector.read_module_sources("app", "main")
    assert app_sources, "Contract violation [F20]: No Kotlin sources found in android/app/src/main"
    combined = "\n".join(app_sources.values())

    # Prompt bar & ViewModel must guard blank/whitespace input submission
    assert re.search(r"\b(?:isBlank|isNotBlank)\s*\(", combined), (
        "Contract violation [F20]: `:app` UI/ViewModel must guard empty/whitespace prompt submission via isBlank()/isNotBlank()."
    )
    # In-flight loading/streaming/cancellation guard prevents overlapping duplicate submissions
    assert re.search(
        r"\b(?:isLoading|isStreaming|isGenerating|isSending|isBusy|activeJob|cancel)\b",
        combined,
    ), (
        "Contract violation [F20]: `:app` UI/ViewModel must track in-flight generation state or cancellation."
    )
    # Message card expandable rationale/features/TTFT/latency/cost readout (PROJECT.md § 2 F20)
    assert re.search(r"(rationale|explanation|topFeatures|primaryReason|reasonCode)", combined, re.IGNORECASE)
    assert re.search(r"(ttft|latency)", combined, re.IGNORECASE)
    assert re.search(r"cost", combined, re.IGNORECASE)

    summary = parse_junit_xml_dir(
        android_dir / "app" / "build" / "test-results" / "testDebugUnitTest",
        feature="F20",
    )
    assert summary.total_tests > 0 and summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    input_guard_tests = [
        tc
        for tc in summary.testcases
        if re.search(
            r"(blank|empty|whitespace|invalid.?input|in.?flight|cancel|submit|send|ui.?state|rationale)",
            tc.name,
            re.IGNORECASE,
        )
    ]
    assert input_guard_tests, (
        "Contract violation [F20]: Expected passing `:app` unit test verifying blank-prompt/UI-state submission boundary; "
        f"saw {[tc.name for tc in summary.testcases]}"
    )


@pytest.mark.tier2
@pytest.mark.feature("F20")
def test_f20_boundary_telemetry_demo_simulator_override_isolated_from_real_collector(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    app_sources = android_static_inspector.read_module_sources("app", "main")
    tel_sources = android_static_inspector.read_module_sources("telemetry", "main")
    assert app_sources and tel_sources
    app_combined = "\n".join(app_sources.values())
    tel_combined = "\n".join(tel_sources.values())

    # `:app` must expose toggleable demo simulator override over DeviceContext stress signals
    assert re.search(r"(simulat|demo)", app_combined, re.IGNORECASE), (
        "Contract violation [F20]: `:app` live Telemetry Bar must include a demo simulator toggle."
    )
    assert re.search(r"(override|toggle|enabled|active|preset)", app_combined, re.IGNORECASE), (
        "Contract violation [F20]: Demo simulator must support toggling override ON/OFF."
    )
    assert "DeviceContext" in app_combined
    assert re.search(r"(thermal|battery|offline|memory|network)", app_combined, re.IGNORECASE)

    # Strict architectural boundary: `:telemetry` real hardware collector MUST stay clean of demo overrides
    assert not re.search(
        r"\b(?:DemoTelemetry|TelemetrySimulator|SimulatedTelemetry|demoMode|simulatorEnabled|isDemoMode)\b",
        tel_combined,
    ), (
        "Contract violation [F20]: Demo simulator override logic leaked into real `:telemetry` collector module!"
    )

    summary = parse_junit_xml_dir(
        android_dir / "app" / "build" / "test-results" / "testDebugUnitTest",
        feature="F20",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    assert summary.matching_testcases(
        r"(simulat|demo.?mode|demo.?telemetry|telemetry.?override|override.?telemetry|telemetry.?bar|stress.?override)"
    ), (
        "Contract violation [F20]: Expected passing `:app` unit test covering telemetry demo-simulator override ON/OFF; "
        f"saw {[f'{tc.classname}.{tc.name}' for tc in summary.testcases]}"
    )


@pytest.mark.tier2
@pytest.mark.feature("F20")
def test_f20_boundary_app_cloud_sse_client_handles_contract_error_and_done_events(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    app_sources = android_static_inspector.read_module_sources("app", "main")
    client_texts = [
        txt for p, txt in app_sources.items() if "CloudResearchClient" in p.name or "CloudResearchClient" in txt
    ]
    assert client_texts, "Contract violation [F20]: `CloudResearchClient` missing in android/app/src/main"
    combined = "\n".join(client_texts)
    assert "/v1/research/stream" in combined
    assert "text/event-stream" in combined or "X-Request-ID" in combined, (
        "Contract violation [F20]: `CloudResearchClient` must declare `text/event-stream` or `X-Request-ID` contract headers."
    )
    for ev_name in ("status", "sources", "delta", "done", "error"):
        assert ev_name in combined, f"CloudResearchClient missing SSE event `{ev_name}` handling"

    summary = parse_junit_xml_dir(
        android_dir / "app" / "build" / "test-results" / "testDebugUnitTest",
        feature="F20",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    assert summary.matching_testcases(r"(sse|stream|cloudresearch|researchclient)"), (
        f"Contract violation [F20]: Expected passing `:app` CloudResearchClient SSE test; saw {[tc.name for tc in summary.testcases]}"
    )


@pytest.mark.tier2
@pytest.mark.feature("F20")
def test_f20_boundary_app_offline_and_privacy_block_ui_states_handled_in_orchestrator(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    app_sources = android_static_inspector.read_module_sources("app", "main")
    combined = "\n".join(app_sources.values())
    assert "HybridQueryOrchestrator" in combined
    for code in ("BLOCKED_PRIVACY_NO_LOCAL", "UNAVAILABLE_OFFLINE_NO_LOCAL"):
        assert code in combined, f"`:app` orchestrator missing handling for `{code}`"

    summary = parse_junit_xml_dir(
        android_dir / "app" / "build" / "test-results" / "testDebugUnitTest",
        feature="F20",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    assert summary.matching_testcases(
        r"((?:privacy|pii|strict|offline|captive).*(?:block|unavail|no.?local|deny|prevent|refus)"
        r"|(?:block|unavail|no.?local).*(?:privacy|pii|strict|offline|captive))"
    ), (
        f"Contract violation [F20]: Expected passing `:app` offline/privacy block UI state test; saw {[tc.name for tc in summary.testcases]}"
    )


@pytest.mark.tier2
@pytest.mark.feature("F20")
def test_f20_boundary_privacy_mode_pill_settings_and_invalid_backend_url_handling(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    app_sources = android_static_inspector.read_module_sources("app", "main")
    assert app_sources
    combined = "\n".join(app_sources.values())

    # All 3 canonical privacy modes wired in `:app` UI/Settings
    assert "PrivacyMode" in combined, "Contract violation [F20]: `:app` must bind shared `PrivacyMode`"
    for mode_pat in (
        r"(STRICT_LOCAL|strict_local)",
        r"(REDACT_THEN_CLOUD|redact_then_cloud)",
        r"(ALLOW_CLOUD|allow_cloud)",
    ):
        assert re.search(mode_pat, combined), (
            f"Contract violation [F20]: `:app` Privacy Mode pill missing `{mode_pat}`"
        )

    # Settings configurable backend base URL with normalization / invalid-URL safety
    assert re.search(r"(baseUrl|backendUrl|serverUrl|apiBaseUrl)", combined, re.IGNORECASE), (
        "Contract violation [F20]: `:app` Settings/AppContainer must expose configurable backend base URL."
    )
    assert re.search(
        r"(trimEnd|trim\s*\(|startsWith\s*\(\s*\"http|URL\s*\(|URI\s*\(|toHttpUrlOrNull|IllegalArgumentException|MalformedURLException|valid|sanitize|default)",
        combined,
        re.IGNORECASE,
    ), (
        "Contract violation [F20]: `:app` must normalize/validate backend base URL without crashing on malformed Settings input."
    )

    # Model Manager sheet & clickable citations surface (PROJECT.md § 2 F20)
    assert re.search(r"\b(?:ModelManager|ModelCatalog)\b", combined), (
        "Contract violation [F20]: `:app` Model Manager sheet must bind `:ondevice-llm` ModelManager/ModelCatalog."
    )
    assert re.search(r"(sheet|dialog|modal|settings)", combined, re.IGNORECASE)
    assert re.search(r"(UriHandler|ACTION_VIEW|openUri|citation)", combined, re.IGNORECASE)

    summary = parse_junit_xml_dir(
        android_dir / "app" / "build" / "test-results" / "testDebugUnitTest",
        feature="F20",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    assert summary.matching_testcases(
        r"(settings|base.?url|backend.?url|invalid.?url|privacy.?mode|model.?manager|model.?sheet)"
    ), (
        "Contract violation [F20]: Expected passing `:app` unit test covering Privacy Mode / Settings URL / Model Manager state; "
        f"saw {[f'{tc.classname}.{tc.name}' for tc in summary.testcases]}"
    )


# =============================================================================
# Feature F21 Boundaries (6 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F21")
def test_f21_boundary_router_cli_empty_and_whitespace_input_returns_invalid_empty_prompt(
    kotlin_router_runner: KotlinRouterRunner,
    healthy_device_context: dict[str, Any],
) -> None:
    for blank in ("", "   \n\t  "):
        kt = kotlin_router_runner.run_single(
            blank, privacy_mode="strict_local", device_context=healthy_device_context
        )
        assert kt["primary_reason"] == "INVALID_EMPTY_PROMPT"
        assert kt["target"] not in ("LOCAL", "CLOUD", "LOCAL_THEN_CASCADE")


@pytest.mark.tier2
@pytest.mark.feature("F21")
def test_f21_boundary_router_cli_unicode_emoji_and_cjk_parity_within_1e_6(
    router_adapter: RouterCoreAdapter,
    kotlin_router_runner: KotlinRouterRunner,
    healthy_device_context: dict[str, Any],
) -> None:
    prompt = "🚀 Café naïve résumé — 日本語 & العربية & 2026 benchmarks vs trade-offs? Contact alice@example.com"
    py = router_adapter.route(
        prompt, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    kt = kotlin_router_runner.run_single(
        prompt, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    assert kt["target"] == py["target"]
    assert kt["primary_reason"] == py["primary_reason"]
    assert kt["pii_detected"] is py["pii_detected"]
    assert kt["redacted_prompt"] == py["redacted_prompt"]
    for cls_name in ROUTER_CLASSES:
        assert abs(kt["probabilities"][cls_name] - py["probabilities"][cls_name]) <= 1e-6


@pytest.mark.tier2
@pytest.mark.feature("F21")
def test_f21_boundary_router_cli_extreme_long_prompt_and_capped_token_ratio(
    router_adapter: RouterCoreAdapter,
    kotlin_router_runner: KotlinRouterRunner,
    healthy_device_context: dict[str, Any],
) -> None:
    long_prompt = "Analyze system trade-offs in distributed edge caching. " * 275
    assert len(long_prompt) > 14_000
    py = router_adapter.route(
        long_prompt, privacy_mode="strict_local", device_context=healthy_device_context
    )
    kt = kotlin_router_runner.run_single(
        long_prompt, privacy_mode="strict_local", device_context=healthy_device_context
    )
    assert py["target"] == "CLOUD" and kt["target"] == "CLOUD"
    assert py["primary_reason"] == "PROMPT_TOO_LONG_FOR_LOCAL"
    assert kt["primary_reason"] == "PROMPT_TOO_LONG_FOR_LOCAL"
    assert all(math.isfinite(p) for p in kt["probabilities"].values())
    assert abs(sum(kt["probabilities"].values()) - 1.0) <= 1e-6
    for cls_name in ROUTER_CLASSES:
        assert abs(kt["probabilities"][cls_name] - py["probabilities"][cls_name]) <= 1e-6


@pytest.mark.tier2
@pytest.mark.feature("F21")
def test_f21_boundary_router_cli_punctuation_only_and_zero_vocab_oov_prompt(
    router_adapter: RouterCoreAdapter,
    kotlin_router_runner: KotlinRouterRunner,
    healthy_device_context: dict[str, Any],
) -> None:
    for prompt in ("??? !!! --- /// ~~~", "xqzwvkj pqlmnrt zzzqqq"):
        py = router_adapter.route(
            prompt, privacy_mode="strict_local", device_context=healthy_device_context
        )
        kt = kotlin_router_runner.run_single(
            prompt, privacy_mode="strict_local", device_context=healthy_device_context
        )
        assert kt["target"] == py["target"]
        assert kt["primary_reason"] == py["primary_reason"]
        assert all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in kt["probabilities"].values())
        assert abs(sum(kt["probabilities"].values()) - 1.0) <= 1e-6
        for cls_name in ROUTER_CLASSES:
            assert abs(kt["probabilities"][cls_name] - py["probabilities"][cls_name]) <= 1e-6


@pytest.mark.tier2
@pytest.mark.feature("F21")
def test_f21_boundary_router_cli_malformed_json_input_exits_nonzero_with_clean_error(
    kotlin_router_runner: KotlinRouterRunner,
) -> None:
    res = kotlin_router_runner.run_raw_stdin("{broken json")
    assert res.returncode != 0
    assert (res.stderr + res.stdout).strip()


@pytest.mark.tier2
@pytest.mark.feature("F21")
def test_f21_boundary_router_core_runtime_classpath_has_zero_android_artifacts(
    gradle_runner: GradleRunner,
) -> None:
    for config in ("compileClasspath", "runtimeClasspath"):
        res = gradle_runner.run_tasks(
            ":router-core:dependencies",
            extra_args=("--configuration", config),
            use_cache=True,
            timeout=240.0,
        )
        assert res.returncode == 0, f"Gradle dependencies failed for {config}: {res.stderr[-1500:]}"
        for forbidden in ("com.android.", "androidx.", "com.google.android.", "android.jar", "litertlm"):
            assert forbidden not in res.stdout, (
                f"Contract violation [F21]: `:router-core` {config} leaks Android artifact `{forbidden}`!"
            )
