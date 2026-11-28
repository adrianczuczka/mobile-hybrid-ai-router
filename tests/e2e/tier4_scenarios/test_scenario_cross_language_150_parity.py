"""Tier 4 Real-World E2E Scenarios — Module 1: Cross-Language 150-Prompt & Golden Parity (S1-S3).

Exercises the complete hybrid routing stack end-to-end across Python `router_core`,
pure-JVM Kotlin `:router-core` (`RouterCliMain`), live FastAPI `/v1/route/explain`,
and the independent stdlib IEEE-754 float64 mathematical reference oracle.
"""

from __future__ import annotations

import collections
import math
import pathlib
import time
from typing import Any

import pytest

from tests.e2e.harness import (
    EXPECTED_BENCHMARK_BUCKETS,
    ROUTER_CLASSES,
    HttpSseClient,
    KotlinRouterRunner,
    LiveBackendProcess,
    MockOpenAIServer,
    MockSearchAndSsrfServer,
    RouterCoreAdapter,
    assert_structured_error_envelope,
    compute_quantile,
    extract_route_fields,
    load_json,
    load_jsonl,
    oracle_compute_router_probabilities,
    require_path,
    unwrap_golden_case,
)


@pytest.mark.tier4
@pytest.mark.feature("F1")
@pytest.mark.feature("F5")
@pytest.mark.feature("F6")
@pytest.mark.feature("F17")
@pytest.mark.feature("F21")
def test_scenario_s01_full_150_prompt_python_kotlin_oracle_batch_parity_and_sla(
    router_adapter: RouterCoreAdapter,
    kotlin_router_runner: KotlinRouterRunner,
    shared_dir: pathlib.Path,
    evals_dir: pathlib.Path,
    healthy_device_context: dict[str, Any],
) -> None:
    """S1: Full 150-prompt held-out benchmark batch parity across Python, Kotlin CLI, and math oracle + <20ms P95 SLA."""
    bench_rows = load_jsonl(
        require_path(evals_dir / "datasets" / "benchmark_prompts.jsonl", "F17", "benchmark_prompts.jsonl")
    )
    model_json = load_json(
        require_path(shared_dir / "router_model" / "router_model_v1.json", "F5", "router_model_v1.json")
    )
    assert len(bench_rows) == 150, f"Expected 150 held-out prompts, found {len(bench_rows)}"

    batch = [
        {
            "id": str(row["id"]),
            "prompt": str(row["prompt"]),
            "query": str(row["prompt"]),
            "privacy_mode": "strict_local",
            "device_context": healthy_device_context,
            "enable_cascade": True,
        }
        for row in bench_rows
    ]

    # 1. Warm up Python router (discard warmup timings)
    for row in bench_rows[:5]:
        router_adapter.route(
            str(row["prompt"]),
            privacy_mode="strict_local",
            device_context=healthy_device_context,
            enable_cascade=True,
        )

    # 2. Route all 150 prompts sequentially in Python with monotonic ns latency tracking
    py_results: list[dict[str, Any]] = []
    py_latencies_ms: list[float] = []
    for row in bench_rows:
        t0_ns = time.perf_counter_ns()
        dec = router_adapter.route(
            str(row["prompt"]),
            privacy_mode="strict_local",
            device_context=healthy_device_context,
            enable_cascade=True,
        )
        py_latencies_ms.append((time.perf_counter_ns() - t0_ns) / 1_000_000.0)
        py_results.append(dec)

    # 3. Execute all 150 prompts in a single Kotlin RouterCliMain batch call
    t_kt0 = time.perf_counter_ns()
    kt_results = kotlin_router_runner.run_batch(batch, timeout=120.0)
    single_batch_ms = (time.perf_counter_ns() - t_kt0) / 1_000_000.0

    assert len(py_results) == 150 and len(kt_results) == 150

    exact_target_matches = 0
    exact_reason_matches = 0
    first_target_mismatch: str | None = None
    first_reason_mismatch: str | None = None
    max_py_kt_delta = 0.0
    max_py_oracle_delta = 0.0
    max_kt_oracle_delta = 0.0
    kt_latencies_ms: list[float] = []

    for idx, (row, py, kt) in enumerate(zip(bench_rows, py_results, kt_results)):
        prompt = str(row["prompt"])
        pid = str(row["id"])
        oracle = oracle_compute_router_probabilities(model_json, prompt)

        if kt["target"] == py["target"]:
            exact_target_matches += 1
        elif first_target_mismatch is None:
            first_target_mismatch = f"{pid}: py={py['target']} vs kt={kt['target']}"

        if kt["primary_reason"] == py["primary_reason"]:
            exact_reason_matches += 1
        elif first_reason_mismatch is None:
            first_reason_mismatch = f"{pid}: py={py['primary_reason']} vs kt={kt['primary_reason']}"

        assert bool(kt["pii_detected"]) is bool(py["pii_detected"]), (
            f"[{pid}] pii_detected mismatch: py={py['pii_detected']} vs kt={kt['pii_detected']}"
        )
        if py["redacted_prompt"] is not None and kt["redacted_prompt"] is not None:
            assert kt["redacted_prompt"] == py["redacted_prompt"], (
                f"[{pid}] redacted_prompt mismatch: py={py['redacted_prompt']!r} vs kt={kt['redacted_prompt']!r}"
            )

        for label, probs in (("py", py["probabilities"]), ("kt", kt["probabilities"])):
            vals = [float(probs[c]) for c in ROUTER_CLASSES]
            assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in vals), (
                f"[{pid}/{label}] non-finite or out-of-range probabilities: {probs}"
            )
            assert abs(sum(vals) - 1.0) <= 1e-6, f"[{pid}/{label}] prob sum != 1.0: {sum(vals)}"

        for cls in ROUTER_CLASSES:
            p_py = float(py["probabilities"][cls])
            p_kt = float(kt["probabilities"][cls])
            p_or = float(oracle["probabilities"][cls])
            max_py_kt_delta = max(max_py_kt_delta, abs(p_py - p_kt))
            max_py_oracle_delta = max(max_py_oracle_delta, abs(p_py - p_or))
            max_kt_oracle_delta = max(max_kt_oracle_delta, abs(p_kt - p_or))

        max_py_kt_delta = max(max_py_kt_delta, abs(float(py["p_cloud"]) - float(kt["p_cloud"])))
        max_py_oracle_delta = max(max_py_oracle_delta, abs(float(py["p_cloud"]) - float(oracle["p_cloud"])))
        max_kt_oracle_delta = max(max_kt_oracle_delta, abs(float(kt["p_cloud"]) - float(oracle["p_cloud"])))

        if kt["router_latency_ms"] is not None and math.isfinite(kt["router_latency_ms"]):
            kt_latencies_ms.append(float(kt["router_latency_ms"]))

    assert exact_target_matches == 150, (
        f"Contract violation [F6]: Only {exact_target_matches}/150 targets matched ({first_target_mismatch})"
    )
    assert exact_reason_matches == 150, (
        f"Contract violation [F6]: Only {exact_reason_matches}/150 reasons matched ({first_reason_mismatch})"
    )
    assert max_py_kt_delta <= 1e-6, f"Contract violation [F6]: max Py<->Kt |Δp|={max_py_kt_delta:.3e} > 1e-6"
    assert max_py_oracle_delta <= 1e-6, f"Contract violation [F5]: max Py<->Oracle |Δp|={max_py_oracle_delta:.3e}"
    assert max_kt_oracle_delta <= 1e-6, f"Contract violation [F6]: max Kt<->Oracle |Δp|={max_kt_oracle_delta:.3e}"

    py_p95 = compute_quantile(py_latencies_ms[5:], 0.95)
    assert py_p95 < 20.0, f"Contract violation [F5]: Python warm P95 latency {py_p95:.2f} ms >= 20.0 ms"

    if len(kt_latencies_ms) >= 150:
        kt_p95 = compute_quantile(kt_latencies_ms[5:], 0.95)
        assert kt_p95 < 20.0, f"Contract violation [F6/F21]: Kotlin warm P95 latency {kt_p95:.2f} ms >= 20.0 ms"
    else:
        t_kt2 = time.perf_counter_ns()
        kt_double = kotlin_router_runner.run_batch(batch + batch, timeout=180.0)
        double_batch_ms = (time.perf_counter_ns() - t_kt2) / 1_000_000.0
        assert len(kt_double) == 300
        incremental_per_prompt = (double_batch_ms - single_batch_ms) / 150.0
        effective_ms = incremental_per_prompt if incremental_per_prompt > 0.0 else (single_batch_ms / 150.0)
        assert effective_ms < 20.0, (
            f"Contract violation [F6/F21]: Kotlin steady-state latency {effective_ms:.2f} ms/prompt >= 20.0 ms"
        )


@pytest.mark.tier4
@pytest.mark.feature("F1")
@pytest.mark.feature("F6")
@pytest.mark.feature("F7")
@pytest.mark.feature("F10")
@pytest.mark.feature("F11")
@pytest.mark.feature("F12")
@pytest.mark.feature("F13")
@pytest.mark.feature("F14")
@pytest.mark.feature("F21")
def test_scenario_s02_golden_conformance_three_way_parity_python_kotlin_fastapi(
    router_adapter: RouterCoreAdapter,
    kotlin_router_runner: KotlinRouterRunner,
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
    shared_dir: pathlib.Path,
) -> None:
    """S2: 4-way conformance parity (Golden == Python == Kotlin CLI == Live FastAPI /v1/route/explain) + Gradle JUnit."""
    backend, mock_openai, mock_search = clean_backend_mocks
    golden_doc = load_json(
        require_path(
            shared_dir / "conformance" / "golden_routing_cases.json",
            "F6",
            "shared/conformance/golden_routing_cases.json",
        )
    )
    raw_cases = golden_doc if isinstance(golden_doc, list) else golden_doc.get("cases", [])
    unwrapped = [unwrap_golden_case(c) for c in raw_cases if isinstance(c, dict)]
    assert len(unwrapped) >= 60, f"Expected >= 60 golden conformance vectors, got {len(unwrapped)}"

    pii_cases = [u for u in unwrapped if u["expected_pii_detected"] is True]
    cascade_cases = [u for u in unwrapped if u["cascade_local_output"] is not None]
    assert len(pii_cases) >= 10 and len(cascade_cases) >= 6

    kt_batch: list[dict[str, Any]] = []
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
            entry["mean_token_logprob"] = u["cascade_mean_token_logprob"]
        kt_batch.append(entry)

    kt_results = kotlin_router_runner.run_batch(kt_batch, timeout=120.0)
    assert len(kt_results) == len(unwrapped)

    non_rejected_verified = 0
    for u, kt in zip(unwrapped, kt_results):
        cid = u["id"]
        py = router_adapter.route(
            u["prompt"],
            privacy_mode=u["privacy_mode"],
            device_context=u["device_context"],
            enable_cascade=u["enable_cascade"],
        )
        api_resp = http_client.request_json(
            "POST",
            f"{backend.base_url}/v1/route/explain",
            body={
                "query": u["query"],
                "privacy_mode": u["privacy_mode"],
                "device_context": u["device_context"],
                "enable_cascade": u["enable_cascade"],
            },
        )
        req_id = api_resp.headers.get("x-request-id")
        assert req_id and req_id.strip(), f"[{cid}] /v1/route/explain missing X-Request-ID header"

        if u["expected_target"] == "REJECTED_INVALID_INPUT":
            assert py["target"] == "REJECTED_INVALID_INPUT" and py["primary_reason"] == "INVALID_EMPTY_PROMPT"
            assert kt["target"] == "REJECTED_INVALID_INPUT" and kt["primary_reason"] == "INVALID_EMPTY_PROMPT"
            if api_resp.status == 200:
                api_rej = extract_route_fields(api_resp.json_body)
                assert api_rej["target"] == "REJECTED_INVALID_INPUT"
                assert api_rej["primary_reason"] == "INVALID_EMPTY_PROMPT"
            else:
                assert_structured_error_envelope(
                    api_resp, expected_statuses=(400, 422), expected_retryable=False
                )
            continue

        non_rejected_verified += 1
        assert api_resp.status == 200 and isinstance(api_resp.json_body, dict), (
            f"[{cid}] /v1/route/explain returned HTTP {api_resp.status}: {api_resp.raw_body[:250]!r}"
        )
        api = extract_route_fields(api_resp.json_body)

        # 4-way equality: golden == py == kt == api
        if u["expected_target"] is not None:
            assert py["target"] == u["expected_target"] == kt["target"] == api["target"], (
                f"[{cid}] 4-way target mismatch: golden={u['expected_target']} py={py['target']} "
                f"kt={kt['target']} api={api['target']}"
            )
        if u["expected_primary_reason"] is not None:
            assert (
                py["primary_reason"]
                == u["expected_primary_reason"]
                == kt["primary_reason"]
                == api["primary_reason"]
            ), f"[{cid}] 4-way primary_reason mismatch"
        if u["expected_pii_detected"] is not None:
            assert (
                bool(py["pii_detected"])
                is bool(u["expected_pii_detected"])
                is bool(kt["pii_detected"])
                is bool(api["pii_detected"])
            ), f"[{cid}] 4-way pii_detected mismatch"
        if u["expected_redacted_prompt"] is not None:
            assert (
                py["redacted_prompt"]
                == u["expected_redacted_prompt"]
                == kt["redacted_prompt"]
                == api["redacted_prompt"]
            ), f"[{cid}] 4-way redacted_prompt mismatch"

        for cls in ROUTER_CLASSES:
            p_py = float(py["probabilities"][cls])
            p_kt = float(kt["probabilities"][cls])
            p_api = float(api["probabilities"][cls])
            assert abs(p_py - p_kt) <= 1e-6 and abs(p_py - p_api) <= 1e-6 and abs(p_kt - p_api) <= 1e-6
            if u["expected_probabilities"] and cls in u["expected_probabilities"]:
                assert abs(p_py - float(u["expected_probabilities"][cls])) <= 1e-6
        assert (
            abs(float(py["p_cloud"]) - float(kt["p_cloud"])) <= 1e-6
            and abs(float(py["p_cloud"]) - float(api["p_cloud"])) <= 1e-6
            and abs(float(kt["p_cloud"]) - float(api["p_cloud"])) <= 1e-6
        )
        if u["expected_p_cloud"] is not None:
            assert abs(float(py["p_cloud"]) - float(u["expected_p_cloud"])) <= 1e-6

        if u["cascade_local_output"] is not None:
            py_casc = router_adapter.evaluate_cascade(
                u["prompt"],
                u["cascade_local_output"],
                privacy_mode=u["privacy_mode"],
                device_context=u["device_context"],
                pii_has_high_risk=bool(py["has_high_risk_pii"]),
                cascade_hop=u["cascade_hop_count"],
                is_classification=u["cascade_is_classification"],
                mean_token_logprob=u["cascade_mean_token_logprob"],
            )
            assert py_casc["should_escalate"] is bool(u["expected_cascade_should_escalate"])
            assert "cascade" in kt, (
                f"[{cid}] Kotlin RouterCliMain omitted cascade result when local_output/local_response was supplied: {kt}"
            )
            assert kt["cascade"]["should_escalate"] is py_casc["should_escalate"]
            assert abs(kt["cascade"]["cascade_score"] - py_casc["cascade_score"]) <= 1e-6

    assert non_rejected_verified >= 59

    # Verify Kotlin :router-core Gradle JUnit conformance suite passes cleanly
    _, junit = kotlin_router_runner.run_gradle_conformance_tests()
    assert junit.total_tests > 0 and junit.failures == 0 and junit.errors == 0 and junit.skipped == 0

    # Pure local explain calls must trigger ZERO upstream LLM or web-search wire calls
    assert len(mock_openai.captured_requests) == 0
    assert len(mock_search.captured_requests) == 0


@pytest.mark.tier4
@pytest.mark.feature("F1")
@pytest.mark.feature("F5")
@pytest.mark.feature("F6")
@pytest.mark.feature("F16")
@pytest.mark.feature("F17")
def test_scenario_s03_six_bucket_real_world_routing_distribution_cost_and_parity(
    router_adapter: RouterCoreAdapter,
    kotlin_router_runner: KotlinRouterRunner,
    shared_dir: pathlib.Path,
    evals_dir: pathlib.Path,
    healthy_device_context: dict[str, Any],
) -> None:
    """S3: 6-bucket real-world routing distribution, zero-cost local invariant, hybrid savings, and Py<->Kt parity."""
    bench_rows = load_jsonl(
        require_path(evals_dir / "datasets" / "benchmark_prompts.jsonl", "F17", "benchmark_prompts.jsonl")
    )
    pricing = load_json(
        require_path(shared_dir / "router_model" / "pricing_v1.json", "F16", "pricing_v1.json")
    )
    assert len(bench_rows) == 150
    bucket_sizes = collections.Counter(str(r["bucket"]) for r in bench_rows)
    assert set(bucket_sizes.keys()) == set(EXPECTED_BENCHMARK_BUCKETS)
    assert all(bucket_sizes[b] == 25 for b in EXPECTED_BENCHMARK_BUCKETS)

    cloud_baseline_cost = router_adapter.estimate_cost(
        str(pricing["default_cloud_model"]),
        1000,
        350,
        search_provider=str(pricing.get("default_search_provider", "tavily_basic")),
        search_queries=2,
    )["total_cost_usd"]
    assert cloud_baseline_cost > 0.0

    batch = [
        {
            "id": str(row["id"]),
            "prompt": str(row["prompt"]),
            "query": str(row["prompt"]),
            "privacy_mode": "strict_local",
            "device_context": healthy_device_context,
            "enable_cascade": True,
        }
        for row in bench_rows
    ]
    kt_results = kotlin_router_runner.run_batch(batch, timeout=120.0)
    py_results = [
        router_adapter.route(
            str(row["prompt"]),
            privacy_mode="strict_local",
            device_context=healthy_device_context,
            enable_cascade=True,
        )
        for row in bench_rows
    ]

    py_bucket_targets: dict[str, collections.Counter[str]] = {
        b: collections.Counter() for b in EXPECTED_BENCHMARK_BUCKETS
    }
    kt_bucket_targets: dict[str, collections.Counter[str]] = {
        b: collections.Counter() for b in EXPECTED_BENCHMARK_BUCKETS
    }
    bucket_p_clouds: dict[str, list[float]] = {b: [] for b in EXPECTED_BENCHMARK_BUCKETS}
    hybrid_total_cost = 0.0

    for row, py, kt in zip(bench_rows, py_results, kt_results):
        bucket = str(row["bucket"])
        assert py["target"] == kt["target"], f"[{row['id']}] Py/Kt target mismatch: {py['target']} vs {kt['target']}"
        py_bucket_targets[bucket][py["target"]] += 1
        kt_bucket_targets[bucket][kt["target"]] += 1
        bucket_p_clouds[bucket].append(float(py["p_cloud"]))

        for side in (py, kt):
            probs = side["probabilities"]
            assert all(math.isfinite(float(probs[c])) and 0.0 <= float(probs[c]) <= 1.0 for c in ROUTER_CLASSES)
            assert abs(sum(float(probs[c]) for c in ROUTER_CLASSES) - 1.0) <= 1e-6
            assert math.isfinite(float(side["p_cloud"])) and 0.0 <= float(side["p_cloud"]) <= 1.0
            assert math.isfinite(float(side["confidence"])) and 0.5 - 1e-6 <= float(side["confidence"]) <= 1.0 + 1e-6
            assert math.isfinite(float(side["normalized_entropy"])) and 0.0 <= float(side["normalized_entropy"]) <= 1.0 + 1e-6

        est_cost = float(py["estimated_cost_usd"]) if py["estimated_cost_usd"] is not None else (
            0.0 if py["target"] == "LOCAL" else cloud_baseline_cost
        )
        if py["target"] == "LOCAL":
            assert est_cost == pytest.approx(0.0, abs=1e-12), (
                f"[{row['id']}] LOCAL-routed prompt has non-zero cost {est_cost}"
            )
        elif py["target"] == "LOCAL_THEN_CASCADE":
            cost_block = (py.get("raw") or {}).get("cost_estimate") or {}
            if isinstance(cost_block, dict) and "local_estimated_cost_usd" in cost_block:
                assert float(cost_block["local_estimated_cost_usd"]) == pytest.approx(0.0, abs=1e-12)
        elif py["target"] == "CLOUD":
            assert est_cost > 0.0, f"[{row['id']}] CLOUD-routed prompt reported non-positive cost {est_cost}"
        hybrid_total_cost += est_cost

    assert py_bucket_targets == kt_bucket_targets

    for local_bucket in ("rewrite_summarize", "classification_extraction", "simple_static_qa"):
        local_starts = py_bucket_targets[local_bucket]["LOCAL"] + py_bucket_targets[local_bucket]["LOCAL_THEN_CASCADE"]
        assert local_starts >= 21, (
            f"Bucket `{local_bucket}` started local on only {local_starts}/25 (< 21): {py_bucket_targets[local_bucket]}"
        )

    for cloud_bucket in ("live_web_freshness", "multi_step_synthesis"):
        cloud_cnt = py_bucket_targets[cloud_bucket]["CLOUD"]
        mean_pc = sum(bucket_p_clouds[cloud_bucket]) / 25.0
        assert cloud_cnt >= 21, (
            f"Bucket `{cloud_bucket}` escalated only {cloud_cnt}/25 (< 21): {py_bucket_targets[cloud_bucket]}"
        )
        assert mean_pc >= 0.70, f"Bucket `{cloud_bucket}` mean p_cloud={mean_pc:.3f} < 0.70"

    edge_local_starts = py_bucket_targets["edge_cases"]["LOCAL"] + py_bucket_targets["edge_cases"]["LOCAL_THEN_CASCADE"]
    edge_cloud = py_bucket_targets["edge_cases"]["CLOUD"]
    assert edge_local_starts >= 5 and edge_cloud >= 3, (
        f"edge_cases bucket lacks calibrated mixed discrimination: {py_bucket_targets['edge_cases']}"
    )

    always_cloud_150_cost = cloud_baseline_cost * 150.0
    assert 0.0 < hybrid_total_cost < always_cloud_150_cost, (
        f"Hybrid total cost ({hybrid_total_cost:.4f}) failed savings check vs always-cloud ({always_cloud_150_cost:.4f})"
    )
