"""Tier 3 Cross-Feature Pairwise Tests — Cross-Language Parity, API/SSE, Android, Evals & Docs.

Tests 15 genuinely distinct pairwise combinations across Python<->Kotlin parity (F6/F21),
FastAPI /v1/* REST+SSE wire & SSRF/Citation/Pricing composition (F14-F16), Android module
boundaries (F2-F4/F9/F19-F20), Eval datasets/benchmarks/Pareto (F17-F18), and F22 Learning Guide
cross-document integrity.
Every test carries `@pytest.mark.tier3` and >= 2 distinct `@pytest.mark.feature(...)` markers.
"""

from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
import pathlib
import re
import struct
import zipfile
from typing import Any, Callable

import pytest

from tests.e2e.harness import (
    EXPECTED_BENCHMARK_BUCKETS,
    ROUTER_CLASSES,
    SSRF_CANARY_TOKEN,
    AndroidSourceContractInspector,
    EvalCliRunner,
    GradleRunner,
    HttpSseClient,
    KotlinRouterRunner,
    LiveBackendProcess,
    MockOpenAIServer,
    MockSearchAndSsrfServer,
    RouterCoreAdapter,
    assert_structured_error_envelope,
    compute_quantile,
    extract_concrete_repo_paths,
    extract_eval_metric_float,
    extract_eval_setups_map,
    extract_markdown_links,
    extract_route_fields,
    find_eval_setup,
    is_gitignored_or_build_generated_path,
    load_json,
    load_jsonl,
    make_device_context,
    oracle_compute_router_probabilities,
    parse_junit_xml_dir,
    reconcile_per_prompt_csv_with_hybrid_metrics,
    require_path,
    sha256_file,
    validate_json_with_schema,
    validate_png_file,
    validate_svg_file,
)


def _build_proofread_long_email(target_len: int) -> str:
    prefix = 'Proofread and tighten this release summary draft for alice@example.com:\n"'
    filler = " Please confirm every migration step is documented cleanly before cutting the tag."
    closing = '"'
    budget = target_len - len(prefix) - len(closing)
    body = (filler * ((budget // len(filler)) + 2))[:budget]
    text = f"{prefix}{body}{closing}"
    assert len(text) == target_len
    return text


def _assert_route_parity(
    a: dict[str, Any], b: dict[str, Any], label: str, tol: float = 1e-6
) -> None:
    assert a["target"] == b["target"], f"[{label}] target mismatch: {a['target']} vs {b['target']}"
    assert a["primary_reason"] == b["primary_reason"], (
        f"[{label}] primary_reason mismatch: {a['primary_reason']} vs {b['primary_reason']}"
    )
    assert bool(a["pii_detected"]) is bool(b["pii_detected"]), (
        f"[{label}] pii_detected mismatch: {a['pii_detected']} vs {b['pii_detected']}"
    )
    assert set(a["pii_categories"]) == set(b["pii_categories"]), (
        f"[{label}] pii_categories mismatch: {a['pii_categories']} vs {b['pii_categories']}"
    )
    assert set(a["warnings"]) == set(b["warnings"]), (
        f"[{label}] warnings mismatch: {a['warnings']} vs {b['warnings']}"
    )
    if a["sanitized_query"] is not None and b["sanitized_query"] is not None:
        assert a["sanitized_query"] == b["sanitized_query"], (
            f"[{label}] sanitized_query mismatch: {a['sanitized_query']!r} vs {b['sanitized_query']!r}"
        )
    for cls in ROUTER_CLASSES:
        pa = float(a["probabilities"][cls])
        pb = float(b["probabilities"][cls])
        assert abs(pa - pb) <= tol, f"[{label}] prob[{cls}] delta={abs(pa - pb):.3e} > {tol}"
    assert abs(float(a["p_cloud"]) - float(b["p_cloud"])) <= tol, (
        f"[{label}] p_cloud delta={abs(a['p_cloud'] - b['p_cloud']):.3e} > {tol}"
    )
    assert abs(float(a["normalized_entropy"]) - float(b["normalized_entropy"])) <= tol, (
        f"[{label}] entropy delta={abs(a['normalized_entropy'] - b['normalized_entropy']):.3e} > {tol}"
    )


def _find_model_pricing(pricing_doc: dict[str, Any], model_id: str) -> dict[str, Any]:
    for container_key in ("llm_models", "models", "cloud_models"):
        container = pricing_doc.get(container_key)
        if isinstance(container, dict) and model_id in container:
            entry = container[model_id]
            if isinstance(entry, dict):
                return entry
        elif isinstance(container, list):
            for entry in container:
                if isinstance(entry, dict) and (
                    entry.get("model_id") == model_id or entry.get("id") == model_id
                ):
                    return entry
    raise AssertionError(f"Model {model_id!r} not found in shared/router_model/pricing_v1.json")


def _extract_rate(entry: dict[str, Any], kind: str) -> float:
    keys = (
        ("input_per_1m_usd", "input_usd_per_1m", "prompt_per_1m_usd", "input_cost_per_1m_usd")
        if kind == "input"
        else ("output_per_1m_usd", "output_usd_per_1m", "completion_per_1m_usd", "output_cost_per_1m_usd")
    )
    for k in keys:
        if entry.get(k) is not None:
            return float(entry[k])
    raise AssertionError(f"Missing {kind} rate in pricing entry: {entry}")


def _citation_index(c: dict[str, Any]) -> int:
    for k in ("index", "id", "citation_id", "number"):
        if c.get(k) is not None:
            return int(c[k])
    raise AssertionError(f"Citation missing index key: {c}")


_extract_setups_map = extract_eval_setups_map
_find_setup = find_eval_setup
_metric_float = extract_eval_metric_float


def _collect_positive_numbers(obj: Any) -> list[float]:
    found: list[float] = []
    if isinstance(obj, dict):
        for v in obj.values():
            found.extend(_collect_positive_numbers(v))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_collect_positive_numbers(item))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        val = float(obj)
        if math.isfinite(val) and val > 0.0:
            found.append(val)
    return found


# -----------------------------------------------------------------------------
# Test #16: Py <-> Kt Parity Across Combined PII + Policy + ML Matrix (8 Cases)
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F6")
@pytest.mark.feature("F10")
@pytest.mark.feature("F11")
@pytest.mark.feature("F5")
def test_pair_py_kt_parity_combined_pii_policy_precedence_and_ml_matrix(
    router_adapter: RouterCoreAdapter,
    kotlin_router_runner: KotlinRouterRunner,
) -> None:
    """Pair #16: 8-case Python<->Kotlin parity matrix crossing checksum PII, L2-L6 policy, and ML."""
    p_modcloud, _ = router_adapter.find_prompt_in_p_cloud_band(0.625, 0.765, max_freshness=0.64)
    long_email = _build_proofread_long_email(3120)

    specs: list[tuple[str, str, str, dict[str, Any], str, str | None]] = [
        (
            "cc_severe_strict",
            "Summarize note for card 4532-0151-1283-0366: team finished tests.",
            "strict_local",
            make_device_context(thermal_status="SEVERE", thermal_effective_status="SEVERE"),
            "LOCAL",
            "PRIVACY_PII_FORCED_LOCAL",
        ),
        (
            "cc_severe_redact",
            "Summarize note for card 4532-0151-1283-0366: team finished tests.",
            "redact_then_cloud",
            make_device_context(thermal_status="SEVERE", thermal_effective_status="SEVERE"),
            "CLOUD",
            "THERMAL_SEVERE_OFFLOAD_CLOUD",
        ),
        (
            "iban_lowmem_allow",
            "Rewrite draft for IBAN DE89 3704 0044 0532 0130 00: update deployed.",
            "allow_cloud",
            make_device_context(low_memory=True, avail_mem_mb=256),
            "CLOUD",
            "LOW_MEMORY_OFFLOAD_CLOUD",
        ),
        (
            "aba_poornet_redact",
            f"{p_modcloud} Bank routing number 021000021.",
            "redact_then_cloud",
            make_device_context(transport="CELLULAR", is_metered=True, downstream_kbps=180),
            "",  # exact target checked against Py<->Kt + POOR_NETWORK_LOCAL_BIAS + PRIVACY_PII_REDACTED
            None,
        ),
        (
            "ssn_captive_redact",
            "What is the current spot price of gold per ounce today for alice@example.com (SSN 123-45-6789)?",
            "redact_then_cloud",
            make_device_context(is_connected=True, is_validated=False, transport="WIFI"),
            "LOCAL",
            "OFFLINE_FORCED_LOCAL",
        ),
        (
            "apikey_off_unload_strict",
            "Rotate ghp_1234567890abcdefghijklmnopqrstuvwxyz immediately.",
            "strict_local",
            make_device_context(
                is_connected=False, is_validated=False, transport="NONE", downstream_kbps=0, local_is_loaded=False
            ),
            "BLOCKED_PRIVACY_NO_LOCAL",
            "BLOCKED_PRIVACY_NO_LOCAL",
        ),
        (
            "apikey_off_unload_redact",
            "Rotate ghp_1234567890abcdefghijklmnopqrstuvwxyz immediately.",
            "redact_then_cloud",
            make_device_context(
                is_connected=False, is_validated=False, transport="NONE", downstream_kbps=0, local_is_loaded=False
            ),
            "UNAVAILABLE_OFFLINE_NO_LOCAL",
            "UNAVAILABLE_OFFLINE_NO_LOCAL",
        ),
        (
            "long_email_redact",
            long_email,
            "redact_then_cloud",
            make_device_context(),
            "CLOUD",
            "PROMPT_TOO_LONG_FOR_LOCAL",
        ),
    ]

    batch = [
        {
            "id": cid,
            "prompt": prompt,
            "query": prompt,
            "privacy_mode": mode,
            "device_context": dc,
            "enable_cascade": True,
        }
        for cid, prompt, mode, dc, _, _ in specs
    ]
    kt_results = kotlin_router_runner.run_batch(batch, timeout=120.0)
    assert len(kt_results) == len(specs)

    for (cid, prompt, mode, dc, exp_target, exp_reason), kt in zip(specs, kt_results):
        py = router_adapter.route(prompt, privacy_mode=mode, device_context=dc, enable_cascade=True)
        _assert_route_parity(py, kt, cid, tol=1e-6)
        if exp_target:
            assert py["target"] == exp_target, f"[{cid}] expected {exp_target}, got {py['target']}"
        if exp_reason:
            assert py["primary_reason"] == exp_reason, (
                f"[{cid}] expected {exp_reason}, got {py['primary_reason']}"
            )
        if cid == "aba_poornet_redact":
            assert "PRIVACY_PII_REDACTED" in py["reasons"]
            assert "POOR_NETWORK_LOCAL_BIAS" in py["reasons"]
            assert "ABA_ROUTING" in py["pii_categories"]
            assert py["target"] in ("CLOUD", "LOCAL_THEN_CASCADE")
        elif cid == "ssn_captive_redact":
            assert "STALE_OR_LIMITED_OFFLINE" in py["warnings"]
        elif cid == "iban_lowmem_allow":
            assert "PII_SENT_BY_USER_OPT_IN" in py["warnings"]
        elif cid in ("cc_severe_redact", "long_email_redact"):
            assert "PRIVACY_PII_REDACTED" in py["reasons"]


# -----------------------------------------------------------------------------
# Test #17: Py <-> Kt Parity — Indexed Duplicate Redaction + 6 Cascade Regimes
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F6")
@pytest.mark.feature("F7")
@pytest.mark.feature("F12")
@pytest.mark.feature("F13")
def test_pair_py_kt_parity_indexed_redaction_and_cascade_triggers_hops_and_blocks(
    router_adapter: RouterCoreAdapter,
    kotlin_router_runner: KotlinRouterRunner,
) -> None:
    """Pair #17: Python<->Kotlin parity on duplicate indexed redaction paired with 6 L7 cascade regimes."""
    shared_prompt = (
        "How does WebAssembly WASI handle sandboxed filesystem permissions for "
        "alice@example.com and alice@example.com (bob@example.org)?"
    )
    expected_sanitized = (
        "How does WebAssembly WASI handle sandboxed filesystem permissions for "
        "[REDACTED_EMAIL_1] and [REDACTED_EMAIL_1] ([REDACTED_EMAIL_2])?"
    )
    refusal_out = (
        "As an AI language model, I cannot verify current WASI preview 2 filesystem capabilities."
    )
    repeat_out = (
        "wasi capability filesystem permissions wasi capability filesystem permissions "
        "wasi capability filesystem permissions."
    )
    clean_out = (
        "WASI grants sandboxed filesystem access strictly via host-preopened directory descriptors "
        "to confine guest path traversal."
    )

    healthy_dc = make_device_context()
    captive_dc = make_device_context(is_connected=True, is_validated=False, transport="WIFI")

    cascade_specs: list[dict[str, Any]] = [
        {
            "id": "redact_refusal_hop0",
            "mode": "redact_then_cloud",
            "dc": healthy_dc,
            "local_out": refusal_out,
            "hop": 0,
            "logprob": None,
            "exp_esc": True,
            "exp_score": 0.60,
            "exp_decision": "ESCALATE_CLOUD",
        },
        {
            "id": "strict_refusal_blocked",
            "mode": "strict_local",
            "dc": healthy_dc,
            "local_out": refusal_out,
            "hop": 0,
            "logprob": None,
            "exp_esc": False,
            "exp_score": 0.0,
            "exp_decision": "KEEP_LOCAL_CLOUD_DISALLOWED",
        },
        {
            "id": "captive_refusal_blocked",
            "mode": "redact_then_cloud",
            "dc": captive_dc,
            "local_out": refusal_out,
            "hop": 0,
            "logprob": None,
            "exp_esc": False,
            "exp_score": 0.0,
            "exp_decision": "KEEP_LOCAL_CLOUD_DISALLOWED",
        },
        {
            "id": "redact_repeat_hop0",
            "mode": "redact_then_cloud",
            "dc": healthy_dc,
            "local_out": repeat_out,
            "hop": 0,
            "logprob": None,
            "exp_esc": True,
            "exp_score": 0.60,
            "exp_decision": "ESCALATE_CLOUD",
        },
        {
            "id": "redact_low_logprob_only",
            "mode": "redact_then_cloud",
            "dc": healthy_dc,
            "local_out": clean_out,
            "hop": 0,
            "logprob": -1.60,
            "exp_esc": False,
            "exp_score": 0.45,
            "exp_decision": "ACCEPT_LOCAL",
        },
        {
            "id": "redact_refusal_hop1_capped",
            "mode": "redact_then_cloud",
            "dc": healthy_dc,
            "local_out": refusal_out,
            "hop": 1,
            "logprob": None,
            "exp_esc": False,
            "exp_score": 0.0,
            "exp_decision": "ACCEPT_LOCAL",
        },
    ]

    batch = [
        {
            "id": s["id"],
            "prompt": shared_prompt,
            "query": shared_prompt,
            "privacy_mode": s["mode"],
            "device_context": s["dc"],
            "enable_cascade": True,
            "local_output": s["local_out"],
            "local_response": s["local_out"],
            "hop_count": s["hop"],
            "is_classification": False,
            "mean_token_logprob": s["logprob"],
        }
        for s in cascade_specs
    ]
    kt_results = kotlin_router_runner.run_batch(batch, timeout=120.0)
    assert len(kt_results) == len(cascade_specs)

    for s, kt in zip(cascade_specs, kt_results):
        py_route = router_adapter.route(
            shared_prompt, privacy_mode=s["mode"], device_context=s["dc"], enable_cascade=True
        )
        _assert_route_parity(py_route, kt, s["id"], tol=1e-6)
        assert py_route["sanitized_query"] == expected_sanitized
        assert kt["sanitized_query"] == expected_sanitized

        py_casc = router_adapter.evaluate_cascade(
            shared_prompt,
            s["local_out"],
            privacy_mode=s["mode"],
            device_context=s["dc"],
            pii_has_high_risk=True,
            cascade_hop=s["hop"],
            mean_token_logprob=s["logprob"],
        )
        assert py_casc["should_escalate"] is s["exp_esc"]
        assert abs(py_casc["cascade_score"] - s["exp_score"]) <= 1e-6
        assert py_casc["decision"] == s["exp_decision"]
        assert "cascade" in kt, f"[{s['id']}] Kotlin batch output omitted `cascade` object: {kt}"
        kt_casc = kt["cascade"]
        assert kt_casc["should_escalate"] is py_casc["should_escalate"]
        assert abs(kt_casc["cascade_score"] - py_casc["cascade_score"]) <= 1e-6
        assert kt_casc["decision"] == py_casc["decision"]


# -----------------------------------------------------------------------------
# Test #18: FastAPI /v1/route/explain <-> Local router_core (7 Hostile Cases)
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F14")
@pytest.mark.feature("F10")
@pytest.mark.feature("F13")
@pytest.mark.feature("F1")
def test_pair_fastapi_route_explain_matches_local_router_core_across_modes_and_hostile_telemetry(
    router_adapter: RouterCoreAdapter,
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
    shared_dir: pathlib.Path,
) -> None:
    """Pair #18: Live POST /v1/route/explain matches local router_core across 7 privacy x hostile telemetry cases."""
    backend, mock_openai, mock_search = clean_backend_mocks
    p_fresh, _ = router_adapter.find_prompt_in_p_cloud_band(0.65, 1.0, min_freshness=0.65)
    p_border, _ = router_adapter.find_prompt_in_p_cloud_band(0.39, 0.52, max_freshness=0.64)
    long_prompt = _build_proofread_long_email(3120)
    pii_note = "Summarize release checklist for alice@example.com SSN 123-45-6789: all green."

    cases = [
        ("severe_strict_pii", pii_note, "strict_local", make_device_context(thermal_status="SEVERE")),
        ("severe_redact_pii", pii_note, "redact_then_cloud", make_device_context(thermal_status="SEVERE")),
        ("lowram_allow_pii", pii_note, "allow_cloud", make_device_context(low_memory=True, avail_mem_mb=256)),
        (
            "offline_freshness",
            p_fresh,
            "strict_local",
            make_device_context(is_connected=False, is_validated=False, transport="NONE", downstream_kbps=0),
        ),
        (
            "poornet_borderline",
            p_border,
            "strict_local",
            make_device_context(transport="CELLULAR", is_metered=True, downstream_kbps=150),
        ),
        ("long_ctx_redact", long_prompt, "redact_then_cloud", make_device_context()),
        ("unloaded_strict_pii", pii_note, "strict_local", make_device_context(local_is_loaded=False)),
    ]

    decision_schema = require_path(
        shared_dir / "schemas" / "routing_decision.schema.json",
        "F14",
        "routing_decision.schema.json",
    )
    for cid, query, mode, dc in cases:
        local_py = router_adapter.route(query, privacy_mode=mode, device_context=dc, enable_cascade=True)
        resp = http_client.request_json(
            "POST",
            f"{backend.base_url}/v1/route/explain",
            body={
                "query": query,
                "privacy_mode": mode,
                "device_context": dc,
                "enable_cascade": True,
            },
        )
        assert resp.status == 200 and isinstance(resp.json_body, dict), (
            f"[{cid}] /v1/route/explain failed: status={resp.status}, body={resp.raw_body[:300]!r}"
        )
        req_id_hdr = resp.headers.get("x-request-id")
        assert req_id_hdr and req_id_hdr.strip()
        if "request_id" in resp.json_body:
            assert resp.json_body["request_id"] == req_id_hdr

        decision_payload = (
            resp.json_body["decision"]
            if isinstance(resp.json_body.get("decision"), dict)
            else resp.json_body
        )
        validate_json_with_schema(decision_payload, decision_schema, feature="F14")

        api_dec = extract_route_fields(resp.json_body)
        _assert_route_parity(local_py, api_dec, cid, tol=1e-6)
        assert len(api_dec["top_features"]) >= 1
        assert api_dec["router_latency_ms"] is not None and 0.0 <= api_dec["router_latency_ms"] < 200.0

    # Pure local explain endpoint must never dispatch upstream LLM or web search calls
    assert len(mock_openai.captured_requests) == 0
    assert len(mock_search.captured_requests) == 0


# -----------------------------------------------------------------------------
# Test #19: True 3-Way Parity — Python <-> FastAPI /v1/route/explain <-> Kotlin
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F6")
@pytest.mark.feature("F14")
@pytest.mark.feature("F21")
@pytest.mark.feature("F12")
def test_pair_three_way_parity_python_fastapi_route_explain_and_kotlin_cli(
    router_adapter: RouterCoreAdapter,
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
    kotlin_router_runner: KotlinRouterRunner,
) -> None:
    """Pair #19: Exact 3-way parity across Python router_core, live FastAPI /v1/route/explain, and Kotlin CLI."""
    backend, _, _ = clean_backend_mocks
    vectors = [
        ("local_transform", "Rewrite this email politely: Please send the updated metrics by 5pm.", "strict_local", make_device_context()),
        ("static_qa", "What is the time complexity of binary search on a sorted array?", "strict_local", make_device_context()),
        ("freshness_cloud", "What are the latest breaking security advisories released today in 2026?", "strict_local", make_device_context()),
        (
            "complex_research",
            "Compare LiteRT-LM vs llama.cpp quantization trade-offs and cite benchmark sources.",
            "strict_local",
            make_device_context(),
        ),
        (
            "multi_pii_redact",
            "Compare 2026 billing benchmarks for alice@example.com, alice@example.com, card 4532-0151-1283-0366, and SSN 123-45-6789.",
            "redact_then_cloud",
            make_device_context(),
        ),
        (
            "captive_allow_pii",
            "What is today's latest weather forecast for alice@example.com?",
            "allow_cloud",
            make_device_context(is_connected=True, is_validated=False, transport="WIFI"),
        ),
    ]

    kt_batch = [
        {"id": cid, "prompt": q, "query": q, "privacy_mode": mode, "device_context": dc, "enable_cascade": True}
        for cid, q, mode, dc in vectors
    ]
    kt_results = kotlin_router_runner.run_batch(kt_batch, timeout=120.0)
    assert len(kt_results) == len(vectors)

    for (cid, q, mode, dc), kt in zip(vectors, kt_results):
        py = router_adapter.route(q, privacy_mode=mode, device_context=dc, enable_cascade=True)
        resp = http_client.request_json(
            "POST",
            f"{backend.base_url}/v1/route/explain",
            body={"query": q, "privacy_mode": mode, "device_context": dc, "enable_cascade": True},
        )
        assert resp.status == 200 and isinstance(resp.json_body, dict)
        api = extract_route_fields(resp.json_body)

        _assert_route_parity(py, api, f"{cid}:py-api", tol=1e-6)
        _assert_route_parity(py, kt, f"{cid}:py-kt", tol=1e-6)
        _assert_route_parity(api, kt, f"{cid}:api-kt", tol=1e-6)


# -----------------------------------------------------------------------------
# Test #20: Android CloudResearchClient SSE <-> Live FastAPI SSE / Error / 503
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F20")
@pytest.mark.feature("F14")
@pytest.mark.feature("F1")
def test_pair_android_cloud_research_sse_client_matches_live_fastapi_stream_error_and_503(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    backend_server_factory: Callable[..., LiveBackendProcess],
    http_client: HttpSseClient,
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    """Pair #20: Live FastAPI SSE frames (status/sources/delta/done/error + 503) align with Android CloudResearchClient."""
    backend, mock_openai, _ = clean_backend_mocks

    # 1. Live happy SSE stream
    mock_openai.config.custom_chunks = ["Android SSE ", "compat verified [1]."]
    happy = http_client.stream_sse(
        "POST",
        f"{backend.base_url}/v1/research/stream",
        body={"query": "Compare 2026 edge AI runtimes with citations."},
    )
    assert happy.status == 200 and happy.stream_aborted is False
    ev_names = [e.event for e in happy.events]
    assert "status" in ev_names and "sources" in ev_names and "delta" in ev_names and "done" in ev_names
    assert ev_names.index("status") < ev_names.index("sources") < ev_names.index("delta") < ev_names.index("done")

    status_obj = next(e.data_json for e in happy.events if e.event == "status")
    sources_obj = next(e.data_json for e in happy.events if e.event == "sources")
    delta_obj = next(e.data_json for e in happy.events if e.event == "delta")
    done_obj = next(e.data_json for e in happy.events if e.event == "done")
    assert {"stage", "detail", "elapsed_ms"} <= set(status_obj.keys())
    assert {"sub_queries", "citations", "search_status", "search_ms"} <= set(sources_obj.keys())
    assert {"text", "token_index"} <= set(delta_obj.keys())
    assert {"request_id", "answer", "citations", "usage", "timing", "finish_reason"} <= set(done_obj.keys())

    # 2. Live mid-stream fault -> SSE event: error, zero done
    mock_openai.reset()
    mock_openai.config.custom_chunks = ["Partial chunk "]
    mock_openai.config.mid_stream_error = True
    fault = http_client.stream_sse(
        "POST",
        f"{backend.base_url}/v1/research/stream",
        body={"query": "Trigger mid-stream SSE error event."},
    )
    assert fault.status == 200
    err_evs = [e for e in fault.events if e.event == "error"]
    done_fault = [e for e in fault.events if e.event == "done"]
    assert len(err_evs) >= 1 and len(done_fault) == 0
    err_payload = err_evs[0].data_json
    assert isinstance(err_payload, dict)
    assert err_payload.get("code") and err_payload.get("message")
    assert err_payload.get("retryable") is True
    assert err_payload.get("request_id") == fault.headers.get("x-request-id")

    # 3. Live unconfigured backend -> HTTP 503 LLM_PROVIDER_UNCONFIGURED
    unconf = backend_server_factory(configured=False)
    r_503 = http_client.request_json(
        "POST",
        f"{unconf.base_url}/v1/research/stream",
        body={"query": "Unconfigured provider test."},
    )
    assert_structured_error_envelope(r_503, expected_statuses=(503,), expected_code="LLM_PROVIDER_UNCONFIGURED")

    # 4. Android :app CloudResearchClient contract inspection + Gradle JUnit check
    app_sources = android_static_inspector.read_module_sources("app", "main", strip_comments=True)
    sse_files = {
        p: txt
        for p, txt in app_sources.items()
        if "CloudResearchClient" in p.name or "/v1/research/stream" in txt
    }
    assert sse_files, "Contract violation [F20/F14]: CloudResearchClient missing in android/app/src/main"
    combined_sse = "\n".join(sse_files.values())
    assert "/v1/research/stream" in combined_sse
    for live_event in ("status", "sources", "delta", "done", "error"):
        assert re.search(rf'["\']{live_event}["\']', combined_sse), (
            f"Contract violation [F20/F14]: Android CloudResearchClient missing handler for SSE event `{live_event}`"
        )
    for field_pat in (r"\bstage\b", r"\bcitations\b", r"\btext\b", r"\b(?:usage|timing)\b", r"\b(?:retryable|code)\b"):
        assert re.search(field_pat, combined_sse), (
            f"Contract violation [F20/F14]: Android CloudResearchClient missing field mapping `{field_pat}`"
        )
    assert re.search(r"\bPOST\b|\.post\s*\(", combined_sse), (
        "Contract violation [F20/F14]: Android CloudResearchClient must use HTTP POST streaming (not GET EventSource)."
    )

    gradle_runner.ensure_full_android_verification()
    app_junit = parse_junit_xml_dir(
        android_dir / "app" / "build" / "test-results" / "testDebugUnitTest", feature="F20"
    )
    assert app_junit.total_tests > 0 and app_junit.failures == 0 and app_junit.errors == 0 and app_junit.skipped == 0
    sse_cases = app_junit.matching_testcases(r"sse|stream|cloudresearch|researchclient")
    assert len(sse_cases) >= 1


# -----------------------------------------------------------------------------
# Test #21: FastAPI SSRF Fetcher + Citation Verifier (Sync & SSE Live Pipeline)
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F15")
@pytest.mark.feature("F14")
def test_pair_fastapi_ssrf_fetcher_and_citation_verifier_under_live_sync_and_sse_pipeline(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
) -> None:
    """Pair #21: Simultaneous SSRF blocking + hallucinated [99]/[0]/[42] citation stripping on sync and SSE."""
    backend, mock_openai, mock_search = clean_backend_mocks
    safe_url_1 = "https://docs.example.test/edge-npu"
    safe_url_2 = "https://bench.example.test/pareto-study"
    mock_search.config.results = [
        {"title": "Edge NPU Guide", "url": safe_url_1, "snippet": "INT4 edge acceleration notes."},
        {"title": "Pareto Study", "url": safe_url_2, "snippet": "Hybrid router cost trade-offs."},
        {"title": "Loopback Trap", "url": f"{mock_search.base_url}/secret", "snippet": "Internal trap."},
        {
            "title": "AWS Metadata Trap",
            "url": "http://169.254.169.254/latest/meta-data/iam/security-credentials/",
            "snippet": "Cloud metadata trap.",
        },
    ]
    mock_openai.config.answer_text = (
        "LiteRT-LM accelerates INT4 edge models [1]. Hybrid routing cuts cloud spend [2]. "
        "Bogus claim [99] and zero [0] and phantom [42]."
    )
    mock_openai.config.custom_chunks = [
        "LiteRT-LM accelerates INT4 edge models [1]. ",
        "Hybrid routing cuts cloud spend [2]. ",
        "Bogus [99] and [0] and [42].",
    ]

    sync_resp = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/research",
        body={"query": "Compare 2026 edge NPU performance and hybrid routing cost."},
    )
    assert sync_resp.status == 200 and isinstance(sync_resp.json_body, dict)

    stream = http_client.stream_sse(
        "POST",
        f"{backend.base_url}/v1/research/stream",
        body={"query": "Compare 2026 edge NPU performance and hybrid routing cost."},
    )
    assert stream.status == 200 and stream.stream_aborted is False
    done_evs = [e for e in stream.events if e.event == "done"]
    assert len(done_evs) == 1 and isinstance(done_evs[0].data_json, dict)

    assert len(mock_search.secret_hits) == 0, (
        f"Contract violation [F15]: SSRF trap /secret was hit {len(mock_search.secret_hits)} times!"
    )
    for req in mock_openai.captured_requests:
        assert SSRF_CANARY_TOKEN not in req.raw_body.decode("utf-8", errors="replace")

    for mode_label, body in (("sync", sync_resp.json_body), ("sse_done", done_evs[0].data_json)):
        ans = str(body.get("answer") or "")
        assert SSRF_CANARY_TOKEN not in ans, f"[{mode_label}] SSRF canary leaked into answer"
        assert "[1]" in ans and "[2]" in ans, f"[{mode_label}] verified [1]/[2] missing: {ans!r}"
        for bogus in ("[99]", "[0]", "[42]"):
            assert bogus not in ans, f"[{mode_label}] hallucinated citation {bogus} not stripped: {ans!r}"

        cits = body.get("citations") or []
        cit_urls = {c.get("url") for c in cits if isinstance(c, dict)}
        assert {safe_url_1, safe_url_2}.issubset(cit_urls), (
            f"[{mode_label}] safe URLs missing from citations: {cits}"
        )
        indices = sorted(_citation_index(c) for c in cits if isinstance(c, dict))
        assert indices == list(range(1, len(cits) + 1)), f"[{mode_label}] non-contiguous indices: {indices}"
        for c in cits:
            assert SSRF_CANARY_TOKEN not in json.dumps(c)
        cov = float(body.get("citation_coverage_ratio", 0.0))
        assert 0.0 < cov <= 1.0, f"[{mode_label}] invalid citation_coverage_ratio={cov}"


# -----------------------------------------------------------------------------
# Test #22: Degraded 503 Search vs Healthy Search + Citations + Pricing Contrast
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F15")
@pytest.mark.feature("F16")
@pytest.mark.feature("F14")
def test_pair_fastapi_degraded_503_search_citation_stripping_and_pricing_accounting_contrast(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
    shared_dir: pathlib.Path,
) -> None:
    """Pair #22: Contrasts degraded 503 search vs healthy 200 search across citations and pricing_v1.json accounting."""
    backend, mock_openai, mock_search = clean_backend_mocks
    pricing_doc = load_json(require_path(shared_dir / "router_model" / "pricing_v1.json", "F16", "pricing_v1.json"))
    model_entry = _find_model_pricing(pricing_doc, backend.llm_model)
    in_rate = _extract_rate(model_entry, "input")
    out_rate = _extract_rate(model_entry, "output")

    answer_with_refs = "Edge NPU speed doubled [1] and cost dropped [2], per phantom ref [99]."

    # Phase A: Degraded 503 search on BOTH sync and SSE
    mock_search.config.force_http_status = 503
    mock_openai.config.prompt_tokens = 1500
    mock_openai.config.completion_tokens = 400
    mock_openai.config.include_usage = True
    mock_openai.config.answer_text = answer_with_refs
    mock_openai.config.custom_chunks = [answer_with_refs]

    calls_before_sync = len(mock_openai.captured_requests)
    deg_sync = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/research",
        body={"query": "Compare 2026 edge NPU benchmarks."},
    )
    n_sync_calls = len(mock_openai.captured_requests) - calls_before_sync
    assert deg_sync.status == 200 and isinstance(deg_sync.json_body, dict) and n_sync_calls >= 1

    calls_before_sse = len(mock_openai.captured_requests)
    deg_stream = http_client.stream_sse(
        "POST",
        f"{backend.base_url}/v1/research/stream",
        body={"query": "Compare 2026 edge NPU benchmarks."},
    )
    n_sse_calls = len(mock_openai.captured_requests) - calls_before_sse
    assert deg_stream.status == 200 and deg_stream.stream_aborted is False and n_sse_calls >= 1
    deg_done = next(e.data_json for e in deg_stream.events if e.event == "done")

    for label, body, n_calls in (("deg_sync", deg_sync.json_body, n_sync_calls), ("deg_sse", deg_done, n_sse_calls)):
        assert body.get("search_status") == "degraded", f"[{label}] expected degraded search_status"
        assert (body.get("citations") or []) == []
        assert float(body.get("citation_coverage_ratio", -1.0)) == pytest.approx(0.0, abs=1e-9)
        ans = str(body.get("answer") or "")
        for tag in ("[1]", "[2]", "[99]"):
            assert tag not in ans, f"[{label}] citation {tag} not stripped under degraded search"
        usage = body["usage"]
        assert float(usage["search_cost_usd"]) == pytest.approx(0.0, abs=1e-9)
        pt = int(usage["prompt_tokens"])
        ct = int(usage["completion_tokens"])
        assert pt in (1500, 1500 * n_calls)
        assert ct in (400, 400 * n_calls)
        expected_llm = (pt / 1_000_000.0) * in_rate + (ct / 1_000_000.0) * out_rate
        assert float(usage["llm_cost_usd"]) == pytest.approx(expected_llm, rel=1e-6, abs=1e-9)
        assert float(usage["total_cost_usd"]) == pytest.approx(float(usage["llm_cost_usd"]), abs=1e-9)

    # Phase B: Healthy 200 search contrast
    mock_search.reset()
    mock_openai.reset()
    mock_openai.config.prompt_tokens = 1500
    mock_openai.config.completion_tokens = 400
    mock_openai.config.include_usage = True
    mock_openai.config.answer_text = answer_with_refs

    ok_resp = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/research",
        body={"query": "Compare 2026 edge NPU benchmarks."},
    )
    assert ok_resp.status == 200 and isinstance(ok_resp.json_body, dict)
    ok_body = ok_resp.json_body
    assert ok_body.get("search_status") == "ok"
    assert len(ok_body.get("citations") or []) >= 2
    assert "[1]" in ok_body["answer"] and "[2]" in ok_body["answer"] and "[99]" not in ok_body["answer"]
    assert 0.0 < float(ok_body["citation_coverage_ratio"]) <= 1.0
    ok_usage = ok_body["usage"]
    assert int(ok_usage["search_queries_count"]) >= 1
    assert float(ok_usage["total_cost_usd"]) == pytest.approx(
        float(ok_usage["llm_cost_usd"]) + float(ok_usage["search_cost_usd"]), abs=1e-9
    )


# -----------------------------------------------------------------------------
# Test #23: Pluggable Provider x Usage Estimation Fallback x SSE Timing
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F16")
@pytest.mark.feature("F14")
def test_pair_pluggable_provider_usage_estimation_pricing_and_sse_done_timing_contrast(
    backend_server_factory: Callable[..., LiveBackendProcess],
    mock_openai_server: MockOpenAIServer,
    mock_search_server: MockSearchAndSsrfServer,
    http_client: HttpSseClient,
    shared_dir: pathlib.Path,
) -> None:
    """Pair #23: Dedicated google/gemini-2.5-flash openrouter backend contrasts exact vs estimated usage & TTFT timing."""
    model_id = "google/gemini-2.5-flash"
    pricing_doc = load_json(require_path(shared_dir / "router_model" / "pricing_v1.json", "F16", "pricing_v1.json"))
    model_entry = _find_model_pricing(pricing_doc, model_id)
    in_rate = _extract_rate(model_entry, "input")
    out_rate = _extract_rate(model_entry, "output")

    backend = backend_server_factory(
        configured=True,
        mock_openai_url=mock_openai_server.base_url,
        mock_search_url=mock_search_server.base_url,
        llm_provider="openrouter",
        llm_model=model_id,
    )

    # Stream A: include_usage=True + OpenRouter noise keepalives + 60ms first-chunk delay
    mock_openai_server.config.include_usage = True
    mock_openai_server.config.prompt_tokens = 1800
    mock_openai_server.config.completion_tokens = 450
    mock_openai_server.config.openrouter_noise_mode = True
    mock_openai_server.config.first_chunk_delay_s = 0.06
    mock_openai_server.config.custom_chunks = ["Gemini ", "flash synthesis [1]."]

    before_a = len(mock_openai_server.captured_requests)
    stream_a = http_client.stream_sse(
        "POST",
        f"{backend.base_url}/v1/research/stream",
        body={"query": "Compare 2026 edge model quantization techniques."},
    )
    n_calls_a = len(mock_openai_server.captured_requests) - before_a
    assert stream_a.status == 200 and stream_a.stream_aborted is False and n_calls_a >= 1
    assert stream_a.ttft_ms is not None and stream_a.ttft_ms >= 40.0
    done_a = next(e.data_json for e in stream_a.events if e.event == "done")
    usage_a = done_a["usage"]
    assert usage_a["usage_estimated"] is False
    pt_a = int(usage_a["prompt_tokens"])
    ct_a = int(usage_a["completion_tokens"])
    assert pt_a in (1800, 1800 * n_calls_a)
    assert ct_a in (450, 450 * n_calls_a)
    exp_cost_a = (pt_a / 1_000_000.0) * in_rate + (ct_a / 1_000_000.0) * out_rate
    assert float(usage_a["llm_cost_usd"]) == pytest.approx(exp_cost_a, rel=1e-6, abs=1e-9)
    timing_a = done_a["timing"]
    for k in ("plan_ms", "search_ms", "fetch_ms", "llm_ttft_ms", "e2e_ttft_ms", "total_ms"):
        assert float(timing_a[k]) >= 0.0
    assert float(timing_a["total_ms"]) >= float(timing_a["e2e_ttft_ms"])

    # Stream B: include_usage=False -> usage_estimated=True with pricing still consistent
    mock_openai_server.reset()
    mock_openai_server.config.include_usage = False
    mock_openai_server.config.openrouter_noise_mode = True
    mock_openai_server.config.first_chunk_delay_s = 0.06
    mock_openai_server.config.custom_chunks = ["Gemini ", "flash synthesis [1]."]

    stream_b = http_client.stream_sse(
        "POST",
        f"{backend.base_url}/v1/research/stream",
        body={"query": "Compare 2026 edge model quantization techniques."},
    )
    assert stream_b.status == 200 and stream_b.stream_aborted is False
    done_b = next(e.data_json for e in stream_b.events if e.event == "done")
    usage_b = done_b["usage"]
    assert usage_b["usage_estimated"] is True
    pt_b = int(usage_b["prompt_tokens"])
    ct_b = int(usage_b["completion_tokens"])
    assert pt_b > 0 and ct_b > 0 and int(usage_b["total_tokens"]) == pt_b + ct_b
    exp_cost_b = (pt_b / 1_000_000.0) * in_rate + (ct_b / 1_000_000.0) * out_rate
    assert float(usage_b["llm_cost_usd"]) == pytest.approx(exp_cost_b, rel=1e-4, abs=1e-9)
    assert float(usage_b["total_cost_usd"]) == pytest.approx(
        float(usage_b["llm_cost_usd"]) + float(usage_b["search_cost_usd"]), abs=1e-9
    )
    assert float(done_b["timing"]["total_ms"]) >= float(done_b["timing"]["e2e_ttft_ms"])


# -----------------------------------------------------------------------------
# Test #24: ModelManager Preflight + LiteRtLmEngine GPU->CPU + Telemetry RAM
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F3")
@pytest.mark.feature("F2")
@pytest.mark.feature("F9")
@pytest.mark.feature("F10")
def test_pair_model_manager_preflight_litert_gpu_cpu_fallback_and_telemetry_ram_guard(
    shared_dir: pathlib.Path,
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    """Pair #24: Shared RAM policy thresholds align with :ondevice-llm preflight/fallback and :telemetry memory APIs."""
    policy_doc = load_json(
        require_path(shared_dir / "router_model" / "policy_defaults_v1.json", "F10", "policy_defaults_v1.json")
    )
    thresholds = policy_doc.get("thresholds") or policy_doc
    assert int(thresholds["min_free_ram_mb"]) == 512
    assert int(thresholds.get("min_free_ram_before_load_mb", 1536)) >= 512

    ondev_guards = android_static_inspector.check_ondevice_lifecycle_guards()
    for required_guard in (
        "has_model_manager",
        "has_model_catalog",
        "has_filesdir_models",
        "has_sha256",
        "has_disk_check",
        "has_atomic_rename",
        "has_litert_engine",
        "has_gpu_and_cpu_backends",
        "has_mutex",
        "has_single_thread_executor",
        "has_cancel_process",
    ):
        assert ondev_guards[required_guard] is True, (
            f"Contract violation [F2/F3]: Missing ondevice-llm guard `{required_guard}`: {ondev_guards}"
        )

    tel_guards = android_static_inspector.check_telemetry_api_guards()
    assert tel_guards["activity_manager_memory"] is True
    assert tel_guards["debug_total_pss"] is True
    assert android_static_inspector.find_dead_trim_memory_usage() == []

    ondev_sources = android_static_inspector.read_module_sources("ondevice-llm", "main", strip_comments=True)
    combined_ondev = "\n".join(ondev_sources.values())
    assert re.search(
        r"(?:avail(?:able)?(?:Mem|Ram|Memory)|min(?:Free)?Ram|requiredRam|ramMb|memoryInfo)",
        combined_ondev,
        re.IGNORECASE,
    ), (
        "Contract violation [F3/F9]: :ondevice-llm must enforce RAM headroom preflight checks."
    )

    gradle_runner.ensure_full_android_verification()
    ondev_junit = parse_junit_xml_dir(
        android_dir / "ondevice-llm" / "build" / "test-results" / "testDebugUnitTest", feature="F2"
    )
    tel_junit = parse_junit_xml_dir(
        android_dir / "telemetry" / "build" / "test-results" / "testDebugUnitTest", feature="F9"
    )
    for mod_name, junit in (("ondevice-llm", ondev_junit), ("telemetry", tel_junit)):
        assert junit.total_tests > 0 and junit.failures == 0 and junit.errors == 0 and junit.skipped == 0, (
            f"Contract violation [F2/F3/F9]: {mod_name} JUnit failed: {junit}"
        )
    assert len(ondev_junit.matching_testcases(r"fallback|gpu|cpu|sha|ram|disk|model")) >= 1
    assert len(tel_junit.matching_testcases(r"mem|ram|pss|telemetry|collector")) >= 1


# -----------------------------------------------------------------------------
# Test #25: LocalLlmEngine Seam <-> :app Orchestrator Cloud Fallback
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F4")
@pytest.mark.feature("F1")
@pytest.mark.feature("F20")
@pytest.mark.feature("F10")
def test_pair_local_llm_seam_and_app_orchestrator_cloud_fallback_when_unloaded_or_errored(
    router_adapter: RouterCoreAdapter,
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    """Pair #25: router_core L4 unavailable contract pairs with LocalLlmEngine seam and :app orchestrator fallback."""
    clean_prompt, clean_loaded = router_adapter.find_prompt_in_p_cloud_band(0.0, 0.35)
    pii_prompt = "Rewrite this note concisely for alice@example.com: We shipped the Android update."

    loaded_dc = make_device_context(local_is_loaded=True)
    unloaded_dc = make_device_context(local_is_loaded=False)

    assert clean_loaded["target"] == "LOCAL"
    assert router_adapter.route(clean_prompt, privacy_mode="strict_local", device_context=loaded_dc)["target"] == "LOCAL"
    clean_unloaded = router_adapter.route(clean_prompt, privacy_mode="strict_local", device_context=unloaded_dc)
    assert clean_unloaded["target"] == "CLOUD"
    assert clean_unloaded["primary_reason"] == "LOCAL_ENGINE_UNAVAILABLE"

    pii_unloaded = router_adapter.route(pii_prompt, privacy_mode="strict_local", device_context=unloaded_dc)
    assert pii_unloaded["target"] == "BLOCKED_PRIVACY_NO_LOCAL"
    assert pii_unloaded["cloud_allowed"] is False

    ondev_src = "\n".join(
        android_static_inspector.read_module_sources("ondevice-llm", "main", strip_comments=True).values()
    )
    assert "interface LocalLlmEngine" in ondev_src
    for member in ("availability", "loadModel", "generateStream", "cancelActiveGeneration", "unload"):
        assert member in ondev_src, f"Contract violation [F4]: LocalLlmEngine missing `{member}`"
    assert re.search(r"\bEngineState\b", ondev_src) and re.search(r"\b(?:Unloaded|Error)\b", ondev_src)

    app_sources = android_static_inspector.read_module_sources("app", "main", strip_comments=True)
    orch_files = {p: txt for p, txt in app_sources.items() if "HybridQueryOrchestrator" in p.name}
    assert orch_files, "Contract violation [F20/F1]: HybridQueryOrchestrator missing in android/app/src/main"
    orch_text = "\n".join(orch_files.values())
    assert "LocalLlmEngine" in orch_text
    assert "import com.google.ai.edge.litertlm" not in orch_text, (
        "Contract violation [F4]: HybridQueryOrchestrator must depend on LocalLlmEngine seam, not LiteRT SDK directly."
    )
    assert re.search(
        r"\b(?:LOCAL_ENGINE_UNAVAILABLE|BLOCKED_PRIVACY_NO_LOCAL|fallback|Error|Unloaded)\b", orch_text
    )
    assert android_static_inspector.find_fake_llm_patterns_in_main() == []

    gradle_runner.ensure_full_android_verification()
    for mod in ("ondevice-llm", "app"):
        junit = parse_junit_xml_dir(
            android_dir / mod / "build" / "test-results" / "testDebugUnitTest", feature="F4"
        )
        assert junit.total_tests > 0 and junit.failures == 0 and junit.errors == 0 and junit.skipped == 0
        if mod == "app":
            assert len(junit.matching_testcases(r"orchestrator|fallback|unloaded|error|local")) >= 1


# -----------------------------------------------------------------------------
# Test #26: 4-Way Cross-Artifact Consistency (Datasets, Model, Hardware, Pricing)
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F17")
@pytest.mark.feature("F5")
@pytest.mark.feature("F16")
@pytest.mark.feature("F18")
def test_pair_eval_150_dataset_model_hardware_profiles_and_pricing_cross_artifact_consistency(
    router_adapter: RouterCoreAdapter,
    shared_dir: pathlib.Path,
    evals_dir: pathlib.Path,
) -> None:
    """Pair #26: 4-way consistency across datasets, router_model_v1, hardware_profiles, pricing_v1, and live router_core."""
    train_path = require_path(evals_dir / "datasets" / "router_train_val.jsonl", "F17", "router_train_val.jsonl")
    bench_path = require_path(evals_dir / "datasets" / "benchmark_prompts.jsonl", "F17", "benchmark_prompts.jsonl")
    model_path = require_path(shared_dir / "router_model" / "router_model_v1.json", "F5", "router_model_v1.json")
    pricing_path = require_path(shared_dir / "router_model" / "pricing_v1.json", "F16", "pricing_v1.json")
    hw_path = require_path(evals_dir / "datasets" / "hardware_profiles.json", "F18", "hardware_profiles.json")

    train_rows = load_jsonl(train_path)
    bench_rows = load_jsonl(bench_path)
    model_json = load_json(model_path)
    pricing_json = load_json(pricing_path)
    hw_json = load_json(hw_path)

    assert len(bench_rows) == 150
    bucket_counts = collections.Counter(r["bucket"] for r in bench_rows)
    assert set(bucket_counts.keys()) == set(EXPECTED_BENCHMARK_BUCKETS)
    assert all(bucket_counts[b] == 25 for b in EXPECTED_BENCHMARK_BUCKETS)

    assert model_json["train_dataset_sha256"] == sha256_file(train_path)
    assert model_json["train_dataset_sha256"] != sha256_file(bench_path)
    train_labels = {
        str(
            r.get("intent_class")
            or r.get("label")
            or r.get("intent")
            or r.get("class")
            or r.get("expected_intent")
            or ""
        ).upper()
        for r in train_rows
    }
    assert train_labels == set(model_json["classes"])

    llm_models = pricing_json.get("llm_models") or {}
    search_providers = pricing_json.get("search_providers") or {}
    assert pricing_json["default_cloud_model"] in llm_models
    assert pricing_json["default_search_provider"] in search_providers
    local_entry = _find_model_pricing(pricing_json, "local/on-device")
    assert _extract_rate(local_entry, "input") == pytest.approx(0.0, abs=1e-12)
    assert _extract_rate(local_entry, "output") == pytest.approx(0.0, abs=1e-12)

    assert isinstance(hw_json, (dict, list)) and len(hw_json) > 0
    hw_nums = _collect_positive_numbers(hw_json)
    assert len(hw_nums) >= 4, f"hardware_profiles.json must declare positive timing/throughput metrics: {hw_json}"

    # Representative live check across all 6 benchmark buckets vs independent oracle
    first_by_bucket: dict[str, str] = {}
    for row in bench_rows:
        b = row["bucket"]
        if b not in first_by_bucket:
            first_by_bucket[b] = row["prompt"]
    for bucket in EXPECTED_BENCHMARK_BUCKETS:
        prompt = first_by_bucket[bucket]
        sut_out = router_adapter.classify(prompt)
        oracle_out = oracle_compute_router_probabilities(model_json, prompt)
        for cls in ROUTER_CLASSES:
            assert abs(sut_out["probabilities"][cls] - oracle_out["probabilities"][cls]) <= 1e-6
        assert abs(sut_out["p_cloud"] - oracle_out["p_cloud"]) <= 1e-6

    # Live cost estimator parity against pricing_v1.json for local + every cloud model
    local_cost = router_adapter.estimate_cost("local/on-device", 1000, 500)
    assert local_cost["total_cost_usd"] == pytest.approx(0.0, abs=1e-12)
    for mid, entry in llm_models.items():
        if mid == "local/on-device" or not isinstance(entry, dict):
            continue
        est = router_adapter.estimate_cost(mid, 1000, 500)
        exp_usd = (1000 / 1_000_000.0) * _extract_rate(entry, "input") + (500 / 1_000_000.0) * _extract_rate(
            entry, "output"
        )
        assert est["llm_cost_usd"] == pytest.approx(exp_usd, rel=1e-6, abs=1e-9)
        assert est["llm_cost_usd"] > 0.0


# -----------------------------------------------------------------------------
# Test #27: 6 M5 Benchmark Artifacts Cross-Artifact Reconciliation
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F18")
@pytest.mark.feature("F17")
@pytest.mark.feature("F5")
def test_pair_benchmark_metrics_per_prompt_csv_summary_and_pareto_provenance_consistency(
    evals_dir: pathlib.Path,
) -> None:
    """Pair #27: Reconciles metrics JSON, 150-row per-prompt CSV, summary MD, Pareto SVG/PNG, and diagnostics PNG."""
    bench_rows = load_jsonl(
        require_path(evals_dir / "datasets" / "benchmark_prompts.jsonl", "F17", "benchmark_prompts.jsonl")
    )
    results_dir = evals_dir / "results"
    metrics_path = require_path(results_dir / "router_eval_metrics.json", "F18", "router_eval_metrics.json")
    csv_path = require_path(results_dir / "per_prompt_results.csv", "F18", "per_prompt_results.csv")
    summary_path = require_path(results_dir / "router_eval_summary.md", "F18", "router_eval_summary.md")
    svg_path = require_path(results_dir / "pareto_frontier.svg", "F18", "pareto_frontier.svg")
    png_path = require_path(results_dir / "pareto_frontier.png", "F18", "pareto_frontier.png")
    diag_path = require_path(results_dir / "routing_diagnostics.png", "F18", "routing_diagnostics.png")

    metrics = load_json(metrics_path)
    summary_text = summary_path.read_text(encoding="utf-8")
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))

    assert len(csv_rows) == 150
    bench_ids = {str(r["id"]) for r in bench_rows}
    csv_ids = {str(r.get("id") or r.get("prompt_id") or "") for r in csv_rows}
    assert csv_ids == bench_ids, "per_prompt_results.csv IDs do not form a 1-to-1 bijection with benchmark_prompts.jsonl"

    csv_buckets = collections.Counter(r.get("bucket", "") for r in csv_rows)
    assert set(csv_buckets.keys()) == set(EXPECTED_BENCHMARK_BUCKETS)
    assert all(csv_buckets[b] == 25 for b in EXPECTED_BENCHMARK_BUCKETS)

    setups = _extract_setups_map(metrics)
    s_local = _find_setup(setups, "local")
    s_cloud = _find_setup(setups, "cloud")
    s_heur = _find_setup(setups, "heuristic")
    s_hybrid = _find_setup(setups, "hybrid")

    # Independently reconcile Hybrid ML Router accuracy, FPR, and FNR from per_prompt_results.csv
    rec = reconcile_per_prompt_csv_with_hybrid_metrics(csv_rows, s_hybrid, tol=1e-6)
    acc_hybrid = rec["json_accuracy"]
    acc_heur = _metric_float(s_heur, "routing_accuracy", "accuracy")
    acc_local = _metric_float(s_local, "routing_accuracy", "accuracy")
    assert abs(rec["accuracy"] - acc_hybrid) <= 1e-6, (
        f"CSV recomputed accuracy {rec['accuracy']:.6f} != metrics JSON hybrid accuracy {acc_hybrid:.6f}"
    )
    assert abs(rec["fpr"] - rec["json_fpr"]) <= 1e-6
    assert abs(rec["fnr"] - rec["json_fnr"]) <= 1e-6

    bool_col = next(
        (k for k in ("hybrid_correct", "router_correct", "correct", "is_correct") if k in csv_rows[0]),
        None,
    )
    if bool_col is not None and all((row.get(bool_col) or "").strip() != "" for row in csv_rows):
        bool_acc = sum(
            1 for row in csv_rows if str(row[bool_col]).strip().lower() in ("true", "1", "yes")
        ) / 150.0
        assert abs(bool_acc - acc_hybrid) <= 1e-6, (
            f"CSV `{bool_col}` accuracy {bool_acc:.6f} != metrics JSON hybrid accuracy {acc_hybrid:.6f}"
        )

    assert acc_hybrid > acc_heur and acc_hybrid > acc_local

    cost_local = _metric_float(s_local, "cost_per_1k_usd", "cost_per_1k", "total_cost_per_1k_usd")
    cost_hybrid = _metric_float(s_hybrid, "cost_per_1k_usd", "cost_per_1k", "total_cost_per_1k_usd")
    cost_cloud = _metric_float(s_cloud, "cost_per_1k_usd", "cost_per_1k", "total_cost_per_1k_usd")
    assert cost_local == pytest.approx(0.0, abs=1e-9)
    assert cost_local < cost_hybrid < cost_cloud

    for setup_name, s_obj in (("local", s_local), ("cloud", s_cloud), ("heuristic", s_heur), ("hybrid", s_hybrid)):
        p50 = _metric_float(s_obj, "p50_total_ms", "total_p50_ms", "p50_latency_ms", "p50_ms")
        p95 = _metric_float(s_obj, "p95_total_ms", "total_p95_ms", "p95_latency_ms", "p95_ms")
        assert p95 >= p50, f"[{setup_name}] p95 ({p95}) < p50 ({p50})"

    # Provenance consistency across JSON, MD, SVG + valid PNG plots
    metrics_str = json.dumps(metrics)
    svg_info = validate_svg_file(svg_path, feature="F18")
    validate_png_file(png_path, feature="F18")
    validate_png_file(diag_path, feature="F18")
    for tag in ("[MEASURED]", "[MODELED FROM PROFILE]"):
        assert tag in metrics_str, f"router_eval_metrics.json missing provenance tag {tag}"
        assert tag in summary_text, f"router_eval_summary.md missing provenance tag {tag}"
    assert "MEASURED" in svg_info["text"].upper() or "MODELED" in svg_info["text"].upper()


# -----------------------------------------------------------------------------
# Test #28: Android TelemetryExporter JSONL <-> Python Importer Grouped Quantiles
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F19")
@pytest.mark.feature("F8")
@pytest.mark.feature("F9")
def test_pair_android_telemetry_exporter_jsonl_and_python_importer_grouped_quantiles(
    eval_cli_runner: EvalCliRunner,
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Pair #28: Producer TelemetryExporter contract pairs with android_import.py grouped quantiles incl. USER_DEEPENED."""
    tel_sources = android_static_inspector.read_module_sources("telemetry", "main", strip_comments=True)
    exp_files = {p: txt for p, txt in tel_sources.items() if "TelemetryExporter" in p.name or "jsonl" in txt.lower()}
    assert exp_files, "Contract violation [F19]: TelemetryExporter missing in android/telemetry/src/main"
    exp_text = "\n".join(exp_files.values())
    for field_rx in (
        r"\b(?:router_latency_ms|routerLatencyMs)\b",
        r"\b(?:ttft_ms|ttftMs)\b",
        r"\b(?:total_latency_ms|totalLatencyMs)\b",
        r"\btarget\b",
        r"\bbackend\b",
        r"\b(?:primary_reason|primaryReason)\b",
    ):
        assert re.search(field_rx, exp_text), f"Contract violation [F19]: TelemetryExporter missing field `{field_rx}`"
    assert "raw_prompt" not in exp_text and "redaction_map" not in exp_text

    gradle_runner.ensure_full_android_verification()
    tel_junit = parse_junit_xml_dir(
        android_dir / "telemetry" / "build" / "test-results" / "testDebugUnitTest", feature="F19"
    )
    assert tel_junit.total_tests > 0 and tel_junit.failures == 0 and tel_junit.errors == 0 and tel_junit.skipped == 0
    assert len(tel_junit.matching_testcases(r"export|jsonl|telemetry")) >= 1

    # 16-record JSONL across 4 operational groups (4 records each)
    records: list[dict[str, Any]] = []
    idx = 0
    for target, backend_name, reason, ttfts in (
        ("LOCAL", "GPU", "LOCAL_TRANSFORM", (80.0, 90.0, 100.0, 110.0)),
        ("LOCAL", "CPU", "LOCAL_SIMPLE_QA", (240.0, 260.0, 280.0, 300.0)),
        ("CLOUD", None, "CLOUD_COMPLEX_RESEARCH", (900.0, 950.0, 1000.0, 1050.0)),
        ("CLOUD", None, "USER_DEEPENED", (1100.0, 1200.0, 1300.0, 1400.0)),
    ):
        for ttft in ttfts:
            idx += 1
            records.append(
                {
                    "session_id": "e2e-pair28",
                    "turn_id": f"turn-{idx:02d}",
                    "timestamp_ms": 1764345600000 + idx * 1000,
                    "device_model": "Pixel 9 Pro",
                    "os_api_level": 35,
                    "target": target,
                    "backend": backend_name,
                    "primary_reason": reason,
                    "router_latency_ms": 3.2,
                    "ttft_ms": ttft,
                    "total_latency_ms": ttft + 400.0,
                    "decode_tps": 22.0 if backend_name == "GPU" else (10.0 if backend_name == "CPU" else None),
                    "battery_level_pct": 82 - idx,
                    "thermal_effective_status": "NONE",
                    "process_pss_mb": 410 if target == "LOCAL" else 210,
                    "estimated_cost_usd": 0.0 if target == "LOCAL" else 0.0085,
                }
            )

    in_path = tmp_path / "telemetry_pair28.jsonl"
    in_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    out_dir = tmp_path / "import_out"
    res = eval_cli_runner.run_android_import(in_path, out_dir)
    assert res.returncode == 0, f"android_import.py failed (rc={res.returncode}):\n{res.stderr}"

    combined_texts = [res.stdout]
    parsed_json: Any = None
    candidate_files: list[pathlib.Path] = []
    if out_dir.is_dir():
        candidate_files = [p for p in sorted(out_dir.rglob("*")) if p.is_file()]
    elif out_dir.is_file():
        candidate_files = [out_dir]
    for p in candidate_files:
        txt = p.read_text(encoding="utf-8", errors="replace")
        combined_texts.append(txt)
        if parsed_json is None and (
            p.suffix.lower() == ".json" or txt.lstrip().startswith(("{", "["))
        ):
            try:
                parsed_json = json.loads(txt)
            except Exception:
                pass
    if parsed_json is None and res.stdout.lstrip().startswith(("{", "[")):
        try:
            parsed_json = json.loads(res.stdout)
        except Exception:
            pass

    all_output = "\n".join(combined_texts)
    assert "[LIVE_MEASURED]" in all_output, "android_import.py output missing [LIVE_MEASURED] provenance tag"
    for group_tok in ("LOCAL", "CLOUD", "GPU", "CPU", "USER_DEEPENED"):
        assert group_tok in all_output.upper(), (
            f"android_import.py output missing grouping token `{group_tok}`"
        )

    all_ttfts = [float(r["ttft_ms"]) for r in records]
    expected_p50 = compute_quantile(all_ttfts, 0.50)
    expected_p95 = compute_quantile(all_ttfts, 0.95)
    assert "16" in all_output

    nums_found = _collect_positive_numbers(parsed_json) if parsed_json is not None else [
        float(m.group(0)) for m in re.finditer(r"\b\d+(?:\.\d+)?\b", all_output)
    ]
    assert any(abs(v - expected_p50) <= 60.0 for v in nums_found), (
        f"Expected overall TTFT P50 near {expected_p50:.1f} ms in importer output"
    )
    assert any(abs(v - expected_p95) <= 60.0 for v in nums_found), (
        f"Expected overall TTFT P95 near {expected_p95:.1f} ms in importer output"
    )


# -----------------------------------------------------------------------------
# Test #29: KMP Pure JVM Boundary + Shared Artifact Digest Sync + Oracle
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F21")
@pytest.mark.feature("F6")
@pytest.mark.feature("F5")
def test_pair_pure_kotlin_kmp_boundary_shared_artifact_digest_sync_and_zero_android_bytecode(
    shared_dir: pathlib.Path,
    android_dir: pathlib.Path,
    gradle_runner: GradleRunner,
    kotlin_router_runner: KotlinRouterRunner,
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    """Pair #29: Pure-JVM :router-core JAR bytecode isolation, byte-for-byte shared SHA-256 sync, and live oracle match."""
    artifact_names = (
        "router_model_v1.json",
        "pii_rules_v1.json",
        "policy_defaults_v1.json",
        "pricing_v1.json",
    )
    shared_digests = {
        name: sha256_file(require_path(shared_dir / "router_model" / name, "F6", f"shared/router_model/{name}"))
        for name in artifact_names
    }
    shared_model_json = load_json(shared_dir / "router_model" / "router_model_v1.json")

    rc_build = android_static_inspector.strip_config_comments(
        require_path(
            android_dir / "router-core" / "build.gradle.kts", "F21", "android/router-core/build.gradle.kts"
        ).read_text(encoding="utf-8"),
        ".kts",
    )
    assert "com.android.library" not in rc_build and "com.android.application" not in rc_build
    assert "androidx." not in rc_build and "com.google.android" not in rc_build
    assert android_static_inspector.find_android_imports_in_router_core() == []

    jar_res = gradle_runner.run_tasks(":router-core:jar", use_cache=True, timeout=300.0)
    assert jar_res.returncode == 0, f":router-core:jar failed:\n{jar_res.stderr[-1500:]}"

    libs_dir = android_dir / "router-core" / "build" / "libs"
    jars = [
        p
        for p in sorted(libs_dir.glob("*.jar"))
        if not p.name.endswith(("-sources.jar", "-javadoc.jar"))
    ]
    assert jars, f"No compiled :router-core JAR found in {libs_dir}"
    jar_path = jars[0]

    # Check source resources & packaged JAR resources match shared/router_model/*.json byte-for-byte
    res_dir = android_dir / "router-core" / "src" / "main" / "resources"
    if res_dir.is_dir():
        for p in res_dir.rglob("*.json"):
            if p.name in shared_digests:
                assert sha256_file(p) == shared_digests[p.name], (
                    f"Drifted resource digest in {p}: != shared/router_model/{p.name}"
                )

    class_count = 0
    with zipfile.ZipFile(jar_path, "r") as zf:
        for info in zf.infolist():
            name = info.filename
            assert not name.startswith(("android/", "androidx/")), f"Android entry leaked into KMP JAR: {name}"
            if name.endswith(".class"):
                class_count += 1
                data = zf.read(name)
                assert data[:4] == b"\xca\xfe\xba\xbe", f"Invalid classfile magic in {name}"
                major_ver = struct.unpack(">H", data[6:8])[0]
                assert major_ver <= 61, f"{name} targets Java bytecode major {major_ver} > 61 (Java 17)"
                for forbidden in (b"Landroid/", b"Landroidx/", b"Lcom/google/ai/edge/litertlm/"):
                    assert forbidden not in data, f"Forbidden Android constant-pool ref {forbidden!r} in {name}"
            elif name.endswith(".json"):
                base = pathlib.PurePosixPath(name).name
                if base in shared_digests:
                    digest = hashlib.sha256(zf.read(name)).hexdigest()
                    assert digest == shared_digests[base], (
                        f"Packaged JAR artifact `{name}` SHA-256 differs from shared/router_model/{base}"
                    )
    assert class_count >= 5

    # Live oracle probability match proving compiled JVM JAR executes synced shared weights
    dc = make_device_context()
    probes = [
        "Summarize this meeting note into two bullets: We migrated CI to uv.",
        "What is the latest 2026 stock price of NVIDIA today?",
        "Compare SQLite WAL mode vs LMDB write amplification and cite benchmarks.",
    ]
    kt_out = kotlin_router_runner.run_batch(
        [{"id": f"kmp_{i}", "prompt": p, "query": p, "privacy_mode": "strict_local", "device_context": dc, "enable_cascade": True} for i, p in enumerate(probes)],
        timeout=120.0,
    )
    for p, kt in zip(probes, kt_out):
        oracle = oracle_compute_router_probabilities(shared_model_json, p)
        for cls in ROUTER_CLASSES:
            assert abs(kt["probabilities"][cls] - oracle["probabilities"][cls]) <= 1e-6
        assert abs(kt["p_cloud"] - oracle["p_cloud"]) <= 1e-6


# -----------------------------------------------------------------------------
# Test #30: Cross-Document Consistency — LEARNING_GUIDE, README, ARCHITECTURE, ON_DEVICE
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F22")
@pytest.mark.feature("F18")
@pytest.mark.feature("F19")
@pytest.mark.feature("F20")
def test_pair_learning_guide_readme_architecture_and_on_device_docs_cross_links_and_file_map(
    repo_root: pathlib.Path,
) -> None:
    """Pair #30: Cross-document link integrity, Pareto/eval references, and real repo file map across all 4 primary docs."""
    doc_paths = {
        "learning_guide": require_path(repo_root / "docs" / "LEARNING_GUIDE.md", "F22", "docs/LEARNING_GUIDE.md"),
        "readme": require_path(repo_root / "README.md", "F18", "README.md"),
        "architecture": require_path(repo_root / "docs" / "ARCHITECTURE.md", "F20", "docs/ARCHITECTURE.md"),
        "on_device": require_path(
            repo_root / "docs" / "ON_DEVICE_VERIFICATION.md", "F19", "docs/ON_DEVICE_VERIFICATION.md"
        ),
    }

    doc_texts: dict[str, str] = {}
    for key, path in doc_paths.items():
        text = path.read_text(encoding="utf-8")
        assert len(text) >= 1_500, f"Documentation file {path.relative_to(repo_root)} too short ({len(text)} chars)"
        doc_texts[key] = text

    # README.md cross-links to all 3 docs/ guides + Pareto benchmark plot/summary
    readme_text = doc_texts["readme"]
    for ref in ("docs/LEARNING_GUIDE.md", "docs/ARCHITECTURE.md", "docs/ON_DEVICE_VERIFICATION.md"):
        assert ref in readme_text, f"README.md missing cross-link to `{ref}`"
    assert "pareto_frontier" in readme_text.lower() or "router_eval_summary.md" in readme_text

    # LEARNING_GUIDE.md topic matrix from ORIGINAL_REQUEST Follow-up + PROJECT.md F22
    lg_low = doc_texts["learning_guide"].lower()
    topic_checks = {
        "calibration_and_temp": ("calibrat" in lg_low and "temperature" in lg_low),
        "zero_leakage": ("leakage" in lg_low or "disjoint" in lg_low),
        "pareto": ("pareto" in lg_low),
        "ttft": ("ttft" in lg_low),
        "litert_quant": ("litert" in lg_low and ("quantiz" in lg_low or "int4" in lg_low)),
        "thermal_connectivity": (
            "thermal" in lg_low and any(tok in lg_low for tok in ("captive", "validated", "connectivity"))
        ),
        "sse": ("sse" in lg_low or "server-sent" in lg_low),
        "ssrf": ("ssrf" in lg_low),
        "interview": ("interview" in lg_low),
    }
    missing_topics = [k for k, ok in topic_checks.items() if not ok]
    assert not missing_topics, f"docs/LEARNING_GUIDE.md missing Android-to-AI topics: {missing_topics}"

    # Zero broken relative Markdown links across ALL 4 docs
    repo_resolved = repo_root.resolve()
    broken_cross_links: list[str] = []
    for key, path in doc_paths.items():
        for lk in extract_markdown_links(doc_texts[key]):
            if lk["kind"] != "relative" or not lk["clean_target"]:
                continue
            target = (path.parent / lk["clean_target"]).resolve()
            if not target.is_relative_to(repo_resolved) or not target.exists():
                broken_cross_links.append(
                    f"{path.relative_to(repo_root)}:{lk['lineno']}: broken relative link `{lk['raw_target']}`"
                )
    assert not broken_cross_links, "Broken cross-document relative links:\n" + "\n".join(broken_cross_links)

    # Real codebase file-path mapping in LEARNING_GUIDE.md (>= 8 existing paths across >= 3 subsystems)
    lg_paths = extract_concrete_repo_paths(doc_texts["learning_guide"])
    existing_subsystems: set[str] = set()
    existing_paths: list[str] = []
    for _, rel_path in lg_paths:
        if is_gitignored_or_build_generated_path(rel_path):
            continue
        if any(rel_path.startswith(p) for p in ("shared/", "router_core/", "backend/", "evals/", "android/")):
            full = (repo_root / rel_path.rstrip("/")).resolve()
            assert full.is_relative_to(repo_resolved) and full.exists(), (
                f"docs/LEARNING_GUIDE.md references non-existent path `{rel_path}`"
            )
            existing_paths.append(rel_path)
            existing_subsystems.add(rel_path.split("/", 1)[0])
    assert len(existing_paths) >= 8, (
        f"Expected >= 8 existing subsystem paths in docs/LEARNING_GUIDE.md, got {len(existing_paths)}"
    )
    assert len(existing_subsystems) >= 3, (
        f"Expected >= 3 distinct repo subsystems mapped in docs/LEARNING_GUIDE.md, got {sorted(existing_subsystems)}"
    )
