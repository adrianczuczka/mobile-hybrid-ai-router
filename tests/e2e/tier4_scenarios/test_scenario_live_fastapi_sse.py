"""Tier 4 Real-World E2E Scenarios — Module 2: Live FastAPI REST & SSE Streaming (S4-S6).

Tests real loopback `uvicorn` FastAPI research backend sessions end-to-end:
- S4: Complete `/v1/health`, `/v1/models`, `/v1/route/explain`, sync `/v1/research`, and real
  incremental TCP/SSE `/v1/research/stream` session with TTFT, verified citations, and pricing math.
- S5: 6-phase adversarial resilience sequence (SSRF traps + hallucinated citations, 503 degraded
  search, 422 malformed JSON across all 3 POST endpoints, mid-stream LLM abort, 503 unconfigured, recovery).
- S6: Multi-provider isolation across 2 live backends, usage estimation fallback, and Android
  `CloudResearchClient` SSE wire compatibility.
"""

from __future__ import annotations

import contextlib
import pathlib
import re
from typing import Any, Callable

import pytest

from tests.e2e.harness import (
    SSRF_CANARY_TOKEN,
    AndroidSourceContractInspector,
    GradleRunner,
    HttpSseClient,
    LiveBackendProcess,
    MockOpenAIServer,
    MockSearchAndSsrfServer,
    assert_structured_error_envelope,
    extract_route_fields,
    load_json,
    parse_junit_xml_dir,
    require_path,
)


def _extract_model_rates(pricing_doc: dict[str, Any], model_id: str) -> tuple[float, float]:
    models = pricing_doc.get("llm_models") or pricing_doc.get("models") or {}
    entry = models.get(model_id) if isinstance(models, dict) else None
    if entry is None and isinstance(models, list):
        entry = next((m for m in models if isinstance(m, dict) and m.get("model_id") == model_id), None)
    assert isinstance(entry, dict), f"Model {model_id!r} missing from shared/router_model/pricing_v1.json"
    in_rate = float(
        next(
            entry[k]
            for k in ("input_per_1m_usd", "input_usd_per_1m", "prompt_per_1m_usd", "input_cost_per_1m_usd")
            if entry.get(k) is not None
        )
    )
    out_rate = float(
        next(
            entry[k]
            for k in ("output_per_1m_usd", "output_usd_per_1m", "completion_per_1m_usd", "output_cost_per_1m_usd")
            if entry.get(k) is not None
        )
    )
    return in_rate, out_rate


def _citation_index(citation: dict[str, Any]) -> int:
    for key in ("index", "id", "citation_id", "number"):
        if citation.get(key) is not None:
            return int(citation[key])
    raise AssertionError(f"Citation lacks 1-based index field: {citation}")


def _assert_provider_info(provider: Any) -> None:
    if isinstance(provider, str):
        assert provider.strip() != ""
    elif isinstance(provider, dict):
        llm_provider = provider.get("llm_provider")
        llm_model = provider.get("llm_model")
        assert isinstance(llm_provider, str) and llm_provider.strip() != "", (
            f"ProviderInfo.llm_provider must be a non-empty string: {provider!r}"
        )
        assert isinstance(llm_model, str) and llm_model.strip() != "", (
            f"ProviderInfo.llm_model must be a non-empty string: {provider!r}"
        )
        if "search_providers" in provider:
            assert isinstance(provider["search_providers"], list), (
                f"ProviderInfo.search_providers must be a list: {provider!r}"
            )
    else:
        raise AssertionError(f"Unexpected provider field type: {provider!r}")


@pytest.mark.tier4
@pytest.mark.feature("F1")
@pytest.mark.feature("F14")
@pytest.mark.feature("F15")
@pytest.mark.feature("F16")
def test_scenario_s04_live_fastapi_tcp_sse_research_session_ttft_cost_and_citations(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
    shared_dir: pathlib.Path,
    healthy_device_context: dict[str, Any],
) -> None:
    """S4: Full live FastAPI /v1 session covering health, models, route/explain, sync research, and SSE TTFT/citations."""
    backend, mock_openai, mock_search = clean_backend_mocks
    model_json = load_json(
        require_path(shared_dir / "router_model" / "router_model_v1.json", "F5", "router_model_v1.json")
    )
    pricing_json = load_json(
        require_path(shared_dir / "router_model" / "pricing_v1.json", "F16", "pricing_v1.json")
    )
    in_rate, out_rate = _extract_model_rates(pricing_json, backend.llm_model)

    # 1. GET /v1/health
    r_health = http_client.request_json(
        "GET", f"{backend.base_url}/v1/health", headers={"X-Request-ID": "req-s04-health"}
    )
    assert r_health.status == 200 and r_health.headers.get("x-request-id") == "req-s04-health"
    assert r_health.json_body["status"] == "ok"
    assert r_health.json_body["llm_configured"] is True
    assert r_health.json_body["llm_model"] == backend.llm_model
    assert r_health.json_body["router_model_id"] == model_json["model_id"]

    # 2. GET /v1/models
    r_models = http_client.request_json(
        "GET", f"{backend.base_url}/v1/models", headers={"X-Request-ID": "req-s04-models"}
    )
    assert r_models.status == 200 and r_models.headers.get("x-request-id") == "req-s04-models"
    models_body = r_models.json_body
    local_in, local_out = _extract_model_rates(models_body, "local/on-device")
    assert local_in == pytest.approx(0.0, abs=1e-12) and local_out == pytest.approx(0.0, abs=1e-12)
    api_in, api_out = _extract_model_rates(models_body, backend.llm_model)
    assert api_in == pytest.approx(in_rate, rel=1e-6) and api_out == pytest.approx(out_rate, rel=1e-6)

    # 3. POST /v1/route/explain
    query = (
        "Compare 2026 on-device LiteRT-LM vs llama.cpp latency, RAM usage, "
        "and quantization trade-offs with official citations."
    )
    r_explain = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/route/explain",
        body={
            "query": query,
            "privacy_mode": "strict_local",
            "device_context": healthy_device_context,
            "enable_cascade": True,
        },
        headers={"X-Request-ID": "req-s04-explain"},
    )
    assert r_explain.status == 200 and r_explain.headers.get("x-request-id") == "req-s04-explain"
    explain_dec = extract_route_fields(r_explain.json_body)
    assert explain_dec["target"] == "CLOUD" and explain_dec["cloud_allowed"] is True
    assert explain_dec["p_cloud"] >= 0.62 and len(explain_dec["top_features"]) >= 1
    assert len(mock_openai.captured_requests) == 0 and len(mock_search.captured_requests) == 0

    # 4. POST /v1/research (Sync Cited Synthesis + Exact Pricing Accounting)
    verified_sources = [
        {
            "title": "LiteRT-LM 2026 Guide",
            "url": "https://docs.example.test/litert-2026",
            "snippet": "LiteRT-LM executes INT4 quantized models on Android GPU/NPU.",
        },
        {
            "title": "llama.cpp 2026 Benchmarks",
            "url": "https://bench.example.test/llamacpp-2026",
            "snippet": "llama.cpp provides portable GGUF inference across CPUs and GPUs.",
        },
    ]
    mock_search.config.results = list(verified_sources)
    mock_openai.config.prompt_tokens = 1500
    mock_openai.config.completion_tokens = 400
    mock_openai.config.include_usage = True
    mock_openai.config.answer_text = (
        "LiteRT-LM accelerates Android GPU/NPU execution [1], "
        "whereas llama.cpp targets cross-platform GGUF inference [2]."
    )

    r_sync = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/research",
        body={
            "query": query,
            "route_context": {"route_source": "ML_CLOUD", "p_cloud": explain_dec["p_cloud"]},
        },
        headers={"X-Request-ID": "req-s04-sync"},
    )
    assert r_sync.status == 200 and isinstance(r_sync.json_body, dict)
    sync_body = r_sync.json_body
    assert r_sync.headers.get("x-request-id") == "req-s04-sync"
    assert sync_body["request_id"] == "req-s04-sync"
    assert sync_body["search_status"] == "ok"
    assert len(sync_body["citations"]) == 2
    assert sorted(_citation_index(c) for c in sync_body["citations"]) == [1, 2]
    assert "[1]" in sync_body["answer"] and "[2]" in sync_body["answer"]
    assert float(sync_body["citation_coverage_ratio"]) > 0.0

    n_sync_llm = len(mock_openai.captured_requests)
    assert n_sync_llm >= 1
    u_sync = sync_body["usage"]
    assert u_sync["usage_estimated"] is False
    pt_s = int(u_sync["prompt_tokens"])
    ct_s = int(u_sync["completion_tokens"])
    assert pt_s in (1500, 1500 * n_sync_llm) and ct_s in (400, 400 * n_sync_llm)
    assert int(u_sync["total_tokens"]) == pt_s + ct_s
    exp_llm_s = (pt_s / 1_000_000.0) * in_rate + (ct_s / 1_000_000.0) * out_rate
    assert float(u_sync["llm_cost_usd"]) == pytest.approx(exp_llm_s, rel=1e-6, abs=1e-9)
    assert int(u_sync["search_queries_count"]) >= 1 and float(u_sync["search_cost_usd"]) >= 0.0
    assert float(u_sync["total_cost_usd"]) == pytest.approx(
        float(u_sync["llm_cost_usd"]) + float(u_sync["search_cost_usd"]), abs=1e-9
    )

    # 5. POST /v1/research/stream (Incremental TCP/SSE + Real Client-Measured TTFT)
    mock_openai.reset()
    mock_search.reset()
    mock_search.config.results = list(verified_sources)
    mock_openai.config.first_chunk_delay_s = 0.08
    mock_openai.config.custom_chunks = [
        "LiteRT-LM accelerates ",
        "Android GPU inference [1]. ",
        "llama.cpp targets ",
        "portable GGUF models [2].",
    ]
    mock_openai.config.prompt_tokens = 1600
    mock_openai.config.completion_tokens = 420
    mock_openai.config.include_usage = True

    stream = http_client.stream_sse(
        "POST",
        f"{backend.base_url}/v1/research/stream",
        body={
            "query": query,
            "route_context": {"route_source": "ML_CLOUD", "p_cloud": explain_dec["p_cloud"]},
        },
        headers={"X-Request-ID": "req-s04-stream"},
    )
    assert stream.status == 200 and stream.stream_aborted is False
    assert stream.headers.get("content-type", "").startswith("text/event-stream")
    assert "no-cache" in stream.headers.get("cache-control", "").lower()
    assert stream.headers.get("x-accel-buffering", "").lower() == "no"
    assert stream.headers.get("x-request-id") == "req-s04-stream"

    status_evs = [e for e in stream.events if e.event == "status"]
    sources_evs = [e for e in stream.events if e.event == "sources"]
    delta_evs = [e for e in stream.events if e.event == "delta"]
    done_evs = [e for e in stream.events if e.event == "done"]
    assert len(status_evs) >= 1 and len(sources_evs) == 1 and len(delta_evs) >= 2 and len(done_evs) == 1
    assert stream.events[-1].event == "done"

    valid_stages = {"planning", "searching", "fetching", "synthesizing"}
    assert all(e.data_json.get("stage") in valid_stages for e in status_evs)
    assert sources_evs[0].data_json.get("search_status") == "ok"
    assert len(sources_evs[0].data_json.get("citations") or []) == 2

    token_indices = [int(e.data_json["token_index"]) for e in delta_evs]
    assert all(str(e.data_json.get("text") or "") != "" for e in delta_evs)
    assert token_indices == sorted(token_indices) and len(set(token_indices)) == len(token_indices)

    assert stream.ttft_ms is not None and 50.0 <= stream.ttft_ms <= stream.total_ms
    assert sources_evs[0].received_ms <= delta_evs[0].received_ms <= delta_evs[-1].received_ms <= done_evs[0].received_ms

    done_body = done_evs[0].data_json
    assert done_body["request_id"] == "req-s04-stream"
    assert "[1]" in done_body["answer"] and "[2]" in done_body["answer"]
    assert float(done_body["timing"]["total_ms"]) >= float(done_body["timing"]["e2e_ttft_ms"]) >= 0.0
    _assert_provider_info(done_body["provider"])

    n_stream_llm = len(mock_openai.captured_requests)
    u_st = done_body["usage"]
    assert u_st["usage_estimated"] is False
    pt_st = int(u_st["prompt_tokens"])
    ct_st = int(u_st["completion_tokens"])
    assert pt_st in (1600, 1600 * n_stream_llm) and ct_st in (420, 420 * n_stream_llm)
    exp_llm_st = (pt_st / 1_000_000.0) * in_rate + (ct_st / 1_000_000.0) * out_rate
    assert float(u_st["llm_cost_usd"]) == pytest.approx(exp_llm_st, rel=1e-6, abs=1e-9)
    assert float(u_st["total_cost_usd"]) == pytest.approx(
        float(u_st["llm_cost_usd"]) + float(u_st["search_cost_usd"]), abs=1e-9
    )


@pytest.mark.tier4
@pytest.mark.feature("F14")
@pytest.mark.feature("F15")
@pytest.mark.feature("F16")
def test_scenario_s05_adversarial_resilience_ssrf_citations_degraded_422_503_abort(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    backend_server_factory: Callable[..., LiveBackendProcess],
    http_client: HttpSseClient,
) -> None:
    """S5: 6-phase adversarial fault sequence verifying SSRF, degraded search, 422, mid-stream abort, 503, and recovery."""
    backend, mock_openai, mock_search = clean_backend_mocks

    # Phase A: SSRF traps + hallucinated citations stripped
    mock_search.config.results = [
        {"title": "Loopback Secret", "url": f"{mock_search.base_url}/secret", "snippet": "Internal."},
        {"title": "Loopback Redirect", "url": f"{mock_search.base_url}/redirect/loopback", "snippet": "Redirect."},
        {
            "title": "Cloud Metadata",
            "url": "http://169.254.169.254/latest/meta-data/iam/security-credentials/",
            "snippet": "Metadata.",
        },
        {"title": "Safe Anchor", "url": "https://docs.example.test/safe-anchor", "snippet": "Safe content."},
    ]
    mock_openai.config.answer_text = "Verified mobile finding [1]. Bogus refs [99] and [0] must be removed."
    r_a = http_client.request_json(
        "POST", f"{backend.base_url}/v1/research", body={"query": "Audit 2026 edge security architecture."}
    )
    assert r_a.status == 200 and isinstance(r_a.json_body, dict)
    assert len(mock_search.secret_hits) == 0
    assert SSRF_CANARY_TOKEN not in str(r_a.json_body.get("answer") or "")
    for req in mock_openai.captured_requests:
        assert SSRF_CANARY_TOKEN not in req.raw_body.decode("utf-8", errors="replace")
    assert "[99]" not in r_a.json_body["answer"] and "[0]" not in r_a.json_body["answer"]

    # Phase B: Degraded 503 search graceful degradation on SSE
    mock_openai.reset()
    mock_search.reset()
    mock_search.config.force_http_status = 503
    mock_openai.config.custom_chunks = ["Search unavailable; general overview [1] [99]."]
    s_b = http_client.stream_sse(
        "POST", f"{backend.base_url}/v1/research/stream", body={"query": "Degraded search test."}
    )
    assert s_b.status == 200 and s_b.stream_aborted is False
    src_b = next(e.data_json for e in s_b.events if e.event == "sources")
    done_b = next(e.data_json for e in s_b.events if e.event == "done")
    assert src_b["search_status"] == "degraded" and (src_b["citations"] or []) == []
    assert done_b["search_status"] == "degraded" and (done_b["citations"] or []) == []
    assert float(done_b["citation_coverage_ratio"]) == pytest.approx(0.0, abs=1e-9)
    assert "[1]" not in done_b["answer"] and "[99]" not in done_b["answer"]

    # Phase C: Malformed JSON 422 structured envelope across ALL 3 POST endpoints
    malformed_results: dict[str, dict[str, Any]] = {}
    for ep in ("/v1/research", "/v1/research/stream", "/v1/route/explain"):
        raw_r = http_client.request_raw(
            "POST",
            f"{backend.base_url}{ep}",
            raw_body=b'{"query": "unterminated',
            headers={"Content-Type": "application/json"},
        )
        malformed_results[ep] = assert_structured_error_envelope(
            raw_r, expected_statuses=(400, 422), expected_retryable=False
        )
        assert "detail" not in (raw_r.json_body or {})
    assert len(malformed_results) == 3

    # Phase D: Mid-stream chunked LLM abort emits event: error and zero done
    mock_openai.reset()
    mock_search.reset()
    mock_openai.config.custom_chunks = ["First delta chunk "]
    mock_openai.config.mid_stream_error = True
    s_d = http_client.stream_sse(
        "POST", f"{backend.base_url}/v1/research/stream", body={"query": "Mid-stream abort test."}
    )
    assert s_d.status == 200
    err_d = [e for e in s_d.events if e.event == "error"]
    done_d = [e for e in s_d.events if e.event == "done"]
    assert len(err_d) >= 1 and len(done_d) == 0
    err_obj = err_d[0].data_json
    assert err_obj.get("code") and err_obj.get("message")
    assert err_obj.get("retryable") is True
    assert err_obj.get("request_id") == s_d.headers.get("x-request-id")

    # Phase E: Unconfigured backend -> HTTP 503 LLM_PROVIDER_UNCONFIGURED (zero fake answers)
    unconf = backend_server_factory(configured=False)
    h_unconf = http_client.request_json("GET", f"{unconf.base_url}/v1/health")
    assert h_unconf.status == 200 and h_unconf.json_body["llm_configured"] is False
    for ep in ("/v1/research", "/v1/research/stream"):
        r_503 = http_client.request_json("POST", f"{unconf.base_url}{ep}", body={"query": "Unconfigured query."})
        assert_structured_error_envelope(
            r_503, expected_statuses=(503,), expected_code="LLM_PROVIDER_UNCONFIGURED"
        )
        assert "answer" not in (r_503.json_body or {})

    # Phase F: Post-adversarial recovery check on primary backend
    mock_openai.reset()
    mock_search.reset()
    h_rec = http_client.request_json("GET", f"{backend.base_url}/v1/health")
    r_rec = http_client.request_json(
        "POST", f"{backend.base_url}/v1/research", body={"query": "Post-fault healthy recovery query."}
    )
    assert h_rec.status == 200 and r_rec.status == 200 and r_rec.json_body.get("search_status") == "ok"


@pytest.mark.tier4
@pytest.mark.feature("F14")
@pytest.mark.feature("F16")
@pytest.mark.feature("F20")
def test_scenario_s06_multi_provider_isolation_usage_fallback_and_android_sse_compat(
    backend_server_factory: Callable[..., LiveBackendProcess],
    http_client: HttpSseClient,
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    """S6: Dual isolated backends (Gemini vs OpenAI), usage fallback, live 5-event observation, and Android SSE compat."""
    with contextlib.ExitStack() as stack:
        mock_llm_a = MockOpenAIServer().start()
        stack.callback(mock_llm_a.stop)
        mock_search_a = MockSearchAndSsrfServer().start()
        stack.callback(mock_search_a.stop)
        mock_llm_b = MockOpenAIServer().start()
        stack.callback(mock_llm_b.stop)
        mock_search_b = MockSearchAndSsrfServer().start()
        stack.callback(mock_search_b.stop)

        backend_gemini = backend_server_factory(
            configured=True,
            mock_openai_url=mock_llm_a.base_url,
            mock_search_url=mock_search_a.base_url,
            llm_provider="openrouter",
            llm_model="google/gemini-2.5-flash",
            llm_api_key="sk-e2e-s06-gemini",
        )
        backend_openai = backend_server_factory(
            configured=True,
            mock_openai_url=mock_llm_b.base_url,
            mock_search_url=mock_search_b.base_url,
            llm_provider="openai",
            llm_model="openai/gpt-4o-mini",
            llm_api_key="sk-e2e-s06-openai",
        )

        h_a = http_client.request_json("GET", f"{backend_gemini.base_url}/v1/health")
        h_b = http_client.request_json("GET", f"{backend_openai.base_url}/v1/health")
        assert h_a.status == 200 and h_a.json_body["llm_configured"] is True
        assert h_a.json_body["llm_model"] == "google/gemini-2.5-flash"
        assert h_b.status == 200 and h_b.json_body["llm_configured"] is True
        assert h_b.json_body["llm_model"] == "openai/gpt-4o-mini"

        # 1. Stream on Gemini backend (exact usage) — assert zero cross-talk to B
        mock_llm_a.config.include_usage = True
        mock_llm_a.config.prompt_tokens = 920
        mock_llm_a.config.completion_tokens = 180
        stream_a = http_client.stream_sse(
            "POST",
            f"{backend_gemini.base_url}/v1/research/stream",
            body={"query": "Compare 2026 edge NPU architectures."},
        )
        assert stream_a.status == 200 and stream_a.stream_aborted is False
        assert len(mock_llm_b.captured_requests) == 0 and len(mock_search_b.captured_requests) == 0
        stream_reqs_a = [r for r in mock_llm_a.captured_requests if (r.json_body or {}).get("stream") is True]
        assert len(stream_reqs_a) >= 1
        assert stream_reqs_a[-1].headers.get("authorization") == "Bearer sk-e2e-s06-gemini"
        assert stream_reqs_a[-1].json_body["model"] == "google/gemini-2.5-flash"
        assert stream_reqs_a[-1].json_body.get("stream_options") == {"include_usage": True}
        done_a = next(e.data_json for e in stream_a.events if e.event == "done")
        assert done_a["usage"]["usage_estimated"] is False
        happy_wire_events = {e.event for e in stream_a.events}

        # 2. Stream on OpenAI backend (usage omitted -> fallback estimation) — assert zero cross-talk back to A
        a_llm_before = len(mock_llm_a.captured_requests)
        a_search_before = len(mock_search_a.captured_requests)
        mock_llm_b.config.include_usage = False
        stream_b = http_client.stream_sse(
            "POST",
            f"{backend_openai.base_url}/v1/research/stream",
            body={"query": "Compare 2026 edge NPU architectures."},
        )
        assert stream_b.status == 200 and stream_b.stream_aborted is False
        assert len(mock_llm_a.captured_requests) == a_llm_before
        assert len(mock_search_a.captured_requests) == a_search_before
        stream_reqs_b = [r for r in mock_llm_b.captured_requests if (r.json_body or {}).get("stream") is True]
        assert len(stream_reqs_b) >= 1
        assert stream_reqs_b[-1].headers.get("authorization") == "Bearer sk-e2e-s06-openai"
        assert stream_reqs_b[-1].json_body["model"] in ("openai/gpt-4o-mini", "gpt-4o-mini")
        assert stream_reqs_b[-1].json_body.get("stream_options") == {"include_usage": True}
        done_b = next(e.data_json for e in stream_b.events if e.event == "done")
        u_b = done_b["usage"]
        assert u_b["usage_estimated"] is True
        assert int(u_b["prompt_tokens"]) > 0 and int(u_b["completion_tokens"]) > 0
        assert int(u_b["total_tokens"]) == int(u_b["prompt_tokens"]) + int(u_b["completion_tokens"])
        assert float(u_b["total_cost_usd"]) >= 0.0

        # 3. Observe live event: error on B and confirm all 5 canonical SSE wire event types
        mock_llm_b.config.mid_stream_error = True
        stream_err = http_client.stream_sse(
            "POST",
            f"{backend_openai.base_url}/v1/research/stream",
            body={"query": "Observe SSE error event."},
        )
        error_wire_events = {e.event for e in stream_err.events}
        all_observed_wire_events = happy_wire_events | error_wire_events
        assert {"status", "sources", "delta", "done", "error"}.issubset(all_observed_wire_events)

    # 4. Cross-verify Android :app CloudResearchClient against observed live wire event types
    app_sources = android_static_inspector.read_module_sources("app", "main", strip_comments=True)
    client_files = {
        p: txt
        for p, txt in app_sources.items()
        if "CloudResearchClient" in p.name or "/v1/research/stream" in txt
    }
    assert client_files, "Contract violation [F20]: CloudResearchClient missing in android/app/src/main"
    combined_client = "\n".join(client_files.values())
    assert "/v1/research/stream" in combined_client
    for ev_type in ("status", "sources", "delta", "done", "error"):
        assert re.search(rf'["\']{ev_type}["\']', combined_client), (
            f"Android CloudResearchClient does not handle observed live SSE event `{ev_type}`"
        )

    gradle_runner.ensure_full_android_verification()
    app_junit = parse_junit_xml_dir(
        android_dir / "app" / "build" / "test-results" / "testDebugUnitTest", feature="F20"
    )
    assert app_junit.total_tests > 0 and app_junit.failures == 0 and app_junit.errors == 0 and app_junit.skipped == 0
    assert len(app_junit.matching_testcases(r"sse|stream|cloudresearch|researchclient")) >= 1
