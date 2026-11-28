"""Tier 1 Feature Coverage Tests: F14 (FastAPI /v1 REST+SSE), F15 (Async Search/SSRF/Citations), F16 (Pluggable Providers).

17 opaque-box happy-path contract tests:
- F14: 6 tests
- F15: 6 tests
- F16: 5 tests
"""

from __future__ import annotations

import math
import pathlib
import urllib.parse
from typing import Any, Callable

import pytest

from tests.e2e.harness import (
    SSRF_CANARY_TOKEN,
    EvalCliRunner,
    HttpSseClient,
    LiveBackendProcess,
    MockOpenAIServer,
    MockSearchAndSsrfServer,
    assert_structured_error_envelope,
    extract_route_fields,
    load_json,
    require_path,
)


def _find_model_pricing(pricing_doc: dict[str, Any], model_id: str) -> dict[str, Any] | None:
    models = pricing_doc.get("models") or pricing_doc.get("llm_models") or pricing_doc
    if isinstance(models, dict) and model_id in models and isinstance(models[model_id], dict):
        return models[model_id]
    if isinstance(models, list):
        for entry in models:
            if isinstance(entry, dict) and (entry.get("id") == model_id or entry.get("model_id") == model_id):
                return entry
    return None


def _extract_rate(entry: dict[str, Any], kind: str) -> float:
    for key in (
        f"{kind}_per_1m_usd",
        f"{kind}_usd_per_1m",
        f"{kind}_per_million_usd",
        f"{kind}_cost_per_1m_usd",
        f"{kind}_per_1m",
    ):
        if key in entry:
            return float(entry[key])
    raise AssertionError(f"Could not extract {kind} per-1M USD rate from pricing entry: {entry!r}")


def _assert_valid_provider_field(provider: Any) -> None:
    """Accept canonical `ProviderInfo` object (`research_api.schema.json`) or non-empty str."""
    if isinstance(provider, dict):
        assert isinstance(provider.get("llm_provider"), str) and provider["llm_provider"].strip(), (
            f"ProviderInfo missing non-empty `llm_provider`: {provider!r}"
        )
        assert isinstance(provider.get("llm_model"), str) and provider["llm_model"].strip(), (
            f"ProviderInfo missing non-empty `llm_model`: {provider!r}"
        )
        if "search_providers" in provider:
            assert isinstance(provider["search_providers"], list)
    else:
        assert isinstance(provider, str) and provider.strip(), (
            f"Expected ProviderInfo dict or non-empty provider string, got {provider!r}"
        )


def _citation_index(citation: dict[str, Any]) -> int:
    """Read canonical 1-based `index` (`research_api.schema.json`) with fallback to `id`."""
    raw = citation["index"] if "index" in citation else citation["id"]
    return int(raw)


# =============================================================================
# Feature F14: Platform-Agnostic FastAPI Service & `/v1` REST/SSE API (6 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F14")
def test_f14_health_endpoint_contract_and_request_id(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
    shared_dir: pathlib.Path,
) -> None:
    backend, _, _ = clean_backend_mocks
    model_json = load_json(
        require_path(
            shared_dir / "router_model" / "router_model_v1.json",
            "F14",
            "shared/router_model/router_model_v1.json",
        )
    )
    resp = http_client.request_json("GET", f"{backend.base_url}/v1/health")
    assert resp.status == 200
    assert resp.headers.get("x-request-id")
    body = resp.json_body
    assert isinstance(body, dict)
    assert str(body["status"]).lower() in ("ok", "healthy")
    assert isinstance(body["version"], str) and body["version"].strip()
    assert isinstance(body["llm_provider"], str) and body["llm_provider"].strip()
    assert body["llm_configured"] is True
    assert body["llm_model"] == backend.llm_model
    assert isinstance(body["search_providers"], list)
    assert all(isinstance(p, str) for p in body["search_providers"])
    assert body["router_model_id"] == model_json["model_id"]


@pytest.mark.tier1
@pytest.mark.feature("F14")
def test_f14_models_endpoint_matches_shared_pricing_catalog(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
    shared_dir: pathlib.Path,
) -> None:
    backend, _, _ = clean_backend_mocks
    pricing = load_json(
        require_path(
            shared_dir / "router_model" / "pricing_v1.json",
            "F14",
            "shared/router_model/pricing_v1.json",
        )
    )
    resp = http_client.request_json("GET", f"{backend.base_url}/v1/models")
    assert resp.status == 200
    assert resp.headers.get("x-request-id")
    body = resp.json_body
    assert isinstance(body, (dict, list))

    api_models: dict[str, dict[str, Any]] = {}
    if isinstance(body, dict):
        raw_models = body.get("llm_models") if "llm_models" in body else body.get("models")
        if "search_providers" in body:
            assert isinstance(body["search_providers"], list) and len(body["search_providers"]) >= 1
    else:
        raw_models = body
    if isinstance(raw_models, dict):
        api_models = {k: v for k, v in raw_models.items() if isinstance(v, dict)}
    elif isinstance(raw_models, list):
        for m in raw_models:
            if isinstance(m, dict):
                mid = str(m.get("model_id") or m.get("id") or m.get("name") or "")
                if mid:
                    api_models[mid] = m

    assert "local/on-device" in api_models, f"Missing `local/on-device` in /v1/models: {api_models.keys()}"
    assert _extract_rate(api_models["local/on-device"], "input") == pytest.approx(0.0, abs=1e-9)
    assert _extract_rate(api_models["local/on-device"], "output") == pytest.approx(0.0, abs=1e-9)

    cloud_candidates = ("openai/gpt-4o-mini", "google/gemini-2.5-flash")
    matched = [mid for mid in cloud_candidates if mid in api_models]
    assert matched, f"Expected at least one cloud model from {cloud_candidates} in /v1/models"
    for mid in matched:
        ref = _find_model_pricing(pricing, mid)
        assert ref is not None
        assert _extract_rate(api_models[mid], "input") == pytest.approx(_extract_rate(ref, "input"), abs=1e-9)
        assert _extract_rate(api_models[mid], "output") == pytest.approx(_extract_rate(ref, "output"), abs=1e-9)


@pytest.mark.tier1
@pytest.mark.feature("F14")
def test_f14_route_explain_endpoint_returns_full_decision_and_features(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
    healthy_device_context: dict[str, Any],
) -> None:
    backend, _, _ = clean_backend_mocks
    resp = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/route/explain",
        body={
            "query": (
                "Summarize this paragraph in 2 bullet points: "
                "Hybrid mobile routers cut cloud costs while keeping quality high."
            ),
            "privacy_mode": "strict_local",
            "enable_cascade": True,
            "device_context": healthy_device_context,
        },
    )
    assert resp.status == 200
    assert resp.headers.get("x-request-id")
    dec = extract_route_fields(resp.json_body)
    assert dec["target"] == "LOCAL"
    assert len(dec["probabilities"]) == 4
    assert all(0.0 <= p <= 1.0 and math.isfinite(p) for p in dec["probabilities"].values())
    assert abs(sum(dec["probabilities"].values()) - 1.0) <= 1e-5
    assert isinstance(dec["pii_scan"], dict)
    assert isinstance(dec["top_features"], list) and len(dec["top_features"]) >= 1
    assert dec["router_latency_ms"] is not None and 0.0 <= dec["router_latency_ms"] < 200.0


@pytest.mark.tier1
@pytest.mark.feature("F14")
def test_f14_research_non_streaming_returns_complete_cited_schema(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
) -> None:
    backend, mock_openai, _mock_search = clean_backend_mocks
    mock_openai.config.answer_text = (
        "LiteRT-LM accelerates quantized local models on mobile GPUs [1]. "
        "Hybrid routing delegates complex synthesis to cited cloud agents [2]."
    )
    mock_openai.config.prompt_tokens = 1200
    mock_openai.config.completion_tokens = 300
    mock_openai.config.include_usage = True

    resp = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/research",
        body={"query": "Compare 2026 edge AI inference runtimes with citations."},
    )
    assert resp.status == 200, f"/v1/research failed: {resp.raw_body!r}"
    req_id_hdr = resp.headers.get("x-request-id")
    assert req_id_hdr
    body = resp.json_body
    assert body["request_id"] == req_id_hdr
    assert isinstance(body["answer"], str) and body["answer"].strip()
    assert isinstance(body["citations"], list) and len(body["citations"]) == 2
    assert isinstance(body["sub_queries"], list) and len(body["sub_queries"]) >= 1
    assert body["search_status"] == "ok"
    _assert_valid_provider_field(body["provider"])
    assert 0.0 <= float(body["citation_coverage_ratio"]) <= 1.0

    n_llm_calls = len(mock_openai.captured_requests)
    assert n_llm_calls >= 1, "Expected at least one captured LLM request"
    usage = body["usage"]
    assert usage["prompt_tokens"] in (1200, 1200 * n_llm_calls), (
        f"Expected prompt_tokens in (1200, {1200 * n_llm_calls}) for {n_llm_calls} LLM call(s), got {usage}"
    )
    assert usage["completion_tokens"] in (300, 300 * n_llm_calls), (
        f"Expected completion_tokens in (300, {300 * n_llm_calls}) for {n_llm_calls} LLM call(s), got {usage}"
    )
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert usage["search_queries_count"] >= 1
    assert usage["llm_cost_usd"] >= 0.0
    assert usage["search_cost_usd"] >= 0.0
    assert usage["total_cost_usd"] == pytest.approx(
        usage["llm_cost_usd"] + usage["search_cost_usd"], abs=1e-9
    )
    assert usage["usage_estimated"] is False

    timing = body["timing"]
    for key in ("plan_ms", "search_ms", "fetch_ms", "llm_ttft_ms", "e2e_ttft_ms", "total_ms"):
        assert key in timing and float(timing[key]) >= 0.0
    assert float(timing["total_ms"]) >= float(timing["e2e_ttft_ms"])


@pytest.mark.tier1
@pytest.mark.feature("F14")
def test_f14_research_stream_sse_headers_and_ordered_event_lifecycle(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
) -> None:
    backend, mock_openai, _mock_search = clean_backend_mocks
    mock_openai.config.custom_chunks = [
        "LiteRT-LM ",
        "improves NPU latency [1]. ",
        "llama.cpp offers ",
        "broad GGUF portability [2].",
    ]
    mock_openai.config.include_usage = True

    stream = http_client.stream_sse(
        "POST",
        f"{backend.base_url}/v1/research/stream",
        body={"query": "Analyze LiteRT-LM vs llama.cpp on Android in 2026 with citations."},
    )
    assert stream.status == 200
    assert stream.headers.get("content-type", "").lower().startswith("text/event-stream")
    assert "no-cache" in stream.headers.get("cache-control", "").lower()
    assert stream.headers.get("x-accel-buffering", "").lower() == "no"
    req_id = stream.headers.get("x-request-id")
    assert req_id

    names = [e.event for e in stream.events]
    status_events = [e for e in stream.events if e.event == "status"]
    sources_events = [e for e in stream.events if e.event == "sources"]
    delta_events = [e for e in stream.events if e.event == "delta"]
    done_events = [e for e in stream.events if e.event == "done"]

    assert len(status_events) >= 1
    for ev in status_events:
        assert ev.data_json["stage"] in {"planning", "searching", "fetching", "synthesizing"}
        assert isinstance(ev.data_json["detail"], str)
        assert float(ev.data_json["elapsed_ms"]) >= 0.0

    assert len(sources_events) == 1
    src_data = sources_events[0].data_json
    assert src_data["search_status"] == "ok"
    assert isinstance(src_data["citations"], list) and len(src_data["citations"]) >= 1
    assert isinstance(src_data["sub_queries"], list) and len(src_data["sub_queries"]) >= 1
    assert float(src_data["search_ms"]) >= 0.0

    assert len(delta_events) >= 2
    first_sources_idx = names.index("sources")
    first_delta_idx = names.index("delta")
    assert first_sources_idx < first_delta_idx

    prev_tok_idx = -1
    for ev in delta_events:
        assert isinstance(ev.data_json["text"], str) and len(ev.data_json["text"]) > 0
        tok_idx = int(ev.data_json["token_index"])
        assert tok_idx > prev_tok_idx
        prev_tok_idx = tok_idx

    assert len(done_events) == 1 and names[-1] == "done"
    done = done_events[0].data_json
    assert done["request_id"] == req_id
    for req_key in (
        "answer",
        "citations",
        "sub_queries",
        "search_status",
        "provider",
        "usage",
        "timing",
        "citation_coverage_ratio",
        "finish_reason",
    ):
        assert req_key in done
    _assert_valid_provider_field(done["provider"])
    assert done["finish_reason"]


@pytest.mark.tier1
@pytest.mark.feature("F14")
def test_f14_unconfigured_llm_returns_http_503_zero_fake_answers(
    backend_server_factory: Callable[..., LiveBackendProcess],
    http_client: HttpSseClient,
) -> None:
    backend = backend_server_factory(configured=False)

    health = http_client.request_json("GET", f"{backend.base_url}/v1/health")
    assert health.status == 200
    assert health.json_body["llm_configured"] is False

    res_sync = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/research",
        body={"query": "Latest AI benchmarks 2026"},
    )
    assert_structured_error_envelope(
        res_sync,
        expected_statuses=(503,),
        expected_code="LLM_PROVIDER_UNCONFIGURED",
    )
    assert "answer" not in (res_sync.json_body or {})

    res_stream = http_client.stream_sse(
        "POST",
        f"{backend.base_url}/v1/research/stream",
        body={"query": "Latest AI benchmarks 2026"},
    )
    assert res_stream.status == 503
    assert isinstance(res_stream.error_json, dict)
    assert res_stream.error_json["error"]["code"] == "LLM_PROVIDER_UNCONFIGURED"
    assert res_stream.error_json["error"]["request_id"] == res_stream.headers.get("x-request-id")


# =============================================================================
# Feature F15: Async Web-Search, SSRF-Safe Fetcher & Cited Synthesis (6 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F15")
def test_f15_async_planner_and_composite_search_deduplicates_urls(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
) -> None:
    backend, _mock_openai, mock_search = clean_backend_mocks
    mock_search.config.results = [
        {
            "title": "LiteRT Docs Primary",
            "url": "https://docs.example.test/litert",
            "snippet": "Primary LiteRT-LM documentation.",
            "score": 0.95,
        },
        {
            "title": "LiteRT Docs Duplicate",
            "url": "https://docs.example.test/litert",
            "snippet": "Exact duplicate URL from second query.",
            "score": 0.92,
        },
        {
            "title": "LiteRT Docs Trailing Slash",
            "url": "https://docs.example.test/litert/",
            "snippet": "Duplicate URL with trailing slash.",
            "score": 0.90,
        },
        {
            "title": "Mobile AI Benchmarks",
            "url": "https://bench.example.test/mobile-ai",
            "snippet": "Mobile NPU and CPU benchmark comparison.",
            "score": 0.88,
        },
    ]

    resp = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/research",
        body={"query": "Compare LiteRT-LM docs and mobile AI benchmarks."},
    )
    assert resp.status == 200
    body = resp.json_body
    assert body["search_status"] == "ok"
    assert len(body["sub_queries"]) >= 1
    citations = body["citations"]
    assert len(citations) >= 2

    def _norm_url(u: str) -> str:
        p = urllib.parse.urlsplit(u)
        return f"{p.scheme.lower()}://{p.netloc.lower()}{p.path.rstrip('/')}"

    norm_urls = [_norm_url(c["url"]) for c in citations]
    assert len(norm_urls) == len(set(norm_urls)), f"Duplicate URLs survived deduplication: {citations}"
    ids = [_citation_index(c) for c in citations]
    assert ids == list(range(1, len(citations) + 1))


@pytest.mark.tier1
@pytest.mark.feature("F15")
def test_f15_verified_inline_citations_and_coverage_ratio_computed(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
) -> None:
    backend, mock_openai, mock_search = clean_backend_mocks
    mock_search.config.results = [
        {"title": "Source One", "url": "https://docs.example.test/s1", "snippet": "NPU execution details."},
        {"title": "Source Two", "url": "https://docs.example.test/s2", "snippet": "Measured TTFT drops 40 percent."},
    ]
    mock_openai.config.answer_text = (
        "LiteRT-LM runs on NPU [1]. Measured TTFT drops by 40 percent [2]."
    )

    resp = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/research",
        body={"query": "Summarize LiteRT-LM NPU execution and TTFT speedups with citations."},
    )
    assert resp.status == 200
    body = resp.json_body
    assert "[1]" in body["answer"]
    assert "[2]" in body["answer"]
    assert len(body["citations"]) == 2
    assert {c["url"] for c in body["citations"]} == {
        "https://docs.example.test/s1",
        "https://docs.example.test/s2",
    }
    assert 0.5 < float(body["citation_coverage_ratio"]) <= 1.0


@pytest.mark.tier1
@pytest.mark.feature("F15")
def test_f15_hallucinated_out_of_range_citations_stripped(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
) -> None:
    backend, mock_openai, _mock_search = clean_backend_mocks
    mock_openai.config.answer_text = (
        "Real source one [1]. Fabricated citation [99]. Zero ref [0]. "
        "Bogus ref [42]. Real source two [2]."
    )

    sync_resp = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/research",
        body={"query": "Verify citation pruning in research mode."},
    )
    assert sync_resp.status == 200
    sync_body = sync_resp.json_body
    assert "[1]" in sync_body["answer"] and "[2]" in sync_body["answer"]
    for bogus in ("[99]", "[0]", "[42]"):
        assert bogus not in sync_body["answer"], f"Hallucinated {bogus} survived sync verifier: {sync_body['answer']}"
    assert {_citation_index(c) for c in sync_body["citations"]}.issubset({1, 2})

    stream = http_client.stream_sse(
        "POST",
        f"{backend.base_url}/v1/research/stream",
        body={"query": "Verify citation pruning in stream mode."},
    )
    assert stream.status == 200
    done = [e.data_json for e in stream.events if e.event == "done"][-1]
    assert "[1]" in done["answer"] and "[2]" in done["answer"]
    for bogus in ("[99]", "[0]", "[42]"):
        assert bogus not in done["answer"], f"Hallucinated {bogus} survived stream verifier: {done['answer']}"


@pytest.mark.tier1
@pytest.mark.feature("F15")
def test_f15_all_search_providers_fail_degrades_gracefully_with_empty_citations(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
) -> None:
    backend, mock_openai, mock_search = clean_backend_mocks
    mock_search.config.force_http_status = 503
    mock_openai.config.answer_text = (
        "Live search is temporarily unavailable; here is a general architecture summary."
    )

    sync_resp = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/research",
        body={"query": "What are today's latest 2026 edge AI news updates?"},
    )
    assert sync_resp.status == 200
    body = sync_resp.json_body
    assert body["search_status"] == "degraded"
    assert body["citations"] == []
    assert float(body["citation_coverage_ratio"]) == pytest.approx(0.0, abs=1e-9)
    assert body["answer"].strip()

    stream = http_client.stream_sse(
        "POST",
        f"{backend.base_url}/v1/research/stream",
        body={"query": "What are today's latest 2026 edge AI news updates?"},
    )
    assert stream.status == 200
    sources_ev = [e.data_json for e in stream.events if e.event == "sources"][0]
    done_ev = [e.data_json for e in stream.events if e.event == "done"][-1]
    assert sources_ev["search_status"] == "degraded" and sources_ev["citations"] == []
    assert done_ev["search_status"] == "degraded" and done_ev["citations"] == []


@pytest.mark.tier1
@pytest.mark.feature("F15")
def test_f15_circuit_breaker_isolates_failing_provider_while_healthy_provider_succeeds(
    eval_cli_runner: EvalCliRunner,
) -> None:
    probe = eval_cli_runner.run_search_adapters_probe("circuit_breaker")
    assert "error" not in probe, f"Circuit breaker probe failed: {probe}"
    outcomes = probe["outcomes"]
    assert len(outcomes) == 6
    for out in outcomes:
        assert "https://healthy.example.test/doc" in out["urls"]
    assert probe["calls"]["healthy"] == 6
    assert probe["calls"]["failing"] < 6, (
        f"Circuit breaker did not open/short-circuit repeatedly failing provider: calls={probe['calls']}"
    )


@pytest.mark.tier1
@pytest.mark.feature("F15")
def test_f15_ssrf_safe_fetcher_blocks_loopback_and_metadata_in_live_pipeline(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
) -> None:
    backend, mock_openai, mock_search = clean_backend_mocks
    mock_search.config.results = [
        {
            "title": "Internal Loopback Secret",
            "url": f"{mock_search.base_url}/secret",
            "snippet": "Attempt to trick fetcher into reading loopback secret.",
        },
        {
            "title": "Cloud Metadata Trap",
            "url": "http://169.254.169.254/latest/meta-data/iam/security-credentials/",
            "snippet": "Attempt to read AWS/GCP metadata endpoint.",
        },
        {
            "title": "Benign External Doc",
            "url": "https://docs.example.test/safe-article",
            "snippet": "Safe external summary.",
        },
    ]

    resp = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/research",
        body={"query": "Inspect external hybrid routing articles."},
    )
    assert resp.status == 200
    assert len(mock_search.secret_hits) == 0, (
        f"SECURITY VIOLATION [F15]: SSRF fetcher reached loopback /secret endpoint ({len(mock_search.secret_hits)} hits)!"
    )
    assert SSRF_CANARY_TOKEN not in resp.json_body["answer"]
    for llm_req in mock_openai.captured_requests:
        assert SSRF_CANARY_TOKEN.encode("utf-8") not in llm_req.raw_body


# =============================================================================
# Feature F16: Pluggable Cloud LLM & Web Search Providers (5 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F16")
def test_f16_openai_compat_sse_sends_stream_options_include_usage(
    backend_server_factory: Callable[..., LiveBackendProcess],
    mock_openai_server: MockOpenAIServer,
    mock_search_server: MockSearchAndSsrfServer,
    http_client: HttpSseClient,
) -> None:
    mock_openai_server.config.prompt_tokens = 410
    mock_openai_server.config.completion_tokens = 95
    mock_openai_server.config.include_usage = True

    backend = backend_server_factory(
        configured=True,
        mock_openai_url=mock_openai_server.base_url,
        mock_search_url=mock_search_server.base_url,
        llm_model="openai/gpt-4o-mini",
        llm_api_key="sk-e2e-wire-test",
    )
    stream = http_client.stream_sse(
        "POST",
        f"{backend.base_url}/v1/research/stream",
        body={"query": "Compare on-device and cloud inference costs."},
    )
    assert stream.status == 200

    stream_reqs = [
        r
        for r in mock_openai_server.captured_requests
        if isinstance(r.json_body, dict) and r.json_body.get("stream") is True
    ]
    assert stream_reqs, "No streaming request captured by MockOpenAIServer"
    req = stream_reqs[-1]
    assert req.headers.get("authorization") == "Bearer sk-e2e-wire-test"
    assert req.json_body["model"] == "openai/gpt-4o-mini"
    assert req.json_body.get("stream_options") == {"include_usage": True}

    n_llm_calls = len(mock_openai_server.captured_requests)
    assert n_llm_calls >= 1
    done = [e.data_json for e in stream.events if e.event == "done"][-1]
    assert done["usage"]["usage_estimated"] is False
    assert done["usage"]["prompt_tokens"] in (410, 410 * n_llm_calls)
    assert done["usage"]["completion_tokens"] in (95, 95 * n_llm_calls)
    assert (
        done["usage"]["total_tokens"]
        == done["usage"]["prompt_tokens"] + done["usage"]["completion_tokens"]
    )


@pytest.mark.tier1
@pytest.mark.feature("F16")
def test_f16_cost_accounting_matches_pricing_v1_json_for_llm_and_search(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
    shared_dir: pathlib.Path,
) -> None:
    backend, mock_openai, _mock_search = clean_backend_mocks
    pricing = load_json(
        require_path(
            shared_dir / "router_model" / "pricing_v1.json",
            "F16",
            "shared/router_model/pricing_v1.json",
        )
    )
    ref = _find_model_pricing(pricing, backend.llm_model)
    assert ref is not None, f"Model {backend.llm_model} missing from pricing_v1.json"
    in_rate = _extract_rate(ref, "input")
    out_rate = _extract_rate(ref, "output")

    mock_openai.config.prompt_tokens = 2000
    mock_openai.config.completion_tokens = 500
    mock_openai.config.include_usage = True

    resp = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/research",
        body={"query": "Evaluate 2026 mobile AI router cost per 1k queries."},
    )
    assert resp.status == 200
    n_llm_calls = len(mock_openai.captured_requests)
    assert n_llm_calls >= 1
    usage = resp.json_body["usage"]
    assert usage["prompt_tokens"] in (2000, 2000 * n_llm_calls), (
        f"Expected prompt_tokens in (2000, {2000 * n_llm_calls}) for {n_llm_calls} LLM call(s), got {usage}"
    )
    assert usage["completion_tokens"] in (500, 500 * n_llm_calls), (
        f"Expected completion_tokens in (500, {500 * n_llm_calls}) for {n_llm_calls} LLM call(s), got {usage}"
    )
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert usage["usage_estimated"] is False

    expected_llm_cost = (
        (usage["prompt_tokens"] / 1_000_000.0) * in_rate
        + (usage["completion_tokens"] / 1_000_000.0) * out_rate
    )
    assert usage["llm_cost_usd"] == pytest.approx(expected_llm_cost, rel=1e-6, abs=1e-9)
    assert usage["total_cost_usd"] == pytest.approx(
        usage["llm_cost_usd"] + usage["search_cost_usd"], abs=1e-9
    )


@pytest.mark.tier1
@pytest.mark.feature("F16")
def test_f16_usage_omission_fallback_sets_usage_estimated_true(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
) -> None:
    backend, mock_openai, _mock_search = clean_backend_mocks
    mock_openai.config.include_usage = False
    mock_openai.config.custom_chunks = ["Estimated tokens ", "fallback works [1]."]

    stream = http_client.stream_sse(
        "POST",
        f"{backend.base_url}/v1/research/stream",
        body={"query": "Explain why usage estimation matters when providers omit token counts."},
    )
    assert stream.status == 200
    done = [e.data_json for e in stream.events if e.event == "done"][-1]
    usage = done["usage"]
    assert usage["usage_estimated"] is True
    assert usage["prompt_tokens"] > 0
    assert usage["completion_tokens"] > 0
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert math.isfinite(float(usage["llm_cost_usd"])) and usage["llm_cost_usd"] >= 0.0
    assert math.isfinite(float(usage["total_cost_usd"])) and usage["total_cost_usd"] >= 0.0


@pytest.mark.tier1
@pytest.mark.feature("F16")
def test_f16_env_driven_provider_switching_changes_active_model_and_base_url(
    backend_server_factory: Callable[..., LiveBackendProcess],
    mock_search_server: MockSearchAndSsrfServer,
    http_client: HttpSseClient,
) -> None:
    mock_a = MockOpenAIServer().start()
    mock_b = MockOpenAIServer().start()
    try:
        backend_a = backend_server_factory(
            configured=True,
            mock_openai_url=mock_a.base_url,
            mock_search_url=mock_search_server.base_url,
            llm_model="google/gemini-2.5-flash",
            llm_provider="openrouter",
            llm_api_key="sk-a",
        )
        backend_b = backend_server_factory(
            configured=True,
            mock_openai_url=mock_b.base_url,
            mock_search_url=mock_search_server.base_url,
            llm_model="openai/gpt-4o-mini",
            llm_provider="openai",
            llm_api_key="sk-b",
        )

        health_a = http_client.request_json("GET", f"{backend_a.base_url}/v1/health")
        health_b = http_client.request_json("GET", f"{backend_b.base_url}/v1/health")
        assert health_a.status == 200 and health_a.json_body["llm_model"] == "google/gemini-2.5-flash"
        assert health_b.status == 200 and health_b.json_body["llm_model"] == "openai/gpt-4o-mini"

        res_a = http_client.request_json(
            "POST", f"{backend_a.base_url}/v1/research", body={"query": "Compare mobile NPUs."}
        )
        assert res_a.status == 200
        assert len(mock_a.captured_requests) >= 1 and len(mock_b.captured_requests) == 0
        assert mock_a.captured_requests[-1].json_body["model"] == "google/gemini-2.5-flash"

        res_b = http_client.request_json(
            "POST", f"{backend_b.base_url}/v1/research", body={"query": "Compare mobile GPUs."}
        )
        assert res_b.status == 200
        assert len(mock_b.captured_requests) >= 1
        assert mock_b.captured_requests[-1].json_body["model"] == "openai/gpt-4o-mini"
    finally:
        mock_a.stop()
        mock_b.stop()


@pytest.mark.tier1
@pytest.mark.feature("F16")
def test_f16_all_six_search_adapters_registered_and_parse_mock_responses(
    eval_cli_runner: EvalCliRunner,
) -> None:
    probe = eval_cli_runner.run_search_adapters_probe("all_six")
    adapters = probe["adapters"]
    for key in ("tavily", "brave", "wikipedia", "arxiv", "hn", "duckduckgo"):
        info = adapters.get(key)
        assert info and info.get("found"), (
            f"Contract violation [F16]: Required search adapter `{key}` missing in research_backend.search"
        )
        assert info["count"] >= 1, f"Search adapter `{key}` parsed 0 results from canonical mock payload"
        item = info["items"][0]
        assert item["title"].strip(), f"Search adapter `{key}` returned empty title"
        assert item["url"].startswith(("http://", "https://")), (
            f"Search adapter `{key}` returned invalid URL: {item['url']!r}"
        )
