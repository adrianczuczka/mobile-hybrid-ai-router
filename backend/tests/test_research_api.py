"""Offline ASGI integration, Draft 2020-12 schema, SSE streaming, and accounting tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import (
    StubLlmClient,
    StubPageFetcher,
    StubSearchProvider,
    parse_sse_wire,
    validate_api_schema,
    validate_routing_decision,
)

from research_backend.accounting import (
    LlmUsageInput,
    UsageAccountant,
    build_models_response,
    load_pricing_table,
    resolve_search_pricing_key,
)
from research_backend.config import Settings
from research_backend.llm.base import LlmRateLimitError, LlmUsage
from research_backend.main import create_app
from research_backend.search import CompositeSearchProvider, SearchHit
from router_core import HybridRouterEngine

# ---------------------------------------------------------------------------
# Accounting & Pricing Unit Tests
# ---------------------------------------------------------------------------


def test_accounting_cwd_independent_pricing_and_falsy_zero_upstream_cost(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    pricing = load_pricing_table()
    models_resp = build_models_response(pricing)
    validate_api_schema(models_resp.model_dump(mode="json"), "ModelsResponse")

    accountant = UsageAccountant(pricing)

    # Known model exact calculation + Tavily advanced pricing
    u1 = accountant.compute_usage(
        llm_calls=[
            LlmUsageInput(
                model_id="google/gemini-2.5-flash",
                provider="openrouter",
                prompt_tokens=1_000,
                completion_tokens=500,
                total_tokens=1_500,
            )
        ],
        search_provider_counts={resolve_search_pricing_key("tavily", "advanced"): 2},
    )
    # 1000 * 0.15/1M + 500 * 0.60/1M = 0.00015 + 0.0003 = 0.00045
    assert u1.llm_cost_usd == pytest.approx(0.00045)
    assert u1.search_cost_usd == pytest.approx(0.032)
    assert u1.total_cost_usd == pytest.approx(0.03245)
    assert u1.usage_estimated is False

    # Bare model suffix resolution ("gpt-4o-mini" -> "openai/gpt-4o-mini")
    u_bare = accountant.compute_usage(
        llm_calls=[
            LlmUsageInput(
                model_id="gpt-4o-mini",
                provider="openai",
                prompt_tokens=1_000_000,
                completion_tokens=0,
            )
        ],
        search_provider_counts={"brave": 1, "wikipedia": 3},
    )
    assert u_bare.llm_cost_usd == pytest.approx(0.15)
    assert u_bare.search_cost_usd == pytest.approx(0.005)
    assert u_bare.search_queries_count == 4

    # Explicit upstream cost == 0.0 MUST be honored (never treated as falsy!)
    u_zero = accountant.compute_usage(
        llm_calls=[
            LlmUsageInput(
                model_id="anthropic/claude-3.5-sonnet",
                provider="openrouter",
                prompt_tokens=10_000,
                completion_tokens=5_000,
                upstream_cost_usd=0.0,
            )
        ],
        search_provider_counts={},
    )
    assert u_zero.llm_cost_usd == 0.0
    assert u_zero.total_cost_usd == 0.0

    # Negative/NaN upstream cost rejected -> falls back to table; missing tokens -> usage_estimated=True
    u_fallback = accountant.compute_usage(
        llm_calls=[
            LlmUsageInput(
                model_id="custom/unknown-model",
                provider="openrouter",
                prompt_tokens=None,
                completion_tokens=None,
                upstream_cost_usd=float("nan"),
                prompt_text="Explain hybrid routing architecture in detail",
                completion_text="Hybrid routing uses on-device ML classification.",
            )
        ],
        search_provider_counts={},
    )
    assert u_fallback.usage_estimated is True
    assert u_fallback.prompt_tokens > 0 and u_fallback.completion_tokens > 0
    assert u_fallback.llm_cost_usd > 0.0


# ---------------------------------------------------------------------------
# /v1/health, /v1/models, /v1/route/explain Integration Tests
# ---------------------------------------------------------------------------


async def test_health_and_models_schema_compliance(
    router_engine: HybridRouterEngine,
    unconfigured_settings: Settings,
    configured_app_bundle: dict[str, Any],
) -> None:
    unconf_app = create_app(settings=unconfigured_settings, router_engine=router_engine)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=unconf_app),
        base_url="http://testserver",
    ) as client:
        h_resp = await client.get("/v1/health", headers={"X-Request-ID": "trace-health-1"})
        assert h_resp.status_code == 200
        assert h_resp.headers["X-Request-ID"] == "trace-health-1"
        h_body = h_resp.json()
        validate_api_schema(h_body, "HealthResponse")
        assert h_body["status"] == "degraded"
        assert h_body["llm_configured"] is False
        assert h_body["llm_model"] is None
        assert h_body["router_model_id"] == "hybrid-router-multinomial-v1"
        assert "wikipedia" in h_body["search_providers"]

        m_resp = await client.get("/v1/models")
        assert m_resp.status_code == 200
        assert m_resp.headers.get("X-Request-ID")
        m_body = m_resp.json()
        validate_api_schema(m_body, "ModelsResponse")
        assert isinstance(m_body["llm_models"], list)
        assert isinstance(m_body["search_providers"], list)
        assert any(m["model_id"] == "google/gemini-2.5-flash" for m in m_body["llm_models"])
        assert any(s["provider_id"] == "tavily_advanced" for s in m_body["search_providers"])

    # Configured app reports status="ok" and non-null llm_model
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=configured_app_bundle["app"]),
        base_url="http://testserver",
    ) as client:
        h_ok = await client.get("/v1/health")
        assert h_ok.status_code == 200
        h_ok_body = h_ok.json()
        validate_api_schema(h_ok_body, "HealthResponse")
        assert h_ok_body["status"] == "ok"
        assert h_ok_body["llm_configured"] is True
        assert h_ok_body["llm_model"] == "google/gemini-2.5-flash"


async def test_route_explain_local_cloud_pii_empty_l1_and_validation_422(
    configured_app_bundle: dict[str, Any],
) -> None:
    app = configured_app_bundle["app"]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        # 1. Empty string -> HTTP 200 router_core L1 REJECTED_INVALID_INPUT (NOT 422!)
        empty_resp = await client.post("/v1/route/explain", json={"query": ""})
        assert empty_resp.status_code == 200
        empty_body = empty_resp.json()
        validate_api_schema(empty_body, "RouteExplainResponse")
        validate_routing_decision(empty_body)
        assert empty_body["target"] == "REJECTED_INVALID_INPUT"
        assert empty_body["primary_reason"] == "INVALID_EMPTY_PROMPT"
        assert empty_body["request_id"] == empty_resp.headers["X-Request-ID"]

        # 2. Local transform prompt
        local_resp = await client.post(
            "/v1/route/explain",
            json={"query": "Summarize this paragraph into 3 bullet points: Kotlin coroutines simplify async work."},
        )
        assert local_resp.status_code == 200
        local_body = local_resp.json()
        validate_api_schema(local_body, "RouteExplainResponse")
        assert local_body["target"] == "LOCAL"

        # 3. PII under strict_local -> zero raw PII leak in response JSON!
        secret_email = "alice.secret@example.org"
        pii_resp = await client.post(
            "/v1/route/explain",
            json={
                "query": f"Compare cloud providers and send results to {secret_email}",
                "privacy_mode": "strict_local",
            },
        )
        assert pii_resp.status_code == 200
        assert secret_email not in pii_resp.text
        pii_body = pii_resp.json()
        validate_api_schema(pii_body, "RouteExplainResponse")
        assert pii_body["target"] == "LOCAL"
        assert pii_body["cloud_allowed"] is False
        assert pii_body["outbound_query"] is None

        # 4. Extra forbidden property -> HTTP 422 ErrorEnvelope
        bad_resp = await client.post(
            "/v1/route/explain",
            json={"query": "hello", "unexpected_field": 123},
        )
        assert bad_resp.status_code == 422
        bad_body = bad_resp.json()
        validate_api_schema(bad_body, "ErrorEnvelope")
        assert bad_body["error"]["code"] == "VALIDATION_ERROR"
        assert bad_resp.headers["X-Request-ID"] == bad_body["error"]["request_id"]


# ---------------------------------------------------------------------------
# Zero-Faking HTTP 503 Pre-Stream Check & Validation 422 Tests
# ---------------------------------------------------------------------------


async def test_unconfigured_llm_returns_http_503_json_on_both_research_endpoints(
    router_engine: HybridRouterEngine,
    unconfigured_settings: Settings,
) -> None:
    app = create_app(settings=unconfigured_settings, router_engine=router_engine)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        for endpoint in ("/v1/research", "/v1/research/stream"):
            resp = await client.post(
                endpoint,
                json={"query": "Compare LiteRT-LM vs llama.cpp latency"},
            )
            assert resp.status_code == 503
            assert resp.headers["content-type"].startswith("application/json")
            body = resp.json()
            validate_api_schema(body, "ErrorEnvelope")
            assert body["error"]["code"] == "LLM_PROVIDER_UNCONFIGURED"
            assert body["error"]["retryable"] is False
            assert resp.headers["X-Request-ID"] == body["error"]["request_id"]

        # Pre-stream HTTP 422 on whitespace-only query and boolean max_sources
        for invalid_payload in (
            {"query": "   "},
            {"query": "Valid", "max_sources": True},
            {"query": "Valid", "max_sources": 99},
            {"query": "Valid", "extra_key": "nope"},
        ):
            r = await client.post("/v1/research/stream", json=invalid_payload)
            assert r.status_code == 422
            assert r.headers["content-type"].startswith("application/json")
            err = r.json()
            validate_api_schema(err, "ErrorEnvelope")
            assert err["error"]["code"] == "VALIDATION_ERROR"


# ---------------------------------------------------------------------------
# /v1/research & /v1/research/stream Happy Path, PII Strip, Degraded, Skipped & Error
# ---------------------------------------------------------------------------


async def test_research_happy_path_pii_stripping_and_hallucinated_citation_removal(
    router_engine: HybridRouterEngine,
    unconfigured_settings: Settings,
    sample_hits: list[SearchHit],
) -> None:
    stub_llm = StubLlmClient(
        chunks=(
            "LiteRT-LM supports GPU acceleration [1]. ",
            "Hybrid routing saves cost [2, 99] without hallucinating [0].",
        ),
        usage=LlmUsage(prompt_tokens=200, completion_tokens=50, total_tokens=250),
    )
    stub_search = StubSearchProvider(name="tavily", cost_per_query_usd=0.008, hits=sample_hits)
    composite = CompositeSearchProvider([stub_search])
    stub_fetcher = StubPageFetcher()
    app = create_app(
        settings=unconfigured_settings,
        router_engine=router_engine,
        llm_client=stub_llm,
        search_provider=composite,
        page_fetcher=stub_fetcher,
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        resp = await client.post(
            "/v1/research",
            json={
                "request_id": "android-req-42",
                "query": "Compare LiteRT-LM vs hybrid cloud routing for [REDACTED_EMAIL_1] and bob@corp.example",
                "privacy_mode": "redact_then_cloud",
                "pii_redacted": True,
                "redacted_categories": ["EMAIL"],
                "max_sources": 5,
            },
        )
        assert resp.status_code == 200
        assert resp.headers["X-Request-ID"] == "android-req-42"
        body = resp.json()
        validate_api_schema(body, "ResearchResponse")

        assert body["request_id"] == "android-req-42"
        assert body["search_status"] == "ok"
        assert body["finish_reason"] == "stop"

        # Zero raw PII or [REDACTED_*] tokens sent to external search provider!
        assert len(stub_search.received_queries) >= 1
        for sq in stub_search.received_queries:
            assert "REDACTED" not in sq.upper()
            assert "bob@corp.example" not in sq
        # Raw email also redacted before reaching LLM!
        llm_prompt_blob = " ".join(m.content for m in stub_llm.received_messages[0])
        assert "bob@corp.example" not in llm_prompt_blob

        # Citations verified & hallucinated [99] / [0] stripped
        assert "[99]" not in body["answer"]
        assert "[0]" not in body["answer"]
        assert "[1]" in body["answer"] and "[2]" in body["answer"]
        assert [c["index"] for c in body["citations"]] == [1, 2]
        assert body["citation_coverage_ratio"] > 0.0

        # Exact cost accounting (Tavily basic $0.008 * queries + Gemini 2.5 Flash)
        assert body["usage"]["search_queries_count"] == len(stub_search.received_queries)
        assert body["usage"]["search_cost_usd"] == pytest.approx(
            0.008 * len(stub_search.received_queries)
        )
        assert body["usage"]["total_cost_usd"] == pytest.approx(
            body["usage"]["llm_cost_usd"] + body["usage"]["search_cost_usd"]
        )

        # Monotonic timing metrics
        timing = body["timing"]
        assert 0.0 <= timing["llm_ttft_ms"] <= timing["total_ms"]
        assert 0.0 <= timing["e2e_ttft_ms"] <= timing["total_ms"]


async def test_research_degraded_and_skipped_modes(
    router_engine: HybridRouterEngine,
    unconfigured_settings: Settings,
) -> None:
    # 1. All search providers fail -> HTTP 200 search_status="degraded", citations=[], coverage=0.0
    stub_llm = StubLlmClient(chunks=("General knowledge answer [1].",))
    failing_search = CompositeSearchProvider(
        [StubSearchProvider(name="wikipedia", error=RuntimeError("network down"))]
    )
    app = create_app(
        settings=unconfigured_settings,
        router_engine=router_engine,
        llm_client=stub_llm,
        search_provider=failing_search,
        page_fetcher=StubPageFetcher(),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        degraded = await client.post("/v1/research", json={"query": "Latest AI hardware news"})
        assert degraded.status_code == 200
        d_body = degraded.json()
        validate_api_schema(d_body, "ResearchResponse")
        assert d_body["search_status"] == "degraded"
        assert d_body["citations"] == []
        assert d_body["citation_coverage_ratio"] == 0.0
        assert "[1]" not in d_body["answer"]
        assert "web search was unavailable" in d_body["answer"].lower()

        # 2. enable_web_search=False -> search_status="skipped", zero search queries
        skipped = await client.post(
            "/v1/research",
            json={"query": "Explain temperature scaling", "enable_web_search": False},
        )
        assert skipped.status_code == 200
        s_body = skipped.json()
        validate_api_schema(s_body, "ResearchResponse")
        assert s_body["search_status"] == "skipped"
        assert s_body["sub_queries"] == []
        assert s_body["citations"] == []
        assert s_body["usage"]["search_queries_count"] == 0
        assert s_body["usage"]["search_cost_usd"] == 0.0


async def test_research_stream_sse_headers_event_lifecycle_and_midstream_error(
    configured_app_bundle: dict[str, Any],
    router_engine: HybridRouterEngine,
    unconfigured_settings: Settings,
    sample_hits: list[SearchHit],
) -> None:
    app = configured_app_bundle["app"]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        resp = await client.post(
            "/v1/research/stream",
            json={"query": "Compare LiteRT-LM and cloud routing", "request_id": "sse-req-7"},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert resp.headers["cache-control"] == "no-cache"
        assert resp.headers["x-accel-buffering"] == "no"
        assert resp.headers["x-request-id"] == "sse-req-7"

        events = parse_sse_wire(resp.text)
        event_names = [name for name, _ in events]
        assert event_names[0] == "status"
        assert "sources" in event_names
        assert "delta" in event_names
        assert event_names[-1] == "done"
        assert "error" not in event_names

        # Strict ordering: sources comes before first delta; done is last
        assert event_names.index("sources") < event_names.index("delta")

        # Validate EVERY SINGLE SSE frame payload against Draft 2020-12 JSON Schema!
        delta_indices: list[int] = []
        for ev_name, payload in events:
            if ev_name == "status":
                validate_api_schema(payload, "SseStatusEvent")
            elif ev_name == "sources":
                validate_api_schema(payload, "SseSourcesEvent")
            elif ev_name == "delta":
                validate_api_schema(payload, "SseDeltaEvent")
                assert payload["text"] != ""
                delta_indices.append(payload["token_index"])
            elif ev_name == "done":
                validate_api_schema(payload, "SseDoneEvent")
                assert payload["request_id"] == "sse-req-7"
                assert payload["finish_reason"] == "stop"

        assert delta_indices == list(range(len(delta_indices)))

    # Mid-stream LLM error -> emits FLAT SseErrorEvent (NOT wrapped in {"error": ...}) and NO trailing done!
    failing_llm = StubLlmClient(
        chunks=("Partial token ", "never reached"),
        fail_after_chunks=1,
        error_to_raise=LlmRateLimitError("Upstream rate limit hit mid-stream."),
    )
    err_app = create_app(
        settings=unconfigured_settings,
        router_engine=router_engine,
        llm_client=failing_llm,
        search_provider=CompositeSearchProvider([StubSearchProvider(hits=sample_hits)]),
        page_fetcher=StubPageFetcher(),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=err_app),
        base_url="http://testserver",
    ) as client:
        err_resp = await client.post("/v1/research/stream", json={"query": "Stream error check"})
        assert err_resp.status_code == 200
        err_events = parse_sse_wire(err_resp.text)
        names = [name for name, _ in err_events]
        assert names[-1] == "error"
        assert "done" not in names
        _, err_payload = err_events[-1]
        assert "error" not in err_payload  # MUST be flat ErrorDetail!
        validate_api_schema(err_payload, "SseErrorEvent")
        assert err_payload["code"] == "UPSTREAM_RATE_LIMIT"
        assert err_payload["retryable"] is True
        assert err_payload["request_id"] == err_resp.headers["x-request-id"]


async def test_optional_bearer_auth_enforced_when_configured(
    router_engine: HybridRouterEngine,
    sample_hits: list[SearchHit],
) -> None:
    secured_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        api_auth_token="secret-bearer-token",  # type: ignore[arg-type]
    )
    app = create_app(
        settings=secured_settings,
        router_engine=router_engine,
        llm_client=StubLlmClient(),
        search_provider=CompositeSearchProvider([StubSearchProvider(hits=sample_hits)]),
        page_fetcher=StubPageFetcher(),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        # /v1/health stays accessible for liveness probes
        assert (await client.get("/v1/health")).status_code == 200
        # Missing/wrong token -> 401 AUTH_ERROR ErrorEnvelope
        unauth = await client.post("/v1/route/explain", json={"query": "hello"})
        assert unauth.status_code == 401
        validate_api_schema(unauth.json(), "ErrorEnvelope")
        assert unauth.json()["error"]["code"] == "AUTH_ERROR"
        # Valid token -> 200
        ok = await client.post(
            "/v1/route/explain",
            json={"query": "hello"},
            headers={"Authorization": "Bearer secret-bearer-token"},
        )
        assert ok.status_code == 200


async def test_module_level_app_device_context_model_override_and_404_envelope(
    configured_app_bundle: dict[str, Any],
) -> None:
    # Verify module-level `research_backend.main:app` is eagerly wired for uvicorn & ASGI
    from research_backend.main import app as module_app

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=module_app),
        base_url="http://testserver",
    ) as client:
        health = await client.get("/v1/health")
        assert health.status_code == 200
        validate_api_schema(health.json(), "HealthResponse")

        # 404 returns structured ErrorEnvelope + X-Request-ID
        missing = await client.get("/v1/does-not-exist")
        assert missing.status_code == 404
        validate_api_schema(missing.json(), "ErrorEnvelope")
        assert missing.headers["X-Request-ID"] == missing.json()["error"]["request_id"]

    # Full strict DeviceContext (offline -> forced LOCAL) + model_override/route_context on /v1/research
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=configured_app_bundle["app"]),
        base_url="http://testserver",
    ) as client:
        offline_ctx = {
            "platform": "android",
            "os_api_level": 35,
            "device_model": "Pixel 9",
            "battery": {
                "level_pct": 85,
                "is_charging": False,
                "temperature_c": 31.5,
                "power_save_mode": False,
            },
            "thermal": {
                "status": "NONE",
                "headroom": 0.4,
                "effective_status": "NONE",
            },
            "memory": {
                "avail_mem_mb": 4096,
                "total_mem_mb": 8192,
                "low_memory": False,
                "process_pss_mb": 220,
            },
            "network": {
                "is_connected": False,
                "is_validated": False,
                "is_metered": False,
                "transport": "NONE",
                "downstream_kbps": 0,
            },
            "local_engine": {
                "runtime": "litert_lm",
                "model_id": "gemma3-1b-it-int4",
                "backend": "GPU",
                "is_loaded": True,
            },
        }
        offline_route = await client.post(
            "/v1/route/explain",
            json={
                "query": "What are today's latest AI benchmarks?",
                "device_context": offline_ctx,
            },
        )
        assert offline_route.status_code == 200
        or_body = offline_route.json()
        validate_api_schema(or_body, "RouteExplainResponse")
        assert or_body["target"] == "LOCAL"
        assert or_body["primary_reason"] == "OFFLINE_FORCED_LOCAL"

        override_resp = await client.post(
            "/v1/research",
            json={
                "query": "Compare LiteRT-LM and llama.cpp",
                "model_override": "openai/gpt-4o-mini",
                "route_context": {
                    "route_source": "USER_DEEPENED",
                    "p_cloud": 0.45,
                    "cascade_reason": None,
                },
            },
        )
        assert override_resp.status_code == 200
        ov_body = override_resp.json()
        validate_api_schema(ov_body, "ResearchResponse")
        assert ov_body["provider"]["llm_model"] == "openai/gpt-4o-mini"
        assert configured_app_bundle["llm"].received_models[-1] == "openai/gpt-4o-mini"


async def test_non_ascii_bearer_token_returns_401_and_case_insensitive_bearer_succeeds(
    router_engine: HybridRouterEngine,
    sample_hits: list[SearchHit],
) -> None:
    secured_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        api_auth_token="secret-token",  # type: ignore[arg-type]
    )
    app = create_app(
        settings=secured_settings,
        router_engine=router_engine,
        llm_client=StubLlmClient(),
        search_provider=CompositeSearchProvider([StubSearchProvider(hits=sample_hits)]),
        page_fetcher=StubPageFetcher(),
    )

    # Send raw ASGI HTTP scope with non-ASCII latin-1 header bytes (b"Bearer caf\xe9")
    body_bytes = b'{"query":"hello"}'
    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/route/explain",
        "raw_path": b"/v1/route/explain",
        "query_string": b"",
        "headers": [
            (b"host", b"testserver"),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body_bytes)).encode("ascii")),
            (b"authorization", b"Bearer caf\xe9"),
        ],
    }
    sent = False
    responses: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        responses.append(message)

    await app(scope, receive, send)
    start_msg = next(m for m in responses if m["type"] == "http.response.start")
    assert start_msg["status"] == 401
    raw_body = b"".join(m.get("body", b"") for m in responses if m["type"] == "http.response.body")
    import json

    parsed_err = json.loads(raw_body.decode("utf-8"))
    validate_api_schema(parsed_err, "ErrorEnvelope")
    assert parsed_err["error"]["code"] == "AUTH_ERROR"

    # Lowercase "bearer" scheme per RFC 6750 succeeds
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        ok = await client.post(
            "/v1/route/explain",
            json={"query": "hello"},
            headers={"Authorization": "bearer secret-token"},
        )
        assert ok.status_code == 200


async def test_invalid_body_request_id_preserves_valid_header_and_strict_device_context(
    configured_app_bundle: dict[str, Any],
) -> None:
    app = configured_app_bundle["app"]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        # 1. Invalid body request_id MUST NOT clobber valid X-Request-ID header on /v1/research or /stream
        r_sync = await client.post(
            "/v1/research",
            headers={"X-Request-ID": "valid-hdr-123"},
            json={"query": "hello research", "request_id": "bad spaces!"},
        )
        assert r_sync.status_code == 200
        assert r_sync.headers["X-Request-ID"] == "valid-hdr-123"
        assert r_sync.json()["request_id"] == "valid-hdr-123"

        r_sse = await client.post(
            "/v1/research/stream",
            headers={"X-Request-ID": "valid-hdr-456"},
            json={"query": "hello stream", "request_id": "bad spaces!"},
        )
        assert r_sse.status_code == 200
        assert r_sse.headers["X-Request-ID"] == "valid-hdr-456"
        done_ev = [p for n, p in parse_sse_wire(r_sse.text) if n == "done"][-1]
        assert done_ev["request_id"] == "valid-hdr-456"

        # 2. Strict Draft 2020-12 DeviceContext validation:
        #    explicit nulls for the 6 nullable required keys + valid effective_status -> HTTP 200
        strict_nullable_ctx: dict[str, Any] = {
            "platform": "android",
            "os_api_level": None,
            "device_model": "Pixel 9",
            "battery": {
                "level_pct": 80,
                "is_charging": False,
                "temperature_c": None,
                "power_save_mode": False,
            },
            "thermal": {
                "status": "NONE",
                "headroom": None,
                "effective_status": "NONE",
            },
            "memory": {
                "avail_mem_mb": 4096,
                "total_mem_mb": 8192,
                "low_memory": False,
                "process_pss_mb": None,
            },
            "network": {
                "is_connected": True,
                "is_validated": True,
                "is_metered": False,
                "transport": "WIFI",
                "downstream_kbps": None,
            },
            "local_engine": {
                "runtime": "litert_lm",
                "model_id": None,
                "backend": "GPU",
                "is_loaded": True,
            },
        }
        ok_ctx = await client.post(
            "/v1/route/explain",
            json={"query": "Summarize this note", "device_context": strict_nullable_ctx},
        )
        assert ok_ctx.status_code == 200

        # Null thermal.effective_status -> HTTP 422 VALIDATION_ERROR
        bad_thermal = {
            **strict_nullable_ctx,
            "thermal": {"status": "NONE", "headroom": None, "effective_status": None},
        }
        r_bad_th = await client.post(
            "/v1/route/explain",
            json={"query": "hello", "device_context": bad_thermal},
        )
        assert r_bad_th.status_code == 422
        assert r_bad_th.json()["error"]["code"] == "VALIDATION_ERROR"

        # Omitted required nullable key (os_api_level) -> HTTP 422 VALIDATION_ERROR
        missing_key_ctx = {k: v for k, v in strict_nullable_ctx.items() if k != "os_api_level"}
        r_missing = await client.post(
            "/v1/route/explain",
            json={"query": "hello", "device_context": missing_key_ctx},
        )
        assert r_missing.status_code == 422
        assert r_missing.json()["error"]["code"] == "VALIDATION_ERROR"


async def test_agent_ssrf_citation_filter_idn_excerpts_zero_hit_prompt_and_planner_guards(
    router_engine: HybridRouterEngine,
    unconfigured_settings: Settings,
) -> None:
    from research_backend.accounting import StageTimer
    from research_backend.fetcher import FetchedPage

    # 1. SSRF-blocked search hit excluded from citations; IDN URL retains fetched full-page excerpt
    ssrf_hit = SearchHit(
        title="Internal Metadata Trap",
        url="http://169.254.169.254/latest/meta-data/",
        snippet="AWS secret credentials",
        provider="arxiv",
        score=0.99,
        rank=1,
        domain="169.254.169.254",
    )
    redirect_trap_hit = SearchHit(
        title="Redirect SSRF Trap",
        url="https://trap.example.com/redir",
        snippet="Trap snippet",
        provider="arxiv",
        score=0.95,
        rank=2,
        domain="trap.example.com",
    )
    idn_hit = SearchHit(
        title="München AI Research",
        url="https://münchen.de/ai-guide",
        snippet="Short snippet only.",
        provider="wikipedia",
        score=0.90,
        rank=3,
        domain="münchen.de",
    )
    fetcher = StubPageFetcher(
        pages={
            ssrf_hit.url: FetchedPage(
                url=ssrf_hit.url,
                final_url=ssrf_hit.url,
                ok=False,
                ssrf_blocked=True,
                error="ssrf_blocked:blocked_ipv4_address",
            ),
            redirect_trap_hit.url: FetchedPage(
                url=redirect_trap_hit.url,
                final_url="http://127.0.0.1/secret",
                ok=False,
                ssrf_blocked=True,
                error="ssrf_blocked:blocked_ipv4_address",
            ),
            idn_hit.url: FetchedPage(
                url=idn_hit.url,
                final_url="https://xn--mnchen-3ya.de/ai-guide",
                ok=True,
                status_code=200,
                content_type="text/html",
                title="München AI Research",
                text="FULL_FETCHED_IDN_EXCERPT_TOKEN_42 detailed benchmark evidence.",
                bytes_read=256,
            ),
        }
    )
    llm_for_idn = StubLlmClient(chunks=("Grounded answer using Munich research [1].",))
    app = create_app(
        settings=unconfigured_settings,
        router_engine=router_engine,
        llm_client=llm_for_idn,
        search_provider=CompositeSearchProvider(
            [StubSearchProvider(hits=[ssrf_hit, redirect_trap_hit, idn_hit])]
        ),
        page_fetcher=fetcher,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        resp = await client.post("/v1/research", json={"query": "Munich AI benchmarks"})
        assert resp.status_code == 200
        body = resp.json()
        validate_api_schema(body, "ResearchResponse")
        # Both SSRF trap hits excluded; only IDN citation remains!
        assert len(body["citations"]) == 1
        assert body["citations"][0]["url"] == "https://xn--mnchen-3ya.de/ai-guide"
        assert body["citations"][0]["fetched"] is True
        assert "169.254.169.254" not in resp.text
        assert "trap.example.com" not in resp.text
        # Full fetched IDN page text MUST reach synthesis prompt!
        synth_blob = "\n".join(m.content for m in llm_for_idn.received_messages[-1])
        assert "FULL_FETCHED_IDN_EXCERPT_TOKEN_42" in synth_blob

    # 2. Search OK with 0 hits uses "no matching results" wording (NOT "Web search was skipped")
    zero_hit_llm = StubLlmClient(chunks=("No results found answer.",))
    zero_app = create_app(
        settings=unconfigured_settings,
        router_engine=router_engine,
        llm_client=zero_hit_llm,
        search_provider=CompositeSearchProvider([StubSearchProvider(hits=[])]),
        page_fetcher=StubPageFetcher(),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=zero_app),
        base_url="http://testserver",
    ) as client:
        z_resp = await client.post("/v1/research", json={"query": "ultra obscure nonexistent term"})
        assert z_resp.status_code == 200
        assert z_resp.json()["search_status"] == "ok"
        sys_msg = zero_hit_llm.received_messages[-1][0].content.lower()
        assert "no matching results" in sys_msg
        assert "skipped" not in sys_msg

    # 3. Planner LLM usage_estimated=True propagates AND hostile planner raw PII is scrubbed before search!
    class SequencedLlm(StubLlmClient):
        def __init__(self) -> None:
            super().__init__()
            self._call_idx = 0

        async def stream_chat(self, messages: Any, **kwargs: Any) -> Any:
            self._call_idx += 1
            if self._call_idx == 1:
                # Planner call returns raw PII + estimated usage
                self._chunks = (
                    '{"sub_queries": ["alice@example.com 123-45-6789", "LiteRT-LM benchmarks for alice@example.com"]}',
                )
                self._usage = LlmUsage(
                    prompt_tokens=20,
                    completion_tokens=15,
                    total_tokens=35,
                    estimated=True,
                )
            else:
                # Synthesis call reports exact usage (estimated=False)
                self._chunks = ("Grounded synthesis answer.",)
                self._usage = LlmUsage(
                    prompt_tokens=100,
                    completion_tokens=30,
                    total_tokens=130,
                    estimated=False,
                )
            async for delta in super().stream_chat(messages, **kwargs):
                yield delta

    planner_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        planner_use_llm=True,
    )
    spy_search = StubSearchProvider(hits=[])
    p_app = create_app(
        settings=planner_settings,
        router_engine=router_engine,
        llm_client=SequencedLlm(),
        search_provider=CompositeSearchProvider([spy_search]),
        page_fetcher=StubPageFetcher(),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=p_app),
        base_url="http://testserver",
    ) as client:
        p_resp = await client.post(
            "/v1/research",
            json={"query": "LiteRT-LM benchmarks", "privacy_mode": "redact_then_cloud"},
        )
        assert p_resp.status_code == 200
        p_body = p_resp.json()
        assert p_body["usage"]["usage_estimated"] is True
        assert len(spy_search.received_queries) == 1
        assert "LiteRT-LM benchmarks" in spy_search.received_queries[0]
        for sq in spy_search.received_queries:
            assert "alice@example.com" not in sq
            assert "123-45-6789" not in sq
            assert "REDACTED" not in sq.upper()

    # 4. StageTimer monotonicity (llm_ttft_ms <= e2e_ttft_ms <= total_ms) + defensive "tavily" pricing
    timer = StageTimer()
    timer.mark_first_token(float("nan"))
    assert timer.llm_ttft_ms is None
    timer.mark_first_token(999_999.0)
    timing = timer.finish()
    assert 0.0 <= timing.llm_ttft_ms <= timing.e2e_ttft_ms <= timing.total_ms

    # StageTimer.set_llm_ttft centralizes non-finite/bool/write-once/zero guards
    timer_guard = StageTimer()
    for ignored in (None, float("nan"), float("inf"), float("-inf"), True):
        timer_guard.set_llm_ttft(ignored)  # type: ignore[arg-type]
        assert timer_guard.llm_ttft_ms is None
    timer_guard.set_llm_ttft(-5.0)
    assert timer_guard.llm_ttft_ms == 0.0
    timer_guard.set_llm_ttft(42.0)  # write-once: ignored
    assert timer_guard.llm_ttft_ms == 0.0
    guarded_timing = timer_guard.finish()
    assert 0.0 <= guarded_timing.llm_ttft_ms <= guarded_timing.e2e_ttft_ms <= guarded_timing.total_ms

    accountant = UsageAccountant(load_pricing_table())
    tavily_direct = accountant.compute_usage(
        llm_calls=[],
        search_provider_counts={"tavily": 2},
    )
    assert tavily_direct.search_cost_usd == pytest.approx(0.016)

    # 5. Settings discovers backend/.env even when launched from repository root
    env_files = Settings.model_config.get("env_file")
    assert isinstance(env_files, tuple)
    assert ".env" in env_files
    assert any(str(p).endswith("backend/.env") for p in env_files)


async def test_agent_retains_public_citations_on_dns_failures_blocks_ssrf_and_avoids_fetch_slot_starvation(
    router_engine: HybridRouterEngine,
    unconfigured_settings: Settings,
) -> None:
    import socket
    from collections.abc import Sequence

    from research_backend.fetcher import SafePageFetcher

    # Sub-test 1: Real SafePageFetcher end-to-end on both /v1/research and /v1/research/stream
    transport_hosts: list[str] = []

    async def custom_dns(host: str, port: int) -> Sequence[str]:
        if host == "timeout.example.test":
            raise TimeoutError("DNS timed out")
        if host == "gaierror.example.test":
            raise socket.gaierror(socket.EAI_AGAIN, "Temporary DNS failure")
        if host == "empty.example.test":
            return []
        if host == "evil-dns.example.test":
            return ["169.254.169.254"]
        if host == "redir-trap.example.test":
            return ["93.184.216.34"]
        raise socket.gaierror(socket.EAI_NONAME, f"Unexpected host {host}")

    def transport_handler(request: httpx.Request) -> httpx.Response:
        transport_hosts.append(request.url.host)
        if request.url.host == "redir-trap.example.test":
            return httpx.Response(302, headers={"location": "http://127.0.0.1/secret"})
        return httpx.Response(200, headers={"content-type": "text/plain"}, text="unexpected")

    hits = [
        SearchHit(
            title="Timeout Doc",
            url="https://timeout.example.test/doc",
            snippet="Timeout snippet evidence.",
            provider="wikipedia",
            score=0.95,
            rank=1,
            domain="timeout.example.test",
        ),
        SearchHit(
            title="Gaierror Doc",
            url="https://gaierror.example.test/doc",
            snippet="Gaierror snippet evidence.",
            provider="wikipedia",
            score=0.90,
            rank=2,
            domain="gaierror.example.test",
        ),
        SearchHit(
            title="Empty DNS Doc",
            url="https://empty.example.test/doc",
            snippet="Empty DNS snippet evidence.",
            provider="arxiv",
            score=0.85,
            rank=3,
            domain="empty.example.test",
        ),
        SearchHit(
            title="Evil DNS Rebind",
            url="https://evil-dns.example.test/rebind",
            snippet="Cloud metadata rebind trap.",
            provider="arxiv",
            score=0.99,
            rank=4,
            domain="evil-dns.example.test",
        ),
        SearchHit(
            title="Redirect Loopback Trap",
            url="https://redir-trap.example.test/go",
            snippet="Redirect trap snippet.",
            provider="arxiv",
            score=0.98,
            rank=5,
            domain="redir-trap.example.test",
        ),
    ]

    real_fetcher = SafePageFetcher(
        dns_resolver=custom_dns,
        transport=httpx.MockTransport(transport_handler),
    )
    stub_llm = StubLlmClient(chunks=("Evidence from [1], [2], and [3].",))
    app = create_app(
        settings=unconfigured_settings,
        router_engine=router_engine,
        llm_client=stub_llm,
        search_provider=CompositeSearchProvider([StubSearchProvider(hits=hits)]),
        page_fetcher=real_fetcher,
    )
    expected_urls = {
        "https://timeout.example.test/doc",
        "https://gaierror.example.test/doc",
        "https://empty.example.test/doc",
    }
    expected_snippets = {
        "https://timeout.example.test/doc": "Timeout snippet evidence.",
        "https://gaierror.example.test/doc": "Gaierror snippet evidence.",
        "https://empty.example.test/doc": "Empty DNS snippet evidence.",
    }
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            sync_resp = await client.post("/v1/research", json={"query": "Hybrid AI DNS resilience"})
            assert sync_resp.status_code == 200
            sync_body = sync_resp.json()
            validate_api_schema(sync_body, "ResearchResponse")

            stream_resp = await client.post(
                "/v1/research/stream",
                json={"query": "Hybrid AI DNS resilience"},
            )
            assert stream_resp.status_code == 200
            sse_events = parse_sse_wire(stream_resp.text)
            sources_events = [payload for name, payload in sse_events if name == "sources"]
            done_events = [payload for name, payload in sse_events if name == "done"]
            assert len(sources_events) == 1
            assert len(done_events) == 1
            validate_api_schema(sources_events[0], "SseSourcesEvent")
            validate_api_schema(done_events[0], "SseDoneEvent")

            for label, payload in (
                ("sync", sync_body),
                ("sse_sources", sources_events[0]),
                ("sse_done", done_events[0]),
            ):
                cits = payload["citations"]
                assert [c["index"] for c in cits] == [1, 2, 3], f"Bad indices for {label}: {cits}"
                assert {c["url"] for c in cits} == expected_urls
                for c in cits:
                    assert c["fetched"] is False
                    assert c["snippet"] == expected_snippets[c["url"]]

            for body_obj, raw_text in (
                (sync_body, sync_resp.text),
                (done_events[0], stream_resp.text),
            ):
                assert "[1]" in body_obj["answer"]
                assert "[2]" in body_obj["answer"]
                assert "[3]" in body_obj["answer"]
                assert body_obj["citation_coverage_ratio"] > 0.0
                for forbidden in (
                    "evil-dns.example.test",
                    "redir-trap.example.test",
                    "169.254.169.254",
                    "127.0.0.1",
                ):
                    assert forbidden not in raw_text

            for msg_list in stub_llm.received_messages:
                prompt_blob = "\n".join(m.content for m in msg_list)
                for forbidden in (
                    "evil-dns.example.test",
                    "redir-trap.example.test",
                    "169.254.169.254",
                    "127.0.0.1",
                ):
                    assert forbidden not in prompt_blob

            # Zero HTTP request reached any DNS-failing or SSRF-blocked host
            for unreached in (
                "timeout.example.test",
                "gaierror.example.test",
                "empty.example.test",
                "evil-dns.example.test",
                "127.0.0.1",
            ):
                assert unreached not in transport_hosts
    finally:
        await real_fetcher.aclose()

    # Sub-test 2: Syntactic SSRF pre-filter prevents fetch-slot starvation
    starvation_hosts: list[str] = []

    async def public_dns(host: str, port: int) -> Sequence[str]:
        if host == "public.example.com":
            return ["93.184.216.34"]
        raise AssertionError(f"Unexpected DNS lookup for {host}")

    def public_handler(request: httpx.Request) -> httpx.Response:
        starvation_hosts.append(request.url.host)
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text=(
                "<html><head><title>Public Article</title></head>"
                "<body><main><p>SLOT_STARVATION_GUARD_TOKEN verified public article body "
                "describing hybrid on-device and cloud AI routing benchmarks.</p></main></body></html>"
            ),
        )

    slot_fetcher = SafePageFetcher(
        dns_resolver=public_dns,
        transport=httpx.MockTransport(public_handler),
    )
    slot_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        fetch_max_pages=1,
    )
    slot_llm = StubLlmClient(chunks=("Verified public evidence [1].",))
    slot_hits = [
        SearchHit(
            title="Loopback Trap",
            url="http://127.0.0.1:8000/secret",
            snippet="Loopback secret.",
            provider="arxiv",
            score=0.99,
            rank=1,
            domain="127.0.0.1",
        ),
        SearchHit(
            title="Metadata Trap",
            url="http://169.254.169.254/latest/meta-data/",
            snippet="Metadata secret.",
            provider="arxiv",
            score=0.98,
            rank=2,
            domain="169.254.169.254",
        ),
        SearchHit(
            title="Legitimate Public Article",
            url="https://public.example.com/article",
            snippet="Short snippet.",
            provider="wikipedia",
            score=0.80,
            rank=3,
            domain="public.example.com",
        ),
    ]
    slot_app = create_app(
        settings=slot_settings,
        router_engine=router_engine,
        llm_client=slot_llm,
        search_provider=CompositeSearchProvider([StubSearchProvider(hits=slot_hits)]),
        page_fetcher=slot_fetcher,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=slot_app),
            base_url="http://testserver",
        ) as client:
            slot_resp = await client.post("/v1/research", json={"query": "Public routing benchmark"})
            assert slot_resp.status_code == 200
            slot_body = slot_resp.json()
            validate_api_schema(slot_body, "ResearchResponse")
            assert len(slot_body["citations"]) == 1
            assert slot_body["citations"][0]["url"] == "https://public.example.com/article"
            assert slot_body["citations"][0]["fetched"] is True
            synth_blob = "\n".join(m.content for m in slot_llm.received_messages[-1])
            assert "SLOT_STARVATION_GUARD_TOKEN" in synth_blob
            assert starvation_hosts == ["public.example.com"]
    finally:
        await slot_fetcher.aclose()
