"""Integration tests for $0-LLM POST /v1/search/extract (H2.2)."""

from __future__ import annotations

import httpx
import pytest
from conftest import StubLlmClient, StubPageFetcher, StubSearchProvider

from research_backend.config import Settings
from research_backend.fetcher import FetchedPage
from research_backend.main import create_app
from research_backend.rate_limit import SearchExtractRateLimiter
from research_backend.search import CompositeSearchProvider, SearchHit, SerperSearchProvider


@pytest.mark.asyncio
async def test_search_extract_works_without_llm_api_key_and_returns_clean_excerpts() -> None:
    # Unconfigured LLM client MUST NOT block /v1/search/extract ($0 cloud LLM spend).
    unconfigured_llm = StubLlmClient(configured=False)
    search_provider = CompositeSearchProvider(
        [
            StubSearchProvider(
                name="wikipedia",
                hits=[
                    SearchHit(
                        title="European Central Bank",
                        url="https://en.wikipedia.org/wiki/European_Central_Bank",
                        snippet="Raw fallback snippet",
                        provider="wikipedia",
                        rank=1,
                        score=0.92,
                    ),
                    SearchHit(
                        title="SSRF Trap",
                        url="http://169.254.169.254/latest/meta-data/",
                        snippet="Should never be fetched or returned",
                        provider="wikipedia",
                        rank=2,
                        score=0.99,
                    ),
                ],
            )
        ]
    )
    page_fetcher = StubPageFetcher(
        pages={
            "https://en.wikipedia.org/wiki/European_Central_Bank": FetchedPage(
                url="https://en.wikipedia.org/wiki/European_Central_Bank",
                final_url="https://en.wikipedia.org/wiki/European_Central_Bank",
                ok=True,
                title="European Central Bank",
                text="Clean extracted text: the ECB Governing Council sets the deposit facility rate.",
                status_code=200,
                content_type="text/html",
            )
        }
    )

    app = create_app(
        settings=Settings(llm_api_key=None, openrouter_api_key=None),
        llm_client=unconfigured_llm,
        search_provider=search_provider,
        page_fetcher=page_fetcher,
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        resp = await client.post(
            "/v1/search/extract",
            json={"query": "ECB deposit facility rate", "max_results": 3},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["llm_cost_usd"] == 0.0
    assert body["search_status"] == "ok"
    assert body["providers_used"] == ["wikipedia"]
    assert len(body["results"]) == 1
    assert body["results"][0]["url"] == "https://en.wikipedia.org/wiki/European_Central_Bank"
    assert body["results"][0]["fetched"] is True
    assert "Clean extracted text" in body["results"][0]["snippet"]
    # SSRF metadata URL must never reach the page fetcher
    assert "http://169.254.169.254/latest/meta-data/" not in page_fetcher.requested_urls
    assert "https://en.wikipedia.org/wiki/European_Central_Bank" in page_fetcher.requested_urls


@pytest.mark.asyncio
async def test_search_extract_scrubs_raw_pii_before_external_search() -> None:
    seen_queries: list[str] = []

    class RecordingSearchProvider(StubSearchProvider):
        async def search(self, query: str, *, max_results: int = 5, search_depth: str = "basic") -> list[SearchHit]:
            seen_queries.append(query)
            return await super().search(query, max_results=max_results, search_depth=search_depth)

    app = create_app(
        settings=Settings(llm_api_key=None, openrouter_api_key=None),
        llm_client=StubLlmClient(configured=False),
        search_provider=CompositeSearchProvider(
            [RecordingSearchProvider(name="wikipedia", hits=[])]
        ),
        page_fetcher=StubPageFetcher(),
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        # Pure PII query should be skipped completely without hitting search providers
        resp_only_pii = await client.post(
            "/v1/search/extract",
            json={"query": "alice@example.com"},
        )
        assert resp_only_pii.status_code == 200
        assert resp_only_pii.json()["search_status"] == "skipped"
        assert resp_only_pii.json()["results"] == []
        assert seen_queries == []

        # Mixed query strips email before hitting search provider
        resp_mixed = await client.post(
            "/v1/search/extract",
            json={"query": "ECB rate for alice@example.com"},
        )
        assert resp_mixed.status_code == 200
        assert len(seen_queries) == 1
        assert "alice@example.com" not in seen_queries[0]
        assert "ECB rate" in seen_queries[0]


@pytest.mark.asyncio
async def test_serper_provider_surfaces_answer_box_knowledge_graph_and_organic() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/search"
        assert request.headers.get("X-API-KEY") == "test-serper-key"
        return httpx.Response(
            200,
            json={
                "answerBox": {
                    "title": "React Native",
                    "answer": "0.88.2",
                    "snippet": "The latest stable version of React Native is 0.88.2.",
                    "link": "https://reactnative.dev/versions",
                },
                "knowledgeGraph": {
                    "title": "React Native",
                    "description": "Open-source UI software framework created by Meta.",
                    "website": "https://reactnative.dev/",
                    "attributes": {"Stable release": "0.88.2"},
                },
                "organic": [
                    {
                        "title": "React Native Releases",
                        "link": "https://github.com/facebook/react-native/releases",
                        "snippet": "Release notes for <b>React Native</b> 0.88.2.",
                        "date": "2026-12-01",
                    }
                ],
            },
        )

    transport = httpx.MockTransport(_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = SerperSearchProvider(
            api_key="test-serper-key",
            base_url="https://serper.mock",
            http_client=client,
        )
        hits = await provider.search("latest version of React Native", max_results=3)

    assert len(hits) == 3
    assert hits[0].provider == "serper"
    assert hits[0].score == 1.0
    assert "0.88.2" in hits[0].snippet
    assert hits[0].url == "https://reactnative.dev/versions"
    assert hits[1].url == "https://reactnative.dev/"
    assert "Stable release: 0.88.2" in hits[1].snippet
    assert hits[2].url == "https://github.com/facebook/react-native/releases"
    assert hits[2].published_at == "2026-12-01"
    assert "<b>" not in hits[2].snippet


@pytest.mark.asyncio
async def test_search_extract_enforces_per_ip_and_daily_rate_limits() -> None:
    now = [1000.0]
    day = ["2026-12-21"]
    limiter = SearchExtractRateLimiter(
        per_ip_per_minute=2,
        daily_global_cap=3,
        monotonic_clock=lambda: now[0],
        utc_date_fn=lambda: day[0],
    )
    app = create_app(
        settings=Settings(llm_api_key=None, openrouter_api_key=None),
        llm_client=StubLlmClient(configured=False),
        search_provider=CompositeSearchProvider([StubSearchProvider(name="wikipedia", hits=[])]),
        page_fetcher=StubPageFetcher(),
        search_extract_rate_limiter=limiter,
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        r1 = await client.post(
            "/v1/search/extract",
            json={"query": "ECB rate"},
            headers={"X-Forwarded-For": "203.0.113.10"},
        )
        r2 = await client.post(
            "/v1/search/extract",
            json={"query": "ECB rate"},
            headers={"X-Forwarded-For": "203.0.113.10"},
        )
        r3_ip_limited = await client.post(
            "/v1/search/extract",
            json={"query": "ECB rate"},
            headers={"X-Forwarded-For": "203.0.113.10"},
        )
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r3_ip_limited.status_code == 429
        assert r3_ip_limited.json()["error"]["code"] == "RATE_LIMITED"
        assert int(r3_ip_limited.headers["Retry-After"]) >= 1

        # Different IP still gets the 3rd global daily slot, then 4th hits daily cap
        r4_other_ip = await client.post(
            "/v1/search/extract",
            json={"query": "ECB rate"},
            headers={"X-Forwarded-For": "203.0.113.11"},
        )
        r5_daily_cap = await client.post(
            "/v1/search/extract",
            json={"query": "ECB rate"},
            headers={"X-Forwarded-For": "203.0.113.12"},
        )
        assert r4_other_ip.status_code == 200
        assert r5_daily_cap.status_code == 429
        assert "Daily search extraction quota" in r5_daily_cap.json()["error"]["message"]

        # Next UTC day resets daily quota cleanly
        day[0] = "2026-12-22"
        now[0] += 120.0
        r6_next_day = await client.post(
            "/v1/search/extract",
            json={"query": "ECB rate"},
            headers={"X-Forwarded-For": "203.0.113.10"},
        )
        assert r6_next_day.status_code == 200
