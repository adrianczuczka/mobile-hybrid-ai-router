"""Offline tests for all 6 search adapters, XML bomb defense, URL dedupe, and circuit breaker."""

from __future__ import annotations

import gzip
import tracemalloc
import zlib
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import respx
from conftest import StubSearchProvider

from research_backend.search import (
    ArxivSearchProvider,
    BraveSearchProvider,
    CompositeSearchProvider,
    DuckDuckGoLiteSearchProvider,
    HnAlgoliaSearchProvider,
    ProviderCircuitBreaker,
    SearchHit,
    SearchProviderError,
    TavilySearchProvider,
    WikipediaSearchProvider,
    canonicalize_url,
)
from research_backend.search.base import read_bounded_bytes


@respx.mock
async def test_tavily_adapter_basic_and_advanced_pricing() -> None:
    route = respx.post("https://api.tavily.com/search").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Android LiteRT-LM",
                        "url": "https://developer.android.com/ai/litert?utm_source=test#top",
                        "content": "<b>On-device</b> inference with GPU acceleration.",
                        "score": 0.94,
                        "published_date": "2026-11-20",
                    }
                ]
            },
        )
    )
    provider = TavilySearchProvider(api_key="tvly-secret-test-key")
    try:
        assert provider.is_available is True
        assert "tvly-secret-test-key" not in repr(provider)
        assert provider.pricing_key_for_depth("basic") == "tavily_basic"
        assert provider.cost_for_depth("basic") == pytest.approx(0.008)
        assert provider.pricing_key_for_depth("advanced") == "tavily_advanced"
        assert provider.cost_for_depth("advanced") == pytest.approx(0.016)

        hits = await provider.search("LiteRT-LM benchmarks", max_results=3, search_depth="advanced")
        assert route.called
        assert len(hits) == 1
        assert hits[0].url == "https://developer.android.com/ai/litert"
        assert hits[0].snippet == "On-device inference with GPU acceleration."
        assert hits[0].provider == "tavily"
        assert hits[0].score == pytest.approx(0.94)
    finally:
        await provider.aclose()


@respx.mock
async def test_brave_adapter_header_and_parsing() -> None:
    route = respx.get("https://api.search.brave.com/res/v1/web/search").mock(
        return_value=httpx.Response(
            200,
            json={
                "web": {
                    "results": [
                        {
                            "title": "Hybrid Routing Paper",
                            "url": "https://example.org/hybrid-routing",
                            "description": "Balancing latency &amp; API cost.",
                            "page_age": "2026-11-15",
                        }
                    ]
                }
            },
        )
    )
    provider = BraveSearchProvider(api_key="BSA-secret-key")
    try:
        assert provider.is_available is True
        assert "BSA-secret-key" not in repr(provider)
        assert provider.cost_per_query_usd == pytest.approx(0.005)
        hits = await provider.search("hybrid routing", max_results=5)
        assert route.called
        assert route.calls.last.request.headers["X-Subscription-Token"] == "BSA-secret-key"
        assert len(hits) == 1
        assert hits[0].snippet == "Balancing latency & API cost."
    finally:
        await provider.aclose()


@respx.mock
async def test_wikipedia_adapter_strips_html_and_builds_canonical_url() -> None:
    route = respx.get("https://en.wikipedia.org/w/api.php").mock(
        return_value=httpx.Response(
            200,
            json={
                "query": {
                    "search": [
                        {
                            "title": "Edge computing",
                            "snippet": '<span class="searchmatch">Edge</span> computing &quot;reduces&quot; latency.',
                            "timestamp": "2026-10-01T12:00:00Z",
                        }
                    ]
                }
            },
        )
    )
    provider = WikipediaSearchProvider()
    try:
        hits = await provider.search("edge computing", max_results=3)
        assert route.called
        assert "mobile-hybrid-ai-router" in route.calls.last.request.headers["User-Agent"]
        assert len(hits) == 1
        assert hits[0].url == "https://en.wikipedia.org/wiki/Edge_computing"
        assert hits[0].snippet == 'Edge computing "reduces" latency.'
        assert hits[0].provider == "wikipedia"
        assert provider.cost_per_query_usd == 0.0
    finally:
        await provider.aclose()


@respx.mock
async def test_arxiv_adapter_atom_parsing_and_xml_bomb_defense() -> None:
    valid_atom = b"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2601.00001v1</id>
        <title>Cascading Edge-Cloud
          LLM Routing</title>
        <summary>Calibrated logistic routing
          for mobile devices.</summary>
        <published>2026-01-10T00:00:00Z</published>
        <link rel="alternate" href="https://arxiv.org/abs/2601.00001v1" type="text/html"/>
      </entry>
    </feed>"""

    respx.get("https://export.arxiv.org/api/query").mock(
        return_value=httpx.Response(200, content=valid_atom)
    )
    provider = ArxivSearchProvider()
    try:
        hits = await provider.search("edge:cloud (routing) [2026]", max_results=3)
        assert len(hits) == 1
        assert hits[0].url == "https://arxiv.org/abs/2601.00001v1"
        assert hits[0].title == "Cascading Edge-Cloud LLM Routing"
        assert hits[0].snippet == "Calibrated logistic routing for mobile devices."

        # Billion Laughs XML bomb with DOCTYPE/ENTITY MUST be rejected before ET.fromstring()!
        xml_bomb = b"""<?xml version="1.0"?>
        <!DOCTYPE lolz [
          <!ENTITY lol "lol">
          <!ENTITY lol2 "&lol;&lol;&lol;&lol;">
        ]>
        <feed xmlns="http://www.w3.org/2005/Atom"><entry><title>&lol2;</title></entry></feed>"""
        respx.get("https://export.arxiv.org/api/query").mock(
            return_value=httpx.Response(200, content=xml_bomb)
        )
        with pytest.raises(SearchProviderError, match="DOCTYPE|ENTITY"):
            await provider.search("bomb test")

        # Malformed XML rejected cleanly
        respx.get("https://export.arxiv.org/api/query").mock(
            return_value=httpx.Response(200, content=b"<feed><unclosed>")
        )
        with pytest.raises(SearchProviderError, match="Invalid arXiv Atom XML"):
            await provider.search("malformed test")
    finally:
        await provider.aclose()


@respx.mock
async def test_hn_algolia_adapter_tags_story_and_null_url_fallback() -> None:
    route = respx.get("https://hn.algolia.com/api/v1/search").mock(
        return_value=httpx.Response(
            200,
            json={
                "hits": [
                    {
                        "objectID": "42001",
                        "title": "Ask HN: On-device LLMs on Android?",
                        "url": None,
                        "story_text": "",
                        "points": 142,
                        "num_comments": 67,
                        "created_at": "2026-11-01T10:00:00Z",
                    },
                    {
                        "objectID": "42002",
                        "title": "LiteRT-LM 0.18 Release",
                        "url": "https://example.com/litert-release",
                        "story_text": "Fast mobile inference.",
                        "points": 300,
                        "num_comments": 90,
                    },
                ]
            },
        )
    )
    provider = HnAlgoliaSearchProvider()
    try:
        hits = await provider.search("Android on-device LLM", max_results=5)
        assert route.called
        assert route.calls.last.request.url.params["tags"] == "story"
        assert len(hits) == 2
        assert hits[0].url == "https://news.ycombinator.com/item?id=42001"
        assert "142 points" in hits[0].snippet
        assert hits[1].url == "https://example.com/litert-release"
    finally:
        await provider.aclose()


@respx.mock
async def test_duckduckgo_lite_adapter_unwraps_uddg_and_rejects_bad_schemes() -> None:
    html = """
    <html><body>
      <table>
        <tr><td><a class="result-link" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fguide%3Futm_source%3Dddg">On-Device AI Guide</a></td></tr>
        <tr><td class="result-snippet">Practical mobile inference tips.</td></tr>
        <tr><td><a class="result-link" href="javascript:alert(1)">Bad JS Link</a></td></tr>
        <tr><td class="result-snippet">Should be skipped.</td></tr>
      </table>
    </body></html>
    """
    respx.get("https://lite.duckduckgo.com/lite/").mock(
        return_value=httpx.Response(200, text=html)
    )
    provider = DuckDuckGoLiteSearchProvider(timeout_seconds=1.5, enabled=True)
    try:
        hits = await provider.search("on-device AI", max_results=5)
        assert len(hits) == 1
        assert hits[0].url == "https://example.com/guide"
        assert hits[0].title == "On-Device AI Guide"
        assert hits[0].snippet == "Practical mobile inference tips."
    finally:
        await provider.aclose()


def test_canonicalize_url_strips_tracking_ports_fragments_and_trailing_slash() -> None:
    c1 = canonicalize_url("HTTPS://Example.COM:443/article/?b=2&utm_source=x&fbclid=1&a=1#sec")
    c2 = canonicalize_url("https://example.com/article?a=1&b=2")
    assert c1 is not None and c2 is not None
    assert c1[0] == c2[0]
    assert c1[2] == "example.com"
    assert canonicalize_url("ftp://example.com/file") is None
    assert canonicalize_url("javascript:void(0)") is None


async def test_composite_search_dedup_deterministic_ranking_and_degradation() -> None:
    hit_a1 = SearchHit(
        title="Short Title",
        url="https://example.com/shared/?utm_medium=cpc#frag",
        snippet="Short snippet.",
        provider="wikipedia",
        score=0.80,
        rank=1,
        domain="example.com",
    )
    hit_a2 = SearchHit(
        title="Longer Comprehensive Hybrid AI Title",
        url="https://example.com/shared",
        snippet="Longer detailed snippet covering hybrid routing benchmarks and latency.",
        provider="arxiv",
        score=0.85,
        rank=1,
        domain="example.com",
    )
    hit_b = SearchHit(
        title="Secondary Article",
        url="https://other.org/post",
        snippet="Secondary reference.",
        provider="arxiv",
        score=0.60,
        rank=2,
        domain="other.org",
    )

    p1 = StubSearchProvider(name="wikipedia", hits=[hit_a1])
    p2 = StubSearchProvider(name="arxiv", hits=[hit_a2, hit_b])
    failing = StubSearchProvider(name="hn_algolia", error=RuntimeError("boom"))

    composite = CompositeSearchProvider([p1, p2, failing])
    res = await composite.search(
        ["hybrid routing benchmarks"],
        original_query="hybrid routing benchmarks",
        max_results=5,
    )
    assert res.search_status == "ok"
    assert len(res.hits) == 2
    # Deduplicated URL ranked #1 with longest title & snippet retained
    assert res.hits[0].url == "https://example.com/shared"
    assert res.hits[0].title == "Longer Comprehensive Hybrid AI Title"
    assert "wikipedia" in res.providers_used and "arxiv" in res.providers_used
    assert "hn_algolia" not in res.providers_used
    assert res.total_queries_executed == 2

    # Total failure degrades gracefully without raising HTTP 500
    all_fail = CompositeSearchProvider(
        [
            StubSearchProvider(name="wikipedia", error=RuntimeError("down")),
            StubSearchProvider(name="arxiv", error=TimeoutError()),
        ]
    )
    degraded = await all_fail.search(["test query"])
    assert degraded.search_status == "degraded"
    assert degraded.hits == ()
    assert degraded.total_queries_executed == 0


async def test_circuit_breaker_opens_on_failures_and_recovers_after_cooldown() -> None:
    now = 100.0

    def fake_clock() -> float:
        return now

    cb = ProviderCircuitBreaker(failure_threshold=2, cooldown_seconds=30.0, clock=fake_clock)
    flaky = StubSearchProvider(name="wikipedia", error=RuntimeError("503"))
    composite = CompositeSearchProvider([flaky], circuit_breaker=cb)

    # 2 consecutive failures open the circuit
    r1 = await composite.search(["q1"])
    r2 = await composite.search(["q2"])
    assert r1.search_status == "degraded" and r2.search_status == "degraded"
    assert cb.is_open("wikipedia") is True
    assert len(flaky.received_queries) == 2

    # While open, provider is NOT called
    r3 = await composite.search(["q3"])
    assert r3.search_status == "degraded"
    assert len(flaky.received_queries) == 2

    # Advance fake clock past cooldown -> half-open probe succeeds & closes circuit!
    now += 31.0
    assert cb.is_open("wikipedia") is False
    flaky._error = None
    flaky._hits = [
        SearchHit(
            title="Recovered",
            url="https://en.wikipedia.org/wiki/Recovered",
            snippet="Recovered hit.",
            provider="wikipedia",
            score=0.9,
            rank=1,
            domain="en.wikipedia.org",
        )
    ]
    r4 = await composite.search(["q4"])
    assert r4.search_status == "ok"
    assert len(flaky.received_queries) == 3
    assert cb.state_snapshot()["wikipedia"]["state"] == "closed"


@respx.mock
@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-16-be"])
async def test_arxiv_rejects_utf16_bom_and_bomless_doctype_and_billion_laughs(
    encoding: str,
) -> None:
    xml_bomb_text = (
        '<?xml version="1.0" encoding="UTF-16"?>'
        '<!DOCTYPE lolz ['
        '  <!ENTITY lol "lol">'
        '  <!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">'
        "]>"
        '<feed xmlns="http://www.w3.org/2005/Atom">'
        "  <entry><title>&lol2;</title></entry>"
        "</feed>"
    )
    route = respx.get("https://export.arxiv.org/api/query").mock(
        return_value=httpx.Response(200, content=xml_bomb_text.encode(encoding))
    )
    provider = ArxivSearchProvider()
    try:
        with pytest.raises(SearchProviderError, match="DOCTYPE|ENTITY"):
            await provider.search("xml+bomb*query^2~1!foo&bar|baz")
        assert route.called
        req = route.calls.last.request
        assert req.headers.get("accept-encoding") == "identity"
        # Extra Lucene operators stripped from search_query
        sq = req.url.params["search_query"]
        assert all(ch not in sq for ch in "+*?^~!&|")
    finally:
        await provider.aclose()


@respx.mock
async def test_duckduckgo_html_markup_fallback_parses_result_a_and_snippet() -> None:
    ddg_html = """
    <html><body>
      <div class="results">
        <div class="result">
          <h2 class="result__title">
            <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fhtml-hit">
              DuckDuckGo HTML Result
            </a>
          </h2>
          <a class="result__snippet">Fallback parser extracts HTML result snippets cleanly.</a>
        </div>
      </div>
    </body></html>
    """
    respx.get("https://lite.duckduckgo.com/lite/").mock(
        return_value=httpx.Response(200, text=ddg_html)
    )
    provider = DuckDuckGoLiteSearchProvider(timeout_seconds=1.5, enabled=True)
    try:
        hits = await provider.search("html fallback test", max_results=5)
        assert len(hits) == 1
        assert hits[0].url == "https://example.org/html-hit"
        assert hits[0].title == "DuckDuckGo HTML Result"
        assert hits[0].snippet == "Fallback parser extracts HTML result snippets cleanly."
    finally:
        await provider.aclose()


@respx.mock
async def test_duckduckgo_html_fallback_prevents_snippet_cross_contamination() -> None:
    # 1. Card 1 omits .result__snippet, Card 2 has whitespace-only snippet, Card 3 has real snippet
    ddg_cards_html = """
    <html><body>
      <div class="results">
        <div class="result">
          <h2 class="result__title"><a class="result__a" href="https://a.example/1">First No Snippet</a></h2>
        </div>
        <div class="result results_links web-result">
          <div class="result__body">
            <h2 class="result__title"><a class="result__a" href="https://b.example/2">Second Empty Snippet</a></h2>
            <a class="result__snippet">   \n\t  </a>
          </div>
        </div>
        <div class="result results_links web-result">
          <div class="result__body">
            <h2 class="result__title"><a class="result__a" href="https://c.example/3">Third With Snippet</a></h2>
            <a class="result__snippet">Correct snippet for third</a>
          </div>
        </div>
      </div>
    </body></html>
    """
    respx.get("https://lite.duckduckgo.com/lite/").mock(
        return_value=httpx.Response(200, text=ddg_cards_html)
    )
    provider = DuckDuckGoLiteSearchProvider(timeout_seconds=1.5, enabled=True)
    try:
        hits = await provider.search("missing snippet test", max_results=5)
        assert len(hits) == 3
        assert hits[0].url == "https://a.example/1"
        assert hits[0].snippet == ""
        assert hits[1].url == "https://b.example/2"
        assert hits[1].snippet == ""
        assert hits[2].url == "https://c.example/3"
        assert hits[2].snippet == "Correct snippet for third"

        # 2. Flat markup without .result wrappers still maps snippets positionally
        flat_html = """
        <html><body>
          <div class="results">
            <a class="result__a" href="https://flat.example/1">Flat One</a>
            <a class="result__snippet">Flat snippet one</a>
            <a class="result__a" href="https://flat.example/2">Flat Two</a>
            <a class="result__snippet">Flat snippet two</a>
          </div>
        </body></html>
        """
        respx.get("https://lite.duckduckgo.com/lite/").mock(
            return_value=httpx.Response(200, text=flat_html)
        )
        flat_hits = await provider.search("flat fallback test", max_results=5)
        assert [(h.url, h.snippet) for h in flat_hits] == [
            ("https://flat.example/1", "Flat snippet one"),
            ("https://flat.example/2", "Flat snippet two"),
        ]

        # 3. Mixed orphan link + .result card MUST NOT steal card's snippet
        mixed_html = """
        <html><body>
          <div class="results">
            <a class="result__a" href="https://orphan.example/1">Orphan Link</a>
            <div class="result">
              <a class="result__a" href="https://card.example/2">Card Link</a>
              <a class="result__snippet">Owned by card</a>
            </div>
          </div>
        </body></html>
        """
        respx.get("https://lite.duckduckgo.com/lite/").mock(
            return_value=httpx.Response(200, text=mixed_html)
        )
        mixed_hits = await provider.search("mixed fallback test", max_results=5)
        assert [(h.url, h.snippet) for h in mixed_hits] == [
            ("https://orphan.example/1", ""),
            ("https://card.example/2", "Owned by card"),
        ]
    finally:
        await provider.aclose()


async def test_composite_search_str_guard_lightweight_provider_and_aclose_isolation() -> None:
    class LightweightProvider:
        """Minimal double omitting optional is_available/pricing_key_for_depth/cost_for_depth."""

        def __init__(self, provider_name: str, *, fail_close: bool = False) -> None:
            self.name = provider_name
            self.received: list[str] = []
            self.closed = False
            self._fail_close = fail_close

        async def search(
            self,
            query: str,
            *,
            max_results: int = 5,
            search_depth: str = "basic",
        ) -> list[SearchHit]:
            self.received.append(query)
            return [
                SearchHit(
                    title="Single Query Hit",
                    url="https://example.com/single-str",
                    snippet="Matched single string query.",
                    provider=self.name,
                    score=0.85,
                    rank=1,
                    domain="example.com",
                )
            ]

        async def aclose(self) -> None:
            self.closed = True
            if self._fail_close:
                raise RuntimeError("close failure")

    p1 = LightweightProvider("custom_one", fail_close=True)
    p2 = LightweightProvider("custom_two", fail_close=False)
    composite = CompositeSearchProvider([p1, p2])  # type: ignore[list-item]

    # Passing bare str MUST NOT iterate character-by-character!
    res = await composite.search("hybrid mobile ai")
    assert res.search_status == "ok"
    assert p1.received == ["hybrid mobile ai"]
    assert p2.received == ["hybrid mobile ai"]
    assert res.results == res.hits
    assert len(res.hits) == 1

    # One provider failing aclose() MUST NOT prevent remaining providers from closing!
    await composite.aclose()
    assert p1.closed is True
    assert p2.closed is True


def _make_raw_deflate(payload: bytes) -> bytes:
    comp = zlib.compressobj(9, zlib.DEFLATED, -zlib.MAX_WBITS)
    return comp.compress(payload) + comp.flush()


async def test_search_read_bounded_bytes_defeats_double_gzip_single_gzip_and_deflate_bombs() -> None:
    raw = b'<?xml version="1.0"?><feed>' + (b"\x00" * (50 * 1024 * 1024)) + b"</feed>"
    gz_single = gzip.compress(raw, compresslevel=9)
    gz_double = gzip.compress(gz_single, compresslevel=9)
    def_zlib = zlib.compress(raw, level=9)
    def_raw = _make_raw_deflate(raw)
    del raw

    assert len(gz_double) < 1024
    seen_accept_encoding: dict[str, list[str]] = {"arxiv": [], "ddg": []}
    mode = "double_gzip"

    def handler(request: httpx.Request) -> httpx.Response:
        if "arxiv" in request.url.host:
            seen_accept_encoding["arxiv"].append(request.headers.get("accept-encoding", ""))
        else:
            seen_accept_encoding["ddg"].append(request.headers.get("accept-encoding", ""))

        if mode == "double_gzip":
            return httpx.Response(
                200,
                headers={"content-encoding": "gzip, gzip"},
                stream=httpx.ByteStream(gz_double),
            )
        if mode == "dup_headers":
            return httpx.Response(
                200,
                headers=[("content-encoding", "gzip"), ("content-encoding", "gzip")],
                stream=httpx.ByteStream(gz_double),
            )
        if mode in ("br", "zstd", "gzip, deflate"):
            return httpx.Response(
                200,
                headers={"content-encoding": mode},
                stream=httpx.ByteStream(b"opaque-compressed"),
            )
        if mode == "single_gzip":
            return httpx.Response(
                200,
                headers={"content-encoding": "gzip"},
                stream=httpx.ByteStream(gz_single),
            )
        if mode == "zlib_deflate":
            return httpx.Response(
                200,
                headers={"content-encoding": "deflate"},
                stream=httpx.ByteStream(def_zlib),
            )
        if mode == "raw_deflate":
            return httpx.Response(
                200,
                headers={"content-encoding": "deflate"},
                stream=httpx.ByteStream(def_raw),
            )
        return httpx.Response(
            200,
            headers={"content-encoding": "gzip"},
            stream=httpx.ByteStream(b"\x1f\x8bcorrupt"),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        arxiv = ArxivSearchProvider(http_client=client)
        ddg = DuckDuckGoLiteSearchProvider(enabled=True, http_client=client)

        for provider in (arxiv, ddg):
            # 1. Chained double-gzip (~309 B wire) rejected pre-decompression (< 2 MB RAM)
            mode = "double_gzip"
            tracemalloc.start()
            try:
                tracemalloc.reset_peak()
                with pytest.raises(SearchProviderError, match="unsupported Content-Encoding"):
                    await provider.search("double gzip bomb")
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            assert peak < 2 * 1024 * 1024

            # 2. Duplicate Content-Encoding headers rejected pre-decompression (< 2 MB RAM)
            mode = "dup_headers"
            tracemalloc.start()
            try:
                tracemalloc.reset_peak()
                with pytest.raises(SearchProviderError, match="unsupported Content-Encoding"):
                    await provider.search("dup header bomb")
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            assert peak < 2 * 1024 * 1024

            # 3. Unsupported encodings rejected
            for enc in ("br", "zstd", "gzip, deflate"):
                mode = enc
                with pytest.raises(SearchProviderError, match="unsupported Content-Encoding"):
                    await provider.search(f"unsupported {enc}")

            # 4. 50 MB single-gzip, zlib-deflate, raw-deflate bombs bounded (< 5 MB RAM)
            for bomb_mode in ("single_gzip", "zlib_deflate", "raw_deflate"):
                mode = bomb_mode
                tracemalloc.start()
                try:
                    tracemalloc.reset_peak()
                    with pytest.raises(SearchProviderError, match="max_bytes"):
                        await provider.search(f"{bomb_mode} bomb")
                    _, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                assert peak < 5 * 1024 * 1024

            # 5. Corrupt gzip stream raises clean decompression error
            mode = "corrupt"
            with pytest.raises(SearchProviderError, match="decompression"):
                await provider.search("corrupt gzip")

        assert seen_accept_encoding["arxiv"]
        assert all(val == "identity" for val in seen_accept_encoding["arxiv"])
        assert seen_accept_encoding["ddg"]
        assert all(val == "identity" for val in seen_accept_encoding["ddg"])


async def test_read_bounded_bytes_valid_gzip_multimember_raw_deflate_exact_limit_and_preconsumed() -> None:
    class OneByteAsyncStream(httpx.AsyncByteStream):
        def __init__(self, data: bytes) -> None:
            self._data = data

        async def __aiter__(self) -> AsyncIterator[bytes]:
            for idx in range(len(self._data)):
                yield self._data[idx : idx + 1]

    class SplitTrailerStream(httpx.AsyncByteStream):
        def __init__(self, compressed: bytes) -> None:
            self._compressed = compressed

        async def __aiter__(self) -> AsyncIterator[bytes]:
            # Deliver body bytes first, then the final 8-byte gzip CRC32/ISIZE trailer separately
            yield self._compressed[:-8]
            yield self._compressed[-8:]

    part1 = b"<feed><entry><title>Member One</title></entry>"
    part2 = b"<entry><title>Member Two</title></entry></feed>"
    single_payload = b'{"ok":true,"items":[1,2,3]}'
    raw_deflate_payload = b"Raw deflate payload delivered one byte at a time."
    exact_payload = b"X" * 128
    over_payload = b"X" * 129
    incompressible_payload = bytes(range(100))
    incompressible_gz = gzip.compress(incompressible_payload)
    assert len(incompressible_gz) > len(incompressible_payload)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/single-gz":
            return httpx.Response(
                200,
                headers={"content-encoding": "gzip"},
                stream=httpx.ByteStream(gzip.compress(single_payload)),
            )
        if path == "/multi-gz":
            return httpx.Response(
                200,
                headers={"content-encoding": "gzip"},
                stream=httpx.ByteStream(gzip.compress(part1) + gzip.compress(part2)),
            )
        if path == "/raw-deflate-1b":
            return httpx.Response(
                200,
                headers={"content-encoding": "deflate"},
                stream=OneByteAsyncStream(_make_raw_deflate(raw_deflate_payload)),
            )
        if path == "/exact-gz":
            return httpx.Response(
                200,
                headers={"content-encoding": "gzip"},
                stream=SplitTrailerStream(gzip.compress(exact_payload)),
            )
        if path == "/over-gz":
            return httpx.Response(
                200,
                headers={"content-encoding": "gzip"},
                stream=httpx.ByteStream(gzip.compress(over_payload)),
            )
        if path == "/incompressible-gz":
            return httpx.Response(
                200,
                headers={"content-encoding": "gzip"},
                stream=httpx.ByteStream(incompressible_gz),
            )
        if path == "/preconsumed":
            return httpx.Response(200, content=b"hello")
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        async with client.stream("GET", "https://bounds.example/single-gz") as resp:
            assert await read_bounded_bytes(resp, 1024) == single_payload

        async with client.stream("GET", "https://bounds.example/multi-gz") as resp:
            assert await read_bounded_bytes(resp, 1024) == part1 + part2

        async with client.stream("GET", "https://bounds.example/raw-deflate-1b") as resp:
            assert await read_bounded_bytes(resp, 1024) == raw_deflate_payload

        async with client.stream("GET", "https://bounds.example/exact-gz") as resp:
            assert await read_bounded_bytes(resp, 128) == exact_payload

        async with client.stream("GET", "https://bounds.example/over-gz") as resp:
            with pytest.raises(SearchProviderError, match="max_bytes"):
                await read_bounded_bytes(resp, 128)

        async with client.stream("GET", "https://bounds.example/incompressible-gz") as resp:
            assert await read_bounded_bytes(resp, 100) == incompressible_payload

        async with client.stream("GET", "https://bounds.example/preconsumed") as resp:
            assert resp.is_stream_consumed is True
            assert await read_bounded_bytes(resp, 5) == b"hello"

        async with client.stream("GET", "https://bounds.example/preconsumed") as resp:
            with pytest.raises(SearchProviderError, match="max_bytes"):
                await read_bounded_bytes(resp, 4)


@pytest.mark.parametrize(
    "provider_name",
    ["wikipedia", "hn_algolia", "tavily", "brave"],
)
async def test_json_search_adapters_send_identity_and_defeat_compression_bombs(
    provider_name: str,
) -> None:
    raw = b'{"results":[' + (b"0," * (25 * 1024 * 1024)) + b"0]}"
    gz_single = gzip.compress(raw, compresslevel=9)
    gz_double = gzip.compress(gz_single, compresslevel=9)
    del raw

    seen_accept_encoding: list[str] = []
    mode = "double_gzip"

    def handler(request: httpx.Request) -> httpx.Response:
        seen_accept_encoding.append(request.headers.get("accept-encoding", ""))
        if mode == "double_gzip":
            return httpx.Response(
                200,
                headers={"content-type": "application/json", "content-encoding": "gzip, gzip"},
                stream=httpx.ByteStream(gz_double),
            )
        if mode == "single_gzip":
            return httpx.Response(
                200,
                headers={"content-type": "application/json", "content-encoding": "gzip"},
                stream=httpx.ByteStream(gz_single),
            )
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            stream=httpx.ByteStream(b'{"pad":"' + (b"a" * 512) + b'"}'),
        )

    def _build_provider(client: httpx.AsyncClient, *, max_bytes: int | None = None) -> Any:
        kwargs: dict[str, Any] = {"http_client": client}
        if max_bytes is not None:
            kwargs["max_bytes"] = max_bytes
        if provider_name == "wikipedia":
            return WikipediaSearchProvider(**kwargs)
        if provider_name == "hn_algolia":
            return HnAlgoliaSearchProvider(**kwargs)
        if provider_name == "tavily":
            return TavilySearchProvider(api_key="test-key", **kwargs)
        return BraveSearchProvider(api_key="test-key", **kwargs)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = _build_provider(client)

        mode = "double_gzip"
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            with pytest.raises(SearchProviderError, match="unsupported Content-Encoding"):
                await provider.search("double gzip json")
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < 2 * 1024 * 1024

        mode = "single_gzip"
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            with pytest.raises(SearchProviderError, match="max_bytes"):
                await provider.search("single gzip json")
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < 5 * 1024 * 1024

        mode = "oversized_plain"
        small_provider = _build_provider(client, max_bytes=256)
        with pytest.raises(SearchProviderError, match="max_bytes"):
            await small_provider.search("oversized plain json")

        assert len(seen_accept_encoding) == 3
        assert all(val == "identity" for val in seen_accept_encoding)
