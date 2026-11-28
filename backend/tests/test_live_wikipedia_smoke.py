"""Live keyless search smoke tests (deselected by default via ``-m 'not live_network'``)."""

from __future__ import annotations

import pytest

from research_backend.search import (
    ArxivSearchProvider,
    CompositeSearchProvider,
    HnAlgoliaSearchProvider,
    WikipediaSearchProvider,
)


@pytest.mark.live_network
async def test_live_wikipedia_keyless_search() -> None:
    provider = WikipediaSearchProvider(timeout_seconds=10.0)
    try:
        hits = await provider.search("Android operating system", max_results=3)
        assert len(hits) >= 1
        assert all(hit.url.startswith("https://en.wikipedia.org/wiki/") for hit in hits)
        assert all(hit.provider == "wikipedia" for hit in hits)
    finally:
        await provider.aclose()


@pytest.mark.live_network
async def test_live_arxiv_and_hn_algolia_composite_keyless_search() -> None:
    wiki = WikipediaSearchProvider(timeout_seconds=10.0)
    arxiv = ArxivSearchProvider(timeout_seconds=10.0)
    hn = HnAlgoliaSearchProvider(timeout_seconds=10.0)
    composite = CompositeSearchProvider([wiki, arxiv, hn], per_provider_timeout_s=10.0)
    try:
        res = await composite.search(
            ["large language model quantization mobile"],
            original_query="large language model quantization mobile",
            max_results=5,
        )
        assert res.search_status == "ok"
        assert len(res.hits) >= 1
        assert len(res.providers_used) >= 1
        assert all(hit.url.startswith(("http://", "https://")) for hit in res.hits)
        assert all(0.0 <= hit.score <= 1.0 for hit in res.hits)
    finally:
        await composite.aclose()
