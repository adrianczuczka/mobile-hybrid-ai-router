"""Pluggable async web-search providers and circuit-breaker composite orchestrator."""

from __future__ import annotations

from research_backend.search.arxiv import ArxivSearchProvider
from research_backend.search.base import (
    CompositeSearchResult,
    SearchExecutionStats,
    SearchHit,
    SearchProvider,
    SearchProviderError,
    canonicalize_url,
    strip_html_and_unescape,
)
from research_backend.search.brave import BraveSearchProvider
from research_backend.search.composite import (
    CompositeSearchProvider,
    ProviderCircuitBreaker,
    build_search_provider,
)
from research_backend.search.duckduckgo import DuckDuckGoLiteSearchProvider
from research_backend.search.hn_algolia import HnAlgoliaSearchProvider
from research_backend.search.serper import SerperSearchProvider
from research_backend.search.tavily import TavilySearchProvider
from research_backend.search.wikipedia import WikipediaSearchProvider

__all__ = [
    "ArxivSearchProvider",
    "BraveSearchProvider",
    "CompositeSearchProvider",
    "CompositeSearchResult",
    "DuckDuckGoLiteSearchProvider",
    "HnAlgoliaSearchProvider",
    "ProviderCircuitBreaker",
    "SearchExecutionStats",
    "SearchHit",
    "SearchProvider",
    "SearchProviderError",
    "SerperSearchProvider",
    "TavilySearchProvider",
    "WikipediaSearchProvider",
    "build_search_provider",
    "canonicalize_url",
    "strip_html_and_unescape",
]
