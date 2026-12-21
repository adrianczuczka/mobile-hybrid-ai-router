"""Concurrent multi-provider search orchestrator with circuit breaker, dedupe & ranking."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from research_backend.config import Settings
from research_backend.search.arxiv import ArxivSearchProvider
from research_backend.search.base import (
    CompositeSearchResult,
    SearchExecutionStats,
    SearchHit,
    SearchProvider,
    canonicalize_url,
)
from research_backend.search.brave import BraveSearchProvider
from research_backend.search.duckduckgo import DuckDuckGoLiteSearchProvider
from research_backend.search.hn_algolia import HnAlgoliaSearchProvider
from research_backend.search.serper import SerperSearchProvider
from research_backend.search.tavily import TavilySearchProvider
from research_backend.search.wikipedia import WikipediaSearchProvider

logger = logging.getLogger("research_backend.search")

_WORD_TOKEN_RE = re.compile(r"[a-z0-9]{2,}", re.ASCII)

_PROVIDER_WEIGHTS: dict[str, float] = {
    "serper": 1.30,
    "tavily": 1.25,
    "brave": 1.15,
    "wikipedia": 1.0,
    "arxiv": 1.0,
    "hn_algolia": 0.92,
    "duckduckgo": 0.85,
}


@dataclass
class _BreakerState:
    consecutive_failures: int = 0
    opened_until: float = 0.0


class ProviderCircuitBreaker:
    """Per-provider circuit breaker with injectable monotonic clock for deterministic tests."""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        cooldown_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._failure_threshold = max(1, int(failure_threshold))
        self._cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._clock = clock
        self._states: dict[str, _BreakerState] = {}

    def is_open(self, provider_name: str) -> bool:
        state = self._states.get(provider_name)
        if state is None or state.opened_until <= 0.0:
            return False
        now = self._clock()
        return now < state.opened_until

    def record_success(self, provider_name: str) -> None:
        state = self._states.setdefault(provider_name, _BreakerState())
        state.consecutive_failures = 0
        state.opened_until = 0.0

    def record_failure(self, provider_name: str) -> None:
        state = self._states.setdefault(provider_name, _BreakerState())
        now = self._clock()
        # If previously open and cooldown expired (half-open probe failed), re-open immediately.
        if state.opened_until > 0.0 and now >= state.opened_until:
            state.consecutive_failures = self._failure_threshold
            state.opened_until = now + self._cooldown_seconds
            return

        state.consecutive_failures += 1
        if state.consecutive_failures >= self._failure_threshold:
            state.opened_until = now + self._cooldown_seconds

    def state_snapshot(self) -> dict[str, dict[str, Any]]:
        now = self._clock()
        snapshot: dict[str, dict[str, Any]] = {}
        for name, state in self._states.items():
            is_open = state.opened_until > 0.0 and now < state.opened_until
            snapshot[name] = {
                "state": "open" if is_open else ("half_open" if state.opened_until > 0.0 else "closed"),
                "consecutive_failures": state.consecutive_failures,
                "remaining_cooldown_s": round(max(0.0, state.opened_until - now), 3),
            }
        return snapshot


class CompositeSearchProvider:
    """Fan-out search orchestrator with deduplication, deterministic RRF ranking & graceful degradation."""

    def __init__(
        self,
        providers: Sequence[SearchProvider],
        *,
        per_provider_timeout_s: float = 6.0,
        provider_timeouts: Mapping[str, float] | None = None,
        circuit_breaker: ProviderCircuitBreaker | None = None,
        max_concurrency: int = 12,
    ) -> None:
        self._providers: list[SearchProvider] = list(providers)
        self._per_provider_timeout_s = float(per_provider_timeout_s)
        self._provider_timeouts: dict[str, float] = (
            dict(provider_timeouts) if provider_timeouts is not None else {}
        )
        self._circuit_breaker = circuit_breaker or ProviderCircuitBreaker()
        self._max_concurrency = max(1, int(max_concurrency))

    @property
    def circuit_breaker(self) -> ProviderCircuitBreaker:
        return self._circuit_breaker

    @property
    def active_provider_names(self) -> list[str]:
        return [
            provider.name
            for provider in self._providers
            if getattr(provider, "is_available", True)
        ]

    async def search(
        self,
        sub_queries: Sequence[str],
        *,
        original_query: str = "",
        max_results: int = 5,
        search_depth: str = "basic",
    ) -> CompositeSearchResult:
        t0 = time.perf_counter()
        query_seq: Sequence[str] = (sub_queries,) if isinstance(sub_queries, str) else sub_queries
        cleaned_queries = [q.strip() for q in query_seq if isinstance(q, str) and q.strip()]
        available = [
            provider
            for provider in self._providers
            if getattr(provider, "is_available", True)
            and not self._circuit_breaker.is_open(provider.name)
        ]

        if not cleaned_queries:
            return CompositeSearchResult(
                hits=(),
                search_status="skipped",
                providers_used=(),
                provider_stats=(),
                total_queries_executed=0,
                search_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if not available:
            return CompositeSearchResult(
                hits=(),
                search_status="degraded",
                providers_used=(),
                provider_stats=(),
                total_queries_executed=0,
                search_ms=(time.perf_counter() - t0) * 1000.0,
                errors=("No search providers available (all disabled or circuit-open).",),
            )

        semaphore = asyncio.Semaphore(self._max_concurrency)
        per_query_limit = min(max(3, int(max_results)), 10)

        async def _run_one(
            provider: SearchProvider,
            query: str,
        ) -> tuple[SearchProvider, list[SearchHit] | Exception]:
            timeout_s = self._provider_timeouts.get(provider.name, self._per_provider_timeout_s)
            async with semaphore:
                try:
                    import inspect

                    sig = inspect.signature(provider.search)
                    params = sig.parameters
                    accepts_depth = "search_depth" in params or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                    )
                    if accepts_depth:
                        coro = provider.search(
                            query,
                            max_results=per_query_limit,
                            search_depth=search_depth,
                        )
                    else:
                        coro = provider.search(query, max_results=per_query_limit)  # type: ignore[call-arg]
                    raw_hits = await asyncio.wait_for(coro, timeout=timeout_s)
                    normalized: list[SearchHit] = []
                    for idx, item in enumerate(raw_hits, start=1):
                        if isinstance(item, SearchHit):
                            normalized.append(item)
                        elif isinstance(item, Mapping):
                            url = str(item.get("url") or "").strip()
                            if not url:
                                continue
                            normalized.append(
                                SearchHit(
                                    title=str(item.get("title") or url),
                                    url=url,
                                    snippet=str(item.get("snippet") or ""),
                                    provider=str(item.get("provider") or provider.name),
                                    score=float(item.get("score") or 0.7),
                                    rank=int(item.get("rank") or idx),
                                    published_at=(
                                        str(item["published_at"])
                                        if item.get("published_at") is not None
                                        else None
                                    ),
                                    domain=str(item.get("domain") or ""),
                                )
                            )
                    return provider, normalized
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    return provider, exc

        tasks = [_run_one(provider, query) for provider in available for query in cleaned_queries]
        outcomes = await asyncio.gather(*tasks)

        attempted_by_provider: dict[str, int] = {p.name: 0 for p in available}
        succeeded_by_provider: dict[str, int] = {p.name: 0 for p in available}
        failed_by_provider: dict[str, int] = {p.name: 0 for p in available}
        provider_lookup: dict[str, SearchProvider] = {p.name: p for p in available}
        all_hits: list[SearchHit] = []
        errors: list[str] = []

        for provider, result in outcomes:
            attempted_by_provider[provider.name] += 1
            if isinstance(result, Exception):
                failed_by_provider[provider.name] += 1
                self._circuit_breaker.record_failure(provider.name)
                errors.append(f"{provider.name}: {type(result).__name__}")
            else:
                succeeded_by_provider[provider.name] += 1
                self._circuit_breaker.record_success(provider.name)
                all_hits.extend(result)

        stats_list: list[SearchExecutionStats] = []
        providers_used: list[str] = []
        total_succeeded = 0
        for provider_name, provider in provider_lookup.items():
            attempted = attempted_by_provider[provider_name]
            succeeded = succeeded_by_provider[provider_name]
            failed = failed_by_provider[provider_name]
            total_succeeded += succeeded
            if succeeded > 0:
                providers_used.append(provider_name)
            pricing_key_fn = getattr(provider, "pricing_key_for_depth", None)
            if callable(pricing_key_fn):
                pricing_key = str(pricing_key_fn(search_depth))
            elif provider_name == "tavily":
                pricing_key = "tavily_advanced" if search_depth == "advanced" else "tavily_basic"
            else:
                pricing_key = provider_name

            cost_fn = getattr(provider, "cost_for_depth", None)
            cost_per_q = (
                float(cost_fn(search_depth))
                if callable(cost_fn)
                else float(getattr(provider, "cost_per_query_usd", 0.0))
            )
            stats_list.append(
                SearchExecutionStats(
                    provider_name=provider_name,
                    pricing_key=pricing_key,
                    queries_attempted=attempted,
                    succeeded_queries=succeeded,
                    failed_queries=failed,
                    cost_per_query_usd=cost_per_q,
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if total_succeeded == 0:
            return CompositeSearchResult(
                hits=(),
                search_status="degraded",
                providers_used=(),
                provider_stats=tuple(stats_list),
                total_queries_executed=0,
                search_ms=elapsed_ms,
                errors=tuple(errors),
            )

        ranked_hits = _dedupe_and_rank_hits(
            all_hits,
            query_text=f"{original_query} {' '.join(cleaned_queries)}",
            max_results=max_results,
        )
        return CompositeSearchResult(
            hits=tuple(ranked_hits),
            search_status="ok",
            providers_used=tuple(providers_used),
            provider_stats=tuple(stats_list),
            total_queries_executed=total_succeeded,
            search_ms=elapsed_ms,
            errors=tuple(errors),
        )

    async def aclose(self) -> None:
        for provider in self._providers:
            aclose_fn = getattr(provider, "aclose", None)
            if callable(aclose_fn):
                try:
                    await aclose_fn()
                except Exception:
                    logger.warning(
                        "Error closing search provider %r",
                        getattr(provider, "name", provider),
                        exc_info=True,
                    )


def _dedupe_and_rank_hits(
    hits: Sequence[SearchHit],
    *,
    query_text: str,
    max_results: int,
) -> list[SearchHit]:
    query_terms = set(_WORD_TOKEN_RE.findall(query_text.lower()))

    grouped: dict[str, list[tuple[SearchHit, str, str]]] = {}
    for hit in hits:
        canon = canonicalize_url(hit.url)
        if canon is None:
            continue
        canonical_key, display_url, domain = canon
        grouped.setdefault(canonical_key, []).append((hit, display_url, domain))

    scored_entries: list[tuple[float, str, SearchHit]] = []
    for canonical_key, entries in grouped.items():
        rrf_sum = 0.0
        max_raw_score = 0.0
        best_title = ""
        best_snippet = ""
        best_published: str | None = None
        best_provider = entries[0][0].provider
        best_display_url = entries[0][1]
        best_domain = entries[0][2]
        best_rank = entries[0][0].rank

        for hit, display_url, domain in entries:
            weight = _PROVIDER_WEIGHTS.get(hit.provider, 1.0)
            rrf_sum += weight / (10.0 + max(1, hit.rank))
            if hit.score > max_raw_score:
                max_raw_score = hit.score
                best_provider = hit.provider
                best_display_url = display_url
                best_domain = domain
            if len(hit.title) > len(best_title):
                best_title = hit.title
            if len(hit.snippet) > len(best_snippet):
                best_snippet = hit.snippet
            if best_published is None and hit.published_at:
                best_published = hit.published_at
            best_rank = min(best_rank, max(1, hit.rank))

        rrf_norm = min(1.0, rrf_sum * 11.0)
        doc_terms = set(_WORD_TOKEN_RE.findall(f"{best_title} {best_snippet}".lower()))
        overlap = len(query_terms & doc_terms) / max(1, len(query_terms)) if query_terms else 0.0

        combined_score = round(
            min(1.0, max(0.0, 0.45 * rrf_norm + 0.30 * max_raw_score + 0.25 * overlap)),
            6,
        )
        merged_hit = SearchHit(
            title=best_title or best_domain,
            url=best_display_url,
            snippet=best_snippet,
            provider=best_provider,
            score=combined_score,
            rank=best_rank,
            published_at=best_published,
            domain=best_domain,
        )
        scored_entries.append((combined_score, canonical_key, merged_hit))

    scored_entries.sort(key=lambda item: (-item[0], item[1]))
    limit = max(1, int(max_results))
    result: list[SearchHit] = []
    for idx, (_, _, hit) in enumerate(scored_entries[:limit], start=1):
        result.append(
            SearchHit(
                title=hit.title,
                url=hit.url,
                snippet=hit.snippet,
                provider=hit.provider,
                score=hit.score,
                rank=idx,
                published_at=hit.published_at,
                domain=hit.domain,
            )
        )
    return result


def build_search_provider(
    settings: Settings,
    *,
    http_client: httpx.AsyncClient | None = None,
    circuit_breaker: ProviderCircuitBreaker | None = None,
) -> CompositeSearchProvider:
    """Instantiate configured search adapters from ``Settings``."""
    requested = settings.requested_search_providers
    providers: list[SearchProvider] = []
    for name in requested:
        if name == "serper":
            providers.append(
                SerperSearchProvider(
                    api_key=settings.resolved_serper_api_key,
                    base_url=settings.serper_base_url,
                    timeout_seconds=settings.search_timeout_seconds,
                    http_client=http_client,
                )
            )
        elif name == "tavily":
            providers.append(
                TavilySearchProvider(
                    api_key=settings.resolved_tavily_api_key,
                    base_url=settings.tavily_base_url,
                    timeout_seconds=settings.search_timeout_seconds,
                    http_client=http_client,
                )
            )
        elif name == "brave":
            providers.append(
                BraveSearchProvider(
                    api_key=settings.resolved_brave_api_key,
                    base_url=settings.brave_base_url,
                    timeout_seconds=settings.search_timeout_seconds,
                    http_client=http_client,
                )
            )
        elif name == "wikipedia":
            providers.append(
                WikipediaSearchProvider(
                    api_url=settings.wikipedia_api_url,
                    timeout_seconds=settings.search_timeout_seconds,
                    http_client=http_client,
                )
            )
        elif name == "arxiv":
            providers.append(
                ArxivSearchProvider(
                    api_url=settings.arxiv_api_url,
                    timeout_seconds=settings.search_timeout_seconds,
                    http_client=http_client,
                )
            )
        elif name == "hn_algolia":
            providers.append(
                HnAlgoliaSearchProvider(
                    api_url=settings.hn_algolia_api_url,
                    timeout_seconds=settings.search_timeout_seconds,
                    http_client=http_client,
                )
            )
        elif name == "duckduckgo":
            providers.append(
                DuckDuckGoLiteSearchProvider(
                    api_url=settings.duckduckgo_api_url,
                    timeout_seconds=settings.search_duckduckgo_timeout_seconds,
                    enabled=True,
                    http_client=http_client,
                )
            )

    breaker = circuit_breaker or ProviderCircuitBreaker(
        failure_threshold=settings.search_circuit_failure_threshold,
        cooldown_seconds=settings.search_circuit_cooldown_seconds,
    )
    return CompositeSearchProvider(
        providers=providers,
        per_provider_timeout_s=settings.search_timeout_seconds,
        provider_timeouts={"duckduckgo": settings.search_duckduckgo_timeout_seconds},
        circuit_breaker=breaker,
    )
