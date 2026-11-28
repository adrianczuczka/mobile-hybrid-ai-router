"""Tavily Search API adapter (basic $0.008/query, advanced $0.016/query)."""

from __future__ import annotations

import json
from typing import Any

import httpx

from research_backend.search.base import (
    DEFAULT_MAX_SEARCH_JSON_BYTES,
    SearchHit,
    SearchProviderError,
    build_default_user_agent,
    canonicalize_url,
    clamp_score,
    decode_response_text,
    read_bounded_bytes,
    strip_html_and_unescape,
)


class TavilySearchProvider:
    """Async search adapter for Tavily ``POST /search``."""

    def __init__(
        self,
        *,
        api_key: str = "",
        base_url: str = "https://api.tavily.com",
        timeout_seconds: float = 6.0,
        max_bytes: int = DEFAULT_MAX_SEARCH_JSON_BYTES,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self._base_url = base_url.strip().rstrip("/")
        self._timeout_seconds = float(timeout_seconds)
        self._max_bytes = int(max_bytes)
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout_seconds)
        )

    def __repr__(self) -> str:
        return f"TavilySearchProvider(base_url={self._base_url!r}, available={self.is_available})"

    @property
    def name(self) -> str:
        return "tavily"

    @property
    def cost_per_query_usd(self) -> float:
        return 0.008

    @property
    def is_available(self) -> bool:
        return bool(self._api_key)

    def pricing_key_for_depth(self, search_depth: str) -> str:
        return "tavily_advanced" if search_depth == "advanced" else "tavily_basic"

    def cost_for_depth(self, search_depth: str) -> float:
        return 0.016 if search_depth == "advanced" else 0.008

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        search_depth: str = "basic",
    ) -> list[SearchHit]:
        if not self.is_available:
            raise SearchProviderError("Tavily API key is not configured.")
        depth = "advanced" if search_depth == "advanced" else "basic"
        limit = min(max(1, int(max_results)), 20)
        endpoint = f"{self._base_url}/search"
        payload: dict[str, Any] = {
            "api_key": self._api_key,
            "query": query,
            "search_depth": depth,
            "max_results": limit,
            "include_answer": False,
            "include_raw_content": False,
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Accept-Encoding": "identity",
            "User-Agent": build_default_user_agent(),
        }
        try:
            async with self._client.stream(
                "POST",
                endpoint,
                json=payload,
                headers=headers,
                timeout=self._timeout_seconds,
            ) as resp:
                resp.raise_for_status()
                charset = resp.charset_encoding or "utf-8"
                raw_bytes = await read_bounded_bytes(resp, self._max_bytes)
            data = json.loads(decode_response_text(raw_bytes, charset))
        except SearchProviderError:
            raise
        except (httpx.HTTPError, ValueError) as exc:
            raise SearchProviderError(f"Tavily search request failed: {type(exc).__name__}") from exc

        results = data.get("results") if isinstance(data, dict) else None
        if not isinstance(results, list):
            return []

        hits: list[SearchHit] = []
        for idx, item in enumerate(results, start=1):
            if not isinstance(item, dict):
                continue
            canon = canonicalize_url(str(item.get("url") or ""))
            if canon is None:
                continue
            _, display_url, domain = canon
            title = strip_html_and_unescape(str(item.get("title") or "")) or domain
            snippet = strip_html_and_unescape(str(item.get("content") or ""))[:500]
            raw_score = item.get("score")
            fallback_score = max(0.2, 1.0 - (idx - 1) * 0.1)
            score = clamp_score(raw_score, default=fallback_score)
            published = item.get("published_date")
            hits.append(
                SearchHit(
                    title=title,
                    url=display_url,
                    snippet=snippet,
                    provider=self.name,
                    score=score,
                    rank=idx,
                    published_at=str(published) if isinstance(published, str) and published else None,
                    domain=domain,
                )
            )
            if len(hits) >= limit:
                break
        return hits

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
