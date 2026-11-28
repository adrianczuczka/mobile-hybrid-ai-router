"""Brave Web Search API adapter ($0.005/query)."""

from __future__ import annotations

import json

import httpx

from research_backend.search.base import (
    DEFAULT_MAX_SEARCH_JSON_BYTES,
    SearchHit,
    SearchProviderError,
    build_default_user_agent,
    canonicalize_url,
    decode_response_text,
    read_bounded_bytes,
    strip_html_and_unescape,
)


class BraveSearchProvider:
    """Async search adapter for Brave Web Search ``GET /res/v1/web/search``."""

    def __init__(
        self,
        *,
        api_key: str = "",
        base_url: str = "https://api.search.brave.com",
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
        return f"BraveSearchProvider(base_url={self._base_url!r}, available={self.is_available})"

    @property
    def name(self) -> str:
        return "brave"

    @property
    def cost_per_query_usd(self) -> float:
        return 0.005

    @property
    def is_available(self) -> bool:
        return bool(self._api_key)

    def pricing_key_for_depth(self, search_depth: str) -> str:
        return "brave"

    def cost_for_depth(self, search_depth: str) -> float:
        return self.cost_per_query_usd

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        search_depth: str = "basic",
    ) -> list[SearchHit]:
        if not self.is_available:
            raise SearchProviderError("Brave Search API key is not configured.")
        limit = min(max(1, int(max_results)), 20)
        endpoint = f"{self._base_url}/res/v1/web/search"
        headers = {
            "Accept": "application/json",
            "Accept-Encoding": "identity",
            "X-Subscription-Token": self._api_key,
            "User-Agent": build_default_user_agent(),
        }
        params = {"q": query, "count": str(limit)}
        try:
            async with self._client.stream(
                "GET",
                endpoint,
                params=params,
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
            raise SearchProviderError(f"Brave search request failed: {type(exc).__name__}") from exc

        web_obj = data.get("web") if isinstance(data, dict) else None
        results = web_obj.get("results") if isinstance(web_obj, dict) else None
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
            raw_desc = str(item.get("description") or "")
            if not raw_desc and isinstance(item.get("extra_snippets"), list):
                raw_desc = " ".join(str(s) for s in item["extra_snippets"][:2])
            snippet = strip_html_and_unescape(raw_desc)[:500]
            score = round(max(0.2, 1.0 - (idx - 1) * 0.08), 4)
            published = item.get("page_age") or item.get("age")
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
