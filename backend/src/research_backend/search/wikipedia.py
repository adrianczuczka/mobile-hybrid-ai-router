"""Wikipedia MediaWiki Action API adapter (free, keyless)."""

from __future__ import annotations

import json
from urllib.parse import quote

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


class WikipediaSearchProvider:
    """Keyless async adapter for Wikipedia ``w/api.php?action=query&list=search``."""

    def __init__(
        self,
        *,
        api_url: str = "https://en.wikipedia.org/w/api.php",
        timeout_seconds: float = 6.0,
        max_bytes: int = DEFAULT_MAX_SEARCH_JSON_BYTES,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_url = api_url.strip()
        self._timeout_seconds = float(timeout_seconds)
        self._max_bytes = int(max_bytes)
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout_seconds)
        )

    @property
    def name(self) -> str:
        return "wikipedia"

    @property
    def cost_per_query_usd(self) -> float:
        return 0.0

    @property
    def is_available(self) -> bool:
        return True

    def pricing_key_for_depth(self, search_depth: str) -> str:
        return "wikipedia"

    def cost_for_depth(self, search_depth: str) -> float:
        return 0.0

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        search_depth: str = "basic",
    ) -> list[SearchHit]:
        limit = min(max(1, int(max_results)), 20)
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": str(limit),
            "format": "json",
            "utf8": "1",
        }
        headers = {
            "Accept": "application/json",
            "Accept-Encoding": "identity",
            "User-Agent": build_default_user_agent(),
        }
        try:
            async with self._client.stream(
                "GET",
                self._api_url,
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
            raise SearchProviderError(f"Wikipedia search failed: {type(exc).__name__}") from exc

        query_obj = data.get("query") if isinstance(data, dict) else None
        results = query_obj.get("search") if isinstance(query_obj, dict) else None
        if not isinstance(results, list):
            return []

        hits: list[SearchHit] = []
        for idx, item in enumerate(results, start=1):
            if not isinstance(item, dict):
                continue
            raw_title = str(item.get("title") or "").strip()
            if not raw_title:
                continue
            slug = quote(raw_title.replace(" ", "_"), safe=":/()")
            raw_url = f"https://en.wikipedia.org/wiki/{slug}"
            canon = canonicalize_url(raw_url)
            if canon is None:
                continue
            _, display_url, domain = canon
            snippet = strip_html_and_unescape(str(item.get("snippet") or ""))[:500]
            score = round(max(0.25, 0.90 - (idx - 1) * 0.08), 4)
            ts = item.get("timestamp")
            hits.append(
                SearchHit(
                    title=raw_title,
                    url=display_url,
                    snippet=snippet,
                    provider=self.name,
                    score=score,
                    rank=idx,
                    published_at=str(ts) if isinstance(ts, str) and ts else None,
                    domain=domain,
                )
            )
            if len(hits) >= limit:
                break
        return hits

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
