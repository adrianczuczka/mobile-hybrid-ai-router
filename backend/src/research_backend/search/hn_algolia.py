"""Hacker News Algolia Search API adapter (free, keyless)."""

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


class HnAlgoliaSearchProvider:
    """Keyless async adapter for Hacker News Algolia ``GET /api/v1/search``."""

    def __init__(
        self,
        *,
        api_url: str = "https://hn.algolia.com/api/v1/search",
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
        return "hn_algolia"

    @property
    def cost_per_query_usd(self) -> float:
        return 0.0

    @property
    def is_available(self) -> bool:
        return True

    def pricing_key_for_depth(self, search_depth: str) -> str:
        return "hn_algolia"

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
            "query": query,
            "hitsPerPage": str(limit),
            "tags": "story",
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
            raise SearchProviderError(f"HN Algolia search failed: {type(exc).__name__}") from exc

        raw_hits = data.get("hits") if isinstance(data, dict) else None
        if not isinstance(raw_hits, list):
            return []

        hits: list[SearchHit] = []
        for idx, item in enumerate(raw_hits, start=1):
            if not isinstance(item, dict):
                continue
            object_id = str(item.get("objectID") or "").strip()
            raw_url = str(item.get("url") or "").strip()
            canon = canonicalize_url(raw_url) if raw_url else None
            if canon is None and object_id:
                canon = canonicalize_url(f"https://news.ycombinator.com/item?id={object_id}")
            if canon is None:
                continue
            _, display_url, domain = canon

            title = strip_html_and_unescape(str(item.get("title") or "")) or domain
            story_text = strip_html_and_unescape(str(item.get("story_text") or ""))
            points = item.get("points")
            comments = item.get("num_comments")
            points_int = points if isinstance(points, int) and not isinstance(points, bool) else 0
            comments_int = (
                comments if isinstance(comments, int) and not isinstance(comments, bool) else 0
            )
            snippet = (
                story_text[:500]
                if story_text
                else f"{title} ({points_int} points, {comments_int} comments on Hacker News)"
            )
            score = round(max(0.25, 0.85 - (idx - 1) * 0.08), 4)
            created_at = item.get("created_at")
            hits.append(
                SearchHit(
                    title=title,
                    url=display_url,
                    snippet=snippet,
                    provider=self.name,
                    score=score,
                    rank=idx,
                    published_at=str(created_at) if isinstance(created_at, str) and created_at else None,
                    domain=domain,
                )
            )
            if len(hits) >= limit:
                break
        return hits

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
