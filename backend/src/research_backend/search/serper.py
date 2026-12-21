"""Serper Google Search SERP API adapter (organic results + Answer Box + Knowledge Graph)."""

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
    decode_response_text,
    read_bounded_bytes,
    strip_html_and_unescape,
)


class SerperSearchProvider:
    """Async search adapter for Serper Google Search ``POST /search``.

    Surfaces Google's ``answerBox`` and ``knowledgeGraph`` as top-ranked hits
    ahead of ``organic`` web results so small on-device models receive high-signal
    facts without extra scraping hops when Google already extracted the answer.
    """

    def __init__(
        self,
        *,
        api_key: str = "",
        base_url: str = "https://google.serper.dev",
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
        return f"SerperSearchProvider(base_url={self._base_url!r}, available={self.is_available})"

    @property
    def name(self) -> str:
        return "serper"

    @property
    def cost_per_query_usd(self) -> float:
        return 0.001

    @property
    def is_available(self) -> bool:
        return bool(self._api_key)

    def pricing_key_for_depth(self, search_depth: str) -> str:
        return "serper"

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
            raise SearchProviderError("Serper API key is not configured.")
        limit = min(max(1, int(max_results)), 10)
        endpoint = f"{self._base_url}/search"
        headers = {
            "Accept": "application/json",
            "Accept-Encoding": "identity",
            "Content-Type": "application/json",
            "X-API-KEY": self._api_key,
            "User-Agent": build_default_user_agent(),
        }
        payload = {"q": query, "num": limit}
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
            raise SearchProviderError(f"Serper search request failed: {type(exc).__name__}") from exc

        if not isinstance(data, dict):
            return []

        hits: list[SearchHit] = []
        seen_keys: set[str] = set()

        def _append_hit(
            *,
            raw_url: str,
            title: str,
            snippet: str,
            score: float,
            published_at: str | None = None,
        ) -> None:
            if len(hits) >= limit:
                return
            clean_snippet = strip_html_and_unescape(snippet)[:600]
            if not clean_snippet:
                return
            canon = canonicalize_url(raw_url)
            if canon is None:
                return
            canon_key, display_url, domain = canon
            if canon_key in seen_keys:
                return
            seen_keys.add(canon_key)
            clean_title = strip_html_and_unescape(title) or domain
            hits.append(
                SearchHit(
                    title=clean_title,
                    url=display_url,
                    snippet=clean_snippet,
                    provider=self.name,
                    score=score,
                    rank=len(hits) + 1,
                    published_at=published_at,
                    domain=domain,
                )
            )

        # 1. Google Answer Box (highest signal for version numbers, rates, facts)
        answer_box = data.get("answerBox")
        if isinstance(answer_box, dict):
            ab_parts: list[str] = []
            for key in ("answer", "snippet"):
                val = answer_box.get(key)
                if isinstance(val, str) and val.strip():
                    ab_parts.append(val.strip())
            highlights = answer_box.get("snippetHighlighted")
            if isinstance(highlights, list) and not ab_parts:
                ab_parts.extend(str(h).strip() for h in highlights if str(h).strip())
            ab_url = str(answer_box.get("link") or answer_box.get("url") or "")
            ab_title = str(answer_box.get("title") or query)
            if ab_parts and ab_url:
                _append_hit(
                    raw_url=ab_url,
                    title=ab_title,
                    snippet=" – ".join(dict.fromkeys(ab_parts)),
                    score=1.0,
                )

        # 2. Google Knowledge Graph (entities, official sites, release metadata)
        kg = data.get("knowledgeGraph")
        if isinstance(kg, dict):
            kg_url = str(kg.get("descriptionLink") or kg.get("website") or "")
            kg_title = str(kg.get("title") or "")
            kg_parts: list[str] = []
            kg_desc = kg.get("description")
            if isinstance(kg_desc, str) and kg_desc.strip():
                kg_parts.append(kg_desc.strip())
            attrs = kg.get("attributes")
            if isinstance(attrs, dict):
                for attr_k, attr_v in list(attrs.items())[:5]:
                    if isinstance(attr_v, str) and attr_v.strip():
                        kg_parts.append(f"{attr_k}: {attr_v.strip()}")
            if kg_parts and kg_url:
                _append_hit(
                    raw_url=kg_url,
                    title=kg_title or query,
                    snippet="; ".join(kg_parts),
                    score=0.96,
                )

        # 3. Organic Google Search results
        organic: Any = data.get("organic")
        if isinstance(organic, list):
            for idx, item in enumerate(organic, start=1):
                if len(hits) >= limit:
                    break
                if not isinstance(item, dict):
                    continue
                raw_url = str(item.get("link") or item.get("url") or "")
                title = str(item.get("title") or "")
                snippet = str(item.get("snippet") or "")
                date_val = item.get("date")
                published = str(date_val).strip() if isinstance(date_val, str) and date_val.strip() else None
                score = round(max(0.25, 0.94 - (idx - 1) * 0.08), 4)
                _append_hit(
                    raw_url=raw_url,
                    title=title,
                    snippet=snippet,
                    score=score,
                    published_at=published,
                )

        return hits

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
