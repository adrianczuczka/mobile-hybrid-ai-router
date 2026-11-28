"""DuckDuckGo Lite HTML search adapter (free, keyless, best-effort short timeout)."""

from __future__ import annotations

from urllib.parse import parse_qs, unquote, urlsplit

import httpx
from bs4 import BeautifulSoup

from research_backend.search.base import (
    SearchHit,
    SearchProviderError,
    build_default_user_agent,
    canonicalize_url,
    read_bounded_bytes,
    strip_html_and_unescape,
)

_MAX_DDG_HTML_BYTES = 1_000_000


def _unwrap_ddg_href(href: str) -> str:
    cleaned = href.strip()
    if cleaned.startswith("//"):
        cleaned = "https:" + cleaned
    parsed = urlsplit(cleaned)
    if parsed.path.startswith("/l/") or "uddg=" in parsed.query:
        params = parse_qs(parsed.query)
        uddg_values = params.get("uddg")
        if uddg_values and uddg_values[0]:
            return unquote(uddg_values[0])
    return cleaned


class DuckDuckGoLiteSearchProvider:
    """Best-effort keyless HTML adapter for ``https://lite.duckduckgo.com/lite/``."""

    def __init__(
        self,
        *,
        api_url: str = "https://lite.duckduckgo.com/lite/",
        timeout_seconds: float = 2.5,
        enabled: bool = True,
        max_bytes: int = _MAX_DDG_HTML_BYTES,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_url = api_url.strip()
        self._timeout_seconds = float(timeout_seconds)
        self._enabled = bool(enabled)
        self._max_bytes = int(max_bytes)
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout_seconds),
            follow_redirects=False,
        )

    @property
    def name(self) -> str:
        return "duckduckgo"

    @property
    def cost_per_query_usd(self) -> float:
        return 0.0

    @property
    def is_available(self) -> bool:
        return self._enabled

    def pricing_key_for_depth(self, search_depth: str) -> str:
        return "duckduckgo"

    def cost_for_depth(self, search_depth: str) -> float:
        return 0.0

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        search_depth: str = "basic",
    ) -> list[SearchHit]:
        if not self._enabled:
            return []
        limit = min(max(1, int(max_results)), 20)
        headers = {
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Encoding": "identity",
            "User-Agent": build_default_user_agent(),
        }
        try:
            async with self._client.stream(
                "GET",
                self._api_url,
                params={"q": query},
                headers=headers,
                timeout=self._timeout_seconds,
            ) as resp:
                resp.raise_for_status()
                raw_bytes = await read_bounded_bytes(resp, self._max_bytes)
        except SearchProviderError:
            raise
        except httpx.HTTPError as exc:
            raise SearchProviderError(f"DuckDuckGo Lite search failed: {type(exc).__name__}") from exc

        html_text = raw_bytes.decode("utf-8", errors="replace")
        soup = BeautifulSoup(html_text, "html.parser")
        links = soup.select("a.result-link")
        snippets = soup.select("td.result-snippet")
        if links:
            pairs = [
                (link, snippets[idx].get_text(" ", strip=True) if idx < len(snippets) else "")
                for idx, link in enumerate(links)
            ]
        else:
            html_links = soup.select("a.result__a")
            orphan_snippets = [
                el
                for el in soup.select(".result__snippet")
                if el.find_parent(class_="result") is None
            ]
            orphan_idx = 0
            pairs = []
            for link in html_links:
                parent_result = link.find_parent(class_="result")
                snip_el = (
                    parent_result.select_one(".result__snippet")
                    if parent_result is not None
                    else None
                )
                if snip_el is not None:
                    raw_snip = snip_el.get_text(" ", strip=True)
                elif parent_result is None and orphan_idx < len(orphan_snippets):
                    raw_snip = orphan_snippets[orphan_idx].get_text(" ", strip=True)
                    orphan_idx += 1
                else:
                    raw_snip = ""
                pairs.append((link, raw_snip))

        hits: list[SearchHit] = []
        for link, raw_snippet in pairs:
            raw_href = str(link.get("href") or "")
            unwrapped = _unwrap_ddg_href(raw_href)
            canon = canonicalize_url(unwrapped)
            if canon is None:
                continue
            _, display_url, domain = canon
            title = strip_html_and_unescape(link.get_text(" ", strip=True)) or domain
            snippet = strip_html_and_unescape(raw_snippet)[:500]
            rank = len(hits) + 1
            score = round(max(0.2, 0.80 - (rank - 1) * 0.08), 4)
            hits.append(
                SearchHit(
                    title=title,
                    url=display_url,
                    snippet=snippet,
                    provider=self.name,
                    score=score,
                    rank=rank,
                    published_at=None,
                    domain=domain,
                )
            )
            if len(hits) >= limit:
                break
        return hits

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
