"""arXiv Atom Search API adapter (free, keyless, XML-bomb hardened)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import xml.parsers.expat as expat

import httpx

from research_backend.search.base import (
    SearchHit,
    SearchProviderError,
    build_default_user_agent,
    canonicalize_url,
    read_bounded_bytes,
)

_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
_LUCENE_SPECIAL_RE = re.compile(r'[:()\[\]{}"\\+*?^~!&|]+')
_MAX_ARXIV_XML_BYTES = 1_500_000


def _forbid_xml_dtd_or_entity(*_args: object, **_kwargs: object) -> int:
    raise SearchProviderError(
        "Rejected unsafe XML payload containing DOCTYPE or ENTITY declaration."
    )


def _parse_arxiv_xml_safe(raw_bytes: bytes) -> ET.Element:
    """Reject DTD/ENTITY declarations across ALL XML encodings before ElementTree parsing."""
    validator = expat.ParserCreate()
    validator.StartDoctypeDeclHandler = _forbid_xml_dtd_or_entity
    validator.EntityDeclHandler = _forbid_xml_dtd_or_entity
    validator.UnparsedEntityDeclHandler = _forbid_xml_dtd_or_entity
    validator.NotationDeclHandler = _forbid_xml_dtd_or_entity
    validator.ExternalEntityRefHandler = _forbid_xml_dtd_or_entity
    try:
        validator.Parse(raw_bytes, True)
    except SearchProviderError:
        raise
    except expat.ExpatError as exc:
        raise SearchProviderError(f"Invalid arXiv Atom XML: {exc}") from exc

    try:
        return ET.fromstring(raw_bytes)
    except ET.ParseError as exc:
        raise SearchProviderError(f"Invalid arXiv Atom XML: {exc}") from exc


def _sanitize_arxiv_query(query: str) -> str:
    cleaned = _LUCENE_SPECIAL_RE.sub(" ", query)
    return " ".join(cleaned.split())


def _upgrade_arxiv_https(url: str) -> str:
    if url.startswith("http://arxiv.org/"):
        return "https://arxiv.org/" + url[len("http://arxiv.org/") :]
    return url


class ArxivSearchProvider:
    """Keyless async adapter for arXiv Atom API with explicit DOCTYPE/ENTITY defense."""

    def __init__(
        self,
        *,
        api_url: str = "https://export.arxiv.org/api/query",
        timeout_seconds: float = 6.0,
        max_bytes: int = _MAX_ARXIV_XML_BYTES,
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
        return "arxiv"

    @property
    def cost_per_query_usd(self) -> float:
        return 0.0

    @property
    def is_available(self) -> bool:
        return True

    def pricing_key_for_depth(self, search_depth: str) -> str:
        return "arxiv"

    def cost_for_depth(self, search_depth: str) -> float:
        return 0.0

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        search_depth: str = "basic",
    ) -> list[SearchHit]:
        sanitized = _sanitize_arxiv_query(query)
        if not sanitized:
            return []
        limit = min(max(1, int(max_results)), 20)
        params = {
            "search_query": f"all:{sanitized}",
            "start": "0",
            "max_results": str(limit),
        }
        headers = {
            "Accept": "application/atom+xml, application/xml, text/xml",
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
                raw_bytes = await read_bounded_bytes(resp, self._max_bytes)
        except SearchProviderError:
            raise
        except httpx.HTTPError as exc:
            raise SearchProviderError(f"arXiv search failed: {type(exc).__name__}") from exc

        root = _parse_arxiv_xml_safe(raw_bytes)

        hits: list[SearchHit] = []
        for idx, entry in enumerate(root.findall("atom:entry", _ATOM_NS), start=1):
            raw_id = (entry.findtext("atom:id", default="", namespaces=_ATOM_NS) or "").strip()
            if "arxiv.org/api/errors" in raw_id:
                continue

            alt_url = ""
            for link in entry.findall("atom:link", _ATOM_NS):
                if link.attrib.get("rel") == "alternate" and link.attrib.get("href"):
                    alt_url = link.attrib["href"].strip()
                    break

            candidate_url = _upgrade_arxiv_https(alt_url or raw_id)
            canon = canonicalize_url(candidate_url)
            if canon is None:
                continue
            _, display_url, domain = canon

            raw_title = entry.findtext("atom:title", default="", namespaces=_ATOM_NS) or ""
            title = " ".join(raw_title.split()) or domain
            raw_summary = entry.findtext("atom:summary", default="", namespaces=_ATOM_NS) or ""
            snippet = " ".join(raw_summary.split())[:500]
            published = (
                entry.findtext("atom:published", default="", namespaces=_ATOM_NS) or ""
            ).strip()
            score = round(max(0.25, 0.88 - (idx - 1) * 0.08), 4)
            hits.append(
                SearchHit(
                    title=title,
                    url=display_url,
                    snippet=snippet,
                    provider=self.name,
                    score=score,
                    rank=idx,
                    published_at=published or None,
                    domain=domain,
                )
            )
            if len(hits) >= limit:
                break
        return hits

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
