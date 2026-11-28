"""Core search provider protocol, immutable hit DTOs, and URL/HTML utilities."""

from __future__ import annotations

import html
import math
import re
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from research_backend.http_bounds import BoundedHttpBodyError, read_bounded_response_bytes

DEFAULT_MAX_SEARCH_JSON_BYTES = 1_500_000

_HTML_TAG_RE = re.compile(r"<[^<>]{1,512}>")
_MULTI_SLASH_RE = re.compile(r"/{2,}")

_TRACKING_PARAMS: frozenset[str] = frozenset(
    {
        "fbclid",
        "gclid",
        "dclid",
        "gbraid",
        "wbraid",
        "msclkid",
        "mc_cid",
        "mc_eid",
        "ref",
        "ref_src",
        "yclid",
        "_hsenc",
        "_hsmi",
        "igshid",
    }
)


class SearchProviderError(RuntimeError):
    """Raised when an individual search provider request fails or returns invalid data."""


@dataclass(frozen=True, slots=True)
class SearchHit:
    """Single normalized result returned by a search provider."""

    title: str
    url: str
    snippet: str
    provider: str
    score: float
    rank: int
    published_at: str | None = None
    domain: str = ""


@dataclass(frozen=True, slots=True)
class SearchExecutionStats:
    """Per-provider execution & billing telemetry for one composite search call."""

    provider_name: str
    pricing_key: str
    queries_attempted: int
    succeeded_queries: int
    failed_queries: int
    cost_per_query_usd: float


@dataclass(frozen=True, slots=True)
class CompositeSearchResult:
    """Aggregated result from ``CompositeSearchProvider.search``."""

    hits: tuple[SearchHit, ...]
    search_status: Literal["ok", "degraded", "skipped"]
    providers_used: tuple[str, ...]
    provider_stats: tuple[SearchExecutionStats, ...]
    total_queries_executed: int
    search_ms: float
    errors: tuple[str, ...] = ()

    @property
    def results(self) -> tuple[SearchHit, ...]:
        """Read-only alias for ``hits``."""
        return self.hits


@runtime_checkable
class SearchProvider(Protocol):
    """Pluggable async web search provider protocol."""

    @property
    def name(self) -> str: ...

    @property
    def cost_per_query_usd(self) -> float: ...

    @property
    def is_available(self) -> bool: ...

    def pricing_key_for_depth(self, search_depth: str) -> str: ...

    def cost_for_depth(self, search_depth: str) -> float: ...

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        search_depth: str = "basic",
    ) -> list[SearchHit]: ...

    async def aclose(self) -> None: ...


def clamp_score(value: object, *, default: float = 0.5) -> float:
    """Clamp numeric score into ``[0.0, 1.0]`` with safe non-finite fallback."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    numeric = float(value)
    if not math.isfinite(numeric):
        return default
    return min(1.0, max(0.0, numeric))


def strip_html_and_unescape(text: str) -> str:
    """Linear-time HTML tag stripping + entity unescaping + whitespace collapsing."""
    if not text:
        return ""
    without_tags = _HTML_TAG_RE.sub(" ", text)
    unescaped = html.unescape(without_tags)
    return " ".join(unescaped.split())


def canonicalize_url(raw_url: str) -> tuple[str, str, str] | None:
    """Validate and canonicalize an ``http(s)`` URL for deterministic deduplication.

    Returns ``(canonical_key, display_url, domain)`` or ``None`` if invalid or
    non-``http(s)``. Strips fragments, default ports, tracking query parameters
    (``utm_*``, ``fbclid``, ``gclid``, etc.), and duplicate path slashes.
    """
    if not isinstance(raw_url, str):
        return None
    cleaned = raw_url.strip()
    if not cleaned or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        return None
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return None

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        return None

    hostname = parsed.hostname
    if not hostname:
        return None
    host_lower = hostname.lower().rstrip(".")
    if not host_lower:
        return None

    try:
        port = parsed.port
    except ValueError:
        return None
    if port is not None and not (1 <= port <= 65535):
        return None

    is_default_port = (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    host_display = f"[{host_lower}]" if ":" in host_lower else host_lower
    netloc = host_display if (port is None or is_default_port) else f"{host_display}:{port}"

    raw_path = parsed.path or ""
    normalized_path = _MULTI_SLASH_RE.sub("/", raw_path)
    key_path = normalized_path.rstrip("/")
    display_path = normalized_path if normalized_path else "/"
    if len(display_path) > 1 and display_path.endswith("/"):
        display_path = display_path.rstrip("/")

    filtered_params: list[tuple[str, str]] = []
    if parsed.query:
        for key, val in parse_qsl(parsed.query, keep_blank_values=True):
            key_lower = key.lower()
            if key_lower.startswith("utm_") or key_lower in _TRACKING_PARAMS:
                continue
            filtered_params.append((key, val))

    sorted_params = sorted(filtered_params)
    canonical_query = urlencode(sorted_params, doseq=True)
    display_query = urlencode(filtered_params, doseq=True)

    canonical_key = urlunsplit((scheme, netloc, key_path, canonical_query, ""))
    display_url = urlunsplit((scheme, netloc, display_path, display_query, ""))
    domain = host_lower.removeprefix("www.")
    return canonical_key, display_url, domain


async def read_bounded_bytes(resp: httpx.Response, max_bytes: int) -> bytes:
    """Read up to ``max_bytes`` from a streaming ``httpx.Response`` with bounded decompression."""
    try:
        return await read_bounded_response_bytes(resp, max_bytes, truncate=False)
    except BoundedHttpBodyError as exc:
        if exc.reason == "unsupported_content_encoding":
            raise SearchProviderError(
                "Search response used an unsupported Content-Encoding."
            ) from exc
        if exc.reason == "decoding_error":
            raise SearchProviderError("Search response decompression failed.") from exc
        raise SearchProviderError(
            f"Search response exceeded max_bytes limit ({max_bytes})"
        ) from exc


def decode_response_text(raw_bytes: bytes, charset: str | None) -> str:
    """Decode response bytes using ``charset`` with safe UTF-8 fallback on unknown codecs."""
    encoding = charset or "utf-8"
    try:
        return raw_bytes.decode(encoding, errors="replace")
    except LookupError:
        return raw_bytes.decode("utf-8", errors="replace")


def build_default_user_agent() -> str:
    return (
        "mobile-hybrid-ai-router/1.0 "
        "(https://github.com/adrianczuczka/mobile-hybrid-ai-router)"
    )
