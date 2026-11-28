"""SSRF-hardened async web page fetcher with zero-TOCTOU DNS pinning.

Security controls enforced on every initial URL and every redirect hop:
1. Dual URL parsing (``httpx.URL`` + ``urllib.parse.urlsplit``) to eliminate
   IDNA / port / backslash / userinfo parser differentials.
2. Strict ``http``/``https`` scheme allowlist, ``1 <= port <= 65535``, no
   userinfo (``@``), no backslashes, no control chars, no IPv6 zone IDs (``%``).
3. Reserved hostname blocklist (``localhost``, ``*.local``, ``*.internal``,
   cloud metadata hostnames) and obfuscated IPv4 rejection via ``socket.inet_aton``.
4. Exhaustive IPv4/IPv6 blocklists defeating all Python 3.12 ``is_global == True``
   edge cases (multicast ``224.0.0.0/4`` & ``ff00::/8``, site-local ``fec0::/10``,
   IPv4-compatible ``::/96``, SIIT ``::ffff:0:0:0/96``, IPv4-mapped ``::ffff:0:0/96``,
   NAT64 ``64:ff9b::/96`` & ``64:ff9b:1::/48``, CGNAT/Alibaba ``100.64.0.0/10``,
   link-local/metadata ``169.254.0.0/16`` & ``fe80::/10``, AWS IMDSv2 ``fd00:ec2::254``).
5. ALL-IPs DNS invariant: if ANY resolved A/AAAA record is unsafe, the request
   is rejected immediately.
6. Zero-TOCTOU DNS-rebinding defense: ``SsrfSafeNetworkBackend`` dials the
   exact validated IP literal pinned in a per-hop ``ContextVar`` while
   preserving HTTPS SNI, X.509 certificate hostname validation, and ``Host``
   headers, with ``trust_env=False`` and ``max_keepalive_connections=0``.
7. Manual redirect loop (``follow_redirects=False``, max 5 hops, canonical cycle check,
   cumulative wall-clock deadline), Content-Type allowlist checked before reading
   body, ``Accept-Encoding: identity`` + bounded ``aiter_raw`` / incremental
   ``zlib.decompressobj`` capped at ``1_500_000`` wire & decoded bytes, concurrency
   bounded by ``asyncio.Semaphore``, and non-blocking extraction via
   ``asyncio.to_thread`` (``trafilatura`` + ``BeautifulSoup`` fallback).
"""

from __future__ import annotations

import asyncio
import contextvars
import ipaddress
import socket
import time
import zlib
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urljoin, urlsplit

import httpcore
import httpx
import trafilatura
from bs4 import BeautifulSoup

from research_backend.search.base import build_default_user_agent

DEFAULT_FETCH_TIMEOUT_S = 6.0
DEFAULT_FETCH_MAX_BYTES = 1_500_000
DEFAULT_FETCH_MAX_REDIRECTS = 5
DEFAULT_FETCH_MAX_CONCURRENCY = 4
DEFAULT_FETCH_MAX_EXTRACT_CHARS = 4_000
MAX_URL_LENGTH = 4_096

_ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})
_REDIRECT_STATUS_CODES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_ALLOWED_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "text/html",
        "text/plain",
        "application/xhtml+xml",
        "application/xml",
        "text/xml",
    }
)

_BLOCKED_HOSTNAMES: frozenset[str] = frozenset(
    {
        "localhost",
        "ip6-localhost",
        "ip6-loopback",
        "metadata",
        "metadata.goog",
        "metadata.google.internal",
        "instance-data",
    }
)
_BLOCKED_HOST_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".local",
    ".internal",
    ".arpa",
    ".home.arpa",
)

_BLOCKED_IPV4_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.IPv4Network("0.0.0.0/8"),
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("100.64.0.0/10"),  # RFC 6598 CGNAT + Alibaba metadata 100.100.100.200
    ipaddress.IPv4Network("127.0.0.0/8"),
    ipaddress.IPv4Network("169.254.0.0/16"),  # Link-local + AWS/GCP/Azure metadata
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.0.0.0/24"),
    ipaddress.IPv4Network("192.0.2.0/24"),
    ipaddress.IPv4Network("192.168.0.0/16"),
    ipaddress.IPv4Network("198.18.0.0/15"),
    ipaddress.IPv4Network("198.51.100.0/24"),
    ipaddress.IPv4Network("203.0.113.0/24"),
    ipaddress.IPv4Network("224.0.0.0/4"),  # Multicast (is_global == True trap in Py3.12)
    ipaddress.IPv4Network("240.0.0.0/4"),  # Reserved + 255.255.255.255 broadcast
)

_NAT64_WKP = ipaddress.IPv6Network("64:ff9b::/96")
_NAT64_LOCAL = ipaddress.IPv6Network("64:ff9b:1::/48")

_BLOCKED_IPV6_NETWORKS: tuple[ipaddress.IPv6Network, ...] = (
    ipaddress.IPv6Network("::/128"),
    ipaddress.IPv6Network("::1/128"),
    ipaddress.IPv6Network("::/96"),  # Deprecated IPv4-compatible (is_global == True trap)
    ipaddress.IPv6Network("::ffff:0:0/96"),  # IPv4-mapped IPv6
    ipaddress.IPv6Network("::ffff:0:0:0/96"),  # SIIT IPv4-translated (is_global == True trap)
    _NAT64_WKP,  # NAT64 Well-Known Prefix (is_global == True trap)
    _NAT64_LOCAL,  # NAT64 Local-Use Prefix
    ipaddress.IPv6Network("100::/64"),
    ipaddress.IPv6Network("2001::/32"),  # Teredo
    ipaddress.IPv6Network("2001:10::/28"),
    ipaddress.IPv6Network("2001:20::/28"),
    ipaddress.IPv6Network("2001:db8::/32"),
    ipaddress.IPv6Network("2002::/16"),  # 6to4
    ipaddress.IPv6Network("fc00::/7"),  # ULA private (includes AWS IMDSv2 fd00:ec2::254)
    ipaddress.IPv6Network("fe80::/10"),  # Link-local
    ipaddress.IPv6Network("fec0::/10"),  # Deprecated site-local (is_global == True trap)
    ipaddress.IPv6Network("ff00::/8"),  # Multicast (is_global == True trap)
)

# Per-hop pinned IP mapping: (hostname_lower, port) -> validated IP literals
_PINNED_TARGETS: contextvars.ContextVar[dict[tuple[str, int], tuple[str, ...]] | None] = (
    contextvars.ContextVar("_PINNED_TARGETS", default=None)
)


class SsrfBlockedError(ValueError):
    """Raised when a URL, hostname, IP literal, DNS record, or redirect target violates SSRF policy."""

    def __init__(self, url: str, reason: str, *, resolved_ip: str | None = None) -> None:
        detail = f"SSRF blocked ({reason}) for {url!r}"
        if resolved_ip:
            detail += f" [ip={resolved_ip}]"
        super().__init__(detail)
        self.url = url
        self.reason = reason
        self.resolved_ip = resolved_ip


class DnsResolutionError(OSError):
    """Raised when DNS resolution fails transiently or returns no records (fail-closed, non-SSRF)."""

    def __init__(self, url: str, reason: str) -> None:
        super().__init__(f"DNS resolution failed ({reason}) for {url!r}")
        self.url = url
        self.reason = reason


@dataclass(frozen=True, slots=True)
class ValidatedUrl:
    """Syntactically validated ``http(s)`` URL prior to DNS resolution."""

    normalized_url: str
    scheme: str
    host: str
    port: int
    is_ip_literal: bool


@dataclass(frozen=True, slots=True)
class ResolvedTarget:
    """Validated URL paired with its verified public IP addresses."""

    url: ValidatedUrl
    ips: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FetchedPage:
    """Result of fetching and extracting readable text from a web page."""

    url: str
    final_url: str
    ok: bool
    status_code: int | None = None
    content_type: str | None = None
    title: str | None = None
    text: str = ""
    bytes_read: int = 0
    truncated: bool = False
    redirects: int = 0
    ssrf_blocked: bool = False
    error: str | None = None


@runtime_checkable
class DnsResolver(Protocol):
    """Injectable async DNS resolver for offline SSRF & DNS-rebinding tests."""

    async def resolve(self, host: str, port: int) -> Sequence[str]: ...


class SystemDnsResolver:
    """Production DNS resolver delegating to ``loop.getaddrinfo``."""

    async def resolve(self, host: str, port: int) -> Sequence[str]:
        loop = asyncio.get_running_loop()
        infos = await loop.getaddrinfo(
            host,
            port,
            family=socket.AF_UNSPEC,
            type=socket.SOCK_STREAM,
        )
        ips: list[str] = []
        seen: set[str] = set()
        for info in infos:
            sockaddr = info[4]
            if not sockaddr:
                continue
            ip_str = str(sockaddr[0])
            if ip_str and ip_str not in seen:
                seen.add(ip_str)
                ips.append(ip_str)
        return tuple(ips)


class _CallableDnsResolver:
    def __init__(self, fn: Callable[[str, int], Awaitable[Sequence[str]]]) -> None:
        self._fn = fn

    async def resolve(self, host: str, port: int) -> Sequence[str]:
        return await self._fn(host, port)


def _coerce_resolver(
    dns_resolver: DnsResolver | Callable[[str, int], Awaitable[Sequence[str]]] | None,
) -> DnsResolver:
    if dns_resolver is None:
        return SystemDnsResolver()
    if isinstance(dns_resolver, DnsResolver):
        return dns_resolver
    return _CallableDnsResolver(dns_resolver)


def _validate_ipv4(ip: ipaddress.IPv4Address, *, url: str) -> None:
    if (
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
        or any(ip in net for net in _BLOCKED_IPV4_NETWORKS)
    ):
        raise SsrfBlockedError(url, "blocked_ipv4_address", resolved_ip=str(ip))


def _validate_ipv6(ip: ipaddress.IPv6Address, *, url: str) -> None:
    if ip.ipv4_mapped is not None:
        _validate_ipv4(ip.ipv4_mapped, url=url)
        raise SsrfBlockedError(url, "blocked_ipv4_mapped_ipv6", resolved_ip=str(ip))
    if ip.sixtofour is not None:
        _validate_ipv4(ip.sixtofour, url=url)
        raise SsrfBlockedError(url, "blocked_6to4_address", resolved_ip=str(ip))
    if ip.teredo is not None:
        server_ip, client_ip = ip.teredo
        _validate_ipv4(server_ip, url=url)
        _validate_ipv4(client_ip, url=url)
        raise SsrfBlockedError(url, "blocked_teredo_address", resolved_ip=str(ip))
    if ip in _NAT64_WKP or ip in _NAT64_LOCAL:
        embedded = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        _validate_ipv4(embedded, url=url)
        raise SsrfBlockedError(url, "blocked_nat64_address", resolved_ip=str(ip))
    if (
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_site_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
        or any(ip in net for net in _BLOCKED_IPV6_NETWORKS)
    ):
        raise SsrfBlockedError(url, "blocked_ipv6_address", resolved_ip=str(ip))


def validate_ip_address(ip_str: str, *, url: str = "") -> str:
    """Validate that ``ip_str`` is a safe, globally routable public IP address."""
    if not isinstance(ip_str, str) or not ip_str.strip():
        raise SsrfBlockedError(url or str(ip_str), "invalid_ip_address")
    cleaned = ip_str.strip()
    if "%" in cleaned:
        raise SsrfBlockedError(url or cleaned, "ipv6_zone_id_forbidden", resolved_ip=cleaned)
    try:
        ip_obj = ipaddress.ip_address(cleaned)
    except ValueError as exc:
        raise SsrfBlockedError(url or cleaned, "invalid_ip_address", resolved_ip=cleaned) from exc

    if isinstance(ip_obj, ipaddress.IPv4Address):
        _validate_ipv4(ip_obj, url=url or cleaned)
    else:
        _validate_ipv6(ip_obj, url=url or cleaned)
    return str(ip_obj)


def validate_url_syntax(url: str) -> ValidatedUrl:
    """Strictly validate URL syntax against parser differentials and obfuscated IP tricks."""
    if not isinstance(url, str) or not url or len(url) > MAX_URL_LENGTH:
        raise SsrfBlockedError(str(url)[:128], "invalid_url_length")
    if url != url.strip():
        raise SsrfBlockedError(url, "whitespace_in_url_edges")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        raise SsrfBlockedError(url, "control_chars_in_url")

    try:
        parsed_httpx = httpx.URL(url)
        parsed_split = urlsplit(url)
    except (httpx.InvalidURL, ValueError) as exc:
        raise SsrfBlockedError(url, "malformed_url") from exc

    if "\\" in parsed_split.netloc:
        raise SsrfBlockedError(url, "backslash_in_authority")

    scheme = parsed_httpx.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES or scheme != parsed_split.scheme.lower():
        raise SsrfBlockedError(url, f"disallowed_scheme:{scheme or 'none'}")

    if (
        parsed_httpx.username
        or parsed_httpx.password
        or parsed_split.username is not None
        or parsed_split.password is not None
        or "@" in parsed_split.netloc
    ):
        raise SsrfBlockedError(url, "userinfo_forbidden")

    try:
        split_port = parsed_split.port
    except ValueError as exc:
        raise SsrfBlockedError(url, "invalid_port") from exc

    httpx_port = parsed_httpx.port
    if split_port is not None and not (1 <= int(split_port) <= 65535):
        raise SsrfBlockedError(url, "port_out_of_range")
    if httpx_port is not None and not (1 <= int(httpx_port) <= 65535):
        raise SsrfBlockedError(url, "port_out_of_range")

    default_port = 443 if scheme == "https" else 80
    effective_split_port = default_port if split_port is None else int(split_port)
    effective_httpx_port = default_port if httpx_port is None else int(httpx_port)
    if effective_split_port != effective_httpx_port:
        raise SsrfBlockedError(url, "port_parser_differential")

    effective_port = effective_httpx_port
    if not (1 <= effective_port <= 65535):
        raise SsrfBlockedError(url, "port_out_of_range")

    unicode_host = parsed_httpx.host
    raw_host_bytes = parsed_httpx.raw_host
    if not unicode_host or not raw_host_bytes:
        raise SsrfBlockedError(url, "missing_host")
    try:
        ascii_host = raw_host_bytes.decode("ascii").lower()
    except UnicodeDecodeError as exc:
        raise SsrfBlockedError(url, "non_ascii_raw_host") from exc

    if "%" in parsed_split.netloc:
        raise SsrfBlockedError(url, "unsafe_host_characters")

    host_candidates = (unicode_host, ascii_host)
    for candidate_host in host_candidates:
        if (
            not candidate_host
            or "%" in candidate_host
            or any(ch in candidate_host for ch in ("/", "\\", "@", " ", "\t"))
            or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in candidate_host)
        ):
            raise SsrfBlockedError(url, "unsafe_host_characters")

        canonical_host = candidate_host.rstrip(".").lower()
        if not canonical_host:
            raise SsrfBlockedError(url, "empty_canonical_host")

        if canonical_host in _BLOCKED_HOSTNAMES or any(
            canonical_host.endswith(suffix) for suffix in _BLOCKED_HOST_SUFFIXES
        ):
            raise SsrfBlockedError(url, "blocked_reserved_hostname")

    # Direct IP literal check (standard IPv4 / IPv6) on both Unicode and ASCII forms
    is_ip_literal = False
    for candidate_host in host_candidates:
        try:
            ipaddress.ip_address(candidate_host)
        except ValueError:
            continue
        else:
            validate_ip_address(candidate_host, url=url)
            is_ip_literal = True

    # Obfuscated IPv4 literal check (decimal 2130706433, hex 0x7f000001, octal 0177.0.0.1, shorthand 127.1, 0)
    if not is_ip_literal:
        for candidate_host in host_candidates:
            canonical_host = candidate_host.rstrip(".").lower()
            if ":" in canonical_host:
                continue
            try:
                packed = socket.inet_aton(canonical_host)
            except OSError:
                packed = None
            if packed is not None:
                ipv4 = ipaddress.IPv4Address(packed)
                validate_ip_address(str(ipv4), url=url)
                if str(ipv4) != candidate_host.lower():
                    raise SsrfBlockedError(
                        url,
                        "obfuscated_ipv4_literal",
                        resolved_ip=str(ipv4),
                    )
                is_ip_literal = True

    # Strip fragment and serialize clean normalized URL (canonical ASCII punycode host)
    normalized = str(parsed_httpx.copy_with(fragment=None))
    return ValidatedUrl(
        normalized_url=normalized,
        scheme=scheme,
        host=ascii_host,
        port=effective_port,
        is_ip_literal=is_ip_literal,
    )


async def validate_url_and_resolve(
    url: str,
    *,
    dns_resolver: DnsResolver | Callable[[str, int], Awaitable[Sequence[str]]] | None = None,
    timeout_s: float = 3.0,
) -> ResolvedTarget:
    """Validate URL syntax, resolve DNS, and enforce that EVERY returned IP is safe."""
    validated = validate_url_syntax(url)
    if validated.is_ip_literal:
        safe_ip = validate_ip_address(validated.host, url=validated.normalized_url)
        return ResolvedTarget(url=validated, ips=(safe_ip,))

    resolver = _coerce_resolver(dns_resolver)
    try:
        raw_ips = await asyncio.wait_for(
            resolver.resolve(validated.host, validated.port),
            timeout=max(0.1, float(timeout_s)),
        )
    except DnsResolutionError:
        raise
    except TimeoutError as exc:
        raise DnsResolutionError(validated.normalized_url, "dns_timeout") from exc
    except OSError as exc:
        raise DnsResolutionError(
            validated.normalized_url,
            f"dns_resolution_failed:{type(exc).__name__}",
        ) from exc

    if not raw_ips:
        raise DnsResolutionError(validated.normalized_url, "dns_empty_result")

    safe_ips: list[str] = []
    seen: set[str] = set()
    for candidate_ip in raw_ips:
        # Reject if EVEN ONE resolved record is private/loopback/link-local/etc.
        validated_ip = validate_ip_address(candidate_ip, url=validated.normalized_url)
        if validated_ip not in seen:
            seen.add(validated_ip)
            safe_ips.append(validated_ip)

    if not safe_ips:
        raise DnsResolutionError(validated.normalized_url, "dns_empty_result")
    return ResolvedTarget(url=validated, ips=tuple(safe_ips))


class SsrfSafeNetworkBackend(httpcore.AsyncNetworkBackend):
    """``httpcore.AsyncNetworkBackend`` that dials pinned validated IP literals only.

    Eliminates DNS-rebinding TOCTOU windows while letting ``httpcore`` perform
    TLS handshake with the original ``server_hostname`` (SNI + cert verification)
    and send the original ``Host`` header.
    """

    def __init__(
        self,
        *,
        dns_resolver: DnsResolver | Callable[[str, int], Awaitable[Sequence[str]]] | None = None,
        inner_backend: httpcore.AsyncNetworkBackend | None = None,
    ) -> None:
        self._dns_resolver = _coerce_resolver(dns_resolver)
        self._inner = inner_backend or httpcore.AnyIOBackend()

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        key = (host.lower(), int(port))
        pinned_map = _PINNED_TARGETS.get()
        pinned_ips = pinned_map.get(key) if pinned_map is not None else None

        if pinned_ips:
            # Re-validate pinned IPs (pure-Python, zero second DNS lookup!)
            validated_ips = tuple(
                validate_ip_address(ip_str, url=f"tcp://{host}:{port}") for ip_str in pinned_ips
            )
        else:
            # Defense-in-depth if transport is ever called outside SafePageFetcher loop
            target_desc = f"tcp://{host}:{port}"
            try:
                ipaddress.ip_address(host)
            except ValueError:
                canonical_host = host.rstrip(".").lower()
                if (
                    not canonical_host
                    or canonical_host in _BLOCKED_HOSTNAMES
                    or any(canonical_host.endswith(suffix) for suffix in _BLOCKED_HOST_SUFFIXES)
                ):
                    raise SsrfBlockedError(target_desc, "blocked_reserved_hostname") from None
                if ":" not in canonical_host:
                    try:
                        packed = socket.inet_aton(canonical_host)
                    except OSError:
                        packed = None
                    if packed is not None:
                        ipv4 = ipaddress.IPv4Address(packed)
                        validate_ip_address(str(ipv4), url=target_desc)
                        if str(ipv4) != host.lower():
                            raise SsrfBlockedError(
                                target_desc,
                                "obfuscated_ipv4_literal",
                                resolved_ip=str(ipv4),
                            ) from None
                try:
                    if timeout is not None:
                        raw_ips = await asyncio.wait_for(
                            self._dns_resolver.resolve(host, int(port)),
                            timeout=max(0.1, float(timeout)),
                        )
                    else:
                        raw_ips = await self._dns_resolver.resolve(host, int(port))
                except DnsResolutionError:
                    raise
                except TimeoutError as exc:
                    raise DnsResolutionError(target_desc, "dns_timeout") from exc
                except OSError as exc:
                    raise DnsResolutionError(
                        target_desc,
                        f"dns_resolution_failed:{type(exc).__name__}",
                    ) from exc
                if not raw_ips:
                    raise DnsResolutionError(target_desc, "dns_empty_result") from None
                validated_ips = tuple(
                    validate_ip_address(ip_str, url=target_desc) for ip_str in raw_ips
                )
                if not validated_ips:
                    raise DnsResolutionError(target_desc, "dns_empty_result") from None
            else:
                validated_ips = (validate_ip_address(host, url=target_desc),)

        last_exc: Exception | None = None
        for ip_literal in validated_ips:
            try:
                return await self._inner.connect_tcp(
                    host=ip_literal,
                    port=port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except (SsrfBlockedError, DnsResolutionError):
                raise
            except (httpcore.ConnectError, httpcore.ConnectTimeout, OSError) as exc:
                last_exc = exc
                continue

        assert last_exc is not None
        raise last_exc

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        raise SsrfBlockedError(f"unix://{path}", "unix_socket_forbidden")

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


class SsrfSafeAsyncTransport(httpx.AsyncHTTPTransport):
    """``httpx.AsyncHTTPTransport`` backed by ``SsrfSafeNetworkBackend`` with no keep-alive."""

    def __init__(
        self,
        *,
        dns_resolver: DnsResolver | Callable[[str, int], Awaitable[Sequence[str]]] | None = None,
        verify: bool = True,
        max_connections: int = 16,
    ) -> None:
        limits = httpx.Limits(max_connections=max_connections, max_keepalive_connections=0)
        super().__init__(
            verify=verify,
            trust_env=False,
            http1=True,
            http2=False,
            limits=limits,
            retries=0,
        )
        ssl_context = httpx.create_ssl_context(verify=verify, trust_env=False)
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=ssl_context,
            max_connections=max_connections,
            max_keepalive_connections=0,
            http1=True,
            http2=False,
            retries=0,
            network_backend=SsrfSafeNetworkBackend(dns_resolver=dns_resolver),
        )


def _truncate_word_boundary(text: str, max_chars: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    sliced = cleaned[:max_chars]
    last_space = sliced.rfind(" ")
    if last_space > max_chars // 2:
        return sliced[:last_space].rstrip()
    return sliced.rstrip()


def _extract_text_sync(
    raw_bytes: bytes,
    *,
    content_type: str,
    charset: str | None,
    final_url: str,
    max_extract_chars: int,
) -> tuple[str | None, str]:
    encoding = charset or "utf-8"
    try:
        decoded = raw_bytes.decode(encoding, errors="replace")
    except LookupError:
        decoded = raw_bytes.decode("utf-8", errors="replace")
    decoded = decoded.replace("\x00", "")

    if content_type == "text/plain":
        return None, _truncate_word_boundary(decoded, max_extract_chars)

    extracted_title: str | None = None
    extracted_text = ""

    # Primary extractor: trafilatura
    try:
        trafi_out = trafilatura.extract(
            decoded,
            url=final_url,
            include_comments=False,
            include_tables=True,
            favor_precision=True,
        )
        if isinstance(trafi_out, str) and len(trafi_out.strip()) >= 40:
            extracted_text = trafi_out.strip()
    except Exception:
        extracted_text = ""

    # Parse title and fallback text with BeautifulSoup("html.parser")
    try:
        soup = BeautifulSoup(decoded, "html.parser")
        if soup.title and soup.title.string:
            candidate_title = " ".join(soup.title.string.split())
            if candidate_title:
                extracted_title = candidate_title[:200]

        if len(extracted_text) < 40:
            for tag in soup(["script", "style", "noscript", "template", "svg", "iframe", "head"]):
                tag.decompose()
            fallback_text = " ".join(soup.get_text(" ").split())
            if len(fallback_text) > len(extracted_text):
                extracted_text = fallback_text
    except Exception:
        pass

    return extracted_title, _truncate_word_boundary(extracted_text, max_extract_chars)


class SafePageFetcher:
    """SSRF-hardened async page fetcher with manual redirect validation & bounded streaming."""

    def __init__(
        self,
        *,
        timeout_s: float = DEFAULT_FETCH_TIMEOUT_S,
        max_bytes: int = DEFAULT_FETCH_MAX_BYTES,
        max_redirects: int = DEFAULT_FETCH_MAX_REDIRECTS,
        max_concurrency: int = DEFAULT_FETCH_MAX_CONCURRENCY,
        max_extracted_chars: int = DEFAULT_FETCH_MAX_EXTRACT_CHARS,
        dns_resolver: DnsResolver | Callable[[str, int], Awaitable[Sequence[str]]] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._timeout_s = float(timeout_s)
        self._max_bytes = int(max_bytes)
        self._max_redirects = max(0, int(max_redirects))
        self._max_extracted_chars = int(max_extracted_chars)
        self._dns_resolver = _coerce_resolver(dns_resolver)
        self._semaphore = asyncio.Semaphore(max(1, int(max_concurrency)))
        self._owns_client = http_client is None
        if http_client is not None:
            self._client = http_client
        else:
            effective_transport = transport or SsrfSafeAsyncTransport(
                dns_resolver=self._dns_resolver,
                verify=True,
                max_connections=max(4, int(max_concurrency) * 2),
            )
            self._client = httpx.AsyncClient(
                transport=effective_transport,
                follow_redirects=False,
                trust_env=False,
            )

    async def fetch_strict(self, url: str) -> FetchedPage:
        """Fetch ``url`` and re-raise ``SsrfBlockedError`` on any SSRF policy violation."""
        async with self._semaphore:
            return await self._fetch_unlocked(url)

    async def fetch(self, url: str) -> FetchedPage:
        """Non-throwing fetch returning ``ssrf_blocked=True`` on SSRF and ``ssrf_blocked=False`` on DNS/network errors."""
        try:
            return await self.fetch_strict(url)
        except SsrfBlockedError as exc:
            return FetchedPage(
                url=url,
                final_url=exc.url or url,
                ok=False,
                ssrf_blocked=True,
                error=f"ssrf_blocked:{exc.reason}",
            )

    async def fetch_many(self, urls: Sequence[str]) -> list[FetchedPage]:
        """Concurrently fetch ``urls`` respecting ``max_concurrency`` and preserving order."""
        if not urls:
            return []
        tasks = [self.fetch(u) for u in urls]
        return list(await asyncio.gather(*tasks))

    async def _fetch_unlocked(self, url: str) -> FetchedPage:
        deadline = time.monotonic() + self._timeout_s
        visited: set[str] = set()
        current_url = url
        redirects = 0
        last_redirect_status: int | None = None
        headers = {
            "User-Agent": build_default_user_agent(),
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1",
            "Accept-Language": "en-US,en;q=0.8",
            "Accept-Encoding": "identity",
        }

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return FetchedPage(
                    url=url,
                    final_url=current_url,
                    ok=False,
                    redirects=redirects,
                    error="timeout",
                )

            try:
                target = await validate_url_and_resolve(
                    current_url,
                    dns_resolver=self._dns_resolver,
                    timeout_s=min(remaining, 3.0),
                )
            except DnsResolutionError as exc:
                return FetchedPage(
                    url=url,
                    final_url=exc.url or current_url,
                    ok=False,
                    redirects=redirects,
                    ssrf_blocked=False,
                    error=exc.reason,
                )
            normalized_url = target.url.normalized_url
            if normalized_url in visited:
                return FetchedPage(
                    url=url,
                    final_url=normalized_url,
                    ok=False,
                    status_code=last_redirect_status,
                    redirects=redirects,
                    error="redirect_loop",
                )

            pinned_token = _PINNED_TARGETS.set(
                {(target.url.host.lower(), target.url.port): target.ips}
            )
            try:
                remaining_req = max(0.05, deadline - time.monotonic())
                req_timeout = httpx.Timeout(
                    remaining_req,
                    connect=min(remaining_req, 3.0),
                    read=remaining_req,
                    write=min(remaining_req, 3.0),
                    pool=min(remaining_req, 3.0),
                )
                async with self._client.stream(
                    "GET",
                    normalized_url,
                    headers=headers,
                    timeout=req_timeout,
                    follow_redirects=False,
                ) as resp:
                    status_code = resp.status_code
                    if status_code in _REDIRECT_STATUS_CODES:
                        location = resp.headers.get("location")
                        if not location or not location.strip():
                            return FetchedPage(
                                url=url,
                                final_url=normalized_url,
                                ok=False,
                                status_code=status_code,
                                redirects=redirects,
                                error="redirect_missing_location",
                            )
                        if any(ch in location for ch in ("\r", "\n", "\x00")):
                            raise SsrfBlockedError(normalized_url, "redirect_header_injection")

                        redirects += 1
                        if redirects > self._max_redirects:
                            return FetchedPage(
                                url=url,
                                final_url=normalized_url,
                                ok=False,
                                status_code=status_code,
                                redirects=redirects - 1,
                                error="too_many_redirects",
                            )

                        visited.add(normalized_url)
                        last_redirect_status = status_code
                        next_url = urljoin(normalized_url, location.strip())
                        if next_url in visited:
                            return FetchedPage(
                                url=url,
                                final_url=next_url,
                                ok=False,
                                status_code=status_code,
                                redirects=redirects,
                                error="redirect_loop",
                            )
                        current_url = next_url
                        continue

                    if status_code < 200 or status_code >= 300:
                        return FetchedPage(
                            url=url,
                            final_url=normalized_url,
                            ok=False,
                            status_code=status_code,
                            redirects=redirects,
                            error=f"http_{status_code}",
                        )

                    raw_ct = resp.headers.get("content-type", "")
                    media_type = raw_ct.split(";", 1)[0].strip().lower()
                    if media_type not in _ALLOWED_CONTENT_TYPES:
                        return FetchedPage(
                            url=url,
                            final_url=normalized_url,
                            ok=False,
                            status_code=status_code,
                            content_type=media_type or None,
                            redirects=redirects,
                            error="unsupported_content_type",
                        )

                    raw_ce = resp.headers.get("content-encoding", "").strip().lower()
                    if raw_ce not in ("", "identity", "gzip", "deflate"):
                        return FetchedPage(
                            url=url,
                            final_url=normalized_url,
                            ok=False,
                            status_code=status_code,
                            content_type=media_type,
                            redirects=redirects,
                            error="unsupported_content_encoding",
                        )

                    buf = bytearray()
                    raw_bytes_read = 0
                    truncated = False

                    if resp.is_stream_consumed:
                        # Pre-materialized in-memory response (e.g. httpx.Response(text=...))
                        async for chunk in resp.aiter_bytes(chunk_size=16_384):
                            if time.monotonic() > deadline:
                                return FetchedPage(
                                    url=url,
                                    final_url=normalized_url,
                                    ok=False,
                                    status_code=status_code,
                                    content_type=media_type,
                                    bytes_read=len(buf),
                                    truncated=truncated,
                                    redirects=redirects,
                                    error="timeout",
                                )
                            if not chunk:
                                continue
                            remaining_bytes = self._max_bytes - len(buf)
                            if len(chunk) > remaining_bytes:
                                buf.extend(chunk[:remaining_bytes])
                                truncated = True
                                break
                            buf.extend(chunk)
                            if len(buf) >= self._max_bytes:
                                truncated = True
                                break
                    else:
                        decompressor: Any | None = None
                        if raw_ce == "gzip":
                            decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
                        elif raw_ce == "deflate":
                            decompressor = zlib.decompressobj(zlib.MAX_WBITS)
                        tried_raw_deflate = False

                        try:
                            async for raw_chunk in resp.aiter_raw(chunk_size=16_384):
                                if time.monotonic() > deadline:
                                    return FetchedPage(
                                        url=url,
                                        final_url=normalized_url,
                                        ok=False,
                                        status_code=status_code,
                                        content_type=media_type,
                                        bytes_read=len(buf),
                                        truncated=truncated,
                                        redirects=redirects,
                                        error="timeout",
                                    )
                                if not raw_chunk:
                                    continue

                                raw_remaining = self._max_bytes - raw_bytes_read
                                if len(raw_chunk) > raw_remaining:
                                    raw_chunk = raw_chunk[:raw_remaining]
                                    truncated = True
                                raw_bytes_read += len(raw_chunk)

                                if decompressor is None:
                                    remaining_bytes = self._max_bytes - len(buf)
                                    if len(raw_chunk) > remaining_bytes:
                                        buf.extend(raw_chunk[:remaining_bytes])
                                        truncated = True
                                        break
                                    buf.extend(raw_chunk)
                                else:
                                    remaining_bytes = self._max_bytes - len(buf)
                                    if remaining_bytes <= 0:
                                        truncated = True
                                        break
                                    try:
                                        decoded = decompressor.decompress(
                                            raw_chunk,
                                            max_length=remaining_bytes,
                                        )
                                    except zlib.error:
                                        if (
                                            raw_ce == "deflate"
                                            and not tried_raw_deflate
                                            and raw_bytes_read == len(raw_chunk)
                                        ):
                                            tried_raw_deflate = True
                                            decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
                                            decoded = decompressor.decompress(
                                                raw_chunk,
                                                max_length=remaining_bytes,
                                            )
                                        else:
                                            raise
                                    if decoded:
                                        buf.extend(decoded)
                                    if decompressor.unconsumed_tail:
                                        truncated = True
                                        break

                                if len(buf) >= self._max_bytes or raw_bytes_read >= self._max_bytes:
                                    truncated = True
                                    break

                            if (
                                decompressor is not None
                                and not truncated
                                and not decompressor.unconsumed_tail
                                and len(buf) < self._max_bytes
                            ):
                                remaining_bytes = self._max_bytes - len(buf)
                                flushed = decompressor.flush()
                                if flushed:
                                    if len(flushed) > remaining_bytes:
                                        buf.extend(flushed[:remaining_bytes])
                                        truncated = True
                                    else:
                                        buf.extend(flushed)
                        except zlib.error:
                            return FetchedPage(
                                url=url,
                                final_url=normalized_url,
                                ok=False,
                                status_code=status_code,
                                content_type=media_type,
                                bytes_read=len(buf),
                                truncated=truncated,
                                redirects=redirects,
                                error="decoding_error",
                            )

                    charset = resp.charset_encoding
                    raw_body = bytes(buf)

                title, text = await asyncio.to_thread(
                    _extract_text_sync,
                    raw_body,
                    content_type=media_type,
                    charset=charset,
                    final_url=normalized_url,
                    max_extract_chars=self._max_extracted_chars,
                )
                return FetchedPage(
                    url=url,
                    final_url=normalized_url,
                    ok=True,
                    status_code=status_code,
                    content_type=media_type,
                    title=title,
                    text=text,
                    bytes_read=len(raw_body),
                    truncated=truncated,
                    redirects=redirects,
                    ssrf_blocked=False,
                    error=None,
                )

            except SsrfBlockedError:
                raise
            except DnsResolutionError as exc:
                return FetchedPage(
                    url=url,
                    final_url=exc.url or normalized_url,
                    ok=False,
                    redirects=redirects,
                    ssrf_blocked=False,
                    error=exc.reason,
                )
            except (httpx.TimeoutException, TimeoutError):
                return FetchedPage(
                    url=url,
                    final_url=normalized_url,
                    ok=False,
                    redirects=redirects,
                    error="timeout",
                )
            except httpx.DecodingError:
                return FetchedPage(
                    url=url,
                    final_url=normalized_url,
                    ok=False,
                    redirects=redirects,
                    error="decoding_error",
                )
            except httpx.HTTPError as exc:
                return FetchedPage(
                    url=url,
                    final_url=normalized_url,
                    ok=False,
                    redirects=redirects,
                    error=f"http_error:{type(exc).__name__}",
                )
            finally:
                _PINNED_TARGETS.reset(pinned_token)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
