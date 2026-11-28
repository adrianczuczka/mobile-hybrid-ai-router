"""Offline security and resource-guard tests for SSRF-hardened ``fetcher.py``."""

from __future__ import annotations

import asyncio
import socket
from collections.abc import AsyncIterator, Sequence

import httpcore
import httpx
import pytest

from research_backend.fetcher import (
    DnsResolutionError,
    SafePageFetcher,
    SsrfBlockedError,
    SsrfSafeNetworkBackend,
    validate_ip_address,
    validate_url_and_resolve,
    validate_url_syntax,
)


@pytest.mark.parametrize(
    "bad_url",
    [
        # Disallowed schemes
        "file:///etc/passwd",
        "ftp://example.com/file.txt",
        "gopher://127.0.0.1:6379/_INFO",
        "data:text/html,<h1>hi</h1>",
        "javascript:alert(1)",
        "dict://127.0.0.1:11211/stat",
        # Loopback, unspecified, RFC1918, CGNAT/Alibaba, link-local/metadata, multicast, broadcast
        "http://127.0.0.1/",
        "http://127.0.0.1:8080/admin",
        "http://127.0.0.1./",
        "http://0.0.0.0/",
        "http://10.0.0.1/",
        "http://172.16.0.1/",
        "http://192.168.1.1/",
        "http://100.64.0.1/",
        "http://100.100.100.200/latest/meta-data/",
        "http://169.254.169.254/latest/meta-data/",
        "http://169.254.170.2/v2/credentials",
        "http://224.0.0.1/",
        "http://240.0.0.1/",
        "http://255.255.255.255/",
        # Obfuscated IPv4 literals (decimal, hex, octal, shorthand)
        "http://2130706433/",
        "http://0x7f000001/",
        "http://0177.0.0.1/",
        "http://127.1/",
        "http://0/",
        "http://2852039166/latest/meta-data/",
        "http://169.254.43518/",
        "http://1572395042/",  # decimal obfuscation even for public IP
        # IDNA dot-folding differential (Python urlsplit vs httpx.URL)
        "http://127。0。0。1/",
        # Reserved hostnames
        "http://localhost/",
        "http://localhost./",
        "http://sub.localhost/",
        "http://printer.local/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://service.internal/",
        # IPv6 unsafe & Python 3.12 is_global==True traps
        "http://[::1]/",
        "http://[::]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[::ffff:169.254.169.254]/",
        "http://[::ffff:0:127.0.0.1]/",  # SIIT IPv4-translated
        "http://[::127.0.0.1]/",  # Deprecated IPv4-compatible ::/96
        "http://[64:ff9b::127.0.0.1]/",  # NAT64 WKP
        "http://[64:ff9b:1::10.0.0.1]/",  # NAT64 Local-Use
        "http://[fc00::1]/",
        "http://[fd00:ec2::254]/latest/meta-data/",  # AWS IMDSv2 IPv6
        "http://[fe80::1]/",
        "http://[fe80::1%25eth0]/",  # IPv6 zone ID
        "http://[fec0::1]/",  # Deprecated site-local
        "http://[ff02::1]/",  # IPv6 multicast
        "http://[2002:7f00:1::]/",  # 6to4
        "http://[2001:0:4136:e378:8000:63bf:3fff:fdd2]/",  # Teredo
        # Userinfo / backslash / bad ports / control chars
        "http://user:pass@example.com/",
        "http://@127.0.0.1/",
        r"http://example.com\@127.0.0.1/",
        "http://example.com:0/",
        "http://example.com:99999/",
        "http://example.com/\r\nX-Injected: 1",
    ],
)
def test_validate_url_syntax_blocks_ssrf_vectors(bad_url: str) -> None:
    with pytest.raises(SsrfBlockedError):
        validate_url_syntax(bad_url)


@pytest.mark.parametrize(
    "public_ip",
    [
        "93.184.216.34",
        "1.1.1.1",
        "8.8.8.8",
        "2606:2800:220:1:248:1893:25c8:1946",
    ],
)
def test_validate_ip_address_allows_global_public_ips(public_ip: str) -> None:
    assert validate_ip_address(public_ip) == public_ip


async def test_mixed_dns_records_rejects_entire_target() -> None:
    async def poisoned_dns(host: str, port: int) -> Sequence[str]:
        return ["93.184.216.34", "127.0.0.1"]

    with pytest.raises(SsrfBlockedError) as exc_info:
        await validate_url_and_resolve("https://dual-homed.example.com/doc", dns_resolver=poisoned_dns)
    assert exc_info.value.resolved_ip == "127.0.0.1"


async def test_dns_resolution_to_metadata_ip_blocked_before_transport() -> None:
    transport_called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal transport_called
        transport_called = True
        return httpx.Response(200, text="should never run", headers={"content-type": "text/html"})

    async def evil_dns(host: str, port: int) -> Sequence[str]:
        return ["169.254.169.254"]

    fetcher = SafePageFetcher(
        dns_resolver=evil_dns,
        transport=httpx.MockTransport(handler),
    )
    try:
        page = await fetcher.fetch("https://rebind.example.com/secret")
        assert page.ok is False
        assert page.ssrf_blocked is True
        assert transport_called is False

        with pytest.raises(SsrfBlockedError):
            await fetcher.fetch_strict("https://rebind.example.com/secret")
    finally:
        await fetcher.aclose()


async def test_redirect_to_private_or_file_scheme_blocked() -> None:
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if request.url.path == "/to-metadata":
            return httpx.Response(302, headers={"location": "http://169.254.169.254/latest/meta-data/"})
        if request.url.path == "/to-file":
            return httpx.Response(302, headers={"location": "file:///etc/passwd"})
        if request.url.path == "/to-relative":
            return httpx.Response(301, headers={"location": "/final-article"})
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text="<html><head><title>Final Page</title></head><body><main><p>"
            + "Hybrid AI routing article content. " * 10
            + "</p></main></body></html>",
        )

    async def safe_dns(host: str, port: int) -> Sequence[str]:
        return ["93.184.216.34"]

    fetcher = SafePageFetcher(dns_resolver=safe_dns, transport=httpx.MockTransport(handler))
    try:
        blocked_meta = await fetcher.fetch("https://public.example.com/to-metadata")
        assert blocked_meta.ok is False
        assert blocked_meta.ssrf_blocked is True
        assert all("169.254.169.254" not in u for u in seen_urls)

        blocked_file = await fetcher.fetch("https://public.example.com/to-file")
        assert blocked_file.ok is False
        assert blocked_file.ssrf_blocked is True

        ok_page = await fetcher.fetch("https://public.example.com/to-relative")
        assert ok_page.ok is True
        assert ok_page.redirects == 1
        assert ok_page.final_url == "https://public.example.com/final-article"
        assert ok_page.title == "Final Page"
        assert "Hybrid AI routing article content" in ok_page.text
    finally:
        await fetcher.aclose()


async def test_redirect_loop_and_max_redirects_enforced() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/loop-a":
            return httpx.Response(302, headers={"location": "/loop-b"})
        if request.url.path == "/loop-b":
            return httpx.Response(302, headers={"location": "/loop-a"})
        if request.url.path.startswith("/hop/"):
            hop_num = int(request.url.path.rsplit("/", 1)[1])
            return httpx.Response(302, headers={"location": f"/hop/{hop_num + 1}"})
        return httpx.Response(200, text="ok", headers={"content-type": "text/plain"})

    async def safe_dns(host: str, port: int) -> Sequence[str]:
        return ["93.184.216.34"]

    fetcher = SafePageFetcher(
        max_redirects=3,
        dns_resolver=safe_dns,
        transport=httpx.MockTransport(handler),
    )
    try:
        loop_res = await fetcher.fetch("https://public.example.com/loop-a")
        assert loop_res.ok is False
        assert loop_res.error == "redirect_loop"

        too_many = await fetcher.fetch("https://public.example.com/hop/0")
        assert too_many.ok is False
        assert too_many.error == "too_many_redirects"
    finally:
        await fetcher.aclose()


async def test_dns_rebinding_single_lookup_pinning_in_network_backend() -> None:
    """Proves SsrfSafeNetworkBackend dials pinned IP directly without a 2nd DNS lookup."""
    lookup_count = 0
    dialed_hosts: list[tuple[str, int]] = []

    async def flip_dns(host: str, port: int) -> Sequence[str]:
        nonlocal lookup_count
        lookup_count += 1
        # First call returns safe public IP; 2nd call would return loopback!
        return ["93.184.216.34"] if lookup_count == 1 else ["127.0.0.1"]

    class RecordingStream(httpcore.AsyncNetworkStream):
        async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
            return b""

        async def write(self, buffer: bytes, timeout: float | None = None) -> None:
            return None

        async def aclose(self) -> None:
            return None

        async def start_tls(
            self,
            ssl_context: object,
            server_hostname: str | None = None,
            timeout: float | None = None,
        ) -> httpcore.AsyncNetworkStream:
            return self

        def get_extra_info(self, info: str) -> object:
            return None

    class RecordingInnerBackend(httpcore.AsyncNetworkBackend):
        async def connect_tcp(
            self,
            host: str,
            port: int,
            timeout: float | None = None,
            local_address: str | None = None,
            socket_options: object = None,
        ) -> httpcore.AsyncNetworkStream:
            dialed_hosts.append((host, port))
            return RecordingStream()

        async def connect_unix_socket(
            self,
            path: str,
            timeout: float | None = None,
            socket_options: object = None,
        ) -> httpcore.AsyncNetworkStream:
            raise AssertionError("unix socket should never be dialed")

        async def sleep(self, seconds: float) -> None:
            await asyncio.sleep(seconds)

    from research_backend.fetcher import _PINNED_TARGETS

    target = await validate_url_and_resolve("https://rebind.example.com/page", dns_resolver=flip_dns)
    assert lookup_count == 1

    backend = SsrfSafeNetworkBackend(dns_resolver=flip_dns, inner_backend=RecordingInnerBackend())
    token = _PINNED_TARGETS.set({(target.url.host.lower(), target.url.port): target.ips})
    try:
        await backend.connect_tcp("rebind.example.com", 443)
    finally:
        _PINNED_TARGETS.reset(token)

    # DNS was resolved ONCE; backend dialed pinned literal 93.184.216.34 (not rebind.example.com or 127.0.0.1)
    assert lookup_count == 1
    assert dialed_hosts == [("93.184.216.34", 443)]

    # Unix socket always blocked
    with pytest.raises(SsrfBlockedError):
        await backend.connect_unix_socket("/var/run/docker.sock")


async def test_streaming_byte_cap_content_type_and_bs4_fallback() -> None:
    chunks_yielded = 0

    class HugeByteStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            nonlocal chunks_yielded
            for _ in range(200):
                chunks_yielded += 1
                yield b"A" * 16_384

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/huge":
            return httpx.Response(
                200,
                headers={"content-type": "text/plain"},
                stream=HugeByteStream(),
            )
        if request.url.path == "/binary.pdf":
            return httpx.Response(
                200,
                headers={"content-type": "application/pdf"},
                content=b"%PDF-1.7 fake",
            )
        if request.url.path == "/minimal":
            # Minimal HTML where trafilatura returns None/short -> BeautifulSoup fallback extracts cleanly
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text="<html><head><title>Short Note</title><script>evil()</script></head>"
                "<body><div>LiteRT-LM uses GPU and CPU fallback cleanly.</div></body></html>",
            )
        return httpx.Response(404)

    async def safe_dns(host: str, port: int) -> Sequence[str]:
        return ["93.184.216.34"]

    fetcher = SafePageFetcher(
        max_bytes=65_536,
        max_extracted_chars=500,
        dns_resolver=safe_dns,
        transport=httpx.MockTransport(handler),
    )
    try:
        huge = await fetcher.fetch("https://public.example.com/huge")
        assert huge.ok is True
        assert huge.truncated is True
        assert huge.bytes_read == 65_536
        assert chunks_yielded < 20  # Stopped early without draining all 200 chunks!

        pdf = await fetcher.fetch("https://public.example.com/binary.pdf")
        assert pdf.ok is False
        assert pdf.error == "unsupported_content_type"

        minimal = await fetcher.fetch("https://public.example.com/minimal")
        assert minimal.ok is True
        assert minimal.title == "Short Note"
        assert "LiteRT-LM uses GPU and CPU fallback cleanly" in minimal.text
        assert "evil()" not in minimal.text
    finally:
        await fetcher.aclose()


async def test_fetch_many_enforces_concurrency_cap_and_timeout() -> None:
    in_flight = 0
    peak_in_flight = 0

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak_in_flight
        if request.url.path == "/hang":
            await asyncio.sleep(0.5)
            return httpx.Response(200, headers={"content-type": "text/plain"}, text="too late")
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        try:
            await asyncio.sleep(0.03)
            return httpx.Response(
                200,
                headers={"content-type": "text/plain"},
                text=f"Page body for {request.url.path}",
            )
        finally:
            in_flight -= 1

    async def safe_dns(host: str, port: int) -> Sequence[str]:
        return ["93.184.216.34"]

    fetcher = SafePageFetcher(
        timeout_s=0.15,
        max_concurrency=2,
        dns_resolver=safe_dns,
        transport=httpx.MockTransport(slow_handler),
    )
    try:
        urls = [f"https://public.example.com/p{i}" for i in range(6)]
        pages = await fetcher.fetch_many(urls)
        assert len(pages) == 6
        assert all(p.ok for p in pages)
        assert peak_in_flight <= 2

        timed_out = await fetcher.fetch("https://public.example.com/hang")
        assert timed_out.ok is False
        assert timed_out.error == "timeout"
    finally:
        await fetcher.aclose()


async def test_idn_and_punycode_single_dns_lookup_pinning_under_rebinding() -> None:
    """Both Unicode IDN and ASCII punycode URLs resolve DNS ONCE and dial the pinned IP."""
    import httpcore as hc

    from research_backend.fetcher import SsrfSafeAsyncTransport

    for raw_url in ("http://bücher.example/page", "http://xn--bcher-kva.example/page"):
        dns_calls: list[tuple[str, int]] = []
        dialed_hosts: list[tuple[str, int]] = []

        async def flipping_dns(
            host: str,
            port: int,
            *,
            calls: list[tuple[str, int]] = dns_calls,
        ) -> Sequence[str]:
            calls.append((host, port))
            # 1st lookup returns public IP; any 2nd lookup flips to a different/private IP!
            return ["93.184.216.34"] if len(calls) == 1 else ["127.0.0.1"]

        class CannedHttpStream(hc.AsyncNetworkStream):
            def __init__(self) -> None:
                self._payload = (
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/plain; charset=utf-8\r\n"
                    b"Content-Length: 24\r\n"
                    b"Connection: close\r\n\r\n"
                    b"IDN pinned fetch worked."
                )
                self._offset = 0

            async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
                if self._offset >= len(self._payload):
                    return b""
                chunk = self._payload[self._offset : self._offset + max_bytes]
                self._offset += len(chunk)
                return chunk

            async def write(self, buffer: bytes, timeout: float | None = None) -> None:
                return None

            async def aclose(self) -> None:
                return None

            async def start_tls(
                self,
                ssl_context: object,
                server_hostname: str | None = None,
                timeout: float | None = None,
            ) -> hc.AsyncNetworkStream:
                return self

            def get_extra_info(self, info: str) -> object:
                return None

        class RecordingInnerBackend(hc.AsyncNetworkBackend):
            def __init__(self, target_log: list[tuple[str, int]]) -> None:
                self._target_log = target_log

            async def connect_tcp(
                self,
                host: str,
                port: int,
                timeout: float | None = None,
                local_address: str | None = None,
                socket_options: object = None,
            ) -> hc.AsyncNetworkStream:
                self._target_log.append((host, port))
                return CannedHttpStream()

            async def connect_unix_socket(
                self,
                path: str,
                timeout: float | None = None,
                socket_options: object = None,
            ) -> hc.AsyncNetworkStream:
                raise AssertionError("unix socket forbidden")

            async def sleep(self, seconds: float) -> None:
                await asyncio.sleep(seconds)

        transport = SsrfSafeAsyncTransport(dns_resolver=flipping_dns)
        transport._pool._network_backend = SsrfSafeNetworkBackend(
            dns_resolver=flipping_dns,
            inner_backend=RecordingInnerBackend(dialed_hosts),
        )
        fetcher = SafePageFetcher(dns_resolver=flipping_dns, transport=transport)
        try:
            page = await fetcher.fetch(raw_url)
            assert page.ok is True, f"Failed for {raw_url}: {page.error}"
            assert "IDN pinned fetch worked." in page.text
            assert dns_calls == [("xn--bcher-kva.example", 80)]
            assert dialed_hosts == [("93.184.216.34", 80)]
        finally:
            await fetcher.aclose()


async def test_explicit_default_ports_allowed_and_invalid_ports_blocked() -> None:
    v_http = validate_url_syntax("http://example.com:80/page")
    assert v_http.port == 80
    assert v_http.host == "example.com"

    v_https = validate_url_syntax("https://example.com:443/page")
    assert v_https.port == 443
    assert v_https.host == "example.com"

    # Explicit non-default ports still validated and invalid ports still blocked
    v_custom = validate_url_syntax("https://example.com:8443/page")
    assert v_custom.port == 8443
    for bad in ("http://example.com:0/page", "https://example.com:99999/page"):
        with pytest.raises(SsrfBlockedError):
            validate_url_syntax(bad)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/start":
            return httpx.Response(302, headers={"location": "https://example.com:443/final"})
        return httpx.Response(200, headers={"content-type": "text/plain"}, text="Port 443 ok.")

    async def safe_dns(host: str, port: int) -> Sequence[str]:
        return ["93.184.216.34"]

    fetcher = SafePageFetcher(dns_resolver=safe_dns, transport=httpx.MockTransport(handler))
    try:
        res = await fetcher.fetch("https://example.com:443/start")
        assert res.ok is True
        assert res.redirects == 1
        assert res.final_url == "https://example.com/final"
        assert "Port 443 ok." in res.text
    finally:
        await fetcher.aclose()


async def test_gzip_decompression_bomb_bounded_memory_and_encoding_guards() -> None:
    import gzip
    import tracemalloc

    # 30 MB of repetitive ASCII compresses to ~30 KB gzip bomb
    bomb_compressed = gzip.compress(b"A" * (30 * 1024 * 1024))
    assert len(bomb_compressed) < 60_000
    seen_accept_encoding: list[str] = []

    class BombAsyncStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            for i in range(0, len(bomb_compressed), 4096):
                yield bomb_compressed[i : i + 4096]

    class CorruptGzipStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"\x1f\x8bnot-actually-valid-gzip-stream"

    def handler(request: httpx.Request) -> httpx.Response:
        seen_accept_encoding.append(request.headers.get("accept-encoding", ""))
        if request.url.path == "/bomb":
            return httpx.Response(
                200,
                headers={"content-type": "text/plain", "content-encoding": "gzip"},
                stream=BombAsyncStream(),
            )
        if request.url.path == "/brotli":
            return httpx.Response(
                200,
                headers={"content-type": "text/plain", "content-encoding": "br"},
                content=b"compressed",
            )
        if request.url.path == "/corrupt":
            return httpx.Response(
                200,
                headers={"content-type": "text/plain", "content-encoding": "gzip"},
                stream=CorruptGzipStream(),
            )
        return httpx.Response(404)

    async def safe_dns(host: str, port: int) -> Sequence[str]:
        return ["93.184.216.34"]

    fetcher = SafePageFetcher(
        max_bytes=65_536,
        dns_resolver=safe_dns,
        transport=httpx.MockTransport(handler),
    )
    try:
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            bomb_res = await fetcher.fetch("https://public.example.com/bomb")
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert seen_accept_encoding[0] == "identity"
        assert bomb_res.ok is True
        assert bomb_res.truncated is True
        assert bomb_res.bytes_read <= 65_536
        # Peak RAM must stay strictly bounded (< 2 MB) against a 30 MB bomb!
        assert peak_bytes < 2 * 1024 * 1024

        br_res = await fetcher.fetch("https://public.example.com/brotli")
        assert br_res.ok is False
        assert br_res.error == "unsupported_content_encoding"

        bad_gz = await fetcher.fetch("https://public.example.com/corrupt")
        assert bad_gz.ok is False
        assert bad_gz.error == "decoding_error"
    finally:
        await fetcher.aclose()


async def test_normalized_redirect_cycle_and_injected_http_client_follow_redirects_guard() -> None:
    cycle_hits = 0
    imds_called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal cycle_hits, imds_called
        if "169.254.169.254" in str(request.url):
            imds_called = True
            return httpx.Response(200, headers={"content-type": "text/plain"}, text="SECRET")
        if request.url.path == "/cycle-case":
            cycle_hits += 1
            return httpx.Response(
                302,
                headers={"location": "https://PUBLIC.EXAMPLE.COM/cycle-case#frag"},
            )
        if request.url.path == "/to-imds":
            return httpx.Response(
                302,
                headers={"location": "http://169.254.169.254/latest/meta-data/"},
            )
        return httpx.Response(404)

    async def safe_dns(host: str, port: int) -> Sequence[str]:
        return ["93.184.216.34"]

    # Inject a client with follow_redirects=True to prove SafePageFetcher overrides it per-request
    injected_client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        follow_redirects=True,
    )
    fetcher = SafePageFetcher(
        max_redirects=5,
        dns_resolver=safe_dns,
        http_client=injected_client,
    )
    try:
        cycle_res = await fetcher.fetch("https://public.example.com/cycle-case")
        assert cycle_res.ok is False
        assert cycle_res.error == "redirect_loop"
        assert cycle_hits == 1  # Caught on hop 1 after canonical normalization!

        imds_res = await fetcher.fetch("https://public.example.com/to-imds")
        assert imds_res.ok is False
        assert imds_res.ssrf_blocked is True
        assert imds_called is False
    finally:
        await fetcher.aclose()
        # Injected client must NOT be closed by SafePageFetcher.aclose()
        assert injected_client.is_closed is False
        await injected_client.aclose()


async def test_dns_transient_failures_use_dns_resolution_error_and_keep_ssrf_blocked_false() -> None:
    # 1. Verify exception hierarchy separation
    assert issubclass(DnsResolutionError, OSError)
    assert not issubclass(DnsResolutionError, SsrfBlockedError)
    assert not issubclass(DnsResolutionError, ValueError)

    url = "https://developer.android.com/ai/litert-lm"

    async def dns_timeout(host: str, port: int) -> Sequence[str]:
        raise TimeoutError("DNS lookup timed out")

    async def dns_gaierror(host: str, port: int) -> Sequence[str]:
        raise socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")

    async def dns_empty(host: str, port: int) -> Sequence[str]:
        return []

    async def dns_direct_error(host: str, port: int) -> Sequence[str]:
        raise DnsResolutionError(url, "dns_timeout")

    cases = [
        (dns_timeout, "dns_timeout"),
        (dns_gaierror, "dns_resolution_failed:gaierror"),
        (dns_empty, "dns_empty_result"),
        (dns_direct_error, "dns_timeout"),
    ]

    for resolver, expected_reason in cases:
        with pytest.raises(DnsResolutionError) as exc_info:
            await validate_url_and_resolve(url, dns_resolver=resolver)
        assert not isinstance(exc_info.value, SsrfBlockedError)
        assert exc_info.value.reason == expected_reason
        assert exc_info.value.url == url

        transport_called = False

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal transport_called
            transport_called = True
            return httpx.Response(200, headers={"content-type": "text/plain"}, text="never reached")

        fetcher = SafePageFetcher(dns_resolver=resolver, transport=httpx.MockTransport(handler))
        try:
            page = await fetcher.fetch(url)
            assert page.ok is False
            assert page.ssrf_blocked is False
            assert page.error == expected_reason
            assert page.redirects == 0
            assert transport_called is False

            strict_page = await fetcher.fetch_strict(url)
            assert strict_page.ok is False
            assert strict_page.ssrf_blocked is False
            assert strict_page.error == expected_reason
            assert strict_page.redirects == 0
            assert transport_called is False
        finally:
            await fetcher.aclose()

    # 2. Redirect-hop DNS failure returns ssrf_blocked=False with zero request to failing hop
    seen_hosts: list[str] = []

    def redirect_handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append(request.url.host)
        if request.url.host == "public-a.example":
            return httpx.Response(302, headers={"location": "https://unresolvable-b.example/final"})
        return httpx.Response(200, headers={"content-type": "text/plain"}, text="unexpected")

    async def hop_dns(host: str, port: int) -> Sequence[str]:
        if host == "public-a.example":
            return ["93.184.216.34"]
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")

    redirect_fetcher = SafePageFetcher(
        dns_resolver=hop_dns,
        transport=httpx.MockTransport(redirect_handler),
    )
    try:
        hop_page = await redirect_fetcher.fetch("https://public-a.example/start")
        assert hop_page.ok is False
        assert hop_page.ssrf_blocked is False
        assert hop_page.redirects == 1
        assert hop_page.url == "https://public-a.example/start"
        assert hop_page.final_url == "https://unresolvable-b.example/final"
        assert hop_page.error == "dns_resolution_failed:gaierror"
        assert seen_hosts == ["public-a.example"]
    finally:
        await redirect_fetcher.aclose()

    # 3. Direct SsrfSafeNetworkBackend.connect_tcp (unpinned fallback) preserves DNS vs SSRF & opens zero sockets
    dialed_hosts: list[tuple[str, int]] = []

    class RecordingInnerBackend(httpcore.AsyncNetworkBackend):
        async def connect_tcp(
            self,
            host: str,
            port: int,
            timeout: float | None = None,
            local_address: str | None = None,
            socket_options: object = None,
        ) -> httpcore.AsyncNetworkStream:
            dialed_hosts.append((host, port))
            raise AssertionError("socket should never be dialed when DNS or SSRF fails")

        async def connect_unix_socket(
            self,
            path: str,
            timeout: float | None = None,
            socket_options: object = None,
        ) -> httpcore.AsyncNetworkStream:
            raise AssertionError("unix socket forbidden")

        async def sleep(self, seconds: float) -> None:
            await asyncio.sleep(seconds)

    for resolver, expected_reason in (
        (dns_timeout, "dns_timeout"),
        (dns_gaierror, "dns_resolution_failed:gaierror"),
        (dns_empty, "dns_empty_result"),
    ):
        backend = SsrfSafeNetworkBackend(
            dns_resolver=resolver,
            inner_backend=RecordingInnerBackend(),
        )
        with pytest.raises(DnsResolutionError) as tcp_dns_exc:
            await backend.connect_tcp("public.example.com", 443, timeout=1.0)
        assert tcp_dns_exc.value.reason == expected_reason
        assert dialed_hosts == []

    async def metadata_dns(host: str, port: int) -> Sequence[str]:
        return ["169.254.169.254"]

    ssrf_backend = SsrfSafeNetworkBackend(
        dns_resolver=metadata_dns,
        inner_backend=RecordingInnerBackend(),
    )
    for blocked_host in (
        "localhost",
        "metadata.google.internal",
        "2130706433",
        "127.0.0.1",
        "rebind.example.com",
    ):
        with pytest.raises(SsrfBlockedError):
            await ssrf_backend.connect_tcp(blocked_host, 443, timeout=1.0)
    assert dialed_hosts == []
