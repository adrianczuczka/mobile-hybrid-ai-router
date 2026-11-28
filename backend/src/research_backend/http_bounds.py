"""Bounded HTTP response decompression and real-time SSE line streaming helpers.

Protects outbound ``httpx`` callers (search adapters and OpenAI-compatible LLM
clients) against single-gzip, zlib-deflate, raw-deflate, multi-member gzip, and
chained multi-encoding (``Content-Encoding: gzip, gzip``) decompression bombs,
unbounded response bodies, and unbounded SSE lines while preserving zero-buffer
real-time TTFT streaming.
"""

from __future__ import annotations

import codecs
import re
import zlib
from collections.abc import AsyncIterator
from typing import Any, Literal

import httpx

ALLOWED_CONTENT_ENCODINGS: frozenset[str] = frozenset({"", "identity", "gzip", "deflate"})

BoundedBodyErrorReason = Literal[
    "unsupported_content_encoding",
    "size_limit_exceeded",
    "decoding_error",
    "line_too_long",
]

_INTERNAL_RAW_SLICE_BYTES = 16_384
_COMPRESSED_WIRE_OVERHEAD_BYTES = 65_536
_DEFLATE_PREFIX_MAX_BYTES = 16
_LINE_BREAK_RE = re.compile(r"\r\n|\r|\n")


class BoundedHttpBodyError(RuntimeError):
    """Raised when an HTTP response body violates encoding, size, decoding, or line bounds."""

    def __init__(self, reason: BoundedBodyErrorReason, message: str) -> None:
        super().__init__(message)
        self.reason: BoundedBodyErrorReason = reason


async def iter_bounded_decoded_chunks(
    resp: httpx.Response,
    *,
    max_bytes: int,
    truncate: bool = False,
    chunk_size: int | None = _INTERNAL_RAW_SLICE_BYTES,
    decompress_step_bytes: int = 65_536,
) -> AsyncIterator[bytes]:
    """Stream decoded bytes from ``resp`` with strict encoding and decompressed-size bounds.

    Checks ``Content-Encoding`` against ``ALLOWED_CONTENT_ENCODINGS`` *before*
    reading any bytes (rejecting chained encodings like ``gzip, gzip`` as well as
    unsupported encodings like ``br`` or ``zstd``). Streams wire bytes via
    ``resp.aiter_raw`` with incremental bounded ``zlib.decompressobj`` steps so
    decompression bombs cannot spike memory.
    """
    if max_bytes < 0:
        raise ValueError("max_bytes must be non-negative")
    if decompress_step_bytes <= 0:
        raise ValueError("decompress_step_bytes must be positive")

    raw_ce = resp.headers.get("content-encoding", "").strip().lower()
    if raw_ce not in ALLOWED_CONTENT_ENCODINGS:
        raise BoundedHttpBodyError(
            "unsupported_content_encoding",
            f"Unsupported Content-Encoding: {raw_ce!r}",
        )

    decoded_total = 0

    def _consume_decoded(chunk: bytes) -> tuple[bytes, bool]:
        nonlocal decoded_total
        if not chunk:
            return b"", False
        remaining = max_bytes - decoded_total
        if len(chunk) > remaining:
            if truncate:
                out = chunk[:remaining]
                decoded_total += len(out)
                return out, True
            raise BoundedHttpBodyError(
                "size_limit_exceeded",
                f"HTTP response body exceeded max_bytes limit ({max_bytes})",
            )
        decoded_total += len(chunk)
        return chunk, (truncate and decoded_total >= max_bytes)

    if resp.is_stream_consumed:
        if truncate and max_bytes == 0:
            return
        async for chunk in resp.aiter_bytes(chunk_size=chunk_size or _INTERNAL_RAW_SLICE_BYTES):
            if not chunk:
                continue
            out, done = _consume_decoded(chunk)
            if out:
                yield out
            if done:
                return
        return

    if truncate and max_bytes == 0:
        return

    is_compressed = raw_ce in ("gzip", "deflate")
    max_raw_bytes = max_bytes + _COMPRESSED_WIRE_OVERHEAD_BYTES if is_compressed else max_bytes
    raw_bytes_read = 0

    decompressor: Any | None = None
    if raw_ce == "gzip":
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
    elif raw_ce == "deflate":
        decompressor = zlib.decompressobj(zlib.MAX_WBITS)

    tried_raw_deflate = False
    deflate_prefix = bytearray()
    deflate_prefix_complete = raw_ce == "deflate"
    deflate_emitted_any = False

    try:
        async for raw_chunk in resp.aiter_raw(chunk_size=chunk_size):
            if not raw_chunk:
                continue

            for offset in range(0, len(raw_chunk), _INTERNAL_RAW_SLICE_BYTES):
                part = raw_chunk[offset : offset + _INTERNAL_RAW_SLICE_BYTES]
                if not part:
                    continue

                prev_raw_bytes = raw_bytes_read
                raw_remaining = max_raw_bytes - raw_bytes_read
                if len(part) > raw_remaining:
                    if truncate:
                        if raw_remaining <= 0:
                            return
                        part = part[:raw_remaining]
                    else:
                        raise BoundedHttpBodyError(
                            "size_limit_exceeded",
                            f"HTTP response wire body exceeded limit ({max_raw_bytes})",
                        )
                raw_bytes_read += len(part)

                if decompressor is None:
                    out, done = _consume_decoded(part)
                    if out:
                        yield out
                    if done:
                        return
                    continue

                pending_in = part
                first_step_of_part = True
                while pending_in:
                    if raw_ce == "gzip" and decompressor.eof:
                        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)

                    remaining_out = max_bytes - decoded_total
                    if remaining_out <= 0:
                        if truncate:
                            return
                        # Allow trailing gzip CRC/ISIZE trailer (0 decoded bytes) while
                        # immediately failing if even 1 extra payload byte is produced.
                        step_limit = 1
                    else:
                        step_limit = min(
                            decompress_step_bytes,
                            remaining_out + (0 if truncate else 1),
                        )

                    try:
                        decoded = decompressor.decompress(pending_in, max_length=step_limit)
                    except zlib.error:
                        if (
                            raw_ce == "deflate"
                            and not tried_raw_deflate
                            and not deflate_emitted_any
                            and first_step_of_part
                            and (prev_raw_bytes == 0 or deflate_prefix_complete)
                        ):
                            tried_raw_deflate = True
                            decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
                            replay = (
                                bytes(deflate_prefix) + pending_in
                                if prev_raw_bytes > 0
                                else pending_in
                            )
                            deflate_prefix.clear()
                            deflate_prefix_complete = False
                            decoded = decompressor.decompress(replay, max_length=step_limit)
                        else:
                            raise

                    first_step_of_part = False

                    if (
                        raw_ce == "deflate"
                        and not tried_raw_deflate
                        and not deflate_emitted_any
                        and not decoded
                    ):
                        if (
                            deflate_prefix_complete
                            and len(deflate_prefix) + len(pending_in) <= _DEFLATE_PREFIX_MAX_BYTES
                        ):
                            deflate_prefix.extend(pending_in)
                        else:
                            deflate_prefix.clear()
                            deflate_prefix_complete = False

                    if decoded:
                        deflate_emitted_any = True
                        deflate_prefix.clear()
                        deflate_prefix_complete = False
                        out, done = _consume_decoded(decoded)
                        if out:
                            yield out
                        if done:
                            return

                    if decompressor.unconsumed_tail:
                        if decoded_total >= max_bytes:
                            if truncate:
                                return
                            raise BoundedHttpBodyError(
                                "size_limit_exceeded",
                                f"HTTP response body exceeded max_bytes limit ({max_bytes})",
                            )
                        pending_in = decompressor.unconsumed_tail
                    elif raw_ce == "gzip" and decompressor.eof and decompressor.unused_data:
                        pending_in = decompressor.unused_data
                        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    else:
                        pending_in = b""

                if truncate and raw_bytes_read >= max_raw_bytes:
                    return

        if decompressor is not None:
            flushed = decompressor.flush()
            if flushed:
                out, _ = _consume_decoded(flushed)
                if out:
                    yield out
    except zlib.error as exc:
        raise BoundedHttpBodyError(
            "decoding_error",
            f"HTTP response decompression failed: {exc}",
        ) from exc


async def read_bounded_response_bytes(
    resp: httpx.Response,
    max_bytes: int,
    *,
    truncate: bool = False,
) -> bytes:
    """Read up to ``max_bytes`` of decoded bytes from ``resp`` with bounded decompression."""
    buf = bytearray()
    stream_chunk_size: int | None = (
        None if (truncate and max_bytes < _INTERNAL_RAW_SLICE_BYTES) else _INTERNAL_RAW_SLICE_BYTES
    )
    async for chunk in iter_bounded_decoded_chunks(
        resp,
        max_bytes=max_bytes,
        truncate=truncate,
        chunk_size=stream_chunk_size,
    ):
        buf.extend(chunk)
    return bytes(buf)


async def iter_bounded_sse_lines(
    resp: httpx.Response,
    *,
    max_total_bytes: int = 4_000_000,
    max_line_chars: int = 524_288,
) -> AsyncIterator[str]:
    """Stream SSE lines in real time with bounded decompression, stream size, and line length.

    Uses ``chunk_size=None`` on ``resp.aiter_raw`` so individual SSE token frames
    yield immediately without 16 KiB buffering delay, while safely handling
    multi-byte UTF-8 sequences and ``\\r\\n`` endings split across chunk boundaries.
    """
    if max_line_chars <= 0:
        raise ValueError("max_line_chars must be positive")

    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buf_parts: list[str] = []
    buf_len = 0
    pending_cr = False

    async for chunk in iter_bounded_decoded_chunks(
        resp,
        max_bytes=max_total_bytes,
        truncate=False,
        chunk_size=None,
    ):
        text = decoder.decode(chunk, final=False)
        if not text:
            continue

        pos = 0
        text_len = len(text)
        if pending_cr:
            pending_cr = False
            if text[0] == "\n":
                pos = 1

        while pos < text_len:
            match = _LINE_BREAK_RE.search(text, pos)
            if match is None:
                segment = text[pos:]
                buf_len += len(segment)
                if buf_len > max_line_chars:
                    raise BoundedHttpBodyError(
                        "line_too_long",
                        f"SSE line exceeded max_line_chars limit ({max_line_chars})",
                    )
                buf_parts.append(segment)
                break

            start, end = match.span()
            segment = text[pos:start]
            line_len = buf_len + len(segment)
            if line_len > max_line_chars:
                raise BoundedHttpBodyError(
                    "line_too_long",
                    f"SSE line exceeded max_line_chars limit ({max_line_chars})",
                )
            if buf_parts:
                if segment:
                    buf_parts.append(segment)
                line = "".join(buf_parts)
                buf_parts.clear()
                buf_len = 0
            else:
                line = segment

            if match.group(0) == "\r" and end == text_len:
                pending_cr = True

            yield line
            pos = end

    tail = decoder.decode(b"", final=True)
    if tail:
        buf_len += len(tail)
        if buf_len > max_line_chars:
            raise BoundedHttpBodyError(
                "line_too_long",
                f"SSE line exceeded max_line_chars limit ({max_line_chars})",
            )
        buf_parts.append(tail)

    if buf_parts:
        yield "".join(buf_parts)
