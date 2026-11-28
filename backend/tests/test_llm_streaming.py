"""Offline tests for ``OpenAICompatLlmClient`` SSE streaming, config rules, and fallbacks."""

from __future__ import annotations

import asyncio
import gzip
import json
import tracemalloc
import zlib
from collections.abc import AsyncIterator

import httpx
import pytest
import respx

from research_backend.config import Settings
from research_backend.llm import (
    LlmAuthError,
    LlmMessage,
    LlmNotConfiguredError,
    LlmRateLimitError,
    LlmTimeoutError,
    LlmUpstreamError,
    OpenAICompatLlmClient,
)


def test_is_configured_truth_table_and_secret_masking() -> None:
    # 1. Default empty cloud config -> NOT configured
    unconfigured = OpenAICompatLlmClient(provider="openrouter", model="google/gemini-2.5-flash")
    assert unconfigured.is_configured is False

    # 2. Cloud provider with explicit cloud base URL but no key -> NOT configured
    cloud_no_key = OpenAICompatLlmClient(
        provider="openai",
        model="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        api_key="",
    )
    assert cloud_no_key.is_configured is False

    # 3. Cloud provider with API key -> configured; repr MUST NEVER leak API key!
    cloud_with_key = OpenAICompatLlmClient(
        provider="openrouter",
        model="google/gemini-2.5-flash",
        api_key="sk-or-v1-super-secret-value",
    )
    assert cloud_with_key.is_configured is True
    assert "sk-or-v1-super-secret-value" not in repr(cloud_with_key)

    # 4. Local Ollama keyless with explicit LLM_BASE_URL -> configured
    ollama_local = OpenAICompatLlmClient(
        provider="ollama",
        model="gemma3:4b",
        base_url="http://127.0.0.1:11434/v1",
        api_key="",
    )
    assert ollama_local.is_configured is True

    # 5. Local Ollama WITHOUT explicit LLM_BASE_URL -> NOT configured
    ollama_unset = OpenAICompatLlmClient(provider="ollama", model="gemma3:4b", base_url="")
    assert ollama_unset.is_configured is False

    # 6. Loopback mock server for cloud provider without key -> configured
    loopback_mock = OpenAICompatLlmClient(
        provider="openrouter",
        model="google/gemini-2.5-flash",
        base_url="http://127.0.0.1:19999/v1",
        api_key="",
    )
    assert loopback_mock.is_configured is True

    # 7. Settings parity with SecretStr masking
    s = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="openrouter",
        llm_api_key="sk-or-topsecret",  # type: ignore[arg-type]
        llm_model="google/gemini-2.5-flash",
    )
    assert s.llm_configured is True
    assert "sk-or-topsecret" not in repr(s)


async def test_unconfigured_client_raises_503_before_network() -> None:
    client = OpenAICompatLlmClient(provider="openrouter", api_key="")
    try:
        with pytest.raises(LlmNotConfiguredError) as exc_info:
            async for _ in client.stream_chat([LlmMessage(role="user", content="hello")]):
                pass
        assert exc_info.value.status_code == 503
        assert exc_info.value.code == "LLM_PROVIDER_UNCONFIGURED"
        assert exc_info.value.retryable is False
    finally:
        await client.aclose()


@respx.mock
async def test_openrouter_sse_streaming_keepalives_crlf_usage_and_cost() -> None:
    sse_payload = (
        ": OPENROUTER PROCESSING\r\n"
        "\r\n"
        'data: {"id":"gen-1","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}\r\n'
        "\r\n"
        'data: {"id":"gen-1","choices":[{"index":0,"delta":{"content":"Hello "},"finish_reason":null}]}\n'
        "\n"
        ": OPENROUTER PROCESSING\n"
        "\n"
        'data: {"id":"gen-1","choices":[{"index":0,"delta":{"content":"world [1]."},"finish_reason":"stop"}]}\r\n'
        "\r\n"
        'data: {"id":"gen-1","choices":[],"usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120,"cost":0.0}}\n'
        "\n"
        "data: [DONE]\n\n"
    )
    route = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_payload.encode("utf-8"),
        )
    )

    client = OpenAICompatLlmClient(
        provider="openrouter",
        model="google/gemini-2.5-flash",
        api_key="sk-or-test-key",
        openrouter_referer="https://example.com/router",
        openrouter_app_title="mobile-hybrid-ai-router",
    )
    try:
        deltas = [
            d
            async for d in client.stream_chat(
                [LlmMessage(role="user", content="Explain hybrid routing")],
                request_id="req_trace_123",
            )
        ]
        assert route.called
        sent_req = route.calls.last.request
        assert sent_req.headers["Authorization"] == "Bearer sk-or-test-key"
        assert sent_req.headers["Accept-Encoding"] == "identity"
        assert sent_req.headers["HTTP-Referer"] == "https://example.com/router"
        assert sent_req.headers["X-Title"] == "mobile-hybrid-ai-router"
        assert sent_req.headers["X-Request-ID"] == "req_trace_123"
        sent_body = json.loads(sent_req.content)
        assert sent_body["stream"] is True
        assert sent_body["stream_options"] == {"include_usage": True}

        # Role-only chunk skipped; only non-empty text chunks + final summary emitted
        text_deltas = [d for d in deltas if not d.is_final]
        assert [d.text for d in text_deltas] == ["Hello ", "world [1]."]
        assert text_deltas[0].llm_ttft_ms is not None and text_deltas[0].llm_ttft_ms >= 0.0

        final = deltas[-1]
        assert final.is_final is True
        assert final.finish_reason == "stop"
        assert final.usage is not None
        assert final.usage.prompt_tokens == 100
        assert final.usage.completion_tokens == 20
        assert final.usage.total_tokens == 120
        assert final.usage.reported_cost_usd == 0.0
        assert final.usage.estimated is False
    finally:
        await client.aclose()


@respx.mock
async def test_stream_options_400_single_retry_and_estimated_usage() -> None:
    attempts: list[dict[str, object]] = []

    def responder(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        attempts.append(body)
        if "stream_options" in body:
            return httpx.Response(
                400,
                json={"error": {"message": "Unknown field: stream_options.include_usage"}},
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                b'data: {"choices":[{"delta":{"content":"Fallback response."},"finish_reason":"stop"}]}\n\n'
                b"data: [DONE]\n\n"
            ),
        )

    respx.post("http://127.0.0.1:11434/v1/chat/completions").mock(side_effect=responder)
    client = OpenAICompatLlmClient(
        provider="ollama",
        model="gemma3:4b",
        base_url="http://127.0.0.1:11434/v1",
        api_key="",
    )
    try:
        result = await client.complete_chat([LlmMessage(role="user", content="Summarize this")])
        assert len(attempts) == 2
        assert "stream_options" in attempts[0]
        assert "stream_options" not in attempts[1]
        # Keyless local call must NOT send Authorization header
        assert "Authorization" not in respx.calls.last.request.headers
        assert result.text == "Fallback response."
        assert result.usage.estimated is True
        assert result.usage.prompt_tokens > 0
        assert result.usage.completion_tokens > 0
    finally:
        await client.aclose()


@respx.mock
async def test_error_mapping_auth_rate_limit_midstream_and_timeout() -> None:
    url = "https://api.openai.com/v1/chat/completions"
    client = OpenAICompatLlmClient(provider="openai", model="gpt-4o-mini", api_key="sk-secret-abc")
    try:
        # 401 -> LlmAuthError without leaking API key
        respx.post(url).mock(return_value=httpx.Response(401, text="invalid sk-secret-abc"))
        with pytest.raises(LlmAuthError) as auth_exc:
            await client.complete_chat([LlmMessage(role="user", content="hi")])
        assert "sk-secret-abc" not in str(auth_exc.value)

        # 429 -> LlmRateLimitError with retry_after_s
        respx.post(url).mock(
            return_value=httpx.Response(429, headers={"Retry-After": "12"}, text="slow down")
        )
        with pytest.raises(LlmRateLimitError) as rl_exc:
            await client.complete_chat([LlmMessage(role="user", content="hi")])
        assert rl_exc.value.retryable is True
        assert rl_exc.value.retry_after_s == pytest.approx(12.0)

        # 503 -> retryable LlmUpstreamError
        respx.post(url).mock(return_value=httpx.Response(503, text="overloaded"))
        with pytest.raises(LlmUpstreamError) as up_exc:
            await client.complete_chat([LlmMessage(role="user", content="hi")])
        assert up_exc.value.retryable is True

        # Mid-stream JSON error frame -> LlmRateLimitError
        respx.post(url).mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=b'data: {"error":{"code":429,"message":"Rate limit exceeded mid-stream"}}\n\n',
            )
        )
        with pytest.raises(LlmRateLimitError):
            await client.complete_chat([LlmMessage(role="user", content="hi")])

        # Timeout -> LlmTimeoutError
        respx.post(url).mock(side_effect=httpx.ReadTimeout("timed out"))
        with pytest.raises(LlmTimeoutError) as to_exc:
            await client.complete_chat([LlmMessage(role="user", content="hi")])
        assert to_exc.value.code == "UPSTREAM_TIMEOUT"
    finally:
        await client.aclose()


@respx.mock
async def test_midstream_and_http200_json_errors_scrub_secrets_and_support_json_completions() -> None:
    url = "https://openrouter.ai/api/v1/chat/completions"
    client = OpenAICompatLlmClient(
        provider="openrouter",
        model="google/gemini-2.5-flash",
        api_key="test-secret-xyz",
    )
    try:
        # 1. Mid-stream SSE error echoing api_key, Bearer token, and sk-* secret MUST be scrubbed
        respx.post(url).mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=(
                    b'data: {"error":{"code":500,"message":"Shard failure for key test-secret-xyz '
                    b'with Bearer tok_leak_999 and sk-live-secret-999"}}\n\n'
                ),
            )
        )
        with pytest.raises(LlmUpstreamError) as sse_err:
            await client.complete_chat([LlmMessage(role="user", content="hello")])
        assert "test-secret-xyz" not in sse_err.value.message
        assert "tok_leak_999" not in sse_err.value.message
        assert "sk-live-secret-999" not in sse_err.value.message
        assert "[REDACTED]" in sse_err.value.message

        # 2. HTTP 200 Content-Type: application/json error MUST raise (not return empty "") and scrub key
        respx.post(url).mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "application/json; charset=utf-8"},
                json={
                    "error": {
                        "code": 503,
                        "message": "Overloaded for key test-secret-xyz on upstream cluster",
                    }
                },
            )
        )
        with pytest.raises(LlmUpstreamError) as json_err:
            await client.complete_chat([LlmMessage(role="user", content="hello")])
        assert json_err.value.retryable is True
        assert "test-secret-xyz" not in json_err.value.message
        assert "[REDACTED]" in json_err.value.message

        # 3. HTTP 200 Content-Type: application/json non-streaming chat completion emits text + usage cleanly
        respx.post(url).mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Non-streaming JSON answer [1]."},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 42,
                        "completion_tokens": 11,
                        "total_tokens": 53,
                        "cost": 0.00012,
                    },
                },
            )
        )
        result = await client.complete_chat([LlmMessage(role="user", content="hello")])
        assert result.text == "Non-streaming JSON answer [1]."
        assert result.finish_reason == "stop"
        assert result.usage.prompt_tokens == 42
        assert result.usage.completion_tokens == 11
        assert result.usage.total_tokens == 53
        assert result.usage.reported_cost_usd == pytest.approx(0.00012)
        assert result.usage.estimated is False

        # 4. Unexpected HTTP 200 JSON payload raises LlmUpstreamError cleanly
        respx.post(url).mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={"status": "unexpected"},
            )
        )
        with pytest.raises(LlmUpstreamError):
            await client.complete_chat([LlmMessage(role="user", content="hello")])
    finally:
        await client.aclose()


async def test_llm_compression_bombs_bounded_across_sse_json_and_error_paths() -> None:
    raw_bomb = b"A" * (50 * 1024 * 1024)
    gz_single = gzip.compress(raw_bomb, compresslevel=9)
    gz_double = gzip.compress(gz_single, compresslevel=9)
    comp_raw = zlib.compressobj(9, zlib.DEFLATED, -zlib.MAX_WBITS)
    def_raw = comp_raw.compress(raw_bomb) + comp_raw.flush()
    del raw_bomb

    valid_json_gz = gzip.compress(
        json.dumps(
            {
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Valid gzipped answer [1]."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 25,
                    "completion_tokens": 9,
                    "total_tokens": 34,
                    "cost": 0.00005,
                },
            }
        ).encode("utf-8")
    )

    class LongNoNewlineStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"data: "
            for _ in range(100):
                yield b"x" * 16_384

    class PendingDataDosStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            line = b"data: " + (b"x" * 16_000) + b"\n"
            for _ in range(40):
                yield line

    mode = "sse_double_gzip"
    seen_accept_encoding: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_accept_encoding.append(request.headers.get("accept-encoding", ""))
        if mode == "sse_double_gzip":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream", "content-encoding": "gzip, gzip"},
                stream=httpx.ByteStream(gz_double),
            )
        if mode == "sse_single_gzip":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream", "content-encoding": "gzip"},
                stream=httpx.ByteStream(gz_single),
            )
        if mode == "sse_raw_deflate":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream", "content-encoding": "deflate"},
                stream=httpx.ByteStream(def_raw),
            )
        if mode == "sse_long_line":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=LongNoNewlineStream(),
            )
        if mode == "sse_pending_dos":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=PendingDataDosStream(),
            )
        if mode == "json_double_gzip":
            return httpx.Response(
                200,
                headers={"content-type": "application/json", "content-encoding": "gzip, gzip"},
                stream=httpx.ByteStream(gz_double),
            )
        if mode == "json_single_gzip":
            return httpx.Response(
                200,
                headers={"content-type": "application/json", "content-encoding": "gzip"},
                stream=httpx.ByteStream(gz_single),
            )
        if mode == "json_valid_gzip":
            return httpx.Response(
                200,
                headers={"content-type": "application/json", "content-encoding": "gzip"},
                stream=httpx.ByteStream(valid_json_gz),
            )
        if mode == "err_401_double_gzip":
            return httpx.Response(
                401,
                headers={"content-type": "text/plain", "content-encoding": "gzip, gzip"},
                stream=httpx.ByteStream(gz_double),
            )
        if mode == "err_429_single_gzip":
            return httpx.Response(
                429,
                headers={
                    "content-type": "text/plain",
                    "content-encoding": "gzip",
                    "retry-after": "7",
                },
                stream=httpx.ByteStream(gz_single),
            )
        return httpx.Response(
            500,
            headers={"content-type": "text/plain", "content-encoding": "gzip"},
            stream=httpx.ByteStream(gz_single),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatLlmClient(
            provider="openrouter",
            model="google/gemini-2.5-flash",
            api_key="sk-or-test-key",
            http_client=http_client,
        )
        msg = [LlmMessage(role="user", content="test bombs")]

        # Path 1 — HTTP 200 SSE bombs & line/event DoS
        for sse_mode, limit_mb in (
            ("sse_double_gzip", 2),
            ("sse_single_gzip", 3),
            ("sse_raw_deflate", 3),
            ("sse_long_line", 3),
            ("sse_pending_dos", 3),
        ):
            mode = sse_mode
            tracemalloc.start()
            try:
                tracemalloc.reset_peak()
                with pytest.raises(LlmUpstreamError):
                    await client.complete_chat(msg)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            assert peak < limit_mb * 1024 * 1024, f"{sse_mode} spiked to {peak} bytes"

        # Path 2 — HTTP 200 JSON bombs + valid gzipped JSON completion
        for json_mode, limit_mb in (("json_double_gzip", 2), ("json_single_gzip", 5)):
            mode = json_mode
            tracemalloc.start()
            try:
                tracemalloc.reset_peak()
                with pytest.raises(LlmUpstreamError):
                    await client.complete_chat(msg)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            assert peak < limit_mb * 1024 * 1024, f"{json_mode} spiked to {peak} bytes"

        mode = "json_valid_gzip"
        valid_res = await client.complete_chat(msg)
        assert valid_res.text == "Valid gzipped answer [1]."
        assert valid_res.usage.prompt_tokens == 25
        assert valid_res.usage.completion_tokens == 9
        assert valid_res.usage.total_tokens == 34
        assert valid_res.usage.reported_cost_usd == pytest.approx(0.00005)
        assert valid_res.usage.estimated is False

        # Path 3 — HTTP 4xx/5xx error responses with compression bombs
        mode = "err_401_double_gzip"
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            with pytest.raises(LlmAuthError) as auth_exc:
                await client.complete_chat(msg)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert "sk-or-test-key" not in str(auth_exc.value)
        assert peak < 2 * 1024 * 1024

        mode = "err_429_single_gzip"
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            with pytest.raises(LlmRateLimitError) as rl_exc:
                await client.complete_chat(msg)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert rl_exc.value.retry_after_s == pytest.approx(7.0)
        assert peak < 2 * 1024 * 1024

        mode = "err_500_single_gzip"
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            with pytest.raises(LlmUpstreamError) as up_exc:
                await client.complete_chat(msg)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert up_exc.value.retryable is True
        assert peak < 2 * 1024 * 1024

        assert seen_accept_encoding
        assert all(val == "identity" for val in seen_accept_encoding)


async def test_llm_sse_incremental_realtime_yield_split_utf8_and_crlf() -> None:
    gate = asyncio.Event()
    emoji_bytes = "🚀".encode()
    assert len(emoji_bytes) == 4

    class GatedSseStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            # First event splits 4-byte UTF-8 emoji and \r\n across tiny chunks (< 16 KiB!)
            yield b'data: {"choices":[{"delta":{"content":"Launch ' + emoji_bytes[:2]
            yield emoji_bytes[2:] + b' now"}}]}\r'
            yield b"\n\r\n"
            # Block until caller proves first delta already arrived in real time!
            await gate.wait()
            yield b'data: {"choices":[{"delta":{"content":" complete."},"finish_reason":"stop"}]}\r\n\r\n'
            yield (
                b'data: {"choices":[],"usage":{"prompt_tokens":15,"completion_tokens":5,'
                b'"total_tokens":20,"cost":0.0001}}\n\n'
            )
            yield b"data: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("accept-encoding") == "identity"
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=GatedSseStream(),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatLlmClient(
            provider="openrouter",
            model="google/gemini-2.5-flash",
            api_key="sk-or-test-key",
            http_client=http_client,
        )
        stream = client.stream_chat([LlmMessage(role="user", content="stream now")])

        # First delta MUST arrive BEFORE gate is released (proving zero 16 KiB buffering!)
        first_delta = await asyncio.wait_for(anext(stream), timeout=1.0)
        assert first_delta.is_final is False
        assert first_delta.text == "Launch 🚀 now"
        assert first_delta.llm_ttft_ms is not None and first_delta.llm_ttft_ms >= 0.0
        assert gate.is_set() is False

        gate.set()
        rest = [delta async for delta in stream]
        assert len(rest) == 2
        assert rest[0].text == " complete."
        assert rest[1].is_final is True
        assert rest[1].finish_reason == "stop"
        assert rest[1].usage is not None
        assert rest[1].usage.prompt_tokens == 15
        assert rest[1].usage.completion_tokens == 5
        assert rest[1].usage.total_tokens == 20
        assert rest[1].usage.reported_cost_usd == pytest.approx(0.0001)
        assert rest[1].usage.estimated is False
