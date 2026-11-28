"""Async OpenAI-compatible SSE streaming LLM client.

Supports OpenRouter (default), OpenAI, Google Gemini OpenAI-compat, Anthropic
via OpenRouter, and keyless local servers (Ollama, llama-server, litert-lm serve)
when an explicit ``LLM_BASE_URL`` is provided. Never fabricates answers when
unconfigured.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import httpx

from research_backend.config import (
    CLOUD_KEY_REQUIRED_PROVIDERS,
    PROVIDER_DEFAULT_BASE_URLS,
    Settings,
    is_loopback_host,
    is_valid_http_base_url,
)
from research_backend.http_bounds import (
    BoundedHttpBodyError,
    iter_bounded_sse_lines,
    read_bounded_response_bytes,
)
from research_backend.llm.base import (
    FinishReasonLiteral,
    LlmAuthError,
    LlmCompletionResult,
    LlmError,
    LlmMessage,
    LlmNotConfiguredError,
    LlmRateLimitError,
    LlmStreamDelta,
    LlmTimeoutError,
    LlmUpstreamError,
    LlmUsage,
    estimate_messages_tokens,
    estimate_text_tokens,
)

_STREAM_OPTIONS_REJECT_MARKERS: tuple[str, ...] = (
    "stream_options",
    "include_usage",
    "extra_forbidden",
    "unknown field",
    "unrecognized",
    "additional properties",
)
_MAX_JSON_COMPLETION_BYTES = 1_500_000
_MAX_SSE_STREAM_BYTES = 4_000_000
_MAX_SSE_LINE_CHARS = 524_288
_BEARER_SECRET_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{4,}", re.IGNORECASE)
_SK_SECRET_RE = re.compile(r"(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{8,}")


def _scrub_secrets(text: str, api_key: str = "") -> str:
    """Redact configured API keys, Bearer credentials, and sk-* tokens from error text."""
    cleaned = text
    stripped_key = api_key.strip()
    if stripped_key:
        cleaned = cleaned.replace(stripped_key, "[REDACTED]")
    cleaned = _BEARER_SECRET_RE.sub("Bearer [REDACTED]", cleaned)
    cleaned = _SK_SECRET_RE.sub("[REDACTED]", cleaned)
    return cleaned


def _valid_non_negative_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _valid_non_negative_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) and numeric >= 0.0 else None


def _normalize_finish_reason(raw: object) -> FinishReasonLiteral | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    cleaned = raw.strip().lower()
    if cleaned in {"stop", "end_turn"}:
        return "stop"
    if cleaned in {"length", "max_tokens"}:
        return "length"
    if cleaned in {"content_filter", "error"}:
        return "error"
    if cleaned in {"cancelled", "canceled"}:
        return "cancelled"
    return "stop"


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        parsed = float(header_value.strip())
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) and parsed >= 0.0 else None


def _parse_usage_dict(raw_usage: Mapping[str, Any]) -> LlmUsage | None:
    prompt_tokens = _valid_non_negative_int(raw_usage.get("prompt_tokens"))
    completion_tokens = _valid_non_negative_int(raw_usage.get("completion_tokens"))
    total_tokens = _valid_non_negative_int(raw_usage.get("total_tokens"))
    reported_cost = _valid_non_negative_float(raw_usage.get("cost"))

    if prompt_tokens is None and completion_tokens is None and total_tokens is None:
        return None

    p_tok = prompt_tokens if prompt_tokens is not None else 0
    c_tok = completion_tokens if completion_tokens is not None else 0
    t_tok = (
        total_tokens
        if total_tokens is not None and total_tokens >= p_tok + c_tok
        else (p_tok + c_tok)
    )
    return LlmUsage(
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        total_tokens=t_tok,
        reported_cost_usd=reported_cost,
        estimated=False,
    )


def _map_midstream_error(error_obj: Any, *, api_key: str = "") -> LlmError:
    code_raw: object = None
    message = "Upstream LLM stream reported an error."
    if isinstance(error_obj, Mapping):
        code_raw = error_obj.get("code") or error_obj.get("status")
        raw_msg = error_obj.get("message")
        if isinstance(raw_msg, str) and raw_msg.strip():
            message = _scrub_secrets(raw_msg.strip(), api_key)[:300]
    elif isinstance(error_obj, str) and error_obj.strip():
        message = _scrub_secrets(error_obj.strip(), api_key)[:300]

    code_str = str(code_raw).lower() if code_raw is not None else ""
    msg_lower = message.lower()

    if code_raw == 429 or "429" in code_str or "rate" in code_str or "rate limit" in msg_lower:
        return LlmRateLimitError(message)
    if code_raw in (401, 403) or "401" in code_str or "403" in code_str or "auth" in code_str:
        return LlmAuthError("Upstream LLM authentication failed.")
    if code_raw == 504 or "timeout" in code_str or "timed out" in msg_lower:
        return LlmTimeoutError(message)
    return LlmUpstreamError(message, retryable=True)


def _map_bounded_body_error(exc: BoundedHttpBodyError) -> LlmUpstreamError:
    if exc.reason == "unsupported_content_encoding":
        msg = "Upstream LLM returned unsupported Content-Encoding."
    elif exc.reason == "decoding_error":
        msg = "Upstream LLM response decompression failed."
    elif exc.reason == "line_too_long":
        msg = "Upstream LLM SSE line exceeded size limit."
    else:
        msg = "Upstream LLM response exceeded size limit."
    return LlmUpstreamError(msg, status_code=502, retryable=True)


async def _read_bounded_error_text(resp: httpx.Response, max_bytes: int = 4096) -> str:
    try:
        raw = await read_bounded_response_bytes(resp, max_bytes, truncate=True)
    except BoundedHttpBodyError:
        # Never crash or OOM on hostile/corrupt/chained-encoding 4xx/5xx error bodies;
        # let HTTP status mapping (401->LlmAuthError, 429->LlmRateLimitError, 5xx->LlmUpstreamError) proceed.
        return ""
    return raw.decode("utf-8", errors="replace")


async def _read_bounded_json_bytes(
    resp: httpx.Response,
    max_bytes: int = _MAX_JSON_COMPLETION_BYTES,
) -> bytes:
    try:
        return await read_bounded_response_bytes(resp, max_bytes, truncate=False)
    except BoundedHttpBodyError as exc:
        raise _map_bounded_body_error(exc) from exc


class OpenAICompatLlmClient:
    """Genuine async SSE client for OpenAI-compatible ``/chat/completions`` endpoints."""

    def __init__(
        self,
        *,
        provider: str = "openrouter",
        model: str = "google/gemini-2.5-flash",
        api_key: str = "",
        base_url: str = "",
        timeout_seconds: float = 45.0,
        include_usage: bool = True,
        openrouter_referer: str = "https://github.com/adrianczuczka/mobile-hybrid-ai-router",
        openrouter_app_title: str = "mobile-hybrid-ai-router",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        cleaned_provider = provider.strip().lower()
        self._provider = cleaned_provider if cleaned_provider else "openrouter"
        self._model = model.strip()
        self._api_key = (api_key or "").strip()
        self._explicit_base_url = (base_url or "").strip().rstrip("/")
        self._effective_base_url = (
            self._explicit_base_url
            or PROVIDER_DEFAULT_BASE_URLS.get(self._provider, "").rstrip("/")
        )
        self._timeout_seconds = float(timeout_seconds)
        self._include_usage = bool(include_usage)
        self._openrouter_referer = openrouter_referer.strip()
        self._openrouter_app_title = openrouter_app_title.strip()
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout_seconds, connect=min(10.0, self._timeout_seconds))
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> OpenAICompatLlmClient:
        return cls(
            provider=settings.resolved_llm_provider,
            model=settings.resolved_llm_model,
            api_key=settings.resolved_llm_api_key,
            base_url=settings.llm_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
            include_usage=settings.llm_include_usage,
            openrouter_referer=settings.llm_openrouter_site_url,
            openrouter_app_title=settings.llm_openrouter_app_name,
            http_client=http_client,
        )

    def __repr__(self) -> str:
        return (
            f"OpenAICompatLlmClient(provider={self._provider!r}, model={self._model!r}, "
            f"base_url={self._effective_base_url!r}, configured={self.is_configured})"
        )

    @property
    def provider_name(self) -> str:
        return self._provider

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def base_url(self) -> str:
        return self._effective_base_url

    @property
    def completions_url(self) -> str:
        base = self._effective_base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    @property
    def is_configured(self) -> bool:
        if not self._model:
            return False
        valid_url, hostname = is_valid_http_base_url(self._effective_base_url)
        if not valid_url:
            return False
        if self._api_key:
            return True
        if not self._explicit_base_url:
            return False
        return (
            self._provider not in CLOUD_KEY_REQUIRED_PROVIDERS
            or is_loopback_host(hostname)
        )

    def _build_headers(self, request_id: str | None) -> dict[str, str]:
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Accept-Encoding": "identity",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        if self._provider == "openrouter" or "openrouter.ai" in self._effective_base_url.lower():
            if self._openrouter_referer:
                headers["HTTP-Referer"] = self._openrouter_referer
            if self._openrouter_app_title:
                headers["X-Title"] = self._openrouter_app_title
        if request_id:
            headers["X-Request-ID"] = request_id
        return headers

    def _build_payload(
        self,
        messages: Sequence[LlmMessage],
        *,
        model: str,
        temperature: float,
        max_tokens: int | None,
        use_stream_options: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [msg.to_openai_dict() for msg in messages],
            "stream": True,
            "temperature": float(temperature),
        }
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        if use_stream_options:
            payload["stream_options"] = {"include_usage": True}
        return payload

    async def stream_chat(
        self,
        messages: Sequence[LlmMessage],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        request_id: str | None = None,
    ) -> AsyncIterator[LlmStreamDelta]:
        if not self.is_configured:
            raise LlmNotConfiguredError()

        resolved_model = (model or "").strip() or self._model
        headers = self._build_headers(request_id)
        start_perf = time.perf_counter()

        max_attempts = 2 if self._include_usage else 1
        for attempt in range(max_attempts):
            use_stream_options = self._include_usage and attempt == 0
            payload = self._build_payload(
                messages,
                model=resolved_model,
                temperature=temperature,
                max_tokens=max_tokens,
                use_stream_options=use_stream_options,
            )

            try:
                async with self._client.stream(
                    "POST",
                    self.completions_url,
                    headers=headers,
                    json=payload,
                    timeout=self._timeout_seconds,
                ) as resp:
                    status = resp.status_code
                    if status >= 400:
                        error_body = await _read_bounded_error_text(resp)
                        body_lower = error_body.lower()
                        if (
                            status in (400, 422)
                            and use_stream_options
                            and any(marker in body_lower for marker in _STREAM_OPTIONS_REJECT_MARKERS)
                        ):
                            continue
                        if status in (401, 403):
                            raise LlmAuthError("Upstream LLM authentication failed.")
                        if status == 429:
                            retry_after = _parse_retry_after(resp.headers.get("retry-after"))
                            raise LlmRateLimitError(
                                "Upstream LLM provider rate-limited this request.",
                                retry_after_s=retry_after,
                            )
                        if status >= 500:
                            raise LlmUpstreamError(
                                f"Upstream LLM server error (HTTP {status}).",
                                status_code=502,
                                retryable=True,
                            )
                        raise LlmUpstreamError(
                            f"Upstream LLM rejected request (HTTP {status}).",
                            status_code=502,
                            retryable=False,
                        )

                    content_type = (
                        resp.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                    )
                    if content_type == "application/json" or content_type.endswith("+json"):
                        raw_json_bytes = await _read_bounded_json_bytes(resp)
                        try:
                            json_obj = json.loads(raw_json_bytes.decode("utf-8", errors="replace"))
                        except json.JSONDecodeError as exc:
                            raise LlmUpstreamError(
                                "Upstream LLM returned invalid JSON payload.",
                                status_code=502,
                                retryable=True,
                            ) from exc
                        if not isinstance(json_obj, Mapping):
                            raise LlmUpstreamError(
                                "Upstream LLM returned unexpected JSON payload.",
                                status_code=502,
                                retryable=True,
                            )
                        raw_json_err = json_obj.get("error")
                        if raw_json_err:
                            raise _map_midstream_error(raw_json_err, api_key=self._api_key)

                        json_choices = json_obj.get("choices")
                        if (
                            isinstance(json_choices, list)
                            and json_choices
                            and isinstance(json_choices[0], Mapping)
                        ):
                            first_json_choice = json_choices[0]
                            msg_obj = first_json_choice.get("message")
                            content_val = (
                                msg_obj.get("content") if isinstance(msg_obj, Mapping) else None
                            )
                            if isinstance(content_val, str):
                                norm_fr = _normalize_finish_reason(
                                    first_json_choice.get("finish_reason")
                                )
                                raw_json_usage = json_obj.get("usage")
                                parsed_json_usage = (
                                    _parse_usage_dict(raw_json_usage)
                                    if isinstance(raw_json_usage, Mapping) and raw_json_usage
                                    else None
                                )
                                ttft_ms = (time.perf_counter() - start_perf) * 1000.0
                                if content_val:
                                    yield LlmStreamDelta(text=content_val, llm_ttft_ms=ttft_ms)
                                if parsed_json_usage is None:
                                    est_p = estimate_messages_tokens(messages)
                                    est_c = estimate_text_tokens(content_val)
                                    parsed_json_usage = LlmUsage(
                                        prompt_tokens=est_p,
                                        completion_tokens=est_c,
                                        total_tokens=est_p + est_c,
                                        reported_cost_usd=None,
                                        estimated=True,
                                    )
                                yield LlmStreamDelta(
                                    text="",
                                    finish_reason=norm_fr or "stop",
                                    usage=parsed_json_usage,
                                    llm_ttft_ms=ttft_ms,
                                    is_final=True,
                                )
                                return

                        raise LlmUpstreamError(
                            "Upstream LLM returned unexpected JSON payload.",
                            status_code=502,
                            retryable=True,
                        )

                    accumulated_parts: list[str] = []
                    llm_ttft_ms: float | None = None
                    finish_reason: FinishReasonLiteral | None = None
                    parsed_usage: LlmUsage | None = None
                    pending_data: list[str] = []
                    pending_data_chars = 0

                    def _process_chunk(chunk_obj: Mapping[str, Any]) -> str:
                        nonlocal finish_reason, parsed_usage

                        raw_err = chunk_obj.get("error")
                        if raw_err:
                            raise _map_midstream_error(raw_err, api_key=self._api_key)

                        raw_usage = chunk_obj.get("usage")
                        if isinstance(raw_usage, Mapping) and raw_usage:
                            maybe_usage = _parse_usage_dict(raw_usage)
                            if maybe_usage is not None:
                                parsed_usage = maybe_usage

                        choices = chunk_obj.get("choices")
                        if isinstance(choices, list) and choices:
                            first_choice = choices[0]
                            if isinstance(first_choice, Mapping):
                                normalized_fr = _normalize_finish_reason(
                                    first_choice.get("finish_reason")
                                )
                                if normalized_fr is not None:
                                    finish_reason = normalized_fr
                                delta_obj = first_choice.get("delta")
                                if isinstance(delta_obj, Mapping):
                                    content = delta_obj.get("content")
                                    if isinstance(content, str) and content:
                                        return content
                        return ""

                    def _try_flush_pending(buf: list[str]) -> str:
                        nonlocal pending_data_chars
                        if not buf:
                            pending_data_chars = 0
                            return ""
                        joined = "\n".join(buf)
                        buf.clear()
                        pending_data_chars = 0
                        try:
                            parsed_obj = json.loads(joined)
                        except json.JSONDecodeError:
                            return ""
                        if isinstance(parsed_obj, Mapping):
                            return _process_chunk(parsed_obj)
                        return ""

                    async for raw_line in iter_bounded_sse_lines(
                        resp,
                        max_total_bytes=_MAX_SSE_STREAM_BYTES,
                        max_line_chars=_MAX_SSE_LINE_CHARS,
                    ):
                        if raw_line == "":
                            flushed_text = _try_flush_pending(pending_data)
                            if flushed_text:
                                if llm_ttft_ms is None:
                                    llm_ttft_ms = (time.perf_counter() - start_perf) * 1000.0
                                accumulated_parts.append(flushed_text)
                                yield LlmStreamDelta(text=flushed_text, llm_ttft_ms=llm_ttft_ms)
                            continue

                        if raw_line.startswith(":"):
                            # SSE comment / keepalive (e.g. ": OPENROUTER PROCESSING")
                            continue

                        if not raw_line.startswith("data:"):
                            continue

                        data_payload = raw_line[5:]
                        if data_payload.startswith(" "):
                            data_payload = data_payload[1:]

                        if data_payload.strip() == "[DONE]":
                            flushed_text = _try_flush_pending(pending_data)
                            if flushed_text:
                                if llm_ttft_ms is None:
                                    llm_ttft_ms = (time.perf_counter() - start_perf) * 1000.0
                                accumulated_parts.append(flushed_text)
                                yield LlmStreamDelta(text=flushed_text, llm_ttft_ms=llm_ttft_ms)
                            break

                        if not pending_data:
                            try:
                                parsed_obj = json.loads(data_payload)
                            except json.JSONDecodeError:
                                pending_data_chars += len(data_payload) + 1
                                if pending_data_chars > _MAX_SSE_LINE_CHARS:
                                    raise LlmUpstreamError(
                                        "Upstream LLM SSE event exceeded size limit.",
                                        status_code=502,
                                        retryable=True,
                                    ) from None
                                pending_data.append(data_payload)
                                continue
                            if isinstance(parsed_obj, Mapping):
                                delta_text = _process_chunk(parsed_obj)
                                if delta_text:
                                    if llm_ttft_ms is None:
                                        llm_ttft_ms = (time.perf_counter() - start_perf) * 1000.0
                                    accumulated_parts.append(delta_text)
                                    yield LlmStreamDelta(text=delta_text, llm_ttft_ms=llm_ttft_ms)
                        else:
                            pending_data_chars += len(data_payload) + 1
                            if pending_data_chars > _MAX_SSE_LINE_CHARS:
                                raise LlmUpstreamError(
                                    "Upstream LLM SSE event exceeded size limit.",
                                    status_code=502,
                                    retryable=True,
                                )
                            pending_data.append(data_payload)

                    # Flush any remaining buffered JSON payload at EOF
                    trailing_text = _try_flush_pending(pending_data)
                    if trailing_text:
                        if llm_ttft_ms is None:
                            llm_ttft_ms = (time.perf_counter() - start_perf) * 1000.0
                        accumulated_parts.append(trailing_text)
                        yield LlmStreamDelta(text=trailing_text, llm_ttft_ms=llm_ttft_ms)

                    full_text = "".join(accumulated_parts)
                    if parsed_usage is None:
                        est_prompt = estimate_messages_tokens(messages)
                        est_completion = estimate_text_tokens(full_text)
                        final_usage = LlmUsage(
                            prompt_tokens=est_prompt,
                            completion_tokens=est_completion,
                            total_tokens=est_prompt + est_completion,
                            reported_cost_usd=None,
                            estimated=True,
                        )
                    else:
                        final_usage = parsed_usage

                    final_ttft_ms = (
                        llm_ttft_ms
                        if llm_ttft_ms is not None
                        else (time.perf_counter() - start_perf) * 1000.0
                    )
                    yield LlmStreamDelta(
                        text="",
                        finish_reason=finish_reason or "stop",
                        usage=final_usage,
                        llm_ttft_ms=final_ttft_ms,
                        is_final=True,
                    )
                    return

            except LlmError:
                raise
            except BoundedHttpBodyError as exc:
                raise _map_bounded_body_error(exc) from exc
            except httpx.TimeoutException as exc:
                raise LlmTimeoutError("Upstream LLM request timed out.") from exc
            except httpx.HTTPError as exc:
                raise LlmUpstreamError(
                    "Upstream LLM network transport error.",
                    status_code=502,
                    retryable=True,
                ) from exc

    async def complete_chat(
        self,
        messages: Sequence[LlmMessage],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        request_id: str | None = None,
    ) -> LlmCompletionResult:
        start_perf = time.perf_counter()
        resolved_model = (model or "").strip() or self._model
        parts: list[str] = []
        final_usage: LlmUsage | None = None
        finish_reason: FinishReasonLiteral = "stop"
        llm_ttft_ms: float | None = None

        async for delta in self.stream_chat(
            messages,
            model=resolved_model,
            temperature=temperature,
            max_tokens=max_tokens,
            request_id=request_id,
        ):
            if delta.text:
                parts.append(delta.text)
            if delta.llm_ttft_ms is not None and llm_ttft_ms is None:
                llm_ttft_ms = delta.llm_ttft_ms
            if delta.is_final:
                if delta.usage is not None:
                    final_usage = delta.usage
                if delta.finish_reason is not None:
                    finish_reason = delta.finish_reason
                if delta.llm_ttft_ms is not None:
                    llm_ttft_ms = delta.llm_ttft_ms

        total_ms = (time.perf_counter() - start_perf) * 1000.0
        full_text = "".join(parts)
        if final_usage is None:
            est_prompt = estimate_messages_tokens(messages)
            est_completion = estimate_text_tokens(full_text)
            final_usage = LlmUsage(
                prompt_tokens=est_prompt,
                completion_tokens=est_completion,
                total_tokens=est_prompt + est_completion,
                reported_cost_usd=None,
                estimated=True,
            )

        return LlmCompletionResult(
            text=full_text,
            usage=final_usage,
            finish_reason=finish_reason,
            llm_ttft_ms=min(llm_ttft_ms if llm_ttft_ms is not None else total_ms, total_ms),
            total_ms=total_ms,
            provider=self._provider,
            model=resolved_model,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
