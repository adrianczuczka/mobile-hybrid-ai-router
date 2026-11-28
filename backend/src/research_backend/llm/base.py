"""Core LLM client protocol, immutable streaming DTOs, and typed error hierarchy."""

from __future__ import annotations

import math
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from router_core import trim_portable

FinishReasonLiteral = Literal["stop", "length", "error", "cancelled"]
RoleLiteral = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class LlmMessage:
    """Single chat completion message."""

    role: RoleLiteral
    content: str

    def to_openai_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True, slots=True)
class LlmUsage:
    """Token counts and optional provider-reported USD cost for an LLM call."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    reported_cost_usd: float | None = None
    estimated: bool = False


@dataclass(frozen=True, slots=True)
class LlmStreamDelta:
    """Incremental chunk or final summary emitted by ``LlmClient.stream_chat``."""

    text: str = ""
    finish_reason: FinishReasonLiteral | None = None
    usage: LlmUsage | None = None
    llm_ttft_ms: float | None = None
    is_final: bool = False


@dataclass(frozen=True, slots=True)
class LlmCompletionResult:
    """Aggregated non-streaming completion built from ``LlmClient.stream_chat``."""

    text: str
    usage: LlmUsage
    finish_reason: FinishReasonLiteral
    llm_ttft_ms: float
    total_ms: float
    provider: str
    model: str


class LlmError(Exception):
    """Typed upstream or configuration error mapped directly to API ``ErrorEnvelope``."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "UPSTREAM_ERROR",
        status_code: int = 502,
        retryable: bool = True,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.retryable = retryable


class LlmNotConfiguredError(LlmError):
    """Raised when live LLM synthesis is requested without a configured provider."""

    def __init__(
        self,
        message: str = (
            "Cloud LLM provider is not configured. Set LLM_API_KEY (or explicit local "
            "LLM_BASE_URL for Ollama/LiteRT-LM) before calling /v1/research."
        ),
    ) -> None:
        super().__init__(
            message,
            code="LLM_PROVIDER_UNCONFIGURED",
            status_code=503,
            retryable=False,
        )


class LlmAuthError(LlmError):
    """Raised when the upstream LLM provider rejects credentials (HTTP 401/403)."""

    def __init__(self, message: str = "Upstream LLM authentication failed.") -> None:
        super().__init__(
            message,
            code="AUTH_ERROR",
            status_code=502,
            retryable=False,
        )


class LlmRateLimitError(LlmError):
    """Raised when the upstream LLM provider rate-limits the request (HTTP 429)."""

    def __init__(
        self,
        message: str = "Upstream LLM provider rate-limited this request.",
        *,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(
            message,
            code="UPSTREAM_RATE_LIMIT",
            status_code=429,
            retryable=True,
        )
        self.retry_after_s = retry_after_s


class LlmTimeoutError(LlmError):
    """Raised when an upstream LLM call exceeds its timeout budget."""

    def __init__(self, message: str = "Upstream LLM request timed out.") -> None:
        super().__init__(
            message,
            code="UPSTREAM_TIMEOUT",
            status_code=504,
            retryable=True,
        )


class LlmUpstreamError(LlmError):
    """Raised on upstream LLM 4xx/5xx HTTP errors or transport failures."""

    def __init__(
        self,
        message: str = "Upstream LLM request failed.",
        *,
        status_code: int = 502,
        retryable: bool = True,
    ) -> None:
        super().__init__(
            message,
            code="UPSTREAM_ERROR",
            status_code=status_code,
            retryable=retryable,
        )


@runtime_checkable
class LlmClient(Protocol):
    """Platform-agnostic async streaming LLM client protocol."""

    @property
    def provider_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    @property
    def is_configured(self) -> bool: ...

    def stream_chat(
        self,
        messages: Sequence[LlmMessage],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        request_id: str | None = None,
    ) -> AsyncIterator[LlmStreamDelta]: ...

    async def complete_chat(
        self,
        messages: Sequence[LlmMessage],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        request_id: str | None = None,
    ) -> LlmCompletionResult: ...

    async def aclose(self) -> None: ...


def estimate_text_tokens(text: str) -> int:
    """Deterministic ~4 chars/token fallback aligned with ``router_core``."""
    trimmed = trim_portable(text)
    if not trimmed:
        return 0
    return max(1, int(math.ceil(len(trimmed) / 4.0)))


def estimate_messages_tokens(messages: Sequence[LlmMessage]) -> int:
    """Estimate prompt token count across chat messages including role framing."""
    total = 0
    for message in messages:
        total += 4 + estimate_text_tokens(message.content)
    return total
