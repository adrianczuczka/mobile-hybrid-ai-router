"""Shared test fixtures, Draft 2020-12 schema validators, SSE parser, and test-only doubles.

All test doubles (``StubLlmClient``, ``StubSearchProvider``, ``StubPageFetcher``)
live strictly inside ``backend/tests/`` — zero canned/fake LLM code exists in
``backend/src/``.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from jsonschema import Draft202012Validator

from research_backend.config import Settings
from research_backend.fetcher import FetchedPage, SafePageFetcher
from research_backend.llm.base import (
    FinishReasonLiteral,
    LlmCompletionResult,
    LlmError,
    LlmMessage,
    LlmNotConfiguredError,
    LlmStreamDelta,
    LlmUsage,
)
from research_backend.main import create_app
from research_backend.search.base import SearchHit
from research_backend.search.composite import CompositeSearchProvider
from router_core import HybridRouterEngine

REPO_ROOT = Path(__file__).resolve().parents[2]
RESEARCH_API_SCHEMA_PATH = REPO_ROOT / "shared" / "schemas" / "research_api.schema.json"
ROUTING_DECISION_SCHEMA_PATH = REPO_ROOT / "shared" / "schemas" / "routing_decision.schema.json"

_RESEARCH_API_SCHEMA: dict[str, Any] = json.loads(
    RESEARCH_API_SCHEMA_PATH.read_text(encoding="utf-8")
)
_ROUTING_DECISION_SCHEMA: dict[str, Any] = json.loads(
    ROUTING_DECISION_SCHEMA_PATH.read_text(encoding="utf-8")
)


def validate_api_schema(payload: Any, def_name: str) -> None:
    """Validate ``payload`` strictly against ``shared/schemas/research_api.schema.json#/$defs/<def_name>``."""
    sub_schema = {
        "$schema": _RESEARCH_API_SCHEMA["$schema"],
        "$defs": _RESEARCH_API_SCHEMA["$defs"],
        "$ref": f"#/$defs/{def_name}",
    }
    validator = Draft202012Validator(sub_schema)
    errors = sorted(validator.iter_errors(payload), key=lambda err: list(err.path))
    if errors:
        formatted = "; ".join(
            f"{'.'.join(str(p) for p in err.path) or '<root>'}: {err.message}"
            for err in errors[:5]
        )
        raise AssertionError(f"Schema validation failed for {def_name}: {formatted}")


def validate_routing_decision(payload: Any) -> None:
    """Validate ``payload`` strictly against ``shared/schemas/routing_decision.schema.json``."""
    validator = Draft202012Validator(_ROUTING_DECISION_SCHEMA)
    errors = sorted(validator.iter_errors(payload), key=lambda err: list(err.path))
    if errors:
        formatted = "; ".join(
            f"{'.'.join(str(p) for p in err.path) or '<root>'}: {err.message}"
            for err in errors[:5]
        )
        raise AssertionError(f"routing_decision schema validation failed: {formatted}")


def parse_sse_wire(body_text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse SSE wire frames (``event: ...\\ndata: ...\\n\\n``) into ``(event_name, json_dict)``."""
    events: list[tuple[str, dict[str, Any]]] = []
    normalized = body_text.replace("\r\n", "\n")
    for raw_block in normalized.split("\n\n"):
        block = raw_block.strip()
        if not block:
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                payload = line[len("data:") :]
                if payload.startswith(" "):
                    payload = payload[1:]
                data_lines.append(payload)
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


class StubLlmClient:
    """Deterministic in-memory ``LlmClient`` double for offline tests ONLY."""

    def __init__(
        self,
        *,
        provider: str = "openrouter",
        model: str = "google/gemini-2.5-flash",
        configured: bool = True,
        chunks: Sequence[str] = ("LiteRT-LM enables fast on-device inference [1]. ", "Hybrid routing escalates complex research [2]."),
        usage: LlmUsage | None = None,
        finish_reason: FinishReasonLiteral = "stop",
        fail_after_chunks: int | None = None,
        error_to_raise: LlmError | Exception | None = None,
    ) -> None:
        self._provider = provider
        self._model = model
        self._configured = configured
        self._chunks = list(chunks)
        self._usage = usage or LlmUsage(
            prompt_tokens=120,
            completion_tokens=45,
            total_tokens=165,
            reported_cost_usd=None,
            estimated=False,
        )
        self._finish_reason = finish_reason
        self._fail_after_chunks = fail_after_chunks
        self._error_to_raise = error_to_raise
        self.received_messages: list[list[LlmMessage]] = []
        self.received_models: list[str | None] = []

    @property
    def provider_name(self) -> str:
        return self._provider

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def is_configured(self) -> bool:
        return self._configured

    async def stream_chat(
        self,
        messages: Sequence[LlmMessage],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        request_id: str | None = None,
    ) -> AsyncIterator[LlmStreamDelta]:
        if not self._configured:
            raise LlmNotConfiguredError()
        self.received_messages.append(list(messages))
        self.received_models.append(model)

        for emitted, chunk in enumerate(self._chunks):
            if self._fail_after_chunks is not None and emitted >= self._fail_after_chunks:
                assert self._error_to_raise is not None
                raise self._error_to_raise
            yield LlmStreamDelta(text=chunk, llm_ttft_ms=12.5)

        if self._error_to_raise is not None and self._fail_after_chunks is None:
            raise self._error_to_raise

        yield LlmStreamDelta(
            text="",
            finish_reason=self._finish_reason,
            usage=self._usage,
            llm_ttft_ms=12.5,
            is_final=True,
        )

    async def complete_chat(
        self,
        messages: Sequence[LlmMessage],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        request_id: str | None = None,
    ) -> LlmCompletionResult:
        parts: list[str] = []
        final_usage = self._usage
        async for delta in self.stream_chat(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            request_id=request_id,
        ):
            if delta.text:
                parts.append(delta.text)
            if delta.is_final and delta.usage is not None:
                final_usage = delta.usage
        return LlmCompletionResult(
            text="".join(parts),
            usage=final_usage,
            finish_reason=self._finish_reason,
            llm_ttft_ms=12.5,
            total_ms=25.0,
            provider=self._provider,
            model=model or self._model,
        )

    async def aclose(self) -> None:
        return None


class StubSearchProvider:
    """Deterministic in-memory ``SearchProvider`` double for offline tests ONLY."""

    def __init__(
        self,
        *,
        name: str = "wikipedia",
        cost_per_query_usd: float = 0.0,
        available: bool = True,
        hits: Sequence[SearchHit] | None = None,
        error: Exception | None = None,
        advanced_cost_usd: float | None = None,
    ) -> None:
        self._name = name
        self._cost = cost_per_query_usd
        self._advanced_cost = advanced_cost_usd
        self._available = available
        self._hits = list(hits) if hits is not None else []
        self._error = error
        self.received_queries: list[str] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def cost_per_query_usd(self) -> float:
        return self._cost

    @property
    def is_available(self) -> bool:
        return self._available

    def pricing_key_for_depth(self, search_depth: str) -> str:
        if self._name == "tavily":
            return "tavily_advanced" if search_depth == "advanced" else "tavily_basic"
        return self._name

    def cost_for_depth(self, search_depth: str) -> float:
        if search_depth == "advanced" and self._advanced_cost is not None:
            return self._advanced_cost
        return self._cost

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        search_depth: str = "basic",
    ) -> list[SearchHit]:
        self.received_queries.append(query)
        if self._error is not None:
            raise self._error
        return self._hits[:max_results]

    async def aclose(self) -> None:
        return None


class StubPageFetcher(SafePageFetcher):
    """Deterministic in-memory ``SafePageFetcher`` double for offline API tests ONLY."""

    def __init__(self, pages: dict[str, FetchedPage] | None = None) -> None:
        super().__init__(transport=httpx.MockTransport(lambda req: httpx.Response(200)))
        self._pages = pages or {}
        self.requested_urls: list[str] = []

    async def fetch(self, url: str) -> FetchedPage:
        self.requested_urls.append(url)
        if url in self._pages:
            return self._pages[url]
        return FetchedPage(
            url=url,
            final_url=url,
            ok=True,
            status_code=200,
            content_type="text/html",
            title="Mocked Source",
            text=f"Extracted reference content for {url}.",
            bytes_read=128,
        )


@pytest.fixture(scope="session")
def router_engine() -> HybridRouterEngine:
    return HybridRouterEngine.default()


@pytest.fixture
def unconfigured_settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="openrouter",
        llm_api_key=None,
        openrouter_api_key=None,
        openai_api_key=None,
        gemini_api_key=None,
        llm_base_url="",
        llm_model="google/gemini-2.5-flash",
    )


@pytest.fixture
def sample_hits() -> list[SearchHit]:
    return [
        SearchHit(
            title="Google AI Edge LiteRT-LM Guide",
            url="https://developer.android.com/ai/litert-lm",
            snippet="LiteRT-LM runs quantized LLMs directly on Android GPU and CPU backends.",
            provider="wikipedia",
            score=0.92,
            rank=1,
            domain="developer.android.com",
        ),
        SearchHit(
            title="Hybrid On-Device and Cloud AI Routing",
            url="https://arxiv.org/abs/2601.12345",
            snippet="Calibrated hybrid routers balance accuracy, latency, battery, and cloud spend.",
            provider="arxiv",
            score=0.87,
            rank=2,
            domain="arxiv.org",
        ),
    ]


@pytest.fixture
def configured_app_bundle(
    router_engine: HybridRouterEngine,
    unconfigured_settings: Settings,
    sample_hits: list[SearchHit],
) -> dict[str, Any]:
    stub_llm = StubLlmClient()
    stub_search = StubSearchProvider(name="wikipedia", hits=sample_hits)
    composite = CompositeSearchProvider([stub_search])
    stub_fetcher = StubPageFetcher()
    app = create_app(
        settings=unconfigured_settings,
        router_engine=router_engine,
        llm_client=stub_llm,
        search_provider=composite,
        page_fetcher=stub_fetcher,
    )
    return {
        "app": app,
        "llm": stub_llm,
        "search": stub_search,
        "composite": composite,
        "fetcher": stub_fetcher,
    }
