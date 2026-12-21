"""Platform-agnostic FastAPI application exposing the ``/v1`` REST and SSE wire contract.

Provides:
- ``GET  /v1/health``
- ``GET  /v1/models``
- ``POST /v1/route/explain``
- ``POST /v1/research``
- ``POST /v1/research/stream`` (SSE over POST)

Enforces strict Draft 2020-12 schema compliance, ``X-Request-ID`` propagation
via pure ASGI middleware, structured ``ErrorEnvelope`` JSON on all pre-stream
4xx/5xx responses (including HTTP 503 ``LLM_PROVIDER_UNCONFIGURED`` with zero
fake answers), and flat ``SseErrorEvent`` frames on mid-stream SSE errors.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Annotated, Any
from uuid import uuid4

import uvicorn
from fastapi import Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from research_backend.accounting import UsageAccountant, build_models_response
from research_backend.agent import ResearchAgent
from research_backend.citations import SourceCandidate, build_citations_with_excerpts
from research_backend.config import Settings, get_settings
from research_backend.fetcher import (
    FetchedPage,
    SafePageFetcher,
    SsrfBlockedError,
    validate_url_syntax,
)
from research_backend.llm.base import LlmClient, LlmError, LlmNotConfiguredError
from research_backend.llm.openai_compat import OpenAICompatLlmClient
from research_backend.planner import strip_redacted_placeholders
from research_backend.rate_limit import SearchExtractRateLimiter
from research_backend.schemas import (
    ErrorCode,
    ErrorDetail,
    ErrorEnvelope,
    HealthResponse,
    ModelsResponse,
    ResearchRequest,
    ResearchResponse,
    RouteExplainRequest,
    RouteExplainResponse,
    SearchExtractRequest,
    SearchExtractResponse,
    SearchExtractResultItem,
    SearchStatus,
    SseErrorEvent,
    format_sse_event,
)
from research_backend.search.base import SearchHit
from research_backend.search.composite import CompositeSearchProvider, build_search_provider
from router_core import HybridRouterEngine

logger = logging.getLogger("research_backend")

_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$", re.ASCII)


class ApiError(Exception):
    """Application-level HTTP error serialized as ``ErrorEnvelope``."""

    def __init__(
        self,
        status_code: int,
        code: ErrorCode,
        message: str,
        *,
        retryable: bool = False,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.code = code
        self.message = message
        self.retryable = bool(retryable)
        self.headers = dict(headers) if headers else {}


def _generate_request_id() -> str:
    return f"req_{uuid4().hex[:16]}"


def _sanitize_request_id(raw: str | None) -> str:
    if raw is not None:
        candidate = raw.strip()
        if _SAFE_REQUEST_ID_RE.match(candidate):
            return candidate
    return _generate_request_id()


def _get_request_id(request: Request) -> str:
    existing = getattr(request.state, "request_id", None)
    if isinstance(existing, str) and existing:
        return existing
    req_id = _sanitize_request_id(request.headers.get("x-request-id"))
    request.state.request_id = req_id
    return req_id


def _resolve_research_request_id(request: Request, body_request_id: str | None) -> str:
    """Use body ``request_id`` only when valid; otherwise preserve ``X-Request-ID``."""
    if body_request_id is not None:
        candidate = body_request_id.strip()
        if _SAFE_REQUEST_ID_RE.match(candidate):
            return candidate
    return _get_request_id(request)


def _error_response(
    *,
    status_code: int,
    code: ErrorCode,
    message: str,
    retryable: bool,
    request_id: str,
    extra_headers: dict[str, str] | None = None,
) -> JSONResponse:
    envelope = ErrorEnvelope(
        error=ErrorDetail(
            code=code,
            message=message or "Request failed.",
            retryable=retryable,
            request_id=request_id or _generate_request_id(),
        )
    )
    response_headers = {"X-Request-ID": envelope.error.request_id}
    if extra_headers:
        response_headers.update(extra_headers)
    return JSONResponse(
        status_code=status_code,
        content=envelope.model_dump(mode="json"),
        headers=response_headers,
    )


def _extract_client_ip(request: Request) -> str:
    forwarded_for = request.headers.get("x-forwarded-for", "").strip()
    if forwarded_for:
        first_hop = forwarded_for.split(",", 1)[0].strip()
        if first_hop:
            return first_hop
    if request.client is not None and request.client.host:
        return request.client.host
    return "unknown"


def _map_http_status_to_error_code(status_code: int) -> tuple[ErrorCode, bool]:
    if status_code in (401, 403):
        return ErrorCode.AUTH_ERROR, False
    if status_code == 429:
        return ErrorCode.RATE_LIMITED, True
    if status_code == 503:
        return ErrorCode.SERVICE_UNAVAILABLE, True
    if status_code == 504:
        return ErrorCode.UPSTREAM_TIMEOUT, True
    if status_code == 502:
        return ErrorCode.UPSTREAM_ERROR, True
    if 400 <= status_code < 500:
        return ErrorCode.VALIDATION_ERROR, False
    return ErrorCode.INTERNAL_ERROR, False


def _format_validation_error_message(exc: RequestValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors()[:5]:
        loc = ".".join(str(piece) for piece in err.get("loc", ()) if piece != "body")
        msg = str(err.get("msg", "invalid value"))
        parts.append(f"{loc}: {msg}" if loc else msg)
    summary = "; ".join(parts)
    return summary[:500] if summary else "Request validation failed."


class RequestIdMiddleware:
    """Pure ASGI middleware guaranteeing ``X-Request-ID`` without buffering SSE streams."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming_id: str | None = None
        for header_name, header_val in scope.get("headers", ()):
            if header_name.lower() == b"x-request-id":
                try:
                    incoming_id = header_val.decode("ascii")
                except UnicodeDecodeError:
                    incoming_id = None
                break

        request_id = _sanitize_request_id(incoming_id)
        state = scope.setdefault("state", {})
        state["request_id"] = request_id

        async def _send_with_request_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers: list[tuple[bytes, bytes]] = list(message.get("headers", ()))
                has_req_id = any(name.lower() == b"x-request-id" for name, _ in headers)
                if not has_req_id:
                    active_id = str(scope.get("state", {}).get("request_id") or request_id)
                    headers.append((b"x-request-id", active_id.encode("ascii")))
                    message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, _send_with_request_id)


@dataclass
class AppContainer:
    """Dependency container attached eagerly to ``app.state.container``."""

    settings: Settings
    router_engine: HybridRouterEngine
    llm_client: LlmClient
    search_provider: CompositeSearchProvider
    page_fetcher: SafePageFetcher
    accountant: UsageAccountant
    agent: ResearchAgent
    search_extract_rate_limiter: SearchExtractRateLimiter
    owned_resources: list[Any] = field(default_factory=list)

    async def aclose(self) -> None:
        for resource in self.owned_resources:
            aclose_fn = getattr(resource, "aclose", None)
            if callable(aclose_fn):
                try:
                    await aclose_fn()
                except Exception:
                    logger.warning("Error closing backend resource %r", resource, exc_info=True)


def _check_optional_bearer_auth(request: Request, container: AppContainer) -> None:
    expected = container.settings.resolved_api_auth_token
    if not expected:
        return
    auth_header = request.headers.get("authorization", "")
    scheme, sep, token = auth_header.partition(" ")
    if not sep or scheme.lower() != "bearer":
        raise ApiError(
            401,
            ErrorCode.AUTH_ERROR,
            "Missing or malformed Authorization bearer token.",
            retryable=False,
        )
    provided = token.strip()
    if not provided or not hmac.compare_digest(
        provided.encode("utf-8"),
        expected.encode("utf-8"),
    ):
        raise ApiError(
            401,
            ErrorCode.AUTH_ERROR,
            "Invalid Authorization bearer token.",
            retryable=False,
        )


def get_container(request: Request) -> AppContainer:
    container: AppContainer = request.app.state.container
    return container


def create_app(
    *,
    settings: Settings | None = None,
    router_engine: HybridRouterEngine | None = None,
    llm_client: LlmClient | None = None,
    search_provider: CompositeSearchProvider | None = None,
    page_fetcher: SafePageFetcher | None = None,
    search_extract_rate_limiter: SearchExtractRateLimiter | None = None,
) -> FastAPI:
    """Build and eagerly wire the platform-agnostic FastAPI ``/v1`` application."""
    resolved_settings = settings or get_settings()
    resolved_engine = router_engine or HybridRouterEngine.from_directory(
        resolved_settings.router_artifacts_dir,
        verify_sha256=True,
    )

    owned: list[Any] = []
    if llm_client is None:
        resolved_llm: LlmClient = OpenAICompatLlmClient.from_settings(resolved_settings)
        owned.append(resolved_llm)
    else:
        resolved_llm = llm_client

    if search_provider is None:
        resolved_search = build_search_provider(resolved_settings)
        owned.append(resolved_search)
    else:
        resolved_search = search_provider

    if page_fetcher is None:
        resolved_fetcher = SafePageFetcher(
            timeout_s=resolved_settings.fetch_timeout_seconds,
            max_bytes=resolved_settings.fetch_max_bytes,
            max_redirects=resolved_settings.fetch_max_redirects,
            max_concurrency=resolved_settings.fetch_max_concurrent,
            max_extracted_chars=resolved_settings.fetch_max_extract_chars,
        )
        owned.append(resolved_fetcher)
    else:
        resolved_fetcher = page_fetcher

    accountant = UsageAccountant(resolved_engine.pricing)
    agent = ResearchAgent(
        llm_client=resolved_llm,
        search_provider=resolved_search,
        page_fetcher=resolved_fetcher,
        accountant=accountant,
        settings=resolved_settings,
        router_engine=resolved_engine,
    )
    resolved_rate_limiter = search_extract_rate_limiter or SearchExtractRateLimiter(
        per_ip_per_minute=resolved_settings.search_extract_rate_limit_per_ip_per_minute,
        daily_global_cap=resolved_settings.search_extract_daily_global_cap,
    )
    container = AppContainer(
        settings=resolved_settings,
        router_engine=resolved_engine,
        llm_client=resolved_llm,
        search_provider=resolved_search,
        page_fetcher=resolved_fetcher,
        accountant=accountant,
        agent=agent,
        search_extract_rate_limiter=resolved_rate_limiter,
        owned_resources=owned,
    )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            active_container: AppContainer = fastapi_app.state.container
            await active_container.aclose()

    fastapi_app = FastAPI(
        title="Mobile Hybrid AI Router — Cloud Research Backend",
        version=resolved_settings.app_version,
        lifespan=lifespan,
    )
    fastapi_app.state.container = container

    # CORS first, then RequestIdMiddleware outermost so every response has X-Request-ID.
    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )
    fastapi_app.add_middleware(RequestIdMiddleware)

    # --- Structured ErrorEnvelope Exception Handlers ---
    @fastapi_app.exception_handler(ApiError)
    async def _handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
        return _error_response(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            retryable=exc.retryable,
            request_id=_get_request_id(request),
            extra_headers=exc.headers,
        )

    @fastapi_app.exception_handler(LlmError)
    async def _handle_llm_error(request: Request, exc: LlmError) -> JSONResponse:
        try:
            err_code = ErrorCode(exc.code)
        except ValueError:
            err_code = ErrorCode.UPSTREAM_ERROR
        return _error_response(
            status_code=exc.status_code,
            code=err_code,
            message=exc.message,
            retryable=exc.retryable,
            request_id=_get_request_id(request),
        )

    @fastapi_app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        return _error_response(
            status_code=422,
            code=ErrorCode.VALIDATION_ERROR,
            message=_format_validation_error_message(exc),
            retryable=False,
            request_id=_get_request_id(request),
        )

    @fastapi_app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        err_code, retryable = _map_http_status_to_error_code(exc.status_code)
        detail = exc.detail if isinstance(exc.detail, str) and exc.detail.strip() else "HTTP error."
        return _error_response(
            status_code=exc.status_code,
            code=err_code,
            message=detail,
            retryable=retryable,
            request_id=_get_request_id(request),
        )

    @fastapi_app.exception_handler(Exception)
    async def _handle_unexpected_exception(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception for request_id=%s", _get_request_id(request))
        return _error_response(
            status_code=500,
            code=ErrorCode.INTERNAL_ERROR,
            message="Internal server error.",
            retryable=False,
            request_id=_get_request_id(request),
        )

    # --- /v1 Endpoints ---
    @fastapi_app.get("/v1/health", response_model=HealthResponse)
    async def v1_health(
        c: Annotated[AppContainer, Depends(get_container)],
    ) -> HealthResponse:
        configured = bool(c.llm_client.is_configured)
        provider = (c.llm_client.provider_name or c.settings.resolved_llm_provider).strip() or "openrouter"
        model_val = c.llm_client.model_name.strip() if configured and c.llm_client.model_name.strip() else None
        return HealthResponse(
            status="ok" if configured else "degraded",
            version=c.settings.app_version,
            llm_provider=provider,
            llm_configured=configured,
            llm_model=model_val,
            search_providers=c.search_provider.active_provider_names,
            router_model_id=c.router_engine.model.model_id,
        )

    @fastapi_app.get("/v1/models", response_model=ModelsResponse)
    async def v1_models(
        c: Annotated[AppContainer, Depends(get_container)],
    ) -> ModelsResponse:
        return build_models_response(c.router_engine.pricing)

    @fastapi_app.post("/v1/route/explain", response_model=RouteExplainResponse)
    async def v1_route_explain(
        payload: RouteExplainRequest,
        request: Request,
        c: Annotated[AppContainer, Depends(get_container)],
    ) -> RouteExplainResponse:
        _check_optional_bearer_auth(request, c)
        req_id = _get_request_id(request)
        rc_device_ctx = (
            payload.device_context.to_router_core()
            if payload.device_context is not None
            else None
        )
        decision = c.router_engine.route(
            payload.query,
            privacy_mode=payload.privacy_mode,
            device_context=rc_device_ctx,
            enable_cascade=payload.enable_cascade,
            request_id=req_id,
        )
        return RouteExplainResponse.model_validate(decision.to_dict())

    @fastapi_app.post("/v1/search/extract", response_model=SearchExtractResponse)
    async def v1_search_extract(
        payload: SearchExtractRequest,
        request: Request,
        response: Response,
        c: Annotated[AppContainer, Depends(get_container)],
    ) -> SearchExtractResponse:
        """$0-LLM search and SSRF-safe clean page extraction for on-device reconciliation.

        Intentionally does NOT require ``LLM_API_KEY`` or invoke any cloud LLM so
        offline-first clients reconcile facts locally at zero cloud token cost.
        """
        _check_optional_bearer_auth(request, c)
        req_id = _resolve_research_request_id(request, payload.request_id)
        request.state.request_id = req_id
        response.headers["X-Request-ID"] = req_id

        rate_limit = c.search_extract_rate_limiter.check_and_record(_extract_client_ip(request))
        if not rate_limit.allowed:
            raise ApiError(
                429,
                ErrorCode.RATE_LIMITED,
                rate_limit.reason,
                retryable=True,
                headers={"Retry-After": str(rate_limit.retry_after_seconds)},
            )

        t0 = time.perf_counter()

        # Defense-in-depth PII scrub before touching external search providers.
        pii_scan = c.router_engine.scan_pii(payload.query)
        candidate_query = pii_scan.redacted_prompt if pii_scan.has_pii else payload.query
        sanitized_query, _ = strip_redacted_placeholders(candidate_query)
        sanitized_query = " ".join(sanitized_query.split()).strip()
        if not sanitized_query:
            return SearchExtractResponse(
                request_id=req_id,
                query=payload.query,
                sanitized_query="",
                results=[],
                search_status=SearchStatus.SKIPPED,
                providers_used=[],
                search_ms=0.0,
                fetch_ms=0.0,
                total_ms=(time.perf_counter() - t0) * 1000.0,
                llm_cost_usd=0.0,
            )

        search_result = await c.search_provider.search(
            [sanitized_query],
            original_query=sanitized_query,
            max_results=payload.max_results,
            search_depth=payload.search_depth.value,
        )
        search_ms = float(search_result.search_ms)
        search_status = SearchStatus(search_result.search_status)
        providers_used = list(search_result.providers_used)

        safe_hits: list[SearchHit] = []
        for hit in search_result.hits:
            try:
                validate_url_syntax(hit.url)
            except SsrfBlockedError:
                continue
            safe_hits.append(hit)

        fetched_by_url: dict[str, FetchedPage] = {}
        fetch_ms = 0.0
        if payload.fetch_pages and safe_hits:
            max_fetch = min(len(safe_hits), c.settings.fetch_max_pages, payload.max_results)
            urls_to_fetch = [hit.url for hit in safe_hits[:max_fetch]]
            fetch_t0 = time.perf_counter()
            pages = await c.page_fetcher.fetch_many(urls_to_fetch)
            fetch_ms = (time.perf_counter() - fetch_t0) * 1000.0
            for page in pages:
                fetched_by_url[page.url] = page

        candidates: list[SourceCandidate] = []
        provider_by_url: dict[str, str] = {}
        for hit in safe_hits:
            fetched_page = fetched_by_url.get(hit.url)
            if fetched_page is not None and fetched_page.ssrf_blocked:
                continue
            is_fetched = bool(fetched_page is not None and fetched_page.ok and fetched_page.text)
            title = (
                fetched_page.title
                if (is_fetched and fetched_page is not None and fetched_page.title and not hit.title)
                else hit.title
            )
            extracted_text = (
                fetched_page.text[: payload.max_excerpt_chars].strip()
                if (is_fetched and fetched_page is not None)
                else ""
            )
            snippet = extracted_text or hit.snippet[: payload.max_excerpt_chars].strip()
            candidates.append(
                SourceCandidate(
                    title=title,
                    url=hit.url,
                    snippet=snippet,
                    score=hit.score,
                    provider=hit.provider,
                    fetched=is_fetched,
                    content=extracted_text,
                )
            )
            provider_by_url[hit.url] = hit.provider

        citations, fetched_excerpts = build_citations_with_excerpts(
            candidates,
            max_sources=payload.max_results,
        )

        items: list[SearchExtractResultItem] = []
        for cit in citations:
            excerpt = fetched_excerpts.get(cit.index, "").strip()
            body = (
                excerpt[: payload.max_excerpt_chars]
                if excerpt
                else cit.snippet[: payload.max_excerpt_chars]
            )
            items.append(
                SearchExtractResultItem(
                    index=cit.index,
                    title=cit.title,
                    url=cit.url,
                    domain=cit.domain,
                    snippet=body,
                    provider=provider_by_url.get(cit.url, "web"),
                    score=cit.score,
                    fetched=cit.fetched,
                )
            )

        return SearchExtractResponse(
            request_id=req_id,
            query=payload.query,
            sanitized_query=sanitized_query,
            results=items,
            search_status=search_status,
            providers_used=providers_used,
            search_ms=round(search_ms, 3),
            fetch_ms=round(fetch_ms, 3),
            total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            llm_cost_usd=0.0,
        )

    @fastapi_app.post("/v1/research", response_model=ResearchResponse)
    async def v1_research(
        payload: ResearchRequest,
        request: Request,
        response: Response,
        c: Annotated[AppContainer, Depends(get_container)],
    ) -> ResearchResponse:
        _check_optional_bearer_auth(request, c)
        req_id = _resolve_research_request_id(request, payload.request_id)
        request.state.request_id = req_id
        response.headers["X-Request-ID"] = req_id

        # Zero-faking gate: return HTTP 503 ErrorEnvelope if no LLM provider is configured.
        if not c.llm_client.is_configured:
            raise LlmNotConfiguredError()

        return await c.agent.run(payload, request_id=req_id)

    @fastapi_app.post("/v1/research/stream")
    async def v1_research_stream(
        payload: ResearchRequest,
        request: Request,
        c: Annotated[AppContainer, Depends(get_container)],
    ) -> StreamingResponse:
        _check_optional_bearer_auth(request, c)
        req_id = _resolve_research_request_id(request, payload.request_id)
        request.state.request_id = req_id

        # Pre-stream zero-faking gate: MUST fail with HTTP 503 JSON ErrorEnvelope
        # BEFORE opening a 200 text/event-stream response.
        if not c.llm_client.is_configured:
            raise LlmNotConfiguredError()

        async def _sse_event_generator() -> AsyncIterator[str]:
            try:
                async for event in c.agent.run_stream(payload, request_id=req_id):
                    yield format_sse_event(event.event, event.payload)
            except asyncio.CancelledError:
                raise
            except LlmError as exc:
                try:
                    err_code = ErrorCode(exc.code)
                except ValueError:
                    err_code = ErrorCode.UPSTREAM_ERROR
                err_event = SseErrorEvent(
                    code=err_code,
                    message=exc.message,
                    retryable=exc.retryable,
                    request_id=req_id,
                )
                yield format_sse_event("error", err_event)
            except Exception:
                logger.exception("Mid-stream error for request_id=%s", req_id)
                err_event = SseErrorEvent(
                    code=ErrorCode.INTERNAL_ERROR,
                    message="Internal server error.",
                    retryable=False,
                    request_id=req_id,
                )
                yield format_sse_event("error", err_event)

        return StreamingResponse(
            _sse_event_generator(),
            status_code=200,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Request-ID": req_id,
            },
        )

    return fastapi_app


# Module-level ASGI app for `uvicorn research_backend.main:app`
app = create_app()


def run() -> None:
    """CLI entrypoint for ``research-backend`` console script."""
    settings = get_settings()
    uvicorn.run(
        "research_backend.main:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
    )
