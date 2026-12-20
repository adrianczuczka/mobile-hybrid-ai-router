"""Strict Pydantic v2 wire schemas matching ``shared/schemas/research_api.schema.json``.

Every request and response model enforces ``extra="forbid"`` and
``allow_inf_nan=False`` so payloads conform strictly to Draft 2020-12 JSON
Schemas with ``additionalProperties: false``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
)

from router_core import (
    DeviceContext,
    NetworkTransport,
    PiiCategory,
    PrivacyMode,
    RoutingTarget,
    ThermalStatus,
)

__all__ = [
    "BatteryContextModel",
    "Citation",
    "DeploymentKind",
    "DeviceContextModel",
    "ErrorCode",
    "ErrorDetail",
    "ErrorEnvelope",
    "FinishReason",
    "HealthResponse",
    "LocalBackendKind",
    "LocalEngineContextModel",
    "LocalRuntimeKind",
    "MemoryContextModel",
    "ModelProfile",
    "ModelsResponse",
    "NetworkContextModel",
    "NetworkTransport",
    "PiiCategory",
    "PlatformKind",
    "PrivacyMode",
    "ProviderInfo",
    "ResearchRequest",
    "ResearchResponse",
    "RouteContextModel",
    "RouteExplainRequest",
    "RouteExplainResponse",
    "RouteSource",
    "RoutingTarget",
    "SearchDepth",
    "SearchExtractRequest",
    "SearchExtractResponse",
    "SearchExtractResultItem",
    "SearchProviderPricingItem",
    "SearchStatus",
    "SseDeltaEvent",
    "SseDoneEvent",
    "SseErrorEvent",
    "SseSourcesEvent",
    "SseStage",
    "SseStatusEvent",
    "ThermalContextModel",
    "ThermalStatus",
    "TimingMetrics",
    "UsageMetrics",
    "format_sse_event",
]


def _reject_bool_and_non_finite_number(value: Any) -> Any:
    """Accept JSON int/float numbers while rejecting booleans, strings, and NaN/Inf."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid numeric value")
    if isinstance(value, (int, float)):
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError("Numeric value must be finite")
        return numeric
    raise ValueError("Numeric value must be a JSON number")


FiniteFloat = Annotated[float, BeforeValidator(_reject_bool_and_non_finite_number)]


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


class StrictApiModel(BaseModel):
    """Base class enforcing ``additionalProperties: false`` and finite JSON numbers."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class PlatformKind(StrEnum):
    ANDROID = "android"
    IOS = "ios"
    LINUX = "linux"
    MACOS = "macos"
    WINDOWS = "windows"
    WEB = "web"
    UNKNOWN = "unknown"


class LocalRuntimeKind(StrEnum):
    LITERT_LM = "litert_lm"
    LLAMA_CPP = "llama_cpp"
    GEMINI_NANO = "gemini_nano"
    NONE = "none"
    OTHER = "other"


class LocalBackendKind(StrEnum):
    GPU = "GPU"
    CPU = "CPU"
    NPU = "NPU"
    NONE = "NONE"
    UNKNOWN = "UNKNOWN"


class DeploymentKind(StrEnum):
    LOCAL = "local"
    CLOUD = "cloud"


class SearchDepth(StrEnum):
    BASIC = "basic"
    ADVANCED = "advanced"


class SearchStatus(StrEnum):
    OK = "ok"
    DEGRADED = "degraded"
    SKIPPED = "skipped"


class FinishReason(StrEnum):
    STOP = "stop"
    LENGTH = "length"
    ERROR = "error"
    CANCELLED = "cancelled"


class RouteSource(StrEnum):
    ML_CLOUD = "ML_CLOUD"
    CASCADE_ESCALATED = "CASCADE_ESCALATED"
    USER_DEEPENED = "USER_DEEPENED"
    DEVICE_OFFLOAD = "DEVICE_OFFLOAD"
    DIRECT_API = "DIRECT_API"


class SseStage(StrEnum):
    PLANNING = "planning"
    SEARCHING = "searching"
    FETCHING = "fetching"
    SYNTHESIZING = "synthesizing"


class ErrorCode(StrEnum):
    VALIDATION_ERROR = "VALIDATION_ERROR"
    LLM_PROVIDER_UNCONFIGURED = "LLM_PROVIDER_UNCONFIGURED"
    AUTH_ERROR = "AUTH_ERROR"
    RATE_LIMITED = "RATE_LIMITED"
    UPSTREAM_RATE_LIMIT = "UPSTREAM_RATE_LIMIT"
    UPSTREAM_TIMEOUT = "UPSTREAM_TIMEOUT"
    UPSTREAM_ERROR = "UPSTREAM_ERROR"
    SERVICE_UNAVAILABLE = "SERVICE_UNAVAILABLE"
    INTERNAL_ERROR = "INTERNAL_ERROR"


# ---------------------------------------------------------------------------
# DeviceContext Models (shared/schemas/device_context.schema.json)
# ---------------------------------------------------------------------------


class BatteryContextModel(StrictApiModel):
    level_pct: Annotated[StrictInt, Field(ge=-1, le=100)]
    is_charging: StrictBool
    temperature_c: Annotated[FiniteFloat, Field(ge=-40.0, le=120.0)] | None
    power_save_mode: StrictBool


class ThermalContextModel(StrictApiModel):
    status: ThermalStatus
    headroom: Annotated[FiniteFloat, Field(ge=0.0, le=10.0)] | None
    effective_status: ThermalStatus


class MemoryContextModel(StrictApiModel):
    avail_mem_mb: Annotated[StrictInt, Field(ge=0)]
    total_mem_mb: Annotated[StrictInt, Field(ge=0)]
    low_memory: StrictBool
    process_pss_mb: Annotated[StrictInt, Field(ge=0)] | None


class NetworkContextModel(StrictApiModel):
    is_connected: StrictBool
    is_validated: StrictBool
    is_metered: StrictBool
    transport: NetworkTransport
    downstream_kbps: Annotated[StrictInt, Field(ge=0)] | None


class LocalEngineContextModel(StrictApiModel):
    runtime: LocalRuntimeKind
    model_id: str | None
    backend: LocalBackendKind
    is_loaded: StrictBool


class DeviceContextModel(StrictApiModel):
    platform: PlatformKind
    os_api_level: Annotated[StrictInt, Field(ge=0)] | None
    device_model: Annotated[str, Field(min_length=1)]
    battery: BatteryContextModel
    thermal: ThermalContextModel
    memory: MemoryContextModel
    network: NetworkContextModel
    local_engine: LocalEngineContextModel

    def to_router_core(self) -> DeviceContext:
        """Convert validated API telemetry payload into ``router_core.DeviceContext``."""
        return DeviceContext.from_dict(self.model_dump(mode="json"))


# ---------------------------------------------------------------------------
# GET /v1/health & GET /v1/models
# ---------------------------------------------------------------------------


class HealthResponse(StrictApiModel):
    status: Literal["ok", "degraded"]
    version: Annotated[str, Field(min_length=1)]
    llm_provider: Annotated[str, Field(min_length=1)]
    llm_configured: StrictBool
    llm_model: str | None
    search_providers: list[Annotated[str, Field(min_length=1)]]
    router_model_id: Annotated[str, Field(min_length=1)]


class ModelProfile(StrictApiModel):
    model_id: Annotated[str, Field(min_length=1)]
    provider: Annotated[str, Field(min_length=1)]
    deployment: DeploymentKind
    input_per_1m_usd: Annotated[FiniteFloat, Field(ge=0.0)]
    output_per_1m_usd: Annotated[FiniteFloat, Field(ge=0.0)]
    context_window_tokens: Annotated[StrictInt, Field(ge=256)]
    notes: str


class SearchProviderPricingItem(StrictApiModel):
    provider_id: Annotated[str, Field(min_length=1)]
    cost_per_query_usd: Annotated[FiniteFloat, Field(ge=0.0)]
    requires_api_key: StrictBool
    notes: str


class ModelsResponse(StrictApiModel):
    pricing_version: Annotated[str, Field(min_length=1)]
    currency: Literal["USD"] = "USD"
    default_cloud_model: Annotated[str, Field(min_length=1)]
    llm_models: Annotated[list[ModelProfile], Field(min_length=1)]
    search_providers: Annotated[list[SearchProviderPricingItem], Field(min_length=1)]


# ---------------------------------------------------------------------------
# POST /v1/route/explain
# ---------------------------------------------------------------------------


class RouteExplainRequest(StrictApiModel):
    # Intentionally NO min_length so empty/blank prompts pass through to router_core L1
    # and return HTTP 200 REJECTED_INVALID_INPUT / INVALID_EMPTY_PROMPT.
    query: Annotated[str, Field(max_length=32000)]
    privacy_mode: PrivacyMode = PrivacyMode.STRICT_LOCAL
    device_context: DeviceContextModel | None = None
    enable_cascade: StrictBool = True


class RouteExplainResponse(StrictApiModel):
    request_id: Annotated[str, Field(min_length=1)]
    target: RoutingTarget
    primary_reason: Annotated[str, Field(min_length=1)]
    reason_codes: Annotated[list[str], Field(min_length=1)]
    warnings: list[str]
    explanation: Annotated[str, Field(min_length=1)]
    policy_level_triggered: Annotated[str, Field(min_length=1)]
    privacy_mode: PrivacyMode
    cloud_allowed: StrictBool
    outbound_query: str | None
    sanitized_query: str | None
    estimated_input_tokens: Annotated[StrictInt, Field(ge=0)]
    effective_tau_low: Annotated[FiniteFloat, Field(ge=0.0, le=1.0)]
    effective_tau_high: Annotated[FiniteFloat, Field(ge=0.0, le=1.0)]
    effective_binary_tau: Annotated[FiniteFloat, Field(ge=0.0, le=1.0)]
    ml_prediction: dict[str, Any] | None
    top_features: list[dict[str, Any]]
    pii_scan: dict[str, Any]
    cost_estimate: dict[str, Any]
    router_latency_ms: Annotated[FiniteFloat, Field(ge=0.0)]
    cascade_result: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# POST /v1/research & POST /v1/research/stream
# ---------------------------------------------------------------------------


class RouteContextModel(StrictApiModel):
    p_cloud: Annotated[FiniteFloat, Field(ge=0.0, le=1.0)] | None = None
    route_source: RouteSource
    cascade_reason: str | None = None


class ResearchRequest(StrictApiModel):
    request_id: Annotated[str, Field(max_length=128)] | None = None
    query: Annotated[str, Field(min_length=1, max_length=32000)]
    privacy_mode: PrivacyMode = PrivacyMode.REDACT_THEN_CLOUD
    pii_redacted: StrictBool = False
    redacted_categories: list[PiiCategory] = Field(default_factory=list)
    max_sources: Annotated[StrictInt, Field(ge=1, le=10)] = 5
    search_depth: SearchDepth = SearchDepth.BASIC
    enable_web_search: StrictBool = True
    device_context: DeviceContextModel | None = None
    route_context: RouteContextModel | None = None
    model_override: Annotated[str, Field(max_length=128)] | None = None

    @field_validator("query")
    @classmethod
    def _validate_query_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be empty or whitespace-only")
        return value

    @field_validator("request_id")
    @classmethod
    def _validate_request_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if _has_control_chars(value):
            raise ValueError("request_id must not contain control characters")
        cleaned = value.strip()
        return cleaned if cleaned else None

    @field_validator("model_override")
    @classmethod
    def _validate_model_override(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if _has_control_chars(value):
            raise ValueError("model_override must not contain control characters")
        cleaned = value.strip()
        return cleaned if cleaned else None


class Citation(StrictApiModel):
    index: Annotated[StrictInt, Field(ge=1)]
    title: str
    url: Annotated[str, Field(pattern=r"^https?://.+")]
    snippet: str
    domain: str
    score: Annotated[FiniteFloat, Field(ge=0.0, le=1.0)]
    fetched: StrictBool = False


class ProviderInfo(StrictApiModel):
    llm_provider: Annotated[str, Field(min_length=1)]
    llm_model: Annotated[str, Field(min_length=1)]
    search_providers: list[Annotated[str, Field(min_length=1)]]


class UsageMetrics(StrictApiModel):
    prompt_tokens: Annotated[StrictInt, Field(ge=0)]
    completion_tokens: Annotated[StrictInt, Field(ge=0)]
    total_tokens: Annotated[StrictInt, Field(ge=0)]
    search_queries_count: Annotated[StrictInt, Field(ge=0)]
    llm_cost_usd: Annotated[FiniteFloat, Field(ge=0.0)]
    search_cost_usd: Annotated[FiniteFloat, Field(ge=0.0)]
    total_cost_usd: Annotated[FiniteFloat, Field(ge=0.0)]
    usage_estimated: StrictBool


class TimingMetrics(StrictApiModel):
    plan_ms: Annotated[FiniteFloat, Field(ge=0.0)]
    search_ms: Annotated[FiniteFloat, Field(ge=0.0)]
    fetch_ms: Annotated[FiniteFloat, Field(ge=0.0)]
    llm_ttft_ms: Annotated[FiniteFloat, Field(ge=0.0)]
    e2e_ttft_ms: Annotated[FiniteFloat, Field(ge=0.0)]
    total_ms: Annotated[FiniteFloat, Field(ge=0.0)]


class ResearchResponse(StrictApiModel):
    request_id: Annotated[str, Field(min_length=1)]
    answer: str
    citations: list[Citation]
    sub_queries: list[str]
    search_status: SearchStatus
    provider: ProviderInfo
    usage: UsageMetrics
    timing: TimingMetrics
    citation_coverage_ratio: Annotated[FiniteFloat, Field(ge=0.0, le=1.0)]
    finish_reason: FinishReason = FinishReason.STOP


# ---------------------------------------------------------------------------
# POST /v1/search/extract ($0 cloud-LLM clean web extraction for Offline-First)
# ---------------------------------------------------------------------------


class SearchExtractRequest(StrictApiModel):
    request_id: Annotated[str, Field(max_length=128)] | None = None
    query: Annotated[str, Field(min_length=1, max_length=240)]
    max_results: Annotated[StrictInt, Field(ge=1, le=5)] = 3
    max_excerpt_chars: Annotated[StrictInt, Field(ge=200, le=4000)] = 1200
    fetch_pages: StrictBool = True
    search_depth: SearchDepth = SearchDepth.BASIC

    @field_validator("query")
    @classmethod
    def _validate_extract_query(cls, value: str) -> str:
        if _has_control_chars(value):
            raise ValueError("query must not contain control characters")
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("query must not be empty or whitespace-only")
        return cleaned

    @field_validator("request_id")
    @classmethod
    def _validate_extract_request_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if _has_control_chars(value):
            raise ValueError("request_id must not contain control characters")
        cleaned = value.strip()
        return cleaned if cleaned else None


class SearchExtractResultItem(StrictApiModel):
    index: Annotated[StrictInt, Field(ge=1)]
    title: str
    url: Annotated[str, Field(pattern=r"^https?://.+")]
    domain: str
    snippet: str
    provider: str
    score: Annotated[FiniteFloat, Field(ge=0.0, le=1.0)]
    fetched: StrictBool = False


class SearchExtractResponse(StrictApiModel):
    request_id: Annotated[str, Field(min_length=1)]
    query: str
    sanitized_query: str
    results: list[SearchExtractResultItem]
    search_status: SearchStatus
    providers_used: list[str]
    search_ms: Annotated[FiniteFloat, Field(ge=0.0)]
    fetch_ms: Annotated[FiniteFloat, Field(ge=0.0)]
    total_ms: Annotated[FiniteFloat, Field(ge=0.0)]
    llm_cost_usd: Annotated[FiniteFloat, Field(ge=0.0, le=0.0)] = 0.0


# ---------------------------------------------------------------------------
# SSE Event Payloads & Error Envelopes
# ---------------------------------------------------------------------------


class SseStatusEvent(StrictApiModel):
    stage: SseStage
    detail: str
    elapsed_ms: Annotated[FiniteFloat, Field(ge=0.0)]


class SseSourcesEvent(StrictApiModel):
    sub_queries: list[str]
    citations: list[Citation]
    search_status: SearchStatus
    search_ms: Annotated[FiniteFloat, Field(ge=0.0)]


class SseDeltaEvent(StrictApiModel):
    text: str
    token_index: Annotated[StrictInt, Field(ge=0)]


class SseDoneEvent(StrictApiModel):
    request_id: Annotated[str, Field(min_length=1)]
    answer: str
    citations: list[Citation]
    sub_queries: list[str]
    search_status: SearchStatus
    provider: ProviderInfo
    usage: UsageMetrics
    timing: TimingMetrics
    citation_coverage_ratio: Annotated[FiniteFloat, Field(ge=0.0, le=1.0)]
    finish_reason: FinishReason


class ErrorDetail(StrictApiModel):
    code: ErrorCode
    message: Annotated[str, Field(min_length=1)]
    retryable: StrictBool
    request_id: Annotated[str, Field(min_length=1)]


SseErrorEvent = ErrorDetail


class ErrorEnvelope(StrictApiModel):
    error: ErrorDetail


def format_sse_event(event: str, payload: BaseModel | Mapping[str, Any]) -> str:
    """Format a single-line JSON SSE frame terminating with a double LF."""
    if isinstance(payload, BaseModel):
        data = payload.model_dump_json()
    else:
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return f"event: {event}\ndata: {data}\n\n"
