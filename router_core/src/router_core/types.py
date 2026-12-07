"""Core cross-platform data types, enums, and DTOs for ``router_core``.

All serialized ``.to_dict()`` outputs strictly conform to the Draft 2020-12 JSON
Schemas in ``shared/schemas/`` (``device_context.schema.json`` and
``routing_decision.schema.json``). Sensitive PII values and redaction maps are
kept strictly in memory and are NEVER emitted by ``.to_dict()``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class RouterCoreError(Exception):
    """Base exception for router_core errors."""


class ModelIntegrityError(RouterCoreError):
    """Raised when an artifact SHA-256 digest is missing or fails verification."""


class ArtifactValidationError(RouterCoreError, ValueError):
    """Raised when a model, PII, policy, or pricing artifact is structurally invalid."""


class IntentClass(StrEnum):
    """Canonical 4-class intent taxonomy (order [0, 1, 2, 3] is fixed)."""

    LOCAL_TRANSFORM = "LOCAL_TRANSFORM"
    LOCAL_SIMPLE_QA = "LOCAL_SIMPLE_QA"
    CLOUD_FRESHNESS = "CLOUD_FRESHNESS"
    CLOUD_COMPLEX_RESEARCH = "CLOUD_COMPLEX_RESEARCH"


INTENT_CLASS_ORDER: tuple[IntentClass, ...] = (
    IntentClass.LOCAL_TRANSFORM,
    IntentClass.LOCAL_SIMPLE_QA,
    IntentClass.CLOUD_FRESHNESS,
    IntentClass.CLOUD_COMPLEX_RESEARCH,
)


class RoutingTarget(StrEnum):
    """Deterministic routing target emitted by ``RoutingPolicyEngine``."""

    LOCAL = "LOCAL"
    CLOUD = "CLOUD"
    LOCAL_THEN_CASCADE = "LOCAL_THEN_CASCADE"
    BLOCKED_PRIVACY_NO_LOCAL = "BLOCKED_PRIVACY_NO_LOCAL"
    UNAVAILABLE_OFFLINE_NO_LOCAL = "UNAVAILABLE_OFFLINE_NO_LOCAL"
    REJECTED_INVALID_INPUT = "REJECTED_INVALID_INPUT"


RouteTarget = RoutingTarget


class PrivacyMode(StrEnum):
    """Configurable privacy routing modes."""

    STRICT_LOCAL = "strict_local"
    REDACT_THEN_CLOUD = "redact_then_cloud"
    ALLOW_CLOUD = "allow_cloud"


class PolicyLevel(StrEnum):
    """7-level deterministic routing policy precedence tiers."""

    L1_INPUT_VALIDATION = "L1_INPUT_VALIDATION"
    L2_PRIVACY_GUARD = "L2_PRIVACY_GUARD"
    L3_CONNECTIVITY_GUARD = "L3_CONNECTIVITY_GUARD"
    L4_DEVICE_HEALTH_GUARD = "L4_DEVICE_HEALTH_GUARD"
    L5_CONTEXT_WINDOW_GUARD = "L5_CONTEXT_WINDOW_GUARD"
    L6_ML_DECISION = "L6_ML_DECISION"
    L7_CASCADE_GATE = "L7_CASCADE_GATE"


class PiiRiskTier(StrEnum):
    """Risk classification tier for detected PII spans."""

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"


class PiiCategory(StrEnum):
    """Canonical 10-category PII taxonomy."""

    EMAIL = "EMAIL"
    PHONE = "PHONE"
    SSN = "SSN"
    CREDIT_CARD = "CREDIT_CARD"
    IBAN = "IBAN"
    ABA_ROUTING = "ABA_ROUTING"
    API_KEY = "API_KEY"
    IP_ADDRESS = "IP_ADDRESS"
    DOB_LABELED = "DOB_LABELED"
    ADDRESS_LABELED = "ADDRESS_LABELED"


class ThermalStatus(StrEnum):
    """Cross-platform thermal severity aligned with Android PowerManager ADPF."""

    UNKNOWN = "UNKNOWN"
    NONE = "NONE"
    LIGHT = "LIGHT"
    MODERATE = "MODERATE"
    SEVERE = "SEVERE"
    CRITICAL = "CRITICAL"
    EMERGENCY = "EMERGENCY"
    SHUTDOWN = "SHUTDOWN"

    @property
    def severity(self) -> int:
        return _THERMAL_SEVERITY[self]

    @classmethod
    def max_status(cls, a: ThermalStatus, b: ThermalStatus) -> ThermalStatus:
        return a if a.severity >= b.severity else b

    @classmethod
    def from_headroom(
        cls,
        headroom: float | None,
        *,
        light: float = 0.85,
        moderate: float = 0.95,
        severe: float = 1.0,
    ) -> ThermalStatus:
        if headroom is None or not math.isfinite(headroom) or headroom <= 0.0:
            return cls.NONE
        if headroom >= severe:
            return cls.SEVERE
        if headroom >= moderate:
            return cls.MODERATE
        if headroom >= light:
            return cls.LIGHT
        return cls.NONE


_THERMAL_SEVERITY: dict[ThermalStatus, int] = {
    ThermalStatus.UNKNOWN: -1,
    ThermalStatus.NONE: 0,
    ThermalStatus.LIGHT: 1,
    ThermalStatus.MODERATE: 2,
    ThermalStatus.SEVERE: 3,
    ThermalStatus.CRITICAL: 4,
    ThermalStatus.EMERGENCY: 5,
    ThermalStatus.SHUTDOWN: 6,
}


class NetworkTransport(StrEnum):
    """Active network transport type."""

    NONE = "NONE"
    WIFI = "WIFI"
    CELLULAR = "CELLULAR"
    ETHERNET = "ETHERNET"
    VPN = "VPN"
    OTHER = "OTHER"


class CascadeAction(StrEnum):
    """Post-local L7 cascade evaluation outcome."""

    ACCEPT_LOCAL = "ACCEPT_LOCAL"
    ESCALATE_CLOUD = "ESCALATE_CLOUD"
    KEEP_LOCAL_CLOUD_DISALLOWED = "KEEP_LOCAL_CLOUD_DISALLOWED"


class CascadeSignal(StrEnum):
    """Canonical L7 cascade trigger signal names."""

    REFUSAL_OR_STALENESS_CUE = "REFUSAL_OR_STALENESS_CUE"
    REPETITION_LOOP = "REPETITION_LOOP"
    LOW_UNIQUE_TOKEN_RATIO = "LOW_UNIQUE_TOKEN_RATIO"
    EMPTY_RESPONSE = "EMPTY_RESPONSE"
    DEGENERATE_SHORT_OUTPUT = "DEGENERATE_SHORT_OUTPUT"
    LOW_MEAN_LOGPROB = "LOW_MEAN_LOGPROB"


class ReasonCode(StrEnum):
    """Complete union of L1-L7 policy and cascade reason codes."""

    INVALID_EMPTY_PROMPT = "INVALID_EMPTY_PROMPT"
    PRIVACY_PII_FORCED_LOCAL = "PRIVACY_PII_FORCED_LOCAL"
    BLOCKED_PRIVACY_NO_LOCAL = "BLOCKED_PRIVACY_NO_LOCAL"
    PRIVACY_PII_REDACTED = "PRIVACY_PII_REDACTED"
    PII_SENT_BY_USER_OPT_IN = "PII_SENT_BY_USER_OPT_IN"
    OFFLINE_FORCED_LOCAL = "OFFLINE_FORCED_LOCAL"
    UNAVAILABLE_OFFLINE_NO_LOCAL = "UNAVAILABLE_OFFLINE_NO_LOCAL"
    STALE_OR_LIMITED_OFFLINE = "STALE_OR_LIMITED_OFFLINE"
    POOR_NETWORK_LOCAL_BIAS = "POOR_NETWORK_LOCAL_BIAS"
    LOCAL_ENGINE_UNAVAILABLE = "LOCAL_ENGINE_UNAVAILABLE"
    LOW_MEMORY_OFFLOAD_CLOUD = "LOW_MEMORY_OFFLOAD_CLOUD"
    THERMAL_SEVERE_OFFLOAD_CLOUD = "THERMAL_SEVERE_OFFLOAD_CLOUD"
    THERMAL_MODERATE_OFFLOAD_CLOUD = "THERMAL_MODERATE_OFFLOAD_CLOUD"
    LOW_BATTERY_OFFLOAD_CLOUD = "LOW_BATTERY_OFFLOAD_CLOUD"
    PROMPT_TOO_LONG_FOR_LOCAL = "PROMPT_TOO_LONG_FOR_LOCAL"
    CLOUD_FRESHNESS_NEEDED = "CLOUD_FRESHNESS_NEEDED"
    CLOUD_COMPLEX_RESEARCH = "CLOUD_COMPLEX_RESEARCH"
    LOCAL_TRANSFORM = "LOCAL_TRANSFORM"
    LOCAL_SIMPLE_QA = "LOCAL_SIMPLE_QA"
    BORDERLINE_LOCAL_ATTEMPT_CASCADE = "BORDERLINE_LOCAL_ATTEMPT_CASCADE"
    CASCADED_LOW_LOCAL_CONFIDENCE = "CASCADED_LOW_LOCAL_CONFIDENCE"
    CASCADE_ACCEPTED_LOCAL = "CASCADE_ACCEPTED_LOCAL"
    CASCADE_BLOCKED_PRIVACY = "CASCADE_BLOCKED_PRIVACY"
    CASCADE_BLOCKED_OFFLINE = "CASCADE_BLOCKED_OFFLINE"
    CASCADE_MAX_HOPS_REACHED = "CASCADE_MAX_HOPS_REACHED"
    USER_DEEPENED = "USER_DEEPENED"


class CloudExecutionMode(StrEnum):
    """3-tier cloud execution mode recommendation (F24)."""

    NONE = "NONE"
    CLOUD_DIRECT_LLM = "CLOUD_DIRECT_LLM"
    CLOUD_WEB_RESEARCH = "CLOUD_WEB_RESEARCH"


class UtilityPreset(StrEnum):
    """Operating-point presets for Expected-Utility Bayes routing (F23)."""

    BUDGET_SAVER = "BUDGET_SAVER"
    BALANCED = "BALANCED"
    QUALITY_FIRST = "QUALITY_FIRST"


class PrefixCascadeAction(StrEnum):
    """Incremental streaming prefix cascade monitor action (F25)."""

    CONTINUE = "CONTINUE"
    ABORT_AND_ESCALATE = "ABORT_AND_ESCALATE"


class StreamingCascadeSignal(StrEnum):
    """Canonical streaming early-abort cascade signal names (F25)."""

    EARLY_REFUSAL_OR_STALENESS = "EARLY_REFUSAL_OR_STALENESS"
    EARLY_REPETITION_LOOP = "EARLY_REPETITION_LOOP"
    EARLY_LOW_UNIQUE_TOKEN_RATIO = "EARLY_LOW_UNIQUE_TOKEN_RATIO"
    EARLY_DEGENERATE_NON_ALNUM_PREFIX = "EARLY_DEGENERATE_NON_ALNUM_PREFIX"
    EARLY_GENERATION_STALL = "EARLY_GENERATION_STALL"
    EARLY_LOW_MEAN_LOGPROB = "EARLY_LOW_MEAN_LOGPROB"
    EX_ANTE_UNCERTAINTY_BOOST = "EX_ANTE_UNCERTAINTY_BOOST"


# ---------------------------------------------------------------------------
# DeviceContext DTOs (PROJECT.md §5.2 & shared/schemas/device_context.schema.json)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BatteryContext:
    level_pct: int = 80
    is_charging: bool = False
    temperature_c: float | None = 30.0
    power_save_mode: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "level_pct": int(self.level_pct),
            "is_charging": bool(self.is_charging),
            "temperature_c": None if self.temperature_c is None else float(self.temperature_c),
            "power_save_mode": bool(self.power_save_mode),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BatteryContext:
        temp = data.get("temperature_c")
        return cls(
            level_pct=int(data["level_pct"]),
            is_charging=bool(data["is_charging"]),
            temperature_c=None if temp is None else float(temp),
            power_save_mode=bool(data["power_save_mode"]),
        )


@dataclass(frozen=True)
class ThermalContext:
    status: ThermalStatus = ThermalStatus.NONE
    headroom: float | None = None
    effective_status: ThermalStatus | None = None

    def resolved_effective_status(
        self,
        *,
        light: float = 0.85,
        moderate: float = 0.95,
        severe: float = 1.0,
    ) -> ThermalStatus:
        base = (
            ThermalStatus.max_status(self.status, self.effective_status)
            if self.effective_status is not None
            else self.status
        )
        if self.headroom is not None and math.isfinite(self.headroom) and self.headroom > 0.0:
            hr_status = ThermalStatus.from_headroom(
                self.headroom, light=light, moderate=moderate, severe=severe
            )
            return ThermalStatus.max_status(base, hr_status)
        return base

    def to_dict(self) -> dict[str, Any]:
        clean_headroom = (
            None
            if self.headroom is None or not math.isfinite(self.headroom) or self.headroom <= 0.0
            else min(10.0, float(self.headroom))
        )
        return {
            "status": self.status.value,
            "headroom": clean_headroom,
            "effective_status": self.resolved_effective_status().value,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ThermalContext:
        headroom = data.get("headroom")
        eff = data.get("effective_status")
        return cls(
            status=ThermalStatus(str(data["status"])),
            headroom=None if headroom is None else float(headroom),
            effective_status=None if eff is None else ThermalStatus(str(eff)),
        )


@dataclass(frozen=True)
class MemoryContext:
    avail_mem_mb: int = 4096
    total_mem_mb: int = 8192
    low_memory: bool = False
    process_pss_mb: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "avail_mem_mb": int(self.avail_mem_mb),
            "total_mem_mb": int(self.total_mem_mb),
            "low_memory": bool(self.low_memory),
            "process_pss_mb": None if self.process_pss_mb is None else int(self.process_pss_mb),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MemoryContext:
        pss = data.get("process_pss_mb")
        return cls(
            avail_mem_mb=int(data["avail_mem_mb"]),
            total_mem_mb=int(data["total_mem_mb"]),
            low_memory=bool(data["low_memory"]),
            process_pss_mb=None if pss is None else int(pss),
        )


@dataclass(frozen=True)
class NetworkContext:
    is_connected: bool = True
    is_validated: bool = True
    is_metered: bool = False
    transport: NetworkTransport = NetworkTransport.WIFI
    downstream_kbps: int | None = 50000

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_connected": bool(self.is_connected),
            "is_validated": bool(self.is_validated),
            "is_metered": bool(self.is_metered),
            "transport": self.transport.value,
            "downstream_kbps": None if self.downstream_kbps is None else int(self.downstream_kbps),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NetworkContext:
        kbps = data.get("downstream_kbps")
        return cls(
            is_connected=bool(data["is_connected"]),
            is_validated=bool(data["is_validated"]),
            is_metered=bool(data["is_metered"]),
            transport=NetworkTransport(str(data["transport"])),
            downstream_kbps=None if kbps is None else int(kbps),
        )


@dataclass(frozen=True)
class LocalEngineContext:
    runtime: str = "litert_lm"
    model_id: str | None = "gemma3-1b-it-int4"
    backend: str = "GPU"
    is_loaded: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "runtime": str(self.runtime),
            "model_id": None if self.model_id is None else str(self.model_id),
            "backend": str(self.backend),
            "is_loaded": bool(self.is_loaded),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LocalEngineContext:
        mid = data.get("model_id")
        return cls(
            runtime=str(data["runtime"]),
            model_id=None if mid is None else str(mid),
            backend=str(data["backend"]),
            is_loaded=bool(data["is_loaded"]),
        )


@dataclass(frozen=True)
class DeviceContext:
    platform: str = "android"
    os_api_level: int | None = 35
    device_model: str = "Pixel 9"
    battery: BatteryContext = field(default_factory=BatteryContext)
    thermal: ThermalContext = field(default_factory=ThermalContext)
    memory: MemoryContext = field(default_factory=MemoryContext)
    network: NetworkContext = field(default_factory=NetworkContext)
    local_engine: LocalEngineContext = field(default_factory=LocalEngineContext)

    @classmethod
    def default_healthy(cls) -> DeviceContext:
        return cls()

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform": str(self.platform),
            "os_api_level": None if self.os_api_level is None else int(self.os_api_level),
            "device_model": str(self.device_model),
            "battery": self.battery.to_dict(),
            "thermal": self.thermal.to_dict(),
            "memory": self.memory.to_dict(),
            "network": self.network.to_dict(),
            "local_engine": self.local_engine.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DeviceContext:
        api = data.get("os_api_level")
        return cls(
            platform=str(data["platform"]),
            os_api_level=None if api is None else int(api),
            device_model=str(data["device_model"]),
            battery=BatteryContext.from_dict(data["battery"]),
            thermal=ThermalContext.from_dict(data["thermal"]),
            memory=MemoryContext.from_dict(data["memory"]),
            network=NetworkContext.from_dict(data["network"]),
            local_engine=LocalEngineContext.from_dict(data["local_engine"]),
        )


# Convenient aliases
BatteryState = BatteryContext
ThermalState = ThermalContext
MemoryState = MemoryContext
NetworkState = NetworkContext
LocalEngineState = LocalEngineContext


# ---------------------------------------------------------------------------
# PII, Classifier, Cost, Cascade & RouteDecision DTOs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PiiSpan:
    """Detected PII span. Never stores or serializes raw secret text."""

    category: PiiCategory
    risk_tier: PiiRiskTier
    start: int
    end: int
    placeholder: str
    rule_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category.value,
            "risk_tier": self.risk_tier.value,
            "start": int(self.start),
            "end": int(self.end),
            "placeholder": self.placeholder,
            "rule_id": self.rule_id,
        }


@dataclass(frozen=True)
class PiiScanResult:
    """Result of on-device PII detection & deterministic indexed redaction.

    ``redaction_map`` maps ``placeholder -> raw_secret`` strictly in memory and
    is NEVER serialized by ``to_dict()`` or printed in ``repr()``.
    """

    has_pii: bool
    has_high_risk: bool
    has_medium_risk: bool
    categories_detected: tuple[PiiCategory, ...]
    spans: tuple[PiiSpan, ...]
    redacted_prompt: str
    redaction_map: Mapping[str, str] = field(default_factory=dict, repr=False)

    @classmethod
    def empty(cls, text: str = "") -> PiiScanResult:
        return cls(
            has_pii=False,
            has_high_risk=False,
            has_medium_risk=False,
            categories_detected=(),
            spans=(),
            redacted_prompt=text,
            redaction_map={},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_pii": bool(self.has_pii),
            "has_high_risk": bool(self.has_high_risk),
            "has_medium_risk": bool(self.has_medium_risk),
            "categories_detected": [cat.value for cat in self.categories_detected],
            "spans": [span.to_dict() for span in self.spans],
            "redacted_prompt": self.redacted_prompt,
        }


@dataclass(frozen=True)
class FeatureContribution:
    """Additive temperature-scaled cloud-vs-local log-odds contribution."""

    name: str
    feature_type: str  # "tfidf" | "dense"
    value: float
    cloud_contribution: float
    direction: str  # "CLOUD" | "LOCAL"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "feature_type": self.feature_type,
            "value": float(self.value),
            "cloud_contribution": float(self.cloud_contribution),
            "direction": self.direction,
        }


@dataclass(frozen=True)
class MlPrediction:
    """Calibrated 4-class ML router prediction & explainability payload."""

    model_id: str
    class_probabilities: dict[str, float]
    predicted_class: IntentClass
    p_cloud: float
    confidence: float
    normalized_entropy: float
    top_features: tuple[FeatureContribution, ...]
    logits: tuple[float, float, float, float] = field(default=(0.0, 0.0, 0.0, 0.0), repr=False)
    dense_features: tuple[float, ...] = field(default=(), repr=False)
    estimated_tokens: int = 0

    @property
    def p_local(self) -> float:
        return float(
            self.class_probabilities[IntentClass.LOCAL_TRANSFORM.value]
            + self.class_probabilities[IntentClass.LOCAL_SIMPLE_QA.value]
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "class_probabilities": {
                cls.value: float(self.class_probabilities[cls.value])
                for cls in INTENT_CLASS_ORDER
            },
            "predicted_class": self.predicted_class.value,
            "p_cloud": float(self.p_cloud),
            "confidence": float(self.confidence),
            "normalized_entropy": float(self.normalized_entropy),
            "top_features": [fc.to_dict() for fc in self.top_features],
        }


@dataclass(frozen=True)
class CostEstimate:
    """Pre-flight expected cost estimate in USD."""

    local_estimated_cost_usd: float
    cloud_estimated_cost_usd: float
    expected_cost_usd: float
    pricing_model_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "local_estimated_cost_usd": float(self.local_estimated_cost_usd),
            "cloud_estimated_cost_usd": float(self.cloud_estimated_cost_usd),
            "expected_cost_usd": float(self.expected_cost_usd),
            "pricing_model_id": self.pricing_model_id,
        }


@dataclass(frozen=True)
class CascadeDecision:
    """L7 post-local quality inspection decision."""

    action: CascadeAction
    should_escalate: bool
    cascade_score: float
    threshold: float
    triggered_signals: tuple[str, ...]
    reason_code: ReasonCode
    hop_count: int
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.value,
            "should_escalate": bool(self.should_escalate),
            "cascade_score": float(self.cascade_score),
            "threshold": float(self.threshold),
            "triggered_signals": list(self.triggered_signals),
            "reason_code": self.reason_code.value,
            "hop_count": int(self.hop_count),
        }


@dataclass(frozen=True)
class RouteDecision:
    """Complete deterministic routing decision matching ``routing_decision.schema.json``."""

    target: RoutingTarget
    primary_reason: ReasonCode
    reason_codes: tuple[ReasonCode, ...]
    warnings: tuple[str, ...]
    explanation: str
    policy_level_triggered: PolicyLevel
    privacy_mode: PrivacyMode
    cloud_allowed: bool
    outbound_query: str | None
    sanitized_query: str | None
    estimated_input_tokens: int
    effective_tau_low: float
    effective_tau_high: float
    effective_binary_tau: float
    ml_prediction: MlPrediction | None
    top_features: tuple[FeatureContribution, ...]
    pii_scan: PiiScanResult
    cost_estimate: CostEstimate
    router_latency_ms: float
    request_id: str | None = None
    cascade_result: CascadeDecision | None = None
    _local_prompt: str | None = field(default=None, repr=False)

    @property
    def effective_prompt_for_local(self) -> str | None:
        if self.target in (RoutingTarget.LOCAL, RoutingTarget.LOCAL_THEN_CASCADE):
            return self._local_prompt
        return None

    @property
    def effective_prompt_for_cloud(self) -> str | None:
        if not self.cloud_allowed:
            return None
        if self.target in (RoutingTarget.CLOUD, RoutingTarget.LOCAL_THEN_CASCADE):
            return self.outbound_query
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "target": self.target.value,
            "primary_reason": self.primary_reason.value,
            "reason_codes": [code.value for code in self.reason_codes],
            "warnings": list(self.warnings),
            "explanation": self.explanation,
            "policy_level_triggered": self.policy_level_triggered.value,
            "privacy_mode": self.privacy_mode.value,
            "cloud_allowed": bool(self.cloud_allowed),
            "outbound_query": self.outbound_query,
            "sanitized_query": self.sanitized_query,
            "estimated_input_tokens": int(self.estimated_input_tokens),
            "effective_tau_low": float(self.effective_tau_low),
            "effective_tau_high": float(self.effective_tau_high),
            "effective_binary_tau": float(self.effective_binary_tau),
            "ml_prediction": None if self.ml_prediction is None else self.ml_prediction.to_dict(),
            "top_features": [fc.to_dict() for fc in self.top_features],
            "pii_scan": self.pii_scan.to_dict(),
            "cost_estimate": self.cost_estimate.to_dict(),
            "router_latency_ms": float(self.router_latency_ms),
            "cascade_result": (
                None if self.cascade_result is None else self.cascade_result.to_dict()
            ),
        }


# ---------------------------------------------------------------------------
# Loaded Shared Artifact Models (shared/router_model/*.json)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TfidfTermSpec:
    index: int
    idf: float
    weights: tuple[float, float, float, float]


@dataclass(frozen=True)
class DenseFeatureSpec:
    name: str
    mean: float
    std: float
    weights: tuple[float, float, float, float]


@dataclass(frozen=True)
class ModelThresholds:
    tau_low: float
    tau_high: float
    default_binary_tau: float


@dataclass(frozen=True)
class RouterModelArtifact:
    schema_version: str
    model_id: str
    architecture: str
    trained_at_utc: str
    train_dataset_sha256: str
    artifact_sha256: str
    classes: tuple[str, str, str, str]
    temperature: float
    thresholds: ModelThresholds
    text_preprocessing: Mapping[str, Any]
    cue_lists: Mapping[str, tuple[str, ...]]
    tfidf_vocab: Mapping[str, TfidfTermSpec]
    dense_features: tuple[DenseFeatureSpec, ...]
    intercepts: tuple[float, float, float, float]
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PiiRuleSpec:
    id: str
    category: PiiCategory
    risk_tier: PiiRiskTier
    priority: int
    pattern: str
    ignore_case: bool
    match_group: int
    validator: str | None


@dataclass(frozen=True)
class PiiRulesArtifact:
    schema_version: str
    rules_version: str
    ascii_only: bool
    placeholder_template: str
    overlap_policy: str
    iban_country_lengths: Mapping[str, int]
    rules: tuple[PiiRuleSpec, ...]


@dataclass(frozen=True)
class PolicyThresholds:
    min_free_ram_mb: int
    min_free_ram_before_load_mb: int
    low_battery_pct: int
    low_battery_p_cloud: float
    low_battery_token_threshold: int
    thermal_moderate_p_cloud: float
    thermal_severe_min_status: ThermalStatus
    thermal_headroom_light: float
    thermal_headroom_moderate: float
    thermal_headroom_severe: float
    max_local_input_tokens: int
    chars_per_token_estimate: float
    poor_network_max_kbps: int
    poor_network_freshness_override: float
    poor_network_threshold_boost: float
    max_effective_threshold: float


@dataclass(frozen=True)
class PrivacyConfig:
    default_mode: PrivacyMode
    pin_on_high_risk_only: bool


@dataclass(frozen=True)
class CascadeWeights:
    refusal_staleness_cue: float
    repetition_or_low_diversity: float
    degenerate_short_output: float
    low_mean_logprob: float


@dataclass(frozen=True)
class CascadeConfig:
    enabled_by_default: bool
    max_cascade_hops: int
    escalate_threshold: float
    weights: CascadeWeights
    repetition_ngram_size: int
    repetition_min_repeats: int
    low_diversity_min_tokens: int
    low_diversity_max_unique_ratio: float
    min_non_classification_chars: int
    min_mean_token_logprob: float
    classification_prompt_prefixes: tuple[str, ...]
    refusal_staleness_patterns: tuple[str, ...]
    classification_prompt_phrases: tuple[str, ...] = ()


def _validate_finite_non_neg(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number >= 0.0, got {value!r}")
    f = float(value)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0.0, got {value!r}")


def _validate_prob_vec4(vec: tuple[float, float, float, float], name: str) -> None:
    if len(vec) != 4:
        raise ValueError(f"{name} must have length 4, got {len(vec)}")
    for i, v in enumerate(vec):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{name}[{i}] must be a finite float in [0.0, 1.0], got {v!r}")
        f = float(v)
        if not math.isfinite(f) or not (0.0 <= f <= 1.0):
            raise ValueError(f"{name}[{i}] must be in [0.0, 1.0], got {v!r}")


def _validate_strict_int_min(value: int, minimum: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


@dataclass(frozen=True)
class UtilityPresetWeights:
    """Trade-off weights for a single Expected-Utility operating preset."""

    lambda_cost: float
    lambda_latency: float
    lambda_device: float
    gamma_cascade: float

    def __post_init__(self) -> None:
        _validate_finite_non_neg(self.lambda_cost, "lambda_cost")
        _validate_finite_non_neg(self.lambda_latency, "lambda_latency")
        _validate_finite_non_neg(self.lambda_device, "lambda_device")
        _validate_finite_non_neg(self.gamma_cascade, "gamma_cascade")


def _default_utility_presets() -> dict[UtilityPreset, UtilityPresetWeights]:
    return {
        UtilityPreset.BUDGET_SAVER: UtilityPresetWeights(
            lambda_cost=0.48,
            lambda_latency=0.03,
            lambda_device=0.20,
            gamma_cascade=0.09,
        ),
        UtilityPreset.BALANCED: UtilityPresetWeights(
            lambda_cost=0.28,
            lambda_latency=0.04,
            lambda_device=0.25,
            gamma_cascade=0.09,
        ),
        UtilityPreset.QUALITY_FIRST: UtilityPresetWeights(
            lambda_cost=0.06,
            lambda_latency=0.05,
            lambda_device=0.20,
            gamma_cascade=0.07,
        ),
    }


@dataclass(frozen=True)
class UtilityPolicyConfig:
    """Configuration for F23 Expected-Utility Bayes Routing (Law-of-Total-Expectation)."""

    default_preset: UtilityPreset = UtilityPreset.BALANCED
    q_local_accepted: tuple[float, float, float, float] = (0.97, 0.95, 0.26, 0.56)
    q_local_rejected: tuple[float, float, float, float] = (0.72, 0.575, 0.02, 0.12)
    cascade_trigger_rate: tuple[float, float, float, float] = (0.04, 0.08, 0.75, 0.50)
    q_cloud: tuple[float, float, float, float] = (0.97, 0.97, 0.97, 0.97)
    q_cloud_direct: tuple[float, float, float, float] = (0.97, 0.94, 0.15, 0.50)
    early_abort_alpha: float = 0.30
    reference_cloud_cost_usd: float = 0.0165
    reference_latency_ms: float = 5000.0
    cloud_base_penalty: float = 0.08
    direct_llm_context_overhead_tokens: int = 128
    direct_llm_output_tokens: int = 180
    presets: Mapping[UtilityPreset, UtilityPresetWeights] = field(
        default_factory=_default_utility_presets
    )

    def __post_init__(self) -> None:
        if not isinstance(self.default_preset, UtilityPreset):
            raise ValueError(f"default_preset must be a UtilityPreset, got {self.default_preset!r}")
        _validate_prob_vec4(self.q_local_accepted, "q_local_accepted")
        _validate_prob_vec4(self.q_local_rejected, "q_local_rejected")
        _validate_prob_vec4(self.cascade_trigger_rate, "cascade_trigger_rate")
        _validate_prob_vec4(self.q_cloud, "q_cloud")
        _validate_prob_vec4(self.q_cloud_direct, "q_cloud_direct")
        for i in range(4):
            if self.q_local_rejected[i] > self.q_local_accepted[i]:
                raise ValueError(
                    f"q_local_rejected[{i}] ({self.q_local_rejected[i]}) must be <= "
                    f"q_local_accepted[{i}] ({self.q_local_accepted[i]})"
                )
        if (
            isinstance(self.early_abort_alpha, bool)
            or not isinstance(self.early_abort_alpha, (int, float))
            or not math.isfinite(float(self.early_abort_alpha))
            or not (0.0 < float(self.early_abort_alpha) <= 1.0)
        ):
            raise ValueError(
                f"early_abort_alpha must be finite in (0.0, 1.0], got {self.early_abort_alpha!r}"
            )
        if (
            isinstance(self.reference_cloud_cost_usd, bool)
            or not isinstance(self.reference_cloud_cost_usd, (int, float))
            or not math.isfinite(float(self.reference_cloud_cost_usd))
            or float(self.reference_cloud_cost_usd) <= 0.0
        ):
            raise ValueError(
                f"reference_cloud_cost_usd must be finite and > 0.0, got {self.reference_cloud_cost_usd!r}"
            )
        if (
            isinstance(self.reference_latency_ms, bool)
            or not isinstance(self.reference_latency_ms, (int, float))
            or not math.isfinite(float(self.reference_latency_ms))
            or float(self.reference_latency_ms) <= 0.0
        ):
            raise ValueError(
                f"reference_latency_ms must be finite and > 0.0, got {self.reference_latency_ms!r}"
            )
        _validate_finite_non_neg(self.cloud_base_penalty, "cloud_base_penalty")
        _validate_strict_int_min(
            self.direct_llm_context_overhead_tokens, 0, "direct_llm_context_overhead_tokens"
        )
        _validate_strict_int_min(self.direct_llm_output_tokens, 0, "direct_llm_output_tokens")
        if not isinstance(self.presets, Mapping):
            raise ValueError("presets must be a mapping covering all UtilityPreset entries.")
        missing = [p.value for p in UtilityPreset if p not in self.presets]
        if missing:
            raise ValueError(f"presets must contain all UtilityPreset entries; missing: {missing}")
        for k, v in self.presets.items():
            if not isinstance(k, UtilityPreset) or not isinstance(v, UtilityPresetWeights):
                raise ValueError(f"Invalid preset entry: {k!r} -> {v!r}")

    def q_local_for_class(self, class_idx: int) -> float:
        """Exact Law-of-Total-Expectation local quality: (1 - rho)*q_acc + rho*q_rej."""
        rho = self.cascade_trigger_rate[class_idx]
        return (1.0 - rho) * self.q_local_accepted[class_idx] + rho * self.q_local_rejected[class_idx]

    def q_cascade_for_class(self, class_idx: int) -> float:
        """Exact Law-of-Total-Expectation cascade quality: q_L + rho*(q_C - q_L_rej)."""
        q_l = self.q_local_for_class(class_idx)
        rho = self.cascade_trigger_rate[class_idx]
        return q_l + rho * (self.q_cloud[class_idx] - self.q_local_rejected[class_idx])


@dataclass(frozen=True)
class StreamingCascadeConfig:
    """Configuration for F25 Streaming Early-Abort Prefix Cascade Monitor."""

    enabled: bool = True
    checkpoint_chunk_interval: int = 8
    checkpoint_char_stride: int = 24
    sentence_boundary_min_chars: int = 12
    prefix_escalate_threshold: float = 0.50
    weight_refusal_staleness: float = 0.60
    weight_repetition_or_low_diversity: float = 0.60
    weight_degenerate_non_alnum: float = 0.55
    weight_generation_stall: float = 0.55
    weight_low_mean_logprob: float = 0.55
    weight_marginal_logprob: float = 0.35
    ex_ante_p_cloud_threshold: float = 0.45
    ex_ante_uncertainty_boost_weight: float = 0.15
    marginal_logprob_threshold: float = -1.15
    min_logprob_tokens: int = 8
    degenerate_non_alnum_min_chars: int = 24
    max_prefill_stall_ms: float = 6000.0
    max_inter_token_stall_ms: float = 4000.0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"enabled must be a bool, got {self.enabled!r}")
        _validate_strict_int_min(self.checkpoint_chunk_interval, 1, "checkpoint_chunk_interval")
        _validate_strict_int_min(self.checkpoint_char_stride, 1, "checkpoint_char_stride")
        _validate_strict_int_min(self.sentence_boundary_min_chars, 0, "sentence_boundary_min_chars")
        _validate_strict_int_min(self.min_logprob_tokens, 1, "min_logprob_tokens")
        _validate_strict_int_min(
            self.degenerate_non_alnum_min_chars, 1, "degenerate_non_alnum_min_chars"
        )
        for name, val in (
            ("prefix_escalate_threshold", self.prefix_escalate_threshold),
            ("ex_ante_p_cloud_threshold", self.ex_ante_p_cloud_threshold),
        ):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or not (0.0 <= float(val) <= 1.0)
            ):
                raise ValueError(f"{name} must be finite in [0.0, 1.0], got {val!r}")
        for name, val in (
            ("weight_refusal_staleness", self.weight_refusal_staleness),
            ("weight_repetition_or_low_diversity", self.weight_repetition_or_low_diversity),
            ("weight_degenerate_non_alnum", self.weight_degenerate_non_alnum),
            ("weight_generation_stall", self.weight_generation_stall),
            ("weight_low_mean_logprob", self.weight_low_mean_logprob),
            ("weight_marginal_logprob", self.weight_marginal_logprob),
            ("ex_ante_uncertainty_boost_weight", self.ex_ante_uncertainty_boost_weight),
        ):
            _validate_finite_non_neg(val, name)
        if (
            isinstance(self.marginal_logprob_threshold, bool)
            or not isinstance(self.marginal_logprob_threshold, (int, float))
            or not math.isfinite(float(self.marginal_logprob_threshold))
        ):
            raise ValueError(
                f"marginal_logprob_threshold must be finite, got {self.marginal_logprob_threshold!r}"
            )
        for name, val in (
            ("max_prefill_stall_ms", self.max_prefill_stall_ms),
            ("max_inter_token_stall_ms", self.max_inter_token_stall_ms),
        ):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) <= 0.0
            ):
                raise ValueError(f"{name} must be finite and > 0.0, got {val!r}")


@dataclass(frozen=True)
class ActionUtilityScore:
    """Decomposed expected utility score for one candidate routing action."""

    action: RoutingTarget
    expected_quality: float
    expected_cost_usd: float
    expected_latency_ms: float
    device_stress: float
    cloud_base_penalty: float
    cascade_transition_penalty: float
    total_utility: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.value,
            "expected_quality": float(self.expected_quality),
            "expected_cost_usd": float(self.expected_cost_usd),
            "expected_latency_ms": float(self.expected_latency_ms),
            "device_stress": float(self.device_stress),
            "cloud_base_penalty": float(self.cloud_base_penalty),
            "cascade_transition_penalty": float(self.cascade_transition_penalty),
            "total_utility": float(self.total_utility),
        }


@dataclass(frozen=True)
class ExpectedUtilityBreakdown:
    """Full explainability breakdown of the 3-action Expected-Utility Bayes decision."""

    preset: UtilityPreset
    lambda_cost: float
    lambda_latency: float
    lambda_device: float
    gamma_cascade: float
    early_abort_enabled: bool
    early_abort_alpha: float
    cascade_probability: float
    local_device_stress: float
    cloud_device_stress: float
    direct_cloud_uses_web_search: bool
    selected_action: RoutingTarget
    action_scores: tuple[ActionUtilityScore, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset.value,
            "lambda_cost": float(self.lambda_cost),
            "lambda_latency": float(self.lambda_latency),
            "lambda_device": float(self.lambda_device),
            "gamma_cascade": float(self.gamma_cascade),
            "early_abort_enabled": bool(self.early_abort_enabled),
            "early_abort_alpha": float(self.early_abort_alpha),
            "cascade_probability": float(self.cascade_probability),
            "local_device_stress": float(self.local_device_stress),
            "cloud_device_stress": float(self.cloud_device_stress),
            "direct_cloud_uses_web_search": bool(self.direct_cloud_uses_web_search),
            "selected_action": self.selected_action.value,
            "action_scores": [s.to_dict() for s in self.action_scores],
        }


@dataclass(frozen=True)
class UtilityRouteDecision:
    """Additive v2 wrapper returned by ``HybridRouterEngine.route_with_utility(...)``."""

    decision: RouteDecision
    recommended_cloud_mode: CloudExecutionMode
    recommend_web_search: bool
    utility_breakdown: ExpectedUtilityBreakdown | None
    bypassed_by_hard_gate: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.to_dict(),
            "recommended_cloud_mode": self.recommended_cloud_mode.value,
            "recommend_web_search": bool(self.recommend_web_search),
            "bypassed_by_hard_gate": bool(self.bypassed_by_hard_gate),
            "utility_breakdown": (
                None if self.utility_breakdown is None else self.utility_breakdown.to_dict()
            ),
        }


@dataclass(frozen=True)
class PrefixCascadeUpdate:
    """Result emitted by ``StreamingCascadeMonitor.on_chunk(...)``."""

    action: PrefixCascadeAction
    checked_at_checkpoint: bool
    prefix_score: float
    threshold: float
    triggered_signals: tuple[str, ...]
    chunk_index: int
    token_count: int
    elapsed_ms: float
    cascade_decision: CascadeDecision | None = None
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.value,
            "checked_at_checkpoint": bool(self.checked_at_checkpoint),
            "prefix_score": float(self.prefix_score),
            "threshold": float(self.threshold),
            "triggered_signals": list(self.triggered_signals),
            "chunk_index": int(self.chunk_index),
            "token_count": int(self.token_count),
            "elapsed_ms": float(self.elapsed_ms),
            "cascade_decision": (
                None if self.cascade_decision is None else self.cascade_decision.to_dict()
            ),
            "explanation": self.explanation,
        }


@dataclass(frozen=True)
class PolicyDefaultsArtifact:
    schema_version: str
    policy_id: str
    thresholds: PolicyThresholds
    privacy: PrivacyConfig
    cascade: CascadeConfig
    utility_policy: UtilityPolicyConfig = field(default_factory=UtilityPolicyConfig)
    streaming_cascade: StreamingCascadeConfig = field(default_factory=StreamingCascadeConfig)


@dataclass(frozen=True)
class LlmModelPricing:
    model_id: str
    provider: str
    deployment: str
    input_per_1m_usd: float
    output_per_1m_usd: float
    context_window_tokens: int
    notes: str


@dataclass(frozen=True)
class SearchProviderPricing:
    provider_id: str
    cost_per_query_usd: float
    requires_api_key: bool
    notes: str


@dataclass(frozen=True)
class PreflightAssumptions:
    assumed_cloud_search_queries: int
    assumed_cloud_output_tokens: int
    assumed_cloud_context_overhead_tokens: int


@dataclass(frozen=True)
class FallbackCloudRates:
    input_per_1m_usd: float
    output_per_1m_usd: float


@dataclass(frozen=True)
class PricingArtifact:
    schema_version: str
    pricing_version: str
    currency: str
    default_cloud_model: str
    default_search_provider: str
    preflight_assumptions: PreflightAssumptions
    fallback_cloud_rates: FallbackCloudRates
    llm_models: Mapping[str, LlmModelPricing]
    search_providers: Mapping[str, SearchProviderPricing]
