"""Multi-Turn KV-Cache-Aware & Speculative Session Router (v3).

Composes cleanly on top of :class:`router_core.utility.ExpectedUtilityRouter`
without mutating v1/v2 contracts. Models real server-side KV prompt caching
economics (ephemeral TTL, read discounts, cold write surcharges, minimum
cacheable prefix length, cloud execution mode & model-id invalidation),
conversational coherence penalties on Cloud->Local bounces, and speculative
prewarming hints (local engine load, cloud TLS handshake, cache TTL refresh).

All floating-point computations execute in strict IEEE-754 float64 arithmetic
with identical operation order to
``android/router-core/.../SessionCacheRouter.kt`` for ``<= 1e-12`` parity.

Hard Safety Invariants:
- L1 invalid input, L2 ``strict_local`` PII, L3 offline/captive-portal, and
  L4/L5 hard unrunnable ceilings are NEVER overridden by cache stickiness.
- Whenever ``not cloud_allowed`` or a hard gate bypassed utility scoring,
  ``cache_hit_expected`` is strictly ``False`` and ``prewarm_hint`` NEVER
  recommends cloud operations (``PREWARM_CLOUD_TLS`` or ``KEEP_CLOUD_CACHE_WARM``).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from router_core.features import (
    compile_cue_patterns,
    compile_prefix_pattern,
    normalize_text,
    trim_portable,
)
from router_core.types import (
    CloudExecutionMode,
    DeviceContext,
    IntentClass,
    PrivacyMode,
    RoutingTarget,
    ThermalStatus,
    UtilityPolicyConfig,
    UtilityPreset,
    UtilityRouteDecision,
)
from router_core.utility import ExpectedUtilityRouter

if TYPE_CHECKING:
    from router_core.engine import HybridRouterEngine


_TERMINAL_NON_CLOUD_TARGETS: frozenset[RoutingTarget] = frozenset(
    {
        RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL,
        RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL,
        RoutingTarget.REJECTED_INVALID_INPUT,
    }
)


class PrewarmHint(StrEnum):
    """Speculative runtime prewarming hint for the mobile client."""

    NONE = "NONE"
    PREWARM_LOCAL_ENGINE = "PREWARM_LOCAL_ENGINE"
    PREWARM_CLOUD_TLS = "PREWARM_CLOUD_TLS"
    KEEP_CLOUD_CACHE_WARM = "KEEP_CLOUD_CACHE_WARM"


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _validate_strict_bool(value: Any, name: str) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}")


def _validate_strict_int_min(value: Any, minimum: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    min_exclusive: bool = False,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if min_exclusive and f <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {value!r}")
        if not min_exclusive and f < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    if max_value is not None and f > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value!r}")
    return f


# ---------------------------------------------------------------------------
# Portable ASCII-Boundary Contextual Follow-Up / Anaphora Detector
# (Zero bare \b/\s/\w/\d — identical regex semantics in Python 3.12 & JVM 17)
# ---------------------------------------------------------------------------

CONTEXTUAL_FOLLOWUP_PHRASES: tuple[str, ...] = (
    "compare those",
    "compare them",
    "compare these two",
    "compare both",
    "why did that",
    "why is that",
    "how does that",
    "how did that",
    "what caused that",
    "is that true",
    "does that mean",
    "elaborate on that",
    "elaborate on this",
    "elaborate on the",
    "expand on that",
    "expand on this",
    "go deeper on",
    "dig deeper into",
    "tell me more about that",
    "tell me more about the",
    "explain that",
    "explain the first",
    "explain the second",
    "explain the third",
    "what about the first",
    "what about the second",
    "what about the third",
    "what about the last",
    "what about the other",
    "the first one",
    "the second one",
    "the third one",
    "the last one",
    "the other one",
    "both of them",
    "both of those",
    "all of those",
    "either of those",
    "neither of those",
    "each of those",
    "based on that",
    "from the above",
    "previous answer",
    "previous response",
    "your previous",
    "you mentioned",
    "you just said",
    "you listed",
    "you recommended",
    "those options",
    "those numbers",
    "those results",
    "those sources",
    "those citations",
    "those papers",
    "those models",
    "those points",
    "that answer",
    "that table",
    "that list",
    "that claim",
    "that study",
    "that benchmark",
    "that recommendation",
    "that conclusion",
    "summarize that",
    "summarize those",
    "translate that",
    "simplify that",
    "rewrite that",
    "format that",
    "convert that",
    "turn that into",
    "put that in",
    "put that into",
    "put those in",
    "put those into",
    "break that down",
    "break it down",
    "do the same for",
    "follow up",
    "follow-up",
    "followup",
)

CONTEXTUAL_FOLLOWUP_PREFIXES: tuple[str, ...] = (
    "and what about",
    "what about",
    "how about",
    "why did it",
    "why is it",
    "and why",
    "can you elaborate",
    "could you elaborate",
    "tell me more",
    "any caveats",
)

_FOLLOWUP_PHRASE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = compile_cue_patterns(
    CONTEXTUAL_FOLLOWUP_PHRASES
)
_FOLLOWUP_PREFIX_PATTERN: re.Pattern[str] = compile_prefix_pattern(CONTEXTUAL_FOLLOWUP_PREFIXES)


def detect_contextual_followup(query: str) -> bool:
    """Deterministically detect explicit anaphora / contextual follow-up prompts.

    Uses portable NFKC + lowercase + whitespace normalization and explicit
    ASCII boundary assertions ``(?<![a-z0-9])...(?![a-z0-9])`` matching
    ``SessionCacheRouter.kt`` identically across ASCII and Unicode inputs.
    """
    norm = normalize_text(query)
    if not norm:
        return False
    if _FOLLOWUP_PREFIX_PATTERN.match(norm) is not None:
        return True
    for phrase, pat in _FOLLOWUP_PHRASE_PATTERNS:
        if phrase in norm and pat.search(norm) is not None:
            return True
    return False


# ---------------------------------------------------------------------------
# Immutable Session State, Policy Configuration & Decision DTOs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConversationSessionState:
    """Immutable per-conversation KV-cache & runtime warmness state."""

    session_id: str = "default"
    turn_index: int = 0
    last_route_target: RoutingTarget | None = None
    last_cloud_mode: CloudExecutionMode = CloudExecutionMode.NONE
    last_cloud_model_id: str | None = None
    cached_cloud_prefix_tokens: int = 0
    seconds_since_last_cloud_turn: float | None = None
    consecutive_cloud_turns: int = 0
    consecutive_local_turns: int = 0
    local_model_warm: bool = False
    cloud_connection_warm: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.session_id, str) or trim_portable(self.session_id) == "":
            raise ValueError(f"session_id must be a non-empty string, got {self.session_id!r}")
        _validate_strict_int_min(self.turn_index, 0, "turn_index")
        if self.last_route_target is not None and not isinstance(
            self.last_route_target, RoutingTarget
        ):
            raise ValueError(
                f"last_route_target must be a RoutingTarget or None, got {self.last_route_target!r}"
            )
        if not isinstance(self.last_cloud_mode, CloudExecutionMode):
            raise ValueError(
                f"last_cloud_mode must be a CloudExecutionMode, got {self.last_cloud_mode!r}"
            )
        if self.last_cloud_model_id is not None and (
            not isinstance(self.last_cloud_model_id, str)
            or trim_portable(self.last_cloud_model_id) == ""
        ):
            raise ValueError(
                f"last_cloud_model_id must be a non-empty string or None, got {self.last_cloud_model_id!r}"
            )
        _validate_strict_int_min(
            self.cached_cloud_prefix_tokens, 0, "cached_cloud_prefix_tokens"
        )
        if self.seconds_since_last_cloud_turn is not None:
            _validate_finite_float(
                self.seconds_since_last_cloud_turn,
                "seconds_since_last_cloud_turn",
                min_value=0.0,
            )
        _validate_strict_int_min(self.consecutive_cloud_turns, 0, "consecutive_cloud_turns")
        _validate_strict_int_min(self.consecutive_local_turns, 0, "consecutive_local_turns")
        _validate_strict_bool(self.local_model_warm, "local_model_warm")
        _validate_strict_bool(self.cloud_connection_warm, "cloud_connection_warm")

    @classmethod
    def initial(
        cls,
        session_id: str = "default",
        *,
        local_model_warm: bool = False,
        cloud_connection_warm: bool = False,
    ) -> ConversationSessionState:
        """Create a fresh turn-0 conversation session state."""
        return cls(
            session_id=session_id,
            local_model_warm=local_model_warm,
            cloud_connection_warm=cloud_connection_warm,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "turn_index": int(self.turn_index),
            "last_route_target": (
                None if self.last_route_target is None else self.last_route_target.value
            ),
            "last_cloud_mode": self.last_cloud_mode.value,
            "last_cloud_model_id": self.last_cloud_model_id,
            "cached_cloud_prefix_tokens": int(self.cached_cloud_prefix_tokens),
            "seconds_since_last_cloud_turn": (
                None
                if self.seconds_since_last_cloud_turn is None
                else float(self.seconds_since_last_cloud_turn)
            ),
            "consecutive_cloud_turns": int(self.consecutive_cloud_turns),
            "consecutive_local_turns": int(self.consecutive_local_turns),
            "local_model_warm": bool(self.local_model_warm),
            "cloud_connection_warm": bool(self.cloud_connection_warm),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ConversationSessionState:
        raw_target = data.get("last_route_target")
        raw_age = data.get("seconds_since_last_cloud_turn")
        raw_model = data.get("last_cloud_model_id")
        return cls(
            session_id=str(data["session_id"]),
            turn_index=data["turn_index"],
            last_route_target=None if raw_target is None else RoutingTarget(str(raw_target)),
            last_cloud_mode=CloudExecutionMode(str(data["last_cloud_mode"])),
            last_cloud_model_id=None if raw_model is None else str(raw_model),
            cached_cloud_prefix_tokens=data["cached_cloud_prefix_tokens"],
            seconds_since_last_cloud_turn=None if raw_age is None else float(raw_age),
            consecutive_cloud_turns=data["consecutive_cloud_turns"],
            consecutive_local_turns=data["consecutive_local_turns"],
            local_model_warm=data["local_model_warm"],
            cloud_connection_warm=data["cloud_connection_warm"],
        )


@dataclass(frozen=True)
class SessionCachePolicyConfig:
    """Validated KV prompt cache, coherence, and speculative prewarm parameters."""

    cache_ttl_seconds: float = 300.0
    cache_read_multiplier: float = 0.10
    cache_write_multiplier: float = 1.25
    min_cacheable_prefix_tokens: int = 1024
    estimated_turn_reply_tokens: int = 320
    context_switch_quality_penalty: float = 0.05
    anaphora_followup_quality_penalty: float = 0.09
    ttl_expiry_bounce_risk_weight: float = 0.50
    max_session_utility_adjustment: float = 0.20
    prewarm_cloud_p_threshold: float = 0.60
    prewarm_local_p_threshold: float = 0.35
    prewarm_ttl_refresh_margin_s: float = 45.0

    def __post_init__(self) -> None:
        ttl = _validate_finite_float(
            self.cache_ttl_seconds, "cache_ttl_seconds", min_value=0.0, min_exclusive=True
        )
        _validate_finite_float(
            self.cache_read_multiplier, "cache_read_multiplier", min_value=0.0, max_value=1.0
        )
        _validate_finite_float(
            self.cache_write_multiplier, "cache_write_multiplier", min_value=1.0
        )
        _validate_strict_int_min(
            self.min_cacheable_prefix_tokens, 1, "min_cacheable_prefix_tokens"
        )
        _validate_strict_int_min(
            self.estimated_turn_reply_tokens, 0, "estimated_turn_reply_tokens"
        )
        _validate_finite_float(
            self.context_switch_quality_penalty,
            "context_switch_quality_penalty",
            min_value=0.0,
            max_value=1.0,
        )
        _validate_finite_float(
            self.anaphora_followup_quality_penalty,
            "anaphora_followup_quality_penalty",
            min_value=0.0,
            max_value=1.0,
        )
        _validate_finite_float(
            self.ttl_expiry_bounce_risk_weight,
            "ttl_expiry_bounce_risk_weight",
            min_value=0.0,
            max_value=1.0,
        )
        _validate_finite_float(
            self.max_session_utility_adjustment,
            "max_session_utility_adjustment",
            min_value=0.0,
            max_value=1.0,
        )
        p_cloud_thr = _validate_finite_float(
            self.prewarm_cloud_p_threshold,
            "prewarm_cloud_p_threshold",
            min_value=0.0,
            max_value=1.0,
        )
        p_local_thr = _validate_finite_float(
            self.prewarm_local_p_threshold,
            "prewarm_local_p_threshold",
            min_value=0.0,
            max_value=1.0,
        )
        if p_local_thr > p_cloud_thr:
            raise ValueError(
                f"prewarm_local_p_threshold ({p_local_thr}) must be <= "
                f"prewarm_cloud_p_threshold ({p_cloud_thr})"
            )
        _validate_finite_float(
            self.prewarm_ttl_refresh_margin_s,
            "prewarm_ttl_refresh_margin_s",
            min_value=0.0,
            max_value=ttl,
        )

    @classmethod
    def standard_cache(cls) -> SessionCachePolicyConfig:
        """Standard OpenRouter/Gemini prompt caching profile (0.10x read, 1.00x write, 300s TTL)."""
        return cls(
            cache_ttl_seconds=300.0,
            cache_read_multiplier=0.10,
            cache_write_multiplier=1.00,
        )

    @classmethod
    def anthropic_cache(cls) -> SessionCachePolicyConfig:
        """Anthropic-style ephemeral prompt caching profile (0.05x read, 1.25x write, 300s TTL)."""
        return cls(
            cache_ttl_seconds=300.0,
            cache_read_multiplier=0.05,
            cache_write_multiplier=1.25,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cache_ttl_seconds": float(self.cache_ttl_seconds),
            "cache_read_multiplier": float(self.cache_read_multiplier),
            "cache_write_multiplier": float(self.cache_write_multiplier),
            "min_cacheable_prefix_tokens": int(self.min_cacheable_prefix_tokens),
            "estimated_turn_reply_tokens": int(self.estimated_turn_reply_tokens),
            "context_switch_quality_penalty": float(self.context_switch_quality_penalty),
            "anaphora_followup_quality_penalty": float(self.anaphora_followup_quality_penalty),
            "ttl_expiry_bounce_risk_weight": float(self.ttl_expiry_bounce_risk_weight),
            "max_session_utility_adjustment": float(self.max_session_utility_adjustment),
            "prewarm_cloud_p_threshold": float(self.prewarm_cloud_p_threshold),
            "prewarm_local_p_threshold": float(self.prewarm_local_p_threshold),
            "prewarm_ttl_refresh_margin_s": float(self.prewarm_ttl_refresh_margin_s),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SessionCachePolicyConfig:
        return cls(
            cache_ttl_seconds=data["cache_ttl_seconds"],
            cache_read_multiplier=data["cache_read_multiplier"],
            cache_write_multiplier=data["cache_write_multiplier"],
            min_cacheable_prefix_tokens=data["min_cacheable_prefix_tokens"],
            estimated_turn_reply_tokens=data["estimated_turn_reply_tokens"],
            context_switch_quality_penalty=data["context_switch_quality_penalty"],
            anaphora_followup_quality_penalty=data["anaphora_followup_quality_penalty"],
            ttl_expiry_bounce_risk_weight=data["ttl_expiry_bounce_risk_weight"],
            max_session_utility_adjustment=data["max_session_utility_adjustment"],
            prewarm_cloud_p_threshold=data["prewarm_cloud_p_threshold"],
            prewarm_local_p_threshold=data["prewarm_local_p_threshold"],
            prewarm_ttl_refresh_margin_s=data["prewarm_ttl_refresh_margin_s"],
        )


@dataclass(frozen=True)
class SessionRouteDecision:
    """Complete multi-turn KV-cache-aware & speculative routing decision."""

    base_utility_decision: UtilityRouteDecision
    final_target: RoutingTarget
    final_cloud_mode: CloudExecutionMode
    recommend_web_search: bool
    cache_hit_expected: bool
    cache_invalidated_reason: str | None
    is_contextual_followup: bool
    baseline_cloud_input_cost_usd: float
    effective_cloud_input_cost_usd: float
    cache_cost_savings_usd: float
    adjusted_local_utility: float
    adjusted_cascade_utility: float
    adjusted_cloud_utility: float
    session_reasons: tuple[str, ...]
    prewarm_hint: PrewarmHint
    updated_session_state: ConversationSessionState

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_utility_decision": self.base_utility_decision.to_dict(),
            "final_target": self.final_target.value,
            "final_cloud_mode": self.final_cloud_mode.value,
            "recommend_web_search": bool(self.recommend_web_search),
            "cache_hit_expected": bool(self.cache_hit_expected),
            "cache_invalidated_reason": self.cache_invalidated_reason,
            "is_contextual_followup": bool(self.is_contextual_followup),
            "baseline_cloud_input_cost_usd": float(self.baseline_cloud_input_cost_usd),
            "effective_cloud_input_cost_usd": float(self.effective_cloud_input_cost_usd),
            "cache_cost_savings_usd": float(self.cache_cost_savings_usd),
            "adjusted_local_utility": float(self.adjusted_local_utility),
            "adjusted_cascade_utility": float(self.adjusted_cascade_utility),
            "adjusted_cloud_utility": float(self.adjusted_cloud_utility),
            "session_reasons": list(self.session_reasons),
            "prewarm_hint": self.prewarm_hint.value,
            "updated_session_state": self.updated_session_state.to_dict(),
        }


# ---------------------------------------------------------------------------
# Pure Functional State Updater & Speculative Prewarm Recommender
# ---------------------------------------------------------------------------


def advance_session_state(
    state: ConversationSessionState,
    *,
    routed_target: RoutingTarget,
    routed_cloud_mode: CloudExecutionMode,
    cloud_model_id: str | None,
    estimated_input_tokens: int,
    turn_context_overhead_tokens: int,
    cache_hit: bool,
    config: SessionCachePolicyConfig | None = None,
    elapsed_seconds: float | None = None,
) -> ConversationSessionState:
    """Pure functional transition returning the next :class:`ConversationSessionState`."""
    cfg = SessionCachePolicyConfig() if config is None else config
    _validate_strict_int_min(estimated_input_tokens, 0, "estimated_input_tokens")
    _validate_strict_int_min(turn_context_overhead_tokens, 0, "turn_context_overhead_tokens")
    if elapsed_seconds is not None:
        _validate_finite_float(elapsed_seconds, "elapsed_seconds", min_value=0.0)
    _validate_strict_bool(cache_hit, "cache_hit")

    if state.seconds_since_last_cloud_turn is None:
        effective_age_s: float | None = None
    elif elapsed_seconds is None:
        effective_age_s = float(state.seconds_since_last_cloud_turn)
    else:
        effective_age_s = float(state.seconds_since_last_cloud_turn) + float(elapsed_seconds)

    next_turn = state.turn_index + 1

    if routed_target == RoutingTarget.CLOUD:
        turn_tokens = (
            int(estimated_input_tokens)
            + int(turn_context_overhead_tokens)
            + int(cfg.estimated_turn_reply_tokens)
        )
        can_extend_prefix = (
            cache_hit
            or (
                state.last_cloud_mode == routed_cloud_mode
                and routed_cloud_mode != CloudExecutionMode.NONE
                and state.last_cloud_model_id == cloud_model_id
                and effective_age_s is not None
                and effective_age_s <= cfg.cache_ttl_seconds
            )
        )
        next_prefix = (
            state.cached_cloud_prefix_tokens + turn_tokens
            if can_extend_prefix
            else turn_tokens
        )
        return ConversationSessionState(
            session_id=state.session_id,
            turn_index=next_turn,
            last_route_target=RoutingTarget.CLOUD,
            last_cloud_mode=routed_cloud_mode,
            last_cloud_model_id=cloud_model_id,
            cached_cloud_prefix_tokens=next_prefix,
            seconds_since_last_cloud_turn=0.0,
            consecutive_cloud_turns=state.consecutive_cloud_turns + 1,
            consecutive_local_turns=0,
            local_model_warm=state.local_model_warm,
            cloud_connection_warm=True,
        )

    if routed_target in (RoutingTarget.LOCAL, RoutingTarget.LOCAL_THEN_CASCADE):
        return ConversationSessionState(
            session_id=state.session_id,
            turn_index=next_turn,
            last_route_target=routed_target,
            last_cloud_mode=state.last_cloud_mode,
            last_cloud_model_id=state.last_cloud_model_id,
            cached_cloud_prefix_tokens=state.cached_cloud_prefix_tokens,
            seconds_since_last_cloud_turn=effective_age_s,
            consecutive_cloud_turns=0,
            consecutive_local_turns=state.consecutive_local_turns + 1,
            local_model_warm=True,
            cloud_connection_warm=state.cloud_connection_warm,
        )

    # Terminal blocked / rejected targets do not run either local or cloud inference.
    next_cloud_warm = (
        False
        if routed_target == RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL
        else state.cloud_connection_warm
    )
    return ConversationSessionState(
        session_id=state.session_id,
        turn_index=next_turn,
        last_route_target=routed_target,
        last_cloud_mode=state.last_cloud_mode,
        last_cloud_model_id=state.last_cloud_model_id,
        cached_cloud_prefix_tokens=state.cached_cloud_prefix_tokens,
        seconds_since_last_cloud_turn=effective_age_s,
        consecutive_cloud_turns=state.consecutive_cloud_turns,
        consecutive_local_turns=state.consecutive_local_turns,
        local_model_warm=state.local_model_warm,
        cloud_connection_warm=next_cloud_warm,
    )


def recommend_prewarm_hint(
    p_cloud: float,
    device_context: DeviceContext,
    session_state: ConversationSessionState,
    config: SessionCachePolicyConfig | None = None,
    *,
    cloud_allowed: bool = True,
    min_free_ram_mb: int = 512,
    thermal_severe_min_status: ThermalStatus = ThermalStatus.SEVERE,
    thermal_headroom_light: float = 0.85,
    thermal_headroom_moderate: float = 0.95,
    thermal_headroom_severe: float = 1.0,
) -> PrewarmHint:
    """Pure speculative prewarming recommender.

    Never emits ``PREWARM_CLOUD_TLS`` or ``KEEP_CLOUD_CACHE_WARM`` when
    ``not cloud_allowed`` or when network is offline / behind a captive portal.
    """
    cfg = SessionCachePolicyConfig() if config is None else config
    p_c = _validate_finite_float(p_cloud, "p_cloud", min_value=0.0, max_value=1.0)
    _validate_strict_bool(cloud_allowed, "cloud_allowed")

    net_allows_cloud = (
        cloud_allowed
        and device_context.network.is_connected
        and device_context.network.is_validated
    )

    # 1. Highest priority: keep an active warm cloud KV cache from expiring within refresh margin
    if (
        net_allows_cloud
        and session_state.last_cloud_mode != CloudExecutionMode.NONE
        and session_state.cached_cloud_prefix_tokens >= cfg.min_cacheable_prefix_tokens
        and session_state.seconds_since_last_cloud_turn is not None
    ):
        remaining_ttl_s = cfg.cache_ttl_seconds - float(session_state.seconds_since_last_cloud_turn)
        if 0.0 <= remaining_ttl_s <= cfg.prewarm_ttl_refresh_margin_s:
            return PrewarmHint.KEEP_CLOUD_CACHE_WARM

    # 2. Pre-open TLS/HTTP2 socket when cloud is allowed, connection is cold, and p_cloud is high
    if (
        net_allows_cloud
        and not session_state.cloud_connection_warm
        and p_c >= cfg.prewarm_cloud_p_threshold
    ):
        return PrewarmHint.PREWARM_CLOUD_TLS

    # 3. Prewarm local engine weights when local is cold, p_cloud is low, and RAM/thermal permit
    if not session_state.local_model_warm and p_c <= cfg.prewarm_local_p_threshold:
        eff_thermal = device_context.thermal.resolved_effective_status(
            light=thermal_headroom_light,
            moderate=thermal_headroom_moderate,
            severe=thermal_headroom_severe,
        )
        ram_ok = (
            not device_context.memory.low_memory
            and device_context.memory.avail_mem_mb >= min_free_ram_mb
        )
        thermal_ok = (
            eff_thermal.severity < ThermalStatus.MODERATE.severity
            and eff_thermal.severity < thermal_severe_min_status.severity
        )
        if ram_ok and thermal_ok:
            return PrewarmHint.PREWARM_LOCAL_ENGINE

    return PrewarmHint.NONE


# ---------------------------------------------------------------------------
# Multi-Turn KV-Cache-Aware & Speculative Session Router
# ---------------------------------------------------------------------------


class SessionCacheRouter:
    """Composes on top of :class:`ExpectedUtilityRouter` for multi-turn KV-cache routing."""

    def __init__(
        self,
        utility_router: ExpectedUtilityRouter,
        *,
        session_config: SessionCachePolicyConfig | None = None,
    ) -> None:
        self.utility_router = utility_router
        self.session_config = (
            SessionCachePolicyConfig() if session_config is None else session_config
        )

    @classmethod
    def from_engine(
        cls,
        engine: HybridRouterEngine,
        *,
        session_config: SessionCachePolicyConfig | None = None,
    ) -> SessionCacheRouter:
        """Build a :class:`SessionCacheRouter` wrapping an existing :class:`HybridRouterEngine`."""
        return cls(engine.utility_router, session_config=session_config)

    def route(
        self,
        query: str,
        *,
        session_state: ConversationSessionState | None = None,
        elapsed_seconds: float | None = None,
        session_config: SessionCachePolicyConfig | None = None,
        privacy_mode: PrivacyMode | str | None = None,
        device_context: DeviceContext | None = None,
        enable_cascade: bool | None = None,
        request_id: str | None = None,
        top_k: int = 8,
        preset: UtilityPreset | str | None = None,
        lambda_cost: float | None = None,
        lambda_latency: float | None = None,
        lambda_device: float | None = None,
        gamma_cascade: float | None = None,
        early_abort_enabled: bool = True,
        cloud_model_id: str | None = None,
        search_provider_id: str | None = None,
        utility_config: UtilityPolicyConfig | None = None,
    ) -> SessionRouteDecision:
        """Route one turn using base Expected-Utility + multi-turn KV-cache & coherence economics."""
        cfg = self.session_config if session_config is None else session_config
        state = (
            ConversationSessionState.initial() if session_state is None else session_state
        )
        if elapsed_seconds is not None:
            _validate_finite_float(elapsed_seconds, "elapsed_seconds", min_value=0.0)

        ctx = DeviceContext.default_healthy() if device_context is None else device_context
        util_cfg = (
            self.utility_router.policy.utility_policy
            if utility_config is None
            else utility_config
        )
        thresholds = self.utility_router.policy.thresholds
        pricing = self.utility_router.cost_estimator.pricing

        # Effective age of the server-side cloud KV cache at the start of this turn
        if state.seconds_since_last_cloud_turn is None:
            effective_cloud_age_s: float | None = None
        elif elapsed_seconds is None:
            effective_cloud_age_s = float(state.seconds_since_last_cloud_turn)
        else:
            effective_cloud_age_s = float(state.seconds_since_last_cloud_turn) + float(
                elapsed_seconds
            )

        effective_state_for_prewarm = ConversationSessionState(
            session_id=state.session_id,
            turn_index=state.turn_index,
            last_route_target=state.last_route_target,
            last_cloud_mode=state.last_cloud_mode,
            last_cloud_model_id=state.last_cloud_model_id,
            cached_cloud_prefix_tokens=state.cached_cloud_prefix_tokens,
            seconds_since_last_cloud_turn=effective_cloud_age_s,
            consecutive_cloud_turns=state.consecutive_cloud_turns,
            consecutive_local_turns=state.consecutive_local_turns,
            local_model_warm=state.local_model_warm,
            cloud_connection_warm=state.cloud_connection_warm,
        )

        # 1. Delegate to unmodified v2 ExpectedUtilityRouter
        base = self.utility_router.route(
            query,
            privacy_mode=privacy_mode,
            device_context=ctx,
            enable_cascade=enable_cascade,
            request_id=request_id,
            top_k=top_k,
            preset=preset,
            lambda_cost=lambda_cost,
            lambda_latency=lambda_latency,
            lambda_device=lambda_device,
            gamma_cascade=gamma_cascade,
            early_abort_enabled=early_abort_enabled,
            cloud_model_id=cloud_model_id,
            search_provider_id=search_provider_id,
            utility_config=utility_config,
        )

        is_contextual_followup = detect_contextual_followup(query)

        effective_cloud_model_id = (
            cloud_model_id
            if (cloud_model_id is not None and cloud_model_id != "")
            else pricing.default_cloud_model
        )
        model_spec = pricing.llm_models.get(effective_cloud_model_id)
        if model_spec is not None:
            input_rate_per_1m = (
                0.0 if model_spec.deployment == "local" else float(model_spec.input_per_1m_usd)
            )
        else:
            input_rate_per_1m = float(pricing.fallback_cloud_rates.input_per_1m_usd)

        p_cloud_for_prewarm = (
            base.decision.ml_prediction.p_cloud if base.decision.ml_prediction is not None else 0.0
        )

        # 2. Hard Safety Gate Preservation (L1-L3 privacy/offline/invalid & L4-L5 unrunnable)
        is_privacy_or_offline_blocked = (
            base.decision.target in _TERMINAL_NON_CLOUD_TARGETS
            or not base.decision.cloud_allowed
        )
        is_hard_gate = (
            is_privacy_or_offline_blocked
            or base.bypassed_by_hard_gate
            or base.utility_breakdown is None
            or base.decision.ml_prediction is None
        )

        if is_hard_gate:
            final_target = base.decision.target
            final_cloud_mode = base.recommended_cloud_mode
            recommend_web_search = base.recommend_web_search

            if is_privacy_or_offline_blocked:
                cache_inv_reason: str | None = "PRIVACY_OR_OFFLINE_BLOCKED"
                baseline_in_cost = 0.0
                effective_in_cost = 0.0
                cache_savings = 0.0
                turn_overhead_tokens = 0
                session_reasons: tuple[str, ...] = (
                    "HARD_GATE_PRESERVED",
                    "PRIVACY_OR_OFFLINE_BLOCKED",
                )
            else:
                cache_inv_reason = "HARD_GATE_BYPASS"
                turn_overhead_tokens = (
                    pricing.preflight_assumptions.assumed_cloud_context_overhead_tokens
                    if final_cloud_mode == CloudExecutionMode.CLOUD_WEB_RESEARCH
                    else util_cfg.direct_llm_context_overhead_tokens
                )
                effective_prefix = (
                    state.cached_cloud_prefix_tokens
                    if state.last_cloud_mode != CloudExecutionMode.NONE
                    else 0
                )
                total_in_tokens = (
                    effective_prefix
                    + max(0, base.decision.estimated_input_tokens)
                    + turn_overhead_tokens
                )
                baseline_in_cost = (float(total_in_tokens) * input_rate_per_1m) / 1_000_000.0
                effective_in_cost = baseline_in_cost
                cache_savings = 0.0
                session_reasons = ("HARD_GATE_PRESERVED", "L4_L5_HARD_OFFLOAD")

            updated_state = advance_session_state(
                state,
                routed_target=final_target,
                routed_cloud_mode=final_cloud_mode,
                cloud_model_id=(
                    effective_cloud_model_id if final_target == RoutingTarget.CLOUD else None
                ),
                estimated_input_tokens=max(0, base.decision.estimated_input_tokens),
                turn_context_overhead_tokens=turn_overhead_tokens,
                cache_hit=False,
                config=cfg,
                elapsed_seconds=elapsed_seconds,
            )
            prewarm_hint = (
                PrewarmHint.NONE
                if final_target == RoutingTarget.REJECTED_INVALID_INPUT
                else recommend_prewarm_hint(
                    p_cloud=p_cloud_for_prewarm,
                    device_context=ctx,
                    session_state=effective_state_for_prewarm,
                    config=cfg,
                    cloud_allowed=base.decision.cloud_allowed,
                    min_free_ram_mb=thresholds.min_free_ram_mb,
                    thermal_severe_min_status=thresholds.thermal_severe_min_status,
                    thermal_headroom_light=thresholds.thermal_headroom_light,
                    thermal_headroom_moderate=thresholds.thermal_headroom_moderate,
                    thermal_headroom_severe=thresholds.thermal_headroom_severe,
                )
            )
            return SessionRouteDecision(
                base_utility_decision=base,
                final_target=final_target,
                final_cloud_mode=final_cloud_mode,
                recommend_web_search=recommend_web_search,
                cache_hit_expected=False,
                cache_invalidated_reason=cache_inv_reason,
                is_contextual_followup=is_contextual_followup,
                baseline_cloud_input_cost_usd=baseline_in_cost,
                effective_cloud_input_cost_usd=effective_in_cost,
                cache_cost_savings_usd=cache_savings,
                adjusted_local_utility=0.0,
                adjusted_cascade_utility=0.0,
                adjusted_cloud_utility=0.0,
                session_reasons=session_reasons,
                prewarm_hint=prewarm_hint,
                updated_session_state=updated_state,
            )

        # 3. Feasible Prompt: KV-Cache Eligibility, Economics & Session Utility Adjustment
        bd = base.utility_breakdown
        ml_pred = base.decision.ml_prediction
        assert bd is not None
        assert ml_pred is not None

        score_map = {score.action: score for score in bd.action_scores}
        score_local = score_map[RoutingTarget.LOCAL]
        score_cloud = score_map[RoutingTarget.CLOUD]
        cascade_enabled = RoutingTarget.LOCAL_THEN_CASCADE in score_map
        u_local_base = score_local.total_utility
        u_cloud_base = score_cloud.total_utility
        u_cascade_base = (
            score_map[RoutingTarget.LOCAL_THEN_CASCADE].total_utility if cascade_enabled else 0.0
        )

        # 3.1 Candidate cloud execution mode & contextual follow-up mode continuity
        has_active_cloud_context = state.last_cloud_mode != CloudExecutionMode.NONE and (
            state.last_route_target in (RoutingTarget.CLOUD, RoutingTarget.LOCAL_THEN_CASCADE)
            or (
                effective_cloud_age_s is not None
                and effective_cloud_age_s <= cfg.cache_ttl_seconds
            )
        )
        base_cloud_mode = (
            CloudExecutionMode.CLOUD_WEB_RESEARCH
            if bd.direct_cloud_uses_web_search
            else CloudExecutionMode.CLOUD_DIRECT_LLM
        )
        inherited_cloud_mode = (
            has_active_cloud_context
            and is_contextual_followup
            and state.last_cloud_mode == CloudExecutionMode.CLOUD_WEB_RESEARCH
            and not bd.direct_cloud_uses_web_search
        )
        candidate_cloud_mode = (
            CloudExecutionMode.CLOUD_WEB_RESEARCH if inherited_cloud_mode else base_cloud_mode
        )

        # 3.2 Deterministic KV-cache validity & invalidation reason
        prefix_tokens = state.cached_cloud_prefix_tokens
        if (
            state.last_cloud_mode == CloudExecutionMode.NONE
            or prefix_tokens == 0
            or effective_cloud_age_s is None
        ):
            cache_valid = False
            invalidation_reason: str | None = "NO_PRIOR_CLOUD_CACHE"
        elif prefix_tokens < cfg.min_cacheable_prefix_tokens:
            cache_valid = False
            invalidation_reason = "PREFIX_BELOW_MIN_TOKENS"
        elif effective_cloud_age_s > cfg.cache_ttl_seconds:
            cache_valid = False
            invalidation_reason = "TTL_EXPIRED"
        elif state.last_cloud_model_id != effective_cloud_model_id:
            cache_valid = False
            invalidation_reason = "MODEL_ID_MISMATCH"
        elif state.last_cloud_mode != candidate_cloud_mode:
            cache_valid = False
            invalidation_reason = "CLOUD_MODE_MISMATCH"
        else:
            cache_valid = True
            invalidation_reason = None

        # 3.3 Exact cloud input cost economics (baseline vs cache-adjusted)
        turn_overhead_tokens = (
            pricing.preflight_assumptions.assumed_cloud_context_overhead_tokens
            if candidate_cloud_mode == CloudExecutionMode.CLOUD_WEB_RESEARCH
            else util_cfg.direct_llm_context_overhead_tokens
        )
        new_turn_input_tokens = max(0, base.decision.estimated_input_tokens) + turn_overhead_tokens
        effective_prefix_tokens = (
            prefix_tokens if state.last_cloud_mode != CloudExecutionMode.NONE else 0
        )
        total_cloud_input_tokens = effective_prefix_tokens + new_turn_input_tokens

        cand_baseline_in_cost = (float(total_cloud_input_tokens) * input_rate_per_1m) / 1_000_000.0
        if cache_valid:
            cand_effective_in_cost = (
                (float(prefix_tokens) * cfg.cache_read_multiplier + float(new_turn_input_tokens))
                * input_rate_per_1m
            ) / 1_000_000.0
        elif total_cloud_input_tokens >= cfg.min_cacheable_prefix_tokens:
            cand_effective_in_cost = (
                float(total_cloud_input_tokens) * cfg.cache_write_multiplier * input_rate_per_1m
            ) / 1_000_000.0
        else:
            cand_effective_in_cost = cand_baseline_in_cost

        cand_cache_savings_usd = cand_baseline_in_cost - cand_effective_in_cost

        # 3.4 Conversational coherence penalty, KV-cache bonus & TTL bounce risk
        is_clear_standalone_local = (
            (not is_contextual_followup)
            and ml_pred.predicted_class == IntentClass.LOCAL_TRANSFORM
            and ml_pred.p_cloud < 0.20
        )

        if not has_active_cloud_context:
            coherence_penalty = 0.0
        elif is_contextual_followup:
            coherence_penalty = cfg.anaphora_followup_quality_penalty
        elif is_clear_standalone_local or ml_pred.p_cloud < 0.20:
            coherence_penalty = 0.0
        elif state.last_route_target == RoutingTarget.CLOUD:
            coherence_penalty = cfg.context_switch_quality_penalty
        else:
            coherence_penalty = 0.0

        cloud_relevance = 1.0 if is_contextual_followup else ml_pred.p_cloud
        ref_cost = util_cfg.reference_cloud_cost_usd
        ref_lat = util_cfg.reference_latency_ms
        lam_cost = bd.lambda_cost

        if cache_valid and effective_cloud_age_s is not None:
            cost_savings_util = lam_cost * (max(0.0, cand_cache_savings_usd) / ref_cost)
            prefill_ms_saved = min(400.0, float(prefix_tokens) * 0.10)
            tls_ms_saved = 45.0 if state.cloud_connection_warm else 0.0
            lat_bonus_util = bd.lambda_latency * ((prefill_ms_saved + tls_ms_saved) / ref_lat)
            cache_cloud_bonus = cloud_relevance * (cost_savings_util + lat_bonus_util)

            ttl_urgency = _clip(effective_cloud_age_s / cfg.cache_ttl_seconds, 0.0, 1.0)
            rewrite_cost_usd = (
                float(prefix_tokens) * cfg.cache_write_multiplier * input_rate_per_1m
            ) / 1_000_000.0
            ttl_bounce_penalty = (
                cloud_relevance
                * lam_cost
                * (cfg.ttl_expiry_bounce_risk_weight * ttl_urgency * rewrite_cost_usd / ref_cost)
            )
            cache_write_penalty = 0.0
        else:
            cache_cloud_bonus = 0.0
            ttl_bounce_penalty = 0.0
            cache_write_penalty = lam_cost * (max(0.0, -cand_cache_savings_usd) / ref_cost)

        if inherited_cloud_mode:
            p0 = ml_pred.class_probabilities[IntentClass.LOCAL_TRANSFORM.value]
            p1 = ml_pred.class_probabilities[IntentClass.LOCAL_SIMPLE_QA.value]
            p2 = ml_pred.class_probabilities[IntentClass.CLOUD_FRESHNESS.value]
            p3 = ml_pred.class_probabilities[IntentClass.CLOUD_COMPLEX_RESEARCH.value]
            q_cloud_web = (
                p0 * util_cfg.q_cloud[0]
                + p1 * util_cfg.q_cloud[1]
                + p2 * util_cfg.q_cloud[2]
                + p3 * util_cfg.q_cloud[3]
            )
            mode_continuity_bonus = max(0.0, q_cloud_web - score_cloud.expected_quality)
        else:
            mode_continuity_bonus = 0.0

        # 3.5 Enforce max_session_utility_adjustment cap identically on both platforms
        raw_local_penalty = coherence_penalty + ttl_bounce_penalty
        raw_cloud_bonus = cache_cloud_bonus + mode_continuity_bonus - cache_write_penalty
        pos_cloud_bonus = max(0.0, raw_cloud_bonus)
        neg_cloud_penalty = max(0.0, -raw_cloud_bonus)
        total_stickiness = raw_local_penalty + pos_cloud_bonus

        if total_stickiness > cfg.max_session_utility_adjustment and total_stickiness > 0.0:
            scale = cfg.max_session_utility_adjustment / total_stickiness
            local_penalty = raw_local_penalty * scale
            cloud_bonus = pos_cloud_bonus * scale
            stickiness_capped = True
        else:
            local_penalty = raw_local_penalty
            cloud_bonus = pos_cloud_bonus
            stickiness_capped = False

        capped_write_penalty = min(neg_cloud_penalty, cfg.max_session_utility_adjustment)

        rho_bar = bd.cascade_probability
        adjusted_local_utility = u_local_base - local_penalty
        adjusted_cloud_utility = u_cloud_base + cloud_bonus - capped_write_penalty
        adjusted_cascade_utility = (
            u_cascade_base - (1.0 - rho_bar) * local_penalty - rho_bar * capped_write_penalty
            if cascade_enabled
            else 0.0
        )

        # 3.6 Deterministic tie-breaking: LOCAL > LOCAL_THEN_CASCADE > CLOUD
        final_target = RoutingTarget.LOCAL
        best_utility = adjusted_local_utility
        if cascade_enabled and adjusted_cascade_utility > best_utility:
            final_target = RoutingTarget.LOCAL_THEN_CASCADE
            best_utility = adjusted_cascade_utility
        if adjusted_cloud_utility > best_utility:
            final_target = RoutingTarget.CLOUD

        if final_target == RoutingTarget.CLOUD:
            final_cloud_mode = candidate_cloud_mode
            recommend_web_search = final_cloud_mode == CloudExecutionMode.CLOUD_WEB_RESEARCH
            cache_hit_expected = cache_valid
            reported_baseline_cost = cand_baseline_in_cost
            reported_effective_cost = cand_effective_in_cost
            reported_savings = cand_cache_savings_usd
        elif final_target == RoutingTarget.LOCAL_THEN_CASCADE:
            final_cloud_mode = CloudExecutionMode.CLOUD_WEB_RESEARCH
            recommend_web_search = True
            cache_hit_expected = False
            reported_baseline_cost = 0.0
            reported_effective_cost = 0.0
            reported_savings = 0.0
        else:
            final_cloud_mode = CloudExecutionMode.NONE
            recommend_web_search = False
            cache_hit_expected = False
            reported_baseline_cost = 0.0
            reported_effective_cost = 0.0
            reported_savings = 0.0

        reasons: list[str] = []
        if cache_valid:
            reasons.append("WARM_CLOUD_CACHE_ELIGIBLE")
        elif invalidation_reason is not None:
            reasons.append(f"CACHE_MISS_{invalidation_reason}")
        if is_contextual_followup:
            reasons.append("CONTEXTUAL_FOLLOWUP_DETECTED")
        if inherited_cloud_mode:
            reasons.append("FOLLOWUP_INHERITED_CLOUD_WEB_MODE")
        if coherence_penalty > 0.0:
            reasons.append("CONTEXT_SWITCH_COHERENCE_PENALTY")
        if ttl_bounce_penalty > 0.0:
            reasons.append("TTL_EXPIRY_BOUNCE_RISK")
        if stickiness_capped:
            reasons.append("SESSION_STICKINESS_CAPPED")
        if final_target != base.decision.target:
            reasons.append(
                f"SESSION_OVERRIDE_{base.decision.target.value}_TO_{final_target.value}"
            )
        if cache_hit_expected:
            reasons.append("CLOUD_KV_CACHE_HIT_EXPECTED")

        updated_state = advance_session_state(
            state,
            routed_target=final_target,
            routed_cloud_mode=final_cloud_mode,
            cloud_model_id=(
                effective_cloud_model_id if final_target == RoutingTarget.CLOUD else None
            ),
            estimated_input_tokens=max(0, base.decision.estimated_input_tokens),
            turn_context_overhead_tokens=(
                turn_overhead_tokens if final_target == RoutingTarget.CLOUD else 0
            ),
            cache_hit=cache_hit_expected,
            config=cfg,
            elapsed_seconds=elapsed_seconds,
        )

        prewarm_hint = recommend_prewarm_hint(
            p_cloud=p_cloud_for_prewarm,
            device_context=ctx,
            session_state=effective_state_for_prewarm,
            config=cfg,
            cloud_allowed=base.decision.cloud_allowed,
            min_free_ram_mb=thresholds.min_free_ram_mb,
            thermal_severe_min_status=thresholds.thermal_severe_min_status,
            thermal_headroom_light=thresholds.thermal_headroom_light,
            thermal_headroom_moderate=thresholds.thermal_headroom_moderate,
            thermal_headroom_severe=thresholds.thermal_headroom_severe,
        )

        return SessionRouteDecision(
            base_utility_decision=base,
            final_target=final_target,
            final_cloud_mode=final_cloud_mode,
            recommend_web_search=recommend_web_search,
            cache_hit_expected=cache_hit_expected,
            cache_invalidated_reason=invalidation_reason,
            is_contextual_followup=is_contextual_followup,
            baseline_cloud_input_cost_usd=reported_baseline_cost,
            effective_cloud_input_cost_usd=reported_effective_cost,
            cache_cost_savings_usd=reported_savings,
            adjusted_local_utility=adjusted_local_utility,
            adjusted_cascade_utility=adjusted_cascade_utility,
            adjusted_cloud_utility=adjusted_cloud_utility,
            session_reasons=tuple(reasons),
            prewarm_hint=prewarm_hint,
            updated_session_state=updated_state,
        )
