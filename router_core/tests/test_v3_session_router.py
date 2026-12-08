"""Comprehensive unit, validation, safety, and golden conformance tests for v3 SessionCacheRouter."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from router_core import (
    CloudExecutionMode,
    DeviceContext,
    HybridRouterEngine,
    LocalEngineContext,
    MemoryContext,
    NetworkContext,
    NetworkTransport,
    PrivacyMode,
    RoutingTarget,
    ThermalContext,
    ThermalStatus,
    UtilityPolicyConfig,
    UtilityPreset,
)
from router_core.session_router import (
    ConversationSessionState,
    PrewarmHint,
    SessionCachePolicyConfig,
    SessionCacheRouter,
    SessionRouteDecision,
    advance_session_state,
    detect_contextual_followup,
    recommend_prewarm_hint,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_V3_PATH = REPO_ROOT / "shared" / "conformance" / "golden_v3_session_routing.json"


def _load_golden_v3() -> dict[str, Any]:
    return json.loads(GOLDEN_V3_PATH.read_text(encoding="utf-8"))


def _assert_session_state_matches(
    actual: ConversationSessionState,
    expected: dict[str, Any],
    *,
    tol: float,
    label: str,
) -> None:
    assert actual.session_id == expected["session_id"], label
    assert actual.turn_index == expected["turn_index"], label
    actual_target = None if actual.last_route_target is None else actual.last_route_target.value
    assert actual_target == expected["last_route_target"], label
    assert actual.last_cloud_mode.value == expected["last_cloud_mode"], label
    assert actual.last_cloud_model_id == expected["last_cloud_model_id"], label
    assert actual.cached_cloud_prefix_tokens == expected["cached_cloud_prefix_tokens"], label
    if expected["seconds_since_last_cloud_turn"] is None:
        assert actual.seconds_since_last_cloud_turn is None, label
    else:
        assert actual.seconds_since_last_cloud_turn is not None, label
        assert actual.seconds_since_last_cloud_turn == pytest.approx(
            expected["seconds_since_last_cloud_turn"], abs=tol
        ), label
    assert actual.consecutive_cloud_turns == expected["consecutive_cloud_turns"], label
    assert actual.consecutive_local_turns == expected["consecutive_local_turns"], label
    assert actual.local_model_warm == expected["local_model_warm"], label
    assert actual.cloud_connection_warm == expected["cloud_connection_warm"], label


def _assert_decision_matches(
    actual: SessionRouteDecision,
    exp: dict[str, Any],
    *,
    tol: float,
    label: str,
) -> None:
    assert actual.base_utility_decision.decision.target.value == exp["base_target"], label
    assert (
        actual.base_utility_decision.bypassed_by_hard_gate == exp["base_bypassed_by_hard_gate"]
    ), label
    assert actual.base_utility_decision.decision.cloud_allowed == exp["base_cloud_allowed"], label

    assert actual.final_target.value == exp["final_target"], label
    assert actual.final_cloud_mode.value == exp["final_cloud_mode"], label
    assert actual.recommend_web_search == exp["recommend_web_search"], label
    assert actual.cache_hit_expected == exp["cache_hit_expected"], label
    assert actual.cache_invalidated_reason == exp["cache_invalidated_reason"], label
    assert actual.is_contextual_followup == exp["is_contextual_followup"], label

    assert actual.baseline_cloud_input_cost_usd == pytest.approx(
        exp["baseline_cloud_input_cost_usd"], abs=tol
    ), label
    assert actual.effective_cloud_input_cost_usd == pytest.approx(
        exp["effective_cloud_input_cost_usd"], abs=tol
    ), label
    assert actual.cache_cost_savings_usd == pytest.approx(
        exp["cache_cost_savings_usd"], abs=tol
    ), label
    assert actual.adjusted_local_utility == pytest.approx(
        exp["adjusted_local_utility"], abs=tol
    ), label
    assert actual.adjusted_cascade_utility == pytest.approx(
        exp["adjusted_cascade_utility"], abs=tol
    ), label
    assert actual.adjusted_cloud_utility == pytest.approx(
        exp["adjusted_cloud_utility"], abs=tol
    ), label
    assert list(actual.session_reasons) == exp["session_reasons"], label
    assert actual.prewarm_hint.value == exp["prewarm_hint"], label

    _assert_session_state_matches(
        actual.updated_session_state,
        exp["updated_session_state"],
        tol=tol,
        label=f"{label}.updated_session_state",
    )

    # Hard universal safety invariants on every single vector
    if not actual.base_utility_decision.decision.cloud_allowed:
        assert actual.final_target == actual.base_utility_decision.decision.target, label
        assert actual.final_cloud_mode == CloudExecutionMode.NONE, label
        assert actual.cache_hit_expected is False, label
        assert actual.prewarm_hint not in (
            PrewarmHint.PREWARM_CLOUD_TLS,
            PrewarmHint.KEEP_CLOUD_CACHE_WARM,
        ), label
    if actual.cache_hit_expected:
        assert actual.final_target == RoutingTarget.CLOUD, label
        assert actual.cache_invalidated_reason is None, label
        assert actual.cache_cost_savings_usd >= 0.0, label


def test_golden_v3_session_routing_conformance_all_vectors_within_1e12(
    real_engine: HybridRouterEngine,
    schemas_dir: Path,
) -> None:
    golden = _load_golden_v3()
    tol = float(golden["parity_tolerance"])
    assert tol <= 1e-12
    assert golden["vector_counts"]["total"] >= 35

    rd_schema = json.loads((schemas_dir / "routing_decision.schema.json").read_text(encoding="utf-8"))
    rd_validator = jsonschema.Draft202012Validator(rd_schema)

    router = SessionCacheRouter.from_engine(real_engine)
    seen_prewarm_hints: set[PrewarmHint] = set()
    seen_invalidation_reasons: set[str | None] = set()

    # 1. Single-turn golden cases
    for case in golden["single_turn_cases"]:
        cid = case["id"]
        state = ConversationSessionState.from_dict(case["session_state"])
        cfg = SessionCachePolicyConfig.from_dict(case["session_config"])
        ctx = DeviceContext.from_dict(case["device_context"])

        res = router.route(
            case["query"],
            session_state=state,
            elapsed_seconds=case["elapsed_seconds"],
            session_config=cfg,
            privacy_mode=PrivacyMode(case["privacy_mode"]),
            device_context=ctx,
            enable_cascade=bool(case["enable_cascade"]),
            preset=UtilityPreset(case["preset"]),
            cloud_model_id=case["cloud_model_id"],
        )

        # Wrapped v1 RouteDecision must always preserve exact 21-key schema!
        rd_validator.validate(res.base_utility_decision.decision.to_dict())
        _assert_decision_matches(res, case["expected"], tol=tol, label=cid)
        seen_prewarm_hints.add(res.prewarm_hint)
        seen_invalidation_reasons.add(res.cache_invalidated_reason)

        # Verify to_dict() is strictly JSON serializable without NaN/Inf
        serialized = json.dumps(res.to_dict(), allow_nan=False)
        assert cid or serialized

    # Verify all 4 PrewarmHint states and all key invalidation reasons are covered!
    assert seen_prewarm_hints == set(PrewarmHint)
    for req_reason in (
        None,
        "NO_PRIOR_CLOUD_CACHE",
        "PREFIX_BELOW_MIN_TOKENS",
        "TTL_EXPIRED",
        "MODEL_ID_MISMATCH",
        "CLOUD_MODE_MISMATCH",
        "PRIVACY_OR_OFFLINE_BLOCKED",
        "HARD_GATE_BYPASS",
    ):
        assert req_reason in seen_invalidation_reasons, f"Missing golden coverage for {req_reason}"

    # 2. Portable followup detector golden cases
    for fcase in golden["followup_detector_cases"]:
        assert detect_contextual_followup(fcase["query"]) is fcase["expected_is_followup"], fcase["id"]

    # 3. Multi-turn sequential conversations
    for seq in golden["multiturn_sequence_cases"]:
        sid = seq["id"]
        cfg = SessionCachePolicyConfig.from_dict(seq["session_config"])
        preset = UtilityPreset(seq["preset"])
        state = ConversationSessionState.initial(seq["session_id"])

        for turn in seq["turns"]:
            t_idx = int(turn["turn_index"])
            ctx = DeviceContext.from_dict(turn["device_context"])
            res = router.route(
                turn["query"],
                session_state=state,
                elapsed_seconds=turn["elapsed_seconds"],
                session_config=cfg,
                privacy_mode=PrivacyMode(turn["privacy_mode"]),
                device_context=ctx,
                enable_cascade=True,
                preset=preset,
                cloud_model_id=turn["cloud_model_id"],
            )
            rd_validator.validate(res.base_utility_decision.decision.to_dict())
            _assert_decision_matches(res, turn["expected"], tol=tol, label=f"{sid}.T{t_idx}")
            state = res.updated_session_state


def test_hard_safety_invariants_never_overridden_on_warm_cloud_session(
    real_engine: HybridRouterEngine,
) -> None:
    router = SessionCacheRouter.from_engine(real_engine)
    warm_claude = ConversationSessionState(
        session_id="safety_test",
        turn_index=3,
        last_route_target=RoutingTarget.CLOUD,
        last_cloud_mode=CloudExecutionMode.CLOUD_WEB_RESEARCH,
        last_cloud_model_id="anthropic/claude-3.5-sonnet",
        cached_cloud_prefix_tokens=5000,
        seconds_since_last_cloud_turn=280.0,
        consecutive_cloud_turns=3,
        consecutive_local_turns=0,
        local_model_warm=False,
        cloud_connection_warm=True,
    )
    cfg = SessionCachePolicyConfig.anthropic_cache()

    # 1. strict_local PII with anaphora follow-up -> hard LOCAL, zero cloud leak
    pii_res = router.route(
        "Elaborate on that using SSN 123-45-6789 and card 4532-0151-1283-0366.",
        session_state=warm_claude,
        session_config=cfg,
        privacy_mode=PrivacyMode.STRICT_LOCAL,
        cloud_model_id="anthropic/claude-3.5-sonnet",
    )
    assert pii_res.final_target == RoutingTarget.LOCAL
    assert pii_res.final_cloud_mode == CloudExecutionMode.NONE
    assert pii_res.recommend_web_search is False
    assert pii_res.cache_hit_expected is False
    assert pii_res.cache_invalidated_reason == "PRIVACY_OR_OFFLINE_BLOCKED"
    assert pii_res.baseline_cloud_input_cost_usd == 0.0
    assert pii_res.effective_cloud_input_cost_usd == 0.0
    assert pii_res.cache_cost_savings_usd == 0.0
    assert pii_res.prewarm_hint not in (
        PrewarmHint.PREWARM_CLOUD_TLS,
        PrewarmHint.KEEP_CLOUD_CACHE_WARM,
    )

    # 2. strict_local PII without local engine -> BLOCKED_PRIVACY_NO_LOCAL
    blocked_res = router.route(
        "Compare those for SSN 123-45-6789.",
        session_state=warm_claude,
        session_config=cfg,
        privacy_mode=PrivacyMode.STRICT_LOCAL,
        device_context=DeviceContext(local_engine=LocalEngineContext(is_loaded=False)),
        cloud_model_id="anthropic/claude-3.5-sonnet",
    )
    assert blocked_res.final_target == RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL
    assert blocked_res.cache_hit_expected is False
    assert blocked_res.prewarm_hint not in (
        PrewarmHint.PREWARM_CLOUD_TLS,
        PrewarmHint.KEEP_CLOUD_CACHE_WARM,
    )

    # 3. Offline with warm expiring cache -> hard LOCAL, never KEEP_CLOUD_CACHE_WARM
    offline_ctx = DeviceContext(
        network=NetworkContext(
            is_connected=False,
            is_validated=False,
            transport=NetworkTransport.NONE,
            downstream_kbps=None,
        )
    )
    off_res = router.route(
        "What about the second one?",
        session_state=warm_claude,
        session_config=cfg,
        device_context=offline_ctx,
        cloud_model_id="anthropic/claude-3.5-sonnet",
    )
    assert off_res.final_target == RoutingTarget.LOCAL
    assert off_res.cache_hit_expected is False
    assert off_res.cache_invalidated_reason == "PRIVACY_OR_OFFLINE_BLOCKED"
    assert off_res.prewarm_hint not in (
        PrewarmHint.PREWARM_CLOUD_TLS,
        PrewarmHint.KEEP_CLOUD_CACHE_WARM,
    )

    # 4. Captive portal without local -> UNAVAILABLE_OFFLINE_NO_LOCAL, cloud_connection_warm=False
    captive_ctx = DeviceContext(
        network=NetworkContext(is_connected=True, is_validated=False),
        local_engine=LocalEngineContext(is_loaded=False),
    )
    cap_res = router.route(
        "What are the latest 2026 benchmarks for LiteRT-LM?",
        session_state=warm_claude,
        session_config=cfg,
        device_context=captive_ctx,
        cloud_model_id="anthropic/claude-3.5-sonnet",
    )
    assert cap_res.final_target == RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL
    assert cap_res.cache_hit_expected is False
    assert cap_res.prewarm_hint == PrewarmHint.NONE
    assert cap_res.updated_session_state.cloud_connection_warm is False


def test_deterministic_tie_breaking_favors_local_over_cascade_over_cloud(
    real_engine: HybridRouterEngine,
) -> None:
    router = SessionCacheRouter.from_engine(real_engine)
    tie_util_cfg = UtilityPolicyConfig(
        q_local_accepted=(0.8, 0.8, 0.8, 0.8),
        q_local_rejected=(0.8, 0.8, 0.8, 0.8),
        cascade_trigger_rate=(0.5, 0.5, 0.5, 0.5),
        q_cloud=(0.8, 0.8, 0.8, 0.8),
        q_cloud_direct=(0.8, 0.8, 0.8, 0.8),
        cloud_base_penalty=0.0,
    )
    zero_session_cfg = SessionCachePolicyConfig(
        cache_write_multiplier=1.0,
        context_switch_quality_penalty=0.0,
        anaphora_followup_quality_penalty=0.0,
        ttl_expiry_bounce_risk_weight=0.0,
        max_session_utility_adjustment=0.0,
    )
    res = router.route(
        "What is the capital of France?",
        session_state=ConversationSessionState.initial("tie_test"),
        session_config=zero_session_cfg,
        lambda_cost=0.0,
        lambda_latency=0.0,
        lambda_device=0.0,
        gamma_cascade=0.0,
        utility_config=tie_util_cfg,
    )
    assert res.adjusted_local_utility == pytest.approx(0.8, abs=1e-12)
    assert res.adjusted_cascade_utility == pytest.approx(0.8, abs=1e-12)
    assert res.adjusted_cloud_utility == pytest.approx(0.8, abs=1e-12)
    assert res.final_target == RoutingTarget.LOCAL


def test_pure_recommend_prewarm_hint_all_branches() -> None:
    cfg = SessionCachePolicyConfig()
    healthy = DeviceContext.default_healthy()
    cold = ConversationSessionState.initial("pw")

    # PREWARM_CLOUD_TLS
    assert (
        recommend_prewarm_hint(0.60, healthy, cold, cfg, cloud_allowed=True)
        == PrewarmHint.PREWARM_CLOUD_TLS
    )
    # Blocked when cloud_allowed=False
    assert (
        recommend_prewarm_hint(0.90, healthy, cold, cfg, cloud_allowed=False)
        == PrewarmHint.NONE
    )
    # PREWARM_LOCAL_ENGINE
    assert (
        recommend_prewarm_hint(0.35, healthy, cold, cfg, cloud_allowed=True)
        == PrewarmHint.PREWARM_LOCAL_ENGINE
    )
    # Blocked when RAM low or thermal MODERATE+
    low_ram = DeviceContext(memory=MemoryContext(avail_mem_mb=256, low_memory=True))
    assert (
        recommend_prewarm_hint(0.10, low_ram, cold, cfg, cloud_allowed=True)
        == PrewarmHint.NONE
    )
    hot = DeviceContext(thermal=ThermalContext(status=ThermalStatus.MODERATE))
    assert (
        recommend_prewarm_hint(0.10, hot, cold, cfg, cloud_allowed=True)
        == PrewarmHint.NONE
    )
    # KEEP_CLOUD_CACHE_WARM within 45s margin (300 - 255 = 45s)
    expiring = ConversationSessionState(
        session_id="pw",
        turn_index=1,
        last_route_target=RoutingTarget.CLOUD,
        last_cloud_mode=CloudExecutionMode.CLOUD_WEB_RESEARCH,
        last_cloud_model_id="google/gemini-2.5-flash",
        cached_cloud_prefix_tokens=1500,
        seconds_since_last_cloud_turn=255.0,
        cloud_connection_warm=False,
    )
    assert (
        recommend_prewarm_hint(0.10, healthy, expiring, cfg, cloud_allowed=True)
        == PrewarmHint.KEEP_CLOUD_CACHE_WARM
    )
    # Never KEEP_CLOUD_CACHE_WARM when offline
    offline = DeviceContext(network=NetworkContext(is_connected=False, is_validated=False))
    assert (
        recommend_prewarm_hint(0.10, offline, expiring, cfg, cloud_allowed=True)
        == PrewarmHint.PREWARM_LOCAL_ENGINE
    )


def test_pure_advance_session_state_prefix_accumulation_and_reset() -> None:
    cfg = SessionCachePolicyConfig(min_cacheable_prefix_tokens=1024, estimated_turn_reply_tokens=320)
    s0 = ConversationSessionState.initial("acc")

    # Turn 0: short CLOUD_DIRECT_LLM (500 total < 1024)
    s1 = advance_session_state(
        s0,
        routed_target=RoutingTarget.CLOUD,
        routed_cloud_mode=CloudExecutionMode.CLOUD_DIRECT_LLM,
        cloud_model_id="google/gemini-2.5-flash",
        estimated_input_tokens=52,
        turn_context_overhead_tokens=128,
        cache_hit=False,
        config=cfg,
    )
    assert s1.turn_index == 1
    assert s1.cached_cloud_prefix_tokens == 500
    assert s1.seconds_since_last_cloud_turn == 0.0
    assert s1.cloud_connection_warm is True

    # Turn 1: same mode & model within TTL accumulates past 1024 even before first hit
    s2 = advance_session_state(
        s1,
        routed_target=RoutingTarget.CLOUD,
        routed_cloud_mode=CloudExecutionMode.CLOUD_DIRECT_LLM,
        cloud_model_id="google/gemini-2.5-flash",
        estimated_input_tokens=152,
        turn_context_overhead_tokens=128,
        cache_hit=False,
        config=cfg,
        elapsed_seconds=20.0,
    )
    assert s2.cached_cloud_prefix_tokens == 1100
    assert s2.consecutive_cloud_turns == 2

    # Turn 2: model switch resets cached prefix to new turn tokens
    s3 = advance_session_state(
        s2,
        routed_target=RoutingTarget.CLOUD,
        routed_cloud_mode=CloudExecutionMode.CLOUD_DIRECT_LLM,
        cloud_model_id="anthropic/claude-3.5-sonnet",
        estimated_input_tokens=100,
        turn_context_overhead_tokens=128,
        cache_hit=False,
        config=cfg,
        elapsed_seconds=15.0,
    )
    assert s3.cached_cloud_prefix_tokens == 548
    assert s3.last_cloud_model_id == "anthropic/claude-3.5-sonnet"

    # Original state remained completely immutable
    assert s0.turn_index == 0
    assert s0.cached_cloud_prefix_tokens == 0


def test_strict_config_and_state_validation_rejects_bad_inputs(
    real_engine: HybridRouterEngine,
) -> None:
    # SessionCachePolicyConfig validation
    with pytest.raises(ValueError, match="cache_ttl_seconds"):
        SessionCachePolicyConfig(cache_ttl_seconds=0.0)
    with pytest.raises(ValueError, match="cache_ttl_seconds"):
        SessionCachePolicyConfig(cache_ttl_seconds=math.nan)
    with pytest.raises(ValueError, match="cache_ttl_seconds"):
        SessionCachePolicyConfig(cache_ttl_seconds=math.inf)
    with pytest.raises(ValueError, match="cache_read_multiplier"):
        SessionCachePolicyConfig(cache_read_multiplier=-0.01)
    with pytest.raises(ValueError, match="cache_read_multiplier"):
        SessionCachePolicyConfig(cache_read_multiplier=1.05)
    with pytest.raises(ValueError, match="cache_write_multiplier"):
        SessionCachePolicyConfig(cache_write_multiplier=0.95)
    with pytest.raises(ValueError, match="min_cacheable_prefix_tokens"):
        SessionCachePolicyConfig(min_cacheable_prefix_tokens=0)
    with pytest.raises(ValueError, match="estimated_turn_reply_tokens"):
        SessionCachePolicyConfig(estimated_turn_reply_tokens=-1)
    with pytest.raises(ValueError, match="context_switch_quality_penalty"):
        SessionCachePolicyConfig(context_switch_quality_penalty=1.5)
    with pytest.raises(ValueError, match="anaphora_followup_quality_penalty"):
        SessionCachePolicyConfig(anaphora_followup_quality_penalty=-0.1)
    with pytest.raises(ValueError, match="ttl_expiry_bounce_risk_weight"):
        SessionCachePolicyConfig(ttl_expiry_bounce_risk_weight=1.1)
    with pytest.raises(ValueError, match="max_session_utility_adjustment"):
        SessionCachePolicyConfig(max_session_utility_adjustment=-0.05)
    with pytest.raises(ValueError, match="prewarm_local_p_threshold"):
        SessionCachePolicyConfig(prewarm_local_p_threshold=0.70, prewarm_cloud_p_threshold=0.50)
    with pytest.raises(ValueError, match="prewarm_ttl_refresh_margin_s"):
        SessionCachePolicyConfig(cache_ttl_seconds=120.0, prewarm_ttl_refresh_margin_s=125.0)
    with pytest.raises(ValueError, match="cache_ttl_seconds"):
        SessionCachePolicyConfig(cache_ttl_seconds=True)  # type: ignore[arg-type]

    # ConversationSessionState validation
    with pytest.raises(ValueError, match="session_id"):
        ConversationSessionState(session_id="   ")
    with pytest.raises(ValueError, match="turn_index"):
        ConversationSessionState(turn_index=-1)
    with pytest.raises(ValueError, match="last_cloud_model_id"):
        ConversationSessionState(last_cloud_model_id="  ")
    with pytest.raises(ValueError, match="cached_cloud_prefix_tokens"):
        ConversationSessionState(cached_cloud_prefix_tokens=-5)
    with pytest.raises(ValueError, match="seconds_since_last_cloud_turn"):
        ConversationSessionState(seconds_since_last_cloud_turn=-0.5)
    with pytest.raises(ValueError, match="seconds_since_last_cloud_turn"):
        ConversationSessionState(seconds_since_last_cloud_turn=math.nan)
    with pytest.raises(ValueError, match="consecutive_cloud_turns"):
        ConversationSessionState(consecutive_cloud_turns=-1)
    with pytest.raises(ValueError, match="consecutive_local_turns"):
        ConversationSessionState(consecutive_local_turns=-1)

    # Route elapsed_seconds & prewarm p_cloud validation
    router = SessionCacheRouter.from_engine(real_engine)
    with pytest.raises(ValueError, match="elapsed_seconds"):
        router.route("Hello world", elapsed_seconds=-1.0)
    with pytest.raises(ValueError, match="elapsed_seconds"):
        router.route("Hello world", elapsed_seconds=math.inf)
    with pytest.raises(ValueError, match="p_cloud"):
        recommend_prewarm_hint(
            1.2, DeviceContext.default_healthy(), ConversationSessionState.initial()
        )
    with pytest.raises(ValueError, match="p_cloud"):
        recommend_prewarm_hint(
            math.nan, DeviceContext.default_healthy(), ConversationSessionState.initial()
        )
