"""Unified Cost-Quality-Device Expected-Utility Bayes Router (F23) and
Smart 3-Tier Cloud Execution Mode Recommender (F24).

Executes in strict IEEE-754 float64 arithmetic with identical operation order to
``android/router-core/.../ExpectedUtilityRouter.kt`` for ``<= 1e-12`` parity.
L1-L3 safety/privacy/offline gates and L4/L5 hard unrunnable ceilings are ALWAYS
evaluated deterministically first and are never traded off against utility.
"""

from __future__ import annotations

import math
import time

from router_core.cost import CostLatencyEstimator
from router_core.features import estimate_tokens, trim_portable
from router_core.pii import PiiDetector
from router_core.semantic_interfaces import RouterClassifier
from router_core.types import (
    ActionUtilityScore,
    CloudExecutionMode,
    CostEstimate,
    DeviceContext,
    ExpectedUtilityBreakdown,
    IntentClass,
    MlPrediction,
    ModelThresholds,
    PiiScanResult,
    PolicyDefaultsArtifact,
    PolicyLevel,
    PrivacyMode,
    ReasonCode,
    RouteDecision,
    RoutingTarget,
    ThermalStatus,
    UtilityPolicyConfig,
    UtilityPreset,
    UtilityRouteDecision,
)

DEVICE_OR_CONTEXT_OFFLOAD_REASONS: frozenset[ReasonCode] = frozenset(
    {
        ReasonCode.LOCAL_ENGINE_UNAVAILABLE,
        ReasonCode.LOW_MEMORY_OFFLOAD_CLOUD,
        ReasonCode.THERMAL_SEVERE_OFFLOAD_CLOUD,
        ReasonCode.THERMAL_MODERATE_OFFLOAD_CLOUD,
        ReasonCode.LOW_BATTERY_OFFLOAD_CLOUD,
        ReasonCode.PROMPT_TOO_LONG_FOR_LOCAL,
    }
)

_DIRECT_LLM_ELIGIBLE_REASONS: frozenset[ReasonCode] = DEVICE_OR_CONTEXT_OFFLOAD_REASONS | frozenset(
    {
        ReasonCode.LOCAL_TRANSFORM,
        ReasonCode.LOCAL_SIMPLE_QA,
    }
)

_TERMINAL_NON_CLOUD_TARGETS: frozenset[RoutingTarget] = frozenset(
    {
        RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL,
        RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL,
        RoutingTarget.REJECTED_INVALID_INPUT,
    }
)

_THERMAL_DISCRETE_STRESS: dict[ThermalStatus, float] = {
    ThermalStatus.UNKNOWN: 0.0,
    ThermalStatus.NONE: 0.0,
    ThermalStatus.LIGHT: 0.50,
    ThermalStatus.MODERATE: 0.85,
    ThermalStatus.SEVERE: 1.0,
    ThermalStatus.CRITICAL: 1.0,
    ThermalStatus.EMERGENCY: 1.0,
    ThermalStatus.SHUTDOWN: 1.0,
}

_DEFAULT_MODEL_THRESHOLDS = ModelThresholds(
    tau_low=0.38,
    tau_high=0.62,
    default_binary_tau=0.50,
)


def recommend_cloud_execution_mode(
    decision: RouteDecision,
    *,
    is_cascade_escalation: bool = False,
    is_user_deepen: bool = False,
) -> CloudExecutionMode:
    """Deterministic 3-tier cloud execution mode recommender (F24).

    - ``NONE`` unconditionally whenever ``not decision.cloud_allowed`` or target is
      ``BLOCKED_PRIVACY_NO_LOCAL``, ``UNAVAILABLE_OFFLINE_NO_LOCAL``, or
      ``REJECTED_INVALID_INPUT`` (even if ``is_user_deepen`` or
      ``is_cascade_escalation`` is requested), or when target is ``LOCAL`` without
      explicit user deepen or cascade escalation.
    - ``CLOUD_DIRECT_LLM`` when target is ``CLOUD`` via device/context or utility/latency
      offload of a local-intent query (``primary_reason in DEVICE_OR_CONTEXT_OFFLOAD_REASONS
      | {LOCAL_TRANSFORM, LOCAL_SIMPLE_QA}``, ``ml_prediction.predicted_class in
      {LOCAL_TRANSFORM, LOCAL_SIMPLE_QA}``, and ``ml_prediction.p_cloud < 0.50``).
    - ``CLOUD_WEB_RESEARCH`` for freshness, complex research, ``LOCAL_THEN_CASCADE``
      (for its cloud escalation leg), cascade escalations, or explicit user deepen
      (when ``cloud_allowed`` is ``True``).
    """
    if not decision.cloud_allowed or decision.target in _TERMINAL_NON_CLOUD_TARGETS:
        return CloudExecutionMode.NONE

    if (
        is_user_deepen
        or is_cascade_escalation
        or decision.primary_reason in (ReasonCode.USER_DEEPENED, ReasonCode.CASCADED_LOW_LOCAL_CONFIDENCE)
    ):
        return CloudExecutionMode.CLOUD_WEB_RESEARCH

    if decision.target not in (RoutingTarget.CLOUD, RoutingTarget.LOCAL_THEN_CASCADE):
        return CloudExecutionMode.NONE

    if decision.target == RoutingTarget.LOCAL_THEN_CASCADE:
        return CloudExecutionMode.CLOUD_WEB_RESEARCH

    # Target == CLOUD
    if (
        decision.primary_reason in _DIRECT_LLM_ELIGIBLE_REASONS
        and decision.ml_prediction is not None
        and decision.ml_prediction.predicted_class
        in (IntentClass.LOCAL_TRANSFORM, IntentClass.LOCAL_SIMPLE_QA)
        and decision.ml_prediction.p_cloud < 0.50
    ):
        return CloudExecutionMode.CLOUD_DIRECT_LLM

    return CloudExecutionMode.CLOUD_WEB_RESEARCH


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _dedup_reasons(primary: ReasonCode, extras: list[ReasonCode]) -> tuple[ReasonCode, ...]:
    ordered: list[ReasonCode] = [primary]
    seen: set[ReasonCode] = {primary}
    for code in extras:
        if code not in seen:
            seen.add(code)
            ordered.append(code)
    return tuple(ordered)


def _validate_non_negative_param(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number >= 0.0, got {val!r}")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0.0, got {val!r}")
    return f


class ExpectedUtilityRouter:
    """Opt-in Law-of-Total-Expectation 3-action Bayes router with smooth device stress."""

    def __init__(
        self,
        *,
        classifier: RouterClassifier,
        pii_detector: PiiDetector,
        policy: PolicyDefaultsArtifact,
        cost_estimator: CostLatencyEstimator,
        model_thresholds: ModelThresholds | None = None,
    ) -> None:
        self.classifier = classifier
        self.pii_detector = pii_detector
        self.policy = policy
        self.cost_estimator = cost_estimator
        if model_thresholds is not None:
            self._model_thresholds = model_thresholds
        else:
            model_attr = getattr(classifier, "model", None)
            self._model_thresholds = (
                model_attr.thresholds
                if model_attr is not None and hasattr(model_attr, "thresholds")
                else _DEFAULT_MODEL_THRESHOLDS
            )

    def route(
        self,
        query: str,
        *,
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
    ) -> UtilityRouteDecision:
        """Evaluate hard deterministic L1-L5 gates, then optimize Expected Utility."""
        start_ns = time.perf_counter_ns()
        cfg = self.policy.utility_policy if utility_config is None else utility_config

        mode = (
            self.policy.privacy.default_mode
            if privacy_mode is None
            else (
                privacy_mode
                if isinstance(privacy_mode, PrivacyMode)
                else PrivacyMode(str(privacy_mode))
            )
        )
        ctx = DeviceContext.default_healthy() if device_context is None else device_context
        cascade_on = (
            self.policy.cascade.enabled_by_default if enable_cascade is None else bool(enable_cascade)
        )

        active_preset = (
            cfg.default_preset
            if preset is None
            else (preset if isinstance(preset, UtilityPreset) else UtilityPreset(str(preset)))
        )
        preset_weights = cfg.presets[active_preset]
        lam_cost = (
            preset_weights.lambda_cost
            if lambda_cost is None
            else _validate_non_negative_param(lambda_cost, "lambda_cost")
        )
        lam_lat = (
            preset_weights.lambda_latency
            if lambda_latency is None
            else _validate_non_negative_param(lambda_latency, "lambda_latency")
        )
        lam_dev = (
            preset_weights.lambda_device
            if lambda_device is None
            else _validate_non_negative_param(lambda_device, "lambda_device")
        )
        gamma_cas = (
            preset_weights.gamma_cascade
            if gamma_cascade is None
            else _validate_non_negative_param(gamma_cascade, "gamma_cascade")
        )

        eff_tau_low = self._model_thresholds.tau_low
        eff_tau_high = self._model_thresholds.tau_high
        eff_binary_tau = self._model_thresholds.default_binary_tau

        # ------------------------------------------------------------------
        # L1: Input Validation (100% deterministic)
        # ------------------------------------------------------------------
        if trim_portable(query) == "":
            empty_pii = PiiScanResult.empty("")
            cost = self.cost_estimator.estimate_for_decision(
                target=RoutingTarget.REJECTED_INVALID_INPUT,
                estimated_input_tokens=0,
                p_cloud=0.0,
                cloud_model_id=cloud_model_id,
                search_provider_id=search_provider_id,
            )
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            decision = RouteDecision(
                target=RoutingTarget.REJECTED_INVALID_INPUT,
                primary_reason=ReasonCode.INVALID_EMPTY_PROMPT,
                reason_codes=(ReasonCode.INVALID_EMPTY_PROMPT,),
                warnings=(),
                explanation="Prompt is empty or whitespace-only; rejected at L1 input validation.",
                policy_level_triggered=PolicyLevel.L1_INPUT_VALIDATION,
                privacy_mode=mode,
                cloud_allowed=False,
                outbound_query=None,
                sanitized_query=None,
                estimated_input_tokens=0,
                effective_tau_low=eff_tau_low,
                effective_tau_high=eff_tau_high,
                effective_binary_tau=eff_binary_tau,
                ml_prediction=None,
                top_features=(),
                pii_scan=empty_pii,
                cost_estimate=cost,
                router_latency_ms=elapsed_ms,
                request_id=request_id,
                cascade_result=None,
            )
            return UtilityRouteDecision(
                decision=decision,
                recommended_cloud_mode=CloudExecutionMode.NONE,
                recommend_web_search=False,
                utility_breakdown=None,
                bypassed_by_hard_gate=True,
            )

        pii_scan = self.pii_detector.scan(query)
        ml_pred = self.classifier.predict(query, top_k=top_k)
        est_tokens = estimate_tokens(
            query, chars_per_token=self.policy.thresholds.chars_per_token_estimate
        )
        sanitized_query = pii_scan.redacted_prompt

        secondary_reasons: list[ReasonCode] = []
        warnings: list[str] = []

        # ------------------------------------------------------------------
        # L2: Privacy Guard (100% deterministic)
        # ------------------------------------------------------------------
        has_trigger_pii = (
            pii_scan.has_high_risk
            if self.policy.privacy.pin_on_high_risk_only
            else pii_scan.has_pii
        )
        needs_opt_in_warning = False

        if has_trigger_pii:
            if mode == PrivacyMode.STRICT_LOCAL:
                cats = ", ".join(c.value for c in pii_scan.categories_detected)
                risk_label = "high-risk PII" if pii_scan.has_high_risk else "PII"
                if ctx.local_engine.is_loaded:
                    decision = self._build_decision(
                        start_ns=start_ns,
                        target=RoutingTarget.LOCAL,
                        primary_reason=ReasonCode.PRIVACY_PII_FORCED_LOCAL,
                        secondary_reasons=secondary_reasons,
                        warnings=warnings,
                        explanation=(
                            f"Detected {risk_label} ({cats}) under strict_local mode; "
                            "hard-pinned to on-device inference."
                        ),
                        policy_level=PolicyLevel.L2_PRIVACY_GUARD,
                        privacy_mode=mode,
                        cloud_allowed=False,
                        outbound_query=None,
                        sanitized_query=sanitized_query,
                        local_prompt=query,
                        estimated_input_tokens=est_tokens,
                        eff_tau_low=eff_tau_low,
                        eff_tau_high=eff_tau_high,
                        eff_binary_tau=eff_binary_tau,
                        ml_pred=ml_pred,
                        pii_scan=pii_scan,
                        request_id=request_id,
                        cost_override=None,
                        cloud_model_id=cloud_model_id,
                        search_provider_id=search_provider_id,
                    )
                    return UtilityRouteDecision(
                        decision=decision,
                        recommended_cloud_mode=CloudExecutionMode.NONE,
                        recommend_web_search=False,
                        utility_breakdown=None,
                        bypassed_by_hard_gate=True,
                    )
                decision = self._build_decision(
                    start_ns=start_ns,
                    target=RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL,
                    primary_reason=ReasonCode.BLOCKED_PRIVACY_NO_LOCAL,
                    secondary_reasons=secondary_reasons,
                    warnings=warnings,
                    explanation=(
                        f"Detected {risk_label} ({cats}) under strict_local mode, "
                        "but no local LLM engine is loaded; blocked to prevent cloud PII leak."
                    ),
                    policy_level=PolicyLevel.L2_PRIVACY_GUARD,
                    privacy_mode=mode,
                    cloud_allowed=False,
                    outbound_query=None,
                    sanitized_query=sanitized_query,
                    local_prompt=None,
                    estimated_input_tokens=est_tokens,
                    eff_tau_low=eff_tau_low,
                    eff_tau_high=eff_tau_high,
                    eff_binary_tau=eff_binary_tau,
                    ml_pred=ml_pred,
                    pii_scan=pii_scan,
                    request_id=request_id,
                    cost_override=None,
                    cloud_model_id=cloud_model_id,
                    search_provider_id=search_provider_id,
                )
                return UtilityRouteDecision(
                    decision=decision,
                    recommended_cloud_mode=CloudExecutionMode.NONE,
                    recommend_web_search=False,
                    utility_breakdown=None,
                    bypassed_by_hard_gate=True,
                )
            if mode == PrivacyMode.ALLOW_CLOUD:
                needs_opt_in_warning = True

        # ------------------------------------------------------------------
        # L3: Offline / Captive-Portal Guard (100% deterministic)
        # ------------------------------------------------------------------
        t = self.policy.thresholds
        net = ctx.network
        if not net.is_connected or not net.is_validated:
            if ctx.local_engine.is_loaded:
                if ml_pred.p_cloud >= eff_binary_tau:
                    warnings.append(ReasonCode.STALE_OR_LIMITED_OFFLINE.value)
                    secondary_reasons.append(ReasonCode.STALE_OR_LIMITED_OFFLINE)
                net_state = "offline" if not net.is_connected else "behind an unvalidated captive portal"
                decision = self._build_decision(
                    start_ns=start_ns,
                    target=RoutingTarget.LOCAL,
                    primary_reason=ReasonCode.OFFLINE_FORCED_LOCAL,
                    secondary_reasons=secondary_reasons,
                    warnings=warnings,
                    explanation=(
                        f"Device is {net_state}; forced to on-device inference "
                        f"(p_cloud={ml_pred.p_cloud:.3f})."
                    ),
                    policy_level=PolicyLevel.L3_CONNECTIVITY_GUARD,
                    privacy_mode=mode,
                    cloud_allowed=False,
                    outbound_query=None,
                    sanitized_query=sanitized_query,
                    local_prompt=query,
                    estimated_input_tokens=est_tokens,
                    eff_tau_low=eff_tau_low,
                    eff_tau_high=eff_tau_high,
                    eff_binary_tau=eff_binary_tau,
                    ml_pred=ml_pred,
                    pii_scan=pii_scan,
                    request_id=request_id,
                    cost_override=None,
                    cloud_model_id=cloud_model_id,
                    search_provider_id=search_provider_id,
                )
                return UtilityRouteDecision(
                    decision=decision,
                    recommended_cloud_mode=CloudExecutionMode.NONE,
                    recommend_web_search=False,
                    utility_breakdown=None,
                    bypassed_by_hard_gate=True,
                )
            decision = self._build_decision(
                start_ns=start_ns,
                target=RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL,
                primary_reason=ReasonCode.UNAVAILABLE_OFFLINE_NO_LOCAL,
                secondary_reasons=secondary_reasons,
                warnings=warnings,
                explanation=(
                    "Device has no validated internet connectivity and no local LLM engine is loaded."
                ),
                policy_level=PolicyLevel.L3_CONNECTIVITY_GUARD,
                privacy_mode=mode,
                cloud_allowed=False,
                outbound_query=None,
                sanitized_query=sanitized_query,
                local_prompt=None,
                estimated_input_tokens=est_tokens,
                eff_tau_low=eff_tau_low,
                eff_tau_high=eff_tau_high,
                eff_binary_tau=eff_binary_tau,
                ml_pred=ml_pred,
                pii_scan=pii_scan,
                request_id=request_id,
                cost_override=None,
                cloud_model_id=cloud_model_id,
                search_provider_id=search_provider_id,
            )
            return UtilityRouteDecision(
                decision=decision,
                recommended_cloud_mode=CloudExecutionMode.NONE,
                recommend_web_search=False,
                utility_breakdown=None,
                bypassed_by_hard_gate=True,
            )

        # Precompute cloud costs for both CLOUD_WEB_RESEARCH and CLOUD_DIRECT_LLM
        resolved_model = (
            cloud_model_id
            if (cloud_model_id and cloud_model_id in self.cost_estimator.pricing.llm_models)
            else self.cost_estimator.pricing.default_cloud_model
        )
        resolved_search = search_provider_id or self.cost_estimator.pricing.default_search_provider
        assumptions = self.cost_estimator.pricing.preflight_assumptions
        cloud_web_in = max(0, est_tokens) + assumptions.assumed_cloud_context_overhead_tokens
        cloud_web_cost = self.cost_estimator.compute_llm_cost_usd(
            resolved_model, cloud_web_in, assumptions.assumed_cloud_output_tokens
        ) + self.cost_estimator.compute_search_cost_usd(
            resolved_search, assumptions.assumed_cloud_search_queries
        )
        cloud_direct_in = max(0, est_tokens) + cfg.direct_llm_context_overhead_tokens
        cloud_direct_cost = self.cost_estimator.compute_llm_cost_usd(
            resolved_model, cloud_direct_in, cfg.direct_llm_output_tokens
        )

        # ------------------------------------------------------------------
        # L4/L5: Hard Unrunnable Ceilings (100% deterministic, never traded off)
        # ------------------------------------------------------------------
        eff_thermal = ctx.thermal.resolved_effective_status(
            light=t.thermal_headroom_light,
            moderate=t.thermal_headroom_moderate,
            severe=t.thermal_headroom_severe,
        )
        hard_offload_reason: ReasonCode | None = None
        hard_offload_level = PolicyLevel.L4_DEVICE_HEALTH_GUARD
        hard_offload_explanation = ""

        if not ctx.local_engine.is_loaded:
            hard_offload_reason = ReasonCode.LOCAL_ENGINE_UNAVAILABLE
            hard_offload_explanation = (
                "Local on-device LLM engine is not loaded; routing to cloud backend."
            )
        elif ctx.memory.low_memory or ctx.memory.avail_mem_mb < t.min_free_ram_mb:
            hard_offload_reason = ReasonCode.LOW_MEMORY_OFFLOAD_CLOUD
            hard_offload_explanation = (
                f"Available RAM ({ctx.memory.avail_mem_mb} MB, low_memory={ctx.memory.low_memory}) "
                f"below {t.min_free_ram_mb} MB threshold; offloading to cloud."
            )
        elif eff_thermal.severity >= t.thermal_severe_min_status.severity:
            hard_offload_reason = ReasonCode.THERMAL_SEVERE_OFFLOAD_CLOUD
            hard_offload_explanation = (
                f"Device effective thermal status is {eff_thermal.value} "
                f"(>= {t.thermal_severe_min_status.value}); offloading to cloud to avoid severe throttling."
            )
        elif est_tokens > t.max_local_input_tokens:
            hard_offload_reason = ReasonCode.PROMPT_TOO_LONG_FOR_LOCAL
            hard_offload_level = PolicyLevel.L5_CONTEXT_WINDOW_GUARD
            hard_offload_explanation = (
                f"Estimated prompt length ({est_tokens} tokens) exceeds on-device limit "
                f"({t.max_local_input_tokens} tokens); routing to cloud."
            )

        if hard_offload_reason is not None:
            outbound_query = self._finalize_outbound_query(
                query=query,
                sanitized_query=sanitized_query,
                target=RoutingTarget.CLOUD,
                mode=mode,
                pii_scan=pii_scan,
                needs_opt_in_warning=needs_opt_in_warning,
                secondary_reasons=secondary_reasons,
                warnings=warnings,
            )
            is_local_intent_hard = (
                ml_pred.predicted_class in (IntentClass.LOCAL_TRANSFORM, IntentClass.LOCAL_SIMPLE_QA)
                and ml_pred.p_cloud < 0.50
            )
            hard_cloud_mode = (
                CloudExecutionMode.CLOUD_DIRECT_LLM
                if is_local_intent_hard
                else CloudExecutionMode.CLOUD_WEB_RESEARCH
            )
            hard_cost_usd = (
                cloud_direct_cost
                if hard_cloud_mode == CloudExecutionMode.CLOUD_DIRECT_LLM
                else cloud_web_cost
            )
            decision = self._build_decision(
                start_ns=start_ns,
                target=RoutingTarget.CLOUD,
                primary_reason=hard_offload_reason,
                secondary_reasons=secondary_reasons,
                warnings=warnings,
                explanation=hard_offload_explanation,
                policy_level=hard_offload_level,
                privacy_mode=mode,
                cloud_allowed=True,
                outbound_query=outbound_query,
                sanitized_query=sanitized_query,
                local_prompt=None,
                estimated_input_tokens=est_tokens,
                eff_tau_low=eff_tau_low,
                eff_tau_high=eff_tau_high,
                eff_binary_tau=eff_binary_tau,
                ml_pred=ml_pred,
                pii_scan=pii_scan,
                request_id=request_id,
                cost_override=CostEstimate(
                    local_estimated_cost_usd=0.0,
                    cloud_estimated_cost_usd=hard_cost_usd,
                    expected_cost_usd=hard_cost_usd,
                    pricing_model_id=resolved_model,
                ),
                cloud_model_id=cloud_model_id,
                search_provider_id=search_provider_id,
            )
            return UtilityRouteDecision(
                decision=decision,
                recommended_cloud_mode=hard_cloud_mode,
                recommend_web_search=(hard_cloud_mode == CloudExecutionMode.CLOUD_WEB_RESEARCH),
                utility_breakdown=None,
                bypassed_by_hard_gate=True,
            )

        # ------------------------------------------------------------------
        # Feasible Prompt: Expected-Utility Bayes Decision Rule (F23)
        # ------------------------------------------------------------------
        p0 = ml_pred.class_probabilities[IntentClass.LOCAL_TRANSFORM.value]
        p1 = ml_pred.class_probabilities[IntentClass.LOCAL_SIMPLE_QA.value]
        p2 = ml_pred.class_probabilities[IntentClass.CLOUD_FRESHNESS.value]
        p3 = ml_pred.class_probabilities[IntentClass.CLOUD_COMPLEX_RESEARCH.value]
        probs = (p0, p1, p2, p3)

        if (
            net.downstream_kbps is not None
            and 1 <= net.downstream_kbps <= t.poor_network_max_kbps
            and p2 < t.poor_network_freshness_override
        ):
            secondary_reasons.append(ReasonCode.POOR_NETWORK_LOCAL_BIAS)

        # 1. 3-tier cloud execution mode eligibility for direct cloud leg
        is_local_intent = (
            ml_pred.predicted_class in (IntentClass.LOCAL_TRANSFORM, IntentClass.LOCAL_SIMPLE_QA)
            and ml_pred.p_cloud < 0.50
        )
        direct_cloud_uses_web_search = not is_local_intent
        q_cloud_vec = cfg.q_cloud if direct_cloud_uses_web_search else cfg.q_cloud_direct

        # 2. Exact Law-of-Total-Expectation quality expectations
        q_local = 0.0
        q_cascade = 0.0
        q_cloud = 0.0
        rho_bar = 0.0
        for c in range(4):
            q_l_c = cfg.q_local_for_class(c)
            q_cas_c = cfg.q_cascade_for_class(c)
            q_local += probs[c] * q_l_c
            q_cascade += probs[c] * q_cas_c
            q_cloud += probs[c] * q_cloud_vec[c]
            rho_bar += probs[c] * cfg.cascade_trigger_rate[c]

        # 3. Expected USD costs
        cost_local = 0.0
        cost_cloud = cloud_web_cost if direct_cloud_uses_web_search else cloud_direct_cost
        cost_cascade = rho_bar * cloud_web_cost

        # 4. Expected latencies (local backend, downstream_kbps, early_abort_alpha)
        alpha = cfg.early_abort_alpha if early_abort_enabled else 1.0
        backend_upper = (ctx.local_engine.backend or "CPU").strip().upper()
        if backend_upper == "NPU":
            base_local_ms = 22.0
            prefill_tps = 700.0
            decode_tps = 60.0
            backend_stress_mult = 0.90
        elif backend_upper == "GPU":
            base_local_ms = 28.0
            prefill_tps = 550.0
            decode_tps = 48.0
            backend_stress_mult = 1.0
        else:
            base_local_ms = 45.0
            prefill_tps = 135.0
            decode_tps = 11.5
            backend_stress_mult = 1.25

        exp_local_out = probs[0] * 75.0 + probs[1] * 90.0 + probs[2] * 100.0 + probs[3] * 120.0
        lat_local_ms = (
            base_local_ms
            + ((float(est_tokens) + 64.0) / prefill_tps) * 1000.0
            + (exp_local_out / decode_tps) * 1000.0
        )

        if net.downstream_kbps is not None and net.downstream_kbps > 0:
            if net.downstream_kbps >= 2000:
                net_extra_ms = 0.0
            else:
                net_extra_ms = _clip(200_000.0 / float(net.downstream_kbps) - 100.0, 0.0, 2500.0)
            s_net = min(1.0, net_extra_ms / 1500.0)
        else:
            net_extra_ms = 0.0
            s_net = 0.0

        exp_cloud_web_out = probs[0] * 110.0 + probs[1] * 145.0 + probs[2] * 240.0 + probs[3] * 360.0
        lat_cloud_web_ms = (
            95.0
            + net_extra_ms
            + 18.0
            + 480.0
            + 390.0
            + 340.0
            + (exp_cloud_web_out / 95.0) * 1000.0
        )
        exp_cloud_direct_out = (
            probs[0] * 110.0 + probs[1] * 145.0 + probs[2] * 180.0 + probs[3] * 220.0
        )
        lat_cloud_direct_ms = (
            95.0 + net_extra_ms + 340.0 + (exp_cloud_direct_out / 95.0) * 1000.0
        )
        lat_cloud_ms = lat_cloud_web_ms if direct_cloud_uses_web_search else lat_cloud_direct_ms
        lat_cascade_ms = (1.0 - rho_bar) * lat_local_ms + rho_bar * (
            alpha * lat_local_ms + lat_cloud_web_ms
        )

        # 5. Smooth continuous device-stress penalties using ALL live DeviceContext signals
        batt = ctx.battery
        if batt.is_charging or batt.level_pct < 0:
            s_batt_level = 0.0
        else:
            s_batt_level = _clip((35.0 - float(batt.level_pct)) / 25.0, 0.0, 1.0)
        s_batt = max(s_batt_level, 0.75) if batt.power_save_mode else s_batt_level

        if batt.temperature_c is not None and math.isfinite(batt.temperature_c):
            s_batt_temp = _clip((batt.temperature_c - 36.0) / 10.0, 0.0, 1.0)
        else:
            s_batt_temp = 0.0

        if (
            ctx.thermal.headroom is not None
            and math.isfinite(ctx.thermal.headroom)
            and ctx.thermal.headroom > 0.0
        ):
            s_headroom = _clip((ctx.thermal.headroom - 0.70) / 0.30, 0.0, 1.0)
        else:
            s_headroom = 0.0
        s_discrete = _THERMAL_DISCRETE_STRESS[eff_thermal]
        s_therm = _clip(max(s_headroom, s_discrete) + 0.25 * s_batt_temp, 0.0, 1.0)

        k_tok = min(1.5, 0.5 + float(est_tokens) / 256.0)
        e_dev_local = (0.55 * s_batt + 0.65 * s_therm) * k_tok * backend_stress_mult
        e_dev_cloud = (0.14 if net.is_metered else 0.0) + 0.40 * s_net
        e_dev_cascade = ((1.0 - rho_bar) + rho_bar * alpha) * e_dev_local + rho_bar * e_dev_cloud

        # 6. Action utilities
        ref_cost = cfg.reference_cloud_cost_usd
        ref_lat = cfg.reference_latency_ms
        base_pen = cfg.cloud_base_penalty

        u_local = (
            q_local
            - lam_cost * (cost_local / ref_cost)
            - lam_lat * (lat_local_ms / ref_lat)
            - lam_dev * e_dev_local
        )
        score_local = ActionUtilityScore(
            action=RoutingTarget.LOCAL,
            expected_quality=q_local,
            expected_cost_usd=cost_local,
            expected_latency_ms=lat_local_ms,
            device_stress=e_dev_local,
            cloud_base_penalty=0.0,
            cascade_transition_penalty=0.0,
            total_utility=u_local,
        )

        u_cascade = (
            q_cascade
            - lam_cost * (cost_cascade / ref_cost)
            - lam_lat * (lat_cascade_ms / ref_lat)
            - lam_dev * e_dev_cascade
            - (rho_bar * base_pen)
            - gamma_cas
        )
        score_cascade = ActionUtilityScore(
            action=RoutingTarget.LOCAL_THEN_CASCADE,
            expected_quality=q_cascade,
            expected_cost_usd=cost_cascade,
            expected_latency_ms=lat_cascade_ms,
            device_stress=e_dev_cascade,
            cloud_base_penalty=rho_bar * base_pen,
            cascade_transition_penalty=gamma_cas,
            total_utility=u_cascade,
        )

        u_cloud = (
            q_cloud
            - lam_cost * (cost_cloud / ref_cost)
            - lam_lat * (lat_cloud_ms / ref_lat)
            - lam_dev * e_dev_cloud
            - base_pen
        )
        score_cloud = ActionUtilityScore(
            action=RoutingTarget.CLOUD,
            expected_quality=q_cloud,
            expected_cost_usd=cost_cloud,
            expected_latency_ms=lat_cloud_ms,
            device_stress=e_dev_cloud,
            cloud_base_penalty=base_pen,
            cascade_transition_penalty=0.0,
            total_utility=u_cloud,
        )

        # Deterministic tie-breaking strictly favors LOCAL > LOCAL_THEN_CASCADE > CLOUD
        candidates: tuple[ActionUtilityScore, ...] = (
            (score_local, score_cascade, score_cloud) if cascade_on else (score_local, score_cloud)
        )
        best = candidates[0]
        for candidate in candidates[1:]:
            if candidate.total_utility > best.total_utility:
                best = candidate

        target = best.action
        if target == RoutingTarget.LOCAL:
            policy_level = PolicyLevel.L6_ML_DECISION
            primary_reason = (
                ReasonCode.LOCAL_TRANSFORM if p0 >= p1 else ReasonCode.LOCAL_SIMPLE_QA
            )
            recommended_cloud_mode = CloudExecutionMode.NONE
            selected_cloud_cost = cost_cloud
            selected_expected_cost = 0.0
            explanation = (
                f"Expected-utility router (preset={active_preset.value}) selected LOCAL "
                f"({primary_reason.value}, U_local={u_local:.4f}, U_cloud={u_cloud:.4f})."
            )
        elif target == RoutingTarget.LOCAL_THEN_CASCADE:
            policy_level = PolicyLevel.L6_ML_DECISION
            primary_reason = ReasonCode.BORDERLINE_LOCAL_ATTEMPT_CASCADE
            recommended_cloud_mode = CloudExecutionMode.CLOUD_WEB_RESEARCH
            selected_cloud_cost = cloud_web_cost
            selected_expected_cost = cost_cascade
            explanation = (
                f"Expected-utility router (preset={active_preset.value}) selected LOCAL_THEN_CASCADE "
                f"(U_cascade={u_cascade:.4f}, U_local={u_local:.4f}, U_cloud={u_cloud:.4f}, "
                f"rho={rho_bar:.3f}, alpha={alpha:.2f})."
            )
        else:
            if is_local_intent:
                if s_therm > 0.0 or s_batt > 0.0:
                    policy_level = PolicyLevel.L4_DEVICE_HEALTH_GUARD
                    primary_reason = (
                        ReasonCode.THERMAL_MODERATE_OFFLOAD_CLOUD
                        if s_therm >= s_batt
                        else ReasonCode.LOW_BATTERY_OFFLOAD_CLOUD
                    )
                else:
                    # Local-intent query offloaded to direct cloud LLM by utility/latency
                    # (e.g., slow CPU backend or custom lambda_latency); emit truthful local-intent
                    # reason code within immutable v1 ReasonCode enum (NEVER CLOUD_FRESHNESS/RESEARCH).
                    policy_level = PolicyLevel.L6_ML_DECISION
                    primary_reason = (
                        ReasonCode.LOCAL_TRANSFORM if p0 >= p1 else ReasonCode.LOCAL_SIMPLE_QA
                    )
            else:
                policy_level = PolicyLevel.L6_ML_DECISION
                primary_reason = (
                    ReasonCode.CLOUD_FRESHNESS_NEEDED
                    if p2 >= p3
                    else ReasonCode.CLOUD_COMPLEX_RESEARCH
                )
            recommended_cloud_mode = (
                CloudExecutionMode.CLOUD_WEB_RESEARCH
                if direct_cloud_uses_web_search
                else CloudExecutionMode.CLOUD_DIRECT_LLM
            )
            selected_cloud_cost = cost_cloud
            selected_expected_cost = cost_cloud
            if is_local_intent and s_therm == 0.0 and s_batt == 0.0:
                explanation = (
                    f"Expected-utility router (preset={active_preset.value}) selected CLOUD "
                    f"({recommended_cloud_mode.value}, utility/latency direct-LLM offload of "
                    f"{primary_reason.value}, U_cloud={u_cloud:.4f}, U_local={u_local:.4f})."
                )
            else:
                explanation = (
                    f"Expected-utility router (preset={active_preset.value}) selected CLOUD "
                    f"({recommended_cloud_mode.value}, {primary_reason.value}, "
                    f"U_cloud={u_cloud:.4f}, U_local={u_local:.4f})."
                )

        local_prompt: str | None = (
            query if target in (RoutingTarget.LOCAL, RoutingTarget.LOCAL_THEN_CASCADE) else None
        )
        outbound_query = self._finalize_outbound_query(
            query=query,
            sanitized_query=sanitized_query,
            target=target,
            mode=mode,
            pii_scan=pii_scan,
            needs_opt_in_warning=needs_opt_in_warning,
            secondary_reasons=secondary_reasons,
            warnings=warnings,
        )

        decision = self._build_decision(
            start_ns=start_ns,
            target=target,
            primary_reason=primary_reason,
            secondary_reasons=secondary_reasons,
            warnings=warnings,
            explanation=explanation,
            policy_level=policy_level,
            privacy_mode=mode,
            cloud_allowed=True,
            outbound_query=outbound_query,
            sanitized_query=sanitized_query,
            local_prompt=local_prompt,
            estimated_input_tokens=est_tokens,
            eff_tau_low=eff_tau_low,
            eff_tau_high=eff_tau_high,
            eff_binary_tau=eff_binary_tau,
            ml_pred=ml_pred,
            pii_scan=pii_scan,
            request_id=request_id,
            cost_override=CostEstimate(
                local_estimated_cost_usd=0.0,
                cloud_estimated_cost_usd=selected_cloud_cost,
                expected_cost_usd=selected_expected_cost,
                pricing_model_id=resolved_model,
            ),
            cloud_model_id=cloud_model_id,
            search_provider_id=search_provider_id,
        )
        breakdown = ExpectedUtilityBreakdown(
            preset=active_preset,
            lambda_cost=lam_cost,
            lambda_latency=lam_lat,
            lambda_device=lam_dev,
            gamma_cascade=gamma_cas,
            early_abort_enabled=early_abort_enabled,
            early_abort_alpha=alpha,
            cascade_probability=rho_bar,
            local_device_stress=e_dev_local,
            cloud_device_stress=e_dev_cloud,
            direct_cloud_uses_web_search=direct_cloud_uses_web_search,
            selected_action=target,
            action_scores=candidates,
        )
        return UtilityRouteDecision(
            decision=decision,
            recommended_cloud_mode=recommended_cloud_mode,
            recommend_web_search=(recommended_cloud_mode == CloudExecutionMode.CLOUD_WEB_RESEARCH),
            utility_breakdown=breakdown,
            bypassed_by_hard_gate=False,
        )

    @staticmethod
    def _finalize_outbound_query(
        *,
        query: str,
        sanitized_query: str,
        target: RoutingTarget,
        mode: PrivacyMode,
        pii_scan: PiiScanResult,
        needs_opt_in_warning: bool,
        secondary_reasons: list[ReasonCode],
        warnings: list[str],
    ) -> str | None:
        if target in (RoutingTarget.CLOUD, RoutingTarget.LOCAL_THEN_CASCADE):
            if mode in (PrivacyMode.REDACT_THEN_CLOUD, PrivacyMode.STRICT_LOCAL) and pii_scan.has_pii:
                secondary_reasons.append(ReasonCode.PRIVACY_PII_REDACTED)
                outbound = sanitized_query
            else:
                outbound = query
            if needs_opt_in_warning:
                warnings.append(ReasonCode.PII_SENT_BY_USER_OPT_IN.value)
                secondary_reasons.append(ReasonCode.PII_SENT_BY_USER_OPT_IN)
            return outbound
        return None

    def _build_decision(
        self,
        *,
        start_ns: int,
        target: RoutingTarget,
        primary_reason: ReasonCode,
        secondary_reasons: list[ReasonCode],
        warnings: list[str],
        explanation: str,
        policy_level: PolicyLevel,
        privacy_mode: PrivacyMode,
        cloud_allowed: bool,
        outbound_query: str | None,
        sanitized_query: str | None,
        local_prompt: str | None,
        estimated_input_tokens: int,
        eff_tau_low: float,
        eff_tau_high: float,
        eff_binary_tau: float,
        ml_pred: MlPrediction,
        pii_scan: PiiScanResult,
        request_id: str | None,
        cost_override: CostEstimate | None,
        cloud_model_id: str | None,
        search_provider_id: str | None,
    ) -> RouteDecision:
        cost = (
            cost_override
            if cost_override is not None
            else self.cost_estimator.estimate_for_decision(
                target=target,
                estimated_input_tokens=estimated_input_tokens,
                p_cloud=ml_pred.p_cloud,
                cloud_model_id=cloud_model_id,
                search_provider_id=search_provider_id,
            )
        )
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        return RouteDecision(
            target=target,
            primary_reason=primary_reason,
            reason_codes=_dedup_reasons(primary_reason, secondary_reasons),
            warnings=tuple(warnings),
            explanation=explanation,
            policy_level_triggered=policy_level,
            privacy_mode=privacy_mode,
            cloud_allowed=cloud_allowed,
            outbound_query=outbound_query,
            sanitized_query=sanitized_query,
            estimated_input_tokens=estimated_input_tokens,
            effective_tau_low=eff_tau_low,
            effective_tau_high=eff_tau_high,
            effective_binary_tau=eff_binary_tau,
            ml_prediction=ml_pred,
            top_features=ml_pred.top_features,
            pii_scan=pii_scan,
            cost_estimate=cost,
            router_latency_ms=elapsed_ms,
            request_id=request_id,
            cascade_result=None,
            _local_prompt=local_prompt,
        )
