"""Strict 7-level deterministic routing policy engine (L1 through L6; L7 in ``cascade.py``).

Evaluated top-to-bottom per ``PROJECT.md §5.1``:
  L1: Input Validation
  L2: Privacy Guard (PII + PrivacyMode)
  L3: Connectivity Guard (Offline / Captive Portal / Poor Cellular Bias)
  L4: Device Health / Resource Offload Guard (Engine / Memory / Thermal / Battery)
  L5: Context Window Guard (> max_local_input_tokens)
  L6: Calibrated ML Decision + Cascading Band
"""

from __future__ import annotations

import math
import time

from router_core.classifier import MlRouterClassifier
from router_core.cost import CostLatencyEstimator
from router_core.features import estimate_tokens, trim_portable
from router_core.pii import PiiDetector
from router_core.types import (
    DeviceContext,
    IntentClass,
    MlPrediction,
    PiiScanResult,
    PolicyDefaultsArtifact,
    PolicyLevel,
    PrivacyMode,
    ReasonCode,
    RouteDecision,
    RoutingTarget,
    ThermalStatus,
)


def _dedup_reasons(primary: ReasonCode, extras: list[ReasonCode]) -> tuple[ReasonCode, ...]:
    ordered: list[ReasonCode] = [primary]
    seen: set[ReasonCode] = {primary}
    for code in extras:
        if code not in seen:
            seen.add(code)
            ordered.append(code)
    return tuple(ordered)


def _validate_tau_override(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number in [0.0, 1.0], got {val!r}")
    f = float(val)
    if not math.isfinite(f) or not (0.0 <= f <= 1.0):
        raise ValueError(f"{name} must be a finite number in [0.0, 1.0], got {val!r}")
    return f


class RoutingPolicyEngine:
    """Deterministic L1-L6 policy evaluator combining PII, telemetry, and ML."""

    def __init__(
        self,
        *,
        classifier: MlRouterClassifier,
        pii_detector: PiiDetector,
        policy: PolicyDefaultsArtifact,
        cost_estimator: CostLatencyEstimator,
    ) -> None:
        self.classifier = classifier
        self.pii_detector = pii_detector
        self.policy = policy
        self.cost_estimator = cost_estimator

    def route(
        self,
        query: str,
        *,
        privacy_mode: PrivacyMode | str | None = None,
        device_context: DeviceContext | None = None,
        enable_cascade: bool | None = None,
        request_id: str | None = None,
        top_k: int = 8,
        tau_low_override: float | None = None,
        tau_high_override: float | None = None,
        binary_tau_override: float | None = None,
    ) -> RouteDecision:
        """Evaluate L1-L6 precedence strictly top-to-bottom and return a ``RouteDecision``."""
        start_ns = time.perf_counter_ns()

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

        model_thresholds = self.classifier.model.thresholds
        eff_tau_low = (
            model_thresholds.tau_low
            if tau_low_override is None
            else _validate_tau_override(tau_low_override, "tau_low_override")
        )
        eff_tau_high = (
            model_thresholds.tau_high
            if tau_high_override is None
            else _validate_tau_override(tau_high_override, "tau_high_override")
        )
        eff_binary_tau = (
            model_thresholds.default_binary_tau
            if binary_tau_override is None
            else _validate_tau_override(binary_tau_override, "binary_tau_override")
        )
        if eff_tau_low > eff_tau_high:
            raise ValueError(
                f"Effective tau_low ({eff_tau_low}) must be <= tau_high ({eff_tau_high})."
            )
        if cascade_on:
            if binary_tau_override is not None and not (
                eff_tau_low <= eff_binary_tau <= eff_tau_high
            ):
                raise ValueError(
                    f"When cascade is enabled, effective binary_tau ({eff_binary_tau}) must lie "
                    f"within [tau_low={eff_tau_low}, tau_high={eff_tau_high}]."
                )
            if binary_tau_override is None:
                eff_binary_tau = min(eff_tau_high, max(eff_tau_low, eff_binary_tau))

        # ------------------------------------------------------------------
        # L1: Input Validation
        # ------------------------------------------------------------------
        if trim_portable(query) == "":
            empty_pii = PiiScanResult.empty("")
            cost = self.cost_estimator.estimate_for_decision(
                target=RoutingTarget.REJECTED_INVALID_INPUT,
                estimated_input_tokens=0,
                p_cloud=0.0,
            )
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return RouteDecision(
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

        # Always run on-device PII scan and ML classifier locally
        pii_scan = self.pii_detector.scan(query)
        ml_pred = self.classifier.predict(query, top_k=top_k)
        est_tokens = estimate_tokens(
            query, chars_per_token=self.policy.thresholds.chars_per_token_estimate
        )
        sanitized_query = pii_scan.redacted_prompt

        secondary_reasons: list[ReasonCode] = []
        warnings: list[str] = []

        # ------------------------------------------------------------------
        # L2: Privacy Guard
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
                    return self._build_decision(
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
                    )
                return self._build_decision(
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
                )
            if mode == PrivacyMode.ALLOW_CLOUD:
                needs_opt_in_warning = True

        # ------------------------------------------------------------------
        # L3: Connectivity Guard
        # ------------------------------------------------------------------
        t = self.policy.thresholds
        net = ctx.network
        if not net.is_connected or not net.is_validated:
            if ctx.local_engine.is_loaded:
                if ml_pred.p_cloud >= eff_binary_tau:
                    warnings.append(ReasonCode.STALE_OR_LIMITED_OFFLINE.value)
                    secondary_reasons.append(ReasonCode.STALE_OR_LIMITED_OFFLINE)
                net_state = "offline" if not net.is_connected else "behind an unvalidated captive portal"
                return self._build_decision(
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
                )
            return self._build_decision(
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
            )

        p_freshness = ml_pred.class_probabilities[IntentClass.CLOUD_FRESHNESS.value]
        if (
            net.downstream_kbps is not None
            and 1 <= net.downstream_kbps <= t.poor_network_max_kbps
            and p_freshness < t.poor_network_freshness_override
        ):
            boost = t.poor_network_threshold_boost
            cap = t.max_effective_threshold
            eff_tau_low = max(eff_tau_low, min(cap, eff_tau_low + boost))
            eff_tau_high = max(eff_tau_high, min(cap, eff_tau_high + boost))
            eff_binary_tau = max(eff_binary_tau, min(cap, eff_binary_tau + boost))
            secondary_reasons.append(ReasonCode.POOR_NETWORK_LOCAL_BIAS)

        # ------------------------------------------------------------------
        # L4: Device Health / Resource Offload Guard (cloud permitted)
        # ------------------------------------------------------------------
        target: RoutingTarget
        primary_reason: ReasonCode
        policy_level: PolicyLevel
        explanation: str

        eff_thermal = ctx.thermal.resolved_effective_status(
            light=t.thermal_headroom_light,
            moderate=t.thermal_headroom_moderate,
            severe=t.thermal_headroom_severe,
        )
        batt = ctx.battery
        low_battery_active = (
            (not batt.is_charging) and (0 <= batt.level_pct <= t.low_battery_pct)
        ) or batt.power_save_mode

        if not ctx.local_engine.is_loaded:
            target = RoutingTarget.CLOUD
            primary_reason = ReasonCode.LOCAL_ENGINE_UNAVAILABLE
            policy_level = PolicyLevel.L4_DEVICE_HEALTH_GUARD
            explanation = "Local on-device LLM engine is not loaded; routing to cloud backend."
        elif ctx.memory.low_memory or ctx.memory.avail_mem_mb < t.min_free_ram_mb:
            target = RoutingTarget.CLOUD
            primary_reason = ReasonCode.LOW_MEMORY_OFFLOAD_CLOUD
            policy_level = PolicyLevel.L4_DEVICE_HEALTH_GUARD
            explanation = (
                f"Available RAM ({ctx.memory.avail_mem_mb} MB, low_memory={ctx.memory.low_memory}) "
                f"below {t.min_free_ram_mb} MB threshold; offloading to cloud."
            )
        elif eff_thermal.severity >= t.thermal_severe_min_status.severity:
            target = RoutingTarget.CLOUD
            primary_reason = ReasonCode.THERMAL_SEVERE_OFFLOAD_CLOUD
            policy_level = PolicyLevel.L4_DEVICE_HEALTH_GUARD
            explanation = (
                f"Device effective thermal status is {eff_thermal.value} (>= {t.thermal_severe_min_status.value}); "
                "offloading to cloud to avoid severe throttling."
            )
        elif eff_thermal == ThermalStatus.MODERATE and ml_pred.p_cloud >= t.thermal_moderate_p_cloud:
            target = RoutingTarget.CLOUD
            primary_reason = ReasonCode.THERMAL_MODERATE_OFFLOAD_CLOUD
            policy_level = PolicyLevel.L4_DEVICE_HEALTH_GUARD
            explanation = (
                f"Device thermal status is MODERATE with p_cloud={ml_pred.p_cloud:.3f} "
                f">= {t.thermal_moderate_p_cloud:.2f}; offloading to cloud."
            )
        elif low_battery_active and (
            ml_pred.p_cloud >= t.low_battery_p_cloud
            or est_tokens > t.low_battery_token_threshold
        ):
            target = RoutingTarget.CLOUD
            primary_reason = ReasonCode.LOW_BATTERY_OFFLOAD_CLOUD
            policy_level = PolicyLevel.L4_DEVICE_HEALTH_GUARD
            explanation = (
                f"Low battery / power-save active (level={batt.level_pct}%, "
                f"power_save={batt.power_save_mode}) with p_cloud={ml_pred.p_cloud:.3f}, "
                f"tokens={est_tokens}; offloading to cloud."
            )
        # ------------------------------------------------------------------
        # L5: Context Window Guard
        # ------------------------------------------------------------------
        elif est_tokens > t.max_local_input_tokens:
            target = RoutingTarget.CLOUD
            primary_reason = ReasonCode.PROMPT_TOO_LONG_FOR_LOCAL
            policy_level = PolicyLevel.L5_CONTEXT_WINDOW_GUARD
            explanation = (
                f"Estimated prompt length ({est_tokens} tokens) exceeds on-device limit "
                f"({t.max_local_input_tokens} tokens); routing to cloud."
            )
        # ------------------------------------------------------------------
        # L6: Calibrated ML Decision + Cascading Band
        # ------------------------------------------------------------------
        else:
            policy_level = PolicyLevel.L6_ML_DECISION
            p_cloud = ml_pred.p_cloud
            p0 = ml_pred.class_probabilities[IntentClass.LOCAL_TRANSFORM.value]
            p1 = ml_pred.class_probabilities[IntentClass.LOCAL_SIMPLE_QA.value]
            p2 = ml_pred.class_probabilities[IntentClass.CLOUD_FRESHNESS.value]
            p3 = ml_pred.class_probabilities[IntentClass.CLOUD_COMPLEX_RESEARCH.value]

            if not cascade_on:
                if p_cloud >= eff_binary_tau:
                    target = RoutingTarget.CLOUD
                    primary_reason = (
                        ReasonCode.CLOUD_FRESHNESS_NEEDED
                        if p2 >= p3
                        else ReasonCode.CLOUD_COMPLEX_RESEARCH
                    )
                    explanation = (
                        f"Calibrated ML router (cascade disabled) selected CLOUD "
                        f"({primary_reason.value}, p_cloud={p_cloud:.3f} >= tau={eff_binary_tau:.2f})."
                    )
                else:
                    target = RoutingTarget.LOCAL
                    primary_reason = (
                        ReasonCode.LOCAL_TRANSFORM if p0 >= p1 else ReasonCode.LOCAL_SIMPLE_QA
                    )
                    explanation = (
                        f"Calibrated ML router (cascade disabled) selected LOCAL "
                        f"({primary_reason.value}, p_cloud={p_cloud:.3f} < tau={eff_binary_tau:.2f})."
                    )
            elif p_cloud >= eff_tau_high:
                target = RoutingTarget.CLOUD
                primary_reason = (
                    ReasonCode.CLOUD_FRESHNESS_NEEDED
                    if p2 >= p3
                    else ReasonCode.CLOUD_COMPLEX_RESEARCH
                )
                explanation = (
                    f"Calibrated ML router selected CLOUD ({primary_reason.value}, "
                    f"p_cloud={p_cloud:.3f} >= tau_high={eff_tau_high:.2f})."
                )
            elif p_cloud <= eff_tau_low:
                target = RoutingTarget.LOCAL
                primary_reason = (
                    ReasonCode.LOCAL_TRANSFORM if p0 >= p1 else ReasonCode.LOCAL_SIMPLE_QA
                )
                explanation = (
                    f"Calibrated ML router selected LOCAL ({primary_reason.value}, "
                    f"p_cloud={p_cloud:.3f} <= tau_low={eff_tau_low:.2f})."
                )
            else:
                target = RoutingTarget.LOCAL_THEN_CASCADE
                primary_reason = ReasonCode.BORDERLINE_LOCAL_ATTEMPT_CASCADE
                explanation = (
                    f"Borderline ML confidence (p_cloud={p_cloud:.3f} in "
                    f"({eff_tau_low:.2f}, {eff_tau_high:.2f})); attempting local first with L7 cascade."
                )

        # Finalize cloud-safe outbound_query & privacy annotations:
        # - Non-cloud targets (LOCAL) emit outbound_query=None; raw prompt stays strictly in memory.
        # - Cloud-capable targets (CLOUD, LOCAL_THEN_CASCADE) emit sanitized_query whenever PII was
        #   detected under REDACT_THEN_CLOUD or STRICT_LOCAL (zero raw PII in to_dict/repr).
        outbound_query: str | None
        local_prompt: str | None = (
            query if target in (RoutingTarget.LOCAL, RoutingTarget.LOCAL_THEN_CASCADE) else None
        )
        if target in (RoutingTarget.CLOUD, RoutingTarget.LOCAL_THEN_CASCADE):
            if mode in (PrivacyMode.REDACT_THEN_CLOUD, PrivacyMode.STRICT_LOCAL) and pii_scan.has_pii:
                outbound_query = sanitized_query
                secondary_reasons.append(ReasonCode.PRIVACY_PII_REDACTED)
            else:
                outbound_query = query
            if needs_opt_in_warning:
                warnings.append(ReasonCode.PII_SENT_BY_USER_OPT_IN.value)
                secondary_reasons.append(ReasonCode.PII_SENT_BY_USER_OPT_IN)
        else:
            outbound_query = None

        return self._build_decision(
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
        )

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
    ) -> RouteDecision:
        cost = self.cost_estimator.estimate_for_decision(
            target=target,
            estimated_input_tokens=estimated_input_tokens,
            p_cloud=ml_pred.p_cloud,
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
