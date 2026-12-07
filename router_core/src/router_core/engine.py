"""Unified facade combining model loading, PII scanning, ML classification, policy, and cascade."""

from __future__ import annotations

from pathlib import Path

from router_core.cascade import CascadeEvaluator
from router_core.classifier import MlRouterClassifier
from router_core.cost import CostLatencyEstimator
from router_core.model_loader import (
    MODEL_FILENAME,
    PII_RULES_FILENAME,
    POLICY_DEFAULTS_FILENAME,
    PRICING_FILENAME,
    load_pii_rules,
    load_policy_defaults,
    load_pricing,
    load_router_model,
    resolve_artifacts_dir,
)
from router_core.pii import PiiDetector
from router_core.policy import RoutingPolicyEngine
from router_core.streaming_cascade import StreamingCascadeMonitor
from router_core.types import (
    CascadeDecision,
    CloudExecutionMode,
    DeviceContext,
    MlPrediction,
    PiiRulesArtifact,
    PiiScanResult,
    PolicyDefaultsArtifact,
    PricingArtifact,
    PrivacyMode,
    RouteDecision,
    RouterModelArtifact,
    StreamingCascadeConfig,
    UtilityPolicyConfig,
    UtilityPreset,
    UtilityRouteDecision,
)
from router_core.utility import ExpectedUtilityRouter, recommend_cloud_execution_mode


class HybridRouterEngine:
    """Single pre-compiled runtime entry point for all hybrid routing operations."""

    def __init__(
        self,
        *,
        model: RouterModelArtifact,
        pii_rules: PiiRulesArtifact,
        policy_defaults: PolicyDefaultsArtifact,
        pricing: PricingArtifact,
    ) -> None:
        self.model = model
        self.pii_rules = pii_rules
        self.policy_defaults = policy_defaults
        self.pricing = pricing

        self.classifier = MlRouterClassifier(model)
        self.pii_detector = PiiDetector(pii_rules)
        self.cost_estimator = CostLatencyEstimator(pricing)
        self.policy_engine = RoutingPolicyEngine(
            classifier=self.classifier,
            pii_detector=self.pii_detector,
            policy=policy_defaults,
            cost_estimator=self.cost_estimator,
        )
        self.cascade_evaluator = CascadeEvaluator(policy_defaults)
        self.utility_router = ExpectedUtilityRouter(
            classifier=self.classifier,
            pii_detector=self.pii_detector,
            policy=policy_defaults,
            cost_estimator=self.cost_estimator,
            model_thresholds=model.thresholds,
        )

    @classmethod
    def from_directory(
        cls,
        artifacts_dir: Path | str | None = None,
        *,
        verify_sha256: bool = True,
    ) -> HybridRouterEngine:
        """Load all 4 shared JSON artifacts from ``artifacts_dir`` (or auto-discovered path)."""
        base = resolve_artifacts_dir(artifacts_dir)
        model = load_router_model(base / MODEL_FILENAME, verify_sha256=verify_sha256)
        pii_rules = load_pii_rules(base / PII_RULES_FILENAME)
        policy_defaults = load_policy_defaults(base / POLICY_DEFAULTS_FILENAME)
        pricing = load_pricing(base / PRICING_FILENAME)
        return cls(
            model=model,
            pii_rules=pii_rules,
            policy_defaults=policy_defaults,
            pricing=pricing,
        )

    @classmethod
    def default(cls) -> HybridRouterEngine:
        """Load the canonical repository artifacts from ``shared/router_model/``."""
        return cls.from_directory(None)

    def scan_pii(self, query: str) -> PiiScanResult:
        return self.pii_detector.scan(query)

    def classify(self, query: str, *, top_k: int = 8) -> MlPrediction:
        return self.classifier.predict(query, top_k=top_k)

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
        return self.policy_engine.route(
            query,
            privacy_mode=privacy_mode,
            device_context=device_context,
            enable_cascade=enable_cascade,
            request_id=request_id,
            top_k=top_k,
            tau_low_override=tau_low_override,
            tau_high_override=tau_high_override,
            binary_tau_override=binary_tau_override,
        )

    def route_with_utility(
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
        """Additive v2 opt-in entry point for F23 Expected-Utility Bayes routing."""
        return self.utility_router.route(
            query,
            privacy_mode=privacy_mode,
            device_context=device_context,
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

    def recommend_cloud_execution_mode(
        self,
        decision: RouteDecision,
        *,
        is_cascade_escalation: bool = False,
        is_user_deepen: bool = False,
    ) -> CloudExecutionMode:
        """Additive v2 entry point for F24 3-tier cloud execution recommendation."""
        return recommend_cloud_execution_mode(
            decision,
            is_cascade_escalation=is_cascade_escalation,
            is_user_deepen=is_user_deepen,
        )

    def create_streaming_cascade_monitor(
        self,
        *,
        prompt: str,
        route_decision: RouteDecision,
        hop_count: int = 0,
        streaming_config: StreamingCascadeConfig | None = None,
    ) -> StreamingCascadeMonitor:
        """Additive v2 factory creating a stateful F25 ``StreamingCascadeMonitor``."""
        ex_ante_p = (
            route_decision.ml_prediction.p_cloud
            if route_decision.ml_prediction is not None
            else 0.0
        )
        return StreamingCascadeMonitor(
            policy=self.policy_defaults,
            prompt=prompt,
            ex_ante_p_cloud=ex_ante_p,
            cloud_allowed=route_decision.cloud_allowed,
            hop_count=hop_count,
            streaming_config=streaming_config,
            cascade_evaluator=self.cascade_evaluator,
        )

    def evaluate_cascade(
        self,
        *,
        prompt: str,
        local_response: str,
        route_decision: RouteDecision,
        hop_count: int = 0,
        mean_token_logprob: float | None = None,
    ) -> CascadeDecision:
        return self.cascade_evaluator.evaluate(
            prompt=prompt,
            local_response=local_response,
            route_decision=route_decision,
            hop_count=hop_count,
            mean_token_logprob=mean_token_logprob,
        )
