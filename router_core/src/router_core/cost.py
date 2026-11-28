"""Cost estimation and pricing lookups backed by ``shared/router_model/pricing_v1.json``."""

from __future__ import annotations

from router_core.types import CostEstimate, PricingArtifact, RoutingTarget


class CostLatencyEstimator:
    """Deterministic USD cost calculator shared by router_core, backend, and evals."""

    def __init__(self, pricing: PricingArtifact) -> None:
        self.pricing = pricing

    def compute_llm_cost_usd(
        self,
        model_id: str | None,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> float:
        """Compute exact USD cost for LLM token usage (local models are always $0.0)."""
        in_tok = max(0, int(prompt_tokens))
        out_tok = max(0, int(completion_tokens))
        resolved_id = model_id or self.pricing.default_cloud_model
        spec = self.pricing.llm_models.get(resolved_id)
        if spec is not None:
            if spec.deployment == "local":
                return 0.0
            in_rate = spec.input_per_1m_usd
            out_rate = spec.output_per_1m_usd
        else:
            in_rate = self.pricing.fallback_cloud_rates.input_per_1m_usd
            out_rate = self.pricing.fallback_cloud_rates.output_per_1m_usd
        return (in_tok * in_rate + out_tok * out_rate) / 1_000_000.0

    def compute_search_cost_usd(self, provider_id: str | None, num_queries: int) -> float:
        """Compute exact USD cost for web-search queries."""
        queries = max(0, int(num_queries))
        if queries == 0:
            return 0.0
        resolved_provider = provider_id or self.pricing.default_search_provider
        spec = self.pricing.search_providers.get(resolved_provider)
        if spec is None:
            return 0.0
        return float(queries) * spec.cost_per_query_usd

    def estimate_for_decision(
        self,
        *,
        target: RoutingTarget,
        estimated_input_tokens: int,
        p_cloud: float,
        cloud_model_id: str | None = None,
        search_provider_id: str | None = None,
    ) -> CostEstimate:
        """Estimate pre-flight local, cloud, and expected USD cost for a routing decision."""
        resolved_model = cloud_model_id or self.pricing.default_cloud_model
        if resolved_model not in self.pricing.llm_models:
            resolved_model = self.pricing.default_cloud_model

        assumptions = self.pricing.preflight_assumptions
        cloud_in_tokens = max(0, estimated_input_tokens) + assumptions.assumed_cloud_context_overhead_tokens
        cloud_llm_cost = self.compute_llm_cost_usd(
            resolved_model,
            cloud_in_tokens,
            assumptions.assumed_cloud_output_tokens,
        )
        cloud_search_cost = self.compute_search_cost_usd(
            search_provider_id or self.pricing.default_search_provider,
            assumptions.assumed_cloud_search_queries,
        )
        cloud_total = cloud_llm_cost + cloud_search_cost

        if target == RoutingTarget.CLOUD:
            expected = cloud_total
        elif target == RoutingTarget.LOCAL_THEN_CASCADE:
            clamped_p = min(1.0, max(0.0, float(p_cloud)))
            expected = clamped_p * cloud_total
        else:
            expected = 0.0

        return CostEstimate(
            local_estimated_cost_usd=0.0,
            cloud_estimated_cost_usd=cloud_total,
            expected_cost_usd=expected,
            pricing_model_id=resolved_model,
        )
