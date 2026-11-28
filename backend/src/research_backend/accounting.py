"""CWD-independent pricing loader, cost accounting, and monotonic stage timing.

Uses ``shared/router_model/pricing_v1.json`` via ``router_core`` as the single
source of truth for LLM token rates and search query rates. Explicitly honors
provider-reported ``usage.cost`` (including falsy ``0.0``) when finite and
non-negative.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from research_backend.schemas import (
    DeploymentKind,
    ModelProfile,
    ModelsResponse,
    SearchProviderPricingItem,
    TimingMetrics,
    UsageMetrics,
)
from router_core import CostLatencyEstimator, estimate_tokens, load_pricing, resolve_artifacts_dir
from router_core.types import PricingArtifact

_PRICING_FILENAME = "pricing_v1.json"
_LOCAL_PROVIDERS: frozenset[str] = frozenset({"local", "ollama", "litert_lm"})
_OPENROUTER_VARIANT_SUFFIXES: tuple[str, ...] = (":nitro", ":extended", ":floor", ":online")


def resolve_pricing_path(pricing_path: Path | str | None = None) -> Path:
    """Resolve ``shared/router_model/pricing_v1.json`` independent of CWD."""
    if pricing_path is not None:
        candidate = Path(pricing_path).expanduser().resolve()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Pricing file does not exist: {candidate}")

    env_dir = os.environ.get("ROUTER_ARTIFACTS_DIR")
    if env_dir:
        candidate = Path(env_dir).expanduser().resolve() / _PRICING_FILENAME
        if candidate.is_file():
            return candidate

    try:
        artifacts_dir = resolve_artifacts_dir()
        candidate = artifacts_dir / _PRICING_FILENAME
        if candidate.is_file():
            return candidate
    except FileNotFoundError:
        pass

    for anchor in (Path(__file__).resolve(), Path.cwd().resolve()):
        for parent in (anchor, *anchor.parents):
            candidate = parent / "shared" / "router_model" / _PRICING_FILENAME
            if candidate.is_file():
                return candidate

    raise FileNotFoundError(
        "Could not locate shared/router_model/pricing_v1.json. "
        "Set ROUTER_ARTIFACTS_DIR or pass pricing_path."
    )


def load_pricing_table(pricing_path: Path | str | None = None) -> PricingArtifact:
    """Load strict RFC-8259 validated ``PricingArtifact`` via ``router_core``."""
    return load_pricing(resolve_pricing_path(pricing_path))


def build_models_response(pricing: PricingArtifact) -> ModelsResponse:
    """Convert ``PricingArtifact`` dicts into schema-compliant ``ModelsResponse`` arrays."""
    llm_models = [
        ModelProfile(
            model_id=spec.model_id,
            provider=spec.provider,
            deployment=DeploymentKind(spec.deployment),
            input_per_1m_usd=float(spec.input_per_1m_usd),
            output_per_1m_usd=float(spec.output_per_1m_usd),
            context_window_tokens=int(spec.context_window_tokens),
            notes=spec.notes,
        )
        for spec in pricing.llm_models.values()
    ]
    search_providers = [
        SearchProviderPricingItem(
            provider_id=spec.provider_id,
            cost_per_query_usd=float(spec.cost_per_query_usd),
            requires_api_key=bool(spec.requires_api_key),
            notes=spec.notes,
        )
        for spec in pricing.search_providers.values()
    ]
    currency: Literal["USD"] = "USD"
    return ModelsResponse(
        pricing_version=pricing.pricing_version,
        currency=currency,
        default_cloud_model=pricing.default_cloud_model,
        llm_models=llm_models,
        search_providers=search_providers,
    )


def resolve_search_pricing_key(provider_id: str, search_depth: str = "basic") -> str:
    """Map provider + depth onto the canonical key in ``pricing_v1.json``."""
    cleaned = provider_id.strip().lower()
    if cleaned == "tavily":
        return "tavily_advanced" if search_depth == "advanced" else "tavily_basic"
    return cleaned


def _valid_non_negative_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _valid_non_negative_cost(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) and numeric >= 0.0 else None


@dataclass(frozen=True, slots=True)
class LlmUsageInput:
    """Raw usage record from one LLM call (synthesis or optional planner)."""

    model_id: str
    provider: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    upstream_cost_usd: float | None = None
    prompt_text: str = ""
    completion_text: str = ""
    upstream_estimated: bool = False


class UsageAccountant:
    """Deterministic LLM + search cost accountant backed by ``pricing_v1.json``."""

    def __init__(self, pricing: PricingArtifact) -> None:
        self._pricing = pricing
        self._estimator = CostLatencyEstimator(pricing)

    @property
    def pricing(self) -> PricingArtifact:
        return self._pricing

    @property
    def estimator(self) -> CostLatencyEstimator:
        return self._estimator

    def resolve_pricing_model_id(self, model_id: str, provider: str) -> tuple[str, bool]:
        """Return ``(resolved_model_id, is_free_tier)`` for pricing table lookup."""
        cleaned_model = model_id.strip()
        cleaned_provider = provider.strip().lower()

        if cleaned_model in self._pricing.llm_models:
            return cleaned_model, False

        if cleaned_provider in _LOCAL_PROVIDERS or cleaned_model.startswith("local/"):
            return "local/on-device", True

        if cleaned_model.endswith(":free"):
            return cleaned_model, True

        base_model = cleaned_model
        for suffix in _OPENROUTER_VARIANT_SUFFIXES:
            if base_model.endswith(suffix):
                base_model = base_model[: -len(suffix)]
                if base_model in self._pricing.llm_models:
                    return base_model, False
                break

        # Unique bare-model suffix match (e.g. "gpt-4o-mini" -> "openai/gpt-4o-mini")
        suffix_target = f"/{base_model}"
        matches = [key for key in self._pricing.llm_models if key.endswith(suffix_target)]
        if len(matches) == 1:
            return matches[0], False

        return base_model, False

    def compute_usage(
        self,
        *,
        llm_calls: Sequence[LlmUsageInput],
        search_provider_counts: Mapping[str, int],
    ) -> UsageMetrics:
        total_prompt = 0
        total_completion = 0
        total_tokens = 0
        llm_cost_total = 0.0
        any_estimated = False

        for call in llm_calls:
            p_raw = _valid_non_negative_int(call.prompt_tokens)
            c_raw = _valid_non_negative_int(call.completion_tokens)
            t_raw = _valid_non_negative_int(call.total_tokens)

            estimated_this_call = bool(call.upstream_estimated)
            if p_raw is None or (p_raw == 0 and call.prompt_text.strip()):
                p_tok = estimate_tokens(call.prompt_text) if call.prompt_text.strip() else 0
                estimated_this_call = True
            else:
                p_tok = p_raw

            if c_raw is None or (c_raw == 0 and call.completion_text.strip()):
                c_tok = estimate_tokens(call.completion_text) if call.completion_text.strip() else 0
                estimated_this_call = True
            else:
                c_tok = c_raw

            call_total = t_raw if (t_raw is not None and t_raw >= p_tok + c_tok) else (p_tok + c_tok)

            if estimated_this_call:
                any_estimated = True

            total_prompt += p_tok
            total_completion += c_tok
            total_tokens += call_total

            # Explicitly honor upstream cost including 0.0 (NEVER truthiness check!)
            valid_upstream_cost = _valid_non_negative_cost(call.upstream_cost_usd)
            if valid_upstream_cost is not None:
                llm_cost_total += valid_upstream_cost
            else:
                resolved_model, is_free = self.resolve_pricing_model_id(
                    call.model_id, call.provider
                )
                if is_free:
                    llm_cost_total += 0.0
                else:
                    llm_cost_total += self._estimator.compute_llm_cost_usd(
                        resolved_model, p_tok, c_tok
                    )

        search_queries_count = 0
        search_cost_total = 0.0
        for provider_key, raw_count in search_provider_counts.items():
            count = max(0, int(raw_count))
            if count <= 0:
                continue
            search_queries_count += count
            resolved_provider_key = resolve_search_pricing_key(provider_key)
            search_cost_total += self._estimator.compute_search_cost_usd(
                resolved_provider_key, count
            )

        llm_cost_usd = round(max(0.0, llm_cost_total), 10)
        search_cost_usd = round(max(0.0, search_cost_total), 10)
        total_cost_usd = round(llm_cost_usd + search_cost_usd, 10)

        return UsageMetrics(
            prompt_tokens=total_prompt,
            completion_tokens=total_completion,
            total_tokens=total_tokens,
            search_queries_count=search_queries_count,
            llm_cost_usd=llm_cost_usd,
            search_cost_usd=search_cost_usd,
            total_cost_usd=total_cost_usd,
            usage_estimated=any_estimated,
        )


class StageTimer:
    """Monotonic ``time.perf_counter()`` tracker producing valid ``TimingMetrics``."""

    def __init__(self) -> None:
        self._start = time.perf_counter()
        self.plan_ms: float = 0.0
        self.search_ms: float = 0.0
        self.fetch_ms: float = 0.0
        self.llm_ttft_ms: float | None = None
        self.e2e_ttft_ms: float | None = None

    def elapsed_ms(self) -> float:
        return round(max(0.0, (time.perf_counter() - self._start) * 1000.0), 3)

    def set_llm_ttft(self, llm_ttft_ms: float | None) -> None:
        """Record first-token LLM latency once if finite and non-negative."""
        if llm_ttft_ms is None or self.llm_ttft_ms is not None or isinstance(llm_ttft_ms, bool):
            return
        numeric = float(llm_ttft_ms)
        if math.isfinite(numeric):
            self.llm_ttft_ms = max(0.0, numeric)

    def mark_first_token(self, llm_ttft_ms: float | None = None) -> None:
        if self.e2e_ttft_ms is None:
            self.e2e_ttft_ms = max(0.0, (time.perf_counter() - self._start) * 1000.0)
        self.set_llm_ttft(llm_ttft_ms)

    def finish(self) -> TimingMetrics:
        total = max(0.0, (time.perf_counter() - self._start) * 1000.0)
        e2e_ttft = min(self.e2e_ttft_ms if self.e2e_ttft_ms is not None else total, total)
        raw_llm_ttft = self.llm_ttft_ms if self.llm_ttft_ms is not None else e2e_ttft
        llm_ttft = min(raw_llm_ttft, e2e_ttft)
        return TimingMetrics(
            plan_ms=round(max(0.0, self.plan_ms), 3),
            search_ms=round(max(0.0, self.search_ms), 3),
            fetch_ms=round(max(0.0, self.fetch_ms), 3),
            llm_ttft_ms=round(max(0.0, llm_ttft), 3),
            e2e_ttft_ms=round(max(0.0, e2e_ttft), 3),
            total_ms=round(total, 3),
        )
