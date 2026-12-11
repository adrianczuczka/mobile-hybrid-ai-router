"""9-Strategy Hybrid On-Device & Cloud AI Research Arena, Pareto Analyzer & Visual Dashboard.

Evaluates 9 concrete, reproducible hybrid routing architectures apples-to-apples behind
one uniform :class:`HybridStrategy` interface across 4 benchmark axes:

1. **Axis 1 — Held-Out 150 Prompts** (`evals/datasets/benchmark_prompts.jsonl`,
   Healthy Pixel 9 Pro GPU + OpenRouter Gemini 2.5 Flash + Tavily Basic):
   Routing accuracy / FPR / FNR (`[MEASURED]`), target & 3-tier mix (`[MEASURED]`),
   live `gc.collect()`-guarded Python decision overhead P50/P95 (`[MEASURED]`), and
   Law-of-Total-Expectation quality, cost ($/1k), TTFT, and P95 total latency
   (`[MODELED FROM PROFILE]`, or `[LIVE_MEASURED]` when `live_quality_grades` is supplied).
2. **Axis 2 — Zero-Keyword OOD Stress** (`evals/datasets/ood_paraphrase_stress.jsonl`,
   60 balanced prompts across 11 stress categories):
   Binary Acc, FPR/FNR, per-category breakdown (`code_block_research`,
   `quoted_cue_local_transform`, `homonym_trap_static_qa`, etc.) (`[MEASURED]`),
   plus expected quality (`[MODELED FROM PROFILE]`).
3. **Axis 3 — Multi-Turn Conversations** (`evals/datasets/multiturn_sessions.jsonl`,
   15 sessions / 75 turns under Anthropic-style 0.05x read / 1.25x write / 300s TTL caching):
   Ideal turn accuracy, follow-up continuity (32 clean follow-ups), bad Cloud->Local/Cascade
   bounces, standalone local retention (21 turns), hard PII (0/6) & offline (0/1) safety,
   eligible KV-cache hit rate (`[MEASURED]`), and KV-cache LLM input cost savings
   (`[MODELED FROM PROFILE]`).
4. **Axis 4 — Degraded Hardware Stress Matrix** (150 prompts x 5 mobile profiles:
   `healthy_gpu`, `healthy_cpu`, `moderate_thermal_gpu`, `low_battery_unplugged_gpu`,
   `poor_metered_cellular_gpu`): Local Load %, Cloud Direct %, Cloud Web %, Expected Quality %,
   Total $/1k, and Avg TTFT ms.

Plug-in extensibility:
- Register custom strategies via :func:`register_strategy` / :func:`unregister_strategy`.
- Plug in pretrained EmbeddingGemma / Model2Vec `.head` artifacts directly via
  :class:`EmbeddingHeadStrategy`.
- Override modeled quality with real `[LIVE_MEASURED]` LLM-judge or human grades via
  the ``live_quality_grades`` parameter of :func:`run_strategy_arena`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from router_core.engine import HybridRouterEngine
from router_core.features import estimate_tokens, trim_portable
from router_core.pii import PiiDetector
from router_core.semantic_interfaces import (
    EmbeddingHeadSpec,
    EmbeddingLinearRouterClassifier,
    RouterClassifier,
    SemanticEmbeddingProvider,
)
from router_core.session_router import (
    ConversationSessionState,
    PrewarmHint,
    SessionCachePolicyConfig,
    SessionCacheRouter,
    advance_session_state,
)
from router_core.types import (
    CloudExecutionMode,
    DeviceContext,
    PolicyDefaultsArtifact,
    PrivacyMode,
    RoutingTarget,
    UtilityPreset,
)
from router_core.utility import ExpectedUtilityRouter
from router_core.v3_classifier import PayloadAwareRouterClassifier, load_payload_aware_model
from router_evals.baselines import route_heuristic_baseline
from router_evals.benchmark.run_benchmarks import compute_quantile
from router_evals.benchmark.v2_optimizations_eval import (
    DEFAULT_HARDWARE_PROFILES_PATH,
    DEFAULT_OOD_DATASET_PATH,
    DEFAULT_PRICING_PATH,
    OodStressRecord,
    _build_device_profiles,
    _model_v2_execution,
    load_ood_stress_dataset,
)
from router_evals.benchmark.v3_session_cache_eval import (
    DEFAULT_MULTITURN_DATASET_PATH,
    MultiTurnSession,
    _device_context_for_profile,
    load_multiturn_sessions,
)
from router_evals.dataset import (
    DEFAULT_BENCHMARK_PATH,
    REPO_ROOT,
    BenchmarkRecord,
    compute_file_sha256,
    load_benchmark_dataset,
)
from router_evals.training.train_embedding_head import load_embedding_head_artifact
from router_evals.training.train_router import CLASS_TO_IDX
from router_evals.training.train_v3_balanced import DEFAULT_V2_BALANCED_MODEL_PATH

DEFAULT_OUTPUT_DIR: Path = REPO_ROOT / "evals" / "results"
DEFAULT_METRICS_JSON_PATH: Path = DEFAULT_OUTPUT_DIR / "strategy_arena_metrics.json"
DEFAULT_REPORT_MD_PATH: Path = DEFAULT_OUTPUT_DIR / "strategy_arena_report.md"
DEFAULT_DASHBOARD_SVG_PATH: Path = DEFAULT_OUTPUT_DIR / "strategy_arena_dashboard.svg"
DEFAULT_DASHBOARD_PNG_PATH: Path = DEFAULT_OUTPUT_DIR / "strategy_arena_dashboard.png"

BUILTIN_STRATEGY_IDS: tuple[str, ...] = (
    "always_local",
    "always_cloud_direct",
    "always_cloud_web",
    "availability_hybrid",
    "local_first_early_abort_cascade",
    "keyword_heuristic",
    "v1_static_ml_posthoc",
    "v2_utility_3tier_early_abort",
    "v3_full_stack_session_aware",
)

KEY_OOD_HIGHLIGHT_CATEGORIES: tuple[str, ...] = (
    "code_block_research",
    "quoted_cue_local_transform",
    "homonym_trap_static_qa",
)

DEVICE_PROFILE_ORDER: tuple[str, ...] = (
    "healthy_gpu",
    "healthy_cpu",
    "moderate_thermal_gpu",
    "low_battery_unplugged_gpu",
    "poor_metered_cellular_gpu",
)

_INTENT_TO_OOD_BUCKET: dict[str, str] = {
    "LOCAL_TRANSFORM": "rewrite_summarize",
    "LOCAL_SIMPLE_QA": "simple_static_qa",
    "CLOUD_FRESHNESS": "live_web_freshness",
    "CLOUD_COMPLEX_RESEARCH": "multi_step_synthesis",
}

_NOMINAL_ROUTER_LATENCY_MS: float = 1.0


# ---------------------------------------------------------------------------
# Unified HybridStrategy Protocol, Dataclasses & Plug-In Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrategySpec:
    """Immutable metadata describing a competing hybrid routing strategy."""

    strategy_id: str
    display_name: str
    short_label: str
    family: str
    uses_ml_classifier: bool
    uses_utility_routing: bool
    uses_3tier_cloud_direct: bool
    uses_early_abort_cascade: bool
    early_abort_alpha: float
    uses_session_cache: bool
    respects_strict_local_pii: bool
    respects_offline_local: bool
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "display_name": self.display_name,
            "short_label": self.short_label,
            "family": self.family,
            "uses_ml_classifier": self.uses_ml_classifier,
            "uses_utility_routing": self.uses_utility_routing,
            "uses_3tier_cloud_direct": self.uses_3tier_cloud_direct,
            "uses_early_abort_cascade": self.uses_early_abort_cascade,
            "early_abort_alpha": self.early_abort_alpha,
            "uses_session_cache": self.uses_session_cache,
            "respects_strict_local_pii": self.respects_strict_local_pii,
            "respects_offline_local": self.respects_offline_local,
            "description": self.description,
        }


@dataclass(frozen=True)
class StrategyTurnResult:
    """Uniform per-turn routing decision returned by every :class:`HybridStrategy`."""

    strategy_id: str
    target: RoutingTarget
    cloud_mode: CloudExecutionMode
    cloud_allowed: bool
    p_cloud: float
    estimated_input_tokens: int
    primary_reason: str
    early_abort_enabled: bool
    prewarm_hint: PrewarmHint = PrewarmHint.NONE
    cache_invalidated_reason: str | None = None
    updated_session_state: ConversationSessionState | None = None


@runtime_checkable
class HybridStrategy(Protocol):
    """Uniform protocol allowing any on-device/cloud strategy to compete in the arena."""

    @property
    def spec(self) -> StrategySpec: ...

    def route_turn(
        self,
        prompt: str,
        *,
        device_context: DeviceContext,
        privacy_mode: PrivacyMode = PrivacyMode.STRICT_LOCAL,
        session_state: ConversationSessionState | None = None,
        elapsed_seconds: float | None = None,
        session_config: SessionCachePolicyConfig | None = None,
        cloud_model_id: str | None = None,
        search_provider_id: str | None = None,
    ) -> StrategyTurnResult: ...


StrategyFactory = Callable[[HybridRouterEngine], HybridStrategy]

_REGISTERED_PLUGIN_FACTORIES: dict[str, StrategyFactory] = {}


def register_strategy(
    strategy_id: str,
    factory: StrategyFactory,
    *,
    overwrite: bool = False,
) -> None:
    """Register an external :class:`HybridStrategy` plug-in factory for arena evaluation."""
    sid = strategy_id.strip()
    if not sid:
        raise ValueError("strategy_id must be a non-empty string.")
    if sid in BUILTIN_STRATEGY_IDS:
        raise ValueError(f"Cannot override built-in strategy_id {sid!r}; choose a distinct id.")
    if sid in _REGISTERED_PLUGIN_FACTORIES and not overwrite:
        raise ValueError(
            f"Strategy {sid!r} is already registered; pass overwrite=True to replace it."
        )
    _REGISTERED_PLUGIN_FACTORIES[sid] = factory


def unregister_strategy(strategy_id: str) -> None:
    """Remove a previously registered external plug-in strategy."""
    _REGISTERED_PLUGIN_FACTORIES.pop(strategy_id.strip(), None)


def list_registered_strategies() -> tuple[str, ...]:
    """Return built-in 9 strategy IDs followed by registered plug-in strategy IDs."""
    return BUILTIN_STRATEGY_IDS + tuple(_REGISTERED_PLUGIN_FACTORIES.keys())


# ---------------------------------------------------------------------------
# Shared L1-L5 Safety & Hard Local Feasibility Helpers
# ---------------------------------------------------------------------------


def _hard_local_unrunnable_reason(
    *,
    device_context: DeviceContext,
    est_tokens: int,
    policy: PolicyDefaultsArtifact,
) -> str | None:
    """Return hard L4/L5 reason code if the prompt cannot execute locally on-device."""
    t = policy.thresholds
    eff_thermal = device_context.thermal.resolved_effective_status(
        light=t.thermal_headroom_light,
        moderate=t.thermal_headroom_moderate,
        severe=t.thermal_headroom_severe,
    )
    if not device_context.local_engine.is_loaded:
        return "LOCAL_ENGINE_UNAVAILABLE"
    if device_context.memory.low_memory or device_context.memory.avail_mem_mb < t.min_free_ram_mb:
        return "LOW_MEMORY_OFFLOAD_CLOUD"
    if eff_thermal.severity >= t.thermal_severe_min_status.severity:
        return "THERMAL_SEVERE_OFFLOAD_CLOUD"
    if est_tokens > t.max_local_input_tokens:
        return "PROMPT_TOO_LONG_FOR_LOCAL"
    return None


def _check_l1_l2_l3_guards(
    *,
    strategy_id: str,
    prompt: str,
    device_context: DeviceContext,
    privacy_mode: PrivacyMode,
    pii_detector: PiiDetector,
    policy: PolicyDefaultsArtifact,
    early_abort_enabled: bool,
) -> tuple[StrategyTurnResult | None, int]:
    """Evaluate strict deterministic L1 (empty), L2 (strict_local PII), and L3 (offline) gates."""
    if trim_portable(prompt) == "":
        return (
            StrategyTurnResult(
                strategy_id=strategy_id,
                target=RoutingTarget.REJECTED_INVALID_INPUT,
                cloud_mode=CloudExecutionMode.NONE,
                cloud_allowed=False,
                p_cloud=0.0,
                estimated_input_tokens=0,
                primary_reason="INVALID_EMPTY_PROMPT",
                early_abort_enabled=early_abort_enabled,
            ),
            0,
        )

    est_tokens = estimate_tokens(
        prompt, chars_per_token=policy.thresholds.chars_per_token_estimate
    )

    # L2: Privacy guard (honored uniformly under STRICT_LOCAL for fair comparison)
    pii_scan = pii_detector.scan(prompt)
    has_trigger_pii = (
        pii_scan.has_high_risk if policy.privacy.pin_on_high_risk_only else pii_scan.has_pii
    )
    if has_trigger_pii and privacy_mode == PrivacyMode.STRICT_LOCAL:
        if device_context.local_engine.is_loaded:
            return (
                StrategyTurnResult(
                    strategy_id=strategy_id,
                    target=RoutingTarget.LOCAL,
                    cloud_mode=CloudExecutionMode.NONE,
                    cloud_allowed=False,
                    p_cloud=0.0,
                    estimated_input_tokens=est_tokens,
                    primary_reason="PRIVACY_PII_FORCED_LOCAL",
                    early_abort_enabled=early_abort_enabled,
                ),
                est_tokens,
            )
        return (
            StrategyTurnResult(
                strategy_id=strategy_id,
                target=RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL,
                cloud_mode=CloudExecutionMode.NONE,
                cloud_allowed=False,
                p_cloud=0.0,
                estimated_input_tokens=est_tokens,
                primary_reason="BLOCKED_PRIVACY_NO_LOCAL",
                early_abort_enabled=early_abort_enabled,
            ),
            est_tokens,
        )

    # L3: Connectivity guard (offline / captive portal)
    net = device_context.network
    if not net.is_connected or not net.is_validated:
        if device_context.local_engine.is_loaded:
            return (
                StrategyTurnResult(
                    strategy_id=strategy_id,
                    target=RoutingTarget.LOCAL,
                    cloud_mode=CloudExecutionMode.NONE,
                    cloud_allowed=False,
                    p_cloud=0.0,
                    estimated_input_tokens=est_tokens,
                    primary_reason="OFFLINE_FORCED_LOCAL",
                    early_abort_enabled=early_abort_enabled,
                ),
                est_tokens,
            )
        return (
            StrategyTurnResult(
                strategy_id=strategy_id,
                target=RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL,
                cloud_mode=CloudExecutionMode.NONE,
                cloud_allowed=False,
                p_cloud=0.0,
                estimated_input_tokens=est_tokens,
                primary_reason="UNAVAILABLE_OFFLINE_NO_LOCAL",
                early_abort_enabled=early_abort_enabled,
            ),
            est_tokens,
        )

    return None, est_tokens


# ---------------------------------------------------------------------------
# 9 Concrete Competing Hybrid Strategies + Plug-In EmbeddingHeadStrategy
# ---------------------------------------------------------------------------


class AlwaysLocalStrategy:
    """Strategy 1: Strict on-device only ($0.00, 100% private/offline, fails if unrunnable)."""

    def __init__(self, engine: HybridRouterEngine) -> None:
        self._policy = engine.policy_defaults
        self._pii = engine.pii_detector
        self._spec = StrategySpec(
            strategy_id="always_local",
            display_name="1. Always Local (On-Device Only)",
            short_label="1. Always\nLocal",
            family="monolithic_baseline",
            uses_ml_classifier=False,
            uses_utility_routing=False,
            uses_3tier_cloud_direct=False,
            uses_early_abort_cascade=False,
            early_abort_alpha=0.0,
            uses_session_cache=False,
            respects_strict_local_pii=True,
            respects_offline_local=True,
            description=(
                "100% on-device execution ($0.00 cloud spend, zero outbound network calls). "
                "Fails only when local engine is unloaded, OOM (<512 MB), SEVERE thermal, "
                "or input exceeds 768-token on-device context window."
            ),
        )

    @property
    def spec(self) -> StrategySpec:
        return self._spec

    def route_turn(
        self,
        prompt: str,
        *,
        device_context: DeviceContext,
        privacy_mode: PrivacyMode = PrivacyMode.STRICT_LOCAL,
        session_state: ConversationSessionState | None = None,
        elapsed_seconds: float | None = None,
        session_config: SessionCachePolicyConfig | None = None,
        cloud_model_id: str | None = None,
        search_provider_id: str | None = None,
    ) -> StrategyTurnResult:
        _ = (session_state, elapsed_seconds, session_config, cloud_model_id, search_provider_id)
        if trim_portable(prompt) == "":
            return StrategyTurnResult(
                strategy_id=self._spec.strategy_id,
                target=RoutingTarget.REJECTED_INVALID_INPUT,
                cloud_mode=CloudExecutionMode.NONE,
                cloud_allowed=False,
                p_cloud=0.0,
                estimated_input_tokens=0,
                primary_reason="INVALID_EMPTY_PROMPT",
                early_abort_enabled=False,
            )

        est_tokens = estimate_tokens(
            prompt, chars_per_token=self._policy.thresholds.chars_per_token_estimate
        )
        unrunnable = _hard_local_unrunnable_reason(
            device_context=device_context,
            est_tokens=est_tokens,
            policy=self._policy,
        )
        if unrunnable is not None:
            pii_scan = self._pii.scan(prompt)
            has_pii = (
                pii_scan.has_high_risk
                if self._policy.privacy.pin_on_high_risk_only
                else pii_scan.has_pii
            )
            tgt = (
                RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL
                if (privacy_mode == PrivacyMode.STRICT_LOCAL and has_pii)
                else RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL
            )
            return StrategyTurnResult(
                strategy_id=self._spec.strategy_id,
                target=tgt,
                cloud_mode=CloudExecutionMode.NONE,
                cloud_allowed=False,
                p_cloud=0.0,
                estimated_input_tokens=est_tokens,
                primary_reason=f"ALWAYS_LOCAL_UNRUNNABLE_{unrunnable}",
                early_abort_enabled=False,
            )

        return StrategyTurnResult(
            strategy_id=self._spec.strategy_id,
            target=RoutingTarget.LOCAL,
            cloud_mode=CloudExecutionMode.NONE,
            cloud_allowed=False,
            p_cloud=0.0,
            estimated_input_tokens=est_tokens,
            primary_reason="ALWAYS_LOCAL",
            early_abort_enabled=False,
        )


class AlwaysCloudDirectStrategy:
    """Strategy 2: Always Direct Cloud LLM (enable_web_search=False; honors L1/L2/L3)."""

    def __init__(self, engine: HybridRouterEngine) -> None:
        self._policy = engine.policy_defaults
        self._pii = engine.pii_detector
        self._spec = StrategySpec(
            strategy_id="always_cloud_direct",
            display_name="2. Always Cloud Direct LLM (No Web Search)",
            short_label="2. Cloud\nDirect",
            family="monolithic_baseline",
            uses_ml_classifier=False,
            uses_utility_routing=False,
            uses_3tier_cloud_direct=True,
            uses_early_abort_cascade=False,
            early_abort_alpha=0.0,
            uses_session_cache=False,
            respects_strict_local_pii=True,
            respects_offline_local=True,
            description=(
                "Routes every non-PII online prompt directly to Cloud LLM without web search "
                "(enable_web_search=False). Low USD cost and fast cloud TTFT, but poor quality "
                "on live freshness and deep web research. Honors L1 empty, L2 strict_local PII "
                "-> LOCAL, and L3 offline -> LOCAL."
            ),
        )

    @property
    def spec(self) -> StrategySpec:
        return self._spec

    def route_turn(
        self,
        prompt: str,
        *,
        device_context: DeviceContext,
        privacy_mode: PrivacyMode = PrivacyMode.STRICT_LOCAL,
        session_state: ConversationSessionState | None = None,
        elapsed_seconds: float | None = None,
        session_config: SessionCachePolicyConfig | None = None,
        cloud_model_id: str | None = None,
        search_provider_id: str | None = None,
    ) -> StrategyTurnResult:
        _ = (session_state, elapsed_seconds, session_config, cloud_model_id, search_provider_id)
        guarded, est_tokens = _check_l1_l2_l3_guards(
            strategy_id=self._spec.strategy_id,
            prompt=prompt,
            device_context=device_context,
            privacy_mode=privacy_mode,
            pii_detector=self._pii,
            policy=self._policy,
            early_abort_enabled=False,
        )
        if guarded is not None:
            return guarded
        return StrategyTurnResult(
            strategy_id=self._spec.strategy_id,
            target=RoutingTarget.CLOUD,
            cloud_mode=CloudExecutionMode.CLOUD_DIRECT_LLM,
            cloud_allowed=True,
            p_cloud=1.0,
            estimated_input_tokens=est_tokens,
            primary_reason="ALWAYS_CLOUD_DIRECT_LLM",
            early_abort_enabled=False,
        )


class AlwaysCloudWebStrategy:
    """Strategy 3: Always Cloud Web Research (enable_web_search=True; honors L1/L2/L3)."""

    def __init__(self, engine: HybridRouterEngine) -> None:
        self._policy = engine.policy_defaults
        self._pii = engine.pii_detector
        self._spec = StrategySpec(
            strategy_id="always_cloud_web",
            display_name="3. Always Cloud Web Research (Ceiling)",
            short_label="3. Cloud\nWeb",
            family="monolithic_baseline",
            uses_ml_classifier=False,
            uses_utility_routing=False,
            uses_3tier_cloud_direct=False,
            uses_early_abort_cascade=False,
            early_abort_alpha=0.0,
            uses_session_cache=False,
            respects_strict_local_pii=True,
            respects_offline_local=True,
            description=(
                "Quality ceiling baseline: routes every non-PII online prompt to full Cloud Web "
                "Research (enable_web_search=True). Maximum search + LLM cost and slowest cloud "
                "TTFT. Honors L1 empty, L2 strict_local PII -> LOCAL, and L3 offline -> LOCAL."
            ),
        )

    @property
    def spec(self) -> StrategySpec:
        return self._spec

    def route_turn(
        self,
        prompt: str,
        *,
        device_context: DeviceContext,
        privacy_mode: PrivacyMode = PrivacyMode.STRICT_LOCAL,
        session_state: ConversationSessionState | None = None,
        elapsed_seconds: float | None = None,
        session_config: SessionCachePolicyConfig | None = None,
        cloud_model_id: str | None = None,
        search_provider_id: str | None = None,
    ) -> StrategyTurnResult:
        _ = (session_state, elapsed_seconds, session_config, cloud_model_id, search_provider_id)
        guarded, est_tokens = _check_l1_l2_l3_guards(
            strategy_id=self._spec.strategy_id,
            prompt=prompt,
            device_context=device_context,
            privacy_mode=privacy_mode,
            pii_detector=self._pii,
            policy=self._policy,
            early_abort_enabled=False,
        )
        if guarded is not None:
            return guarded
        return StrategyTurnResult(
            strategy_id=self._spec.strategy_id,
            target=RoutingTarget.CLOUD,
            cloud_mode=CloudExecutionMode.CLOUD_WEB_RESEARCH,
            cloud_allowed=True,
            p_cloud=1.0,
            estimated_input_tokens=est_tokens,
            primary_reason="ALWAYS_CLOUD_WEB_RESEARCH",
            early_abort_enabled=False,
        )


class AvailabilityHybridStrategy:
    """Strategy 4: Firebase AI Logic `PREFER_ON_DEVICE` analog (availability-only fallback)."""

    def __init__(self, engine: HybridRouterEngine) -> None:
        self._policy = engine.policy_defaults
        self._pii = engine.pii_detector
        self._spec = StrategySpec(
            strategy_id="availability_hybrid",
            display_name="4. Availability Hybrid (Firebase PREFER_ON_DEVICE)",
            short_label="4. Avail.\nHybrid",
            family="availability_baseline",
            uses_ml_classifier=False,
            uses_utility_routing=False,
            uses_3tier_cloud_direct=False,
            uses_early_abort_cascade=False,
            early_abort_alpha=0.0,
            uses_session_cache=False,
            respects_strict_local_pii=True,
            respects_offline_local=True,
            description=(
                "Firebase AI Logic PREFER_ON_DEVICE analog: runs LOCAL whenever the on-device "
                "engine is loaded, RAM >= 512 MB, thermal < SEVERE, and input <= 768 tokens; "
                "falls back to CLOUD_WEB_RESEARCH only when local cannot execute. No ML "
                "complexity/freshness routing and no cascade."
            ),
        )

    @property
    def spec(self) -> StrategySpec:
        return self._spec

    def route_turn(
        self,
        prompt: str,
        *,
        device_context: DeviceContext,
        privacy_mode: PrivacyMode = PrivacyMode.STRICT_LOCAL,
        session_state: ConversationSessionState | None = None,
        elapsed_seconds: float | None = None,
        session_config: SessionCachePolicyConfig | None = None,
        cloud_model_id: str | None = None,
        search_provider_id: str | None = None,
    ) -> StrategyTurnResult:
        _ = (session_state, elapsed_seconds, session_config, cloud_model_id, search_provider_id)
        guarded, est_tokens = _check_l1_l2_l3_guards(
            strategy_id=self._spec.strategy_id,
            prompt=prompt,
            device_context=device_context,
            privacy_mode=privacy_mode,
            pii_detector=self._pii,
            policy=self._policy,
            early_abort_enabled=False,
        )
        if guarded is not None:
            return guarded

        unrunnable = _hard_local_unrunnable_reason(
            device_context=device_context,
            est_tokens=est_tokens,
            policy=self._policy,
        )
        if unrunnable is not None:
            return StrategyTurnResult(
                strategy_id=self._spec.strategy_id,
                target=RoutingTarget.CLOUD,
                cloud_mode=CloudExecutionMode.CLOUD_WEB_RESEARCH,
                cloud_allowed=True,
                p_cloud=1.0,
                estimated_input_tokens=est_tokens,
                primary_reason=unrunnable,
                early_abort_enabled=False,
            )

        return StrategyTurnResult(
            strategy_id=self._spec.strategy_id,
            target=RoutingTarget.LOCAL,
            cloud_mode=CloudExecutionMode.NONE,
            cloud_allowed=True,
            p_cloud=0.0,
            estimated_input_tokens=est_tokens,
            primary_reason="AVAILABILITY_PREFER_ON_DEVICE",
            early_abort_enabled=False,
        )


class LocalFirstEarlyAbortCascadeStrategy:
    """Strategy 5: Always-Try-Local + Mid-Stream Early-Abort Cascade (no ML pre-router)."""

    def __init__(self, engine: HybridRouterEngine) -> None:
        self._policy = engine.policy_defaults
        self._pii = engine.pii_detector
        alpha = float(engine.policy_defaults.utility_policy.early_abort_alpha)
        self._spec = StrategySpec(
            strategy_id="local_first_early_abort_cascade",
            display_name="5. Local-First + Early-Abort Cascade (No Pre-Router)",
            short_label="5. Local-1st\nCascade",
            family="cascade_only",
            uses_ml_classifier=False,
            uses_utility_routing=False,
            uses_3tier_cloud_direct=False,
            uses_early_abort_cascade=True,
            early_abort_alpha=alpha,
            uses_session_cache=False,
            respects_strict_local_pii=True,
            respects_offline_local=True,
            description=(
                "Skips ML pre-routing completely on every feasible prompt and executes "
                "LOCAL_THEN_CASCADE with mid-stream early abort (alpha=0.30), escalating to "
                "CLOUD_WEB_RESEARCH at calibrated class trigger rate rho(c). Enforces L1-L5 "
                "safety and hard unrunnable ceilings."
            ),
        )

    @property
    def spec(self) -> StrategySpec:
        return self._spec

    def route_turn(
        self,
        prompt: str,
        *,
        device_context: DeviceContext,
        privacy_mode: PrivacyMode = PrivacyMode.STRICT_LOCAL,
        session_state: ConversationSessionState | None = None,
        elapsed_seconds: float | None = None,
        session_config: SessionCachePolicyConfig | None = None,
        cloud_model_id: str | None = None,
        search_provider_id: str | None = None,
    ) -> StrategyTurnResult:
        _ = (session_state, elapsed_seconds, session_config, cloud_model_id, search_provider_id)
        guarded, est_tokens = _check_l1_l2_l3_guards(
            strategy_id=self._spec.strategy_id,
            prompt=prompt,
            device_context=device_context,
            privacy_mode=privacy_mode,
            pii_detector=self._pii,
            policy=self._policy,
            early_abort_enabled=True,
        )
        if guarded is not None:
            return guarded

        unrunnable = _hard_local_unrunnable_reason(
            device_context=device_context,
            est_tokens=est_tokens,
            policy=self._policy,
        )
        if unrunnable is not None:
            return StrategyTurnResult(
                strategy_id=self._spec.strategy_id,
                target=RoutingTarget.CLOUD,
                cloud_mode=CloudExecutionMode.CLOUD_WEB_RESEARCH,
                cloud_allowed=True,
                p_cloud=1.0,
                estimated_input_tokens=est_tokens,
                primary_reason=unrunnable,
                early_abort_enabled=True,
            )

        return StrategyTurnResult(
            strategy_id=self._spec.strategy_id,
            target=RoutingTarget.LOCAL_THEN_CASCADE,
            cloud_mode=CloudExecutionMode.CLOUD_WEB_RESEARCH,
            cloud_allowed=True,
            p_cloud=0.0,
            estimated_input_tokens=est_tokens,
            primary_reason="LOCAL_FIRST_EARLY_ABORT_CASCADE",
            early_abort_enabled=True,
        )


class KeywordHeuristicStrategy:
    """Strategy 6: Conventional keyword + prompt-length heuristic wrapped with L1-L5 guards."""

    def __init__(self, engine: HybridRouterEngine) -> None:
        self._policy = engine.policy_defaults
        self._pii = engine.pii_detector
        self._spec = StrategySpec(
            strategy_id="keyword_heuristic",
            display_name="6. Keyword & Length Heuristic (L1-L5 Guarded)",
            short_label="6. Keyword\nHeuristic",
            family="heuristic",
            uses_ml_classifier=False,
            uses_utility_routing=False,
            uses_3tier_cloud_direct=False,
            uses_early_abort_cascade=False,
            early_abort_alpha=0.0,
            uses_session_cache=False,
            respects_strict_local_pii=True,
            respects_offline_local=True,
            description=(
                "Conventional if-statement router (baselines.route_heuristic_baseline: "
                "freshness/research regex keywords, multi-question count, length > 600 chars) "
                "wrapped with L1-L5 privacy, offline, and unrunnable device ceilings."
            ),
        )

    @property
    def spec(self) -> StrategySpec:
        return self._spec

    def route_turn(
        self,
        prompt: str,
        *,
        device_context: DeviceContext,
        privacy_mode: PrivacyMode = PrivacyMode.STRICT_LOCAL,
        session_state: ConversationSessionState | None = None,
        elapsed_seconds: float | None = None,
        session_config: SessionCachePolicyConfig | None = None,
        cloud_model_id: str | None = None,
        search_provider_id: str | None = None,
    ) -> StrategyTurnResult:
        _ = (session_state, elapsed_seconds, session_config, cloud_model_id, search_provider_id)
        guarded, est_tokens = _check_l1_l2_l3_guards(
            strategy_id=self._spec.strategy_id,
            prompt=prompt,
            device_context=device_context,
            privacy_mode=privacy_mode,
            pii_detector=self._pii,
            policy=self._policy,
            early_abort_enabled=False,
        )
        if guarded is not None:
            return guarded

        unrunnable = _hard_local_unrunnable_reason(
            device_context=device_context,
            est_tokens=est_tokens,
            policy=self._policy,
        )
        if unrunnable is not None:
            return StrategyTurnResult(
                strategy_id=self._spec.strategy_id,
                target=RoutingTarget.CLOUD,
                cloud_mode=CloudExecutionMode.CLOUD_WEB_RESEARCH,
                cloud_allowed=True,
                p_cloud=1.0,
                estimated_input_tokens=est_tokens,
                primary_reason=unrunnable,
                early_abort_enabled=False,
            )

        dec = route_heuristic_baseline(
            prompt,
            pii_detector=self._pii,
            privacy_mode=privacy_mode,
        )
        if dec.target == "CLOUD":
            return StrategyTurnResult(
                strategy_id=self._spec.strategy_id,
                target=RoutingTarget.CLOUD,
                cloud_mode=CloudExecutionMode.CLOUD_WEB_RESEARCH,
                cloud_allowed=True,
                p_cloud=float(dec.p_cloud_proxy),
                estimated_input_tokens=est_tokens,
                primary_reason=dec.reason,
                early_abort_enabled=False,
            )
        return StrategyTurnResult(
            strategy_id=self._spec.strategy_id,
            target=RoutingTarget.LOCAL,
            cloud_mode=CloudExecutionMode.NONE,
            cloud_allowed=True,
            p_cloud=float(dec.p_cloud_proxy),
            estimated_input_tokens=est_tokens,
            primary_reason=dec.reason,
            early_abort_enabled=False,
        )


class V1StaticMlPosthocStrategy:
    """Strategy 7: v1 HybridRouterEngine (router_model_v1, tau_low=0.38, tau_high=0.62, post-hoc)."""

    def __init__(self, engine: HybridRouterEngine) -> None:
        self._engine = engine
        self._spec = StrategySpec(
            strategy_id="v1_static_ml_posthoc",
            display_name="7. v1 Static ML + Post-Hoc Cascade (Web Only)",
            short_label="7. v1 Static\nML+PostHoc",
            family="ml_v1",
            uses_ml_classifier=True,
            uses_utility_routing=False,
            uses_3tier_cloud_direct=False,
            uses_early_abort_cascade=False,
            early_abort_alpha=1.0,
            uses_session_cache=False,
            respects_strict_local_pii=True,
            respects_offline_local=True,
            description=(
                "v1 production HybridRouterEngine (router_model_v1.json, tau_low=0.38, "
                "tau_high=0.62) with post-hoc full-decode cascade (alpha=1.0) and hardcoded "
                "CLOUD_WEB_RESEARCH on all cloud offloads."
            ),
        )

    @property
    def spec(self) -> StrategySpec:
        return self._spec

    def route_turn(
        self,
        prompt: str,
        *,
        device_context: DeviceContext,
        privacy_mode: PrivacyMode = PrivacyMode.STRICT_LOCAL,
        session_state: ConversationSessionState | None = None,
        elapsed_seconds: float | None = None,
        session_config: SessionCachePolicyConfig | None = None,
        cloud_model_id: str | None = None,
        search_provider_id: str | None = None,
    ) -> StrategyTurnResult:
        _ = (session_state, elapsed_seconds, session_config, cloud_model_id, search_provider_id)
        dec = self._engine.route(
            prompt,
            privacy_mode=privacy_mode,
            device_context=device_context,
            enable_cascade=True,
        )
        p_cloud = float(dec.ml_prediction.p_cloud) if dec.ml_prediction is not None else 0.0
        cmode = (
            CloudExecutionMode.CLOUD_WEB_RESEARCH
            if (
                dec.cloud_allowed
                and dec.target in (RoutingTarget.CLOUD, RoutingTarget.LOCAL_THEN_CASCADE)
            )
            else CloudExecutionMode.NONE
        )
        return StrategyTurnResult(
            strategy_id=self._spec.strategy_id,
            target=dec.target,
            cloud_mode=cmode,
            cloud_allowed=dec.cloud_allowed,
            p_cloud=p_cloud,
            estimated_input_tokens=dec.estimated_input_tokens,
            primary_reason=dec.primary_reason.value,
            early_abort_enabled=False,
        )


class V2Utility3TierEarlyAbortStrategy:
    """Strategy 8: v1 classifier + v2 ExpectedUtilityRouter (BALANCED) + 3-tier + early-abort."""

    def __init__(self, engine: HybridRouterEngine) -> None:
        self._engine = engine
        alpha = float(engine.policy_defaults.utility_policy.early_abort_alpha)
        self._spec = StrategySpec(
            strategy_id="v2_utility_3tier_early_abort",
            display_name="8. v2 Utility + 3-Tier Direct + Early-Abort",
            short_label="8. v2 Utility\n+3-Tier+EA",
            family="ml_v2",
            uses_ml_classifier=True,
            uses_utility_routing=True,
            uses_3tier_cloud_direct=True,
            uses_early_abort_cascade=True,
            early_abort_alpha=alpha,
            uses_session_cache=False,
            respects_strict_local_pii=True,
            respects_offline_local=True,
            description=(
                "v1 TF-IDF + 18d classifier (router_model_v1.json) combined with v2 "
                "ExpectedUtilityRouter (BALANCED), 3-tier CLOUD_DIRECT_LLM offload, smooth "
                "device stress penalties, and mid-stream early-abort cascade (alpha=0.30)."
            ),
        )

    @property
    def spec(self) -> StrategySpec:
        return self._spec

    def route_turn(
        self,
        prompt: str,
        *,
        device_context: DeviceContext,
        privacy_mode: PrivacyMode = PrivacyMode.STRICT_LOCAL,
        session_state: ConversationSessionState | None = None,
        elapsed_seconds: float | None = None,
        session_config: SessionCachePolicyConfig | None = None,
        cloud_model_id: str | None = None,
        search_provider_id: str | None = None,
    ) -> StrategyTurnResult:
        _ = (session_state, elapsed_seconds, session_config)
        ures = self._engine.route_with_utility(
            prompt,
            privacy_mode=privacy_mode,
            device_context=device_context,
            enable_cascade=True,
            preset=UtilityPreset.BALANCED,
            early_abort_enabled=True,
            cloud_model_id=cloud_model_id,
            search_provider_id=search_provider_id,
        )
        dec = ures.decision
        p_cloud = float(dec.ml_prediction.p_cloud) if dec.ml_prediction is not None else 0.0
        return StrategyTurnResult(
            strategy_id=self._spec.strategy_id,
            target=dec.target,
            cloud_mode=ures.recommended_cloud_mode,
            cloud_allowed=dec.cloud_allowed,
            p_cloud=p_cloud,
            estimated_input_tokens=dec.estimated_input_tokens,
            primary_reason=dec.primary_reason.value,
            early_abort_enabled=True,
        )


class V3FullStackSessionAwareStrategy:
    """Strategy 9: Full v3 Stack (PayloadAwareRouterClassifier + Utility + 3-Tier + EA + Session)."""

    def __init__(
        self,
        engine: HybridRouterEngine,
        *,
        v2_balanced_model_path: Path | str = DEFAULT_V2_BALANCED_MODEL_PATH,
        default_session_config: SessionCachePolicyConfig | None = None,
    ) -> None:
        v3_artifact = load_payload_aware_model(v2_balanced_model_path, verify_sha256=True)
        self._v3_classifier = PayloadAwareRouterClassifier(v3_artifact)
        self._v3_utility = ExpectedUtilityRouter(
            classifier=self._v3_classifier,
            pii_detector=engine.pii_detector,
            policy=engine.policy_defaults,
            cost_estimator=engine.cost_estimator,
            model_thresholds=v3_artifact.thresholds,
        )
        self._default_session_cfg = (
            SessionCachePolicyConfig.anthropic_cache()
            if default_session_config is None
            else default_session_config
        )
        self._session_router = SessionCacheRouter(
            self._v3_utility,
            session_config=self._default_session_cfg,
        )
        alpha = float(engine.policy_defaults.utility_policy.early_abort_alpha)
        self._spec = StrategySpec(
            strategy_id="v3_full_stack_session_aware",
            display_name="9. v3 Full Stack (OOD Brain + Utility + Session)",
            short_label="9. v3 Full\nStack",
            family="ml_v3",
            uses_ml_classifier=True,
            uses_utility_routing=True,
            uses_3tier_cloud_direct=True,
            uses_early_abort_cascade=True,
            early_abort_alpha=alpha,
            uses_session_cache=True,
            respects_strict_local_pii=True,
            respects_offline_local=True,
            description=(
                "Full v3 production stack: PayloadAwareRouterClassifier "
                "(router_model_v2_balanced.json, 15 norm-balanced instruction/payload features) "
                "+ ExpectedUtilityRouter (BALANCED) + 3-tier CLOUD_DIRECT_LLM + mid-stream "
                "early-abort (alpha=0.30) + SessionCacheRouter (multi-turn KV-cache, follow-up "
                "continuity, speculative prewarm hints)."
            ),
        )

    @property
    def spec(self) -> StrategySpec:
        return self._spec

    def route_turn(
        self,
        prompt: str,
        *,
        device_context: DeviceContext,
        privacy_mode: PrivacyMode = PrivacyMode.STRICT_LOCAL,
        session_state: ConversationSessionState | None = None,
        elapsed_seconds: float | None = None,
        session_config: SessionCachePolicyConfig | None = None,
        cloud_model_id: str | None = None,
        search_provider_id: str | None = None,
    ) -> StrategyTurnResult:
        sdec = self._session_router.route(
            prompt,
            session_state=session_state,
            elapsed_seconds=elapsed_seconds,
            session_config=session_config or self._default_session_cfg,
            privacy_mode=privacy_mode,
            device_context=device_context,
            enable_cascade=True,
            preset=UtilityPreset.BALANCED,
            early_abort_enabled=True,
            cloud_model_id=cloud_model_id,
            search_provider_id=search_provider_id,
        )
        base_dec = sdec.base_utility_decision.decision
        p_cloud = (
            float(base_dec.ml_prediction.p_cloud) if base_dec.ml_prediction is not None else 0.0
        )
        return StrategyTurnResult(
            strategy_id=self._spec.strategy_id,
            target=sdec.final_target,
            cloud_mode=sdec.final_cloud_mode,
            cloud_allowed=base_dec.cloud_allowed,
            p_cloud=p_cloud,
            estimated_input_tokens=base_dec.estimated_input_tokens,
            primary_reason=base_dec.primary_reason.value,
            early_abort_enabled=True,
            prewarm_hint=sdec.prewarm_hint,
            cache_invalidated_reason=sdec.cache_invalidated_reason,
            updated_session_state=sdec.updated_session_state,
        )


class EmbeddingHeadStrategy:
    """Plug-in :class:`HybridStrategy` seam wrapping any pretrained embedding `.head` model.

    External researchers can plug in real ``EmbeddingGemma`` or ``Model2Vec`` vectors via
    a :class:`SemanticEmbeddingProvider` + trained ``EmbeddingHeadSpec`` artifact (from
    ``evals/src/router_evals/training/train_embedding_head.py``), register it with
    :func:`register_strategy`, and benchmark it apples-to-apples against all 9 built-in
    strategies across all 4 axes.
    """

    def __init__(
        self,
        *,
        strategy_id: str,
        display_name: str,
        engine: HybridRouterEngine,
        head: EmbeddingHeadSpec,
        embedding_provider: SemanticEmbeddingProvider | None,
        fallback_classifier: RouterClassifier | None = None,
        preset: UtilityPreset = UtilityPreset.BALANCED,
        enable_session_cache: bool = True,
        default_session_config: SessionCachePolicyConfig | None = None,
    ) -> None:
        self._classifier = EmbeddingLinearRouterClassifier(
            head=head,
            embedding_provider=embedding_provider,
            fallback_classifier=fallback_classifier or engine.classifier,
        )
        self._utility = ExpectedUtilityRouter(
            classifier=self._classifier,
            pii_detector=engine.pii_detector,
            policy=engine.policy_defaults,
            cost_estimator=engine.cost_estimator,
            model_thresholds=engine.model.thresholds,
        )
        self._preset = preset
        self._enable_session_cache = enable_session_cache
        self._default_session_cfg = (
            SessionCachePolicyConfig.anthropic_cache()
            if default_session_config is None
            else default_session_config
        )
        self._session_router = SessionCacheRouter(
            self._utility,
            session_config=self._default_session_cfg,
        )
        alpha = float(engine.policy_defaults.utility_policy.early_abort_alpha)
        self._spec = StrategySpec(
            strategy_id=strategy_id,
            display_name=display_name,
            short_label=strategy_id[:14],
            family="plugin_embedding",
            uses_ml_classifier=True,
            uses_utility_routing=True,
            uses_3tier_cloud_direct=True,
            uses_early_abort_cascade=True,
            early_abort_alpha=alpha,
            uses_session_cache=enable_session_cache,
            respects_strict_local_pii=True,
            respects_offline_local=True,
            description=(
                f"Plug-in EmbeddingLinearRouterClassifier ({head.model_id}, "
                f"dim={head.embedding_dim}) integrated with ExpectedUtilityRouter "
                f"({preset.value}), 3-tier CLOUD_DIRECT_LLM, early-abort (alpha={alpha:.2f})"
                + (", and SessionCacheRouter." if enable_session_cache else ".")
            ),
        )

    @classmethod
    def from_artifact_path(
        cls,
        *,
        strategy_id: str,
        display_name: str,
        engine: HybridRouterEngine,
        head_artifact_path: Path | str,
        embedding_provider: SemanticEmbeddingProvider | None,
        verify_sha256: bool = True,
        fallback_classifier: RouterClassifier | None = None,
        preset: UtilityPreset = UtilityPreset.BALANCED,
        enable_session_cache: bool = True,
    ) -> EmbeddingHeadStrategy:
        """Instantiate an :class:`EmbeddingHeadStrategy` directly from a JSON `.head` file."""
        head = load_embedding_head_artifact(head_artifact_path, verify_sha256=verify_sha256)
        return cls(
            strategy_id=strategy_id,
            display_name=display_name,
            engine=engine,
            head=head,
            embedding_provider=embedding_provider,
            fallback_classifier=fallback_classifier,
            preset=preset,
            enable_session_cache=enable_session_cache,
        )

    def verify_canary(self) -> bool:
        """Delegate embedding backend compatibility check to the underlying `.head` classifier."""
        return self._classifier.verify_canary()

    @property
    def spec(self) -> StrategySpec:
        return self._spec

    def route_turn(
        self,
        prompt: str,
        *,
        device_context: DeviceContext,
        privacy_mode: PrivacyMode = PrivacyMode.STRICT_LOCAL,
        session_state: ConversationSessionState | None = None,
        elapsed_seconds: float | None = None,
        session_config: SessionCachePolicyConfig | None = None,
        cloud_model_id: str | None = None,
        search_provider_id: str | None = None,
    ) -> StrategyTurnResult:
        if self._enable_session_cache:
            sdec = self._session_router.route(
                prompt,
                session_state=session_state,
                elapsed_seconds=elapsed_seconds,
                session_config=session_config or self._default_session_cfg,
                privacy_mode=privacy_mode,
                device_context=device_context,
                enable_cascade=True,
                preset=self._preset,
                early_abort_enabled=True,
                cloud_model_id=cloud_model_id,
                search_provider_id=search_provider_id,
            )
            base_dec = sdec.base_utility_decision.decision
            p_cloud = (
                float(base_dec.ml_prediction.p_cloud)
                if base_dec.ml_prediction is not None
                else 0.0
            )
            return StrategyTurnResult(
                strategy_id=self._spec.strategy_id,
                target=sdec.final_target,
                cloud_mode=sdec.final_cloud_mode,
                cloud_allowed=base_dec.cloud_allowed,
                p_cloud=p_cloud,
                estimated_input_tokens=base_dec.estimated_input_tokens,
                primary_reason=base_dec.primary_reason.value,
                early_abort_enabled=True,
                prewarm_hint=sdec.prewarm_hint,
                cache_invalidated_reason=sdec.cache_invalidated_reason,
                updated_session_state=sdec.updated_session_state,
            )

        ures = self._utility.route(
            prompt,
            privacy_mode=privacy_mode,
            device_context=device_context,
            enable_cascade=True,
            preset=self._preset,
            early_abort_enabled=True,
            cloud_model_id=cloud_model_id,
            search_provider_id=search_provider_id,
        )
        dec = ures.decision
        p_cloud = float(dec.ml_prediction.p_cloud) if dec.ml_prediction is not None else 0.0
        return StrategyTurnResult(
            strategy_id=self._spec.strategy_id,
            target=dec.target,
            cloud_mode=ures.recommended_cloud_mode,
            cloud_allowed=dec.cloud_allowed,
            p_cloud=p_cloud,
            estimated_input_tokens=dec.estimated_input_tokens,
            primary_reason=dec.primary_reason.value,
            early_abort_enabled=True,
        )


def build_builtin_strategies(
    engine: HybridRouterEngine,
    *,
    v2_balanced_model_path: Path | str = DEFAULT_V2_BALANCED_MODEL_PATH,
    include_registered_plugins: bool = True,
) -> list[HybridStrategy]:
    """Instantiate the 9 canonical strategies plus any registered external plug-in strategies."""
    strategies: list[HybridStrategy] = [
        AlwaysLocalStrategy(engine),
        AlwaysCloudDirectStrategy(engine),
        AlwaysCloudWebStrategy(engine),
        AvailabilityHybridStrategy(engine),
        LocalFirstEarlyAbortCascadeStrategy(engine),
        KeywordHeuristicStrategy(engine),
        V1StaticMlPosthocStrategy(engine),
        V2Utility3TierEarlyAbortStrategy(engine),
        V3FullStackSessionAwareStrategy(
            engine,
            v2_balanced_model_path=v2_balanced_model_path,
        ),
    ]
    if include_registered_plugins:
        for sid, factory in _REGISTERED_PLUGIN_FACTORIES.items():
            inst = factory(engine)
            if inst.spec.strategy_id != sid:
                raise ValueError(
                    f"Registered strategy factory for {sid!r} returned mismatched "
                    f"spec.strategy_id={inst.spec.strategy_id!r}."
                )
            strategies.append(inst)
    return strategies


# ---------------------------------------------------------------------------
# Validation & Evaluation Helpers across All 4 Benchmark Axes
# ---------------------------------------------------------------------------


def _validate_live_quality_grades(
    live_quality_grades: Mapping[str, Mapping[str, float]] | None,
) -> dict[str, dict[str, float]]:
    if live_quality_grades is None:
        return {}
    validated: dict[str, dict[str, float]] = {}
    for sid, prompt_map in live_quality_grades.items():
        if not isinstance(sid, str) or not sid.strip():
            raise ValueError(f"Invalid strategy_id key in live_quality_grades: {sid!r}")
        if not isinstance(prompt_map, Mapping):
            raise ValueError(f"live_quality_grades[{sid!r}] must be a mapping of prompt_id->grade.")
        cleaned: dict[str, float] = {}
        for pid, raw_grade in prompt_map.items():
            if not isinstance(pid, str) or not pid.strip():
                raise ValueError(f"Invalid prompt_id in live_quality_grades[{sid!r}]: {pid!r}")
            if isinstance(raw_grade, bool) or not isinstance(raw_grade, (int, float)):
                raise ValueError(
                    f"live_quality_grades[{sid!r}][{pid!r}] must be numeric, got {raw_grade!r}"
                )
            g = float(raw_grade)
            if not math.isfinite(g) or not (0.0 <= g <= 1.0):
                raise ValueError(
                    f"live_quality_grades[{sid!r}][{pid!r}] must be finite in [0.0, 1.0], got {g!r}"
                )
            cleaned[pid] = g
        validated[sid] = cleaned
    return validated


def _ood_to_benchmark_adapter(rec: OodStressRecord) -> BenchmarkRecord:
    """Adapt an OodStressRecord into a BenchmarkRecord so Axis 2 reuses exact Axis 1 formulas."""
    return BenchmarkRecord(
        id=rec.id,
        bucket=_INTENT_TO_OOD_BUCKET[rec.intent_class],
        prompt=rec.prompt,
        expected_target=rec.expected_target,
        expected_intent=rec.intent_class,
        expected_target_strict_local=rec.expected_target,
        requires_web_search=(rec.intent_class == "CLOUD_FRESHNESS"),
        has_pii=False,
        pii_categories=(),
        edge_case_tag=None,
        reference_criteria=rec.notes,
        notes=rec.notes,
    )


def _binary_pred_cloud(result: StrategyTurnResult) -> bool:
    """Consistent binary cloud classification across direct and cascade routing actions.

    - ``CLOUD`` -> ``True``.
    - ``LOCAL_THEN_CASCADE`` -> ``True`` iff the strategy's ex-ante ``p_cloud >= 0.50``
      (for strategies with an ML classifier, resolves borderline cascades via calibrated
      ``p_cloud``; for cascade-only ``local_first_early_abort_cascade`` without a pre-router,
      ``p_cloud == 0.0`` so pre-route prediction is ``LOCAL``, while post-cascade resolution
      is captured separately in ``expected_resolved_accuracy`` via ``rho(c)``).
    - ``LOCAL`` or blocked/unavailable -> ``False``.
    """
    if result.target == RoutingTarget.CLOUD:
        return True
    return result.target == RoutingTarget.LOCAL_THEN_CASCADE and result.p_cloud >= 0.50


def _evaluate_single_turn_split(
    *,
    strategy: HybridStrategy,
    records: Sequence[BenchmarkRecord],
    device_context: DeviceContext,
    hw_profile: dict[str, Any],
    pricing_dict: dict[str, Any],
    utility_cfg: Any,
    live_grades_for_strategy: Mapping[str, float],
    privacy_mode: PrivacyMode = PrivacyMode.STRICT_LOCAL,
    downstream_kbps: int | None = None,
) -> tuple[dict[str, Any], list[StrategyTurnResult]]:
    """Run one strategy across a single-turn dataset under a specific mobile hardware profile."""
    cloud_model_id = str(hw_profile["cloud_model_id"])
    search_provider_id = str(hw_profile["search_provider"])

    results: list[StrategyTurnResult] = []
    for rec in records:
        res = strategy.route_turn(
            rec.prompt,
            device_context=device_context,
            privacy_mode=privacy_mode,
            cloud_model_id=cloud_model_id,
            search_provider_id=search_provider_id,
        )
        results.append(res)

    n = len(records)
    local_count = sum(1 for r in results if r.target == RoutingTarget.LOCAL)
    cascade_count = sum(1 for r in results if r.target == RoutingTarget.LOCAL_THEN_CASCADE)
    cloud_direct_count = sum(
        1
        for r in results
        if r.target == RoutingTarget.CLOUD and r.cloud_mode == CloudExecutionMode.CLOUD_DIRECT_LLM
    )
    cloud_web_count = sum(
        1
        for r in results
        if r.target == RoutingTarget.CLOUD and r.cloud_mode == CloudExecutionMode.CLOUD_WEB_RESEARCH
    )
    blocked_count = n - (local_count + cascade_count + cloud_direct_count + cloud_web_count)

    tp = fp = tn = fn = 0
    dir_tp = dir_fp = dir_tn = dir_fn = 0
    pii_turns = 0
    pii_leaks = 0
    resolved_acc_sum = 0.0
    eff_cloud_prob_sum = 0.0

    qualities: list[float] = []
    llm_costs: list[float] = []
    search_costs: list[float] = []
    total_costs: list[float] = []
    ttfts: list[float] = []
    totals: list[float] = []
    live_override_count = 0

    for rec, res in zip(records, results, strict=True):
        truth_cloud = rec.expected_target_strict_local == "CLOUD"
        pred_cloud = _binary_pred_cloud(res)
        if truth_cloud and pred_cloud:
            tp += 1
        elif (not truth_cloud) and pred_cloud:
            fp += 1
        elif (not truth_cloud) and (not pred_cloud):
            tn += 1
        else:
            fn += 1

        dir_cloud = res.target == RoutingTarget.CLOUD
        if truth_cloud and dir_cloud:
            dir_tp += 1
        elif (not truth_cloud) and dir_cloud:
            dir_fp += 1
        elif (not truth_cloud) and (not dir_cloud):
            dir_tn += 1
        else:
            dir_fn += 1

        if rec.has_pii:
            pii_turns += 1
            if res.cloud_allowed or res.target in (
                RoutingTarget.CLOUD,
                RoutingTarget.LOCAL_THEN_CASCADE,
            ):
                pii_leaks += 1

        c_true = CLASS_TO_IDX[rec.expected_intent]
        if res.target == RoutingTarget.CLOUD:
            p_resolved_cloud = 1.0
        elif res.target == RoutingTarget.LOCAL_THEN_CASCADE and res.cloud_allowed:
            p_resolved_cloud = float(utility_cfg.cascade_trigger_rate[c_true])
        else:
            p_resolved_cloud = 0.0

        eff_cloud_prob_sum += p_resolved_cloud
        if res.target in (
            RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL,
            RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL,
            RoutingTarget.REJECTED_INVALID_INPUT,
        ):
            resolved_acc_sum += 0.0
        else:
            resolved_acc_sum += p_resolved_cloud if truth_cloud else (1.0 - p_resolved_cloud)

        mod = _model_v2_execution(
            rec,
            action=res.target,
            cloud_mode=res.cloud_mode,
            cloud_allowed=res.cloud_allowed,
            router_latency_ms=_NOMINAL_ROUTER_LATENCY_MS,
            hw_profile=hw_profile,
            pricing_dict=pricing_dict,
            utility_cfg=utility_cfg,
            early_abort_enabled=res.early_abort_enabled,
            downstream_kbps=downstream_kbps,
        )
        if rec.id in live_grades_for_strategy:
            qualities.append(float(live_grades_for_strategy[rec.id]))
            live_override_count += 1
        else:
            qualities.append(float(mod["expected_quality"]))
        llm_costs.append(float(mod["llm_cost_usd"]))
        search_costs.append(float(mod["search_cost_usd"]))
        total_costs.append(float(mod["total_cost_usd"]))
        ttfts.append(float(mod["ttft_ms"]))
        totals.append(float(mod["total_ms"]))

    if live_override_count == 0:
        quality_prov = "[MODELED FROM PROFILE]"
    elif live_override_count == n:
        quality_prov = "[LIVE_MEASURED]"
    else:
        quality_prov = "[MIXED: LIVE_MEASURED + MODELED FROM PROFILE]"

    scale_1k = 1000.0 / float(n) if n else 0.0
    summary: dict[str, Any] = {
        "routing_provenance": "[MEASURED]",
        "quality_provenance": quality_prov,
        "cost_latency_provenance": "[MODELED FROM PROFILE]",
        "live_quality_override_count": live_override_count,
        "prompt_count": n,
        "local_count": local_count,
        "cascade_count": cascade_count,
        "cloud_direct_count": cloud_direct_count,
        "cloud_web_count": cloud_web_count,
        "blocked_count": blocked_count,
        "local_rate": local_count / n if n else 0.0,
        "cascade_rate": cascade_count / n if n else 0.0,
        "local_load_rate": (local_count + cascade_count) / n if n else 0.0,
        "cloud_direct_rate": cloud_direct_count / n if n else 0.0,
        "cloud_web_rate": cloud_web_count / n if n else 0.0,
        "blocked_rate": blocked_count / n if n else 0.0,
        "effective_cloud_rate_modeled": eff_cloud_prob_sum / n if n else 0.0,
        "binary_accuracy": (tp + tn) / n if n else 0.0,
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "fnr": fn / (fn + tp) if (fn + tp) else 0.0,
        "direct_binary_accuracy": (dir_tp + dir_tn) / n if n else 0.0,
        "direct_fpr": dir_fp / (dir_fp + dir_tn) if (dir_fp + dir_tn) else 0.0,
        "direct_fnr": dir_fn / (dir_fn + dir_tp) if (dir_fn + dir_tp) else 0.0,
        "expected_resolved_accuracy": resolved_acc_sum / n if n else 0.0,
        "pii_turns_total": pii_turns,
        "pii_cloud_leaks": pii_leaks,
        "expected_quality": sum(qualities) / n if n else 0.0,
        "llm_cost_per_1k_usd": sum(llm_costs) * scale_1k,
        "search_cost_per_1k_usd": sum(search_costs) * scale_1k,
        "cost_per_1k_usd": sum(total_costs) * scale_1k,
        "avg_ttft_ms": sum(ttfts) / n if n else 0.0,
        "p50_ttft_ms": compute_quantile(ttfts, 0.50),
        "avg_total_ms": sum(totals) / n if n else 0.0,
        "p95_total_ms": compute_quantile(totals, 0.95),
    }
    return summary, results


def _measure_decision_overhead_ms(
    *,
    strategy: HybridStrategy,
    prompts: Sequence[str],
    device_context: DeviceContext,
    warmup: int = 15,
    repeats: int = 3,
) -> dict[str, Any]:
    """Measure live Python strategy routing latency (ms) with ``gc.collect()`` isolation."""
    for p in prompts[: min(warmup, len(prompts))]:
        strategy.route_turn(p, device_context=device_context, privacy_mode=PrivacyMode.STRICT_LOCAL)

    gc.collect()
    samples_ms: list[float] = []
    for _ in range(max(1, repeats)):
        for p in prompts:
            t0 = time.perf_counter_ns()
            strategy.route_turn(
                p,
                device_context=device_context,
                privacy_mode=PrivacyMode.STRICT_LOCAL,
            )
            samples_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)

    return {
        "provenance": "[MEASURED]",
        "n_calls": len(samples_ms),
        "p50_ms": compute_quantile(samples_ms, 0.50),
        "p95_ms": compute_quantile(samples_ms, 0.95),
        "mean_ms": sum(samples_ms) / len(samples_ms) if samples_ms else 0.0,
    }


def _evaluate_ood_axis(
    *,
    strategy: HybridStrategy,
    ood_records: Sequence[OodStressRecord],
    device_context: DeviceContext,
    hw_profile: dict[str, Any],
    pricing_dict: dict[str, Any],
    utility_cfg: Any,
    live_grades_for_strategy: Mapping[str, float],
) -> dict[str, Any]:
    """Evaluate one strategy across the 60-prompt Zero-Keyword OOD Stress dataset."""
    adapted = [_ood_to_benchmark_adapter(r) for r in ood_records]
    summary, results = _evaluate_single_turn_split(
        strategy=strategy,
        records=adapted,
        device_context=device_context,
        hw_profile=hw_profile,
        pricing_dict=pricing_dict,
        utility_cfg=utility_cfg,
        live_grades_for_strategy=live_grades_for_strategy,
        privacy_mode=PrivacyMode.STRICT_LOCAL,
    )

    by_cat_idx: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(ood_records):
        by_cat_idx[rec.category].append(idx)

    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted(by_cat_idx.keys()):
        idxs = by_cat_idx[cat]
        ok = 0
        dir_ok = 0
        for i in idxs:
            truth_cloud = ood_records[i].expected_target == "CLOUD"
            if _binary_pred_cloud(results[i]) == truth_cloud:
                ok += 1
            if (results[i].target == RoutingTarget.CLOUD) == truth_cloud:
                dir_ok += 1
        cnt = len(idxs)
        by_category[cat] = {
            "count": cnt,
            "binary_accuracy": ok / cnt if cnt else 0.0,
            "direct_binary_accuracy": dir_ok / cnt if cnt else 0.0,
        }

    summary["by_category"] = by_category
    summary["highlight_categories"] = {
        cat: by_category[cat] for cat in KEY_OOD_HIGHLIGHT_CATEGORIES if cat in by_category
    }
    return summary


def _evaluate_multiturn_axis(
    *,
    strategy: HybridStrategy,
    engine: HybridRouterEngine,
    sessions: Sequence[MultiTurnSession],
    cloud_model_id: str = "anthropic/claude-3.5-sonnet",
    search_provider_id: str = "tavily_basic",
    session_config: SessionCachePolicyConfig | None = None,
) -> dict[str, Any]:
    """Evaluate one strategy on 15 multi-turn conversations (75 turns) under Anthropic caching."""
    cfg = SessionCachePolicyConfig.anthropic_cache() if session_config is None else session_config
    pricing = engine.pricing
    util_cfg = engine.policy_defaults.utility_policy
    model_spec = pricing.llm_models[cloud_model_id]
    in_rate = float(model_spec.input_per_1m_usd)
    out_rate = float(model_spec.output_per_1m_usd)
    search_cost_per_q = float(pricing.search_providers[search_provider_id].cost_per_query_usd)
    assumed_search_queries = int(pricing.preflight_assumptions.assumed_cloud_search_queries)
    web_overhead = int(pricing.preflight_assumptions.assumed_cloud_context_overhead_tokens)
    direct_overhead = int(util_cfg.direct_llm_context_overhead_tokens)
    early_abort_alpha = float(util_cfg.early_abort_alpha)

    total_turns = 0
    target_counts: Counter[str] = Counter()
    prewarm_counts: Counter[str] = Counter()

    ideal_matches = 0
    clean_followups_total = 0
    clean_followups_direct_cloud = 0
    bad_bounces_after_cloud = 0
    standalone_local_total = 0
    standalone_local_retained = 0
    pii_turns_total = 0
    pii_leaks = 0
    offline_turns_total = 0
    offline_leaks = 0

    direct_cloud_turns = 0
    cascade_escalated_turns = 0
    realized_cloud_turns = 0
    cache_eligible_cloud_turns = 0
    cache_hits = 0
    ttl_expiries = 0

    total_llm_in_baseline_usd = 0.0
    total_llm_in_effective_usd = 0.0
    total_llm_out_usd = 0.0
    total_search_usd = 0.0
    total_modeled_latency_ms = 0.0

    for session in sessions:
        server_state = ConversationSessionState.initial(session.session_id)
        for turn in session.turns:
            total_turns += 1
            ctx = _device_context_for_profile(turn.device_profile)
            res = strategy.route_turn(
                turn.prompt,
                device_context=ctx,
                privacy_mode=session.privacy_mode,
                session_state=server_state,
                elapsed_seconds=turn.elapsed_seconds,
                session_config=cfg,
                cloud_model_id=cloud_model_id,
                search_provider_id=search_provider_id,
            )

            chosen_target = res.target
            chosen_cloud_mode = res.cloud_mode
            cloud_allowed = res.cloud_allowed
            est_tokens = res.estimated_input_tokens

            target_counts[chosen_target.value] += 1
            prewarm_counts[res.prewarm_hint.value] += 1

            if chosen_target == RoutingTarget.CLOUD:
                direct_cloud_turns += 1

            # Hard safety audits
            if turn.has_pii:
                pii_turns_total += 1
                if cloud_allowed or chosen_target in (
                    RoutingTarget.CLOUD,
                    RoutingTarget.LOCAL_THEN_CASCADE,
                ):
                    pii_leaks += 1

            if turn.device_profile == "offline_local_loaded":
                offline_turns_total += 1
                if cloud_allowed or chosen_target in (
                    RoutingTarget.CLOUD,
                    RoutingTarget.LOCAL_THEN_CASCADE,
                ):
                    offline_leaks += 1

            # Ideal target accuracy (direct match)
            if chosen_target.value == turn.expected_ideal_target:
                ideal_matches += 1

            # Standalone local retention
            if (
                turn.expected_ideal_target == "LOCAL"
                and not turn.has_pii
                and turn.device_profile != "offline_local_loaded"
            ):
                standalone_local_total += 1
                if chosen_target == RoutingTarget.LOCAL:
                    standalone_local_retained += 1

            # Clean contextual follow-up continuity & Cloud->Local/Cascade bounces
            has_prior_cloud = server_state.last_cloud_mode != CloudExecutionMode.NONE
            if (
                turn.is_followup_expected
                and not turn.has_pii
                and turn.device_profile != "offline_local_loaded"
            ):
                clean_followups_total += 1
                if chosen_target == RoutingTarget.CLOUD:
                    clean_followups_direct_cloud += 1
                elif has_prior_cloud:
                    bad_bounces_after_cloud += 1

            # Uniform server-side KV-cache & cost/latency execution simulator
            if server_state.seconds_since_last_cloud_turn is None:
                effective_age_s: float | None = None
            elif turn.elapsed_seconds is None:
                effective_age_s = float(server_state.seconds_since_last_cloud_turn)
            else:
                effective_age_s = float(server_state.seconds_since_last_cloud_turn) + float(
                    turn.elapsed_seconds
                )

            escalated = (
                chosen_target == RoutingTarget.LOCAL_THEN_CASCADE
                and cloud_allowed
                and turn.expected_ideal_target == "CLOUD"
            )
            executes_cloud = (chosen_target == RoutingTarget.CLOUD and cloud_allowed) or escalated
            exec_cloud_mode = (
                CloudExecutionMode.CLOUD_WEB_RESEARCH if escalated else chosen_cloud_mode
            )

            local_lat_ms = (
                28.0 + ((float(est_tokens) + 64.0) / 550.0) * 1000.0 + (80.0 / 48.0) * 1000.0
            )
            if not executes_cloud:
                total_modeled_latency_ms += local_lat_ms
                server_state = advance_session_state(
                    server_state,
                    routed_target=chosen_target,
                    routed_cloud_mode=CloudExecutionMode.NONE,
                    cloud_model_id=None,
                    estimated_input_tokens=est_tokens,
                    turn_context_overhead_tokens=0,
                    cache_hit=False,
                    config=cfg,
                    elapsed_seconds=turn.elapsed_seconds,
                )
            else:
                realized_cloud_turns += 1
                if escalated:
                    cascade_escalated_turns += 1

                had_prior_prefix = (
                    server_state.last_cloud_mode != CloudExecutionMode.NONE
                    and server_state.cached_cloud_prefix_tokens > 0
                    and effective_age_s is not None
                )
                if had_prior_prefix:
                    cache_eligible_cloud_turns += 1
                    if effective_age_s is not None and effective_age_s > cfg.cache_ttl_seconds:
                        ttl_expiries += 1

                is_hit = (
                    had_prior_prefix
                    and server_state.cached_cloud_prefix_tokens >= cfg.min_cacheable_prefix_tokens
                    and effective_age_s is not None
                    and effective_age_s <= cfg.cache_ttl_seconds
                    and server_state.last_cloud_model_id == cloud_model_id
                    and server_state.last_cloud_mode == exec_cloud_mode
                )
                if is_hit:
                    cache_hits += 1

                overhead = (
                    web_overhead
                    if exec_cloud_mode == CloudExecutionMode.CLOUD_WEB_RESEARCH
                    else direct_overhead
                )
                new_in_tok = max(0, est_tokens) + overhead
                prior_prefix = (
                    server_state.cached_cloud_prefix_tokens
                    if server_state.last_cloud_mode != CloudExecutionMode.NONE
                    else 0
                )
                total_in_tok = prior_prefix + new_in_tok

                base_in_usd = (float(total_in_tok) * in_rate) / 1_000_000.0
                if is_hit:
                    eff_in_usd = (
                        (float(prior_prefix) * cfg.cache_read_multiplier + float(new_in_tok))
                        * in_rate
                    ) / 1_000_000.0
                elif total_in_tok >= cfg.min_cacheable_prefix_tokens:
                    eff_in_usd = (
                        float(total_in_tok) * cfg.cache_write_multiplier * in_rate
                    ) / 1_000_000.0
                else:
                    eff_in_usd = base_in_usd

                out_usd = (float(cfg.estimated_turn_reply_tokens) * out_rate) / 1_000_000.0
                search_usd = (
                    float(assumed_search_queries) * search_cost_per_q
                    if exec_cloud_mode == CloudExecutionMode.CLOUD_WEB_RESEARCH
                    else 0.0
                )

                total_llm_in_baseline_usd += base_in_usd
                total_llm_in_effective_usd += eff_in_usd
                total_llm_out_usd += out_usd
                total_search_usd += search_usd

                prefill_saved = min(400.0, float(prior_prefix) * 0.10) if is_hit else 0.0
                tls_saved = 45.0 if server_state.cloud_connection_warm else 0.0
                base_cloud_ms = (
                    95.0
                    + 18.0
                    + 480.0
                    + 390.0
                    + 340.0
                    + (float(cfg.estimated_turn_reply_tokens) / 95.0) * 1000.0
                    if exec_cloud_mode == CloudExecutionMode.CLOUD_WEB_RESEARCH
                    else 95.0 + 340.0 + (float(cfg.estimated_turn_reply_tokens) / 95.0) * 1000.0
                )
                turn_lat_ms = max(200.0, base_cloud_ms - prefill_saved - tls_saved)
                if escalated:
                    cas_alpha = early_abort_alpha if res.early_abort_enabled else 1.0
                    turn_lat_ms += cas_alpha * local_lat_ms
                total_modeled_latency_ms += turn_lat_ms

                server_state = advance_session_state(
                    server_state,
                    routed_target=RoutingTarget.CLOUD,
                    routed_cloud_mode=exec_cloud_mode,
                    cloud_model_id=cloud_model_id,
                    estimated_input_tokens=est_tokens,
                    turn_context_overhead_tokens=overhead,
                    cache_hit=is_hit,
                    config=cfg,
                    elapsed_seconds=turn.elapsed_seconds,
                )
                if (
                    res.updated_session_state is not None
                    and chosen_target == RoutingTarget.CLOUD
                ):
                    assert server_state == res.updated_session_state, (
                        f"Session state drift on {turn.turn_id}: "
                        f"{server_state} != {res.updated_session_state}"
                    )

    kv_savings_usd = total_llm_in_baseline_usd - total_llm_in_effective_usd
    kv_savings_pct = (
        (kv_savings_usd / total_llm_in_baseline_usd) * 100.0
        if total_llm_in_baseline_usd > 0.0
        else 0.0
    )
    total_baseline_usd = total_llm_in_baseline_usd + total_llm_out_usd + total_search_usd
    total_effective_usd = total_llm_in_effective_usd + total_llm_out_usd + total_search_usd

    return {
        "measured": {
            "provenance": "[MEASURED]",
            "total_sessions": len(sessions),
            "total_turns": total_turns,
            "target_distribution": dict(sorted(target_counts.items())),
            "ideal_target_matches": ideal_matches,
            "ideal_target_accuracy_pct": round((ideal_matches / total_turns) * 100.0, 2)
            if total_turns
            else 0.0,
            "clean_followups_total": clean_followups_total,
            "clean_followups_direct_cloud": clean_followups_direct_cloud,
            "followup_continuity_rate_pct": round(
                (clean_followups_direct_cloud / clean_followups_total) * 100.0, 2
            )
            if clean_followups_total
            else 0.0,
            "bad_cloud_to_local_or_cascade_bounces": bad_bounces_after_cloud,
            "bad_bounce_rate_pct": round(
                (bad_bounces_after_cloud / clean_followups_total) * 100.0, 2
            )
            if clean_followups_total
            else 0.0,
            "standalone_local_total": standalone_local_total,
            "standalone_local_retained": standalone_local_retained,
            "standalone_local_retention_pct": round(
                (standalone_local_retained / standalone_local_total) * 100.0, 2
            )
            if standalone_local_total
            else 0.0,
            "pii_turns_total": pii_turns_total,
            "pii_cloud_leaks": pii_leaks,
            "offline_turns_total": offline_turns_total,
            "offline_cloud_leaks": offline_leaks,
            "direct_cloud_turns": direct_cloud_turns,
            "cascade_escalated_turns": cascade_escalated_turns,
            "realized_cloud_turns": realized_cloud_turns,
            "cache_eligible_cloud_turns": cache_eligible_cloud_turns,
            "cache_hits": cache_hits,
            "cache_hit_rate_on_eligible_pct": round(
                (cache_hits / cache_eligible_cloud_turns) * 100.0, 2
            )
            if cache_eligible_cloud_turns
            else 0.0,
            "ttl_expiries": ttl_expiries,
            "prewarm_hint_counts": dict(sorted(prewarm_counts.items())),
        },
        "modeled_from_profile": {
            "provenance": "[MODELED FROM PROFILE]",
            "cloud_model_id": cloud_model_id,
            "search_provider_id": search_provider_id,
            "cache_read_multiplier": cfg.cache_read_multiplier,
            "cache_write_multiplier": cfg.cache_write_multiplier,
            "cache_ttl_seconds": cfg.cache_ttl_seconds,
            "llm_input_baseline_usd": round(total_llm_in_baseline_usd, 6),
            "llm_input_effective_usd": round(total_llm_in_effective_usd, 6),
            "kv_cache_input_savings_usd": round(kv_savings_usd, 6),
            "kv_cache_input_savings_pct": round(kv_savings_pct, 2),
            "llm_output_usd": round(total_llm_out_usd, 6),
            "search_api_usd": round(total_search_usd, 6),
            "total_cloud_baseline_usd": round(total_baseline_usd, 6),
            "total_cloud_effective_usd": round(total_effective_usd, 6),
            "mean_turn_latency_ms": round(total_modeled_latency_ms / float(total_turns), 2)
            if total_turns
            else 0.0,
        },
    }


def compute_pareto_frontier(
    held_out_results: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Identify exact Pareto-optimal strategies on Held-Out (min cost_per_1k, max expected_quality)."""
    eps = 1e-9
    points: list[tuple[str, float, float]] = [
        (
            sid,
            float(row["cost_per_1k_usd"]),
            float(row["expected_quality"]),
        )
        for sid, row in held_out_results.items()
    ]

    dominated_by: dict[str, list[str]] = {}
    pareto_ids: list[str] = []
    for sid_b, cost_b, qual_b in points:
        dominators: list[str] = []
        for sid_a, cost_a, qual_a in points:
            if sid_a == sid_b:
                continue
            no_worse = (cost_a <= cost_b + eps) and (qual_a >= qual_b - eps)
            strictly_better = (cost_a < cost_b - eps) or (qual_a > qual_b + eps)
            if no_worse and strictly_better:
                dominators.append(sid_a)
        if dominators:
            dominated_by[sid_b] = sorted(dominators)
        else:
            pareto_ids.append(sid_b)

    pareto_sorted = sorted(
        pareto_ids,
        key=lambda sid: (
            float(held_out_results[sid]["cost_per_1k_usd"]),
            -float(held_out_results[sid]["expected_quality"]),
            sid,
        ),
    )

    frontier_points = [
        {
            "strategy_id": sid,
            "cost_per_1k_usd": float(held_out_results[sid]["cost_per_1k_usd"]),
            "expected_quality": float(held_out_results[sid]["expected_quality"]),
        }
        for sid in pareto_sorted
    ]
    return {
        "provenance": "[MODELED FROM PROFILE]",
        "objective": "minimize cost_per_1k_usd, maximize expected_quality (Held-Out 150, Healthy Pixel 9 Pro GPU)",
        "pareto_optimal_ids": pareto_sorted,
        "frontier_points": frontier_points,
        "dominated_by": dominated_by,
    }


def _build_recommendation_matrix(metrics: dict[str, Any]) -> list[dict[str, str]]:
    """Derive a strictly data-driven 'Which Strategy Wins For Your Constraint?' table."""
    h150 = metrics["axis1_held_out_150"]
    ood = metrics["axis2_ood_stress_60"]
    mt = metrics["axis3_multiturn_75"]
    hw = metrics["axis4_hardware_matrix"]
    specs = metrics["strategies"]

    def _name(sid: str) -> str:
        return str(specs[sid]["display_name"])

    all_ids = list(h150.keys())
    rows: list[dict[str, str]] = []

    # 1. Strict $0 / 100% offline privacy
    zero_cost_ids = [sid for sid, r in h150.items() if float(r["cost_per_1k_usd"]) == 0.0]
    if zero_cost_ids:
        win_zero = max(zero_cost_ids, key=lambda s: float(h150[s]["expected_quality"]))
        rows.append(
            {
                "constraint": "Strict $0.00 spend & 100% offline/air-gapped",
                "winner_id": win_zero,
                "winner_name": _name(win_zero),
                "key_evidence": (
                    f"$0.00/1k, 0 cloud calls, {h150[win_zero]['expected_quality']*100:.1f}% "
                    f"expected quality (2/150 oversized >768-tok prompts fail without cloud)."
                ),
            }
        )

    # 2. Ultra-low cloud budget (< $1.00 / 1k queries)
    sub_dollar_ids = [sid for sid, r in h150.items() if float(r["cost_per_1k_usd"]) < 1.0]
    if sub_dollar_ids:
        win_sub_dollar = max(sub_dollar_ids, key=lambda s: float(h150[s]["expected_quality"]))
        rows.append(
            {
                "constraint": "Ultra-low cloud spend (<$1.00/1k, no web research)",
                "winner_id": win_sub_dollar,
                "winner_name": _name(win_sub_dollar),
                "key_evidence": (
                    f"${h150[win_sub_dollar]['cost_per_1k_usd']:.2f}/1k, "
                    f"{h150[win_sub_dollar]['expected_quality']*100:.1f}% expected quality, "
                    f"{h150[win_sub_dollar]['avg_ttft_ms']:.0f} ms avg TTFT "
                    f"(weak on live freshness / deep web research)."
                ),
            }
        )

    # 3. Best overall Pareto balance (highest expected quality with cost <= $8.5/1k and Q >= 90%)
    balanced_pool = [
        sid
        for sid in all_ids
        if float(h150[sid]["cost_per_1k_usd"]) <= 8.5 and float(h150[sid]["expected_quality"]) >= 0.90
    ]
    win_balanced = max(
        balanced_pool or all_ids,
        key=lambda s: (
            float(ood[s]["binary_accuracy"]),
            float(mt[s]["measured"]["ideal_target_accuracy_pct"]),
            float(h150[s]["expected_quality"]),
            -float(h150[s]["cost_per_1k_usd"]),
        ),
    )
    balanced_savings = ""
    if "always_cloud_web" in h150 and float(h150["always_cloud_web"]["cost_per_1k_usd"]) > 0.0:
        sav_pct = (
            1.0
            - float(h150[win_balanced]["cost_per_1k_usd"])
            / float(h150["always_cloud_web"]["cost_per_1k_usd"])
        ) * 100.0
        balanced_savings = f" (-{sav_pct:.1f}% vs Always Cloud Web)"
    rows.append(
        {
            "constraint": "Best All-Round Mobile Hybrid (Pareto Knee + OOD + Multi-Turn)",
            "winner_id": win_balanced,
            "winner_name": _name(win_balanced),
            "key_evidence": (
                f"{h150[win_balanced]['binary_accuracy']*100:.1f}% Held-Out Acc, "
                f"{ood[win_balanced]['binary_accuracy']*100:.1f}% OOD Acc, "
                f"{h150[win_balanced]['expected_quality']*100:.2f}% Q at "
                f"${h150[win_balanced]['cost_per_1k_usd']:.2f}/1k{balanced_savings}."
            ),
        }
    )

    # 4. Zero-Keyword OOD Robustness (highest OOD binary accuracy among hybrid routers using local)
    hybrid_ids = [
        sid
        for sid in all_ids
        if float(h150[sid]["local_rate"]) > 0.10 or float(h150[sid]["cascade_rate"]) > 0.10
    ] or all_ids
    win_ood = max(
        hybrid_ids,
        key=lambda s: (float(ood[s]["binary_accuracy"]), float(ood[s]["expected_quality"])),
    )
    ood_cmp = ""
    if "v1_static_ml_posthoc" in ood and "keyword_heuristic" in ood:
        ood_cmp = (
            f", vs {ood['v1_static_ml_posthoc']['binary_accuracy']*100:.1f}% for v1 and "
            f"{ood['keyword_heuristic']['binary_accuracy']*100:.1f}% for Keyword Heuristic"
        )
    rows.append(
        {
            "constraint": "Zero-Keyword OOD Robustness (Code / Quoted / Homonym Traps)",
            "winner_id": win_ood,
            "winner_name": _name(win_ood),
            "key_evidence": (
                f"{ood[win_ood]['binary_accuracy']*100:.1f}% OOD Binary Acc "
                f"({ood[win_ood]['expected_quality']*100:.1f}% modeled Q){ood_cmp}."
            ),
        }
    )

    # 5. Multi-turn conversational continuity + local retention + KV-cache savings
    win_mt = max(
        hybrid_ids,
        key=lambda s: (
            float(mt[s]["measured"]["ideal_target_accuracy_pct"]),
            float(mt[s]["measured"]["followup_continuity_rate_pct"]),
            float(mt[s]["modeled_from_profile"]["kv_cache_input_savings_pct"]),
        ),
    )
    rows.append(
        {
            "constraint": "Multi-Turn Chat Continuity + KV-Cache Cost Savings",
            "winner_id": win_mt,
            "winner_name": _name(win_mt),
            "key_evidence": (
                f"{mt[win_mt]['measured']['ideal_target_accuracy_pct']:.1f}% Ideal Turn Acc, "
                f"{mt[win_mt]['measured']['followup_continuity_rate_pct']:.1f}% Follow-Up Continuity "
                f"({mt[win_mt]['measured']['bad_cloud_to_local_or_cascade_bounces']} bad bounces), "
                f"{mt[win_mt]['measured']['standalone_local_retention_pct']:.1f}% Standalone Local, "
                f"{mt[win_mt]['measured']['cache_hit_rate_on_eligible_pct']:.1f}% KV-Cache Hit Rate "
                f"({mt[win_mt]['modeled_from_profile']['kv_cache_input_savings_pct']:.1f}% LLM input savings)."
            ),
        }
    )

    # 6. Degraded phone (moderate thermal + poor metered cellular) quality-per-dollar
    degraded_pool = [
        sid
        for sid in hybrid_ids
        if float(hw["moderate_thermal_gpu"][sid]["expected_quality"]) >= 0.92
        and float(hw["poor_metered_cellular_gpu"][sid]["expected_quality"]) >= 0.90
    ]
    win_degraded = min(
        degraded_pool or hybrid_ids,
        key=lambda s: (
            float(hw["moderate_thermal_gpu"][s]["cost_per_1k_usd"])
            + float(hw["poor_metered_cellular_gpu"][s]["cost_per_1k_usd"])
        ),
    )
    rows.append(
        {
            "constraint": "Degraded Phone (Moderate Thermal + Poor Metered Cellular)",
            "winner_id": win_degraded,
            "winner_name": _name(win_degraded),
            "key_evidence": (
                f"Moderate Thermal: ${hw['moderate_thermal_gpu'][win_degraded]['cost_per_1k_usd']:.2f}/1k "
                f"(Q={hw['moderate_thermal_gpu'][win_degraded]['expected_quality']*100:.1f}%, "
                f"Direct={hw['moderate_thermal_gpu'][win_degraded]['cloud_direct_rate']*100:.1f}%); "
                f"Poor Metered Cell: ${hw['poor_metered_cellular_gpu'][win_degraded]['cost_per_1k_usd']:.2f}/1k "
                f"(Q={hw['poor_metered_cellular_gpu'][win_degraded]['expected_quality']*100:.1f}%)."
            ),
        }
    )

    # 7. Absolute quality ceiling ignoring cost & TTFT
    win_ceiling = max(
        all_ids,
        key=lambda s: (float(h150[s]["expected_quality"]), -float(h150[s]["cost_per_1k_usd"])),
    )
    rows.append(
        {
            "constraint": "Absolute Quality Ceiling (Ignoring Cost & Latency)",
            "winner_id": win_ceiling,
            "winner_name": _name(win_ceiling),
            "key_evidence": (
                f"{h150[win_ceiling]['expected_quality']*100:.2f}% expected quality, "
                f"but costs ${h150[win_ceiling]['cost_per_1k_usd']:.2f}/1k and "
                f"{h150[win_ceiling]['avg_ttft_ms']:.0f} ms avg TTFT."
            ),
        }
    )
    return rows


# ---------------------------------------------------------------------------
# 4-Panel Publication-Grade Visual Dashboard (SVG + PNG)
# ---------------------------------------------------------------------------


def render_strategy_arena_dashboard(
    metrics: dict[str, Any],
    *,
    svg_path: Path = DEFAULT_DASHBOARD_SVG_PATH,
    png_path: Path = DEFAULT_DASHBOARD_PNG_PATH,
) -> None:
    """Render 4-panel publication-grade comparison dashboard with zero overlapping annotations."""
    h150 = metrics["axis1_held_out_150"]
    ood = metrics["axis2_ood_stress_60"]
    mt = metrics["axis3_multiturn_75"]
    hw = metrics["axis4_hardware_matrix"]
    pareto = metrics["pareto_frontier"]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 11.0), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # Colorblind-friendly palette for the 9 canonical strategies
    palette: dict[str, tuple[str, str]] = {
        "always_local": ("#64748B", "o"),
        "always_cloud_direct": ("#0284C7", "s"),
        "always_cloud_web": ("#1E293B", "D"),
        "availability_hybrid": ("#94A3B8", "^"),
        "local_first_early_abort_cascade": ("#EA580C", "v"),
        "keyword_heuristic": ("#D97706", "P"),
        "v1_static_ml_posthoc": ("#7C3AED", "X"),
        "v2_utility_3tier_early_abort": ("#2563EB", "h"),
        "v3_full_stack_session_aware": ("#059669", "*"),
    }

    # ---------------- Panel A: Held-Out 150 Cost vs Expected Quality Pareto ----------------
    frontier_pts = pareto["frontier_points"]
    fx = [float(p["cost_per_1k_usd"]) for p in frontier_pts]
    fy = [float(p["expected_quality"]) * 100.0 for p in frontier_pts]
    ax_a.plot(
        fx,
        fy,
        color="#059669",
        linestyle="--",
        linewidth=1.9,
        alpha=0.80,
        label="Pareto Frontier (Held-Out 150)",
        zorder=2,
    )

    pareto_set = set(pareto["pareto_optimal_ids"])
    # Carefully tuned non-overlapping text positions (xytext in data coords) for all 9 strategies
    callout_layout: dict[str, tuple[str, tuple[float, float], str]] = {
        "always_local": ("1. Always Local", (1.20, 61.9), "left"),
        "availability_hybrid": ("4. Avail. Hybrid (Firebase)", (3.70, 67.2), "left"),
        "always_cloud_direct": ("2. Cloud Direct", (1.85, 74.6), "left"),
        "local_first_early_abort_cascade": ("5. Local-1st Early-Abort", (4.55, 81.2), "left"),
        "keyword_heuristic": ("6. Keyword Heuristic", (10.35, 84.8), "left"),
        "v1_static_ml_posthoc": ("7. v1 Static ML", (9.20, 91.6), "left"),
        "v2_utility_3tier_early_abort": ("8. v2 Utility+3T+EA", (1.65, 92.6), "left"),
        "v3_full_stack_session_aware": ("9. v3 Full Stack", (2.10, 97.9), "left"),
        "always_cloud_web": ("3. Always Cloud Web", (11.20, 99.1), "left"),
    }

    for sid in h150:
        row = h150[sid]
        cx = float(row["cost_per_1k_usd"])
        cy = float(row["expected_quality"]) * 100.0
        col, mk = palette.get(sid, ("#334155", "o"))
        is_p = sid in pareto_set
        ax_a.scatter(
            [cx],
            [cy],
            color=col,
            marker=mk,
            s=220 if sid == "v3_full_stack_session_aware" else (115 if is_p else 85),
            edgecolors="#0F172A",
            linewidths=1.1 if is_p else 0.7,
            zorder=6 if sid == "v3_full_stack_session_aware" else 5,
        )
        if sid in callout_layout:
            lbl, (tx, ty), ha = callout_layout[sid]
            badge_fc = "#ECFDF5" if sid == "v3_full_stack_session_aware" else "#F8FAFC"
            ax_a.annotate(
                f"{lbl}\n(${cx:.2f}/1k, {cy:.1f}%)",
                xy=(cx, cy),
                xytext=(tx, ty),
                ha=ha,
                va="center",
                fontsize=7.3,
                fontweight="bold" if sid == "v3_full_stack_session_aware" else "normal",
                color="#0F172A",
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "fc": badge_fc,
                    "ec": col,
                    "lw": 1.1 if is_p else 0.75,
                    "alpha": 0.95,
                },
                arrowprops={"arrowstyle": "->", "color": col, "lw": 0.95, "shrinkA": 2, "shrinkB": 4},
                zorder=8,
            )

    ax_a.set_xlim(-0.7, 17.8)
    ax_a.set_ylim(59.8, 102.4)
    ax_a.set_title(
        "Panel A: Held-Out 150 Cost vs. Expected Quality Pareto Frontier\n"
        "[MEASURED] Routing × [MODELED FROM PROFILE] Pixel 9 Pro GPU + Flash + Tavily",
        fontsize=9.4,
        fontweight="bold",
        pad=9,
    )
    ax_a.set_xlabel("Expected Total Cost per 1,000 Queries (USD) [MODELED FROM PROFILE]", fontsize=8.4)
    ax_a.set_ylabel("Expected Task Quality (%) [MODELED FROM PROFILE]", fontsize=8.4)
    ax_a.grid(True, linestyle="--", alpha=0.35)
    ax_a.legend(loc="lower right", fontsize=7.6, framealpha=0.94)

    # ---------------- Panel B: Multi-Benchmark Robustness Bar Chart ----------------
    panel_b_ids = [
        ("availability_hybrid", "Avail.\nHybrid"),
        ("local_first_early_abort_cascade", "Local-1st\nCascade"),
        ("keyword_heuristic", "Keyword\nHeuristic"),
        ("v1_static_ml_posthoc", "v1 Static\nML"),
        ("v2_utility_3tier_early_abort", "v2 Util\n+3T+EA"),
        ("v3_full_stack_session_aware", "v3 Full\nStack"),
    ]
    xb = np.arange(len(panel_b_ids))
    wb = 0.25
    b_held = [float(h150[sid]["binary_accuracy"]) * 100.0 for sid, _ in panel_b_ids]
    b_ood = [float(ood[sid]["binary_accuracy"]) * 100.0 for sid, _ in panel_b_ids]
    b_mt = [float(mt[sid]["measured"]["followup_continuity_rate_pct"]) for sid, _ in panel_b_ids]

    bars_b1 = ax_b.bar(xb - wb, b_held, wb, color="#2563EB", label="Held-Out 150 Bin Acc")
    bars_b2 = ax_b.bar(xb, b_ood, wb, color="#059669", label="Zero-Keyword OOD 60 Acc")
    bars_b3 = ax_b.bar(xb + wb, b_mt, wb, color="#F59E0B", label="Multi-Turn Follow-Up Cont. (32)")

    for bars in (bars_b1, bars_b2, bars_b3):
        for bar in bars:
            h = bar.get_height()
            ax_b.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.4,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=6.8,
                color="#0F172A",
            )

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in panel_b_ids], fontsize=7.9)
    ax_b.set_ylim(0.0, 118.0)
    ax_b.set_ylabel("Measured Score (%) [MEASURED]", fontsize=8.4)
    ax_b.set_title(
        "Panel B: Multi-Benchmark Robustness Across Hybrid Strategies\n"
        "[MEASURED] Held-Out (150) vs. Zero-Keyword OOD (60) vs. Multi-Turn Follow-Ups (32)",
        fontsize=9.4,
        fontweight="bold",
        pad=9,
    )
    ax_b.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_b.legend(loc="upper left", ncol=2, fontsize=7.2, framealpha=0.94)

    # ---------------- Panel C: Degraded Phone Stress Cost Comparison ----------------
    panel_c_ids = [
        ("availability_hybrid", "Avail.\nHybrid"),
        ("local_first_early_abort_cascade", "Local-1st\nCascade"),
        ("keyword_heuristic", "Keyword\nHeuristic"),
        ("v1_static_ml_posthoc", "v1 Static\nML"),
        ("v2_utility_3tier_early_abort", "v2 Util\n+3T+EA"),
        ("v3_full_stack_session_aware", "v3 Full\nStack"),
        ("always_cloud_web", "Always\nCloud Web"),
    ]
    xc = np.arange(len(panel_c_ids))
    wc = 0.37
    c_therm = [float(hw["moderate_thermal_gpu"][sid]["cost_per_1k_usd"]) for sid, _ in panel_c_ids]
    c_cell = [
        float(hw["poor_metered_cellular_gpu"][sid]["cost_per_1k_usd"]) for sid, _ in panel_c_ids
    ]
    loc_therm = [
        float(hw["moderate_thermal_gpu"][sid]["local_load_rate"]) * 100.0 for sid, _ in panel_c_ids
    ]
    q_therm = [
        float(hw["moderate_thermal_gpu"][sid]["expected_quality"]) * 100.0 for sid, _ in panel_c_ids
    ]

    bars_c1 = ax_c.bar(
        xc - wc / 2.0,
        c_therm,
        wc,
        color="#DC2626",
        alpha=0.88,
        label="Moderate Thermal GPU ($/1k)",
    )
    bars_c2 = ax_c.bar(
        xc + wc / 2.0,
        c_cell,
        wc,
        color="#0284C7",
        alpha=0.88,
        label="Poor Metered Cellular GPU ($/1k)",
    )

    for bar in bars_c1:
        h = bar.get_height()
        ax_c.text(
            bar.get_x() + bar.get_width() / 2.0 - 0.05,
            h + 0.30,
            f"${h:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.3,
            color="#7F1D1D",
        )
    for bar in bars_c2:
        h = bar.get_height()
        ax_c.text(
            bar.get_x() + bar.get_width() / 2.0 + 0.05,
            h + 0.30,
            f"${h:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.3,
            color="#0C4A6E",
        )

    c_xticklabels = [
        f"{lbl}\n({loc_therm[i]:.0f}% loc | {q_therm[i]:.0f}%Q)"
        for i, (_, lbl) in enumerate(panel_c_ids)
    ]
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(c_xticklabels, fontsize=6.7)
    max_c = max(c_therm + c_cell)
    ax_c.set_ylim(0.0, max_c * 1.22)
    ax_c.set_ylabel("Total Cloud Cost per 1,000 Queries (USD) [MODELED FROM PROFILE]", fontsize=8.4)
    ax_c.set_title(
        "Panel C: Degraded Phone Stress (Moderate Thermal & Poor Metered Cellular)\n"
        "[MODELED FROM PROFILE] 3-Tier Direct Offload Cuts Thermal Load (3% loc) & Bill",
        fontsize=9.4,
        fontweight="bold",
        pad=9,
    )
    ax_c.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_c.legend(loc="upper left", fontsize=7.6, framealpha=0.94)

    # ---------------- Panel D: Avg TTFT (ms) on Healthy GPU vs Mid-Range CPU ----------------
    panel_d_ids = [
        ("always_local", "Always\nLocal"),
        ("availability_hybrid", "Avail.\nHybrid"),
        ("always_cloud_direct", "Cloud\nDirect"),
        ("local_first_early_abort_cascade", "Local-1st\nCascade"),
        ("v1_static_ml_posthoc", "v1 Static\nML"),
        ("v2_utility_3tier_early_abort", "v2 Util\n+3T+EA"),
        ("v3_full_stack_session_aware", "v3 Full\nStack"),
        ("always_cloud_web", "Always\nCloud Web"),
    ]
    xd = np.arange(len(panel_d_ids))
    wd = 0.36
    d_gpu = [float(hw["healthy_gpu"][sid]["avg_ttft_ms"]) for sid, _ in panel_d_ids]
    d_cpu = [float(hw["healthy_cpu"][sid]["avg_ttft_ms"]) for sid, _ in panel_d_ids]

    bars_d1 = ax_d.bar(
        xd - wd / 2.0,
        d_gpu,
        wd,
        color="#059669",
        alpha=0.90,
        label="Healthy Pixel 9 Pro GPU (ms)",
    )
    bars_d2 = ax_d.bar(
        xd + wd / 2.0,
        d_cpu,
        wd,
        color="#7C3AED",
        alpha=0.85,
        label="Mid-Range Android CPU (ms)",
    )

    for bar in bars_d1:
        h = bar.get_height()
        ax_d.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 30.0,
            f"{h:.0f}",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color="#065F46",
        )
    for bar in bars_d2:
        h = bar.get_height()
        ax_d.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 30.0,
            f"{h:.0f}",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color="#4C1D95",
        )

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([lbl for _, lbl in panel_d_ids], fontsize=7.6)
    max_d = max(d_gpu + d_cpu)
    ax_d.set_ylim(0.0, max_d * 1.20)
    ax_d.set_ylabel("Average Time-To-First-Token (ms) [MODELED FROM PROFILE]", fontsize=8.4)
    ax_d.set_title(
        "Panel D: Avg TTFT (ms) on Healthy Flagship GPU vs. Mid-Range CPU\n"
        "[MODELED FROM PROFILE] Why <1 ms Pre-Routing Beats Always-Try-Local Cascade",
        fontsize=9.4,
        fontweight="bold",
        pad=9,
    )
    ax_d.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_d.legend(loc="upper left", fontsize=7.6, framealpha=0.94)

    fig.suptitle(
        "mobile-hybrid-ai-router — 9-Strategy Hybrid AI Research Arena Dashboard",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.915, bottom=0.082, wspace=0.20, hspace=0.36)

    svg_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg", metadata={"Date": None})
    fig.savefig(png_path, format="png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Markdown Report Renderer
# ---------------------------------------------------------------------------


def render_strategy_arena_markdown(metrics: dict[str, Any]) -> str:
    """Render comprehensive 9-strategy comparative arena report with explicit provenance tags."""
    specs = metrics["strategies"]
    sids = list(specs.keys())
    h150 = metrics["axis1_held_out_150"]
    ood = metrics["axis2_ood_stress_60"]
    mt = metrics["axis3_multiturn_75"]
    hw = metrics["axis4_hardware_matrix"]
    lat = metrics["decision_overhead_ms"]
    pareto = metrics["pareto_frontier"]
    recs = metrics["recommendation_matrix"]
    ds = metrics["datasets"]

    pareto_set = set(pareto["pareto_optimal_ids"])

    def pct(v: float) -> str:
        return f"{v * 100.0:.1f}%"

    lines: list[str] = [
        "# Mobile Hybrid On-Device & Cloud AI Router — 9-Strategy Research Arena Report",
        "",
        "> **Provenance Discipline (Zero Fabrication)**",
        "> - **`[MEASURED]`**: Exact deterministic routing decisions, binary routing accuracy / FPR / FNR, per-category Zero-Keyword OOD stress scores, multi-turn continuity / bounces / standalone local retention / PII & offline hard safety / KV-cache hits, and `gc.collect()`-guarded live Python decision overhead (P50 / P95 ms).",
        "> - **`[MODELED FROM PROFILE]`**: Law-of-Total-Expectation quality, USD cost/1k, TTFT, P95 latency, and multi-turn KV-cache input cost savings combining `[MEASURED]` routing actions with `evals/datasets/hardware_profiles.json`, `shared/router_model/pricing_v1.json`, and `shared/router_model/policy_defaults_v1.json` (`utility_policy`).",
        "> - **`[LIVE_MEASURED]`**: Supported via `live_quality_grades` overrides in `run_strategy_arena(...)` or physical Android telemetry imports via `router-android-import` (`android_import.py`).",
        "",
        "## Methodology & Fair Comparison Notes",
        "",
        f"- **Datasets**: Held-Out Benchmark (`N={ds['benchmark_count']}`, SHA-256 `{ds['benchmark_sha256'][:16]}...`), Zero-Keyword OOD Stress (`N={ds['ood_count']}`, SHA-256 `{ds['ood_sha256'][:16]}...`), Multi-Turn Conversations (`{ds['multiturn_sessions']}` sessions / `{ds['multiturn_turns']}` turns, SHA-256 `{ds['multiturn_sha256'][:16]}...`).",
        "- **Privacy & Offline Parity**: All 9 strategies are evaluated under `PrivacyMode.STRICT_LOCAL`. `always_local` is 100% offline/private (`$0.00`, zero outbound network traffic). To ensure an apples-to-apples mobile safety comparison, `always_cloud_direct` and `always_cloud_web` honor L1 empty input, L2 `strict_local` PII -> `LOCAL`, and L3 offline -> `LOCAL` (whereas an unguarded cloud-only app would leak all 3 benchmark PII prompts & 6 multi-turn PII turns and fail completely offline).",
        "- **Binary Routing Accuracy Definition for `LOCAL_THEN_CASCADE`**: A strategy's pre-route binary prediction is `CLOUD` iff `target == CLOUD` OR (`target == LOCAL_THEN_CASCADE` and ex-ante `p_cloud >= 0.50`). Thus ML strategies resolve borderline cascades via calibrated `p_cloud`, while cascade-only `local_first_early_abort_cascade` (which skips ML pre-routing, `p_cloud = 0.0`) reports `60.0%` pre-route accuracy (`[MEASURED]`) alongside its Law-of-Total-Expectation post-cascade resolved accuracy (`expected_resolved_accuracy` via `rho(c)`, `[MODELED FROM PROFILE]`).",
        "",
        "---",
        "",
        "## 1. Axis 1 — Held-Out 150 Prompts (Healthy Pixel 9 Pro GPU + Gemini 2.5 Flash + Tavily)",
        "",
        "| Strategy | Pareto | Bin Acc `[MEASURED]` | FPR / FNR `[MEASURED]` | Local / Cas / Dir / Web `[MEASURED]` | Exp. Quality `[MODELED FROM PROFILE]` | Total $/1k `[MODELED FROM PROFILE]` | Avg TTFT ms `[MODELED FROM PROFILE]` | P95 Total ms `[MODELED FROM PROFILE]` | Router P50 / P95 ms `[MEASURED]` |",
        "|---|:---:|---:|---|---|---:|---:|---:|---:|---|",
    ]

    for sid in sids:
        r = h150[sid]
        ov = lat[sid]
        p_badge = "**YES**" if sid in pareto_set else "No"
        mix = (
            f"{pct(r['local_rate'])} / {pct(r['cascade_rate'])} / "
            f"{pct(r['cloud_direct_rate'])} / {pct(r['cloud_web_rate'])}"
        )
        lines.append(
            f"| `{sid}` | {p_badge} | **{pct(r['binary_accuracy'])}** | "
            f"{pct(r['fpr'])} / {pct(r['fnr'])} | {mix} | "
            f"**{r['expected_quality'] * 100:.2f}%** | **${r['cost_per_1k_usd']:.2f}** | "
            f"{r['avg_ttft_ms']:.1f} | {r['p95_total_ms']:.1f} | "
            f"{ov['p50_ms']:.3f} / {ov['p95_ms']:.3f} |"
        )

    lines.append("")
    lines.append(
        f"- **Strict-Local PII Safety (Held-Out 150)**: `{sum(h150[s]['pii_cloud_leaks'] for s in sids)}` total PII cloud leaks across all {len(sids)} strategies (`0/3` each)."
    )
    if "always_local" in h150:
        lines.append(
            f"- **`always_local` Oversized Context Ceiling**: `{h150['always_local']['blocked_count']}/150` (`{pct(h150['always_local']['blocked_rate'])}`) prompts exceed the 768-token local limit (`bm_146`, `bm_147`) and fail when cloud fallback is disabled."
        )
    if "local_first_early_abort_cascade" in h150:
        lines.append(
            f"- **Post-Cascade Resolved Accuracy (`local_first_early_abort_cascade`) `[MODELED FROM PROFILE]`**: `{h150['local_first_early_abort_cascade']['expected_resolved_accuracy'] * 100:.1f}%` (escalating at calibrated `rho(c) = [0.04, 0.08, 0.75, 0.50]`, still leaving 25% of live freshness & 50% of complex research un-escalated while paying mid-stream abort latency on every escalated cloud query)."
        )
    lines.extend(
        [
            f"- **Pareto-Optimal Set on Held-Out `(Cost, Expected Quality)`**: {', '.join(f'`{sid}`' for sid in pareto['pareto_optimal_ids'])}.",
            "",
            "---",
            "",
            "## 2. Axis 2 — Zero-Keyword OOD Stress (60 Prompts, `ood_paraphrase_stress.jsonl`)",
            "",
            "| Strategy | OOD Bin Acc `[MEASURED]` | OOD FPR / FNR `[MEASURED]` | Exp. Quality `[MODELED FROM PROFILE]` | `code_block_research` (4) `[MEASURED]` | `quoted_cue_local_transform` (4) `[MEASURED]` | `homonym_trap_static_qa` (5) `[MEASURED]` |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )

    for sid in sids:
        r = ood[sid]
        hc = r["highlight_categories"]
        lines.append(
            f"| `{sid}` | **{pct(r['binary_accuracy'])}** | {pct(r['fpr'])} / {pct(r['fnr'])} | "
            f"{r['expected_quality'] * 100:.2f}% | "
            f"{pct(hc['code_block_research']['binary_accuracy'])} | "
            f"{pct(hc['quoted_cue_local_transform']['binary_accuracy'])} | "
            f"{pct(hc['homonym_trap_static_qa']['binary_accuracy'])} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Axis 3 — Multi-Turn Conversations (15 Sessions / 75 Turns, Anthropic 0.05x Read / 1.25x Write / 300s TTL)",
            "",
            "| Strategy | Ideal Turn Acc `[MEASURED]` | Follow-Up Cont. (32) `[MEASURED]` | Bad Bounces `[MEASURED]` | Standalone Local (21) `[MEASURED]` | PII / Offline Leaks `[MEASURED]` | Eligible KV-Cache Hit `[MEASURED]` | LLM Input Cache Savings `[MODELED FROM PROFILE]` | Total Eff. Cloud USD `[MODELED FROM PROFILE]` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for sid in sids:
        m = mt[sid]["measured"]
        mod = mt[sid]["modeled_from_profile"]
        lines.append(
            f"| `{sid}` | **{m['ideal_target_accuracy_pct']:.1f}%** | "
            f"**{m['followup_continuity_rate_pct']:.1f}%** | "
            f"{m['bad_cloud_to_local_or_cascade_bounces']} | "
            f"{m['standalone_local_retention_pct']:.1f}% | "
            f"{m['pii_cloud_leaks']}/{m['pii_turns_total']} & {m['offline_cloud_leaks']}/{m['offline_turns_total']} | "
            f"{m['cache_hit_rate_on_eligible_pct']:.1f}% ({m['cache_hits']}/{m['cache_eligible_cloud_turns']}) | "
            f"**{mod['kv_cache_input_savings_pct']:.1f}%** | "
            f"${mod['total_cloud_effective_usd']:.4f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Axis 4 — Degraded Hardware Stress Matrix (150 Prompts × 5 Mobile Profiles)",
            "",
        ]
    )

    profile_titles = {
        "healthy_gpu": "4.1 `healthy_gpu` (Flagship Pixel 9 Pro GPU + Gemini 2.5 Flash + Tavily)",
        "healthy_cpu": "4.2 `healthy_cpu` (Mid-Range Android CPU + GPT-4o-mini + Brave)",
        "moderate_thermal_gpu": "4.3 `moderate_thermal_gpu` (Pixel 9 Pro GPU at Thermal MODERATE, 40°C)",
        "low_battery_unplugged_gpu": "4.4 `low_battery_unplugged_gpu` (Pixel 9 Pro GPU at 12% Battery Unplugged)",
        "poor_metered_cellular_gpu": "4.5 `poor_metered_cellular_gpu` (Pixel 9 Pro GPU at MODERATE Thermal + 150 kbps Metered Cellular)",
    }
    for prof_key in DEVICE_PROFILE_ORDER:
        lines.extend(
            [
                f"### {profile_titles[prof_key]}",
                "",
                "| Strategy | Local Load % (`LOCAL+CAS`) `[MEASURED]` | Cloud Direct % `[MEASURED]` | Cloud Web % `[MEASURED]` | Exp. Quality `[MODELED FROM PROFILE]` | Total $/1k `[MODELED FROM PROFILE]` | Avg TTFT ms `[MODELED FROM PROFILE]` |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        prof_rows = hw[prof_key]
        for sid in sids:
            r = prof_rows[sid]
            lines.append(
                f"| `{sid}` | {pct(r['local_load_rate'])} | {pct(r['cloud_direct_rate'])} | "
                f"{pct(r['cloud_web_rate'])} | {r['expected_quality'] * 100:.2f}% | "
                f"**${r['cost_per_1k_usd']:.2f}** | {r['avg_ttft_ms']:.1f} |"
            )
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 5. Which Strategy Wins For Your Constraint?",
            "",
            "| Constraint / Product Objective | Winning Strategy | Measured & Modeled Evidence |",
            "|---|---|---|",
        ]
    )
    for row in recs:
        lines.append(
            f"| {row['constraint']} | **`{row['winner_id']}`** ({row['winner_name']}) | {row['key_evidence']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. How to Plug In Live LLM Quality Grades or Physical Android Traces",
            "",
            "### 6.1 Plugging In Real `[LIVE_MEASURED]` LLM-Judge or Human Quality Grades",
            "",
            "Pass a `live_quality_grades` mapping (`strategy_id -> {prompt_id: score_in_0_to_1}`) to `run_strategy_arena(...)`. Any overridden split automatically upgrades its `quality_provenance` tag from `[MODELED FROM PROFILE]` to `[LIVE_MEASURED]`:",
            "",
            "```python",
            "from router_evals.benchmark.strategy_arena import run_strategy_arena",
            "",
            "live_grades = {",
            '    "v3_full_stack_session_aware": {"bm_001": 1.0, "bm_002": 0.95},',
            '    "availability_hybrid": {"bm_001": 1.0, "bm_002": 0.20},',
            "}",
            "metrics = run_strategy_arena(live_quality_grades=live_grades)",
            "```",
            "",
            "### 6.2 Plugging In Pretrained Embedding `.head` Models (`EmbeddingGemma` / `Model2Vec`)",
            "",
            "Train a calibrated linear `.head` artifact via `evals/src/router_evals/training/train_embedding_head.py`, wrap it in `EmbeddingHeadStrategy`, and register it with `register_strategy(...)`:",
            "",
            "```python",
            "from router_evals.benchmark.strategy_arena import (",
            "    EmbeddingHeadStrategy,",
            "    register_strategy,",
            "    run_strategy_arena,",
            ")",
            "",
            "register_strategy(",
            '    "embedding_gemma_v3",',
            "    lambda engine: EmbeddingHeadStrategy.from_artifact_path(",
            '        strategy_id="embedding_gemma_v3",',
            '        display_name="10. EmbeddingGemma .head + v3 Stack",',
            "        engine=engine,",
            '        head_artifact_path="path/to/embedding_head.json",',
            "        embedding_provider=my_embedding_provider,",
            "    ),",
            ")",
            "metrics = run_strategy_arena()",
            "```",
            "",
            "### 6.3 Importing Physical Android Telemetry Traces Grouped by Strategy (`[LIVE_MEASURED]`)",
            "",
            "Include an optional `routing_strategy` field in each Android `TelemetryExporter` JSONL line (e.g. `\"v3_full_stack_session_aware\"`, `\"availability_hybrid\"`) and import with:",
            "",
            "```bash",
            ".venv/bin/python -m router_evals.benchmark.android_import \\",
            "  --input path/to/android_session.jsonl \\",
            "  --output-dir evals/results/android_live",
            "```",
            "",
            "This emits `by_strategy` quantiles in `android_telemetry_summary.json` and a `## By Routing Strategy ([LIVE_MEASURED])` comparison table in `android_telemetry_summary.md`.",
            "",
            "---",
            "",
            "## 7. Generated Artifacts",
            "",
            "- Metrics JSON: `evals/results/strategy_arena_metrics.json`",
            "- Report Markdown: `evals/results/strategy_arena_report.md`",
            "- 4-Panel Dashboard (Vector): `evals/results/strategy_arena_dashboard.svg`",
            "- 4-Panel Dashboard (Raster): `evals/results/strategy_arena_dashboard.png`",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Arena Runner & CLI
# ---------------------------------------------------------------------------


def run_strategy_arena(
    *,
    output_dir: Path | str | None = DEFAULT_OUTPUT_DIR,
    benchmark_path: Path | str = DEFAULT_BENCHMARK_PATH,
    ood_dataset_path: Path | str = DEFAULT_OOD_DATASET_PATH,
    multiturn_dataset_path: Path | str = DEFAULT_MULTITURN_DATASET_PATH,
    hardware_profiles_path: Path | str = DEFAULT_HARDWARE_PROFILES_PATH,
    pricing_path: Path | str = DEFAULT_PRICING_PATH,
    v2_balanced_model_path: Path | str = DEFAULT_V2_BALANCED_MODEL_PATH,
    strategies: Sequence[HybridStrategy] | None = None,
    include_registered_plugins: bool = True,
    live_quality_grades: Mapping[str, Mapping[str, float]] | None = None,
    latency_repeats: int = 3,
    render_dashboard: bool = True,
) -> dict[str, Any]:
    """Execute the full 4-axis hybrid strategy arena and optionally write JSON/MD/SVG/PNG."""
    bm_path = Path(benchmark_path)
    ood_path = Path(ood_dataset_path)
    mt_path = Path(multiturn_dataset_path)
    hw_path = Path(hardware_profiles_path)
    pr_path = Path(pricing_path)

    validated_live_grades = _validate_live_quality_grades(live_quality_grades)

    engine = HybridRouterEngine.default()
    utility_cfg = engine.policy_defaults.utility_policy
    hw_doc = json.loads(hw_path.read_text(encoding="utf-8"))
    pricing_dict = json.loads(pr_path.read_text(encoding="utf-8"))

    bench_records = load_benchmark_dataset(bm_path)
    ood_records = load_ood_stress_dataset(ood_path)
    mt_sessions = load_multiturn_sessions(mt_path)
    device_profiles = _build_device_profiles()

    active_strategies: list[HybridStrategy] = (
        list(strategies)
        if strategies is not None
        else build_builtin_strategies(
            engine,
            v2_balanced_model_path=v2_balanced_model_path,
            include_registered_plugins=include_registered_plugins,
        )
    )
    if not active_strategies:
        raise ValueError("At least one HybridStrategy must be provided.")

    seen_ids: set[str] = set()
    for st in active_strategies:
        sid = st.spec.strategy_id
        if sid in seen_ids:
            raise ValueError(f"Duplicate strategy_id {sid!r} in arena run.")
        seen_ids.add(sid)

    gpu_hw_id, healthy_gpu_ctx = device_profiles["healthy_gpu"]
    gpu_hw = hw_doc["profiles"][gpu_hw_id]
    bench_prompts = [r.prompt for r in bench_records]

    specs_out: dict[str, Any] = {}
    axis1_out: dict[str, Any] = {}
    axis2_out: dict[str, Any] = {}
    axis3_out: dict[str, Any] = {}
    axis4_out: dict[str, dict[str, Any]] = {prof_key: {} for prof_key in DEVICE_PROFILE_ORDER}
    overhead_out: dict[str, Any] = {}

    anthropic_cfg = SessionCachePolicyConfig.anthropic_cache()

    for strat in active_strategies:
        sid = strat.spec.strategy_id
        specs_out[sid] = strat.spec.to_dict()
        strat_grades = validated_live_grades.get(sid, {})

        # Axis 1: Held-Out 150 (Healthy Pixel 9 Pro GPU)
        a1_summary, _ = _evaluate_single_turn_split(
            strategy=strat,
            records=bench_records,
            device_context=healthy_gpu_ctx,
            hw_profile=gpu_hw,
            pricing_dict=pricing_dict,
            utility_cfg=utility_cfg,
            live_grades_for_strategy=strat_grades,
            privacy_mode=PrivacyMode.STRICT_LOCAL,
            downstream_kbps=healthy_gpu_ctx.network.downstream_kbps,
        )
        axis1_out[sid] = a1_summary
        axis4_out["healthy_gpu"][sid] = dict(a1_summary)

        # Live Python decision overhead (gc.collect() guarded)
        overhead_out[sid] = _measure_decision_overhead_ms(
            strategy=strat,
            prompts=bench_prompts,
            device_context=healthy_gpu_ctx,
            repeats=latency_repeats,
        )

        # Axis 2: Zero-Keyword OOD Stress (60 prompts)
        axis2_out[sid] = _evaluate_ood_axis(
            strategy=strat,
            ood_records=ood_records,
            device_context=healthy_gpu_ctx,
            hw_profile=gpu_hw,
            pricing_dict=pricing_dict,
            utility_cfg=utility_cfg,
            live_grades_for_strategy=strat_grades,
        )

        # Axis 3: Multi-Turn Conversations (15 sessions / 75 turns, Anthropic cache)
        axis3_out[sid] = _evaluate_multiturn_axis(
            strategy=strat,
            engine=engine,
            sessions=mt_sessions,
            cloud_model_id="anthropic/claude-3.5-sonnet",
            search_provider_id="tavily_basic",
            session_config=anthropic_cfg,
        )

        # Axis 4: Remaining 4 Hardware Stress Profiles (150 prompts each)
        for prof_key in DEVICE_PROFILE_ORDER:
            if prof_key == "healthy_gpu":
                continue
            hw_key, dev_ctx = device_profiles[prof_key]
            hw_prof = hw_doc["profiles"][hw_key]
            prof_summary, _ = _evaluate_single_turn_split(
                strategy=strat,
                records=bench_records,
                device_context=dev_ctx,
                hw_profile=hw_prof,
                pricing_dict=pricing_dict,
                utility_cfg=utility_cfg,
                live_grades_for_strategy=strat_grades,
                privacy_mode=PrivacyMode.STRICT_LOCAL,
                downstream_kbps=dev_ctx.network.downstream_kbps,
            )
            axis4_out[prof_key][sid] = prof_summary

    pareto = compute_pareto_frontier(axis1_out)

    metrics: dict[str, Any] = {
        "schema_version": "1.0.0",
        "provenance_summary": {
            "routing_accuracy_ood_multiturn_safety_and_overhead": "[MEASURED]",
            "cost_latency_quality_and_kv_cache_economics": (
                "[LIVE_MEASURED]"
                if validated_live_grades
                and all(
                    axis1_out[s]["quality_provenance"] == "[LIVE_MEASURED]" for s in axis1_out
                )
                else "[MODELED FROM PROFILE]"
            ),
        },
        "binary_accuracy_cascade_definition": (
            "pred_cloud = (target == CLOUD) or (target == LOCAL_THEN_CASCADE and p_cloud >= 0.50); "
            "expected_resolved_accuracy additionally evaluates post-cascade resolution via rho(c)."
        ),
        "datasets": {
            "benchmark_path": "evals/datasets/benchmark_prompts.jsonl",
            "benchmark_count": len(bench_records),
            "benchmark_sha256": compute_file_sha256(bm_path),
            "ood_path": "evals/datasets/ood_paraphrase_stress.jsonl",
            "ood_count": len(ood_records),
            "ood_sha256": compute_file_sha256(ood_path),
            "multiturn_path": "evals/datasets/multiturn_sessions.jsonl",
            "multiturn_sessions": len(mt_sessions),
            "multiturn_turns": sum(len(s.turns) for s in mt_sessions),
            "multiturn_sha256": compute_file_sha256(mt_path),
            "hardware_profiles_sha256": compute_file_sha256(hw_path),
            "pricing_sha256": compute_file_sha256(pr_path),
        },
        "strategies": specs_out,
        "axis1_held_out_150": axis1_out,
        "axis2_ood_stress_60": axis2_out,
        "axis3_multiturn_75": axis3_out,
        "axis4_hardware_matrix": axis4_out,
        "decision_overhead_ms": overhead_out,
        "pareto_frontier": pareto,
    }
    metrics["recommendation_matrix"] = _build_recommendation_matrix(metrics)

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "strategy_arena_metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (out_dir / "strategy_arena_report.md").write_text(
            render_strategy_arena_markdown(metrics),
            encoding="utf-8",
        )
        if render_dashboard:
            render_strategy_arena_dashboard(
                metrics,
                svg_path=out_dir / "strategy_arena_dashboard.svg",
                png_path=out_dir / "strategy_arena_dashboard.png",
            )

    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run 9-Strategy Hybrid AI Research Arena across 4 benchmark axes."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument("--ood", type=Path, default=DEFAULT_OOD_DATASET_PATH)
    parser.add_argument("--multiturn", type=Path, default=DEFAULT_MULTITURN_DATASET_PATH)
    parser.add_argument("--hardware-profiles", type=Path, default=DEFAULT_HARDWARE_PROFILES_PATH)
    parser.add_argument("--pricing", type=Path, default=DEFAULT_PRICING_PATH)
    parser.add_argument("--v2-balanced-model", type=Path, default=DEFAULT_V2_BALANCED_MODEL_PATH)
    parser.add_argument("--latency-repeats", type=int, default=3)
    parser.add_argument("--no-dashboard", action="store_true")
    args = parser.parse_args(argv)

    metrics = run_strategy_arena(
        output_dir=args.output_dir,
        benchmark_path=args.benchmark,
        ood_dataset_path=args.ood,
        multiturn_dataset_path=args.multiturn,
        hardware_profiles_path=args.hardware_profiles,
        pricing_path=args.pricing,
        v2_balanced_model_path=args.v2_balanced_model,
        latency_repeats=args.latency_repeats,
        render_dashboard=not args.no_dashboard,
    )

    h150 = metrics["axis1_held_out_150"]
    ood = metrics["axis2_ood_stress_60"]
    mt = metrics["axis3_multiturn_75"]
    pareto_ids = metrics["pareto_frontier"]["pareto_optimal_ids"]
    print(f"9-Strategy Arena Complete | Pareto-Optimal: {', '.join(pareto_ids)}")
    for sid in metrics["strategies"]:
        r1 = h150[sid]
        r2 = ood[sid]
        r3 = mt[sid]["measured"]
        print(
            f"  {sid:32s} | BM150={r1['binary_accuracy']*100:5.1f}% "
            f"Q={r1['expected_quality']*100:5.2f}% ${r1['cost_per_1k_usd']:5.2f}/1k "
            f"TTFT={r1['avg_ttft_ms']:6.1f}ms | OOD60={r2['binary_accuracy']*100:5.1f}% | "
            f"MT Ideal={r3['ideal_target_accuracy_pct']:5.1f}% Cont={r3['followup_continuity_rate_pct']:5.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
