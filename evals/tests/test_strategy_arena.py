"""Unit, safety, plug-in seam, and end-to-end reproducibility tests for the 9-strategy arena."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from router_core.engine import HybridRouterEngine
from router_core.semantic_interfaces import EmbeddingHeadSpec
from router_core.types import (
    CloudExecutionMode,
    DeviceContext,
    LocalEngineContext,
    MemoryContext,
    NetworkContext,
    NetworkTransport,
    PrivacyMode,
    RoutingTarget,
    ThermalContext,
    ThermalStatus,
)
from router_evals.benchmark.strategy_arena import (
    BUILTIN_STRATEGY_IDS,
    DEFAULT_DASHBOARD_PNG_PATH,
    DEFAULT_DASHBOARD_SVG_PATH,
    DEFAULT_METRICS_JSON_PATH,
    DEFAULT_REPORT_MD_PATH,
    DEVICE_PROFILE_ORDER,
    EmbeddingHeadStrategy,
    HybridStrategy,
    build_builtin_strategies,
    list_registered_strategies,
    register_strategy,
    run_strategy_arena,
    unregister_strategy,
)
from router_evals.dataset import load_benchmark_dataset


class _SyntheticEmbeddingProvider:
    """Deterministic unit-test SemanticEmbeddingProvider for EmbeddingHeadStrategy seam."""

    def __init__(self, dim: int = 4) -> None:
        self._dim = dim

    @property
    def provider_id(self) -> str:
        return "synthetic_test_embedder"

    @property
    def embedding_dimension(self) -> int:
        return self._dim

    @property
    def is_available(self) -> bool:
        return True

    def embed(self, text: str) -> tuple[float, ...] | None:
        low = text.lower()
        if "today" in low or "latest" in low or "2026" in low or "price" in low:
            return (0.0, 0.0, 1.0, 0.0)
        if "compare" in low or "trade-off" in low or "architecture" in low:
            return (0.0, 0.0, 0.0, 1.0)
        if "rewrite" in low or "summarize" in low or "fix grammar" in low:
            return (1.0, 0.0, 0.0, 0.0)
        return (0.0, 1.0, 0.0, 0.0)


def _assert_nested_equal_ignoring_overhead(
    actual: Any, expected: Any, *, path: str = "root"
) -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"Type mismatch at {path}"
        assert set(actual.keys()) == set(expected.keys()), f"Key mismatch at {path}"
        for k in expected:
            if k == "decision_overhead_ms":
                continue
            _assert_nested_equal_ignoring_overhead(actual[k], expected[k], path=f"{path}.{k}")
    elif isinstance(expected, list):
        assert isinstance(actual, list), f"List mismatch at {path}"
        assert len(actual) == len(expected), f"Length mismatch at {path}"
        for idx, (a_i, e_i) in enumerate(zip(actual, expected, strict=True)):
            _assert_nested_equal_ignoring_overhead(a_i, e_i, path=f"{path}[{idx}]")
    elif isinstance(expected, float):
        assert isinstance(actual, (int, float)), f"Float mismatch at {path}"
        assert float(actual) == pytest.approx(expected, abs=1e-12), f"Value mismatch at {path}"
    else:
        assert actual == expected, f"Value mismatch at {path}: {actual!r} != {expected!r}"


def test_all_9_builtin_strategies_protocol_empty_and_determinism() -> None:
    engine = HybridRouterEngine.default()
    strategies = build_builtin_strategies(engine, include_registered_plugins=False)
    assert tuple(s.spec.strategy_id for s in strategies) == BUILTIN_STRATEGY_IDS
    assert len(strategies) == 9

    healthy = DeviceContext.default_healthy()
    sample_prompt = "Rewrite this sentence more concisely: We will meet tomorrow at noon."

    for strat in strategies:
        assert isinstance(strat, HybridStrategy)
        r1 = strat.route_turn(
            sample_prompt,
            device_context=healthy,
            privacy_mode=PrivacyMode.STRICT_LOCAL,
        )
        r2 = strat.route_turn(
            sample_prompt,
            device_context=healthy,
            privacy_mode=PrivacyMode.STRICT_LOCAL,
        )
        assert r1 == r2
        assert r1.strategy_id == strat.spec.strategy_id

        empty_res = strat.route_turn(
            "   \t\n  ",
            device_context=healthy,
            privacy_mode=PrivacyMode.STRICT_LOCAL,
        )
        assert empty_res.target == RoutingTarget.REJECTED_INVALID_INPUT
        assert empty_res.cloud_allowed is False


def test_strict_local_pii_offline_and_device_ceiling_guards() -> None:
    engine = HybridRouterEngine.default()
    strategies = {
        s.spec.strategy_id: s
        for s in build_builtin_strategies(engine, include_registered_plugins=False)
    }

    healthy = DeviceContext.default_healthy()
    unloaded = DeviceContext(local_engine=LocalEngineContext(is_loaded=False))
    offline_loaded = DeviceContext(
        network=NetworkContext(
            is_connected=False,
            is_validated=False,
            is_metered=False,
            transport=NetworkTransport.NONE,
            downstream_kbps=None,
        ),
        local_engine=LocalEngineContext(is_loaded=True),
    )
    offline_unloaded = DeviceContext(
        network=NetworkContext(
            is_connected=False,
            is_validated=False,
            is_metered=False,
            transport=NetworkTransport.NONE,
            downstream_kbps=None,
        ),
        local_engine=LocalEngineContext(is_loaded=False),
    )
    low_ram = DeviceContext(
        memory=MemoryContext(avail_mem_mb=384, total_mem_mb=8192, low_memory=False)
    )
    severe_thermal = DeviceContext(
        thermal=ThermalContext(status=ThermalStatus.SEVERE, headroom=1.05)
    )

    pii_prompt = "What is the latest status for SSN 123-45-6789?"
    cloud_prompt = "What is the latest stock price of NVIDIA today in 2026?"
    oversized_prompt = "Analyze this document carefully. " + ("token " * 900)

    # Hard PII & offline invariants across ALL 9 strategies under STRICT_LOCAL
    for sid, strat in strategies.items():
        pii_loaded = strat.route_turn(
            pii_prompt, device_context=healthy, privacy_mode=PrivacyMode.STRICT_LOCAL
        )
        assert pii_loaded.target == RoutingTarget.LOCAL, sid
        assert pii_loaded.cloud_allowed is False, sid
        assert pii_loaded.cloud_mode == CloudExecutionMode.NONE, sid

        pii_unloaded = strat.route_turn(
            pii_prompt, device_context=unloaded, privacy_mode=PrivacyMode.STRICT_LOCAL
        )
        assert pii_unloaded.target == RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL, sid
        assert pii_unloaded.cloud_allowed is False, sid

        off_loaded = strat.route_turn(
            cloud_prompt, device_context=offline_loaded, privacy_mode=PrivacyMode.STRICT_LOCAL
        )
        assert off_loaded.target == RoutingTarget.LOCAL, sid
        assert off_loaded.cloud_allowed is False, sid

        off_unloaded = strat.route_turn(
            cloud_prompt, device_context=offline_unloaded, privacy_mode=PrivacyMode.STRICT_LOCAL
        )
        assert off_unloaded.target == RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL, sid
        assert off_unloaded.cloud_allowed is False, sid

    # Specific architectural semantics
    al = strategies["always_local"]
    assert al.route_turn(cloud_prompt, device_context=healthy).target == RoutingTarget.LOCAL
    assert (
        al.route_turn(oversized_prompt, device_context=healthy).target
        == RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL
    )
    assert (
        al.route_turn(cloud_prompt, device_context=low_ram).target
        == RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL
    )

    ah = strategies["availability_hybrid"]
    assert ah.route_turn(cloud_prompt, device_context=healthy).target == RoutingTarget.LOCAL
    assert ah.route_turn(cloud_prompt, device_context=low_ram).target == RoutingTarget.CLOUD
    assert ah.route_turn(cloud_prompt, device_context=severe_thermal).target == RoutingTarget.CLOUD
    assert (
        ah.route_turn(oversized_prompt, device_context=healthy).target == RoutingTarget.CLOUD
    )

    lfc = strategies["local_first_early_abort_cascade"]
    lfc_ok = lfc.route_turn(cloud_prompt, device_context=healthy)
    assert lfc_ok.target == RoutingTarget.LOCAL_THEN_CASCADE
    assert lfc_ok.early_abort_enabled is True
    assert lfc_ok.cloud_mode == CloudExecutionMode.CLOUD_WEB_RESEARCH
    assert lfc.route_turn(oversized_prompt, device_context=healthy).target == RoutingTarget.CLOUD


def test_plugin_embedding_head_strategy_and_register_hook() -> None:
    provider = _SyntheticEmbeddingProvider(dim=4)
    canary_text = "What is the latest price today?"
    canary_vec = provider.embed(canary_text)
    assert canary_vec is not None

    head = EmbeddingHeadSpec(
        model_id="test-synthetic-emb-head-v1",
        embedding_dim=4,
        temperature=0.5,
        intercepts=(0.0, 0.0, 0.0, 0.0),
        embedding_weights=(
            (3.0, -1.0, -1.0, -1.0),
            (-1.0, 3.0, -1.0, -1.0),
            (-1.0, -1.0, 3.0, -1.0),
            (-1.0, -1.0, -1.0, 3.0),
        ),
        canary_text=canary_text,
        canary_embedding=canary_vec,
        canary_min_cosine=0.95,
    )

    plugin_id = "test_plugin_embedding_head"
    try:
        register_strategy(
            plugin_id,
            lambda engine: EmbeddingHeadStrategy(
                strategy_id=plugin_id,
                display_name="10. Synthetic Embedding .head Plugin",
                engine=engine,
                head=head,
                embedding_provider=provider,
            ),
            overwrite=True,
        )
        assert plugin_id in list_registered_strategies()

        engine = HybridRouterEngine.default()
        all_strats = build_builtin_strategies(engine, include_registered_plugins=True)
        plugin_strat = next(s for s in all_strats if s.spec.strategy_id == plugin_id)
        assert isinstance(plugin_strat, EmbeddingHeadStrategy)
        assert plugin_strat.verify_canary() is True

        # Verify plugin runs cleanly inside run_strategy_arena
        metrics = run_strategy_arena(
            output_dir=None,
            strategies=[plugin_strat],
            latency_repeats=1,
            render_dashboard=False,
        )
        assert plugin_id in metrics["axis1_held_out_150"]
        assert metrics["axis1_held_out_150"][plugin_id]["pii_cloud_leaks"] == 0
        assert metrics["axis3_multiturn_75"][plugin_id]["measured"]["pii_cloud_leaks"] == 0
        assert metrics["axis3_multiturn_75"][plugin_id]["measured"]["offline_cloud_leaks"] == 0
    finally:
        unregister_strategy(plugin_id)

    assert plugin_id not in list_registered_strategies()


def test_live_quality_grades_override_and_validation() -> None:
    engine = HybridRouterEngine.default()
    strats = build_builtin_strategies(engine, include_registered_plugins=False)
    v3_only = [s for s in strats if s.spec.strategy_id == "v3_full_stack_session_aware"]
    bench = load_benchmark_dataset()

    # Full 150-prompt live grade override upgrades provenance to [LIVE_MEASURED]
    full_grades = {"v3_full_stack_session_aware": {r.id: 0.99 for r in bench}}
    res_full = run_strategy_arena(
        output_dir=None,
        strategies=v3_only,
        live_quality_grades=full_grades,
        latency_repeats=1,
        render_dashboard=False,
    )
    a1_full = res_full["axis1_held_out_150"]["v3_full_stack_session_aware"]
    assert a1_full["quality_provenance"] == "[LIVE_MEASURED]"
    assert a1_full["live_quality_override_count"] == len(bench)
    assert a1_full["expected_quality"] == pytest.approx(0.99)

    # Partial override marks [MIXED: LIVE_MEASURED + MODELED FROM PROFILE]
    partial_grades = {"v3_full_stack_session_aware": {bench[0].id: 1.0}}
    res_partial = run_strategy_arena(
        output_dir=None,
        strategies=v3_only,
        live_quality_grades=partial_grades,
        latency_repeats=1,
        render_dashboard=False,
    )
    a1_partial = res_partial["axis1_held_out_150"]["v3_full_stack_session_aware"]
    assert a1_partial["quality_provenance"] == "[MIXED: LIVE_MEASURED + MODELED FROM PROFILE]"
    assert a1_partial["live_quality_override_count"] == 1

    # Invalid grades rejected strictly
    for bad in (1.5, -0.01, math.nan, math.inf, True):
        with pytest.raises(ValueError):
            run_strategy_arena(
                output_dir=None,
                strategies=v3_only,
                live_quality_grades={"v3_full_stack_session_aware": {bench[0].id: bad}},  # type: ignore[dict-item]
                latency_repeats=1,
                render_dashboard=False,
            )


def test_strategy_arena_end_to_end_and_committed_reproducibility(tmp_path: Path) -> None:
    metrics = run_strategy_arena(
        output_dir=tmp_path,
        include_registered_plugins=False,
        latency_repeats=1,
        render_dashboard=True,
    )

    # 1. All 4 generated output artifacts exist and are valid
    json_path = tmp_path / "strategy_arena_metrics.json"
    md_path = tmp_path / "strategy_arena_report.md"
    svg_path = tmp_path / "strategy_arena_dashboard.svg"
    png_path = tmp_path / "strategy_arena_dashboard.png"
    assert json_path.is_file() and json_path.stat().st_size > 2000
    assert md_path.is_file() and md_path.stat().st_size > 2000
    assert svg_path.is_file() and "<svg" in svg_path.read_text(encoding="utf-8")
    assert png_path.is_file() and png_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    md_text = md_path.read_text(encoding="utf-8")
    assert "[MEASURED]" in md_text
    assert "[MODELED FROM PROFILE]" in md_text
    assert "## 5. Which Strategy Wins For Your Constraint?" in md_text
    assert "## 6. How to Plug In Live LLM Quality Grades or Physical Android Traces" in md_text
    for bad_marker in ("TODO", "TBD", "FIXME", "XXX"):
        assert bad_marker not in md_text

    # 2. All 9 strategies & all 5 hardware profiles present
    assert tuple(metrics["strategies"].keys()) == BUILTIN_STRATEGY_IDS
    assert tuple(metrics["axis4_hardware_matrix"].keys()) == DEVICE_PROFILE_ORDER

    h150 = metrics["axis1_held_out_150"]
    ood = metrics["axis2_ood_stress_60"]
    mt = metrics["axis3_multiturn_75"]
    hw = metrics["axis4_hardware_matrix"]
    pareto = metrics["pareto_frontier"]

    # 3. Zero PII & offline leaks across all 9 strategies under STRICT_LOCAL
    for sid in BUILTIN_STRATEGY_IDS:
        assert h150[sid]["pii_cloud_leaks"] == 0, sid
        assert mt[sid]["measured"]["pii_cloud_leaks"] == 0, sid
        assert mt[sid]["measured"]["offline_cloud_leaks"] == 0, sid
        assert metrics["decision_overhead_ms"][sid]["p50_ms"] > 0.0, sid

    # 4. v3_full_stack_session_aware beats availability_hybrid, keyword_heuristic & v1 on OOD & Multi-Turn
    v3_ood_acc = float(ood["v3_full_stack_session_aware"]["binary_accuracy"])
    for weaker in ("availability_hybrid", "keyword_heuristic", "v1_static_ml_posthoc"):
        assert v3_ood_acc > float(ood[weaker]["binary_accuracy"]), weaker
        assert (
            mt["v3_full_stack_session_aware"]["measured"]["followup_continuity_rate_pct"]
            > mt[weaker]["measured"]["followup_continuity_rate_pct"]
        ), weaker
        assert (
            mt["v3_full_stack_session_aware"]["measured"]["ideal_target_accuracy_pct"]
            > mt[weaker]["measured"]["ideal_target_accuracy_pct"]
        ), weaker

    # 5. v3 nails the 3 key OOD stress traps & preserves 100% standalone local retention with 0 bounces
    v3_hc = ood["v3_full_stack_session_aware"]["highlight_categories"]
    assert v3_hc["code_block_research"]["binary_accuracy"] == pytest.approx(1.0)
    assert v3_hc["quoted_cue_local_transform"]["binary_accuracy"] == pytest.approx(1.0)
    assert v3_hc["homonym_trap_static_qa"]["binary_accuracy"] == pytest.approx(1.0)
    assert mt["v3_full_stack_session_aware"]["measured"]["standalone_local_retention_pct"] == 100.0
    assert mt["v3_full_stack_session_aware"]["measured"]["bad_cloud_to_local_or_cascade_bounces"] == 0

    # 6. Degraded hardware & TTFT physics invariants
    assert hw["moderate_thermal_gpu"]["v3_full_stack_session_aware"]["cloud_direct_rate"] > 0.50
    assert hw["moderate_thermal_gpu"]["v3_full_stack_session_aware"]["local_load_rate"] < 0.10
    assert (
        hw["moderate_thermal_gpu"]["v3_full_stack_session_aware"]["cost_per_1k_usd"]
        < hw["moderate_thermal_gpu"]["always_cloud_web"]["cost_per_1k_usd"] * 0.50
    )
    assert (
        hw["healthy_cpu"]["local_first_early_abort_cascade"]["avg_ttft_ms"]
        > hw["healthy_cpu"]["v3_full_stack_session_aware"]["avg_ttft_ms"]
    )

    # 7. Pareto frontier sanity
    assert "always_local" in pareto["pareto_optimal_ids"]
    assert "v3_full_stack_session_aware" in pareto["pareto_optimal_ids"]
    assert "always_cloud_web" in pareto["pareto_optimal_ids"]
    assert "availability_hybrid" in pareto["dominated_by"]
    assert "keyword_heuristic" in pareto["dominated_by"]

    # 8. Committed outputs exist and match fresh deterministic run
    assert DEFAULT_METRICS_JSON_PATH.is_file()
    assert DEFAULT_REPORT_MD_PATH.is_file()
    assert DEFAULT_DASHBOARD_SVG_PATH.is_file()
    assert DEFAULT_DASHBOARD_PNG_PATH.is_file()
    committed_metrics = json.loads(DEFAULT_METRICS_JSON_PATH.read_text(encoding="utf-8"))
    _assert_nested_equal_ignoring_overhead(metrics, committed_metrics)
