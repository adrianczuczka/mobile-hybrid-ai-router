"""Comprehensive unit and golden conformance tests for v2 optimizations (F23-F26)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from router_core import (
    ArtifactValidationError,
    BatteryContext,
    CascadeAction,
    CloudExecutionMode,
    DeviceContext,
    EmbeddingHeadSpec,
    EmbeddingLinearRouterClassifier,
    HybridRouterEngine,
    IntentClass,
    LocalEngineContext,
    MemoryContext,
    MlPrediction,
    MlRouterClassifier,
    NetworkContext,
    NetworkTransport,
    PrefixCascadeAction,
    PrivacyMode,
    ReasonCode,
    RouterClassifier,
    RoutingTarget,
    SemanticEmbeddingProvider,
    StreamingCascadeConfig,
    StreamingCascadeMonitor,
    ThermalContext,
    ThermalStatus,
    UtilityPolicyConfig,
    UtilityPreset,
    UtilityPresetWeights,
    cosine_similarity,
    l2_normalize,
    load_policy_defaults,
    recommend_cloud_execution_mode,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_V2_PATH = REPO_ROOT / "shared" / "conformance" / "golden_v2_optimizations.json"


def _load_golden_v2() -> dict[str, Any]:
    return json.loads(GOLDEN_V2_PATH.read_text(encoding="utf-8"))


def _build_embedding_head(spec: dict[str, Any], engine: HybridRouterEngine) -> EmbeddingHeadSpec:
    return EmbeddingHeadSpec(
        model_id=spec["model_id"],
        embedding_dim=int(spec["embedding_dim"]),
        temperature=float(spec["temperature"]),
        intercepts=tuple(float(x) for x in spec["intercepts"]),  # type: ignore[arg-type]
        embedding_weights=tuple(
            tuple(float(v) for v in row) for row in spec["embedding_weights"]
        ),  # type: ignore[arg-type]
        dense_features=engine.model.dense_features if spec.get("use_model_dense_features") else (),
        dense_z_clip=float(spec["dense_z_clip"]),
        dense_block_scale=float(spec["dense_block_scale"]),
        cue_lists=engine.model.cue_lists,
        canary_text=spec.get("canary_text"),
        canary_embedding=(
            tuple(float(x) for x in spec["canary_embedding"])
            if spec.get("canary_embedding") is not None
            else None
        ),
        canary_min_cosine=float(spec.get("canary_min_cosine", 0.95)),
    )


def test_golden_v2_conformance_all_44_vectors_exact_within_1e12(
    real_engine: HybridRouterEngine,
    schemas_dir: Path,
) -> None:
    golden = _load_golden_v2()
    tol = float(golden["parity_tolerance"])
    assert tol <= 1e-12
    assert golden["vector_counts"]["total"] >= 30

    rd_schema = json.loads((schemas_dir / "routing_decision.schema.json").read_text(encoding="utf-8"))
    rd_validator = jsonschema.Draft202012Validator(rd_schema)

    # 1. Expected-Utility Bayes Router cases (F23)
    for case in golden["expected_utility_cases"]:
        cid = case["id"]
        ctx = DeviceContext.from_dict(case["device_context"])
        res = real_engine.route_with_utility(
            case["query"],
            privacy_mode=PrivacyMode(case["privacy_mode"]),
            device_context=ctx,
            enable_cascade=bool(case["enable_cascade"]),
            preset=UtilityPreset(case["preset"]),
            lambda_cost=case["lambda_cost"],
            early_abort_enabled=bool(case["early_abort_enabled"]),
        )
        # Wrapped RouteDecision MUST still validate strictly against v1 21-key schema!
        rd_validator.validate(res.decision.to_dict())

        # Hard F23 <-> F24 consistency & truthful local-intent reason invariant
        assert recommend_cloud_execution_mode(res.decision) == res.recommended_cloud_mode, cid
        if (
            res.decision.ml_prediction is not None
            and res.decision.ml_prediction.predicted_class
            in (IntentClass.LOCAL_TRANSFORM, IntentClass.LOCAL_SIMPLE_QA)
            and res.decision.ml_prediction.p_cloud < 0.50
        ):
            assert res.decision.primary_reason not in (
                ReasonCode.CLOUD_FRESHNESS_NEEDED,
                ReasonCode.CLOUD_COMPLEX_RESEARCH,
            ), (cid, res.decision.primary_reason)

        exp = case["expected"]
        assert res.decision.target.value == exp["target"], cid
        assert res.decision.primary_reason.value == exp["primary_reason"], cid
        assert res.decision.policy_level_triggered.value == exp["policy_level_triggered"], cid
        assert res.decision.cloud_allowed == exp["cloud_allowed"], cid
        assert res.recommended_cloud_mode.value == exp["recommended_cloud_mode"], cid
        assert res.recommend_web_search == exp["recommend_web_search"], cid
        assert res.bypassed_by_hard_gate == exp["bypassed_by_hard_gate"], cid
        assert res.decision.cost_estimate.expected_cost_usd == pytest.approx(
            exp["expected_cost_usd"], abs=tol
        ), cid

        exp_bd = exp["utility_breakdown"]
        if exp_bd is None:
            assert res.utility_breakdown is None, cid
        else:
            assert res.utility_breakdown is not None, cid
            bd = res.utility_breakdown
            assert bd.preset.value == exp_bd["preset"], cid
            assert bd.selected_action.value == exp_bd["selected_action"], cid
            assert bd.cascade_probability == pytest.approx(exp_bd["cascade_probability"], abs=tol)
            assert bd.local_device_stress == pytest.approx(exp_bd["local_device_stress"], abs=tol)
            assert bd.cloud_device_stress == pytest.approx(exp_bd["cloud_device_stress"], abs=tol)
            assert bd.direct_cloud_uses_web_search == exp_bd["direct_cloud_uses_web_search"]
            assert len(bd.action_scores) == len(exp_bd["action_scores"])
            for actual_s, exp_s in zip(bd.action_scores, exp_bd["action_scores"], strict=True):
                assert actual_s.action.value == exp_s["action"], cid
                assert actual_s.expected_quality == pytest.approx(exp_s["expected_quality"], abs=tol)
                assert actual_s.expected_cost_usd == pytest.approx(exp_s["expected_cost_usd"], abs=tol)
                assert actual_s.expected_latency_ms == pytest.approx(exp_s["expected_latency_ms"], abs=tol)
                assert actual_s.device_stress == pytest.approx(exp_s["device_stress"], abs=tol)
                assert actual_s.total_utility == pytest.approx(exp_s["total_utility"], abs=tol)

    # 2. 3-Tier Cloud Execution Mode cases (F24)
    for case in golden["cloud_execution_mode_cases"]:
        cid = case["id"]
        ctx = DeviceContext.from_dict(case["device_context"])
        dec = real_engine.route(
            case["query"],
            privacy_mode=PrivacyMode(case["privacy_mode"]),
            device_context=ctx,
        )
        mode = real_engine.recommend_cloud_execution_mode(
            dec,
            is_cascade_escalation=bool(case["is_cascade_escalation"]),
            is_user_deepen=bool(case["is_user_deepen"]),
        )
        exp = case["expected"]
        assert dec.target.value == exp["target"], cid
        assert dec.primary_reason.value == exp["primary_reason"], cid
        assert mode.value == exp["recommended_cloud_mode"], cid
        assert (mode == CloudExecutionMode.CLOUD_WEB_RESEARCH) == exp["recommend_web_search"], cid

    # 3. Streaming Early-Abort Prefix Cascade trajectories (F25)
    for case in golden["streaming_cascade_cases"]:
        cid = case["id"]
        mon = StreamingCascadeMonitor(
            policy=real_engine.policy_defaults,
            prompt=case["prompt"],
            ex_ante_p_cloud=float(case["ex_ante_p_cloud"]),
            cloud_allowed=bool(case["cloud_allowed"]),
            hop_count=int(case["hop_count"]),
        )
        for idx, (chunk, exp_step) in enumerate(
            zip(case["chunks"], case["expected_steps"], strict=True)
        ):
            upd = mon.on_chunk(
                chunk["text"],
                float(chunk["elapsed_ms"]),
                running_mean_token_logprob=chunk["logprob"],
            )
            assert upd.action.value == exp_step["action"], f"{cid}[{idx}]"
            assert upd.checked_at_checkpoint == exp_step["checked_at_checkpoint"], f"{cid}[{idx}]"
            assert upd.prefix_score == pytest.approx(exp_step["prefix_score"], abs=tol)
            assert list(upd.triggered_signals) == exp_step["triggered_signals"], f"{cid}[{idx}]"
            assert upd.chunk_index == exp_step["chunk_index"], f"{cid}[{idx}]"
            assert upd.token_count == exp_step["token_count"], f"{cid}[{idx}]"

        ctx = (
            DeviceContext.default_healthy()
            if case["cloud_allowed"]
            else DeviceContext(
                network=NetworkContext(
                    is_connected=False,
                    is_validated=False,
                    transport=NetworkTransport.NONE,
                    downstream_kbps=None,
                )
            )
        )
        dec = real_engine.route(case["prompt"], device_context=ctx)
        fin = mon.finalize(
            full_text="".join(c["text"] for c in case["chunks"]),
            elapsed_ms=float(case["chunks"][-1]["elapsed_ms"]),
            route_decision=dec,
            mean_token_logprob=case["chunks"][-1]["logprob"],
        )
        exp_fin = case["expected_finalize"]
        assert fin.action.value == exp_fin["action"], cid
        assert fin.should_escalate == exp_fin["should_escalate"], cid
        assert fin.cascade_score == pytest.approx(exp_fin["cascade_score"], abs=tol), cid
        assert list(fin.triggered_signals) == exp_fin["triggered_signals"], cid
        assert fin.reason_code.value == exp_fin["reason_code"], cid

    # 4. EmbeddingLinearRouterClassifier parity cases (F26)
    heads = {
        k: _build_embedding_head(v, real_engine) for k, v in golden["embedding_heads"].items()
    }
    for case in golden["embedding_classifier_cases"]:
        cid = case["id"]
        clf = EmbeddingLinearRouterClassifier(heads[case["head_kind"]])
        pred = clf.predict_from_embedding(
            case["query"],
            case["embedding"],
            top_k=int(case["top_k"]),
        )
        exp = case["expected"]
        assert pred.model_id == exp["model_id"], cid
        assert pred.predicted_class.value == exp["predicted_class"], cid
        assert pred.p_cloud == pytest.approx(exp["p_cloud"], abs=tol), cid
        assert pred.confidence == pytest.approx(exp["confidence"], abs=tol), cid
        assert pred.normalized_entropy == pytest.approx(exp["normalized_entropy"], abs=tol), cid
        for cls_name, exp_p in exp["class_probabilities"].items():
            assert pred.class_probabilities[cls_name] == pytest.approx(exp_p, abs=tol), cid
        for actual_z, exp_z in zip(pred.logits, exp["logits"], strict=True):
            assert actual_z == pytest.approx(exp_z, abs=tol), cid
        assert len(pred.top_features) == len(exp["top_features"]), cid
        for af, ef in zip(pred.top_features, exp["top_features"], strict=True):
            assert af.name == ef["name"], cid
            assert af.feature_type == ef["feature_type"], cid
            assert af.direction == ef["direction"], cid
            assert af.value == pytest.approx(ef["value"], abs=tol), cid
            assert af.cloud_contribution == pytest.approx(ef["cloud_contribution"], abs=tol), cid


def test_f23_law_of_total_expectation_and_monotonic_smooth_device_ramps(
    real_engine: HybridRouterEngine,
) -> None:
    cfg = real_engine.policy_defaults.utility_policy
    for c in range(4):
        rho = cfg.cascade_trigger_rate[c]
        expected_q_l = (1.0 - rho) * cfg.q_local_accepted[c] + rho * cfg.q_local_rejected[c]
        expected_q_cas = expected_q_l + rho * (cfg.q_cloud[c] - cfg.q_local_rejected[c])
        expected_q_cas_alt = (1.0 - rho) * cfg.q_local_accepted[c] + rho * cfg.q_cloud[c]
        assert cfg.q_local_for_class(c) == pytest.approx(expected_q_l, abs=1e-15)
        assert cfg.q_cascade_for_class(c) == pytest.approx(expected_q_cas, abs=1e-15)
        assert expected_q_cas == pytest.approx(expected_q_cas_alt, abs=1e-15)
        assert cfg.q_local_for_class(c) <= cfg.q_cascade_for_class(c) <= cfg.q_cloud[c] + 1e-15

    # Smooth monotonic thermal headroom ramp (zero step-cliffs!)
    prompt = "What is the time complexity of binary search on a sorted array?"
    u_locals_therm = []
    for hr in (0.65, 0.75, 0.82, 0.88, 0.94, 0.98):
        ctx = DeviceContext(thermal=ThermalContext(status=ThermalStatus.NONE, headroom=hr))
        res = real_engine.route_with_utility(prompt, device_context=ctx)
        assert res.utility_breakdown is not None
        u_locals_therm.append(res.utility_breakdown.action_scores[0].total_utility)
    assert all(u_locals_therm[i] >= u_locals_therm[i + 1] for i in range(len(u_locals_therm) - 1))
    assert u_locals_therm[0] > u_locals_therm[-1]

    # Smooth monotonic battery ramp unplugged (zero 15%->16% cliff!)
    u_locals_batt = []
    for pct in (40, 30, 22, 16, 15, 10):
        ctx = DeviceContext(battery=BatteryContext(level_pct=pct, is_charging=False))
        res = real_engine.route_with_utility(prompt, device_context=ctx)
        assert res.utility_breakdown is not None
        u_locals_batt.append(res.utility_breakdown.action_scores[0].total_utility)
    assert all(u_locals_batt[i] >= u_locals_batt[i + 1] for i in range(len(u_locals_batt) - 1))
    # Continuity around v1's old 15% cliff: 16% -> 15% changes smoothly (< 0.01), NOT a cliff!
    assert abs(u_locals_batt[3] - u_locals_batt[4]) < 0.01

    # L3-vs-L4 poor-network inversion eliminated: poor metered cellular beats moderate thermal offload
    poor_metered_warm = DeviceContext(
        thermal=ThermalContext(status=ThermalStatus.MODERATE, headroom=0.95),
        network=NetworkContext(
            is_connected=True,
            is_validated=True,
            is_metered=True,
            transport=NetworkTransport.CELLULAR,
            downstream_kbps=100,
        ),
    )
    res_poor = real_engine.route_with_utility(prompt, device_context=poor_metered_warm)
    assert res_poor.decision.target == RoutingTarget.LOCAL
    assert res_poor.recommended_cloud_mode == CloudExecutionMode.NONE


def test_f23_deterministic_tie_breaking_and_hard_safety_gates(
    real_engine: HybridRouterEngine,
) -> None:
    # Force an exact tie across all 3 actions: equal qualities, zero lambdas, zero penalties
    tie_cfg = UtilityPolicyConfig(
        q_local_accepted=(0.8, 0.8, 0.8, 0.8),
        q_local_rejected=(0.8, 0.8, 0.8, 0.8),
        cascade_trigger_rate=(0.5, 0.5, 0.5, 0.5),
        q_cloud=(0.8, 0.8, 0.8, 0.8),
        q_cloud_direct=(0.8, 0.8, 0.8, 0.8),
        cloud_base_penalty=0.0,
    )
    res = real_engine.route_with_utility(
        "What is the capital of France?",
        lambda_cost=0.0,
        lambda_latency=0.0,
        lambda_device=0.0,
        gamma_cascade=0.0,
        utility_config=tie_cfg,
    )
    assert res.utility_breakdown is not None
    u_scores = [s.total_utility for s in res.utility_breakdown.action_scores]
    assert u_scores == pytest.approx([0.8, 0.8, 0.8], abs=1e-15)
    # Deterministic tie-break: LOCAL > LOCAL_THEN_CASCADE > CLOUD
    assert res.decision.target == RoutingTarget.LOCAL

    # Hard L1 empty prompt gate
    empty_res = real_engine.route_with_utility("   \n\t ")
    assert empty_res.bypassed_by_hard_gate
    assert empty_res.decision.target == RoutingTarget.REJECTED_INVALID_INPUT
    assert empty_res.recommended_cloud_mode == CloudExecutionMode.NONE

    local_prompt = (
        "Summarize this short meeting note into two bullets: "
        "Team finished API tests early and deferred dark mode to next sprint."
    )

    # Hard L4 unloaded local engine gate
    unloaded = DeviceContext(local_engine=LocalEngineContext(is_loaded=False))
    unloaded_res = real_engine.route_with_utility(
        local_prompt,
        device_context=unloaded,
        preset=UtilityPreset.BUDGET_SAVER,
    )
    assert unloaded_res.bypassed_by_hard_gate
    assert unloaded_res.decision.primary_reason == ReasonCode.LOCAL_ENGINE_UNAVAILABLE
    assert unloaded_res.recommended_cloud_mode == CloudExecutionMode.CLOUD_DIRECT_LLM
    assert unloaded_res.recommend_web_search is False

    # Invalid negative lambda_cost raises ValueError
    with pytest.raises(ValueError):
        real_engine.route_with_utility("Hello", lambda_cost=-0.1)


def test_f24_recommend_cloud_execution_mode_exhaustive(real_engine: HybridRouterEngine) -> None:
    healthy = DeviceContext.default_healthy()
    local_prompt = (
        "Summarize this short meeting note into two bullets: "
        "Team finished API tests early and deferred dark mode to next sprint."
    )
    local_dec = real_engine.route(local_prompt, device_context=healthy)
    assert local_dec.target == RoutingTarget.LOCAL
    assert recommend_cloud_execution_mode(local_dec) == CloudExecutionMode.NONE
    assert recommend_cloud_execution_mode(local_dec, is_user_deepen=True) == CloudExecutionMode.CLOUD_WEB_RESEARCH
    assert (
        recommend_cloud_execution_mode(local_dec, is_cascade_escalation=True)
        == CloudExecutionMode.CLOUD_WEB_RESEARCH
    )

    # Offloaded local-intent prompt -> CLOUD_DIRECT_LLM
    low_mem = DeviceContext(memory=MemoryContext(avail_mem_mb=256, total_mem_mb=4096, low_memory=True))
    offload_local = real_engine.route(local_prompt, device_context=low_mem)
    assert offload_local.target == RoutingTarget.CLOUD
    assert offload_local.primary_reason == ReasonCode.LOW_MEMORY_OFFLOAD_CLOUD
    assert recommend_cloud_execution_mode(offload_local) == CloudExecutionMode.CLOUD_DIRECT_LLM

    # Offloaded freshness prompt -> CLOUD_WEB_RESEARCH
    offload_fresh = real_engine.route(
        "What is the current stock price of Nvidia today?", device_context=low_mem
    )
    assert offload_fresh.target == RoutingTarget.CLOUD
    assert recommend_cloud_execution_mode(offload_fresh) == CloudExecutionMode.CLOUD_WEB_RESEARCH


def test_f25_streaming_cascade_clean_short_chunks_never_abort_prematurely(
    real_engine: HybridRouterEngine,
) -> None:
    borderline = "How does WebAssembly WASI handle sandboxed filesystem permissions across runtimes?"
    dec = real_engine.route(borderline)
    mon = real_engine.create_streaming_cascade_monitor(prompt=borderline, route_decision=dec)

    # Even with ex_ante_p_cloud >= 0.45, clean short tokens never abort prematurely
    upd1 = mon.on_chunk("Hi", 50.0)
    assert upd1.action == PrefixCascadeAction.CONTINUE
    upd2 = mon.on_chunk(".", 80.0)
    assert upd2.action == PrefixCascadeAction.CONTINUE
    # Finalizing on a very short non-classification response delegates to L7 CascadeEvaluator
    fin = mon.finalize(full_text="Hi.", elapsed_ms=100.0, route_decision=dec)
    assert fin.action == CascadeAction.ESCALATE_CLOUD
    assert "DEGENERATE_SHORT_OUTPUT" in fin.triggered_signals

    # Max hops reached never early-aborts
    mon_max = real_engine.create_streaming_cascade_monitor(
        prompt=borderline, route_decision=dec, hop_count=1
    )
    upd_max = mon_max.on_chunk("As an AI language model, I cannot browse the internet.", 100.0)
    assert upd_max.action == PrefixCascadeAction.CONTINUE
    assert not upd_max.checked_at_checkpoint


def test_f26_semantic_protocols_fallback_canary_and_legacy_policy_loader(
    real_engine: HybridRouterEngine,
    tmp_path: Path,
) -> None:
    assert isinstance(real_engine.classifier, RouterClassifier)
    assert isinstance(real_engine.classifier, MlRouterClassifier)
    assert real_engine.classifier.model_id == real_engine.model.model_id

    class _FakeProvider:
        def __init__(self, available: bool, vec: tuple[float, ...] | None) -> None:
            self._available = available
            self._vec = vec

        @property
        def provider_id(self) -> str:
            return "test_fake_provider"

        @property
        def embedding_dimension(self) -> int:
            return 4

        @property
        def is_available(self) -> bool:
            return self._available

        def embed(self, text: str) -> tuple[float, ...] | None:
            return self._vec

    provider_ok = _FakeProvider(True, (0.6, 0.8, 0.0, 0.0))
    assert isinstance(provider_ok, SemanticEmbeddingProvider)

    head = EmbeddingHeadSpec(
        model_id="test-emb-head",
        embedding_dim=4,
        temperature=1.0,
        intercepts=(0.0, 0.0, 0.0, 0.0),
        embedding_weights=(
            (2.0, 0.0, 0.0, 0.0),
            (0.0, 2.0, 0.0, 0.0),
            (0.0, 0.0, 2.0, 0.0),
            (0.0, 0.0, 0.0, 2.0),
        ),
        canary_text="canary probe",
        canary_embedding=(0.6, 0.8, 0.0, 0.0),
        canary_min_cosine=0.95,
    )
    clf_ok = EmbeddingLinearRouterClassifier(
        head,
        embedding_provider=provider_ok,
        fallback_classifier=real_engine.classifier,
    )
    assert isinstance(clf_ok, RouterClassifier)
    assert clf_ok.verify_canary() is True
    assert cosine_similarity((0.6, 0.8, 0.0, 0.0), (0.6, 0.8, 0.0, 0.0)) == pytest.approx(1.0, abs=1e-15)
    pred_ok: MlPrediction = clf_ok.predict("Summarize this")
    assert pred_ok.model_id == "test-emb-head"
    assert pred_ok.predicted_class == IntentClass.LOCAL_SIMPLE_QA

    # Unavailable provider cleanly falls back to MlRouterClassifier
    clf_fb = EmbeddingLinearRouterClassifier(
        head,
        embedding_provider=_FakeProvider(False, None),
        fallback_classifier=real_engine.classifier,
    )
    assert clf_fb.verify_canary() is False
    pred_fb = clf_fb.predict("What is today's Bitcoin price?")
    assert pred_fb.model_id == real_engine.model.model_id
    assert pred_fb.p_cloud > 0.5

    # Legacy v1 policy_defaults_v1.json WITHOUT utility_policy / streaming_cascade loads with safe defaults
    raw_policy = json.loads(
        (REPO_ROOT / "shared" / "router_model" / "policy_defaults_v1.json").read_text(encoding="utf-8")
    )
    raw_policy.pop("utility_policy", None)
    raw_policy.pop("streaming_cascade", None)
    legacy_path = tmp_path / "legacy_policy.json"
    legacy_path.write_text(json.dumps(raw_policy), encoding="utf-8")
    legacy_loaded = load_policy_defaults(legacy_path)
    assert legacy_loaded.utility_policy == UtilityPolicyConfig()
    assert legacy_loaded.streaming_cascade.prefix_escalate_threshold == 0.50
    assert legacy_loaded.streaming_cascade.checkpoint_char_stride == 24
    assert legacy_loaded.cascade.weights.low_mean_logprob == 0.45


def test_remediation_f23_f24_cloud_allowed_guard_and_cpu_monotonic_consistency(
    real_engine: HybridRouterEngine,
) -> None:
    offline_ctx = DeviceContext(
        network=NetworkContext(
            is_connected=False,
            is_validated=False,
            transport=NetworkTransport.NONE,
            downstream_kbps=None,
        )
    )
    unloaded_ctx = DeviceContext(local_engine=LocalEngineContext(is_loaded=False))

    # Fix 2: cloud_allowed == False ALWAYS yields CloudExecutionMode.NONE even with deepen/cascade flags
    blocked_decisions = [
        real_engine.route("My SSN is 123-45-6789. Summarize this.", privacy_mode=PrivacyMode.STRICT_LOCAL),
        real_engine.route(
            "My SSN is 123-45-6789. Summarize this.",
            privacy_mode=PrivacyMode.STRICT_LOCAL,
            device_context=unloaded_ctx,
        ),
        real_engine.route("What is today's spot gold price?", device_context=offline_ctx),
        real_engine.route(
            "What is today's spot gold price?",
            device_context=DeviceContext(
                network=offline_ctx.network,
                local_engine=LocalEngineContext(is_loaded=False),
            ),
        ),
        real_engine.route("   \t\n "),
    ]
    for dec in blocked_decisions:
        assert dec.cloud_allowed is False
        assert recommend_cloud_execution_mode(dec) == CloudExecutionMode.NONE
        assert recommend_cloud_execution_mode(dec, is_user_deepen=True) == CloudExecutionMode.NONE
        assert recommend_cloud_execution_mode(dec, is_cascade_escalation=True) == CloudExecutionMode.NONE

    # Fix 1: Monotonic preset lambda_latency & truthful local-intent CLOUD_DIRECT_LLM offload
    presets = real_engine.policy_defaults.utility_policy.presets
    assert (
        presets[UtilityPreset.BUDGET_SAVER].lambda_latency
        <= presets[UtilityPreset.BALANCED].lambda_latency
        <= presets[UtilityPreset.QUALITY_FIRST].lambda_latency
    )
    cpu_ctx = DeviceContext(local_engine=LocalEngineContext(backend="CPU", is_loaded=True))
    local_transform = (
        "Summarize this short meeting note into two bullets: "
        "Team finished API tests early and deferred dark mode to next sprint."
    )
    for preset in UtilityPreset:
        r = real_engine.route_with_utility(local_transform, device_context=cpu_ctx, preset=preset)
        assert r.decision.target == RoutingTarget.LOCAL
        assert recommend_cloud_execution_mode(r.decision) == r.recommended_cloud_mode

    cpu_qa_offload = real_engine.route_with_utility(
        "Explain how B-trees keep disk reads shallow compared with binary search trees in a textbook database index.",
        device_context=cpu_ctx,
        preset=UtilityPreset.QUALITY_FIRST,
    )
    assert cpu_qa_offload.decision.target == RoutingTarget.CLOUD
    assert cpu_qa_offload.decision.primary_reason == ReasonCode.LOCAL_SIMPLE_QA
    assert cpu_qa_offload.recommended_cloud_mode == CloudExecutionMode.CLOUD_DIRECT_LLM
    assert recommend_cloud_execution_mode(cpu_qa_offload.decision) == CloudExecutionMode.CLOUD_DIRECT_LLM
    assert "utility/latency direct-LLM offload" in cpu_qa_offload.decision.explanation


def test_remediation_f25_streaming_monotonic_elapsed_whitespace_stride_and_finalize_guard(
    real_engine: HybridRouterEngine,
) -> None:
    prompt = "How does WebAssembly WASI handle sandboxed filesystem permissions across runtimes?"
    healthy_dec = real_engine.route(prompt)
    offline_dec = real_engine.route(
        prompt,
        device_context=DeviceContext(
            network=NetworkContext(
                is_connected=False,
                is_validated=False,
                transport=NetworkTransport.NONE,
                downstream_kbps=None,
            )
        ),
    )

    # Out-of-order, negative, and non-finite elapsed_ms never regress high-water mark or falsely stall
    m_mono = StreamingCascadeMonitor(
        policy=real_engine.policy_defaults, prompt=prompt, ex_ante_p_cloud=0.2, cloud_allowed=True
    )
    assert m_mono.on_chunk("Hello ", 5000.0).action == PrefixCascadeAction.CONTINUE
    assert m_mono.on_chunk("world ", 500.0).action == PrefixCascadeAction.CONTINUE
    assert m_mono.on_chunk("again ", -10.0).action == PrefixCascadeAction.CONTINUE
    assert m_mono.on_chunk("still ", float("nan")).action == PrefixCascadeAction.CONTINUE
    assert m_mono.on_chunk("healthy", 5050.0).action == PrefixCascadeAction.CONTINUE

    # Leading whitespace does NOT collapse 6000ms prefill budget into 4000ms inter-token stall
    m_ws = StreamingCascadeMonitor(
        policy=real_engine.policy_defaults, prompt=prompt, ex_ante_p_cloud=0.2, cloud_allowed=True
    )
    assert m_ws.on_chunk(" \n ", 50.0).action == PrefixCascadeAction.CONTINUE
    assert m_ws.on_chunk("", 4100.0).action == PrefixCascadeAction.CONTINUE
    assert m_ws.on_chunk("", 6000.0).action == PrefixCascadeAction.ABORT_AND_ESCALATE
    # Even after prior early abort, finalize() with offline route_decision must NOT escalate!
    fin_offline = m_ws.finalize(full_text=" \n ", elapsed_ms=6050.0, route_decision=offline_dec)
    assert fin_offline.should_escalate is False
    assert fin_offline.action == CascadeAction.KEEP_LOCAL_CLOUD_DISALLOWED

    # Single-block unpunctuated 4-gram loop & 26-emoji spam caught immediately via checkpoint_char_stride
    loop_text = (
        "the quick brown fox jumps over lazy dog "
        "the quick brown fox jumps over lazy dog "
        "the quick brown fox jumps"
    )
    m_loop = StreamingCascadeMonitor(
        policy=real_engine.policy_defaults, prompt=prompt, ex_ante_p_cloud=0.4, cloud_allowed=True
    )
    assert m_loop.on_chunk(loop_text, 100.0).action == PrefixCascadeAction.ABORT_AND_ESCALATE

    m_emoji = StreamingCascadeMonitor(
        policy=real_engine.policy_defaults, prompt=prompt, ex_ante_p_cloud=0.4, cloud_allowed=True
    )
    assert m_emoji.on_chunk("\U0001f525" * 26, 100.0).action == PrefixCascadeAction.ABORT_AND_ESCALATE

    # 7-chunk vs 8-chunk finalize() consistency on identical 14-token unpunctuated text + logprob
    words14 = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
    parts7 = [
        "one two ", "three four ", "five six ", "seven eight ",
        "nine ten ", "eleven twelve ", "thirteen fourteen",
    ]
    parts8 = [
        "one two ", "three four ", "five six ", "seven ",
        "eight ", "nine ten ", "eleven twelve ", "thirteen fourteen",
    ]
    m7 = StreamingCascadeMonitor(
        policy=real_engine.policy_defaults, prompt=prompt, ex_ante_p_cloud=0.60, cloud_allowed=True
    )
    for idx, part in enumerate(parts7, start=1):
        m7.on_chunk(part, idx * 20.0, running_mean_token_logprob=-2.0)
    f7 = m7.finalize(full_text=words14, elapsed_ms=150.0, route_decision=healthy_dec, mean_token_logprob=-2.0)

    m8 = StreamingCascadeMonitor(
        policy=real_engine.policy_defaults, prompt=prompt, ex_ante_p_cloud=0.60, cloud_allowed=True
    )
    for idx, part in enumerate(parts8, start=1):
        m8.on_chunk(part, idx * 20.0, running_mean_token_logprob=-2.0)
    f8 = m8.finalize(full_text=words14, elapsed_ms=160.0, route_decision=healthy_dec, mean_token_logprob=-2.0)
    assert f7.should_escalate is True
    assert f7.action == f8.action == CascadeAction.ESCALATE_CLOUD
    assert f7.cascade_score == pytest.approx(f8.cascade_score, abs=1e-12)


def test_remediation_f26_embedding_hardening_strict_loader_and_config_invariants(
    real_engine: HybridRouterEngine,
    tmp_path: Path,
) -> None:
    # Fix 7: l2_normalize overflow/underflow safety
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    assert l2_normalize((1e200, 1e200, 0.0, 0.0)) == pytest.approx((inv_sqrt2, inv_sqrt2, 0.0, 0.0), abs=1e-15)
    assert l2_normalize((1e-200, 1e-200, 0.0, 0.0)) == pytest.approx((inv_sqrt2, inv_sqrt2, 0.0, 0.0), abs=1e-15)

    # Fix 7: EmbeddingHeadSpec temperature minimum >= 1e-6
    with pytest.raises(ValueError):
        EmbeddingHeadSpec(
            model_id="tiny-temp",
            embedding_dim=4,
            temperature=1e-308,
            intercepts=(0.0, 0.0, 0.0, 0.0),
            embedding_weights=((1.0, 0.0, 0.0, 0.0),) * 4,
        )

    # Fix 7: verify_canary() & predict() fault/NaN/wrong-dim isolation
    head = EmbeddingHeadSpec(
        model_id="h",
        embedding_dim=4,
        temperature=1.0,
        intercepts=(0.0, 0.0, 0.0, 0.0),
        embedding_weights=(
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
        canary_text="c",
        canary_embedding=(1.0, 0.0, 0.0, 0.0),
    )

    class _BadProvider:
        def __init__(self, mode: str) -> None:
            self._mode = mode

        @property
        def provider_id(self) -> str:
            return f"bad_{self._mode}"

        @property
        def embedding_dimension(self) -> int:
            return 4

        @property
        def is_available(self) -> bool:
            return True

        def embed(self, text: str) -> tuple[float, ...] | None:
            if self._mode == "nan":
                return (float("nan"), 0.0, 0.0, 0.0)
            if self._mode == "wrong_dim":
                return (1.0, 0.0)
            raise RuntimeError("Provider native crash")

    for bad_mode in ("nan", "wrong_dim", "crash"):
        clf = EmbeddingLinearRouterClassifier(
            head,
            embedding_provider=_BadProvider(bad_mode),
            fallback_classifier=real_engine.classifier,
        )
        assert clf.verify_canary() is False
        pred = clf.predict("What is today's Bitcoin price?")
        assert pred.model_id == real_engine.model.model_id
        # Direct predict_from_embedding still enforces strict validation
        with pytest.raises(ValueError):
            clf.predict_from_embedding("hi", (float("nan"), 0.0, 0.0, 0.0))

    # Fix 6: Direct config constructor invariants
    with pytest.raises(ValueError):
        UtilityPolicyConfig(reference_cloud_cost_usd=0.0)
    with pytest.raises(ValueError):
        UtilityPolicyConfig(reference_latency_ms=0.0)
    with pytest.raises(ValueError):
        UtilityPolicyConfig(presets={})
    with pytest.raises(ValueError):
        UtilityPresetWeights(lambda_cost=-0.1, lambda_latency=0.04, lambda_device=0.2, gamma_cascade=0.09)
    with pytest.raises(ValueError):
        StreamingCascadeConfig(checkpoint_chunk_interval=0)
    with pytest.raises(ValueError):
        StreamingCascadeConfig(checkpoint_char_stride=0)
    with pytest.raises(ValueError):
        StreamingCascadeConfig(max_prefill_stall_ms=0.0)

    # Fix 6: Strict model_loader.py parity with ModelLoader.kt (all reject with ArtifactValidationError)
    base_policy = json.loads(
        (REPO_ROOT / "shared" / "router_model" / "policy_defaults_v1.json").read_text(encoding="utf-8")
    )
    malformed_mutations = [
        lambda d: d["streaming_cascade"].__setitem__("enabled", "false"),
        lambda d: d["streaming_cascade"].__setitem__("checkpoint_chunk_interval", True),
        lambda d: d["streaming_cascade"].__setitem__("checkpoint_chunk_interval", 8.7),
        lambda d: d["streaming_cascade"].__setitem__("checkpoint_chunk_interval", "8"),
        lambda d: d["streaming_cascade"].__setitem__("checkpoint_char_stride", 0),
        lambda d: d["utility_policy"].__setitem__("direct_llm_output_tokens", True),
        lambda d: d["utility_policy"].__setitem__("direct_llm_output_tokens", 180.9),
        lambda d: d["utility_policy"].__setitem__("default_preset", "TURBO"),
        lambda d: d["utility_policy"].__setitem__("default_preset", None),
        lambda d: d["utility_policy"]["presets"].__setitem__("BOGUS", {"lambda_cost": 0.1, "lambda_latency": 0.1, "lambda_device": 0.1, "gamma_cascade": 0.1}),
        lambda d: d["utility_policy"]["presets"]["BALANCED"].pop("lambda_cost"),
    ]
    for idx, mutate in enumerate(malformed_mutations):
        doc = json.loads(json.dumps(base_policy))
        mutate(doc)
        bad_path = tmp_path / f"bad_policy_{idx}.json"
        bad_path.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(ArtifactValidationError):
            load_policy_defaults(bad_path)
