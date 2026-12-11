"""Unit, mathematical-invariant, zero-leakage AST, and integration tests for system_one_lab."""

from __future__ import annotations

import ast
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import scipy.optimize
import scipy.sparse
from system_one_lab.hypotheses import (
    DualSpaceDistanceEstimator,
    FactorizedNoulGraphModel,
    PayloadAwareFeatureSpace,
    build_all_hypotheses,
    composite_binary_loss_and_grad,
    composite_multiclass_loss_and_grad,
    load_train_val_split,
)
from system_one_lab.metrics import (
    adaptive_calibration_error,
    binary_brier,
    binary_nll,
    compute_risk_coverage_curve,
    evaluate_system_one_model,
    expected_calibration_error,
    high_confidence_error_rate,
    mann_whitney_auroc,
    multiclass_brier,
    multiclass_nll,
)
from system_one_lab.protocol import (
    CANONICAL_CLASSES,
    DIFFICULTY_LEVELS,
    MOBILE_ROUTING_SCHEMA,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionLane,
    NoulAnswer,
    NoulQuestion,
    ScoreAnswer,
    ScoreQuestion,
    SystemOneDecision,
    SystemOneModel,
    build_mobile_routing_decision,
    decide_batch,
)

HYPOTHESES_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "system_one_lab" / "hypotheses.py"
)


@pytest.fixture(scope="module")
def all_models() -> list[SystemOneModel]:
    return build_all_hypotheses()


# ---------------------------------------------------------------------------
# 1. Typed Protocol & JSON Serialization Tests
# ---------------------------------------------------------------------------


def test_protocol_schema_and_json_roundtrip() -> None:
    schema_dict = MOBILE_ROUTING_SCHEMA.to_dict()
    encoded = json.dumps(schema_dict)
    decoded = json.loads(encoded)
    assert decoded["name"] == "mobile_hybrid_routing_v1"
    assert [c["name"] for c in decoded["choices"]] == ["intent_class"]
    assert tuple(decoded["choices"][0]["options"]) == CANONICAL_CLASSES
    assert [n["name"] for n in decoded["nouls"]] == [
        "needs_live_web",
        "needs_deep_reasoning",
        "is_local_transform",
    ]
    assert [s["name"] for s in decoded["scores"]] == ["difficulty_level"]
    assert tuple(decoded["scores"][0]["levels"]) == DIFFICULTY_LEVELS

    decision = build_mobile_routing_decision(
        model_id="test-model",
        class_probabilities=(0.05, 0.10, 0.70, 0.15),
        p_cloud=0.85,
        confidence=0.85,
        aleatoric_uncertainty=0.35,
        epistemic_uncertainty=0.12,
        ood_distance=0.42,
        lane=DecisionLane.ACT_AUTO,
        latency_ms=0.18,
    )
    assert decision.predicted_class == "CLOUD_FRESHNESS"
    assert decision.predicted_binary_target == "CLOUD"
    payload = decision.to_dict()
    roundtrip = json.loads(json.dumps(payload))
    assert roundtrip["model_id"] == "test-model"
    assert roundtrip["lane"] == "ACT_AUTO"
    assert roundtrip["choices"]["intent_class"]["selected"] == "CLOUD_FRESHNESS"
    assert roundtrip["nouls"]["needs_live_web"]["value"] is True
    assert roundtrip["nouls"]["is_local_transform"]["value"] is False
    assert 0.0 <= roundtrip["scores"]["difficulty_level"]["expected_score"] <= 1.0
    assert math.isclose(
        sum(roundtrip["scores"]["difficulty_level"]["level_probabilities"]), 1.0, abs_tol=1e-12
    )


def test_protocol_dataclasses_are_frozen() -> None:
    cq = ChoiceQuestion(name="c", options=("a", "b"))
    nq = NoulQuestion(name="n", statement="s")
    sq = ScoreQuestion(name="s", levels=("low", "high"))
    ca = ChoiceAnswer("c", "a", {"a": 0.9, "b": 0.1}, 0.9, 0.3, 0.0, DecisionLane.ACT_AUTO)
    na = NoulAnswer("n", True, 0.9, 0.9, 0.0, DecisionLane.ACT_AUTO)
    sa = ScoreAnswer("s", 0.5, (0.5, 0.5), 0.25, 0.0, 0.0, DecisionLane.DEFER_UNCERTAIN)
    for obj, field in [
        (cq, "name"),
        (nq, "statement"),
        (sq, "name"),
        (ca, "selected"),
        (na, "value"),
        (sa, "expected_score"),
    ]:
        with pytest.raises(AttributeError):
            setattr(obj, field, "mutated")


# ---------------------------------------------------------------------------
# 2. Strictly Proper Scoring Rules, Calibration & Selective Risk Tests
# ---------------------------------------------------------------------------


def test_proper_scoring_rules_exact_and_strictly_proper() -> None:
    y_bin = np.array([0, 1, 1, 0], dtype=np.int64)
    p_bin = np.array([0.1, 0.9, 0.7, 0.2], dtype=np.float64)
    expected_brier = np.mean((p_bin - y_bin) ** 2)
    assert math.isclose(binary_brier(y_bin, p_bin), float(expected_brier), abs_tol=1e-12)
    expected_nll = -np.mean(y_bin * np.log(p_bin) + (1 - y_bin) * np.log(1 - p_bin))
    assert math.isclose(binary_nll(y_bin, p_bin), float(expected_nll), abs_tol=1e-12)

    y_mc = np.array([0, 2], dtype=np.int64)
    p_mc = np.array([[0.7, 0.1, 0.1, 0.1], [0.0, 0.2, 0.6, 0.2]], dtype=np.float64)
    # Sample 0: (0.7-1)^2 + 3*0.1^2 = 0.09 + 0.03 = 0.12
    # Sample 1: 0 + 0.04 + 0.16 + 0.04 = 0.24 -> mean = 0.18
    assert math.isclose(multiclass_brier(y_mc, p_mc), 0.18, abs_tol=1e-12)
    assert math.isclose(
        multiclass_nll(y_mc, p_mc), -0.5 * (math.log(0.7) + math.log(0.6)), abs_tol=1e-12
    )

    # Strict propriety: true generating probabilities beat shifted probabilities in expectation
    rng = np.random.default_rng(7)
    p_true = rng.uniform(0.15, 0.85, size=20000)
    y_draw = (rng.uniform(size=20000) < p_true).astype(np.int64)
    p_miscal = np.clip(p_true**0.5, 0.01, 0.99)
    assert binary_brier(y_draw, p_true) < binary_brier(y_draw, p_miscal)
    assert binary_nll(y_draw, p_true) < binary_nll(y_draw, p_miscal)


def test_ece_and_ace_calibration_and_permutation_invariance() -> None:
    # Perfectly calibrated binary bins: 0.2 has 20% 1s, 0.8 has 80% 1s
    probs = np.array([0.2] * 10 + [0.8] * 10, dtype=np.float64)
    y = np.array([1, 1] + [0] * 8 + [1] * 8 + [0, 0], dtype=np.int64)
    assert math.isclose(expected_calibration_error(y, probs, n_bins=5), 0.0, abs_tol=1e-12)
    assert math.isclose(adaptive_calibration_error(y, probs, n_bins=2), 0.0, abs_tol=1e-12)

    # Permutation invariance of ACE under tied scores
    rng = np.random.default_rng(123)
    perm = rng.permutation(len(probs))
    assert math.isclose(
        adaptive_calibration_error(y, probs, n_bins=4),
        adaptive_calibration_error(y[perm], probs[perm], n_bins=4),
        abs_tol=1e-12,
    )

    # 2D multiclass ECE/ACE support
    p2d = np.array(
        [[0.9, 0.1, 0.0, 0.0], [0.9, 0.1, 0.0, 0.0], [0.1, 0.9, 0.0, 0.0], [0.1, 0.9, 0.0, 0.0]],
        dtype=np.float64,
    )
    y2d = np.array([0, 0, 1, 2], dtype=np.int64)  # 3/4 correct at conf=0.9 -> gap = |0.75 - 0.90| = 0.15
    assert math.isclose(expected_calibration_error(y2d, p2d, n_bins=10), 0.15, abs_tol=1e-12)
    assert math.isclose(adaptive_calibration_error(y2d, p2d, n_bins=2), 0.15, abs_tol=1e-12)


def test_risk_coverage_aurc_auroc_and_high_conf_error_rate() -> None:
    # Perfect ranking: all 8 correct have higher confidence than both 2 errors
    correct = np.array([True] * 8 + [False] * 2)
    conf_perfect = np.array([0.99, 0.97, 0.95, 0.93, 0.91, 0.89, 0.87, 0.85, 0.60, 0.52])
    rc_perf = compute_risk_coverage_curve(correct, conf_perfect)
    assert math.isclose(rc_perf.e_aurc, 0.0, abs_tol=1e-12)
    assert math.isclose(rc_perf.aurc, rc_perf.oracle_aurc, abs_tol=1e-12)
    assert rc_perf.auroc_error_detection == pytest.approx(1.0, abs=1e-12)
    assert rc_perf.acc_at_80_coverage == pytest.approx(1.0, abs=1e-12)
    assert rc_perf.acc_at_90_coverage == pytest.approx(8.0 / 9.0, abs=1e-12)
    assert rc_perf.coverage_at_95_acc == pytest.approx(0.80, abs=1e-12)

    # Inverted ranking: errors have highest confidence!
    conf_worst = np.array([0.52, 0.55, 0.58, 0.60, 0.62, 0.65, 0.68, 0.70, 0.95, 0.99])
    rc_worst = compute_risk_coverage_curve(correct, conf_worst)
    assert rc_worst.auroc_error_detection == pytest.approx(0.0, abs=1e-12)
    assert rc_worst.aurc > rc_perf.aurc
    assert rc_worst.e_aurc > 0.3

    # Tied confidences -> permutation-invariant and AUROC == 0.5
    conf_tied = np.full(10, 0.85)
    rc_tied_a = compute_risk_coverage_curve(correct, conf_tied)
    rc_tied_b = compute_risk_coverage_curve(correct[::-1], conf_tied)
    assert math.isclose(rc_tied_a.aurc, rc_tied_b.aurc, abs_tol=1e-12)
    assert rc_tied_a.auroc_error_detection == pytest.approx(0.5, abs=1e-12)

    # High-confidence error rate at threshold=0.80
    # 10 total, 2 wrong (indices 8, 9); on conf_worst BOTH errors have conf >= 0.80
    hc_worst = high_confidence_error_rate(correct, conf_worst, threshold=0.80)
    assert hc_worst.high_conf_error_count == 2
    assert hc_worst.rate_of_all == pytest.approx(0.20, abs=1e-12)
    assert hc_worst.rate_of_wrong == pytest.approx(1.00, abs=1e-12)

    hc_perf = high_confidence_error_rate(correct, conf_perfect, threshold=0.80)
    assert hc_perf.high_conf_error_count == 0
    assert hc_perf.rate_of_all == pytest.approx(0.0, abs=1e-12)
    assert hc_perf.rate_of_wrong == pytest.approx(0.0, abs=1e-12)

    # Single-class AUROC returns None honestly
    assert mann_whitney_auroc([0, 0, 0], [0.1, 0.2, 0.3]) is None


# ---------------------------------------------------------------------------
# 3. Analytical Gradient Verification & Feature Parity Tests
# ---------------------------------------------------------------------------


def test_analytical_proper_scoring_gradients_match_finite_differences() -> None:
    rng = np.random.default_rng(42)
    x_dense = rng.normal(size=(24, 7))
    x_csr = scipy.sparse.csr_matrix(x_dense)
    y_mc = rng.integers(0, 4, size=24, dtype=np.int64)
    y_bin = (y_mc >= 2).astype(np.float64)

    params_mc = rng.normal(scale=0.3, size=4 * 7 + 4)
    err_mc = scipy.optimize.check_grad(
        lambda p: composite_multiclass_loss_and_grad(p, x_csr, y_mc, beta=2.5, l2=0.05)[0],
        lambda p: composite_multiclass_loss_and_grad(p, x_csr, y_mc, beta=2.5, l2=0.05)[1],
        params_mc,
    )
    assert err_mc < 1e-6

    params_bin = rng.normal(scale=0.3, size=7 + 1)
    err_bin = scipy.optimize.check_grad(
        lambda p: composite_binary_loss_and_grad(p, x_csr, y_bin, beta=3.0, l2=0.05)[0],
        lambda p: composite_binary_loss_and_grad(p, x_csr, y_bin, beta=3.0, l2=0.05)[1],
        params_bin,
    )
    assert err_bin < 1e-6


def test_single_vs_batch_feature_and_distance_parity() -> None:
    train_records, val_records = load_train_val_split()
    train_prompts = [r.prompt for r in train_records]
    val_prompts = [r.prompt for r in val_records]

    space, _, x_tr_tfidf, x_tr_dense = PayloadAwareFeatureSpace.fit(train_prompts)
    _, x_va_tfidf, x_va_dense = space.transform_batch(val_prompts)
    dist_est = DualSpaceDistanceEstimator.fit(x_tr_tfidf, x_tr_dense, x_va_tfidf, x_va_dense, k=5)

    test_prompts = [
        val_prompts[0],
        val_prompts[17],
        'Shorten this quoted text:\n"Latest stock prices and current weather updates from 2026."',
        "Has FastAPI fixed this bug?\n```python\nasync def lifespan(app):\n    yield\n```",
        "qxzwv plmnbv kjhfg zxcvbq",
        "",
    ]
    _, batch_tfidf, batch_dense = space.transform_batch(test_prompts)
    batch_d_t, batch_d_d = dist_est.distances_batch(batch_tfidf, batch_dense)

    for i, prompt in enumerate(test_prompts):
        t_idx, t_vals, dense, raw_norm = space.featurize_single(prompt)
        expected_tfidf = batch_tfidf[i].toarray().ravel()
        actual_tfidf = np.zeros_like(expected_tfidf)
        actual_tfidf[t_idx] = t_vals
        assert np.max(np.abs(actual_tfidf - expected_tfidf)) <= 1e-12
        assert np.max(np.abs(dense - batch_dense[i])) <= 1e-12

        d_t, d_d = dist_est.distances_single(t_idx, t_vals, dense, raw_norm)
        assert abs(d_t - float(batch_d_t[i])) <= 1e-12
        assert abs(d_d - float(batch_d_d[i])) <= 1e-12


# ---------------------------------------------------------------------------
# 4. STRICT ZERO-LEAKAGE AST & SPLIT ENFORCEMENT
# ---------------------------------------------------------------------------


def test_hypotheses_strict_zero_leakage_ast_and_source() -> None:
    source = HYPOTHESES_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(HYPOTHESES_PATH))

    forbidden_substrings = (
        "benchmark_prompts",
        "ood_paraphrase_stress",
        "multiturn_sessions",
    )

    # 1. Check raw source (including comments and docstrings)
    source_lower = source.lower()
    for token in forbidden_substrings:
        assert token not in source_lower, f"Zero-leakage violation: {token!r} found in hypotheses.py"

    # 2. Check AST imports & string constants explicitly
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("router_evals"), (
                    f"hypotheses.py must not import router_evals (found {alias.name!r})"
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("router_evals"), (
                f"hypotheses.py must not import from router_evals (found {mod!r})"
            )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val_lower = node.value.lower()
            for token in forbidden_substrings:
                assert token not in val_lower, (
                    f"Forbidden dataset string {token!r} found in AST literal"
                )


def test_train_val_stratified_split_counts_and_disjointness() -> None:
    train_records, val_records = load_train_val_split()
    assert len(train_records) == 544
    assert len(val_records) == 136
    assert set(r.id for r in train_records).isdisjoint(r.id for r in val_records)
    assert Counter(r.intent_class for r in train_records) == {c: 136 for c in CANONICAL_CLASSES}
    assert Counter(r.intent_class for r in val_records) == {c: 34 for c in CANONICAL_CLASSES}


# ---------------------------------------------------------------------------
# 5. End-to-End Hypotheses H0-H5 Contract & Mathematical Invariants
# ---------------------------------------------------------------------------


def test_all_hypotheses_conform_to_protocol_and_invariants(
    all_models: list[SystemOneModel],
) -> None:
    expected_ids = [
        "H0_v1_frozen",
        "H0_v3_mle_temp",
        "H1_proper_scoring_rlcd",
        "H2_factorized_noul_graph",
        "H3_epistemic_sngp_distance",
        "H4_bootstrap_epistemic_ensemble",
        "H5_mobile_system_one_synergy",
    ]
    assert [m.model_id for m in all_models] == expected_ids

    train_records, val_records = load_train_val_split()
    id_prompt = train_records[0].prompt
    oov_prompt = "qxzwv plmnbv kjhfg zxcvbq"
    sample_prompts = [val_records[0].prompt, val_records[34].prompt, oov_prompt]

    by_id: dict[str, SystemOneModel] = {m.model_id: m for m in all_models}

    for model in all_models:
        assert isinstance(model, SystemOneModel)
        decisions = decide_batch(model, sample_prompts)
        assert len(decisions) == len(sample_prompts)
        for dec in decisions:
            assert isinstance(dec, SystemOneDecision)
            assert dec.model_id == model.model_id
            assert dec.predicted_class in CANONICAL_CLASSES
            assert math.isclose(sum(dec.class_probabilities), 1.0, abs_tol=1e-9)
            assert all(0.0 <= p <= 1.0 for p in dec.class_probabilities)
            assert 0.0 <= dec.p_cloud <= 1.0
            assert 0.0 <= dec.confidence <= 1.0
            assert 0.0 <= dec.aleatoric_uncertainty <= 1.0
            assert 0.0 <= dec.epistemic_uncertainty <= 1.0
            assert dec.ood_distance >= 0.0
            assert isinstance(dec.lane, DecisionLane)
            assert dec.latency_ms >= 0.0
            assert set(dec.choices.keys()) == {"intent_class"}
            assert set(dec.nouls.keys()) == {
                "needs_live_web",
                "needs_deep_reasoning",
                "is_local_transform",
            }
            assert set(dec.scores.keys()) == {"difficulty_level"}
            # Full JSON round-trip check
            assert json.loads(json.dumps(dec.to_dict()))["model_id"] == model.model_id

    # H2 Noisy-OR exact invariant
    h2 = by_id["H2_factorized_noul_graph"]
    assert isinstance(h2, FactorizedNoulGraphModel)
    h2_dec = h2.decide(val_records[10].prompt)
    p_fresh = h2_dec.nouls["needs_live_web"].probability_true
    p_research = h2_dec.nouls["needs_deep_reasoning"].probability_true
    assert math.isclose(
        h2_dec.p_cloud, 1.0 - (1.0 - p_fresh) * (1.0 - p_research), abs_tol=1e-12
    )

    # H3 SNGP distance awareness: OOV gibberish has higher OOD distance & epistemic than train prompt
    h3 = by_id["H3_epistemic_sngp_distance"]
    dec_id = h3.decide(id_prompt)
    dec_oov = h3.decide(oov_prompt)
    assert dec_oov.ood_distance > dec_id.ood_distance
    assert dec_oov.epistemic_uncertainty > dec_id.epistemic_uncertainty

    # H4 Aleatoric + Epistemic decomposition invariant: H_aleatoric + H_epistemic == H_total <= 1
    h4 = by_id["H4_bootstrap_epistemic_ensemble"]
    dec_h4 = h4.decide(val_records[5].prompt)
    assert dec_h4.aleatoric_uncertainty + dec_h4.epistemic_uncertainty <= 1.0 + 1e-9

    # H5 Synergy OOD distance & epistemic sensitivity
    h5 = by_id["H5_mobile_system_one_synergy"]
    dec_h5_id = h5.decide(id_prompt)
    dec_h5_oov = h5.decide(oov_prompt)
    assert dec_h5_oov.ood_distance > dec_h5_id.ood_distance
    assert dec_h5_oov.epistemic_uncertainty > dec_h5_id.epistemic_uncertainty


def test_evaluate_system_one_model_with_ood_categories(
    all_models: list[SystemOneModel],
) -> None:
    _, val_records = load_train_val_split()
    synthetic_ood = [
        {
            "id": f"syn_{i}",
            "prompt": r.prompt,
            "intent_class": r.intent_class,
            "binary_target": r.binary_target,
            "ood_category": "cat_a" if i % 2 == 0 else "cat_b",
        }
        for i, r in enumerate(val_records[:20])
    ]
    h5 = [m for m in all_models if m.model_id == "H5_mobile_system_one_synergy"][0]
    report = evaluate_system_one_model(h5, synthetic_ood)
    assert report["provenance"] == "[MEASURED]"
    assert report["n_samples"] == 20
    assert math.isclose(sum(report["lane_rates"].values()), 1.0, abs_tol=1e-12)
    assert set(report["per_ood_category"].keys()) == {"cat_a", "cat_b"}
    assert report["latency_p50_ms"] > 0.0
    assert report["latency_p95_ms"] >= report["latency_p50_ms"]
    assert 0.0 <= report["binary_brier"] <= 1.0
    assert 0.0 <= report["aurc"] <= 1.0
    assert report["e_aurc"] >= 0.0
    # Verify JSON-serializability of full report
    assert json.loads(json.dumps(report))["model_id"] == "H5_mobile_system_one_synergy"
