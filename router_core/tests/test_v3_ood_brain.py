"""Unit, tamper-integrity, ReDoS-safety, and golden conformance tests for v3 OOD Router Brain."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from router_core.cost import CostLatencyEstimator
from router_core.engine import HybridRouterEngine
from router_core.features import normalize_text
from router_core.payload_splitter import split_instruction_and_payload
from router_core.pii import PiiDetector
from router_core.semantic_interfaces import RouterClassifier
from router_core.types import (
    INTENT_CLASS_ORDER,
    ArtifactValidationError,
    DeviceContext,
    ModelIntegrityError,
    PrivacyMode,
    UtilityPreset,
)
from router_core.utility import ExpectedUtilityRouter
from router_core.v3_classifier import (
    V3_DENSE_FEATURE_NAMES,
    PayloadAwareRouterClassifier,
    extract_v3_dense_features,
    load_payload_aware_model,
    load_payload_aware_model_from_json_text,
    resolve_v2_balanced_model_path,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_V3_PATH = REPO_ROOT / "shared" / "conformance" / "golden_v3_ood_brain.json"


# ---------------------------------------------------------------------------
# 1. PayloadSplitter linear-time behavior & edge cases
# ---------------------------------------------------------------------------


def test_payload_splitter_fenced_code_single_multiple_unclosed_and_post_instruction() -> None:
    single = (
        "Are there known crashes with this setup?\n"
        "```kotlin\n"
        "data class Banner(val title: String)\n"
        "```"
    )
    sp = split_instruction_and_payload(single)
    assert sp.has_fenced_code is True
    assert sp.has_quoted_block is False
    assert sp.has_pasted_multiline_payload is False
    assert sp.instruction_text == "Are there known crashes with this setup?"
    assert "data class Banner" in sp.payload_text
    assert 0.3 < sp.payload_char_ratio < 0.8

    # Prefix + fenced code + post-fence instruction MUST preserve BOTH parts in instruction_text
    mid_fence = (
        "We deploy this pipeline:\n"
        "```yaml\n"
        "batch: 5s\n"
        "```\n"
        "Compare tail sampling scaling across 12 replicas versus load-balanced routing."
    )
    sp_mid = split_instruction_and_payload(mid_fence)
    assert sp_mid.has_fenced_code is True
    assert sp_mid.has_pasted_multiline_payload is False
    assert "We deploy this pipeline:" in sp_mid.instruction_text
    assert "Compare tail sampling scaling" in sp_mid.instruction_text
    assert "batch: 5s" in sp_mid.payload_text

    # Unclosed fence
    unclosed = "Format this JSON:\n```json\n{\"a\": 1"
    sp_unc = split_instruction_and_payload(unclosed)
    assert sp_unc.has_fenced_code is True
    assert sp_unc.instruction_text == "Format this JSON:"
    assert sp_unc.payload_text == '```json\n{"a": 1'


def test_payload_splitter_quoted_blocks_ascii_curly_short_and_unpaired() -> None:
    ascii_q = (
        "Do not search online; shorten this footnote:\n"
        '"All bibliographic citations, archival references, and comparative benchmark tables '
        'must follow Chicago style."'
    )
    sp = split_instruction_and_payload(ascii_q)
    assert sp.has_quoted_block is True
    assert sp.has_fenced_code is False
    assert "citations" not in sp.instruction_text
    assert "benchmark" not in sp.instruction_text
    assert "shorten this footnote" in sp.instruction_text

    curly_q = (
        "Proofread this memo:\n"
        "\u201cOur latest release notes explain how version three reduces startup flicker "
        "and compare benchmarks.\u201d"
    )
    sp_c = split_instruction_and_payload(curly_q)
    assert sp_c.has_quoted_block is True
    assert "latest" not in sp_c.instruction_text
    assert "benchmarks" not in sp_c.instruction_text

    # Short inline quotes (< 40 code points) must NOT be stripped
    short_q = 'Explain "pass by value" versus "pass by reference" in programming.'
    sp_s = split_instruction_and_payload(short_q)
    assert sp_s.has_quoted_block is False
    assert sp_s.payload_text == ""
    assert sp_s.payload_char_ratio == 0.0
    assert sp_s.instruction_text == short_q

    # Unpaired quotes must be handled safely without stripping
    unpaired = 'What is the pitch diameter of a 1/2" UNC bolt?'
    sp_u = split_instruction_and_payload(unpaired)
    assert sp_u.has_quoted_block is False
    assert sp_u.instruction_text == unpaired


def test_payload_splitter_multiline_payload_vs_preserved_multiline_questions() -> None:
    colon_payload = (
        "Summarize this sprint update:\n"
        "Checkout tests passed across all staging clusters and mobile release candidate "
        "signed off ahead of schedule."
    )
    sp = split_instruction_and_payload(colon_payload)
    assert sp.has_pasted_multiline_payload is True
    assert sp.instruction_text == "Summarize this sprint update:"
    assert "Checkout tests passed" in sp.payload_text

    blank_line_payload = (
        "Write a one-sentence recap of this field note.\n\n"
        "Crew B finished replacing twelve corroded valve seals along north canal gate 4 "
        "and pressure stayed nominal for three hours."
    )
    sp_b = split_instruction_and_payload(blank_line_payload)
    assert sp_b.has_pasted_multiline_payload is True
    assert sp_b.instruction_text == "Write a one-sentence recap of this field note."

    q_prefix_payload = (
        "Could you tighten this bakery note into one line?\n"
        "All sourdough boules left the deck oven at 04:20 and cooled on birch racks for "
        "ninety minutes before crate sealing."
    )
    sp_qp = split_instruction_and_payload(q_prefix_payload)
    assert sp_qp.has_pasted_multiline_payload is True
    assert sp_qp.instruction_text == "Could you tighten this bakery note into one line?"

    # Multi-line questions MUST NOT be stripped
    q_list = (
        "Evaluate migrating our telemetry store to ClickHouse:\n"
        "- How do ZSTD compression ratios compare on JSON logs?\n"
        "- What pitfalls appear during shard rebalancing?"
    )
    sp_ql = split_instruction_and_payload(q_list)
    assert sp_ql.has_pasted_multiline_payload is False
    assert sp_ql.payload_text == ""
    assert sp_ql.instruction_text == q_list

    two_line_q = (
        "How does mark-and-sweep reclaim cyclic graphs?\n"
        "Why does reference counting leak cycles without weak pointers?"
    )
    sp_2q = split_instruction_and_payload(two_line_q)
    assert sp_2q.has_pasted_multiline_payload is False
    assert sp_2q.instruction_text == two_line_q

    short_ctx_q = (
        "How does TCP slow start ramp up the congestion window?\n"
        "Please answer briefly for an introductory networking class."
    )
    sp_sc = split_instruction_and_payload(short_ctx_q)
    assert sp_sc.has_pasted_multiline_payload is False
    assert sp_sc.instruction_text == short_ctx_q


def test_payload_splitter_blank_instruction_fallback_and_empty_inputs() -> None:
    code_only = "```python\ndef add(a, b):\n    return a + b\n```"
    sp = split_instruction_and_payload(code_only)
    assert sp.has_fenced_code is True
    assert sp.payload_char_ratio == pytest.approx(1.0, abs=1e-12)
    assert sp.instruction_text == normalize_text(code_only)
    assert sp.payload_text == code_only

    for blank in ("", "   \t\u00a0\u3000\r\n  "):
        sp_empty = split_instruction_and_payload(blank)
        assert sp_empty.instruction_text == ""
        assert sp_empty.payload_text == ""
        assert sp_empty.has_fenced_code is False
        assert sp_empty.has_quoted_block is False
        assert sp_empty.has_pasted_multiline_payload is False
        assert sp_empty.payload_char_ratio == 0.0


def test_payload_splitter_linear_time_redos_safety_on_30kb_adversarial_inputs() -> None:
    adversarial_inputs = [
        '"' * 30_000,
        "\u201c" * 30_000,
        "\u201c" + ("a" * 39 + "\u201c") * 750,
        "```" * 10_000,
        ":\n" * 15_000,
        "header:\n" + ("word " * 6_000),
    ]
    t0 = time.perf_counter()
    for payload in adversarial_inputs:
        res = split_instruction_and_payload(payload)
        assert 0.0 <= res.payload_char_ratio <= 1.0
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, f"30KB adversarial splitting took {elapsed:.3f}s (expected < 0.5s)"


# ---------------------------------------------------------------------------
# 2. PayloadAwareRouterClassifier protocol, ExpectedUtilityRouter, & tamper checks
# ---------------------------------------------------------------------------


def test_v3_classifier_implements_protocol_and_plugs_into_expected_utility_router() -> None:
    clf = PayloadAwareRouterClassifier.default()
    assert isinstance(clf, RouterClassifier)
    assert clf.model_id == "hybrid-router-multinomial-v2-balanced"

    engine = HybridRouterEngine.default()
    util_router = ExpectedUtilityRouter(
        classifier=clf,
        pii_detector=PiiDetector(engine.pii_rules),
        policy=engine.policy_defaults,
        cost_estimator=CostLatencyEstimator(engine.pricing),
        model_thresholds=clf.model.thresholds,
    )
    res = util_router.route(
        "Do not search online; shorten this footnote:\n"
        '"All latest release notes, stock price references, and benchmark citations must be archived."',
        privacy_mode=PrivacyMode.STRICT_LOCAL,
        device_context=DeviceContext.default_healthy(),
        preset=UtilityPreset.BALANCED,
    )
    assert res.decision.ml_prediction is not None
    assert res.decision.ml_prediction.model_id == clf.model_id
    assert len(res.decision.to_dict()) == 21


def test_v3_model_loader_sha256_tamper_and_validation_guards(tmp_path: Path) -> None:
    model_path = resolve_v2_balanced_model_path()
    raw = model_path.read_text(encoding="utf-8")

    # Baseline clean load
    art = load_payload_aware_model(model_path, verify_sha256=True)
    assert len(art.dense_features) == len(V3_DENSE_FEATURE_NAMES)
    assert art.dense_z_clip == pytest.approx(3.0, abs=1e-12)

    # 1. Tampered weight -> ModelIntegrityError
    tampered = raw.replace('"tau_low": 0.38', '"tau_low": 0.39', 1)
    assert tampered != raw
    with pytest.raises(ModelIntegrityError):
        load_payload_aware_model_from_json_text(tampered, verify_sha256=True)

    # 2. Tampered digest -> ModelIntegrityError
    bad_sha = raw.replace(art.artifact_sha256, "0" * 64, 1)
    with pytest.raises(ModelIntegrityError):
        load_payload_aware_model_from_json_text(bad_sha, verify_sha256=True)

    # 3. Missing digest -> ModelIntegrityError
    doc = json.loads(raw)
    doc_no_sha = dict(doc)
    del doc_no_sha["artifact_sha256"]
    with pytest.raises(ModelIntegrityError):
        load_payload_aware_model_from_json_text(json.dumps(doc_no_sha), verify_sha256=True)

    # 4. Nested artifact_sha256 key -> ModelIntegrityError
    doc_nested = dict(doc)
    doc_nested["metadata"] = dict(doc["metadata"], artifact_sha256="a" * 64)
    with pytest.raises(ModelIntegrityError):
        load_payload_aware_model_from_json_text(json.dumps(doc_nested), verify_sha256=True)

    # 5. Non-UTF-8 bytes -> ModelIntegrityError
    bad_file = tmp_path / "bad_utf8.json"
    bad_file.write_bytes(b"\xff\xfe{}")
    with pytest.raises(ModelIntegrityError):
        load_payload_aware_model(bad_file, verify_sha256=True)

    # 6. Structural validation guards (verify_sha256=False)
    doc_bad_clip = json.loads(raw)
    doc_bad_clip["dense_normalization"]["z_clip"] = 0.0
    with pytest.raises(ArtifactValidationError):
        load_payload_aware_model_from_json_text(json.dumps(doc_bad_clip), verify_sha256=False)

    doc_bad_arch = json.loads(raw)
    doc_bad_arch["architecture"] = "wrong_arch"
    with pytest.raises(ArtifactValidationError):
        load_payload_aware_model_from_json_text(json.dumps(doc_bad_arch), verify_sha256=False)

    doc_bad_dense = json.loads(raw)
    doc_bad_dense["dense_features"] = doc_bad_dense["dense_features"][:-1]
    with pytest.raises(ArtifactValidationError):
        load_payload_aware_model_from_json_text(json.dumps(doc_bad_dense), verify_sha256=False)


def test_v3_dense_features_clipping_and_token_ratio_cap() -> None:
    clf = PayloadAwareRouterClassifier.default()
    huge_query = "Summarize this ledger:\n" + ("entry12345 " * 2000)
    raw_dense = extract_v3_dense_features(huge_query)
    assert len(raw_dense) == 15
    assert raw_dense[-1] == pytest.approx(4.0, abs=1e-12)

    pred = clf.predict(huge_query, top_k=100)
    max_allowed = clf.model.dense_z_clip * clf.model.dense_block_scale + 1e-12
    for fc in pred.top_features:
        if fc.feature_type == "dense":
            assert abs(fc.value) <= max_allowed


# ---------------------------------------------------------------------------
# 3. Golden conformance fixture verification (>= 35 vectors, <= 1e-12 parity)
# ---------------------------------------------------------------------------


def test_golden_v3_ood_brain_conformance_matches_python_within_1e_12() -> None:
    assert GOLDEN_V3_PATH.is_file(), f"Missing conformance fixture: {GOLDEN_V3_PATH}"
    fixture = json.loads(GOLDEN_V3_PATH.read_text(encoding="utf-8"))
    tol = float(fixture["parity_tolerance"])
    assert tol <= 1e-12
    assert fixture["vector_count"] >= 35
    assert len(fixture["vectors"]) == fixture["vector_count"]

    clf = PayloadAwareRouterClassifier.default()
    assert fixture["model_artifact_sha256"] == clf.model.artifact_sha256

    for vec in fixture["vectors"]:
        vid = vec["id"]
        pred, split = clf.predict_with_split(vec["query"], top_k=int(vec["top_k"]))

        exp_sp = vec["expected_split"]
        assert split.instruction_text == exp_sp["instruction_text"], f"[{vid}] instruction_text"
        assert split.payload_text == exp_sp["payload_text"], f"[{vid}] payload_text"
        assert split.has_fenced_code == exp_sp["has_fenced_code"], f"[{vid}] has_fenced_code"
        assert split.has_quoted_block == exp_sp["has_quoted_block"], f"[{vid}] has_quoted_block"
        assert (
            split.has_pasted_multiline_payload == exp_sp["has_pasted_multiline_payload"]
        ), f"[{vid}] has_pasted_multiline_payload"
        assert split.payload_char_ratio == pytest.approx(
            exp_sp["payload_char_ratio"], abs=tol
        ), f"[{vid}] payload_char_ratio"

        exp_pr = vec["expected_prediction"]
        assert pred.model_id == exp_pr["model_id"], f"[{vid}] model_id"
        assert pred.predicted_class.value == exp_pr["predicted_class"], f"[{vid}] predicted_class"
        assert pred.p_cloud == pytest.approx(exp_pr["p_cloud"], abs=tol), f"[{vid}] p_cloud"
        assert pred.confidence == pytest.approx(exp_pr["confidence"], abs=tol), f"[{vid}] confidence"
        assert pred.normalized_entropy == pytest.approx(
            exp_pr["normalized_entropy"], abs=tol
        ), f"[{vid}] normalized_entropy"
        assert pred.estimated_tokens == exp_pr["estimated_tokens"], f"[{vid}] estimated_tokens"

        for cls in INTENT_CLASS_ORDER:
            assert pred.class_probabilities[cls.value] == pytest.approx(
                exp_pr["class_probabilities"][cls.value], abs=tol
            ), f"[{vid}] prob[{cls.value}]"
        for k in range(4):
            assert pred.logits[k] == pytest.approx(exp_pr["logits"][k], abs=tol), f"[{vid}] logit[{k}]"
        assert len(pred.dense_features) == len(exp_pr["raw_dense_features"])
        for j, exp_v in enumerate(exp_pr["raw_dense_features"]):
            assert pred.dense_features[j] == pytest.approx(exp_v, abs=tol), f"[{vid}] dense[{j}]"
        assert len(pred.top_features) == len(exp_pr["top_features"]), f"[{vid}] top_features len"
        for fc, exp_fc in zip(pred.top_features, exp_pr["top_features"], strict=True):
            assert fc.name == exp_fc["name"]
            assert fc.feature_type == exp_fc["feature_type"]
            assert fc.direction == exp_fc["direction"]
            assert fc.value == pytest.approx(exp_fc["value"], abs=tol)
            assert fc.cloud_contribution == pytest.approx(exp_fc["cloud_contribution"], abs=tol)
