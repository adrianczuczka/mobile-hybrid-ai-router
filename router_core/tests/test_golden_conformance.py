"""Golden conformance verification against shared/conformance/golden_routing_cases.json."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

from router_core.engine import HybridRouterEngine
from router_core.features import DENSE_FEATURE_NAMES, extract_dense_features, normalize_text
from router_core.types import INTENT_CLASS_ORDER, DeviceContext, PrivacyMode

from .conftest import CONFORMANCE_PATH


def test_golden_conformance_suite_full_parity(
    real_engine: HybridRouterEngine, schemas_dir: Path
) -> None:
    assert CONFORMANCE_PATH.is_file(), f"Missing golden conformance file: {CONFORMANCE_PATH}"
    suite = json.loads(CONFORMANCE_PATH.read_text(encoding="utf-8"))

    assert suite["case_count"] >= 60
    assert suite["case_count"] == len(suite["cases"])
    assert suite["model_artifact_sha256"] == real_engine.model.artifact_sha256
    tol = float(suite["probability_tolerance"])
    assert tol <= 1e-6

    dc_schema = json.loads((schemas_dir / "device_context.schema.json").read_text(encoding="utf-8"))
    rd_schema = json.loads((schemas_dir / "routing_decision.schema.json").read_text(encoding="utf-8"))
    dc_validator = jsonschema.Draft202012Validator(dc_schema)
    rd_validator = jsonschema.Draft202012Validator(rd_schema)

    max_prob_delta = 0.0
    for case in suite["cases"]:
        cid = case["id"]
        inp = case["input"]
        exp = case["expected"]

        dc_validator.validate(inp["device_context"])
        ctx = DeviceContext.from_dict(inp["device_context"])
        query = inp["query"]

        # Verify normalization & 18 dense features parity
        assert normalize_text(query) == case["diagnostics"]["normalized_text"], cid
        dense_actual = extract_dense_features(query)
        for name, val in zip(DENSE_FEATURE_NAMES, dense_actual, strict=True):
            assert val == pytest.approx(case["diagnostics"]["dense_features"][name], abs=1e-12), (
                f"{cid}: dense feature {name}"
            )

        decision = real_engine.route(
            query,
            privacy_mode=PrivacyMode(inp["privacy_mode"]),
            device_context=ctx,
            enable_cascade=bool(inp["enable_cascade"]),
        )
        decision_dict = decision.to_dict()
        rd_validator.validate(decision_dict)

        if PrivacyMode(inp["privacy_mode"]) in (
            PrivacyMode.STRICT_LOCAL,
            PrivacyMode.REDACT_THEN_CLOUD,
        ):
            serialized = json.dumps(decision_dict)
            dec_repr = repr(decision)
            for raw_secret in decision.pii_scan.redaction_map.values():
                assert raw_secret not in serialized, f"{cid}: raw PII leaked in to_dict()"
                assert raw_secret not in dec_repr, f"{cid}: raw PII leaked in repr()"

        assert decision.target.value == exp["target"], cid
        assert decision.primary_reason.value == exp["primary_reason"], cid
        assert [r.value for r in decision.reason_codes] == exp["reason_codes"], cid
        assert list(decision.warnings) == exp["warnings"], cid
        assert decision.policy_level_triggered.value == exp["policy_level_triggered"], cid
        assert decision.cloud_allowed is exp["cloud_allowed"], cid
        assert decision.outbound_query == exp["outbound_query"], cid
        assert decision.sanitized_query == exp["sanitized_query"], cid
        assert decision.estimated_input_tokens == exp["estimated_input_tokens"], cid
        assert decision.effective_tau_low == pytest.approx(exp["effective_tau_low"], abs=1e-12), cid
        assert decision.effective_tau_high == pytest.approx(exp["effective_tau_high"], abs=1e-12), cid
        assert decision.effective_binary_tau == pytest.approx(exp["effective_binary_tau"], abs=1e-12), cid
        assert decision.pii_scan.to_dict() == exp["pii"], cid

        if exp["probabilities"] is None:
            assert decision.ml_prediction is None, cid
        else:
            assert decision.ml_prediction is not None, cid
            ml = decision.ml_prediction
            assert ml.predicted_class.value == exp["predicted_intent"], cid
            for cls in INTENT_CLASS_ORDER:
                delta = abs(ml.class_probabilities[cls.value] - exp["probabilities"][cls.value])
                max_prob_delta = max(max_prob_delta, delta)
                assert delta <= tol, f"{cid}: {cls.value} delta={delta}"
            assert abs(ml.p_cloud - exp["p_cloud"]) <= tol, cid
            assert abs(ml.confidence - exp["confidence"]) <= tol, cid
            assert abs(ml.normalized_entropy - exp["normalized_entropy"]) <= tol, cid

        if "cascade_test" in case:
            ct = case["cascade_test"]
            ec = case["expected_cascade"]
            c_dec = real_engine.evaluate_cascade(
                prompt=query,
                local_response=ct["local_response"],
                route_decision=decision,
                hop_count=ct["hop_count"],
                mean_token_logprob=ct["mean_token_logprob"],
            )
            assert c_dec.to_dict() == ec, cid

    assert max_prob_delta <= 1e-12
