"""Tier 1 Feature Coverage Tests: F5 (ML Classifier), F6 (Py<->Kt Parity), F7 (Cascade), F8 (Deepen in Cloud).

20 opaque-box happy-path contract tests:
- F5: 5 tests
- F6: 5 tests
- F7: 5 tests
- F8: 5 tests
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import time
from typing import Any

import pytest

from tests.e2e.harness import (
    DENSE_FEATURE_NAMES,
    ROUTER_CLASSES,
    AndroidSourceContractInspector,
    GradleRunner,
    HttpSseClient,
    KotlinRouterRunner,
    LiveBackendProcess,
    MockOpenAIServer,
    MockSearchAndSsrfServer,
    RouterCoreAdapter,
    compute_quantile,
    load_json,
    load_jsonl,
    make_device_context,
    parse_junit_xml_dir,
    require_path,
    sha256_file,
    strip_kotlin_comments,
    unwrap_golden_case,
    validate_json_with_schema,
)


def _extract_golden_cases(raw_golden: Any) -> list[dict[str, Any]]:
    if isinstance(raw_golden, list):
        return [c for c in raw_golden if isinstance(c, dict)]
    if isinstance(raw_golden, dict):
        for key in ("cases", "vectors", "golden_cases"):
            val = raw_golden.get(key)
            if isinstance(val, list):
                return [c for c in val if isinstance(c, dict)]
    raise AssertionError(f"Unexpected golden_routing_cases.json structure: {type(raw_golden)}")


# =============================================================================
# Feature F5: Portable Lightweight ML Classifier (<20 ms) (5 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F5")
def test_f05_router_model_artifact_matches_schema_and_exact_metadata(
    shared_dir: pathlib.Path,
    evals_dir: pathlib.Path,
) -> None:
    model_path = require_path(
        shared_dir / "router_model" / "router_model_v1.json",
        "F5",
        "shared/router_model/router_model_v1.json",
    )
    schema_path = require_path(
        shared_dir / "schemas" / "router_model.schema.json",
        "F5",
        "shared/schemas/router_model.schema.json",
    )
    train_path = require_path(
        evals_dir / "datasets" / "router_train_val.jsonl",
        "F5",
        "evals/datasets/router_train_val.jsonl",
    )

    model = load_json(model_path)
    validate_json_with_schema(model, schema_path, feature="F5")

    assert model["schema_version"] == "1.0.0"
    assert model["model_id"] == "hybrid-router-multinomial-v1"
    assert model["architecture"] == "tfidf_dense_multinomial_logreg"
    assert tuple(model["classes"]) == ROUTER_CLASSES

    temp = float(model["calibration"]["temperature"])
    assert math.isfinite(temp) and temp > 0.0

    thresholds = model["thresholds"]
    assert thresholds["tau_low"] == pytest.approx(0.38, abs=1e-9)
    assert thresholds["tau_high"] == pytest.approx(0.62, abs=1e-9)
    assert thresholds["default_binary_tau"] == pytest.approx(0.50, abs=1e-9)

    intercepts = model["intercepts"]
    assert isinstance(intercepts, list) and len(intercepts) == 4
    assert all(isinstance(b, (int, float)) and math.isfinite(float(b)) for b in intercepts)

    assert model["train_dataset_sha256"] == sha256_file(train_path)
    assert re.fullmatch(r"[0-9a-f]{64}", str(model["artifact_sha256"]))


@pytest.mark.tier1
@pytest.mark.feature("F5")
def test_f05_model_contains_word_and_char_tfidf_vocab_and_all_18_dense_features(
    shared_dir: pathlib.Path,
) -> None:
    model_path = require_path(
        shared_dir / "router_model" / "router_model_v1.json",
        "F5",
        "shared/router_model/router_model_v1.json",
    )
    model = load_json(model_path)
    vocab = model["tfidf_vocab"]
    assert isinstance(vocab, dict) and len(vocab) >= 200

    w_terms = [k for k in vocab if k.startswith("w:")]
    c_terms = [k for k in vocab if k.startswith("c:")]
    assert len(w_terms) >= 100, f"Expected >= 100 word TF-IDF terms, found {len(w_terms)}"
    assert len(c_terms) >= 100, f"Expected >= 100 char TF-IDF terms, found {len(c_terms)}"

    seen_indices: set[int] = set()
    for term, spec in vocab.items():
        idx = spec["index"]
        assert isinstance(idx, int) and idx >= 0 and idx not in seen_indices, (
            f"Invalid or duplicate index for term {term!r}: {idx}"
        )
        seen_indices.add(idx)
        idf = float(spec["idf"])
        assert math.isfinite(idf) and idf > 0.0
        weights = spec["weights"]
        assert isinstance(weights, list) and len(weights) == 4
        assert all(math.isfinite(float(w)) for w in weights)

    dense_features = model["dense_features"]
    assert isinstance(dense_features, list) and len(dense_features) == 18
    actual_names = tuple(feat["name"] for feat in dense_features)
    assert actual_names == DENSE_FEATURE_NAMES
    for feat in dense_features:
        mean_v = float(feat["mean"])
        std_v = float(feat["std"])
        weights = feat["weights"]
        assert math.isfinite(mean_v)
        assert math.isfinite(std_v) and std_v > 0.0
        assert isinstance(weights, list) and len(weights) == 4
        assert all(math.isfinite(float(w)) for w in weights)


@pytest.mark.tier1
@pytest.mark.feature("F5")
def test_f05_classifier_separates_all_four_canonical_intent_classes(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    cases = [
        (
            "LOCAL_TRANSFORM",
            "Rewrite this paragraph to be more concise and fix grammar: Our team met yesterday "
            "to talk about the Q3 launch plan and we decided we should push the release date by two weeks.",
            True,
        ),
        (
            "LOCAL_SIMPLE_QA",
            "Explain what a binary search tree is and state its average lookup time complexity.",
            True,
        ),
        (
            "CLOUD_FRESHNESS",
            "What is the current stock price of NVIDIA and the latest breaking AI news today in 2026?",
            False,
        ),
        (
            "CLOUD_COMPLEX_RESEARCH",
            "Compare LiteRT-LM vs llama.cpp vs Gemini Nano architecture trade-offs, evaluate memory "
            "and latency benchmarks, and write a deep dive survey with citations and sources.",
            False,
        ),
    ]
    for expected_cls, prompt, expect_local in cases:
        dec = router_adapter.route(
            prompt,
            privacy_mode="strict_local",
            device_context=healthy_device_context,
            enable_cascade=True,
        )
        probs = dec["probabilities"]
        assert set(probs.keys()) == set(ROUTER_CLASSES)
        argmax_cls = max(ROUTER_CLASSES, key=lambda c: probs[c])
        assert argmax_cls == expected_cls, (
            f"Expected argmax {expected_cls}, got {argmax_cls} ({probs}) on {prompt!r}"
        )
        assert abs(sum(probs.values()) - 1.0) <= 1e-6
        assert abs(dec["p_cloud"] - (probs["CLOUD_FRESHNESS"] + probs["CLOUD_COMPLEX_RESEARCH"])) <= 1e-6
        assert 0.0 <= dec["normalized_entropy"] <= 1.0
        if expect_local:
            assert dec["p_cloud"] <= 0.38
        else:
            assert dec["p_cloud"] >= 0.62


@pytest.mark.tier1
@pytest.mark.feature("F5")
def test_f05_classifier_p95_latency_under_20ms_sla(
    router_adapter: RouterCoreAdapter,
    evals_dir: pathlib.Path,
) -> None:
    bench_path = require_path(
        evals_dir / "datasets" / "benchmark_prompts.jsonl",
        "F5",
        "evals/datasets/benchmark_prompts.jsonl",
    )
    rows = load_jsonl(bench_path)
    assert len(rows) == 150
    prompts = [str(r.get("prompt") or r.get("query") or r.get("text")) for r in rows]

    # Warmup 5 prompts
    for p in prompts[:5]:
        router_adapter.classify(p)

    latencies_ms: list[float] = []
    for p in prompts:
        t0 = time.perf_counter_ns()
        res = router_adapter.classify(p)
        dt_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        latencies_ms.append(dt_ms)
        probs = res["probabilities"]
        assert len(probs) == 4 and all(math.isfinite(v) for v in probs.values())

    p50 = compute_quantile(latencies_ms, 0.50)
    p95 = compute_quantile(latencies_ms, 0.95)
    assert p95 < 20.0, f"Classifier P95 latency {p95:.2f} ms violated <20 ms SLA"
    assert p50 < 10.0, f"Classifier P50 latency {p50:.2f} ms exceeded 10 ms budget"


@pytest.mark.tier1
@pytest.mark.feature("F5")
def test_f05_training_report_records_calibration_and_mlp_ablation(
    shared_dir: pathlib.Path,
    evals_dir: pathlib.Path,
) -> None:
    model_path = require_path(
        shared_dir / "router_model" / "router_model_v1.json",
        "F5",
        "router_model_v1.json",
    )
    report_path = require_path(
        evals_dir / "results" / "training_report.json",
        "F5",
        "evals/results/training_report.json",
    )
    model = load_json(model_path)
    report = load_json(report_path)
    assert isinstance(report, dict)
    raw_text = json.dumps(report).lower()
    assert model["train_dataset_sha256"] in json.dumps(report), (
        "training_report.json must record matching `train_dataset_sha256`"
    )
    assert "temperature" in raw_text, "training_report.json must record temperature calibration"
    assert "mlp" in raw_text, "training_report.json must include MLP ablation comparison (PROJECT.md F5)"
    assert any(k in raw_text for k in ("ece", "brier")), (
        "training_report.json must report calibration metrics (ECE/Brier)"
    )


# =============================================================================
# Feature F6: Cross-Language Python <-> Kotlin Router Parity (5 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F6")
def test_f06_golden_conformance_file_contains_at_least_60_diverse_vectors(
    shared_dir: pathlib.Path,
) -> None:
    golden_path = require_path(
        shared_dir / "conformance" / "golden_routing_cases.json",
        "F6",
        "shared/conformance/golden_routing_cases.json",
    )
    cases = _extract_golden_cases(load_json(golden_path))
    assert len(cases) >= 60, f"Expected >= 60 golden conformance vectors, found {len(cases)}"

    ids = [str(c.get("id") or c.get("case_id") or "") for c in cases]
    assert all(ids) and len(set(ids)) == len(ids), "Golden conformance case IDs must be unique and non-empty"

    blob = json.dumps(cases).upper()
    for mode in ("STRICT_LOCAL", "REDACT_THEN_CLOUD", "ALLOW_CLOUD"):
        assert mode in blob, f"Golden conformance suite missing privacy mode {mode}"
    for reason in (
        "OFFLINE_FORCED_LOCAL",
        "THERMAL",
        "BATTERY",
        "LOW_MEMORY",
        "PRIVACY",
    ):
        assert reason in blob, f"Golden conformance suite missing policy dimension {reason}"
    assert "CASCADE" in blob, "Golden conformance suite must include cascade vectors"


@pytest.mark.tier1
@pytest.mark.feature("F6")
def test_f06_python_router_core_passes_100pct_golden_conformance_vectors(
    router_adapter: RouterCoreAdapter,
    shared_dir: pathlib.Path,
) -> None:
    golden_path = require_path(
        shared_dir / "conformance" / "golden_routing_cases.json",
        "F6",
        "shared/conformance/golden_routing_cases.json",
    )
    cases = _extract_golden_cases(load_json(golden_path))
    assert len(cases) >= 60

    cascade_cases_checked = 0
    for case in cases:
        u = unwrap_golden_case(case)
        case_id = u["id"]
        dec = router_adapter.route(
            u["prompt"],
            privacy_mode=u["privacy_mode"],
            device_context=u["device_context"],
            enable_cascade=u["enable_cascade"],
        )
        assertions_checked = 0
        if u["expected_target"]:
            assert dec["target"] == u["expected_target"], (
                f"[{case_id}] target mismatch: got {dec['target']}, expected {u['expected_target']}"
            )
            assertions_checked += 1
        if u["expected_primary_reason"]:
            assert dec["primary_reason"] == u["expected_primary_reason"], (
                f"[{case_id}] primary_reason mismatch: got {dec['primary_reason']}, expected {u['expected_primary_reason']}"
            )
            assertions_checked += 1
        if u["expected_pii_detected"] is not None:
            assert dec["pii_detected"] is u["expected_pii_detected"], (
                f"[{case_id}] pii_detected mismatch"
            )
            assertions_checked += 1
        if u["expected_redacted_prompt"] is not None:
            assert dec["redacted_prompt"] == u["expected_redacted_prompt"], (
                f"[{case_id}] redacted_prompt mismatch"
            )
            assertions_checked += 1
        if u["expected_probabilities"] is not None:
            assert len(dec["probabilities"]) == 4, f"[{case_id}] missing 4 class probabilities"
            for cls_name, exp_p in u["expected_probabilities"].items():
                got_p = dec["probabilities"][cls_name]
                assert abs(got_p - exp_p) <= 1e-6, (
                    f"[{case_id}] prob[{cls_name}] drift: py={got_p} vs exp={exp_p}"
                )
            assertions_checked += 1
        if u["cascade_test"] is not None and u["expected_cascade"] is not None:
            casc = router_adapter.evaluate_cascade(
                u["prompt"],
                u["cascade_test"]["local_response"],
                mean_token_logprob=u["cascade_test"]["mean_token_logprob"],
                privacy_mode=u["privacy_mode"],
                device_context=u["device_context"],
                is_classification=u["cascade_test"]["is_classification"],
                pii_has_high_risk=dec["has_high_risk_pii"],
                cascade_hop=u["cascade_test"]["hop_count"],
            )
            assert casc["should_escalate"] is u["expected_cascade"]["should_escalate"], (
                f"[{case_id}] cascade_should_escalate mismatch: got {casc}"
            )
            if u["expected_cascade"]["cascade_score"] is not None:
                assert (
                    abs(casc["cascade_score"] - u["expected_cascade"]["cascade_score"])
                    <= 1e-6
                ), f"[{case_id}] cascade_score drift"
            assertions_checked += 1
            cascade_cases_checked += 1

        assert assertions_checked >= 1, (
            f"[{case_id}] Zero expectations verified — schema mismatch in golden_routing_cases.json"
        )
    assert cascade_cases_checked >= 1, (
        "Expected >= 1 cascade_test vector verified in golden_routing_cases.json"
    )


@pytest.mark.tier1
@pytest.mark.feature("F6")
def test_f06_kotlin_router_core_gradle_conformance_suite_passes(
    kotlin_router_runner: KotlinRouterRunner,
) -> None:
    _res, summary = kotlin_router_runner.run_gradle_conformance_tests()
    assert summary.total_tests >= 5
    assert summary.failures == 0
    assert summary.errors == 0
    assert summary.skipped == 0
    matches = summary.matching_testcases(r"(golden|conformance|parity|router)")
    assert matches, (
        "Contract violation [F6]: Expected passing Kotlin `:router-core` golden conformance tests; "
        f"saw {[tc.name for tc in summary.testcases]}"
    )


@pytest.mark.tier1
@pytest.mark.feature("F6")
def test_f06_python_and_kotlin_cli_agree_within_1e6_on_all_golden_vectors(
    router_adapter: RouterCoreAdapter,
    kotlin_router_runner: KotlinRouterRunner,
    shared_dir: pathlib.Path,
) -> None:
    golden_path = require_path(
        shared_dir / "conformance" / "golden_routing_cases.json",
        "F6",
        "shared/conformance/golden_routing_cases.json",
    )
    cases = _extract_golden_cases(load_json(golden_path))
    assert len(cases) >= 60

    unwrapped = [unwrap_golden_case(c) for c in cases]
    kt_payloads: list[dict[str, Any]] = []
    for u in unwrapped:
        entry: dict[str, Any] = {
            "id": u["id"],
            "prompt": u["prompt"],
            "query": u["query"],
            "privacy_mode": u["privacy_mode"],
            "device_context": u["device_context"],
            "enable_cascade": u["enable_cascade"],
        }
        if u["cascade_test"] is not None:
            entry["local_output"] = u["cascade_test"]["local_response"]
            entry["local_response"] = u["cascade_test"]["local_response"]
            entry["hop_count"] = u["cascade_test"]["hop_count"]
            entry["cascade_hop"] = u["cascade_test"]["hop_count"]
            entry["is_classification"] = u["cascade_test"]["is_classification"]
            if u["cascade_test"]["mean_token_logprob"] is not None:
                entry["mean_token_logprob"] = u["cascade_test"]["mean_token_logprob"]
        kt_payloads.append(entry)

    kt_results = kotlin_router_runner.run_batch(kt_payloads)
    assert len(kt_results) == len(unwrapped)

    max_delta = 0.0
    non_rejected_prob_vectors = 0
    cascade_vectors_compared = 0
    for idx, (u, kt) in enumerate(zip(unwrapped, kt_results)):
        py = router_adapter.route(
            u["prompt"],
            privacy_mode=u["privacy_mode"],
            device_context=u["device_context"],
            enable_cascade=u["enable_cascade"],
        )
        assert py["target"] == kt["target"], (
            f"Vector #{idx} ({u['id']}) target mismatch: py={py['target']} kt={kt['target']}"
        )
        assert py["primary_reason"] == kt["primary_reason"], (
            f"Vector #{idx} ({u['id']}) reason mismatch: py={py['primary_reason']} kt={kt['primary_reason']}"
        )
        assert py["pii_detected"] is kt["pii_detected"], (
            f"Vector #{idx} ({u['id']}) pii_detected mismatch"
        )
        if not py["rejected"]:
            assert py["probabilities"] and kt["probabilities"], (
                f"Vector #{idx} ({u['id']}) missing probabilities on non-rejected case"
            )
            assert set(py["probabilities"].keys()) == set(ROUTER_CLASSES)
            assert set(kt["probabilities"].keys()) == set(ROUTER_CLASSES)
            for cls_name in ROUTER_CLASSES:
                diff = abs(py["probabilities"][cls_name] - kt["probabilities"][cls_name])
                max_delta = max(max_delta, diff)
                assert diff <= 1e-6, (
                    f"Vector #{idx} ({u['id']}) class {cls_name} |Δp|={diff} > 1e-6"
                )
            assert abs(py["p_cloud"] - kt["p_cloud"]) <= 1e-6
            if py["redacted_prompt"] is not None or kt["redacted_prompt"] is not None:
                assert py["redacted_prompt"] == kt["redacted_prompt"], (
                    f"Vector #{idx} ({u['id']}) redacted_prompt mismatch"
                )
            non_rejected_prob_vectors += 1

        if u["cascade_test"] is not None:
            py_casc = router_adapter.evaluate_cascade(
                u["prompt"],
                u["cascade_test"]["local_response"],
                mean_token_logprob=u["cascade_test"]["mean_token_logprob"],
                privacy_mode=u["privacy_mode"],
                device_context=u["device_context"],
                is_classification=u["cascade_test"]["is_classification"],
                pii_has_high_risk=py["has_high_risk_pii"],
                cascade_hop=u["cascade_test"]["hop_count"],
            )
            assert "cascade" in kt and isinstance(kt["cascade"], dict), (
                f"Vector #{idx} ({u['id']}) missing Kotlin cascade output"
            )
            assert kt["cascade"]["should_escalate"] is py_casc["should_escalate"], (
                f"Vector #{idx} ({u['id']}) cascade should_escalate mismatch"
            )
            assert abs(kt["cascade"]["cascade_score"] - py_casc["cascade_score"]) <= 1e-6, (
                f"Vector #{idx} ({u['id']}) cascade_score drift"
            )
            cascade_vectors_compared += 1

    assert max_delta <= 1e-6
    assert non_rejected_prob_vectors >= 50
    assert cascade_vectors_compared >= 1


@pytest.mark.tier1
@pytest.mark.feature("F6")
def test_f06_kotlin_router_core_loads_identical_shared_artifact_digests(
    shared_dir: pathlib.Path,
    android_dir: pathlib.Path,
) -> None:
    artifact_names = (
        "router_model_v1.json",
        "pii_rules_v1.json",
        "policy_defaults_v1.json",
        "pricing_v1.json",
    )
    shared_digests: dict[str, str] = {}
    for name in artifact_names:
        p = require_path(shared_dir / "router_model" / name, "F6", f"shared/router_model/{name}")
        shared_digests[name] = sha256_file(p)

    # Check any copied resources inside android/router-core or android/app have zero drift.
    router_core_dir = require_path(android_dir / "router-core", "F6", "android/router-core")
    checked_copies = 0
    for name, expected_sha in shared_digests.items():
        for copy_path in android_dir.rglob(name):
            if ".gradle" in copy_path.parts:
                continue
            checked_copies += 1
            assert sha256_file(copy_path) == expected_sha, (
                f"Contract violation [F6]: Drifted artifact copy at {copy_path} does not match shared/router_model/{name}"
            )
    # If Kotlin loads directly from shared/ via Gradle resources, verify build.gradle.kts references shared/
    build_kts = strip_kotlin_comments(
        require_path(
            router_core_dir / "build.gradle.kts", "F6", "android/router-core/build.gradle.kts"
        ).read_text(encoding="utf-8")
    )
    assert checked_copies >= 1 or "shared" in build_kts, (
        "Contract violation [F6]: Neither synchronized resource copies nor `shared/` resource wiring found for `:router-core`."
    )


# =============================================================================
# Feature F7: Cascading Router & Multi-Signal Confidence Inspector (5 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F7")
def test_f07_tri_zone_borderline_prompt_routes_local_then_cascade(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    prompt, dec_on = router_adapter.find_prompt_in_p_cloud_band(0.385, 0.615)
    assert 0.38 < dec_on["p_cloud"] < 0.62
    assert dec_on["target"] == "LOCAL_THEN_CASCADE"
    assert dec_on["primary_reason"] == "BORDERLINE_LOCAL_ATTEMPT_CASCADE"

    dec_off = router_adapter.route(
        prompt,
        privacy_mode="strict_local",
        device_context=healthy_device_context,
        enable_cascade=False,
    )
    expected_binary = "CLOUD" if dec_off["p_cloud"] >= 0.50 else "LOCAL"
    assert dec_off["target"] == expected_binary
    assert dec_off["target"] != "LOCAL_THEN_CASCADE"


@pytest.mark.tier1
@pytest.mark.feature("F7")
def test_f07_cascade_triggers_on_refusal_and_knowledge_cutoff_cues(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    prompt = "What are the latest 2026 Android GPU benchmark figures?"
    refusals = [
        "I don't have access to real-time internet data and my knowledge cutoff prevents me from checking 2026 releases.",
        "I cannot verify current stock prices or live breaking news without searching the web.",
    ]
    for output in refusals:
        res = router_adapter.evaluate_cascade(
            prompt,
            output,
            privacy_mode="strict_local",
            device_context=healthy_device_context,
        )
        assert res["should_escalate"] is True
        assert res["decision"] == "ESCALATE_CLOUD"
        assert res["cascade_score"] >= 0.60
        assert (
            res["primary_reason"] == "CASCADED_LOW_LOCAL_CONFIDENCE"
            or "CASCADED_LOW_LOCAL_CONFIDENCE" in res["reasons"]
        )


@pytest.mark.tier1
@pytest.mark.feature("F7")
def test_f07_cascade_triggers_on_4gram_repetition_loop_and_low_lexical_diversity(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    prompt = "Explain mobile neural network quantization clearly."
    loop_answer = (
        "The model runs fast on mobile hardware because the model runs fast on mobile hardware "
        "and the model runs fast on mobile hardware consistently."
    )
    low_diversity_answer = ("alpha beta gamma " * 11).strip()  # 33 tokens, 3 unique = 0.091 < 0.35

    for answer in (loop_answer, low_diversity_answer):
        res = router_adapter.evaluate_cascade(
            prompt,
            answer,
            privacy_mode="strict_local",
            device_context=healthy_device_context,
        )
        assert res["should_escalate"] is True
        assert res["decision"] == "ESCALATE_CLOUD"
        assert res["cascade_score"] >= 0.60


@pytest.mark.tier1
@pytest.mark.feature("F7")
def test_f07_cascade_triggers_on_empty_or_degenerate_short_non_classification_answer(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    prompt = "Explain how TCP congestion control works."
    for short_answer in ("", "   ", "Not sure."):
        res = router_adapter.evaluate_cascade(
            prompt,
            short_answer,
            privacy_mode="strict_local",
            device_context=healthy_device_context,
            is_classification=False,
        )
        assert res["should_escalate"] is True
        assert res["decision"] == "ESCALATE_CLOUD"
        assert res["cascade_score"] >= 0.50


@pytest.mark.tier1
@pytest.mark.feature("F7")
def test_f07_cascade_accepts_clean_high_quality_local_answer(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    prompt = "Explain how TCP congestion control works."
    good_answer = (
        "TCP congestion control dynamically adjusts the sender window using slow start, "
        "congestion avoidance, fast retransmit, and fast recovery to avoid saturating intermediate links."
    )
    res = router_adapter.evaluate_cascade(
        prompt,
        good_answer,
        mean_token_logprob=-0.35,
        privacy_mode="strict_local",
        device_context=healthy_device_context,
        is_classification=False,
    )
    assert res["should_escalate"] is False
    assert res["decision"] == "ACCEPT_LOCAL"
    assert res["cascade_score"] < 0.50
    assert res["cascade_score"] == pytest.approx(0.0, abs=1e-6)


# =============================================================================
# Feature F8: Explicit User "Deepen in Cloud" Escalation (5 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F8")
def test_f08_app_exposes_deepen_in_cloud_ui_action_and_user_deepened_code(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    gradle_runner.ensure_full_android_verification()
    app_src = "\n".join(android_static_inspector.read_module_sources("app", "main").values())
    rc_src = "\n".join(android_static_inspector.read_module_sources("router-core", "main").values())
    assert "Deepen in Cloud" in app_src, (
        "Contract violation [F8]: `:app` Compose UI must expose 'Deepen in Cloud' action."
    )
    assert "USER_DEEPENED" in app_src or "USER_DEEPENED" in rc_src, (
        "Contract violation [F8]: `USER_DEEPENED` reason/escalation marker missing in Android sources."
    )


@pytest.mark.tier1
@pytest.mark.feature("F8")
def test_f08_deepen_in_cloud_happy_path_passes_in_app_gradle_tests(
    gradle_runner: GradleRunner,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    summary = parse_junit_xml_dir(
        android_dir / "app" / "build" / "test-results" / "testDebugUnitTest",
        feature="F8",
    )
    assert summary.failures == 0
    assert summary.errors == 0
    assert summary.skipped == 0
    matches = summary.matching_testcases(r"(deepen|user_deepened|escalat)")
    assert matches, (
        "Contract violation [F8]: Expected passing `:app` unit test for 'Deepen in Cloud' / USER_DEEPENED; "
        f"saw {[tc.name for tc in summary.testcases]}"
    )


@pytest.mark.tier1
@pytest.mark.feature("F8")
def test_f08_deepen_in_cloud_streams_cited_report_from_live_fastapi_backend(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
) -> None:
    backend, mock_openai, _mock_search = clean_backend_mocks
    mock_openai.config.custom_chunks = [
        "A B-tree index maintains sorted keys ",
        "for logarithmic disk lookups [1] ",
        "and balanced page splits [2].",
    ]
    stream = http_client.stream_sse(
        "POST",
        f"{backend.base_url}/v1/research/stream",
        body={"query": "What is a B-tree index in databases?"},
    )
    assert stream.status == 200
    assert stream.headers.get("content-type", "").lower().startswith("text/event-stream")
    event_names = [e.event for e in stream.events]
    assert "status" in event_names
    assert "sources" in event_names
    assert event_names.count("delta") >= 1
    assert event_names[-1] == "done"
    done_payload = stream.events[-1].data_json
    assert isinstance(done_payload, dict)
    assert isinstance(done_payload["citations"], list) and len(done_payload["citations"]) >= 1
    assert done_payload["usage"]["total_cost_usd"] > 0.0


@pytest.mark.tier1
@pytest.mark.feature("F8")
def test_f08_deepen_in_cloud_under_redact_then_cloud_sanitizes_before_wire(
    router_adapter: RouterCoreAdapter,
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
    healthy_device_context: dict[str, Any],
) -> None:
    backend, mock_openai, mock_search = clean_backend_mocks
    raw_prompt = "Summarize notes for alice@example.com about B-tree indexing"
    dec = router_adapter.route(
        raw_prompt,
        privacy_mode="redact_then_cloud",
        device_context=healthy_device_context,
    )
    sanitized = dec["sanitized_query"]
    assert sanitized is not None
    assert "[REDACTED_EMAIL_1]" in sanitized
    assert "alice@example.com" not in sanitized

    resp = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/research",
        body={"query": sanitized},
    )
    assert resp.status == 200
    captured_queries = mock_search.captured_search_queries()
    assert len(captured_queries) >= 1
    for q in captured_queries:
        assert "alice@example.com" not in q
        assert "[REDACTED_EMAIL_1]" not in q
        assert "[REDACTED_" not in q
    for llm_req in mock_openai.captured_requests:
        assert b"alice@example.com" not in llm_req.raw_body


@pytest.mark.tier1
@pytest.mark.feature("F8")
def test_f08_user_deepened_telemetry_record_conforms_to_shared_schema(
    shared_dir: pathlib.Path,
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    schemas_dir = require_path(shared_dir / "schemas", "F8", "shared/schemas directory")
    telemetry_schemas = sorted(schemas_dir.glob("*telemetry*.json")) + sorted(
        schemas_dir.glob("*decision*.json")
    )
    assert telemetry_schemas, f"No telemetry/decision schema found under {schemas_dir}"

    schema_blobs = "\n".join(p.read_text(encoding="utf-8") for p in telemetry_schemas)
    # Verify Android code references USER_DEEPENED consistently
    app_src = "\n".join(android_static_inspector.read_module_sources("app", "main").values())
    tel_src = "\n".join(android_static_inspector.read_module_sources("telemetry", "main").values())
    rc_src = "\n".join(android_static_inspector.read_module_sources("router-core", "main").values())
    assert "USER_DEEPENED" in (app_src + tel_src + rc_src)
    # If schema constrains reason enums explicitly, USER_DEEPENED must be accepted
    for schema_path in telemetry_schemas:
        schema = load_json(schema_path)
        if "enum" in schema_blobs and "LOCAL_TRANSFORM" in schema_path.read_text(encoding="utf-8"):
            assert "USER_DEEPENED" in schema_path.read_text(encoding="utf-8"), (
                f"Schema {schema_path.name} enumerates routing reasons without USER_DEEPENED"
            )
        assert isinstance(schema, dict)
