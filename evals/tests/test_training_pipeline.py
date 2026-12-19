"""End-to-end training pipeline, calibration, MLP ablation, reproducibility, and conformance tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from router_core.engine import HybridRouterEngine
from router_core.model_loader import load_router_model, verify_model_sha256_text
from router_core.types import INTENT_CLASS_ORDER, DeviceContext, PrivacyMode
from router_evals.dataset import (
    CANONICAL_CLASSES,
    DEFAULT_BENCHMARK_PATH,
    DEFAULT_TRAIN_VAL_PATH,
    load_benchmark_dataset,
    normalize_for_leakage,
    tokenize_words_for_leakage,
    word_trigram_jaccard,
)
from router_evals.training.generate_conformance import (
    DEFAULT_CONFORMANCE_PATH,
    generate_conformance,
)
from router_evals.training.train_router import (
    DEFAULT_MODEL_OUTPUT_PATH,
    DEFAULT_REPORT_OUTPUT_PATH,
    DEFAULT_SCHEMA_PATH,
    train_router,
)


def test_committed_model_schema_and_hash_integrity() -> None:
    raw_text = DEFAULT_MODEL_OUTPUT_PATH.read_text(encoding="utf-8")
    verified_sha = verify_model_sha256_text(raw_text)
    doc = json.loads(raw_text)
    assert doc["artifact_sha256"] == verified_sha

    schema = json.loads(DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.Draft202012Validator(schema).validate(doc)

    loaded = load_router_model(DEFAULT_MODEL_OUTPUT_PATH, verify_sha256=True)
    assert loaded.classes == CANONICAL_CLASSES
    assert len(loaded.dense_features) == 18
    assert loaded.temperature > 0.0

    # Contiguous TF-IDF indices 0..V-1
    indices = sorted(spec.index for spec in loaded.tfidf_vocab.values())
    assert indices == list(range(len(loaded.tfidf_vocab)))


def test_committed_training_report_gates_and_mlp_ablation() -> None:
    report = json.loads(DEFAULT_REPORT_OUTPUT_PATH.read_text(encoding="utf-8"))

    split = report["split"]
    assert split["total_examples"] >= 640
    assert split["train_examples"] + split["val_examples"] == split["total_examples"]
    assert split["val_fraction"] == 0.20
    assert split["stratified"] is True
    assert split["random_seed"] == 42

    assert report["validation_metrics"]["macro_f1"] >= 0.90

    cal = report["calibration"]
    assert cal["temperature"] > 0.0
    assert cal["val_ece_multiclass_calibrated"] < 0.08
    assert cal["val_ece_binary_cloud_calibrated"] < 0.08

    parity = report["sklearn_vs_router_core_parity"]
    assert parity["max_abs_prob_diff"] <= 1e-12
    assert parity["passed_1e_12"] is True

    mlp = report["mlp_ablation"]
    for key in (
        "val_macro_f1",
        "val_ece_multiclass_calibrated",
        "val_brier_multiclass_calibrated",
        "parameter_count",
        "inference_p50_ms",
        "inference_p95_ms",
    ):
        assert key in mlp
    assert mlp["parameter_count"] > report["model_comparison"]["logreg_parameter_count"]
    assert "logreg_inference_p95_ms" in report["model_comparison"]
    assert "mlp_inference_p95_ms" in report["model_comparison"]


def _assert_nested_approx_equal(
    actual: Any,
    expected: Any,
    *,
    abs_tol: float = 1e-5,
    ignore_keys: frozenset[str] = frozenset(),
    path: str = "root",
) -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"Type mismatch at {path}"
        assert set(actual.keys()) == set(expected.keys()), f"Key mismatch at {path}"
        for key in expected:
            if key in ignore_keys:
                continue
            _assert_nested_approx_equal(
                actual[key],
                expected[key],
                abs_tol=abs_tol,
                ignore_keys=ignore_keys,
                path=f"{path}.{key}",
            )
    elif isinstance(expected, list):
        assert isinstance(actual, list), f"List mismatch at {path}"
        assert len(actual) == len(expected), f"Length mismatch at {path}"
        for idx, (a_item, e_item) in enumerate(zip(actual, expected, strict=True)):
            _assert_nested_approx_equal(
                a_item,
                e_item,
                abs_tol=abs_tol,
                ignore_keys=ignore_keys,
                path=f"{path}[{idx}]",
            )
    elif isinstance(expected, float):
        assert isinstance(actual, (int, float)), f"Float mismatch at {path}"
        assert float(actual) == pytest.approx(expected, abs=abs_tol), f"Value mismatch at {path}"
    else:
        assert actual == expected, f"Value mismatch at {path}: {actual!r} != {expected!r}"


def test_training_pipeline_end_to_end_reproducibility(tmp_path: Path) -> None:
    committed = json.loads(DEFAULT_MODEL_OUTPUT_PATH.read_text(encoding="utf-8"))

    model_out = tmp_path / "router_model_v1.json"
    report_out = tmp_path / "training_report.json"

    fresh_report = train_router(
        train_dataset_path=DEFAULT_TRAIN_VAL_PATH,
        model_output_path=model_out,
        report_output_path=report_out,
        schema_path=DEFAULT_SCHEMA_PATH,
        trained_at_utc=committed["trained_at_utc"],
    )

    fresh_raw = model_out.read_text(encoding="utf-8")
    fresh_model = json.loads(fresh_raw)
    assert verify_model_sha256_text(fresh_raw) == fresh_model["artifact_sha256"]
    _assert_nested_approx_equal(
        fresh_model,
        committed,
        abs_tol=1e-5,
        ignore_keys=frozenset({"artifact_sha256"}),
    )
    assert fresh_report["validation_metrics"]["macro_f1"] >= 0.90
    assert fresh_report["calibration"]["val_ece_multiclass_calibrated"] < 0.08
    assert fresh_report["sklearn_vs_router_core_parity"]["max_abs_prob_diff"] <= 1e-12


def test_golden_conformance_generator_and_coverage(tmp_path: Path) -> None:
    committed = json.loads(DEFAULT_CONFORMANCE_PATH.read_text(encoding="utf-8"))
    fresh_out = tmp_path / "golden_routing_cases.json"
    fresh = generate_conformance(output_path=fresh_out)

    assert fresh == committed
    assert fresh["case_count"] >= 64
    assert fresh["case_count"] == 90

    families = {c["family"] for c in fresh["cases"]}
    assert families == {
        "intent_classes",
        "threshold_boundaries",
        "unicode_formatting",
        "pii_privacy",
        "policy_precedence",
        "cascade_l7",
    }

    # Verify all 10 PII categories appear in expected spans
    detected_cats = {
        span["category"]
        for c in fresh["cases"]
        for span in c["expected"]["pii"]["spans"]
    }
    assert len(detected_cats) == 10

    # Verify both cascade trigger and non-trigger outcomes are present
    cascade_outcomes = {
        c["expected_cascade"]["should_escalate"]
        for c in fresh["cases"]
        if "expected_cascade" in c
    }
    assert cascade_outcomes == {True, False}

    # Verify exact parity with router_core engine
    engine = HybridRouterEngine.default()
    max_diff = 0.0
    for c in fresh["cases"]:
        inp = c["input"]
        exp = c["expected"]
        dec = engine.route(
            inp["query"],
            privacy_mode=PrivacyMode(inp["privacy_mode"]),
            device_context=DeviceContext.from_dict(inp["device_context"]),
            enable_cascade=bool(inp["enable_cascade"]),
        )
        assert dec.target.value == exp["target"]
        assert dec.primary_reason.value == exp["primary_reason"]
        if exp["probabilities"] is not None:
            assert dec.ml_prediction is not None
            for cls in INTENT_CLASS_ORDER:
                diff = abs(dec.ml_prediction.class_probabilities[cls.value] - exp["probabilities"][cls.value])
                max_diff = max(max_diff, diff)
    assert max_diff <= 1e-12

    # Verify zero leakage between all 90 golden conformance vectors and held-out benchmark_prompts.jsonl
    bench_records = load_benchmark_dataset(DEFAULT_BENCHMARK_PATH)
    max_golden_bench_jaccard = 0.0
    max_golden_bench_pair: tuple[str, str] | None = None
    for c in fresh["cases"]:
        gq = str(c["input"]["query"])
        g_norm = normalize_for_leakage(gq)
        g_toks = tuple(tokenize_words_for_leakage(gq))
        for b in bench_records:
            assert g_norm != normalize_for_leakage(b.prompt), (
                f"Exact normalized overlap between golden {c['id']} and benchmark {b.id}"
            )
            assert g_toks != tuple(tokenize_words_for_leakage(b.prompt)), (
                f"Token-sequence overlap between golden {c['id']} and benchmark {b.id}"
            )
            jacc = word_trigram_jaccard(gq, b.prompt)
            if jacc > max_golden_bench_jaccard:
                max_golden_bench_jaccard = jacc
                max_golden_bench_pair = (str(c["id"]), b.id)
    assert max_golden_bench_jaccard < 0.40, (
        f"Max golden-vs-benchmark trigram Jaccard {max_golden_bench_jaccard:.4f} >= 0.40 "
        f"on {max_golden_bench_pair}"
    )
