"""Zero-leakage AST guards, reproducibility, embedding head trainer, and v3 eval tests."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from router_core.model_loader import verify_model_sha256_text
from router_core.semantic_interfaces import (
    EmbeddingHeadSpec,
    EmbeddingLinearRouterClassifier,
)
from router_core.types import ModelIntegrityError
from router_evals.benchmark.v3_ood_brain_eval import (
    DEFAULT_METRICS_JSON_PATH,
    DEFAULT_REPORT_MD_PATH,
    run_v3_ood_brain_eval,
)
from router_evals.dataset import DEFAULT_TRAIN_VAL_PATH, load_train_val_dataset
from router_evals.training import train_embedding_head as emb_train_mod
from router_evals.training import train_v3_balanced as v3_train_mod
from router_evals.training.train_embedding_head import (
    load_embedding_head_artifact,
    train_embedding_head,
)
from router_evals.training.train_embedding_head import (
    main as emb_head_main,
)
from router_evals.training.train_router import CLASS_TO_IDX
from router_evals.training.train_v3_balanced import (
    DEFAULT_GOLDEN_V3_CONFORMANCE_PATH,
    DEFAULT_V2_BALANCED_MODEL_PATH,
    train_v3_balanced,
)

# ---------------------------------------------------------------------------
# 1. Static AST Zero-Leakage Guard on train_v3_balanced & train_embedding_head
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module", [v3_train_mod, emb_train_mod])
def test_training_modules_ast_zero_leakage_guard(module: Any) -> None:
    """Prove via AST + raw source inspection that trainers NEVER reference benchmark or OOD files."""
    source_path = Path(module.__file__).resolve()
    source_text = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source_text, filename=str(source_path))

    forbidden_substrings = (
        "benchmark_prompts",
        "ood_paraphrase_stress",
        "load_benchmark",
        "load_ood",
        "default_benchmark_path",
        "default_ood_dataset_path",
    )

    # Check raw text (catches comments and docstrings too)
    low_src = source_text.lower()
    for bad in forbidden_substrings:
        assert bad not in low_src, f"Forbidden test/OOD reference {bad!r} found in {source_path.name}"

    # Check every AST identifier, attribute, import, and string constant
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            low = node.id.lower()
            for bad in forbidden_substrings:
                assert bad not in low, f"Forbidden AST Name {node.id!r} in {source_path.name}"
        elif isinstance(node, ast.Attribute):
            low = node.attr.lower()
            for bad in forbidden_substrings:
                assert bad not in low, f"Forbidden AST Attribute {node.attr!r} in {source_path.name}"
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            low = node.module.lower()
            for bad in forbidden_substrings:
                assert bad not in low, f"Forbidden import {node.module!r} in {source_path.name}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            low = node.value.lower()
            for bad in forbidden_substrings:
                assert bad not in low, f"Forbidden string literal {node.value!r} in {source_path.name}"


# ---------------------------------------------------------------------------
# 2. Reproducibility & bit-for-bit SHA-256 parity of train_v3_balanced
# ---------------------------------------------------------------------------


def test_train_v3_balanced_end_to_end_reproducibility(tmp_path: Path) -> None:
    committed_model = json.loads(DEFAULT_V2_BALANCED_MODEL_PATH.read_text(encoding="utf-8"))
    committed_golden = json.loads(DEFAULT_GOLDEN_V3_CONFORMANCE_PATH.read_text(encoding="utf-8"))

    model_out = tmp_path / "router_model_v2_balanced.json"
    golden_out = tmp_path / "golden_v3_ood_brain.json"

    res = train_v3_balanced(
        train_dataset_path=DEFAULT_TRAIN_VAL_PATH,
        model_output_path=model_out,
        conformance_output_path=golden_out,
        trained_at_utc=committed_model["trained_at_utc"],
    )

    fresh_raw = model_out.read_text(encoding="utf-8")
    fresh_model = json.loads(fresh_raw)
    fresh_golden = json.loads(golden_out.read_text(encoding="utf-8"))

    assert verify_model_sha256_text(fresh_raw) == fresh_model["artifact_sha256"]
    assert fresh_golden["model_artifact_sha256"] == fresh_model["artifact_sha256"]
    _assert_nested_approx_equal(
        fresh_model,
        committed_model,
        abs_tol=1e-5,
        ignore_keys=frozenset({"artifact_sha256"}),
    )
    _assert_nested_approx_equal(
        fresh_golden,
        committed_golden,
        abs_tol=1e-5,
        ignore_keys=frozenset({"model_artifact_sha256"}),
    )
    assert res["validation_metrics_calibrated"]["macro_f1"] >= 0.90
    assert res["validation_metrics_calibrated"]["ece_multiclass"] < 0.08
    assert res["validation_metrics_calibrated"]["ece_binary_cloud"] < 0.08
    assert res["sklearn_vs_router_core_parity"]["passed_1e_12"] is True
    assert res["sklearn_vs_router_core_parity"]["max_abs_prob_diff"] <= 1e-12


# ---------------------------------------------------------------------------
# 3. Real Embedding Head Trainer unit tests (deterministic synthetic vectors)
# ---------------------------------------------------------------------------


def _write_synthetic_embeddings_jsonl(
    path: Path,
    *,
    dim: int = 16,
    seed: int = 123,
    skip_last: bool = False,
) -> dict[str, tuple[float, ...]]:
    """Create deterministic unit-scale synthetic embeddings aligned to router_train_val.jsonl."""
    rng = np.random.default_rng(seed)
    records = load_train_val_dataset(DEFAULT_TRAIN_VAL_PATH)
    prototypes = np.zeros((4, dim), dtype=np.float64)
    for k in range(4):
        prototypes[k, k * 4 : (k + 1) * 4] = 1.0

    rows_to_write = records[:-1] if skip_last else records
    by_id: dict[str, tuple[float, ...]] = {}
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in rows_to_write:
            k = CLASS_TO_IDX[rec.intent_class]
            vec = prototypes[k] + rng.normal(0.0, 0.25, size=dim)
            tup = tuple(float(x) for x in vec)
            by_id[rec.id] = tup
            f.write(json.dumps({"id": rec.id, "embedding": list(tup)}) + "\n")
    return by_id


class _DictEmbeddingProvider:
    def __init__(self, mapping: dict[str, tuple[float, ...]], dim: int) -> None:
        self._mapping = mapping
        self._dim = dim

    @property
    def provider_id(self) -> str:
        return "test_dict_provider"

    @property
    def embedding_dimension(self) -> int:
        return self._dim

    @property
    def is_available(self) -> bool:
        return True

    def embed(self, text: str) -> tuple[float, ...] | None:
        return self._mapping.get(text)


def test_train_embedding_head_hybrid_pure_cli_canary_and_tamper(tmp_path: Path) -> None:
    emb_path = tmp_path / "synthetic_embeddings.jsonl"
    by_id = _write_synthetic_embeddings_jsonl(emb_path, dim=16, seed=123)
    records = load_train_val_dataset(DEFAULT_TRAIN_VAL_PATH)
    by_prompt = {rec.prompt: by_id[rec.id] for rec in records}

    # 1. Hybrid head (embedding + 18 clipped dense features)
    hybrid_out = tmp_path / "emb_head_hybrid.json"
    head_hybrid, report_hybrid = train_embedding_head(
        embeddings_path=emb_path,
        train_dataset_path=DEFAULT_TRAIN_VAL_PATH,
        output_path=hybrid_out,
        model_id="test-emb-hybrid-v1",
        provider_id="embeddinggemma_test",
        include_dense_features=True,
        trained_at_utc="2026-01-01T00:00:00Z",
    )
    assert isinstance(head_hybrid, EmbeddingHeadSpec)
    assert head_hybrid.embedding_dim == 16
    assert len(head_hybrid.dense_features) == 18
    assert head_hybrid.canary_text is not None
    assert head_hybrid.canary_embedding is not None
    assert head_hybrid.canary_min_cosine == pytest.approx(0.95)
    assert report_hybrid["validation_metrics_calibrated"]["macro_f1"] >= 0.95
    assert report_hybrid["metadata"]["sklearn_vs_router_core_max_abs_prob_diff"] <= 1e-12

    # Round-trip load with SHA-256 verification
    reloaded = load_embedding_head_artifact(hybrid_out, verify_sha256=True)
    assert reloaded == head_hybrid

    # Canary verification passes on matching provider, fails on corrupted provider
    good_provider = _DictEmbeddingProvider(by_prompt, dim=16)
    clf_good = EmbeddingLinearRouterClassifier(reloaded, good_provider)
    assert clf_good.verify_canary() is True
    pred = clf_good.predict(records[0].prompt)
    assert pred.model_id == "test-emb-hybrid-v1"
    assert sum(pred.class_probabilities.values()) == pytest.approx(1.0, abs=1e-12)

    bad_provider = _DictEmbeddingProvider(
        {reloaded.canary_text: tuple(-x for x in reloaded.canary_embedding)}, dim=16
    )
    clf_bad = EmbeddingLinearRouterClassifier(reloaded, bad_provider)
    assert clf_bad.verify_canary() is False

    # Tamper detection on exported head JSON
    raw_head = hybrid_out.read_text(encoding="utf-8")
    tampered_file = tmp_path / "emb_head_tampered.json"
    tampered_file.write_text(
        raw_head.replace('"embeddinggemma_test"', '"tampered_provider"', 1),
        encoding="utf-8",
    )
    with pytest.raises(ModelIntegrityError):
        load_embedding_head_artifact(tampered_file, verify_sha256=True)

    # 2. Pure-embedding head via CLI (--no-dense + explicit canary)
    pure_out = tmp_path / "emb_head_pure.json"
    custom_canary = [1.0] + [0.0] * 15
    rc = emb_head_main(
        [
            "--embeddings",
            str(emb_path),
            "--dataset",
            str(DEFAULT_TRAIN_VAL_PATH),
            "--out",
            str(pure_out),
            "--model-id",
            "test-emb-pure-v1",
            "--no-dense",
            "--canary-text",
            "Canary verification sentence.",
            "--canary-embedding-json",
            json.dumps(custom_canary),
            "--canary-min-cosine",
            "0.98",
            "--trained-at-utc",
            "2026-01-01T00:00:00Z",
        ]
    )
    assert rc == 0
    pure_head = load_embedding_head_artifact(pure_out, verify_sha256=True)
    assert pure_head.dense_features == ()
    assert pure_head.canary_text == "Canary verification sentence."
    assert pure_head.canary_min_cosine == pytest.approx(0.98)


def test_train_embedding_head_fail_fast_guards(tmp_path: Path) -> None:
    # Missing IDs -> must fail fast, NEVER synthesize random embeddings
    incomplete_path = tmp_path / "incomplete.jsonl"
    _write_synthetic_embeddings_jsonl(incomplete_path, dim=16, skip_last=True)
    with pytest.raises(ValueError, match="Missing precomputed embeddings"):
        train_embedding_head(embeddings_path=incomplete_path)

    # Dimension mismatch
    bad_dim = tmp_path / "bad_dim.jsonl"
    bad_dim.write_text(
        '{"id": "tv_0001", "embedding": [1.0, 2.0]}\n'
        '{"id": "tv_0002", "embedding": [1.0, 2.0, 3.0]}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="dimension mismatch"):
        train_embedding_head(embeddings_path=bad_dim)

    # Duplicate ID
    dup_path = tmp_path / "dup.jsonl"
    dup_path.write_text(
        '{"id": "tv_0001", "embedding": [1.0, 2.0]}\n'
        '{"id": "tv_0001", "embedding": [1.0, 2.0]}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate embedding id"):
        train_embedding_head(embeddings_path=dup_path)

    # Half-specified canary
    full_path = tmp_path / "full.jsonl"
    _write_synthetic_embeddings_jsonl(full_path, dim=16)
    with pytest.raises(ValueError, match="canary_text and canary_embedding"):
        train_embedding_head(embeddings_path=full_path, canary_text="only text")

    # Zero-norm canary
    with pytest.raises(ValueError, match="zero L2 norm"):
        train_embedding_head(
            embeddings_path=full_path,
            canary_text="zero canary",
            canary_embedding=[0.0] * 16,
        )


# ---------------------------------------------------------------------------
# 4. End-to-End v3 OOD Brain Evaluation & Honest Report Checks
# ---------------------------------------------------------------------------


def _assert_nested_approx_equal(
    actual: Any,
    expected: Any,
    *,
    abs_tol: float = 1e-5,
    ignore_keys: frozenset[str] = frozenset({"live_python_latency"}),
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


def test_v3_ood_brain_eval_reproducibility_provenance_and_metrics(tmp_path: Path) -> None:
    fresh_metrics = run_v3_ood_brain_eval(output_dir=tmp_path)

    fresh_json_path = tmp_path / "v3_ood_brain_metrics.json"
    fresh_md_path = tmp_path / "v3_ood_brain_report.md"
    assert fresh_json_path.is_file() and fresh_json_path.stat().st_size > 500
    assert fresh_md_path.is_file() and fresh_md_path.stat().st_size > 500

    # Provenance & zero placeholder discipline
    md_text = fresh_md_path.read_text(encoding="utf-8")
    assert "[MEASURED]" in md_text
    for bad_marker in ("TODO", "TBD", "FIXME", "XXX"):
        assert bad_marker not in md_text

    # Golden conformance disjointness vs benchmark & OOD
    assert fresh_metrics["datasets"]["golden_vs_benchmark_leakage"]["passed"] is True
    assert fresh_metrics["datasets"]["golden_vs_ood_leakage"]["passed"] is True

    # Honest measured improvements: lower dense dominance & higher OOD accuracy vs v1
    v1 = fresh_metrics["models"]["v1_production"]
    v2 = fresh_metrics["models"]["v2_balanced"]
    for split_key in ("val_136", "benchmark_150", "ood_60"):
        assert (
            v2["dense_l1_attribution_share"][split_key]["mean_dense_l1_share"]
            < v1["dense_l1_attribution_share"][split_key]["mean_dense_l1_share"]
        )
    assert v2["splits"]["ood_60"]["binary_accuracy"] > v1["splits"]["ood_60"]["binary_accuracy"]
    assert v2["splits"]["ood_60"]["macro_f1"] > v1["splits"]["ood_60"]["macro_f1"]
    assert v2["benchmark_150_strict_local_policy"]["strict_local_pii_cloud_leaks"] == 0

    # All 11 OOD categories present
    cats = fresh_metrics["ood_category_breakdown"]
    assert len(cats) == 11
    for required_cat in (
        "code_block_freshness",
        "code_block_research",
        "quoted_cue_local_transform",
        "homonym_trap_static_qa",
    ):
        assert required_cat in cats

    # Live Python microbenchmarks populated and positive
    lat = fresh_metrics["live_python_latency"]
    for key in (
        "payload_splitter_benchmark_150",
        "v1_classifier_benchmark_150",
        "v2_balanced_classifier_benchmark_150",
    ):
        assert lat[key]["p50_ms"] > 0.0
        assert lat[key]["p95_ms"] >= lat[key]["p50_ms"]

    # Deterministic equality against committed artifacts
    assert DEFAULT_METRICS_JSON_PATH.is_file()
    assert DEFAULT_REPORT_MD_PATH.is_file()
    committed_metrics = json.loads(DEFAULT_METRICS_JSON_PATH.read_text(encoding="utf-8"))
    _assert_nested_approx_equal(fresh_metrics, committed_metrics)
