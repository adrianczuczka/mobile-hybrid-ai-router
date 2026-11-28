"""Automated zero-leakage, dataset hygiene, and static AST isolation tests."""

from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path

from router_core.features import estimate_tokens
from router_evals.dataset import (
    BENCHMARK_BUCKETS,
    CANONICAL_CLASSES,
    DEFAULT_BENCHMARK_PATH,
    DEFAULT_TRAIN_VAL_PATH,
    check_leakage,
    compute_file_sha256,
    load_benchmark_dataset,
    load_train_val_dataset,
    max_intra_dataset_jaccard,
    normalize_for_leakage,
    word_trigram_jaccard,
)
from router_evals.training import train_router as train_router_module
from router_evals.training.train_router import DEFAULT_MODEL_OUTPUT_PATH


def test_train_val_dataset_schema_size_and_balance() -> None:
    records = load_train_val_dataset(DEFAULT_TRAIN_VAL_PATH)
    assert len(records) >= 640
    assert len(records) == 680

    class_counts = Counter(r.intent_class for r in records)
    assert set(class_counts.keys()) == set(CANONICAL_CLASSES)
    for cls in CANONICAL_CLASSES:
        assert class_counts[cls] >= 150

    tricky_count = sum(1 for r in records if r.tricky_negative)
    assert tricky_count >= 40

    # Zero intra-dataset exact normalized duplicates
    norms = [normalize_for_leakage(r.prompt) for r in records]
    assert len(set(norms)) == len(records)


def test_benchmark_dataset_exact_150_and_6_buckets() -> None:
    records = load_benchmark_dataset(DEFAULT_BENCHMARK_PATH)
    assert len(records) == 150

    bucket_counts = Counter(r.bucket for r in records)
    assert set(bucket_counts.keys()) == set(BENCHMARK_BUCKETS)
    for bucket in BENCHMARK_BUCKETS:
        assert bucket_counts[bucket] == 25, f"Bucket {bucket} has {bucket_counts[bucket]} != 25"

    for r in records:
        if r.bucket in ("rewrite_summarize", "classification_extraction"):
            assert r.expected_target == "LOCAL"
            assert r.expected_intent == "LOCAL_TRANSFORM"
            assert r.requires_web_search is False
        elif r.bucket == "simple_static_qa":
            assert r.expected_target == "LOCAL"
            assert r.expected_intent == "LOCAL_SIMPLE_QA"
            assert r.requires_web_search is False
        elif r.bucket == "live_web_freshness":
            assert r.expected_target == "CLOUD"
            assert r.expected_intent == "CLOUD_FRESHNESS"
            assert r.requires_web_search is True
        elif r.bucket == "multi_step_synthesis":
            assert r.expected_target == "CLOUD"
            assert r.expected_intent == "CLOUD_COMPLEX_RESEARCH"
            assert r.requires_web_search is True

    edge = [r for r in records if r.bucket == "edge_cases"]
    edge_targets = Counter(r.expected_target for r in edge)
    assert edge_targets["LOCAL"] == 12
    assert edge_targets["CLOUD"] == 13

    edge_tags = {r.edge_case_tag for r in edge}
    assert "pii_local" in edge_tags
    assert "pii_cloud_redactable" in edge_tags
    assert "oversized_context" in edge_tags
    assert "code_unicode_local" in edge_tags
    assert "tricky_negative_year" in edge_tags
    assert "borderline_cascade_local" in edge_tags
    assert "borderline_cascade_cloud" in edge_tags

    oversized = [r for r in edge if r.edge_case_tag == "oversized_context"]
    assert len(oversized) >= 2
    for r in oversized:
        assert estimate_tokens(r.prompt) > 768

    # Zero intra-dataset exact normalized duplicates & intra-benchmark max Jaccard < 0.50
    norms = [normalize_for_leakage(r.prompt) for r in records]
    assert len(set(norms)) == len(records)
    max_intra, pair = max_intra_dataset_jaccard([(r.id, r.prompt) for r in records])
    assert max_intra < 0.50, f"Intra-benchmark Jaccard {max_intra:.4f} on {pair}"


def test_zero_exact_and_token_sequence_overlap() -> None:
    train_records = load_train_val_dataset(DEFAULT_TRAIN_VAL_PATH)
    bench_records = load_benchmark_dataset(DEFAULT_BENCHMARK_PATH)
    report = check_leakage(train_records, bench_records, max_jaccard_threshold=0.50)

    assert report.total_pairs_checked == len(train_records) * len(bench_records)
    assert len(report.exact_overlaps) == 0, f"Exact overlaps: {report.exact_overlaps[:3]}"
    assert len(report.token_seq_overlaps) == 0, (
        f"Token-sequence overlaps: {report.token_seq_overlaps[:3]}"
    )


def test_max_word_trigram_jaccard_below_0_50() -> None:
    train_records = load_train_val_dataset(DEFAULT_TRAIN_VAL_PATH)
    bench_records = load_benchmark_dataset(DEFAULT_BENCHMARK_PATH)
    report = check_leakage(train_records, bench_records, max_jaccard_threshold=0.50)

    assert len(report.violations_above_threshold) == 0
    assert report.max_jaccard < 0.50, (
        f"Max cross-dataset Jaccard {report.max_jaccard:.4f} >= 0.50 on {report.max_jaccard_pair}"
    )


def test_short_prompt_jaccard_cannot_hide_leakage() -> None:
    assert word_trigram_jaccard("Bitcoin price?", "bitcoin price!") == 1.0
    assert word_trigram_jaccard("Hi", "hi") == 1.0
    assert word_trigram_jaccard("Bitcoin price?", "Ethereum price?") == 0.0
    assert word_trigram_jaccard("   ", "") == 1.0


def test_train_router_static_ast_zero_benchmark_reference() -> None:
    source_path = Path(train_router_module.__file__).resolve()
    source_text = source_path.read_text(encoding="utf-8")

    # Forbidden raw text check (no accidental paths, comments, or identifiers)
    lowered = source_text.lower()
    assert "benchmark_prompts" not in lowered
    assert "load_benchmark_dataset" not in lowered
    assert "default_benchmark_path" not in lowered

    tree = ast.parse(source_text, filename=str(source_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                assert "benchmark" not in alias.name.lower()
        elif isinstance(node, ast.Name):
            assert "benchmark_prompts" not in node.id.lower()
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert "benchmark_prompts" not in node.value.lower()

    # Committed model train_dataset_sha256 MUST equal router_train_val.jsonl and != benchmark_prompts.jsonl
    committed_model = json.loads(DEFAULT_MODEL_OUTPUT_PATH.read_text(encoding="utf-8"))
    train_sha = compute_file_sha256(DEFAULT_TRAIN_VAL_PATH)
    bench_sha = compute_file_sha256(DEFAULT_BENCHMARK_PATH)
    assert committed_model["train_dataset_sha256"] == train_sha
    assert committed_model["train_dataset_sha256"] != bench_sha
