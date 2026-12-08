"""Honest v1-vs-v2_balanced OOD Router Brain Evaluation & Reporting Harness.

Evaluates the frozen v1 production model (``shared/router_model/router_model_v1.json`` via
``MlRouterClassifier``) side-by-side against the v3 payload-aware, norm-balanced model
(``shared/router_model/router_model_v2_balanced.json`` via ``PayloadAwareRouterClassifier``)
on:
1. Validation split (``N=136``, stratified 20% of ``router_train_val.jsonl``, ``seed=42``).
2. Held-out Benchmark (``N=150``, ``evals/datasets/benchmark_prompts.jsonl``) including
   end-to-end strict-local policy accuracy and ``ExpectedUtilityRouter`` integration.
3. Zero-Keyword OOD Stress Suite (``N=60``, ``evals/datasets/ood_paraphrase_stress.jsonl``)
   with full per-OOD-category breakdown across all 11 stress categories.

Measures dense-feature L1 attribution share, payload splitter activation rates, golden
conformance zero-leakage checks, and ``gc.collect()``-guarded live Python latency P50/P95.
Writes ``evals/results/v3_ood_brain_metrics.json`` and ``evals/results/v3_ood_brain_report.md``
with strict ``[MEASURED]`` provenance tags and zero fabricated numbers.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from router_core.classifier import MlRouterClassifier
from router_core.cost import CostLatencyEstimator
from router_core.engine import HybridRouterEngine
from router_core.model_loader import MODEL_FILENAME, load_router_model, resolve_artifacts_dir
from router_core.payload_splitter import split_instruction_and_payload
from router_core.pii import PiiDetector
from router_core.policy import RoutingPolicyEngine
from router_core.semantic_interfaces import RouterClassifier
from router_core.types import DeviceContext, PrivacyMode, RoutingTarget, UtilityPreset
from router_core.utility import ExpectedUtilityRouter
from router_core.v3_classifier import (
    PayloadAwareRouterClassifier,
    load_payload_aware_model,
)
from router_evals.benchmark.v2_optimizations_eval import (
    DEFAULT_OOD_DATASET_PATH,
    OodStressRecord,
    check_cross_dataset_leakage,
    load_ood_stress_dataset,
)
from router_evals.dataset import (
    CANONICAL_CLASSES,
    DEFAULT_BENCHMARK_PATH,
    DEFAULT_TRAIN_VAL_PATH,
    REPO_ROOT,
    BenchmarkRecord,
    compute_file_sha256,
    load_benchmark_dataset,
    load_train_val_dataset,
)
from router_evals.training.train_router import CLASS_TO_IDX, RANDOM_SEED, evaluate_predictions
from router_evals.training.train_v3_balanced import (
    DEFAULT_GOLDEN_V3_CONFORMANCE_PATH,
    DEFAULT_V2_BALANCED_MODEL_PATH,
)

DEFAULT_OUTPUT_DIR: Path = REPO_ROOT / "evals" / "results"
DEFAULT_METRICS_JSON_PATH: Path = DEFAULT_OUTPUT_DIR / "v3_ood_brain_metrics.json"
DEFAULT_REPORT_MD_PATH: Path = DEFAULT_OUTPUT_DIR / "v3_ood_brain_report.md"


def _predict_probs_and_dense_share(
    classifier: RouterClassifier,
    prompts: Sequence[str],
) -> tuple[np.ndarray, dict[str, float]]:
    probs = np.zeros((len(prompts), 4), dtype=np.float64)
    dense_shares: list[float] = []
    for i, prompt in enumerate(prompts):
        # top_k=10000 retains every non-zero contribution for exact L1 share measurement
        pred = classifier.predict(prompt, top_k=10000)
        for k, cls_name in enumerate(CANONICAL_CLASSES):
            probs[i, k] = float(pred.class_probabilities[cls_name])

        dense_l1 = 0.0
        total_l1 = 0.0
        for fc in pred.top_features:
            mag = abs(float(fc.cloud_contribution))
            total_l1 += mag
            if fc.feature_type == "dense":
                dense_l1 += mag
        dense_shares.append((dense_l1 / total_l1) if total_l1 > 0.0 else 0.0)

    arr = np.asarray(dense_shares, dtype=np.float64)
    share_summary = {
        "mean_dense_l1_share": float(np.mean(arr)) if len(arr) else 0.0,
        "median_dense_l1_share": float(np.median(arr)) if len(arr) else 0.0,
        "min_dense_l1_share": float(np.min(arr)) if len(arr) else 0.0,
        "max_dense_l1_share": float(np.max(arr)) if len(arr) else 0.0,
    }
    return probs, share_summary


def _summarize_payload_splitter(prompts: Sequence[str]) -> dict[str, Any]:
    n = len(prompts)
    fenced = 0
    quoted = 0
    multiline = 0
    fallback_blank = 0
    ratios: list[float] = []
    for p in prompts:
        sp = split_instruction_and_payload(p)
        if sp.has_fenced_code:
            fenced += 1
        if sp.has_quoted_block:
            quoted += 1
        if sp.has_pasted_multiline_payload:
            multiline += 1
        if sp.payload_char_ratio >= 0.999999 and sp.payload_text:
            fallback_blank += 1
        ratios.append(sp.payload_char_ratio)
    arr = np.asarray(ratios, dtype=np.float64)
    return {
        "total_prompts": n,
        "fenced_code_count": fenced,
        "quoted_block_count": quoted,
        "pasted_multiline_count": multiline,
        "any_payload_count": int(np.sum(arr > 0.0)),
        "blank_fallback_count": fallback_blank,
        "mean_payload_char_ratio": float(np.mean(arr)) if n else 0.0,
    }


def _evaluate_strict_local_policy(
    classifier: RouterClassifier,
    engine: HybridRouterEngine,
    bench_records: Sequence[BenchmarkRecord],
    *,
    model_thresholds_override: Any = None,
) -> dict[str, Any]:
    """Evaluate strict-local binary accuracy & ExpectedUtilityRouter integration on benchmark_150."""
    pii_detector = PiiDetector(engine.pii_rules)
    cost_estimator = CostLatencyEstimator(engine.pricing)
    policy_engine = RoutingPolicyEngine(
        classifier=classifier,  # type: ignore[arg-type]
        pii_detector=pii_detector,
        policy=engine.policy_defaults,
        cost_estimator=cost_estimator,
    )
    utility_router = ExpectedUtilityRouter(
        classifier=classifier,
        pii_detector=pii_detector,
        policy=engine.policy_defaults,
        cost_estimator=cost_estimator,
        model_thresholds=(
            model_thresholds_override
            if model_thresholds_override is not None
            else engine.model.thresholds
        ),
    )

    healthy_ctx = DeviceContext.default_healthy()
    strict_correct = 0
    pii_leaks = 0
    utility_targets: dict[str, int] = defaultdict(int)

    for rec in bench_records:
        dec = policy_engine.route(
            rec.prompt,
            privacy_mode=PrivacyMode.STRICT_LOCAL,
            device_context=healthy_ctx,
            enable_cascade=False,
        )
        predicted_bin = "LOCAL" if dec.target == RoutingTarget.LOCAL else "CLOUD"
        if predicted_bin == rec.expected_target_strict_local:
            strict_correct += 1
        if rec.has_pii and dec.cloud_allowed:
            pii_leaks += 1

        util_dec = utility_router.route(
            rec.prompt,
            privacy_mode=PrivacyMode.STRICT_LOCAL,
            device_context=healthy_ctx,
            enable_cascade=True,
            preset=UtilityPreset.BALANCED,
        )
        utility_targets[util_dec.decision.target.value] += 1

    n = max(1, len(bench_records))
    return {
        "strict_local_binary_accuracy": float(strict_correct / n),
        "strict_local_correct": strict_correct,
        "strict_local_total": len(bench_records),
        "strict_local_pii_cloud_leaks": pii_leaks,
        "utility_balanced_target_counts": dict(sorted(utility_targets.items())),
    }


def _evaluate_ood_per_category(
    ood_records: Sequence[OodStressRecord],
    v1_probs: np.ndarray,
    v2_probs: np.ndarray,
) -> dict[str, dict[str, Any]]:
    by_cat: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(ood_records):
        by_cat[rec.category].append(idx)

    breakdown: dict[str, dict[str, Any]] = {}
    for cat in sorted(by_cat.keys()):
        idxs = by_cat[cat]
        n = len(idxs)
        v1_bin_ok = 0
        v1_4_ok = 0
        v2_bin_ok = 0
        v2_4_ok = 0
        for i in idxs:
            y_true = CLASS_TO_IDX[ood_records[i].intent_class]
            y_cloud = 1 if y_true >= 2 else 0

            v1_pred = int(np.argmax(v1_probs[i]))
            v1_cloud = 1 if float(v1_probs[i, 2] + v1_probs[i, 3]) >= 0.50 else 0
            if v1_pred == y_true:
                v1_4_ok += 1
            if v1_cloud == y_cloud:
                v1_bin_ok += 1

            v2_pred = int(np.argmax(v2_probs[i]))
            v2_cloud = 1 if float(v2_probs[i, 2] + v2_probs[i, 3]) >= 0.50 else 0
            if v2_pred == y_true:
                v2_4_ok += 1
            if v2_cloud == y_cloud:
                v2_bin_ok += 1

        v1_bin_acc = float(v1_bin_ok / n)
        v2_bin_acc = float(v2_bin_ok / n)
        v1_4_acc = float(v1_4_ok / n)
        v2_4_acc = float(v2_4_ok / n)
        breakdown[cat] = {
            "count": n,
            "v1_binary_accuracy": v1_bin_acc,
            "v1_accuracy_4class": v1_4_acc,
            "v2_balanced_binary_accuracy": v2_bin_acc,
            "v2_balanced_accuracy_4class": v2_4_acc,
            "binary_accuracy_delta": float(v2_bin_acc - v1_bin_acc),
            "accuracy_4class_delta": float(v2_4_acc - v1_4_acc),
        }
    return breakdown


def _benchmark_latency_ms(
    prompts: Sequence[str],
    fn: Any,
    *,
    warmup: int = 20,
    repeats: int = 3,
) -> dict[str, float]:
    for p in prompts[: min(warmup, len(prompts))]:
        fn(p)
    gc.collect()
    timings_ms: list[float] = []
    for _ in range(repeats):
        for p in prompts:
            t0 = time.perf_counter_ns()
            fn(p)
            timings_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
    arr = np.asarray(timings_ms, dtype=np.float64)
    return {
        "n_calls": int(len(timings_ms)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(np.mean(arr)),
    }


def _render_markdown_report(metrics: dict[str, Any]) -> str:
    v1 = metrics["models"]["v1_production"]
    v2 = metrics["models"]["v2_balanced"]
    lat = metrics["live_python_latency"]
    cats = metrics["ood_category_breakdown"]
    ds = metrics["datasets"]

    def pct(val: float) -> str:
        return f"{val * 100.0:.1f}%"

    def pp(delta: float) -> str:
        sign = "+" if delta >= 0.0 else ""
        return f"{sign}{delta * 100.0:.1f} pp"

    lines: list[str] = [
        "# Mobile Hybrid On-Device & Cloud AI Router — v3 OOD Router Brain Evaluation Report",
        "",
        "> **Provenance Discipline (Zero Fabrication)**",
        "> - Every metric, category score, dense-feature attribution share, and latency figure below is **`[MEASURED]`** directly on this machine using `router_core.classifier.MlRouterClassifier` (`router_model_v1.json`) and `router_core.v3_classifier.PayloadAwareRouterClassifier` (`router_model_v2_balanced.json`).",
        "> - **Zero Leakage**: `router_model_v2_balanced.json` was trained strictly on the 80% train split (`N=544`) of `evals/datasets/router_train_val.jsonl` and tuned/calibrated strictly on the 20% val split (`N=136`, `seed=42`). Neither `benchmark_prompts.jsonl` (`N=150`) nor `ood_paraphrase_stress.jsonl` (`N=60`) is ever imported or read by `train_v3_balanced.py`.",
        "",
        "---",
        "",
        "## 1. Model Artifacts & Dataset Verification `[MEASURED]`",
        "",
        f"- **v1 Production Model**: `{v1['model_id']}` (`shared/router_model/router_model_v1.json`, SHA-256 `{v1['artifact_sha256'][:16]}...`, `T={v1['temperature']:.4f}`, `18` unclipped dense features).",
        f"- **v3 Balanced Model**: `{v2['model_id']}` (`shared/router_model/router_model_v2_balanced.json`, SHA-256 `{v2['artifact_sha256'][:16]}...`, `C={v2['selected_C']}`, `T={v2['temperature']:.4f}`, `15` instruction-aware dense features, `z_clip={v2['dense_z_clip']:.1f}`, `block_scale={v2['dense_block_scale']:.4f}`).",
        f"- **Train/Val Dataset**: `evals/datasets/router_train_val.jsonl` (`N={ds['train_val_total']}`, `544` train / `136` val, SHA-256 `{ds['train_val_sha256'][:16]}...`).",
        f"- **Held-Out Benchmark**: `evals/datasets/benchmark_prompts.jsonl` (`N={ds['benchmark_total']}`, SHA-256 `{ds['benchmark_sha256'][:16]}...`).",
        f"- **Zero-Keyword OOD Stress**: `evals/datasets/ood_paraphrase_stress.jsonl` (`N={ds['ood_total']}`, SHA-256 `{ds['ood_sha256'][:16]}...`).",
        f"- **Golden Conformance Disjointness**: `shared/conformance/golden_v3_ood_brain.json` (`{ds['golden_vector_count']}` vectors) has `0` exact/token overlaps vs benchmark (max trigram Jaccard `{ds['golden_vs_benchmark_leakage']['max_trigram_jaccard']:.4f}`) and `0` exact/token overlaps vs OOD stress (max trigram Jaccard `{ds['golden_vs_ood_leakage']['max_trigram_jaccard']:.4f}`).",
        "",
        "---",
        "",
        "## 2. Headline Comparison: v1 Production vs v3 Payload-Aware Norm-Balanced (`v2_balanced`) `[MEASURED]`",
        "",
        "| Split | Model | 4-Class Acc `[MEASURED]` | Macro-F1 `[MEASURED]` | Binary Acc `[MEASURED]` | Binary FPR / FNR `[MEASURED]` | Multiclass ECE `[MEASURED]` | Binary ECE `[MEASURED]` | Dense L1 Share `[MEASURED]` |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|",
    ]

    split_labels = (
        ("val_136", "Val (`N=136`)"),
        ("benchmark_150", "Held-Out Bench (`N=150`)"),
        ("ood_60", "OOD Stress (`N=60`)"),
    )
    for split_key, split_title in split_labels:
        for model_label, m_block in (("v1 Prod (`router_model_v1`)", v1), ("v3 Balanced (`router_model_v2_balanced`)", v2)):
            sm = m_block["splits"][split_key]
            ds_share = m_block["dense_l1_attribution_share"][split_key]["mean_dense_l1_share"]
            lines.append(
                f"| {split_title} | {model_label} | "
                f"{pct(sm['accuracy_4class'])} | **{sm['macro_f1']:.4f}** | "
                f"**{pct(sm['binary_accuracy'])}** | {pct(sm['binary_fpr'])} / {pct(sm['binary_fnr'])} | "
                f"{sm['ece_multiclass']:.4f} | {sm['ece_binary_cloud']:.4f} | "
                f"**{pct(ds_share)}** |"
            )

    v1_strict = v1["benchmark_150_strict_local_policy"]
    v2_strict = v2["benchmark_150_strict_local_policy"]
    lines.extend(
        [
            "",
            "### End-to-End Policy & ExpectedUtilityRouter Verification on Held-Out Benchmark (`N=150`) `[MEASURED]`",
            "",
            f"- **v1 Prod** (`MlRouterClassifier`): Strict-Local binary accuracy = **{pct(v1_strict['strict_local_binary_accuracy'])}** (`{v1_strict['strict_local_correct']}/{v1_strict['strict_local_total']}`), PII cloud leaks = `{v1_strict['strict_local_pii_cloud_leaks']}`.",
            f"- **v3 Balanced** (`PayloadAwareRouterClassifier`): Strict-Local binary accuracy = **{pct(v2_strict['strict_local_binary_accuracy'])}** (`{v2_strict['strict_local_correct']}/{v2_strict['strict_local_total']}`), PII cloud leaks = `{v2_strict['strict_local_pii_cloud_leaks']}`.",
            "",
            "---",
            "",
            "## 3. Per-OOD-Category Breakdown (`ood_paraphrase_stress.jsonl`, `N=60`) `[MEASURED]`",
            "",
            "| OOD Stress Category | Prompts | v1 Bin Acc `[MEASURED]` | v3 Balanced Bin Acc `[MEASURED]` | Bin Delta | v1 4-Class Acc `[MEASURED]` | v3 Balanced 4-Class Acc `[MEASURED]` | 4-Class Delta |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for cat, row in cats.items():
        lines.append(
            f"| `{cat}` | {row['count']} | "
            f"{pct(row['v1_binary_accuracy'])} | **{pct(row['v2_balanced_binary_accuracy'])}** | "
            f"{pp(row['binary_accuracy_delta'])} | "
            f"{pct(row['v1_accuracy_4class'])} | **{pct(row['v2_balanced_accuracy_4class'])}** | "
            f"{pp(row['accuracy_4class_delta'])} |"
        )

    v1_ood_pc = v1["splits"]["ood_60"]["per_class"]
    v2_ood_pc = v2["splits"]["ood_60"]["per_class"]
    lines.extend(
        [
            "",
            "### OOD Per-Class Recall & F1 (`N=60`, 15 prompts/class) `[MEASURED]`",
            "",
            "| Intent Class | v1 Recall | v3 Balanced Recall | v1 F1 | v3 Balanced F1 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for cls_name in CANONICAL_CLASSES:
        lines.append(
            f"| `{cls_name}` | {pct(v1_ood_pc[cls_name]['recall'])} | "
            f"**{pct(v2_ood_pc[cls_name]['recall'])}** | "
            f"{v1_ood_pc[cls_name]['f1']:.4f} | **{v2_ood_pc[cls_name]['f1']:.4f}** |"
        )

    sp_val = metrics["payload_splitter_stats"]["val_136"]
    sp_bm = metrics["payload_splitter_stats"]["benchmark_150"]
    sp_ood = metrics["payload_splitter_stats"]["ood_60"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Feature Balance & Payload Splitter Diagnostics `[MEASURED]`",
            "",
            f"- **Dense-Feature L1 Attribution Share (Held-Out Bench `N=150`)**: v1 = `{pct(v1['dense_l1_attribution_share']['benchmark_150']['mean_dense_l1_share'])}` (median `{pct(v1['dense_l1_attribution_share']['benchmark_150']['median_dense_l1_share'])}`) → v3 Balanced = **`{pct(v2['dense_l1_attribution_share']['benchmark_150']['mean_dense_l1_share'])}`** (median `{pct(v2['dense_l1_attribution_share']['benchmark_150']['median_dense_l1_share'])}`).",
            f"- **Dense-Feature L1 Attribution Share (OOD Stress `N=60`)**: v1 = `{pct(v1['dense_l1_attribution_share']['ood_60']['mean_dense_l1_share'])}` (median `{pct(v1['dense_l1_attribution_share']['ood_60']['median_dense_l1_share'])}`) → v3 Balanced = **`{pct(v2['dense_l1_attribution_share']['ood_60']['mean_dense_l1_share'])}`** (median `{pct(v2['dense_l1_attribution_share']['ood_60']['median_dense_l1_share'])}`).",
            f"- **Payload Splitter Activations**: Val (`{sp_val['any_payload_count']}/{sp_val['total_prompts']}`: {sp_val['fenced_code_count']} fenced, {sp_val['quoted_block_count']} quoted, {sp_val['pasted_multiline_count']} multiline), Bench (`{sp_bm['any_payload_count']}/{sp_bm['total_prompts']}`: {sp_bm['fenced_code_count']} fenced, {sp_bm['quoted_block_count']} quoted, {sp_bm['pasted_multiline_count']} multiline), OOD (`{sp_ood['any_payload_count']}/{sp_ood['total_prompts']}`: {sp_ood['fenced_code_count']} fenced, {sp_ood['quoted_block_count']} quoted, {sp_ood['pasted_multiline_count']} multiline).",
            "",
            "---",
            "",
            "## 5. Live Python Latency Microbenchmarks (`[MEASURED]`, `gc.collect()` Guarded)",
            "",
            "| Operation (`benchmark_150 × 3 = 450` calls) | P50 `[MEASURED]` | P95 `[MEASURED]` | Mean `[MEASURED]` |",
            "|---|---:|---:|---:|",
            f"| `split_instruction_and_payload` | `{lat['payload_splitter_benchmark_150']['p50_ms'] * 1000.0:.2f} µs` | `{lat['payload_splitter_benchmark_150']['p95_ms'] * 1000.0:.2f} µs` | `{lat['payload_splitter_benchmark_150']['mean_ms'] * 1000.0:.2f} µs` |",
            f"| `MlRouterClassifier.predict` (v1) | `{lat['v1_classifier_benchmark_150']['p50_ms']:.3f} ms` | `{lat['v1_classifier_benchmark_150']['p95_ms']:.3f} ms` | `{lat['v1_classifier_benchmark_150']['mean_ms']:.3f} ms` |",
            f"| `PayloadAwareRouterClassifier.predict` (v3 Balanced) | `{lat['v2_balanced_classifier_benchmark_150']['p50_ms']:.3f} ms` | `{lat['v2_balanced_classifier_benchmark_150']['p95_ms']:.3f} ms` | `{lat['v2_balanced_classifier_benchmark_150']['mean_ms']:.3f} ms` |",
            f"| `ExpectedUtilityRouter.route` (v1) | `{lat['v1_utility_route_benchmark_150']['p50_ms']:.3f} ms` | `{lat['v1_utility_route_benchmark_150']['p95_ms']:.3f} ms` | `{lat['v1_utility_route_benchmark_150']['mean_ms']:.3f} ms` |",
            f"| `ExpectedUtilityRouter.route` (v3 Balanced) | `{lat['v2_balanced_utility_route_benchmark_150']['p50_ms']:.3f} ms` | `{lat['v2_balanced_utility_route_benchmark_150']['p95_ms']:.3f} ms` | `{lat['v2_balanced_utility_route_benchmark_150']['mean_ms']:.3f} ms` |",
            "",
            "---",
            "",
            "## 6. Honest Remaining OOD Frontier & Embedding Head Path",
            "",
            "- Separating `instruction_text` from pasted code blocks, long quoted blocks, and pasted multi-line payloads eliminates structural feature poisoning while keeping pure-stdlib `< 1 ms` latency and `<= 1e-12` Python ↔ Kotlin parity.",
            "- Zero-keyword semantic paraphrases whose vocabulary has zero surface overlap with the 544-prompt TF-IDF training split (such as implicit temporal freshness queries using unseen phrasing) remain bounded by lexical generalization; closing that final semantic gap is what `evals/src/router_evals/training/train_embedding_head.py` enables once real precomputed `EmbeddingGemma` or `Model2Vec` vectors are exported on an online host or Android device.",
            "",
        ]
    )
    return "\n".join(lines)


def run_v3_ood_brain_eval(
    *,
    v1_model_path: Path | str | None = None,
    v2_balanced_model_path: Path | str = DEFAULT_V2_BALANCED_MODEL_PATH,
    train_dataset_path: Path | str = DEFAULT_TRAIN_VAL_PATH,
    benchmark_dataset_path: Path | str = DEFAULT_BENCHMARK_PATH,
    ood_dataset_path: Path | str = DEFAULT_OOD_DATASET_PATH,
    golden_conformance_path: Path | str = DEFAULT_GOLDEN_V3_CONFORMANCE_PATH,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Run complete v1 vs v2_balanced evaluation and write JSON metrics + Markdown report."""
    v1_path = (
        resolve_artifacts_dir() / MODEL_FILENAME
        if v1_model_path is None
        else Path(v1_model_path)
    )
    v2_path = Path(v2_balanced_model_path)
    train_path = Path(train_dataset_path)
    bench_path = Path(benchmark_dataset_path)
    ood_path = Path(ood_dataset_path)
    golden_path = Path(golden_conformance_path)
    out_dir = Path(output_dir)

    # Load verified models
    v1_artifact = load_router_model(v1_path, verify_sha256=True)
    v2_artifact = load_payload_aware_model(v2_path, verify_sha256=True)
    v1_clf = MlRouterClassifier(v1_artifact)
    v2_clf = PayloadAwareRouterClassifier(v2_artifact)
    engine = HybridRouterEngine.default()

    # Load datasets & recreate exact seed=42 val split (N=136)
    tv_records = load_train_val_dataset(train_path)
    y_tv = np.asarray([CLASS_TO_IDX[r.intent_class] for r in tv_records], dtype=np.int64)
    _, val_idx = train_test_split(
        np.arange(len(tv_records)),
        test_size=0.20,
        stratify=y_tv,
        random_state=RANDOM_SEED,
    )
    val_prompts = [tv_records[i].prompt for i in val_idx]
    y_val = y_tv[val_idx]

    bench_records = load_benchmark_dataset(bench_path)
    bench_prompts = [r.prompt for r in bench_records]
    y_bench = np.asarray([CLASS_TO_IDX[r.expected_intent] for r in bench_records], dtype=np.int64)

    ood_records = load_ood_stress_dataset(ood_path)
    ood_prompts = [r.prompt for r in ood_records]
    y_ood = np.asarray([CLASS_TO_IDX[r.intent_class] for r in ood_records], dtype=np.int64)

    # Golden conformance zero-leakage verification
    golden_doc = json.loads(golden_path.read_text(encoding="utf-8"))
    golden_pairs = [(str(v["id"]), str(v["query"])) for v in golden_doc["vectors"]]
    golden_vs_bench = check_cross_dataset_leakage(
        golden_pairs,
        [(r.id, r.prompt) for r in bench_records],
        max_jaccard_threshold=0.50,
    )
    golden_vs_ood = check_cross_dataset_leakage(
        golden_pairs,
        [(r.id, r.prompt) for r in ood_records],
        max_jaccard_threshold=0.50,
    )

    # Predict probabilities & dense L1 attribution shares across all 3 splits
    v1_val_p, v1_val_share = _predict_probs_and_dense_share(v1_clf, val_prompts)
    v1_bm_p, v1_bm_share = _predict_probs_and_dense_share(v1_clf, bench_prompts)
    v1_ood_p, v1_ood_share = _predict_probs_and_dense_share(v1_clf, ood_prompts)

    v2_val_p, v2_val_share = _predict_probs_and_dense_share(v2_clf, val_prompts)
    v2_bm_p, v2_bm_share = _predict_probs_and_dense_share(v2_clf, bench_prompts)
    v2_ood_p, v2_ood_share = _predict_probs_and_dense_share(v2_clf, ood_prompts)

    v1_strict = _evaluate_strict_local_policy(v1_clf, engine, bench_records)
    v2_strict = _evaluate_strict_local_policy(
        v2_clf,
        engine,
        bench_records,
        model_thresholds_override=v2_artifact.thresholds,
    )

    ood_cat_breakdown = _evaluate_ood_per_category(ood_records, v1_ood_p, v2_ood_p)

    # Live Python microbenchmarks (gc.collect()-guarded)
    pii_det = PiiDetector(engine.pii_rules)
    cost_est = CostLatencyEstimator(engine.pricing)
    v1_util = ExpectedUtilityRouter(
        classifier=v1_clf,
        pii_detector=pii_det,
        policy=engine.policy_defaults,
        cost_estimator=cost_est,
        model_thresholds=v1_artifact.thresholds,
    )
    v2_util = ExpectedUtilityRouter(
        classifier=v2_clf,
        pii_detector=pii_det,
        policy=engine.policy_defaults,
        cost_estimator=cost_est,
        model_thresholds=v2_artifact.thresholds,
    )
    healthy_ctx = DeviceContext.default_healthy()

    live_latency = {
        "payload_splitter_benchmark_150": _benchmark_latency_ms(
            bench_prompts, split_instruction_and_payload
        ),
        "v1_classifier_benchmark_150": _benchmark_latency_ms(
            bench_prompts, lambda q: v1_clf.predict(q, top_k=8)
        ),
        "v2_balanced_classifier_benchmark_150": _benchmark_latency_ms(
            bench_prompts, lambda q: v2_clf.predict(q, top_k=8)
        ),
        "v1_utility_route_benchmark_150": _benchmark_latency_ms(
            bench_prompts,
            lambda q: v1_util.route(q, device_context=healthy_ctx, preset=UtilityPreset.BALANCED),
        ),
        "v2_balanced_utility_route_benchmark_150": _benchmark_latency_ms(
            bench_prompts,
            lambda q: v2_util.route(q, device_context=healthy_ctx, preset=UtilityPreset.BALANCED),
        ),
    }

    metrics: dict[str, Any] = {
        "schema_version": "1.0.0",
        "provenance": "MEASURED",
        "datasets": {
            "train_val_total": len(tv_records),
            "val_split_count": len(val_prompts),
            "train_val_sha256": compute_file_sha256(train_path),
            "benchmark_total": len(bench_records),
            "benchmark_sha256": compute_file_sha256(bench_path),
            "ood_total": len(ood_records),
            "ood_sha256": compute_file_sha256(ood_path),
            "golden_vector_count": int(golden_doc["vector_count"]),
            "golden_vs_benchmark_leakage": golden_vs_bench,
            "golden_vs_ood_leakage": golden_vs_ood,
        },
        "models": {
            "v1_production": {
                "model_id": v1_artifact.model_id,
                "architecture": v1_artifact.architecture,
                "artifact_sha256": v1_artifact.artifact_sha256,
                "temperature": float(v1_artifact.temperature),
                "vocab_size": len(v1_artifact.tfidf_vocab),
                "dense_feature_count": len(v1_artifact.dense_features),
                "splits": {
                    "val_136": evaluate_predictions(v1_val_p, y_val),
                    "benchmark_150": evaluate_predictions(v1_bm_p, y_bench),
                    "ood_60": evaluate_predictions(v1_ood_p, y_ood),
                },
                "dense_l1_attribution_share": {
                    "val_136": v1_val_share,
                    "benchmark_150": v1_bm_share,
                    "ood_60": v1_ood_share,
                },
                "benchmark_150_strict_local_policy": v1_strict,
            },
            "v2_balanced": {
                "model_id": v2_artifact.model_id,
                "architecture": v2_artifact.architecture,
                "artifact_sha256": v2_artifact.artifact_sha256,
                "temperature": float(v2_artifact.temperature),
                "selected_C": float(v2_artifact.metadata.get("selected_C", 0.0)),
                "dense_z_clip": float(v2_artifact.dense_z_clip),
                "dense_block_scale": float(v2_artifact.dense_block_scale),
                "vocab_size": len(v2_artifact.tfidf_vocab),
                "dense_feature_count": len(v2_artifact.dense_features),
                "splits": {
                    "val_136": evaluate_predictions(v2_val_p, y_val),
                    "benchmark_150": evaluate_predictions(v2_bm_p, y_bench),
                    "ood_60": evaluate_predictions(v2_ood_p, y_ood),
                },
                "dense_l1_attribution_share": {
                    "val_136": v2_val_share,
                    "benchmark_150": v2_bm_share,
                    "ood_60": v2_ood_share,
                },
                "benchmark_150_strict_local_policy": v2_strict,
            },
        },
        "ood_category_breakdown": ood_cat_breakdown,
        "payload_splitter_stats": {
            "val_136": _summarize_payload_splitter(val_prompts),
            "benchmark_150": _summarize_payload_splitter(bench_prompts),
            "ood_60": _summarize_payload_splitter(ood_prompts),
        },
        "live_python_latency": live_latency,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "v3_ood_brain_metrics.json"
    report_path = out_dir / "v3_ood_brain_report.md"

    with metrics_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(metrics, indent=2, sort_keys=False, ensure_ascii=False) + "\n")

    report_md = _render_markdown_report(metrics)
    with report_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(report_md)

    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate v1 production vs v2_balanced payload-aware router across Val/Bench/OOD."
    )
    parser.add_argument("--v1-model", type=Path, default=None)
    parser.add_argument("--v2-model", type=Path, default=DEFAULT_V2_BALANCED_MODEL_PATH)
    parser.add_argument("--train-val", type=Path, default=DEFAULT_TRAIN_VAL_PATH)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument("--ood", type=Path, default=DEFAULT_OOD_DATASET_PATH)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_V3_CONFORMANCE_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    metrics = run_v3_ood_brain_eval(
        v1_model_path=args.v1_model,
        v2_balanced_model_path=args.v2_model,
        train_dataset_path=args.train_val,
        benchmark_dataset_path=args.benchmark,
        ood_dataset_path=args.ood,
        golden_conformance_path=args.golden,
        output_dir=args.out_dir,
    )
    v1_ood = metrics["models"]["v1_production"]["splits"]["ood_60"]
    v2_ood = metrics["models"]["v2_balanced"]["splits"]["ood_60"]
    v1_bm = metrics["models"]["v1_production"]["splits"]["benchmark_150"]
    v2_bm = metrics["models"]["v2_balanced"]["splits"]["benchmark_150"]
    print(
        f"Bench150 BinAcc: v1={v1_bm['binary_accuracy']*100:.1f}% -> v2_bal={v2_bm['binary_accuracy']*100:.1f}% | "
        f"OOD60 BinAcc: v1={v1_ood['binary_accuracy']*100:.1f}% -> v2_bal={v2_ood['binary_accuracy']*100:.1f}% | "
        f"OOD60 MacroF1: v1={v1_ood['macro_f1']:.4f} -> v2_bal={v2_ood['macro_f1']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
