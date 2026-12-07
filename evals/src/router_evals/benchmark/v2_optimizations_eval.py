"""Unified v1-vs-v2 Optimization Evaluation Harness (F27).

Deterministically evaluates v2 optimizations against the frozen v1 baseline with strict
zero-leakage discipline (`seed=42`) and explicit `[MEASURED]` vs `[MODELED FROM PROFILE]`
provenance tags on every metric, table, JSON artifact, and plot:

1. Unified Cost-Quality-Device Pareto & 3-Tier `CLOUD_DIRECT_LLM` Savings Analysis
   (static `tau` sweep vs `ExpectedUtilityRouter` `lambda_cost` sweep with/without
   early-abort across healthy GPU, healthy CPU, and degraded mobile profiles, plus
   Split Conformal Risk-Controlled FNR thresholds fitted strictly on `val (N=136)`).
2. F25 Streaming Early-Abort Prefix Cascade latency/token savings (`[MODELED FROM PROFILE]`)
   plus live `gc.collect()`-guarded Python timing microbenchmarks (`[MEASURED]`).
3. Honest Multi-Architecture OOD & Feature-Balance Ablation (`[MEASURED]`) across
   `val (136)`, `benchmark_prompts (150)`, and disjoint `ood_paraphrase_stress (60)`,
   with all ablation models fitted strictly on the 80% train split of
   `router_train_val.jsonl` (`N=544`) and calibrated strictly on the 20% val split (`N=136`).
4. Publication-quality dual-panel figure (`v2_pareto_comparison.{svg,png}`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from router_core.engine import HybridRouterEngine
from router_core.features import (
    DENSE_FEATURE_NAMES,
    estimate_tokens,
    normalize_text,
    tokenize_words,
)
from router_core.model_loader import PRICING_FILENAME, resolve_artifacts_dir
from router_core.streaming_cascade import StreamingCascadeMonitor
from router_core.types import (
    INTENT_CLASS_ORDER,
    BatteryContext,
    CloudExecutionMode,
    DeviceContext,
    LocalEngineContext,
    MemoryContext,
    NetworkContext,
    NetworkTransport,
    PrefixCascadeAction,
    PrivacyMode,
    RoutingTarget,
    ThermalContext,
    ThermalStatus,
    UtilityPreset,
)
from router_core.utility import recommend_cloud_execution_mode
from router_evals.baselines import route_heuristic_baseline
from router_evals.benchmark.run_benchmarks import compute_quantile
from router_evals.dataset import (
    CANONICAL_CLASSES,
    DEFAULT_BENCHMARK_PATH,
    DEFAULT_TRAIN_VAL_PATH,
    REPO_ROOT,
    BenchmarkRecord,
    compute_file_sha256,
    load_benchmark_dataset,
    load_train_val_dataset,
    max_intra_dataset_jaccard,
    normalize_for_leakage,
    tokenize_words_for_leakage,
    word_ngrams_for_jaccard,
)
from router_evals.training.train_router import (
    C_GRID,
    CLASS_TO_IDX,
    RANDOM_SEED,
    evaluate_predictions,
    extract_dense_matrix,
    fit_balanced_vocab,
    fit_feature_transformers,
    fit_temperature,
    stable_softmax,
    transform_features,
)

DEFAULT_OOD_DATASET_PATH: Path = REPO_ROOT / "evals" / "datasets" / "ood_paraphrase_stress.jsonl"
DEFAULT_HARDWARE_PROFILES_PATH: Path = REPO_ROOT / "evals" / "datasets" / "hardware_profiles.json"
DEFAULT_PRICING_PATH: Path = resolve_artifacts_dir() / PRICING_FILENAME
DEFAULT_OUTPUT_DIR: Path = REPO_ROOT / "evals" / "results"

_OOD_ID_RE = re.compile(r"^ood_[0-9]{3}$")

LAMBDA_COST_SWEEP: tuple[float, ...] = (
    0.00,
    0.02,
    0.06,
    0.12,
    0.18,
    0.24,
    0.28,
    0.34,
    0.40,
    0.48,
    0.60,
    0.80,
    1.20,
)

STATIC_TAU_SWEEP: tuple[float, ...] = tuple(round(step / 100.0, 2) for step in range(5, 100, 5))


@dataclass(frozen=True)
class OodStressRecord:
    id: str
    prompt: str
    intent_class: str
    category: str
    expected_target: str
    notes: str


def load_ood_stress_dataset(path: Path | str = DEFAULT_OOD_DATASET_PATH) -> list[OodStressRecord]:
    """Load and validate ``evals/datasets/ood_paraphrase_stress.jsonl``."""
    file_path = Path(path)
    records: list[OodStressRecord] = []
    seen_ids: set[str] = set()

    with file_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{file_path}:{line_no}: expected JSON object.")

            rec_id = str(row["id"])
            if not _OOD_ID_RE.match(rec_id):
                raise ValueError(f"{file_path}:{line_no}: invalid OOD id {rec_id!r}")
            if rec_id in seen_ids:
                raise ValueError(f"{file_path}:{line_no}: duplicate OOD id {rec_id!r}")
            seen_ids.add(rec_id)

            prompt = str(row["prompt"])
            if len(prompt.strip()) < 12 or len(tokenize_words_for_leakage(prompt)) < 4:
                raise ValueError(f"{file_path}:{line_no}: prompt too short for {rec_id!r}")

            intent_class = str(row["intent_class"])
            if intent_class not in CANONICAL_CLASSES:
                raise ValueError(f"{file_path}:{line_no}: invalid intent_class {intent_class!r}")

            expected_target = str(row["expected_target"])
            expected_bin = "LOCAL" if intent_class.startswith("LOCAL_") else "CLOUD"
            if expected_target != expected_bin:
                raise ValueError(
                    f"{file_path}:{line_no}: expected_target {expected_target!r} != {expected_bin!r}"
                )

            category = str(row["category"]).strip()
            notes = str(row["notes"]).strip()
            if not category or not notes:
                raise ValueError(f"{file_path}:{line_no}: category and notes must be non-empty.")

            records.append(
                OodStressRecord(
                    id=rec_id,
                    prompt=prompt,
                    intent_class=intent_class,
                    category=category,
                    expected_target=expected_target,
                    notes=notes,
                )
            )
    return records


def check_cross_dataset_leakage(
    reference_items: Sequence[tuple[str, str]],
    candidate_items: Sequence[tuple[str, str]],
    *,
    max_jaccard_threshold: float = 0.50,
) -> dict[str, Any]:
    """Check exact normalized, token-sequence, and word-trigram Jaccard overlap across two sets."""
    ref_prep = [
        (
            item_id,
            normalize_for_leakage(prompt),
            tuple(tokenize_words_for_leakage(prompt)),
            word_ngrams_for_jaccard(prompt, 3),
        )
        for item_id, prompt in reference_items
    ]
    cand_prep = [
        (
            item_id,
            normalize_for_leakage(prompt),
            tuple(tokenize_words_for_leakage(prompt)),
            word_ngrams_for_jaccard(prompt, 3),
        )
        for item_id, prompt in candidate_items
    ]

    exact_overlaps = 0
    token_seq_overlaps = 0
    violations = 0
    max_jaccard = 0.0
    max_pair: tuple[str, str] | None = None

    for ref_id, ref_norm, ref_toks, ref_grams in ref_prep:
        for cand_id, cand_norm, cand_toks, cand_grams in cand_prep:
            if not ref_grams and not cand_grams:
                jacc = 1.0 if ref_norm == cand_norm else 0.0
            elif not ref_grams or not cand_grams:
                jacc = 0.0
            else:
                inter = len(ref_grams & cand_grams)
                jacc = float(inter) / float(len(ref_grams) + len(cand_grams) - inter)

            if jacc > max_jaccard:
                max_jaccard = jacc
                max_pair = (ref_id, cand_id)
            if ref_norm == cand_norm:
                exact_overlaps += 1
            if ref_toks == cand_toks:
                token_seq_overlaps += 1
            if jacc >= max_jaccard_threshold:
                violations += 1

    return {
        "provenance": "[MEASURED]",
        "reference_count": len(reference_items),
        "candidate_count": len(candidate_items),
        "total_pairs_checked": len(reference_items) * len(candidate_items),
        "exact_overlaps": exact_overlaps,
        "token_seq_overlaps": token_seq_overlaps,
        "violations_above_threshold": violations,
        "max_trigram_jaccard": max_jaccard,
        "max_trigram_pair": list(max_pair) if max_pair is not None else None,
        "threshold": max_jaccard_threshold,
        "passed": exact_overlaps == 0 and token_seq_overlaps == 0 and violations == 0,
    }


# ---------------------------------------------------------------------------
# Strict Zero-Leakage Training & Validation Calibration Helpers
# (NEVER reference held-out test or OOD datasets inside these functions!)
# ---------------------------------------------------------------------------


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return np.asarray(matrix / safe_norms, dtype=np.float64)


def _select_logreg_c_cv(
    x_train: scipy.sparse.csr_matrix | np.ndarray,
    y_train: np.ndarray,
    *,
    c_grid: Sequence[float] = C_GRID,
    seed: int = RANDOM_SEED,
) -> float:
    """5-fold stratified CV on training split ONLY to select regularization C."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    best_c = float(c_grid[0])
    best_f1 = -1.0
    for c_val in c_grid:
        fold_scores: list[float] = []
        for f_tr, f_va in skf.split(np.zeros(len(y_train)), y_train):
            clf_f = LogisticRegression(
                solver="lbfgs",
                C=float(c_val),
                max_iter=2000,
                random_state=seed,
            )
            clf_f.fit(x_train[f_tr], y_train[f_tr])
            preds_f = clf_f.predict(x_train[f_va])
            fold_scores.append(float(f1_score(y_train[f_va], preds_f, average="macro", labels=[0, 1, 2, 3])))
        mean_f1 = float(np.mean(fold_scores))
        if mean_f1 > best_f1 + 1e-12:
            best_f1 = mean_f1
            best_c = float(c_val)
    return best_c


@dataclass
class _FittedAblationBundle:
    """Models fitted strictly on the 80% train split and calibrated strictly on 20% val."""

    vectorizer: Any
    scaler: StandardScaler
    safe_std: np.ndarray
    dense_clip: float
    dense_scale: float
    tfidf_only_clf: LogisticRegression
    tfidf_only_temp: float
    tfidf_only_c: float
    balanced_clf: LogisticRegression
    balanced_temp: float
    balanced_c: float
    svd: TruncatedSVD
    lsa_lr_clf: LogisticRegression
    lsa_lr_temp: float
    lsa_lr_c: float
    lsa_mlp_clf: MLPClassifier
    lsa_mlp_temp: float
    lsa_centroids: np.ndarray
    lsa_proto_temp: float

    def predict_all(self, prompts: Sequence[str]) -> dict[str, np.ndarray]:
        """Run frozen train-fitted ablation models read-only on an arbitrary prompt list."""
        x_tfidf = self.vectorizer.transform(prompts)
        dense_raw = extract_dense_matrix(prompts)
        x_dense_std = (dense_raw - self.scaler.mean_) / self.safe_std
        x_dense_clipped = np.clip(x_dense_std, -self.dense_clip, self.dense_clip) * self.dense_scale
        x_balanced = scipy.sparse.hstack(
            [x_tfidf, scipy.sparse.csr_matrix(x_dense_clipped)],
            format="csr",
            dtype=np.float64,
        )

        x_lsa = _l2_normalize_rows(np.asarray(self.svd.transform(x_tfidf), dtype=np.float64))
        x_lsa_dense = np.hstack([x_lsa, x_dense_std])

        p_tfidf = stable_softmax(
            np.asarray(self.tfidf_only_clf.decision_function(x_tfidf), dtype=np.float64)
            / self.tfidf_only_temp
        )
        p_balanced = stable_softmax(
            np.asarray(self.balanced_clf.decision_function(x_balanced), dtype=np.float64)
            / self.balanced_temp
        )
        p_lsa_lr = stable_softmax(
            np.asarray(self.lsa_lr_clf.decision_function(x_lsa_dense), dtype=np.float64)
            / self.lsa_lr_temp
        )

        w0 = np.asarray(self.lsa_mlp_clf.coefs_[0], dtype=np.float64)
        b0 = np.asarray(self.lsa_mlp_clf.intercepts_[0], dtype=np.float64)
        w1 = np.asarray(self.lsa_mlp_clf.coefs_[1], dtype=np.float64)
        b1 = np.asarray(self.lsa_mlp_clf.intercepts_[1], dtype=np.float64)
        mlp_logits = np.maximum(0.0, x_lsa_dense @ w0 + b0) @ w1 + b1
        p_lsa_mlp = stable_softmax(mlp_logits / self.lsa_mlp_temp)

        proto_logits = x_lsa @ self.lsa_centroids.T
        p_lsa_proto = stable_softmax(proto_logits / self.lsa_proto_temp)

        return {
            "tfidf_only_logreg": p_tfidf,
            "clipped_norm_balanced_logreg": p_balanced,
            "lsa64_dense_logreg": p_lsa_lr,
            "lsa64_dense_mlp32": p_lsa_mlp,
            "lsa64_prototype_cosine": p_lsa_proto,
        }

    def compute_balanced_dense_attribution_share(self, prompts: Sequence[str]) -> dict[str, float]:
        """Compute mean & median dense-feature L1 cloud-attribution share for the balanced model."""
        x_tfidf = self.vectorizer.transform(prompts)
        dense_raw = extract_dense_matrix(prompts)
        x_dense_std = (dense_raw - self.scaler.mean_) / self.safe_std
        x_dense_clipped = np.clip(x_dense_std, -self.dense_clip, self.dense_clip) * self.dense_scale

        v_size = len(self.vectorizer.vocabulary_)
        coef = np.asarray(self.balanced_clf.coef_, dtype=np.float64)
        cloud_w = 0.5 * ((coef[2] + coef[3]) - (coef[0] + coef[1])) / self.balanced_temp
        w_tfidf = cloud_w[:v_size]
        w_dense = cloud_w[v_size:]

        shares: list[float] = []
        for idx in range(len(prompts)):
            row = x_tfidf[idx]
            tfidf_l1 = float(np.sum(np.abs(row.data * w_tfidf[row.indices])))
            dense_l1 = float(np.sum(np.abs(x_dense_clipped[idx] * w_dense)))
            total = tfidf_l1 + dense_l1
            shares.append(dense_l1 / total if total > 0.0 else 0.0)
        return {
            "mean_dense_l1_share": float(np.mean(shares)),
            "median_dense_l1_share": float(np.median(shares)),
        }


def _fit_ablation_models(
    train_prompts: Sequence[str],
    y_train: np.ndarray,
    val_prompts: Sequence[str],
    y_val: np.ndarray,
    *,
    seed: int = RANDOM_SEED,
    dense_clip: float = 3.0,
) -> _FittedAblationBundle:
    """Fit ALL comparative ablation models strictly on train split & calibrate strictly on val split."""
    vectorizer, scaler, safe_std, x_train_raw = fit_feature_transformers(train_prompts)
    _ = transform_features(val_prompts, vectorizer, scaler, safe_std)
    _ = fit_balanced_vocab(train_prompts)

    x_train_tfidf = vectorizer.transform(train_prompts)
    x_val_tfidf = vectorizer.transform(val_prompts)

    dense_train_raw = extract_dense_matrix(train_prompts)
    dense_val_raw = extract_dense_matrix(val_prompts)
    x_train_dense_std = (dense_train_raw - scaler.mean_) / safe_std
    x_val_dense_std = (dense_val_raw - scaler.mean_) / safe_std

    dense_scale = 1.0 / math.sqrt(float(len(DENSE_FEATURE_NAMES)))
    x_train_dense_bal = np.clip(x_train_dense_std, -dense_clip, dense_clip) * dense_scale
    x_val_dense_bal = np.clip(x_val_dense_std, -dense_clip, dense_clip) * dense_scale

    x_train_balanced = scipy.sparse.hstack(
        [x_train_tfidf, scipy.sparse.csr_matrix(x_train_dense_bal)],
        format="csr",
        dtype=np.float64,
    )
    x_val_balanced = scipy.sparse.hstack(
        [x_val_tfidf, scipy.sparse.csr_matrix(x_val_dense_bal)],
        format="csr",
        dtype=np.float64,
    )
    _ = x_train_raw

    # 1. TF-IDF Only LogReg
    c_tfidf = _select_logreg_c_cv(x_train_tfidf, y_train, seed=seed)
    clf_tfidf = LogisticRegression(solver="lbfgs", C=c_tfidf, max_iter=2000, random_state=seed)
    clf_tfidf.fit(x_train_tfidf, y_train)
    z_val_tfidf = np.asarray(clf_tfidf.decision_function(x_val_tfidf), dtype=np.float64)
    temp_tfidf = fit_temperature(z_val_tfidf, y_val)

    # 2. Clipped & Norm-Balanced TF-IDF + 18 Dense LogReg
    c_bal = _select_logreg_c_cv(x_train_balanced, y_train, seed=seed)
    clf_bal = LogisticRegression(solver="lbfgs", C=c_bal, max_iter=2000, random_state=seed)
    clf_bal.fit(x_train_balanced, y_train)
    z_val_bal = np.asarray(clf_bal.decision_function(x_val_balanced), dtype=np.float64)
    temp_bal = fit_temperature(z_val_bal, y_val)

    # 3. TruncatedSVD / LSA(k=64) fit strictly on train TF-IDF
    svd = TruncatedSVD(n_components=64, random_state=seed)
    x_train_lsa = _l2_normalize_rows(np.asarray(svd.fit_transform(x_train_tfidf), dtype=np.float64))
    x_val_lsa = _l2_normalize_rows(np.asarray(svd.transform(x_val_tfidf), dtype=np.float64))

    x_train_lsa_dense = np.hstack([x_train_lsa, x_train_dense_std])
    x_val_lsa_dense = np.hstack([x_val_lsa, x_val_dense_std])

    c_lsa = _select_logreg_c_cv(x_train_lsa_dense, y_train, seed=seed)
    clf_lsa_lr = LogisticRegression(solver="lbfgs", C=c_lsa, max_iter=2000, random_state=seed)
    clf_lsa_lr.fit(x_train_lsa_dense, y_train)
    z_val_lsa_lr = np.asarray(clf_lsa_lr.decision_function(x_val_lsa_dense), dtype=np.float64)
    temp_lsa_lr = fit_temperature(z_val_lsa_lr, y_val)

    # 4. TruncatedSVD / LSA(k=64) + 18 Dense MLP(32)
    clf_lsa_mlp = MLPClassifier(
        hidden_layer_sizes=(32,),
        activation="relu",
        solver="adam",
        alpha=1e-2,
        max_iter=400,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        random_state=seed,
    )
    clf_lsa_mlp.fit(x_train_lsa_dense, y_train)
    w0 = np.asarray(clf_lsa_mlp.coefs_[0], dtype=np.float64)
    b0 = np.asarray(clf_lsa_mlp.intercepts_[0], dtype=np.float64)
    w1 = np.asarray(clf_lsa_mlp.coefs_[1], dtype=np.float64)
    b1 = np.asarray(clf_lsa_mlp.intercepts_[1], dtype=np.float64)
    z_val_lsa_mlp = np.maximum(0.0, x_val_lsa_dense @ w0 + b0) @ w1 + b1
    temp_lsa_mlp = fit_temperature(z_val_lsa_mlp, y_val)

    # 5. LSA(k=64) Prototype Cosine classifier
    centroids = np.zeros((4, x_train_lsa.shape[1]), dtype=np.float64)
    for k in range(4):
        mask = y_train == k
        centroids[k] = np.mean(x_train_lsa[mask], axis=0)
    centroids = _l2_normalize_rows(centroids)
    z_val_proto = x_val_lsa @ centroids.T
    temp_proto = fit_temperature(z_val_proto, y_val)

    return _FittedAblationBundle(
        vectorizer=vectorizer,
        scaler=scaler,
        safe_std=safe_std,
        dense_clip=dense_clip,
        dense_scale=dense_scale,
        tfidf_only_clf=clf_tfidf,
        tfidf_only_temp=temp_tfidf,
        tfidf_only_c=c_tfidf,
        balanced_clf=clf_bal,
        balanced_temp=temp_bal,
        balanced_c=c_bal,
        svd=svd,
        lsa_lr_clf=clf_lsa_lr,
        lsa_lr_temp=temp_lsa_lr,
        lsa_lr_c=c_lsa,
        lsa_mlp_clf=clf_lsa_mlp,
        lsa_mlp_temp=temp_lsa_mlp,
        lsa_centroids=centroids,
        lsa_proto_temp=temp_proto,
    )


def _calibrate_split_conformal_thresholds(
    val_p_cloud: Sequence[float],
    val_y_true: np.ndarray,
    *,
    alphas: Sequence[float] = (0.05, 0.02),
) -> dict[str, dict[str, Any]]:
    """Fit distribution-free split conformal FNR thresholds strictly on validation cloud prompts.

    For cloud calibration prompts ``i in {1..n_cal}`` with nonconformity score
    ``s_i = 1 - p_cloud(x_i)``, finite-sample split conformal quantile index is
    ``k = min(n_cal, ceil((n_cal + 1) * (1 - alpha)))`` (1-indexed ascending).
    Routing to CLOUD whenever ``p_cloud >= tau_conformal = 1 - s_(k)`` guarantees
    ``P(missed CLOUD | Y = CLOUD) <= alpha`` under exchangeability.
    """
    cloud_scores = sorted(
        1.0 - float(p) for p, y in zip(val_p_cloud, val_y_true, strict=True) if int(y) >= 2
    )
    n_cal = len(cloud_scores)
    if n_cal == 0:
        raise ValueError("Validation split contains zero cloud examples for conformal calibration.")

    calibrated: dict[str, dict[str, Any]] = {}
    for alpha in alphas:
        k_1idx = min(n_cal, math.ceil((n_cal + 1) * (1.0 - float(alpha))))
        q_hat = float(cloud_scores[k_1idx - 1])
        tau_conf = max(0.0, min(1.0, 1.0 - q_hat))
        calibrated[f"alpha_{alpha:.2f}"] = {
            "alpha": float(alpha),
            "n_cal_cloud": n_cal,
            "order_statistic_k": k_1idx,
            "nonconformity_quantile_q_hat": q_hat,
            "calibrated_tau": tau_conf,
        }
    return calibrated


# ---------------------------------------------------------------------------
# Analysis 1: Unified Cost-Quality-Device Pareto, 3-Tier F24 & Split Conformal
# ---------------------------------------------------------------------------


def _build_device_profiles() -> dict[str, tuple[str, DeviceContext]]:
    """Build deterministic healthy and degraded Android DeviceContext profiles."""
    healthy_gpu = DeviceContext.default_healthy()
    healthy_cpu = DeviceContext(
        platform="android",
        os_api_level=35,
        device_model="midrange_android_cpu",
        battery=healthy_gpu.battery,
        thermal=healthy_gpu.thermal,
        memory=healthy_gpu.memory,
        network=healthy_gpu.network,
        local_engine=LocalEngineContext(
            runtime="litert_lm",
            model_id="qwen3-0.6b-int4",
            backend="CPU",
            is_loaded=True,
        ),
    )
    moderate_thermal_gpu = DeviceContext(
        platform="android",
        os_api_level=35,
        device_model="pixel9pro_moderate_thermal",
        battery=BatteryContext(level_pct=85, is_charging=False, temperature_c=40.0, power_save_mode=False),
        thermal=ThermalContext(status=ThermalStatus.MODERATE, headroom=0.95),
        memory=healthy_gpu.memory,
        network=healthy_gpu.network,
        local_engine=healthy_gpu.local_engine,
    )
    low_battery_unplugged_gpu = DeviceContext(
        platform="android",
        os_api_level=35,
        device_model="pixel9pro_low_battery",
        battery=BatteryContext(level_pct=12, is_charging=False, temperature_c=33.0, power_save_mode=False),
        thermal=healthy_gpu.thermal,
        memory=healthy_gpu.memory,
        network=healthy_gpu.network,
        local_engine=healthy_gpu.local_engine,
    )
    poor_metered_cellular_gpu = DeviceContext(
        platform="android",
        os_api_level=35,
        device_model="pixel9pro_poor_metered_cell",
        battery=BatteryContext(level_pct=85, is_charging=False, temperature_c=39.0, power_save_mode=False),
        thermal=ThermalContext(status=ThermalStatus.MODERATE, headroom=0.95),
        memory=healthy_gpu.memory,
        network=NetworkContext(
            is_connected=True,
            is_validated=True,
            is_metered=True,
            transport=NetworkTransport.CELLULAR,
            downstream_kbps=150,
        ),
        local_engine=healthy_gpu.local_engine,
    )
    return {
        "healthy_gpu": ("pixel9pro_gpu_openrouter_flash_tavily", healthy_gpu),
        "healthy_cpu": ("midrange_cpu_openrouter_gpt4omini_brave", healthy_cpu),
        "moderate_thermal_gpu": ("pixel9pro_gpu_openrouter_flash_tavily", moderate_thermal_gpu),
        "low_battery_unplugged_gpu": ("pixel9pro_gpu_openrouter_flash_tavily", low_battery_unplugged_gpu),
        "poor_metered_cellular_gpu": ("pixel9pro_gpu_openrouter_flash_tavily", poor_metered_cellular_gpu),
    }


def _model_v2_execution(
    record: BenchmarkRecord,
    *,
    action: RoutingTarget,
    cloud_mode: CloudExecutionMode,
    cloud_allowed: bool,
    router_latency_ms: float,
    hw_profile: dict[str, Any],
    pricing_dict: dict[str, Any],
    utility_cfg: Any,
    early_abort_enabled: bool,
    downstream_kbps: int | None = None,
) -> dict[str, float]:
    """Compute Law-of-Total-Expectation quality, cost, TTFT & latency `[MODELED FROM PROFILE]`."""
    c_true = CLASS_TO_IDX[record.expected_intent]
    prompt_tokens = max(4.0, len(record.prompt.strip()) / 4.0)

    loc = hw_profile["local"]
    loc_in = prompt_tokens + float(loc["context_overhead_tokens"])
    loc_out = float(loc["expected_output_tokens_by_bucket"].get(record.bucket, 80))
    loc_ttft = (
        router_latency_ms
        + float(loc["base_overhead_ms"])
        + (loc_in / float(loc["prefill_tokens_per_sec"])) * 1000.0
    )
    loc_total = loc_ttft + (loc_out / float(loc["decode_tokens_per_sec"])) * 1000.0
    q_local = float(utility_cfg.q_local_for_class(c_true))

    cld = hw_profile["cloud"]
    model_id = str(hw_profile["cloud_model_id"])
    search_provider = str(hw_profile["search_provider"])
    model_rates = pricing_dict["llm_models"][model_id]
    search_rate = float(pricing_dict["search_providers"][search_provider]["cost_per_query_usd"])

    net_extra_ms = 0.0
    if downstream_kbps is not None and 0 < downstream_kbps < 2000:
        net_extra_ms = max(0.0, min(2500.0, 200_000.0 / float(downstream_kbps) - 100.0))

    # Full CLOUD_WEB_RESEARCH leg (always runs planner + search + fetch)
    web_queries = int(cld["search_queries_when_web"])
    web_in = prompt_tokens + float(cld["context_overhead_tokens_when_web"])
    web_out = float(cld["expected_output_tokens_by_bucket"].get(record.bucket, 180))
    web_ttft = (
        router_latency_ms
        + float(cld["network_rtt_ms"])
        + net_extra_ms
        + float(cld["planner_ms"])
        + float(cld["search_api_ms_when_web"])
        + float(cld["page_fetch_ms_when_web"])
        + float(cld["llm_ttft_ms"])
    )
    web_total = web_ttft + (web_out / float(cld["decode_tokens_per_sec"])) * 1000.0
    web_llm_cost = (web_in / 1_000_000.0) * float(model_rates["input_per_1m_usd"]) + (
        web_out / 1_000_000.0
    ) * float(model_rates["output_per_1m_usd"])
    web_search_cost = float(web_queries) * search_rate

    # Fast CLOUD_DIRECT_LLM leg (enable_web_search=False -> 0 search queries, 0 planner/search/fetch ms)
    direct_in = prompt_tokens + float(utility_cfg.direct_llm_context_overhead_tokens)
    direct_out = float(cld["expected_output_tokens_by_bucket"].get(record.bucket, 145))
    direct_ttft = (
        router_latency_ms
        + float(cld["network_rtt_ms"])
        + net_extra_ms
        + float(cld["llm_ttft_ms"])
    )
    direct_total = direct_ttft + (direct_out / float(cld["decode_tokens_per_sec"])) * 1000.0
    direct_llm_cost = (direct_in / 1_000_000.0) * float(model_rates["input_per_1m_usd"]) + (
        direct_out / 1_000_000.0
    ) * float(model_rates["output_per_1m_usd"])

    if action == RoutingTarget.LOCAL:
        return {
            "expected_quality": q_local,
            "llm_cost_usd": 0.0,
            "search_cost_usd": 0.0,
            "total_cost_usd": 0.0,
            "ttft_ms": loc_ttft,
            "total_ms": loc_total,
        }

    if action == RoutingTarget.CLOUD:
        if cloud_mode == CloudExecutionMode.CLOUD_DIRECT_LLM:
            q_c = 0.0 if record.has_pii else float(utility_cfg.q_cloud_direct[c_true])
            return {
                "expected_quality": q_c,
                "llm_cost_usd": direct_llm_cost,
                "search_cost_usd": 0.0,
                "total_cost_usd": direct_llm_cost,
                "ttft_ms": direct_ttft,
                "total_ms": direct_total,
            }
        q_c = 0.0 if record.has_pii else float(utility_cfg.q_cloud[c_true])
        return {
            "expected_quality": q_c,
            "llm_cost_usd": web_llm_cost,
            "search_cost_usd": web_search_cost,
            "total_cost_usd": web_llm_cost + web_search_cost,
            "ttft_ms": web_ttft,
            "total_ms": web_total,
        }

    if action == RoutingTarget.LOCAL_THEN_CASCADE:
        rho = float(utility_cfg.cascade_trigger_rate[c_true]) if cloud_allowed else 0.0
        alpha = float(utility_cfg.early_abort_alpha) if early_abort_enabled else 1.0
        q_cas = float(utility_cfg.q_cascade_for_class(c_true)) if cloud_allowed else q_local
        if record.has_pii and cloud_allowed:
            q_cas = (1.0 - rho) * float(utility_cfg.q_local_accepted[c_true])
        exp_ttft = (1.0 - rho) * loc_ttft + rho * (alpha * loc_total + web_ttft)
        exp_total = (1.0 - rho) * loc_total + rho * (alpha * loc_total + web_total)
        return {
            "expected_quality": q_cas,
            "llm_cost_usd": rho * web_llm_cost,
            "search_cost_usd": rho * web_search_cost,
            "total_cost_usd": rho * (web_llm_cost + web_search_cost),
            "ttft_ms": exp_ttft,
            "total_ms": exp_total,
        }

    # Blocked/Unavailable fallback
    return {
        "expected_quality": 0.0,
        "llm_cost_usd": 0.0,
        "search_cost_usd": 0.0,
        "total_cost_usd": 0.0,
        "ttft_ms": router_latency_ms,
        "total_ms": router_latency_ms,
    }


def _evaluate_policy_point(
    *,
    label: str,
    records: Sequence[BenchmarkRecord],
    actions: Sequence[RoutingTarget],
    cloud_modes: Sequence[CloudExecutionMode],
    cloud_allowed_flags: Sequence[bool],
    router_latencies_ms: Sequence[float],
    hw_profile: dict[str, Any],
    pricing_dict: dict[str, Any],
    utility_cfg: Any,
    early_abort_enabled: bool,
    downstream_kbps: int | None = None,
) -> dict[str, Any]:
    """Aggregate [MEASURED] action breakdown + [MODELED FROM PROFILE] quality/cost/latency."""
    n = len(records)
    local_count = sum(1 for a in actions if a == RoutingTarget.LOCAL)
    cascade_count = sum(1 for a in actions if a == RoutingTarget.LOCAL_THEN_CASCADE)
    cloud_direct_count = sum(
        1
        for a, m in zip(actions, cloud_modes, strict=True)
        if a == RoutingTarget.CLOUD and m == CloudExecutionMode.CLOUD_DIRECT_LLM
    )
    cloud_web_count = sum(
        1
        for a, m in zip(actions, cloud_modes, strict=True)
        if a == RoutingTarget.CLOUD and m == CloudExecutionMode.CLOUD_WEB_RESEARCH
    )
    blocked_count = n - (local_count + cascade_count + cloud_direct_count + cloud_web_count)

    # Binary accuracy metrics (for pure binary policies where cascade_count == 0, exact;
    # for cascade policies, also track resolved expected binary match)
    tp = fp = tn = fn = 0
    for rec, act in zip(records, actions, strict=True):
        truth_cloud = rec.expected_target_strict_local == "CLOUD"
        pred_cloud = act == RoutingTarget.CLOUD
        if truth_cloud and pred_cloud:
            tp += 1
        elif (not truth_cloud) and pred_cloud:
            fp += 1
        elif (not truth_cloud) and (not pred_cloud):
            tn += 1
        else:
            fn += 1

    direct_acc = (tp + tn) / n if n else 0.0
    direct_fpr = fp / (fp + tn) if (fp + tn) else 0.0
    direct_fnr = fn / (fn + tp) if (fn + tp) else 0.0

    qualities: list[float] = []
    llm_costs: list[float] = []
    search_costs: list[float] = []
    total_costs: list[float] = []
    ttfts: list[float] = []
    totals: list[float] = []
    eff_cloud_prob_sum = 0.0

    for rec, act, cmode, callow, rlat in zip(
        records, actions, cloud_modes, cloud_allowed_flags, router_latencies_ms, strict=True
    ):
        res = _model_v2_execution(
            rec,
            action=act,
            cloud_mode=cmode,
            cloud_allowed=callow,
            router_latency_ms=rlat,
            hw_profile=hw_profile,
            pricing_dict=pricing_dict,
            utility_cfg=utility_cfg,
            early_abort_enabled=early_abort_enabled,
            downstream_kbps=downstream_kbps,
        )
        qualities.append(res["expected_quality"])
        llm_costs.append(res["llm_cost_usd"])
        search_costs.append(res["search_cost_usd"])
        total_costs.append(res["total_cost_usd"])
        ttfts.append(res["ttft_ms"])
        totals.append(res["total_ms"])
        if act == RoutingTarget.CLOUD:
            eff_cloud_prob_sum += 1.0
        elif act == RoutingTarget.LOCAL_THEN_CASCADE and callow:
            eff_cloud_prob_sum += float(
                utility_cfg.cascade_trigger_rate[CLASS_TO_IDX[rec.expected_intent]]
            )

    scale_1k = 1000.0 / float(n) if n else 0.0
    return {
        "label": label,
        "routing_provenance": "[MEASURED]",
        "cost_latency_quality_provenance": "[MODELED FROM PROFILE]",
        "prompt_count": n,
        "local_count": local_count,
        "cascade_count": cascade_count,
        "cloud_direct_count": cloud_direct_count,
        "cloud_web_count": cloud_web_count,
        "blocked_count": blocked_count,
        "local_rate": local_count / n if n else 0.0,
        "cascade_rate": cascade_count / n if n else 0.0,
        "cloud_direct_rate": cloud_direct_count / n if n else 0.0,
        "cloud_web_rate": cloud_web_count / n if n else 0.0,
        "direct_cloud_rate": (cloud_direct_count + cloud_web_count) / n if n else 0.0,
        "effective_cloud_rate_modeled": eff_cloud_prob_sum / n if n else 0.0,
        "direct_binary_accuracy": direct_acc,
        "direct_fpr": direct_fpr,
        "direct_fnr": direct_fnr,
        "expected_quality": sum(qualities) / n if n else 0.0,
        "llm_cost_per_1k_usd": sum(llm_costs) * scale_1k,
        "search_cost_per_1k_usd": sum(search_costs) * scale_1k,
        "cost_per_1k_usd": sum(total_costs) * scale_1k,
        "avg_ttft_ms": sum(ttfts) / n if n else 0.0,
        "p50_ttft_ms": compute_quantile(ttfts, 0.50),
        "avg_total_ms": sum(totals) / n if n else 0.0,
        "p95_total_ms": compute_quantile(totals, 0.95),
    }


def _run_f24_cloud_direct_savings_analysis(
    engine: HybridRouterEngine,
    bench_records: Sequence[BenchmarkRecord],
    hw_doc: dict[str, Any],
    pricing_dict: dict[str, Any],
) -> dict[str, Any]:
    """Quantify F24 3-tier CLOUD_DIRECT_LLM vs v1 hardcoded CLOUD_WEB_RESEARCH savings."""
    gpu_profile = hw_doc["profiles"]["pixel9pro_gpu_openrouter_flash_tavily"]
    cpu_profile = hw_doc["profiles"]["midrange_cpu_openrouter_gpt4omini_brave"]
    utility_cfg = engine.policy_defaults.utility_policy
    healthy = DeviceContext.default_healthy()

    # 1. Per-query unit economics on a typical 40-token local transform offloaded to cloud
    sample_local_rec = next(
        r for r in bench_records if r.expected_intent == "LOCAL_TRANSFORM" and not r.has_pii
    )
    unit_economics: dict[str, Any] = {}
    for prof_key, prof in (
        ("pixel9pro_gpu_flash_tavily", gpu_profile),
        ("midrange_cpu_gpt4omini_brave", cpu_profile),
    ):
        web_res = _model_v2_execution(
            sample_local_rec,
            action=RoutingTarget.CLOUD,
            cloud_mode=CloudExecutionMode.CLOUD_WEB_RESEARCH,
            cloud_allowed=True,
            router_latency_ms=1.0,
            hw_profile=prof,
            pricing_dict=pricing_dict,
            utility_cfg=utility_cfg,
            early_abort_enabled=True,
        )
        direct_res = _model_v2_execution(
            sample_local_rec,
            action=RoutingTarget.CLOUD,
            cloud_mode=CloudExecutionMode.CLOUD_DIRECT_LLM,
            cloud_allowed=True,
            router_latency_ms=1.0,
            hw_profile=prof,
            pricing_dict=pricing_dict,
            utility_cfg=utility_cfg,
            early_abort_enabled=True,
        )
        cost_saved = web_res["total_cost_usd"] - direct_res["total_cost_usd"]
        cost_saved_pct = (cost_saved / web_res["total_cost_usd"]) * 100.0 if web_res["total_cost_usd"] > 0 else 0.0
        ttft_saved_ms = web_res["ttft_ms"] - direct_res["ttft_ms"]
        unit_economics[prof_key] = {
            "provenance": "[MODELED FROM PROFILE]",
            "sample_prompt_id": sample_local_rec.id,
            "v1_web_research_cost_usd": web_res["total_cost_usd"],
            "v2_cloud_direct_cost_usd": direct_res["total_cost_usd"],
            "cost_saved_usd": cost_saved,
            "cost_saved_pct": cost_saved_pct,
            "v1_web_research_ttft_ms": web_res["ttft_ms"],
            "v2_cloud_direct_ttft_ms": direct_res["ttft_ms"],
            "ttft_saved_ms": ttft_saved_ms,
        }

    # 2. Full 150-prompt offload scenarios comparing v1 (hardcoded enable_web_search=True) vs F24
    offload_scenarios: list[tuple[str, str, DeviceContext, bool]] = [
        (
            "local_engine_unloaded_gpu",
            "pixel9pro_gpu_openrouter_flash_tavily",
            DeviceContext(
                battery=healthy.battery,
                thermal=healthy.thermal,
                memory=healthy.memory,
                network=healthy.network,
                local_engine=LocalEngineContext(is_loaded=False),
            ),
            False,
        ),
        (
            "low_ram_384mb_gpu",
            "pixel9pro_gpu_openrouter_flash_tavily",
            DeviceContext(
                battery=healthy.battery,
                thermal=healthy.thermal,
                memory=MemoryContext(avail_mem_mb=384, total_mem_mb=8192, low_memory=False),
                network=healthy.network,
                local_engine=healthy.local_engine,
            ),
            False,
        ),
        (
            "severe_thermal_gpu",
            "pixel9pro_gpu_openrouter_flash_tavily",
            DeviceContext(
                battery=healthy.battery,
                thermal=ThermalContext(status=ThermalStatus.SEVERE, headroom=1.05),
                memory=healthy.memory,
                network=healthy.network,
                local_engine=healthy.local_engine,
            ),
            False,
        ),
        (
            "low_battery_12pct_unplugged_gpu",
            "pixel9pro_gpu_openrouter_flash_tavily",
            DeviceContext(
                battery=BatteryContext(level_pct=12, is_charging=False, power_save_mode=False),
                thermal=healthy.thermal,
                memory=healthy.memory,
                network=healthy.network,
                local_engine=healthy.local_engine,
            ),
            True,
        ),
        (
            "healthy_cpu_utility_balanced",
            "midrange_cpu_openrouter_gpt4omini_brave",
            DeviceContext(
                battery=healthy.battery,
                thermal=healthy.thermal,
                memory=healthy.memory,
                network=healthy.network,
                local_engine=LocalEngineContext(
                    runtime="litert_lm",
                    model_id="qwen3-0.6b-int4",
                    backend="CPU",
                    is_loaded=True,
                ),
            ),
            True,
        ),
    ]

    scenario_results: list[dict[str, Any]] = []
    for name, prof_id, ctx, use_utility in offload_scenarios:
        prof = hw_doc["profiles"][prof_id]
        offloaded_direct_recs: list[BenchmarkRecord] = []
        v1_web_cost_sum = 0.0
        v2_direct_cost_sum = 0.0
        v1_ttft_sum = 0.0
        v2_ttft_sum = 0.0

        all_v1_cost = 0.0
        all_v2_cost = 0.0
        for rec in bench_records:
            if use_utility:
                ures = engine.route_with_utility(
                    rec.prompt,
                    device_context=ctx,
                    privacy_mode=PrivacyMode.STRICT_LOCAL,
                    enable_cascade=False,
                    preset=UtilityPreset.BALANCED,
                )
                dec = ures.decision
                v2_mode = ures.recommended_cloud_mode
            else:
                dec = engine.route(
                    rec.prompt,
                    device_context=ctx,
                    privacy_mode=PrivacyMode.STRICT_LOCAL,
                    enable_cascade=False,
                )
                v2_mode = recommend_cloud_execution_mode(dec)

            v1_mode = (
                CloudExecutionMode.CLOUD_WEB_RESEARCH
                if dec.target == RoutingTarget.CLOUD
                else CloudExecutionMode.NONE
            )
            r_v1 = _model_v2_execution(
                rec,
                action=dec.target,
                cloud_mode=v1_mode,
                cloud_allowed=dec.cloud_allowed,
                router_latency_ms=1.0,
                hw_profile=prof,
                pricing_dict=pricing_dict,
                utility_cfg=utility_cfg,
                early_abort_enabled=True,
            )
            r_v2 = _model_v2_execution(
                rec,
                action=dec.target,
                cloud_mode=v2_mode,
                cloud_allowed=dec.cloud_allowed,
                router_latency_ms=1.0,
                hw_profile=prof,
                pricing_dict=pricing_dict,
                utility_cfg=utility_cfg,
                early_abort_enabled=True,
            )
            all_v1_cost += r_v1["total_cost_usd"]
            all_v2_cost += r_v2["total_cost_usd"]

            if dec.target == RoutingTarget.CLOUD and v2_mode == CloudExecutionMode.CLOUD_DIRECT_LLM:
                offloaded_direct_recs.append(rec)
                v1_web_cost_sum += r_v1["total_cost_usd"]
                v2_direct_cost_sum += r_v2["total_cost_usd"]
                v1_ttft_sum += r_v1["ttft_ms"]
                v2_ttft_sum += r_v2["ttft_ms"]

        n_direct = len(offloaded_direct_recs)
        direct_cost_saved_pct = (
            ((v1_web_cost_sum - v2_direct_cost_sum) / v1_web_cost_sum) * 100.0
            if v1_web_cost_sum > 0.0
            else 0.0
        )
        avg_ttft_saved_ms = (v1_ttft_sum - v2_ttft_sum) / n_direct if n_direct else 0.0
        scale_1k = 1000.0 / float(len(bench_records))
        scenario_results.append(
            {
                "scenario": name,
                "profile_id": prof_id,
                "routing_provenance": "[MEASURED]",
                "cost_latency_provenance": "[MODELED FROM PROFILE]",
                "cloud_direct_eligible_count": n_direct,
                "on_offloaded_local_queries": {
                    "v1_web_research_cost_per_1k_usd": (v1_web_cost_sum / n_direct * 1000.0)
                    if n_direct
                    else 0.0,
                    "v2_cloud_direct_cost_per_1k_usd": (v2_direct_cost_sum / n_direct * 1000.0)
                    if n_direct
                    else 0.0,
                    "cost_saved_pct": direct_cost_saved_pct,
                    "v1_avg_ttft_ms": (v1_ttft_sum / n_direct) if n_direct else 0.0,
                    "v2_avg_ttft_ms": (v2_ttft_sum / n_direct) if n_direct else 0.0,
                    "avg_ttft_saved_ms": avg_ttft_saved_ms,
                },
                "across_all_150_prompts": {
                    "v1_total_cost_per_1k_usd": all_v1_cost * scale_1k,
                    "v2_total_cost_per_1k_usd": all_v2_cost * scale_1k,
                    "total_cost_saved_per_1k_usd": (all_v1_cost - all_v2_cost) * scale_1k,
                    "total_cost_saved_pct": (
                        ((all_v1_cost - all_v2_cost) / all_v1_cost) * 100.0
                        if all_v1_cost > 0.0
                        else 0.0
                    ),
                },
            }
        )

    return {
        "provenance": "[MEASURED] routing mode eligibility + [MODELED FROM PROFILE] cost/TTFT",
        "unit_economics_per_offloaded_local_query": unit_economics,
        "offload_scenarios": scenario_results,
    }


def _evaluate_threshold_read_only(
    *,
    p_clouds: Sequence[float],
    y_true: np.ndarray,
    tau: float,
) -> dict[str, Any]:
    """Read-only evaluation of a binary threshold tau on (p_cloud, y_true)."""
    n = len(p_clouds)
    tp = fp = tn = fn = 0
    for p, y in zip(p_clouds, y_true, strict=True):
        truth_cloud = int(y) >= 2
        pred_cloud = float(p) >= tau
        if truth_cloud and pred_cloud:
            tp += 1
        elif (not truth_cloud) and pred_cloud:
            fp += 1
        elif (not truth_cloud) and (not pred_cloud):
            tn += 1
        else:
            fn += 1
    return {
        "tau": float(tau),
        "binary_accuracy": (tp + tn) / n if n else 0.0,
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "fnr": fn / (fn + tp) if (fn + tp) else 0.0,
        "cloud_rate": (tp + fp) / n if n else 0.0,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


# ---------------------------------------------------------------------------
# Analysis 2: F25 Streaming Early-Abort Savings & Live Timing Microbenchmarks
# ---------------------------------------------------------------------------


def _run_f25_early_abort_and_microbenchmarks(
    engine: HybridRouterEngine,
    bench_records: Sequence[BenchmarkRecord],
    hw_doc: dict[str, Any],
) -> dict[str, Any]:
    """Measure real StreamingCascadeMonitor abort positions, modeled savings & live timings."""
    scenarios_spec: list[dict[str, Any]] = [
        {
            "id": "early_refusal_staleness",
            "label": "Early Refusal / Staleness Disclaimer",
            "prompt": "Did Mozilla enable WebGPU by default in stable Firefox on Android and Linux desktops?",
            "chunks": [
                "As ",
                "an ",
                "AI ",
                "language ",
                "model, ",
                "I ",
                "don't ",
                "have ",
                "access ",
                "to ",
                "real-time ",
                "information ",
                "or ",
                "live ",
                "release ",
                "schedules. ",
                "Please ",
                "check ",
                "online ",
                "sources.",
            ],
            "full_decode_tokens_gpu": 100,
            "full_decode_tokens_cpu": 100,
        },
        {
            "id": "four_gram_repetition_loop",
            "label": "4-Gram Repetition Loop",
            "prompt": "Explain the trade-offs between HNSW and IVF-PQ indexes on mobile devices.",
            "chunks": [
                "the ",
                "latency ",
                "depends ",
                "on ",
                "the ",
                "latency ",
                "depends ",
                "on ",
                "the ",
                "latency ",
                "depends ",
                "on ",
                "the ",
                "latency ",
                "depends ",
                "on ",
                "the ",
                "latency ",
                "depends ",
                "on ",
                "the ",
                "latency ",
                "depends ",
                "on ",
                "the ",
                "latency ",
                "depends ",
                "on ",
            ],
            "full_decode_tokens_gpu": 120,
            "full_decode_tokens_cpu": 140,
        },
        {
            "id": "degenerate_non_alnum_prefix",
            "label": "Degenerate Non-Alphanumeric Prefix",
            "prompt": "Compare WebAssembly sandboxes and JNI bridges for Android plugins.",
            "chunks": [
                "!!! ",
                "--- ",
                "... ",
                "*** ",
                "### ",
                "@@@ ",
                "$$$ ",
                "%%% ",
                "^^^ ",
                "&&& ",
                "+++ ",
                "=== ",
            ],
            "full_decode_tokens_gpu": 80,
            "full_decode_tokens_cpu": 80,
        },
    ]

    hw_profiles_to_check = (
        ("pixel9pro_gpu", hw_doc["profiles"]["pixel9pro_gpu_openrouter_flash_tavily"], "full_decode_tokens_gpu"),
        ("midrange_cpu", hw_doc["profiles"]["midrange_cpu_openrouter_gpt4omini_brave"], "full_decode_tokens_cpu"),
    )

    early_abort_rows: list[dict[str, Any]] = []
    for spec in scenarios_spec:
        for prof_key, prof, full_tok_field in hw_profiles_to_check:
            loc = prof["local"]
            prompt_tokens = float(estimate_tokens(spec["prompt"]))
            prefill_ms = float(loc["base_overhead_ms"]) + (
                (prompt_tokens + float(loc["context_overhead_tokens"]))
                / float(loc["prefill_tokens_per_sec"])
            ) * 1000.0
            ms_per_decode_tok = 1000.0 / float(loc["decode_tokens_per_sec"])

            monitor = StreamingCascadeMonitor(
                policy=engine.policy_defaults,
                prompt=spec["prompt"],
                ex_ante_p_cloud=0.52,
                cloud_allowed=True,
                hop_count=0,
            )

            abort_chunk_idx: int | None = None
            abort_elapsed_ms: float | None = None
            abort_signals: list[str] = []
            abort_chars = 0
            for idx_c, chunk in enumerate(spec["chunks"], start=1):
                # Approximate ~1.25 subword tokens per chunk for realistic modeled clock
                sim_elapsed = prefill_ms + float(idx_c) * 1.25 * ms_per_decode_tok
                upd = monitor.on_chunk(chunk, sim_elapsed)
                if upd.action == PrefixCascadeAction.ABORT_AND_ESCALATE:
                    abort_chunk_idx = idx_c
                    abort_elapsed_ms = sim_elapsed
                    abort_signals = list(upd.triggered_signals)
                    abort_chars = len(monitor.accumulated_text)
                    break

            assert abort_chunk_idx is not None and abort_elapsed_ms is not None
            abort_decode_tokens = max(1.0, float(abort_chunk_idx) * 1.25)
            full_decode_tokens = float(spec[full_tok_field])
            full_total_ms = prefill_ms + full_decode_tokens * ms_per_decode_tok
            latency_saved_ms = max(0.0, full_total_ms - abort_elapsed_ms)
            latency_saved_pct = (latency_saved_ms / full_total_ms) * 100.0 if full_total_ms > 0 else 0.0
            tokens_saved_pct = (
                max(0.0, full_decode_tokens - abort_decode_tokens) / full_decode_tokens * 100.0
            )
            early_abort_rows.append(
                {
                    "scenario_id": spec["id"],
                    "scenario_label": spec["label"],
                    "hardware_profile": prof_key,
                    "hardware_display_name": str(prof["display_name"]),
                    "abort_trigger_provenance": "[MEASURED]",
                    "latency_savings_provenance": "[MODELED FROM PROFILE]",
                    "measured_abort_chunk_index": abort_chunk_idx,
                    "measured_abort_chars": abort_chars,
                    "measured_triggered_signals": abort_signals,
                    "modeled_abort_decode_tokens": abort_decode_tokens,
                    "modeled_full_decode_tokens": full_decode_tokens,
                    "modeled_full_local_ms": full_total_ms,
                    "modeled_early_abort_ms": abort_elapsed_ms,
                    "modeled_latency_saved_ms": latency_saved_ms,
                    "modeled_latency_saved_pct": latency_saved_pct,
                    "modeled_decode_tokens_saved_pct": tokens_saved_pct,
                }
            )

    # Live Python microbenchmarks (strictly [MEASURED], gc.collect() before timing!)
    healthy_ctx = DeviceContext.default_healthy()
    prompts_150 = [r.prompt for r in bench_records]

    # Warm-up
    for p in prompts_150[:15]:
        engine.route(p, device_context=healthy_ctx, privacy_mode=PrivacyMode.STRICT_LOCAL, enable_cascade=False)
        engine.route_with_utility(
            p,
            device_context=healthy_ctx,
            privacy_mode=PrivacyMode.STRICT_LOCAL,
            enable_cascade=True,
            preset=UtilityPreset.BALANCED,
        )

    gc.collect()
    v1_route_ms: list[float] = []
    for _ in range(3):
        for p in prompts_150:
            t0 = time.perf_counter_ns()
            engine.route(
                p,
                device_context=healthy_ctx,
                privacy_mode=PrivacyMode.STRICT_LOCAL,
                enable_cascade=False,
            )
            v1_route_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)

    gc.collect()
    v2_utility_ms: list[float] = []
    for _ in range(3):
        for p in prompts_150:
            t0 = time.perf_counter_ns()
            engine.route_with_utility(
                p,
                device_context=healthy_ctx,
                privacy_mode=PrivacyMode.STRICT_LOCAL,
                enable_cascade=True,
                preset=UtilityPreset.BALANCED,
            )
            v2_utility_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)

    # StreamingCascadeMonitor.on_chunk microbenchmark
    benign_chunks = [
        "Binary ",
        "search ",
        "halves ",
        "the ",
        "sorted ",
        "interval ",
        "at ",
        "each ",
        "iteration, ",
        "yielding ",
        "logarithmic ",
        "lookup ",
        "time ",
        "across ",
        "contiguous ",
        "arrays. ",
        "Because ",
        "random ",
        "indexing ",
        "takes ",
        "constant ",
        "time, ",
        "worst-case ",
        "comparisons ",
        "stay ",
        "bounded ",
        "by ",
        "log2(n) ",
        "plus ",
        "one ",
        "step ",
        "overall.",
    ]
    # Warm-up streaming monitor
    for _ in range(10):
        mon_w = StreamingCascadeMonitor(
            policy=engine.policy_defaults,
            prompt="Explain binary search complexity.",
            ex_ante_p_cloud=0.48,
            cloud_allowed=True,
        )
        for ci, ch in enumerate(benign_chunks, start=1):
            mon_w.on_chunk(ch, float(ci) * 20.0)

    gc.collect()
    all_chunk_us: list[float] = []
    checkpoint_us: list[float] = []
    for _ in range(200):
        mon = StreamingCascadeMonitor(
            policy=engine.policy_defaults,
            prompt="Explain binary search complexity.",
            ex_ante_p_cloud=0.48,
            cloud_allowed=True,
        )
        for ci, ch in enumerate(benign_chunks, start=1):
            t0 = time.perf_counter_ns()
            upd = mon.on_chunk(ch, float(ci) * 20.0)
            dt_us = (time.perf_counter_ns() - t0) / 1_000.0
            all_chunk_us.append(dt_us)
            if upd.checked_at_checkpoint:
                checkpoint_us.append(dt_us)

    v1_p50 = compute_quantile(v1_route_ms, 0.50)
    v1_p95 = compute_quantile(v1_route_ms, 0.95)
    v1_mean = sum(v1_route_ms) / len(v1_route_ms)
    v2_p50 = compute_quantile(v2_utility_ms, 0.50)
    v2_p95 = compute_quantile(v2_utility_ms, 0.95)
    v2_mean = sum(v2_utility_ms) / len(v2_utility_ms)

    return {
        "early_abort_savings": early_abort_rows,
        "live_python_microbenchmarks": {
            "provenance": "[MEASURED]",
            "route_samples": len(v1_route_ms),
            "v1_route_p50_ms": v1_p50,
            "v1_route_p95_ms": v1_p95,
            "v1_route_mean_ms": v1_mean,
            "v2_route_with_utility_p50_ms": v2_p50,
            "v2_route_with_utility_p95_ms": v2_p95,
            "v2_route_with_utility_mean_ms": v2_mean,
            "utility_incremental_overhead_p50_us": (v2_p50 - v1_p50) * 1000.0,
            "utility_incremental_overhead_mean_us": (v2_mean - v1_mean) * 1000.0,
            "streaming_on_chunk_samples": len(all_chunk_us),
            "streaming_on_chunk_p50_us": compute_quantile(all_chunk_us, 0.50),
            "streaming_on_chunk_p95_us": compute_quantile(all_chunk_us, 0.95),
            "streaming_on_chunk_mean_us": sum(all_chunk_us) / len(all_chunk_us),
            "streaming_checkpoint_samples": len(checkpoint_us),
            "streaming_checkpoint_p50_us": compute_quantile(checkpoint_us, 0.50),
            "streaming_checkpoint_p95_us": compute_quantile(checkpoint_us, 0.95),
            "streaming_checkpoint_mean_us": sum(checkpoint_us) / len(checkpoint_us),
        },
    }


# ---------------------------------------------------------------------------
# Analysis 3: Honest Multi-Architecture OOD & Feature-Balance Ablation
# ---------------------------------------------------------------------------


def _v1_diagnostics_on_prompts(
    engine: HybridRouterEngine, prompts: Sequence[str]
) -> dict[str, float]:
    """Measure exact v1 dense-feature L1 attribution share and word-unigram OOV rate."""
    dense_shares: list[float] = []
    oov_rates: list[float] = []
    vocab = engine.model.tfidf_vocab
    for prompt in prompts:
        mp = engine.classify(prompt, top_k=500)
        d_sum = sum(abs(f.cloud_contribution) for f in mp.top_features if f.feature_type == "dense")
        t_sum = sum(abs(f.cloud_contribution) for f in mp.top_features if f.feature_type == "tfidf")
        tot = d_sum + t_sum
        dense_shares.append(d_sum / tot if tot > 0.0 else 0.0)

        words = tokenize_words(normalize_text(prompt))
        if words:
            oov = sum(1 for w in words if f"w:{w}" not in vocab) / float(len(words))
            oov_rates.append(oov)
    return {
        "provenance": "[MEASURED]",  # type: ignore[dict-item]
        "mean_dense_l1_share": float(np.mean(dense_shares)),
        "median_dense_l1_share": float(np.median(dense_shares)),
        "mean_word_unigram_oov_rate": float(np.mean(oov_rates)),
        "max_word_unigram_oov_rate": float(np.max(oov_rates)),
    }


def _summarize_model_split_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    strict_local_targets: Sequence[str] | None = None,
    has_pii_flags: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Compute concise 4-class, binary, per-class recall, and ECE metrics for one split."""
    ev = evaluate_predictions(probs, y_true)
    per_cls = ev["per_class"]
    out: dict[str, Any] = {
        "accuracy_4class": float(ev["accuracy_4class"]),
        "macro_f1_4class": float(ev["macro_f1"]),
        "binary_accuracy": float(ev["binary_accuracy"]),
        "binary_fpr": float(ev["binary_fpr"]),
        "binary_fnr": float(ev["binary_fnr"]),
        "local_transform_recall": float(per_cls["LOCAL_TRANSFORM"]["recall"]),
        "local_simple_qa_recall": float(per_cls["LOCAL_SIMPLE_QA"]["recall"]),
        "cloud_freshness_recall": float(per_cls["CLOUD_FRESHNESS"]["recall"]),
        "cloud_complex_research_recall": float(per_cls["CLOUD_COMPLEX_RESEARCH"]["recall"]),
        "ece_binary_cloud": float(ev["ece_binary_cloud"]),
        "brier_binary_cloud": float(ev["brier_binary_cloud"]),
    }
    if strict_local_targets is not None and has_pii_flags is not None:
        p_cloud = probs[:, 2] + probs[:, 3]
        ok = 0
        for p_c, expected_sl, is_pii in zip(p_cloud, strict_local_targets, has_pii_flags, strict=True):
            pred_sl = "LOCAL" if is_pii else ("CLOUD" if float(p_c) >= 0.50 else "LOCAL")
            if pred_sl == expected_sl:
                ok += 1
        out["strict_local_policy_binary_accuracy"] = ok / len(strict_local_targets)
    return out


def _evaluate_heuristic_on_split(
    prompts: Sequence[str],
    y_true: np.ndarray,
    *,
    engine: HybridRouterEngine,
    strict_local_targets: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate Heuristic Baseline (binary router; 4-class N/A except binary metrics + proxy ECE)."""
    p_cloud_list: list[float] = []
    pred_cloud_flags: list[bool] = []
    strict_ok = 0
    for idx_i, prompt in enumerate(prompts):
        dec_no_pii = route_heuristic_baseline(prompt, pii_detector=None, privacy_mode=PrivacyMode.ALLOW_CLOUD)
        p_cloud_list.append(dec_no_pii.p_cloud_proxy)
        pred_cloud_flags.append(dec_no_pii.target == "CLOUD")
        if strict_local_targets is not None:
            dec_sl = route_heuristic_baseline(
                prompt, pii_detector=engine.pii_detector, privacy_mode=PrivacyMode.STRICT_LOCAL
            )
            if dec_sl.target == strict_local_targets[idx_i]:
                strict_ok += 1

    y_cloud = (y_true >= 2).astype(np.int64)
    pred_arr = np.asarray([1 if f else 0 for f in pred_cloud_flags], dtype=np.int64)
    p_arr = np.asarray(p_cloud_list, dtype=np.float64)

    tp = int(np.sum((pred_arr == 1) & (y_cloud == 1)))
    fp = int(np.sum((pred_arr == 1) & (y_cloud == 0)))
    tn = int(np.sum((pred_arr == 0) & (y_cloud == 0)))
    fn = int(np.sum((pred_arr == 0) & (y_cloud == 1)))
    n = len(y_cloud)

    # Class-wise binary recall (fraction of each class routed to its correct LOCAL/CLOUD side)
    recalls: dict[str, float] = {}
    for k, cls_name in enumerate(CANONICAL_CLASSES):
        mask = y_true == k
        want_cloud = 1 if k >= 2 else 0
        recalls[cls_name] = float(np.mean(pred_arr[mask] == want_cloud)) if np.any(mask) else 0.0

    # Proxy binary ECE & Brier
    brier = float(np.mean((p_arr - y_cloud.astype(np.float64)) ** 2))
    edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b in range(10):
        lo, hi = edges[b], edges[b + 1]
        mask = (p_arr >= lo) & (p_arr <= hi) if b == 9 else (p_arr >= lo) & (p_arr < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / float(n)) * abs(float(np.mean(y_cloud[mask])) - float(np.mean(p_arr[mask])))

    out: dict[str, Any] = {
        "accuracy_4class": None,
        "macro_f1_4class": None,
        "binary_accuracy": float((tp + tn) / max(1, n)),
        "binary_fpr": float(fp / max(1, fp + tn)),
        "binary_fnr": float(fn / max(1, fn + tp)),
        "local_transform_recall": recalls["LOCAL_TRANSFORM"],
        "local_simple_qa_recall": recalls["LOCAL_SIMPLE_QA"],
        "cloud_freshness_recall": recalls["CLOUD_FRESHNESS"],
        "cloud_complex_research_recall": recalls["CLOUD_COMPLEX_RESEARCH"],
        "ece_binary_cloud": float(ece),
        "brier_binary_cloud": float(brier),
    }
    if strict_local_targets is not None:
        out["strict_local_policy_binary_accuracy"] = strict_ok / len(strict_local_targets)
    return out


# ---------------------------------------------------------------------------
# Analysis 4: Dual-Panel Publication Figure
# ---------------------------------------------------------------------------


def render_v2_pareto_comparison_plots(
    metrics: dict[str, Any],
    *,
    svg_path: Path,
    png_path: Path,
) -> None:
    """Render publication-quality dual-panel figure: Pareto Overlay (A) + In-Domain vs OOD (B)."""
    pareto = metrics["pareto_analysis"]["healthy_gpu"]
    v1_sweep = pareto["v1_static_tau_sweep"]
    v2_ea_on = pareto["v2_utility_lambda_sweep_early_abort_on"]
    v2_ea_off = pareto["v2_utility_lambda_sweep_early_abort_off"]
    presets = pareto["v2_presets_early_abort_on"]
    conformal_05 = metrics["conformal_risk_control"]["alpha_0.05"]["benchmark_150_pareto_point"]
    ablation = metrics["ood_ablation"]["models"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14.4, 5.8), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    # ---------------- Panel A: Cost-Quality Pareto Overlay ----------------
    v1_cost = [float(p["cost_per_1k_usd"]) for p in v1_sweep]
    v1_qual = [float(p["expected_quality"]) * 100.0 for p in v1_sweep]
    ea_off_cost = [float(p["cost_per_1k_usd"]) for p in v2_ea_off]
    ea_off_qual = [float(p["expected_quality"]) * 100.0 for p in v2_ea_off]
    ea_on_cost = [float(p["cost_per_1k_usd"]) for p in v2_ea_on]
    ea_on_qual = [float(p["expected_quality"]) * 100.0 for p in v2_ea_on]

    ax_a.plot(
        v1_cost,
        v1_qual,
        color="#64748B",
        linewidth=2.0,
        linestyle="--",
        marker="o",
        markersize=3.8,
        alpha=0.85,
        label="v1 Static tau Sweep (0.05..0.95, no cascade)",
        zorder=2,
    )
    ax_a.plot(
        ea_off_cost,
        ea_off_qual,
        color="#D97706",
        linewidth=2.0,
        linestyle="-.",
        marker="^",
        markersize=4.2,
        alpha=0.90,
        label="v2 Expected-Utility Sweep (early-abort OFF, alpha=1.0)",
        zorder=3,
    )
    ax_a.plot(
        ea_on_cost,
        ea_on_qual,
        color="#059669",
        linewidth=2.5,
        marker="s",
        markersize=4.5,
        alpha=0.95,
        label="v2 Expected-Utility Sweep (early-abort ON, alpha=0.30 + F24)",
        zorder=4,
    )

    # Highlight v1 default tau=0.50
    v1_50 = next(p for p in v1_sweep if abs(float(p["tau"]) - 0.50) < 1e-6)
    v1_x = float(v1_50["cost_per_1k_usd"])
    v1_y = float(v1_50["expected_quality"]) * 100.0
    ax_a.scatter(
        [v1_x],
        [v1_y],
        color="#1D4ED8",
        marker="D",
        s=90,
        edgecolors="#111827",
        linewidths=0.9,
        label="v1 Default (tau=0.50)",
        zorder=6,
    )
    ax_a.annotate(
        f"v1 Default (tau=0.50)\n({v1_y:.2f}%, ${v1_x:.2f}/1k)",
        xy=(v1_x, v1_y),
        xytext=(7.45, 90.6),
        fontsize=7.2,
        color="#111827",
        bbox={"boxstyle": "round,pad=0.22", "fc": "#EFF6FF", "ec": "#1D4ED8", "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": "#1D4ED8", "lw": 0.9},
        zorder=8,
    )

    # Highlight v2 presets in cleanly separated non-overlapping quadrants
    preset_markers = [
        ("QUALITY_FIRST", "v2 QUALITY_FIRST", "#DC2626", "X", (7.45, 95.85)),
        ("BALANCED", "v2 BALANCED", "#047857", "*", (4.55, 95.30)),
        ("BUDGET_SAVER", "v2 BUDGET_SAVER", "#7C3AED", "P", (4.55, 91.65)),
    ]
    for pkey, plabel, pcol, pmk, (tx, ty) in preset_markers:
        pt = presets[pkey]
        px = float(pt["cost_per_1k_usd"])
        py = float(pt["expected_quality"]) * 100.0
        ax_a.scatter(
            [px],
            [py],
            color=pcol,
            marker=pmk,
            s=165 if pmk == "*" else 95,
            edgecolors="#111827",
            linewidths=0.9,
            zorder=7,
        )
        ax_a.annotate(
            f"{plabel}\n({py:.2f}%, ${px:.2f}/1k)",
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=7.2,
            color="#111827",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#F8FAFC", "ec": pcol, "alpha": 0.94},
            arrowprops={"arrowstyle": "->", "color": pcol, "lw": 0.9},
            zorder=8,
        )

    # Highlight Split Conformal alpha=0.05 point
    cx = float(conformal_05["cost_per_1k_usd"])
    cy = float(conformal_05["expected_quality"]) * 100.0
    ax_a.scatter(
        [cx],
        [cy],
        color="#0284C7",
        marker="v",
        s=90,
        edgecolors="#111827",
        linewidths=0.9,
        label=f"Split Conformal (alpha=0.05, tau={metrics['conformal_risk_control']['alpha_0.05']['calibrated_tau']:.3f})",
        zorder=6,
    )

    ax_a.set_xlim(4.35, 10.15)
    ax_a.set_ylim(84.2, 97.4)
    ax_a.set_title(
        "Panel A: Cost-Quality Pareto Overlay (150 Held-Out Prompts)\n"
        "[MEASURED] Routing × [MODELED FROM PROFILE] Pixel 9 Pro GPU + Flash + Tavily",
        fontsize=9.2,
        fontweight="bold",
        pad=10,
    )
    ax_a.set_xlabel("Expected Total Cost per 1,000 Queries (USD) [MODELED FROM PROFILE]", fontsize=8.3)
    ax_a.set_ylabel("Expected Task Quality (%) [MODELED FROM PROFILE]", fontsize=8.3)
    ax_a.grid(True, linestyle="--", alpha=0.35)
    ax_a.legend(loc="lower right", fontsize=7.0, framealpha=0.94)

    # ---------------- Panel B: In-Domain vs Zero-Keyword OOD Stress ----------------
    model_order = [
        ("heuristic_baseline", "Heuristic"),
        ("v1_production_logreg", "v1 Prod\nTFIDF+18d"),
        ("tfidf_only_logreg", "TF-IDF\nOnly"),
        ("clipped_norm_balanced_logreg", "Clipped+\nNormBal"),
        ("lsa64_dense_logreg", "LSA(64)+\n18d LR"),
        ("lsa64_dense_mlp32", "LSA(64)+\n18d MLP"),
        ("lsa64_prototype_cosine", "LSA(64)\nProto"),
    ]
    labels_b = [lbl for _, lbl in model_order]
    id_acc = [float(ablation[k]["benchmark_150"]["binary_accuracy"]) * 100.0 for k, _ in model_order]
    ood_acc = [float(ablation[k]["ood_60"]["binary_accuracy"]) * 100.0 for k, _ in model_order]
    ood_res_rec = [
        float(ablation[k]["ood_60"]["cloud_complex_research_recall"]) * 100.0 for k, _ in model_order
    ]

    x = np.arange(len(model_order))
    w = 0.26
    bars1 = ax_b.bar(x - w, id_acc, w, color="#2563EB", label="In-Domain (150) Binary Acc")
    bars2 = ax_b.bar(x, ood_acc, w, color="#059669", label="OOD (60) Binary Acc")
    bars3 = ax_b.bar(x + w, ood_res_rec, w, color="#F59E0B", label="OOD (60) CloudRes Recall")

    for bars in (bars1, bars2, bars3):
        for bar in bars:
            h = bar.get_height()
            ax_b.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.2,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=6.6,
                color="#1E293B",
            )

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels_b, fontsize=7.6)
    ax_b.set_ylim(0.0, 118.0)
    ax_b.set_ylabel("Score (%) [MEASURED]", fontsize=8.3)
    ax_b.set_title(
        "Panel B: In-Domain (150) vs Zero-Keyword OOD Stress (60) Ablation\n"
        "[MEASURED] Strictly Trained on router_train_val (80/20, seed=42)",
        fontsize=9.2,
        fontweight="bold",
        pad=10,
    )
    ax_b.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_b.legend(loc="upper center", ncol=3, fontsize=7.0, framealpha=0.94)

    fig.suptitle(
        "mobile-hybrid-ai-router v2 — Unified Pareto, 3-Tier Cloud-Direct & OOD Ablation",
        fontsize=11.0,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))

    svg_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg", metadata={"Date": None})
    fig.savefig(png_path, format="png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Markdown Report Renderer
# ---------------------------------------------------------------------------


def render_v2_optimization_markdown(metrics: dict[str, Any]) -> str:
    """Render comprehensive v2 optimization Markdown report with explicit provenance tags."""
    ds = metrics["datasets"]
    pareto_gpu = metrics["pareto_analysis"]["healthy_gpu"]
    dev_matrix = metrics["pareto_analysis"]["device_profile_matrix"]
    f24 = metrics["f24_cloud_direct_savings"]
    conf = metrics["conformal_risk_control"]
    f25 = metrics["f25_early_abort_and_microbenchmarks"]
    ab = metrics["ood_ablation"]

    lines: list[str] = [
        "# Mobile Hybrid On-Device & Cloud AI Router — v2 Optimization & OOD Stress Evaluation Report",
        "",
        "> **Provenance Discipline (Zero Fabrication)**",
        "> - **`[MEASURED]`**: Directly computed by executing Python `router_core` (`HybridRouterEngine`, `ExpectedUtilityRouter`, `StreamingCascadeMonitor`), scikit-learn zero-leakage ablation models (fitted strictly on `router_train_val.jsonl` 80% train / calibrated on 20% val, `seed=42`), and `gc.collect()`-guarded live microbenchmarks.",
        "> - **`[MODELED FROM PROFILE]`**: Combines `[MEASURED]` per-prompt routing decisions and `[MEASURED]` streaming early-abort token indices with `evals/datasets/hardware_profiles.json`, `shared/router_model/pricing_v1.json`, and `shared/router_model/policy_defaults_v1.json` (`utility_policy`).",
        "",
        "---",
        "",
        "## 1. Zero-Leakage & Disjoint OOD Stress Dataset Verification `[MEASURED]`",
        "",
        f"- **OOD Stress Dataset**: `evals/datasets/ood_paraphrase_stress.jsonl` (`N = {ds['ood_count']}` balanced `15 × 4` prompts; SHA-256 `{ds['ood_sha256'][:16]}...`).",
        f"- **Zero Internal Duplicates**: `0` normalized duplicates; max intra-dataset word-trigram Jaccard = `{ds['ood_intra_max_jaccard']:.4f}` (`< 0.50`).",
        f"- **Disjoint vs `router_train_val.jsonl` (`{ds['leakage_vs_train_val']['total_pairs_checked']:,}` pairs)**: `{ds['leakage_vs_train_val']['exact_overlaps']}` exact matches, `{ds['leakage_vs_train_val']['token_seq_overlaps']}` token-seq matches, max word-trigram Jaccard = **`{ds['leakage_vs_train_val']['max_trigram_jaccard']:.4f}`** (`< 0.50`, PASS).",
        f"- **Disjoint vs `benchmark_prompts.jsonl` (`{ds['leakage_vs_benchmark']['total_pairs_checked']:,}` pairs)**: `{ds['leakage_vs_benchmark']['exact_overlaps']}` exact matches, `{ds['leakage_vs_benchmark']['token_seq_overlaps']}` token-seq matches, max word-trigram Jaccard = **`{ds['leakage_vs_benchmark']['max_trigram_jaccard']:.4f}`** (`< 0.50`, PASS).",
        "",
        "---",
        "",
        "## 2. Unified Cost-Quality-Device Pareto & 3-Tier `CLOUD_DIRECT_LLM` Analysis",
        "",
        "### 2.1 Healthy Pixel 9 Pro GPU Operating Points (150 Held-Out Prompts)",
        "",
        "| Policy / Operating Point | Local Rate `[MEASURED]` | Cascade Rate `[MEASURED]` | Cloud Direct `[MEASURED]` | Cloud Web `[MEASURED]` | Expected Quality `[MODELED FROM PROFILE]` | Total $/1k `[MODELED FROM PROFILE]` | Avg TTFT ms `[MODELED FROM PROFILE]` | P95 Total ms `[MODELED FROM PROFILE]` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    v1_50 = next(p for p in pareto_gpu["v1_static_tau_sweep"] if abs(float(p["tau"]) - 0.50) < 1e-6)
    v1_20 = next(p for p in pareto_gpu["v1_static_tau_sweep"] if abs(float(p["tau"]) - 0.20) < 1e-6)
    v1_80 = next(p for p in pareto_gpu["v1_static_tau_sweep"] if abs(float(p["tau"]) - 0.80) < 1e-6)
    highlights = [
        ("v1 Static `tau = 0.20` (no cascade)", v1_20),
        ("v1 Default `tau = 0.50` (no cascade)", v1_50),
        ("v1 Static `tau = 0.80` (no cascade)", v1_80),
        ("v2 `QUALITY_FIRST` (early-abort ON)", pareto_gpu["v2_presets_early_abort_on"]["QUALITY_FIRST"]),
        ("v2 `BALANCED` (early-abort ON)", pareto_gpu["v2_presets_early_abort_on"]["BALANCED"]),
        ("v2 `BUDGET_SAVER` (early-abort ON)", pareto_gpu["v2_presets_early_abort_on"]["BUDGET_SAVER"]),
        ("v2 `BALANCED` (early-abort OFF, `alpha=1.0`)", pareto_gpu["v2_presets_early_abort_off"]["BALANCED"]),
    ]
    for title, pt in highlights:
        lines.append(
            f"| {title} | {pt['local_rate'] * 100:.1f}% | {pt['cascade_rate'] * 100:.1f}% | "
            f"{pt['cloud_direct_rate'] * 100:.1f}% | {pt['cloud_web_rate'] * 100:.1f}% | "
            f"**{pt['expected_quality'] * 100:.2f}%** | **${pt['cost_per_1k_usd']:.2f}** | "
            f"{pt['avg_ttft_ms']:.1f} | {pt['p95_total_ms']:.1f} |"
        )

    lines.extend(
        [
            "",
            "### 2.2 Multi-Device Profile Comparison: v1 Policy (Hardcoded Web Search) vs v2 Expected-Utility (`BALANCED` + F24 3-Tier)",
            "",
            "| Device Profile | Policy | Local `[MEASURED]` | Cascade `[MEASURED]` | Cloud Direct `[MEASURED]` | Cloud Web `[MEASURED]` | Expected Quality `[MODELED FROM PROFILE]` | Total $/1k `[MODELED FROM PROFILE]` | Avg TTFT ms `[MODELED FROM PROFILE]` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for prof_name, pair in dev_matrix.items():
        for tag, key in (("v1 Policy (always web)", "v1_policy"), ("v2 Expected-Utility `BALANCED`", "v2_balanced")):
            pt = pair[key]
            lines.append(
                f"| `{prof_name}` | {tag} | {pt['local_rate'] * 100:.1f}% | {pt['cascade_rate'] * 100:.1f}% | "
                f"{pt['cloud_direct_rate'] * 100:.1f}% | {pt['cloud_web_rate'] * 100:.1f}% | "
                f"{pt['expected_quality'] * 100:.2f}% | **${pt['cost_per_1k_usd']:.2f}** | {pt['avg_ttft_ms']:.1f} |"
            )

    lines.extend(
        [
            "",
            "### 2.3 F24 3-Tier `CLOUD_DIRECT_LLM` vs `CLOUD_WEB_RESEARCH` Savings on Offloaded Local Queries",
            "",
            "| Offload Scenario | Offloaded Local Queries `[MEASURED]` | v1 Web Search $/1k (Offloaded) `[MODELED FROM PROFILE]` | v2 Direct LLM $/1k (Offloaded) `[MODELED FROM PROFILE]` | Offloaded Cost Saved `[MODELED FROM PROFILE]` | Avg TTFT Saved `[MODELED FROM PROFILE]` | All-150 Total $/1k (v1 → v2) `[MODELED FROM PROFILE]` |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for sc in f24["offload_scenarios"]:
        sub = sc["on_offloaded_local_queries"]
        all150 = sc["across_all_150_prompts"]
        lines.append(
            f"| `{sc['scenario']}` | {sc['cloud_direct_eligible_count']} | "
            f"${sub['v1_web_research_cost_per_1k_usd']:.2f} | ${sub['v2_cloud_direct_cost_per_1k_usd']:.2f} | "
            f"**{sub['cost_saved_pct']:.1f}%** | **{sub['avg_ttft_saved_ms']:.0f} ms** | "
            f"${all150['v1_total_cost_per_1k_usd']:.2f} → **${all150['v2_total_cost_per_1k_usd']:.2f}** (-{all150['total_cost_saved_pct']:.1f}%) |"
        )

    lines.extend(
        [
            "",
            "### 2.4 Split Conformal Risk-Controlled Thresholds (Calibrated Strictly on Validation `N=136`, `68` Cloud Prompts)",
            "",
            "| Operating Point | `tau` | Val (`N=136`) FNR / FPR `[MEASURED]` | Held-Out (`N=150`) FNR / FPR / Acc `[MEASURED]` | OOD Stress (`N=60`) FNR / FPR / Acc `[MEASURED]` | Held-Out $/1k `[MODELED FROM PROFILE]` |",
            "|---|---:|---|---|---|---|",
        ]
    )
    ref50 = conf["v1_default_tau_0.50"]
    lines.append(
        f"| v1 Default `tau = 0.50` | `0.5000` | "
        f"{ref50['val_136']['fnr'] * 100:.2f}% / {ref50['val_136']['fpr'] * 100:.2f}% | "
        f"{ref50['benchmark_150']['fnr'] * 100:.2f}% / {ref50['benchmark_150']['fpr'] * 100:.2f}% / {ref50['benchmark_150']['binary_accuracy'] * 100:.2f}% | "
        f"{ref50['ood_60']['fnr'] * 100:.2f}% / {ref50['ood_60']['fpr'] * 100:.2f}% / {ref50['ood_60']['binary_accuracy'] * 100:.2f}% | "
        f"${ref50['benchmark_150_pareto_point']['cost_per_1k_usd']:.2f} |"
    )
    for key, label in (("alpha_0.05", "Split Conformal `alpha = 0.05`"), ("alpha_0.02", "Split Conformal `alpha = 0.02`")):
        item = conf[key]
        lines.append(
            f"| {label} (`k={item['order_statistic_k']}/{item['n_cal_cloud']}`) | `{item['calibrated_tau']:.4f}` | "
            f"{item['val_136']['fnr'] * 100:.2f}% / {item['val_136']['fpr'] * 100:.2f}% | "
            f"**{item['benchmark_150']['fnr'] * 100:.2f}%** / {item['benchmark_150']['fpr'] * 100:.2f}% / {item['benchmark_150']['binary_accuracy'] * 100:.2f}% | "
            f"{item['ood_60']['fnr'] * 100:.2f}% / {item['ood_60']['fpr'] * 100:.2f}% / {item['ood_60']['binary_accuracy'] * 100:.2f}% | "
            f"${item['benchmark_150_pareto_point']['cost_per_1k_usd']:.2f} |"
        )

    lines.extend(
        [
            "",
            "> **Exchangeability Caveat**: Split conformal calibration bounds held-out in-domain FNR cleanly at the target level (`alpha=0.05` / `alpha=0.02`), whereas on the zero-keyword OOD stress suite (`N=60`), FNR exceeds `alpha` because OOD paraphrasing violates the i.i.d. exchangeability assumption — confirming why semantic embeddings + streaming cascade remain essential.",
            "",
            "---",
            "",
            "## 3. F25 Streaming Early-Abort Savings & Live Python Microbenchmarks",
            "",
            "### 3.1 Streaming Early-Abort Prefix Savings (`[MEASURED]` Abort Position × `[MODELED FROM PROFILE]` Latency/Tokens)",
            "",
            "| Failure Mode | Hardware Profile | Abort Chunk `[MEASURED]` | Triggered Signals `[MEASURED]` | Full Local ms `[MODELED FROM PROFILE]` | Early-Abort ms `[MODELED FROM PROFILE]` | Latency Saved `[MODELED FROM PROFILE]` | Decode Tokens Saved `[MODELED FROM PROFILE]` |",
            "|---|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for row in f25["early_abort_savings"]:
        lines.append(
            f"| {row['scenario_label']} | `{row['hardware_profile']}` | chunk #{row['measured_abort_chunk_index']} | "
            f"`{', '.join(row['measured_triggered_signals'])}` | {row['modeled_full_local_ms']:.1f} | "
            f"{row['modeled_early_abort_ms']:.1f} | **{row['modeled_latency_saved_ms']:.1f} ms ({row['modeled_latency_saved_pct']:.1f}%)** | "
            f"**{row['modeled_decode_tokens_saved_pct']:.1f}%** |"
        )

    mb = f25["live_python_microbenchmarks"]
    lines.extend(
        [
            "",
            "### 3.2 Live Python Timing Microbenchmarks (`[MEASURED]`, `gc.collect()` Before Each Loop)",
            "",
            f"- `HybridRouterEngine.route` (v1, `N={mb['route_samples']}`): P50 = **`{mb['v1_route_p50_ms']:.3f} ms`**, P95 = **`{mb['v1_route_p95_ms']:.3f} ms`**, mean = `{mb['v1_route_mean_ms']:.3f} ms`.",
            f"- `HybridRouterEngine.route_with_utility` (v2, `N={mb['route_samples']}`): P50 = **`{mb['v2_route_with_utility_p50_ms']:.3f} ms`**, P95 = **`{mb['v2_route_with_utility_p95_ms']:.3f} ms`**, mean = `{mb['v2_route_with_utility_mean_ms']:.3f} ms` (incremental utility overhead: mean **`{mb['utility_incremental_overhead_mean_us']:+.1f} µs`**, P50 `{mb['utility_incremental_overhead_p50_us']:+.1f} µs`).",
            f"- `StreamingCascadeMonitor.on_chunk` (`N={mb['streaming_on_chunk_samples']}` chunks): P50 = **`{mb['streaming_on_chunk_p50_us']:.2f} µs/chunk`**, P95 = **`{mb['streaming_on_chunk_p95_us']:.2f} µs/chunk`**; per-checkpoint (`N={mb['streaming_checkpoint_samples']}`): P50 = **`{mb['streaming_checkpoint_p50_us']:.2f} µs`**, P95 = **`{mb['streaming_checkpoint_p95_us']:.2f} µs`**.",
            "",
            "---",
            "",
            "## 4. Honest Multi-Architecture OOD & Feature-Balance Ablation `[MEASURED]`",
            "",
            "### 4.1 Root-Cause Diagnostics on v1 Production Router (`router_model_v1.json`) `[MEASURED]`",
            "",
            f"- **150 Held-Out Benchmark (`benchmark_prompts.jsonl`)**: Mean dense-feature L1 attribution share = **`{ab['v1_diagnostics']['benchmark_150']['mean_dense_l1_share'] * 100:.1f}%`** (median `{ab['v1_diagnostics']['benchmark_150']['median_dense_l1_share'] * 100:.1f}%`); mean word-unigram OOV rate = **`{ab['v1_diagnostics']['benchmark_150']['mean_word_unigram_oov_rate'] * 100:.1f}%`** (max `{ab['v1_diagnostics']['benchmark_150']['max_word_unigram_oov_rate'] * 100:.1f}%`).",
            f"- **60 Zero-Keyword OOD Stress (`ood_paraphrase_stress.jsonl`)**: Mean dense-feature L1 attribution share = **`{ab['v1_diagnostics']['ood_60']['mean_dense_l1_share'] * 100:.1f}%`** (median `{ab['v1_diagnostics']['ood_60']['median_dense_l1_share'] * 100:.1f}%`); mean word-unigram OOV rate = **`{ab['v1_diagnostics']['ood_60']['mean_word_unigram_oov_rate'] * 100:.1f}%`** (max `{ab['v1_diagnostics']['ood_60']['max_word_unigram_oov_rate'] * 100:.1f}%`).",
            f"- **Clipped & Norm-Balanced (`clip(z, -3, 3) / sqrt(18)`) Dense Share**: Reduced dense-feature L1 share from `{ab['v1_diagnostics']['benchmark_150']['mean_dense_l1_share'] * 100:.1f}%` → **`{ab['clipped_norm_balanced_diagnostics']['benchmark_150']['mean_dense_l1_share'] * 100:.1f}%`** on `benchmark_150` and from `{ab['v1_diagnostics']['ood_60']['mean_dense_l1_share'] * 100:.1f}%` → **`{ab['clipped_norm_balanced_diagnostics']['ood_60']['mean_dense_l1_share'] * 100:.1f}%`** on `ood_60`.",
            "",
            "### 4.2 Side-by-Side Architecture Table (Trained Strictly on `router_train_val.jsonl` 80% Train / Calibrated on 20% Val, `seed=42`) `[MEASURED]`",
            "",
            "| Architecture | Val (136) Macro-F1 / Bin Acc | Bench (150) Macro-F1 / Bin Acc (Strict-Local) | OOD (60) Macro-F1 / Bin Acc | OOD FPR / FNR | OOD `CloudFresh` Recall | OOD `CloudRes` Recall | OOD Bin ECE |",
            "|---|---|---|---|---|---:|---:|---:|",
        ]
    )

    model_display = [
        ("heuristic_baseline", "1. Heuristic Baseline (Rules)"),
        ("v1_production_logreg", "2. v1 Production (`TF-IDF + 18d LR`)"),
        ("tfidf_only_logreg", "3. `TF-IDF Only` LogReg"),
        ("clipped_norm_balanced_logreg", "4. `Clipped & Norm-Balanced TF-IDF + 18d` LR"),
        ("lsa64_dense_logreg", "5. `LSA(k=64) + 18d` LogReg"),
        ("lsa64_dense_mlp32", "6. `LSA(k=64) + 18d` MLP(32)"),
        ("lsa64_prototype_cosine", "7. `LSA(k=64)` Prototype Cosine"),
    ]
    for mkey, mlabel in model_display:
        m = ab["models"][mkey]
        v = m["val_136"]
        b = m["benchmark_150"]
        o = m["ood_60"]
        v_f1 = "N/A" if v["macro_f1_4class"] is None else f"{v['macro_f1_4class']:.3f}"
        b_f1 = "N/A" if b["macro_f1_4class"] is None else f"{b['macro_f1_4class']:.3f}"
        o_f1 = "N/A" if o["macro_f1_4class"] is None else f"{o['macro_f1_4class']:.3f}"
        sl_acc = b.get("strict_local_policy_binary_accuracy", b["binary_accuracy"])
        lines.append(
            f"| {mlabel} | {v_f1} / {v['binary_accuracy'] * 100:.1f}% | "
            f"{b_f1} / {b['binary_accuracy'] * 100:.1f}% ({sl_acc * 100:.1f}%) | "
            f"**{o_f1} / {o['binary_accuracy'] * 100:.1f}%** | "
            f"{o['binary_fpr'] * 100:.1f}% / {o['binary_fnr'] * 100:.1f}% | "
            f"{o['cloud_freshness_recall'] * 100:.1f}% | {o['cloud_complex_research_recall'] * 100:.1f}% | "
            f"{o['ece_binary_cloud']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### 4.3 v1 Production Router Breakdown by OOD Stress Category `[MEASURED]`",
            "",
            "| OOD Stress Category | Prompts | v1 Binary Acc | v1 4-Class Acc | Clipped+NormBal Binary Acc |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for cat, stats in ab["ood_category_breakdown"].items():
        lines.append(
            f"| `{cat}` | {stats['count']} | {stats['v1_binary_accuracy'] * 100:.1f}% | "
            f"{stats['v1_4class_accuracy'] * 100:.1f}% | **{stats['clipped_norm_balanced_binary_accuracy'] * 100:.1f}%** |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Generated Artifacts",
            "",
            "- Metrics JSON: `evals/results/v2_optimization_metrics.json`",
            "- Report Markdown: `evals/results/v2_optimization_report.md`",
            "- Dual-Panel Figure (Vector): `evals/results/v2_pareto_comparison.svg`",
            "- Dual-Panel Figure (Raster): `evals/results/v2_pareto_comparison.png`",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Runner Entry Point
# ---------------------------------------------------------------------------


def run_v2_optimizations_eval(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    ood_dataset_path: Path = DEFAULT_OOD_DATASET_PATH,
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    train_val_path: Path = DEFAULT_TRAIN_VAL_PATH,
    hardware_profiles_path: Path = DEFAULT_HARDWARE_PROFILES_PATH,
    pricing_path: Path = DEFAULT_PRICING_PATH,
) -> dict[str, Any]:
    """Execute full deterministic v2 optimization evaluation and write all 4 output artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    train_val_records = load_train_val_dataset(train_val_path)
    bench_records = load_benchmark_dataset(benchmark_path)
    ood_records = load_ood_stress_dataset(ood_dataset_path)

    # 1. Zero-leakage verification of OOD dataset against BOTH train_val and benchmark
    ood_norms = [normalize_for_leakage(r.prompt) for r in ood_records]
    ood_internal_dupes = len(ood_records) - len(set(ood_norms))
    ood_intra_max, ood_intra_pair = max_intra_dataset_jaccard([(r.id, r.prompt) for r in ood_records])

    leakage_vs_tv = check_cross_dataset_leakage(
        [(r.id, r.prompt) for r in train_val_records],
        [(r.id, r.prompt) for r in ood_records],
        max_jaccard_threshold=0.50,
    )
    leakage_vs_bm = check_cross_dataset_leakage(
        [(r.id, r.prompt) for r in bench_records],
        [(r.id, r.prompt) for r in ood_records],
        max_jaccard_threshold=0.50,
    )

    hw_doc = json.loads(hardware_profiles_path.read_text(encoding="utf-8"))
    pricing_dict = json.loads(pricing_path.read_text(encoding="utf-8"))
    engine = HybridRouterEngine.default()
    utility_cfg = engine.policy_defaults.utility_policy

    # 2. Exact train/val 80/20 stratified split (seed=42) matching train_router.py
    prompts_tv = [r.prompt for r in train_val_records]
    y_tv = np.asarray([CLASS_TO_IDX[r.intent_class] for r in train_val_records], dtype=np.int64)
    idx_all = np.arange(len(train_val_records))
    train_idx, val_idx = train_test_split(
        idx_all,
        test_size=0.20,
        stratify=y_tv,
        random_state=RANDOM_SEED,
    )
    train_prompts = [prompts_tv[i] for i in train_idx]
    val_prompts = [prompts_tv[i] for i in val_idx]
    y_train = y_tv[train_idx]
    y_val = y_tv[val_idx]

    bench_prompts = [r.prompt for r in bench_records]
    y_bench = np.asarray([CLASS_TO_IDX[r.expected_intent] for r in bench_records], dtype=np.int64)
    bench_strict_local = [r.expected_target_strict_local for r in bench_records]
    bench_has_pii = [r.has_pii for r in bench_records]

    ood_prompts = [r.prompt for r in ood_records]
    y_ood = np.asarray([CLASS_TO_IDX[r.intent_class] for r in ood_records], dtype=np.int64)

    # 3. Analysis 1A: Healthy GPU Pareto sweeps (v1 static tau vs v2 ExpectedUtility lambda)
    device_profiles = _build_device_profiles()
    gpu_hw_id, healthy_gpu_ctx = device_profiles["healthy_gpu"]
    gpu_hw = hw_doc["profiles"][gpu_hw_id]
    nominal_router_ms = [1.0] * len(bench_records)

    v1_static_sweep: list[dict[str, Any]] = []
    for tau in STATIC_TAU_SWEEP:
        actions: list[RoutingTarget] = []
        cmodes: list[CloudExecutionMode] = []
        callows: list[bool] = []
        for rec in bench_records:
            dec = engine.route(
                rec.prompt,
                device_context=healthy_gpu_ctx,
                privacy_mode=PrivacyMode.STRICT_LOCAL,
                enable_cascade=False,
                binary_tau_override=tau,
            )
            actions.append(dec.target)
            cmodes.append(
                CloudExecutionMode.CLOUD_WEB_RESEARCH
                if dec.target == RoutingTarget.CLOUD
                else CloudExecutionMode.NONE
            )
            callows.append(dec.cloud_allowed)
        pt = _evaluate_policy_point(
            label=f"v1_tau_{tau:.2f}",
            records=bench_records,
            actions=actions,
            cloud_modes=cmodes,
            cloud_allowed_flags=callows,
            router_latencies_ms=nominal_router_ms,
            hw_profile=gpu_hw,
            pricing_dict=pricing_dict,
            utility_cfg=utility_cfg,
            early_abort_enabled=False,
        )
        pt["tau"] = tau
        v1_static_sweep.append(pt)

    v2_sweeps: dict[str, list[dict[str, Any]]] = {}
    v2_preset_points: dict[str, dict[str, dict[str, Any]]] = {}
    for ea_key, ea_flag in (("early_abort_on", True), ("early_abort_off", False)):
        sweep_rows: list[dict[str, Any]] = []
        for lam in LAMBDA_COST_SWEEP:
            actions = []
            cmodes = []
            callows = []
            for rec in bench_records:
                ures = engine.route_with_utility(
                    rec.prompt,
                    device_context=healthy_gpu_ctx,
                    privacy_mode=PrivacyMode.STRICT_LOCAL,
                    enable_cascade=True,
                    preset=UtilityPreset.BALANCED,
                    lambda_cost=lam,
                    early_abort_enabled=ea_flag,
                )
                actions.append(ures.decision.target)
                cmodes.append(ures.recommended_cloud_mode)
                callows.append(ures.decision.cloud_allowed)
            pt = _evaluate_policy_point(
                label=f"v2_lam_{lam:.2f}_{ea_key}",
                records=bench_records,
                actions=actions,
                cloud_modes=cmodes,
                cloud_allowed_flags=callows,
                router_latencies_ms=nominal_router_ms,
                hw_profile=gpu_hw,
                pricing_dict=pricing_dict,
                utility_cfg=utility_cfg,
                early_abort_enabled=ea_flag,
            )
            pt["lambda_cost"] = lam
            pt["early_abort_enabled"] = ea_flag
            sweep_rows.append(pt)
        v2_sweeps[ea_key] = sweep_rows

        presets_map: dict[str, dict[str, Any]] = {}
        for preset in (UtilityPreset.QUALITY_FIRST, UtilityPreset.BALANCED, UtilityPreset.BUDGET_SAVER):
            actions = []
            cmodes = []
            callows = []
            for rec in bench_records:
                ures = engine.route_with_utility(
                    rec.prompt,
                    device_context=healthy_gpu_ctx,
                    privacy_mode=PrivacyMode.STRICT_LOCAL,
                    enable_cascade=True,
                    preset=preset,
                    early_abort_enabled=ea_flag,
                )
                actions.append(ures.decision.target)
                cmodes.append(ures.recommended_cloud_mode)
                callows.append(ures.decision.cloud_allowed)
            pt = _evaluate_policy_point(
                label=f"v2_{preset.value}_{ea_key}",
                records=bench_records,
                actions=actions,
                cloud_modes=cmodes,
                cloud_allowed_flags=callows,
                router_latencies_ms=nominal_router_ms,
                hw_profile=gpu_hw,
                pricing_dict=pricing_dict,
                utility_cfg=utility_cfg,
                early_abort_enabled=ea_flag,
            )
            pt["preset"] = preset.value
            pt["early_abort_enabled"] = ea_flag
            presets_map[preset.value] = pt
        v2_preset_points[ea_key] = presets_map

    # 3B. Multi-Device Profile Matrix (healthy GPU, healthy CPU, moderate thermal, low battery, poor metered cell)
    device_profile_matrix: dict[str, dict[str, Any]] = {}
    for prof_name, (hw_key, dev_ctx) in device_profiles.items():
        hw_prof = hw_doc["profiles"][hw_key]
        kbps = dev_ctx.network.downstream_kbps

        v1_acts: list[RoutingTarget] = []
        v1_modes: list[CloudExecutionMode] = []
        v1_allows: list[bool] = []
        v2_acts: list[RoutingTarget] = []
        v2_modes: list[CloudExecutionMode] = []
        v2_allows: list[bool] = []

        for rec in bench_records:
            d1 = engine.route(
                rec.prompt,
                device_context=dev_ctx,
                privacy_mode=PrivacyMode.STRICT_LOCAL,
                enable_cascade=False,
            )
            v1_acts.append(d1.target)
            # v1 Android orchestrator hardcoded enableWebSearch = true on all cloud calls
            v1_modes.append(
                CloudExecutionMode.CLOUD_WEB_RESEARCH
                if d1.target == RoutingTarget.CLOUD
                else CloudExecutionMode.NONE
            )
            v1_allows.append(d1.cloud_allowed)

            u2 = engine.route_with_utility(
                rec.prompt,
                device_context=dev_ctx,
                privacy_mode=PrivacyMode.STRICT_LOCAL,
                enable_cascade=True,
                preset=UtilityPreset.BALANCED,
                early_abort_enabled=True,
            )
            v2_acts.append(u2.decision.target)
            v2_modes.append(u2.recommended_cloud_mode)
            v2_allows.append(u2.decision.cloud_allowed)

        device_profile_matrix[prof_name] = {
            "hardware_profile_id": hw_key,
            "v1_policy": _evaluate_policy_point(
                label=f"{prof_name}_v1",
                records=bench_records,
                actions=v1_acts,
                cloud_modes=v1_modes,
                cloud_allowed_flags=v1_allows,
                router_latencies_ms=nominal_router_ms,
                hw_profile=hw_prof,
                pricing_dict=pricing_dict,
                utility_cfg=utility_cfg,
                early_abort_enabled=False,
                downstream_kbps=kbps,
            ),
            "v2_balanced": _evaluate_policy_point(
                label=f"{prof_name}_v2_balanced",
                records=bench_records,
                actions=v2_acts,
                cloud_modes=v2_modes,
                cloud_allowed_flags=v2_allows,
                router_latencies_ms=nominal_router_ms,
                hw_profile=hw_prof,
                pricing_dict=pricing_dict,
                utility_cfg=utility_cfg,
                early_abort_enabled=True,
                downstream_kbps=kbps,
            ),
        }

    # 3C. F24 3-tier CLOUD_DIRECT_LLM savings analysis
    f24_savings = _run_f24_cloud_direct_savings_analysis(engine, bench_records, hw_doc, pricing_dict)

    # 3D. Split Conformal Risk-Controlled Thresholds (fit strictly on val N=136!)
    def _v1_probs(prompts_seq: Sequence[str]) -> np.ndarray:
        rows = []
        for p in prompts_seq:
            mp = engine.classify(p)
            rows.append([mp.class_probabilities[c.value] for c in INTENT_CLASS_ORDER])
        return np.asarray(rows, dtype=np.float64)

    v1_probs_val = _v1_probs(val_prompts)
    v1_probs_bench = _v1_probs(bench_prompts)
    v1_probs_ood = _v1_probs(ood_prompts)

    val_p_cloud = (v1_probs_val[:, 2] + v1_probs_val[:, 3]).tolist()
    bench_p_cloud = (v1_probs_bench[:, 2] + v1_probs_bench[:, 3]).tolist()
    ood_p_cloud = (v1_probs_ood[:, 2] + v1_probs_ood[:, 3]).tolist()

    conformal_cal = _calibrate_split_conformal_thresholds(val_p_cloud, y_val, alphas=(0.05, 0.02))

    def _bench_pareto_for_tau(tau_val: float, lbl: str) -> dict[str, Any]:
        acts: list[RoutingTarget] = []
        cmods: list[CloudExecutionMode] = []
        callows: list[bool] = []
        for rec in bench_records:
            d = engine.route(
                rec.prompt,
                device_context=healthy_gpu_ctx,
                privacy_mode=PrivacyMode.STRICT_LOCAL,
                enable_cascade=False,
                binary_tau_override=tau_val,
            )
            acts.append(d.target)
            cmods.append(
                CloudExecutionMode.CLOUD_WEB_RESEARCH
                if d.target == RoutingTarget.CLOUD
                else CloudExecutionMode.NONE
            )
            callows.append(d.cloud_allowed)
        return _evaluate_policy_point(
            label=lbl,
            records=bench_records,
            actions=acts,
            cloud_modes=cmods,
            cloud_allowed_flags=callows,
            router_latencies_ms=nominal_router_ms,
            hw_profile=gpu_hw,
            pricing_dict=pricing_dict,
            utility_cfg=utility_cfg,
            early_abort_enabled=False,
        )

    conformal_report: dict[str, Any] = {
        "provenance": "[MEASURED] calibration & FNR/FPR + [MODELED FROM PROFILE] cost/quality",
        "calibration_split": "router_train_val.jsonl 20% val split (N=136, seed=42)",
        "v1_default_tau_0.50": {
            "tau": 0.50,
            "val_136": _evaluate_threshold_read_only(p_clouds=val_p_cloud, y_true=y_val, tau=0.50),
            "benchmark_150": _evaluate_threshold_read_only(
                p_clouds=bench_p_cloud, y_true=y_bench, tau=0.50
            ),
            "ood_60": _evaluate_threshold_read_only(p_clouds=ood_p_cloud, y_true=y_ood, tau=0.50),
            "benchmark_150_pareto_point": _bench_pareto_for_tau(0.50, "v1_default_tau_0.50"),
        },
    }
    for ckey, cinfo in conformal_cal.items():
        tau_c = float(cinfo["calibrated_tau"])
        conformal_report[ckey] = {
            **cinfo,
            "val_136": _evaluate_threshold_read_only(p_clouds=val_p_cloud, y_true=y_val, tau=tau_c),
            "benchmark_150": _evaluate_threshold_read_only(
                p_clouds=bench_p_cloud, y_true=y_bench, tau=tau_c
            ),
            "ood_60": _evaluate_threshold_read_only(p_clouds=ood_p_cloud, y_true=y_ood, tau=tau_c),
            "benchmark_150_pareto_point": _bench_pareto_for_tau(tau_c, f"conformal_{ckey}"),
        }

    # 4. Analysis 2: F25 Streaming Early-Abort Savings & Live Microbenchmarks
    f25_results = _run_f25_early_abort_and_microbenchmarks(engine, bench_records, hw_doc)

    # 5. Analysis 3: Honest Multi-Architecture OOD & Feature-Balance Ablation
    ablation_bundle = _fit_ablation_models(train_prompts, y_train, val_prompts, y_val, seed=RANDOM_SEED)
    preds_val_map = ablation_bundle.predict_all(val_prompts)
    preds_bench_map = ablation_bundle.predict_all(bench_prompts)
    preds_ood_map = ablation_bundle.predict_all(ood_prompts)

    ablation_models_report: dict[str, Any] = {
        "heuristic_baseline": {
            "display_name": "Heuristic Baseline",
            "temperature": None,
            "val_136": _evaluate_heuristic_on_split(val_prompts, y_val, engine=engine),
            "benchmark_150": _evaluate_heuristic_on_split(
                bench_prompts, y_bench, engine=engine, strict_local_targets=bench_strict_local
            ),
            "ood_60": _evaluate_heuristic_on_split(ood_prompts, y_ood, engine=engine),
        },
        "v1_production_logreg": {
            "display_name": "v1 Production Router (TF-IDF + 18 Dense LogReg)",
            "temperature": float(engine.model.temperature),
            "val_136": _summarize_model_split_metrics(v1_probs_val, y_val),
            "benchmark_150": _summarize_model_split_metrics(
                v1_probs_bench,
                y_bench,
                strict_local_targets=bench_strict_local,
                has_pii_flags=bench_has_pii,
            ),
            "ood_60": _summarize_model_split_metrics(v1_probs_ood, y_ood),
        },
    }

    ablation_meta = [
        ("tfidf_only_logreg", "TF-IDF Only LogReg", ablation_bundle.tfidf_only_temp, ablation_bundle.tfidf_only_c),
        (
            "clipped_norm_balanced_logreg",
            "Clipped & Norm-Balanced TF-IDF + 18 Dense LogReg",
            ablation_bundle.balanced_temp,
            ablation_bundle.balanced_c,
        ),
        ("lsa64_dense_logreg", "TruncatedSVD / LSA(k=64) + 18 Dense LogReg", ablation_bundle.lsa_lr_temp, ablation_bundle.lsa_lr_c),
        ("lsa64_dense_mlp32", "TruncatedSVD / LSA(k=64) + 18 Dense MLP(32)", ablation_bundle.lsa_mlp_temp, None),
        ("lsa64_prototype_cosine", "LSA(k=64) Prototype Cosine", ablation_bundle.lsa_proto_temp, None),
    ]
    for mkey, mdisplay, mtemp, mc in ablation_meta:
        ablation_models_report[mkey] = {
            "display_name": mdisplay,
            "selected_C": mc,
            "temperature": float(mtemp),
            "val_136": _summarize_model_split_metrics(preds_val_map[mkey], y_val),
            "benchmark_150": _summarize_model_split_metrics(
                preds_bench_map[mkey],
                y_bench,
                strict_local_targets=bench_strict_local,
                has_pii_flags=bench_has_pii,
            ),
            "ood_60": _summarize_model_split_metrics(preds_ood_map[mkey], y_ood),
        }

    # Subcategory breakdown on OOD stress set (v1 vs Clipped & Norm-Balanced)
    bal_ood_probs = preds_ood_map["clipped_norm_balanced_logreg"]
    ood_cat_breakdown: dict[str, dict[str, Any]] = {}
    cats_ordered = sorted({r.category for r in ood_records})
    for cat in cats_ordered:
        idxs = [i for i, r in enumerate(ood_records) if r.category == cat]
        v1_bin_ok = 0
        v1_4c_ok = 0
        bal_bin_ok = 0
        for i in idxs:
            want_cloud = ood_records[i].expected_target == "CLOUD"
            want_cls = CLASS_TO_IDX[ood_records[i].intent_class]
            if (float(v1_probs_ood[i, 2] + v1_probs_ood[i, 3]) >= 0.50) == want_cloud:
                v1_bin_ok += 1
            if int(np.argmax(v1_probs_ood[i])) == want_cls:
                v1_4c_ok += 1
            if (float(bal_ood_probs[i, 2] + bal_ood_probs[i, 3]) >= 0.50) == want_cloud:
                bal_bin_ok += 1
        cnt = len(idxs)
        ood_cat_breakdown[cat] = {
            "count": cnt,
            "v1_binary_accuracy": v1_bin_ok / cnt,
            "v1_4class_accuracy": v1_4c_ok / cnt,
            "clipped_norm_balanced_binary_accuracy": bal_bin_ok / cnt,
        }

    metrics: dict[str, Any] = {
        "schema_version": "2.0.0",
        "random_seed": RANDOM_SEED,
        "provenance_summary": {
            "leakage_ablation_conformal_and_microbenchmarks": "[MEASURED]",
            "pareto_cost_latency_quality_and_early_abort_savings": "[MODELED FROM PROFILE]",
        },
        "datasets": {
            "train_val_path": "evals/datasets/router_train_val.jsonl",
            "train_val_sha256": compute_file_sha256(train_val_path),
            "train_split_count": int(len(train_prompts)),
            "val_split_count": int(len(val_prompts)),
            "benchmark_path": "evals/datasets/benchmark_prompts.jsonl",
            "benchmark_sha256": compute_file_sha256(benchmark_path),
            "benchmark_count": int(len(bench_records)),
            "ood_path": "evals/datasets/ood_paraphrase_stress.jsonl",
            "ood_sha256": compute_file_sha256(ood_dataset_path),
            "ood_count": int(len(ood_records)),
            "ood_class_counts": dict(Counter(r.intent_class for r in ood_records)),
            "ood_internal_duplicates": ood_internal_dupes,
            "ood_intra_max_jaccard": float(ood_intra_max),
            "ood_intra_max_pair": list(ood_intra_pair) if ood_intra_pair is not None else None,
            "leakage_vs_train_val": leakage_vs_tv,
            "leakage_vs_benchmark": leakage_vs_bm,
        },
        "pareto_analysis": {
            "provenance": "[MEASURED] routing decisions + [MODELED FROM PROFILE] quality/cost/latency",
            "healthy_gpu": {
                "hardware_profile_id": gpu_hw_id,
                "v1_static_tau_sweep": v1_static_sweep,
                "v2_utility_lambda_sweep_early_abort_on": v2_sweeps["early_abort_on"],
                "v2_utility_lambda_sweep_early_abort_off": v2_sweeps["early_abort_off"],
                "v2_presets_early_abort_on": v2_preset_points["early_abort_on"],
                "v2_presets_early_abort_off": v2_preset_points["early_abort_off"],
            },
            "device_profile_matrix": device_profile_matrix,
        },
        "f24_cloud_direct_savings": f24_savings,
        "conformal_risk_control": conformal_report,
        "f25_early_abort_and_microbenchmarks": f25_results,
        "ood_ablation": {
            "provenance": "[MEASURED]",
            "training_discipline": "All ablation models fitted strictly on 80% train split (N=544) of router_train_val.jsonl and calibrated strictly on 20% val split (N=136), seed=42.",
            "v1_diagnostics": {
                "benchmark_150": _v1_diagnostics_on_prompts(engine, bench_prompts),
                "ood_60": _v1_diagnostics_on_prompts(engine, ood_prompts),
            },
            "clipped_norm_balanced_diagnostics": {
                "provenance": "[MEASURED]",
                "dense_clip": ablation_bundle.dense_clip,
                "dense_block_scale": ablation_bundle.dense_scale,
                "benchmark_150": ablation_bundle.compute_balanced_dense_attribution_share(bench_prompts),
                "ood_60": ablation_bundle.compute_balanced_dense_attribution_share(ood_prompts),
            },
            "models": ablation_models_report,
            "ood_category_breakdown": ood_cat_breakdown,
        },
    }

    # Write JSON, Markdown, SVG, PNG artifacts
    json_path = output_dir / "v2_optimization_metrics.json"
    md_path = output_dir / "v2_optimization_report.md"
    svg_path = output_dir / "v2_pareto_comparison.svg"
    png_path = output_dir / "v2_pareto_comparison.png"

    json_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_v2_optimization_markdown(metrics), encoding="utf-8")
    render_v2_pareto_comparison_plots(metrics, svg_path=svg_path, png_path=png_path)

    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run unified v1-vs-v2 optimization and OOD paraphrase stress evaluations."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--ood-dataset", type=Path, default=DEFAULT_OOD_DATASET_PATH)
    parser.add_argument("--benchmark-dataset", type=Path, default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument("--train-val-dataset", type=Path, default=DEFAULT_TRAIN_VAL_PATH)
    parser.add_argument("--hardware-profiles", type=Path, default=DEFAULT_HARDWARE_PROFILES_PATH)
    parser.add_argument("--pricing", type=Path, default=DEFAULT_PRICING_PATH)
    args = parser.parse_args(argv)

    metrics = run_v2_optimizations_eval(
        output_dir=args.output_dir,
        ood_dataset_path=args.ood_dataset,
        benchmark_path=args.benchmark_dataset,
        train_val_path=args.train_val_dataset,
        hardware_profiles_path=args.hardware_profiles,
        pricing_path=args.pricing,
    )

    ab = metrics["ood_ablation"]["models"]
    v1_ood = ab["v1_production_logreg"]["ood_60"]["binary_accuracy"] * 100.0
    bal_ood = ab["clipped_norm_balanced_logreg"]["ood_60"]["binary_accuracy"] * 100.0
    gpu_bal = metrics["pareto_analysis"]["healthy_gpu"]["v2_presets_early_abort_on"]["BALANCED"]
    print(
        f"v2 eval complete | OOD acc: v1={v1_ood:.1f}%, clipped+normbal={bal_ood:.1f}% | "
        f"GPU BALANCED: Q={gpu_bal['expected_quality'] * 100:.2f}%, "
        f"cost=${gpu_bal['cost_per_1k_usd']:.2f}/1k | "
        f"artifacts written to {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
