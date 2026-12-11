"""Strictly proper scoring rules, calibration errors, and selective-risk evaluation.

Implements textbook-exact proper scoring rules (binary & multiclass Brier and NLL),
Expected Calibration Error (ECE), equal-mass Adaptive Calibration Error (ACE),
permutation-invariant Risk-Coverage / AURC / E-AURC / Mann-Whitney U error-detection
AUROC, high-confidence error rate, and ``gc.collect()``-guarded end-to-end
evaluation for any :class:`system_one_lab.protocol.SystemOneModel`.
"""

from __future__ import annotations

import gc
import math
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import rankdata
from sklearn.metrics import f1_score

from system_one_lab.protocol import (
    CANONICAL_CLASSES,
    CLASS_TO_IDX,
    DecisionLane,
    SystemOneDecision,
    SystemOneModel,
)


@dataclass(frozen=True)
class RiskCoverageResult:
    """Selective risk / coverage curve and summary statistics."""

    coverages: tuple[float, ...]
    selective_risks: tuple[float, ...]
    aurc: float
    oracle_aurc: float
    e_aurc: float
    acc_at_80_coverage: float
    acc_at_90_coverage: float
    coverage_at_95_acc: float
    auroc_error_detection: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "coverages": [float(c) for c in self.coverages],
            "selective_risks": [float(r) for r in self.selective_risks],
            "aurc": float(self.aurc),
            "oracle_aurc": float(self.oracle_aurc),
            "e_aurc": float(self.e_aurc),
            "acc_at_80_coverage": float(self.acc_at_80_coverage),
            "acc_at_90_coverage": float(self.acc_at_90_coverage),
            "coverage_at_95_acc": float(self.coverage_at_95_acc),
            "auroc_error_detection": (
                None
                if self.auroc_error_detection is None
                else float(self.auroc_error_detection)
            ),
        }


@dataclass(frozen=True)
class HighConfidenceErrorRate:
    """High-confidence error statistics above a confidence threshold."""

    threshold: float
    total_count: int
    wrong_count: int
    high_conf_error_count: int
    rate_of_all: float
    rate_of_wrong: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": float(self.threshold),
            "total_count": int(self.total_count),
            "wrong_count": int(self.wrong_count),
            "high_conf_error_count": int(self.high_conf_error_count),
            "rate_of_all": float(self.rate_of_all),
            "rate_of_wrong": float(self.rate_of_wrong),
        }


def binary_brier(y_true: ArrayLike, p_cloud: ArrayLike) -> float:
    """Strictly proper binary Brier score: ``mean((p_cloud - y_true)^2)``."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.asarray(p_cloud, dtype=np.float64).reshape(-1)
    if len(y) != len(p):
        raise ValueError(f"Length mismatch: y_true ({len(y)}) vs p_cloud ({len(p)})")
    if len(y) == 0:
        return 0.0
    return float(np.mean((p - y) ** 2))


def multiclass_brier(y_true_idx: ArrayLike, probs_4: ArrayLike) -> float:
    """Strictly proper multiclass Brier score: ``mean(sum_k (p_k - y_k)^2)`` in ``[0, 2]``."""
    y = np.asarray(y_true_idx, dtype=np.int64).reshape(-1)
    p = np.asarray(probs_4, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"probs_4 must be 2D (N, K), got shape {p.shape}")
    if len(y) != p.shape[0]:
        raise ValueError(f"Length mismatch: y_true_idx ({len(y)}) vs probs_4 ({p.shape[0]})")
    if len(y) == 0:
        return 0.0
    one_hot = np.zeros_like(p, dtype=np.float64)
    one_hot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def binary_nll(y_true: ArrayLike, p_cloud: ArrayLike, *, eps: float = 1e-15) -> float:
    """Strictly proper binary negative log-likelihood (log loss) in nats."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.asarray(p_cloud, dtype=np.float64).reshape(-1)
    if len(y) != len(p):
        raise ValueError(f"Length mismatch: y_true ({len(y)}) vs p_cloud ({len(p)})")
    if len(y) == 0:
        return 0.0
    p_clip = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))


def multiclass_nll(y_true_idx: ArrayLike, probs_4: ArrayLike, *, eps: float = 1e-15) -> float:
    """Strictly proper multiclass negative log-likelihood in nats."""
    y = np.asarray(y_true_idx, dtype=np.int64).reshape(-1)
    p = np.asarray(probs_4, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"probs_4 must be 2D (N, K), got shape {p.shape}")
    if len(y) != p.shape[0]:
        raise ValueError(f"Length mismatch: y_true_idx ({len(y)}) vs probs_4 ({p.shape[0]})")
    if len(y) == 0:
        return 0.0
    p_true = np.clip(p[np.arange(len(y)), y], eps, 1.0)
    return float(-np.mean(np.log(p_true)))


def _prepare_calibration_vectors(
    y_true: ArrayLike,
    probs: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract 1D ``(scores, binary_outcomes)`` for either binary (1D) or multiclass (2D) probs."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim == 1:
        y = np.asarray(y_true, dtype=np.float64).reshape(-1)
        if len(y) != len(p):
            raise ValueError(f"Length mismatch: y_true ({len(y)}) vs probs ({len(p)})")
        return np.clip(p, 0.0, 1.0), y
    if p.ndim == 2:
        y_idx = np.asarray(y_true, dtype=np.int64).reshape(-1)
        if len(y_idx) != p.shape[0]:
            raise ValueError(f"Length mismatch: y_true ({len(y_idx)}) vs probs ({p.shape[0]})")
        confidences = np.clip(np.max(p, axis=1), 0.0, 1.0)
        predictions = np.argmax(p, axis=1)
        outcomes = (predictions == y_idx).astype(np.float64)
        return confidences, outcomes
    raise ValueError(f"probs must be 1D or 2D, got ndim={p.ndim}")


def expected_calibration_error(
    y_true: ArrayLike,
    probs: ArrayLike,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE) over ``n_bins`` uniform bins on ``[0, 1]``."""
    if n_bins <= 0:
        raise ValueError(f"n_bins must be > 0, got {n_bins}")
    scores, outcomes = _prepare_calibration_vectors(y_true, probs)
    n = len(scores)
    if n == 0:
        return 0.0

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (
            (scores >= lo) & (scores <= hi)
            if b == n_bins - 1
            else (scores >= lo) & (scores < hi)
        )
        count = int(np.sum(mask))
        if count == 0:
            continue
        avg_score = float(np.mean(scores[mask]))
        avg_outcome = float(np.mean(outcomes[mask]))
        ece += (float(count) / float(n)) * abs(avg_outcome - avg_score)
    return float(ece)


def _tie_average_by_score(
    scores: np.ndarray,
    values: np.ndarray,
    *,
    descending: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Sort by ``scores`` and average ``values`` within exact score ties for permutation invariance."""
    order = np.argsort(-scores if descending else scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_vals = values[order].astype(np.float64, copy=True)

    n = len(sorted_scores)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        if j - i > 1:
            sorted_vals[i:j] = float(np.mean(sorted_vals[i:j]))
        i = j
    return sorted_scores, sorted_vals


def adaptive_calibration_error(
    y_true: ArrayLike,
    probs: ArrayLike,
    n_bins: int = 10,
) -> float:
    """Adaptive Calibration Error (ACE) over ``n_bins`` equal-mass bins."""
    if n_bins <= 0:
        raise ValueError(f"n_bins must be > 0, got {n_bins}")
    scores, outcomes = _prepare_calibration_vectors(y_true, probs)
    n = len(scores)
    if n == 0:
        return 0.0

    sorted_scores, tie_avg_outcomes = _tie_average_by_score(scores, outcomes, descending=False)
    effective_bins = min(n_bins, n)
    idx_chunks = np.array_split(np.arange(n), effective_bins)

    ace = 0.0
    for chunk in idx_chunks:
        if len(chunk) == 0:
            continue
        avg_score = float(np.mean(sorted_scores[chunk]))
        avg_outcome = float(np.mean(tie_avg_outcomes[chunk]))
        ace += (float(len(chunk)) / float(n)) * abs(avg_outcome - avg_score)
    return float(ace)


def mann_whitney_auroc(binary_labels: ArrayLike, scores: ArrayLike) -> float | None:
    """Exact Mann-Whitney U AUROC with average-rank tie handling.

    Returns ``None`` if ``binary_labels`` contains only positives or only negatives.
    """
    y = np.asarray(binary_labels, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(y) != len(s):
        raise ValueError(f"Length mismatch: binary_labels ({len(y)}) vs scores ({len(s)})")
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    if n_pos + n_neg != len(y):
        raise ValueError("binary_labels must contain only 0 and 1.")

    ranks = rankdata(s, method="average")
    pos_rank_sum = float(np.sum(ranks[y == 1]))
    u_stat = pos_rank_sum - (float(n_pos) * float(n_pos + 1) / 2.0)
    auroc = u_stat / (float(n_pos) * float(n_neg))
    return float(max(0.0, min(1.0, auroc)))


def compute_risk_coverage_curve(
    correct_flags: ArrayLike,
    confidence_scores: ArrayLike,
) -> RiskCoverageResult:
    """Compute selective Risk-Coverage curve, AURC, E-AURC, Acc@80/90%, Cov@95%Acc, and AUROC."""
    correct = np.asarray(correct_flags, dtype=np.bool_).reshape(-1)
    conf = np.asarray(confidence_scores, dtype=np.float64).reshape(-1)
    if len(correct) != len(conf):
        raise ValueError(
            f"Length mismatch: correct_flags ({len(correct)}) vs confidence_scores ({len(conf)})"
        )
    n = len(correct)
    if n == 0:
        return RiskCoverageResult(
            coverages=(),
            selective_risks=(),
            aurc=0.0,
            oracle_aurc=0.0,
            e_aurc=0.0,
            acc_at_80_coverage=0.0,
            acc_at_90_coverage=0.0,
            coverage_at_95_acc=0.0,
            auroc_error_detection=None,
        )

    errors_raw = (~correct).astype(np.float64)
    _, sorted_errors = _tie_average_by_score(conf, errors_raw, descending=True)

    ks = np.arange(1, n + 1, dtype=np.float64)
    coverages_arr = ks / float(n)
    cum_errors = np.cumsum(sorted_errors)
    risks_arr = cum_errors / ks

    aurc = float(np.mean(risks_arr))

    # Exact discrete finite-sample oracle AURC (guarantees e_aurc >= 0.0 and == 0 for ideal rank)
    n_correct = int(np.sum(correct))
    if n_correct == n:
        oracle_aurc = 0.0
    else:
        oracle_ks = np.arange(n_correct + 1, n + 1, dtype=np.float64)
        oracle_risks = (oracle_ks - float(n_correct)) / oracle_ks
        oracle_aurc = float(np.sum(oracle_risks) / float(n))
    e_aurc = max(0.0, aurc - oracle_aurc)

    k_80 = min(n, max(1, int(math.ceil(0.80 * n))))
    k_90 = min(n, max(1, int(math.ceil(0.90 * n))))
    acc_at_80 = float(1.0 - risks_arr[k_80 - 1])
    acc_at_90 = float(1.0 - risks_arr[k_90 - 1])

    accs_arr = 1.0 - risks_arr
    qualifying = np.where(accs_arr >= 0.95 - 1e-12)[0]
    cov_at_95 = float(coverages_arr[int(qualifying[-1])]) if len(qualifying) > 0 else 0.0

    # Error detection AUROC: predicting error (1 - correct) from uncertainty (-confidence)
    error_labels = (~correct).astype(np.int64)
    auroc_err = mann_whitney_auroc(error_labels, -conf)

    return RiskCoverageResult(
        coverages=tuple(float(c) for c in coverages_arr),
        selective_risks=tuple(float(r) for r in risks_arr),
        aurc=aurc,
        oracle_aurc=oracle_aurc,
        e_aurc=e_aurc,
        acc_at_80_coverage=acc_at_80,
        acc_at_90_coverage=acc_at_90,
        coverage_at_95_acc=cov_at_95,
        auroc_error_detection=auroc_err,
    )


def high_confidence_error_rate(
    correct_flags: ArrayLike,
    confidence_scores: ArrayLike,
    threshold: float = 0.80,
) -> HighConfidenceErrorRate:
    """Compute fraction of ALL prompts and fraction of WRONG prompts that err at ``conf >= threshold``."""
    correct = np.asarray(correct_flags, dtype=np.bool_).reshape(-1)
    conf = np.asarray(confidence_scores, dtype=np.float64).reshape(-1)
    if len(correct) != len(conf):
        raise ValueError(
            f"Length mismatch: correct_flags ({len(correct)}) vs confidence_scores ({len(conf)})"
        )
    total = int(len(correct))
    wrong_mask = ~correct
    wrong_count = int(np.sum(wrong_mask))
    hc_err_count = int(np.sum(wrong_mask & (conf >= threshold)))
    rate_all = float(hc_err_count) / float(total) if total > 0 else 0.0
    rate_wrong = float(hc_err_count) / float(wrong_count) if wrong_count > 0 else 0.0
    return HighConfidenceErrorRate(
        threshold=float(threshold),
        total_count=total,
        wrong_count=wrong_count,
        high_conf_error_count=hc_err_count,
        rate_of_all=rate_all,
        rate_of_wrong=rate_wrong,
    )


def _get_field(record: Any, key: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(key, default)
    return getattr(record, key, default)


def _extract_record_fields(record: Any) -> tuple[str, str, str, str | None, str | None]:
    prompt = _get_field(record, "prompt")
    if not isinstance(prompt, str):
        raise ValueError(f"Record missing string 'prompt' field: {record!r}")

    intent = _get_field(record, "intent_class")
    if intent is None:
        intent = _get_field(record, "expected_intent")
    if not isinstance(intent, str) or intent not in CLASS_TO_IDX:
        raise ValueError(f"Record missing valid canonical intent class: {intent!r}")

    binary = _get_field(record, "binary_target")
    if binary is None:
        binary = _get_field(record, "expected_target")
    if binary is None:
        binary = "CLOUD" if intent in ("CLOUD_FRESHNESS", "CLOUD_COMPLEX_RESEARCH") else "LOCAL"
    if binary not in ("LOCAL", "CLOUD"):
        raise ValueError(f"Record has invalid binary target: {binary!r}")

    ood_cat_explicit = _get_field(record, "ood_category")
    cat_generic = _get_field(record, "category")
    ood_cat = (
        str(ood_cat_explicit)
        if ood_cat_explicit is not None
        else (str(cat_generic) if cat_generic is not None else None)
    )
    bucket_raw = _get_field(record, "bucket")
    bucket = str(bucket_raw) if bucket_raw is not None else None
    return prompt, intent, str(binary), ood_cat, bucket


def evaluate_system_one_model(
    model: SystemOneModel,
    records: Sequence[Any],
    *,
    high_conf_threshold: float = 0.80,
    n_bins: int = 10,
    latency_warmup: int = 1,
    include_category_breakdown: bool | None = None,
) -> dict[str, Any]:
    """Evaluate a :class:`SystemOneModel` on a labeled dataset with ``[MEASURED]`` provenance.

    Accepts dict records or dataclass records containing ``prompt``, ``intent_class`` /
    ``expected_intent``, optional ``binary_target`` / ``expected_target``, and optional
    ``ood_category`` / ``category`` / ``bucket``.
    """
    parsed = [_extract_record_fields(rec) for rec in records]
    n = len(parsed)
    prompts = [p[0] for p in parsed]
    y_class_idx = np.asarray([CLASS_TO_IDX[p[1]] for p in parsed], dtype=np.int64)
    y_binary = np.asarray([1 if p[2] == "CLOUD" else 0 for p in parsed], dtype=np.int64)
    ood_cats = [p[3] for p in parsed]
    buckets = [p[4] for p in parsed]

    # Warmup outside timed loop
    if n > 0 and latency_warmup > 0:
        for _ in range(latency_warmup):
            for prompt in prompts[: min(5, n)]:
                model.decide(prompt)

    # gc.collect()-guarded latency measurement
    gc.collect()
    decisions: list[SystemOneDecision] = []
    latencies_ms: list[float] = []
    for prompt in prompts:
        t0 = time.perf_counter()
        dec = model.decide(prompt)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        decisions.append(dec)
        latencies_ms.append(elapsed_ms)

    probs_4 = np.asarray([d.class_probabilities for d in decisions], dtype=np.float64)
    if n == 0:
        probs_4 = np.zeros((0, 4), dtype=np.float64)
    p_cloud = np.asarray([d.p_cloud for d in decisions], dtype=np.float64)
    pred_class_idx = np.asarray(
        [CLASS_TO_IDX[d.predicted_class] for d in decisions], dtype=np.int64
    )
    pred_binary = (p_cloud >= 0.5).astype(np.int64)
    confidences = np.asarray([d.confidence for d in decisions], dtype=np.float64)
    aleatoric = np.asarray([d.aleatoric_uncertainty for d in decisions], dtype=np.float64)
    epistemic = np.asarray([d.epistemic_uncertainty for d in decisions], dtype=np.float64)
    ood_dists = np.asarray([d.ood_distance for d in decisions], dtype=np.float64)
    lanes = [d.lane for d in decisions]

    correct_4class = pred_class_idx == y_class_idx
    correct_binary = pred_binary == y_binary

    acc_4class = float(np.mean(correct_4class)) if n > 0 else 0.0
    acc_binary = float(np.mean(correct_binary)) if n > 0 else 0.0
    macro_f1_4class = (
        float(f1_score(y_class_idx, pred_class_idx, labels=[0, 1, 2, 3], average="macro", zero_division=0))
        if n > 0
        else 0.0
    )
    binary_f1_cloud = (
        float(f1_score(y_binary, pred_binary, pos_label=1, zero_division=0)) if n > 0 else 0.0
    )

    rc_binary = compute_risk_coverage_curve(correct_binary, confidences)
    rc_4class = compute_risk_coverage_curve(correct_4class, confidences)
    hc_err_binary = high_confidence_error_rate(
        correct_binary, confidences, threshold=high_conf_threshold
    )
    hc_err_4class = high_confidence_error_rate(
        correct_4class, confidences, threshold=high_conf_threshold
    )

    # 3-lane distribution and per-lane accuracy
    lane_counts: dict[str, int] = {lane.value: 0 for lane in DecisionLane}
    lane_indices: dict[str, list[int]] = {lane.value: [] for lane in DecisionLane}
    for idx, lane in enumerate(lanes):
        lane_counts[lane.value] += 1
        lane_indices[lane.value].append(idx)

    lane_rates = {
        k: (float(v) / float(n) if n > 0 else 0.0) for k, v in lane_counts.items()
    }

    def _lane_acc(lane_name: str, correct_arr: np.ndarray) -> float | None:
        idxs = lane_indices[lane_name]
        if not idxs:
            return None
        return float(np.mean(correct_arr[idxs]))

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    latency_p50_ms = float(np.percentile(lat_arr, 50)) if n > 0 else 0.0
    latency_p95_ms = float(np.percentile(lat_arr, 95)) if n > 0 else 0.0
    latency_mean_ms = float(np.mean(lat_arr)) if n > 0 else 0.0
    latency_max_ms = float(np.max(lat_arr)) if n > 0 else 0.0

    # Determine whether to emit per_ood_category breakdown
    has_explicit_ood_key = any(_get_field(r, "ood_category") is not None for r in records)
    non_null_cats = [c for c in ood_cats if c is not None]
    unique_cats = set(non_null_cats)
    if include_category_breakdown is None:
        emit_ood_breakdown = bool(non_null_cats) and (
            has_explicit_ood_key or (len(unique_cats) <= max(25, n // 3))
        )
    else:
        emit_ood_breakdown = bool(include_category_breakdown and non_null_cats)

    per_ood_category: dict[str, dict[str, Any]] | None = None
    if emit_ood_breakdown:
        cat_groups: dict[str, list[int]] = defaultdict(list)
        for idx, cat in enumerate(ood_cats):
            if cat is not None:
                cat_groups[cat].append(idx)
        per_ood_category = {}
        for cat in sorted(cat_groups):
            idxs = cat_groups[cat]
            cat_corr_bin = correct_binary[idxs]
            cat_corr_4 = correct_4class[idxs]
            cat_conf = confidences[idxs]
            cat_hc = high_confidence_error_rate(
                cat_corr_bin, cat_conf, threshold=high_conf_threshold
            )
            cat_lanes = {lane.value: 0 for lane in DecisionLane}
            for i in idxs:
                cat_lanes[lanes[i].value] += 1
            per_ood_category[cat] = {
                "count": len(idxs),
                "binary_accuracy": float(np.mean(cat_corr_bin)),
                "accuracy_4class": float(np.mean(cat_corr_4)),
                "binary_brier": binary_brier(y_binary[idxs], p_cloud[idxs]),
                "multiclass_brier": multiclass_brier(y_class_idx[idxs], probs_4[idxs]),
                "high_conf_error_rate_all": cat_hc.rate_of_all,
                "high_conf_error_rate_wrong": cat_hc.rate_of_wrong,
                "mean_confidence": float(np.mean(cat_conf)),
                "mean_epistemic_uncertainty": float(np.mean(epistemic[idxs])),
                "mean_ood_distance": float(np.mean(ood_dists[idxs])),
                "lane_counts": cat_lanes,
            }

    per_bucket: dict[str, dict[str, Any]] | None = None
    non_null_buckets = [b for b in buckets if b is not None]
    if non_null_buckets:
        b_groups: dict[str, list[int]] = defaultdict(list)
        for idx, b in enumerate(buckets):
            if b is not None:
                b_groups[b].append(idx)
        per_bucket = {}
        for b_name in sorted(b_groups):
            idxs = b_groups[b_name]
            per_bucket[b_name] = {
                "count": len(idxs),
                "binary_accuracy": float(np.mean(correct_binary[idxs])),
                "accuracy_4class": float(np.mean(correct_4class[idxs])),
                "binary_brier": binary_brier(y_binary[idxs], p_cloud[idxs]),
            }

    auroc_epistemic = mann_whitney_auroc((~correct_binary).astype(np.int64), epistemic)

    result: dict[str, Any] = {
        "provenance": "[MEASURED]",
        "model_id": model.model_id,
        "family": model.family,
        "description": model.description,
        "n_samples": n,
        "canonical_classes": list(CANONICAL_CLASSES),
        # 4-class accuracy & strictly proper scoring rules
        "accuracy_4class": acc_4class,
        "macro_f1_4class": macro_f1_4class,
        "multiclass_brier": multiclass_brier(y_class_idx, probs_4),
        "multiclass_nll": multiclass_nll(y_class_idx, probs_4),
        "multiclass_ece": expected_calibration_error(y_class_idx, probs_4, n_bins=n_bins),
        "multiclass_ace": adaptive_calibration_error(y_class_idx, probs_4, n_bins=n_bins),
        # Binary LOCAL vs CLOUD accuracy & strictly proper scoring rules
        "binary_accuracy": acc_binary,
        "binary_f1_cloud": binary_f1_cloud,
        "cloud_rate": float(np.mean(pred_binary)) if n > 0 else 0.0,
        "binary_brier": binary_brier(y_binary, p_cloud),
        "binary_nll": binary_nll(y_binary, p_cloud),
        "binary_ece": expected_calibration_error(y_binary, p_cloud, n_bins=n_bins),
        "binary_ace": adaptive_calibration_error(y_binary, p_cloud, n_bins=n_bins),
        # Primary selective risk summary (binary routing)
        "aurc": rc_binary.aurc,
        "oracle_aurc": rc_binary.oracle_aurc,
        "e_aurc": rc_binary.e_aurc,
        "acc_at_80_coverage": rc_binary.acc_at_80_coverage,
        "acc_at_90_coverage": rc_binary.acc_at_90_coverage,
        "coverage_at_95_acc": rc_binary.coverage_at_95_acc,
        "auroc_error_detection": rc_binary.auroc_error_detection,
        "high_conf_error_rate_all": hc_err_binary.rate_of_all,
        "high_conf_error_rate_wrong": hc_err_binary.rate_of_wrong,
        "binary_high_conf_error_rate": hc_err_binary.to_dict(),
        "binary_risk_coverage": rc_binary.to_dict(),
        # 4-class selective risk summary
        "multiclass_aurc": rc_4class.aurc,
        "multiclass_oracle_aurc": rc_4class.oracle_aurc,
        "multiclass_e_aurc": rc_4class.e_aurc,
        "multiclass_acc_at_80_coverage": rc_4class.acc_at_80_coverage,
        "multiclass_acc_at_90_coverage": rc_4class.acc_at_90_coverage,
        "multiclass_coverage_at_95_acc": rc_4class.coverage_at_95_acc,
        "multiclass_auroc_error_detection": rc_4class.auroc_error_detection,
        "multiclass_high_conf_error_rate": hc_err_4class.to_dict(),
        "multiclass_risk_coverage": rc_4class.to_dict(),
        # Uncertainty diagnostics
        "mean_confidence": float(np.mean(confidences)) if n > 0 else 0.0,
        "mean_aleatoric_uncertainty": float(np.mean(aleatoric)) if n > 0 else 0.0,
        "mean_epistemic_uncertainty": float(np.mean(epistemic)) if n > 0 else 0.0,
        "mean_ood_distance": float(np.mean(ood_dists)) if n > 0 else 0.0,
        "auroc_epistemic_error_detection": auroc_epistemic,
        # 3-lane deferral distribution & per-lane accuracy
        "lane_counts": lane_counts,
        "lane_rates": lane_rates,
        "act_auto_coverage": lane_rates[DecisionLane.ACT_AUTO.value],
        "act_auto_binary_accuracy": _lane_acc(DecisionLane.ACT_AUTO.value, correct_binary),
        "act_auto_4class_accuracy": _lane_acc(DecisionLane.ACT_AUTO.value, correct_4class),
        "cascade_verify_binary_accuracy": _lane_acc(
            DecisionLane.CASCADE_VERIFY.value, correct_binary
        ),
        "defer_uncertain_binary_accuracy": _lane_acc(
            DecisionLane.DEFER_UNCERTAIN.value, correct_binary
        ),
        # gc.collect()-guarded live latency (ms)
        "latency_p50_ms": latency_p50_ms,
        "latency_p95_ms": latency_p95_ms,
        "latency_mean_ms": latency_mean_ms,
        "latency_max_ms": latency_max_ms,
    }
    if per_ood_category is not None:
        result["per_ood_category"] = per_ood_category
    if per_bucket is not None:
        result["per_bucket"] = per_bucket
    return result
