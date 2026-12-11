"""Six mathematical System-One hypothesis families (H0-H5) with strict zero leakage.

ZERO-LEAKAGE INVARIANT
----------------------
Every model, vocabulary, feature scaler, nearest-neighbor index, epistemic
variance parameter, ensemble member, and 3-lane selective deferral threshold in
this module is fit and tuned **strictly** on ``evals/datasets/router_train_val.jsonl``
using a deterministic stratified 80% train (``N=544``) / 20% val (``N=136``) split
(``seed=42``). No external evaluation files are ever imported, referenced, or
read by this module.

Hypothesis Families
-------------------
- ``H0_v1_frozen``: Frozen production ``router_model_v1.json`` wrapped in the
  :class:`SystemOneModel` interface (baseline control #1).
- ``H0_v3_mle_temp``: Payload-aware norm-balanced 4-class Multinomial Logistic
  Regression (MLE cross-entropy + post-hoc validation temperature scaling;
  baseline control #2).
- ``H1_proper_scoring_rlcd``: Direct composite proper-scoring-rule optimizer
  (``NLL + beta * Brier + l2`` via analytical-gradient L-BFGS-B), tuned on
  validation Brier + AURC.
- ``H2_factorized_noul_graph``: 4 independent calibrated binary ``Noul`` heads
  composed via probabilistic Noisy-OR (``p_cloud = 1 - (1 - p_fresh)(1 - p_research)``),
  normalized 4-class posteriors, Noul graph contradiction epistemic score, and
  explicit 5-level ``Score`` difficulty distribution.
- ``H3_epistemic_sngp_distance``: Distance-aware epistemic logit damping (SNGP /
  RBF manifold density) using TF-IDF ``k=5`` cosine distance + dense whitened
  Mahalanobis distance with analytical probit damping
  ``z_tilde = z / sqrt(1 + gamma * sigma^2(x))``.
- ``H4_bootstrap_epistemic_ensemble``: ``M=15`` bootstrapped proper-scoring
  ensemble with ``max_features=0.80`` subspace masking and exact Shannon
  Aleatoric vs. Epistemic Mutual Information (Jensen-Shannon divergence)
  decomposition.
- ``H5_mobile_system_one_synergy``: Synergy combining ``H1`` proper-scoring head,
  ``H2`` parallel typed ``Noul`` heads, ``H3`` distance-aware epistemic logit
  damping, ``H4``-style lightweight sub-head disagreement, and validation-calibrated
  3-lane thresholds targeting ``>= 95%`` accuracy in ``ACT_AUTO``.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.optimize
import scipy.sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from router_core.classifier import MlRouterClassifier
from router_core.features import normalize_text, tokenize_words
from router_core.model_loader import MODEL_FILENAME, load_router_model, resolve_artifacts_dir
from router_core.payload_splitter import split_instruction_and_payload
from router_core.v3_classifier import (
    DEFAULT_DENSE_BLOCK_SCALE,
    DEFAULT_DENSE_Z_CLIP,
    extract_v3_dense_features,
    extract_v3_tfidf_terms_from_raw,
)
from system_one_lab.metrics import (
    binary_brier,
    binary_nll,
    compute_risk_coverage_curve,
    multiclass_brier,
)
from system_one_lab.protocol import (
    CANONICAL_CLASSES,
    CLASS_TO_IDX,
    DecisionLane,
    SystemOneDecision,
    SystemOneModel,
    build_mobile_routing_decision,
    normalized_shannon_entropy,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
DEFAULT_TRAIN_VAL_PATH: Path = REPO_ROOT / "evals" / "datasets" / "router_train_val.jsonl"
RANDOM_SEED: int = 42
C_GRID: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
_LOG_4: float = math.log(4.0)
_LOG_2: float = math.log(2.0)


@dataclass(frozen=True)
class TrainValExample:
    """Single training/validation record loaded from ``router_train_val.jsonl``."""

    id: str
    prompt: str
    intent_class: str
    binary_target: str
    category: str
    tricky_negative: bool
    notes: str


def load_train_val_split(
    dataset_path: Path | str | None = None,
    *,
    seed: int = RANDOM_SEED,
) -> tuple[list[TrainValExample], list[TrainValExample]]:
    """Load ``router_train_val.jsonl`` and return deterministic 80/20 stratified split (544 / 136)."""
    path = DEFAULT_TRAIN_VAL_PATH if dataset_path is None else Path(dataset_path)
    records: list[TrainValExample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            doc = json.loads(stripped)
            intent = str(doc["intent_class"])
            binary = str(
                doc.get(
                    "binary_target",
                    "CLOUD" if intent in ("CLOUD_FRESHNESS", "CLOUD_COMPLEX_RESEARCH") else "LOCAL",
                )
            )
            records.append(
                TrainValExample(
                    id=str(doc["id"]),
                    prompt=str(doc["prompt"]),
                    intent_class=intent,
                    binary_target=binary,
                    category=str(doc.get("category", "")),
                    tricky_negative=bool(doc.get("tricky_negative", False)),
                    notes=str(doc.get("notes", "")),
                )
            )

    y_all = np.asarray([CLASS_TO_IDX[r.intent_class] for r in records], dtype=np.int64)
    indices = np.arange(len(records))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.20,
        stratify=y_all,
        random_state=seed,
    )
    train_records = [records[int(i)] for i in train_idx]
    val_records = [records[int(i)] for i in val_idx]
    return train_records, val_records


# ---------------------------------------------------------------------------
# Shared payload-aware norm-balanced v3 feature pipeline (sub-millisecond)
# ---------------------------------------------------------------------------


def _fit_v3_balanced_vocab(
    train_prompts: Sequence[str],
    *,
    min_df_word: int = 2,
    max_word_features: int = 2000,
    min_df_char: int = 3,
    max_char_features: int = 1500,
) -> list[str]:
    """Deterministic balanced word + char_wb vocabulary on ``instruction_text`` only."""
    word_df: Counter[str] = Counter()
    char_df: Counter[str] = Counter()
    for prompt in train_prompts:
        for term in set(extract_v3_tfidf_terms_from_raw(prompt)):
            if term.startswith("w:"):
                word_df[term] += 1
            elif term.startswith("c:"):
                char_df[term] += 1

    word_candidates = [(t, df) for t, df in word_df.items() if df >= min_df_word]
    word_candidates.sort(key=lambda item: (-item[1], item[0]))
    selected_words = {t for t, _ in word_candidates[:max_word_features]}

    char_candidates = [(t, df) for t, df in char_df.items() if df >= min_df_char]
    char_candidates.sort(key=lambda item: (-item[1], item[0]))
    selected_chars = {t for t, _ in char_candidates[:max_char_features]}

    return sorted(selected_words | selected_chars)


class PayloadAwareFeatureSpace:
    """Clean payload-aware norm-balanced TF-IDF + 15d dense feature extractor.

    Fitted strictly on ``train (544)``. Provides both vectorized batch transforms
    for training and direct dictionary-lookup single-prompt featurization
    achieving ``< 0.15 ms`` inference with ``<= 1e-12`` numerical parity.
    """

    def __init__(
        self,
        *,
        vectorizer: TfidfVectorizer,
        scaler: StandardScaler,
        safe_std: np.ndarray,
        dense_z_clip: float = DEFAULT_DENSE_Z_CLIP,
        dense_block_scale: float = DEFAULT_DENSE_BLOCK_SCALE,
    ) -> None:
        self.vectorizer = vectorizer
        self.scaler = scaler
        self.dense_mean: np.ndarray = np.asarray(scaler.mean_, dtype=np.float64)
        self.dense_std: np.ndarray = np.asarray(safe_std, dtype=np.float64)
        self.dense_z_clip: float = float(dense_z_clip)
        self.dense_block_scale: float = float(dense_block_scale)

        self.vocab: dict[str, int] = {
            str(term): int(idx) for term, idx in vectorizer.vocabulary_.items()
        }
        self.idf: np.ndarray = np.asarray(vectorizer.idf_, dtype=np.float64)
        self.n_tfidf: int = len(self.vocab)
        self.n_dense: int = len(self.dense_mean)
        self.n_features: int = self.n_tfidf + self.n_dense

    @classmethod
    def fit(
        cls,
        train_prompts: Sequence[str],
        *,
        dense_z_clip: float = DEFAULT_DENSE_Z_CLIP,
        dense_block_scale: float = DEFAULT_DENSE_BLOCK_SCALE,
    ) -> tuple[PayloadAwareFeatureSpace, scipy.sparse.csr_matrix, scipy.sparse.csr_matrix, np.ndarray]:
        """Fit TF-IDF + dense scaler on ``train_prompts`` and return matrices."""
        vocab = _fit_v3_balanced_vocab(train_prompts)
        vectorizer = TfidfVectorizer(
            analyzer=extract_v3_tfidf_terms_from_raw,
            vocabulary=vocab,
            sublinear_tf=True,
            smooth_idf=True,
            use_idf=True,
            norm="l2",
            dtype=np.float64,
        )
        x_tfidf = scipy.sparse.csr_matrix(vectorizer.fit_transform(train_prompts), dtype=np.float64)

        dense_raw = np.asarray(
            [extract_v3_dense_features(p) for p in train_prompts], dtype=np.float64
        )
        scaler = StandardScaler(with_mean=True, with_std=True)
        scaler.fit(dense_raw)
        safe_std = np.where(scaler.scale_ > 1e-12, scaler.scale_, 1.0)
        dense_z = (dense_raw - scaler.mean_) / safe_std
        dense_scaled = np.clip(dense_z, -dense_z_clip, dense_z_clip) * dense_block_scale

        x_combined = scipy.sparse.hstack(
            [x_tfidf, scipy.sparse.csr_matrix(dense_scaled)],
            format="csr",
            dtype=np.float64,
        )
        space = cls(
            vectorizer=vectorizer,
            scaler=scaler,
            safe_std=safe_std,
            dense_z_clip=dense_z_clip,
            dense_block_scale=dense_block_scale,
        )
        return space, x_combined, x_tfidf, dense_scaled

    def transform_batch(
        self, prompts: Sequence[str]
    ) -> tuple[scipy.sparse.csr_matrix, scipy.sparse.csr_matrix, np.ndarray]:
        """Transform a batch of prompts into ``(x_combined, x_tfidf, dense_scaled)``."""
        x_tfidf = scipy.sparse.csr_matrix(self.vectorizer.transform(prompts), dtype=np.float64)
        dense_raw = np.asarray([extract_v3_dense_features(p) for p in prompts], dtype=np.float64)
        dense_z = (dense_raw - self.dense_mean) / self.dense_std
        dense_scaled = np.clip(dense_z, -self.dense_z_clip, self.dense_z_clip) * self.dense_block_scale
        x_combined = scipy.sparse.hstack(
            [x_tfidf, scipy.sparse.csr_matrix(dense_scaled)],
            format="csr",
            dtype=np.float64,
        )
        return x_combined, x_tfidf, dense_scaled

    def featurize_single(self, prompt: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Fast single-prompt featurization matching ``transform_batch`` to ``<= 1e-12``.

        Returns ``(tfidf_indices, tfidf_values, dense_scaled, tfidf_raw_norm)``.
        """
        split = split_instruction_and_payload(prompt)
        instr_norm = normalize_text(split.instruction_text)
        instr_words = tokenize_words(instr_norm)

        vocab = self.vocab
        term_counts: dict[int, int] = {}

        if instr_words:
            for word in instr_words:
                idx = vocab.get(f"w:{word}")
                if idx is not None:
                    term_counts[idx] = term_counts.get(idx, 0) + 1
            for i in range(len(instr_words) - 1):
                idx = vocab.get(f"w:{instr_words[i]} {instr_words[i + 1]}")
                if idx is not None:
                    term_counts[idx] = term_counts.get(idx, 0) + 1

        if instr_norm:
            ws_counts = Counter(instr_norm.split(" "))
            for token, freq in ws_counts.items():
                if not token:
                    continue
                padded = f" {token} "
                length = len(padded)
                if length >= 3:
                    for i in range(length - 2):
                        idx = vocab.get(f"c:{padded[i : i + 3]}")
                        if idx is not None:
                            term_counts[idx] = term_counts.get(idx, 0) + freq
                if length >= 4:
                    for i in range(length - 3):
                        idx = vocab.get(f"c:{padded[i : i + 4]}")
                        if idx is not None:
                            term_counts[idx] = term_counts.get(idx, 0) + freq

        if term_counts:
            sorted_items = sorted(term_counts.items(), key=lambda kv: kv[0])
            indices = np.fromiter((k for k, _ in sorted_items), dtype=np.int64, count=len(sorted_items))
            counts = np.fromiter((float(v) for _, v in sorted_items), dtype=np.float64, count=len(sorted_items))
            raw_vals = (1.0 + np.log(counts)) * self.idf[indices]
            norm = float(np.linalg.norm(raw_vals))
            vals = raw_vals / norm if norm > 0.0 else np.zeros_like(raw_vals)
        else:
            indices = np.empty(0, dtype=np.int64)
            vals = np.empty(0, dtype=np.float64)
            norm = 0.0

        raw_dense = np.asarray(
            extract_v3_dense_features(
                prompt,
                split=split,
                instruction_normalized=instr_norm,
                instruction_words=instr_words,
            ),
            dtype=np.float64,
        )
        dense_z = (raw_dense - self.dense_mean) / self.dense_std
        dense_scaled = np.clip(dense_z, -self.dense_z_clip, self.dense_z_clip) * self.dense_block_scale
        return indices, vals, dense_scaled, norm


# ---------------------------------------------------------------------------
# Numerically stable primitives & analytical proper-scoring optimizers
# ---------------------------------------------------------------------------


def stable_softmax_2d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return np.asarray(exps / np.sum(exps, axis=1, keepdims=True), dtype=np.float64)


def stable_softmax_1d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - float(np.max(logits))
    exps = np.exp(shifted)
    return np.asarray(exps / float(np.sum(exps)), dtype=np.float64)


def stable_sigmoid(z: np.ndarray) -> np.ndarray:
    z_arr = np.asarray(z, dtype=np.float64)
    return np.asarray(
        np.where(
            z_arr >= 0.0,
            1.0 / (1.0 + np.exp(-np.clip(z_arr, -500.0, 500.0))),
            np.exp(np.clip(z_arr, -500.0, 500.0)) / (1.0 + np.exp(np.clip(z_arr, -500.0, 500.0))),
        ),
        dtype=np.float64,
    )


def _softplus_norm(u: np.ndarray | float) -> np.ndarray:
    """Smooth non-negative map ``log(1 + exp(u)) / log(2)`` (equals 1.0 at ``u = 0``)."""
    arr = np.asarray(u, dtype=np.float64)
    return np.asarray(np.logaddexp(0.0, arr) / _LOG_2, dtype=np.float64)


def _fit_temperature_nll(logits: np.ndarray, y_true: np.ndarray) -> float:
    def obj(temp: float) -> float:
        scaled = logits / temp
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        log_p = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        return float(-np.mean(log_p[np.arange(len(y_true)), y_true]))

    res = scipy.optimize.minimize_scalar(
        obj, bounds=(0.15, 10.0), method="bounded", options={"xatol": 1e-8}
    )
    return float(res.x)


def _fit_temperature_brier(
    logits: np.ndarray,
    y_true: np.ndarray,
    *,
    min_temp: float = 0.5,
    max_temp: float = 6.0,
) -> float:
    y_bin = (y_true >= 2).astype(np.float64)

    def obj(temp: float) -> float:
        probs = stable_softmax_2d(logits / temp)
        p_cloud = probs[:, 2] + probs[:, 3]
        return binary_brier(y_bin, p_cloud) + 0.5 * multiclass_brier(y_true, probs)

    res = scipy.optimize.minimize_scalar(
        obj, bounds=(min_temp, max_temp), method="bounded", options={"xatol": 1e-7}
    )
    return float(res.x)


def _fit_binary_temperature_proper(
    logits: np.ndarray,
    y_bin: np.ndarray,
    *,
    min_temp: float = 0.5,
    max_temp: float = 6.0,
) -> float:
    y_f = np.asarray(y_bin, dtype=np.float64)

    def obj(temp: float) -> float:
        p = stable_sigmoid(logits / temp)
        return binary_brier(y_f, p) + 0.25 * binary_nll(y_f, p)

    res = scipy.optimize.minimize_scalar(
        obj, bounds=(min_temp, max_temp), method="bounded", options={"xatol": 1e-7}
    )
    return float(res.x)


def composite_multiclass_loss_and_grad(
    params: np.ndarray,
    x_mat: scipy.sparse.csr_matrix,
    y_idx: np.ndarray,
    *,
    beta: float,
    l2: float,
) -> tuple[float, np.ndarray]:
    """Exact loss and analytical gradient for ``NLL + beta * (Brier_4 + Brier_2) + 0.5 * l2 * ||W||^2``."""
    n_samples, n_features = x_mat.shape
    w = params[: 4 * n_features].reshape(4, n_features)
    b = params[4 * n_features :]

    logits = np.asarray(x_mat @ w.T, dtype=np.float64) + b[np.newaxis, :]
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_z = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_probs = shifted - log_z
    probs = np.exp(log_probs)

    one_hot = np.zeros((n_samples, 4), dtype=np.float64)
    one_hot[np.arange(n_samples), y_idx] = 1.0
    y_cloud = (y_idx >= 2).astype(np.float64)
    p_cloud = probs[:, 2] + probs[:, 3]

    nll = float(-np.mean(log_probs[np.arange(n_samples), y_idx]))
    brier_4 = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    brier_2 = float(np.mean((p_cloud - y_cloud) ** 2))
    reg = 0.5 * l2 * float(np.sum(w * w))
    loss = nll + beta * (brier_4 + brier_2) + reg

    # Analytical logit gradient: d(NLL)/dz + beta * J_softmax^T (dB4/dp + dB2/dp)
    g_p = 2.0 * (probs - one_hot)
    diff_cloud = 2.0 * (p_cloud - y_cloud)
    g_p[:, 2] += diff_cloud
    g_p[:, 3] += diff_cloud
    dot_pg = np.sum(probs * g_p, axis=1, keepdims=True)
    grad_brier_z = probs * (g_p - dot_pg)

    grad_z = ((probs - one_hot) + beta * grad_brier_z) / float(n_samples)
    grad_w = np.asarray(grad_z.T @ x_mat, dtype=np.float64) + l2 * w
    grad_b = np.sum(grad_z, axis=0)
    grad = np.concatenate([grad_w.ravel(), grad_b])
    return float(loss), grad


def fit_proper_scoring_multiclass(
    x_mat: scipy.sparse.csr_matrix,
    y_idx: np.ndarray,
    *,
    beta: float,
    l2: float,
    max_iter: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 4-class linear model minimizing ``NLL + beta * (Brier_4 + Brier_2) + 0.5*l2*||W||^2``."""
    n_features = x_mat.shape[1]
    init = np.zeros(4 * n_features + 4, dtype=np.float64)

    def _obj(p: np.ndarray) -> tuple[float, np.ndarray]:
        return composite_multiclass_loss_and_grad(p, x_mat, y_idx, beta=beta, l2=l2)

    res = scipy.optimize.minimize(
        _obj,
        init,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter, "ftol": 1e-11},
    )
    params = np.asarray(res.x, dtype=np.float64)
    w = params[: 4 * n_features].reshape(4, n_features)
    b = params[4 * n_features :]
    return w, b


def composite_binary_loss_and_grad(
    params: np.ndarray,
    x_mat: scipy.sparse.csr_matrix,
    y_bin: np.ndarray,
    *,
    beta: float,
    l2: float,
) -> tuple[float, np.ndarray]:
    """Exact loss and analytical gradient for ``BCE + beta * Brier + 0.5 * l2 * ||w||^2``."""
    n_samples, n_features = x_mat.shape
    w = params[:n_features]
    b = float(params[n_features])

    logits = np.asarray(x_mat @ w, dtype=np.float64) + b
    p = stable_sigmoid(logits)
    y_f = np.asarray(y_bin, dtype=np.float64)

    # Numerically stable binary cross-entropy: max(z,0) - z*y + log(1 + exp(-|z|))
    bce = float(np.mean(np.maximum(logits, 0.0) - logits * y_f + np.logaddexp(0.0, -np.abs(logits))))
    brier = float(np.mean((p - y_f) ** 2))
    reg = 0.5 * l2 * float(np.dot(w, w))
    loss = bce + beta * brier + reg

    diff = p - y_f
    grad_z = (diff + beta * 2.0 * diff * p * (1.0 - p)) / float(n_samples)
    grad_w = np.asarray(x_mat.T @ grad_z, dtype=np.float64) + l2 * w
    grad_b = float(np.sum(grad_z))
    grad = np.empty(n_features + 1, dtype=np.float64)
    grad[:n_features] = grad_w
    grad[n_features] = grad_b
    return float(loss), grad


def fit_proper_scoring_binary(
    x_mat: scipy.sparse.csr_matrix,
    y_bin: np.ndarray,
    *,
    beta: float,
    l2: float,
    max_iter: int = 300,
) -> tuple[np.ndarray, float]:
    """Fit binary linear Noul head minimizing ``BCE + beta * Brier + 0.5*l2*||w||^2``."""
    n_features = x_mat.shape[1]
    init = np.zeros(n_features + 1, dtype=np.float64)

    def _obj(p: np.ndarray) -> tuple[float, np.ndarray]:
        return composite_binary_loss_and_grad(p, x_mat, y_bin, beta=beta, l2=l2)

    res = scipy.optimize.minimize(
        _obj,
        init,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter, "ftol": 1e-11},
    )
    params = np.asarray(res.x, dtype=np.float64)
    return params[:n_features], float(params[n_features])


def _linear_logits_single(
    w_tfidf: np.ndarray,
    w_dense: np.ndarray,
    bias: np.ndarray,
    tfidf_idx: np.ndarray,
    tfidf_vals: np.ndarray,
    dense_scaled: np.ndarray,
) -> np.ndarray:
    """Fast single-query sparse-indexed matrix-vector product ``W @ x + b``."""
    out = w_dense @ dense_scaled + bias
    if len(tfidf_idx) > 0:
        out = out + w_tfidf[:, tfidf_idx] @ tfidf_vals
    return np.asarray(out, dtype=np.float64)


# ---------------------------------------------------------------------------
# Val-calibrated 3-lane selective thresholds
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SelectiveLanePolicy:
    """3-lane selective routing thresholds calibrated strictly on validation."""

    tau_auto_conf: float
    tau_cascade_conf: float
    tau_defer_epistemic: float

    def assign(self, confidence: float, epistemic_uncertainty: float) -> DecisionLane:
        if epistemic_uncertainty >= self.tau_defer_epistemic or confidence < self.tau_cascade_conf:
            return DecisionLane.DEFER_UNCERTAIN
        if confidence >= self.tau_auto_conf:
            return DecisionLane.ACT_AUTO
        return DecisionLane.CASCADE_VERIFY


def calibrate_selective_lane_policy(
    val_correct: np.ndarray,
    val_conf: np.ndarray,
    val_epistemic: np.ndarray | None = None,
    *,
    target_auto_acc: float = 0.95,
    min_auto_tau: float = 0.65,
    max_auto_tau: float = 0.92,
    epistemic_defer_quantile: float = 0.92,
) -> SelectiveLanePolicy:
    """Calibrate ``(tau_auto_conf, tau_cascade_conf, tau_defer_epistemic)`` strictly on val."""
    correct = np.asarray(val_correct, dtype=np.bool_)
    conf = np.asarray(val_conf, dtype=np.float64)

    # Search candidate thresholds from lowest to highest for maximal coverage at >= target_auto_acc
    candidates = np.unique(np.concatenate([np.linspace(min_auto_tau, max_auto_tau, 55), conf]))
    candidates = candidates[(candidates >= min_auto_tau) & (candidates <= max_auto_tau)]
    tau_auto = max_auto_tau
    for cand in candidates:
        mask = conf >= cand
        if int(np.sum(mask)) < max(10, int(0.15 * len(conf))):
            continue
        if float(np.mean(correct[mask])) >= target_auto_acc:
            tau_auto = float(cand)
            break

    tau_cascade = max(0.54, min(tau_auto - 0.08, 0.72))

    if val_epistemic is not None and float(np.max(val_epistemic)) > 1e-6:
        q_val = float(np.quantile(val_epistemic, epistemic_defer_quantile))
        tau_ep = max(0.25, min(0.85, q_val))
    else:
        tau_ep = 1.01  # disabled for point-estimate models without epistemic score

    return SelectiveLanePolicy(
        tau_auto_conf=float(tau_auto),
        tau_cascade_conf=float(tau_cascade),
        tau_defer_epistemic=float(tau_ep),
    )


# ---------------------------------------------------------------------------
# Dual-space manifold distance geometry (shared by H3 and H5)
# ---------------------------------------------------------------------------


class DualSpaceDistanceEstimator:
    """Exact ``k=5`` TF-IDF cosine + dense whitened Mahalanobis manifold distance.

    Fitted strictly on ``train (544)`` with reference quantiles anchored strictly
    on ``val (136)``. Runs in ``< 0.05 ms`` per query.
    """

    def __init__(
        self,
        *,
        train_tfidf_csc: scipy.sparse.csc_matrix,
        train_dense_whitened: np.ndarray,
        dense_whitening_t: np.ndarray,
        k: int = 5,
        tfidf_ref: float,
        tfidf_scale: float,
        dense_ref: float,
        dense_scale: float,
    ) -> None:
        self.train_tfidf_csc = train_tfidf_csc
        self._train_tfidf_dense_t: np.ndarray = np.ascontiguousarray(
            train_tfidf_csc.T.toarray(), dtype=np.float64
        )
        self.n_train: int = int(train_tfidf_csc.shape[0])
        self.train_dense_whitened = train_dense_whitened
        self._train_dense_sq: np.ndarray = np.ascontiguousarray(
            np.sum(train_dense_whitened * train_dense_whitened, axis=1), dtype=np.float64
        )
        self.dense_whitening_t = dense_whitening_t
        self.k: int = int(min(k, self.n_train))
        self.tfidf_ref = float(tfidf_ref)
        self.tfidf_scale = float(max(tfidf_scale, 0.03))
        self.dense_ref = float(dense_ref)
        self.dense_scale = float(max(dense_scale, 0.05))
        self._sqrt_d_dense: float = math.sqrt(float(train_dense_whitened.shape[1]))

    @classmethod
    def fit(
        cls,
        train_tfidf: scipy.sparse.csr_matrix,
        train_dense: np.ndarray,
        val_tfidf: scipy.sparse.csr_matrix,
        val_dense: np.ndarray,
        *,
        k: int = 5,
    ) -> DualSpaceDistanceEstimator:
        n_dense = train_dense.shape[1]
        cov = np.cov(train_dense, rowvar=False) + 0.15 * np.eye(n_dense, dtype=np.float64)
        chol = np.linalg.cholesky(cov)
        whitening = np.linalg.inv(chol)
        whitening_t = np.ascontiguousarray(whitening.T, dtype=np.float64)
        train_dense_w = np.ascontiguousarray(train_dense @ whitening_t, dtype=np.float64)
        train_tfidf_csc = train_tfidf.tocsc()

        # Temporary estimator to measure train->val distance distribution
        tmp = cls(
            train_tfidf_csc=train_tfidf_csc,
            train_dense_whitened=train_dense_w,
            dense_whitening_t=whitening_t,
            k=k,
            tfidf_ref=0.5,
            tfidf_scale=0.1,
            dense_ref=0.5,
            dense_scale=0.1,
        )
        d_tfidf_val, d_dense_val = tmp.distances_batch(val_tfidf, val_dense)
        tfidf_ref = float(np.median(d_tfidf_val))
        tfidf_iqr = float(np.percentile(d_tfidf_val, 75) - np.percentile(d_tfidf_val, 25))
        tfidf_scale = max(tfidf_iqr / 1.349, float(np.std(d_tfidf_val)), 0.03)

        dense_ref = float(np.median(d_dense_val))
        dense_iqr = float(np.percentile(d_dense_val, 75) - np.percentile(d_dense_val, 25))
        dense_scale = max(dense_iqr / 1.349, float(np.std(d_dense_val)), 0.05)

        return cls(
            train_tfidf_csc=train_tfidf_csc,
            train_dense_whitened=train_dense_w,
            dense_whitening_t=whitening_t,
            k=k,
            tfidf_ref=tfidf_ref,
            tfidf_scale=tfidf_scale,
            dense_ref=dense_ref,
            dense_scale=dense_scale,
        )

    def distances_batch(
        self,
        x_tfidf: scipy.sparse.csr_matrix,
        x_dense: np.ndarray,
        *,
        exclude_self: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute ``(d_tfidf, d_dense)`` for a batch against the training manifold."""
        sims = np.asarray((x_tfidf @ self.train_tfidf_csc.T).toarray(), dtype=np.float64)
        if exclude_self and sims.shape[0] == sims.shape[1]:
            np.fill_diagonal(sims, -1.0)
        k = self.k
        top_k = np.partition(sims, -k, axis=1)[:, -k:]
        row_nnz = np.diff(x_tfidf.indptr)
        d_tfidf = 1.0 - np.mean(np.maximum(top_k, 0.0), axis=1)
        d_tfidf = np.where(row_nnz > 0, np.clip(d_tfidf, 0.0, 1.0), 1.0)

        z_q = x_dense @ self.dense_whitening_t
        # Pairwise squared Euclidean distances in whitened dense space
        q_sq = np.sum(z_q * z_q, axis=1, keepdims=True)
        t_sq = self._train_dense_sq[np.newaxis, :]
        dist_sq = np.maximum(0.0, q_sq + t_sq - 2.0 * (z_q @ self.train_dense_whitened.T))
        dists = np.sqrt(dist_sq) / self._sqrt_d_dense
        if exclude_self and dists.shape[0] == dists.shape[1]:
            np.fill_diagonal(dists, np.inf)
        smallest_k = np.partition(dists, k - 1, axis=1)[:, :k]
        d_dense = np.mean(smallest_k, axis=1)
        return np.asarray(d_tfidf, dtype=np.float64), np.asarray(d_dense, dtype=np.float64)

    def distances_single(
        self,
        tfidf_idx: np.ndarray,
        tfidf_vals: np.ndarray,
        dense_scaled: np.ndarray,
        tfidf_raw_norm: float,
    ) -> tuple[float, float]:
        """Fast vectorized single-query ``(d_tfidf, d_dense)`` via BLAS in ``~0.15 ms``."""
        k = self.k
        if tfidf_raw_norm <= 0.0 or len(tfidf_idx) == 0:
            d_tfidf = 1.0
        else:
            sims = tfidf_vals @ self._train_tfidf_dense_t[tfidf_idx]
            top_k = np.partition(sims, -k)[-k:]
            d_tfidf = float(max(0.0, min(1.0, 1.0 - float(np.mean(np.maximum(top_k, 0.0))))))

        z_q = dense_scaled @ self.dense_whitening_t
        q_sq = float(np.dot(z_q, z_q))
        dist_sq = np.maximum(0.0, q_sq + self._train_dense_sq - 2.0 * (self.train_dense_whitened @ z_q))
        dists = np.sqrt(dist_sq) / self._sqrt_d_dense
        smallest_k = np.partition(dists, k - 1)[:k]
        d_dense = float(np.mean(smallest_k))
        return d_tfidf, d_dense

    def epistemic_variance(
        self,
        d_tfidf: np.ndarray | float,
        d_dense: np.ndarray | float,
        *,
        w_dense: float = 0.25,
    ) -> np.ndarray:
        """Smooth non-negative epistemic variance ``sigma^2(x) >= 0`` anchored on val support."""
        z_t = (np.asarray(d_tfidf, dtype=np.float64) - self.tfidf_ref) / self.tfidf_scale
        z_d = (np.asarray(d_dense, dtype=np.float64) - self.dense_ref) / self.dense_scale
        # Smooth excess variance above in-distribution support (0 near manifold, grows quadratically OOD)
        s_t = _softplus_norm(z_t)
        s_d = _softplus_norm(z_d)
        return np.asarray((s_t * s_t) + float(w_dense) * (s_d * s_d), dtype=np.float64)

    def combined_ood_distance(self, d_tfidf: float, d_dense: float) -> float:
        """Human-interpretable scalar OOD distance in ``[0, inf)``."""
        return float(0.75 * d_tfidf + 0.25 * min(d_dense, 4.0) / 4.0)


# ---------------------------------------------------------------------------
# Base mixin for SystemOneModel implementations
# ---------------------------------------------------------------------------


class _BaseSystemOneModel:
    model_id: str
    family: str
    description: str

    def decide(self, prompt: str) -> SystemOneDecision:
        raise NotImplementedError

    def decide_batch(self, prompts: Sequence[str]) -> list[SystemOneDecision]:
        return [self.decide(p) for p in prompts]


# ---------------------------------------------------------------------------
# H0_v1_frozen: Baseline Control #1 (frozen router_model_v1.json)
# ---------------------------------------------------------------------------


class FrozenV1BaselineModel(_BaseSystemOneModel):
    """H0 baseline control #1: frozen ``router_model_v1.json`` via ``MlRouterClassifier``."""

    def __init__(self, artifacts_dir: Path | str | None = None) -> None:
        artifact_path = resolve_artifacts_dir(artifacts_dir) / MODEL_FILENAME
        artifact = load_router_model(artifact_path, verify_sha256=True)
        self._clf = MlRouterClassifier(artifact)
        self.model_id = "H0_v1_frozen"
        self.family = "H0_baseline"
        self.description = (
            "Frozen production router_model_v1.json (MlRouterClassifier, raw TF-IDF + 18 dense, "
            "MLE + temperature scaling) wrapped as SystemOneModel control #1."
        )
        self._tau_auto = max(artifact.thresholds.tau_high, 1.0 - artifact.thresholds.tau_low)
        self._tau_cascade = 0.55

    def decide(self, prompt: str) -> SystemOneDecision:
        t0 = time.perf_counter()
        pred = self._clf.predict(prompt, top_k=0)
        probs = (
            float(pred.class_probabilities[CANONICAL_CLASSES[0]]),
            float(pred.class_probabilities[CANONICAL_CLASSES[1]]),
            float(pred.class_probabilities[CANONICAL_CLASSES[2]]),
            float(pred.class_probabilities[CANONICAL_CLASSES[3]]),
        )
        conf = float(pred.confidence)
        if conf >= self._tau_auto:
            lane = DecisionLane.ACT_AUTO
        elif conf >= self._tau_cascade:
            lane = DecisionLane.CASCADE_VERIFY
        else:
            lane = DecisionLane.DEFER_UNCERTAIN
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return build_mobile_routing_decision(
            model_id=self.model_id,
            class_probabilities=probs,
            p_cloud=float(pred.p_cloud),
            confidence=conf,
            aleatoric_uncertainty=float(pred.normalized_entropy),
            epistemic_uncertainty=0.0,
            ood_distance=0.0,
            lane=lane,
            latency_ms=elapsed_ms,
        )


# ---------------------------------------------------------------------------
# H0_v3_mle_temp: Baseline Control #2 (payload-aware MLE + temperature)
# ---------------------------------------------------------------------------


class V3MleTempBaselineModel(_BaseSystemOneModel):
    """H0 baseline control #2: payload-aware norm-balanced flat 4-class MLE + val temp scaling."""

    def __init__(
        self,
        *,
        feature_space: PayloadAwareFeatureSpace,
        w: np.ndarray,
        b: np.ndarray,
        temperature: float,
        selected_c: float,
        lane_policy: SelectiveLanePolicy,
    ) -> None:
        self.model_id = "H0_v3_mle_temp"
        self.family = "H0_baseline"
        self.description = (
            f"Payload-aware norm-balanced 4-class Multinomial Logistic Regression (MLE, "
            f"C={selected_c:g}, val temp T={temperature:.3f}) control #2."
        )
        self.feature_space = feature_space
        self.w_tfidf = np.ascontiguousarray(w[:, : feature_space.n_tfidf], dtype=np.float64)
        self.w_dense = np.ascontiguousarray(w[:, feature_space.n_tfidf :], dtype=np.float64)
        self.b = np.ascontiguousarray(b, dtype=np.float64)
        self.temperature = float(temperature)
        self.selected_c = float(selected_c)
        self.lane_policy = lane_policy

    @classmethod
    def fit(
        cls,
        feature_space: PayloadAwareFeatureSpace,
        x_train: scipy.sparse.csr_matrix,
        y_train: np.ndarray,
        x_val: scipy.sparse.csr_matrix,
        y_val: np.ndarray,
        *,
        seed: int = RANDOM_SEED,
    ) -> tuple[V3MleTempBaselineModel, np.ndarray, np.ndarray]:
        best_f1 = -1.0
        best_c = C_GRID[0]
        best_w = np.zeros((4, feature_space.n_features), dtype=np.float64)
        best_b = np.zeros(4, dtype=np.float64)
        best_temp = 1.0

        for c_val in C_GRID:
            clf = LogisticRegression(
                solver="lbfgs",
                C=float(c_val),
                max_iter=2000,
                random_state=seed,
            )
            clf.fit(x_train, y_train)
            z_val = np.asarray(clf.decision_function(x_val), dtype=np.float64)
            temp = _fit_temperature_nll(z_val, y_val)
            probs_val = stable_softmax_2d(z_val / temp)
            pred_val = np.argmax(probs_val, axis=1)
            f1 = float(f1_score(y_val, pred_val, labels=[0, 1, 2, 3], average="macro", zero_division=0))
            if f1 > best_f1 + 1e-12:
                best_f1 = f1
                best_c = float(c_val)
                best_w = np.asarray(clf.coef_, dtype=np.float64)
                best_b = np.asarray(clf.intercept_, dtype=np.float64)
                best_temp = float(temp)

        # Standard v2_balanced cascade band (tau_low=0.38, tau_high=0.62 -> conf >= 0.62 ACT_AUTO)
        lane_policy = SelectiveLanePolicy(
            tau_auto_conf=0.62,
            tau_cascade_conf=0.55,
            tau_defer_epistemic=1.01,
        )
        model = cls(
            feature_space=feature_space,
            w=best_w,
            b=best_b,
            temperature=best_temp,
            selected_c=best_c,
            lane_policy=lane_policy,
        )
        return model, best_w, best_b

    def raw_logits_batch(self, x_mat: scipy.sparse.csr_matrix) -> np.ndarray:
        w_full = np.hstack([self.w_tfidf, self.w_dense])
        return np.asarray(x_mat @ w_full.T, dtype=np.float64) + self.b[np.newaxis, :]

    def decide(self, prompt: str) -> SystemOneDecision:
        t0 = time.perf_counter()
        t_idx, t_vals, dense, _ = self.feature_space.featurize_single(prompt)
        logits = _linear_logits_single(self.w_tfidf, self.w_dense, self.b, t_idx, t_vals, dense)
        probs_arr = stable_softmax_1d(logits / self.temperature)
        probs = (float(probs_arr[0]), float(probs_arr[1]), float(probs_arr[2]), float(probs_arr[3]))
        p_cloud = max(0.0, min(1.0, probs[2] + probs[3]))
        conf = max(p_cloud, 1.0 - p_cloud)
        lane = self.lane_policy.assign(conf, 0.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return build_mobile_routing_decision(
            model_id=self.model_id,
            class_probabilities=probs,
            p_cloud=p_cloud,
            confidence=conf,
            aleatoric_uncertainty=normalized_shannon_entropy(probs),
            epistemic_uncertainty=0.0,
            ood_distance=0.0,
            lane=lane,
            latency_ms=elapsed_ms,
        )


# ---------------------------------------------------------------------------
# H1_proper_scoring_rlcd: Direct Composite Proper-Scoring-Rule Optimizer
# ---------------------------------------------------------------------------


class ProperScoringRlcdModel(_BaseSystemOneModel):
    """H1: Direct composite ``NLL + beta * (Brier_4 + Brier_2) + l2`` optimizer (Clef/Jev-inspired)."""

    def __init__(
        self,
        *,
        feature_space: PayloadAwareFeatureSpace,
        w: np.ndarray,
        b: np.ndarray,
        temperature: float,
        beta: float,
        l2: float,
        lane_policy: SelectiveLanePolicy,
    ) -> None:
        self.model_id = "H1_proper_scoring_rlcd"
        self.family = "H1_proper_scoring"
        self.description = (
            f"Direct composite proper-scoring optimizer (NLL + {beta:g}*Brier + {l2:g}*L2, "
            f"Brier-calibrated T={temperature:.3f}), tuned on val Brier + AURC."
        )
        self.feature_space = feature_space
        self.w_tfidf = np.ascontiguousarray(w[:, : feature_space.n_tfidf], dtype=np.float64)
        self.w_dense = np.ascontiguousarray(w[:, feature_space.n_tfidf :], dtype=np.float64)
        self.b = np.ascontiguousarray(b, dtype=np.float64)
        self.temperature = float(temperature)
        self.beta = float(beta)
        self.l2 = float(l2)
        self.lane_policy = lane_policy

    @classmethod
    def fit(
        cls,
        feature_space: PayloadAwareFeatureSpace,
        x_train: scipy.sparse.csr_matrix,
        y_train: np.ndarray,
        x_val: scipy.sparse.csr_matrix,
        y_val: np.ndarray,
    ) -> ProperScoringRlcdModel:
        y_val_bin = (y_val >= 2).astype(np.int64)
        beta_grid = (0.5, 1.0, 2.0, 4.0, 8.0)
        l2_grid = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2)

        best_obj = float("inf")
        best_tuple: tuple[np.ndarray, np.ndarray, float, float, float, np.ndarray] | None = None

        for beta in beta_grid:
            for l2 in l2_grid:
                w, b = fit_proper_scoring_multiclass(x_train, y_train, beta=beta, l2=l2)
                z_val = np.asarray(x_val @ w.T, dtype=np.float64) + b[np.newaxis, :]
                # Keep T >= 1.0 (never sharpen past raw proper-scoring optimum!)
                temp = _fit_temperature_brier(z_val, y_val, min_temp=1.0, max_temp=4.0)
                probs = stable_softmax_2d(z_val / temp)
                p_cloud = probs[:, 2] + probs[:, 3]
                conf = np.maximum(p_cloud, 1.0 - p_cloud)
                correct_bin = (p_cloud >= 0.5).astype(np.int64) == y_val_bin
                rc = compute_risk_coverage_curve(correct_bin, conf)
                obj = (
                    binary_brier(y_val_bin, p_cloud)
                    + 0.5 * multiclass_brier(y_val, probs)
                    + rc.aurc
                )
                if obj < best_obj - 1e-12:
                    best_obj = obj
                    best_tuple = (w, b, temp, beta, l2, probs)

        assert best_tuple is not None
        best_w, best_b, best_temp, best_beta, best_l2, best_probs = best_tuple
        p_cloud_val = best_probs[:, 2] + best_probs[:, 3]
        conf_val = np.maximum(p_cloud_val, 1.0 - p_cloud_val)
        corr_val = (p_cloud_val >= 0.5).astype(np.int64) == y_val_bin
        lane_policy = calibrate_selective_lane_policy(corr_val, conf_val, target_auto_acc=0.95)
        return cls(
            feature_space=feature_space,
            w=best_w,
            b=best_b,
            temperature=best_temp,
            beta=best_beta,
            l2=best_l2,
            lane_policy=lane_policy,
        )

    def raw_logits_batch(self, x_mat: scipy.sparse.csr_matrix) -> np.ndarray:
        w_full = np.hstack([self.w_tfidf, self.w_dense])
        return np.asarray(x_mat @ w_full.T, dtype=np.float64) + self.b[np.newaxis, :]

    def decide(self, prompt: str) -> SystemOneDecision:
        t0 = time.perf_counter()
        t_idx, t_vals, dense, _ = self.feature_space.featurize_single(prompt)
        logits = _linear_logits_single(self.w_tfidf, self.w_dense, self.b, t_idx, t_vals, dense)
        probs_arr = stable_softmax_1d(logits / self.temperature)
        probs = (float(probs_arr[0]), float(probs_arr[1]), float(probs_arr[2]), float(probs_arr[3]))
        p_cloud = max(0.0, min(1.0, probs[2] + probs[3]))
        conf = max(p_cloud, 1.0 - p_cloud)
        lane = self.lane_policy.assign(conf, 0.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return build_mobile_routing_decision(
            model_id=self.model_id,
            class_probabilities=probs,
            p_cloud=p_cloud,
            confidence=conf,
            aleatoric_uncertainty=normalized_shannon_entropy(probs),
            epistemic_uncertainty=0.0,
            ood_distance=0.0,
            lane=lane,
            latency_ms=elapsed_ms,
        )


# ---------------------------------------------------------------------------
# H2_factorized_noul_graph: Orthogonal Multi-Question Noul Decision Graph
# ---------------------------------------------------------------------------


def _noul_compose(
    q: np.ndarray,
) -> tuple[tuple[float, float, float, float], float, float, tuple[float, float, float, float, float]]:
    """Compose 4 independent Noul probabilities via Noisy-OR, normalized posteriors & Score."""
    q0 = float(max(0.0, min(1.0, q[0])))
    q1 = float(max(0.0, min(1.0, q[1])))
    q2 = float(max(0.0, min(1.0, q[2])))
    q3 = float(max(0.0, min(1.0, q[3])))

    # Probabilistic Noisy-OR for cloud & local branches
    p_cloud = max(0.0, min(1.0, 1.0 - (1.0 - q2) * (1.0 - q3)))
    p_local_or = max(0.0, min(1.0, 1.0 - (1.0 - q0) * (1.0 - q1)))

    # Normalized 4-class posteriors
    s = q0 + q1 + q2 + q3
    probs_4 = (0.25, 0.25, 0.25, 0.25) if s <= 1e-12 else (q0 / s, q1 / s, q2 / s, q3 / s)

    # Epistemic Noul-graph inconsistency: under-coverage (all heads low) + local/cloud conflict
    mass_gap = abs(1.0 - s)
    branch_conflict = min(p_local_or, p_cloud)
    epistemic = max(0.0, min(1.0, 0.45 * min(1.0, mass_gap) + 0.85 * branch_conflict))

    # Explicit 5-level difficulty Score distribution from orthogonal Noul propositions
    raw_levels = (
        q0 * (1.0 - q2) * (1.0 - q3) + 0.04 * (1.0 - p_cloud),
        q1 * (1.0 - q2) * (1.0 - q3) + 0.22 * q0 + 0.04 * (1.0 - p_cloud),
        0.45 * q2 * (1.0 - q3) + 0.22 * q1 + 0.30 * epistemic,
        0.55 * q2 + 0.48 * q3,
        0.52 * q3 + 0.45 * q2 * q3,
    )
    lvl_sum = sum(raw_levels)
    if lvl_sum <= 1e-12:
        score_dist = (0.2, 0.2, 0.2, 0.2, 0.2)
    else:
        score_dist = (
            raw_levels[0] / lvl_sum,
            raw_levels[1] / lvl_sum,
            raw_levels[2] / lvl_sum,
            raw_levels[3] / lvl_sum,
            raw_levels[4] / lvl_sum,
        )
    return probs_4, p_cloud, epistemic, score_dist


class FactorizedNoulGraphModel(_BaseSystemOneModel):
    """H2: 4 independent calibrated binary ``Noul`` heads + Noisy-OR + explicit ``Score``."""

    def __init__(
        self,
        *,
        feature_space: PayloadAwareFeatureSpace,
        w_heads: np.ndarray,
        b_heads: np.ndarray,
        temps: np.ndarray,
        head_betas: tuple[float, float, float, float],
        head_l2s: tuple[float, float, float, float],
        lane_policy: SelectiveLanePolicy,
    ) -> None:
        self.model_id = "H2_factorized_noul_graph"
        self.family = "H2_factorized_noul"
        self.description = (
            "Orthogonal 4-head calibrated binary Noul decision graph (BCE+beta*Brier per head) "
            "composed via Noisy-OR p_cloud = 1 - (1 - p_fresh)(1 - p_research) + explicit Score."
        )
        self.feature_space = feature_space
        self.w_tfidf = np.ascontiguousarray(w_heads[:, : feature_space.n_tfidf], dtype=np.float64)
        self.w_dense = np.ascontiguousarray(w_heads[:, feature_space.n_tfidf :], dtype=np.float64)
        self.b = np.ascontiguousarray(b_heads, dtype=np.float64)
        self.temps = np.ascontiguousarray(temps, dtype=np.float64)
        self.head_betas = head_betas
        self.head_l2s = head_l2s
        self.lane_policy = lane_policy

    @classmethod
    def fit(
        cls,
        feature_space: PayloadAwareFeatureSpace,
        x_train: scipy.sparse.csr_matrix,
        y_train: np.ndarray,
        x_val: scipy.sparse.csr_matrix,
        y_val: np.ndarray,
    ) -> FactorizedNoulGraphModel:
        beta_grid = (0.5, 1.0, 2.0, 4.0)
        l2_grid = (5e-4, 1.5e-3, 5e-3, 1.5e-2)

        w_heads = np.zeros((4, feature_space.n_features), dtype=np.float64)
        b_heads = np.zeros(4, dtype=np.float64)
        temps = np.ones(4, dtype=np.float64)
        chosen_betas: list[float] = []
        chosen_l2s: list[float] = []

        for k in range(4):
            y_tr_k = (y_train == k).astype(np.float64)
            y_va_k = (y_val == k).astype(np.float64)
            best_loss = float("inf")
            best_k: tuple[np.ndarray, float, float, float, float] | None = None

            for beta in beta_grid:
                for l2 in l2_grid:
                    wk, bk = fit_proper_scoring_binary(x_train, y_tr_k, beta=beta, l2=l2)
                    zk_val = np.asarray(x_val @ wk, dtype=np.float64) + bk
                    tk = _fit_binary_temperature_proper(zk_val, y_va_k, min_temp=0.85, max_temp=4.0)
                    pk_val = stable_sigmoid(zk_val / tk)
                    loss_k = binary_brier(y_va_k, pk_val) + 0.25 * binary_nll(y_va_k, pk_val)
                    if loss_k < best_loss - 1e-12:
                        best_loss = loss_k
                        best_k = (wk, bk, tk, beta, l2)

            assert best_k is not None
            w_heads[k] = best_k[0]
            b_heads[k] = best_k[1]
            temps[k] = best_k[2]
            chosen_betas.append(best_k[3])
            chosen_l2s.append(best_k[4])

        # Calibrate 3-lane selective policy on val
        z_val_all = np.asarray(x_val @ w_heads.T, dtype=np.float64) + b_heads[np.newaxis, :]
        q_val_all = stable_sigmoid(z_val_all / temps[np.newaxis, :])
        y_val_bin = (y_val >= 2).astype(np.int64)
        p_cloud_val = np.empty(len(y_val), dtype=np.float64)
        ep_val = np.empty(len(y_val), dtype=np.float64)
        for i in range(len(y_val)):
            _, pc, ep, _ = _noul_compose(q_val_all[i])
            p_cloud_val[i] = pc
            ep_val[i] = ep
        conf_val = np.maximum(p_cloud_val, 1.0 - p_cloud_val)
        corr_val = (p_cloud_val >= 0.5).astype(np.int64) == y_val_bin
        lane_policy = calibrate_selective_lane_policy(
            corr_val, conf_val, ep_val, target_auto_acc=0.95
        )
        return cls(
            feature_space=feature_space,
            w_heads=w_heads,
            b_heads=b_heads,
            temps=temps,
            head_betas=(chosen_betas[0], chosen_betas[1], chosen_betas[2], chosen_betas[3]),
            head_l2s=(chosen_l2s[0], chosen_l2s[1], chosen_l2s[2], chosen_l2s[3]),
            lane_policy=lane_policy,
        )

    def raw_logits_batch(self, x_mat: scipy.sparse.csr_matrix) -> np.ndarray:
        w_full = np.hstack([self.w_tfidf, self.w_dense])
        return np.asarray(x_mat @ w_full.T, dtype=np.float64) + self.b[np.newaxis, :]

    def decide(self, prompt: str) -> SystemOneDecision:
        t0 = time.perf_counter()
        t_idx, t_vals, dense, _ = self.feature_space.featurize_single(prompt)
        logits = _linear_logits_single(self.w_tfidf, self.w_dense, self.b, t_idx, t_vals, dense)
        q = stable_sigmoid(logits / self.temps)
        probs_4, p_cloud, epistemic, score_dist = _noul_compose(q)
        conf = max(p_cloud, 1.0 - p_cloud)
        lane = self.lane_policy.assign(conf, epistemic)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return build_mobile_routing_decision(
            model_id=self.model_id,
            class_probabilities=probs_4,
            p_cloud=p_cloud,
            confidence=conf,
            aleatoric_uncertainty=normalized_shannon_entropy(probs_4),
            epistemic_uncertainty=epistemic,
            ood_distance=0.0,
            lane=lane,
            latency_ms=elapsed_ms,
            noul_probabilities={
                "is_local_transform": float(q[0]),
                "needs_live_web": float(q[2]),
                "needs_deep_reasoning": float(q[3]),
            },
            difficulty_level_probabilities=score_dist,
        )


# ---------------------------------------------------------------------------
# H3_epistemic_sngp_distance: Distance-Aware Epistemic Logit Shrinkage (SNGP)
# ---------------------------------------------------------------------------


def _fit_sngp_damping_params(
    z_calib: np.ndarray,
    y_calib: np.ndarray,
    d_tfidf_calib: np.ndarray,
    d_dense_calib: np.ndarray,
    distance_estimator: DualSpaceDistanceEstimator,
    *,
    min_gamma: float = 0.05,
) -> tuple[float, float, float]:
    """Fit ``(temperature, gamma, w_dense)`` strictly on calibration logits & manifold distances."""
    y_bin = (y_calib >= 2).astype(np.float64)

    best_loss = float("inf")
    best_params = (1.0, 0.25, 0.25)

    for w_dense in (0.10, 0.25, 0.50):
        sigma2 = distance_estimator.epistemic_variance(d_tfidf_calib, d_dense_calib, w_dense=w_dense)

        def obj(vec: np.ndarray, sigma2_arr: np.ndarray = sigma2) -> float:
            temp = float(vec[0])
            gamma = float(vec[1])
            scale = np.sqrt(1.0 + gamma * sigma2_arr)[:, np.newaxis]
            probs = stable_softmax_2d((z_calib / temp) / scale)
            p_cloud = probs[:, 2] + probs[:, 3]
            return (
                binary_brier(y_bin, p_cloud)
                + 0.5 * multiclass_brier(y_calib, probs)
                + 0.20 * binary_nll(y_bin, p_cloud)
            )

        res = scipy.optimize.minimize(
            obj,
            x0=np.asarray([1.0, 0.35], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(0.70, 4.0), (min_gamma, 6.0)],
        )
        val_loss = float(res.fun)
        if val_loss < best_loss - 1e-12:
            best_loss = val_loss
            best_params = (float(res.x[0]), float(res.x[1]), float(w_dense))

    return best_params


class EpistemicSngpDistanceModel(_BaseSystemOneModel):
    """H3: Distance-aware epistemic logit shrinkage (SNGP / RBF manifold density)."""

    def __init__(
        self,
        *,
        feature_space: PayloadAwareFeatureSpace,
        distance_estimator: DualSpaceDistanceEstimator,
        w: np.ndarray,
        b: np.ndarray,
        temperature: float,
        gamma: float,
        w_dense_dist: float,
        lane_policy: SelectiveLanePolicy,
    ) -> None:
        self.model_id = "H3_epistemic_sngp_distance"
        self.family = "H3_epistemic_sngp"
        self.description = (
            f"Distance-aware epistemic logit damping (SNGP k=5 TF-IDF cosine + dense Mahalanobis, "
            f"T={temperature:.3f}, gamma={gamma:.3f}) feeding epistemic uncertainty into 3-lane gate."
        )
        self.feature_space = feature_space
        self.distance_estimator = distance_estimator
        self.w_tfidf = np.ascontiguousarray(w[:, : feature_space.n_tfidf], dtype=np.float64)
        self.w_dense = np.ascontiguousarray(w[:, feature_space.n_tfidf :], dtype=np.float64)
        self.b = np.ascontiguousarray(b, dtype=np.float64)
        self.temperature = float(temperature)
        self.gamma = float(gamma)
        self.w_dense_dist = float(w_dense_dist)
        self.lane_policy = lane_policy

    @classmethod
    def fit(
        cls,
        feature_space: PayloadAwareFeatureSpace,
        distance_estimator: DualSpaceDistanceEstimator,
        base_model: V3MleTempBaselineModel,
        x_train: scipy.sparse.csr_matrix,
        x_train_tfidf: scipy.sparse.csr_matrix,
        x_train_dense: np.ndarray,
        y_train: np.ndarray,
        x_val: scipy.sparse.csr_matrix,
        x_val_tfidf: scipy.sparse.csr_matrix,
        x_val_dense: np.ndarray,
        y_val: np.ndarray,
        *,
        seed: int = RANDOM_SEED,
    ) -> EpistemicSngpDistanceModel:
        # Collect strictly out-of-fold train logits + train-vs-fold distances + val logits + val distances
        # so gamma learns genuine distance-vs-error scaling with zero self-distance bias or test leakage!
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof_logits = np.zeros((len(y_train), 4), dtype=np.float64)
        for tr_i, oof_i in skf.split(np.zeros(len(y_train)), y_train):
            clf_fold = LogisticRegression(
                solver="lbfgs",
                C=base_model.selected_c,
                max_iter=2000,
                random_state=seed,
            )
            clf_fold.fit(x_train[tr_i], y_train[tr_i])
            oof_logits[oof_i] = np.asarray(clf_fold.decision_function(x_train[oof_i]), dtype=np.float64)

        d_tfidf_tr_loo, d_dense_tr_loo = distance_estimator.distances_batch(
            x_train_tfidf, x_train_dense, exclude_self=True
        )
        z_val = base_model.raw_logits_batch(x_val)
        d_tfidf_val, d_dense_val = distance_estimator.distances_batch(x_val_tfidf, x_val_dense)

        z_calib = np.vstack([oof_logits, z_val])
        y_calib = np.concatenate([y_train, y_val])
        d_t_calib = np.concatenate([d_tfidf_tr_loo, d_tfidf_val])
        d_d_calib = np.concatenate([d_dense_tr_loo, d_dense_val])

        temp, gamma, w_dense_dist = _fit_sngp_damping_params(
            z_calib,
            y_calib,
            d_t_calib,
            d_d_calib,
            distance_estimator,
            min_gamma=0.10,
        )

        # Calibrate 3-lane policy strictly on val (136)
        sigma2_val = distance_estimator.epistemic_variance(
            d_tfidf_val, d_dense_val, w_dense=w_dense_dist
        )
        damping_val = np.sqrt(1.0 + gamma * sigma2_val)
        probs_val = stable_softmax_2d((z_val / temp) / damping_val[:, np.newaxis])
        p_cloud_val = probs_val[:, 2] + probs_val[:, 3]
        conf_val = np.maximum(p_cloud_val, 1.0 - p_cloud_val)
        ep_val = 1.0 - 1.0 / damping_val
        y_val_bin = (y_val >= 2).astype(np.int64)
        corr_val = (p_cloud_val >= 0.5).astype(np.int64) == y_val_bin

        lane_policy = calibrate_selective_lane_policy(
            corr_val, conf_val, ep_val, target_auto_acc=0.95, epistemic_defer_quantile=0.92
        )

        w_full = np.hstack([base_model.w_tfidf, base_model.w_dense])
        return cls(
            feature_space=feature_space,
            distance_estimator=distance_estimator,
            w=w_full,
            b=base_model.b,
            temperature=temp,
            gamma=gamma,
            w_dense_dist=w_dense_dist,
            lane_policy=lane_policy,
        )

    def decide(self, prompt: str) -> SystemOneDecision:
        t0 = time.perf_counter()
        t_idx, t_vals, dense, raw_norm = self.feature_space.featurize_single(prompt)
        raw_logits = _linear_logits_single(self.w_tfidf, self.w_dense, self.b, t_idx, t_vals, dense)
        d_tfidf, d_dense = self.distance_estimator.distances_single(t_idx, t_vals, dense, raw_norm)
        sigma2 = float(
            self.distance_estimator.epistemic_variance(d_tfidf, d_dense, w_dense=self.w_dense_dist)
        )
        damping = math.sqrt(1.0 + self.gamma * sigma2)
        damped_logits = (raw_logits / self.temperature) / damping
        probs_arr = stable_softmax_1d(damped_logits)
        probs = (float(probs_arr[0]), float(probs_arr[1]), float(probs_arr[2]), float(probs_arr[3]))
        p_cloud = max(0.0, min(1.0, probs[2] + probs[3]))
        conf = max(p_cloud, 1.0 - p_cloud)
        epistemic = max(0.0, min(1.0, 1.0 - 1.0 / damping))
        ood_dist = self.distance_estimator.combined_ood_distance(d_tfidf, d_dense)
        lane = self.lane_policy.assign(conf, epistemic)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return build_mobile_routing_decision(
            model_id=self.model_id,
            class_probabilities=probs,
            p_cloud=p_cloud,
            confidence=conf,
            aleatoric_uncertainty=normalized_shannon_entropy(probs),
            epistemic_uncertainty=epistemic,
            ood_distance=ood_dist,
            lane=lane,
            latency_ms=elapsed_ms,
        )


# ---------------------------------------------------------------------------
# H4_bootstrap_epistemic_ensemble: M=15 Bagged Proper-Scoring Ensemble
# ---------------------------------------------------------------------------


def _fit_bootstrapped_ensemble_weights(
    x_train: scipy.sparse.csr_matrix,
    y_train: np.ndarray,
    *,
    n_tfidf: int,
    n_dense: int,
    n_members: int = 15,
    max_features: float = 0.80,
    beta: float = 2.0,
    l2: float = 3e-3,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit ``M`` stratified-bootstrapped feature-subsampled proper-scoring linear heads."""
    n_features = n_tfidf + n_dense
    w_all = np.zeros((n_members, 4, n_features), dtype=np.float64)
    b_all = np.zeros((n_members, 4), dtype=np.float64)

    class_indices = [np.where(y_train == k)[0] for k in range(4)]
    k_tfidf = max(1, int(round(max_features * n_tfidf)))
    k_dense = max(1, int(round(max_features * n_dense)))

    for m in range(n_members):
        rng = np.random.default_rng(seed + m)
        # Stratified bootstrap sample preserving exact class balance
        boot_parts = [rng.choice(idxs, size=len(idxs), replace=True) for idxs in class_indices]
        boot_idx = np.concatenate(boot_parts)

        # Random 80% feature subspace mask across TF-IDF and dense blocks
        tfidf_cols = np.sort(rng.choice(n_tfidf, size=k_tfidf, replace=False))
        dense_cols = n_tfidf + np.sort(rng.choice(n_dense, size=k_dense, replace=False))
        active_cols = np.concatenate([tfidf_cols, dense_cols])

        x_sub = x_train[boot_idx][:, active_cols].tocsr()
        y_sub = y_train[boot_idx]

        w_sub, b_sub = fit_proper_scoring_multiclass(x_sub, y_sub, beta=beta, l2=l2, max_iter=200)
        w_all[m][:, active_cols] = w_sub
        b_all[m] = b_sub

    return w_all, b_all


def _ensemble_entropy_decomposition(
    member_probs: np.ndarray,
) -> tuple[np.ndarray, float, float, float]:
    """Decompose ``(M, 4)`` member probabilities into ``(p_bar, H_total, H_aleatoric, H_epistemic)``."""
    p_bar = np.mean(member_probs, axis=0)
    h_total = normalized_shannon_entropy([float(v) for v in p_bar])
    clipped = np.clip(member_probs, 1e-12, 1.0)
    member_entropies = -np.sum(clipped * np.log(clipped), axis=1) / _LOG_4
    h_aleatoric = float(max(0.0, min(1.0, float(np.mean(member_entropies)))))
    h_epistemic = float(max(0.0, min(1.0, h_total - h_aleatoric)))
    return p_bar, h_total, h_aleatoric, h_epistemic


class BootstrapEpistemicEnsembleModel(_BaseSystemOneModel):
    """H4: ``M=15`` bootstrapped proper-scoring ensemble with Aleatoric/Epistemic MI decomposition."""

    def __init__(
        self,
        *,
        feature_space: PayloadAwareFeatureSpace,
        w_members: np.ndarray,
        b_members: np.ndarray,
        temperature: float,
        alpha: float,
        lane_policy: SelectiveLanePolicy,
    ) -> None:
        self.n_members = int(w_members.shape[0])
        self.model_id = "H4_bootstrap_epistemic_ensemble"
        self.family = "H4_bootstrap_ensemble"
        self.description = (
            f"M={self.n_members} stratified-bootstrap proper-scoring ensemble (80% feature subspace, "
            f"T={temperature:.3f}, alpha={alpha:.2f}) with Aleatoric vs. Epistemic JSD/MI decomposition."
        )
        self.feature_space = feature_space
        # Flatten (M, 4, D) -> (4*M, D) for single vectorized <0.1ms sparse-indexed matmul
        flat_w = w_members.reshape(self.n_members * 4, feature_space.n_features)
        self.w_tfidf_flat = np.ascontiguousarray(flat_w[:, : feature_space.n_tfidf], dtype=np.float64)
        self.w_dense_flat = np.ascontiguousarray(flat_w[:, feature_space.n_tfidf :], dtype=np.float64)
        self.b_flat = np.ascontiguousarray(b_members.reshape(self.n_members * 4), dtype=np.float64)
        self.temperature = float(temperature)
        self.alpha = float(alpha)
        self.lane_policy = lane_policy

    @classmethod
    def fit(
        cls,
        feature_space: PayloadAwareFeatureSpace,
        x_train: scipy.sparse.csr_matrix,
        y_train: np.ndarray,
        x_val: scipy.sparse.csr_matrix,
        y_val: np.ndarray,
        *,
        n_members: int = 15,
        seed: int = RANDOM_SEED,
    ) -> BootstrapEpistemicEnsembleModel:
        w_members, b_members = _fit_bootstrapped_ensemble_weights(
            x_train,
            y_train,
            n_tfidf=feature_space.n_tfidf,
            n_dense=feature_space.n_dense,
            n_members=n_members,
            max_features=0.80,
            beta=2.0,
            l2=2e-3,
            seed=seed,
        )

        # Compute validation member logits (N_val, M, 4)
        n_val = len(y_val)
        z_val = np.empty((n_val, n_members, 4), dtype=np.float64)
        for m in range(n_members):
            z_val[:, m, :] = np.asarray(x_val @ w_members[m].T, dtype=np.float64) + b_members[m]

        y_val_bin = (y_val >= 2).astype(np.int64)

        # Tune shared ensemble temperature minimizing validation Brier (T >= 0.85 to avoid sharpening)
        def temp_obj(temp: float) -> float:
            p_m = np.empty_like(z_val)
            for m in range(n_members):
                p_m[:, m, :] = stable_softmax_2d(z_val[:, m, :] / temp)
            p_bar = np.mean(p_m, axis=1)
            p_cloud = p_bar[:, 2] + p_bar[:, 3]
            return binary_brier(y_val_bin, p_cloud) + 0.5 * multiclass_brier(y_val, p_bar)

        res_t = scipy.optimize.minimize_scalar(
            temp_obj, bounds=(0.85, 4.0), method="bounded", options={"xatol": 1e-6}
        )
        best_temp = float(res_t.x)

        p_val_m = np.empty_like(z_val)
        for m in range(n_members):
            p_val_m[:, m, :] = stable_softmax_2d(z_val[:, m, :] / best_temp)

        p_bar_val = np.mean(p_val_m, axis=1)
        p_cloud_val = p_bar_val[:, 2] + p_bar_val[:, 3]
        corr_bin = (p_cloud_val >= 0.5).astype(np.int64) == y_val_bin

        h_alea = np.empty(n_val, dtype=np.float64)
        h_epis = np.empty(n_val, dtype=np.float64)
        for i in range(n_val):
            _, _, ha, he = _ensemble_entropy_decomposition(p_val_m[i])
            h_alea[i] = ha
            h_epis[i] = he

        # Tune epistemic penalty alpha strictly on val AURC
        best_alpha = 2.0
        best_aurc = float("inf")
        for alpha_cand in (0.5, 1.0, 2.0, 3.0, 5.0, 8.0):
            conf_cand = np.clip(1.0 - (h_alea + alpha_cand * h_epis), 0.0, 1.0)
            rc = compute_risk_coverage_curve(corr_bin, conf_cand)
            if rc.aurc < best_aurc - 1e-12:
                best_aurc = rc.aurc
                best_alpha = float(alpha_cand)

        conf_val = np.clip(1.0 - (h_alea + best_alpha * h_epis), 0.0, 1.0)
        lane_policy = calibrate_selective_lane_policy(
            corr_bin,
            conf_val,
            h_epis,
            target_auto_acc=0.95,
            min_auto_tau=0.55,
            max_auto_tau=0.90,
            epistemic_defer_quantile=0.92,
        )
        return cls(
            feature_space=feature_space,
            w_members=w_members,
            b_members=b_members,
            temperature=best_temp,
            alpha=best_alpha,
            lane_policy=lane_policy,
        )

    def decide(self, prompt: str) -> SystemOneDecision:
        t0 = time.perf_counter()
        t_idx, t_vals, dense, _ = self.feature_space.featurize_single(prompt)
        flat_logits = _linear_logits_single(
            self.w_tfidf_flat, self.w_dense_flat, self.b_flat, t_idx, t_vals, dense
        )
        member_logits = flat_logits.reshape(self.n_members, 4) / self.temperature
        member_probs = stable_softmax_2d(member_logits)

        p_bar, _, h_aleatoric, h_epistemic = _ensemble_entropy_decomposition(member_probs)
        probs = (float(p_bar[0]), float(p_bar[1]), float(p_bar[2]), float(p_bar[3]))
        p_cloud = max(0.0, min(1.0, probs[2] + probs[3]))
        conf = max(0.0, min(1.0, 1.0 - (h_aleatoric + self.alpha * h_epistemic)))
        lane = self.lane_policy.assign(conf, h_epistemic)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return build_mobile_routing_decision(
            model_id=self.model_id,
            class_probabilities=probs,
            p_cloud=p_cloud,
            confidence=conf,
            aleatoric_uncertainty=h_aleatoric,
            epistemic_uncertainty=h_epistemic,
            ood_distance=0.0,
            lane=lane,
            latency_ms=elapsed_ms,
        )


# ---------------------------------------------------------------------------
# H5_mobile_system_one_synergy: Unified Mobile System-One Synergy
# ---------------------------------------------------------------------------


class MobileSystemOneSynergyModel(_BaseSystemOneModel):
    """H5: Unified Mobile System-One Synergy (H1 proper-scoring + H2 Nouls + H3 SNGP + H4 sub-heads)."""

    def __init__(
        self,
        *,
        feature_space: PayloadAwareFeatureSpace,
        distance_estimator: DualSpaceDistanceEstimator,
        h1_model: ProperScoringRlcdModel,
        h2_model: FactorizedNoulGraphModel,
        w_sub_ens: np.ndarray,
        b_sub_ens: np.ndarray,
        sub_ens_temp: float,
        gamma: float,
        w_dense_dist: float,
        w_noul: float,
        w_ens: float,
        epistemic_conf_penalty: float,
        lane_policy: SelectiveLanePolicy,
    ) -> None:
        self.n_sub_members = int(w_sub_ens.shape[0])
        self.model_id = "H5_mobile_system_one_synergy"
        self.family = "H5_system_one_synergy"
        self.description = (
            f"Mobile System-One Synergy combining H1 proper-scoring + H2 orthogonal Nouls "
            f"(w={w_noul:.2f}) + H3 SNGP distance damping (gamma={gamma:.2f}) + "
            f"M={self.n_sub_members} sub-head JSD disagreement (w={w_ens:.2f}) + val-95% 3-lane gate."
        )
        self.feature_space = feature_space
        self.distance_estimator = distance_estimator
        self.h1 = h1_model
        self.h2 = h2_model

        flat_w = w_sub_ens.reshape(self.n_sub_members * 4, feature_space.n_features)
        self.w_sub_tfidf = np.ascontiguousarray(flat_w[:, : feature_space.n_tfidf], dtype=np.float64)
        self.w_sub_dense = np.ascontiguousarray(flat_w[:, feature_space.n_tfidf :], dtype=np.float64)
        self.b_sub_flat = np.ascontiguousarray(
            b_sub_ens.reshape(self.n_sub_members * 4), dtype=np.float64
        )
        self.sub_ens_temp = float(sub_ens_temp)
        self.gamma = float(gamma)
        self.w_dense_dist = float(w_dense_dist)
        self.w_noul = float(w_noul)
        self.w_ens = float(w_ens)
        self.w_flat = float(max(0.0, 1.0 - w_noul - w_ens))
        self.epistemic_conf_penalty = float(epistemic_conf_penalty)
        self.lane_policy = lane_policy

    @classmethod
    def fit(
        cls,
        feature_space: PayloadAwareFeatureSpace,
        distance_estimator: DualSpaceDistanceEstimator,
        h1_model: ProperScoringRlcdModel,
        h2_model: FactorizedNoulGraphModel,
        h3_model: EpistemicSngpDistanceModel,
        x_train: scipy.sparse.csr_matrix,
        y_train: np.ndarray,
        x_val: scipy.sparse.csr_matrix,
        x_val_tfidf: scipy.sparse.csr_matrix,
        x_val_dense: np.ndarray,
        y_val: np.ndarray,
        *,
        n_sub_members: int = 5,
        seed: int = RANDOM_SEED,
    ) -> MobileSystemOneSynergyModel:
        # Lightweight M=5 bootstrapped proper-scoring sub-heads for fast epistemic disagreement
        w_sub, b_sub = _fit_bootstrapped_ensemble_weights(
            x_train,
            y_train,
            n_tfidf=feature_space.n_tfidf,
            n_dense=feature_space.n_dense,
            n_members=n_sub_members,
            max_features=0.80,
            beta=h1_model.beta,
            l2=max(1e-3, h1_model.l2),
            seed=seed + 100,
        )

        n_val = len(y_val)
        y_val_bin = (y_val >= 2).astype(np.int64)
        z_h1_val = h1_model.raw_logits_batch(x_val) / h1_model.temperature
        z_h2_val = h2_model.raw_logits_batch(x_val) / h2_model.temps[np.newaxis, :]
        z_sub_val = np.empty((n_val, n_sub_members, 4), dtype=np.float64)
        for m in range(n_sub_members):
            z_sub_val[:, m, :] = np.asarray(x_val @ w_sub[m].T, dtype=np.float64) + b_sub[m]
        sub_temp = h1_model.temperature

        d_tfidf_val, d_dense_val = distance_estimator.distances_batch(x_val_tfidf, x_val_dense)
        w_dense_dist = h3_model.w_dense_dist
        sigma2_val = distance_estimator.epistemic_variance(
            d_tfidf_val, d_dense_val, w_dense=w_dense_dist
        )

        # Tune (gamma_mult, w_noul, w_ens, ep_penalty) strictly on val Brier + AURC
        best_score = float("inf")
        best_cfg = (h3_model.gamma, 0.25, 0.25, 0.20)
        best_val_arrays: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

        gamma_candidates = sorted(
            {max(0.15, h3_model.gamma * 0.75), max(0.25, h3_model.gamma), max(0.45, h3_model.gamma * 1.5)}
        )
        blend_candidates = (
            (0.20, 0.20),
            (0.25, 0.25),
            (0.30, 0.20),
            (0.20, 0.35),
            (0.35, 0.25),
        )
        penalty_candidates = (0.10, 0.25, 0.40)

        for gamma in gamma_candidates:
            damping = np.sqrt(1.0 + gamma * sigma2_val)
            p_flat_all = stable_softmax_2d(z_h1_val / damping[:, np.newaxis])
            q_noul_all = stable_sigmoid(z_h2_val / damping[:, np.newaxis])
            p_sub_all = np.empty_like(z_sub_val)
            for m in range(n_sub_members):
                p_sub_all[:, m, :] = stable_softmax_2d(
                    (z_sub_val[:, m, :] / sub_temp) / damping[:, np.newaxis]
                )

            p_noul_4 = np.empty((n_val, 4), dtype=np.float64)
            p_cloud_noul = np.empty(n_val, dtype=np.float64)
            ep_noul = np.empty(n_val, dtype=np.float64)
            for i in range(n_val):
                p4, pc, ep_g, _ = _noul_compose(q_noul_all[i])
                p_noul_4[i] = p4
                p_cloud_noul[i] = pc
                ep_noul[i] = ep_g

            p_ens_mean = np.mean(p_sub_all, axis=1)
            ep_dist = 1.0 - 1.0 / damping

            # Sub-head JSD across [flat, noul, sub_members...]
            ep_jsd = np.empty(n_val, dtype=np.float64)
            for i in range(n_val):
                stack_i = np.vstack([p_flat_all[i : i + 1], p_noul_4[i : i + 1], p_sub_all[i]])
                _, _, _, jsd_i = _ensemble_entropy_decomposition(stack_i)
                ep_jsd[i] = jsd_i

            ep_total = np.clip(0.55 * ep_dist + 0.30 * np.minimum(1.0, 2.5 * ep_jsd) + 0.15 * ep_noul, 0.0, 1.0)

            for w_noul, w_ens in blend_candidates:
                w_flat = 1.0 - w_noul - w_ens
                p_fused = w_flat * p_flat_all + w_noul * p_noul_4 + w_ens * p_ens_mean
                p_fused = p_fused / np.sum(p_fused, axis=1, keepdims=True)
                p_cloud_fused = (
                    w_flat * (p_flat_all[:, 2] + p_flat_all[:, 3])
                    + w_noul * p_cloud_noul
                    + w_ens * (p_ens_mean[:, 2] + p_ens_mean[:, 3])
                )
                corr_bin = (p_cloud_fused >= 0.5).astype(np.int64) == y_val_bin
                base_conf = np.maximum(p_cloud_fused, 1.0 - p_cloud_fused)
                b_loss = binary_brier(y_val_bin, p_cloud_fused) + 0.5 * multiclass_brier(y_val, p_fused)

                for ep_pen in penalty_candidates:
                    conf = np.clip(base_conf * (1.0 - ep_pen * ep_total), 0.0, 1.0)
                    rc = compute_risk_coverage_curve(corr_bin, conf)
                    score = b_loss + rc.aurc
                    if score < best_score - 1e-12:
                        best_score = score
                        best_cfg = (gamma, w_noul, w_ens, ep_pen)
                        best_val_arrays = (corr_bin, conf, ep_total)

        assert best_val_arrays is not None
        best_gamma, best_w_noul, best_w_ens, best_ep_pen = best_cfg
        corr_val, conf_val, ep_val = best_val_arrays

        lane_policy = calibrate_selective_lane_policy(
            corr_val,
            conf_val,
            ep_val,
            target_auto_acc=0.95,
            min_auto_tau=0.68,
            max_auto_tau=0.92,
            epistemic_defer_quantile=0.90,
        )
        return cls(
            feature_space=feature_space,
            distance_estimator=distance_estimator,
            h1_model=h1_model,
            h2_model=h2_model,
            w_sub_ens=w_sub,
            b_sub_ens=b_sub,
            sub_ens_temp=sub_temp,
            gamma=best_gamma,
            w_dense_dist=w_dense_dist,
            w_noul=best_w_noul,
            w_ens=best_w_ens,
            epistemic_conf_penalty=best_ep_pen,
            lane_policy=lane_policy,
        )

    def decide(self, prompt: str) -> SystemOneDecision:
        t0 = time.perf_counter()
        t_idx, t_vals, dense, raw_norm = self.feature_space.featurize_single(prompt)

        # 1. Dual-space manifold distance -> analytical probit damping factor
        d_tfidf, d_dense = self.distance_estimator.distances_single(t_idx, t_vals, dense, raw_norm)
        sigma2 = float(
            self.distance_estimator.epistemic_variance(d_tfidf, d_dense, w_dense=self.w_dense_dist)
        )
        damping = math.sqrt(1.0 + self.gamma * sigma2)
        ep_dist = max(0.0, min(1.0, 1.0 - 1.0 / damping))
        ood_dist = self.distance_estimator.combined_ood_distance(d_tfidf, d_dense)

        # 2. H1 proper-scoring flat head (distance-damped)
        z_flat = _linear_logits_single(
            self.h1.w_tfidf, self.h1.w_dense, self.h1.b, t_idx, t_vals, dense
        )
        p_flat = stable_softmax_1d((z_flat / self.h1.temperature) / damping)

        # 3. H2 orthogonal Noul heads (distance-damped) + Noisy-OR + explicit Score
        z_noul = _linear_logits_single(
            self.h2.w_tfidf, self.h2.w_dense, self.h2.b, t_idx, t_vals, dense
        )
        q_noul = stable_sigmoid((z_noul / self.h2.temps) / damping)
        p_noul_4, p_cloud_noul, ep_noul, score_dist = _noul_compose(q_noul)
        p_noul_arr = np.asarray(p_noul_4, dtype=np.float64)

        # 4. Lightweight M=5 proper-scoring sub-head ensemble (distance-damped)
        flat_sub_logits = _linear_logits_single(
            self.w_sub_tfidf, self.w_sub_dense, self.b_sub_flat, t_idx, t_vals, dense
        )
        sub_probs = stable_softmax_2d(
            (flat_sub_logits.reshape(self.n_sub_members, 4) / self.sub_ens_temp) / damping
        )
        p_ens_mean = np.mean(sub_probs, axis=0)

        # 5. Sub-head Jensen-Shannon epistemic disagreement across all heads
        all_heads = np.vstack([p_flat[np.newaxis, :], p_noul_arr[np.newaxis, :], sub_probs])
        _, _, h_aleatoric, ep_jsd = _ensemble_entropy_decomposition(all_heads)
        epistemic = max(
            0.0,
            min(1.0, 0.55 * ep_dist + 0.30 * min(1.0, 2.5 * ep_jsd) + 0.15 * ep_noul),
        )

        # 6. Fused calibrated posteriors & selective confidence
        p_fused = self.w_flat * p_flat + self.w_noul * p_noul_arr + self.w_ens * p_ens_mean
        p_fused = p_fused / float(np.sum(p_fused))
        probs = (float(p_fused[0]), float(p_fused[1]), float(p_fused[2]), float(p_fused[3]))

        p_cloud_flat = float(p_flat[2] + p_flat[3])
        p_cloud_ens = float(p_ens_mean[2] + p_ens_mean[3])
        p_cloud = max(
            0.0,
            min(1.0, self.w_flat * p_cloud_flat + self.w_noul * p_cloud_noul + self.w_ens * p_cloud_ens),
        )
        base_conf = max(p_cloud, 1.0 - p_cloud)
        conf = max(0.0, min(1.0, base_conf * (1.0 - self.epistemic_conf_penalty * epistemic)))
        lane = self.lane_policy.assign(conf, epistemic)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return build_mobile_routing_decision(
            model_id=self.model_id,
            class_probabilities=probs,
            p_cloud=p_cloud,
            confidence=conf,
            aleatoric_uncertainty=h_aleatoric,
            epistemic_uncertainty=epistemic,
            ood_distance=ood_dist,
            lane=lane,
            latency_ms=elapsed_ms,
            noul_probabilities={
                "is_local_transform": float(q_noul[0]),
                "needs_live_web": float(q_noul[2]),
                "needs_deep_reasoning": float(q_noul[3]),
            },
            difficulty_level_probabilities=score_dist,
        )


# ---------------------------------------------------------------------------
# Factory building all H0-H5 hypotheses strictly on router_train_val.jsonl
# ---------------------------------------------------------------------------


def build_all_hypotheses(
    dataset_path: Path | str | None = None,
    *,
    artifacts_dir: Path | str | None = None,
    seed: int = RANDOM_SEED,
) -> list[SystemOneModel]:
    """Build and train all 7 System-One hypothesis models (H0-H5) with zero leakage."""
    train_records, val_records = load_train_val_split(dataset_path, seed=seed)
    train_prompts = [r.prompt for r in train_records]
    val_prompts = [r.prompt for r in val_records]
    y_train = np.asarray([CLASS_TO_IDX[r.intent_class] for r in train_records], dtype=np.int64)
    y_val = np.asarray([CLASS_TO_IDX[r.intent_class] for r in val_records], dtype=np.int64)

    feature_space, x_train, x_train_tfidf, x_train_dense = PayloadAwareFeatureSpace.fit(
        train_prompts
    )
    x_val, x_val_tfidf, x_val_dense = feature_space.transform_batch(val_prompts)

    distance_estimator = DualSpaceDistanceEstimator.fit(
        x_train_tfidf, x_train_dense, x_val_tfidf, x_val_dense, k=5
    )

    h0_v1 = FrozenV1BaselineModel(artifacts_dir=artifacts_dir)
    h0_v3, _, _ = V3MleTempBaselineModel.fit(
        feature_space, x_train, y_train, x_val, y_val, seed=seed
    )
    h1_rlcd = ProperScoringRlcdModel.fit(feature_space, x_train, y_train, x_val, y_val)
    h2_noul = FactorizedNoulGraphModel.fit(feature_space, x_train, y_train, x_val, y_val)
    h3_sngp = EpistemicSngpDistanceModel.fit(
        feature_space,
        distance_estimator,
        h0_v3,
        x_train,
        x_train_tfidf,
        x_train_dense,
        y_train,
        x_val,
        x_val_tfidf,
        x_val_dense,
        y_val,
        seed=seed,
    )
    h4_ens = BootstrapEpistemicEnsembleModel.fit(
        feature_space, x_train, y_train, x_val, y_val, n_members=15, seed=seed
    )
    h5_syn = MobileSystemOneSynergyModel.fit(
        feature_space,
        distance_estimator,
        h1_rlcd,
        h2_noul,
        h3_sngp,
        x_train,
        y_train,
        x_val,
        x_val_tfidf,
        x_val_dense,
        y_val,
        n_sub_members=5,
        seed=seed,
    )

    return [h0_v1, h0_v3, h1_rlcd, h2_noul, h3_sngp, h4_ens, h5_syn]
