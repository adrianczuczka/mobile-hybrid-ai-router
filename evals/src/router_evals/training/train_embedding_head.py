"""Production trainer & CLI for calibrated semantic embedding `.head` artifacts.

Reads precomputed dense embeddings from JSONL (``{"id": "...", "embedding": [...]}``,
for example exported from on-device EmbeddingGemma or offline Model2Vec), aligns them
strictly against ``evals/datasets/router_train_val.jsonl``, fits a temperature-calibrated
4-class Multinomial Logistic Regression linear head on an 80% train / 20% val stratified
split (``seed=42``), attaches a MediaPipe-style canary vector, verifies ``<= 1e-12``
parity against :class:`router_core.semantic_interfaces.EmbeddingLinearRouterClassifier`,
and writes a SHA-256-stamped JSON artifact loadable directly into
:class:`router_core.semantic_interfaces.EmbeddingHeadSpec`.

Zero fake or random embeddings are ever synthesized in production paths; missing or
malformed embedding rows fail fast.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from router_core.features import (
    DEFAULT_CUE_LISTS,
    DENSE_FEATURE_NAMES,
    extract_dense_features,
)
from router_core.model_loader import stamp_model_sha256_json, verify_model_sha256_text
from router_core.semantic_interfaces import (
    EmbeddingHeadSpec,
    EmbeddingLinearRouterClassifier,
    l2_normalize,
)
from router_core.types import (
    ArtifactValidationError,
    DenseFeatureSpec,
    ModelIntegrityError,
)
from router_evals.dataset import (
    CANONICAL_CLASSES,
    DEFAULT_TRAIN_VAL_PATH,
    compute_file_sha256,
    load_train_val_dataset,
)
from router_evals.training.train_router import (
    C_GRID,
    CLASS_TO_IDX,
    RANDOM_SEED,
    evaluate_predictions,
    fit_temperature,
    stable_softmax,
)

EMBEDDING_HEAD_SCHEMA_VERSION: str = "1.0.0"
EMBEDDING_HEAD_ARCHITECTURE: str = "embedding_linear_head_multinomial_logreg"
DEFAULT_CANARY_MIN_COSINE: float = 0.95
DEFAULT_DENSE_Z_CLIP: float = 3.0


def _validate_embedding_vector(raw: Any, label: str) -> tuple[float, ...]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) == 0:
        raise ValueError(f"{label} must be a non-empty list of finite floats.")
    vals: list[float] = []
    for idx, elem in enumerate(raw):
        if isinstance(elem, bool) or not isinstance(elem, (int, float)):
            raise ValueError(f"{label}[{idx}] must be numeric, got {type(elem).__name__}.")
        f = float(elem)
        if not math.isfinite(f):
            raise ValueError(f"{label}[{idx}] must be finite, got {elem!r}.")
        vals.append(f)
    return tuple(vals)


def load_embeddings_jsonl(path: Path | str) -> tuple[dict[str, tuple[float, ...]], int]:
    """Load and strictly validate precomputed embeddings from a JSONL file.

    Each non-empty line must be a JSON object with ``{"id": str, "embedding": list[float]}``
    of uniform positive dimension and finite float values.
    """
    file_path = Path(path)
    embeddings: dict[str, tuple[float, ...]] = {}
    expected_dim: int | None = None

    with file_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{file_path}:{line_no}: expected JSON object.")
            rec_id = row.get("id")
            if not isinstance(rec_id, str) or not rec_id.strip():
                raise ValueError(f"{file_path}:{line_no}: missing or empty string 'id'.")
            if rec_id in embeddings:
                raise ValueError(f"{file_path}:{line_no}: duplicate embedding id {rec_id!r}.")
            vec = _validate_embedding_vector(
                row.get("embedding"), f"{file_path}:{line_no} ({rec_id}).embedding"
            )
            if expected_dim is None:
                expected_dim = len(vec)
            elif len(vec) != expected_dim:
                raise ValueError(
                    f"{file_path}:{line_no}: dimension mismatch for {rec_id!r} "
                    f"({len(vec)} != {expected_dim})."
                )
            embeddings[rec_id] = vec

    if not embeddings or expected_dim is None:
        raise ValueError(f"Embeddings file {file_path} contains no embedding rows.")
    return embeddings, expected_dim


def _build_feature_matrix(
    emb_norm: np.ndarray,
    prompts: Sequence[str],
    *,
    include_dense_features: bool,
    scaler: StandardScaler | None,
    safe_std: np.ndarray | None,
    dense_z_clip: float,
    dense_block_scale: float,
) -> tuple[np.ndarray, StandardScaler | None, np.ndarray | None]:
    if not include_dense_features:
        return emb_norm, None, None

    dense_raw = np.asarray([extract_dense_features(p) for p in prompts], dtype=np.float64)
    if scaler is None or safe_std is None:
        fitted_scaler = StandardScaler(with_mean=True, with_std=True)
        fitted_scaler.fit(dense_raw)
        resolved_std = np.where(fitted_scaler.scale_ > 1e-12, fitted_scaler.scale_, 1.0)
    else:
        fitted_scaler = scaler
        resolved_std = safe_std

    dense_z = (dense_raw - fitted_scaler.mean_) / resolved_std
    dense_scaled = np.clip(dense_z, -dense_z_clip, dense_z_clip) * dense_block_scale
    combined = np.hstack([emb_norm, dense_scaled]).astype(np.float64, copy=False)
    return combined, fitted_scaler, resolved_std


def _build_head_artifact_dict(
    *,
    head: EmbeddingHeadSpec,
    provider_id: str,
    trained_at_utc: str,
    train_dataset_sha256: str,
    embeddings_sha256: str,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    dense_export: list[dict[str, Any]] = [
        {
            "name": df.name,
            "mean": float(df.mean),
            "std": float(df.std),
            "weights": [float(w) for w in df.weights],
        }
        for df in head.dense_features
    ]
    canary_payload: dict[str, Any] | None = None
    if head.canary_text is not None and head.canary_embedding is not None:
        canary_payload = {
            "text": head.canary_text,
            "embedding": [float(v) for v in head.canary_embedding],
            "min_cosine": float(head.canary_min_cosine),
        }

    return {
        "schema_version": EMBEDDING_HEAD_SCHEMA_VERSION,
        "model_id": head.model_id,
        "provider_id": provider_id,
        "architecture": EMBEDDING_HEAD_ARCHITECTURE,
        "trained_at_utc": trained_at_utc,
        "train_dataset_sha256": train_dataset_sha256,
        "embeddings_sha256": embeddings_sha256,
        "artifact_sha256": "",
        "classes": list(CANONICAL_CLASSES),
        "embedding_dim": int(head.embedding_dim),
        "calibration": {"temperature": float(head.temperature)},
        "intercepts": [float(b) for b in head.intercepts],
        "embedding_weights": [[float(w) for w in row] for row in head.embedding_weights],
        "dense_features": dense_export,
        "dense_z_clip": float(head.dense_z_clip),
        "dense_block_scale": float(head.dense_block_scale),
        "cue_lists": {k: list(v) for k, v in head.cue_lists.items()},
        "canary": canary_payload,
        "metadata": dict(metadata),
    }


def _loads_strict_json(raw_text: str, *, error_cls: type[Exception]) -> Any:
    def _reject_constant(constant: str) -> Any:
        raise error_cls(f"Non-RFC-8259 JSON constant not allowed: {constant!r}")

    def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, value in pairs:
            if key in obj:
                raise error_cls(f"Duplicate JSON object key not allowed: {key!r}")
            obj[key] = value
        return obj

    try:
        return json.loads(
            raw_text,
            parse_constant=_reject_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except error_cls:
        raise
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise error_cls(f"Invalid strict RFC-8259 JSON: {exc}") from exc


def load_embedding_head_artifact(
    path: Path | str,
    *,
    verify_sha256: bool = True,
) -> EmbeddingHeadSpec:
    """Load and verify an exported embedding `.head` JSON artifact into ``EmbeddingHeadSpec``."""
    file_path = Path(path)
    try:
        raw_text = file_path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        err_cls: type[Exception] = ModelIntegrityError if verify_sha256 else ArtifactValidationError
        raise err_cls(f"Embedding head file {file_path} is not valid UTF-8: {exc}") from exc

    if verify_sha256:
        verified_sha = verify_model_sha256_text(raw_text)
        doc = _loads_strict_json(raw_text, error_cls=ModelIntegrityError)
        if not isinstance(doc, dict):
            raise ModelIntegrityError("Embedding head JSON root must be an object.")
        if doc.get("artifact_sha256") != verified_sha:
            raise ModelIntegrityError("Parsed artifact_sha256 disagrees with verified digest.")
    else:
        doc = _loads_strict_json(raw_text, error_cls=ArtifactValidationError)
        if not isinstance(doc, dict):
            raise ArtifactValidationError("Embedding head JSON root must be an object.")

    if doc.get("schema_version") != EMBEDDING_HEAD_SCHEMA_VERSION:
        raise ArtifactValidationError(
            f"Unsupported embedding head schema_version: {doc.get('schema_version')!r}"
        )
    if doc.get("architecture") != EMBEDDING_HEAD_ARCHITECTURE:
        raise ArtifactValidationError(
            f"Unsupported embedding head architecture: {doc.get('architecture')!r}"
        )
    if doc.get("classes") != list(CANONICAL_CLASSES):
        raise ArtifactValidationError(f"classes must equal {list(CANONICAL_CLASSES)}")

    model_id = doc.get("model_id")
    if not isinstance(model_id, str) or not model_id:
        raise ArtifactValidationError("model_id must be a non-empty string.")

    embedding_dim = doc.get("embedding_dim")
    if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim <= 0:
        raise ArtifactValidationError(f"Invalid embedding_dim: {embedding_dim!r}")

    cal = doc.get("calibration")
    if not isinstance(cal, dict):
        raise ArtifactValidationError("calibration must be an object.")
    temperature = cal.get("temperature")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ArtifactValidationError("calibration.temperature must be numeric.")

    raw_intercepts = doc.get("intercepts")
    if not isinstance(raw_intercepts, list) or len(raw_intercepts) != 4:
        raise ArtifactValidationError("intercepts must be a 4-element numeric list.")
    intercepts_vals = _validate_embedding_vector(raw_intercepts, "intercepts")
    intercepts = (
        intercepts_vals[0],
        intercepts_vals[1],
        intercepts_vals[2],
        intercepts_vals[3],
    )

    raw_weights = doc.get("embedding_weights")
    if not isinstance(raw_weights, list) or len(raw_weights) != 4:
        raise ArtifactValidationError("embedding_weights must have 4 class rows.")
    emb_rows = tuple(
        _validate_embedding_vector(row, f"embedding_weights[{k}]")
        for k, row in enumerate(raw_weights)
    )
    embedding_weights = (emb_rows[0], emb_rows[1], emb_rows[2], emb_rows[3])

    raw_dense = doc.get("dense_features", [])
    if not isinstance(raw_dense, list):
        raise ArtifactValidationError("dense_features must be a list.")
    dense_specs: list[DenseFeatureSpec] = []
    for idx, item in enumerate(raw_dense):
        if not isinstance(item, dict):
            raise ArtifactValidationError(f"dense_features[{idx}] must be an object.")
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise ArtifactValidationError(f"dense_features[{idx}].name must be a non-empty string.")
        mean_val = item.get("mean")
        std_val = item.get("std")
        if isinstance(mean_val, bool) or not isinstance(mean_val, (int, float)):
            raise ArtifactValidationError(f"dense_features[{idx}].mean must be numeric.")
        if isinstance(std_val, bool) or not isinstance(std_val, (int, float)):
            raise ArtifactValidationError(f"dense_features[{idx}].std must be numeric.")
        w_vec = _validate_embedding_vector(item.get("weights"), f"dense_features[{idx}].weights")
        if len(w_vec) != 4:
            raise ArtifactValidationError(f"dense_features[{idx}].weights must have length 4.")
        dense_specs.append(
            DenseFeatureSpec(
                name=name,
                mean=float(mean_val),
                std=float(std_val),
                weights=(w_vec[0], w_vec[1], w_vec[2], w_vec[3]),
            )
        )

    raw_cues = doc.get("cue_lists")
    if raw_cues is None:
        cue_lists: dict[str, tuple[str, ...]] = dict(DEFAULT_CUE_LISTS)
    else:
        if not isinstance(raw_cues, dict):
            raise ArtifactValidationError("cue_lists must be an object.")
        cue_lists = {}
        for k, vals in raw_cues.items():
            if not isinstance(vals, list) or not all(isinstance(v, str) and v for v in vals):
                raise ArtifactValidationError(f"cue_lists.{k} must be a list of non-empty strings.")
            cue_lists[str(k)] = tuple(vals)

    canary_obj = doc.get("canary")
    canary_text: str | None = None
    canary_embedding: tuple[float, ...] | None = None
    canary_min_cosine: float = DEFAULT_CANARY_MIN_COSINE
    if canary_obj is not None:
        if not isinstance(canary_obj, dict):
            raise ArtifactValidationError("canary must be an object or null.")
        ct = canary_obj.get("text")
        if not isinstance(ct, str) or not ct:
            raise ArtifactValidationError("canary.text must be a non-empty string.")
        canary_text = ct
        canary_embedding = _validate_embedding_vector(canary_obj.get("embedding"), "canary.embedding")
        mc = canary_obj.get("min_cosine", DEFAULT_CANARY_MIN_COSINE)
        if isinstance(mc, bool) or not isinstance(mc, (int, float)):
            raise ArtifactValidationError("canary.min_cosine must be numeric.")
        canary_min_cosine = float(mc)

    dense_z_clip = doc.get("dense_z_clip", DEFAULT_DENSE_Z_CLIP)
    dense_block_scale = doc.get("dense_block_scale", 1.0)
    if isinstance(dense_z_clip, bool) or not isinstance(dense_z_clip, (int, float)):
        raise ArtifactValidationError("dense_z_clip must be numeric.")
    if isinstance(dense_block_scale, bool) or not isinstance(dense_block_scale, (int, float)):
        raise ArtifactValidationError("dense_block_scale must be numeric.")

    try:
        return EmbeddingHeadSpec(
            model_id=model_id,
            embedding_dim=embedding_dim,
            temperature=float(temperature),
            intercepts=intercepts,
            embedding_weights=embedding_weights,
            dense_features=tuple(dense_specs),
            dense_z_clip=float(dense_z_clip),
            dense_block_scale=float(dense_block_scale),
            cue_lists=cue_lists,
            canary_text=canary_text,
            canary_embedding=canary_embedding,
            canary_min_cosine=canary_min_cosine,
        )
    except ValueError as exc:
        raise ArtifactValidationError(str(exc)) from exc


def train_embedding_head(
    *,
    embeddings_path: Path | str,
    train_dataset_path: Path | str = DEFAULT_TRAIN_VAL_PATH,
    output_path: Path | str | None = None,
    model_id: str = "hybrid-router-embedding-head-v1",
    provider_id: str = "external_precomputed",
    include_dense_features: bool = True,
    dense_z_clip: float = DEFAULT_DENSE_Z_CLIP,
    canary_text: str | None = None,
    canary_embedding: Sequence[float] | None = None,
    canary_min_cosine: float = DEFAULT_CANARY_MIN_COSINE,
    c_grid: Sequence[float] = C_GRID,
    trained_at_utc: str | None = None,
) -> tuple[EmbeddingHeadSpec, dict[str, Any]]:
    """Train a calibrated `.head` over real precomputed embeddings aligned with ``router_train_val.jsonl``."""
    if not c_grid:
        raise ValueError("c_grid must be non-empty.")
    if (canary_text is None) != (canary_embedding is None):
        raise ValueError("Provide both canary_text and canary_embedding, or neither.")

    dataset_path = Path(train_dataset_path)
    emb_path = Path(embeddings_path)

    records = load_train_val_dataset(dataset_path)
    train_dataset_sha256 = compute_file_sha256(dataset_path)
    embeddings_by_id, embedding_dim = load_embeddings_jsonl(emb_path)
    embeddings_sha256 = compute_file_sha256(emb_path)

    missing_ids = [rec.id for rec in records if rec.id not in embeddings_by_id]
    if missing_ids:
        preview = ", ".join(missing_ids[:5])
        raise ValueError(
            f"Missing precomputed embeddings for {len(missing_ids)} train_val records "
            f"(first missing: {preview}). Refusing to synthesize random embeddings."
        )

    prompts_all = [r.prompt for r in records]
    y_all = np.asarray([CLASS_TO_IDX[r.intent_class] for r in records], dtype=np.int64)
    emb_norm_all = np.asarray(
        [l2_normalize(embeddings_by_id[r.id]) for r in records],
        dtype=np.float64,
    )

    # 1. Deterministic stratified 80% train / 20% val split (seed=42)
    indices = np.arange(len(records))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.20,
        stratify=y_all,
        random_state=RANDOM_SEED,
    )
    train_prompts = [prompts_all[i] for i in train_idx]
    val_prompts = [prompts_all[i] for i in val_idx]
    emb_train = emb_norm_all[train_idx]
    emb_val = emb_norm_all[val_idx]
    y_train = y_all[train_idx]
    y_val = y_all[val_idx]

    dense_block_scale = (
        1.0 / math.sqrt(float(len(DENSE_FEATURE_NAMES))) if include_dense_features else 1.0
    )

    # 2. Leakage-free stratified CV on 80% train split for regularization C
    min_class_count = int(min(np.sum(y_train == k) for k in range(4)))
    n_splits = min(5, min_class_count)
    if n_splits < 2:
        raise ValueError(f"Insufficient per-class train examples for CV: min_class={min_class_count}")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    fold_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for f_tr, f_va in skf.split(np.zeros(len(train_prompts)), y_train):
        x_ftr, f_sc, f_std = _build_feature_matrix(
            emb_train[f_tr],
            [train_prompts[i] for i in f_tr],
            include_dense_features=include_dense_features,
            scaler=None,
            safe_std=None,
            dense_z_clip=dense_z_clip,
            dense_block_scale=dense_block_scale,
        )
        x_fva, _, _ = _build_feature_matrix(
            emb_train[f_va],
            [train_prompts[i] for i in f_va],
            include_dense_features=include_dense_features,
            scaler=f_sc,
            safe_std=f_std,
            dense_z_clip=dense_z_clip,
            dense_block_scale=dense_block_scale,
        )
        fold_cache.append((x_ftr, y_train[f_tr], x_fva, y_train[f_va]))

    cv_results: list[dict[str, Any]] = []
    best_c = float(c_grid[0])
    best_cv_f1 = -1.0
    for c_val in c_grid:
        fold_f1s: list[float] = []
        fold_accs: list[float] = []
        for x_ftr, y_ftr, x_fva, y_fva in fold_cache:
            clf_f = LogisticRegression(
                solver="lbfgs",
                C=float(c_val),
                max_iter=2000,
                random_state=RANDOM_SEED,
            )
            clf_f.fit(x_ftr, y_ftr)
            preds_f = clf_f.predict(x_fva)
            fold_f1s.append(float(f1_score(y_fva, preds_f, average="macro", labels=[0, 1, 2, 3])))
            fold_accs.append(float(accuracy_score(y_fva, preds_f)))
        mean_f1 = float(np.mean(fold_f1s))
        cv_results.append(
            {
                "C": float(c_val),
                "mean_macro_f1": mean_f1,
                "std_macro_f1": float(np.std(fold_f1s)),
                "mean_accuracy": float(np.mean(fold_accs)),
            }
        )
        if mean_f1 > best_cv_f1 + 1e-12:
            best_cv_f1 = mean_f1
            best_c = float(c_val)

    # 3. Refit final head on full 80% train split
    x_train, scaler, safe_std = _build_feature_matrix(
        emb_train,
        train_prompts,
        include_dense_features=include_dense_features,
        scaler=None,
        safe_std=None,
        dense_z_clip=dense_z_clip,
        dense_block_scale=dense_block_scale,
    )
    x_val, _, _ = _build_feature_matrix(
        emb_val,
        val_prompts,
        include_dense_features=include_dense_features,
        scaler=scaler,
        safe_std=safe_std,
        dense_z_clip=dense_z_clip,
        dense_block_scale=dense_block_scale,
    )

    clf = LogisticRegression(
        solver="lbfgs",
        C=best_c,
        max_iter=2000,
        random_state=RANDOM_SEED,
    )
    clf.fit(x_train, y_train)
    if list(clf.classes_) != [0, 1, 2, 3]:
        raise RuntimeError(f"Expected classes [0, 1, 2, 3], got {list(clf.classes_)}")

    # 4. Post-hoc temperature scaling strictly on 20% val split
    z_val = np.asarray(clf.decision_function(x_val), dtype=np.float64)
    p_val_uncal = stable_softmax(z_val)
    metrics_uncal = evaluate_predictions(p_val_uncal, y_val)

    temperature = fit_temperature(z_val, y_val)
    p_val_cal = stable_softmax(z_val / temperature)
    metrics_cal = evaluate_predictions(p_val_cal, y_val)

    # 5. Construct EmbeddingHeadSpec with MediaPipe-style canary vector
    if canary_text is not None and canary_embedding is not None:
        resolved_canary_text = canary_text
        raw_canary = _validate_embedding_vector(canary_embedding, "canary_embedding")
        if len(raw_canary) != embedding_dim:
            raise ValueError(
                f"canary_embedding length {len(raw_canary)} != embedding_dim {embedding_dim}"
            )
        resolved_canary_emb = l2_normalize(raw_canary)
    else:
        canary_rec = records[int(train_idx[0])]
        resolved_canary_text = canary_rec.prompt
        resolved_canary_emb = l2_normalize(embeddings_by_id[canary_rec.id])

    if all(v == 0.0 for v in resolved_canary_emb):
        raise ValueError("Canary embedding has zero L2 norm and cannot verify backend alignment.")

    emb_weights = (
        tuple(float(clf.coef_[0, i]) for i in range(embedding_dim)),
        tuple(float(clf.coef_[1, i]) for i in range(embedding_dim)),
        tuple(float(clf.coef_[2, i]) for i in range(embedding_dim)),
        tuple(float(clf.coef_[3, i]) for i in range(embedding_dim)),
    )
    intercepts = (
        float(clf.intercept_[0]),
        float(clf.intercept_[1]),
        float(clf.intercept_[2]),
        float(clf.intercept_[3]),
    )

    dense_specs: list[DenseFeatureSpec] = []
    if include_dense_features:
        assert scaler is not None and safe_std is not None
        for j, feat_name in enumerate(DENSE_FEATURE_NAMES):
            col = embedding_dim + j
            dense_specs.append(
                DenseFeatureSpec(
                    name=feat_name,
                    mean=float(scaler.mean_[j]),
                    std=float(safe_std[j]),
                    weights=(
                        float(clf.coef_[0, col]),
                        float(clf.coef_[1, col]),
                        float(clf.coef_[2, col]),
                        float(clf.coef_[3, col]),
                    ),
                )
            )

    head = EmbeddingHeadSpec(
        model_id=model_id,
        embedding_dim=embedding_dim,
        temperature=float(temperature),
        intercepts=intercepts,
        embedding_weights=emb_weights,
        dense_features=tuple(dense_specs),
        dense_z_clip=float(dense_z_clip),
        dense_block_scale=float(dense_block_scale),
        cue_lists=DEFAULT_CUE_LISTS,
        canary_text=resolved_canary_text,
        canary_embedding=resolved_canary_emb,
        canary_min_cosine=float(canary_min_cosine),
    )

    # 6. Verify <= 1e-12 numerical parity against EmbeddingLinearRouterClassifier
    rt_clf = EmbeddingLinearRouterClassifier(head)
    max_abs_prob_diff = 0.0
    for idx_i, prompt in enumerate(val_prompts):
        raw_emb = embeddings_by_id[records[int(val_idx[idx_i])].id]
        pred = rt_clf.predict_from_embedding(prompt, raw_emb)
        rt_probs = np.asarray(
            [pred.class_probabilities[c] for c in CANONICAL_CLASSES],
            dtype=np.float64,
        )
        diff = float(np.max(np.abs(rt_probs - p_val_cal[idx_i])))
        if diff > max_abs_prob_diff:
            max_abs_prob_diff = diff

    if max_abs_prob_diff > 1e-12:
        raise RuntimeError(
            f"sklearn vs EmbeddingLinearRouterClassifier parity drift {max_abs_prob_diff:.3e} > 1e-12"
        )

    timestamp = (
        trained_at_utc
        if trained_at_utc is not None
        else datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    metadata: dict[str, Any] = {
        "selected_C": float(best_c),
        "cv_n_splits": int(n_splits),
        "cv_mean_macro_f1": float(best_cv_f1),
        "cv_grid_results": cv_results,
        "train_examples": int(len(train_prompts)),
        "val_examples": int(len(val_prompts)),
        "include_dense_features": bool(include_dense_features),
        "val_accuracy_4class": float(metrics_cal["accuracy_4class"]),
        "val_macro_f1": float(metrics_cal["macro_f1"]),
        "val_binary_accuracy": float(metrics_cal["binary_accuracy"]),
        "val_nll_uncalibrated": float(metrics_uncal["nll"]),
        "val_nll_calibrated": float(metrics_cal["nll"]),
        "val_ece_multiclass_uncalibrated": float(metrics_uncal["ece_multiclass"]),
        "val_ece_multiclass_calibrated": float(metrics_cal["ece_multiclass"]),
        "val_ece_binary_cloud_calibrated": float(metrics_cal["ece_binary_cloud"]),
        "sklearn_vs_router_core_max_abs_prob_diff": float(max_abs_prob_diff),
    }

    artifact_dict = _build_head_artifact_dict(
        head=head,
        provider_id=provider_id,
        trained_at_utc=timestamp,
        train_dataset_sha256=train_dataset_sha256,
        embeddings_sha256=embeddings_sha256,
        metadata=metadata,
    )
    stamped_json, artifact_sha256 = stamp_model_sha256_json(artifact_dict)
    artifact_dict["artifact_sha256"] = artifact_sha256

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with out_file.open("w", encoding="utf-8", newline="\n") as f:
            f.write(stamped_json)

    report: dict[str, Any] = {
        "model_id": head.model_id,
        "provider_id": provider_id,
        "embedding_dim": embedding_dim,
        "artifact_sha256": artifact_sha256,
        "train_dataset_sha256": train_dataset_sha256,
        "embeddings_sha256": embeddings_sha256,
        "temperature": float(temperature),
        "canary_text": resolved_canary_text,
        "canary_min_cosine": float(canary_min_cosine),
        "validation_metrics_uncalibrated": metrics_uncal,
        "validation_metrics_calibrated": metrics_cal,
        "metadata": metadata,
        "artifact": artifact_dict,
    }
    return head, report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train calibrated linear .head artifact over precomputed dense embeddings."
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        required=True,
        help="Path to JSONL file with {'id': ..., 'embedding': [...]} aligned to train_val.",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_TRAIN_VAL_PATH)
    parser.add_argument("--out", type=Path, required=True, help="Output JSON artifact path.")
    parser.add_argument("--model-id", type=str, default="hybrid-router-embedding-head-v1")
    parser.add_argument("--provider-id", type=str, default="external_precomputed")
    parser.add_argument(
        "--no-dense",
        action="store_true",
        help="Train a pure-embedding head without the 18 clipped dense features.",
    )
    parser.add_argument("--dense-z-clip", type=float, default=DEFAULT_DENSE_Z_CLIP)
    parser.add_argument("--canary-text", type=str, default=None)
    parser.add_argument(
        "--canary-embedding-json",
        type=str,
        default=None,
        help="JSON array string of finite floats for explicit canary embedding.",
    )
    parser.add_argument("--canary-min-cosine", type=float, default=DEFAULT_CANARY_MIN_COSINE)
    parser.add_argument("--trained-at-utc", type=str, default=None)
    args = parser.parse_args(argv)

    canary_emb: list[float] | None = None
    if args.canary_embedding_json is not None:
        parsed_canary = json.loads(args.canary_embedding_json)
        canary_emb = list(_validate_embedding_vector(parsed_canary, "--canary-embedding-json"))

    _, report = train_embedding_head(
        embeddings_path=args.embeddings,
        train_dataset_path=args.dataset,
        output_path=args.out,
        model_id=args.model_id,
        provider_id=args.provider_id,
        include_dense_features=not args.no_dense,
        dense_z_clip=args.dense_z_clip,
        canary_text=args.canary_text,
        canary_embedding=canary_emb,
        canary_min_cosine=args.canary_min_cosine,
        trained_at_utc=args.trained_at_utc,
    )
    cal = report["validation_metrics_calibrated"]
    print(
        f"Trained {report['model_id']} (dim={report['embedding_dim']}) | "
        f"C={report['metadata']['selected_C']} | "
        f"val Macro-F1={cal['macro_f1']:.4f} | "
        f"T={report['temperature']:.4f} | "
        f"ECE4={cal['ece_multiclass']:.4f} | "
        f"max_|Δp|={report['metadata']['sklearn_vs_router_core_max_abs_prob_diff']:.2e} | "
        f"sha256={report['artifact_sha256'][:16]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
