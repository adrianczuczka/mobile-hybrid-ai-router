"""Payload-aware, norm-balanced 4-class Multinomial Logistic Regression router (v3).

Separates raw user prompts into ``instruction_text`` vs. ``payload_text`` via
:mod:`router_core.payload_splitter`, computes L2-normalized sublinear TF-IDF
strictly on ``instruction_text``, and computes 15 instruction-aware + payload
structural dense features standardized as::

    dense_scaled[i] = clip((raw[i] - mean[i]) / std[i], -dense_z_clip, +dense_z_clip) * dense_block_scale

with ``dense_block_scale = 1 / sqrt(D)`` so dense features cannot drown out
the L2-normalized TF-IDF block.

Conforms to :class:`router_core.semantic_interfaces.RouterClassifier` and executes
in strict ascending-index IEEE-754 float64 arithmetic mirroring
``android/router-core/src/main/kotlin/com/hybridai/router/core/PayloadAwareRouterClassifier.kt``
to ``<= 1e-12`` parity.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from router_core.features import (
    DEFAULT_CUE_MATCHERS,
    CompiledCueMatchers,
    estimate_tokens,
    extract_tfidf_terms,
    normalize_text,
    tokenize_words,
    trim_portable,
)
from router_core.model_loader import resolve_artifacts_dir, verify_model_sha256_text
from router_core.payload_splitter import (
    MAX_MULTILINE_PREFIX_CHARS,
    MIN_MULTILINE_PAYLOAD_CHARS,
    MIN_QUOTED_BLOCK_CHARS,
    PayloadSplitResult,
    split_instruction_and_payload,
)
from router_core.types import (
    INTENT_CLASS_ORDER,
    ArtifactValidationError,
    DenseFeatureSpec,
    FeatureContribution,
    IntentClass,
    MlPrediction,
    ModelIntegrityError,
    ModelThresholds,
    TfidfTermSpec,
)

V2_BALANCED_MODEL_FILENAME: str = "router_model_v2_balanced.json"
V3_SCHEMA_VERSION: str = "2.0.0"
V3_ARCHITECTURE: str = "payload_aware_norm_balanced_tfidf_dense_logreg"

_LOG_4: float = math.log(4.0)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_URL_RE = re.compile(r"https?://")
_RECENT_YEAR_RE = re.compile(r"(?<![a-z0-9])202[4-9](?![a-z0-9])")

# Exact ordered 15 instruction-aware + payload structural dense features
V3_DENSE_FEATURE_NAMES: tuple[str, ...] = (
    "instruction_char_len_log1p",
    "instruction_word_count_log1p",
    "question_mark_count",
    "has_multiple_questions",
    "url_count",
    "recent_year_count",
    "temporal_recency_cue_count",
    "comparative_research_cue_count",
    "citation_web_cue_count",
    "local_transform_prefix",
    "has_fenced_code",
    "has_quoted_block",
    "has_pasted_multiline_payload",
    "payload_char_ratio",
    "full_estimated_tokens_ratio",
)

DEFAULT_DENSE_Z_CLIP: float = 3.0
DEFAULT_DENSE_BLOCK_SCALE: float = 1.0 / math.sqrt(float(len(V3_DENSE_FEATURE_NAMES)))


@dataclass(frozen=True)
class PayloadAwareModelArtifact:
    """Validated ``router_model_v2_balanced.json`` artifact."""

    schema_version: str
    model_id: str
    architecture: str
    trained_at_utc: str
    train_dataset_sha256: str
    artifact_sha256: str
    classes: tuple[str, str, str, str]
    temperature: float
    thresholds: ModelThresholds
    dense_z_clip: float
    dense_block_scale: float
    min_quoted_block_chars: int
    max_multiline_prefix_chars: int
    min_multiline_payload_chars: int
    text_preprocessing: Mapping[str, Any]
    cue_lists: Mapping[str, tuple[str, ...]]
    tfidf_vocab: Mapping[str, TfidfTermSpec]
    dense_features: tuple[DenseFeatureSpec, ...]
    intercepts: tuple[float, float, float, float]
    metadata: Mapping[str, Any] = field(default_factory=dict)


def _count_cue_matches(
    normalized: str,
    patterns: Sequence[tuple[str, re.Pattern[str]]],
) -> float:
    if not normalized:
        return 0.0
    total = 0
    for phrase, pat in patterns:
        if phrase in normalized:
            total += len(pat.findall(normalized))
    return float(total)


def extract_v3_tfidf_terms_from_raw(
    raw_text: str,
    *,
    min_quoted_chars: int = MIN_QUOTED_BLOCK_CHARS,
    max_prefix_chars: int = MAX_MULTILINE_PREFIX_CHARS,
    min_payload_chars: int = MIN_MULTILINE_PAYLOAD_CHARS,
) -> list[str]:
    """Canonical v3 TF-IDF analyzer running strictly on ``split.instruction_text``."""
    split = split_instruction_and_payload(
        raw_text,
        min_quoted_chars=min_quoted_chars,
        max_prefix_chars=max_prefix_chars,
        min_payload_chars=min_payload_chars,
    )
    return extract_tfidf_terms(normalize_text(split.instruction_text))


def extract_v3_dense_features(
    raw_text: str,
    *,
    split: PayloadSplitResult | None = None,
    instruction_normalized: str | None = None,
    instruction_words: Sequence[str] | None = None,
    cue_matchers: CompiledCueMatchers | None = None,
    min_quoted_chars: int = MIN_QUOTED_BLOCK_CHARS,
    max_prefix_chars: int = MAX_MULTILINE_PREFIX_CHARS,
    min_payload_chars: int = MIN_MULTILINE_PAYLOAD_CHARS,
) -> tuple[float, ...]:
    """Extract the exact 15 instruction-aware + payload structural dense features."""
    matchers = DEFAULT_CUE_MATCHERS if cue_matchers is None else cue_matchers
    resolved_split = (
        split_instruction_and_payload(
            raw_text,
            min_quoted_chars=min_quoted_chars,
            max_prefix_chars=max_prefix_chars,
            min_payload_chars=min_payload_chars,
        )
        if split is None
        else split
    )

    instr_trimmed = trim_portable(resolved_split.instruction_text)
    instr_cp_len = len(instr_trimmed)
    instr_norm = (
        normalize_text(resolved_split.instruction_text)
        if instruction_normalized is None
        else instruction_normalized
    )
    words = tokenize_words(instr_norm) if instruction_words is None else instruction_words

    raw_trimmed = trim_portable(raw_text)
    raw_cp_len = len(raw_trimmed)

    instruction_char_len_log1p = math.log1p(float(instr_cp_len))
    instruction_word_count_log1p = math.log1p(float(len(words)))
    question_mark_count = float(instr_trimmed.count("?"))
    has_multiple_questions = 1.0 if question_mark_count >= 2.0 else 0.0
    url_count = float(len(_URL_RE.findall(instr_norm))) if ("://" in instr_norm) else 0.0
    recent_year_count = (
        float(len(_RECENT_YEAR_RE.findall(instr_norm))) if ("202" in instr_norm) else 0.0
    )
    temporal_recency_cue_count = _count_cue_matches(instr_norm, matchers.temporal_recency)
    comparative_research_cue_count = _count_cue_matches(instr_norm, matchers.comparative_research)
    citation_web_cue_count = _count_cue_matches(instr_norm, matchers.citation_web)
    local_transform_prefix = (
        1.0
        if (instr_norm and matchers.local_transform_prefix.match(instr_norm) is not None)
        else 0.0
    )
    has_fenced_code = 1.0 if resolved_split.has_fenced_code else 0.0
    has_quoted_block = 1.0 if resolved_split.has_quoted_block else 0.0
    has_pasted_multiline_payload = 1.0 if resolved_split.has_pasted_multiline_payload else 0.0
    payload_char_ratio = float(resolved_split.payload_char_ratio)
    full_estimated_tokens_ratio = min(4.0, (float(raw_cp_len) / 4.0) / 768.0)

    return (
        instruction_char_len_log1p,
        instruction_word_count_log1p,
        question_mark_count,
        has_multiple_questions,
        url_count,
        recent_year_count,
        temporal_recency_cue_count,
        comparative_research_cue_count,
        citation_web_cue_count,
        local_transform_prefix,
        has_fenced_code,
        has_quoted_block,
        has_pasted_multiline_payload,
        payload_char_ratio,
        full_estimated_tokens_ratio,
    )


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


def _require_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ArtifactValidationError(
            f"Expected numeric value for '{name}', got {type(val).__name__}."
        )
    f = float(val)
    if not math.isfinite(f):
        raise ArtifactValidationError(f"Expected finite float for '{name}', got {val!r}.")
    return f


def _require_positive_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ArtifactValidationError(f"Expected positive integer for '{name}', got {val!r}.")
    return int(val)


def _require_four_weights(raw: Any, name: str) -> tuple[float, float, float, float]:
    if not isinstance(raw, list) or len(raw) != 4:
        raise ArtifactValidationError(f"Expected 4 weights for '{name}'.")
    w = tuple(_require_finite_float(x, f"{name}[{i}]") for i, x in enumerate(raw))
    return (w[0], w[1], w[2], w[3])


def resolve_v2_balanced_model_path(artifacts_dir: Path | str | None = None) -> Path:
    """Resolve ``shared/router_model/router_model_v2_balanced.json``."""
    return resolve_artifacts_dir(artifacts_dir) / V2_BALANCED_MODEL_FILENAME


def load_payload_aware_model_from_json_text(
    raw_text: str,
    *,
    verify_sha256: bool = True,
) -> PayloadAwareModelArtifact:
    """Verify SHA-256 integrity (optional) and structurally validate a v2-balanced JSON payload."""
    if verify_sha256:
        verified_sha = verify_model_sha256_text(raw_text)
        raw_doc = _loads_strict_json(raw_text, error_cls=ModelIntegrityError)
        if not isinstance(raw_doc, dict):
            raise ModelIntegrityError("Payload-aware router model JSON root must be an object.")
        doc = raw_doc
    else:
        verified_sha = ""
        raw_doc = _loads_strict_json(raw_text, error_cls=ArtifactValidationError)
        if not isinstance(raw_doc, dict):
            raise ArtifactValidationError("Payload-aware router model JSON root must be an object.")
        doc = raw_doc

    schema_version = doc.get("schema_version")
    if not isinstance(schema_version, str) or schema_version != V3_SCHEMA_VERSION:
        raise ArtifactValidationError(
            f"Unsupported payload-aware model schema_version: {schema_version!r}"
        )

    model_id = doc.get("model_id")
    if not isinstance(model_id, str) or not model_id:
        raise ArtifactValidationError("model_id must be a non-empty string.")

    architecture = doc.get("architecture")
    if not isinstance(architecture, str) or architecture != V3_ARCHITECTURE:
        raise ArtifactValidationError(f"Unsupported architecture: {architecture!r}")

    trained_at_utc = doc.get("trained_at_utc")
    if not isinstance(trained_at_utc, str) or not trained_at_utc:
        raise ArtifactValidationError("trained_at_utc must be a non-empty string.")

    train_dataset_sha256 = doc.get("train_dataset_sha256")
    if not isinstance(train_dataset_sha256, str) or not _HEX64_RE.match(train_dataset_sha256):
        raise ArtifactValidationError(
            "train_dataset_sha256 must be a 64-char lowercase hex string."
        )

    artifact_sha256 = doc.get("artifact_sha256", "")
    if not isinstance(artifact_sha256, str):
        raise ArtifactValidationError("artifact_sha256 must be a string.")
    if verify_sha256 and artifact_sha256 != verified_sha:
        raise ModelIntegrityError("Parsed artifact_sha256 disagrees with verified raw digest.")

    expected_classes = [c.value for c in INTENT_CLASS_ORDER]
    classes = doc.get("classes")
    if classes != expected_classes:
        raise ArtifactValidationError(f"classes must equal {expected_classes}, got {classes!r}")

    calibration = doc.get("calibration")
    if not isinstance(calibration, dict):
        raise ArtifactValidationError("calibration must be an object.")
    temperature = _require_finite_float(calibration.get("temperature"), "calibration.temperature")
    if temperature < 1e-6:
        raise ArtifactValidationError(f"calibration.temperature must be >= 1e-6, got {temperature}")

    raw_thresholds = doc.get("thresholds")
    if not isinstance(raw_thresholds, dict):
        raise ArtifactValidationError("thresholds must be an object.")
    tau_low = _require_finite_float(raw_thresholds.get("tau_low"), "thresholds.tau_low")
    tau_high = _require_finite_float(raw_thresholds.get("tau_high"), "thresholds.tau_high")
    default_binary_tau = _require_finite_float(
        raw_thresholds.get("default_binary_tau"), "thresholds.default_binary_tau"
    )
    if not (0.0 <= tau_low <= default_binary_tau <= tau_high <= 1.0):
        raise ArtifactValidationError(
            f"Thresholds must satisfy 0 <= tau_low <= default_binary_tau <= tau_high <= 1, "
            f"got ({tau_low}, {default_binary_tau}, {tau_high})"
        )
    thresholds = ModelThresholds(
        tau_low=tau_low, tau_high=tau_high, default_binary_tau=default_binary_tau
    )

    dense_norm = doc.get("dense_normalization")
    if not isinstance(dense_norm, dict):
        raise ArtifactValidationError("dense_normalization must be an object.")
    dense_z_clip = _require_finite_float(dense_norm.get("z_clip"), "dense_normalization.z_clip")
    if dense_z_clip <= 0.0:
        raise ArtifactValidationError(
            f"dense_normalization.z_clip must be > 0, got {dense_z_clip}"
        )
    dense_block_scale = _require_finite_float(
        dense_norm.get("block_scale"), "dense_normalization.block_scale"
    )
    if dense_block_scale < 0.0:
        raise ArtifactValidationError(
            f"dense_normalization.block_scale must be >= 0, got {dense_block_scale}"
        )

    splitter_cfg = doc.get("payload_splitter")
    if not isinstance(splitter_cfg, dict):
        raise ArtifactValidationError("payload_splitter must be an object.")
    min_quoted = _require_positive_int(
        splitter_cfg.get("min_quoted_block_chars"), "payload_splitter.min_quoted_block_chars"
    )
    max_prefix = _require_positive_int(
        splitter_cfg.get("max_multiline_prefix_chars"),
        "payload_splitter.max_multiline_prefix_chars",
    )
    min_payload = _require_positive_int(
        splitter_cfg.get("min_multiline_payload_chars"),
        "payload_splitter.min_multiline_payload_chars",
    )

    text_preprocessing = doc.get("text_preprocessing")
    if not isinstance(text_preprocessing, dict):
        raise ArtifactValidationError("text_preprocessing must be an object.")
    if text_preprocessing.get("char_mode") != "char_wb_per_whitespace_token_codepoints":
        raise ArtifactValidationError(
            f"Unsupported char_mode: {text_preprocessing.get('char_mode')!r}"
        )
    if text_preprocessing.get("tfidf_target") != "instruction_text":
        raise ArtifactValidationError(
            f"Unsupported tfidf_target: {text_preprocessing.get('tfidf_target')!r}"
        )

    raw_cues = doc.get("cue_lists")
    if not isinstance(raw_cues, dict):
        raise ArtifactValidationError("cue_lists must be an object.")
    required_cue_keys = (
        "temporal_recency",
        "comparative_research",
        "citation_web",
        "local_transform_prefix",
    )
    cue_lists: dict[str, tuple[str, ...]] = {}
    for key in required_cue_keys:
        vals = raw_cues.get(key)
        if not isinstance(vals, list) or not vals or not all(isinstance(v, str) and v for v in vals):
            raise ArtifactValidationError(f"cue_lists.{key} must be a non-empty list of strings.")
        cue_lists[key] = tuple(vals)

    raw_vocab = doc.get("tfidf_vocab")
    if not isinstance(raw_vocab, dict) or not raw_vocab:
        raise ArtifactValidationError("tfidf_vocab must be a non-empty object.")
    tfidf_vocab: dict[str, TfidfTermSpec] = {}
    seen_indices: set[int] = set()
    for term, spec in raw_vocab.items():
        if not isinstance(term, str) or not (term.startswith("w:") or term.startswith("c:")):
            raise ArtifactValidationError(f"Invalid tfidf_vocab key: {term!r}")
        if not isinstance(spec, dict):
            raise ArtifactValidationError(f"Invalid tfidf_vocab entry for {term!r}")
        idx = spec.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
            raise ArtifactValidationError(f"Invalid index for tfidf_vocab[{term!r}]: {idx!r}")
        if idx in seen_indices:
            raise ArtifactValidationError(f"Duplicate tfidf_vocab index {idx} on {term!r}")
        seen_indices.add(idx)
        idf = _require_finite_float(spec.get("idf"), f"tfidf_vocab[{term!r}].idf")
        if idf <= 0.0:
            raise ArtifactValidationError(f"idf must be > 0 for {term!r}, got {idf}")
        weights = _require_four_weights(spec.get("weights"), f"tfidf_vocab[{term!r}].weights")
        tfidf_vocab[term] = TfidfTermSpec(index=idx, idf=idf, weights=weights)

    raw_dense = doc.get("dense_features")
    if not isinstance(raw_dense, list) or len(raw_dense) != len(V3_DENSE_FEATURE_NAMES):
        raise ArtifactValidationError(
            f"dense_features must have exact length {len(V3_DENSE_FEATURE_NAMES)}."
        )
    dense_specs: list[DenseFeatureSpec] = []
    for i, (expected_name, item) in enumerate(zip(V3_DENSE_FEATURE_NAMES, raw_dense, strict=True)):
        if not isinstance(item, dict):
            raise ArtifactValidationError(f"dense_features[{i}] must be an object.")
        name = item.get("name")
        if not isinstance(name, str) or name != expected_name:
            raise ArtifactValidationError(
                f"dense_features[{i}].name must be {expected_name!r}, got {name!r}"
            )
        mean = _require_finite_float(item.get("mean"), f"dense_features[{i}].mean")
        std = _require_finite_float(item.get("std"), f"dense_features[{i}].std")
        if std <= 0.0:
            raise ArtifactValidationError(f"dense_features[{i}].std must be > 0, got {std}")
        weights = _require_four_weights(item.get("weights"), f"dense_features[{i}].weights")
        dense_specs.append(DenseFeatureSpec(name=name, mean=mean, std=std, weights=weights))

    intercepts = _require_four_weights(doc.get("intercepts"), "intercepts")
    metadata = doc.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ArtifactValidationError("metadata must be an object if provided.")

    return PayloadAwareModelArtifact(
        schema_version=schema_version,
        model_id=model_id,
        architecture=architecture,
        trained_at_utc=trained_at_utc,
        train_dataset_sha256=train_dataset_sha256,
        artifact_sha256=artifact_sha256,
        classes=(
            expected_classes[0],
            expected_classes[1],
            expected_classes[2],
            expected_classes[3],
        ),
        temperature=temperature,
        thresholds=thresholds,
        dense_z_clip=dense_z_clip,
        dense_block_scale=dense_block_scale,
        min_quoted_block_chars=min_quoted,
        max_multiline_prefix_chars=max_prefix,
        min_multiline_payload_chars=min_payload,
        text_preprocessing=text_preprocessing,
        cue_lists=cue_lists,
        tfidf_vocab=tfidf_vocab,
        dense_features=tuple(dense_specs),
        intercepts=intercepts,
        metadata=metadata,
    )


def load_payload_aware_model(
    path: Path | str,
    *,
    verify_sha256: bool = True,
) -> PayloadAwareModelArtifact:
    """Read raw UTF-8 bytes from ``path``, verify SHA-256, and load ``PayloadAwareModelArtifact``."""
    file_path = Path(path)
    try:
        raw_text = file_path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        err_cls: type[Exception] = ModelIntegrityError if verify_sha256 else ArtifactValidationError
        raise err_cls(f"Artifact file {file_path} is not valid UTF-8: {exc}") from exc
    return load_payload_aware_model_from_json_text(raw_text, verify_sha256=verify_sha256)


class PayloadAwareRouterClassifier:
    """Payload-aware, norm-balanced 4-class router classifier conforming to ``RouterClassifier``."""

    def __init__(self, model: PayloadAwareModelArtifact) -> None:
        self.model = model
        self._cue_matchers = CompiledCueMatchers(model.cue_lists)

    @property
    def model_id(self) -> str:
        return self.model.model_id

    @classmethod
    def from_file(
        cls,
        path: Path | str,
        *,
        verify_sha256: bool = True,
    ) -> PayloadAwareRouterClassifier:
        return cls(load_payload_aware_model(path, verify_sha256=verify_sha256))

    @classmethod
    def default(
        cls,
        *,
        artifacts_dir: Path | str | None = None,
        verify_sha256: bool = True,
    ) -> PayloadAwareRouterClassifier:
        return cls.from_file(
            resolve_v2_balanced_model_path(artifacts_dir),
            verify_sha256=verify_sha256,
        )

    def predict(self, query: str, *, top_k: int = 8) -> MlPrediction:
        """Run deterministic calibrated forward pass and return ``MlPrediction``."""
        prediction, _ = self.predict_with_split(query, top_k=top_k)
        return prediction

    def predict_with_split(
        self,
        query: str,
        *,
        top_k: int = 8,
    ) -> tuple[MlPrediction, PayloadSplitResult]:
        """Run deterministic forward pass and return ``(MlPrediction, PayloadSplitResult)``."""
        model = self.model
        split = split_instruction_and_payload(
            query,
            min_quoted_chars=model.min_quoted_block_chars,
            max_prefix_chars=model.max_multiline_prefix_chars,
            min_payload_chars=model.min_multiline_payload_chars,
        )

        # 1. Sparse L2-normalized sublinear TF-IDF strictly over instruction_text
        instr_norm = normalize_text(split.instruction_text)
        instr_words = tokenize_words(instr_norm)

        vocab = model.tfidf_vocab
        term_counts: dict[str, int] = {}

        if instr_words:
            for word in instr_words:
                key = f"w:{word}"
                if key in vocab:
                    term_counts[key] = term_counts.get(key, 0) + 1
            for i in range(len(instr_words) - 1):
                key = f"w:{instr_words[i]} {instr_words[i + 1]}"
                if key in vocab:
                    term_counts[key] = term_counts.get(key, 0) + 1

        if instr_norm:
            ws_counts = Counter(instr_norm.split(" "))
            for token, freq in ws_counts.items():
                if not token:
                    continue
                padded = f" {token} "
                length = len(padded)
                if length >= 3:
                    for i in range(length - 2):
                        key = f"c:{padded[i : i + 3]}"
                        if key in vocab:
                            term_counts[key] = term_counts.get(key, 0) + freq
                if length >= 4:
                    for i in range(length - 3):
                        key = f"c:{padded[i : i + 4]}"
                        if key in vocab:
                            term_counts[key] = term_counts.get(key, 0) + freq

        matched_raw: list[tuple[int, str, float, tuple[float, float, float, float]]] = []
        for term, count in term_counts.items():
            tfidf_spec = vocab[term]
            tf = 1.0 + math.log(float(count))
            matched_raw.append((tfidf_spec.index, term, tf * tfidf_spec.idf, tfidf_spec.weights))

        # Sort strictly by ascending index for cross-language float summation parity
        matched_raw.sort(key=lambda item: item[0])

        norm_sq = 0.0
        for _, _, raw_val, _ in matched_raw:
            norm_sq += raw_val * raw_val
        norm = math.sqrt(norm_sq)

        if norm > 0.0:
            matched_norm = [
                (idx, term, raw_val / norm, weights)
                for idx, term, raw_val, weights in matched_raw
            ]
        else:
            matched_norm = [
                (idx, term, 0.0, weights) for idx, term, _, weights in matched_raw
            ]

        # 2. 15 Instruction-aware + payload structural dense features (clipped & norm-balanced)
        raw_dense = extract_v3_dense_features(
            query,
            split=split,
            instruction_normalized=instr_norm,
            instruction_words=instr_words,
            cue_matchers=self._cue_matchers,
            min_quoted_chars=model.min_quoted_block_chars,
            max_prefix_chars=model.max_multiline_prefix_chars,
            min_payload_chars=model.min_multiline_payload_chars,
        )
        dense_specs = model.dense_features
        z_clip = model.dense_z_clip
        block_scale = model.dense_block_scale
        dense_scaled: list[float] = []
        for i, dense_spec in enumerate(dense_specs):
            z = (raw_dense[i] - dense_spec.mean) / dense_spec.std if dense_spec.std > 0.0 else 0.0
            z_clipped = max(-z_clip, min(z_clip, z))
            dense_scaled.append(z_clipped * block_scale)

        # 3. Temperature-scaled logits (ascending index dot products)
        temperature = model.temperature
        intercepts = model.intercepts
        logits_list: list[float] = []
        for k in range(4):
            dot_tfidf = 0.0
            for _, _, val_norm, weights in matched_norm:
                dot_tfidf += val_norm * weights[k]
            dot_dense = 0.0
            for i, dense_spec in enumerate(dense_specs):
                dot_dense += dense_scaled[i] * dense_spec.weights[k]
            logits_list.append((dot_tfidf + dot_dense + intercepts[k]) / temperature)

        # 4. Numerically stable softmax
        max_z = max(logits_list[0], logits_list[1], logits_list[2], logits_list[3])
        exp0 = math.exp(logits_list[0] - max_z)
        exp1 = math.exp(logits_list[1] - max_z)
        exp2 = math.exp(logits_list[2] - max_z)
        exp3 = math.exp(logits_list[3] - max_z)
        sum_exp = exp0 + exp1 + exp2 + exp3

        probs = (
            exp0 / sum_exp,
            exp1 / sum_exp,
            exp2 / sum_exp,
            exp3 / sum_exp,
        )

        # Deterministic lowest-index argmax tie-breaker
        best_idx = 0
        best_prob = probs[0]
        for k in range(1, 4):
            if probs[k] > best_prob:
                best_prob = probs[k]
                best_idx = k
        predicted_class: IntentClass = INTENT_CLASS_ORDER[best_idx]

        p_cloud = min(1.0, max(0.0, probs[2] + probs[3]))
        confidence = max(p_cloud, 1.0 - p_cloud)

        entropy_sum = 0.0
        for p in probs:
            entropy_sum += p * math.log(max(p, 1e-12))
        normalized_entropy = max(0.0, min(1.0, -entropy_sum / _LOG_4))
        if normalized_entropy == 0.0:
            normalized_entropy = 0.0  # eliminate -0.0

        # 5. Deterministic additive top-feature explainability
        contributions: list[FeatureContribution] = []
        for _, term, val_norm, tw in matched_norm:
            contrib = 0.5 * ((tw[2] + tw[3]) - (tw[0] + tw[1])) * val_norm / temperature
            if abs(contrib) > 1e-9:
                contributions.append(
                    FeatureContribution(
                        name=term,
                        feature_type="tfidf",
                        value=val_norm,
                        cloud_contribution=contrib,
                        direction="CLOUD" if contrib >= 0.0 else "LOCAL",
                    )
                )
        for i, dense_spec in enumerate(dense_specs):
            dw = dense_spec.weights
            val_d = dense_scaled[i]
            contrib = 0.5 * ((dw[2] + dw[3]) - (dw[0] + dw[1])) * val_d / temperature
            if abs(contrib) > 1e-9:
                contributions.append(
                    FeatureContribution(
                        name=f"dense:{dense_spec.name}",
                        feature_type="dense",
                        value=val_d,
                        cloud_contribution=contrib,
                        direction="CLOUD" if contrib >= 0.0 else "LOCAL",
                    )
                )

        contributions.sort(key=lambda c: (-abs(c.cloud_contribution), c.name))
        top_features = tuple(contributions[: max(0, top_k)])

        class_probabilities = {
            INTENT_CLASS_ORDER[k].value: probs[k] for k in range(4)
        }

        prediction = MlPrediction(
            model_id=model.model_id,
            class_probabilities=class_probabilities,
            predicted_class=predicted_class,
            p_cloud=p_cloud,
            confidence=confidence,
            normalized_entropy=normalized_entropy,
            top_features=top_features,
            logits=(logits_list[0], logits_list[1], logits_list[2], logits_list[3]),
            dense_features=raw_dense,
            estimated_tokens=estimate_tokens(query),
        )
        return prediction, split
