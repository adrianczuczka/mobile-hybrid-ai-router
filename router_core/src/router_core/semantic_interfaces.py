"""Pluggable semantic encoder & classifier seams (F26).

Provides pure-Python zero-dependency protocols and a deterministic IEEE-754 float64
linear classification head over L2-normalized dense embeddings + optional clipped,
norm-balanced structural dense features (ready for EmbeddingGemma / Model2Vec).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from router_core.features import (
    DEFAULT_CUE_LISTS,
    DENSE_FEATURE_NAMES,
    CompiledCueMatchers,
    estimate_tokens,
    extract_dense_features,
    normalize_text,
    tokenize_words,
)
from router_core.types import (
    INTENT_CLASS_ORDER,
    DenseFeatureSpec,
    FeatureContribution,
    IntentClass,
    MlPrediction,
)

_LOG_4 = math.log(4.0)


@runtime_checkable
class RouterClassifier(Protocol):
    """Pluggable 4-class intent classifier interface implemented by ``MlRouterClassifier``."""

    @property
    def model_id(self) -> str: ...

    def predict(self, query: str, *, top_k: int = 8) -> MlPrediction: ...


@runtime_checkable
class SemanticEmbeddingProvider(Protocol):
    """Pluggable on-device dense text embedding provider seam (nullable when unavailable)."""

    @property
    def provider_id(self) -> str: ...

    @property
    def embedding_dimension(self) -> int: ...

    @property
    def is_available(self) -> bool: ...

    def embed(self, text: str) -> tuple[float, ...] | None: ...


@dataclass(frozen=True)
class EmbeddingHeadSpec:
    """Calibrated linear classification head over L2-normalized dense embeddings."""

    model_id: str
    embedding_dim: int
    temperature: float
    intercepts: tuple[float, float, float, float]
    embedding_weights: tuple[
        tuple[float, ...],
        tuple[float, ...],
        tuple[float, ...],
        tuple[float, ...],
    ]
    dense_features: tuple[DenseFeatureSpec, ...] = ()
    dense_z_clip: float = 3.0
    dense_block_scale: float = 1.0
    cue_lists: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: DEFAULT_CUE_LISTS)
    canary_text: str | None = None
    canary_embedding: tuple[float, ...] | None = None
    canary_min_cosine: float = 0.95

    def __post_init__(self) -> None:
        if isinstance(self.embedding_dim, bool) or self.embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be > 0, got {self.embedding_dim}")
        if (
            isinstance(self.temperature, bool)
            or not math.isfinite(self.temperature)
            or self.temperature < 1e-6
        ):
            raise ValueError(
                f"temperature must be finite and >= 1e-6, got {self.temperature}"
            )
        if len(self.intercepts) != 4 or not all(math.isfinite(b) for b in self.intercepts):
            raise ValueError("intercepts must contain 4 finite floats.")
        if len(self.embedding_weights) != 4:
            raise ValueError("embedding_weights must have exactly 4 class weight rows.")
        for k, row in enumerate(self.embedding_weights):
            if len(row) != self.embedding_dim:
                raise ValueError(
                    f"embedding_weights[{k}] length {len(row)} != embedding_dim {self.embedding_dim}"
                )
            if not all(math.isfinite(w) for w in row):
                raise ValueError(f"embedding_weights[{k}] contains non-finite value.")
        if self.dense_features:
            names = tuple(df.name for df in self.dense_features)
            if names != DENSE_FEATURE_NAMES:
                raise ValueError(
                    "dense_features must either be empty or match canonical 18 DENSE_FEATURE_NAMES."
                )
            for df in self.dense_features:
                if not math.isfinite(df.mean) or not math.isfinite(df.std) or df.std < 0.0:
                    raise ValueError(f"Invalid mean/std on dense feature {df.name!r}")
                if len(df.weights) != 4 or not all(math.isfinite(w) for w in df.weights):
                    raise ValueError(f"Invalid weights on dense feature {df.name!r}")
        if not math.isfinite(self.dense_z_clip) or self.dense_z_clip <= 0.0:
            raise ValueError(f"dense_z_clip must be finite and > 0, got {self.dense_z_clip}")
        if not math.isfinite(self.dense_block_scale) or self.dense_block_scale < 0.0:
            raise ValueError(
                f"dense_block_scale must be finite and >= 0, got {self.dense_block_scale}"
            )
        if self.canary_embedding is not None:
            if len(self.canary_embedding) != self.embedding_dim:
                raise ValueError("canary_embedding length must equal embedding_dim.")
            if not all(math.isfinite(v) for v in self.canary_embedding):
                raise ValueError("canary_embedding contains non-finite value.")
        if not math.isfinite(self.canary_min_cosine) or not (-1.0 <= self.canary_min_cosine <= 1.0):
            raise ValueError(
                f"canary_min_cosine must be in [-1.0, 1.0], got {self.canary_min_cosine}"
            )


def l2_normalize(vector: Sequence[float]) -> tuple[float, ...]:
    """L2-normalize a finite float64 vector in strict ascending index order without overflow/underflow."""
    vals: list[float] = []
    max_abs = 0.0
    for i, val in enumerate(vector):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"Vector element at index {i} is non-numeric: {val!r}")
        f = float(val)
        if not math.isfinite(f):
            raise ValueError(f"Vector element at index {i} is non-finite: {val!r}")
        vals.append(f)
        a = abs(f)
        if a > max_abs:
            max_abs = a
    if max_abs == 0.0:
        return tuple(0.0 for _ in vals)
    scaled_norm_sq = 0.0
    for f in vals:
        s = f / max_abs
        scaled_norm_sq += s * s
    scaled_norm = math.sqrt(scaled_norm_sq)
    return tuple((f / max_abs) / scaled_norm for f in vals)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute exact IEEE-754 float64 cosine similarity between two equal-length vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} != {len(b)}")
    a_norm = l2_normalize(a)
    b_norm = l2_normalize(b)
    dot = 0.0
    for i in range(len(a_norm)):
        dot += a_norm[i] * b_norm[i]
    return max(-1.0, min(1.0, dot))


class EmbeddingLinearRouterClassifier:
    """Temperature-scaled linear `.head` classifier over normalized semantic embeddings.

    Conforms to :class:`RouterClassifier` and executes in strict ascending-index
    IEEE-754 float64 arithmetic for ``<= 1e-12`` Python <-> Kotlin parity.
    """

    def __init__(
        self,
        head: EmbeddingHeadSpec,
        embedding_provider: SemanticEmbeddingProvider | None = None,
        *,
        fallback_classifier: RouterClassifier | None = None,
    ) -> None:
        self.head = head
        self.embedding_provider = embedding_provider
        self.fallback_classifier = fallback_classifier
        self._cue_matchers = CompiledCueMatchers(head.cue_lists)

    @property
    def model_id(self) -> str:
        return self.head.model_id

    def verify_canary(self) -> bool:
        """Verify embedding backend compatibility against the head's canary vector."""
        if (
            self.head.canary_text is None
            or self.head.canary_embedding is None
            or self.embedding_provider is None
        ):
            return False
        try:
            if not self.embedding_provider.is_available:
                return False
            actual = self.embedding_provider.embed(self.head.canary_text)
        except Exception:
            return False
        if actual is None or len(actual) != self.head.embedding_dim:
            return False
        for v in actual:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                return False
        return cosine_similarity(actual, self.head.canary_embedding) >= self.head.canary_min_cosine

    def predict(self, query: str, *, top_k: int = 8) -> MlPrediction:
        """Embed ``query`` via ``embedding_provider`` and run the linear head, or fall back."""
        embedding: tuple[float, ...] | None = None
        provider_error: Exception | None = None
        if self.embedding_provider is not None:
            try:
                if self.embedding_provider.is_available:
                    embedding = self.embedding_provider.embed(query)
            except Exception as exc:
                provider_error = exc
                embedding = None
        if embedding is not None:
            if self.fallback_classifier is not None:
                try:
                    return self.predict_from_embedding(query, embedding, top_k=top_k)
                except (ValueError, TypeError):
                    return self.fallback_classifier.predict(query, top_k=top_k)
            return self.predict_from_embedding(query, embedding, top_k=top_k)
        if self.fallback_classifier is not None:
            return self.fallback_classifier.predict(query, top_k=top_k)
        if provider_error is not None:
            raise RuntimeError(
                f"SemanticEmbeddingProvider raised {type(provider_error).__name__} "
                "and no fallback_classifier is configured."
            ) from provider_error
        raise RuntimeError(
            "SemanticEmbeddingProvider returned None/unavailable and no fallback_classifier is configured."
        )

    def predict_from_embedding(
        self,
        query: str,
        embedding: Sequence[float],
        *,
        top_k: int = 8,
    ) -> MlPrediction:
        """Run deterministic calibrated forward pass directly from a precomputed embedding."""
        head = self.head
        if len(embedding) != head.embedding_dim:
            raise ValueError(
                f"Expected embedding of dimension {head.embedding_dim}, got {len(embedding)}"
            )

        # 1. L2-normalize embedding in strict ascending index order
        emb_norm = l2_normalize(embedding)

        # 2. Optional clipped & norm-balanced 18 structural dense features
        normalized = normalize_text(query)
        words = tokenize_words(normalized)
        raw_dense: tuple[float, ...]
        dense_scaled: list[float] = []
        if head.dense_features:
            raw_dense = extract_dense_features(
                query,
                normalized=normalized,
                word_tokens=words,
                cue_matchers=self._cue_matchers,
            )
            z_clip = head.dense_z_clip
            scale = head.dense_block_scale
            for i, dense_spec in enumerate(head.dense_features):
                z = (
                    (raw_dense[i] - dense_spec.mean) / dense_spec.std
                    if dense_spec.std > 0.0
                    else 0.0
                )
                z_clipped = max(-z_clip, min(z_clip, z))
                dense_scaled.append(z_clipped * scale)
        else:
            raw_dense = ()

        # 3. Temperature-scaled logits (strict ascending index dot products)
        temperature = head.temperature
        intercepts = head.intercepts
        logits_list: list[float] = []
        for k in range(4):
            w_emb = head.embedding_weights[k]
            dot_emb = 0.0
            for i in range(head.embedding_dim):
                dot_emb += emb_norm[i] * w_emb[i]
            dot_dense = 0.0
            for i, dense_spec in enumerate(head.dense_features):
                dot_dense += dense_scaled[i] * dense_spec.weights[k]
            z_k = (dot_emb + dot_dense + intercepts[k]) / temperature
            if not math.isfinite(z_k):
                raise ValueError(f"Non-finite logit computed for class {k}: {z_k!r}")
            logits_list.append(z_k)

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
        w0, w1, w2, w3 = head.embedding_weights
        for i in range(head.embedding_dim):
            val_e = emb_norm[i]
            contrib = 0.5 * ((w2[i] + w3[i]) - (w0[i] + w1[i])) * val_e / temperature
            if abs(contrib) > 1e-9:
                contributions.append(
                    FeatureContribution(
                        name=f"emb:{i}",
                        feature_type="embedding",
                        value=val_e,
                        cloud_contribution=contrib,
                        direction="CLOUD" if contrib >= 0.0 else "LOCAL",
                    )
                )
        for i, dense_spec in enumerate(head.dense_features):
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

        return MlPrediction(
            model_id=head.model_id,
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
