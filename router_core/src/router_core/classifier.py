"""Portable temperature-calibrated 4-class Multinomial Logistic Regression classifier.

Executes in strict IEEE-754 float64 arithmetic with ascending-index summation
order to achieve <= 1e-6 (practically <= 1e-14) parity with both scikit-learn
and the Kotlin ``:router-core`` JVM implementation.
"""

from __future__ import annotations

import math
from collections import Counter

from router_core.features import (
    CompiledCueMatchers,
    estimate_tokens,
    extract_dense_features,
    normalize_text,
    tokenize_words,
)
from router_core.types import (
    INTENT_CLASS_ORDER,
    FeatureContribution,
    IntentClass,
    MlPrediction,
    RouterModelArtifact,
)

_LOG_4 = math.log(4.0)


class MlRouterClassifier:
    """Zero-dependency pure Python 4-class router classifier with explainability."""

    def __init__(self, model: RouterModelArtifact) -> None:
        self.model = model
        self._cue_matchers = CompiledCueMatchers(model.cue_lists)

    @property
    def model_id(self) -> str:
        return self.model.model_id

    def predict(self, query: str, *, top_k: int = 8) -> MlPrediction:
        """Run deterministic calibrated forward pass and compute top features."""
        normalized = normalize_text(query)
        words = tokenize_words(normalized)

        # 1. Sparse TF-IDF (sublinear TF + frozen IDF + L2 normalization)
        vocab = self.model.tfidf_vocab
        term_counts: dict[str, int] = {}

        if words:
            for word in words:
                key = f"w:{word}"
                if key in vocab:
                    term_counts[key] = term_counts.get(key, 0) + 1
            for i in range(len(words) - 1):
                key = f"w:{words[i]} {words[i + 1]}"
                if key in vocab:
                    term_counts[key] = term_counts.get(key, 0) + 1

        if normalized:
            ws_counts = Counter(normalized.split(" "))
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

        # 2. 18 Standardized dense features (ascending index 0..17)
        raw_dense = extract_dense_features(
            query,
            normalized=normalized,
            word_tokens=words,
            cue_matchers=self._cue_matchers,
        )
        dense_specs = self.model.dense_features
        dense_std: list[float] = []
        for i, dense_spec in enumerate(dense_specs):
            val = (raw_dense[i] - dense_spec.mean) / dense_spec.std if dense_spec.std > 0.0 else 0.0
            dense_std.append(val)

        # 3. Temperature-scaled logits (ascending index dot products)
        temperature = self.model.temperature
        intercepts = self.model.intercepts
        logits_list: list[float] = []
        for k in range(4):
            dot_tfidf = 0.0
            for _, _, val_norm, weights in matched_norm:
                dot_tfidf += val_norm * weights[k]
            dot_dense = 0.0
            for i, dense_spec in enumerate(dense_specs):
                dot_dense += dense_std[i] * dense_spec.weights[k]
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
            val_std = dense_std[i]
            contrib = 0.5 * ((dw[2] + dw[3]) - (dw[0] + dw[1])) * val_std / temperature
            if abs(contrib) > 1e-9:
                contributions.append(
                    FeatureContribution(
                        name=f"dense:{dense_spec.name}",
                        feature_type="dense",
                        value=val_std,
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
            model_id=self.model.model_id,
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
