"""System One Typed Decision Contract (Choice / Noul / Score + 3-Lane Deferral).

Defines the frozen, JSON-serializable typed decision primitives inspired by
late-2026 System One Decision Models (Microsoft Decision-1 ``Choice`` /
``Noul`` / ``Score``, TypeSafe AI ``Jev``, and Cloudflare ``Clef``) together
with a 3-lane selective-risk deferral contract (``ACT_AUTO``, ``CASCADE_VERIFY``,
``DEFER_UNCERTAIN``) and the standard ``MOBILE_ROUTING_SCHEMA``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from router_core.types import INTENT_CLASS_ORDER

CANONICAL_CLASSES: tuple[str, str, str, str] = (
    INTENT_CLASS_ORDER[0].value,
    INTENT_CLASS_ORDER[1].value,
    INTENT_CLASS_ORDER[2].value,
    INTENT_CLASS_ORDER[3].value,
)
CLASS_TO_IDX: dict[str, int] = {cls: i for i, cls in enumerate(CANONICAL_CLASSES)}

DIFFICULTY_LEVELS: tuple[str, str, str, str, str] = (
    "trivial",
    "simple",
    "moderate",
    "complex",
    "frontier",
)
DIFFICULTY_LEVEL_VALUES: tuple[float, float, float, float, float] = (
    0.0,
    0.25,
    0.50,
    0.75,
    1.0,
)

# Stochastic 4x5 class-to-difficulty transition matrix (each row sums to 1.0)
_DEFAULT_CLASS_TO_DIFFICULTY: tuple[tuple[float, float, float, float, float], ...] = (
    (0.65, 0.25, 0.08, 0.02, 0.00),  # LOCAL_TRANSFORM
    (0.20, 0.55, 0.20, 0.04, 0.01),  # LOCAL_SIMPLE_QA
    (0.02, 0.13, 0.45, 0.35, 0.05),  # CLOUD_FRESHNESS
    (0.00, 0.03, 0.12, 0.45, 0.40),  # CLOUD_COMPLEX_RESEARCH
)


class DecisionLane(StrEnum):
    """3-lane selective execution & deferral routing gate."""

    ACT_AUTO = "ACT_AUTO"
    CASCADE_VERIFY = "CASCADE_VERIFY"
    DEFER_UNCERTAIN = "DEFER_UNCERTAIN"


@dataclass(frozen=True)
class ChoiceQuestion:
    """Typed closed-set categorical decision question (``Choice``)."""

    name: str
    options: tuple[str, ...]
    instruction: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "Choice",
            "name": self.name,
            "options": list(self.options),
            "instruction": self.instruction,
        }


@dataclass(frozen=True)
class ChoiceAnswer:
    """Calibrated answer to a :class:`ChoiceQuestion`."""

    name: str
    selected: str
    probabilities: dict[str, float]
    confidence: float
    entropy: float
    epistemic_uncertainty: float
    lane: DecisionLane

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "selected": self.selected,
            "probabilities": {str(k): float(v) for k, v in self.probabilities.items()},
            "confidence": float(self.confidence),
            "entropy": float(self.entropy),
            "epistemic_uncertainty": float(self.epistemic_uncertainty),
            "lane": self.lane.value,
        }


@dataclass(frozen=True)
class NoulQuestion:
    """Typed orthogonal boolean proposition question (``Noul``)."""

    name: str
    statement: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "Noul",
            "name": self.name,
            "statement": self.statement,
        }


@dataclass(frozen=True)
class NoulAnswer:
    """Calibrated answer to a :class:`NoulQuestion`."""

    name: str
    value: bool
    probability_true: float
    confidence: float
    epistemic_uncertainty: float
    lane: DecisionLane

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": bool(self.value),
            "probability_true": float(self.probability_true),
            "confidence": float(self.confidence),
            "epistemic_uncertainty": float(self.epistemic_uncertainty),
            "lane": self.lane.value,
        }


@dataclass(frozen=True)
class ScoreQuestion:
    """Typed ordered ordinal-level scoring question (``Score``)."""

    name: str
    levels: tuple[str, ...]
    instruction: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "Score",
            "name": self.name,
            "levels": list(self.levels),
            "instruction": self.instruction,
        }


@dataclass(frozen=True)
class ScoreAnswer:
    """Calibrated distributional answer to a :class:`ScoreQuestion`.

    ``expected_score`` is normalized to ``[0.0, 1.0]`` over evenly spaced level
    values ``i / (L - 1)`` for ``i = 0 .. L - 1``, and ``variance`` is the
    second central moment under ``level_probabilities``.
    """

    name: str
    expected_score: float
    level_probabilities: tuple[float, ...]
    variance: float
    confidence: float
    epistemic_uncertainty: float
    lane: DecisionLane

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "expected_score": float(self.expected_score),
            "level_probabilities": [float(p) for p in self.level_probabilities],
            "variance": float(self.variance),
            "confidence": float(self.confidence),
            "epistemic_uncertainty": float(self.epistemic_uncertainty),
            "lane": self.lane.value,
        }


@dataclass(frozen=True)
class SystemOneQuestionSchema:
    """Bundled typed question schema for a System One decision task."""

    name: str
    choices: tuple[ChoiceQuestion, ...]
    nouls: tuple[NoulQuestion, ...]
    scores: tuple[ScoreQuestion, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "choices": [q.to_dict() for q in self.choices],
            "nouls": [q.to_dict() for q in self.nouls],
            "scores": [q.to_dict() for q in self.scores],
        }


MOBILE_ROUTING_SCHEMA: SystemOneQuestionSchema = SystemOneQuestionSchema(
    name="mobile_hybrid_routing_v1",
    choices=(
        ChoiceQuestion(
            name="intent_class",
            options=CANONICAL_CLASSES,
            instruction="Classify the mobile hybrid routing intent of the user prompt.",
        ),
    ),
    nouls=(
        NoulQuestion(
            name="needs_live_web",
            statement="Requires up-to-date post-cutoff world facts or web search",
        ),
        NoulQuestion(
            name="needs_deep_reasoning",
            statement="Requires multi-step research, synthesis, or comparative analysis",
        ),
        NoulQuestion(
            name="is_local_transform",
            statement="User supplied text/code/data to summarize, rewrite, translate, or transform",
        ),
    ),
    scores=(
        ScoreQuestion(
            name="difficulty_level",
            levels=DIFFICULTY_LEVELS,
            instruction="Estimate prompt difficulty from trivial on-device to frontier cloud reasoning.",
        ),
    ),
)


@dataclass(frozen=True)
class SystemOneDecision:
    """Unified typed System One decision output with uncertainty decomposition & 3-lane gate."""

    model_id: str
    choices: dict[str, ChoiceAnswer]
    nouls: dict[str, NoulAnswer]
    scores: dict[str, ScoreAnswer]
    p_cloud: float
    predicted_class: str
    class_probabilities: tuple[float, float, float, float]
    confidence: float
    aleatoric_uncertainty: float
    epistemic_uncertainty: float
    ood_distance: float
    lane: DecisionLane
    latency_ms: float

    @property
    def predicted_binary_target(self) -> str:
        """Canonical binary routing target (``CLOUD`` if ``p_cloud >= 0.5`` else ``LOCAL``)."""
        return "CLOUD" if self.p_cloud >= 0.5 else "LOCAL"

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "choices": {k: v.to_dict() for k, v in self.choices.items()},
            "nouls": {k: v.to_dict() for k, v in self.nouls.items()},
            "scores": {k: v.to_dict() for k, v in self.scores.items()},
            "p_cloud": float(self.p_cloud),
            "predicted_class": self.predicted_class,
            "predicted_binary_target": self.predicted_binary_target,
            "class_probabilities": [float(p) for p in self.class_probabilities],
            "confidence": float(self.confidence),
            "aleatoric_uncertainty": float(self.aleatoric_uncertainty),
            "epistemic_uncertainty": float(self.epistemic_uncertainty),
            "ood_distance": float(self.ood_distance),
            "lane": self.lane.value,
            "latency_ms": float(self.latency_ms),
        }


@runtime_checkable
class SystemOneModel(Protocol):
    """Protocol implemented by every System One decision model hypothesis."""

    model_id: str
    family: str
    description: str

    def decide(self, prompt: str) -> SystemOneDecision:
        """Produce a typed, calibrated :class:`SystemOneDecision` for a single prompt."""
        ...

    def decide_batch(self, prompts: Sequence[str]) -> list[SystemOneDecision]:
        """Produce typed decisions for a sequence of prompts."""
        ...


def decide_batch(model: SystemOneModel, prompts: Sequence[str]) -> list[SystemOneDecision]:
    """Batch evaluation helper calling ``model.decide`` over ``prompts``."""
    return [model.decide(prompt) for prompt in prompts]


def normalized_shannon_entropy(probs: Sequence[float]) -> float:
    """Compute normalized Shannon entropy in ``[0.0, 1.0]`` for a probability simplex."""
    k = len(probs)
    if k <= 1:
        return 0.0
    log_k = math.log(float(k))
    ent = 0.0
    for p in probs:
        clamped = max(float(p), 1e-12)
        ent -= clamped * math.log(clamped)
    normalized = max(0.0, min(1.0, ent / log_k))
    return 0.0 if normalized == 0.0 else normalized


def score_answer_from_level_probs(
    name: str,
    level_probabilities: Sequence[float],
    *,
    epistemic_uncertainty: float,
    lane: DecisionLane,
) -> ScoreAnswer:
    """Build a :class:`ScoreAnswer` from a 5-level probability distribution."""
    raw = [max(0.0, float(p)) for p in level_probabilities]
    total = sum(raw)
    if total <= 0.0:
        n = len(raw)
        norm = tuple(1.0 / float(n) for _ in range(n))
    else:
        norm = tuple(p / total for p in raw)

    n_levels = len(norm)
    values: tuple[float, ...]
    if n_levels <= 1:
        values = (0.0,)
    else:
        denom = float(n_levels - 1)
        values = tuple(float(i) / denom for i in range(n_levels))

    expected = sum(p * v for p, v in zip(norm, values, strict=True))
    variance = sum(p * ((v - expected) ** 2) for p, v in zip(norm, values, strict=True))
    max_var = 0.25  # maximum variance on [0, 1]
    score_conf = max(0.0, min(1.0, 1.0 - math.sqrt(max(0.0, variance) / max_var)))
    return ScoreAnswer(
        name=name,
        expected_score=float(expected),
        level_probabilities=norm,
        variance=float(variance),
        confidence=float(score_conf),
        epistemic_uncertainty=float(max(0.0, min(1.0, epistemic_uncertainty))),
        lane=lane,
    )


def default_difficulty_distribution(
    class_probabilities: tuple[float, float, float, float],
    epistemic_uncertainty: float = 0.0,
) -> tuple[float, float, float, float, float]:
    """Project 4-class intent probabilities + epistemic uncertainty onto 5 difficulty levels."""
    levels = [0.0, 0.0, 0.0, 0.0, 0.0]
    for cls_idx, prob in enumerate(class_probabilities):
        row = _DEFAULT_CLASS_TO_DIFFICULTY[cls_idx]
        for lvl_idx in range(5):
            levels[lvl_idx] += float(prob) * row[lvl_idx]

    # Higher epistemic uncertainty smoothly flattens the difficulty distribution toward uniform
    ep = max(0.0, min(1.0, float(epistemic_uncertainty)))
    blend = 0.35 * ep
    blended = [(1.0 - blend) * v + blend * 0.20 for v in levels]
    total = sum(blended)
    if total <= 0.0:
        return (0.20, 0.20, 0.20, 0.20, 0.20)
    return (
        blended[0] / total,
        blended[1] / total,
        blended[2] / total,
        blended[3] / total,
        blended[4] / total,
    )


def build_mobile_routing_decision(
    *,
    model_id: str,
    class_probabilities: tuple[float, float, float, float],
    p_cloud: float,
    confidence: float,
    aleatoric_uncertainty: float,
    epistemic_uncertainty: float,
    ood_distance: float,
    lane: DecisionLane,
    latency_ms: float,
    noul_probabilities: Mapping[str, float] | None = None,
    difficulty_level_probabilities: Sequence[float] | None = None,
) -> SystemOneDecision:
    """Assemble a canonical :class:`SystemOneDecision` conforming to ``MOBILE_ROUTING_SCHEMA``."""
    probs = tuple(max(0.0, float(p)) for p in class_probabilities)
    total = sum(probs)
    if total <= 0.0:
        norm_probs: tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25)
    else:
        norm_probs = (
            probs[0] / total,
            probs[1] / total,
            probs[2] / total,
            probs[3] / total,
        )

    best_idx = 0
    best_p = norm_probs[0]
    for k in range(1, 4):
        if norm_probs[k] > best_p:
            best_p = norm_probs[k]
            best_idx = k
    predicted_class = CANONICAL_CLASSES[best_idx]

    p_cloud_clamped = max(0.0, min(1.0, float(p_cloud)))
    conf_clamped = max(0.0, min(1.0, float(confidence)))
    aleatoric_clamped = max(0.0, min(1.0, float(aleatoric_uncertainty)))
    epistemic_clamped = max(0.0, min(1.0, float(epistemic_uncertainty)))
    ood_clamped = max(0.0, float(ood_distance))

    intent_choice = ChoiceAnswer(
        name="intent_class",
        selected=predicted_class,
        probabilities={CANONICAL_CLASSES[k]: norm_probs[k] for k in range(4)},
        confidence=float(best_p),
        entropy=normalized_shannon_entropy(norm_probs),
        epistemic_uncertainty=epistemic_clamped,
        lane=lane,
    )

    # Orthogonal Noul answers (either directly supplied by H2/H5 heads or derived from posteriors)
    default_nouls = {
        "needs_live_web": norm_probs[2],
        "needs_deep_reasoning": norm_probs[3],
        "is_local_transform": norm_probs[0],
    }
    nouls_out: dict[str, NoulAnswer] = {}
    for q in MOBILE_ROUTING_SCHEMA.nouls:
        raw_p = (
            float(noul_probabilities[q.name])
            if (noul_probabilities is not None and q.name in noul_probabilities)
            else default_nouls[q.name]
        )
        p_true = max(0.0, min(1.0, raw_p))
        noul_conf = max(p_true, 1.0 - p_true)
        if epistemic_clamped >= 0.35 or noul_conf < 0.60:
            noul_lane = DecisionLane.DEFER_UNCERTAIN
        elif noul_conf < 0.78:
            noul_lane = DecisionLane.CASCADE_VERIFY
        else:
            noul_lane = DecisionLane.ACT_AUTO
        nouls_out[q.name] = NoulAnswer(
            name=q.name,
            value=bool(p_true >= 0.5),
            probability_true=p_true,
            confidence=noul_conf,
            epistemic_uncertainty=epistemic_clamped,
            lane=noul_lane,
        )

    lvl_probs = (
        tuple(float(v) for v in difficulty_level_probabilities)
        if difficulty_level_probabilities is not None
        else default_difficulty_distribution(norm_probs, epistemic_clamped)
    )
    difficulty_score = score_answer_from_level_probs(
        "difficulty_level",
        lvl_probs,
        epistemic_uncertainty=epistemic_clamped,
        lane=lane,
    )

    return SystemOneDecision(
        model_id=model_id,
        choices={"intent_class": intent_choice},
        nouls=nouls_out,
        scores={"difficulty_level": difficulty_score},
        p_cloud=p_cloud_clamped,
        predicted_class=predicted_class,
        class_probabilities=norm_probs,
        confidence=conf_clamped,
        aleatoric_uncertainty=aleatoric_clamped,
        epistemic_uncertainty=epistemic_clamped,
        ood_distance=ood_clamped,
        lane=lane,
        latency_ms=max(0.0, float(latency_ms)),
    )
