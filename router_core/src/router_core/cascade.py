"""L7 post-local cascading confidence gate (``CascadeEvaluator``).

Compiles ``refusal_staleness_patterns`` and ``classification_prompt_prefixes``
directly from ``shared/router_model/policy_defaults_v1.json`` so Python and
Kotlin share a single source of truth.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

from router_core.features import normalize_text, tokenize_words, trim_portable
from router_core.types import (
    CascadeAction,
    CascadeDecision,
    CascadeSignal,
    PolicyDefaultsArtifact,
    PolicyLevel,
    ReasonCode,
    RouteDecision,
)


def _has_unicode_letter_or_digit(text: str) -> bool:
    """Return True if ``text`` contains at least one Unicode letter (L*) or decimal digit (Nd).

    Matches Kotlin/JVM ``text.codePoints().anyMatch(Character::isLetterOrDigit)`` identically
    (unlike ``str.isalnum()``, which also accepts Unicode No/Nl symbols such as ① or Ⅰ).
    """
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] == "L" or cat == "Nd":
            return True
    return False


class CascadeEvaluator:
    """Evaluates on-device model output quality to decide whether to escalate to cloud."""

    def __init__(self, policy: PolicyDefaultsArtifact) -> None:
        self.policy = policy
        self.cfg = policy.cascade
        self._refusal_patterns: tuple[re.Pattern[str], ...] = tuple(
            re.compile(pat, re.ASCII | re.IGNORECASE)
            for pat in self.cfg.refusal_staleness_patterns
        )
        prefixes = tuple(
            sorted((p.lower() for p in self.cfg.classification_prompt_prefixes if p), key=len, reverse=True)
        )
        self._classification_prefix_pattern: re.Pattern[str] | None = (
            re.compile(r"^(?:" + "|".join(re.escape(p) for p in prefixes) + r")(?![a-z0-9])", re.ASCII)
            if prefixes
            else None
        )
        self._classification_phrase_patterns: tuple[re.Pattern[str], ...] = tuple(
            re.compile(r"(?<![a-z0-9])" + re.escape(phrase.lower()) + r"(?![a-z0-9])", re.ASCII)
            for phrase in self.cfg.classification_prompt_phrases
            if phrase
        )

    def is_classification_prompt(self, prompt: str) -> bool:
        """Return True if ``prompt`` asks for a short classification/label output."""
        norm = normalize_text(prompt)
        if not norm:
            return False
        if (
            self._classification_prefix_pattern is not None
            and self._classification_prefix_pattern.match(norm) is not None
        ):
            return True
        return any(pat.search(norm) is not None for pat in self._classification_phrase_patterns)

    def evaluate(
        self,
        *,
        prompt: str,
        local_response: str,
        route_decision: RouteDecision,
        hop_count: int = 0,
        mean_token_logprob: float | None = None,
    ) -> CascadeDecision:
        """Score a local response and return an ``ACCEPT_LOCAL`` or ``ESCALATE_CLOUD`` decision."""
        if isinstance(hop_count, bool) or hop_count < 0:
            raise ValueError(f"hop_count must be >= 0, got {hop_count!r}")
        cfg = self.cfg

        # Hard Gate 1: Max cascade hops
        if hop_count >= cfg.max_cascade_hops:
            return CascadeDecision(
                action=CascadeAction.ACCEPT_LOCAL,
                should_escalate=False,
                cascade_score=0.0,
                threshold=cfg.escalate_threshold,
                triggered_signals=(),
                reason_code=ReasonCode.CASCADE_MAX_HOPS_REACHED,
                hop_count=hop_count,
                explanation=(
                    f"Cascade hop budget exhausted (hop_count={hop_count} >= {cfg.max_cascade_hops}); "
                    "accepting local response."
                ),
            )

        # Hard Gate 2: Cloud disallowed by L1 rejection, L2 privacy, or L3 connectivity
        if not route_decision.cloud_allowed:
            if route_decision.primary_reason == ReasonCode.INVALID_EMPTY_PROMPT:
                reason = ReasonCode.INVALID_EMPTY_PROMPT
            else:
                privacy_blocked = (
                    route_decision.policy_level_triggered == PolicyLevel.L2_PRIVACY_GUARD
                    or route_decision.primary_reason
                    in (
                        ReasonCode.PRIVACY_PII_FORCED_LOCAL,
                        ReasonCode.BLOCKED_PRIVACY_NO_LOCAL,
                    )
                )
                reason = (
                    ReasonCode.CASCADE_BLOCKED_PRIVACY
                    if privacy_blocked
                    else ReasonCode.CASCADE_BLOCKED_OFFLINE
                )
            return CascadeDecision(
                action=CascadeAction.KEEP_LOCAL_CLOUD_DISALLOWED,
                should_escalate=False,
                cascade_score=0.0,
                threshold=cfg.escalate_threshold,
                triggered_signals=(),
                reason_code=reason,
                hop_count=hop_count,
                explanation=(
                    f"Cloud escalation disallowed by prior policy ({reason.value}); "
                    "keeping local response."
                ),
            )

        # Compute additive L7 signals
        score = 0.0
        triggered: list[str] = []

        resp_trimmed = trim_portable(local_response)
        resp_norm = normalize_text(local_response)
        resp_tokens = tokenize_words(resp_norm)

        # Signal 1: Refusal / staleness / knowledge-cutoff cue (+0.60)
        if resp_norm and any(pat.search(resp_norm) is not None for pat in self._refusal_patterns):
            score += cfg.weights.refusal_staleness_cue
            triggered.append(CascadeSignal.REFUSAL_OR_STALENESS_CUE.value)

        # Signal 2: 4-gram repetition loop OR low unique-token ratio (+0.60 added ONCE).
        # Intentionally operates over canonical cross-language ASCII word tokens (tokenize_words)
        # so purely non-Latin text requires no locale-specific segmenter in Python or Kotlin.
        repetition_triggered = False
        n = cfg.repetition_ngram_size
        if len(resp_tokens) >= n:
            ngram_counts = Counter(
                tuple(resp_tokens[i : i + n]) for i in range(len(resp_tokens) - n + 1)
            )
            if ngram_counts and max(ngram_counts.values()) >= cfg.repetition_min_repeats:
                repetition_triggered = True
                triggered.append(CascadeSignal.REPETITION_LOOP.value)

        diversity_triggered = False
        if len(resp_tokens) >= cfg.low_diversity_min_tokens:
            unique_ratio = float(len(set(resp_tokens))) / float(len(resp_tokens))
            if unique_ratio < cfg.low_diversity_max_unique_ratio:
                diversity_triggered = True
                triggered.append(CascadeSignal.LOW_UNIQUE_TOKEN_RATIO.value)

        if repetition_triggered or diversity_triggered:
            score += cfg.weights.repetition_or_low_diversity

        # Signal 3: Empty (always +0.50), zero Unicode letters/decimal-digits (pure emoji,
        # punctuation, or symbol garbage — always +0.50), or abnormally short (< 12 code
        # points) on a non-classification prompt (+0.50).
        if len(resp_trimmed) == 0:
            score += cfg.weights.degenerate_short_output
            triggered.append(CascadeSignal.EMPTY_RESPONSE.value)
        elif not _has_unicode_letter_or_digit(resp_trimmed) or (
            len(resp_trimmed) < cfg.min_non_classification_chars
            and not self.is_classification_prompt(prompt)
        ):
            score += cfg.weights.degenerate_short_output
            triggered.append(CascadeSignal.DEGENERATE_SHORT_OUTPUT.value)

        # Signal 4: Optional runtime mean token logprob (+0.45)
        if (
            mean_token_logprob is not None
            and math.isfinite(mean_token_logprob)
            and mean_token_logprob < cfg.min_mean_token_logprob
        ):
            score += cfg.weights.low_mean_logprob
            triggered.append(CascadeSignal.LOW_MEAN_LOGPROB.value)

        if score >= cfg.escalate_threshold:
            return CascadeDecision(
                action=CascadeAction.ESCALATE_CLOUD,
                should_escalate=True,
                cascade_score=score,
                threshold=cfg.escalate_threshold,
                triggered_signals=tuple(triggered),
                reason_code=ReasonCode.CASCADED_LOW_LOCAL_CONFIDENCE,
                hop_count=hop_count,
                explanation=(
                    f"Cascade score {score:.2f} >= {cfg.escalate_threshold:.2f} "
                    f"(signals={', '.join(triggered)}); escalating to cloud research agent."
                ),
            )

        return CascadeDecision(
            action=CascadeAction.ACCEPT_LOCAL,
            should_escalate=False,
            cascade_score=score,
            threshold=cfg.escalate_threshold,
            triggered_signals=tuple(triggered),
            reason_code=ReasonCode.CASCADE_ACCEPTED_LOCAL,
            hop_count=hop_count,
            explanation=(
                f"Cascade score {score:.2f} < {cfg.escalate_threshold:.2f}; accepting local answer."
            ),
        )
