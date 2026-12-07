"""Streaming Early-Abort Prefix Cascade Monitor (F25).

Inspects incremental local LLM text chunks during ``LOCAL_THEN_CASCADE`` execution
so refusals, staleness disclaimers, 4-gram repetition loops, degenerate spam,
prefill/inter-token stalls, or low runtime logprobs trigger immediate mid-stream
cancellation and cloud escalation — while preserving exact L7 ``CascadeEvaluator``
finalization when no early abort fires.
"""

from __future__ import annotations

import math
import re

from router_core.cascade import CascadeEvaluator, _has_unicode_letter_or_digit
from router_core.features import normalize_text, tokenize_words, trim_portable
from router_core.types import (
    CascadeAction,
    CascadeDecision,
    PolicyDefaultsArtifact,
    PrefixCascadeAction,
    PrefixCascadeUpdate,
    ReasonCode,
    RouteDecision,
    StreamingCascadeConfig,
    StreamingCascadeSignal,
)

_SENTENCE_BOUNDARY_CHARS = frozenset({".", "!", "?", "\n"})


class StreamingCascadeMonitor:
    """Deterministic stateful prefix monitor mirrored identically in Kotlin ``:router-core``."""

    def __init__(
        self,
        *,
        policy: PolicyDefaultsArtifact,
        prompt: str,
        ex_ante_p_cloud: float,
        cloud_allowed: bool,
        hop_count: int = 0,
        streaming_config: StreamingCascadeConfig | None = None,
        cascade_evaluator: CascadeEvaluator | None = None,
    ) -> None:
        if isinstance(hop_count, bool) or hop_count < 0:
            raise ValueError(f"hop_count must be >= 0, got {hop_count!r}")
        if isinstance(ex_ante_p_cloud, bool) or not math.isfinite(float(ex_ante_p_cloud)):
            raise ValueError(f"ex_ante_p_cloud must be finite, got {ex_ante_p_cloud!r}")

        self.policy = policy
        self.prompt = prompt
        self.ex_ante_p_cloud = max(0.0, min(1.0, float(ex_ante_p_cloud)))
        self.cloud_allowed = bool(cloud_allowed)
        self.hop_count = int(hop_count)
        self.cfg = policy.streaming_cascade if streaming_config is None else streaming_config
        self._cascade_evaluator = (
            CascadeEvaluator(policy) if cascade_evaluator is None else cascade_evaluator
        )
        self._refusal_patterns: tuple[re.Pattern[str], ...] = tuple(
            re.compile(pat, re.ASCII | re.IGNORECASE)
            for pat in policy.cascade.refusal_staleness_patterns
        )

        # Mutable streaming prefix state
        self._chunks: list[str] = []
        self._chunk_count: int = 0
        self._has_visible_chunk: bool = False
        self._max_elapsed_ms: float = 0.0
        self._last_token_elapsed_ms: float = 0.0
        self._last_checked_cp_len: int = 0
        self._last_token_count: int = 0
        self._last_running_mean_token_logprob: float | None = None
        self._aborted_update: PrefixCascadeUpdate | None = None

        # Incremental n-gram counter over committed (non-trailing) word tokens
        self._committed_tokens: list[str] = []
        self._committed_ngram_counts: dict[tuple[str, ...], int] = {}
        self._committed_max_ngram_count: int = 0

    @property
    def has_aborted(self) -> bool:
        return self._aborted_update is not None

    @property
    def aborted_update(self) -> PrefixCascadeUpdate | None:
        return self._aborted_update

    @property
    def accumulated_text(self) -> str:
        return "".join(self._chunks)

    @staticmethod
    def _sanitize_elapsed_ms(elapsed_ms: float) -> float:
        if isinstance(elapsed_ms, bool) or not isinstance(elapsed_ms, (int, float)):
            return 0.0
        val = float(elapsed_ms)
        if not math.isfinite(val) or val < 0.0:
            return 0.0
        return val

    @staticmethod
    def _sanitize_optional_logprob(logprob: float | None) -> float | None:
        if logprob is None or isinstance(logprob, bool) or not isinstance(logprob, (int, float)):
            return None
        val = float(logprob)
        return val if math.isfinite(val) else None

    def _update_incremental_ngrams(self, tokens: list[str], ngram_size: int) -> int:
        """Update incremental n-gram table for committed tokens and return exact max count."""
        if len(tokens) < ngram_size:
            return 0

        # Commit all tokens before the final token (the final token could still grow on next chunk)
        commit_limit = max(0, len(tokens) - 1)
        prev_committed = len(self._committed_tokens)

        # Verify committed prefix still matches (handles rare combining/apostrophe merges across chunks)
        prefix_matches = prev_committed <= commit_limit
        if prefix_matches and prev_committed > 0:
            for idx in range(prev_committed):
                if self._committed_tokens[idx] != tokens[idx]:
                    prefix_matches = False
                    break

        if not prefix_matches:
            self._committed_tokens = []
            self._committed_ngram_counts.clear()
            self._committed_max_ngram_count = 0
            prev_committed = 0

        if commit_limit > prev_committed:
            self._committed_tokens.extend(tokens[prev_committed:commit_limit])
            start_i = max(0, prev_committed - ngram_size + 1)
            end_i = commit_limit - ngram_size + 1
            for i in range(start_i, end_i):
                gram = tuple(self._committed_tokens[i : i + ngram_size])
                new_cnt = self._committed_ngram_counts.get(gram, 0) + 1
                self._committed_ngram_counts[gram] = new_cnt
                if new_cnt > self._committed_max_ngram_count:
                    self._committed_max_ngram_count = new_cnt

        # Check the single tentative n-gram ending at the trailing uncommitted token
        max_count = self._committed_max_ngram_count
        if len(tokens) >= ngram_size:
            tail_gram = tuple(tokens[len(tokens) - ngram_size : len(tokens)])
            tail_cnt = self._committed_ngram_counts.get(tail_gram, 0) + 1
            if tail_cnt > max_count:
                max_count = tail_cnt
        return max_count

    def _score_prefix(
        self,
        *,
        text: str,
        trimmed: str,
        trimmed_cp_len: int,
        is_stall: bool,
        mean_logprob: float | None,
    ) -> tuple[float, list[str], int]:
        """Evaluate prefix-safe streaming signals (excludes premature empty/short checks)."""
        cfg = self.cfg
        norm = normalize_text(text)
        tokens = tokenize_words(norm)
        token_count = len(tokens)

        score = 0.0
        triggered: list[str] = []
        post_hoc_fired = False
        marginal_logprob_fired = False

        # 1. Early refusal or staleness disclaimer (+0.60)
        if norm and any(pat.search(norm) is not None for pat in self._refusal_patterns):
            score += cfg.weight_refusal_staleness
            triggered.append(StreamingCascadeSignal.EARLY_REFUSAL_OR_STALENESS.value)
            post_hoc_fired = True

        # 2. Early 4-gram repetition loop OR low unique-token ratio (+0.60 combined once)
        rep_fired = False
        ngram_size = self.policy.cascade.repetition_ngram_size
        max_ngram_repeats = self._update_incremental_ngrams(tokens, ngram_size)
        if max_ngram_repeats >= self.policy.cascade.repetition_min_repeats:
            rep_fired = True
            triggered.append(StreamingCascadeSignal.EARLY_REPETITION_LOOP.value)

        div_fired = False
        if token_count >= self.policy.cascade.low_diversity_min_tokens:
            unique_ratio = float(len(set(tokens))) / float(token_count)
            if unique_ratio < self.policy.cascade.low_diversity_max_unique_ratio:
                div_fired = True
                triggered.append(StreamingCascadeSignal.EARLY_LOW_UNIQUE_TOKEN_RATIO.value)

        if rep_fired or div_fired:
            score += cfg.weight_repetition_or_low_diversity
            post_hoc_fired = True

        # 3. Degenerate non-alphanumeric prefix spam (+0.55)
        if trimmed_cp_len >= cfg.degenerate_non_alnum_min_chars and not _has_unicode_letter_or_digit(
            trimmed
        ):
            score += cfg.weight_degenerate_non_alnum
            triggered.append(StreamingCascadeSignal.EARLY_DEGENERATE_NON_ALNUM_PREFIX.value)
            post_hoc_fired = True

        # 4. Generation stall (prefill or inter-token stall, +0.55)
        if is_stall:
            score += cfg.weight_generation_stall
            triggered.append(StreamingCascadeSignal.EARLY_GENERATION_STALL.value)
            post_hoc_fired = True

        # 5. Optional runtime mean token logprob (non-inert +0.55 below min, or marginal +0.35)
        if mean_logprob is not None and token_count >= cfg.min_logprob_tokens:
            if mean_logprob < self.policy.cascade.min_mean_token_logprob:
                score += cfg.weight_low_mean_logprob
                triggered.append(StreamingCascadeSignal.EARLY_LOW_MEAN_LOGPROB.value)
                post_hoc_fired = True
            elif mean_logprob < cfg.marginal_logprob_threshold:
                score += cfg.weight_marginal_logprob
                triggered.append(StreamingCascadeSignal.EARLY_LOW_MEAN_LOGPROB.value)
                marginal_logprob_fired = True

        # 6. Joint ex-ante + post-hoc fusion boost (Dekoninck et al. ICML '25)
        # Never fires on clean normal text with zero post-hoc / marginal logprob evidence!
        if self.ex_ante_p_cloud >= cfg.ex_ante_p_cloud_threshold and (
            post_hoc_fired or marginal_logprob_fired
        ):
            score += cfg.ex_ante_uncertainty_boost_weight
            triggered.append(StreamingCascadeSignal.EX_ANTE_UNCERTAINTY_BOOST.value)

        return score, triggered, token_count

    def on_chunk(
        self,
        chunk_text: str,
        elapsed_ms: float,
        *,
        running_mean_token_logprob: float | None = None,
    ) -> PrefixCascadeUpdate:
        """Process the next streaming text chunk (or empty stall probe) and decide CONTINUE vs ABORT."""
        if self._aborted_update is not None:
            return self._aborted_update

        # Monotonic high-water mark prevents out-of-order/negative timestamps from false stall aborts.
        raw_elapsed = self._sanitize_elapsed_ms(elapsed_ms)
        elapsed = max(self._max_elapsed_ms, raw_elapsed)
        self._max_elapsed_ms = elapsed

        clean_logprob = self._sanitize_optional_logprob(running_mean_token_logprob)
        if clean_logprob is not None:
            self._last_running_mean_token_logprob = clean_logprob

        self._chunk_count += 1
        had_prior_visible = self._has_visible_chunk
        has_visible_in_chunk = trim_portable(chunk_text) != ""

        if chunk_text:
            self._chunks.append(chunk_text)

        if has_visible_in_chunk:
            if not self._has_visible_chunk:
                inter_token_gap_ms = 0.0
                self._has_visible_chunk = True
                self._last_token_elapsed_ms = elapsed
            else:
                inter_token_gap_ms = max(0.0, elapsed - self._last_token_elapsed_ms)
                self._last_token_elapsed_ms = max(self._last_token_elapsed_ms, elapsed)
        else:
            inter_token_gap_ms = (
                max(0.0, elapsed - self._last_token_elapsed_ms) if had_prior_visible else 0.0
            )

        cfg = self.cfg
        # Hard guards: disabled, cloud disallowed, or hop budget exhausted
        if (
            not cfg.enabled
            or not self.cloud_allowed
            or self.hop_count >= self.policy.cascade.max_cascade_hops
        ):
            return PrefixCascadeUpdate(
                action=PrefixCascadeAction.CONTINUE,
                checked_at_checkpoint=False,
                prefix_score=0.0,
                threshold=cfg.prefix_escalate_threshold,
                triggered_signals=(),
                chunk_index=self._chunk_count,
                token_count=self._last_token_count,
                elapsed_ms=elapsed,
                cascade_decision=None,
                explanation="Streaming early-abort inactive (disabled, cloud disallowed, or max hops reached).",
            )

        accumulated = "".join(self._chunks)
        trimmed = trim_portable(accumulated)
        trimmed_cp_len = len(trimmed)

        prefill_stall = (trimmed_cp_len == 0) and (elapsed >= cfg.max_prefill_stall_ms)
        inter_token_stall = had_prior_visible and (inter_token_gap_ms >= cfg.max_inter_token_stall_ms)
        is_stall = prefill_stall or inter_token_stall

        has_sentence_boundary = (
            any(ch in _SENTENCE_BOUNDARY_CHARS for ch in chunk_text)
            and trimmed_cp_len >= cfg.sentence_boundary_min_chars
        )
        is_interval_checkpoint = (self._chunk_count % cfg.checkpoint_chunk_interval) == 0
        is_stride_checkpoint = (
            trimmed_cp_len - self._last_checked_cp_len
        ) >= cfg.checkpoint_char_stride

        if not (is_stall or has_sentence_boundary or is_interval_checkpoint or is_stride_checkpoint):
            return PrefixCascadeUpdate(
                action=PrefixCascadeAction.CONTINUE,
                checked_at_checkpoint=False,
                prefix_score=0.0,
                threshold=cfg.prefix_escalate_threshold,
                triggered_signals=(),
                chunk_index=self._chunk_count,
                token_count=self._last_token_count,
                elapsed_ms=elapsed,
                cascade_decision=None,
                explanation="Buffering local stream until next checkpoint.",
            )

        self._last_checked_cp_len = trimmed_cp_len
        score, triggered, token_count = self._score_prefix(
            text=accumulated,
            trimmed=trimmed,
            trimmed_cp_len=trimmed_cp_len,
            is_stall=is_stall,
            mean_logprob=clean_logprob,
        )
        self._last_token_count = token_count

        if score >= cfg.prefix_escalate_threshold:
            signals_tuple = tuple(triggered)
            explanation = (
                f"Streaming early-abort at chunk {self._chunk_count} "
                f"(score={score:.2f} >= {cfg.prefix_escalate_threshold:.2f}, "
                f"signals={', '.join(signals_tuple)}); cancelling local stream and escalating to cloud."
            )
            cascade_decision = CascadeDecision(
                action=CascadeAction.ESCALATE_CLOUD,
                should_escalate=True,
                cascade_score=score,
                threshold=cfg.prefix_escalate_threshold,
                triggered_signals=signals_tuple,
                reason_code=ReasonCode.CASCADED_LOW_LOCAL_CONFIDENCE,
                hop_count=self.hop_count,
                explanation=explanation,
            )
            update = PrefixCascadeUpdate(
                action=PrefixCascadeAction.ABORT_AND_ESCALATE,
                checked_at_checkpoint=True,
                prefix_score=score,
                threshold=cfg.prefix_escalate_threshold,
                triggered_signals=signals_tuple,
                chunk_index=self._chunk_count,
                token_count=self._last_token_count,
                elapsed_ms=elapsed,
                cascade_decision=cascade_decision,
                explanation=explanation,
            )
            self._aborted_update = update
            return update

        return PrefixCascadeUpdate(
            action=PrefixCascadeAction.CONTINUE,
            checked_at_checkpoint=True,
            prefix_score=score,
            threshold=cfg.prefix_escalate_threshold,
            triggered_signals=tuple(triggered),
            chunk_index=self._chunk_count,
            token_count=self._last_token_count,
            elapsed_ms=elapsed,
            cascade_decision=None,
            explanation=(
                f"Prefix checkpoint passed at chunk {self._chunk_count} "
                f"(score={score:.2f} < {cfg.prefix_escalate_threshold:.2f})."
            ),
        )

    def finalize(
        self,
        *,
        full_text: str,
        elapsed_ms: float,
        route_decision: RouteDecision,
        mean_token_logprob: float | None = None,
    ) -> CascadeDecision:
        """Finalize stream: enforce cloud_allowed & hop gates, return early-abort or pending prefix
        escalation consistently across chunkings, else delegate cleanly to L7 ``CascadeEvaluator``."""
        _ = self._sanitize_elapsed_ms(elapsed_ms)

        # Hard Gate 1: Max cascade hops
        if self.hop_count >= self.policy.cascade.max_cascade_hops:
            return self._cascade_evaluator.evaluate(
                prompt=self.prompt,
                local_response=full_text,
                route_decision=route_decision,
                hop_count=self.hop_count,
                mean_token_logprob=self._sanitize_optional_logprob(mean_token_logprob),
            )

        # Hard Gate 2: Cloud disallowed on either route_decision or monitor (even if previously aborted!)
        if not route_decision.cloud_allowed:
            return self._cascade_evaluator.evaluate(
                prompt=self.prompt,
                local_response=full_text,
                route_decision=route_decision,
                hop_count=self.hop_count,
                mean_token_logprob=self._sanitize_optional_logprob(mean_token_logprob),
            )
        if not self.cloud_allowed:
            return CascadeDecision(
                action=CascadeAction.KEEP_LOCAL_CLOUD_DISALLOWED,
                should_escalate=False,
                cascade_score=0.0,
                threshold=self.policy.cascade.escalate_threshold,
                triggered_signals=(),
                reason_code=ReasonCode.CASCADE_BLOCKED_OFFLINE,
                hop_count=self.hop_count,
                explanation=(
                    "Cloud escalation disallowed on streaming cascade monitor; keeping local response."
                ),
            )

        if self._aborted_update is not None and self._aborted_update.cascade_decision is not None:
            return self._aborted_update.cascade_decision

        effective_lp = self._sanitize_optional_logprob(mean_token_logprob)
        if effective_lp is None:
            effective_lp = self._last_running_mean_token_logprob

        # Evaluate any unchecked streaming prefix signals (including non-inert logprob +0.55 and
        # joint ex-ante fusion) so 7-chunk vs 8-chunk finalize() NEVER diverges on identical text+logprob.
        if self.cfg.enabled:
            trimmed = trim_portable(full_text)
            trimmed_cp_len = len(trimmed)
            prefix_score, prefix_signals, _ = self._score_prefix(
                text=full_text,
                trimmed=trimmed,
                trimmed_cp_len=trimmed_cp_len,
                is_stall=False,
                mean_logprob=effective_lp,
            )
            if prefix_score >= self.cfg.prefix_escalate_threshold:
                signals_tuple = tuple(prefix_signals)
                return CascadeDecision(
                    action=CascadeAction.ESCALATE_CLOUD,
                    should_escalate=True,
                    cascade_score=prefix_score,
                    threshold=self.cfg.prefix_escalate_threshold,
                    triggered_signals=signals_tuple,
                    reason_code=ReasonCode.CASCADED_LOW_LOCAL_CONFIDENCE,
                    hop_count=self.hop_count,
                    explanation=(
                        f"Streaming final prefix check triggered escalation "
                        f"(score={prefix_score:.2f} >= {self.cfg.prefix_escalate_threshold:.2f}, "
                        f"signals={', '.join(signals_tuple)})."
                    ),
                )

        return self._cascade_evaluator.evaluate(
            prompt=self.prompt,
            local_response=full_text,
            route_decision=route_decision,
            hop_count=self.hop_count,
            mean_token_logprob=effective_lp,
        )
