package com.hybridai.router.core

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import java.util.Locale
import java.util.regex.Pattern

@Serializable
enum class PrefixCascadeAction(val wireValue: String) {
    @SerialName("CONTINUE")
    CONTINUE("CONTINUE"),

    @SerialName("ABORT_AND_ESCALATE")
    ABORT_AND_ESCALATE("ABORT_AND_ESCALATE"),
    ;

    companion object {
        fun fromWireValue(value: String): PrefixCascadeAction =
            entries.firstOrNull { it.wireValue == value }
                ?: throw IllegalArgumentException("Unknown PrefixCascadeAction: $value")
    }
}

@Serializable
enum class StreamingCascadeSignal(val wireValue: String) {
    @SerialName("EARLY_REFUSAL_OR_STALENESS")
    EARLY_REFUSAL_OR_STALENESS("EARLY_REFUSAL_OR_STALENESS"),

    @SerialName("EARLY_REPETITION_LOOP")
    EARLY_REPETITION_LOOP("EARLY_REPETITION_LOOP"),

    @SerialName("EARLY_LOW_UNIQUE_TOKEN_RATIO")
    EARLY_LOW_UNIQUE_TOKEN_RATIO("EARLY_LOW_UNIQUE_TOKEN_RATIO"),

    @SerialName("EARLY_DEGENERATE_NON_ALNUM_PREFIX")
    EARLY_DEGENERATE_NON_ALNUM_PREFIX("EARLY_DEGENERATE_NON_ALNUM_PREFIX"),

    @SerialName("EARLY_GENERATION_STALL")
    EARLY_GENERATION_STALL("EARLY_GENERATION_STALL"),

    @SerialName("EARLY_LOW_MEAN_LOGPROB")
    EARLY_LOW_MEAN_LOGPROB("EARLY_LOW_MEAN_LOGPROB"),

    @SerialName("EX_ANTE_UNCERTAINTY_BOOST")
    EX_ANTE_UNCERTAINTY_BOOST("EX_ANTE_UNCERTAINTY_BOOST"),
    ;
}

data class StreamingCascadeConfig(
    val enabled: Boolean = true,
    val checkpointChunkInterval: Int = 8,
    val checkpointCharStride: Int = 24,
    val sentenceBoundaryMinChars: Int = 12,
    val prefixEscalateThreshold: Double = 0.50,
    val weightRefusalStaleness: Double = 0.60,
    val weightRepetitionOrLowDiversity: Double = 0.60,
    val weightDegenerateNonAlnum: Double = 0.55,
    val weightGenerationStall: Double = 0.55,
    val weightLowMeanLogprob: Double = 0.55,
    val weightMarginalLogprob: Double = 0.35,
    val exAntePCloudThreshold: Double = 0.45,
    val exAnteUncertaintyBoostWeight: Double = 0.15,
    val marginalLogprobThreshold: Double = -1.15,
    val minLogprobTokens: Int = 8,
    val degenerateNonAlnumMinChars: Int = 24,
    val maxPrefillStallMs: Double = 6000.0,
    val maxInterTokenStallMs: Double = 4000.0,
) {
    init {
        require(checkpointChunkInterval >= 1) {
            "checkpointChunkInterval must be >= 1, got $checkpointChunkInterval"
        }
        require(checkpointCharStride >= 1) {
            "checkpointCharStride must be >= 1, got $checkpointCharStride"
        }
        require(sentenceBoundaryMinChars >= 0) {
            "sentenceBoundaryMinChars must be >= 0, got $sentenceBoundaryMinChars"
        }
        require(prefixEscalateThreshold.isFinite() && prefixEscalateThreshold in 0.0..1.0) {
            "prefixEscalateThreshold must be finite in [0.0, 1.0], got $prefixEscalateThreshold"
        }
        require(exAntePCloudThreshold.isFinite() && exAntePCloudThreshold in 0.0..1.0) {
            "exAntePCloudThreshold must be finite in [0.0, 1.0], got $exAntePCloudThreshold"
        }
        require(weightRefusalStaleness.isFinite() && weightRefusalStaleness >= 0.0) {
            "weightRefusalStaleness must be finite >= 0.0, got $weightRefusalStaleness"
        }
        require(weightRepetitionOrLowDiversity.isFinite() && weightRepetitionOrLowDiversity >= 0.0) {
            "weightRepetitionOrLowDiversity must be finite >= 0.0, got $weightRepetitionOrLowDiversity"
        }
        require(weightDegenerateNonAlnum.isFinite() && weightDegenerateNonAlnum >= 0.0) {
            "weightDegenerateNonAlnum must be finite >= 0.0, got $weightDegenerateNonAlnum"
        }
        require(weightGenerationStall.isFinite() && weightGenerationStall >= 0.0) {
            "weightGenerationStall must be finite >= 0.0, got $weightGenerationStall"
        }
        require(weightLowMeanLogprob.isFinite() && weightLowMeanLogprob >= 0.0) {
            "weightLowMeanLogprob must be finite >= 0.0, got $weightLowMeanLogprob"
        }
        require(weightMarginalLogprob.isFinite() && weightMarginalLogprob >= 0.0) {
            "weightMarginalLogprob must be finite >= 0.0, got $weightMarginalLogprob"
        }
        require(exAnteUncertaintyBoostWeight.isFinite() && exAnteUncertaintyBoostWeight >= 0.0) {
            "exAnteUncertaintyBoostWeight must be finite >= 0.0, got $exAnteUncertaintyBoostWeight"
        }
        require(marginalLogprobThreshold.isFinite()) {
            "marginalLogprobThreshold must be finite, got $marginalLogprobThreshold"
        }
        require(minLogprobTokens >= 1) {
            "minLogprobTokens must be >= 1, got $minLogprobTokens"
        }
        require(degenerateNonAlnumMinChars >= 1) {
            "degenerateNonAlnumMinChars must be >= 1, got $degenerateNonAlnumMinChars"
        }
        require(maxPrefillStallMs.isFinite() && maxPrefillStallMs > 0.0) {
            "maxPrefillStallMs must be finite and > 0.0, got $maxPrefillStallMs"
        }
        require(maxInterTokenStallMs.isFinite() && maxInterTokenStallMs > 0.0) {
            "maxInterTokenStallMs must be finite and > 0.0, got $maxInterTokenStallMs"
        }
    }
}

@Serializable
data class PrefixCascadeUpdate(
    val action: PrefixCascadeAction,
    @SerialName("checked_at_checkpoint") val checkedAtCheckpoint: Boolean,
    @SerialName("prefix_score") val prefixScore: Double,
    val threshold: Double,
    @SerialName("triggered_signals") val triggeredSignals: List<String>,
    @SerialName("chunk_index") val chunkIndex: Int,
    @SerialName("token_count") val tokenCount: Int,
    @SerialName("elapsed_ms") val elapsedMs: Double,
    @SerialName("cascade_decision") val cascadeDecision: CascadeDecision? = null,
    val explanation: String = "",
)

/**
 * Deterministic stateful streaming early-abort prefix cascade monitor (F25).
 *
 * Mirrors `router_core/src/router_core/streaming_cascade.py` identically for
 * exact cross-language parity.
 */
class StreamingCascadeMonitor(
    val policy: PolicyDefaultsArtifact,
    val prompt: String,
    exAntePCloud: Double,
    val cloudAllowed: Boolean,
    val hopCount: Int = 0,
    streamingConfig: StreamingCascadeConfig? = null,
    cascadeEvaluator: CascadeEvaluator? = null,
) {
    init {
        require(hopCount >= 0) { "hopCount must be >= 0, got $hopCount" }
        require(exAntePCloud.isFinite()) { "exAntePCloud must be finite, got $exAntePCloud" }
    }

    val exAntePCloud: Double = exAntePCloud.coerceIn(0.0, 1.0)
    val cfg: StreamingCascadeConfig = streamingConfig ?: policy.streamingCascade
    private val evaluator: CascadeEvaluator = cascadeEvaluator ?: CascadeEvaluator(policy)
    private val refusalPatterns: List<Pattern> = policy.cascade.refusalStalenessPatterns.map { pat ->
        // ASCII-only case-insensitive matching for exact Python re.ASCII|re.IGNORECASE parity
        Pattern.compile(pat, Pattern.CASE_INSENSITIVE)
    }

    private val buffer = StringBuilder()
    private var chunkCount: Int = 0
    private var hasVisibleChunk: Boolean = false
    private var maxElapsedMs: Double = 0.0
    private var lastTokenElapsedMs: Double = 0.0
    private var lastCheckedCpLen: Int = 0
    private var lastTokenCount: Int = 0
    private var lastRunningMeanTokenLogprob: Double? = null
    private var abortedUpdateState: PrefixCascadeUpdate? = null

    // Incremental n-gram counter over committed (non-trailing) word tokens
    private val committedTokens = ArrayList<String>()
    private val committedNgramCounts = HashMap<String, Int>()
    private var committedMaxNgramCount: Int = 0

    val hasAborted: Boolean
        get() = abortedUpdateState != null

    val abortedUpdate: PrefixCascadeUpdate?
        get() = abortedUpdateState

    val accumulatedText: String
        get() = buffer.toString()

    private fun sanitizeElapsedMs(elapsedMs: Double): Double =
        if (elapsedMs.isFinite() && elapsedMs >= 0.0) elapsedMs else 0.0

    private fun sanitizeOptionalLogprob(logprob: Double?): Double? =
        if (logprob != null && logprob.isFinite()) logprob else null

    private fun updateIncrementalNgrams(tokens: List<String>, ngramSize: Int): Int {
        if (tokens.size < ngramSize) return 0

        val commitLimit = maxOf(0, tokens.size - 1)
        var prevCommitted = committedTokens.size

        var prefixMatches = prevCommitted <= commitLimit
        if (prefixMatches && prevCommitted > 0) {
            for (idx in 0 until prevCommitted) {
                if (committedTokens[idx] != tokens[idx]) {
                    prefixMatches = false
                    break
                }
            }
        }

        if (!prefixMatches) {
            committedTokens.clear()
            committedNgramCounts.clear()
            committedMaxNgramCount = 0
            prevCommitted = 0
        }

        if (commitLimit > prevCommitted) {
            for (idx in prevCommitted until commitLimit) {
                committedTokens.add(tokens[idx])
            }
            val startI = maxOf(0, prevCommitted - ngramSize + 1)
            val endI = commitLimit - ngramSize + 1
            for (i in startI until endI) {
                val gram = joinGram(committedTokens, i, ngramSize)
                val newCnt = (committedNgramCounts[gram] ?: 0) + 1
                committedNgramCounts[gram] = newCnt
                if (newCnt > committedMaxNgramCount) {
                    committedMaxNgramCount = newCnt
                }
            }
        }

        var maxCount = committedMaxNgramCount
        if (tokens.size >= ngramSize) {
            val tailGram = joinGram(tokens, tokens.size - ngramSize, ngramSize)
            val tailCnt = (committedNgramCounts[tailGram] ?: 0) + 1
            if (tailCnt > maxCount) {
                maxCount = tailCnt
            }
        }
        return maxCount
    }

    private data class PrefixScoreResult(
        val score: Double,
        val triggered: List<String>,
        val tokenCount: Int,
    )

    private fun scorePrefix(
        text: String,
        trimmed: String,
        trimmedCpLen: Int,
        isStall: Boolean,
        meanLogprob: Double?,
    ): PrefixScoreResult {
        val norm = FeatureExtractor.normalizeText(text)
        val tokens = FeatureExtractor.tokenizeWords(norm)
        val tokenCount = tokens.size

        var score = 0.0
        val triggered = ArrayList<String>()
        var postHocFired = false
        var marginalLogprobFired = false

        // 1. Early refusal or staleness disclaimer (+0.60)
        if (norm.isNotEmpty() && refusalPatterns.any { it.matcher(norm).find() }) {
            score += cfg.weightRefusalStaleness
            triggered.add(StreamingCascadeSignal.EARLY_REFUSAL_OR_STALENESS.wireValue)
            postHocFired = true
        }

        // 2. Early 4-gram repetition loop OR low unique-token ratio (+0.60 combined once)
        var repFired = false
        val ngramSize = policy.cascade.repetitionNgramSize
        val maxNgramRepeats = updateIncrementalNgrams(tokens, ngramSize)
        if (maxNgramRepeats >= policy.cascade.repetitionMinRepeats) {
            repFired = true
            triggered.add(StreamingCascadeSignal.EARLY_REPETITION_LOOP.wireValue)
        }

        var divFired = false
        if (tokenCount >= policy.cascade.lowDiversityMinTokens) {
            val uniqueCount = tokens.toHashSet().size
            val uniqueRatio = uniqueCount.toDouble() / tokenCount.toDouble()
            if (uniqueRatio < policy.cascade.lowDiversityMaxUniqueRatio) {
                divFired = true
                triggered.add(StreamingCascadeSignal.EARLY_LOW_UNIQUE_TOKEN_RATIO.wireValue)
            }
        }

        if (repFired || divFired) {
            score += cfg.weightRepetitionOrLowDiversity
            postHocFired = true
        }

        // 3. Degenerate non-alphanumeric prefix spam (+0.55)
        if (trimmedCpLen >= cfg.degenerateNonAlnumMinChars &&
            !CascadeEvaluator.hasUnicodeLetterOrDigit(trimmed)
        ) {
            score += cfg.weightDegenerateNonAlnum
            triggered.add(StreamingCascadeSignal.EARLY_DEGENERATE_NON_ALNUM_PREFIX.wireValue)
            postHocFired = true
        }

        // 4. Generation stall (prefill or inter-token stall, +0.55)
        if (isStall) {
            score += cfg.weightGenerationStall
            triggered.add(StreamingCascadeSignal.EARLY_GENERATION_STALL.wireValue)
            postHocFired = true
        }

        // 5. Optional runtime mean token logprob (non-inert +0.55 below min, or marginal +0.35)
        if (meanLogprob != null && tokenCount >= cfg.minLogprobTokens) {
            if (meanLogprob < policy.cascade.minMeanTokenLogprob) {
                score += cfg.weightLowMeanLogprob
                triggered.add(StreamingCascadeSignal.EARLY_LOW_MEAN_LOGPROB.wireValue)
                postHocFired = true
            } else if (meanLogprob < cfg.marginalLogprobThreshold) {
                score += cfg.weightMarginalLogprob
                triggered.add(StreamingCascadeSignal.EARLY_LOW_MEAN_LOGPROB.wireValue)
                marginalLogprobFired = true
            }
        }

        // 6. Joint ex-ante + post-hoc fusion boost (Dekoninck et al. ICML '25)
        if (exAntePCloud >= cfg.exAntePCloudThreshold && (postHocFired || marginalLogprobFired)) {
            score += cfg.exAnteUncertaintyBoostWeight
            triggered.add(StreamingCascadeSignal.EX_ANTE_UNCERTAINTY_BOOST.wireValue)
        }

        return PrefixScoreResult(
            score = score,
            triggered = triggered.toList(),
            tokenCount = tokenCount,
        )
    }

    fun onChunk(
        chunkText: String,
        elapsedMs: Double,
        runningMeanTokenLogprob: Double? = null,
    ): PrefixCascadeUpdate {
        abortedUpdateState?.let { return it }

        // Monotonic high-water mark prevents out-of-order/negative timestamps from false stall aborts.
        val rawElapsed = sanitizeElapsedMs(elapsedMs)
        val elapsed = maxOf(maxElapsedMs, rawElapsed)
        maxElapsedMs = elapsed

        val cleanLogprob = sanitizeOptionalLogprob(runningMeanTokenLogprob)
        if (cleanLogprob != null) {
            lastRunningMeanTokenLogprob = cleanLogprob
        }

        chunkCount += 1
        val hadPriorVisible = hasVisibleChunk
        val hasVisibleInChunk = FeatureExtractor.trimPortable(chunkText).isNotEmpty()

        if (chunkText.isNotEmpty()) {
            buffer.append(chunkText)
        }

        val interTokenGapMs: Double
        if (hasVisibleInChunk) {
            if (!hasVisibleChunk) {
                interTokenGapMs = 0.0
                hasVisibleChunk = true
                lastTokenElapsedMs = elapsed
            } else {
                interTokenGapMs = maxOf(0.0, elapsed - lastTokenElapsedMs)
                lastTokenElapsedMs = maxOf(lastTokenElapsedMs, elapsed)
            }
        } else {
            interTokenGapMs = if (hadPriorVisible) maxOf(0.0, elapsed - lastTokenElapsedMs) else 0.0
        }

        if (!cfg.enabled || !cloudAllowed || hopCount >= policy.cascade.maxCascadeHops) {
            return PrefixCascadeUpdate(
                action = PrefixCascadeAction.CONTINUE,
                checkedAtCheckpoint = false,
                prefixScore = 0.0,
                threshold = cfg.prefixEscalateThreshold,
                triggeredSignals = emptyList(),
                chunkIndex = chunkCount,
                tokenCount = lastTokenCount,
                elapsedMs = elapsed,
                cascadeDecision = null,
                explanation = "Streaming early-abort inactive (disabled, cloud disallowed, or max hops reached).",
            )
        }

        val accumulated = buffer.toString()
        val trimmed = FeatureExtractor.trimPortable(accumulated)
        val trimmedCpLen = trimmed.codePointCount(0, trimmed.length)

        val prefillStall = (trimmedCpLen == 0) && (elapsed >= cfg.maxPrefillStallMs)
        val interTokenStall = hadPriorVisible && (interTokenGapMs >= cfg.maxInterTokenStallMs)
        val isStall = prefillStall || interTokenStall

        val hasSentenceBoundary = containsSentenceBoundary(chunkText) &&
            trimmedCpLen >= cfg.sentenceBoundaryMinChars
        val isIntervalCheckpoint = (chunkCount % cfg.checkpointChunkInterval) == 0
        val isStrideCheckpoint = (trimmedCpLen - lastCheckedCpLen) >= cfg.checkpointCharStride

        if (!(isStall || hasSentenceBoundary || isIntervalCheckpoint || isStrideCheckpoint)) {
            return PrefixCascadeUpdate(
                action = PrefixCascadeAction.CONTINUE,
                checkedAtCheckpoint = false,
                prefixScore = 0.0,
                threshold = cfg.prefixEscalateThreshold,
                triggeredSignals = emptyList(),
                chunkIndex = chunkCount,
                tokenCount = lastTokenCount,
                elapsedMs = elapsed,
                cascadeDecision = null,
                explanation = "Buffering local stream until next checkpoint.",
            )
        }

        lastCheckedCpLen = trimmedCpLen
        val scored = scorePrefix(
            text = accumulated,
            trimmed = trimmed,
            trimmedCpLen = trimmedCpLen,
            isStall = isStall,
            meanLogprob = cleanLogprob,
        )
        lastTokenCount = scored.tokenCount
        val score = scored.score
        val signalsList = scored.triggered

        if (score >= cfg.prefixEscalateThreshold) {
            val explanation = String.format(
                Locale.ROOT,
                "Streaming early-abort at chunk %d (score=%.2f >= %.2f, signals=%s); cancelling local stream and escalating to cloud.",
                chunkCount,
                score,
                cfg.prefixEscalateThreshold,
                signalsList.joinToString(", "),
            )
            val cascadeDecision = CascadeDecision(
                action = CascadeAction.ESCALATE_CLOUD,
                shouldEscalate = true,
                cascadeScore = score,
                threshold = cfg.prefixEscalateThreshold,
                triggeredSignals = signalsList,
                reasonCode = ReasonCode.CASCADED_LOW_LOCAL_CONFIDENCE,
                hopCount = hopCount,
                explanation = explanation,
            )
            val update = PrefixCascadeUpdate(
                action = PrefixCascadeAction.ABORT_AND_ESCALATE,
                checkedAtCheckpoint = true,
                prefixScore = score,
                threshold = cfg.prefixEscalateThreshold,
                triggeredSignals = signalsList,
                chunkIndex = chunkCount,
                tokenCount = lastTokenCount,
                elapsedMs = elapsed,
                cascadeDecision = cascadeDecision,
                explanation = explanation,
            )
            abortedUpdateState = update
            return update
        }

        return PrefixCascadeUpdate(
            action = PrefixCascadeAction.CONTINUE,
            checkedAtCheckpoint = true,
            prefixScore = score,
            threshold = cfg.prefixEscalateThreshold,
            triggeredSignals = signalsList,
            chunkIndex = chunkCount,
            tokenCount = lastTokenCount,
            elapsedMs = elapsed,
            cascadeDecision = null,
            explanation = String.format(
                Locale.ROOT,
                "Prefix checkpoint passed at chunk %d (score=%.2f < %.2f).",
                chunkCount,
                score,
                cfg.prefixEscalateThreshold,
            ),
        )
    }

    fun finalize(
        fullText: String,
        elapsedMs: Double,
        routeDecision: RouteDecision,
        meanTokenLogprob: Double? = null,
    ): CascadeDecision {
        sanitizeElapsedMs(elapsedMs)

        // Hard Gate 1: Max cascade hops
        if (hopCount >= policy.cascade.maxCascadeHops) {
            return evaluator.evaluate(
                prompt = prompt,
                localResponse = fullText,
                routeDecision = routeDecision,
                hopCount = hopCount,
                meanTokenLogprob = sanitizeOptionalLogprob(meanTokenLogprob),
            )
        }

        // Hard Gate 2: Cloud disallowed on either routeDecision or monitor (even if previously aborted!)
        if (!routeDecision.cloudAllowed) {
            return evaluator.evaluate(
                prompt = prompt,
                localResponse = fullText,
                routeDecision = routeDecision,
                hopCount = hopCount,
                meanTokenLogprob = sanitizeOptionalLogprob(meanTokenLogprob),
            )
        }
        if (!cloudAllowed) {
            return CascadeDecision(
                action = CascadeAction.KEEP_LOCAL_CLOUD_DISALLOWED,
                shouldEscalate = false,
                cascadeScore = 0.0,
                threshold = policy.cascade.escalateThreshold,
                triggeredSignals = emptyList(),
                reasonCode = ReasonCode.CASCADE_BLOCKED_OFFLINE,
                hopCount = hopCount,
                explanation = "Cloud escalation disallowed on streaming cascade monitor; keeping local response.",
            )
        }

        abortedUpdateState?.cascadeDecision?.let { return it }

        val effectiveLp = sanitizeOptionalLogprob(meanTokenLogprob) ?: lastRunningMeanTokenLogprob

        // Evaluate any unchecked streaming prefix signals (including non-inert logprob +0.55 and
        // joint ex-ante fusion) so 7-chunk vs 8-chunk finalize() NEVER diverges on identical text+logprob.
        if (cfg.enabled) {
            val trimmed = FeatureExtractor.trimPortable(fullText)
            val trimmedCpLen = trimmed.codePointCount(0, trimmed.length)
            val scored = scorePrefix(
                text = fullText,
                trimmed = trimmed,
                trimmedCpLen = trimmedCpLen,
                isStall = false,
                meanLogprob = effectiveLp,
            )
            if (scored.score >= cfg.prefixEscalateThreshold) {
                val signalsList = scored.triggered
                return CascadeDecision(
                    action = CascadeAction.ESCALATE_CLOUD,
                    shouldEscalate = true,
                    cascadeScore = scored.score,
                    threshold = cfg.prefixEscalateThreshold,
                    triggeredSignals = signalsList,
                    reasonCode = ReasonCode.CASCADED_LOW_LOCAL_CONFIDENCE,
                    hopCount = hopCount,
                    explanation = String.format(
                        Locale.ROOT,
                        "Streaming final prefix check triggered escalation (score=%.2f >= %.2f, signals=%s).",
                        scored.score,
                        cfg.prefixEscalateThreshold,
                        signalsList.joinToString(", "),
                    ),
                )
            }
        }

        return evaluator.evaluate(
            prompt = prompt,
            localResponse = fullText,
            routeDecision = routeDecision,
            hopCount = hopCount,
            meanTokenLogprob = effectiveLp,
        )
    }

    companion object {
        private fun containsSentenceBoundary(text: String): Boolean {
            for (i in 0 until text.length) {
                val ch = text[i]
                if (ch == '.' || ch == '!' || ch == '?' || ch == '\n') return true
            }
            return false
        }

        private fun joinGram(tokens: List<String>, start: Int, n: Int): String {
            val sb = StringBuilder()
            for (j in 0 until n) {
                if (j > 0) sb.append(' ')
                sb.append(tokens[start + j])
            }
            return sb.toString()
        }
    }
}
