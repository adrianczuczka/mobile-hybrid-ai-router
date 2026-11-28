package com.hybridai.router.core

import java.util.Locale
import java.util.regex.Pattern

class CascadeEvaluator(val policy: PolicyDefaultsArtifact) {

    val cfg: CascadeConfig = policy.cascade

    private val refusalPatterns: List<Pattern> = cfg.refusalStalenessPatterns.map { pat ->
        // ASCII-only case-insensitive matching (NEVER UNICODE_CASE) for exact Python re.ASCII|re.IGNORECASE parity
        Pattern.compile(pat, Pattern.CASE_INSENSITIVE)
    }

    private val classificationPrefixPattern: Pattern? = run {
        val prefixes = cfg.classificationPromptPrefixes
            .filter { it.isNotEmpty() }
            .map { it.lowercase(Locale.ROOT) }
            .sortedByDescending { it.length }
        if (prefixes.isEmpty()) {
            null
        } else {
            val body = prefixes.joinToString("|") { Pattern.quote(it) }
            Pattern.compile("^(?:$body)(?![a-z0-9])", 0)
        }
    }

    private val classificationPhrasePatterns: List<Pattern> = cfg.classificationPromptPhrases
        .filter { it.isNotEmpty() }
        .map { phrase ->
            Pattern.compile("(?<![a-z0-9])" + Pattern.quote(phrase.lowercase(Locale.ROOT)) + "(?![a-z0-9])", 0)
        }

    fun isClassificationPrompt(prompt: String): Boolean {
        val norm = FeatureExtractor.normalizeText(prompt)
        if (norm.isEmpty()) return false
        if (classificationPrefixPattern != null && classificationPrefixPattern.matcher(norm).lookingAt()) {
            return true
        }
        return classificationPhrasePatterns.any { it.matcher(norm).find() }
    }

    fun evaluate(
        prompt: String,
        localResponse: String,
        routeDecision: RouteDecision,
        hopCount: Int = 0,
        meanTokenLogprob: Double? = null,
    ): CascadeDecision {
        if (hopCount < 0) {
            throw IllegalArgumentException("hopCount must be >= 0, got $hopCount")
        }

        // Hard Gate 1: Max cascade hops
        if (hopCount >= cfg.maxCascadeHops) {
            return CascadeDecision(
                action = CascadeAction.ACCEPT_LOCAL,
                shouldEscalate = false,
                cascadeScore = 0.0,
                threshold = cfg.escalateThreshold,
                triggeredSignals = emptyList(),
                reasonCode = ReasonCode.CASCADE_MAX_HOPS_REACHED,
                hopCount = hopCount,
                explanation = "Cascade hop budget exhausted (hop_count=$hopCount >= ${cfg.maxCascadeHops}); " +
                    "accepting local response.",
            )
        }

        // Hard Gate 2: Cloud disallowed by L1 rejection, L2 privacy, or L3 connectivity
        if (!routeDecision.cloudAllowed) {
            val reason = when {
                routeDecision.primaryReason == ReasonCode.INVALID_EMPTY_PROMPT -> ReasonCode.INVALID_EMPTY_PROMPT
                routeDecision.policyLevelTriggered == PolicyLevel.L2_PRIVACY_GUARD ||
                    routeDecision.primaryReason == ReasonCode.PRIVACY_PII_FORCED_LOCAL ||
                    routeDecision.primaryReason == ReasonCode.BLOCKED_PRIVACY_NO_LOCAL -> ReasonCode.CASCADE_BLOCKED_PRIVACY
                else -> ReasonCode.CASCADE_BLOCKED_OFFLINE
            }
            return CascadeDecision(
                action = CascadeAction.KEEP_LOCAL_CLOUD_DISALLOWED,
                shouldEscalate = false,
                cascadeScore = 0.0,
                threshold = cfg.escalateThreshold,
                triggeredSignals = emptyList(),
                reasonCode = reason,
                hopCount = hopCount,
                explanation = "Cloud escalation disallowed by prior policy (${reason.wireValue}); " +
                    "keeping local response.",
            )
        }

        // Compute additive L7 signals
        var score = 0.0
        val triggered = ArrayList<String>()

        val respTrimmed = FeatureExtractor.trimPortable(localResponse)
        val respNorm = FeatureExtractor.normalizeText(localResponse)
        val respTokens = FeatureExtractor.tokenizeWords(respNorm)

        // Signal 1: Refusal / staleness / knowledge-cutoff cue (+0.60)
        if (respNorm.isNotEmpty() && refusalPatterns.any { it.matcher(respNorm).find() }) {
            score += cfg.weights.refusalStalenessCue
            triggered.add(CascadeSignal.REFUSAL_OR_STALENESS_CUE.wireValue)
        }

        // Signal 2: 4-gram repetition loop OR low unique-token ratio (+0.60 added ONCE)
        var repetitionTriggered = false
        val n = cfg.repetitionNgramSize
        if (respTokens.size >= n) {
            val ngramCounts = HashMap<String, Int>()
            var maxCount = 0
            for (i in 0..(respTokens.size - n)) {
                val sb = StringBuilder()
                for (j in 0 until n) {
                    if (j > 0) sb.append(' ')
                    sb.append(respTokens[i + j])
                }
                val key = sb.toString()
                val c = (ngramCounts[key] ?: 0) + 1
                ngramCounts[key] = c
                if (c > maxCount) maxCount = c
            }
            if (maxCount >= cfg.repetitionMinRepeats) {
                repetitionTriggered = true
                triggered.add(CascadeSignal.REPETITION_LOOP.wireValue)
            }
        }

        var diversityTriggered = false
        if (respTokens.size >= cfg.lowDiversityMinTokens) {
            val uniqueCount = respTokens.toHashSet().size
            val uniqueRatio = uniqueCount.toDouble() / respTokens.size.toDouble()
            if (uniqueRatio < cfg.lowDiversityMaxUniqueRatio) {
                diversityTriggered = true
                triggered.add(CascadeSignal.LOW_UNIQUE_TOKEN_RATIO.wireValue)
            }
        }

        if (repetitionTriggered || diversityTriggered) {
            score += cfg.weights.repetitionOrLowDiversity
        }

        // Signal 3: Empty, zero Unicode letters/decimal-digits, or abnormally short (<12 code points)
        val cpLen = respTrimmed.codePointCount(0, respTrimmed.length)
        if (cpLen == 0) {
            score += cfg.weights.degenerateShortOutput
            triggered.add(CascadeSignal.EMPTY_RESPONSE.wireValue)
        } else if (!hasUnicodeLetterOrDigit(respTrimmed) ||
            (cpLen < cfg.minNonClassificationChars && !isClassificationPrompt(prompt))
        ) {
            score += cfg.weights.degenerateShortOutput
            triggered.add(CascadeSignal.DEGENERATE_SHORT_OUTPUT.wireValue)
        }

        // Signal 4: Optional runtime mean token logprob (+0.45)
        if (meanTokenLogprob != null &&
            meanTokenLogprob.isFinite() &&
            meanTokenLogprob < cfg.minMeanTokenLogprob
        ) {
            score += cfg.weights.lowMeanLogprob
            triggered.add(CascadeSignal.LOW_MEAN_LOGPROB.wireValue)
        }

        if (score >= cfg.escalateThreshold) {
            return CascadeDecision(
                action = CascadeAction.ESCALATE_CLOUD,
                shouldEscalate = true,
                cascadeScore = score,
                threshold = cfg.escalateThreshold,
                triggeredSignals = triggered,
                reasonCode = ReasonCode.CASCADED_LOW_LOCAL_CONFIDENCE,
                hopCount = hopCount,
                explanation = String.format(
                    Locale.ROOT,
                    "Cascade score %.2f >= %.2f (signals=%s); escalating to cloud research agent.",
                    score,
                    cfg.escalateThreshold,
                    triggered.joinToString(", "),
                ),
            )
        }

        return CascadeDecision(
            action = CascadeAction.ACCEPT_LOCAL,
            shouldEscalate = false,
            cascadeScore = score,
            threshold = cfg.escalateThreshold,
            triggeredSignals = triggered,
            reasonCode = ReasonCode.CASCADE_ACCEPTED_LOCAL,
            hopCount = hopCount,
            explanation = String.format(
                Locale.ROOT,
                "Cascade score %.2f < %.2f; accepting local answer.",
                score,
                cfg.escalateThreshold,
            ),
        )
    }

    companion object {
        /**
         * Matches Python `_has_unicode_letter_or_digit` with 0/1,114,112 codepoint diffs.
         */
        internal fun hasUnicodeLetterOrDigit(text: String): Boolean =
            text.codePoints().anyMatch(Character::isLetterOrDigit)
    }
}
