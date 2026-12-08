package com.hybridai.router.core

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import java.util.regex.Pattern

private val SESSION_TERMINAL_NON_CLOUD_TARGETS: Set<RoutingTarget> = setOf(
    RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL,
    RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL,
    RoutingTarget.REJECTED_INVALID_INPUT,
)

@Serializable
enum class PrewarmHint(val wireValue: String) {
    @SerialName("NONE")
    NONE("NONE"),

    @SerialName("PREWARM_LOCAL_ENGINE")
    PREWARM_LOCAL_ENGINE("PREWARM_LOCAL_ENGINE"),

    @SerialName("PREWARM_CLOUD_TLS")
    PREWARM_CLOUD_TLS("PREWARM_CLOUD_TLS"),

    @SerialName("KEEP_CLOUD_CACHE_WARM")
    KEEP_CLOUD_CACHE_WARM("KEEP_CLOUD_CACHE_WARM"),
    ;

    companion object {
        fun fromWireValue(value: String): PrewarmHint =
            entries.firstOrNull { it.wireValue == value }
                ?: throw IllegalArgumentException("Unknown PrewarmHint: $value")
    }
}

// ---------------------------------------------------------------------------
// Portable ASCII-Boundary Contextual Follow-Up / Anaphora Detector
// (Zero bare \b/\s/\w/\d — identical regex semantics in Python 3.12 & JVM 17)
// ---------------------------------------------------------------------------

object ContextualFollowupDetector {

    val PHRASES: List<String> = listOf(
        "compare those",
        "compare them",
        "compare these two",
        "compare both",
        "why did that",
        "why is that",
        "how does that",
        "how did that",
        "what caused that",
        "is that true",
        "does that mean",
        "elaborate on that",
        "elaborate on this",
        "elaborate on the",
        "expand on that",
        "expand on this",
        "go deeper on",
        "dig deeper into",
        "tell me more about that",
        "tell me more about the",
        "explain that",
        "explain the first",
        "explain the second",
        "explain the third",
        "what about the first",
        "what about the second",
        "what about the third",
        "what about the last",
        "what about the other",
        "the first one",
        "the second one",
        "the third one",
        "the last one",
        "the other one",
        "both of them",
        "both of those",
        "all of those",
        "either of those",
        "neither of those",
        "each of those",
        "based on that",
        "from the above",
        "previous answer",
        "previous response",
        "your previous",
        "you mentioned",
        "you just said",
        "you listed",
        "you recommended",
        "those options",
        "those numbers",
        "those results",
        "those sources",
        "those citations",
        "those papers",
        "those models",
        "those points",
        "that answer",
        "that table",
        "that list",
        "that claim",
        "that study",
        "that benchmark",
        "that recommendation",
        "that conclusion",
        "summarize that",
        "summarize those",
        "translate that",
        "simplify that",
        "rewrite that",
        "format that",
        "convert that",
        "turn that into",
        "put that in",
        "put that into",
        "put those in",
        "put those into",
        "break that down",
        "break it down",
        "do the same for",
        "follow up",
        "follow-up",
        "followup",
    )

    val PREFIXES: List<String> = listOf(
        "and what about",
        "what about",
        "how about",
        "why did it",
        "why is it",
        "and why",
        "can you elaborate",
        "could you elaborate",
        "tell me more",
        "any caveats",
    )

    private val phrasePatterns: List<Pair<String, Pattern>> =
        FeatureExtractor.compileCuePatterns(PHRASES)

    private val prefixPattern: Pattern =
        FeatureExtractor.compilePrefixPattern(PREFIXES)

    fun detect(query: String): Boolean {
        val norm = FeatureExtractor.normalizeText(query)
        if (norm.isEmpty()) return false
        if (prefixPattern.matcher(norm).lookingAt()) {
            return true
        }
        for ((phrase, pat) in phrasePatterns) {
            if (norm.contains(phrase) && pat.matcher(norm).find()) {
                return true
            }
        }
        return false
    }
}

/**
 * Deterministically detect explicit anaphora / contextual follow-up prompts.
 * Mirrors `router_core.session_router.detect_contextual_followup` identically.
 */
fun detectContextualFollowup(query: String): Boolean = ContextualFollowupDetector.detect(query)

// ---------------------------------------------------------------------------
// Immutable Session State, Policy Configuration & Decision DTOs
// ---------------------------------------------------------------------------

@Serializable
data class ConversationSessionState(
    @SerialName("session_id") val sessionId: String = "default",
    @SerialName("turn_index") val turnIndex: Int = 0,
    @SerialName("last_route_target") val lastRouteTarget: RoutingTarget? = null,
    @SerialName("last_cloud_mode") val lastCloudMode: CloudExecutionMode = CloudExecutionMode.NONE,
    @SerialName("last_cloud_model_id") val lastCloudModelId: String? = null,
    @SerialName("cached_cloud_prefix_tokens") val cachedCloudPrefixTokens: Int = 0,
    @SerialName("seconds_since_last_cloud_turn") val secondsSinceLastCloudTurn: Double? = null,
    @SerialName("consecutive_cloud_turns") val consecutiveCloudTurns: Int = 0,
    @SerialName("consecutive_local_turns") val consecutiveLocalTurns: Int = 0,
    @SerialName("local_model_warm") val localModelWarm: Boolean = false,
    @SerialName("cloud_connection_warm") val cloudConnectionWarm: Boolean = false,
) {
    init {
        require(FeatureExtractor.trimPortable(sessionId).isNotEmpty()) {
            "sessionId must be a non-empty string, got '$sessionId'"
        }
        require(turnIndex >= 0) {
            "turnIndex must be >= 0, got $turnIndex"
        }
        if (lastCloudModelId != null) {
            require(FeatureExtractor.trimPortable(lastCloudModelId).isNotEmpty()) {
                "lastCloudModelId must be a non-empty string or null, got '$lastCloudModelId'"
            }
        }
        require(cachedCloudPrefixTokens >= 0) {
            "cachedCloudPrefixTokens must be >= 0, got $cachedCloudPrefixTokens"
        }
        if (secondsSinceLastCloudTurn != null) {
            require(secondsSinceLastCloudTurn.isFinite() && secondsSinceLastCloudTurn >= 0.0) {
                "secondsSinceLastCloudTurn must be finite and >= 0.0, got $secondsSinceLastCloudTurn"
            }
        }
        require(consecutiveCloudTurns >= 0) {
            "consecutiveCloudTurns must be >= 0, got $consecutiveCloudTurns"
        }
        require(consecutiveLocalTurns >= 0) {
            "consecutiveLocalTurns must be >= 0, got $consecutiveLocalTurns"
        }
    }

    fun toJson(): String = RouterJson.encodeToString(serializer(), this)

    companion object {
        fun initial(
            sessionId: String = "default",
            localModelWarm: Boolean = false,
            cloudConnectionWarm: Boolean = false,
        ): ConversationSessionState = ConversationSessionState(
            sessionId = sessionId,
            localModelWarm = localModelWarm,
            cloudConnectionWarm = cloudConnectionWarm,
        )
    }
}

@Serializable
data class SessionCachePolicyConfig(
    @SerialName("cache_ttl_seconds") val cacheTtlSeconds: Double = 300.0,
    @SerialName("cache_read_multiplier") val cacheReadMultiplier: Double = 0.10,
    @SerialName("cache_write_multiplier") val cacheWriteMultiplier: Double = 1.25,
    @SerialName("min_cacheable_prefix_tokens") val minCacheablePrefixTokens: Int = 1024,
    @SerialName("estimated_turn_reply_tokens") val estimatedTurnReplyTokens: Int = 320,
    @SerialName("context_switch_quality_penalty") val contextSwitchQualityPenalty: Double = 0.05,
    @SerialName("anaphora_followup_quality_penalty") val anaphoraFollowupQualityPenalty: Double = 0.09,
    @SerialName("ttl_expiry_bounce_risk_weight") val ttlExpiryBounceRiskWeight: Double = 0.50,
    @SerialName("max_session_utility_adjustment") val maxSessionUtilityAdjustment: Double = 0.20,
    @SerialName("prewarm_cloud_p_threshold") val prewarmCloudPThreshold: Double = 0.60,
    @SerialName("prewarm_local_p_threshold") val prewarmLocalPThreshold: Double = 0.35,
    @SerialName("prewarm_ttl_refresh_margin_s") val prewarmTtlRefreshMarginS: Double = 45.0,
) {
    init {
        require(cacheTtlSeconds.isFinite() && cacheTtlSeconds > 0.0) {
            "cacheTtlSeconds must be finite and > 0.0, got $cacheTtlSeconds"
        }
        require(cacheReadMultiplier.isFinite() && cacheReadMultiplier in 0.0..1.0) {
            "cacheReadMultiplier must be finite in [0.0, 1.0], got $cacheReadMultiplier"
        }
        require(cacheWriteMultiplier.isFinite() && cacheWriteMultiplier >= 1.0) {
            "cacheWriteMultiplier must be finite and >= 1.0, got $cacheWriteMultiplier"
        }
        require(minCacheablePrefixTokens >= 1) {
            "minCacheablePrefixTokens must be >= 1, got $minCacheablePrefixTokens"
        }
        require(estimatedTurnReplyTokens >= 0) {
            "estimatedTurnReplyTokens must be >= 0, got $estimatedTurnReplyTokens"
        }
        require(contextSwitchQualityPenalty.isFinite() && contextSwitchQualityPenalty in 0.0..1.0) {
            "contextSwitchQualityPenalty must be finite in [0.0, 1.0], got $contextSwitchQualityPenalty"
        }
        require(anaphoraFollowupQualityPenalty.isFinite() && anaphoraFollowupQualityPenalty in 0.0..1.0) {
            "anaphoraFollowupQualityPenalty must be finite in [0.0, 1.0], got $anaphoraFollowupQualityPenalty"
        }
        require(ttlExpiryBounceRiskWeight.isFinite() && ttlExpiryBounceRiskWeight in 0.0..1.0) {
            "ttlExpiryBounceRiskWeight must be finite in [0.0, 1.0], got $ttlExpiryBounceRiskWeight"
        }
        require(maxSessionUtilityAdjustment.isFinite() && maxSessionUtilityAdjustment in 0.0..1.0) {
            "maxSessionUtilityAdjustment must be finite in [0.0, 1.0], got $maxSessionUtilityAdjustment"
        }
        require(prewarmCloudPThreshold.isFinite() && prewarmCloudPThreshold in 0.0..1.0) {
            "prewarmCloudPThreshold must be finite in [0.0, 1.0], got $prewarmCloudPThreshold"
        }
        require(prewarmLocalPThreshold.isFinite() && prewarmLocalPThreshold in 0.0..1.0) {
            "prewarmLocalPThreshold must be finite in [0.0, 1.0], got $prewarmLocalPThreshold"
        }
        require(prewarmLocalPThreshold <= prewarmCloudPThreshold) {
            "prewarmLocalPThreshold ($prewarmLocalPThreshold) must be <= prewarmCloudPThreshold ($prewarmCloudPThreshold)"
        }
        require(prewarmTtlRefreshMarginS.isFinite() && prewarmTtlRefreshMarginS >= 0.0 && prewarmTtlRefreshMarginS <= cacheTtlSeconds) {
            "prewarmTtlRefreshMarginS must be finite in [0.0, $cacheTtlSeconds], got $prewarmTtlRefreshMarginS"
        }
    }

    fun toJson(): String = RouterJson.encodeToString(serializer(), this)

    companion object {
        fun standardCache(): SessionCachePolicyConfig = SessionCachePolicyConfig(
            cacheTtlSeconds = 300.0,
            cacheReadMultiplier = 0.10,
            cacheWriteMultiplier = 1.00,
        )

        fun anthropicCache(): SessionCachePolicyConfig = SessionCachePolicyConfig(
            cacheTtlSeconds = 300.0,
            cacheReadMultiplier = 0.05,
            cacheWriteMultiplier = 1.25,
        )
    }
}

@Serializable
data class SessionRouteDecision(
    @SerialName("base_utility_decision") val baseUtilityDecision: UtilityRouteDecision,
    @SerialName("final_target") val finalTarget: RoutingTarget,
    @SerialName("final_cloud_mode") val finalCloudMode: CloudExecutionMode,
    @SerialName("recommend_web_search") val recommendWebSearch: Boolean,
    @SerialName("cache_hit_expected") val cacheHitExpected: Boolean,
    @SerialName("cache_invalidated_reason") val cacheInvalidatedReason: String?,
    @SerialName("is_contextual_followup") val isContextualFollowup: Boolean,
    @SerialName("baseline_cloud_input_cost_usd") val baselineCloudInputCostUsd: Double,
    @SerialName("effective_cloud_input_cost_usd") val effectiveCloudInputCostUsd: Double,
    @SerialName("cache_cost_savings_usd") val cacheCostSavingsUsd: Double,
    @SerialName("adjusted_local_utility") val adjustedLocalUtility: Double,
    @SerialName("adjusted_cascade_utility") val adjustedCascadeUtility: Double,
    @SerialName("adjusted_cloud_utility") val adjustedCloudUtility: Double,
    @SerialName("session_reasons") val sessionReasons: List<String>,
    @SerialName("prewarm_hint") val prewarmHint: PrewarmHint,
    @SerialName("updated_session_state") val updatedSessionState: ConversationSessionState,
) {
    fun toJson(): String = RouterJson.encodeToString(serializer(), this)
}

// ---------------------------------------------------------------------------
// Pure Functional State Updater & Speculative Prewarm Recommender
// ---------------------------------------------------------------------------

/**
 * Pure functional transition returning the next [ConversationSessionState].
 * Mirrors `router_core.session_router.advance_session_state` identically.
 */
fun advanceSessionState(
    state: ConversationSessionState,
    routedTarget: RoutingTarget,
    routedCloudMode: CloudExecutionMode,
    cloudModelId: String?,
    estimatedInputTokens: Int,
    turnContextOverheadTokens: Int,
    cacheHit: Boolean,
    config: SessionCachePolicyConfig = SessionCachePolicyConfig(),
    elapsedSeconds: Double? = null,
): ConversationSessionState {
    require(estimatedInputTokens >= 0) {
        "estimatedInputTokens must be >= 0, got $estimatedInputTokens"
    }
    require(turnContextOverheadTokens >= 0) {
        "turnContextOverheadTokens must be >= 0, got $turnContextOverheadTokens"
    }
    if (elapsedSeconds != null) {
        require(elapsedSeconds.isFinite() && elapsedSeconds >= 0.0) {
            "elapsedSeconds must be finite and >= 0.0, got $elapsedSeconds"
        }
    }

    val effectiveAgeS: Double? = when {
        state.secondsSinceLastCloudTurn == null -> null
        elapsedSeconds == null -> state.secondsSinceLastCloudTurn
        else -> state.secondsSinceLastCloudTurn + elapsedSeconds
    }

    val nextTurn = state.turnIndex + 1

    if (routedTarget == RoutingTarget.CLOUD) {
        val turnTokens = estimatedInputTokens + turnContextOverheadTokens + config.estimatedTurnReplyTokens
        val canExtendPrefix = cacheHit || (
            state.lastCloudMode == routedCloudMode &&
                routedCloudMode != CloudExecutionMode.NONE &&
                state.lastCloudModelId == cloudModelId &&
                effectiveAgeS != null &&
                effectiveAgeS <= config.cacheTtlSeconds
            )
        val nextPrefix = if (canExtendPrefix) {
            state.cachedCloudPrefixTokens + turnTokens
        } else {
            turnTokens
        }
        return ConversationSessionState(
            sessionId = state.sessionId,
            turnIndex = nextTurn,
            lastRouteTarget = RoutingTarget.CLOUD,
            lastCloudMode = routedCloudMode,
            lastCloudModelId = cloudModelId,
            cachedCloudPrefixTokens = nextPrefix,
            secondsSinceLastCloudTurn = 0.0,
            consecutiveCloudTurns = state.consecutiveCloudTurns + 1,
            consecutiveLocalTurns = 0,
            localModelWarm = state.localModelWarm,
            cloudConnectionWarm = true,
        )
    }

    if (routedTarget == RoutingTarget.LOCAL || routedTarget == RoutingTarget.LOCAL_THEN_CASCADE) {
        return ConversationSessionState(
            sessionId = state.sessionId,
            turnIndex = nextTurn,
            lastRouteTarget = routedTarget,
            lastCloudMode = state.lastCloudMode,
            lastCloudModelId = state.lastCloudModelId,
            cachedCloudPrefixTokens = state.cachedCloudPrefixTokens,
            secondsSinceLastCloudTurn = effectiveAgeS,
            consecutiveCloudTurns = 0,
            consecutiveLocalTurns = state.consecutiveLocalTurns + 1,
            localModelWarm = true,
            cloudConnectionWarm = state.cloudConnectionWarm,
        )
    }

    val nextCloudWarm = if (routedTarget == RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL) {
        false
    } else {
        state.cloudConnectionWarm
    }
    return ConversationSessionState(
        sessionId = state.sessionId,
        turnIndex = nextTurn,
        lastRouteTarget = routedTarget,
        lastCloudMode = state.lastCloudMode,
        lastCloudModelId = state.lastCloudModelId,
        cachedCloudPrefixTokens = state.cachedCloudPrefixTokens,
        secondsSinceLastCloudTurn = effectiveAgeS,
        consecutiveCloudTurns = state.consecutiveCloudTurns,
        consecutiveLocalTurns = state.consecutiveLocalTurns,
        localModelWarm = state.localModelWarm,
        cloudConnectionWarm = nextCloudWarm,
    )
}

/**
 * Pure speculative prewarming recommender.
 * Never emits [PrewarmHint.PREWARM_CLOUD_TLS] or [PrewarmHint.KEEP_CLOUD_CACHE_WARM]
 * when `!cloudAllowed` or when network is offline / behind a captive portal.
 */
fun recommendPrewarmHint(
    pCloud: Double,
    deviceContext: DeviceContext,
    sessionState: ConversationSessionState,
    config: SessionCachePolicyConfig = SessionCachePolicyConfig(),
    cloudAllowed: Boolean = true,
    minFreeRamMb: Int = 512,
    thermalSevereMinStatus: ThermalStatus = ThermalStatus.SEVERE,
    thermalHeadroomLight: Double = 0.85,
    thermalHeadroomModerate: Double = 0.95,
    thermalHeadroomSevere: Double = 1.0,
): PrewarmHint {
    require(pCloud.isFinite() && pCloud in 0.0..1.0) {
        "pCloud must be finite in [0.0, 1.0], got $pCloud"
    }

    val netAllowsCloud = cloudAllowed &&
        deviceContext.network.isConnected &&
        deviceContext.network.isValidated

    // 1. Highest priority: keep an active warm cloud KV cache from expiring within refresh margin
    if (netAllowsCloud &&
        sessionState.lastCloudMode != CloudExecutionMode.NONE &&
        sessionState.cachedCloudPrefixTokens >= config.minCacheablePrefixTokens &&
        sessionState.secondsSinceLastCloudTurn != null
    ) {
        val remainingTtlS = config.cacheTtlSeconds - sessionState.secondsSinceLastCloudTurn
        if (remainingTtlS >= 0.0 && remainingTtlS <= config.prewarmTtlRefreshMarginS) {
            return PrewarmHint.KEEP_CLOUD_CACHE_WARM
        }
    }

    // 2. Pre-open TLS/HTTP2 socket when cloud is allowed, connection is cold, and pCloud is high
    if (netAllowsCloud &&
        !sessionState.cloudConnectionWarm &&
        pCloud >= config.prewarmCloudPThreshold
    ) {
        return PrewarmHint.PREWARM_CLOUD_TLS
    }

    // 3. Prewarm local engine weights when local is cold, pCloud is low, and RAM/thermal permit
    if (!sessionState.localModelWarm && pCloud <= config.prewarmLocalPThreshold) {
        val effThermal = deviceContext.thermal.resolvedEffectiveStatus(
            light = thermalHeadroomLight,
            moderate = thermalHeadroomModerate,
            severe = thermalHeadroomSevere,
        )
        val ramOk = !deviceContext.memory.lowMemory &&
            deviceContext.memory.availMemMb >= minFreeRamMb
        val thermalOk = effThermal.severity < ThermalStatus.MODERATE.severity &&
            effThermal.severity < thermalSevereMinStatus.severity
        if (ramOk && thermalOk) {
            return PrewarmHint.PREWARM_LOCAL_ENGINE
        }
    }

    return PrewarmHint.NONE
}

// ---------------------------------------------------------------------------
// Multi-Turn KV-Cache-Aware & Speculative Session Router
// ---------------------------------------------------------------------------

/**
 * Multi-Turn KV-Cache-Aware & Speculative Session Router (v3).
 *
 * Composes cleanly on top of [ExpectedUtilityRouter] without modifying it,
 * mirroring `router_core/src/router_core/session_router.py` operation-for-operation
 * in strict IEEE-754 Double arithmetic for `<= 1e-12` cross-language parity.
 */
class SessionCacheRouter(
    val utilityRouter: ExpectedUtilityRouter,
    val sessionConfig: SessionCachePolicyConfig = SessionCachePolicyConfig(),
) {

    fun route(
        query: String,
        sessionState: ConversationSessionState? = null,
        elapsedSeconds: Double? = null,
        sessionConfig: SessionCachePolicyConfig? = null,
        privacyMode: PrivacyMode? = null,
        deviceContext: DeviceContext? = null,
        enableCascade: Boolean? = null,
        requestId: String? = null,
        topK: Int = 8,
        preset: UtilityPreset? = null,
        lambdaCost: Double? = null,
        lambdaLatency: Double? = null,
        lambdaDevice: Double? = null,
        gammaCascade: Double? = null,
        earlyAbortEnabled: Boolean = true,
        cloudModelId: String? = null,
        searchProviderId: String? = null,
        utilityConfig: UtilityPolicyConfig? = null,
    ): SessionRouteDecision {
        val cfg = sessionConfig ?: this.sessionConfig
        val state = sessionState ?: ConversationSessionState.initial()
        if (elapsedSeconds != null) {
            require(elapsedSeconds.isFinite() && elapsedSeconds >= 0.0) {
                "elapsedSeconds must be finite and >= 0.0, got $elapsedSeconds"
            }
        }

        val ctx = deviceContext ?: DeviceContext.defaultHealthy()
        val utilCfg = utilityConfig ?: utilityRouter.policy.utilityPolicy
        val thresholds = utilityRouter.policy.thresholds
        val pricing = utilityRouter.costEstimator.pricing

        // Effective age of the server-side cloud KV cache at the start of this turn
        val effectiveCloudAgeS: Double? = when {
            state.secondsSinceLastCloudTurn == null -> null
            elapsedSeconds == null -> state.secondsSinceLastCloudTurn
            else -> state.secondsSinceLastCloudTurn + elapsedSeconds
        }

        val effectiveStateForPrewarm = ConversationSessionState(
            sessionId = state.sessionId,
            turnIndex = state.turnIndex,
            lastRouteTarget = state.lastRouteTarget,
            lastCloudMode = state.lastCloudMode,
            lastCloudModelId = state.lastCloudModelId,
            cachedCloudPrefixTokens = state.cachedCloudPrefixTokens,
            secondsSinceLastCloudTurn = effectiveCloudAgeS,
            consecutiveCloudTurns = state.consecutiveCloudTurns,
            consecutiveLocalTurns = state.consecutiveLocalTurns,
            localModelWarm = state.localModelWarm,
            cloudConnectionWarm = state.cloudConnectionWarm,
        )

        // 1. Delegate to unmodified v2 ExpectedUtilityRouter
        val base = utilityRouter.route(
            query = query,
            privacyMode = privacyMode,
            deviceContext = ctx,
            enableCascade = enableCascade,
            requestId = requestId,
            topK = topK,
            preset = preset,
            lambdaCost = lambdaCost,
            lambdaLatency = lambdaLatency,
            lambdaDevice = lambdaDevice,
            gammaCascade = gammaCascade,
            earlyAbortEnabled = earlyAbortEnabled,
            cloudModelId = cloudModelId,
            searchProviderId = searchProviderId,
            utilityConfig = utilityConfig,
        )

        val isContextualFollowup = detectContextualFollowup(query)

        val effectiveCloudModelId = if (!cloudModelId.isNullOrEmpty()) {
            cloudModelId
        } else {
            pricing.defaultCloudModel
        }
        val modelSpec = pricing.llmModels[effectiveCloudModelId]
        val inputRatePer1m = if (modelSpec != null) {
            if (modelSpec.deployment == "local") 0.0 else modelSpec.inputPer1mUsd
        } else {
            pricing.fallbackCloudRates.inputPer1mUsd
        }

        val pCloudForPrewarm = base.decision.mlPrediction?.pCloud ?: 0.0

        // 2. Hard Safety Gate Preservation (L1-L3 privacy/offline/invalid & L4-L5 unrunnable)
        val isPrivacyOrOfflineBlocked =
            base.decision.target in SESSION_TERMINAL_NON_CLOUD_TARGETS ||
                !base.decision.cloudAllowed
        val bd = base.utilityBreakdown
        val mlPred = base.decision.mlPrediction
        val isHardGate = isPrivacyOrOfflineBlocked ||
            base.bypassedByHardGate ||
            bd == null ||
            mlPred == null

        if (isHardGate) {
            val finalTarget = base.decision.target
            val finalCloudMode = base.recommendedCloudMode
            val recommendWebSearch = base.recommendWebSearch

            val cacheInvReason: String?
            val baselineInCost: Double
            val effectiveInCost: Double
            val cacheSavings: Double
            val turnOverheadTokens: Int
            val sessionReasons: List<String>

            if (isPrivacyOrOfflineBlocked) {
                cacheInvReason = "PRIVACY_OR_OFFLINE_BLOCKED"
                baselineInCost = 0.0
                effectiveInCost = 0.0
                cacheSavings = 0.0
                turnOverheadTokens = 0
                sessionReasons = listOf("HARD_GATE_PRESERVED", "PRIVACY_OR_OFFLINE_BLOCKED")
            } else {
                cacheInvReason = "HARD_GATE_BYPASS"
                turnOverheadTokens = if (finalCloudMode == CloudExecutionMode.CLOUD_WEB_RESEARCH) {
                    pricing.preflightAssumptions.assumedCloudContextOverheadTokens
                } else {
                    utilCfg.directLlmContextOverheadTokens
                }
                val effectivePrefix = if (state.lastCloudMode != CloudExecutionMode.NONE) {
                    state.cachedCloudPrefixTokens
                } else {
                    0
                }
                val totalInTokens = effectivePrefix +
                    maxOf(0, base.decision.estimatedInputTokens) +
                    turnOverheadTokens
                baselineInCost = (totalInTokens.toDouble() * inputRatePer1m) / 1_000_000.0
                effectiveInCost = baselineInCost
                cacheSavings = 0.0
                sessionReasons = listOf("HARD_GATE_PRESERVED", "L4_L5_HARD_OFFLOAD")
            }

            val updatedState = advanceSessionState(
                state = state,
                routedTarget = finalTarget,
                routedCloudMode = finalCloudMode,
                cloudModelId = if (finalTarget == RoutingTarget.CLOUD) effectiveCloudModelId else null,
                estimatedInputTokens = maxOf(0, base.decision.estimatedInputTokens),
                turnContextOverheadTokens = turnOverheadTokens,
                cacheHit = false,
                config = cfg,
                elapsedSeconds = elapsedSeconds,
            )
            val prewarmHint = if (finalTarget == RoutingTarget.REJECTED_INVALID_INPUT) {
                PrewarmHint.NONE
            } else {
                recommendPrewarmHint(
                    pCloud = pCloudForPrewarm,
                    deviceContext = ctx,
                    sessionState = effectiveStateForPrewarm,
                    config = cfg,
                    cloudAllowed = base.decision.cloudAllowed,
                    minFreeRamMb = thresholds.minFreeRamMb,
                    thermalSevereMinStatus = thresholds.thermalSevereMinStatus,
                    thermalHeadroomLight = thresholds.thermalHeadroomLight,
                    thermalHeadroomModerate = thresholds.thermalHeadroomModerate,
                    thermalHeadroomSevere = thresholds.thermalHeadroomSevere,
                )
            }
            return SessionRouteDecision(
                baseUtilityDecision = base,
                finalTarget = finalTarget,
                finalCloudMode = finalCloudMode,
                recommendWebSearch = recommendWebSearch,
                cacheHitExpected = false,
                cacheInvalidatedReason = cacheInvReason,
                isContextualFollowup = isContextualFollowup,
                baselineCloudInputCostUsd = baselineInCost,
                effectiveCloudInputCostUsd = effectiveInCost,
                cacheCostSavingsUsd = cacheSavings,
                adjustedLocalUtility = 0.0,
                adjustedCascadeUtility = 0.0,
                adjustedCloudUtility = 0.0,
                sessionReasons = sessionReasons,
                prewarmHint = prewarmHint,
                updatedSessionState = updatedState,
            )
        }

        // 3. Feasible Prompt: KV-Cache Eligibility, Economics & Session Utility Adjustment
        val scoreMap = bd.actionScores.associateBy { it.action }
        val scoreLocal = scoreMap.getValue(RoutingTarget.LOCAL)
        val scoreCloud = scoreMap.getValue(RoutingTarget.CLOUD)
        val cascadeScore = scoreMap[RoutingTarget.LOCAL_THEN_CASCADE]
        val cascadeEnabled = cascadeScore != null
        val uLocalBase = scoreLocal.totalUtility
        val uCloudBase = scoreCloud.totalUtility
        val uCascadeBase = cascadeScore?.totalUtility ?: 0.0

        // 3.1 Candidate cloud execution mode & contextual follow-up mode continuity
        val hasActiveCloudContext = state.lastCloudMode != CloudExecutionMode.NONE && (
            state.lastRouteTarget == RoutingTarget.CLOUD ||
                state.lastRouteTarget == RoutingTarget.LOCAL_THEN_CASCADE ||
                (effectiveCloudAgeS != null && effectiveCloudAgeS <= cfg.cacheTtlSeconds)
            )
        val baseCloudMode = if (bd.directCloudUsesWebSearch) {
            CloudExecutionMode.CLOUD_WEB_RESEARCH
        } else {
            CloudExecutionMode.CLOUD_DIRECT_LLM
        }
        val inheritedCloudMode = hasActiveCloudContext &&
            isContextualFollowup &&
            state.lastCloudMode == CloudExecutionMode.CLOUD_WEB_RESEARCH &&
            !bd.directCloudUsesWebSearch
        val candidateCloudMode = if (inheritedCloudMode) {
            CloudExecutionMode.CLOUD_WEB_RESEARCH
        } else {
            baseCloudMode
        }

        // 3.2 Deterministic KV-cache validity & invalidation reason
        val prefixTokens = state.cachedCloudPrefixTokens
        val cacheValid: Boolean
        val invalidationReason: String?
        when {
            state.lastCloudMode == CloudExecutionMode.NONE ||
                prefixTokens == 0 ||
                effectiveCloudAgeS == null -> {
                cacheValid = false
                invalidationReason = "NO_PRIOR_CLOUD_CACHE"
            }
            prefixTokens < cfg.minCacheablePrefixTokens -> {
                cacheValid = false
                invalidationReason = "PREFIX_BELOW_MIN_TOKENS"
            }
            effectiveCloudAgeS > cfg.cacheTtlSeconds -> {
                cacheValid = false
                invalidationReason = "TTL_EXPIRED"
            }
            state.lastCloudModelId != effectiveCloudModelId -> {
                cacheValid = false
                invalidationReason = "MODEL_ID_MISMATCH"
            }
            state.lastCloudMode != candidateCloudMode -> {
                cacheValid = false
                invalidationReason = "CLOUD_MODE_MISMATCH"
            }
            else -> {
                cacheValid = true
                invalidationReason = null
            }
        }

        // 3.3 Exact cloud input cost economics (baseline vs cache-adjusted)
        val turnOverheadTokens = if (candidateCloudMode == CloudExecutionMode.CLOUD_WEB_RESEARCH) {
            pricing.preflightAssumptions.assumedCloudContextOverheadTokens
        } else {
            utilCfg.directLlmContextOverheadTokens
        }
        val newTurnInputTokens = maxOf(0, base.decision.estimatedInputTokens) + turnOverheadTokens
        val effectivePrefixTokens = if (state.lastCloudMode != CloudExecutionMode.NONE) {
            prefixTokens
        } else {
            0
        }
        val totalCloudInputTokens = effectivePrefixTokens + newTurnInputTokens

        val candBaselineInCost = (totalCloudInputTokens.toDouble() * inputRatePer1m) / 1_000_000.0
        val candEffectiveInCost = when {
            cacheValid -> (
                (prefixTokens.toDouble() * cfg.cacheReadMultiplier + newTurnInputTokens.toDouble()) *
                    inputRatePer1m
                ) / 1_000_000.0
            totalCloudInputTokens >= cfg.minCacheablePrefixTokens -> (
                totalCloudInputTokens.toDouble() * cfg.cacheWriteMultiplier * inputRatePer1m
                ) / 1_000_000.0
            else -> candBaselineInCost
        }
        val candCacheSavingsUsd = candBaselineInCost - candEffectiveInCost

        // 3.4 Conversational coherence penalty, KV-cache bonus & TTL bounce risk
        val ml = mlPred
        val isClearStandaloneLocal = !isContextualFollowup &&
            ml.predictedClass == IntentClass.LOCAL_TRANSFORM &&
            ml.pCloud < 0.20

        val coherencePenalty = when {
            !hasActiveCloudContext -> 0.0
            isContextualFollowup -> cfg.anaphoraFollowupQualityPenalty
            isClearStandaloneLocal || ml.pCloud < 0.20 -> 0.0
            state.lastRouteTarget == RoutingTarget.CLOUD -> cfg.contextSwitchQualityPenalty
            else -> 0.0
        }

        val cloudRelevance = if (isContextualFollowup) 1.0 else ml.pCloud
        val refCost = utilCfg.referenceCloudCostUsd
        val refLat = utilCfg.referenceLatencyMs
        val lamCost = bd.lambdaCost

        val cacheCloudBonus: Double
        val ttlBouncePenalty: Double
        val cacheWritePenalty: Double
        if (cacheValid && effectiveCloudAgeS != null) {
            val costSavingsUtil = lamCost * (maxOf(0.0, candCacheSavingsUsd) / refCost)
            val prefillMsSaved = minOf(400.0, prefixTokens.toDouble() * 0.10)
            val tlsMsSaved = if (state.cloudConnectionWarm) 45.0 else 0.0
            val latBonusUtil = bd.lambdaLatency * ((prefillMsSaved + tlsMsSaved) / refLat)
            cacheCloudBonus = cloudRelevance * (costSavingsUtil + latBonusUtil)

            val ttlUrgency = (effectiveCloudAgeS / cfg.cacheTtlSeconds).coerceIn(0.0, 1.0)
            val rewriteCostUsd = (
                prefixTokens.toDouble() * cfg.cacheWriteMultiplier * inputRatePer1m
                ) / 1_000_000.0
            ttlBouncePenalty = cloudRelevance * lamCost * (
                cfg.ttlExpiryBounceRiskWeight * ttlUrgency * rewriteCostUsd / refCost
                )
            cacheWritePenalty = 0.0
        } else {
            cacheCloudBonus = 0.0
            ttlBouncePenalty = 0.0
            cacheWritePenalty = lamCost * (maxOf(0.0, -candCacheSavingsUsd) / refCost)
        }

        val modeContinuityBonus = if (inheritedCloudMode) {
            val p0 = ml.classProbabilities[IntentClass.LOCAL_TRANSFORM.wireValue] ?: 0.0
            val p1 = ml.classProbabilities[IntentClass.LOCAL_SIMPLE_QA.wireValue] ?: 0.0
            val p2 = ml.classProbabilities[IntentClass.CLOUD_FRESHNESS.wireValue] ?: 0.0
            val p3 = ml.classProbabilities[IntentClass.CLOUD_COMPLEX_RESEARCH.wireValue] ?: 0.0
            val qCloudWeb = p0 * utilCfg.qCloud[0] +
                p1 * utilCfg.qCloud[1] +
                p2 * utilCfg.qCloud[2] +
                p3 * utilCfg.qCloud[3]
            maxOf(0.0, qCloudWeb - scoreCloud.expectedQuality)
        } else {
            0.0
        }

        // 3.5 Enforce maxSessionUtilityAdjustment cap identically on both platforms
        val rawLocalPenalty = coherencePenalty + ttlBouncePenalty
        val rawCloudBonus = cacheCloudBonus + modeContinuityBonus - cacheWritePenalty
        val posCloudBonus = maxOf(0.0, rawCloudBonus)
        val negCloudPenalty = maxOf(0.0, -rawCloudBonus)
        val totalStickiness = rawLocalPenalty + posCloudBonus

        val localPenalty: Double
        val cloudBonus: Double
        val stickinessCapped: Boolean
        if (totalStickiness > cfg.maxSessionUtilityAdjustment && totalStickiness > 0.0) {
            val scale = cfg.maxSessionUtilityAdjustment / totalStickiness
            localPenalty = rawLocalPenalty * scale
            cloudBonus = posCloudBonus * scale
            stickinessCapped = true
        } else {
            localPenalty = rawLocalPenalty
            cloudBonus = posCloudBonus
            stickinessCapped = false
        }

        val cappedWritePenalty = minOf(negCloudPenalty, cfg.maxSessionUtilityAdjustment)

        val rhoBar = bd.cascadeProbability
        val adjustedLocalUtility = uLocalBase - localPenalty
        val adjustedCloudUtility = uCloudBase + cloudBonus - cappedWritePenalty
        val adjustedCascadeUtility = if (cascadeEnabled) {
            uCascadeBase - (1.0 - rhoBar) * localPenalty - rhoBar * cappedWritePenalty
        } else {
            0.0
        }

        // 3.6 Deterministic tie-breaking: LOCAL > LOCAL_THEN_CASCADE > CLOUD
        var finalTarget = RoutingTarget.LOCAL
        var bestUtility = adjustedLocalUtility
        if (cascadeEnabled && adjustedCascadeUtility > bestUtility) {
            finalTarget = RoutingTarget.LOCAL_THEN_CASCADE
            bestUtility = adjustedCascadeUtility
        }
        if (adjustedCloudUtility > bestUtility) {
            finalTarget = RoutingTarget.CLOUD
        }

        val finalCloudMode: CloudExecutionMode
        val recommendWebSearch: Boolean
        val cacheHitExpected: Boolean
        val reportedBaselineCost: Double
        val reportedEffectiveCost: Double
        val reportedSavings: Double
        when (finalTarget) {
            RoutingTarget.CLOUD -> {
                finalCloudMode = candidateCloudMode
                recommendWebSearch = finalCloudMode == CloudExecutionMode.CLOUD_WEB_RESEARCH
                cacheHitExpected = cacheValid
                reportedBaselineCost = candBaselineInCost
                reportedEffectiveCost = candEffectiveInCost
                reportedSavings = candCacheSavingsUsd
            }
            RoutingTarget.LOCAL_THEN_CASCADE -> {
                finalCloudMode = CloudExecutionMode.CLOUD_WEB_RESEARCH
                recommendWebSearch = true
                cacheHitExpected = false
                reportedBaselineCost = 0.0
                reportedEffectiveCost = 0.0
                reportedSavings = 0.0
            }
            else -> {
                finalCloudMode = CloudExecutionMode.NONE
                recommendWebSearch = false
                cacheHitExpected = false
                reportedBaselineCost = 0.0
                reportedEffectiveCost = 0.0
                reportedSavings = 0.0
            }
        }

        val reasons = ArrayList<String>()
        if (cacheValid) {
            reasons.add("WARM_CLOUD_CACHE_ELIGIBLE")
        } else if (invalidationReason != null) {
            reasons.add("CACHE_MISS_$invalidationReason")
        }
        if (isContextualFollowup) {
            reasons.add("CONTEXTUAL_FOLLOWUP_DETECTED")
        }
        if (inheritedCloudMode) {
            reasons.add("FOLLOWUP_INHERITED_CLOUD_WEB_MODE")
        }
        if (coherencePenalty > 0.0) {
            reasons.add("CONTEXT_SWITCH_COHERENCE_PENALTY")
        }
        if (ttlBouncePenalty > 0.0) {
            reasons.add("TTL_EXPIRY_BOUNCE_RISK")
        }
        if (stickinessCapped) {
            reasons.add("SESSION_STICKINESS_CAPPED")
        }
        if (finalTarget != base.decision.target) {
            reasons.add("SESSION_OVERRIDE_${base.decision.target.wireValue}_TO_${finalTarget.wireValue}")
        }
        if (cacheHitExpected) {
            reasons.add("CLOUD_KV_CACHE_HIT_EXPECTED")
        }

        val updatedState = advanceSessionState(
            state = state,
            routedTarget = finalTarget,
            routedCloudMode = finalCloudMode,
            cloudModelId = if (finalTarget == RoutingTarget.CLOUD) effectiveCloudModelId else null,
            estimatedInputTokens = maxOf(0, base.decision.estimatedInputTokens),
            turnContextOverheadTokens = if (finalTarget == RoutingTarget.CLOUD) turnOverheadTokens else 0,
            cacheHit = cacheHitExpected,
            config = cfg,
            elapsedSeconds = elapsedSeconds,
        )

        val prewarmHint = recommendPrewarmHint(
            pCloud = pCloudForPrewarm,
            deviceContext = ctx,
            sessionState = effectiveStateForPrewarm,
            config = cfg,
            cloudAllowed = base.decision.cloudAllowed,
            minFreeRamMb = thresholds.minFreeRamMb,
            thermalSevereMinStatus = thresholds.thermalSevereMinStatus,
            thermalHeadroomLight = thresholds.thermalHeadroomLight,
            thermalHeadroomModerate = thresholds.thermalHeadroomModerate,
            thermalHeadroomSevere = thresholds.thermalHeadroomSevere,
        )

        return SessionRouteDecision(
            baseUtilityDecision = base,
            finalTarget = finalTarget,
            finalCloudMode = finalCloudMode,
            recommendWebSearch = recommendWebSearch,
            cacheHitExpected = cacheHitExpected,
            cacheInvalidatedReason = invalidationReason,
            isContextualFollowup = isContextualFollowup,
            baselineCloudInputCostUsd = reportedBaselineCost,
            effectiveCloudInputCostUsd = reportedEffectiveCost,
            cacheCostSavingsUsd = reportedSavings,
            adjustedLocalUtility = adjustedLocalUtility,
            adjustedCascadeUtility = adjustedCascadeUtility,
            adjustedCloudUtility = adjustedCloudUtility,
            sessionReasons = reasons.toList(),
            prewarmHint = prewarmHint,
            updatedSessionState = updatedState,
        )
    }

    companion object {
        fun fromEngine(
            engine: HybridRouterEngine,
            sessionConfig: SessionCachePolicyConfig = SessionCachePolicyConfig(),
        ): SessionCacheRouter = SessionCacheRouter(
            utilityRouter = engine.utilityRouter,
            sessionConfig = sessionConfig,
        )
    }
}
