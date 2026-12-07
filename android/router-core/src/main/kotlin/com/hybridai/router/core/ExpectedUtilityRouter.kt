package com.hybridai.router.core

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import java.util.Locale

@Serializable
enum class CloudExecutionMode(val wireValue: String) {
    @SerialName("NONE")
    NONE("NONE"),

    @SerialName("CLOUD_DIRECT_LLM")
    CLOUD_DIRECT_LLM("CLOUD_DIRECT_LLM"),

    @SerialName("CLOUD_WEB_RESEARCH")
    CLOUD_WEB_RESEARCH("CLOUD_WEB_RESEARCH"),
    ;

    companion object {
        fun fromWireValue(value: String): CloudExecutionMode =
            entries.firstOrNull { it.wireValue == value }
                ?: throw IllegalArgumentException("Unknown CloudExecutionMode: $value")
    }
}

@Serializable
enum class UtilityPreset(val wireValue: String) {
    @SerialName("BUDGET_SAVER")
    BUDGET_SAVER("BUDGET_SAVER"),

    @SerialName("BALANCED")
    BALANCED("BALANCED"),

    @SerialName("QUALITY_FIRST")
    QUALITY_FIRST("QUALITY_FIRST"),
    ;

    companion object {
        fun fromWireValue(value: String): UtilityPreset =
            entries.firstOrNull { it.wireValue == value }
                ?: throw IllegalArgumentException("Unknown UtilityPreset: $value")
    }
}

val DEVICE_OR_CONTEXT_OFFLOAD_REASONS: Set<ReasonCode> = setOf(
    ReasonCode.LOCAL_ENGINE_UNAVAILABLE,
    ReasonCode.LOW_MEMORY_OFFLOAD_CLOUD,
    ReasonCode.THERMAL_SEVERE_OFFLOAD_CLOUD,
    ReasonCode.THERMAL_MODERATE_OFFLOAD_CLOUD,
    ReasonCode.LOW_BATTERY_OFFLOAD_CLOUD,
    ReasonCode.PROMPT_TOO_LONG_FOR_LOCAL,
)

private val DIRECT_LLM_ELIGIBLE_REASONS: Set<ReasonCode> = DEVICE_OR_CONTEXT_OFFLOAD_REASONS + setOf(
    ReasonCode.LOCAL_TRANSFORM,
    ReasonCode.LOCAL_SIMPLE_QA,
)

private val TERMINAL_NON_CLOUD_TARGETS: Set<RoutingTarget> = setOf(
    RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL,
    RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL,
    RoutingTarget.REJECTED_INVALID_INPUT,
)

/**
 * Deterministic 3-tier cloud execution mode recommender (F24).
 *
 * Mirrors `router_core.utility.recommend_cloud_execution_mode` identically.
 */
fun recommendCloudExecutionMode(
    decision: RouteDecision,
    isCascadeEscalation: Boolean = false,
    isUserDeepen: Boolean = false,
): CloudExecutionMode {
    if (!decision.cloudAllowed || decision.target in TERMINAL_NON_CLOUD_TARGETS) {
        return CloudExecutionMode.NONE
    }

    if (isUserDeepen ||
        isCascadeEscalation ||
        decision.primaryReason == ReasonCode.USER_DEEPENED ||
        decision.primaryReason == ReasonCode.CASCADED_LOW_LOCAL_CONFIDENCE
    ) {
        return CloudExecutionMode.CLOUD_WEB_RESEARCH
    }

    if (decision.target != RoutingTarget.CLOUD && decision.target != RoutingTarget.LOCAL_THEN_CASCADE) {
        return CloudExecutionMode.NONE
    }

    if (decision.target == RoutingTarget.LOCAL_THEN_CASCADE) {
        return CloudExecutionMode.CLOUD_WEB_RESEARCH
    }

    val ml = decision.mlPrediction
    if (decision.primaryReason in DIRECT_LLM_ELIGIBLE_REASONS &&
        ml != null &&
        (ml.predictedClass == IntentClass.LOCAL_TRANSFORM || ml.predictedClass == IntentClass.LOCAL_SIMPLE_QA) &&
        ml.pCloud < 0.50
    ) {
        return CloudExecutionMode.CLOUD_DIRECT_LLM
    }

    return CloudExecutionMode.CLOUD_WEB_RESEARCH
}

data class UtilityPresetWeights(
    val lambdaCost: Double,
    val lambdaLatency: Double,
    val lambdaDevice: Double,
    val gammaCascade: Double,
) {
    init {
        require(lambdaCost.isFinite() && lambdaCost >= 0.0) {
            "lambdaCost must be a finite number >= 0.0, got $lambdaCost"
        }
        require(lambdaLatency.isFinite() && lambdaLatency >= 0.0) {
            "lambdaLatency must be a finite number >= 0.0, got $lambdaLatency"
        }
        require(lambdaDevice.isFinite() && lambdaDevice >= 0.0) {
            "lambdaDevice must be a finite number >= 0.0, got $lambdaDevice"
        }
        require(gammaCascade.isFinite() && gammaCascade >= 0.0) {
            "gammaCascade must be a finite number >= 0.0, got $gammaCascade"
        }
    }
}

data class UtilityPolicyConfig(
    val defaultPreset: UtilityPreset = UtilityPreset.BALANCED,
    val qLocalAccepted: DoubleArray = doubleArrayOf(0.97, 0.95, 0.26, 0.56),
    val qLocalRejected: DoubleArray = doubleArrayOf(0.72, 0.575, 0.02, 0.12),
    val cascadeTriggerRate: DoubleArray = doubleArrayOf(0.04, 0.08, 0.75, 0.50),
    val qCloud: DoubleArray = doubleArrayOf(0.97, 0.97, 0.97, 0.97),
    val qCloudDirect: DoubleArray = doubleArrayOf(0.97, 0.94, 0.15, 0.50),
    val earlyAbortAlpha: Double = 0.30,
    val referenceCloudCostUsd: Double = 0.0165,
    val referenceLatencyMs: Double = 5000.0,
    val cloudBasePenalty: Double = 0.08,
    val directLlmContextOverheadTokens: Int = 128,
    val directLlmOutputTokens: Int = 180,
    val presets: Map<UtilityPreset, UtilityPresetWeights> = defaultUtilityPresets(),
) {
    init {
        validateProbVec4(qLocalAccepted, "qLocalAccepted")
        validateProbVec4(qLocalRejected, "qLocalRejected")
        validateProbVec4(cascadeTriggerRate, "cascadeTriggerRate")
        validateProbVec4(qCloud, "qCloud")
        validateProbVec4(qCloudDirect, "qCloudDirect")
        for (i in 0 until 4) {
            require(qLocalRejected[i] <= qLocalAccepted[i]) {
                "qLocalRejected[$i] (${qLocalRejected[i]}) must be <= qLocalAccepted[$i] (${qLocalAccepted[i]})"
            }
        }
        require(earlyAbortAlpha.isFinite() && earlyAbortAlpha > 0.0 && earlyAbortAlpha <= 1.0) {
            "earlyAbortAlpha must be finite in (0.0, 1.0], got $earlyAbortAlpha"
        }
        require(referenceCloudCostUsd.isFinite() && referenceCloudCostUsd > 0.0) {
            "referenceCloudCostUsd must be finite and > 0.0, got $referenceCloudCostUsd"
        }
        require(referenceLatencyMs.isFinite() && referenceLatencyMs > 0.0) {
            "referenceLatencyMs must be finite and > 0.0, got $referenceLatencyMs"
        }
        require(cloudBasePenalty.isFinite() && cloudBasePenalty >= 0.0) {
            "cloudBasePenalty must be finite >= 0.0, got $cloudBasePenalty"
        }
        require(directLlmContextOverheadTokens >= 0) {
            "directLlmContextOverheadTokens must be >= 0, got $directLlmContextOverheadTokens"
        }
        require(directLlmOutputTokens >= 0) {
            "directLlmOutputTokens must be >= 0, got $directLlmOutputTokens"
        }
        val missing = UtilityPreset.entries.filter { it !in presets }.map { it.wireValue }
        require(missing.isEmpty()) {
            "presets must contain all UtilityPreset entries; missing: $missing"
        }
    }

    fun qLocalForClass(classIdx: Int): Double {
        val rho = cascadeTriggerRate[classIdx]
        return (1.0 - rho) * qLocalAccepted[classIdx] + rho * qLocalRejected[classIdx]
    }

    fun qCascadeForClass(classIdx: Int): Double {
        val qL = qLocalForClass(classIdx)
        val rho = cascadeTriggerRate[classIdx]
        return qL + rho * (qCloud[classIdx] - qLocalRejected[classIdx])
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is UtilityPolicyConfig) return false
        return defaultPreset == other.defaultPreset &&
            qLocalAccepted.contentEquals(other.qLocalAccepted) &&
            qLocalRejected.contentEquals(other.qLocalRejected) &&
            cascadeTriggerRate.contentEquals(other.cascadeTriggerRate) &&
            qCloud.contentEquals(other.qCloud) &&
            qCloudDirect.contentEquals(other.qCloudDirect) &&
            earlyAbortAlpha == other.earlyAbortAlpha &&
            referenceCloudCostUsd == other.referenceCloudCostUsd &&
            referenceLatencyMs == other.referenceLatencyMs &&
            cloudBasePenalty == other.cloudBasePenalty &&
            directLlmContextOverheadTokens == other.directLlmContextOverheadTokens &&
            directLlmOutputTokens == other.directLlmOutputTokens &&
            presets == other.presets
    }

    override fun hashCode(): Int {
        var result = defaultPreset.hashCode()
        result = 31 * result + qLocalAccepted.contentHashCode()
        result = 31 * result + qLocalRejected.contentHashCode()
        result = 31 * result + cascadeTriggerRate.contentHashCode()
        result = 31 * result + qCloud.contentHashCode()
        result = 31 * result + qCloudDirect.contentHashCode()
        result = 31 * result + earlyAbortAlpha.hashCode()
        return result
    }

    companion object {
        private fun validateProbVec4(vec: DoubleArray, name: String) {
            require(vec.size == 4) { "$name must have length 4, got ${vec.size}" }
            for (i in 0 until 4) {
                val v = vec[i]
                require(v.isFinite() && v in 0.0..1.0) {
                    "$name[$i] must be finite in [0.0, 1.0], got $v"
                }
            }
        }

        fun defaultUtilityPresets(): Map<UtilityPreset, UtilityPresetWeights> = mapOf(
            UtilityPreset.BUDGET_SAVER to UtilityPresetWeights(
                lambdaCost = 0.48,
                lambdaLatency = 0.03,
                lambdaDevice = 0.20,
                gammaCascade = 0.09,
            ),
            UtilityPreset.BALANCED to UtilityPresetWeights(
                lambdaCost = 0.28,
                lambdaLatency = 0.04,
                lambdaDevice = 0.25,
                gammaCascade = 0.09,
            ),
            UtilityPreset.QUALITY_FIRST to UtilityPresetWeights(
                lambdaCost = 0.06,
                lambdaLatency = 0.05,
                lambdaDevice = 0.20,
                gammaCascade = 0.07,
            ),
        )
    }
}

@Serializable
data class ActionUtilityScore(
    val action: RoutingTarget,
    @SerialName("expected_quality") val expectedQuality: Double,
    @SerialName("expected_cost_usd") val expectedCostUsd: Double,
    @SerialName("expected_latency_ms") val expectedLatencyMs: Double,
    @SerialName("device_stress") val deviceStress: Double,
    @SerialName("cloud_base_penalty") val cloudBasePenalty: Double,
    @SerialName("cascade_transition_penalty") val cascadeTransitionPenalty: Double,
    @SerialName("total_utility") val totalUtility: Double,
)

@Serializable
data class ExpectedUtilityBreakdown(
    val preset: UtilityPreset,
    @SerialName("lambda_cost") val lambdaCost: Double,
    @SerialName("lambda_latency") val lambdaLatency: Double,
    @SerialName("lambda_device") val lambdaDevice: Double,
    @SerialName("gamma_cascade") val gammaCascade: Double,
    @SerialName("early_abort_enabled") val earlyAbortEnabled: Boolean,
    @SerialName("early_abort_alpha") val earlyAbortAlpha: Double,
    @SerialName("cascade_probability") val cascadeProbability: Double,
    @SerialName("local_device_stress") val localDeviceStress: Double,
    @SerialName("cloud_device_stress") val cloudDeviceStress: Double,
    @SerialName("direct_cloud_uses_web_search") val directCloudUsesWebSearch: Boolean,
    @SerialName("selected_action") val selectedAction: RoutingTarget,
    @SerialName("action_scores") val actionScores: List<ActionUtilityScore>,
)

@Serializable
data class UtilityRouteDecision(
    val decision: RouteDecision,
    @SerialName("recommended_cloud_mode") val recommendedCloudMode: CloudExecutionMode,
    @SerialName("recommend_web_search") val recommendWebSearch: Boolean,
    @SerialName("bypassed_by_hard_gate") val bypassedByHardGate: Boolean = false,
    @SerialName("utility_breakdown") val utilityBreakdown: ExpectedUtilityBreakdown? = null,
) {
    fun toJson(): String = RouterJson.encodeToString(serializer(), this)
}

/**
 * Opt-in Law-of-Total-Expectation 3-action Expected-Utility Bayes Router (F23).
 *
 * Mirrors `router_core/src/router_core/utility.py` operation-for-operation in
 * strict IEEE-754 Double arithmetic for `<= 1e-12` cross-language parity.
 */
class ExpectedUtilityRouter(
    val classifier: RouterClassifier,
    val piiDetector: PiiDetector,
    val policy: PolicyDefaultsArtifact,
    val costEstimator: CostLatencyEstimator,
    private val modelThresholds: ModelThresholds = (classifier as? MlRouterClassifier)?.model?.thresholds
        ?: DEFAULT_MODEL_THRESHOLDS,
) {

    fun route(
        query: String,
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
    ): UtilityRouteDecision {
        val startNs = System.nanoTime()
        val cfg = utilityConfig ?: policy.utilityPolicy

        val mode = privacyMode ?: policy.privacy.defaultMode
        val ctx = deviceContext ?: DeviceContext.defaultHealthy()
        val cascadeOn = enableCascade ?: policy.cascade.enabledByDefault

        val activePreset = preset ?: cfg.defaultPreset
        val presetWeights = cfg.presets.getValue(activePreset)

        val lamCost = if (lambdaCost == null) presetWeights.lambdaCost else validateNonNeg(lambdaCost, "lambdaCost")
        val lamLat = if (lambdaLatency == null) presetWeights.lambdaLatency else validateNonNeg(lambdaLatency, "lambdaLatency")
        val lamDev = if (lambdaDevice == null) presetWeights.lambdaDevice else validateNonNeg(lambdaDevice, "lambdaDevice")
        val gammaCas = if (gammaCascade == null) presetWeights.gammaCascade else validateNonNeg(gammaCascade, "gammaCascade")

        val effTauLow = modelThresholds.tauLow
        val effTauHigh = modelThresholds.tauHigh
        val effBinaryTau = modelThresholds.defaultBinaryTau

        // ------------------------------------------------------------------
        // L1: Input Validation (100% deterministic)
        // ------------------------------------------------------------------
        if (FeatureExtractor.trimPortable(query).isEmpty()) {
            val emptyPii = PiiScanResult.empty("")
            val cost = costEstimator.estimateForDecision(
                target = RoutingTarget.REJECTED_INVALID_INPUT,
                estimatedInputTokens = 0,
                pCloud = 0.0,
                cloudModelId = cloudModelId,
                searchProviderId = searchProviderId,
            )
            val elapsedMs = (System.nanoTime() - startNs) / 1_000_000.0
            val decision = RouteDecision(
                requestId = requestId,
                target = RoutingTarget.REJECTED_INVALID_INPUT,
                primaryReason = ReasonCode.INVALID_EMPTY_PROMPT,
                reasonCodes = listOf(ReasonCode.INVALID_EMPTY_PROMPT),
                warnings = emptyList(),
                explanation = "Prompt is empty or whitespace-only; rejected at L1 input validation.",
                policyLevelTriggered = PolicyLevel.L1_INPUT_VALIDATION,
                privacyMode = mode,
                cloudAllowed = false,
                outboundQuery = null,
                sanitizedQuery = null,
                estimatedInputTokens = 0,
                effectiveTauLow = effTauLow,
                effectiveTauHigh = effTauHigh,
                effectiveBinaryTau = effBinaryTau,
                mlPrediction = null,
                topFeatures = emptyList(),
                piiScan = emptyPii,
                costEstimate = cost,
                routerLatencyMs = elapsedMs,
                cascadeResult = null,
                localPrompt = null,
            )
            return UtilityRouteDecision(
                decision = decision,
                recommendedCloudMode = CloudExecutionMode.NONE,
                recommendWebSearch = false,
                bypassedByHardGate = true,
                utilityBreakdown = null,
            )
        }

        val piiScan = piiDetector.scan(query)
        val mlPred = classifier.predict(query, topK = topK)
        val estTokens = FeatureExtractor.estimateTokens(
            text = query,
            charsPerToken = policy.thresholds.charsPerTokenEstimate,
        )
        val sanitizedQuery = piiScan.redactedPrompt

        val secondaryReasons = ArrayList<ReasonCode>()
        val warnings = ArrayList<String>()

        // ------------------------------------------------------------------
        // L2: Privacy Guard (100% deterministic)
        // ------------------------------------------------------------------
        val hasTriggerPii = if (policy.privacy.pinOnHighRiskOnly) {
            piiScan.hasHighRisk
        } else {
            piiScan.hasPii
        }
        var needsOptInWarning = false

        if (hasTriggerPii) {
            if (mode == PrivacyMode.STRICT_LOCAL) {
                val cats = piiScan.categoriesDetected.joinToString(", ") { it.wireValue }
                val riskLabel = if (piiScan.hasHighRisk) "high-risk PII" else "PII"
                if (ctx.localEngine.isLoaded) {
                    val decision = buildDecision(
                        startNs = startNs,
                        target = RoutingTarget.LOCAL,
                        primaryReason = ReasonCode.PRIVACY_PII_FORCED_LOCAL,
                        secondaryReasons = secondaryReasons,
                        warnings = warnings,
                        explanation = "Detected $riskLabel ($cats) under strict_local mode; " +
                            "hard-pinned to on-device inference.",
                        policyLevel = PolicyLevel.L2_PRIVACY_GUARD,
                        privacyMode = mode,
                        cloudAllowed = false,
                        outboundQuery = null,
                        sanitizedQuery = sanitizedQuery,
                        localPrompt = query,
                        estimatedInputTokens = estTokens,
                        effTauLow = effTauLow,
                        effTauHigh = effTauHigh,
                        effBinaryTau = effBinaryTau,
                        mlPred = mlPred,
                        piiScan = piiScan,
                        requestId = requestId,
                        costOverride = null,
                        cloudModelId = cloudModelId,
                        searchProviderId = searchProviderId,
                    )
                    return UtilityRouteDecision(
                        decision = decision,
                        recommendedCloudMode = CloudExecutionMode.NONE,
                        recommendWebSearch = false,
                        bypassedByHardGate = true,
                        utilityBreakdown = null,
                    )
                }
                val decision = buildDecision(
                    startNs = startNs,
                    target = RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL,
                    primaryReason = ReasonCode.BLOCKED_PRIVACY_NO_LOCAL,
                    secondaryReasons = secondaryReasons,
                    warnings = warnings,
                    explanation = "Detected $riskLabel ($cats) under strict_local mode, " +
                        "but no local LLM engine is loaded; blocked to prevent cloud PII leak.",
                    policyLevel = PolicyLevel.L2_PRIVACY_GUARD,
                    privacyMode = mode,
                    cloudAllowed = false,
                    outboundQuery = null,
                    sanitizedQuery = sanitizedQuery,
                    localPrompt = null,
                    estimatedInputTokens = estTokens,
                    effTauLow = effTauLow,
                    effTauHigh = effTauHigh,
                    effBinaryTau = effBinaryTau,
                    mlPred = mlPred,
                    piiScan = piiScan,
                    requestId = requestId,
                    costOverride = null,
                    cloudModelId = cloudModelId,
                    searchProviderId = searchProviderId,
                )
                return UtilityRouteDecision(
                    decision = decision,
                    recommendedCloudMode = CloudExecutionMode.NONE,
                    recommendWebSearch = false,
                    bypassedByHardGate = true,
                    utilityBreakdown = null,
                )
            }
            if (mode == PrivacyMode.ALLOW_CLOUD) {
                needsOptInWarning = true
            }
        }

        // ------------------------------------------------------------------
        // L3: Offline / Captive-Portal Guard (100% deterministic)
        // ------------------------------------------------------------------
        val t = policy.thresholds
        val net = ctx.network
        if (!net.isConnected || !net.isValidated) {
            if (ctx.localEngine.isLoaded) {
                if (mlPred.pCloud >= effBinaryTau) {
                    warnings.add(ReasonCode.STALE_OR_LIMITED_OFFLINE.wireValue)
                    secondaryReasons.add(ReasonCode.STALE_OR_LIMITED_OFFLINE)
                }
                val netState = if (!net.isConnected) "offline" else "behind an unvalidated captive portal"
                val decision = buildDecision(
                    startNs = startNs,
                    target = RoutingTarget.LOCAL,
                    primaryReason = ReasonCode.OFFLINE_FORCED_LOCAL,
                    secondaryReasons = secondaryReasons,
                    warnings = warnings,
                    explanation = String.format(
                        Locale.ROOT,
                        "Device is %s; forced to on-device inference (p_cloud=%.3f).",
                        netState,
                        mlPred.pCloud,
                    ),
                    policyLevel = PolicyLevel.L3_CONNECTIVITY_GUARD,
                    privacyMode = mode,
                    cloudAllowed = false,
                    outboundQuery = null,
                    sanitizedQuery = sanitizedQuery,
                    localPrompt = query,
                    estimatedInputTokens = estTokens,
                    effTauLow = effTauLow,
                    effTauHigh = effTauHigh,
                    effBinaryTau = effBinaryTau,
                    mlPred = mlPred,
                    piiScan = piiScan,
                    requestId = requestId,
                    costOverride = null,
                    cloudModelId = cloudModelId,
                    searchProviderId = searchProviderId,
                )
                return UtilityRouteDecision(
                    decision = decision,
                    recommendedCloudMode = CloudExecutionMode.NONE,
                    recommendWebSearch = false,
                    bypassedByHardGate = true,
                    utilityBreakdown = null,
                )
            }
            val decision = buildDecision(
                startNs = startNs,
                target = RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL,
                primaryReason = ReasonCode.UNAVAILABLE_OFFLINE_NO_LOCAL,
                secondaryReasons = secondaryReasons,
                warnings = warnings,
                explanation = "Device has no validated internet connectivity and no local LLM engine is loaded.",
                policyLevel = PolicyLevel.L3_CONNECTIVITY_GUARD,
                privacyMode = mode,
                cloudAllowed = false,
                outboundQuery = null,
                sanitizedQuery = sanitizedQuery,
                localPrompt = null,
                estimatedInputTokens = estTokens,
                effTauLow = effTauLow,
                effTauHigh = effTauHigh,
                effBinaryTau = effBinaryTau,
                mlPred = mlPred,
                piiScan = piiScan,
                requestId = requestId,
                costOverride = null,
                cloudModelId = cloudModelId,
                searchProviderId = searchProviderId,
            )
            return UtilityRouteDecision(
                decision = decision,
                recommendedCloudMode = CloudExecutionMode.NONE,
                recommendWebSearch = false,
                bypassedByHardGate = true,
                utilityBreakdown = null,
            )
        }

        // Precompute cloud costs for both CLOUD_WEB_RESEARCH and CLOUD_DIRECT_LLM
        val resolvedModel = cloudModelId?.takeIf { it.isNotEmpty() && it in costEstimator.pricing.llmModels }
            ?: costEstimator.pricing.defaultCloudModel
        val resolvedSearch = searchProviderId?.takeIf { it.isNotEmpty() }
            ?: costEstimator.pricing.defaultSearchProvider
        val assumptions = costEstimator.pricing.preflightAssumptions
        val cloudWebIn = maxOf(0, estTokens) + assumptions.assumedCloudContextOverheadTokens
        val cloudWebCost = costEstimator.computeLlmCostUsd(
            modelId = resolvedModel,
            promptTokens = cloudWebIn,
            completionTokens = assumptions.assumedCloudOutputTokens,
        ) + costEstimator.computeSearchCostUsd(
            providerId = resolvedSearch,
            numQueries = assumptions.assumedCloudSearchQueries,
        )
        val cloudDirectIn = maxOf(0, estTokens) + cfg.directLlmContextOverheadTokens
        val cloudDirectCost = costEstimator.computeLlmCostUsd(
            modelId = resolvedModel,
            promptTokens = cloudDirectIn,
            completionTokens = cfg.directLlmOutputTokens,
        )

        // ------------------------------------------------------------------
        // L4/L5: Hard Unrunnable Ceilings (100% deterministic, never traded off)
        // ------------------------------------------------------------------
        val effThermal = ctx.thermal.resolvedEffectiveStatus(
            light = t.thermalHeadroomLight,
            moderate = t.thermalHeadroomModerate,
            severe = t.thermalHeadroomSevere,
        )
        var hardOffloadReason: ReasonCode? = null
        var hardOffloadLevel = PolicyLevel.L4_DEVICE_HEALTH_GUARD
        var hardOffloadExplanation = ""

        if (!ctx.localEngine.isLoaded) {
            hardOffloadReason = ReasonCode.LOCAL_ENGINE_UNAVAILABLE
            hardOffloadExplanation = "Local on-device LLM engine is not loaded; routing to cloud backend."
        } else if (ctx.memory.lowMemory || ctx.memory.availMemMb < t.minFreeRamMb) {
            hardOffloadReason = ReasonCode.LOW_MEMORY_OFFLOAD_CLOUD
            hardOffloadExplanation = "Available RAM (${ctx.memory.availMemMb} MB, low_memory=${ctx.memory.lowMemory}) " +
                "below ${t.minFreeRamMb} MB threshold; offloading to cloud."
        } else if (effThermal.severity >= t.thermalSevereMinStatus.severity) {
            hardOffloadReason = ReasonCode.THERMAL_SEVERE_OFFLOAD_CLOUD
            hardOffloadExplanation = "Device effective thermal status is ${effThermal.wireValue} " +
                "(>= ${t.thermalSevereMinStatus.wireValue}); offloading to cloud to avoid severe throttling."
        } else if (estTokens > t.maxLocalInputTokens) {
            hardOffloadReason = ReasonCode.PROMPT_TOO_LONG_FOR_LOCAL
            hardOffloadLevel = PolicyLevel.L5_CONTEXT_WINDOW_GUARD
            hardOffloadExplanation = "Estimated prompt length ($estTokens tokens) exceeds on-device limit " +
                "(${t.maxLocalInputTokens} tokens); routing to cloud."
        }

        if (hardOffloadReason != null) {
            val outboundQuery = finalizeOutboundQuery(
                query = query,
                sanitizedQuery = sanitizedQuery,
                target = RoutingTarget.CLOUD,
                mode = mode,
                piiScan = piiScan,
                needsOptInWarning = needsOptInWarning,
                secondaryReasons = secondaryReasons,
                warnings = warnings,
            )
            val isLocalIntentHard = (
                mlPred.predictedClass == IntentClass.LOCAL_TRANSFORM ||
                    mlPred.predictedClass == IntentClass.LOCAL_SIMPLE_QA
                ) && mlPred.pCloud < 0.50
            val hardCloudMode = if (isLocalIntentHard) {
                CloudExecutionMode.CLOUD_DIRECT_LLM
            } else {
                CloudExecutionMode.CLOUD_WEB_RESEARCH
            }
            val hardCostUsd = if (hardCloudMode == CloudExecutionMode.CLOUD_DIRECT_LLM) {
                cloudDirectCost
            } else {
                cloudWebCost
            }
            val decision = buildDecision(
                startNs = startNs,
                target = RoutingTarget.CLOUD,
                primaryReason = hardOffloadReason,
                secondaryReasons = secondaryReasons,
                warnings = warnings,
                explanation = hardOffloadExplanation,
                policyLevel = hardOffloadLevel,
                privacyMode = mode,
                cloudAllowed = true,
                outboundQuery = outboundQuery,
                sanitizedQuery = sanitizedQuery,
                localPrompt = null,
                estimatedInputTokens = estTokens,
                effTauLow = effTauLow,
                effTauHigh = effTauHigh,
                effBinaryTau = effBinaryTau,
                mlPred = mlPred,
                piiScan = piiScan,
                requestId = requestId,
                costOverride = CostEstimate(
                    localEstimatedCostUsd = 0.0,
                    cloudEstimatedCostUsd = hardCostUsd,
                    expectedCostUsd = hardCostUsd,
                    pricingModelId = resolvedModel,
                ),
                cloudModelId = cloudModelId,
                searchProviderId = searchProviderId,
            )
            return UtilityRouteDecision(
                decision = decision,
                recommendedCloudMode = hardCloudMode,
                recommendWebSearch = hardCloudMode == CloudExecutionMode.CLOUD_WEB_RESEARCH,
                bypassedByHardGate = true,
                utilityBreakdown = null,
            )
        }

        // ------------------------------------------------------------------
        // Feasible Prompt: Expected-Utility Bayes Decision Rule (F23)
        // ------------------------------------------------------------------
        val p0 = mlPred.classProbabilities[IntentClass.LOCAL_TRANSFORM.wireValue] ?: 0.0
        val p1 = mlPred.classProbabilities[IntentClass.LOCAL_SIMPLE_QA.wireValue] ?: 0.0
        val p2 = mlPred.classProbabilities[IntentClass.CLOUD_FRESHNESS.wireValue] ?: 0.0
        val p3 = mlPred.classProbabilities[IntentClass.CLOUD_COMPLEX_RESEARCH.wireValue] ?: 0.0
        val probs = doubleArrayOf(p0, p1, p2, p3)

        if (net.downstreamKbps != null &&
            net.downstreamKbps in 1..t.poorNetworkMaxKbps &&
            p2 < t.poorNetworkFreshnessOverride
        ) {
            secondaryReasons.add(ReasonCode.POOR_NETWORK_LOCAL_BIAS)
        }

        // 1. 3-tier cloud execution mode eligibility for direct cloud leg
        val isLocalIntent = (
            mlPred.predictedClass == IntentClass.LOCAL_TRANSFORM ||
                mlPred.predictedClass == IntentClass.LOCAL_SIMPLE_QA
            ) && mlPred.pCloud < 0.50
        val directCloudUsesWebSearch = !isLocalIntent
        val qCloudVec = if (directCloudUsesWebSearch) cfg.qCloud else cfg.qCloudDirect

        // 2. Exact Law-of-Total-Expectation quality expectations
        var qLocal = 0.0
        var qCascade = 0.0
        var qCloud = 0.0
        var rhoBar = 0.0
        for (c in 0 until 4) {
            val qLC = cfg.qLocalForClass(c)
            val qCasC = cfg.qCascadeForClass(c)
            qLocal += probs[c] * qLC
            qCascade += probs[c] * qCasC
            qCloud += probs[c] * qCloudVec[c]
            rhoBar += probs[c] * cfg.cascadeTriggerRate[c]
        }

        // 3. Expected USD costs
        val costLocal = 0.0
        val costCloud = if (directCloudUsesWebSearch) cloudWebCost else cloudDirectCost
        val costCascade = rhoBar * cloudWebCost

        // 4. Expected latencies (local backend, downstream_kbps, early_abort_alpha)
        val alpha = if (earlyAbortEnabled) cfg.earlyAbortAlpha else 1.0
        val backendUpper = ctx.localEngine.backend.trim().uppercase(Locale.ROOT).ifEmpty { "CPU" }
        val baseLocalMs: Double
        val prefillTps: Double
        val decodeTps: Double
        val backendStressMult: Double
        when (backendUpper) {
            "NPU" -> {
                baseLocalMs = 22.0
                prefillTps = 700.0
                decodeTps = 60.0
                backendStressMult = 0.90
            }
            "GPU" -> {
                baseLocalMs = 28.0
                prefillTps = 550.0
                decodeTps = 48.0
                backendStressMult = 1.0
            }
            else -> {
                baseLocalMs = 45.0
                prefillTps = 135.0
                decodeTps = 11.5
                backendStressMult = 1.25
            }
        }

        val expLocalOut = probs[0] * 75.0 + probs[1] * 90.0 + probs[2] * 100.0 + probs[3] * 120.0
        val latLocalMs = baseLocalMs +
            ((estTokens.toDouble() + 64.0) / prefillTps) * 1000.0 +
            (expLocalOut / decodeTps) * 1000.0

        val netExtraMs: Double
        val sNet: Double
        if (net.downstreamKbps != null && net.downstreamKbps > 0) {
            netExtraMs = if (net.downstreamKbps >= 2000) {
                0.0
            } else {
                (200_000.0 / net.downstreamKbps.toDouble() - 100.0).coerceIn(0.0, 2500.0)
            }
            sNet = minOf(1.0, netExtraMs / 1500.0)
        } else {
            netExtraMs = 0.0
            sNet = 0.0
        }

        val expCloudWebOut = probs[0] * 110.0 + probs[1] * 145.0 + probs[2] * 240.0 + probs[3] * 360.0
        val latCloudWebMs = 95.0 +
            netExtraMs +
            18.0 +
            480.0 +
            390.0 +
            340.0 +
            (expCloudWebOut / 95.0) * 1000.0
        val expCloudDirectOut = probs[0] * 110.0 + probs[1] * 145.0 + probs[2] * 180.0 + probs[3] * 220.0
        val latCloudDirectMs = 95.0 + netExtraMs + 340.0 + (expCloudDirectOut / 95.0) * 1000.0
        val latCloudMs = if (directCloudUsesWebSearch) latCloudWebMs else latCloudDirectMs
        val latCascadeMs = (1.0 - rhoBar) * latLocalMs + rhoBar * (alpha * latLocalMs + latCloudWebMs)

        // 5. Smooth continuous device-stress penalties using ALL live DeviceContext signals
        val batt = ctx.battery
        val sBattLevel = if (batt.isCharging || batt.levelPct < 0) {
            0.0
        } else {
            ((35.0 - batt.levelPct.toDouble()) / 25.0).coerceIn(0.0, 1.0)
        }
        val sBatt = if (batt.powerSaveMode) maxOf(sBattLevel, 0.75) else sBattLevel

        val sBattTemp = if (batt.temperatureC != null && batt.temperatureC.isFinite()) {
            ((batt.temperatureC - 36.0) / 10.0).coerceIn(0.0, 1.0)
        } else {
            0.0
        }

        val hr = ctx.thermal.headroom
        val sHeadroom = if (hr != null && hr.isFinite() && hr > 0.0) {
            ((hr - 0.70) / 0.30).coerceIn(0.0, 1.0)
        } else {
            0.0
        }
        val sDiscrete = thermalDiscreteStress(effThermal)
        val sTherm = (maxOf(sHeadroom, sDiscrete) + 0.25 * sBattTemp).coerceIn(0.0, 1.0)

        val kTok = minOf(1.5, 0.5 + estTokens.toDouble() / 256.0)
        val eDevLocal = (0.55 * sBatt + 0.65 * sTherm) * kTok * backendStressMult
        val eDevCloud = (if (net.isMetered) 0.14 else 0.0) + 0.40 * sNet
        val eDevCascade = ((1.0 - rhoBar) + rhoBar * alpha) * eDevLocal + rhoBar * eDevCloud

        // 6. Action utilities
        val refCost = cfg.referenceCloudCostUsd
        val refLat = cfg.referenceLatencyMs
        val basePen = cfg.cloudBasePenalty

        val uLocal = qLocal -
            lamCost * (costLocal / refCost) -
            lamLat * (latLocalMs / refLat) -
            lamDev * eDevLocal
        val scoreLocal = ActionUtilityScore(
            action = RoutingTarget.LOCAL,
            expectedQuality = qLocal,
            expectedCostUsd = costLocal,
            expectedLatencyMs = latLocalMs,
            deviceStress = eDevLocal,
            cloudBasePenalty = 0.0,
            cascadeTransitionPenalty = 0.0,
            totalUtility = uLocal,
        )

        val uCascade = qCascade -
            lamCost * (costCascade / refCost) -
            lamLat * (latCascadeMs / refLat) -
            lamDev * eDevCascade -
            (rhoBar * basePen) -
            gammaCas
        val scoreCascade = ActionUtilityScore(
            action = RoutingTarget.LOCAL_THEN_CASCADE,
            expectedQuality = qCascade,
            expectedCostUsd = costCascade,
            expectedLatencyMs = latCascadeMs,
            deviceStress = eDevCascade,
            cloudBasePenalty = rhoBar * basePen,
            cascadeTransitionPenalty = gammaCas,
            totalUtility = uCascade,
        )

        val uCloud = qCloud -
            lamCost * (costCloud / refCost) -
            lamLat * (latCloudMs / refLat) -
            lamDev * eDevCloud -
            basePen
        val scoreCloud = ActionUtilityScore(
            action = RoutingTarget.CLOUD,
            expectedQuality = qCloud,
            expectedCostUsd = costCloud,
            expectedLatencyMs = latCloudMs,
            deviceStress = eDevCloud,
            cloudBasePenalty = basePen,
            cascadeTransitionPenalty = 0.0,
            totalUtility = uCloud,
        )

        // Deterministic tie-breaking strictly favors LOCAL > LOCAL_THEN_CASCADE > CLOUD
        val candidates = if (cascadeOn) {
            listOf(scoreLocal, scoreCascade, scoreCloud)
        } else {
            listOf(scoreLocal, scoreCloud)
        }
        var best = candidates[0]
        for (i in 1 until candidates.size) {
            if (candidates[i].totalUtility > best.totalUtility) {
                best = candidates[i]
            }
        }

        val target = best.action
        val policyLevel: PolicyLevel
        val primaryReason: ReasonCode
        val recommendedCloudMode: CloudExecutionMode
        val selectedCloudCost: Double
        val selectedExpectedCost: Double
        val explanation: String

        when (target) {
            RoutingTarget.LOCAL -> {
                policyLevel = PolicyLevel.L6_ML_DECISION
                primaryReason = if (p0 >= p1) ReasonCode.LOCAL_TRANSFORM else ReasonCode.LOCAL_SIMPLE_QA
                recommendedCloudMode = CloudExecutionMode.NONE
                selectedCloudCost = costCloud
                selectedExpectedCost = 0.0
                explanation = String.format(
                    Locale.ROOT,
                    "Expected-utility router (preset=%s) selected LOCAL (%s, U_local=%.4f, U_cloud=%.4f).",
                    activePreset.wireValue,
                    primaryReason.wireValue,
                    uLocal,
                    uCloud,
                )
            }
            RoutingTarget.LOCAL_THEN_CASCADE -> {
                policyLevel = PolicyLevel.L6_ML_DECISION
                primaryReason = ReasonCode.BORDERLINE_LOCAL_ATTEMPT_CASCADE
                recommendedCloudMode = CloudExecutionMode.CLOUD_WEB_RESEARCH
                selectedCloudCost = cloudWebCost
                selectedExpectedCost = costCascade
                explanation = String.format(
                    Locale.ROOT,
                    "Expected-utility router (preset=%s) selected LOCAL_THEN_CASCADE (U_cascade=%.4f, U_local=%.4f, U_cloud=%.4f, rho=%.3f, alpha=%.2f).",
                    activePreset.wireValue,
                    uCascade,
                    uLocal,
                    uCloud,
                    rhoBar,
                    alpha,
                )
            }
            else -> {
                if (isLocalIntent) {
                    if (sTherm > 0.0 || sBatt > 0.0) {
                        policyLevel = PolicyLevel.L4_DEVICE_HEALTH_GUARD
                        primaryReason = if (sTherm >= sBatt) {
                            ReasonCode.THERMAL_MODERATE_OFFLOAD_CLOUD
                        } else {
                            ReasonCode.LOW_BATTERY_OFFLOAD_CLOUD
                        }
                    } else {
                        // Local-intent query offloaded to direct cloud LLM by utility/latency
                        // (e.g., slow CPU backend or custom lambdaLatency); emit truthful local-intent
                        // reason code within immutable v1 ReasonCode enum (NEVER CLOUD_FRESHNESS/RESEARCH).
                        policyLevel = PolicyLevel.L6_ML_DECISION
                        primaryReason = if (p0 >= p1) {
                            ReasonCode.LOCAL_TRANSFORM
                        } else {
                            ReasonCode.LOCAL_SIMPLE_QA
                        }
                    }
                } else {
                    policyLevel = PolicyLevel.L6_ML_DECISION
                    primaryReason = if (p2 >= p3) {
                        ReasonCode.CLOUD_FRESHNESS_NEEDED
                    } else {
                        ReasonCode.CLOUD_COMPLEX_RESEARCH
                    }
                }
                recommendedCloudMode = if (directCloudUsesWebSearch) {
                    CloudExecutionMode.CLOUD_WEB_RESEARCH
                } else {
                    CloudExecutionMode.CLOUD_DIRECT_LLM
                }
                selectedCloudCost = costCloud
                selectedExpectedCost = costCloud
                explanation = if (isLocalIntent && sTherm == 0.0 && sBatt == 0.0) {
                    String.format(
                        Locale.ROOT,
                        "Expected-utility router (preset=%s) selected CLOUD (%s, utility/latency direct-LLM offload of %s, U_cloud=%.4f, U_local=%.4f).",
                        activePreset.wireValue,
                        recommendedCloudMode.wireValue,
                        primaryReason.wireValue,
                        uCloud,
                        uLocal,
                    )
                } else {
                    String.format(
                        Locale.ROOT,
                        "Expected-utility router (preset=%s) selected CLOUD (%s, %s, U_cloud=%.4f, U_local=%.4f).",
                        activePreset.wireValue,
                        recommendedCloudMode.wireValue,
                        primaryReason.wireValue,
                        uCloud,
                        uLocal,
                    )
                }
            }
        }

        val localPrompt = if (target == RoutingTarget.LOCAL || target == RoutingTarget.LOCAL_THEN_CASCADE) {
            query
        } else {
            null
        }
        val outboundQuery = finalizeOutboundQuery(
            query = query,
            sanitizedQuery = sanitizedQuery,
            target = target,
            mode = mode,
            piiScan = piiScan,
            needsOptInWarning = needsOptInWarning,
            secondaryReasons = secondaryReasons,
            warnings = warnings,
        )

        val decision = buildDecision(
            startNs = startNs,
            target = target,
            primaryReason = primaryReason,
            secondaryReasons = secondaryReasons,
            warnings = warnings,
            explanation = explanation,
            policyLevel = policyLevel,
            privacyMode = mode,
            cloudAllowed = true,
            outboundQuery = outboundQuery,
            sanitizedQuery = sanitizedQuery,
            localPrompt = localPrompt,
            estimatedInputTokens = estTokens,
            effTauLow = effTauLow,
            effTauHigh = effTauHigh,
            effBinaryTau = effBinaryTau,
            mlPred = mlPred,
            piiScan = piiScan,
            requestId = requestId,
            costOverride = CostEstimate(
                localEstimatedCostUsd = 0.0,
                cloudEstimatedCostUsd = selectedCloudCost,
                expectedCostUsd = selectedExpectedCost,
                pricingModelId = resolvedModel,
            ),
            cloudModelId = cloudModelId,
            searchProviderId = searchProviderId,
        )
        val breakdown = ExpectedUtilityBreakdown(
            preset = activePreset,
            lambdaCost = lamCost,
            lambdaLatency = lamLat,
            lambdaDevice = lamDev,
            gammaCascade = gammaCas,
            earlyAbortEnabled = earlyAbortEnabled,
            earlyAbortAlpha = alpha,
            cascadeProbability = rhoBar,
            localDeviceStress = eDevLocal,
            cloudDeviceStress = eDevCloud,
            directCloudUsesWebSearch = directCloudUsesWebSearch,
            selectedAction = target,
            actionScores = candidates,
        )
        return UtilityRouteDecision(
            decision = decision,
            recommendedCloudMode = recommendedCloudMode,
            recommendWebSearch = recommendedCloudMode == CloudExecutionMode.CLOUD_WEB_RESEARCH,
            bypassedByHardGate = false,
            utilityBreakdown = breakdown,
        )
    }

    private fun finalizeOutboundQuery(
        query: String,
        sanitizedQuery: String,
        target: RoutingTarget,
        mode: PrivacyMode,
        piiScan: PiiScanResult,
        needsOptInWarning: Boolean,
        secondaryReasons: MutableList<ReasonCode>,
        warnings: MutableList<String>,
    ): String? {
        if (target == RoutingTarget.CLOUD || target == RoutingTarget.LOCAL_THEN_CASCADE) {
            val outbound = if ((mode == PrivacyMode.REDACT_THEN_CLOUD || mode == PrivacyMode.STRICT_LOCAL) && piiScan.hasPii) {
                secondaryReasons.add(ReasonCode.PRIVACY_PII_REDACTED)
                sanitizedQuery
            } else {
                query
            }
            if (needsOptInWarning) {
                warnings.add(ReasonCode.PII_SENT_BY_USER_OPT_IN.wireValue)
                secondaryReasons.add(ReasonCode.PII_SENT_BY_USER_OPT_IN)
            }
            return outbound
        }
        return null
    }

    private fun buildDecision(
        startNs: Long,
        target: RoutingTarget,
        primaryReason: ReasonCode,
        secondaryReasons: List<ReasonCode>,
        warnings: List<String>,
        explanation: String,
        policyLevel: PolicyLevel,
        privacyMode: PrivacyMode,
        cloudAllowed: Boolean,
        outboundQuery: String?,
        sanitizedQuery: String?,
        localPrompt: String?,
        estimatedInputTokens: Int,
        effTauLow: Double,
        effTauHigh: Double,
        effBinaryTau: Double,
        mlPred: MlPrediction,
        piiScan: PiiScanResult,
        requestId: String?,
        costOverride: CostEstimate?,
        cloudModelId: String?,
        searchProviderId: String?,
    ): RouteDecision {
        val cost = costOverride ?: costEstimator.estimateForDecision(
            target = target,
            estimatedInputTokens = estimatedInputTokens,
            pCloud = mlPred.pCloud,
            cloudModelId = cloudModelId,
            searchProviderId = searchProviderId,
        )
        val elapsedMs = (System.nanoTime() - startNs) / 1_000_000.0
        return RouteDecision(
            requestId = requestId,
            target = target,
            primaryReason = primaryReason,
            reasonCodes = dedupReasons(primaryReason, secondaryReasons),
            warnings = warnings.toList(),
            explanation = explanation,
            policyLevelTriggered = policyLevel,
            privacyMode = privacyMode,
            cloudAllowed = cloudAllowed,
            outboundQuery = outboundQuery,
            sanitizedQuery = sanitizedQuery,
            estimatedInputTokens = estimatedInputTokens,
            effectiveTauLow = effTauLow,
            effectiveTauHigh = effTauHigh,
            effectiveBinaryTau = effBinaryTau,
            mlPrediction = mlPred,
            topFeatures = mlPred.topFeatures,
            piiScan = piiScan,
            costEstimate = cost,
            routerLatencyMs = elapsedMs,
            cascadeResult = null,
            localPrompt = localPrompt,
        )
    }

    companion object {
        private val DEFAULT_MODEL_THRESHOLDS = ModelThresholds(
            tauLow = 0.38,
            tauHigh = 0.62,
            defaultBinaryTau = 0.50,
        )

        private fun thermalDiscreteStress(status: ThermalStatus): Double = when (status) {
            ThermalStatus.UNKNOWN, ThermalStatus.NONE -> 0.0
            ThermalStatus.LIGHT -> 0.50
            ThermalStatus.MODERATE -> 0.85
            ThermalStatus.SEVERE, ThermalStatus.CRITICAL, ThermalStatus.EMERGENCY, ThermalStatus.SHUTDOWN -> 1.0
        }

        private fun validateNonNeg(value: Double, name: String): Double {
            if (!value.isFinite() || value < 0.0) {
                throw IllegalArgumentException("$name must be a finite number >= 0.0, got $value")
            }
            return value
        }

        private fun dedupReasons(primary: ReasonCode, extras: List<ReasonCode>): List<ReasonCode> {
            val ordered = ArrayList<ReasonCode>(1 + extras.size)
            val seen = LinkedHashSet<ReasonCode>()
            ordered.add(primary)
            seen.add(primary)
            for (code in extras) {
                if (seen.add(code)) {
                    ordered.add(code)
                }
            }
            return ordered
        }
    }
}
