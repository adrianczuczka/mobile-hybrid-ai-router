package com.hybridai.router.core

import java.util.Locale

class RoutingPolicyEngine(
    val classifier: MlRouterClassifier,
    val piiDetector: PiiDetector,
    val policy: PolicyDefaultsArtifact,
    val costEstimator: CostLatencyEstimator,
) {

    fun route(
        query: String,
        privacyMode: PrivacyMode? = null,
        deviceContext: DeviceContext? = null,
        enableCascade: Boolean? = null,
        requestId: String? = null,
        topK: Int = 8,
        tauLowOverride: Double? = null,
        tauHighOverride: Double? = null,
        binaryTauOverride: Double? = null,
    ): RouteDecision {
        val startNs = System.nanoTime()

        val mode = privacyMode ?: policy.privacy.defaultMode
        val ctx = deviceContext ?: DeviceContext.defaultHealthy()
        val cascadeOn = enableCascade ?: policy.cascade.enabledByDefault

        val modelThresholds = classifier.model.thresholds
        var effTauLow = if (tauLowOverride == null) {
            modelThresholds.tauLow
        } else {
            validateTauOverride(tauLowOverride, "tauLowOverride")
        }
        var effTauHigh = if (tauHighOverride == null) {
            modelThresholds.tauHigh
        } else {
            validateTauOverride(tauHighOverride, "tauHighOverride")
        }
        var effBinaryTau = if (binaryTauOverride == null) {
            modelThresholds.defaultBinaryTau
        } else {
            validateTauOverride(binaryTauOverride, "binaryTauOverride")
        }

        if (effTauLow > effTauHigh) {
            throw IllegalArgumentException(
                "Effective tau_low ($effTauLow) must be <= tau_high ($effTauHigh).",
            )
        }
        if (cascadeOn) {
            if (binaryTauOverride != null && (effBinaryTau < effTauLow || effBinaryTau > effTauHigh)) {
                throw IllegalArgumentException(
                    "When cascade is enabled, effective binary_tau ($effBinaryTau) must lie " +
                        "within [tau_low=$effTauLow, tau_high=$effTauHigh].",
                )
            }
            if (binaryTauOverride == null) {
                effBinaryTau = effBinaryTau.coerceIn(effTauLow, effTauHigh)
            }
        }

        // ------------------------------------------------------------------
        // L1: Input Validation
        // ------------------------------------------------------------------
        if (FeatureExtractor.trimPortable(query).isEmpty()) {
            val emptyPii = PiiScanResult.empty("")
            val cost = costEstimator.estimateForDecision(
                target = RoutingTarget.REJECTED_INVALID_INPUT,
                estimatedInputTokens = 0,
                pCloud = 0.0,
            )
            val elapsedMs = (System.nanoTime() - startNs) / 1_000_000.0
            return RouteDecision(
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
        }

        // Always execute on-device PII scan and ML classifier locally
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
        // L2: Privacy Guard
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
                    return buildDecision(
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
                    )
                }
                return buildDecision(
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
                )
            }
            if (mode == PrivacyMode.ALLOW_CLOUD) {
                needsOptInWarning = true
            }
        }

        // ------------------------------------------------------------------
        // L3: Connectivity Guard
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
                return buildDecision(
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
                )
            }
            return buildDecision(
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
            )
        }

        val pFreshness = mlPred.classProbabilities[IntentClass.CLOUD_FRESHNESS.wireValue] ?: 0.0
        if (net.downstreamKbps != null &&
            net.downstreamKbps in 1..t.poorNetworkMaxKbps &&
            pFreshness < t.poorNetworkFreshnessOverride
        ) {
            val boost = t.poorNetworkThresholdBoost
            val cap = t.maxEffectiveThreshold
            effTauLow = maxOf(effTauLow, minOf(cap, effTauLow + boost))
            effTauHigh = maxOf(effTauHigh, minOf(cap, effTauHigh + boost))
            effBinaryTau = maxOf(effBinaryTau, minOf(cap, effBinaryTau + boost))
            secondaryReasons.add(ReasonCode.POOR_NETWORK_LOCAL_BIAS)
        }

        // ------------------------------------------------------------------
        // L4: Device Health / Resource Offload Guard (cloud permitted)
        // ------------------------------------------------------------------
        val target: RoutingTarget
        val primaryReason: ReasonCode
        val policyLevel: PolicyLevel
        val explanation: String

        val effThermal = ctx.thermal.resolvedEffectiveStatus(
            light = t.thermalHeadroomLight,
            moderate = t.thermalHeadroomModerate,
            severe = t.thermalHeadroomSevere,
        )
        val batt = ctx.battery
        val lowBatteryActive = ((!batt.isCharging) && (batt.levelPct in 0..t.lowBatteryPct)) || batt.powerSaveMode

        if (!ctx.localEngine.isLoaded) {
            target = RoutingTarget.CLOUD
            primaryReason = ReasonCode.LOCAL_ENGINE_UNAVAILABLE
            policyLevel = PolicyLevel.L4_DEVICE_HEALTH_GUARD
            explanation = "Local on-device LLM engine is not loaded; routing to cloud backend."
        } else if (ctx.memory.lowMemory || ctx.memory.availMemMb < t.minFreeRamMb) {
            target = RoutingTarget.CLOUD
            primaryReason = ReasonCode.LOW_MEMORY_OFFLOAD_CLOUD
            policyLevel = PolicyLevel.L4_DEVICE_HEALTH_GUARD
            explanation = "Available RAM (${ctx.memory.availMemMb} MB, low_memory=${ctx.memory.lowMemory}) " +
                "below ${t.minFreeRamMb} MB threshold; offloading to cloud."
        } else if (effThermal.severity >= t.thermalSevereMinStatus.severity) {
            target = RoutingTarget.CLOUD
            primaryReason = ReasonCode.THERMAL_SEVERE_OFFLOAD_CLOUD
            policyLevel = PolicyLevel.L4_DEVICE_HEALTH_GUARD
            explanation = "Device effective thermal status is ${effThermal.wireValue} " +
                "(>= ${t.thermalSevereMinStatus.wireValue}); offloading to cloud to avoid severe throttling."
        } else if (effThermal == ThermalStatus.MODERATE && mlPred.pCloud >= t.thermalModeratePCloud) {
            target = RoutingTarget.CLOUD
            primaryReason = ReasonCode.THERMAL_MODERATE_OFFLOAD_CLOUD
            policyLevel = PolicyLevel.L4_DEVICE_HEALTH_GUARD
            explanation = String.format(
                Locale.ROOT,
                "Device thermal status is MODERATE with p_cloud=%.3f >= %.2f; offloading to cloud.",
                mlPred.pCloud,
                t.thermalModeratePCloud,
            )
        } else if (lowBatteryActive && (mlPred.pCloud >= t.lowBatteryPCloud || estTokens > t.lowBatteryTokenThreshold)) {
            target = RoutingTarget.CLOUD
            primaryReason = ReasonCode.LOW_BATTERY_OFFLOAD_CLOUD
            policyLevel = PolicyLevel.L4_DEVICE_HEALTH_GUARD
            explanation = String.format(
                Locale.ROOT,
                "Low battery / power-save active (level=%d%%, power_save=%s) with p_cloud=%.3f, " +
                    "tokens=%d; offloading to cloud.",
                batt.levelPct,
                batt.powerSaveMode.toString(),
                mlPred.pCloud,
                estTokens,
            )
        } else if (estTokens > t.maxLocalInputTokens) {
            // ------------------------------------------------------------------
            // L5: Context Window Guard
            // ------------------------------------------------------------------
            target = RoutingTarget.CLOUD
            primaryReason = ReasonCode.PROMPT_TOO_LONG_FOR_LOCAL
            policyLevel = PolicyLevel.L5_CONTEXT_WINDOW_GUARD
            explanation = "Estimated prompt length ($estTokens tokens) exceeds on-device limit " +
                "(${t.maxLocalInputTokens} tokens); routing to cloud."
        } else {
            // ------------------------------------------------------------------
            // L6: Calibrated ML Decision + Cascading Band
            // ------------------------------------------------------------------
            policyLevel = PolicyLevel.L6_ML_DECISION
            val pCloud = mlPred.pCloud
            val p0 = mlPred.classProbabilities[IntentClass.LOCAL_TRANSFORM.wireValue] ?: 0.0
            val p1 = mlPred.classProbabilities[IntentClass.LOCAL_SIMPLE_QA.wireValue] ?: 0.0
            val p2 = mlPred.classProbabilities[IntentClass.CLOUD_FRESHNESS.wireValue] ?: 0.0
            val p3 = mlPred.classProbabilities[IntentClass.CLOUD_COMPLEX_RESEARCH.wireValue] ?: 0.0

            if (!cascadeOn) {
                if (pCloud >= effBinaryTau) {
                    target = RoutingTarget.CLOUD
                    primaryReason = if (p2 >= p3) ReasonCode.CLOUD_FRESHNESS_NEEDED else ReasonCode.CLOUD_COMPLEX_RESEARCH
                    explanation = String.format(
                        Locale.ROOT,
                        "Calibrated ML router (cascade disabled) selected CLOUD (%s, p_cloud=%.3f >= tau=%.2f).",
                        primaryReason.wireValue,
                        pCloud,
                        effBinaryTau,
                    )
                } else {
                    target = RoutingTarget.LOCAL
                    primaryReason = if (p0 >= p1) ReasonCode.LOCAL_TRANSFORM else ReasonCode.LOCAL_SIMPLE_QA
                    explanation = String.format(
                        Locale.ROOT,
                        "Calibrated ML router (cascade disabled) selected LOCAL (%s, p_cloud=%.3f < tau=%.2f).",
                        primaryReason.wireValue,
                        pCloud,
                        effBinaryTau,
                    )
                }
            } else if (pCloud >= effTauHigh) {
                target = RoutingTarget.CLOUD
                primaryReason = if (p2 >= p3) ReasonCode.CLOUD_FRESHNESS_NEEDED else ReasonCode.CLOUD_COMPLEX_RESEARCH
                explanation = String.format(
                    Locale.ROOT,
                    "Calibrated ML router selected CLOUD (%s, p_cloud=%.3f >= tau_high=%.2f).",
                    primaryReason.wireValue,
                    pCloud,
                    effTauHigh,
                )
            } else if (pCloud <= effTauLow) {
                target = RoutingTarget.LOCAL
                primaryReason = if (p0 >= p1) ReasonCode.LOCAL_TRANSFORM else ReasonCode.LOCAL_SIMPLE_QA
                explanation = String.format(
                    Locale.ROOT,
                    "Calibrated ML router selected LOCAL (%s, p_cloud=%.3f <= tau_low=%.2f).",
                    primaryReason.wireValue,
                    pCloud,
                    effTauLow,
                )
            } else {
                target = RoutingTarget.LOCAL_THEN_CASCADE
                primaryReason = ReasonCode.BORDERLINE_LOCAL_ATTEMPT_CASCADE
                explanation = String.format(
                    Locale.ROOT,
                    "Borderline ML confidence (p_cloud=%.3f in (%.2f, %.2f)); attempting local first with L7 cascade.",
                    pCloud,
                    effTauLow,
                    effTauHigh,
                )
            }
        }

        // Cloud-safe outbound_query finalization
        val localPrompt = if (target == RoutingTarget.LOCAL || target == RoutingTarget.LOCAL_THEN_CASCADE) {
            query
        } else {
            null
        }
        val outboundQuery: String? = if (target == RoutingTarget.CLOUD || target == RoutingTarget.LOCAL_THEN_CASCADE) {
            if ((mode == PrivacyMode.REDACT_THEN_CLOUD || mode == PrivacyMode.STRICT_LOCAL) && piiScan.hasPii) {
                secondaryReasons.add(ReasonCode.PRIVACY_PII_REDACTED)
                sanitizedQuery
            } else {
                query
            }.also {
                if (needsOptInWarning) {
                    warnings.add(ReasonCode.PII_SENT_BY_USER_OPT_IN.wireValue)
                    secondaryReasons.add(ReasonCode.PII_SENT_BY_USER_OPT_IN)
                }
            }
        } else {
            null
        }

        return buildDecision(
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
        )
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
    ): RouteDecision {
        val cost = costEstimator.estimateForDecision(
            target = target,
            estimatedInputTokens = estimatedInputTokens,
            pCloud = mlPred.pCloud,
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
        private fun dedupReasons(primary: ReasonCode, extras: List<ReasonCode>): List<ReasonCode> {
            val ordered = ArrayList<ReasonCode>(1 + extras.size)
            val seen = HashSet<ReasonCode>(1 + extras.size)
            ordered.add(primary)
            seen.add(primary)
            for (code in extras) {
                if (seen.add(code)) {
                    ordered.add(code)
                }
            }
            return ordered
        }

        private fun validateTauOverride(value: Double, name: String): Double {
            if (!value.isFinite() || value < 0.0 || value > 1.0) {
                throw IllegalArgumentException("$name must be a finite number in [0.0, 1.0], got $value")
            }
            return value
        }
    }
}
