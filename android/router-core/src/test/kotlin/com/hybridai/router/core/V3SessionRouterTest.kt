package com.hybridai.router.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import kotlin.math.abs

class V3SessionRouterTest {

    private fun locateGoldenV3File(): File {
        val candidates = listOf(
            File("../shared/conformance/golden_v3_session_routing.json"),
            File("shared/conformance/golden_v3_session_routing.json"),
            File("../../shared/conformance/golden_v3_session_routing.json"),
        )
        return candidates.firstOrNull { it.isFile }
            ?: error("Could not locate shared/conformance/golden_v3_session_routing.json")
    }

    private fun parseSessionState(obj: StrictJsonObject): ConversationSessionState {
        val lastTargetStr = (obj["last_route_target"] as? StrictJsonString)?.value
        val lastModelStr = (obj["last_cloud_model_id"] as? StrictJsonString)?.value
        val ageVal = (obj["seconds_since_last_cloud_turn"] as? StrictJsonNumber)?.doubleValue
        return ConversationSessionState(
            sessionId = (obj["session_id"] as StrictJsonString).value,
            turnIndex = (obj["turn_index"] as StrictJsonNumber).toExactIntOrNull()!!,
            lastRouteTarget = lastTargetStr?.let { RoutingTarget.fromWireValue(it) },
            lastCloudMode = CloudExecutionMode.fromWireValue((obj["last_cloud_mode"] as StrictJsonString).value),
            lastCloudModelId = lastModelStr,
            cachedCloudPrefixTokens = (obj["cached_cloud_prefix_tokens"] as StrictJsonNumber).toExactIntOrNull()!!,
            secondsSinceLastCloudTurn = ageVal,
            consecutiveCloudTurns = (obj["consecutive_cloud_turns"] as StrictJsonNumber).toExactIntOrNull()!!,
            consecutiveLocalTurns = (obj["consecutive_local_turns"] as StrictJsonNumber).toExactIntOrNull()!!,
            localModelWarm = (obj["local_model_warm"] as StrictJsonBoolean).value,
            cloudConnectionWarm = (obj["cloud_connection_warm"] as StrictJsonBoolean).value,
        )
    }

    private fun parseSessionConfig(obj: StrictJsonObject): SessionCachePolicyConfig =
        SessionCachePolicyConfig(
            cacheTtlSeconds = (obj["cache_ttl_seconds"] as StrictJsonNumber).doubleValue,
            cacheReadMultiplier = (obj["cache_read_multiplier"] as StrictJsonNumber).doubleValue,
            cacheWriteMultiplier = (obj["cache_write_multiplier"] as StrictJsonNumber).doubleValue,
            minCacheablePrefixTokens = (obj["min_cacheable_prefix_tokens"] as StrictJsonNumber).toExactIntOrNull()!!,
            estimatedTurnReplyTokens = (obj["estimated_turn_reply_tokens"] as StrictJsonNumber).toExactIntOrNull()!!,
            contextSwitchQualityPenalty = (obj["context_switch_quality_penalty"] as StrictJsonNumber).doubleValue,
            anaphoraFollowupQualityPenalty = (obj["anaphora_followup_quality_penalty"] as StrictJsonNumber).doubleValue,
            ttlExpiryBounceRiskWeight = (obj["ttl_expiry_bounce_risk_weight"] as StrictJsonNumber).doubleValue,
            maxSessionUtilityAdjustment = (obj["max_session_utility_adjustment"] as StrictJsonNumber).doubleValue,
            prewarmCloudPThreshold = (obj["prewarm_cloud_p_threshold"] as StrictJsonNumber).doubleValue,
            prewarmLocalPThreshold = (obj["prewarm_local_p_threshold"] as StrictJsonNumber).doubleValue,
            prewarmTtlRefreshMarginS = (obj["prewarm_ttl_refresh_margin_s"] as StrictJsonNumber).doubleValue,
        )

    private fun assertSessionStateMatches(
        actual: ConversationSessionState,
        exp: StrictJsonObject,
        tol: Double,
        label: String,
    ) {
        assertEquals("[$label] session_id", (exp["session_id"] as StrictJsonString).value, actual.sessionId)
        assertEquals("[$label] turn_index", (exp["turn_index"] as StrictJsonNumber).toExactIntOrNull()!!, actual.turnIndex)
        val expTarget = (exp["last_route_target"] as? StrictJsonString)?.value
        assertEquals("[$label] last_route_target", expTarget, actual.lastRouteTarget?.wireValue)
        assertEquals("[$label] last_cloud_mode", (exp["last_cloud_mode"] as StrictJsonString).value, actual.lastCloudMode.wireValue)
        val expModel = (exp["last_cloud_model_id"] as? StrictJsonString)?.value
        assertEquals("[$label] last_cloud_model_id", expModel, actual.lastCloudModelId)
        assertEquals(
            "[$label] cached_cloud_prefix_tokens",
            (exp["cached_cloud_prefix_tokens"] as StrictJsonNumber).toExactIntOrNull()!!,
            actual.cachedCloudPrefixTokens,
        )
        val expAge = (exp["seconds_since_last_cloud_turn"] as? StrictJsonNumber)?.doubleValue
        if (expAge == null) {
            assertNull("[$label] seconds_since_last_cloud_turn", actual.secondsSinceLastCloudTurn)
        } else {
            assertNotNull("[$label] seconds_since_last_cloud_turn", actual.secondsSinceLastCloudTurn)
            assertEquals(
                "[$label] seconds_since_last_cloud_turn",
                expAge,
                actual.secondsSinceLastCloudTurn!!,
                tol,
            )
        }
        assertEquals(
            "[$label] consecutive_cloud_turns",
            (exp["consecutive_cloud_turns"] as StrictJsonNumber).toExactIntOrNull()!!,
            actual.consecutiveCloudTurns,
        )
        assertEquals(
            "[$label] consecutive_local_turns",
            (exp["consecutive_local_turns"] as StrictJsonNumber).toExactIntOrNull()!!,
            actual.consecutiveLocalTurns,
        )
        assertEquals(
            "[$label] local_model_warm",
            (exp["local_model_warm"] as StrictJsonBoolean).value,
            actual.localModelWarm,
        )
        assertEquals(
            "[$label] cloud_connection_warm",
            (exp["cloud_connection_warm"] as StrictJsonBoolean).value,
            actual.cloudConnectionWarm,
        )
    }

    private fun assertDecisionMatches(
        actual: SessionRouteDecision,
        exp: StrictJsonObject,
        tol: Double,
        label: String,
    ): Double {
        // Wrapped v1 RouteDecision must preserve exact 21 wire keys
        val parsedDecisionJson = StrictJsonParser.parse(actual.baseUtilityDecision.decision.toJson()) as StrictJsonObject
        assertEquals("[$label] RouteDecision must preserve 21 v1 keys", 21, parsedDecisionJson.entries.size)

        assertEquals("[$label] base_target", (exp["base_target"] as StrictJsonString).value, actual.baseUtilityDecision.decision.target.wireValue)
        assertEquals(
            "[$label] base_bypassed_by_hard_gate",
            (exp["base_bypassed_by_hard_gate"] as StrictJsonBoolean).value,
            actual.baseUtilityDecision.bypassedByHardGate,
        )
        assertEquals(
            "[$label] base_cloud_allowed",
            (exp["base_cloud_allowed"] as StrictJsonBoolean).value,
            actual.baseUtilityDecision.decision.cloudAllowed,
        )

        assertEquals("[$label] final_target", (exp["final_target"] as StrictJsonString).value, actual.finalTarget.wireValue)
        assertEquals("[$label] final_cloud_mode", (exp["final_cloud_mode"] as StrictJsonString).value, actual.finalCloudMode.wireValue)
        assertEquals("[$label] recommend_web_search", (exp["recommend_web_search"] as StrictJsonBoolean).value, actual.recommendWebSearch)
        assertEquals("[$label] cache_hit_expected", (exp["cache_hit_expected"] as StrictJsonBoolean).value, actual.cacheHitExpected)
        val expInv = (exp["cache_invalidated_reason"] as? StrictJsonString)?.value
        assertEquals("[$label] cache_invalidated_reason", expInv, actual.cacheInvalidatedReason)
        assertEquals("[$label] is_contextual_followup", (exp["is_contextual_followup"] as StrictJsonBoolean).value, actual.isContextualFollowup)

        val expBaseCost = (exp["baseline_cloud_input_cost_usd"] as StrictJsonNumber).doubleValue
        val expEffCost = (exp["effective_cloud_input_cost_usd"] as StrictJsonNumber).doubleValue
        val expSavings = (exp["cache_cost_savings_usd"] as StrictJsonNumber).doubleValue
        val expULocal = (exp["adjusted_local_utility"] as StrictJsonNumber).doubleValue
        val expUCascade = (exp["adjusted_cascade_utility"] as StrictJsonNumber).doubleValue
        val expUCloud = (exp["adjusted_cloud_utility"] as StrictJsonNumber).doubleValue

        var maxDelta = 0.0
        maxDelta = maxOf(maxDelta, abs(expBaseCost - actual.baselineCloudInputCostUsd))
        maxDelta = maxOf(maxDelta, abs(expEffCost - actual.effectiveCloudInputCostUsd))
        maxDelta = maxOf(maxDelta, abs(expSavings - actual.cacheCostSavingsUsd))
        maxDelta = maxOf(maxDelta, abs(expULocal - actual.adjustedLocalUtility))
        maxDelta = maxOf(maxDelta, abs(expUCascade - actual.adjustedCascadeUtility))
        maxDelta = maxOf(maxDelta, abs(expUCloud - actual.adjustedCloudUtility))

        assertEquals("[$label] baseline_cloud_input_cost_usd", expBaseCost, actual.baselineCloudInputCostUsd, tol)
        assertEquals("[$label] effective_cloud_input_cost_usd", expEffCost, actual.effectiveCloudInputCostUsd, tol)
        assertEquals("[$label] cache_cost_savings_usd", expSavings, actual.cacheCostSavingsUsd, tol)
        assertEquals("[$label] adjusted_local_utility", expULocal, actual.adjustedLocalUtility, tol)
        assertEquals("[$label] adjusted_cascade_utility", expUCascade, actual.adjustedCascadeUtility, tol)
        assertEquals("[$label] adjusted_cloud_utility", expUCloud, actual.adjustedCloudUtility, tol)

        val expReasons = (exp["session_reasons"] as StrictJsonArray).elements.map { (it as StrictJsonString).value }
        assertEquals("[$label] session_reasons", expReasons, actual.sessionReasons)
        assertEquals("[$label] prewarm_hint", (exp["prewarm_hint"] as StrictJsonString).value, actual.prewarmHint.wireValue)

        assertSessionStateMatches(
            actual = actual.updatedSessionState,
            exp = exp["updated_session_state"] as StrictJsonObject,
            tol = tol,
            label = "$label.updated_session_state",
        )

        // Hard universal safety invariants
        if (!actual.baseUtilityDecision.decision.cloudAllowed) {
            assertEquals("[$label] must never override blocked target", actual.baseUtilityDecision.decision.target, actual.finalTarget)
            assertEquals("[$label] blocked mode must be NONE", CloudExecutionMode.NONE, actual.finalCloudMode)
            assertFalse("[$label] blocked cacheHitExpected must be false", actual.cacheHitExpected)
            assertTrue(
                "[$label] blocked prewarmHint must never recommend cloud",
                actual.prewarmHint != PrewarmHint.PREWARM_CLOUD_TLS &&
                    actual.prewarmHint != PrewarmHint.KEEP_CLOUD_CACHE_WARM,
            )
        }
        if (actual.cacheHitExpected) {
            assertEquals("[$label] cacheHit requires CLOUD target", RoutingTarget.CLOUD, actual.finalTarget)
            assertNull("[$label] cacheHit requires null invalidation reason", actual.cacheInvalidatedReason)
            assertTrue("[$label] cacheHit savings >= 0", actual.cacheCostSavingsUsd >= 0.0)
        }

        // Verify strict JSON encoding succeeds cleanly without NaN/Inf
        val encoded = actual.toJson()
        assertTrue("[$label] encoded JSON must be valid object", StrictJsonParser.parse(encoded) is StrictJsonObject)

        return maxDelta
    }

    private fun assertThrowsIllegalArgument(label: String, block: () -> Unit) {
        try {
            block()
            fail("Expected IllegalArgumentException for $label")
        } catch (_: IllegalArgumentException) {
            // Expected
        }
    }

    @Test
    fun goldenV3SessionRoutingConformanceMatchesPythonWithin1e12() {
        val engine = HybridRouterEngine.default()
        val router = SessionCacheRouter.fromEngine(engine)
        val raw = locateGoldenV3File().readText(Charsets.UTF_8)
        val root = StrictJsonParser.parse(raw) as StrictJsonObject

        val tol = (root["parity_tolerance"] as StrictJsonNumber).doubleValue
        assertTrue("Parity tolerance must be <= 1e-12", tol <= 1e-12)

        val counts = root["vector_counts"] as StrictJsonObject
        val total = (counts["total"] as StrictJsonNumber).toExactIntOrNull()!!
        assertTrue("Expected >= 35 v3 golden vectors, got $total", total >= 35)

        var maxFloatDelta = 0.0
        val seenPrewarmHints = HashSet<PrewarmHint>()

        // 1. Single-turn golden cases
        val singleCases = (root["single_turn_cases"] as StrictJsonArray).elements
        for (elem in singleCases) {
            val c = elem as StrictJsonObject
            val id = (c["id"] as StrictJsonString).value
            val query = (c["query"] as StrictJsonString).value
            val state = parseSessionState(c["session_state"] as StrictJsonObject)
            val elapsed = (c["elapsed_seconds"] as? StrictJsonNumber)?.doubleValue
            val cfg = parseSessionConfig(c["session_config"] as StrictJsonObject)
            val privacyMode = PrivacyMode.fromWireValue((c["privacy_mode"] as StrictJsonString).value)
            val deviceCtx = RouterCliMain.parseDeviceContext(c["device_context"] as StrictJsonObject)
            val enableCascade = (c["enable_cascade"] as StrictJsonBoolean).value
            val preset = UtilityPreset.fromWireValue((c["preset"] as StrictJsonString).value)
            val cloudModelId = (c["cloud_model_id"] as? StrictJsonString)?.value

            val actual = router.route(
                query = query,
                sessionState = state,
                elapsedSeconds = elapsed,
                sessionConfig = cfg,
                privacyMode = privacyMode,
                deviceContext = deviceCtx,
                enableCascade = enableCascade,
                preset = preset,
                cloudModelId = cloudModelId,
            )
            val delta = assertDecisionMatches(actual, c["expected"] as StrictJsonObject, tol, id)
            maxFloatDelta = maxOf(maxFloatDelta, delta)
            seenPrewarmHints.add(actual.prewarmHint)
        }

        assertEquals("Golden suite must cover all 4 PrewarmHint states", PrewarmHint.entries.toSet(), seenPrewarmHints)

        // 2. Portable followup detector golden cases
        val followupCases = (root["followup_detector_cases"] as StrictJsonArray).elements
        for (elem in followupCases) {
            val fc = elem as StrictJsonObject
            val id = (fc["id"] as StrictJsonString).value
            val query = (fc["query"] as StrictJsonString).value
            val expected = (fc["expected_is_followup"] as StrictJsonBoolean).value
            assertEquals("[$id] detectContextualFollowup", expected, detectContextualFollowup(query))
        }

        // 3. Multi-turn sequential conversations
        val seqCases = (root["multiturn_sequence_cases"] as StrictJsonArray).elements
        for (elem in seqCases) {
            val seq = elem as StrictJsonObject
            val sid = (seq["id"] as StrictJsonString).value
            val sessionId = (seq["session_id"] as StrictJsonString).value
            val cfg = parseSessionConfig(seq["session_config"] as StrictJsonObject)
            val preset = UtilityPreset.fromWireValue((seq["preset"] as StrictJsonString).value)
            var state = ConversationSessionState.initial(sessionId)

            val turns = (seq["turns"] as StrictJsonArray).elements
            for (tElem in turns) {
                val t = tElem as StrictJsonObject
                val tIdx = (t["turn_index"] as StrictJsonNumber).toExactIntOrNull()!!
                val query = (t["query"] as StrictJsonString).value
                val elapsed = (t["elapsed_seconds"] as? StrictJsonNumber)?.doubleValue
                val privacyMode = PrivacyMode.fromWireValue((t["privacy_mode"] as StrictJsonString).value)
                val deviceCtx = RouterCliMain.parseDeviceContext(t["device_context"] as StrictJsonObject)
                val cloudModelId = (t["cloud_model_id"] as? StrictJsonString)?.value

                val actual = router.route(
                    query = query,
                    sessionState = state,
                    elapsedSeconds = elapsed,
                    sessionConfig = cfg,
                    privacyMode = privacyMode,
                    deviceContext = deviceCtx,
                    enableCascade = true,
                    preset = preset,
                    cloudModelId = cloudModelId,
                )
                val delta = assertDecisionMatches(actual, t["expected"] as StrictJsonObject, tol, "$sid.T$tIdx")
                maxFloatDelta = maxOf(maxFloatDelta, delta)
                state = actual.updatedSessionState
            }
        }

        assertTrue("maxFloatDelta=$maxFloatDelta exceeded 1e-12", maxFloatDelta <= 1e-12)
        println("V3SessionRouterTest PASSED: $total/$total vectors, maxFloatDelta=$maxFloatDelta")
    }

    @Test
    fun deterministicTieBreakingAndHardSafetyInvariantsHold() {
        val engine = HybridRouterEngine.default()
        val router = SessionCacheRouter.fromEngine(engine)

        // Tie-breaking strictly favors LOCAL > LOCAL_THEN_CASCADE > CLOUD
        val tieUtilCfg = UtilityPolicyConfig(
            qLocalAccepted = doubleArrayOf(0.8, 0.8, 0.8, 0.8),
            qLocalRejected = doubleArrayOf(0.8, 0.8, 0.8, 0.8),
            cascadeTriggerRate = doubleArrayOf(0.5, 0.5, 0.5, 0.5),
            qCloud = doubleArrayOf(0.8, 0.8, 0.8, 0.8),
            qCloudDirect = doubleArrayOf(0.8, 0.8, 0.8, 0.8),
            cloudBasePenalty = 0.0,
        )
        val zeroSessCfg = SessionCachePolicyConfig(
            cacheWriteMultiplier = 1.0,
            contextSwitchQualityPenalty = 0.0,
            anaphoraFollowupQualityPenalty = 0.0,
            ttlExpiryBounceRiskWeight = 0.0,
            maxSessionUtilityAdjustment = 0.0,
        )
        val tieRes = router.route(
            query = "What is the capital of France?",
            sessionState = ConversationSessionState.initial("tie_kt"),
            sessionConfig = zeroSessCfg,
            lambdaCost = 0.0,
            lambdaLatency = 0.0,
            lambdaDevice = 0.0,
            gammaCascade = 0.0,
            utilityConfig = tieUtilCfg,
        )
        assertEquals(0.8, tieRes.adjustedLocalUtility, 1e-12)
        assertEquals(0.8, tieRes.adjustedCascadeUtility, 1e-12)
        assertEquals(0.8, tieRes.adjustedCloudUtility, 1e-12)
        assertEquals(RoutingTarget.LOCAL, tieRes.finalTarget)

        // strict_local PII on warm cloud session must NEVER route to cloud or prewarm cloud
        val warmClaude = ConversationSessionState(
            sessionId = "safety_kt",
            turnIndex = 3,
            lastRouteTarget = RoutingTarget.CLOUD,
            lastCloudMode = CloudExecutionMode.CLOUD_WEB_RESEARCH,
            lastCloudModelId = "anthropic/claude-3.5-sonnet",
            cachedCloudPrefixTokens = 5000,
            secondsSinceLastCloudTurn = 280.0,
            consecutiveCloudTurns = 3,
            consecutiveLocalTurns = 0,
            localModelWarm = false,
            cloudConnectionWarm = true,
        )
        val piiRes = router.route(
            query = "Elaborate on that using SSN 123-45-6789.",
            sessionState = warmClaude,
            sessionConfig = SessionCachePolicyConfig.anthropicCache(),
            privacyMode = PrivacyMode.STRICT_LOCAL,
            cloudModelId = "anthropic/claude-3.5-sonnet",
        )
        assertEquals(RoutingTarget.LOCAL, piiRes.finalTarget)
        assertEquals(CloudExecutionMode.NONE, piiRes.finalCloudMode)
        assertFalse(piiRes.cacheHitExpected)
        assertEquals("PRIVACY_OR_OFFLINE_BLOCKED", piiRes.cacheInvalidatedReason)
        assertTrue(
            piiRes.prewarmHint != PrewarmHint.PREWARM_CLOUD_TLS &&
                piiRes.prewarmHint != PrewarmHint.KEEP_CLOUD_CACHE_WARM,
        )
    }

    @Test
    fun strictValidationRejectsInvalidConfigStateAndInputs() {
        val engine = HybridRouterEngine.default()
        val router = SessionCacheRouter.fromEngine(engine)

        assertThrowsIllegalArgument("cacheTtlSeconds=0.0") {
            SessionCachePolicyConfig(cacheTtlSeconds = 0.0)
        }
        assertThrowsIllegalArgument("cacheTtlSeconds=NaN") {
            SessionCachePolicyConfig(cacheTtlSeconds = Double.NaN)
        }
        assertThrowsIllegalArgument("cacheTtlSeconds=Inf") {
            SessionCachePolicyConfig(cacheTtlSeconds = Double.POSITIVE_INFINITY)
        }
        assertThrowsIllegalArgument("cacheReadMultiplier<0") {
            SessionCachePolicyConfig(cacheReadMultiplier = -0.01)
        }
        assertThrowsIllegalArgument("cacheReadMultiplier>1") {
            SessionCachePolicyConfig(cacheReadMultiplier = 1.05)
        }
        assertThrowsIllegalArgument("cacheWriteMultiplier<1") {
            SessionCachePolicyConfig(cacheWriteMultiplier = 0.95)
        }
        assertThrowsIllegalArgument("minCacheablePrefixTokens<1") {
            SessionCachePolicyConfig(minCacheablePrefixTokens = 0)
        }
        assertThrowsIllegalArgument("estimatedTurnReplyTokens<0") {
            SessionCachePolicyConfig(estimatedTurnReplyTokens = -1)
        }
        assertThrowsIllegalArgument("contextSwitchQualityPenalty>1") {
            SessionCachePolicyConfig(contextSwitchQualityPenalty = 1.2)
        }
        assertThrowsIllegalArgument("anaphoraFollowupQualityPenalty<0") {
            SessionCachePolicyConfig(anaphoraFollowupQualityPenalty = -0.1)
        }
        assertThrowsIllegalArgument("ttlExpiryBounceRiskWeight>1") {
            SessionCachePolicyConfig(ttlExpiryBounceRiskWeight = 1.1)
        }
        assertThrowsIllegalArgument("maxSessionUtilityAdjustment<0") {
            SessionCachePolicyConfig(maxSessionUtilityAdjustment = -0.05)
        }
        assertThrowsIllegalArgument("prewarmLocal>prewarmCloud") {
            SessionCachePolicyConfig(prewarmLocalPThreshold = 0.70, prewarmCloudPThreshold = 0.50)
        }
        assertThrowsIllegalArgument("prewarmTtlRefreshMargin>ttl") {
            SessionCachePolicyConfig(cacheTtlSeconds = 120.0, prewarmTtlRefreshMarginS = 125.0)
        }

        assertThrowsIllegalArgument("blank sessionId") {
            ConversationSessionState(sessionId = "   ")
        }
        assertThrowsIllegalArgument("negative turnIndex") {
            ConversationSessionState(turnIndex = -1)
        }
        assertThrowsIllegalArgument("blank lastCloudModelId") {
            ConversationSessionState(lastCloudModelId = "  ")
        }
        assertThrowsIllegalArgument("negative cachedCloudPrefixTokens") {
            ConversationSessionState(cachedCloudPrefixTokens = -5)
        }
        assertThrowsIllegalArgument("negative secondsSinceLastCloudTurn") {
            ConversationSessionState(secondsSinceLastCloudTurn = -0.5)
        }
        assertThrowsIllegalArgument("NaN secondsSinceLastCloudTurn") {
            ConversationSessionState(secondsSinceLastCloudTurn = Double.NaN)
        }
        assertThrowsIllegalArgument("negative consecutiveCloudTurns") {
            ConversationSessionState(consecutiveCloudTurns = -1)
        }
        assertThrowsIllegalArgument("negative consecutiveLocalTurns") {
            ConversationSessionState(consecutiveLocalTurns = -1)
        }

        assertThrowsIllegalArgument("negative elapsedSeconds") {
            router.route(query = "Hello world", elapsedSeconds = -1.0)
        }
        assertThrowsIllegalArgument("Inf elapsedSeconds") {
            router.route(query = "Hello world", elapsedSeconds = Double.POSITIVE_INFINITY)
        }
        assertThrowsIllegalArgument("pCloud>1") {
            recommendPrewarmHint(
                pCloud = 1.2,
                deviceContext = DeviceContext.defaultHealthy(),
                sessionState = ConversationSessionState.initial(),
            )
        }
        assertThrowsIllegalArgument("pCloud=NaN") {
            recommendPrewarmHint(
                pCloud = Double.NaN,
                deviceContext = DeviceContext.defaultHealthy(),
                sessionState = ConversationSessionState.initial(),
            )
        }
    }
}
