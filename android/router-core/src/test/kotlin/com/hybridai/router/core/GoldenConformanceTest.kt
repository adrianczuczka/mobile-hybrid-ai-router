package com.hybridai.router.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.BeforeClass
import org.junit.Test
import java.io.File
import kotlin.math.abs

class GoldenConformanceTest {

    companion object {
        private lateinit var engine: HybridRouterEngine
        private lateinit var goldenRoot: StrictJsonObject

        @JvmStatic
        @BeforeClass
        fun setUpClass() {
            val artifactsDir = ModelLoader.resolveArtifactsDir()
            engine = HybridRouterEngine.fromDirectory(artifactsDir, verifySha256 = true)
            val sharedDir = artifactsDir.parentFile
            val goldenFile = File(File(sharedDir, "conformance"), "golden_routing_cases.json")
            assertTrue("Golden conformance file missing: ${goldenFile.path}", goldenFile.isFile)
            val rawText = goldenFile.readBytes().decodeToString(throwOnInvalidSequence = true)
            goldenRoot = StrictJsonParser.parse(rawText) as StrictJsonObject
        }
    }

    @Test
    fun testAll90GoldenConformanceVectorsExactParity() {
        val expectedSha = (goldenRoot["model_artifact_sha256"] as StrictJsonString).value
        assertEquals("model_artifact_sha256 mismatch", expectedSha, engine.model.artifactSha256)

        val tolerance = (goldenRoot["probability_tolerance"] as StrictJsonNumber).doubleValue
        val expectedCount = (goldenRoot["case_count"] as StrictJsonNumber).toExactIntOrNull()!!
        val cases = (goldenRoot["cases"] as StrictJsonArray).elements
        assertEquals("Expected 90 golden cases", expectedCount, cases.size)
        assertTrue("Expected >= 90 golden cases", cases.size >= 90)

        var maxProbDelta = 0.0
        var maxDenseDelta = 0.0
        var cascadeChecked = 0

        for (elem in cases) {
            val caseObj = elem as StrictJsonObject
            val id = (caseObj["id"] as StrictJsonString).value
            val input = caseObj["input"] as StrictJsonObject
            val diagnostics = caseObj["diagnostics"] as StrictJsonObject
            val expected = caseObj["expected"] as StrictJsonObject

            val query = (input["query"] as StrictJsonString).value
            val privacyMode = PrivacyMode.fromWireValue((input["privacy_mode"] as StrictJsonString).value)
            val enableCascade = (input["enable_cascade"] as StrictJsonBoolean).value
            val deviceCtx = RouterCliMain.parseDeviceContext(input["device_context"] as StrictJsonObject)

            // 1. Diagnostics parity: normalized_text + all 18 dense_features
            val actualNorm = FeatureExtractor.normalizeText(query)
            val expectedNorm = (diagnostics["normalized_text"] as StrictJsonString).value
            assertEquals("[$id] normalized_text mismatch", expectedNorm, actualNorm)

            val expectedDenseObj = diagnostics["dense_features"] as StrictJsonObject
            val actualDense = FeatureExtractor.extractDenseFeatures(
                rawText = query,
                cueMatchers = FeatureExtractor.CompiledCueMatchers(engine.model.cueLists),
            )
            for (i in FeatureExtractor.DENSE_FEATURE_NAMES.indices) {
                val fname = FeatureExtractor.DENSE_FEATURE_NAMES[i]
                val expVal = (expectedDenseObj[fname] as StrictJsonNumber).doubleValue
                val delta = abs(actualDense[i] - expVal)
                if (delta > maxDenseDelta) maxDenseDelta = delta
                assertTrue(
                    "[$id] dense_feature[$fname] mismatch: expected=$expVal actual=${actualDense[i]} delta=$delta",
                    delta <= 1e-12,
                )
            }

            // 2. Full route decision parity
            val decision = engine.route(
                query = query,
                privacyMode = privacyMode,
                deviceContext = deviceCtx,
                enableCascade = enableCascade,
            )

            assertEquals("[$id] target", (expected["target"] as StrictJsonString).value, decision.target.wireValue)
            assertEquals(
                "[$id] primary_reason",
                (expected["primary_reason"] as StrictJsonString).value,
                decision.primaryReason.wireValue,
            )
            val expReasons = (expected["reason_codes"] as StrictJsonArray).elements
                .map { (it as StrictJsonString).value }
            assertEquals("[$id] reason_codes", expReasons, decision.reasonCodes.map { it.wireValue })

            val expWarnings = (expected["warnings"] as StrictJsonArray).elements
                .map { (it as StrictJsonString).value }
            assertEquals("[$id] warnings", expWarnings, decision.warnings)

            assertEquals(
                "[$id] policy_level_triggered",
                (expected["policy_level_triggered"] as StrictJsonString).value,
                decision.policyLevelTriggered.wireValue,
            )
            assertEquals(
                "[$id] cloud_allowed",
                (expected["cloud_allowed"] as StrictJsonBoolean).value,
                decision.cloudAllowed,
            )
            assertEquals("[$id] outbound_query", stringOrNull(expected["outbound_query"]), decision.outboundQuery)
            assertEquals("[$id] sanitized_query", stringOrNull(expected["sanitized_query"]), decision.sanitizedQuery)
            assertEquals(
                "[$id] estimated_input_tokens",
                (expected["estimated_input_tokens"] as StrictJsonNumber).toExactIntOrNull(),
                decision.estimatedInputTokens,
            )
            assertEquals(
                "[$id] effective_tau_low",
                (expected["effective_tau_low"] as StrictJsonNumber).doubleValue,
                decision.effectiveTauLow,
                1e-12,
            )
            assertEquals(
                "[$id] effective_tau_high",
                (expected["effective_tau_high"] as StrictJsonNumber).doubleValue,
                decision.effectiveTauHigh,
                1e-12,
            )
            assertEquals(
                "[$id] effective_binary_tau",
                (expected["effective_binary_tau"] as StrictJsonNumber).doubleValue,
                decision.effectiveBinaryTau,
                1e-12,
            )

            // 3. PII parity
            val expPii = expected["pii"] as StrictJsonObject
            assertEquals("[$id] pii.has_pii", (expPii["has_pii"] as StrictJsonBoolean).value, decision.piiScan.hasPii)
            assertEquals(
                "[$id] pii.has_high_risk",
                (expPii["has_high_risk"] as StrictJsonBoolean).value,
                decision.piiScan.hasHighRisk,
            )
            assertEquals(
                "[$id] pii.has_medium_risk",
                (expPii["has_medium_risk"] as StrictJsonBoolean).value,
                decision.piiScan.hasMediumRisk,
            )
            val expCats = (expPii["categories_detected"] as StrictJsonArray).elements
                .map { (it as StrictJsonString).value }
            assertEquals(
                "[$id] pii.categories_detected",
                expCats,
                decision.piiScan.categoriesDetected.map { it.wireValue },
            )
            assertEquals(
                "[$id] pii.redacted_prompt",
                (expPii["redacted_prompt"] as StrictJsonString).value,
                decision.piiScan.redactedPrompt,
            )
            val expSpans = (expPii["spans"] as StrictJsonArray).elements
            assertEquals("[$id] pii.spans.size", expSpans.size, decision.piiScan.spans.size)
            for (sIdx in expSpans.indices) {
                val es = expSpans[sIdx] as StrictJsonObject
                val actualSpan = decision.piiScan.spans[sIdx]
                assertEquals("[$id] span[$sIdx].category", (es["category"] as StrictJsonString).value, actualSpan.category.wireValue)
                assertEquals("[$id] span[$sIdx].risk_tier", (es["risk_tier"] as StrictJsonString).value, actualSpan.riskTier.wireValue)
                assertEquals("[$id] span[$sIdx].start", (es["start"] as StrictJsonNumber).toExactIntOrNull(), actualSpan.start)
                assertEquals("[$id] span[$sIdx].end", (es["end"] as StrictJsonNumber).toExactIntOrNull(), actualSpan.end)
                assertEquals("[$id] span[$sIdx].placeholder", (es["placeholder"] as StrictJsonString).value, actualSpan.placeholder)
                assertEquals("[$id] span[$sIdx].rule_id", (es["rule_id"] as StrictJsonString).value, actualSpan.ruleId)
            }

            // 4. ML probability & derived metrics parity
            val expProbsVal = expected["probabilities"]
            if (expProbsVal == StrictJsonNull) {
                assertNull("[$id] expected null mlPrediction", decision.mlPrediction)
            } else {
                val mlPred = decision.mlPrediction
                assertNotNull("[$id] expected non-null mlPrediction", mlPred)
                mlPred!!
                val expProbs = expProbsVal as StrictJsonObject
                for (cls in IntentClass.ORDER) {
                    val expP = (expProbs[cls.wireValue] as StrictJsonNumber).doubleValue
                    val actP = mlPred.classProbabilities.getValue(cls.wireValue)
                    val delta = abs(actP - expP)
                    if (delta > maxProbDelta) maxProbDelta = delta
                    assertTrue(
                        "[$id] prob[${cls.wireValue}] delta=$delta > tol=$tolerance (exp=$expP act=$actP)",
                        delta <= tolerance,
                    )
                }
                val expPCloud = (expected["p_cloud"] as StrictJsonNumber).doubleValue
                val expConf = (expected["confidence"] as StrictJsonNumber).doubleValue
                val expEnt = (expected["normalized_entropy"] as StrictJsonNumber).doubleValue
                assertTrue("[$id] p_cloud delta", abs(mlPred.pCloud - expPCloud) <= tolerance)
                assertTrue("[$id] confidence delta", abs(mlPred.confidence - expConf) <= tolerance)
                assertTrue("[$id] normalized_entropy delta", abs(mlPred.normalizedEntropy - expEnt) <= tolerance)
                assertEquals(
                    "[$id] predicted_intent",
                    (expected["predicted_intent"] as StrictJsonString).value,
                    mlPred.predictedClass.wireValue,
                )
            }

            // 5. Cost estimate parity
            val expCost = expected["cost_estimate"] as StrictJsonObject
            assertEquals(
                "[$id] cost.local",
                (expCost["local_estimated_cost_usd"] as StrictJsonNumber).doubleValue,
                decision.costEstimate.localEstimatedCostUsd,
                1e-12,
            )
            assertEquals(
                "[$id] cost.cloud",
                (expCost["cloud_estimated_cost_usd"] as StrictJsonNumber).doubleValue,
                decision.costEstimate.cloudEstimatedCostUsd,
                1e-12,
            )
            assertEquals(
                "[$id] cost.expected",
                (expCost["expected_cost_usd"] as StrictJsonNumber).doubleValue,
                decision.costEstimate.expectedCostUsd,
                1e-12,
            )
            assertEquals(
                "[$id] cost.pricing_model_id",
                (expCost["pricing_model_id"] as StrictJsonString).value,
                decision.costEstimate.pricingModelId,
            )

            // 6. Cascade parity (12 vectors)
            var finalDecision = decision
            val cascadeTestVal = caseObj["cascade_test"]
            if (cascadeTestVal is StrictJsonObject) {
                cascadeChecked++
                val localResp = (cascadeTestVal["local_response"] as StrictJsonString).value
                val hopCount = (cascadeTestVal["hop_count"] as StrictJsonNumber).toExactIntOrNull()!!
                val logprob = (cascadeTestVal["mean_token_logprob"] as? StrictJsonNumber)?.doubleValue
                val cascade = engine.evaluateCascade(
                    prompt = query,
                    localResponse = localResp,
                    routeDecision = decision,
                    hopCount = hopCount,
                    meanTokenLogprob = logprob,
                )
                val expCasc = caseObj["expected_cascade"] as StrictJsonObject
                assertEquals("[$id] cascade.action", (expCasc["action"] as StrictJsonString).value, cascade.action.wireValue)
                assertEquals(
                    "[$id] cascade.should_escalate",
                    (expCasc["should_escalate"] as StrictJsonBoolean).value,
                    cascade.shouldEscalate,
                )
                assertEquals(
                    "[$id] cascade.cascade_score",
                    (expCasc["cascade_score"] as StrictJsonNumber).doubleValue,
                    cascade.cascadeScore,
                    1e-12,
                )
                assertEquals(
                    "[$id] cascade.threshold",
                    (expCasc["threshold"] as StrictJsonNumber).doubleValue,
                    cascade.threshold,
                    1e-12,
                )
                val expSignals = (expCasc["triggered_signals"] as StrictJsonArray).elements
                    .map { (it as StrictJsonString).value }
                assertEquals("[$id] cascade.triggered_signals", expSignals, cascade.triggeredSignals)
                assertEquals(
                    "[$id] cascade.reason_code",
                    (expCasc["reason_code"] as StrictJsonString).value,
                    cascade.reasonCode.wireValue,
                )
                assertEquals(
                    "[$id] cascade.hop_count",
                    (expCasc["hop_count"] as StrictJsonNumber).toExactIntOrNull(),
                    cascade.hopCount,
                )
                finalDecision = decision.withCascadeResult(cascade)
            }

            // 7. Strict JSON schema keys + zero raw PII leak invariant
            val jsonStr = finalDecision.toJson()
            val reprStr = finalDecision.toString()
            val piiReprStr = finalDecision.piiScan.toString()
            val parsedJson = StrictJsonParser.parse(jsonStr) as StrictJsonObject
            assertEquals("[$id] exact 21 RouteDecision wire keys", EXPECTED_DECISION_KEYS, parsedJson.entries.keys)
            if (privacyMode != PrivacyMode.ALLOW_CLOUD) {
                for (rawSecret in finalDecision.piiScan.redactionMap.values) {
                    assertFalse("[$id] Raw PII leaked in JSON: $rawSecret", jsonStr.contains(rawSecret))
                    assertFalse("[$id] Raw PII leaked in RouteDecision.toString(): $rawSecret", reprStr.contains(rawSecret))
                    assertFalse("[$id] Raw PII leaked in PiiScanResult.toString(): $rawSecret", piiReprStr.contains(rawSecret))
                }
            }
        }

        assertEquals("Expected 12 cascade golden vectors checked", 12, cascadeChecked)
        assertTrue("maxProbDelta=$maxProbDelta exceeded 1e-6", maxProbDelta <= 1e-6)
        println("GoldenConformanceTest PASSED: ${cases.size}/90 cases, $cascadeChecked cascade vectors, max|Δp|=$maxProbDelta, max|Δdense|=$maxDenseDelta")
    }

    private fun stringOrNull(value: StrictJsonValue?): String? = when (value) {
        null, StrictJsonNull -> null
        is StrictJsonString -> value.value
        else -> throw AssertionError("Expected string or null, got $value")
    }

    private val EXPECTED_DECISION_KEYS: Set<String> = setOf(
        "request_id",
        "target",
        "primary_reason",
        "reason_codes",
        "warnings",
        "explanation",
        "policy_level_triggered",
        "privacy_mode",
        "cloud_allowed",
        "outbound_query",
        "sanitized_query",
        "estimated_input_tokens",
        "effective_tau_low",
        "effective_tau_high",
        "effective_binary_tau",
        "ml_prediction",
        "top_features",
        "pii_scan",
        "cost_estimate",
        "router_latency_ms",
        "cascade_result",
    )
}
