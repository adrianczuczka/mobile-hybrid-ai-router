package com.hybridai.router.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs

class V2OptimizationsTest {

    private fun locateGoldenV2File(): File {
        val candidates = listOf(
            File("../shared/conformance/golden_v2_optimizations.json"),
            File("shared/conformance/golden_v2_optimizations.json"),
            File("../../shared/conformance/golden_v2_optimizations.json"),
        )
        return candidates.firstOrNull { it.isFile }
            ?: error("Could not locate shared/conformance/golden_v2_optimizations.json")
    }

    private fun buildEmbeddingHead(spec: StrictJsonObject, engine: HybridRouterEngine): EmbeddingHeadSpec {
        val intercepts = (spec["intercepts"] as StrictJsonArray).elements
            .map { (it as StrictJsonNumber).doubleValue }
            .toDoubleArray()
        val weights = (spec["embedding_weights"] as StrictJsonArray).elements.map { row ->
            (row as StrictJsonArray).elements
                .map { (it as StrictJsonNumber).doubleValue }
                .toDoubleArray()
        }
        val useDense = (spec["use_model_dense_features"] as StrictJsonBoolean).value
        val canaryText = (spec["canary_text"] as? StrictJsonString)?.value
        val canaryEmb = (spec["canary_embedding"] as? StrictJsonArray)?.elements
            ?.map { (it as StrictJsonNumber).doubleValue }
            ?.toDoubleArray()
        val canaryMinCos = (spec["canary_min_cosine"] as? StrictJsonNumber)?.doubleValue ?: 0.95
        return EmbeddingHeadSpec(
            modelId = (spec["model_id"] as StrictJsonString).value,
            embeddingDim = (spec["embedding_dim"] as StrictJsonNumber).toExactIntOrNull()!!,
            temperature = (spec["temperature"] as StrictJsonNumber).doubleValue,
            intercepts = intercepts,
            embeddingWeights = weights,
            denseFeatures = if (useDense) engine.model.denseFeatures else emptyList(),
            denseZClip = (spec["dense_z_clip"] as StrictJsonNumber).doubleValue,
            denseBlockScale = (spec["dense_block_scale"] as StrictJsonNumber).doubleValue,
            cueLists = engine.model.cueLists,
            canaryText = canaryText,
            canaryEmbedding = canaryEmb,
            canaryMinCosine = canaryMinCos,
        )
    }

    @Test
    fun goldenV2ConformanceVectorsMatchPythonWithin1e12() {
        val engine = HybridRouterEngine.default()
        val raw = locateGoldenV2File().readText(Charsets.UTF_8)
        val root = StrictJsonParser.parse(raw) as StrictJsonObject
        val tol = (root["parity_tolerance"] as StrictJsonNumber).doubleValue
        assertTrue("Parity tolerance must be <= 1e-12", tol <= 1e-12)

        val counts = root["vector_counts"] as StrictJsonObject
        val total = (counts["total"] as StrictJsonNumber).toExactIntOrNull()!!
        assertTrue("Expected >= 30 v2 golden vectors, got $total", total >= 30)

        var maxUtilityDelta = 0.0
        var maxEmbProbDelta = 0.0

        // 1. Expected-Utility Bayes Router cases (F23)
        val utilityCases = (root["expected_utility_cases"] as StrictJsonArray).elements
        for (elem in utilityCases) {
            val c = elem as StrictJsonObject
            val id = (c["id"] as StrictJsonString).value
            val query = (c["query"] as StrictJsonString).value
            val privacyMode = PrivacyMode.fromWireValue((c["privacy_mode"] as StrictJsonString).value)
            val deviceCtx = RouterCliMain.parseDeviceContext(c["device_context"] as StrictJsonObject)
            val enableCascade = (c["enable_cascade"] as StrictJsonBoolean).value
            val preset = UtilityPreset.fromWireValue((c["preset"] as StrictJsonString).value)
            val lambdaCost = (c["lambda_cost"] as? StrictJsonNumber)?.doubleValue
            val earlyAbortEnabled = (c["early_abort_enabled"] as StrictJsonBoolean).value

            val actual = engine.routeWithUtility(
                query = query,
                privacyMode = privacyMode,
                deviceContext = deviceCtx,
                enableCascade = enableCascade,
                preset = preset,
                lambdaCost = lambdaCost,
                earlyAbortEnabled = earlyAbortEnabled,
            )

            // Wrapped RouteDecision MUST retain exact 21 v1 wire keys!
            val parsedDecisionJson = StrictJsonParser.parse(actual.decision.toJson()) as StrictJsonObject
            assertEquals("[$id] RouteDecision must preserve exact 21 v1 keys", 21, parsedDecisionJson.entries.size)

            // Hard F23 <-> F24 consistency & truthful local-intent reason invariant
            assertEquals(
                "[$id] recommendCloudExecutionMode(decision) must equal recommendedCloudMode",
                actual.recommendedCloudMode,
                recommendCloudExecutionMode(actual.decision),
            )
            val ml = actual.decision.mlPrediction
            if (ml != null &&
                (ml.predictedClass == IntentClass.LOCAL_TRANSFORM || ml.predictedClass == IntentClass.LOCAL_SIMPLE_QA) &&
                ml.pCloud < 0.50
            ) {
                assertTrue(
                    "[$id] Local-intent prompt with pCloud=${ml.pCloud} must never emit ${actual.decision.primaryReason}",
                    actual.decision.primaryReason != ReasonCode.CLOUD_FRESHNESS_NEEDED &&
                        actual.decision.primaryReason != ReasonCode.CLOUD_COMPLEX_RESEARCH,
                )
            }

            val exp = c["expected"] as StrictJsonObject
            assertEquals("[$id] target", (exp["target"] as StrictJsonString).value, actual.decision.target.wireValue)
            assertEquals("[$id] primary_reason", (exp["primary_reason"] as StrictJsonString).value, actual.decision.primaryReason.wireValue)
            assertEquals("[$id] policy_level", (exp["policy_level_triggered"] as StrictJsonString).value, actual.decision.policyLevelTriggered.wireValue)
            assertEquals("[$id] cloud_allowed", (exp["cloud_allowed"] as StrictJsonBoolean).value, actual.decision.cloudAllowed)
            assertEquals("[$id] recommended_cloud_mode", (exp["recommended_cloud_mode"] as StrictJsonString).value, actual.recommendedCloudMode.wireValue)
            assertEquals("[$id] recommend_web_search", (exp["recommend_web_search"] as StrictJsonBoolean).value, actual.recommendWebSearch)
            assertEquals("[$id] bypassed_by_hard_gate", (exp["bypassed_by_hard_gate"] as StrictJsonBoolean).value, actual.bypassedByHardGate)
            assertEquals(
                "[$id] expected_cost_usd",
                (exp["expected_cost_usd"] as StrictJsonNumber).doubleValue,
                actual.decision.costEstimate.expectedCostUsd,
                tol,
            )

            val expBd = exp["utility_breakdown"]
            if (expBd == null || expBd is StrictJsonNull) {
                assertNull("[$id] utility_breakdown should be null", actual.utilityBreakdown)
            } else {
                val expObj = expBd as StrictJsonObject
                val bd = requireNotNull(actual.utilityBreakdown) { "[$id] utilityBreakdown null" }
                assertEquals("[$id] preset", (expObj["preset"] as StrictJsonString).value, bd.preset.wireValue)
                assertEquals("[$id] selected_action", (expObj["selected_action"] as StrictJsonString).value, bd.selectedAction.wireValue)
                assertEquals("[$id] cascade_prob", (expObj["cascade_probability"] as StrictJsonNumber).doubleValue, bd.cascadeProbability, tol)
                assertEquals("[$id] local_dev_stress", (expObj["local_device_stress"] as StrictJsonNumber).doubleValue, bd.localDeviceStress, tol)
                assertEquals("[$id] cloud_dev_stress", (expObj["cloud_device_stress"] as StrictJsonNumber).doubleValue, bd.cloudDeviceStress, tol)
                assertEquals("[$id] direct_cloud_uses_web_search", (expObj["direct_cloud_uses_web_search"] as StrictJsonBoolean).value, bd.directCloudUsesWebSearch)

                val expScores = (expObj["action_scores"] as StrictJsonArray).elements
                assertEquals("[$id] action_scores size", expScores.size, bd.actionScores.size)
                for (i in expScores.indices) {
                    val es = expScores[i] as StrictJsonObject
                    val ac = bd.actionScores[i]
                    assertEquals("[$id] action[$i]", (es["action"] as StrictJsonString).value, ac.action.wireValue)
                    val expTotal = (es["total_utility"] as StrictJsonNumber).doubleValue
                    maxUtilityDelta = maxOf(maxUtilityDelta, abs(expTotal - ac.totalUtility))
                    assertEquals("[$id] expected_quality[$i]", (es["expected_quality"] as StrictJsonNumber).doubleValue, ac.expectedQuality, tol)
                    assertEquals("[$id] expected_cost[$i]", (es["expected_cost_usd"] as StrictJsonNumber).doubleValue, ac.expectedCostUsd, tol)
                    assertEquals("[$id] expected_latency[$i]", (es["expected_latency_ms"] as StrictJsonNumber).doubleValue, ac.expectedLatencyMs, tol)
                    assertEquals("[$id] device_stress[$i]", (es["device_stress"] as StrictJsonNumber).doubleValue, ac.deviceStress, tol)
                    assertEquals("[$id] total_utility[$i]", expTotal, ac.totalUtility, tol)
                }
            }
        }

        // 2. 3-Tier Cloud Execution Mode cases (F24)
        val cloudModeCases = (root["cloud_execution_mode_cases"] as StrictJsonArray).elements
        for (elem in cloudModeCases) {
            val c = elem as StrictJsonObject
            val id = (c["id"] as StrictJsonString).value
            val query = (c["query"] as StrictJsonString).value
            val privacyMode = PrivacyMode.fromWireValue((c["privacy_mode"] as StrictJsonString).value)
            val deviceCtx = RouterCliMain.parseDeviceContext(c["device_context"] as StrictJsonObject)
            val isCasc = (c["is_cascade_escalation"] as StrictJsonBoolean).value
            val isDeepen = (c["is_user_deepen"] as StrictJsonBoolean).value

            val dec = engine.route(query = query, privacyMode = privacyMode, deviceContext = deviceCtx)
            val mode = engine.recommendCloudExecutionMode(dec, isCascadeEscalation = isCasc, isUserDeepen = isDeepen)
            val exp = c["expected"] as StrictJsonObject
            assertEquals("[$id] target", (exp["target"] as StrictJsonString).value, dec.target.wireValue)
            assertEquals("[$id] primary_reason", (exp["primary_reason"] as StrictJsonString).value, dec.primaryReason.wireValue)
            assertEquals("[$id] mode", (exp["recommended_cloud_mode"] as StrictJsonString).value, mode.wireValue)
            assertEquals("[$id] web_search", (exp["recommend_web_search"] as StrictJsonBoolean).value, mode == CloudExecutionMode.CLOUD_WEB_RESEARCH)
        }

        // 3. Streaming Early-Abort Prefix Cascade trajectories (F25)
        val streamingCases = (root["streaming_cascade_cases"] as StrictJsonArray).elements
        for (elem in streamingCases) {
            val c = elem as StrictJsonObject
            val id = (c["id"] as StrictJsonString).value
            val prompt = (c["prompt"] as StrictJsonString).value
            val exAnte = (c["ex_ante_p_cloud"] as StrictJsonNumber).doubleValue
            val cloudAllowed = (c["cloud_allowed"] as StrictJsonBoolean).value
            val hopCount = (c["hop_count"] as StrictJsonNumber).toExactIntOrNull()!!
            val chunks = (c["chunks"] as StrictJsonArray).elements
            val expSteps = (c["expected_steps"] as StrictJsonArray).elements

            val monitor = StreamingCascadeMonitor(
                policy = engine.policyDefaults,
                prompt = prompt,
                exAntePCloud = exAnte,
                cloudAllowed = cloudAllowed,
                hopCount = hopCount,
            )
            val fullText = StringBuilder()
            var lastElapsed = 0.0
            var lastLogprob: Double? = null
            for (i in chunks.indices) {
                val ch = chunks[i] as StrictJsonObject
                val text = (ch["text"] as StrictJsonString).value
                val elapsed = (ch["elapsed_ms"] as StrictJsonNumber).doubleValue
                val logprob = (ch["logprob"] as? StrictJsonNumber)?.doubleValue
                fullText.append(text)
                lastElapsed = elapsed
                lastLogprob = logprob

                val upd = monitor.onChunk(
                    chunkText = text,
                    elapsedMs = elapsed,
                    runningMeanTokenLogprob = logprob,
                )
                val es = expSteps[i] as StrictJsonObject
                assertEquals("[$id][$i] action", (es["action"] as StrictJsonString).value, upd.action.wireValue)
                assertEquals("[$id][$i] checked", (es["checked_at_checkpoint"] as StrictJsonBoolean).value, upd.checkedAtCheckpoint)
                assertEquals("[$id][$i] score", (es["prefix_score"] as StrictJsonNumber).doubleValue, upd.prefixScore, tol)
                val expSignals = (es["triggered_signals"] as StrictJsonArray).elements.map { (it as StrictJsonString).value }
                assertEquals("[$id][$i] signals", expSignals, upd.triggeredSignals)
                assertEquals("[$id][$i] chunk_index", (es["chunk_index"] as StrictJsonNumber).toExactIntOrNull(), upd.chunkIndex)
                assertEquals("[$id][$i] token_count", (es["token_count"] as StrictJsonNumber).toExactIntOrNull(), upd.tokenCount)
            }

            val ctx = if (cloudAllowed) {
                DeviceContext.defaultHealthy()
            } else {
                DeviceContext(
                    network = NetworkContext(
                        isConnected = false,
                        isValidated = false,
                        transport = NetworkTransport.NONE,
                        downstreamKbps = null,
                    ),
                )
            }
            val dec = engine.route(query = prompt, deviceContext = ctx)
            val fin = monitor.finalize(
                fullText = fullText.toString(),
                elapsedMs = lastElapsed,
                routeDecision = dec,
                meanTokenLogprob = lastLogprob,
            )
            val expFin = c["expected_finalize"] as StrictJsonObject
            assertEquals("[$id] fin.action", (expFin["action"] as StrictJsonString).value, fin.action.wireValue)
            assertEquals("[$id] fin.should_escalate", (expFin["should_escalate"] as StrictJsonBoolean).value, fin.shouldEscalate)
            assertEquals("[$id] fin.score", (expFin["cascade_score"] as StrictJsonNumber).doubleValue, fin.cascadeScore, tol)
            val expFinSignals = (expFin["triggered_signals"] as StrictJsonArray).elements.map { (it as StrictJsonString).value }
            assertEquals("[$id] fin.signals", expFinSignals, fin.triggeredSignals)
            assertEquals("[$id] fin.reason_code", (expFin["reason_code"] as StrictJsonString).value, fin.reasonCode.wireValue)
        }

        // 4. EmbeddingLinearRouterClassifier parity cases (F26)
        val headsObj = root["embedding_heads"] as StrictJsonObject
        val heads = mapOf(
            "pure" to buildEmbeddingHead(headsObj["pure"] as StrictJsonObject, engine),
            "hybrid" to buildEmbeddingHead(headsObj["hybrid"] as StrictJsonObject, engine),
        )
        val embCases = (root["embedding_classifier_cases"] as StrictJsonArray).elements
        for (elem in embCases) {
            val c = elem as StrictJsonObject
            val id = (c["id"] as StrictJsonString).value
            val headKind = (c["head_kind"] as StrictJsonString).value
            val query = (c["query"] as StrictJsonString).value
            val vec = (c["embedding"] as StrictJsonArray).elements
                .map { (it as StrictJsonNumber).doubleValue }
                .toDoubleArray()
            val topK = (c["top_k"] as StrictJsonNumber).toExactIntOrNull()!!

            val clf = EmbeddingLinearRouterClassifier(heads.getValue(headKind))
            val pred = clf.predictFromEmbedding(query = query, embedding = vec, topK = topK)
            val exp = c["expected"] as StrictJsonObject
            assertEquals("[$id] model_id", (exp["model_id"] as StrictJsonString).value, pred.modelId)
            assertEquals("[$id] predicted_class", (exp["predicted_class"] as StrictJsonString).value, pred.predictedClass.wireValue)
            assertEquals("[$id] p_cloud", (exp["p_cloud"] as StrictJsonNumber).doubleValue, pred.pCloud, tol)
            assertEquals("[$id] confidence", (exp["confidence"] as StrictJsonNumber).doubleValue, pred.confidence, tol)
            assertEquals("[$id] entropy", (exp["normalized_entropy"] as StrictJsonNumber).doubleValue, pred.normalizedEntropy, tol)

            val expProbs = exp["class_probabilities"] as StrictJsonObject
            for ((k, v) in expProbs.entries) {
                val ep = (v as StrictJsonNumber).doubleValue
                val ap = pred.classProbabilities.getValue(k)
                maxEmbProbDelta = maxOf(maxEmbProbDelta, abs(ep - ap))
                assertEquals("[$id] prob[$k]", ep, ap, tol)
            }
            val expLogits = (exp["logits"] as StrictJsonArray).elements
            for (k in 0 until 4) {
                assertEquals("[$id] logit[$k]", (expLogits[k] as StrictJsonNumber).doubleValue, pred.logits[k], tol)
            }
            val expFeats = (exp["top_features"] as StrictJsonArray).elements
            assertEquals("[$id] top_features count", expFeats.size, pred.topFeatures.size)
            for (i in expFeats.indices) {
                val ef = expFeats[i] as StrictJsonObject
                val af = pred.topFeatures[i]
                assertEquals("[$id] feat[$i].name", (ef["name"] as StrictJsonString).value, af.name)
                assertEquals("[$id] feat[$i].type", (ef["feature_type"] as StrictJsonString).value, af.featureType)
                assertEquals("[$id] feat[$i].dir", (ef["direction"] as StrictJsonString).value, af.direction)
                assertEquals("[$id] feat[$i].val", (ef["value"] as StrictJsonNumber).doubleValue, af.value, tol)
                assertEquals("[$id] feat[$i].contrib", (ef["cloud_contribution"] as StrictJsonNumber).doubleValue, af.cloudContribution, tol)
            }
        }

        assertTrue("maxUtilityDelta=$maxUtilityDelta exceeded 1e-12", maxUtilityDelta <= 1e-12)
        assertTrue("maxEmbProbDelta=$maxEmbProbDelta exceeded 1e-12", maxEmbProbDelta <= 1e-12)
        println("V2OptimizationsTest PASSED: $total/$total vectors, maxUtilityDelta=$maxUtilityDelta, maxEmbProbDelta=$maxEmbProbDelta")
    }

    @Test
    fun tieBreakingLegacyPolicyAndCliOptInUtilityWorkCorrectly() {
        val engine = HybridRouterEngine.default()

        // Deterministic tie-breaking: LOCAL > LOCAL_THEN_CASCADE > CLOUD
        val tieCfg = UtilityPolicyConfig(
            qLocalAccepted = doubleArrayOf(0.8, 0.8, 0.8, 0.8),
            qLocalRejected = doubleArrayOf(0.8, 0.8, 0.8, 0.8),
            cascadeTriggerRate = doubleArrayOf(0.5, 0.5, 0.5, 0.5),
            qCloud = doubleArrayOf(0.8, 0.8, 0.8, 0.8),
            qCloudDirect = doubleArrayOf(0.8, 0.8, 0.8, 0.8),
            cloudBasePenalty = 0.0,
        )
        val tieRes = engine.routeWithUtility(
            query = "What is the capital of France?",
            lambdaCost = 0.0,
            lambdaLatency = 0.0,
            lambdaDevice = 0.0,
            gammaCascade = 0.0,
            utilityConfig = tieCfg,
        )
        assertEquals(RoutingTarget.LOCAL, tieRes.decision.target)

        // Classifier implements RouterClassifier interface
        val asInterface: RouterClassifier = engine.classifier
        assertEquals(engine.model.modelId, asInterface.modelId)

        // Opt-in CLI utility routing works without disturbing default 21-key v1 CLI
        val cliV1 = RouterCliMain.execute(
            emptyArray(),
            """{"query":"Summarize this short note: Done."}""".toByteArray(Charsets.UTF_8),
        )
        assertEquals(0, cliV1.exitCode)
        val parsedV1 = StrictJsonParser.parse(cliV1.stdout) as StrictJsonObject
        assertEquals(21, parsedV1.entries.size)

        val cliV2 = RouterCliMain.execute(
            emptyArray(),
            """{"query":"How does WebAssembly WASI handle sandboxed filesystem permissions across runtimes?","use_utility_router":true,"preset":"BALANCED"}""".toByteArray(Charsets.UTF_8),
        )
        assertEquals(0, cliV2.exitCode)
        val parsedV2 = StrictJsonParser.parse(cliV2.stdout) as StrictJsonObject
        assertNotNull(parsedV2["utility_breakdown"])
        assertEquals("CLOUD_WEB_RESEARCH", (parsedV2["recommended_cloud_mode"] as StrictJsonString).value)
        assertFalse((parsedV2["bypassed_by_hard_gate"] as StrictJsonBoolean).value)
    }

    @Test
    fun remediationInvariantsCloudAllowedGuardStreamingHardeningConfigValidationAndEmbeddingSafety() {
        val engine = HybridRouterEngine.default()
        val offlineCtx = DeviceContext(
            network = NetworkContext(
                isConnected = false,
                isValidated = false,
                transport = NetworkTransport.NONE,
                downstreamKbps = null,
            ),
        )
        val unloadedCtx = DeviceContext(localEngine = LocalEngineContext(isLoaded = false))

        // Fix 2: cloudAllowed == false ALWAYS returns NONE even when deepen/cascade requested
        val blockedDecisions = listOf(
            engine.route("My SSN is 123-45-6789. Summarize this.", privacyMode = PrivacyMode.STRICT_LOCAL),
            engine.route("My SSN is 123-45-6789. Summarize this.", privacyMode = PrivacyMode.STRICT_LOCAL, deviceContext = unloadedCtx),
            engine.route("What is the spot price of gold today?", deviceContext = offlineCtx),
            engine.route("What is the spot price of gold today?", deviceContext = offlineCtx.copy(localEngine = LocalEngineContext(isLoaded = false))),
            engine.route("   "),
        )
        for (dec in blockedDecisions) {
            assertFalse("Expected cloudAllowed=false for ${dec.primaryReason}", dec.cloudAllowed)
            assertEquals(CloudExecutionMode.NONE, recommendCloudExecutionMode(dec))
            assertEquals(CloudExecutionMode.NONE, recommendCloudExecutionMode(dec, isUserDeepen = true))
            assertEquals(CloudExecutionMode.NONE, recommendCloudExecutionMode(dec, isCascadeEscalation = true))
        }

        // Fix 1: Healthy CPU local-intent utility/latency offload emits LOCAL_* and matches F24
        val cpuCtx = DeviceContext(localEngine = LocalEngineContext(backend = "CPU", isLoaded = true))
        val localTransform = "Summarize this short meeting note into two bullets: Team finished API tests early and deferred dark mode to next sprint."
        for (preset in UtilityPreset.entries) {
            val res = engine.routeWithUtility(localTransform, deviceContext = cpuCtx, preset = preset)
            assertEquals(RoutingTarget.LOCAL, res.decision.target)
            assertEquals(res.recommendedCloudMode, recommendCloudExecutionMode(res.decision))
        }
        val cpuOffload = engine.routeWithUtility(
            "Explain how B-trees keep disk reads shallow compared with binary search trees in a textbook database index.",
            deviceContext = cpuCtx,
            preset = UtilityPreset.QUALITY_FIRST,
        )
        assertEquals(RoutingTarget.CLOUD, cpuOffload.decision.target)
        assertEquals(ReasonCode.LOCAL_SIMPLE_QA, cpuOffload.decision.primaryReason)
        assertEquals(CloudExecutionMode.CLOUD_DIRECT_LLM, cpuOffload.recommendedCloudMode)
        assertEquals(CloudExecutionMode.CLOUD_DIRECT_LLM, recommendCloudExecutionMode(cpuOffload.decision))

        // Fix 4: Monotonic elapsedMs, whitespace prefill, chunking invariance & finalize cloudAllowed guard
        val prompt = "How does WebAssembly WASI handle sandboxed filesystem permissions across runtimes?"
        val healthyDec = engine.route(prompt)
        val offlineDec = engine.route(prompt, deviceContext = offlineCtx)

        val monoMon = StreamingCascadeMonitor(engine.policyDefaults, prompt, 0.2, cloudAllowed = true)
        assertEquals(PrefixCascadeAction.CONTINUE, monoMon.onChunk("Hello ", 5000.0).action)
        assertEquals(PrefixCascadeAction.CONTINUE, monoMon.onChunk("world ", 500.0).action)
        assertEquals(PrefixCascadeAction.CONTINUE, monoMon.onChunk("again ", -10.0).action)
        assertEquals(PrefixCascadeAction.CONTINUE, monoMon.onChunk("cleanly", 5050.0).action)

        val wsMon = StreamingCascadeMonitor(engine.policyDefaults, prompt, 0.2, cloudAllowed = true)
        assertEquals(PrefixCascadeAction.CONTINUE, wsMon.onChunk(" ", 50.0).action)
        assertEquals(PrefixCascadeAction.CONTINUE, wsMon.onChunk("", 4100.0).action)
        assertEquals(PrefixCascadeAction.ABORT_AND_ESCALATE, wsMon.onChunk("", 6000.0).action)
        // Even after prior early abort, finalize() with offline routeDecision MUST NOT escalate!
        val offlineFin = wsMon.finalize(" ", 6050.0, offlineDec)
        assertFalse(offlineFin.shouldEscalate)
        assertEquals(CascadeAction.KEEP_LOCAL_CLOUD_DISALLOWED, offlineFin.action)

        // Single-block unpunctuated 4-gram loop & 26-emoji spam abort immediately
        val loopMon = StreamingCascadeMonitor(engine.policyDefaults, prompt, 0.4, cloudAllowed = true)
        assertEquals(
            PrefixCascadeAction.ABORT_AND_ESCALATE,
            loopMon.onChunk(
                "the quick brown fox jumps over lazy dog the quick brown fox jumps over lazy dog the quick brown fox jumps",
                100.0,
            ).action,
        )
        val emojiMon = StreamingCascadeMonitor(engine.policyDefaults, prompt, 0.4, cloudAllowed = true)
        assertEquals(PrefixCascadeAction.ABORT_AND_ESCALATE, emojiMon.onChunk("\uD83D\uDD25".repeat(26), 100.0).action)

        // 7-chunk vs 8-chunk finalize() parity on identical text + logprob
        val words14 = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
        val m7 = StreamingCascadeMonitor(engine.policyDefaults, prompt, 0.60, cloudAllowed = true)
        val parts7 = listOf("one two ", "three four ", "five six ", "seven eight ", "nine ten ", "eleven twelve ", "thirteen fourteen")
        parts7.forEachIndexed { idx, p -> m7.onChunk(p, (idx + 1) * 20.0, runningMeanTokenLogprob = -2.0) }
        val f7 = m7.finalize(words14, 150.0, healthyDec, meanTokenLogprob = -2.0)

        val m8 = StreamingCascadeMonitor(engine.policyDefaults, prompt, 0.60, cloudAllowed = true)
        val parts8 = listOf("one two ", "three four ", "five six ", "seven ", "eight ", "nine ten ", "eleven twelve ", "thirteen fourteen")
        parts8.forEachIndexed { idx, p -> m8.onChunk(p, (idx + 1) * 20.0, runningMeanTokenLogprob = -2.0) }
        val f8 = m8.finalize(words14, 160.0, healthyDec, meanTokenLogprob = -2.0)
        assertTrue(f7.shouldEscalate)
        assertEquals(f8.action, f7.action)
        assertEquals(f8.cascadeScore, f7.cascadeScore, 1e-12)

        // Fix 6: Direct config constructor invariants
        fun assertThrowsIae(block: () -> Unit) {
            var threw = false
            try {
                block()
            } catch (_: IllegalArgumentException) {
                threw = true
            }
            assertTrue("Expected IllegalArgumentException", threw)
        }
        assertThrowsIae { UtilityPolicyConfig(referenceCloudCostUsd = 0.0) }
        assertThrowsIae { UtilityPolicyConfig(referenceLatencyMs = 0.0) }
        assertThrowsIae { UtilityPolicyConfig(presets = emptyMap()) }
        assertThrowsIae { UtilityPresetWeights(-0.1, 0.04, 0.2, 0.09) }
        assertThrowsIae { StreamingCascadeConfig(checkpointChunkInterval = 0) }
        assertThrowsIae { StreamingCascadeConfig(checkpointCharStride = 0) }
        assertThrowsIae { StreamingCascadeConfig(maxPrefillStallMs = 0.0) }

        // Fix 7: l2Normalize extreme scale, min temperature, verifyCanary/predict fault isolation
        val invSqrt2 = 1.0 / kotlin.math.sqrt(2.0)
        val huge = l2Normalize(doubleArrayOf(1e200, 1e200, 0.0, 0.0))
        assertEquals(invSqrt2, huge[0], 1e-15)
        assertEquals(invSqrt2, huge[1], 1e-15)
        val tiny = l2Normalize(doubleArrayOf(1e-200, 1e-200, 0.0, 0.0))
        assertEquals(invSqrt2, tiny[0], 1e-15)
        assertEquals(invSqrt2, tiny[1], 1e-15)

        assertThrowsIae {
            EmbeddingHeadSpec(
                modelId = "tiny-temp",
                embeddingDim = 4,
                temperature = 1e-308,
                intercepts = doubleArrayOf(0.0, 0.0, 0.0, 0.0),
                embeddingWeights = List(4) { DoubleArray(4) },
            )
        }

        val head = EmbeddingHeadSpec(
            modelId = "h",
            embeddingDim = 4,
            temperature = 1.0,
            intercepts = doubleArrayOf(0.0, 0.0, 0.0, 0.0),
            embeddingWeights = listOf(
                doubleArrayOf(1.0, 0.0, 0.0, 0.0),
                doubleArrayOf(0.0, 1.0, 0.0, 0.0),
                doubleArrayOf(0.0, 0.0, 1.0, 0.0),
                doubleArrayOf(0.0, 0.0, 0.0, 1.0),
            ),
            canaryText = "c",
            canaryEmbedding = doubleArrayOf(1.0, 0.0, 0.0, 0.0),
        )
        val nanProvider = object : SemanticEmbeddingProvider {
            override val providerId = "nan"
            override val embeddingDimension = 4
            override val isAvailable = true
            override fun embed(text: String) = doubleArrayOf(Double.NaN, 0.0, 0.0, 0.0)
        }
        val throwingProvider = object : SemanticEmbeddingProvider {
            override val providerId = "boom"
            override val embeddingDimension = 4
            override val isAvailable = true
            override fun embed(text: String): DoubleArray = throw RuntimeException("JNI error")
        }
        val wrongDimProvider = object : SemanticEmbeddingProvider {
            override val providerId = "bad_dim"
            override val embeddingDimension = 2
            override val isAvailable = true
            override fun embed(text: String) = doubleArrayOf(1.0, 0.0)
        }
        for (prov in listOf(nanProvider, throwingProvider, wrongDimProvider)) {
            val clf = EmbeddingLinearRouterClassifier(head, prov, fallbackClassifier = engine.classifier)
            assertFalse(clf.verifyCanary())
            val pred = clf.predict("What is today's Bitcoin price?")
            assertEquals(engine.model.modelId, pred.modelId)
        }
    }
}
