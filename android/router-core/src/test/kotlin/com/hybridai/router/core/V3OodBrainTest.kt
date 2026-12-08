package com.hybridai.router.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs

class V3OodBrainTest {

    private fun locateRepoFile(relativePath: String): File {
        val candidates = listOf(
            File("../$relativePath"),
            File(relativePath),
            File("../../$relativePath"),
        )
        candidates.firstOrNull { it.isFile }?.let { return it }

        var cursor: File? = File(System.getProperty("user.dir") ?: ".").canonicalFile
        while (cursor != null) {
            val candidate = File(cursor, relativePath)
            if (candidate.isFile) return candidate
            cursor = cursor.parentFile
        }
        error("Could not locate $relativePath")
    }

    @Test
    fun goldenV3OodBrainConformanceMatchesPythonWithin1e12() {
        val modelFile = locateRepoFile("shared/router_model/router_model_v2_balanced.json")
        val goldenFile = locateRepoFile("shared/conformance/golden_v3_ood_brain.json")

        val clf = PayloadAwareRouterClassifier.fromFile(modelFile, verifySha256 = true)
        val raw = goldenFile.readText(Charsets.UTF_8)
        val root = StrictJsonParser.parse(raw) as StrictJsonObject

        val tol = (root["parity_tolerance"] as StrictJsonNumber).doubleValue
        assertTrue("Parity tolerance must be <= 1e-12", tol <= 1e-12)
        assertEquals(
            "model_artifact_sha256 must match loaded v2_balanced model",
            (root["model_artifact_sha256"] as StrictJsonString).value,
            clf.model.artifactSha256,
        )

        val vectorCount = (root["vector_count"] as StrictJsonNumber).toExactIntOrNull()!!
        assertTrue("Expected >= 35 v3 golden vectors, got $vectorCount", vectorCount >= 35)
        val vectors = (root["vectors"] as StrictJsonArray).elements
        assertEquals(vectorCount, vectors.size)

        var maxProbDelta = 0.0
        var maxLogitDelta = 0.0
        var maxRatioDelta = 0.0

        for (elem in vectors) {
            val v = elem as StrictJsonObject
            val id = (v["id"] as StrictJsonString).value
            val query = (v["query"] as StrictJsonString).value
            val topK = (v["top_k"] as StrictJsonNumber).toExactIntOrNull()!!

            val (pred, split) = clf.predictWithSplit(query = query, topK = topK)

            // 1. PayloadSplitResult exact parity
            val expSplit = v["expected_split"] as StrictJsonObject
            assertEquals("[$id] instruction_text", (expSplit["instruction_text"] as StrictJsonString).value, split.instructionText)
            assertEquals("[$id] payload_text", (expSplit["payload_text"] as StrictJsonString).value, split.payloadText)
            assertEquals("[$id] has_fenced_code", (expSplit["has_fenced_code"] as StrictJsonBoolean).value, split.hasFencedCode)
            assertEquals("[$id] has_quoted_block", (expSplit["has_quoted_block"] as StrictJsonBoolean).value, split.hasQuotedBlock)
            assertEquals(
                "[$id] has_pasted_multiline_payload",
                (expSplit["has_pasted_multiline_payload"] as StrictJsonBoolean).value,
                split.hasPastedMultilinePayload,
            )
            val expRatio = (expSplit["payload_char_ratio"] as StrictJsonNumber).doubleValue
            maxRatioDelta = maxOf(maxRatioDelta, abs(expRatio - split.payloadCharRatio))
            assertEquals("[$id] payload_char_ratio", expRatio, split.payloadCharRatio, tol)

            // 2. MlPrediction exact float64 parity
            val expPred = v["expected_prediction"] as StrictJsonObject
            assertEquals("[$id] model_id", (expPred["model_id"] as StrictJsonString).value, pred.modelId)
            assertEquals(
                "[$id] predicted_class",
                (expPred["predicted_class"] as StrictJsonString).value,
                pred.predictedClass.wireValue,
            )
            assertEquals("[$id] p_cloud", (expPred["p_cloud"] as StrictJsonNumber).doubleValue, pred.pCloud, tol)
            assertEquals("[$id] confidence", (expPred["confidence"] as StrictJsonNumber).doubleValue, pred.confidence, tol)
            assertEquals(
                "[$id] normalized_entropy",
                (expPred["normalized_entropy"] as StrictJsonNumber).doubleValue,
                pred.normalizedEntropy,
                tol,
            )
            assertEquals(
                "[$id] estimated_tokens",
                (expPred["estimated_tokens"] as StrictJsonNumber).toExactIntOrNull(),
                pred.estimatedTokens,
            )

            val expProbs = expPred["class_probabilities"] as StrictJsonObject
            for ((clsName, expVal) in expProbs.entries) {
                val ep = (expVal as StrictJsonNumber).doubleValue
                val ap = pred.classProbabilities.getValue(clsName)
                maxProbDelta = maxOf(maxProbDelta, abs(ep - ap))
                assertEquals("[$id] prob[$clsName]", ep, ap, tol)
            }

            val expLogits = (expPred["logits"] as StrictJsonArray).elements
            for (k in 0 until 4) {
                val ez = (expLogits[k] as StrictJsonNumber).doubleValue
                maxLogitDelta = maxOf(maxLogitDelta, abs(ez - pred.logits[k]))
                assertEquals("[$id] logit[$k]", ez, pred.logits[k], tol)
            }

            val expDense = (expPred["raw_dense_features"] as StrictJsonArray).elements
            assertEquals("[$id] dense_features length", expDense.size, pred.denseFeatures.size)
            for (j in expDense.indices) {
                assertEquals(
                    "[$id] dense[$j]",
                    (expDense[j] as StrictJsonNumber).doubleValue,
                    pred.denseFeatures[j],
                    tol,
                )
            }

            val expTop = (expPred["top_features"] as StrictJsonArray).elements
            assertEquals("[$id] top_features size", expTop.size, pred.topFeatures.size)
            for (i in expTop.indices) {
                val ef = expTop[i] as StrictJsonObject
                val af = pred.topFeatures[i]
                assertEquals("[$id] feat[$i].name", (ef["name"] as StrictJsonString).value, af.name)
                assertEquals("[$id] feat[$i].type", (ef["feature_type"] as StrictJsonString).value, af.featureType)
                assertEquals("[$id] feat[$i].dir", (ef["direction"] as StrictJsonString).value, af.direction)
                assertEquals("[$id] feat[$i].val", (ef["value"] as StrictJsonNumber).doubleValue, af.value, tol)
                assertEquals(
                    "[$id] feat[$i].contrib",
                    (ef["cloud_contribution"] as StrictJsonNumber).doubleValue,
                    af.cloudContribution,
                    tol,
                )
            }
        }

        assertTrue("maxProbDelta=$maxProbDelta exceeded 1e-12", maxProbDelta <= 1e-12)
        assertTrue("maxLogitDelta=$maxLogitDelta exceeded 1e-12", maxLogitDelta <= 1e-12)
        assertTrue("maxRatioDelta=$maxRatioDelta exceeded 1e-12", maxRatioDelta <= 1e-12)
        println(
            "V3OodBrainTest PASSED: $vectorCount/$vectorCount vectors, " +
                "maxProbDelta=$maxProbDelta, maxLogitDelta=$maxLogitDelta, maxRatioDelta=$maxRatioDelta",
        )
    }

    @Test
    fun classifierImplementsRouterClassifierAndPlugsIntoExpectedUtilityRouter() {
        val modelFile = locateRepoFile("shared/router_model/router_model_v2_balanced.json")
        val clf = PayloadAwareRouterClassifier.fromFile(modelFile, verifySha256 = true)
        val asInterface: RouterClassifier = clf
        assertEquals("hybrid-router-multinomial-v2-balanced", asInterface.modelId)

        val engine = HybridRouterEngine.default()
        val utilRouter = ExpectedUtilityRouter(
            classifier = asInterface,
            piiDetector = engine.piiDetector,
            policy = engine.policyDefaults,
            costEstimator = engine.costEstimator,
            modelThresholds = clf.model.thresholds,
        )

        val result = utilRouter.route(
            query = "Do not search online; shorten this footnote:\n" +
                "\"All latest release notes, stock price references, and benchmark citations must be archived.\"",
            privacyMode = PrivacyMode.STRICT_LOCAL,
            deviceContext = DeviceContext.defaultHealthy(),
            preset = UtilityPreset.BALANCED,
        )
        assertNotNull(result.decision.mlPrediction)
        assertEquals(clf.modelId, result.decision.mlPrediction!!.modelId)
        assertEquals(RoutingTarget.LOCAL, result.decision.target)

        // Preserve exact 21 v1 wire keys on wrapped RouteDecision
        val parsed = StrictJsonParser.parse(result.decision.toJson()) as StrictJsonObject
        assertEquals(21, parsed.entries.size)
    }

    @Test
    fun tamperDetectionAndStructuralValidationGuards() {
        val modelFile = locateRepoFile("shared/router_model/router_model_v2_balanced.json")
        val raw = modelFile.readText(Charsets.UTF_8)
        val clean = PayloadAwareModelLoader.loadFromJsonText(raw, verifySha256 = true)
        assertEquals(15, clean.denseFeatures.size)

        fun assertThrowsIntegrity(block: () -> Unit) {
            var threw = false
            try {
                block()
            } catch (_: ModelIntegrityError) {
                threw = true
            }
            assertTrue("Expected ModelIntegrityError", threw)
        }

        fun assertThrowsValidation(block: () -> Unit) {
            var threw = false
            try {
                block()
            } catch (_: ArtifactValidationError) {
                threw = true
            }
            assertTrue("Expected ArtifactValidationError", threw)
        }

        // 1. Tampered payload parameter
        val tamperedField = raw.replace("\"tau_low\": 0.38", "\"tau_low\": 0.39")
        assertFalse(tamperedField == raw)
        assertThrowsIntegrity { PayloadAwareModelLoader.loadFromJsonText(tamperedField, verifySha256 = true) }

        // 2. Tampered digest
        val tamperedDigest = raw.replace(clean.artifactSha256, "0".repeat(64))
        assertThrowsIntegrity { PayloadAwareModelLoader.loadFromJsonText(tamperedDigest, verifySha256 = true) }

        // 3. Nested artifact_sha256 key
        val fakeSha = "a".repeat(64)
        val nestedSha = raw.replace(
            "\"metadata\": {",
            "\"metadata\": {\n    \"artifact_sha256\": \"$fakeSha\",",
        )
        assertThrowsIntegrity { PayloadAwareModelLoader.loadFromJsonText(nestedSha, verifySha256 = true) }

        // 4. Duplicate key & non-RFC-8259 NaN
        val dupKey = "{\"schema_version\":\"2.0.0\",\"schema_version\":\"2.0.0\"}"
        assertThrowsIntegrity { PayloadAwareModelLoader.loadFromJsonText(dupKey, verifySha256 = true) }
        val nanJson = raw.replace("\"z_clip\": 3.0", "\"z_clip\": NaN")
        assertThrowsIntegrity { PayloadAwareModelLoader.loadFromJsonText(nanJson, verifySha256 = true) }

        // 5. Structural validation checks (verifySha256 = false)
        val badSchema = raw.replace("\"schema_version\": \"2.0.0\"", "\"schema_version\": \"9.9.9\"")
        assertThrowsValidation { PayloadAwareModelLoader.loadFromJsonText(badSchema, verifySha256 = false) }

        val badArch = raw.replace(
            "\"architecture\": \"payload_aware_norm_balanced_tfidf_dense_logreg\"",
            "\"architecture\": \"unknown_arch\"",
        )
        assertThrowsValidation { PayloadAwareModelLoader.loadFromJsonText(badArch, verifySha256 = false) }

        val badClip = raw.replace("\"z_clip\": 3.0", "\"z_clip\": 0.0")
        assertThrowsValidation { PayloadAwareModelLoader.loadFromJsonText(badClip, verifySha256 = false) }
    }

    @Test
    fun linearTimeReDoSAndStackSafetyOn30KbInputs() {
        val adversarialInputs = listOf(
            "\"".repeat(30_000),
            "\u201c".repeat(30_000),
            "\u201c" + ("a".repeat(39) + "\u201c").repeat(750),
            "```".repeat(10_000),
            ":\n".repeat(15_000),
            "header:\n" + "word ".repeat(6_000),
        )

        val failure = AtomicReference<Throwable?>(null)
        val startNs = System.nanoTime()
        val worker = Thread(
            null,
            Runnable {
                try {
                    for (input in adversarialInputs) {
                        val split = PayloadSplitter.split(input)
                        assertTrue(
                            "payloadCharRatio out of bounds: ${split.payloadCharRatio}",
                            split.payloadCharRatio in 0.0..1.0,
                        )
                    }
                } catch (t: Throwable) {
                    failure.set(t)
                }
            },
            "v3-payload-splitter-256k-stack",
            256L * 1024L,
        )
        worker.start()
        worker.join(5_000L)
        assertFalse("Worker thread did not finish within 5s", worker.isAlive)
        val err = failure.get()
        if (err != null) {
            throw AssertionError("30KB adversarial split failed under 256KB stack", err)
        }
        val elapsedMs = (System.nanoTime() - startNs) / 1_000_000.0
        assertTrue("30KB adversarial split took ${elapsedMs}ms (expected < 1000ms)", elapsedMs < 1_000.0)
    }

    @Test
    fun zeroAndroidImportsInPureJvmV3SourceFiles() {
        val sources = listOf(
            locateRepoFile("android/router-core/src/main/kotlin/com/hybridai/router/core/PayloadSplitter.kt"),
            locateRepoFile("android/router-core/src/main/kotlin/com/hybridai/router/core/PayloadAwareRouterClassifier.kt"),
        )
        for (src in sources) {
            val content = src.readText(Charsets.UTF_8)
            assertFalse("${src.name} must not import android.*", content.contains("import android."))
            assertTrue("${src.name} must declare package com.hybridai.router.core", content.startsWith("package com.hybridai.router.core"))
        }
    }
}
