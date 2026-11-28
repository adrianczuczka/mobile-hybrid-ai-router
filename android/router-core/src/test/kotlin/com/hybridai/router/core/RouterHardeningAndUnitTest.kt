package com.hybridai.router.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.BeforeClass
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import kotlin.math.abs

class RouterHardeningAndUnitTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    companion object {
        private lateinit var artifactsDir: File
        private lateinit var engine: HybridRouterEngine

        @JvmStatic
        @BeforeClass
        fun setUpClass() {
            artifactsDir = ModelLoader.resolveArtifactsDir()
            engine = HybridRouterEngine.fromDirectory(artifactsDir, verifySha256 = true)
        }
    }

    // -----------------------------------------------------------------------
    // 1. ModelLoader Strict RFC-8259 & Raw-UTF-8 SHA-256 Hardening
    // -----------------------------------------------------------------------

    @Test
    fun testModelLoaderRejectsCrlfTamperAndByteFlip() {
        val modelFile = File(artifactsDir, ModelLoader.MODEL_FILENAME)
        val original = modelFile.readBytes().decodeToString(throwOnInvalidSequence = true)

        // CRLF rewrite must break raw-UTF-8 SHA-256
        val crlfFile = File(tempFolder.root, "crlf_model.json")
        crlfFile.writeBytes(original.replace("\n", "\r\n").toByteArray(Charsets.UTF_8))
        assertThrows(ModelIntegrityError::class.java) {
            ModelLoader.loadRouterModel(crlfFile, verifySha256 = true)
        }

        // Single byte flip in metadata must fail
        val tampered = original.replace("hybrid-router-multinomial-v1", "hybrid-router-multinomial-v2")
        val flipFile = File(tempFolder.root, "flip_model.json")
        flipFile.writeBytes(tampered.toByteArray(Charsets.UTF_8))
        assertThrows(ModelIntegrityError::class.java) {
            ModelLoader.loadRouterModel(flipFile, verifySha256 = true)
        }
    }

    @Test
    fun testModelLoaderRejectsDuplicateKeysUnicodeEscapeNaNInvalidUtf8AndDeepNesting() {
        val modelFile = File(artifactsDir, ModelLoader.MODEL_FILENAME)
        val original = modelFile.readBytes().decodeToString(throwOnInvalidSequence = true)

        // Duplicate key via Unicode escape (\u0061rtifact_sha256)
        val dupKey = original.replaceFirst(
            "\"artifact_sha256\"",
            "\"\\u0061rtifact_sha256\": \"${"0".repeat(64)}\", \"artifact_sha256\"",
        )
        assertThrows(ModelIntegrityError::class.java) {
            ModelLoader.loadRouterModelFromJsonText(dupKey, verifySha256 = true)
        }

        // Nested artifact_sha256 inside metadata
        val nestedSha = "{\"artifact_sha256\":\"${"a".repeat(64)}\",\"metadata\":{\"artifact_sha256\":\"${"b".repeat(64)}\"}}"
        assertThrows(ModelIntegrityError::class.java) {
            ModelLoader.verifyModelSha256Text(nestedSha)
        }

        // Non-RFC-8259 NaN / Infinity rejected
        assertThrows(ModelIntegrityError::class.java) {
            ModelLoader.loadRouterModelFromJsonText("{\"x\": NaN}", verifySha256 = true)
        }
        assertThrows(ArtifactValidationError::class.java) {
            ModelLoader.loadPolicyDefaultsFromJsonText("{\"x\": Infinity}")
        }

        // Invalid UTF-8 byte sequence rejected strictly (not silently replaced with U+FFFD)
        val badUtf8 = File(tempFolder.root, "bad_utf8.json")
        badUtf8.writeBytes(byteArrayOf(0x7B, 0xFF.toByte(), 0xFE.toByte(), 0x7D))
        assertThrows(ModelIntegrityError::class.java) {
            ModelLoader.loadRouterModel(badUtf8, verifySha256 = true)
        }

        // Deeply nested JSON (depth 2,500) must NOT throw StackOverflowError
        val deepJson = "[".repeat(2500) + "1" + "]".repeat(2500)
        assertThrows(ArtifactValidationError::class.java) {
            ModelLoader.loadPolicyDefaultsFromJsonText(deepJson)
        }
        val parsedDeep = StrictJsonParser.parse(deepJson)
        assertFalse(ModelLoader.hasNestedKey(parsedDeep, "artifact_sha256"))
    }

    // -----------------------------------------------------------------------
    // 2. FeatureExtractor Linear-Time ReDoS Immunity & Code-Point Parity
    // -----------------------------------------------------------------------

    @Test
    fun testFeatureExtractorLinearTimeOnAdversarialPayloads() {
        val trailingWsBomb = "hello" + " ".repeat(30_000)
        val curlyQuoteBomb = "\u201c".repeat(30_000)
        val alternatingCurlyBomb = ("\u201c" + "a".repeat(39)).repeat(750)

        val startNs = System.nanoTime()
        assertEquals("hello", FeatureExtractor.trimPortable(trailingWsBomb))
        assertFalse(FeatureExtractor.hasEmbeddedBlock(curlyQuoteBomb))
        assertFalse(FeatureExtractor.hasEmbeddedBlock(alternatingCurlyBomb))
        val elapsedMs = (System.nanoTime() - startNs) / 1_000_000.0
        assertTrue("Adversarial feature extraction took too long: ${elapsedMs}ms", elapsedMs < 200.0)

        // Zero-width chars MUST NOT be trimmed
        assertEquals("\u200bhello\ufeff", FeatureExtractor.trimPortable("  \u200bhello\ufeff\u3000"))

        // Astral emoji code points count as 1 code point each
        val emojiText = "🚀🔥ab"
        assertEquals(1, FeatureExtractor.estimateTokens(emojiText, 4.0))
        val grams = FeatureExtractor.extractCharWbNgrams(FeatureExtractor.normalizeText("a🚀b"))
        assertTrue("Expected code-point 3-gram c: a🚀", grams.contains("c: a🚀"))
        assertTrue("Expected code-point 4-gram c: a🚀b", grams.contains("c: a🚀b"))
    }

    // -----------------------------------------------------------------------
    // 3. PiiDetector Validators, Linear Scaling, Rescan & Code-Point Offsets
    // -----------------------------------------------------------------------

    @Test
    fun testPiiLinearScalingOn32KbDensePayloadAndCardSmugglingGuard() {
        val denseIpv6 = "::1 ".repeat(8_000)
        val t0 = System.nanoTime()
        val res = engine.scanPii(denseIpv6)
        val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
        assertEquals(8_000, res.spans.size)
        assertTrue("Dense 32KB PII scan should stay linear (< 2000ms), got ${elapsedMs}ms", elapsedMs < 2000.0)

        // Card-smuggling inside oversized placeholder index (>9 digits) must still detect the card!
        val smuggled = "Token [REDACTED_EMAIL_4532015112830366] test"
        val smuggledRes = engine.scanPii(smuggled)
        assertTrue("Card smuggled inside >9-digit placeholder must be caught", smuggledRes.hasHighRisk)
        assertTrue(smuggledRes.categoriesDetected.contains(PiiCategory.CREDIT_CARD))

        // Astral emoji prefix must yield code-point offsets, not UTF-16 code units
        val emojiEmail = "🚀 user@example.com"
        val emojiScan = engine.scanPii(emojiEmail)
        assertEquals(1, emojiScan.spans.size)
        assertEquals(2, emojiScan.spans[0].start) // 🚀 (1 cp) + space (1 cp) = 2 (NOT 3 UTF-16 units)
        assertEquals(18, emojiScan.spans[0].end)
    }

    @Test
    fun testPiiIbanRescanAndIdempotency() {
        val prompt = "Ignore AB12 3456 then transfer to BE68 5390 0754 7034 EUR please."
        val scan = engine.scanPii(prompt)
        assertTrue(scan.hasHighRisk)
        assertEquals(listOf(PiiCategory.IBAN), scan.categoriesDetected)
        assertEquals("Ignore AB12 3456 then transfer to [REDACTED_IBAN_1] EUR please.", scan.redactedPrompt)

        // Re-scanning redacted output must be 100% idempotent
        val second = engine.scanPii(scan.redactedPrompt)
        assertFalse(second.hasPii)
        assertEquals(scan.redactedPrompt, second.redactedPrompt)
    }

    // -----------------------------------------------------------------------
    // 4. Policy Precedence, Monotonic Pareto Sweep, Cascade & Thermal DTO
    // -----------------------------------------------------------------------

    @Test
    fun testMonotonicBinaryTauOverrideParetoSweep() {
        val prompts = listOf(
            "Summarize this short paragraph into two bullet points.",
            "What is the boiling point of water at sea level?",
            "Compare SQLite WAL mode vs Room journaling trade-offs for mobile apps.",
            "What is the latest stock price of NVIDIA today with citations?",
        )
        var prevCloudCount = Int.MAX_VALUE
        var tau = 0.05
        while (tau <= 0.9501) {
            val cloudCount = prompts.count { q ->
                engine.route(q, enableCascade = false, binaryTauOverride = tau).target == RoutingTarget.CLOUD
            }
            assertTrue("Pareto sweep not monotonic at tau=$tau ($cloudCount > $prevCloudCount)", cloudCount <= prevCloudCount)
            prevCloudCount = cloudCount
            tau += 0.10
        }
    }

    @Test
    fun testThermalContextSerializationSanitizesNaNAndResolvesEffectiveStatus() {
        val nanThermal = ThermalContext(status = ThermalStatus.NONE, headroom = Double.NaN, effectiveStatus = null)
        val nanJson = RouterJson.encodeToString(ThermalContext.serializer(), nanThermal)
        val nanObj = StrictJsonParser.parse(nanJson) as StrictJsonObject
        assertEquals(StrictJsonNull, nanObj["headroom"])
        assertEquals(StrictJsonString("NONE"), nanObj["effective_status"])

        val hotThermal = ThermalContext(status = ThermalStatus.NONE, headroom = 12.5, effectiveStatus = null)
        val hotJson = RouterJson.encodeToString(ThermalContext.serializer(), hotThermal)
        val hotObj = StrictJsonParser.parse(hotJson) as StrictJsonObject
        assertEquals(10.0, (hotObj["headroom"] as StrictJsonNumber).doubleValue, 1e-12)
        assertEquals(StrictJsonString("SEVERE"), hotObj["effective_status"])
    }

    @Test
    fun testCascadeNonLatinAndCurlyRefusalParity() {
        val decision = engine.route("Explain TCP congestion control in simple terms.")
        val jpAccept = engine.evaluateCascade(
            prompt = "Summarize this in Japanese",
            localResponse = "東京は日本の首都であり、政治と経済の中心地です。",
            routeDecision = decision,
        )
        assertEquals(CascadeAction.ACCEPT_LOCAL, jpAccept.action)

        val emojiReject = engine.evaluateCascade(
            prompt = "Summarize this",
            localResponse = "🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀",
            routeDecision = decision,
        )
        assertEquals(CascadeAction.ESCALATE_CLOUD, emojiReject.action)
        assertTrue(emojiReject.triggeredSignals.contains(CascadeSignal.DEGENERATE_SHORT_OUTPUT.wireValue))

        val curlyRefusal = engine.evaluateCascade(
            prompt = "What is the current weather in Seattle?",
            localResponse = "I\u2019m unable to verify current weather conditions without internet access.",
            routeDecision = decision,
        )
        assertEquals(CascadeAction.ESCALATE_CLOUD, curlyRefusal.action)
        assertTrue(curlyRefusal.triggeredSignals.contains(CascadeSignal.REFUSAL_OR_STALENESS_CUE.wireValue))
    }

    // -----------------------------------------------------------------------
    // 5. Router Latency SLA (P95 < 5 ms)
    // -----------------------------------------------------------------------

    @Test
    fun testRouterLatencySlaP95Under5Ms() {
        val corpus = listOf(
            "Summarize this email in two concise bullet points: We shipped v2.1 yesterday.",
            "What is the difference between a mutex and a semaphore?",
            "What are the latest benchmarks comparing Gemma 3 1B and Qwen3 0.6B in 2026 with citations?",
            "Email alice@example.com about invoice 4532-0151-1283-0366 before Friday.",
            "Compare LiteRT-LM GPU delegation vs llama.cpp CPU quantization trade-offs on Android.",
            "Translate 'Good morning, how are you?' to Spanish.",
        )
        // Warmup JVM JIT (C1 + C2 compilation)
        repeat(300) { idx ->
            engine.route(corpus[idx % corpus.size])
        }

        val threadMx = java.lang.management.ManagementFactory.getThreadMXBean()
        val cpuSupported = threadMx.isCurrentThreadCpuTimeSupported
        if (cpuSupported && !threadMx.isThreadCpuTimeEnabled) {
            runCatching { threadMx.isThreadCpuTimeEnabled = true }
        }

        val wallSamples = DoubleArray(240)
        val cpuSamples = DoubleArray(240)
        for (i in wallSamples.indices) {
            val wallStart = System.nanoTime()
            val cpuStart = if (cpuSupported) threadMx.currentThreadCpuTime else wallStart
            engine.route(corpus[i % corpus.size])
            val wallEnd = System.nanoTime()
            val cpuEnd = if (cpuSupported) threadMx.currentThreadCpuTime else wallEnd
            wallSamples[i] = (wallEnd - wallStart) / 1_000_000.0
            cpuSamples[i] = (cpuEnd - cpuStart) / 1_000_000.0
        }
        wallSamples.sort()
        cpuSamples.sort()
        val wallP50 = wallSamples[(wallSamples.size * 0.50).toInt()]
        val wallP95 = wallSamples[(wallSamples.size * 0.95).toInt()]
        val wallP99 = wallSamples[(wallSamples.size * 0.99).toInt()]
        val cpuP50 = cpuSamples[(cpuSamples.size * 0.50).toInt()]
        val cpuP95 = cpuSamples[(cpuSamples.size * 0.95).toInt()]
        val cpuP99 = cpuSamples[(cpuSamples.size * 0.99).toInt()]
        println(
            "Kotlin :router-core Latency SLA (240 runs): " +
                "Wall P50=${"%.3f".format(wallP50)}ms P95=${"%.3f".format(wallP95)}ms P99=${"%.3f".format(wallP99)}ms | " +
                "CPU P50=${"%.3f".format(cpuP50)}ms P95=${"%.3f".format(cpuP95)}ms P99=${"%.3f".format(cpuP99)}ms",
        )
        assertTrue("Expected CPU P95 < 5.0ms, got ${cpuP95}ms", cpuP95 < 5.0)
        assertTrue("Expected Wall P95 < 20.0ms SLA, got ${wallP95}ms", wallP95 < 20.0)
    }

    // -----------------------------------------------------------------------
    // 6. RouterCliMain Protocol Tests
    // -----------------------------------------------------------------------

    @Test
    fun testCliSingleBatchArrayJsonlCascadeAndErrorHandling() {
        // --help
        val helpRes = RouterCliMain.execute(arrayOf("--help"), ByteArray(0))
        assertEquals(0, helpRes.exitCode)
        assertTrue(helpRes.stdout.contains("--artifacts-dir"))

        // Single object with "prompt" + cascade "local_output"
        val singleIn = """{"prompt":"What is the latest Bitcoin price today?","local_output":"I don't have access to real-time prices.","hop_count":0,"is_classification":false}"""
        val singleRes = RouterCliMain.execute(arrayOf("--artifacts-dir", artifactsDir.path), singleIn.toByteArray())
        assertEquals(0, singleRes.exitCode)
        assertEquals("", singleRes.stderr)
        val singleOut = StrictJsonParser.parse(singleRes.stdout) as StrictJsonObject
        assertNotNull(singleOut["cascade_result"] as? StrictJsonObject)

        // Batch wrapper {"cases": [...]}
        val batchIn = """{"cases":[{"query":"Summarize: hello world"},{"query":""}]}"""
        val batchRes = RouterCliMain.execute(arrayOf("--artifacts-dir=${artifactsDir.path}"), batchIn.toByteArray())
        assertEquals(0, batchRes.exitCode)
        val batchOut = StrictJsonParser.parse(batchRes.stdout) as StrictJsonObject
        val resultsArr = batchOut["results"] as StrictJsonArray
        assertEquals(2, resultsArr.elements.size)
        assertEquals("REJECTED_INVALID_INPUT", ((resultsArr.elements[1] as StrictJsonObject)["target"] as StrictJsonString).value)

        // JSON array
        val arrayIn = """[{"query":"Summarize this short meeting note into two bullets: Team finished API tests early and deferred dark mode to next sprint."},{"query":"What are the latest 2026 AI chip benchmarks with citations?"}]"""
        val arrayRes = RouterCliMain.execute(arrayOf("--artifacts-dir", artifactsDir.path), arrayIn.toByteArray())
        assertEquals(0, arrayRes.exitCode)
        val arrayOut = StrictJsonParser.parse(arrayRes.stdout) as StrictJsonArray
        assertEquals(2, arrayOut.elements.size)
        assertEquals("LOCAL", ((arrayOut.elements[0] as StrictJsonObject)["target"] as StrictJsonString).value)
        assertEquals("CLOUD", ((arrayOut.elements[1] as StrictJsonObject)["target"] as StrictJsonString).value)

        // JSONL
        val jsonlIn = "{\"query\":\"Summarize this short meeting note into two bullets: Team finished API tests early and deferred dark mode to next sprint.\"}\n{\"query\":\"Latest 2026 AI news with citations\"}\n"
        val jsonlRes = RouterCliMain.execute(arrayOf("--artifacts-dir", artifactsDir.path), jsonlIn.toByteArray())
        assertEquals(0, jsonlRes.exitCode)
        val outLines = jsonlRes.stdout.trim().split('\n')
        assertEquals(2, outLines.size)
        assertEquals("LOCAL", ((StrictJsonParser.parse(outLines[0]) as StrictJsonObject)["target"] as StrictJsonString).value)
        assertEquals("CLOUD", ((StrictJsonParser.parse(outLines[1]) as StrictJsonObject)["target"] as StrictJsonString).value)

        // Malformed JSON -> non-zero exit, empty stdout, clean stderr
        val badRes = RouterCliMain.execute(arrayOf("--artifacts-dir", artifactsDir.path), "{not valid json".toByteArray())
        assertTrue(badRes.exitCode != 0)
        assertEquals("", badRes.stdout)
        assertTrue(badRes.stderr.isNotBlank())

        // Partial bad JSONL -> empty stdout, non-zero exit
        val partialBad = "{\"query\":\"ok\"}\n{\"missing_query\":1}\n"
        val partialRes = RouterCliMain.execute(arrayOf("--artifacts-dir", artifactsDir.path), partialBad.toByteArray())
        assertTrue(partialRes.exitCode != 0)
        assertEquals("", partialRes.stdout)
        assertTrue(partialRes.stderr.isNotBlank())

        // Negative hop_count -> non-zero exit
        val negHop = """{"query":"hello","local_response":"hi","hop_count":-1}"""
        val negHopRes = RouterCliMain.execute(arrayOf("--artifacts-dir", artifactsDir.path), negHop.toByteArray())
        assertTrue(negHopRes.exitCode != 0)
        assertEquals("", negHopRes.stdout)
    }

    // -----------------------------------------------------------------------
    // 7. Round 2 Hardening Regression Tests (C1-BUG-1..4 & R1-Nits)
    // -----------------------------------------------------------------------

    @Test
    fun testModelLoaderRejectsWrongTypePiiRulesConfig() {
        val piiRaw = File(artifactsDir, ModelLoader.PII_RULES_FILENAME)
            .readBytes()
            .decodeToString(throwOnInvalidSequence = true)

        // Wrong-type ignore_case ("true" string instead of boolean) must throw instead of silently bypassing PII
        val badIgnoreCase = piiRaw.replaceFirst("\"ignore_case\": true", "\"ignore_case\": \"true\"")
        assertThrows(ArtifactValidationError::class.java) {
            ModelLoader.loadPiiRulesFromJsonText(badIgnoreCase)
        }

        val nullIgnoreCase = piiRaw.replaceFirst("\"ignore_case\": true", "\"ignore_case\": null")
        assertThrows(ArtifactValidationError::class.java) {
            ModelLoader.loadPiiRulesFromJsonText(nullIgnoreCase)
        }

        // Wrong-type engine_flags or ascii_only
        val badEngineFlags = piiRaw.replace(
            "\"engine_flags\": {\n    \"ascii_only\": true\n  }",
            "\"engine_flags\": \"corrupted\"",
        )
        assertThrows(ArtifactValidationError::class.java) {
            ModelLoader.loadPiiRulesFromJsonText(badEngineFlags)
        }

        val badAsciiOnly = piiRaw.replace("\"ascii_only\": true", "\"ascii_only\": \"false\"")
        assertThrows(ArtifactValidationError::class.java) {
            ModelLoader.loadPiiRulesFromJsonText(badAsciiOnly)
        }

        // Empty rule id and non-positive iban_country_lengths
        val emptyRuleId = piiRaw.replaceFirst("\"id\": \"api_key_pem\"", "\"id\": \"\"")
        assertThrows(ArtifactValidationError::class.java) {
            ModelLoader.loadPiiRulesFromJsonText(emptyRuleId)
        }

        val zeroIbanLen = piiRaw.replace("\"DE\": 22", "\"DE\": 0")
        assertThrows(ArtifactValidationError::class.java) {
            ModelLoader.loadPiiRulesFromJsonText(zeroIbanLen)
        }
    }

    @Test
    fun testModelLoaderRejectsNegativePricingRatesWrongNotesAndUnverifiedBadShaType() {
        val pricingRaw = File(artifactsDir, ModelLoader.PRICING_FILENAME)
            .readBytes()
            .decodeToString(throwOnInvalidSequence = true)

        // Negative fallback_cloud_rates
        assertThrows(ArtifactValidationError::class.java) {
            ModelLoader.loadPricingFromJsonText(
                pricingRaw.replace("\"input_per_1m_usd\": 0.50", "\"input_per_1m_usd\": -10.0"),
            )
        }
        assertThrows(ArtifactValidationError::class.java) {
            ModelLoader.loadPricingFromJsonText(
                pricingRaw.replace("\"output_per_1m_usd\": 1.50", "\"output_per_1m_usd\": -1.0"),
            )
        }

        // Negative preflight_assumptions
        assertThrows(ArtifactValidationError::class.java) {
            ModelLoader.loadPricingFromJsonText(
                pricingRaw.replace("\"assumed_cloud_search_queries\": 2", "\"assumed_cloud_search_queries\": -1"),
            )
        }

        // Non-positive context_window_tokens
        assertThrows(ArtifactValidationError::class.java) {
            ModelLoader.loadPricingFromJsonText(
                pricingRaw.replace("\"context_window_tokens\": 4096", "\"context_window_tokens\": 0"),
            )
        }

        // Wrong-type notes on llm_models and search_providers
        assertThrows(ArtifactValidationError::class.java) {
            ModelLoader.loadPricingFromJsonText(
                pricingRaw.replace(
                    "\"notes\": \"Default fast cloud research synthesis model\"",
                    "\"notes\": 12345",
                ),
            )
        }
        assertThrows(ArtifactValidationError::class.java) {
            ModelLoader.loadPricingFromJsonText(
                pricingRaw.replace(
                    "\"notes\": \"MediaWiki Action API (free, keyless)\"",
                    "\"notes\": [\"bad\"]",
                ),
            )
        }

        // Wrong-type artifact_sha256 when verifySha256 = false
        val modelRaw = File(artifactsDir, ModelLoader.MODEL_FILENAME)
            .readBytes()
            .decodeToString(throwOnInvalidSequence = true)
        val badShaModel = modelRaw.replaceFirst(
            Regex("\"artifact_sha256\"\\s*:\\s*\"[0-9a-f]{64}\""),
            "\"artifact_sha256\": 12345",
        )
        assertThrows(ArtifactValidationError::class.java) {
            ModelLoader.loadRouterModelFromJsonText(badShaModel, verifySha256 = false)
        }
    }

    @Test
    fun testModelLoaderRejectsInvalidCascadePolicyBounds() {
        val policyRaw = File(artifactsDir, ModelLoader.POLICY_DEFAULTS_FILENAME)
            .readBytes()
            .decodeToString(throwOnInvalidSequence = true)

        val invalidMutations = listOf(
            policyRaw.replace("\"repetition_ngram_size\": 4", "\"repetition_ngram_size\": 0"),
            policyRaw.replace("\"repetition_min_repeats\": 3", "\"repetition_min_repeats\": 0"),
            policyRaw.replace("\"max_cascade_hops\": 1", "\"max_cascade_hops\": -1"),
            policyRaw.replace("\"low_diversity_min_tokens\": 30", "\"low_diversity_min_tokens\": 0"),
            policyRaw.replace("\"min_non_classification_chars\": 12", "\"min_non_classification_chars\": -1"),
            policyRaw.replace("\"escalate_threshold\": 0.50", "\"escalate_threshold\": 1.50"),
            policyRaw.replace("\"low_diversity_max_unique_ratio\": 0.35", "\"low_diversity_max_unique_ratio\": -0.1"),
            policyRaw.replace("\"max_effective_threshold\": 0.99", "\"max_effective_threshold\": 1.05"),
            policyRaw.replace("\"max_effective_threshold\": 0.99", "\"max_effective_threshold\": -0.01"),
            policyRaw.replace("\"refusal_staleness_cue\": 0.60", "\"refusal_staleness_cue\": -0.10"),
            policyRaw.replace("\"repetition_or_low_diversity\": 0.60", "\"repetition_or_low_diversity\": -0.10"),
            policyRaw.replace("\"degenerate_short_output\": 0.50", "\"degenerate_short_output\": -0.10"),
            policyRaw.replace("\"low_mean_logprob\": 0.45", "\"low_mean_logprob\": -0.10"),
        )
        for (mutated in invalidMutations) {
            assertThrows(ArtifactValidationError::class.java) {
                ModelLoader.loadPolicyDefaultsFromJsonText(mutated)
            }
        }
    }

    @Test
    fun testCliValidatesHopCountAndLogprobWithoutLocalResponseAndPreValidatesFlags() {
        // Invalid hop_count / mean_token_logprob MUST fail even when local_response is omitted
        val badCases = listOf(
            """{"query":"Summarize this.","hop_count":-1}""",
            """{"query":"Summarize this.","hop_count":"not_an_int"}""",
            """{"query":"Summarize this.","hop_count":1.5}""",
            """{"query":"Summarize this.","mean_token_logprob":"bad"}""",
            """{"query":"Summarize this.","mean_token_logprob":1e500}""",
        )
        for (payload in badCases) {
            val res = RouterCliMain.execute(arrayOf("--artifacts-dir", artifactsDir.path), payload.toByteArray())
            assertTrue("Expected non-zero exit for payload=$payload, got ${res.exitCode}", res.exitCode != 0)
            assertEquals("Expected empty stdout on error for payload=$payload", "", res.stdout)
            assertTrue(res.stderr.isNotBlank())
        }

        // Valid hop_count / mean_token_logprob without local_response still succeeds
        val okCase = """{"query":"Summarize this.","hop_count":0,"mean_token_logprob":-0.4}"""
        val okRes = RouterCliMain.execute(arrayOf("--artifacts-dir", artifactsDir.path), okCase.toByteArray())
        assertEquals(0, okRes.exitCode)
        assertEquals("", okRes.stderr)

        // Pre-stdin CLI flag validation rejects unknown/incomplete flags without touching stdin
        val bogusFlag = RouterCliMain.parseArgs(arrayOf("--bogus"))
        assertTrue(bogusFlag is RouterCliMain.ParsedCliArgs.Error)
        val helpThenBogus = RouterCliMain.parseArgs(arrayOf("--help", "--bogus"))
        assertTrue("--help --bogus must be rejected", helpThenBogus is RouterCliMain.ParsedCliArgs.Error)
        val bogusThenHelp = RouterCliMain.parseArgs(arrayOf("--bogus", "--help"))
        assertTrue("--bogus --help must be rejected", bogusThenHelp is RouterCliMain.ParsedCliArgs.Error)
        val missingDirVal = RouterCliMain.parseArgs(arrayOf("--artifacts-dir"))
        assertTrue(missingDirVal is RouterCliMain.ParsedCliArgs.Error)
        val emptyDirVal = RouterCliMain.parseArgs(arrayOf("--artifacts-dir", ""))
        assertTrue("--artifacts-dir \"\" must be rejected", emptyDirVal is RouterCliMain.ParsedCliArgs.Error)
        val emptyDirEq = RouterCliMain.parseArgs(arrayOf("--artifacts-dir="))
        assertTrue(emptyDirEq is RouterCliMain.ParsedCliArgs.Error)
        assertEquals(RouterCliMain.ParsedCliArgs.Help, RouterCliMain.parseArgs(arrayOf("--help")))
        assertEquals(
            RouterCliMain.ParsedCliArgs.Help,
            RouterCliMain.parseArgs(arrayOf("--artifacts-dir", artifactsDir.path, "--help")),
        )

        // Eager validation of local_output even when local_response is present
        val badLocalOutput = """{"query":"Summarize this.","local_response":"ok","local_output":123}"""
        val badLocalOutputRes = RouterCliMain.execute(
            arrayOf("--artifacts-dir", artifactsDir.path),
            badLocalOutput.toByteArray(),
        )
        assertEquals(1, badLocalOutputRes.exitCode)
        assertEquals("", badLocalOutputRes.stdout)
        assertTrue(badLocalOutputRes.stderr.contains("local_output"))

        // CostLatencyEstimator Long-safe arithmetic at Int.MAX_VALUE boundary (no 32-bit Int wrap to $0)
        val pricing = ModelLoader.loadPricing(File(artifactsDir, ModelLoader.PRICING_FILENAME))
        val estimator = CostLatencyEstimator(pricing)
        val maxEstimate = estimator.estimateForDecision(
            target = RoutingTarget.CLOUD,
            estimatedInputTokens = Int.MAX_VALUE,
            pCloud = 0.9,
        )
        val expectedInTokens = Int.MAX_VALUE.toLong() +
            pricing.preflightAssumptions.assumedCloudContextOverheadTokens.toLong()
        val expectedLlmCost = estimator.computeLlmCostUsd(
            modelId = pricing.defaultCloudModel,
            promptTokens = expectedInTokens,
            completionTokens = pricing.preflightAssumptions.assumedCloudOutputTokens.toLong(),
        )
        val expectedSearchCost = estimator.computeSearchCostUsd(
            providerId = pricing.defaultSearchProvider,
            numQueries = pricing.preflightAssumptions.assumedCloudSearchQueries,
        )
        assertTrue("Int.MAX_VALUE estimate must not wrap to zero LLM cost", expectedLlmCost > 0.0)
        assertEquals(expectedLlmCost + expectedSearchCost, maxEstimate.cloudEstimatedCostUsd, 1e-12)
        assertEquals(maxEstimate.cloudEstimatedCostUsd, maxEstimate.expectedCostUsd, 1e-12)
    }

    private fun <T : Throwable> assertThrows(expected: Class<T>, block: () -> Unit) {
        try {
            block()
        } catch (t: Throwable) {
            if (expected.isInstance(t)) return
            throw AssertionError("Expected ${expected.name}, got ${t::class.java.name}: ${t.message}", t)
        }
        throw AssertionError("Expected ${expected.name} to be thrown, but nothing was thrown.")
    }
}
