package com.hybridai.router.telemetry

import android.content.Context
import androidx.test.core.app.ApplicationProvider
import com.hybridai.router.core.CostEstimate
import com.hybridai.router.core.DeviceContext
import com.hybridai.router.core.PiiCategory
import com.hybridai.router.core.PiiRiskTier
import com.hybridai.router.core.PiiScanResult
import com.hybridai.router.core.PiiSpan
import com.hybridai.router.core.PolicyLevel
import com.hybridai.router.core.PrivacyMode
import com.hybridai.router.core.ReasonCode
import com.hybridai.router.core.RouteDecision
import com.hybridai.router.core.RoutingTarget
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class TelemetryExporterTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun appendsZeroPiiJsonlRoundTripsAndExportsAtomically() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val exporter = TelemetryExporter(File(context.filesDir, "telemetry_test_${System.nanoTime()}"))

        val secretPrompt =
            "My SSN is 123-45-6789, email alice.secret@example.com, card 4532-0151-1283-0366, key sk-proj-supersecretkey1234567890"
        val piiResult = PiiScanResult(
            hasPii = true,
            hasHighRisk = true,
            hasMediumRisk = false,
            categoriesDetected = listOf(PiiCategory.SSN, PiiCategory.EMAIL, PiiCategory.CREDIT_CARD, PiiCategory.API_KEY),
            spans = listOf(
                PiiSpan(PiiCategory.SSN, PiiRiskTier.HIGH, 10, 21, "[REDACTED_SSN_1]", "ssn_dashed"),
            ),
            redactedPrompt = "My SSN is [REDACTED_SSN_1]",
            redactionMap = mapOf("[REDACTED_SSN_1]" to "123-45-6789"),
        )
        val decision = RouteDecision(
            requestId = "req-1",
            target = RoutingTarget.LOCAL,
            primaryReason = ReasonCode.PRIVACY_PII_FORCED_LOCAL,
            reasonCodes = listOf(ReasonCode.PRIVACY_PII_FORCED_LOCAL),
            warnings = emptyList(),
            explanation = "Pinned to local due to PII.",
            policyLevelTriggered = PolicyLevel.L2_PRIVACY_GUARD,
            privacyMode = PrivacyMode.STRICT_LOCAL,
            cloudAllowed = false,
            outboundQuery = null,
            sanitizedQuery = piiResult.redactedPrompt,
            estimatedInputTokens = 32,
            effectiveTauLow = 0.38,
            effectiveTauHigh = 0.62,
            effectiveBinaryTau = 0.50,
            mlPrediction = null,
            topFeatures = emptyList(),
            piiScan = piiResult,
            costEstimate = CostEstimate(0.0, 0.016, 0.0, "google/gemini-2.5-flash"),
            routerLatencyMs = 1.42,
        )
        val metrics = InferenceMetrics(
            routerLatencyMs = 1.42,
            ttftMs = 185.0,
            totalLatencyMs = 920.0,
            tokensGenerated = 48,
            decodeTokensPerSec = 31.5,
            memoryPssBeforeMb = 200,
            memoryPssAfterMb = 540,
            memoryPssDeltaMb = 340,
        )

        val healthyCtx = DeviceContext.defaultHealthy().copy(
            thermal = com.hybridai.router.core.ThermalContext(
                status = com.hybridai.router.core.ThermalStatus.NONE,
                headroom = null,
                effectiveStatus = com.hybridai.router.core.ThermalStatus.NONE,
            ),
        )
        val record = TelemetrySessionRecord.fromDecision(
            sessionId = "demo_session_01",
            turnId = "turn_1",
            promptForHash = secretPrompt,
            decision = decision,
            deviceContext = healthyCtx,
            metrics = metrics,
            executionPath = "LOCAL",
            modelId = "qwen3-0.6b",
            backend = "GPU",
        )

        val file = exporter.append(record)
        val rawJsonl = file.readText(Charsets.UTF_8)

        // Zero raw PII leak invariant
        assertFalse(rawJsonl.contains("123-45-6789"))
        assertFalse(rawJsonl.contains("alice.secret@example.com"))
        assertFalse(rawJsonl.contains("4532-0151-1283-0366"))
        assertFalse(rawJsonl.contains("sk-proj-supersecretkey1234567890"))
        assertTrue(rawJsonl.contains(TelemetrySessionRecord.PROVENANCE_LIVE_MEASURED))
        assertTrue(rawJsonl.contains(TelemetrySessionRecord.sha256Hex(secretPrompt)))

        // Round-trip deserialization
        val readBack = exporter.readSession("demo_session_01")
        assertEquals(1, readBack.size)
        assertEquals(record, readBack[0])
        assertEquals(com.hybridai.router.core.ThermalStatus.NONE, readBack[0].deviceContext.thermal.effectiveStatus)

        // Atomic export with zero leftover .tmp files
        val destDir = tempFolder.newFolder("export_out")
        val destFile = File(destDir, "exported.jsonl")
        exporter.exportSession("demo_session_01", destFile)
        assertTrue(destFile.isFile)
        assertEquals(1, destFile.readLines().size)
        val leftoverTmps = destDir.listFiles { f -> f.name.endsWith(".tmp") } ?: emptyArray()
        assertEquals(0, leftoverTmps.size)
    }

    @Test
    fun blocksPathTraversalAndSupportsConcurrentMultiThreadAppends() {
        val dir = tempFolder.newFolder("telemetry_concurrent")
        val exporter = TelemetryExporter(dir)

        val escaped = exporter.sessionFile("../../etc/passwd")
        assertEquals(dir.canonicalFile, escaped.canonicalFile.parentFile)

        val threads = 8
        val perThread = 10
        val executor = Executors.newFixedThreadPool(threads)
        val latch = CountDownLatch(threads)
        val baseMetrics = InferenceMetrics(1.0, 50.0, 200.0, 12, 24.0, null, null, null)

        for (t in 0 until threads) {
            executor.submit {
                try {
                    for (i in 0 until perThread) {
                        val rec = TelemetrySessionRecord(
                            sessionId = "conc_session",
                            turnId = "t${t}_i$i",
                            timestampUtc = TelemetrySessionRecord.formatUtcIso8601(),
                            promptSha256 = TelemetrySessionRecord.sha256Hex("prompt $t $i"),
                            promptCharLength = 10,
                            estimatedInputTokens = 3,
                            privacyMode = "strict_local",
                            piiDetected = false,
                            piiCategories = emptyList(),
                            routeTarget = "LOCAL",
                            executionPath = "LOCAL",
                            primaryReason = "LOCAL_SIMPLE_QA",
                            reasonCodes = listOf("LOCAL_SIMPLE_QA"),
                            policyLevelTriggered = "L6_ML_DECISION",
                            pCloud = 0.08,
                            predictedClass = "LOCAL_SIMPLE_QA",
                            modelId = "qwen3-0.6b",
                            backend = "CPU",
                            routerLatencyMs = baseMetrics.routerLatencyMs,
                            ttftMs = baseMetrics.ttftMs,
                            totalLatencyMs = baseMetrics.totalLatencyMs,
                            tokensGenerated = baseMetrics.tokensGenerated,
                            decodeTokensPerSec = baseMetrics.decodeTokensPerSec,
                            estimatedCostUsd = 0.0,
                            deviceContext = DeviceContext.defaultHealthy(),
                        )
                        exporter.append(rec)
                    }
                } finally {
                    latch.countDown()
                }
            }
        }
        assertTrue(latch.await(15, TimeUnit.SECONDS))
        executor.shutdownNow()

        val all = exporter.readSession("conc_session")
        assertEquals(threads * perThread, all.size)
        assertEquals(1, exporter.listSessionFiles().size)
        assertTrue(exporter.clearSession("conc_session"))
        assertTrue(exporter.readSession("conc_session").isEmpty())
    }

    @Test
    fun rejectsHyphenAndUnderscoreOnlySessionIds() {
        for (invalid in listOf("", "   ", "---", "___", "_-_-_", "../..")) {
            val err = runCatching { TelemetryExporter.sanitizeSessionId(invalid) }.exceptionOrNull()
            assertTrue(
                "Expected IllegalArgumentException for sessionId='$invalid', got $err",
                err is IllegalArgumentException,
            )
        }
        assertEquals("session-1_ok", TelemetryExporter.sanitizeSessionId("--session-1_ok__"))
    }

    @Test
    fun routingStrategyRoundTripsAndPreservesZeroPiiInvariant() {
        val dir = tempFolder.newFolder("telemetry_strategy")
        val exporter = TelemetryExporter(dir)

        val secretInput = "SSN 987-65-4321 and email jane.private@example.org for strategy check"
        val piiResult = PiiScanResult(
            hasPii = true,
            hasHighRisk = true,
            hasMediumRisk = false,
            categoriesDetected = listOf(PiiCategory.SSN, PiiCategory.EMAIL),
            spans = listOf(
                PiiSpan(PiiCategory.SSN, PiiRiskTier.HIGH, 4, 15, "[REDACTED_SSN_1]", "ssn_dashed"),
            ),
            redactedPrompt = "SSN [REDACTED_SSN_1] and email [REDACTED_EMAIL_1] for strategy check",
            redactionMap = mapOf("[REDACTED_SSN_1]" to "987-65-4321"),
        )
        val decision = RouteDecision(
            requestId = "req-strat-1",
            target = RoutingTarget.LOCAL,
            primaryReason = ReasonCode.PRIVACY_PII_FORCED_LOCAL,
            reasonCodes = listOf(ReasonCode.PRIVACY_PII_FORCED_LOCAL),
            warnings = emptyList(),
            explanation = "Pinned local.",
            policyLevelTriggered = PolicyLevel.L2_PRIVACY_GUARD,
            privacyMode = PrivacyMode.STRICT_LOCAL,
            cloudAllowed = false,
            outboundQuery = null,
            sanitizedQuery = piiResult.redactedPrompt,
            estimatedInputTokens = 18,
            effectiveTauLow = 0.38,
            effectiveTauHigh = 0.62,
            effectiveBinaryTau = 0.50,
            mlPrediction = null,
            topFeatures = emptyList(),
            piiScan = piiResult,
            costEstimate = CostEstimate(0.0, 0.015, 0.0, "google/gemini-2.5-flash"),
            routerLatencyMs = 0.85,
        )
        val metrics = InferenceMetrics(
            routerLatencyMs = 0.85,
            ttftMs = 95.0,
            totalLatencyMs = 420.0,
            tokensGenerated = 24,
            decodeTokensPerSec = 40.0,
            memoryPssBeforeMb = null,
            memoryPssAfterMb = null,
            memoryPssDeltaMb = null,
        )
        val recordWithStrategy = TelemetrySessionRecord.fromDecision(
            sessionId = "strategy_session",
            turnId = "turn_v3",
            promptForHash = secretInput,
            decision = decision,
            deviceContext = DeviceContext.defaultHealthy(),
            metrics = metrics,
            executionPath = "LOCAL",
            modelId = "qwen3-0.6b",
            backend = "GPU",
            routingStrategy = "v3_full_stack_session_aware",
        )
        val recordDefaultNull = TelemetrySessionRecord.fromDecision(
            sessionId = "strategy_session",
            turnId = "turn_default",
            promptForHash = secretInput,
            decision = decision,
            deviceContext = DeviceContext.defaultHealthy(),
            metrics = metrics,
            executionPath = "LOCAL",
            modelId = "qwen3-0.6b",
            backend = "GPU",
        )

        val file = exporter.append(recordWithStrategy)
        exporter.append(recordDefaultNull)

        val rawJsonl = file.readText(Charsets.UTF_8)
        assertTrue(rawJsonl.contains("\"routing_strategy\":\"v3_full_stack_session_aware\""))
        assertTrue(rawJsonl.contains("\"routing_strategy\":null"))
        assertFalse(rawJsonl.contains("987-65-4321"))
        assertFalse(rawJsonl.contains("jane.private@example.org"))

        val readBack = exporter.readSession("strategy_session")
        assertEquals(2, readBack.size)
        assertEquals("v3_full_stack_session_aware", readBack[0].routingStrategy)
        assertEquals(null, readBack[1].routingStrategy)
    }
}
