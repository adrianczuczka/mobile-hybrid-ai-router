package com.hybridai.router.app.orchestrator

import com.hybridai.router.app.network.CloudBackendConfig
import com.hybridai.router.app.network.CloudErrorCodes
import com.hybridai.router.app.network.CloudResearchClient
import com.hybridai.router.app.network.CloudResearchGateway
import com.hybridai.router.app.network.CloudStreamEvent
import com.hybridai.router.app.network.HealthResponseDto
import com.hybridai.router.app.network.ModelsResponseDto
import com.hybridai.router.app.network.ResearchRequestDto
import com.hybridai.router.app.network.ResearchResponseDto
import com.hybridai.router.app.network.RouteExplainRequestDto
import com.hybridai.router.app.testutil.FakeLocalLlmEngine
import com.hybridai.router.app.testutil.FakeMonotonicClock
import com.hybridai.router.app.testutil.TestRouterEngineLoader
import com.hybridai.router.core.DeviceContext
import com.hybridai.router.core.MemoryContext
import com.hybridai.router.core.NetworkContext
import com.hybridai.router.core.NetworkTransport
import com.hybridai.router.core.PrivacyMode
import com.hybridai.router.core.ReasonCode
import com.hybridai.router.core.RouteDecision
import com.hybridai.router.core.RoutingTarget
import com.hybridai.router.ondevice.EngineState
import com.hybridai.router.ondevice.LlmBackend
import com.hybridai.router.ondevice.LocalLlmEngine
import com.hybridai.router.ondevice.LocalModelConfig
import com.hybridai.router.ondevice.LocalStreamEvent
import com.hybridai.router.ondevice.toLocalEngineContext
import com.hybridai.router.telemetry.InferenceMetricsTracker
import com.hybridai.router.telemetry.TelemetryExporter
import com.hybridai.router.telemetry.TelemetrySessionRecord
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import okhttp3.OkHttpClient
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class HybridQueryOrchestratorTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private lateinit var server: MockWebServer
    private lateinit var okHttp: OkHttpClient
    private lateinit var clock: FakeMonotonicClock
    private lateinit var localEngine: FakeLocalLlmEngine
    private lateinit var telemetryExporter: TelemetryExporter
    private val sessionId = "orch_test_session"

    private val localPrompt =
        "Summarize this short meeting note into two bullets: Team finished API tests early and deferred dark mode to next sprint."
    private val cloudFreshnessPrompt =
        "What is the current spot price of gold per ounce today?"
    private val cloudComplexPrompt =
        "Compare Google Cloud Spanner, CockroachDB, and Amazon Aurora DSQL for globally distributed financial workloads with citations."
    private val borderlineCascadePrompt =
        "How does WebAssembly WASI handle sandboxed filesystem permissions across runtimes?"
    private val piiCloudPrompt =
        "Look up today's gold price and check current IRS filing dates for secret.user@example.org with SSN 123-45-6789 and key sk-proj-supersecretkey1234567890."

    @Before
    fun setUp() {
        server = MockWebServer()
        server.start()
        clock = FakeMonotonicClock(initialNanos = 5_000_000_000L)
        okHttp = OkHttpClient.Builder()
            .connectTimeout(5, TimeUnit.SECONDS)
            .readTimeout(5, TimeUnit.SECONDS)
            .writeTimeout(5, TimeUnit.SECONDS)
            .addInterceptor { chain ->
                clock.advanceMs(25L)
                chain.proceed(chain.request())
            }
            .build()
        localEngine = FakeLocalLlmEngine(
            initialState = EngineState.Ready("litert_lm", "qwen3-0.6b", LlmBackend.GPU),
            onAdvanceMs = { ms -> clock.advanceMs(ms) },
        )
        telemetryExporter = TelemetryExporter(tempFolder.newFolder("telemetry"))
    }

    @After
    fun tearDown() {
        server.shutdown()
        okHttp.dispatcher.executorService.shutdown()
        okHttp.connectionPool.evictAll()
    }

    private fun healthyContext(): DeviceContext = DeviceContext.defaultHealthy().copy(
        localEngine = localEngine.availability.value.toLocalEngineContext(localEngine.runtimeId),
    )

    private fun newOrchestrator(
        contextProvider: () -> DeviceContext = { healthyContext() },
    ): HybridQueryOrchestrator {
        val cloudClient = CloudResearchClient(
            configProvider = { CloudBackendConfig(baseUrl = server.url("/").toString()) },
            okHttpClient = okHttp,
            sseReadTimeoutMs = 5_000L,
            clock = clock,
        )
        return HybridQueryOrchestrator(
            routerEngine = TestRouterEngineLoader.engine,
            deviceContextProvider = contextProvider,
            localLlmEngine = localEngine,
            cloudClient = cloudClient,
            metricsTracker = InferenceMetricsTracker(clock = clock, processPssMbReader = { 320 }),
            telemetryExporter = telemetryExporter,
            sessionId = sessionId,
            clock = clock,
            defaultDispatcher = Dispatchers.Unconfined,
            ioDispatcher = Dispatchers.Unconfined,
        )
    }

    private fun enqueueCloudSuccess(
        requestId: String = "req_cloud_ok",
        answer: String = "Verified cloud synthesis [1].",
    ) {
        val sse = buildString {
            append("event: status\n")
            append("""data: {"stage":"searching","detail":"Web search","elapsed_ms":25.0}""")
            append("\n\n")
            append("event: sources\n")
            append(
                """data: {"sub_queries":["subq"],"citations":[{"index":1,"title":"Primary Source","url":"https://example.org/src","snippet":"Fact","domain":"example.org","score":0.9,"fetched":true}],"search_status":"ok","search_ms":90.0}""",
            )
            append("\n\n")
            append("event: delta\n")
            append("""data: {"text":"$answer","token_index":0}""")
            append("\n\n")
            append("event: done\n")
            append(
                """data: {"request_id":"$requestId","answer":"$answer","citations":[{"index":1,"title":"Primary Source","url":"https://example.org/src","snippet":"Fact","domain":"example.org","score":0.9,"fetched":true}],"sub_queries":["subq"],"search_status":"ok","provider":{"llm_provider":"openrouter","llm_model":"openai/gpt-4o-mini","search_providers":["tavily"]},"usage":{"prompt_tokens":180,"completion_tokens":32,"total_tokens":212,"search_queries_count":1,"llm_cost_usd":0.000046,"search_cost_usd":0.008,"total_cost_usd":0.008046,"usage_estimated":false},"timing":{"plan_ms":8.0,"search_ms":90.0,"fetch_ms":30.0,"llm_ttft_ms":70.0,"e2e_ttft_ms":198.0,"total_ms":310.0},"citation_coverage_ratio":1.0,"finish_reason":"stop"}""",
            )
            append("\n\n")
        }
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "text/event-stream; charset=utf-8")
                .addHeader("X-Request-ID", requestId)
                .setBody(sse),
        )
    }

    @Test
    fun strictLocalPiiForcesLocalWithZeroHttpAndZeroPiiInTelemetry() = runBlocking {
        val orchestrator = newOrchestrator()
        val result = orchestrator.executeQuery(
            rawPrompt = piiCloudPrompt,
            privacyMode = PrivacyMode.STRICT_LOCAL,
            turnId = "turn_pii_local",
        )

        assertEquals(ExecutionPath.LOCAL, result.executionPath)
        assertEquals(ReasonCode.PRIVACY_PII_FORCED_LOCAL, result.decision.primaryReason)
        assertEquals(0, server.requestCount)
        assertEquals(1, localEngine.recordedPrompts.size)

        val rawJsonl = telemetryExporter.sessionFile(sessionId).readText(Charsets.UTF_8)
        assertFalse(rawJsonl.contains("secret.user@example.org"))
        assertFalse(rawJsonl.contains("123-45-6789"))
        assertFalse(rawJsonl.contains("sk-proj-supersecretkey1234567890"))
        assertTrue(rawJsonl.contains("\"[LIVE_MEASURED]\""))
        val records = telemetryExporter.readSession(sessionId)
        assertEquals(1, records.size)
        assertTrue(records.single().piiDetected)
        assertTrue(records.single().promptSha256.length == 64)
    }

    @Test
    fun strictLocalPiiBlockedWhenNoLocalEngineWithZeroHttp() = runBlocking {
        localEngine.setEngineState(EngineState.Unloaded)
        val orchestrator = newOrchestrator()
        val result = orchestrator.executeQuery(
            rawPrompt = piiCloudPrompt,
            privacyMode = PrivacyMode.STRICT_LOCAL,
            turnId = "turn_pii_blocked",
        )

        assertEquals(RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL, result.decision.target)
        assertEquals(ExecutionPath.BLOCKED_PRIVACY_NO_LOCAL, result.executionPath)
        assertEquals(0, server.requestCount)
        assertEquals(0, localEngine.recordedPrompts.size)
        assertNotNull(result.errorMessage)
        assertFalse(result.canDeepenInCloud)
    }

    @Test
    fun redactThenCloudSendsOnlyRedactedPlaceholdersOnWireAndZeroPiiInTelemetry() = runBlocking {
        enqueueCloudSuccess("turn_redact")
        val orchestrator = newOrchestrator()
        val result = orchestrator.executeQuery(
            rawPrompt = piiCloudPrompt,
            privacyMode = PrivacyMode.REDACT_THEN_CLOUD,
            turnId = "turn_redact",
        )

        assertEquals(ExecutionPath.CLOUD, result.executionPath)
        assertEquals(1, server.requestCount)
        val wireBody = server.takeRequest().body.readUtf8()
        assertFalse("Raw email leaked to cloud!", wireBody.contains("secret.user@example.org"))
        assertFalse("Raw SSN leaked to cloud!", wireBody.contains("123-45-6789"))
        assertFalse("Raw API key leaked to cloud!", wireBody.contains("sk-proj-supersecretkey1234567890"))
        assertTrue(wireBody.contains("[REDACTED_EMAIL_1]"))
        assertTrue(wireBody.contains("[REDACTED_SSN_1]"))
        assertTrue(wireBody.contains("[REDACTED_API_KEY_1]"))
        val parsed = Json.parseToJsonElement(wireBody).jsonObject
        assertEquals("true", parsed["pii_redacted"]!!.jsonPrimitive.content)
        val cats = parsed["redacted_categories"]!!.jsonArray.map { it.jsonPrimitive.content }
        assertTrue(cats.contains("EMAIL"))
        assertTrue(cats.contains("SSN"))

        val rawJsonl = telemetryExporter.sessionFile(sessionId).readText(Charsets.UTF_8)
        assertFalse(rawJsonl.contains("secret.user@example.org"))
        assertFalse(rawJsonl.contains("123-45-6789"))
    }

    @Test
    fun offlineAndCaptivePortalUnavailableWhenNoLocalEngineWithZeroHttp() = runBlocking {
        val orchestrator = newOrchestrator()

        // Loaded local engine + OFFLINE -> OFFLINE_FORCED_LOCAL, 0 HTTP
        val offlineLocal = orchestrator.executeQuery(
            rawPrompt = cloudFreshnessPrompt,
            demoOverride = DemoTelemetryOverride.fromPreset(DemoTelemetryPreset.OFFLINE),
            turnId = "turn_off_loaded",
        )
        assertEquals(ExecutionPath.LOCAL, offlineLocal.executionPath)
        assertEquals(ReasonCode.OFFLINE_FORCED_LOCAL, offlineLocal.decision.primaryReason)
        assertTrue(offlineLocal.decision.warnings.contains(ReasonCode.STALE_OR_LIMITED_OFFLINE.wireValue))
        assertEquals(0, server.requestCount)

        // Loaded local engine + CAPTIVE_PORTAL -> OFFLINE_FORCED_LOCAL, 0 HTTP
        val captiveLocal = orchestrator.executeQuery(
            rawPrompt = cloudFreshnessPrompt,
            demoOverride = DemoTelemetryOverride.fromPreset(DemoTelemetryPreset.CAPTIVE_PORTAL),
            turnId = "turn_captive_loaded",
        )
        assertEquals(ExecutionPath.LOCAL, captiveLocal.executionPath)
        assertEquals(ReasonCode.OFFLINE_FORCED_LOCAL, captiveLocal.decision.primaryReason)
        assertEquals(0, server.requestCount)

        // Unloaded local engine + OFFLINE -> UNAVAILABLE_OFFLINE_NO_LOCAL, 0 HTTP
        localEngine.setEngineState(EngineState.Unloaded)
        val offlineBlocked = orchestrator.executeQuery(
            rawPrompt = cloudFreshnessPrompt,
            demoOverride = DemoTelemetryOverride.fromPreset(DemoTelemetryPreset.OFFLINE),
            turnId = "turn_off_unloaded",
        )
        assertEquals(RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL, offlineBlocked.decision.target)
        assertEquals(ExecutionPath.UNAVAILABLE_OFFLINE_NO_LOCAL, offlineBlocked.executionPath)
        assertEquals(0, server.requestCount)
    }

    @Test
    fun lowBatteryAndSevereThermalOffloadLocalPromptToCloudWithDeviceOffloadSource() = runBlocking {
        enqueueCloudSuccess("turn_batt")
        enqueueCloudSuccess("turn_therm")
        val orchestrator = newOrchestrator()

        val lowBattRes = orchestrator.executeQuery(
            rawPrompt = borderlineCascadePrompt,
            demoOverride = DemoTelemetryOverride.fromPreset(DemoTelemetryPreset.LOW_BATTERY),
            turnId = "turn_batt",
        )
        assertEquals(ExecutionPath.CLOUD, lowBattRes.executionPath)
        assertEquals(ReasonCode.LOW_BATTERY_OFFLOAD_CLOUD, lowBattRes.decision.primaryReason)
        val battReq = Json.parseToJsonElement(server.takeRequest().body.readUtf8()).jsonObject
        assertEquals("DEVICE_OFFLOAD", battReq["route_context"]!!.jsonObject["route_source"]!!.jsonPrimitive.content)

        val severeThermRes = orchestrator.executeQuery(
            rawPrompt = localPrompt,
            demoOverride = DemoTelemetryOverride.fromPreset(DemoTelemetryPreset.THERMAL_SEVERE),
            turnId = "turn_therm",
        )
        assertEquals(ExecutionPath.CLOUD, severeThermRes.executionPath)
        assertEquals(ReasonCode.THERMAL_SEVERE_OFFLOAD_CLOUD, severeThermRes.decision.primaryReason)
        val thermReq = Json.parseToJsonElement(server.takeRequest().body.readUtf8()).jsonObject
        assertEquals("DEVICE_OFFLOAD", thermReq["route_context"]!!.jsonObject["route_source"]!!.jsonPrimitive.content)
    }

    @Test
    fun cloudErrorFallsBackToLocalWhenReadyAndErrorsCleanlyWhenUnloaded() = runBlocking {
        val err503 = MockResponse()
            .setResponseCode(503)
            .addHeader("Content-Type", "application/json")
            .setBody(
                """{"error":{"code":"LLM_PROVIDER_UNCONFIGURED","message":"No LLM API key","retryable":false,"request_id":"req_503"}}""",
            )
        server.enqueue(err503)
        server.enqueue(err503)

        val orchestrator = newOrchestrator()

        // 1. Local Ready -> graceful LOCAL_FALLBACK
        localEngine.enqueueTextResponse("Fallback local answer for Spanner vs CockroachDB.")
        val fallback = orchestrator.executeQuery(
            rawPrompt = cloudComplexPrompt,
            turnId = "turn_fallback_ready",
        )
        assertEquals(ExecutionPath.LOCAL_FALLBACK, fallback.executionPath)
        assertEquals("Fallback local answer for Spanner vs CockroachDB.", fallback.answer)
        assertEquals(0.0, fallback.actualCostUsd!!, 1e-9)
        assertTrue(fallback.warnings.any { it.contains(CloudErrorCodes.LLM_PROVIDER_UNCONFIGURED) })
        assertTrue(fallback.canDeepenInCloud)

        // 2. Local Unloaded -> clean CLOUD_ERROR without crash
        localEngine.setEngineState(EngineState.Unloaded)
        val failed = orchestrator.executeQuery(
            rawPrompt = cloudComplexPrompt,
            turnId = "turn_fallback_unloaded",
        )
        assertEquals(ExecutionPath.CLOUD_ERROR, failed.executionPath)
        assertNotNull(failed.errorMessage)
        assertTrue(failed.errorMessage!!.contains("unconfigured", ignoreCase = true))
        assertEquals(2, server.requestCount)
    }

    @Test
    fun borderlineLocalThenCascadeAcceptsEscalatesOncePreservesOnCloudFailAndNeverCascadesOnCancel() = runBlocking {
        val orchestrator = newOrchestrator()

        // Case 1: High-confidence local answer -> ACCEPT_LOCAL (0 HTTP)
        localEngine.enqueueTextResponse(
            text = "WebAssembly WASI enforces capability-based filesystem sandboxing via preopened directory file descriptors passed explicitly by the host runtime, preventing arbitrary path traversal outside granted capabilities.",
            totalLatencyMs = 40.0,
            meanTokenLogprob = -0.15,
        )
        val accepted = orchestrator.executeQuery(
            rawPrompt = borderlineCascadePrompt,
            turnId = "turn_casc_accept",
        )
        assertEquals(RoutingTarget.LOCAL_THEN_CASCADE, accepted.decision.target)
        assertEquals(ExecutionPath.LOCAL_CASCADE_ACCEPTED, accepted.executionPath)
        assertFalse(accepted.cascadeTriggered)
        assertEquals(0, server.requestCount)

        // Case 2: Low-confidence refusal -> ESCALATE_CLOUD (exactly 1 hop, combined timings)
        localEngine.enqueueTextResponse(
            text = "I cannot browse the internet and my knowledge cutoff prevents answering this accurately.",
            totalLatencyMs = 55.0,
            meanTokenLogprob = -1.9,
        )
        enqueueCloudSuccess("turn_casc_esc", "WASI capability model cited answer [1].")
        val escalated = orchestrator.executeQuery(
            rawPrompt = borderlineCascadePrompt,
            turnId = "turn_casc_esc",
            onUpdate = { upd ->
                if (upd.phase == TurnPhase.ESCALATING_CLOUD || upd.phase == TurnPhase.STREAMING_CLOUD) {
                    clock.advanceMs(45L)
                }
            },
        )
        assertEquals(ExecutionPath.CASCADED_TO_CLOUD, escalated.executionPath)
        assertTrue(escalated.cascadeTriggered)
        assertEquals("WASI capability model cited answer [1].", escalated.answer)
        assertEquals(1, server.requestCount)
        val escBody = Json.parseToJsonElement(server.takeRequest().body.readUtf8()).jsonObject
        assertEquals("CASCADE_ESCALATED", escBody["route_context"]!!.jsonObject["route_source"]!!.jsonPrimitive.content)
        val escRecord = telemetryExporter.readSession(sessionId).last()
        assertTrue(escRecord.cascadeTriggered)
        assertTrue((escRecord.localAttemptMs ?: 0.0) > 0.0)
        assertTrue((escRecord.cloudLatencyMs ?: 0.0) > 0.0)
        assertTrue(escRecord.totalLatencyMs >= (escRecord.localAttemptMs ?: 0.0) + (escRecord.cloudLatencyMs ?: 0.0))

        // Case 3: Local refusal + cloud 503 -> preserves early-aborted readable prefix with explicit error notice!
        val refusalText = "I do not have access to live web data for WASI runtimes."
        localEngine.enqueueTextResponse(text = refusalText, totalLatencyMs = 30.0, meanTokenLogprob = -1.8)
        server.enqueue(
            MockResponse()
                .setResponseCode(503)
                .addHeader("Content-Type", "application/json")
                .setBody("""{"error":{"code":"SERVICE_UNAVAILABLE","message":"Down","retryable":true,"request_id":"r3"}}"""),
        )
        val preserved = orchestrator.executeQuery(
            rawPrompt = borderlineCascadePrompt,
            turnId = "turn_casc_fail",
        )
        assertEquals(ExecutionPath.LOCAL_FALLBACK, preserved.executionPath)
        assertEquals("I do not have access to live", preserved.answer)
        assertTrue(preserved.cancelled)
        assertNotNull(preserved.errorMessage)
        assertTrue(preserved.canDeepenInCloud)
        assertEquals(2, server.requestCount)

        // Case 4: User cancelled local generation -> NEVER escalates to cloud (0 extra HTTP)
        localEngine.enqueueTextResponse(
            text = "I cannot",
            totalLatencyMs = 20.0,
            cancelled = true,
        )
        val cancelled = orchestrator.executeQuery(
            rawPrompt = borderlineCascadePrompt,
            turnId = "turn_casc_cancel",
        )
        assertTrue(cancelled.cancelled)
        assertFalse(cancelled.cascadeTriggered)
        assertEquals(2, server.requestCount)
    }

    @Test
    fun deepenInCloudEnforcesOfflinePrivacyAndLogsUserDeepened() = runBlocking {
        val orchestrator = newOrchestrator()

        // First run a normal local turn
        val localTurn = orchestrator.executeQuery(
            rawPrompt = localPrompt,
            privacyMode = PrivacyMode.STRICT_LOCAL,
            turnId = "turn_local_base",
        )
        assertEquals(ExecutionPath.LOCAL, localTurn.executionPath)
        assertTrue(localTurn.canDeepenInCloud)
        assertEquals(0, server.requestCount)

        // 1. Offline deepen -> blocked cleanly, 0 HTTP, local answer preserved
        val offlineDeepen = orchestrator.deepenInCloud(
            turnId = "turn_local_base",
            rawPrompt = localPrompt,
            originalDecision = localTurn.decision,
            previousLocalAnswer = localTurn.answer,
            previousLocalLatencyMs = localTurn.localAttemptMs,
            currentPrivacyMode = PrivacyMode.STRICT_LOCAL,
            demoOverride = DemoTelemetryOverride.fromPreset(DemoTelemetryPreset.OFFLINE),
        )
        assertEquals(localTurn.answer, offlineDeepen.answer)
        assertNotNull(offlineDeepen.errorMessage)
        assertEquals(0, server.requestCount)

        // 2. Online deepen -> sends USER_DEEPENED and logs user_deepened = true
        enqueueCloudSuccess("turn_local_base_deepen", "Deepened cited report [1].")
        val deepened = orchestrator.deepenInCloud(
            turnId = "turn_local_base",
            rawPrompt = localPrompt,
            originalDecision = localTurn.decision,
            previousLocalAnswer = localTurn.answer,
            previousLocalLatencyMs = localTurn.localAttemptMs,
            currentPrivacyMode = PrivacyMode.STRICT_LOCAL,
        )
        assertEquals(ExecutionPath.USER_DEEPENED, deepened.executionPath)
        assertTrue(deepened.userDeepened)
        assertEquals("Deepened cited report [1].", deepened.answer)
        assertEquals(1, deepened.citations.size)
        assertEquals(1, server.requestCount)
        val deepenWire = Json.parseToJsonElement(server.takeRequest().body.readUtf8()).jsonObject
        assertEquals("USER_DEEPENED", deepenWire["route_context"]!!.jsonObject["route_source"]!!.jsonPrimitive.content)

        val records = telemetryExporter.readSession(sessionId)
        val deepenRec = records.last()
        assertTrue(deepenRec.userDeepened)
        assertEquals("USER_DEEPENED", deepenRec.executionPath)
        assertEquals(ReasonCode.USER_DEEPENED.wireValue, deepenRec.primaryReason)

        // 3. PII local turn deepened under STRICT_LOCAL -> hard blocked (0 HTTP)
        val piiLocalTurn = orchestrator.executeQuery(
            rawPrompt = piiCloudPrompt,
            privacyMode = PrivacyMode.STRICT_LOCAL,
            turnId = "turn_pii_base",
        )
        val strictBlocked = orchestrator.deepenInCloud(
            turnId = "turn_pii_base",
            rawPrompt = piiCloudPrompt,
            originalDecision = piiLocalTurn.decision,
            previousLocalAnswer = piiLocalTurn.answer,
            previousLocalLatencyMs = piiLocalTurn.localAttemptMs,
            currentPrivacyMode = PrivacyMode.STRICT_LOCAL,
        )
        assertEquals(piiLocalTurn.answer, strictBlocked.answer)
        assertNotNull(strictBlocked.errorMessage)
        assertEquals(1, server.requestCount)

        // 4. Same PII turn deepened under REDACT_THEN_CLOUD -> sends ONLY redacted placeholders!
        enqueueCloudSuccess("turn_pii_base_deepen", "Redacted deepened report [1].")
        val redactedDeepen = orchestrator.deepenInCloud(
            turnId = "turn_pii_base",
            rawPrompt = piiCloudPrompt,
            originalDecision = piiLocalTurn.decision,
            previousLocalAnswer = piiLocalTurn.answer,
            previousLocalLatencyMs = piiLocalTurn.localAttemptMs,
            currentPrivacyMode = PrivacyMode.REDACT_THEN_CLOUD,
        )
        assertEquals(ExecutionPath.USER_DEEPENED, redactedDeepen.executionPath)
        assertEquals(2, server.requestCount)
        val wireBody = server.takeRequest().body.readUtf8()
        assertFalse(wireBody.contains("secret.user@example.org"))
        assertFalse(wireBody.contains("123-45-6789"))
        assertTrue(wireBody.contains("[REDACTED_EMAIL_1]"))
        assertTrue(wireBody.contains("[REDACTED_SSN_1]"))
    }

    @Test
    fun localThenCascadeExternalPreDispatchCancellationReturnsCancelledWithZeroHttp() = runBlocking {
        localEngine.enqueueResponder { _, _, _ ->
            clock.advanceMs(5L)
            throw CancellationException("Generation cancelled before prompt dispatch")
        }
        val orchestrator = newOrchestrator()
        val result = orchestrator.executeQuery(
            rawPrompt = borderlineCascadePrompt,
            turnId = "turn_pre_dispatch_cancel",
        )

        assertTrue(result.cancelled)
        assertFalse(result.cascadeTriggered)
        assertFalse(result.canDeepenInCloud)
        assertEquals(0, server.requestCount)
    }

    @Test
    fun localThenCascadeLocalErrorsNeverEscalateAsEmptyResponseOrAcceptSilently() = runBlocking {
        val orchestrator = newOrchestrator()

        // 1. 0-token LocalStreamEvent.Error while online -> LOCAL_ERROR, 0 HTTP (no EMPTY_RESPONSE cascade!)
        localEngine.enqueueResponder { _, _, _ ->
            clock.advanceMs(12L)
            listOf(LocalStreamEvent.Error("GENERATION_FAILED", "Native decode error", recoverable = true))
        }
        val zeroTokErr = orchestrator.executeQuery(
            rawPrompt = borderlineCascadePrompt,
            turnId = "turn_casc_err_zero",
        )
        assertEquals(ExecutionPath.LOCAL_ERROR, zeroTokErr.executionPath)
        assertFalse(zeroTokErr.cascadeTriggered)
        assertNotNull(zeroTokErr.errorMessage)
        assertTrue(zeroTokErr.errorMessage!!.contains("GENERATION_FAILED"))
        assertEquals(0, server.requestCount)

        // 2. Partial tokens (>= 12 chars) + LocalStreamEvent.Error while online -> LOCAL_ERROR, preserves partial text
        localEngine.enqueueResponder { _, _, _ ->
            clock.advanceMs(10L)
            listOf(
                LocalStreamEvent.Token("WebAssembly WASI uses capability ", 1),
                LocalStreamEvent.Error("GPU_CONTEXT_LOST", "OpenCL delegate crashed mid-decode", recoverable = true),
            )
        }
        val partialOnlineErr = orchestrator.executeQuery(
            rawPrompt = borderlineCascadePrompt,
            turnId = "turn_casc_err_partial_online",
        )
        assertEquals(ExecutionPath.LOCAL_ERROR, partialOnlineErr.executionPath)
        assertFalse(partialOnlineErr.cascadeTriggered)
        assertEquals("WebAssembly WASI uses capability ", partialOnlineErr.answer)
        assertNotNull(partialOnlineErr.errorMessage)
        assertTrue(partialOnlineErr.errorMessage!!.contains("GPU_CONTEXT_LOST"))
        assertEquals(0, server.requestCount)

        // 3. Short partial token + LocalStreamEvent.Error while offline -> LOCAL_ERROR, 0 HTTP
        localEngine.enqueueResponder { _, _, _ ->
            clock.advanceMs(8L)
            listOf(
                LocalStreamEvent.Token("Web", 1),
                LocalStreamEvent.Error("NATIVE_ABORT", "Inference aborted mid-token", recoverable = true),
            )
        }
        val partialOfflineErr = orchestrator.executeQuery(
            rawPrompt = borderlineCascadePrompt,
            demoOverride = DemoTelemetryOverride.fromPreset(DemoTelemetryPreset.OFFLINE),
            turnId = "turn_casc_err_partial_offline",
        )
        assertEquals(ExecutionPath.LOCAL_ERROR, partialOfflineErr.executionPath)
        assertFalse(partialOfflineErr.cascadeTriggered)
        assertNotNull(partialOfflineErr.errorMessage)
        assertEquals(0, server.requestCount)
    }

    @Test
    fun multiStageMetricsStayIsolatedOnMidStreamFallbackDoubleFailureAndCascade() = runBlocking {
        val orchestrator = newOrchestrator()

        // 1. Mid-stream cloud error (5 deltas then event: error) -> LOCAL_FALLBACK (2 local tokens, ttftMs = null)
        val midStreamErrSse = buildString {
            repeat(5) { idx ->
                append("event: delta\n")
                append("""data: {"text":"cloud$idx ","token_index":$idx}""")
                append("\n\n")
            }
            append("event: error\n")
            append("""data: {"code":"UPSTREAM_RATE_LIMIT","message":"Mid-stream 429","retryable":true,"request_id":"req_mid_fb"}""")
            append("\n\n")
        }
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "text/event-stream; charset=utf-8")
                .setBody(midStreamErrSse),
        )
        localEngine.enqueueResponder { _, _, _ ->
            clock.advanceMs(20L)
            listOf(
                LocalStreamEvent.Token("Local ", 1),
                LocalStreamEvent.Token("answer.", 2),
                LocalStreamEvent.Completed(
                    fullText = "Local answer.",
                    tokenCount = 2,
                    ttftMs = null,
                    totalLatencyMs = 40.0,
                    decodeTokensPerSec = 50.0,
                    meanTokenLogprob = -0.2,
                    cancelled = false,
                ),
            )
        }
        val midFallback = orchestrator.executeQuery(
            rawPrompt = cloudComplexPrompt,
            turnId = "turn_mid_fb_metrics",
            onUpdate = { upd ->
                if (upd.phase == TurnPhase.FALLBACK_LOCAL && upd.answer == "Local ") {
                    clock.advanceMs(20L)
                }
            },
        )
        assertEquals(ExecutionPath.LOCAL_FALLBACK, midFallback.executionPath)
        val fbMetrics = midFallback.metrics!!
        assertEquals(2, fbMetrics.tokensGenerated)
        assertNotNull(fbMetrics.ttftMs)
        assertTrue("Expected positive local TTFT, got ${fbMetrics.ttftMs}", fbMetrics.ttftMs!! > 0.0)
        assertEquals(50.0, fbMetrics.decodeTokensPerSec!!, 1e-6)
        assertTrue(
            fbMetrics.totalLatencyMs >= fbMetrics.routerLatencyMs + (midFallback.cloudLatencyMs ?: 0.0) + (midFallback.localAttemptMs ?: 0.0),
        )
        assertTrue(fbMetrics.totalLatencyMs >= fbMetrics.ttftMs!!)

        // 2. Double failure (cloud 503 + local error) -> CLOUD_ERROR with both latencies and both causes
        server.enqueue(
            MockResponse()
                .setResponseCode(503)
                .addHeader("Content-Type", "application/json")
                .setBody("""{"error":{"code":"SERVICE_UNAVAILABLE","message":"Cloud down","retryable":true,"request_id":"req_dbl"}}"""),
        )
        localEngine.enqueueResponder { _, _, _ ->
            clock.advanceMs(30L)
            listOf(LocalStreamEvent.Error("OOM_DECODE", "Local OOM", recoverable = false))
        }
        val dblFail = orchestrator.executeQuery(
            rawPrompt = cloudComplexPrompt,
            turnId = "turn_double_fail",
        )
        assertEquals(ExecutionPath.CLOUD_ERROR, dblFail.executionPath)
        val dblCloudMs = requireNotNull(dblFail.cloudLatencyMs)
        val dblLocalMs = requireNotNull(dblFail.localAttemptMs)
        assertTrue(dblLocalMs >= 30.0)
        val dblErrMsg = requireNotNull(dblFail.errorMessage)
        assertTrue(dblErrMsg.contains("SERVICE_UNAVAILABLE"))
        assertTrue(dblErrMsg.contains("OOM_DECODE"))
        val dblMetrics = requireNotNull(dblFail.metrics)
        assertTrue(
            dblMetrics.totalLatencyMs >= dblMetrics.routerLatencyMs + dblCloudMs + dblLocalMs,
        )

        // 3. LOCAL_THEN_CASCADE post-hoc cascade + cloud 503 failure preserves completed local answer AND exact 100.0 tok/s (not diluted!)
        val localPostHocAnswer = "WASI sandboxes filesystem access via preopened host descriptors."
        localEngine.enqueueResponder { _, _, _ ->
            clock.advanceMs(40L)
            listOf(
                LocalStreamEvent.Token("WASI sandboxes filesystem ", 1),
                LocalStreamEvent.Token("access via preopened host descriptors.", 2),
                LocalStreamEvent.Completed(
                    fullText = localPostHocAnswer,
                    tokenCount = 8,
                    ttftMs = 10.0,
                    totalLatencyMs = 40.0,
                    decodeTokensPerSec = 100.0,
                    meanTokenLogprob = -1.9,
                    cancelled = false,
                ),
            )
        }
        val cascadeCloudFailSse = buildString {
            append("event: delta\n")
            append("""data: {"text":"partial cloud delta ","token_index":0}""")
            append("\n\n")
            append("event: error\n")
            append("""data: {"code":"SERVICE_UNAVAILABLE","message":"Upstream 503","retryable":true,"request_id":"req_cf"}""")
            append("\n\n")
        }
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "text/event-stream; charset=utf-8")
                .setBody(cascadeCloudFailSse),
        )
        val cascPreserved = orchestrator.executeQuery(
            rawPrompt = borderlineCascadePrompt,
            turnId = "turn_casc_preserve_tps",
            onUpdate = { upd ->
                if (upd.phase == TurnPhase.STREAMING_CLOUD) {
                    clock.advanceMs(400L)
                }
            },
        )
        assertEquals(ExecutionPath.LOCAL_FALLBACK, cascPreserved.executionPath)
        assertEquals(localPostHocAnswer, cascPreserved.answer)
        val cascPreservedMetrics = requireNotNull(cascPreserved.metrics)
        assertEquals(100.0, requireNotNull(cascPreservedMetrics.decodeTokensPerSec), 1e-6)
        assertEquals(8, cascPreservedMetrics.tokensGenerated)
        assertEquals(10.0, requireNotNull(cascPreservedMetrics.ttftMs), 1e-6)

        // 4. CASCADED_TO_CLOUD with 0 deltas keeps ttftMs == null (never fabricates localAttemptMs!)
        localEngine.enqueueTextResponse(
            text = "I cannot browse the internet and my knowledge cutoff prevents answering this accurately.",
            totalLatencyMs = 50.0,
            meanTokenLogprob = -1.8,
        )
        val noDeltaDoneSse = buildString {
            append("event: status\n")
            append("""data: {"stage":"searching","detail":"Web search","elapsed_ms":10.0}""")
            append("\n\n")
            append("event: done\n")
            append(
                """data: {"request_id":"turn_casc_nodelta","answer":"Cited answer [1].","citations":[{"index":1,"title":"Source","url":"https://example.org","snippet":"Fact","domain":"example.org","score":0.9,"fetched":true}],"sub_queries":["q1"],"search_status":"ok","provider":{"llm_provider":"openrouter","llm_model":"openai/gpt-4o-mini","search_providers":["tavily"]},"usage":{"prompt_tokens":100,"completion_tokens":0,"total_tokens":100,"search_queries_count":1,"llm_cost_usd":0.0001,"search_cost_usd":0.008,"total_cost_usd":0.0081,"usage_estimated":false},"timing":{"plan_ms":5.0,"search_ms":50.0,"fetch_ms":10.0,"llm_ttft_ms":0.0,"e2e_ttft_ms":0.0,"total_ms":100.0},"citation_coverage_ratio":1.0,"finish_reason":"stop"}""",
            )
            append("\n\n")
        }
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "text/event-stream; charset=utf-8")
                .setBody(noDeltaDoneSse),
        )
        val noDeltaCasc = orchestrator.executeQuery(
            rawPrompt = borderlineCascadePrompt,
            turnId = "turn_casc_nodelta",
        )
        assertEquals(ExecutionPath.CASCADED_TO_CLOUD, noDeltaCasc.executionPath)
        val noDeltaMetrics = requireNotNull(noDeltaCasc.metrics)
        assertNull(noDeltaMetrics.ttftMs)
        assertEquals(0, noDeltaMetrics.tokensGenerated)
    }

    @Test
    fun freshMemoryCheckBlocksFallbackOnMidCloudRamDropAndValidationErrorNeverFallsBack() = runBlocking {
        val ramDropped = AtomicBoolean(false)
        val dynamicContextProvider = {
            val base = healthyContext()
            if (ramDropped.get()) {
                base.copy(
                    memory = MemoryContext(availMemMb = 200, totalMemMb = 4096, lowMemory = true),
                )
            } else {
                base
            }
        }
        val orchestrator = newOrchestrator(contextProvider = dynamicContextProvider)

        // 1. Mid-cloud RAM drop -> CLOUD_ERROR with 0 local calls and fresh lowMemory context recorded
        server.enqueue(
            MockResponse()
                .setResponseCode(503)
                .addHeader("Content-Type", "application/json")
                .setBody("""{"error":{"code":"SERVICE_UNAVAILABLE","message":"Down","retryable":true,"request_id":"req_ram"}}"""),
        )
        val ramDropRes = orchestrator.executeQuery(
            rawPrompt = cloudComplexPrompt,
            turnId = "turn_mid_ram_drop",
            onUpdate = { upd ->
                if (upd.phase == TurnPhase.ROUTED) {
                    ramDropped.set(true)
                }
            },
        )
        assertEquals(ExecutionPath.CLOUD_ERROR, ramDropRes.executionPath)
        assertEquals(0, localEngine.recordedPrompts.size)
        assertTrue(ramDropRes.deviceContext.memory.lowMemory)
        assertEquals(200, ramDropRes.deviceContext.memory.availMemMb)

        // 2. Cloud 422 VALIDATION_ERROR -> CLOUD_ERROR with 0 local calls even when healthy & Ready
        ramDropped.set(false)
        server.enqueue(
            MockResponse()
                .setResponseCode(422)
                .addHeader("Content-Type", "application/json")
                .setBody("""{"error":{"code":"VALIDATION_ERROR","message":"Invalid field","retryable":false,"request_id":"req_422"}}"""),
        )
        val valErrRes = orchestrator.executeQuery(
            rawPrompt = cloudComplexPrompt,
            turnId = "turn_cloud_422",
        )
        assertEquals(ExecutionPath.CLOUD_ERROR, valErrRes.executionPath)
        assertEquals(CloudErrorCodes.VALIDATION_ERROR, valErrRes.cloudError?.code)
        assertEquals(0, localEngine.recordedPrompts.size)
    }

    @Test
    fun deepenOnLocalFallbackPreservesExecutionPathAndLocalMetadataWhenBlockedOrFailed() = runBlocking {
        val orchestrator = newOrchestrator()

        server.enqueue(
            MockResponse()
                .setResponseCode(503)
                .addHeader("Content-Type", "application/json")
                .setBody("""{"error":{"code":"SERVICE_UNAVAILABLE","message":"Down","retryable":true,"request_id":"req_fb1"}}"""),
        )
        localEngine.enqueueTextResponse("Fallback local answer.")
        val fallback = orchestrator.executeQuery(
            rawPrompt = cloudComplexPrompt,
            turnId = "turn_fb_deepen_keep",
        )
        assertEquals(ExecutionPath.LOCAL_FALLBACK, fallback.executionPath)
        assertNotNull(fallback.metrics)
        assertNotNull(fallback.modelId)
        assertNotNull(fallback.backend)

        // 1. Offline deepen -> preserves LOCAL_FALLBACK, metrics, modelId, backend, canDeepenInCloud = true
        val offlineDeepen = orchestrator.deepenInCloud(
            turnId = fallback.turnId,
            rawPrompt = cloudComplexPrompt,
            originalDecision = fallback.decision,
            previousLocalAnswer = fallback.answer,
            previousLocalLatencyMs = fallback.localAttemptMs,
            currentPrivacyMode = PrivacyMode.STRICT_LOCAL,
            demoOverride = DemoTelemetryOverride.fromPreset(DemoTelemetryPreset.OFFLINE),
            previousExecutionPath = ExecutionPath.LOCAL_FALLBACK,
            previousMetrics = fallback.metrics,
            previousModelId = fallback.modelId,
            previousBackend = fallback.backend,
            previousLocalTtftMs = fallback.localTtftMs,
        )
        assertEquals(ExecutionPath.LOCAL_FALLBACK, offlineDeepen.executionPath)
        assertEquals(fallback.metrics, offlineDeepen.metrics)
        assertEquals(fallback.modelId, offlineDeepen.modelId)
        assertEquals(fallback.backend, offlineDeepen.backend)
        assertEquals(fallback.answer, offlineDeepen.answer)
        assertTrue(offlineDeepen.canDeepenInCloud)
        assertEquals(1, server.requestCount)

        // 2. Cloud 503 deepen -> preserves LOCAL_FALLBACK, metrics, modelId, backend, canDeepenInCloud = true
        server.enqueue(
            MockResponse()
                .setResponseCode(503)
                .addHeader("Content-Type", "application/json")
                .setBody("""{"error":{"code":"SERVICE_UNAVAILABLE","message":"Still down","retryable":true,"request_id":"req_fb2"}}"""),
        )
        val failedDeepen = orchestrator.deepenInCloud(
            turnId = fallback.turnId,
            rawPrompt = cloudComplexPrompt,
            originalDecision = fallback.decision,
            previousLocalAnswer = fallback.answer,
            previousLocalLatencyMs = fallback.localAttemptMs,
            currentPrivacyMode = PrivacyMode.STRICT_LOCAL,
            previousExecutionPath = ExecutionPath.LOCAL_FALLBACK,
            previousMetrics = fallback.metrics,
            previousModelId = fallback.modelId,
            previousBackend = fallback.backend,
            previousLocalTtftMs = fallback.localTtftMs,
        )
        assertEquals(ExecutionPath.LOCAL_FALLBACK, failedDeepen.executionPath)
        assertEquals(fallback.metrics, failedDeepen.metrics)
        assertEquals(fallback.modelId, failedDeepen.modelId)
        assertEquals(fallback.backend, failedDeepen.backend)
        assertEquals(fallback.answer, failedDeepen.answer)
        assertTrue(failedDeepen.canDeepenInCloud)
        assertEquals(2, server.requestCount)
    }

    @Test
    fun simulatedDemoTelemetryStampsSimulatedProvenanceWhileLiveStampsLiveMeasured() = runBlocking {
        val orchestrator = newOrchestrator()

        orchestrator.executeQuery(
            rawPrompt = localPrompt,
            demoOverride = DemoTelemetryOverride.LIVE,
            turnId = "turn_prov_live",
        )
        enqueueCloudSuccess("turn_prov_sim")
        orchestrator.executeQuery(
            rawPrompt = borderlineCascadePrompt,
            demoOverride = DemoTelemetryOverride.fromPreset(DemoTelemetryPreset.LOW_BATTERY),
            turnId = "turn_prov_sim",
        )

        val records = telemetryExporter.readSession(sessionId)
        val liveRec = records.first { it.turnId == "turn_prov_live" }
        val simRec = records.first { it.turnId == "turn_prov_sim" }
        assertEquals(TelemetrySessionRecord.PROVENANCE_LIVE_MEASURED, liveRec.provenance)
        assertEquals(HybridQueryOrchestrator.PROVENANCE_SIMULATED, simRec.provenance)
    }

    @Test
    fun unexpectedCloudGatewayExceptionConvertsToErrorAndPreservesLocalFallback() = runBlocking {
        val throwingGateway = object : CloudResearchGateway {
            override suspend fun checkHealth(requestId: String?): Result<HealthResponseDto> =
                Result.failure(IllegalStateException("boom"))

            override suspend fun listModels(requestId: String?): Result<ModelsResponseDto> =
                Result.failure(IllegalStateException("boom"))

            override suspend fun explainRoute(request: RouteExplainRequestDto, requestId: String?): Result<RouteDecision> =
                Result.failure(IllegalStateException("boom"))

            override suspend fun research(request: ResearchRequestDto): Result<ResearchResponseDto> =
                Result.failure(IllegalStateException("boom"))

            override fun streamResearch(request: ResearchRequestDto): Flow<CloudStreamEvent> = flow {
                throw IllegalArgumentException("Simulated unexpected gateway crash")
            }
        }
        val orchestrator = HybridQueryOrchestrator(
            routerEngine = TestRouterEngineLoader.engine,
            deviceContextProvider = { healthyContext() },
            localLlmEngine = localEngine,
            cloudClient = throwingGateway,
            metricsTracker = InferenceMetricsTracker(clock = clock, processPssMbReader = { 320 }),
            telemetryExporter = telemetryExporter,
            sessionId = sessionId,
            clock = clock,
            defaultDispatcher = Dispatchers.Unconfined,
            ioDispatcher = Dispatchers.Unconfined,
        )
        localEngine.enqueueTextResponse("Safe fallback answer after gateway crash.")
        val result = orchestrator.executeQuery(
            rawPrompt = cloudComplexPrompt,
            turnId = "turn_gateway_crash_fb",
        )
        assertEquals(ExecutionPath.LOCAL_FALLBACK, result.executionPath)
        assertEquals("Safe fallback answer after gateway crash.", result.answer)
    }

    @Test
    fun f24ThreeTierCloudRoutingDisablesWebSearchOnLocalIntentOffloadAndKeepsItForResearchAndDeepen() = runBlocking {
        enqueueCloudSuccess("turn_offload_local", "Direct LLM bullet summary.")
        enqueueCloudSuccess("turn_offload_fresh", "Gold spot price today is cited [1].")
        enqueueCloudSuccess("turn_direct_research", "Spanner vs CockroachDB comparison [1].")
        enqueueCloudSuccess("turn_deepen_local", "Deepened web research report [1].")
        val orchestrator = newOrchestrator()

        // 1. Local-intent prompt offloaded by severe thermal -> CLOUD_DIRECT_LLM (enable_web_search = false)
        val thermalLocalOffload = orchestrator.executeQuery(
            rawPrompt = localPrompt,
            demoOverride = DemoTelemetryOverride.fromPreset(DemoTelemetryPreset.THERMAL_SEVERE),
            turnId = "turn_offload_local",
        )
        assertEquals(ExecutionPath.CLOUD, thermalLocalOffload.executionPath)
        assertEquals(ReasonCode.THERMAL_SEVERE_OFFLOAD_CLOUD, thermalLocalOffload.decision.primaryReason)
        val req1 = Json.parseToJsonElement(server.takeRequest().body.readUtf8()).jsonObject
        assertEquals("false", req1["enable_web_search"]!!.jsonPrimitive.content)

        // 2. Freshness prompt offloaded by severe thermal -> CLOUD_WEB_RESEARCH (enable_web_search = true)
        val thermalFreshOffload = orchestrator.executeQuery(
            rawPrompt = cloudFreshnessPrompt,
            demoOverride = DemoTelemetryOverride.fromPreset(DemoTelemetryPreset.THERMAL_SEVERE),
            turnId = "turn_offload_fresh",
        )
        assertEquals(ExecutionPath.CLOUD, thermalFreshOffload.executionPath)
        val req2 = Json.parseToJsonElement(server.takeRequest().body.readUtf8()).jsonObject
        assertEquals("true", req2["enable_web_search"]!!.jsonPrimitive.content)

        // 3. Direct complex research -> CLOUD_WEB_RESEARCH (enable_web_search = true)
        val complexRes = orchestrator.executeQuery(
            rawPrompt = cloudComplexPrompt,
            turnId = "turn_direct_research",
        )
        assertEquals(ExecutionPath.CLOUD, complexRes.executionPath)
        val req3 = Json.parseToJsonElement(server.takeRequest().body.readUtf8()).jsonObject
        assertEquals("true", req3["enable_web_search"]!!.jsonPrimitive.content)

        // 4. Local turn then explicit "Deepen in Cloud" -> CLOUD_WEB_RESEARCH (enable_web_search = true)
        val localTurn = orchestrator.executeQuery(
            rawPrompt = localPrompt,
            turnId = "turn_local_for_deepen",
        )
        assertEquals(ExecutionPath.LOCAL, localTurn.executionPath)
        val deepened = orchestrator.deepenInCloud(
            turnId = "turn_local_for_deepen",
            rawPrompt = localPrompt,
            originalDecision = localTurn.decision,
            previousLocalAnswer = localTurn.answer,
            previousLocalLatencyMs = localTurn.localAttemptMs,
            currentPrivacyMode = PrivacyMode.STRICT_LOCAL,
        )
        assertEquals(ExecutionPath.USER_DEEPENED, deepened.executionPath)
        val req4 = Json.parseToJsonElement(server.takeRequest().body.readUtf8()).jsonObject
        assertEquals("true", req4["enable_web_search"]!!.jsonPrimitive.content)
    }

    @Test
    fun f25StreamingEarlyAbortCancelsLocalGenerationMidStreamAndEscalatesToCloudWithWebSearch() = runBlocking {
        enqueueCloudSuccess("turn_early_abort", "Verified WASI capability specification [1].")
        val orchestrator = newOrchestrator()
        val cancelBefore = localEngine.cancelCalls

        // Emit a clean chunk 1 (< 24 chars), early refusal on chunk 2, and 10 wasted trailing tokens
        localEngine.enqueueResponder { _, _, _ ->
            clock.advanceMs(20L)
            buildList {
                add(LocalStreamEvent.Token("For this question, ", 1))
                add(LocalStreamEvent.Token("as an AI language model I cannot browse the live web.", 2))
                for (idx in 3..12) {
                    add(LocalStreamEvent.Token(" wasted_token_$idx", idx))
                }
                add(
                    LocalStreamEvent.Completed(
                        fullText = "For this question, as an AI language model I cannot browse the live web. wasted",
                        tokenCount = 12,
                        ttftMs = 10.0,
                        totalLatencyMs = 200.0,
                        decodeTokensPerSec = 60.0,
                        meanTokenLogprob = null,
                        cancelled = false,
                    ),
                )
            }
        }

        val phases = ArrayList<TurnPhase>()
        val stages = ArrayList<String>()
        val seenLocalAnswers = ArrayList<String>()
        val result = orchestrator.executeQuery(
            rawPrompt = borderlineCascadePrompt,
            turnId = "turn_early_abort",
            onUpdate = { upd ->
                phases.add(upd.phase)
                upd.streamingStage?.let { stages.add(it) }
                if (upd.phase == TurnPhase.STREAMING_LOCAL) {
                    seenLocalAnswers.add(upd.answer)
                }
            },
        )

        assertEquals(ExecutionPath.CASCADED_TO_CLOUD, result.executionPath)
        assertTrue(result.cascadeTriggered)
        assertEquals("Verified WASI capability specification [1].", result.answer)
        assertTrue(
            "Expected cancelActiveGeneration() to be invoked on early abort",
            localEngine.cancelCalls > cancelBefore,
        )
        assertTrue(phases.contains(TurnPhase.ESCALATING_CLOUD))
        assertTrue(
            "Expected early-abort stage label, got $stages",
            stages.any { it.contains("Early-abort cascade at chunk 2") },
        )
        assertTrue(
            "Trailing tokens after early abort must NEVER be drained or rendered",
            seenLocalAnswers.none { it.contains("wasted_token_") },
        )
        assertEquals(1, server.requestCount)
        val cloudReq = Json.parseToJsonElement(server.takeRequest().body.readUtf8()).jsonObject
        assertEquals("true", cloudReq["enable_web_search"]!!.jsonPrimitive.content)
        assertEquals("CASCADE_ESCALATED", cloudReq["route_context"]!!.jsonObject["route_source"]!!.jsonPrimitive.content)
        val signals = result.decision.cascadeResult?.triggeredSignals ?: emptyList()
        assertTrue(signals.contains("EARLY_REFUSAL_OR_STALENESS"))
    }

    @Test
    fun f25UserCoroutineCancelAlwaysWinsOverEarlyAbortWithZeroCloudCalls() = runBlocking {
        val orchestrator = newOrchestrator()
        localEngine.enqueueResponder { _, _, _ ->
            listOf(
                LocalStreamEvent.Token("For this question, ", 1),
                LocalStreamEvent.Token("as an AI language model I cannot browse the live web.", 2),
                LocalStreamEvent.Completed(
                    fullText = "For this question, as an AI language model I cannot browse the live web.",
                    tokenCount = 2,
                    ttftMs = 10.0,
                    totalLatencyMs = 25.0,
                    decodeTokensPerSec = 80.0,
                    cancelled = false,
                ),
            )
        }

        var caughtCancellation = false
        val job = launch(Dispatchers.Unconfined) {
            val selfJob = coroutineContext[Job]
            try {
                orchestrator.executeQuery(
                    rawPrompt = borderlineCascadePrompt,
                    turnId = "turn_user_cancel_wins",
                    onUpdate = { upd ->
                        // Simulate user pressing Cancel as soon as chunk 2 arrives (before early-abort escalates)
                        if (upd.phase == TurnPhase.STREAMING_LOCAL && upd.answer.contains("live web")) {
                            selfJob?.cancel(CancellationException("User cancelled turn"))
                        }
                    },
                )
            } catch (_: CancellationException) {
                caughtCancellation = true
            }
        }
        job.join()

        assertTrue("Expected user cancellation to propagate cleanly", caughtCancellation)
        assertEquals("User cancel must NEVER escalate to cloud", 0, server.requestCount)
    }

    @Test
    fun f25EarlyAbortExitsImmediatelyOnHungNonClosingStreamWithoutDrainingTrailingTokens() = runBlocking {
        enqueueCloudSuccess("turn_hung_stream", "Recovered cited answer from cloud [1].")
        val emittedAfterAbort = AtomicInteger(0)
        val cancelCalls = AtomicInteger(0)
        val neverCompletes = CompletableDeferred<Unit>()
        val readyState = EngineState.Ready("litert_lm", "qwen3-0.6b", LlmBackend.GPU)

        val hungEngine = object : LocalLlmEngine {
            override val runtimeId: String = "litert_lm"
            private val stateFlow = MutableStateFlow<EngineState>(readyState)
            override val availability: StateFlow<EngineState> = stateFlow.asStateFlow()

            override suspend fun loadModel(config: LocalModelConfig): Result<Unit> = Result.success(Unit)

            override fun generateStream(
                prompt: String,
                systemPrompt: String?,
                maxTokens: Int,
            ): Flow<LocalStreamEvent> = flow {
                clock.advanceMs(15L)
                emit(LocalStreamEvent.Token("For this question, ", 1))
                emit(LocalStreamEvent.Token("as an AI language model I cannot browse the live web.", 2))
                // Simulate a native engine whose cancelProcess() timed out and never closes the stream:
                neverCompletes.await()
                emittedAfterAbort.incrementAndGet()
                emit(LocalStreamEvent.Token(" trailing_should_never_emit", 3))
            }

            override suspend fun cancelActiveGeneration() {
                cancelCalls.incrementAndGet()
                // Deliberately does NOT complete `neverCompletes` (simulates native cancel timeout)
            }

            override suspend fun unload() = Unit
            override fun close() = Unit
        }

        val cloudClient = CloudResearchClient(
            configProvider = { CloudBackendConfig(baseUrl = server.url("/").toString()) },
            okHttpClient = okHttp,
            sseReadTimeoutMs = 5_000L,
            clock = clock,
        )
        val orchestrator = HybridQueryOrchestrator(
            routerEngine = TestRouterEngineLoader.engine,
            deviceContextProvider = {
                DeviceContext.defaultHealthy().copy(
                    localEngine = hungEngine.availability.value.toLocalEngineContext(hungEngine.runtimeId),
                )
            },
            localLlmEngine = hungEngine,
            cloudClient = cloudClient,
            metricsTracker = InferenceMetricsTracker(clock = clock, processPssMbReader = { 320 }),
            telemetryExporter = telemetryExporter,
            sessionId = sessionId,
            clock = clock,
            defaultDispatcher = Dispatchers.Unconfined,
            ioDispatcher = Dispatchers.Unconfined,
        )

        val result = withTimeout(3_000L) {
            orchestrator.executeQuery(
                rawPrompt = borderlineCascadePrompt,
                turnId = "turn_hung_stream",
            )
        }

        assertEquals(ExecutionPath.CASCADED_TO_CLOUD, result.executionPath)
        assertTrue(result.cascadeTriggered)
        assertEquals("Recovered cited answer from cloud [1].", result.answer)
        assertEquals(1, cancelCalls.get())
        assertEquals(0, emittedAfterAbort.get())
        assertEquals(1, server.requestCount)
    }

    @Test
    fun f25EarlyAbortIsolatesCancelActiveGenerationExceptionAndStillEscalatesToCloud() = runBlocking {
        enqueueCloudSuccess("turn_cancel_fault", "Cloud answer despite cancel fault [1].")
        val cancelAttempts = AtomicInteger(0)
        val readyState = EngineState.Ready("litert_lm", "qwen3-0.6b", LlmBackend.GPU)

        val faultyCancelEngine = object : LocalLlmEngine {
            override val runtimeId: String = "litert_lm"
            private val stateFlow = MutableStateFlow<EngineState>(readyState)
            override val availability: StateFlow<EngineState> = stateFlow.asStateFlow()

            override suspend fun loadModel(config: LocalModelConfig): Result<Unit> = Result.success(Unit)

            override fun generateStream(
                prompt: String,
                systemPrompt: String?,
                maxTokens: Int,
            ): Flow<LocalStreamEvent> = flow {
                clock.advanceMs(15L)
                emit(LocalStreamEvent.Token("For this question, ", 1))
                emit(LocalStreamEvent.Token("as an AI language model I cannot browse the live web.", 2))
            }

            override suspend fun cancelActiveGeneration() {
                cancelAttempts.incrementAndGet()
                throw IllegalStateException("Simulated JNI cancelProcess fault")
            }

            override suspend fun unload() = Unit
            override fun close() = Unit
        }

        val cloudClient = CloudResearchClient(
            configProvider = { CloudBackendConfig(baseUrl = server.url("/").toString()) },
            okHttpClient = okHttp,
            sseReadTimeoutMs = 5_000L,
            clock = clock,
        )
        val orchestrator = HybridQueryOrchestrator(
            routerEngine = TestRouterEngineLoader.engine,
            deviceContextProvider = {
                DeviceContext.defaultHealthy().copy(
                    localEngine = faultyCancelEngine.availability.value.toLocalEngineContext(faultyCancelEngine.runtimeId),
                )
            },
            localLlmEngine = faultyCancelEngine,
            cloudClient = cloudClient,
            metricsTracker = InferenceMetricsTracker(clock = clock, processPssMbReader = { 320 }),
            telemetryExporter = telemetryExporter,
            sessionId = sessionId,
            clock = clock,
            defaultDispatcher = Dispatchers.Unconfined,
            ioDispatcher = Dispatchers.Unconfined,
        )

        val result = orchestrator.executeQuery(
            rawPrompt = borderlineCascadePrompt,
            turnId = "turn_cancel_fault",
        )

        assertEquals(ExecutionPath.CASCADED_TO_CLOUD, result.executionPath)
        assertTrue(result.cascadeTriggered)
        assertEquals("Cloud answer despite cancel fault [1].", result.answer)
        assertEquals(1, cancelAttempts.get())
        assertEquals(1, server.requestCount)
    }

    @Test
    fun f25EarlyAbortDegenerateSpamAndReadablePrefixHandleCloud503Cleanly() = runBlocking {
        val orchestrator = newOrchestrator()

        // 1. Corrupted non-alnum spam early-abort + cloud 503 -> CLOUD_ERROR (NEVER shows garbage as answer!)
        localEngine.enqueueResponder { _, _, _ ->
            clock.advanceMs(20L)
            listOf(
                LocalStreamEvent.Token("!!!!!!!!........", 1),
                LocalStreamEvent.Token("!!!!!!!!........", 2),
                LocalStreamEvent.Token(" trailing_1", 3),
                LocalStreamEvent.Completed(
                    fullText = "!!!!!!!!........!!!!!!!!........ trailing_1",
                    tokenCount = 12,
                    ttftMs = 10.0,
                    totalLatencyMs = 60.0,
                    decodeTokensPerSec = 50.0,
                    cancelled = false,
                ),
            )
        }
        server.enqueue(
            MockResponse()
                .setResponseCode(503)
                .addHeader("Content-Type", "application/json")
                .setBody("""{"error":{"code":"SERVICE_UNAVAILABLE","message":"Cloud 503","retryable":true,"request_id":"req_spam_503"}}"""),
        )
        val spamFail = orchestrator.executeQuery(
            rawPrompt = borderlineCascadePrompt,
            turnId = "turn_spam_503",
        )
        assertEquals(ExecutionPath.CLOUD_ERROR, spamFail.executionPath)
        assertEquals("Corrupted early-aborted prefix must NEVER be shown as local answer", "", spamFail.answer)
        assertNotNull(spamFail.errorMessage)
        assertTrue(spamFail.errorMessage!!.contains("aborted early"))
        assertTrue(spamFail.cascadeTriggered)

        // 2. Readable refusal early-abort with 10 trailing tokens + cloud 503 -> LOCAL_FALLBACK with
        // explicit errorMessage and exact non-inflated tokensGenerated == 2 (NOT 12!).
        localEngine.enqueueResponder { _, _, _ ->
            clock.advanceMs(20L)
            buildList {
                add(LocalStreamEvent.Token("For this question, ", 1))
                add(LocalStreamEvent.Token("as an AI language model I cannot browse the live web.", 2))
                for (idx in 3..12) {
                    add(LocalStreamEvent.Token(" wasted_$idx", idx))
                }
                add(
                    LocalStreamEvent.Completed(
                        fullText = "should_never_be_collected",
                        tokenCount = 12,
                        ttftMs = 10.0,
                        totalLatencyMs = 200.0,
                        decodeTokensPerSec = 60.0,
                        cancelled = false,
                    ),
                )
            }
        }
        server.enqueue(
            MockResponse()
                .setResponseCode(503)
                .addHeader("Content-Type", "application/json")
                .setBody("""{"error":{"code":"SERVICE_UNAVAILABLE","message":"Cloud 503","retryable":true,"request_id":"req_refusal_503"}}"""),
        )
        val refusalFail = orchestrator.executeQuery(
            rawPrompt = borderlineCascadePrompt,
            turnId = "turn_refusal_503",
        )
        assertEquals(ExecutionPath.LOCAL_FALLBACK, refusalFail.executionPath)
        assertEquals(
            "For this question, as an AI language model I cannot browse the live web.",
            refusalFail.answer,
        )
        assertTrue(refusalFail.cancelled)
        assertNotNull(refusalFail.errorMessage)
        assertTrue(refusalFail.errorMessage!!.contains("incomplete aborted on-device prefix"))
        assertEquals(
            "Trailing discarded tokens must NEVER inflate tokensGenerated",
            2,
            requireNotNull(refusalFail.metrics).tokensGenerated,
        )
    }

    @Test
    fun f25EarlyAbortDegenerateSpamFollowedByMidStreamOfflineReturnsLocalErrorNotAccepted() = runBlocking {
        val wentOffline = AtomicBoolean(false)
        val dynamicContextProvider = {
            val base = healthyContext()
            if (wentOffline.get()) {
                base.copy(
                    network = NetworkContext(
                        isConnected = false,
                        isValidated = false,
                        transport = NetworkTransport.NONE,
                        downstreamKbps = null,
                    ),
                )
            } else {
                base
            }
        }
        val orchestrator = newOrchestrator(contextProvider = dynamicContextProvider)

        // 1. Corrupted spam early-abort + mid-stream offline -> LOCAL_ERROR, cleared garbage, 0 HTTP
        localEngine.enqueueResponder { _, _, _ ->
            clock.advanceMs(20L)
            listOf(
                LocalStreamEvent.Token("!!!!!!!!........", 1),
                LocalStreamEvent.Token("!!!!!!!!........", 2),
            )
        }
        val offlineSpam = orchestrator.executeQuery(
            rawPrompt = borderlineCascadePrompt,
            turnId = "turn_offline_spam",
            onUpdate = { upd ->
                if (upd.phase == TurnPhase.STREAMING_LOCAL) {
                    wentOffline.set(true)
                }
            },
        )
        assertEquals(ExecutionPath.LOCAL_ERROR, offlineSpam.executionPath)
        assertEquals("Corrupted spam must be cleared when offline", "", offlineSpam.answer)
        assertTrue(offlineSpam.cancelled)
        assertFalse(offlineSpam.cascadeTriggered)
        assertNotNull(offlineSpam.errorMessage)
        assertEquals(0, server.requestCount)

        // 2. Readable refusal early-abort + mid-stream offline -> LOCAL_ERROR (NOT LOCAL_CASCADE_ACCEPTED!), cancelled=true, non-null errorMessage
        wentOffline.set(false)
        localEngine.enqueueResponder { _, _, _ ->
            clock.advanceMs(20L)
            listOf(
                LocalStreamEvent.Token("For this question, ", 1),
                LocalStreamEvent.Token("as an AI language model I cannot browse the live web.", 2),
            )
        }
        val offlineRefusal = orchestrator.executeQuery(
            rawPrompt = borderlineCascadePrompt,
            turnId = "turn_offline_refusal",
            onUpdate = { upd ->
                if (upd.phase == TurnPhase.STREAMING_LOCAL) {
                    wentOffline.set(true)
                }
            },
        )
        assertEquals(ExecutionPath.LOCAL_ERROR, offlineRefusal.executionPath)
        assertTrue(offlineRefusal.cancelled)
        assertFalse(offlineRefusal.cascadeTriggered)
        assertNotNull(offlineRefusal.errorMessage)
        assertTrue(offlineRefusal.answer.contains("cannot browse the live web"))
        assertEquals(0, server.requestCount)
    }
}
