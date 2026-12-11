package com.hybridai.router.app.orchestrator

import android.content.Context
import androidx.test.core.app.ApplicationProvider
import com.hybridai.router.app.AppContainer
import com.hybridai.router.app.AppSettings
import com.hybridai.router.app.AppSettingsStore
import com.hybridai.router.app.RouterInitState
import com.hybridai.router.app.network.CloudBackendConfig
import com.hybridai.router.app.network.CloudResearchClient
import com.hybridai.router.app.testutil.FakeLocalLlmEngine
import com.hybridai.router.app.testutil.FakeMonotonicClock
import com.hybridai.router.app.testutil.InMemorySettingsRepository
import com.hybridai.router.app.testutil.MainDispatcherRule
import com.hybridai.router.app.testutil.TestRouterEngineLoader
import com.hybridai.router.app.ui.RouterViewModel
import com.hybridai.router.app.ui.RoutingBadgeKind
import com.hybridai.router.core.CloudExecutionMode
import com.hybridai.router.core.DeviceContext
import com.hybridai.router.core.NetworkContext
import com.hybridai.router.core.NetworkTransport
import com.hybridai.router.core.PayloadAwareModelLoader
import com.hybridai.router.core.PayloadAwareRouterClassifier
import com.hybridai.router.core.PrewarmHint
import com.hybridai.router.core.PrivacyMode
import com.hybridai.router.core.ReasonCode
import com.hybridai.router.core.ThermalContext
import com.hybridai.router.core.ThermalStatus
import com.hybridai.router.ondevice.EngineState
import com.hybridai.router.ondevice.LlmBackend
import com.hybridai.router.ondevice.LocalStreamEvent
import com.hybridai.router.ondevice.ModelManager
import com.hybridai.router.ondevice.toLocalEngineContext
import com.hybridai.router.telemetry.InferenceMetricsTracker
import com.hybridai.router.telemetry.TelemetryExporter
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.Json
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
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File
import java.util.concurrent.TimeUnit

@OptIn(ExperimentalCoroutinesApi::class)
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class RoutingStrategySwitcherTest {

    @get:Rule
    val mainDispatcherRule = MainDispatcherRule()

    @get:Rule
    val tempFolder = TemporaryFolder()

    private lateinit var server: MockWebServer
    private lateinit var okHttp: OkHttpClient
    private lateinit var clock: FakeMonotonicClock
    private lateinit var localEngine: FakeLocalLlmEngine
    private lateinit var telemetryExporter: TelemetryExporter
    private val sessionId = "strategy_switcher_session"

    private val localPrompt =
        "Summarize this short meeting note into two bullets: Team finished API tests early and deferred dark mode to next sprint."
    private val cloudComplexPrompt =
        "Compare Google Cloud Spanner, CockroachDB, and Amazon Aurora DSQL for globally distributed financial workloads with citations."
    private val cloudFreshnessPrompt =
        "What is the current spot price of gold per ounce today?"
    private val piiCloudPrompt =
        "Look up today's gold price and IRS filing dates for secret.user@example.org with SSN 123-45-6789."

    private val realV3Classifier: PayloadAwareRouterClassifier by lazy {
        val file = locateV3BalancedModelFile()
        PayloadAwareRouterClassifier.fromFile(file, verifySha256 = true)
    }

    @Before
    fun setUp() {
        server = MockWebServer()
        server.start()
        clock = FakeMonotonicClock(initialNanos = 10_000_000_000L)
        okHttp = OkHttpClient.Builder()
            .connectTimeout(5, TimeUnit.SECONDS)
            .readTimeout(5, TimeUnit.SECONDS)
            .writeTimeout(5, TimeUnit.SECONDS)
            .addInterceptor { chain ->
                clock.advanceMs(20L)
                chain.proceed(chain.request())
            }
            .build()
        localEngine = FakeLocalLlmEngine(
            initialState = EngineState.Ready("litert_lm", "qwen3-0.6b", LlmBackend.GPU),
            onAdvanceMs = { ms -> clock.advanceMs(ms) },
        )
        telemetryExporter = TelemetryExporter(tempFolder.newFolder("telemetry_strategies"))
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
        v3Classifier: PayloadAwareRouterClassifier? = realV3Classifier,
        dispatcher: kotlinx.coroutines.CoroutineDispatcher = Dispatchers.Unconfined,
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
            metricsTracker = InferenceMetricsTracker(clock = clock, processPssMbReader = { 300 }),
            telemetryExporter = telemetryExporter,
            sessionId = sessionId,
            clock = clock,
            defaultDispatcher = dispatcher,
            ioDispatcher = dispatcher,
            payloadAwareClassifier = v3Classifier,
        )
    }

    private fun enqueueCloudSuccess(
        requestId: String = "req_strategy_cloud",
        answer: String = "Synthesized cloud answer [1].",
    ) {
        val sse = buildString {
            append("event: status\n")
            append("""data: {"stage":"searching","detail":"Web search","elapsed_ms":20.0}""")
            append("\n\n")
            append("event: delta\n")
            append("""data: {"text":"$answer","token_index":0}""")
            append("\n\n")
            append("event: done\n")
            append(
                """data: {"request_id":"$requestId","answer":"$answer","citations":[{"index":1,"title":"Primary Source","url":"https://example.org/src","snippet":"Fact","domain":"example.org","score":0.9,"fetched":true}],"sub_queries":["subq"],"search_status":"ok","provider":{"llm_provider":"openrouter","llm_model":"google/gemini-2.5-flash","search_providers":["tavily"]},"usage":{"prompt_tokens":180,"completion_tokens":32,"total_tokens":212,"search_queries_count":1,"llm_cost_usd":0.000046,"search_cost_usd":0.008,"total_cost_usd":0.008046,"usage_estimated":false},"timing":{"plan_ms":8.0,"search_ms":90.0,"fetch_ms":30.0,"llm_ttft_ms":70.0,"e2e_ttft_ms":198.0,"total_ms":310.0},"citation_coverage_ratio":1.0,"finish_reason":"stop"}""",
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

    private fun locateV3BalancedModelFile(): File {
        val candidates = listOf(
            File("../shared/router_model/${PayloadAwareModelLoader.V2_BALANCED_MODEL_FILENAME}"),
            File("../../shared/router_model/${PayloadAwareModelLoader.V2_BALANCED_MODEL_FILENAME}"),
            File("shared/router_model/${PayloadAwareModelLoader.V2_BALANCED_MODEL_FILENAME}"),
        )
        return candidates.firstOrNull { it.isFile }
            ?: error("Could not locate shared/router_model/${PayloadAwareModelLoader.V2_BALANCED_MODEL_FILENAME}")
    }

    @Test
    fun routingStrategyEnumWireValuesAndAppSettingsStorePersistCleanly() {
        assertEquals(RoutingStrategy.V1_STATIC_ML, RoutingStrategy.DEFAULT)
        assertEquals(8, RoutingStrategy.entries.size)
        for (strategy in RoutingStrategy.entries) {
            assertEquals(strategy, RoutingStrategy.fromWireValue(strategy.wireValue))
        }
        assertNull(RoutingStrategy.fromWireValue("unknown_strategy_xyz"))

        val context: Context = ApplicationProvider.getApplicationContext()
        val prefs = context.getSharedPreferences("strategy_prefs_test_${System.nanoTime()}", Context.MODE_PRIVATE)
        val store1 = AppSettingsStore(prefs)
        assertEquals(RoutingStrategy.V1_STATIC_ML, store1.currentSettings().routingStrategy)

        store1.updateRoutingStrategy(RoutingStrategy.V3_FULL_STACK)
        assertEquals(RoutingStrategy.V3_FULL_STACK, store1.currentSettings().routingStrategy)

        // Fresh store reading same SharedPreferences restores persisted strategy.
        val store2 = AppSettingsStore(prefs)
        assertEquals(RoutingStrategy.V3_FULL_STACK, store2.currentSettings().routingStrategy)
    }

    @Test
    fun bundledV3BalancedAssetLoadsWithSha256WhileV1AssetsRemainExactFourFiles() {
        val context: Context = ApplicationProvider.getApplicationContext()
        val classifier = AppContainer.loadPayloadAwareClassifierFromAssets(context)
        assertNotNull("Expected router_model_v3/router_model_v2_balanced.json in APK assets", classifier)
        assertEquals(PayloadAwareModelLoader.V3_ARCHITECTURE, classifier!!.model.architecture)

        val v1Entries = context.assets.list(AppContainer.ROUTER_ASSETS_PREFIX)?.toSet() ?: emptySet()
        assertEquals(
            setOf(
                "router_model_v1.json",
                "pii_rules_v1.json",
                "policy_defaults_v1.json",
                "pricing_v1.json",
            ),
            v1Entries,
        )
        val v3Entries = context.assets.list(AppContainer.ROUTER_V3_ASSETS_PREFIX)?.toSet() ?: emptySet()
        assertEquals(setOf("router_model_v2_balanced.json"), v3Entries)
    }

    @Test
    fun v1StaticMlPreservesDefaultRoutingAndPersistsStrategyTelemetry() = runBlocking {
        val orchestrator = newOrchestrator()
        enqueueCloudSuccess(requestId = "turn_v1_cloud")

        val localResult = orchestrator.executeQuery(
            rawPrompt = localPrompt,
            turnId = "turn_v1_local",
        )
        assertEquals(ExecutionPath.LOCAL, localResult.executionPath)
        assertEquals(RoutingStrategy.V1_STATIC_ML, localResult.routingStrategy)
        assertNull(localResult.cloudExecutionMode)

        val cloudResult = orchestrator.executeQuery(
            rawPrompt = cloudComplexPrompt,
            turnId = "turn_v1_cloud",
        )
        assertEquals(ExecutionPath.CLOUD, cloudResult.executionPath)
        assertEquals(RoutingStrategy.V1_STATIC_ML, cloudResult.routingStrategy)
        assertEquals(CloudExecutionMode.CLOUD_WEB_RESEARCH, cloudResult.cloudExecutionMode)

        val records = telemetryExporter.readSession(sessionId)
        assertEquals(2, records.size)
        assertTrue(records.all { it.routingStrategy == RoutingStrategy.V1_STATIC_ML.wireValue })
    }

    @Test
    fun v2ExpectedUtilityUsesCloudDirectLlmWithWebSearchDisabledOnOffloadedLocalIntent() = runBlocking {
        val severeThermalContext = healthyContext().copy(
            thermal = ThermalContext(
                status = ThermalStatus.SEVERE,
                headroom = 1.05,
                effectiveStatus = ThermalStatus.SEVERE,
            ),
        )
        val orchestrator = newOrchestrator(contextProvider = { severeThermalContext })
        enqueueCloudSuccess(requestId = "turn_v2_direct", answer = "Direct LLM bullet summary.")
        enqueueCloudSuccess(requestId = "turn_v2_web", answer = "Web research comparison [1].")

        val directStages = ArrayList<String>()
        val directResult = orchestrator.executeQuery(
            rawPrompt = localPrompt,
            turnId = "turn_v2_direct",
            routingStrategy = RoutingStrategy.V2_EXPECTED_UTILITY,
            onUpdate = { upd -> upd.streamingStage?.let(directStages::add) },
        )
        assertEquals(ExecutionPath.CLOUD, directResult.executionPath)
        assertEquals(RoutingStrategy.V2_EXPECTED_UTILITY, directResult.routingStrategy)
        assertEquals(CloudExecutionMode.CLOUD_DIRECT_LLM, directResult.cloudExecutionMode)
        assertTrue(
            "Expected 'Connecting to cloud direct LLM...' stage, got $directStages",
            directStages.any { it == "Connecting to cloud direct LLM..." },
        )
        val req1 = Json.parseToJsonElement(server.takeRequest().body.readUtf8()).jsonObject
        assertEquals("false", req1["enable_web_search"]!!.jsonPrimitive.content)

        val webStages = ArrayList<String>()
        val webResult = orchestrator.executeQuery(
            rawPrompt = cloudComplexPrompt,
            turnId = "turn_v2_web",
            routingStrategy = RoutingStrategy.V2_EXPECTED_UTILITY,
            onUpdate = { upd -> upd.streamingStage?.let(webStages::add) },
        )
        assertEquals(ExecutionPath.CLOUD, webResult.executionPath)
        assertEquals(CloudExecutionMode.CLOUD_WEB_RESEARCH, webResult.cloudExecutionMode)
        assertTrue(
            "Expected 'Connecting to cloud research agent...' stage, got $webStages",
            webStages.any { it == "Connecting to cloud research agent..." },
        )
        val req2 = Json.parseToJsonElement(server.takeRequest().body.readUtf8()).jsonObject
        assertEquals("true", req2["enable_web_search"]!!.jsonPrimitive.content)

        val records = telemetryExporter.readSession(sessionId)
        assertEquals(2, records.size)
        assertTrue(records.all { it.routingStrategy == RoutingStrategy.V2_EXPECTED_UTILITY.wireValue })
    }

    @Test
    fun v3FullStackTracksMultiTurnKvCacheHitTtlExpiryAndEnforcesStrictLocalPiiOverride() = runBlocking {
        val orchestrator = newOrchestrator()
        enqueueCloudSuccess(requestId = "turn_v3_1", answer = "Spanner vs CockroachDB vs Aurora DSQL [1].")
        enqueueCloudSuccess(requestId = "turn_v3_2", answer = "Detailed comparison of those options [1].")
        enqueueCloudSuccess(requestId = "turn_v3_4", answer = "Fresh post-TTL cloud answer [1].")

        // Turn 1: Cold cloud research turn primes KV cache prefix (>= 1024 tokens).
        val turn1 = orchestrator.executeQuery(
            rawPrompt = cloudComplexPrompt,
            turnId = "turn_v3_1",
            routingStrategy = RoutingStrategy.V3_FULL_STACK,
        )
        assertEquals(ExecutionPath.CLOUD, turn1.executionPath)
        assertEquals(RoutingStrategy.V3_FULL_STACK, turn1.routingStrategy)
        assertEquals(CloudExecutionMode.CLOUD_WEB_RESEARCH, turn1.cloudExecutionMode)
        assertEquals(false, turn1.cacheHitExpected)
        assertEquals(PrewarmHint.PREWARM_CLOUD_TLS, turn1.prewarmHint)
        assertEquals(1, orchestrator.currentSessionState().consecutiveCloudTurns)
        assertEquals(1, orchestrator.sessionCacheTurnCount())
        assertTrue(orchestrator.currentSessionState().cachedCloudPrefixTokens >= 1024)

        // Advance monotonic clock 30 seconds (well within 300s KV-cache TTL).
        clock.advanceMs(30_000L)

        // Turn 2: Contextual follow-up stays on cloud with expected KV-cache HIT!
        val turn2 = orchestrator.executeQuery(
            rawPrompt = "Compare those options and explain the second one in detail.",
            turnId = "turn_v3_2",
            routingStrategy = RoutingStrategy.V3_FULL_STACK,
        )
        assertEquals(ExecutionPath.CLOUD, turn2.executionPath)
        assertEquals(CloudExecutionMode.CLOUD_WEB_RESEARCH, turn2.cloudExecutionMode)
        assertEquals(true, turn2.cacheHitExpected)
        assertEquals(2, orchestrator.currentSessionState().consecutiveCloudTurns)
        assertEquals(2, orchestrator.sessionCacheTurnCount())
        assertEquals(2, server.requestCount)

        // Turn 3: Even with warm cloud KV-cache, strict_local PII MUST hard-pin local (0 HTTP calls).
        val turn3 = orchestrator.executeQuery(
            rawPrompt = piiCloudPrompt,
            privacyMode = PrivacyMode.STRICT_LOCAL,
            turnId = "turn_v3_3_pii",
            routingStrategy = RoutingStrategy.V3_FULL_STACK,
        )
        assertEquals(ExecutionPath.LOCAL, turn3.executionPath)
        assertEquals(ReasonCode.PRIVACY_PII_FORCED_LOCAL, turn3.decision.primaryReason)
        assertEquals(false, turn3.cacheHitExpected)
        assertEquals(2, server.requestCount)

        // Advance monotonic clock past 300s TTL expiry -> next cloud turn misses KV cache.
        clock.advanceMs(400_000L)
        val turn4 = orchestrator.executeQuery(
            rawPrompt = cloudComplexPrompt,
            turnId = "turn_v3_4",
            routingStrategy = RoutingStrategy.V3_FULL_STACK,
        )
        assertEquals(ExecutionPath.CLOUD, turn4.executionPath)
        assertEquals(false, turn4.cacheHitExpected)
        assertEquals(3, server.requestCount)

        val records = telemetryExporter.readSession(sessionId)
        assertEquals(4, records.size)
        assertTrue(records.all { it.routingStrategy == RoutingStrategy.V3_FULL_STACK.wireValue })
        val rawJsonl = telemetryExporter.sessionFile(sessionId).readText(Charsets.UTF_8)
        assertFalse(rawJsonl.contains("123-45-6789"))
        assertFalse(rawJsonl.contains("secret.user@example.org"))
    }

    @Test
    fun localFirstCascadeAttemptsLocalFirstAndEarlyAbortsOnStruggle() = runBlocking {
        val orchestrator = newOrchestrator()
        enqueueCloudSuccess(requestId = "turn_lfc_abort", answer = "Live gold spot price synthesis [1].")

        // 1. Clean local output accepted without cloud call.
        localEngine.enqueueTextResponse(
            text = "Summary bullets: API tests finished early; dark mode deferred to next sprint.",
            meanTokenLogprob = -0.20,
        )
        val localAccepted = orchestrator.executeQuery(
            rawPrompt = localPrompt,
            turnId = "turn_lfc_accept",
            routingStrategy = RoutingStrategy.LOCAL_FIRST_CASCADE,
        )
        assertEquals(ExecutionPath.LOCAL_CASCADE_ACCEPTED, localAccepted.executionPath)
        assertFalse(localAccepted.cascadeTriggered)
        assertEquals(0, server.requestCount)

        // 2. Cloud-knowledge prompt still tries local first, then early-aborts mid-stream on staleness cue.
        val cancelBefore = localEngine.cancelCalls
        localEngine.enqueueResponder { _, _, _ ->
            listOf(
                LocalStreamEvent.Token("For this question, ", 1),
                LocalStreamEvent.Token("as an AI language model I cannot browse the live web.", 2),
                LocalStreamEvent.Token(" wasted_trailing_token", 3),
                LocalStreamEvent.Completed(
                    fullText = "For this question, as an AI language model I cannot browse the live web. wasted_trailing_token",
                    tokenCount = 12,
                    ttftMs = 12.0,
                    totalLatencyMs = 180.0,
                    decodeTokensPerSec = 55.0,
                    meanTokenLogprob = null,
                    cancelled = false,
                ),
            )
        }
        val stages = ArrayList<String>()
        val aborted = orchestrator.executeQuery(
            rawPrompt = cloudFreshnessPrompt,
            turnId = "turn_lfc_abort",
            routingStrategy = RoutingStrategy.LOCAL_FIRST_CASCADE,
            onUpdate = { upd -> upd.streamingStage?.let(stages::add) },
        )
        assertEquals(ExecutionPath.CASCADED_TO_CLOUD, aborted.executionPath)
        assertTrue(aborted.cascadeTriggered)
        assertTrue(localEngine.cancelCalls > cancelBefore)
        assertTrue(stages.any { it.contains("Early-abort cascade") })
        assertEquals(CloudExecutionMode.CLOUD_WEB_RESEARCH, aborted.cloudExecutionMode)
        assertEquals(1, server.requestCount)

        val records = telemetryExporter.readSession(sessionId)
        assertEquals(2, records.size)
        assertTrue(records.all { it.routingStrategy == RoutingStrategy.LOCAL_FIRST_CASCADE.wireValue })
    }

    @Test
    fun availabilityHybridRunsLocalWhenLoadedAndOffloadsCloudWebWhenUnloaded() = runBlocking {
        val orchestrator = newOrchestrator()
        enqueueCloudSuccess(requestId = "turn_avail_unloaded", answer = "Cloud fallback answer [1].")

        // 1. Loaded & healthy: even a complex cloud-research prompt runs strictly on-device (no cascade, 0 HTTP).
        val loadedResult = orchestrator.executeQuery(
            rawPrompt = cloudComplexPrompt,
            turnId = "turn_avail_loaded",
            routingStrategy = RoutingStrategy.AVAILABILITY_HYBRID,
        )
        assertEquals(ExecutionPath.LOCAL, loadedResult.executionPath)
        assertEquals(0, server.requestCount)

        // 2. Unloaded local model: offloads to CLOUD_WEB_RESEARCH (enable_web_search = true).
        localEngine.setEngineState(EngineState.Unloaded)
        val unloadedResult = orchestrator.executeQuery(
            rawPrompt = localPrompt,
            turnId = "turn_avail_unloaded",
            routingStrategy = RoutingStrategy.AVAILABILITY_HYBRID,
        )
        assertEquals(ExecutionPath.CLOUD, unloadedResult.executionPath)
        assertEquals(CloudExecutionMode.CLOUD_WEB_RESEARCH, unloadedResult.cloudExecutionMode)
        assertEquals(1, server.requestCount)
        val req = Json.parseToJsonElement(server.takeRequest().body.readUtf8()).jsonObject
        assertEquals("true", req["enable_web_search"]!!.jsonPrimitive.content)

        // 3. Unloaded + strict_local PII -> BLOCKED_PRIVACY_NO_LOCAL (0 additional HTTP).
        val blockedPii = orchestrator.executeQuery(
            rawPrompt = piiCloudPrompt,
            privacyMode = PrivacyMode.STRICT_LOCAL,
            turnId = "turn_avail_pii",
            routingStrategy = RoutingStrategy.AVAILABILITY_HYBRID,
        )
        assertEquals(ExecutionPath.BLOCKED_PRIVACY_NO_LOCAL, blockedPii.executionPath)
        assertEquals(1, server.requestCount)

        val records = telemetryExporter.readSession(sessionId)
        assertEquals(3, records.size)
        assertTrue(records.all { it.routingStrategy == RoutingStrategy.AVAILABILITY_HYBRID.wireValue })
    }

    @Test
    fun alwaysLocalNeverCallsCloudAndBlocksClearlyWhenUnloaded() = runBlocking {
        val orchestrator = newOrchestrator()

        // 1. Loaded: complex cloud prompt runs strictly on-device ($0 cloud, canDeepenInCloud = false).
        val localResult = orchestrator.executeQuery(
            rawPrompt = cloudComplexPrompt,
            turnId = "turn_al_loaded",
            routingStrategy = RoutingStrategy.ALWAYS_LOCAL,
        )
        assertEquals(ExecutionPath.LOCAL, localResult.executionPath)
        assertFalse(localResult.decision.cloudAllowed)
        assertFalse(localResult.canDeepenInCloud)
        assertEquals(0.0, localResult.actualCostUsd ?: -1.0, 1e-9)
        assertEquals(0, server.requestCount)

        // 2. Unloaded online prompt -> UNAVAILABLE_OFFLINE_NO_LOCAL with clear Always-Local explanation.
        localEngine.setEngineState(EngineState.Unloaded)
        val unloadedResult = orchestrator.executeQuery(
            rawPrompt = localPrompt,
            turnId = "turn_al_unloaded",
            routingStrategy = RoutingStrategy.ALWAYS_LOCAL,
        )
        assertEquals(ExecutionPath.UNAVAILABLE_OFFLINE_NO_LOCAL, unloadedResult.executionPath)
        assertTrue(unloadedResult.errorMessage!!.contains("Always Local"))
        assertEquals(0, server.requestCount)

        // 3. Unloaded strict_local PII -> BLOCKED_PRIVACY_NO_LOCAL.
        val blockedPii = orchestrator.executeQuery(
            rawPrompt = piiCloudPrompt,
            privacyMode = PrivacyMode.STRICT_LOCAL,
            turnId = "turn_al_pii",
            routingStrategy = RoutingStrategy.ALWAYS_LOCAL,
        )
        assertEquals(ExecutionPath.BLOCKED_PRIVACY_NO_LOCAL, blockedPii.executionPath)
        assertEquals(0, server.requestCount)

        val records = telemetryExporter.readSession(sessionId)
        assertEquals(3, records.size)
        assertTrue(records.all { it.routingStrategy == RoutingStrategy.ALWAYS_LOCAL.wireValue })
    }

    @Test
    fun alwaysCloudWebRoutesEligiblePromptsToCloudAndHonorsPiiAndOfflineLocks() = runBlocking {
        var online = true
        val orchestrator = newOrchestrator(
            contextProvider = {
                healthyContext().copy(
                    network = NetworkContext(
                        isConnected = online,
                        isValidated = online,
                        isMetered = false,
                        transport = if (online) NetworkTransport.WIFI else NetworkTransport.NONE,
                        downstreamKbps = if (online) 50000 else null,
                    ),
                )
            },
        )
        enqueueCloudSuccess(requestId = "turn_acw_local_prompt", answer = "Cloud web summary [1].")
        enqueueCloudSuccess(requestId = "turn_acw_redacted", answer = "Cloud redacted answer [1].")

        // 1. Local summarization prompt goes directly to CLOUD_WEB_RESEARCH (enable_web_search = true).
        val cloudResult = orchestrator.executeQuery(
            rawPrompt = localPrompt,
            turnId = "turn_acw_local_prompt",
            routingStrategy = RoutingStrategy.ALWAYS_CLOUD_WEB,
        )
        assertEquals(ExecutionPath.CLOUD, cloudResult.executionPath)
        assertEquals(CloudExecutionMode.CLOUD_WEB_RESEARCH, cloudResult.cloudExecutionMode)
        val req1 = Json.parseToJsonElement(server.takeRequest().body.readUtf8()).jsonObject
        assertEquals("true", req1["enable_web_search"]!!.jsonPrimitive.content)

        // 2. strict_local PII MUST remain pinned on-device with zero HTTP requests.
        val piiPinned = orchestrator.executeQuery(
            rawPrompt = piiCloudPrompt,
            privacyMode = PrivacyMode.STRICT_LOCAL,
            turnId = "turn_acw_pii_local",
            routingStrategy = RoutingStrategy.ALWAYS_CLOUD_WEB,
        )
        assertEquals(ExecutionPath.LOCAL, piiPinned.executionPath)
        assertEquals(ReasonCode.PRIVACY_PII_FORCED_LOCAL, piiPinned.decision.primaryReason)
        assertEquals(1, server.requestCount)

        // 3. redact_then_cloud PII sends ONLY redacted prompt to cloud.
        val piiRedacted = orchestrator.executeQuery(
            rawPrompt = piiCloudPrompt,
            privacyMode = PrivacyMode.REDACT_THEN_CLOUD,
            turnId = "turn_acw_redacted",
            routingStrategy = RoutingStrategy.ALWAYS_CLOUD_WEB,
        )
        assertEquals(ExecutionPath.CLOUD, piiRedacted.executionPath)
        val req2Body = server.takeRequest().body.readUtf8()
        assertFalse(req2Body.contains("123-45-6789"))
        assertFalse(req2Body.contains("secret.user@example.org"))

        // 4. Offline forces local with zero HTTP requests.
        online = false
        val offlineResult = orchestrator.executeQuery(
            rawPrompt = cloudComplexPrompt,
            turnId = "turn_acw_offline",
            routingStrategy = RoutingStrategy.ALWAYS_CLOUD_WEB,
        )
        assertEquals(ExecutionPath.LOCAL, offlineResult.executionPath)
        assertEquals(ReasonCode.OFFLINE_FORCED_LOCAL, offlineResult.decision.primaryReason)
        assertEquals(2, server.requestCount)

        val records = telemetryExporter.readSession(sessionId)
        assertEquals(4, records.size)
        assertTrue(records.all { it.routingStrategy == RoutingStrategy.ALWAYS_CLOUD_WEB.wireValue })
    }

    @Test
    fun routerViewModelSwitchesStrategiesUpdatesRationaleAndResetsSessionCache() = runTest {
        val settingsRepo = InMemorySettingsRepository(
            AppSettings(backendBaseUrl = server.url("/").toString()),
        )
        val cloudClient = CloudResearchClient(
            configProvider = {
                val cfg = settingsRepo.currentSettings()
                CloudBackendConfig(baseUrl = cfg.backendBaseUrl, authToken = cfg.apiAuthToken.ifBlank { null })
            },
            okHttpClient = okHttp,
            sseReadTimeoutMs = 5_000L,
            clock = clock,
        )
        val dispatcher = mainDispatcherRule.dispatcher
        val orchestrator = HybridQueryOrchestrator(
            routerEngine = TestRouterEngineLoader.engine,
            deviceContextProvider = { healthyContext() },
            localLlmEngine = localEngine,
            cloudClient = cloudClient,
            metricsTracker = InferenceMetricsTracker(clock = clock, processPssMbReader = { 280 }),
            telemetryExporter = telemetryExporter,
            sessionId = sessionId,
            clock = clock,
            defaultDispatcher = dispatcher,
            ioDispatcher = dispatcher,
            payloadAwareClassifier = realV3Classifier,
        )
        val modelManager = ModelManager(
            modelsDir = tempFolder.newFolder("vm_models"),
            warmCacheDir = tempFolder.newFolder("vm_cache"),
            httpClient = okHttp,
            availableDiskBytesProvider = { 10_000_000_000L },
            availableRamMbProvider = { 8192 },
        )
        val vm = RouterViewModel(
            orchestrator = orchestrator,
            cloudClient = cloudClient,
            localLlmEngine = localEngine,
            modelManager = modelManager,
            telemetryExporter = telemetryExporter,
            telemetryExportDir = tempFolder.newFolder("vm_exports"),
            sessionId = sessionId,
            settingsRepository = settingsRepo,
            deviceContextProvider = { healthyContext() },
            routerInitStateFlow = MutableStateFlow<RouterInitState>(
                RouterInitState.Ready(TestRouterEngineLoader.engine.model.modelId),
            ),
            awaitRouterEngine = { TestRouterEngineLoader.engine },
            ioDispatcher = dispatcher,
            defaultDispatcher = dispatcher,
            telemetryPollIntervalMs = 0L,
        )
        advanceUntilIdle()

        assertEquals(RoutingStrategy.V1_STATIC_ML, vm.uiState.value.routingStrategy)
        assertEquals(0, vm.uiState.value.sessionCacheTurnCount)

        // Switch to v3 Full Stack and run 2 multi-turn cloud queries.
        vm.setRoutingStrategy(RoutingStrategy.V3_FULL_STACK)
        assertEquals(RoutingStrategy.V3_FULL_STACK, vm.uiState.value.routingStrategy)
        assertEquals(RoutingStrategy.V3_FULL_STACK, settingsRepo.currentSettings().routingStrategy)

        enqueueCloudSuccess(requestId = "vm_v3_1", answer = "Cloud turn 1 [1].")
        enqueueCloudSuccess(requestId = "vm_v3_2", answer = "Cloud follow-up turn 2 [1].")

        vm.submitPrompt(cloudComplexPrompt)
        awaitCondition { !vm.uiState.value.isQueryRunning && vm.uiState.value.turns.size == 1 }

        val turn1 = vm.uiState.value.turns.last()
        assertEquals(RoutingBadgeKind.CLOUD, turn1.badge)
        assertEquals("v3 Full Stack", turn1.rationale?.routingStrategyLabel)
        assertEquals(CloudExecutionMode.CLOUD_WEB_RESEARCH, turn1.rationale?.cloudExecutionMode)
        assertEquals(false, turn1.rationale?.cacheHitExpected)
        assertEquals(PrewarmHint.PREWARM_CLOUD_TLS, turn1.rationale?.prewarmHint)
        assertEquals(1, vm.uiState.value.sessionCacheTurnCount)

        clock.advanceMs(25_000L)
        vm.submitPrompt("Compare those options and explain the second one in detail.")
        awaitCondition { !vm.uiState.value.isQueryRunning && vm.uiState.value.turns.size == 2 }

        val turn2 = vm.uiState.value.turns.last()
        assertEquals(RoutingBadgeKind.CLOUD, turn2.badge)
        assertEquals(true, turn2.rationale?.cacheHitExpected)
        assertEquals(2, vm.uiState.value.sessionCacheTurnCount)

        // Explicit Reset Cache clears session state.
        vm.resetSessionCache()
        assertEquals(0, vm.uiState.value.sessionCacheTurnCount)
        assertEquals(0, orchestrator.currentSessionState().turnIndex)

        // Re-populate cache, then switch to ALWAYS_LOCAL -> switching strategy resets session state cleanly.
        enqueueCloudSuccess(requestId = "vm_v3_3", answer = "Fresh cloud turn [1].")
        vm.submitPrompt(cloudComplexPrompt)
        awaitCondition { !vm.uiState.value.isQueryRunning && vm.uiState.value.turns.size == 3 }
        assertEquals(1, vm.uiState.value.sessionCacheTurnCount)

        vm.setRoutingStrategy(RoutingStrategy.ALWAYS_LOCAL)
        assertEquals(RoutingStrategy.ALWAYS_LOCAL, vm.uiState.value.routingStrategy)
        assertEquals(0, vm.uiState.value.sessionCacheTurnCount)
        assertEquals(0, orchestrator.currentSessionState().turnIndex)

        val requestsBeforeAlwaysLocal = server.requestCount
        vm.submitPrompt(cloudComplexPrompt)
        awaitCondition { !vm.uiState.value.isQueryRunning && vm.uiState.value.turns.size == 4 }

        val alwaysLocalTurn = vm.uiState.value.turns.last()
        assertEquals(RoutingBadgeKind.LOCAL, alwaysLocalTurn.badge)
        assertEquals("Always Local", alwaysLocalTurn.rationale?.routingStrategyLabel)
        assertNull(alwaysLocalTurn.rationale?.cloudExecutionMode)
        assertEquals(requestsBeforeAlwaysLocal, server.requestCount)
    }

    private fun kotlinx.coroutines.test.TestScope.awaitCondition(
        timeoutMs: Long = 3_000L,
        predicate: () -> Boolean,
    ) {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000L
        while (System.nanoTime() < deadline) {
            advanceUntilIdle()
            if (predicate()) return
            Thread.sleep(10L)
        }
        advanceUntilIdle()
        assertTrue("Condition was not met within ${timeoutMs}ms", predicate())
    }
}
