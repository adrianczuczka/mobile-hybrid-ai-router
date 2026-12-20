package com.hybridai.router.app.ui

import androidx.compose.ui.platform.UriHandler
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.ViewModelStore
import com.hybridai.router.app.AppSettings
import com.hybridai.router.app.RouterInitState
import com.hybridai.router.app.network.CitationDto
import com.hybridai.router.app.network.CloudBackendConfig
import com.hybridai.router.app.network.CloudResearchClient
import com.hybridai.router.app.network.CloudResearchGateway
import com.hybridai.router.app.network.CloudStreamEvent
import com.hybridai.router.app.network.ResearchRequestDto
import com.hybridai.router.app.offlinefirst.InMemoryOfflineDraftQueueStore
import com.hybridai.router.app.offlinefirst.OfflineCheckSearchClient
import com.hybridai.router.app.offlinefirst.OfflineFirstCoordinator
import com.hybridai.router.app.offlinefirst.PublicSearchSnippet
import com.hybridai.router.app.orchestrator.DemoTelemetryOverride
import com.hybridai.router.app.orchestrator.DemoTelemetryPreset
import com.hybridai.router.app.orchestrator.HybridQueryOrchestrator
import com.hybridai.router.app.orchestrator.RoutingStrategy
import com.hybridai.router.app.testutil.FakeLocalLlmEngine
import com.hybridai.router.app.testutil.FakeMonotonicClock
import com.hybridai.router.app.testutil.InMemorySettingsRepository
import com.hybridai.router.app.testutil.MainDispatcherRule
import com.hybridai.router.app.testutil.TestRouterEngineLoader
import com.hybridai.router.core.DeviceContext
import com.hybridai.router.core.NetworkContext
import com.hybridai.router.core.NetworkTransport
import com.hybridai.router.core.PrivacyMode
import com.hybridai.router.core.RoutingTarget
import com.hybridai.router.ondevice.EngineState
import com.hybridai.router.ondevice.LlmBackend
import com.hybridai.router.ondevice.LocalLlmEngine
import com.hybridai.router.ondevice.LocalModelConfig
import com.hybridai.router.ondevice.LocalStreamEvent
import com.hybridai.router.ondevice.ModelCatalog
import com.hybridai.router.ondevice.ModelManager
import com.hybridai.router.ondevice.toLocalEngineContext
import com.hybridai.router.telemetry.InferenceMetricsTracker
import com.hybridai.router.telemetry.TelemetryExporter
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import okhttp3.OkHttpClient
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okio.Buffer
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
import java.io.File
import java.security.MessageDigest
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

@OptIn(ExperimentalCoroutinesApi::class)
class RouterViewModelTest {

    @get:Rule
    val mainDispatcherRule = MainDispatcherRule()

    @get:Rule
    val tempFolder = TemporaryFolder()

    private lateinit var server: MockWebServer
    private lateinit var okHttp: OkHttpClient
    private lateinit var clock: FakeMonotonicClock
    private lateinit var localEngine: FakeLocalLlmEngine
    private lateinit var telemetryExporter: TelemetryExporter
    private lateinit var exportDir: File
    private lateinit var settingsRepo: InMemorySettingsRepository
    private val sessionId = "vm_test_session"

    private val localPrompt =
        "Summarize this short meeting note into two bullets: Team finished API tests early and deferred dark mode to next sprint."
    private val cloudPrompt =
        "Compare Google Cloud Spanner, CockroachDB, and Amazon Aurora DSQL for globally distributed financial workloads with citations."
    private val piiPrompt =
        "Email today's stock summary to secret.user@example.org with SSN 123-45-6789."

    @Before
    fun setUp() {
        server = MockWebServer()
        server.start()
        okHttp = OkHttpClient.Builder()
            .connectTimeout(5, TimeUnit.SECONDS)
            .readTimeout(5, TimeUnit.SECONDS)
            .writeTimeout(5, TimeUnit.SECONDS)
            .build()
        clock = FakeMonotonicClock(initialNanos = 2_000_000_000L)
        localEngine = FakeLocalLlmEngine(
            initialState = EngineState.Ready("litert_lm", "qwen3-0.6b", LlmBackend.GPU),
            onAdvanceMs = { ms -> clock.advanceMs(ms) },
        )
        telemetryExporter = TelemetryExporter(tempFolder.newFolder("telemetry_vm"))
        exportDir = tempFolder.newFolder("exports_vm")
        settingsRepo = InMemorySettingsRepository(
            AppSettings(backendBaseUrl = server.url("/").toString()),
        )
    }

    @After
    fun tearDown() {
        server.shutdown()
        okHttp.dispatcher.executorService.shutdown()
        okHttp.connectionPool.evictAll()
    }

    private fun createViewModel(
        modelManager: ModelManager = ModelManager(
            modelsDir = tempFolder.newFolder("models_${System.nanoTime()}"),
            warmCacheDir = tempFolder.newFolder("cache_${System.nanoTime()}"),
            httpClient = okHttp,
            availableDiskBytesProvider = { 10_000_000_000L },
            availableRamMbProvider = { 8192 },
        ),
        cloudGatewayOverride: CloudResearchGateway? = null,
        localLlmEngineOverride: com.hybridai.router.ondevice.LocalLlmEngine = localEngine,
        dispatcherOverride: kotlinx.coroutines.CoroutineDispatcher = mainDispatcherRule.dispatcher,
        offlineFirstCoordinatorOverride: OfflineFirstCoordinator? = null,
        networkStateFlowOverride: kotlinx.coroutines.flow.StateFlow<NetworkContext>? = null,
    ): RouterViewModel {
        val cloudClient: CloudResearchGateway = cloudGatewayOverride ?: CloudResearchClient(
            configProvider = {
                val cfg = settingsRepo.currentSettings()
                CloudBackendConfig(
                    baseUrl = cfg.backendBaseUrl,
                    authToken = cfg.apiAuthToken.takeIf { it.isNotBlank() },
                )
            },
            okHttpClient = okHttp,
            sseReadTimeoutMs = 5_000L,
            clock = clock,
        )
        val deviceCtxProvider = {
            DeviceContext.defaultHealthy().copy(
                localEngine = localLlmEngineOverride.availability.value.toLocalEngineContext(
                    localLlmEngineOverride.runtimeId,
                ),
            )
        }
        val orchestrator = HybridQueryOrchestrator(
            routerEngine = TestRouterEngineLoader.engine,
            deviceContextProvider = deviceCtxProvider,
            localLlmEngine = localLlmEngineOverride,
            cloudClient = cloudClient,
            metricsTracker = InferenceMetricsTracker(clock = clock, processPssMbReader = { 280 }),
            telemetryExporter = telemetryExporter,
            sessionId = sessionId,
            clock = clock,
            defaultDispatcher = dispatcherOverride,
            ioDispatcher = dispatcherOverride,
        )
        return RouterViewModel(
            orchestrator = orchestrator,
            cloudClient = cloudClient,
            localLlmEngine = localLlmEngineOverride,
            modelManager = modelManager,
            telemetryExporter = telemetryExporter,
            telemetryExportDir = exportDir,
            sessionId = sessionId,
            settingsRepository = settingsRepo,
            deviceContextProvider = deviceCtxProvider,
            routerInitStateFlow = MutableStateFlow<RouterInitState>(
                RouterInitState.Ready(TestRouterEngineLoader.engine.model.modelId),
            ),
            awaitRouterEngine = { TestRouterEngineLoader.engine },
            ioDispatcher = dispatcherOverride,
            defaultDispatcher = dispatcherOverride,
            telemetryPollIntervalMs = 0L,
            offlineFirstCoordinator = offlineFirstCoordinatorOverride,
            networkStateFlow = networkStateFlowOverride,
        )
    }

    @Test
    fun submitPromptHandlesBlankGuardInFlightGuardBadgesAndRationaleExpand() = runTest {
        val vm = createViewModel()
        advanceUntilIdle()

        // Blank / whitespace-only prompt rejected cleanly
        vm.onPromptChanged("   \t\n  ")
        vm.submitPrompt()
        assertTrue(vm.uiState.value.turns.isEmpty())
        assertNotNull(vm.uiState.value.bannerMessage)

        // Submit a local prompt
        vm.onPromptChanged(localPrompt)
        vm.submitPrompt()
        advanceUntilIdle()

        val state = vm.uiState.value
        assertEquals("", state.promptInput)
        assertFalse(state.isQueryRunning)
        assertEquals(1, state.turns.size)
        val turn = state.turns.single()
        assertEquals(RoutingBadgeKind.LOCAL, turn.badge)
        assertTrue(turn.canDeepenInCloud)
        assertNotNull(turn.rationale)
        assertFalse(turn.isRationaleExpanded)

        // Toggle expandable "Why?" rationale
        vm.toggleRationaleExpanded(turn.id)
        assertTrue(vm.uiState.value.turns.single().isRationaleExpanded)
        vm.toggleRationaleExpanded(turn.id)
        assertFalse(vm.uiState.value.turns.single().isRationaleExpanded)

        // In-flight submission guard: suspend stream, verify second submit is blocked
        val gate = CompletableDeferred<Unit>()
        localEngine.streamGate = gate
        vm.submitPrompt(localPrompt)
        // Advance just enough for coroutine to start and suspend on gate
        mainDispatcherRule.dispatcher.scheduler.runCurrent()
        assertTrue(vm.uiState.value.isQueryRunning)
        val turnsBeforeSecondSubmit = vm.uiState.value.turns.size
        vm.submitPrompt("Another prompt while running")
        assertEquals(turnsBeforeSecondSubmit, vm.uiState.value.turns.size)
        assertNotNull(vm.uiState.value.bannerMessage)

        gate.complete(Unit)
        localEngine.streamGate = null
        advanceUntilIdle()
        assertFalse(vm.uiState.value.isQueryRunning)
    }

    @Test
    fun privacyModeSwitchingUpdatesStateAndRoutingBehavior() = runTest {
        val vm = createViewModel()
        advanceUntilIdle()
        assertEquals(PrivacyMode.STRICT_LOCAL, vm.uiState.value.privacyMode)

        // Strict Local keeps PII local with 0 cloud calls
        vm.submitPrompt(piiPrompt)
        advanceUntilIdle()
        assertEquals(RoutingBadgeKind.PRIVACY_LOCAL, vm.uiState.value.turns.last().badge)
        assertEquals(0, server.requestCount)

        // Switch to REDACT_THEN_CLOUD and verify persisted state & cloud redaction
        vm.setPrivacyMode(PrivacyMode.REDACT_THEN_CLOUD)
        assertEquals(PrivacyMode.REDACT_THEN_CLOUD, vm.uiState.value.privacyMode)
        assertEquals(PrivacyMode.REDACT_THEN_CLOUD, settingsRepo.currentSettings().privacyMode)

        vm.setPrivacyMode(PrivacyMode.ALLOW_CLOUD)
        assertEquals(PrivacyMode.ALLOW_CLOUD, vm.uiState.value.privacyMode)
    }

    @Test
    fun demoTelemetryOverrideSimulatorTogglesSimulatedFlagAndAffectsRouting() = runTest {
        val vm = createViewModel()
        advanceUntilIdle()
        assertFalse(vm.uiState.value.telemetryHud.isSimulatedOverride)

        // Activate OFFLINE simulation preset
        vm.setTelemetryOverridePreset(DemoTelemetryPreset.OFFLINE)
        advanceUntilIdle()
        assertTrue(vm.uiState.value.telemetryHud.isSimulatedOverride)
        assertFalse(vm.uiState.value.telemetryHud.isOnline)
        assertTrue(vm.uiState.value.telemetryHud.simulationBadgeLabel!!.contains("SIMULATED"))

        // Cloud-leaning prompt under simulated OFFLINE routes to OFFLINE_LOCAL with 0 HTTP requests!
        vm.submitPrompt(cloudPrompt)
        advanceUntilIdle()
        assertEquals(RoutingBadgeKind.OFFLINE_LOCAL, vm.uiState.value.turns.last().badge)
        assertEquals(0, server.requestCount)

        // Activate LOW_BATTERY and THERMAL_SEVERE presets and verify HUD updates
        vm.setTelemetryOverridePreset(DemoTelemetryPreset.LOW_BATTERY)
        advanceUntilIdle()
        assertEquals(10, vm.uiState.value.telemetryHud.batteryPct)

        vm.setTelemetryOverridePreset(DemoTelemetryPreset.LOW_RAM)
        advanceUntilIdle()
        assertEquals(256, vm.uiState.value.telemetryHud.availMemMb)

        // Reset back to LIVE
        vm.setTelemetryOverridePreset(DemoTelemetryPreset.LIVE)
        advanceUntilIdle()
        assertFalse(vm.uiState.value.telemetryHud.isSimulatedOverride)
        assertNull(vm.uiState.value.telemetryHud.simulationBadgeLabel)
    }

    @Test
    fun settingsBaseUrlValidationAndHealthCheckHandleOkDegradedAndInvalidUrl() = runTest {
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(
                    """{"status":"ok","version":"0.1.0","llm_provider":"openrouter","llm_configured":true,"llm_model":"openai/gpt-4o-mini","search_providers":["tavily"],"router_model_id":"hybrid-router-multinomial-v1"}""",
                ),
        )
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(
                    """{"status":"degraded","version":"0.1.0","llm_provider":"none","llm_configured":false,"llm_model":null,"search_providers":["duckduckgo"],"router_model_id":"hybrid-router-multinomial-v1"}""",
                ),
        )
        server.enqueue(MockResponse().setResponseCode(500).setBody("internal failure"))

        val vm = createViewModel()
        advanceUntilIdle()

        // 1. Valid URL -> 200 ok
        vm.checkBackendHealth()
        awaitCondition { vm.uiState.value.settings.healthStatus is HealthCheckUi.Ok }
        val ok = vm.uiState.value.settings.healthStatus as HealthCheckUi.Ok
        assertEquals("ok", ok.status)
        assertTrue(ok.llmConfigured)

        // 2. Valid URL -> 200 degraded
        vm.checkBackendHealth()
        awaitCondition {
            val st = vm.uiState.value.settings.healthStatus
            st is HealthCheckUi.Ok && st.status == "degraded"
        }
        val degraded = vm.uiState.value.settings.healthStatus as HealthCheckUi.Ok
        assertEquals("degraded", degraded.status)
        assertFalse(degraded.llmConfigured)

        // 3. Valid URL -> 500 error
        vm.checkBackendHealth()
        awaitCondition { vm.uiState.value.settings.healthStatus is HealthCheckUi.Error }
        assertTrue(vm.uiState.value.settings.healthStatus is HealthCheckUi.Error)

        // 4. Invalid URL -> rejected without hitting server
        val countBeforeInvalid = server.requestCount
        vm.updateBackendBaseUrl("not-a-valid-url")
        assertNotNull(vm.uiState.value.settings.backendUrlError)
        vm.checkBackendHealth()
        advanceUntilIdle()
        assertTrue(vm.uiState.value.settings.healthStatus is HealthCheckUi.Error)
        assertEquals(countBeforeInvalid, server.requestCount)
    }

    @Test
    fun modelManagerActionsDownloadSideloadLoadUnloadAndDeleteUpdateUi() = runTest {
        val payload = "LITERTLM_TEST_WEIGHT_PAYLOAD_V1".repeat(64).toByteArray(Charsets.UTF_8)
        val sha256 = sha256Hex(payload)
        val testSpec = ModelCatalog.QWEN3_0_6B.copy(
            downloadUrl = server.url("/qwen3.litertlm").toString(),
            expectedSizeBytes = payload.size.toLong(),
            sha256 = sha256,
            minFreeRamMb = 512,
        )
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Length", payload.size.toString())
                .setBody(Buffer().write(payload)),
        )

        localEngine.setEngineState(EngineState.Unloaded)
        val realModelManager = ModelManager(
            modelsDir = tempFolder.newFolder("mm_models"),
            warmCacheDir = tempFolder.newFolder("mm_cache"),
            httpClient = okHttp,
            availableDiskBytesProvider = { 10_000_000_000L },
            availableRamMbProvider = { 4096 },
            diskSafetyBufferBytes = 0L,
            catalog = listOf(testSpec, ModelCatalog.GEMMA3_1B_IT_INT4, ModelCatalog.GEMMA4_E2B_IT),
        )
        val vm = createViewModel(modelManager = realModelManager)
        advanceUntilIdle()

        // 1. Download via real ModelManager + MockWebServer
        vm.downloadModel(testSpec)
        awaitCondition {
            val item = vm.uiState.value.settings.catalogModels.firstOrNull { it.spec.id == testSpec.id }
            item != null && item.isInstalled && !item.isDownloading
        }
        val afterDownload = vm.uiState.value.settings.catalogModels.first { it.spec.id == testSpec.id }
        assertTrue(afterDownload.isInstalled)
        assertFalse(afterDownload.isDownloading)

        // 2. Load on selected backend (CPU)
        vm.setSelectedBackend(LlmBackend.CPU)
        vm.loadModel(testSpec.id)
        advanceUntilIdle()
        assertTrue(vm.uiState.value.telemetryHud.isLocalLoaded)
        assertTrue(vm.uiState.value.settings.catalogModels.first { it.spec.id == testSpec.id }.isLoaded)

        // 3. Unload
        vm.unloadModel()
        advanceUntilIdle()
        assertFalse(vm.uiState.value.telemetryHud.isLocalLoaded)

        // 4. Delete
        vm.deleteModel(testSpec.id)
        advanceUntilIdle()
        assertFalse(vm.uiState.value.settings.catalogModels.first { it.spec.id == testSpec.id }.isInstalled)

        // 5. Sideload valid file + invalid path error
        val sideloadFile = File(tempFolder.root, "custom_gemma.litertlm").apply { writeBytes(payload) }
        vm.updateSideloadModelId(ModelCatalog.GEMMA3_1B_IT_INT4.id)
        vm.updateSideloadPath(sideloadFile.absolutePath)
        vm.registerSideloadedModel()
        advanceUntilIdle()
        assertTrue(
            vm.uiState.value.settings.catalogModels
                .first { it.spec.id == ModelCatalog.GEMMA3_1B_IT_INT4.id }
                .isSideloaded,
        )

        vm.updateSideloadPath("/nonexistent/path/missing.litertlm")
        vm.registerSideloadedModel()
        advanceUntilIdle()
        assertNotNull(vm.uiState.value.settings.modelActionError)
    }

    @Test
    fun exportTelemetryJsonlHandlesEmptyAndPopulatedSessionsWithZeroPii() = runTest {
        val vm = createViewModel()
        advanceUntilIdle()

        // Empty session returns clean error
        vm.exportTelemetryJsonl()
        advanceUntilIdle()
        assertTrue(vm.uiState.value.settings.telemetryExportStatus is TelemetryExportUi.Error)

        // Execute PII prompt locally, then export JSONL
        vm.submitPrompt(piiPrompt)
        advanceUntilIdle()
        vm.exportTelemetryJsonl()
        advanceUntilIdle()

        val success = vm.uiState.value.settings.telemetryExportStatus as TelemetryExportUi.Success
        assertEquals(1, success.recordCount)
        val exportedFile = File(success.filePath)
        assertTrue(exportedFile.isFile)
        val raw = exportedFile.readText(Charsets.UTF_8)
        assertFalse(raw.contains("secret.user@example.org"))
        assertFalse(raw.contains("123-45-6789"))
        assertTrue(raw.contains("\"[LIVE_MEASURED]\""))
    }

    @Test
    fun cancelActiveQueryStopsStreamAndOnClearedNeverUnloadsEngine() = runTest {
        val store = ViewModelStore()
        val vm = ViewModelProvider(
            store,
            object : ViewModelProvider.Factory {
                @Suppress("UNCHECKED_CAST")
                override fun <T : ViewModel> create(modelClass: Class<T>): T = createViewModel() as T
            },
        )[RouterViewModel::class.java]
        advanceUntilIdle()

        val gate = CompletableDeferred<Unit>()
        localEngine.streamGate = gate
        vm.submitPrompt(localPrompt)
        mainDispatcherRule.dispatcher.scheduler.runCurrent()
        assertTrue(vm.uiState.value.isQueryRunning)

        vm.cancelActiveQuery()
        advanceUntilIdle()
        assertFalse(vm.uiState.value.isQueryRunning)
        assertTrue(localEngine.cancelCalls >= 1)
        assertFalse(vm.uiState.value.turns.single().isStreaming)

        // Clearing ViewModel via ViewModelStore MUST NEVER unload or close AppContainer's LocalLlmEngine!
        store.clear()
        assertEquals(0, localEngine.unloadCalls)
        assertEquals(0, localEngine.closeCalls)
    }

    @Test
    fun deepenTurnInCloudRejectedOnCloudAlreadyDeepenedAndBlockedTurns() = runTest {
        val vm = createViewModel()
        advanceUntilIdle()

        // 1. Already-CLOUD turn -> deepenTurnInCloud rejected with 0 extra HTTP and zero mutation
        enqueueSseSuccess("req_cloud_1", "Original cloud answer [1].")
        vm.submitPrompt(cloudPrompt)
        awaitCondition { !vm.uiState.value.isQueryRunning && vm.uiState.value.turns.size == 1 }
        val cloudTurn = vm.uiState.value.turns.single()
        assertEquals(RoutingBadgeKind.CLOUD, cloudTurn.badge)
        assertFalse(cloudTurn.canDeepenInCloud)
        assertEquals(1, server.requestCount)

        vm.deepenTurnInCloud(cloudTurn.id)
        advanceUntilIdle()
        assertEquals(1, server.requestCount)
        assertEquals(cloudTurn, vm.uiState.value.turns.single())
        assertNotNull(vm.uiState.value.bannerMessage)

        // 2. Local turn -> deepened once -> second deepenTurnInCloud rejected with 0 extra HTTP
        vm.submitPrompt(localPrompt)
        awaitCondition { !vm.uiState.value.isQueryRunning && vm.uiState.value.turns.size == 2 }
        val localTurn = vm.uiState.value.turns.last()
        assertTrue(localTurn.canDeepenInCloud)

        enqueueSseSuccess("req_deepen_1", "Deepened cited answer [1].")
        vm.deepenTurnInCloud(localTurn.id)
        awaitCondition {
            val t = vm.uiState.value.turns.first { it.id == localTurn.id }
            !vm.uiState.value.isQueryRunning && t.badge == RoutingBadgeKind.USER_DEEPENED
        }
        val deepenedTurn = vm.uiState.value.turns.first { it.id == localTurn.id }
        assertFalse(deepenedTurn.canDeepenInCloud)
        assertEquals(2, server.requestCount)

        vm.deepenTurnInCloud(deepenedTurn.id)
        advanceUntilIdle()
        assertEquals(2, server.requestCount)
        assertEquals(deepenedTurn, vm.uiState.value.turns.first { it.id == localTurn.id })

        // 3. BLOCKED_PRIVACY_NO_LOCAL turn -> deepenTurnInCloud rejected, badge stays BLOCKED, 0 extra HTTP
        localEngine.setEngineState(EngineState.Unloaded)
        vm.submitPrompt(piiPrompt)
        awaitCondition { !vm.uiState.value.isQueryRunning && vm.uiState.value.turns.size == 3 }
        val blockedTurn = vm.uiState.value.turns.last()
        assertEquals(RoutingBadgeKind.BLOCKED, blockedTurn.badge)
        assertFalse(blockedTurn.canDeepenInCloud)

        vm.deepenTurnInCloud(blockedTurn.id)
        advanceUntilIdle()
        assertEquals(2, server.requestCount)
        val blockedAfter = vm.uiState.value.turns.last()
        assertEquals(RoutingBadgeKind.BLOCKED, blockedAfter.badge)
        assertFalse(blockedAfter.canDeepenInCloud)
    }

    @Test
    fun cancelActiveQueryMidDeepenRestoresFullPreDeepenSnapshotWithSingleWarning() = runTest {
        val midStreamGate = CompletableDeferred<Unit>()
        val realClient = CloudResearchClient(
            configProvider = {
                val cfg = settingsRepo.currentSettings()
                CloudBackendConfig(
                    baseUrl = cfg.backendBaseUrl,
                    authToken = cfg.apiAuthToken.takeIf { it.isNotBlank() },
                )
            },
            okHttpClient = okHttp,
            sseReadTimeoutMs = 5_000L,
            clock = clock,
        )
        val gatedGateway = object : CloudResearchGateway by realClient {
            override fun streamResearch(request: ResearchRequestDto): Flow<CloudStreamEvent> = flow {
                emit(
                    CloudStreamEvent.Sources(
                        subQueries = listOf("subq"),
                        citations = listOf(
                            CitationDto(
                                index = 1,
                                title = "Partial Source",
                                url = "https://example.org/partial",
                                snippet = "Snippet",
                                domain = "example.org",
                            ),
                        ),
                        searchStatus = "ok",
                        searchMs = 20.0,
                    ),
                )
                emit(CloudStreamEvent.Delta(text = "Partial cloud draft [1]", tokenIndex = 0, clientTtftMs = 25.0))
                midStreamGate.await()
            }
        }

        val vm = createViewModel(cloudGatewayOverride = gatedGateway)
        advanceUntilIdle()

        // Complete a local turn first
        vm.submitPrompt(localPrompt)
        advanceUntilIdle()
        val preDeepenTurn = vm.uiState.value.turns.single()
        assertEquals(RoutingBadgeKind.LOCAL, preDeepenTurn.badge)
        assertEquals(RoutingTarget.LOCAL, preDeepenTurn.routeTarget)
        assertTrue(preDeepenTurn.citations.isEmpty())
        assertTrue(preDeepenTurn.canDeepenInCloud)
        assertNotNull(preDeepenTurn.rationale)

        // Start deepen and wait until mid-stream cloud citations & USER_DEEPENED badge appear
        vm.deepenTurnInCloud(preDeepenTurn.id)
        mainDispatcherRule.dispatcher.scheduler.runCurrent()
        val streamingTurn = vm.uiState.value.turns.single()
        assertTrue(streamingTurn.isStreaming)
        assertEquals(RoutingBadgeKind.USER_DEEPENED, streamingTurn.badge)
        assertEquals(1, streamingTurn.citations.size)

        // Cancel mid-deepen and verify full pre-deepen snapshot restoration + single cancel warning
        vm.cancelActiveQuery()
        advanceUntilIdle()

        val restored = vm.uiState.value.turns.single()
        assertFalse(vm.uiState.value.isQueryRunning)
        assertFalse(restored.isStreaming)
        assertEquals(RoutingBadgeKind.LOCAL, restored.badge)
        assertEquals(RoutingTarget.LOCAL, restored.routeTarget)
        assertEquals(preDeepenTurn.answer, restored.answer)
        assertEquals(preDeepenTurn.rationale, restored.rationale)
        assertTrue(restored.citations.isEmpty())
        assertTrue(restored.canDeepenInCloud)
        val cancelWarnings = restored.warnings.filter { it.contains("cancel", ignoreCase = true) }
        assertEquals("Expected exactly 1 cancellation warning, got: ${restored.warnings}", 1, cancelWarnings.size)
    }

    @Test
    fun concurrentSubmitPromptBarrierStressSpawnsExactlyOneTurn() = runTest {
        val pool = Executors.newFixedThreadPool(8)
        try {
            repeat(5) { round ->
                val vm = createViewModel()
                advanceUntilIdle()
                val gate = CompletableDeferred<Unit>()
                localEngine.streamGate = gate

                val ready = CountDownLatch(8)
                val go = CountDownLatch(1)
                val done = CountDownLatch(8)
                repeat(8) { threadIdx ->
                    pool.submit {
                        ready.countDown()
                        go.await(5, TimeUnit.SECONDS)
                        vm.submitPrompt("$localPrompt (round=$round thread=$threadIdx)")
                        done.countDown()
                    }
                }
                assertTrue(ready.await(5, TimeUnit.SECONDS))
                go.countDown()
                assertTrue(done.await(5, TimeUnit.SECONDS))

                assertEquals(
                    "Round $round: atomic CAS guard must allow exactly 1 concurrent turn",
                    1,
                    vm.uiState.value.turns.size,
                )
                gate.complete(Unit)
                localEngine.streamGate = null
                advanceUntilIdle()
                assertEquals(1, vm.uiState.value.turns.size)
                assertFalse(vm.uiState.value.isQueryRunning)
            }
        } finally {
            pool.shutdownNow()
        }
    }

    @Test
    fun openSafeCitationUrlAllowsHttpHttpsAndBlocksUnsafeOrHostlessUrls() {
        val opened = mutableListOf<String>()
        val recorder = object : UriHandler {
            override fun openUri(uri: String) {
                opened.add(uri)
            }
        }

        val blockedUrls = listOf(
            "",
            "   ",
            "javascript:alert(1)",
            "file:///etc/passwd",
            "intent://scan/#Intent;scheme=zxing;end",
            "content://media/external/file/1",
            "https://",
            "http://",
            "https://example.com/bad\nline",
        )
        for (bad in blockedUrls) {
            assertFalse("Expected URL to be blocked: '$bad'", openSafeCitationUrl(recorder, bad))
        }
        assertTrue(opened.isEmpty())

        assertTrue(openSafeCitationUrl(recorder, "https://example.com/docs?q=1"))
        assertTrue(openSafeCitationUrl(recorder, "http://127.0.0.1:8000/v1/health"))
        assertEquals(
            listOf("https://example.com/docs?q=1", "http://127.0.0.1:8000/v1/health"),
            opened,
        )

        // Also verify combined DemoTelemetryOverride badge label combines preset + extra flags cleanly.
        val combined = DemoTelemetryOverride(
            preset = DemoTelemetryPreset.OFFLINE,
            lowBattery = true,
            lowRam = true,
        )
        val badge = combined.activeBadgeLabel()!!
        assertTrue(badge.contains("Offline"))
        assertTrue(badge.contains("10% Batt"))
        assertTrue(badge.contains("256 MB RAM"))
    }

    @Test
    fun rapidDoubleCancelTracksAllPendingCleanupsBeforeNextQueryRuns() = runTest {
        val cancel1Gate = CompletableDeferred<Unit>()
        val cancel1Entered = CompletableDeferred<Unit>()
        val q1Started = CompletableDeferred<Unit>()
        val q3EnteredGenerate = java.util.concurrent.atomic.AtomicBoolean(false)
        val cancelCount = java.util.concurrent.atomic.AtomicInteger(0)
        val activeGenerations = java.util.concurrent.atomic.AtomicInteger(0)
        val maxConcurrentGenerations = java.util.concurrent.atomic.AtomicInteger(0)

        localEngine.streamGate = CompletableDeferred()
        val gatedEngine = object : com.hybridai.router.ondevice.LocalLlmEngine by localEngine {
            override fun generateStream(
                prompt: String,
                systemPrompt: String?,
                maxTokens: Int,
            ): Flow<com.hybridai.router.ondevice.LocalStreamEvent> = flow {
                val concurrent = activeGenerations.incrementAndGet()
                maxConcurrentGenerations.updateAndGet { prev -> maxOf(prev, concurrent) }
                if (prompt.contains("Q1_MARKER")) {
                    q1Started.complete(Unit)
                }
                if (prompt.contains("Q3_MARKER")) {
                    q3EnteredGenerate.set(true)
                }
                try {
                    localEngine.generateStream(prompt, systemPrompt, maxTokens).collect { emit(it) }
                } finally {
                    activeGenerations.decrementAndGet()
                }
            }

            override suspend fun cancelActiveGeneration() {
                val n = cancelCount.incrementAndGet()
                if (n == 1) {
                    cancel1Entered.complete(Unit)
                    cancel1Gate.await()
                }
                localEngine.cancelActiveGeneration()
            }
        }

        val vm = createViewModel(localLlmEngineOverride = gatedEngine)
        advanceUntilIdle()

        // 1. Submit Q1 and wait until Q1 is actively inside local generation.
        vm.submitPrompt("Summarize this short note [Q1_MARKER]: release passed tests and shipped on time.")
        awaitCondition { q1Started.isCompleted }

        // 2. Cancel Q1 -> cancel1 suspends on cancel1Gate.
        vm.cancelActiveQuery()
        awaitCondition { cancel1Entered.isCompleted }
        assertFalse(vm.uiState.value.isQueryRunning)

        // 3. Rapidly submit Q2 and immediately cancel Q2 before cancel1 finishes.
        vm.submitPrompt("Summarize this short note [Q2_MARKER]: second prompt cancelled immediately.")
        vm.cancelActiveQuery()
        advanceUntilIdle()

        // 4. Submit Q3 -> must STILL wait for Q1's cancel1Gate (not dropped by Q2 cancel!).
        localEngine.streamGate = null
        vm.submitPrompt("Summarize this short note [Q3_MARKER]: third prompt after double cancel.")
        advanceUntilIdle()
        assertFalse(
            "Q3 must not enter local generation while Q1 cancel cleanup is still pending",
            q3EnteredGenerate.get(),
        )
        assertTrue(vm.uiState.value.isQueryRunning)

        // 5. Release cancel1Gate -> Q3 proceeds cleanly and finishes with max concurrency = 1.
        cancel1Gate.complete(Unit)
        awaitCondition { !vm.uiState.value.isQueryRunning }

        assertTrue(q3EnteredGenerate.get())
        assertEquals(1, maxConcurrentGenerations.get())
        assertTrue(vm.uiState.value.turns.none { it.isStreaming })
        val q3Turn = vm.uiState.value.turns.last()
        assertTrue(q3Turn.prompt.contains("Q3_MARKER"))
        assertTrue(q3Turn.answer.isNotBlank())
    }

    @Test
    fun cancelBeforeLazyStartAndConcurrentSubmitCancelNeverWedgeSpinner() = runTest {
        val vm = createViewModel()
        advanceUntilIdle()

        // 1. Immediate submit + cancel before coroutine scheduler runs must never wedge spinner.
        vm.submitPrompt(localPrompt)
        vm.cancelActiveQuery()
        advanceUntilIdle()

        assertFalse(vm.uiState.value.isQueryRunning)
        assertEquals(1, vm.uiState.value.turns.size)
        assertFalse(vm.uiState.value.turns.single().isStreaming)
        assertTrue(vm.uiState.value.turns.single().warnings.any { it.contains("Cancelled") })

        // 2. Idle cancelActiveQuery() must be a safe no-op.
        vm.cancelActiveQuery()
        assertFalse(vm.uiState.value.isQueryRunning)

        // 3. Multi-threaded submit/cancel contention across 8 worker threads.
        val pool = Executors.newFixedThreadPool(8)
        try {
            repeat(20) { round ->
                val startLatch = CountDownLatch(1)
                val doneLatch = CountDownLatch(8)
                repeat(4) { workerIdx ->
                    pool.execute {
                        startLatch.await()
                        vm.submitPrompt("Summarize note $round-$workerIdx: tests passed cleanly.")
                        doneLatch.countDown()
                    }
                    pool.execute {
                        startLatch.await()
                        vm.cancelActiveQuery()
                        doneLatch.countDown()
                    }
                }
                startLatch.countDown()
                assertTrue(doneLatch.await(5, TimeUnit.SECONDS))
                advanceUntilIdle()
            }
        } finally {
            pool.shutdownNow()
        }

        awaitCondition { !vm.uiState.value.isQueryRunning }
        assertFalse(vm.uiState.value.isQueryRunning)
        assertTrue(vm.uiState.value.turns.none { it.isStreaming })
    }

    @Test
    fun offlineFirstDraftAutoReconcilesAsynchronouslyWhenDeviceReconnects() = runTest {
        val draftJson = """
            {
              "schema_version": "1.0",
              "draft_markdown": "Hi Sarah, the current ECB deposit rate is {{check:c1}}.",
              "answer_grounding": "deferred_to_checks",
              "offline_uncertainty": 0.91,
              "pending_checks": [
                {"id": "c1", "query": "European Central Bank deposit facility rate", "check_type": "live_fact", "invalidation_scope": "slot_fill", "model_uncertainty": 0.91}
              ]
            }
        """.trimIndent()
        val recJson = """
            {
              "schema_version": "1.0",
              "status": "updated_slots",
              "updated_markdown": "Hi Sarah, the current ECB deposit rate is 2.25%.",
              "changes": [
                {"check_id": "c1", "outcome": "filled", "summary": "Inserted current ECB deposit rate.", "source_urls": ["https://www.ecb.europa.eu/"]}
              ],
              "unresolved_check_ids": []
            }
        """.trimIndent()

        val responses = ArrayDeque(listOf(draftJson, recJson))
        val scriptedEngine = object : LocalLlmEngine {
            override val runtimeId: String = "llama_cpp_jni"
            override val availability = MutableStateFlow<EngineState>(
                EngineState.Ready("llama_cpp_jni", "offline-first-qwen3-4b-v12-q4km", LlmBackend.GPU),
            )
            override suspend fun loadModel(config: LocalModelConfig) = Result.success(Unit)
            override fun generateStream(prompt: String, systemPrompt: String?, maxTokens: Int): Flow<LocalStreamEvent> =
                generateConstrainedStream(prompt, systemPrompt, maxTokens, null, true)
            override fun generateConstrainedStream(
                prompt: String,
                systemPrompt: String?,
                maxTokens: Int,
                jsonSchema: String?,
                disableThinking: Boolean,
            ): Flow<LocalStreamEvent> = flow {
                val text = responses.removeFirst()
                emit(LocalStreamEvent.Token(text = text, tokenIndex = 0))
                emit(LocalStreamEvent.Completed(fullText = text, tokenCount = 30, ttftMs = 10.0, totalLatencyMs = 40.0, decodeTokensPerSec = 750.0))
            }
            override suspend fun cancelActiveGeneration() = Unit
            override suspend fun unload() = Unit
            override fun close() = Unit
        }

        val queried = mutableListOf<String>()
        val searchClient = object : OfflineCheckSearchClient {
            override suspend fun searchPublicFact(query: String, maxResults: Int): List<PublicSearchSnippet> {
                queried.add(query)
                return listOf(
                    PublicSearchSnippet(
                        title = "ECB rates",
                        snippet = "Deposit facility rate is 2.25%.",
                        sourceUrl = "https://www.ecb.europa.eu/",
                    ),
                )
            }
        }
        val coordinator = OfflineFirstCoordinator(
            localLlmEngine = scriptedEngine,
            queueRepository = InMemoryOfflineDraftQueueStore(),
            searchClient = searchClient,
            calibratorProvider = { null },
            clock = clock,
        )
        val netFlow = MutableStateFlow(
            NetworkContext(isConnected = false, isValidated = false, isMetered = false, transport = NetworkTransport.NONE),
        )

        val vm = createViewModel(
            localLlmEngineOverride = scriptedEngine,
            offlineFirstCoordinatorOverride = coordinator,
            networkStateFlowOverride = netFlow,
        )
        vm.setRoutingStrategy(RoutingStrategy.OFFLINE_FIRST_RECONCILE)
        vm.setTelemetryOverridePreset(DemoTelemetryPreset.OFFLINE)
        advanceUntilIdle()

        // 1. Draft while offline: produces immediate local draft and makes ZERO network calls.
        vm.submitPrompt("Draft a reply to Sarah with today's ECB deposit rate.")
        awaitCondition {
            val t = vm.uiState.value.turns.firstOrNull()
            t != null && !t.isStreaming && t.badge == RoutingBadgeKind.OFFLINE_DRAFT
        }
        assertTrue("Expected zero network calls while offline", queried.isEmpty())
        assertFalse(vm.uiState.value.turns.single().offlineFirst!!.isReconciled)

        // 2. Flip back online with ZERO button clicks -> auto-reconciles asynchronously!
        vm.setTelemetryOverridePreset(DemoTelemetryPreset.LIVE)
        netFlow.value = NetworkContext(isConnected = true, isValidated = true, isMetered = false, transport = NetworkTransport.WIFI)
        awaitCondition {
            val t = vm.uiState.value.turns.firstOrNull()
            t != null && t.offlineFirst?.isReconciled == true && t.badge == RoutingBadgeKind.RECONCILED_SLOTS
        }
        val finalTurn = vm.uiState.value.turns.single()
        assertEquals(listOf("European Central Bank deposit facility rate"), queried)
        assertTrue(finalTurn.answer.contains("2.25%"))
        assertTrue(finalTurn.offlineFirst!!.diffLines.isNotEmpty())
        assertTrue(finalTurn.offlineFirst!!.isDiffExpanded)
    }

    @Test
    fun startNewChatPreservesQueuedOfflineDraftsAndReviewBeforeSendGatesSync() = runTest {
        val draftJson = """
            {
              "schema_version": "1.0",
              "draft_markdown": "Hi Sarah, the current ECB deposit rate is {{check:c1}}.",
              "answer_grounding": "deferred_to_checks",
              "offline_uncertainty": 0.91,
              "pending_checks": [
                {"id": "c1", "query": "European Central Bank deposit facility rate", "check_type": "live_fact", "invalidation_scope": "slot_fill", "model_uncertainty": 0.91}
              ]
            }
        """.trimIndent()
        val recJson = """
            {
              "schema_version": "1.0",
              "status": "updated_slots",
              "updated_markdown": "Hi Sarah, the current ECB deposit rate is 2.25%.",
              "changes": [
                {"check_id": "c1", "outcome": "filled", "summary": "Filled current ECB deposit rate (2.25%).", "source_urls": ["https://www.ecb.europa.eu/"]}
              ],
              "unresolved_check_ids": []
            }
        """.trimIndent()

        val responses = ArrayDeque(listOf(draftJson, recJson))
        val scriptedEngine = object : LocalLlmEngine {
            override val runtimeId: String = "llama_cpp_jni"
            override val availability = MutableStateFlow<EngineState>(
                EngineState.Ready("llama_cpp_jni", "offline-first-qwen3-4b-v12-q4km", LlmBackend.GPU),
            )
            override suspend fun loadModel(config: LocalModelConfig) = Result.success(Unit)
            override fun generateStream(prompt: String, systemPrompt: String?, maxTokens: Int): Flow<LocalStreamEvent> =
                generateConstrainedStream(prompt, systemPrompt, maxTokens, null, true)
            override fun generateConstrainedStream(
                prompt: String,
                systemPrompt: String?,
                maxTokens: Int,
                jsonSchema: String?,
                disableThinking: Boolean,
            ): Flow<LocalStreamEvent> = flow {
                val out = responses.removeFirst()
                emit(LocalStreamEvent.Token(text = out, tokenIndex = 0))
                emit(LocalStreamEvent.Completed(fullText = out, tokenCount = 32, ttftMs = 12.0, totalLatencyMs = 45.0, decodeTokensPerSec = 500.0, meanTokenLogprob = -0.1, cancelled = false))
            }
            override suspend fun cancelActiveGeneration() = Unit
            override suspend fun unload() = Unit
            override fun close() = Unit
        }

        val queueStore = InMemoryOfflineDraftQueueStore()
        val queried = mutableListOf<String>()
        val searchClient = object : OfflineCheckSearchClient {
            override suspend fun searchPublicFact(query: String, maxResults: Int): List<PublicSearchSnippet> {
                queried.add(query)
                return listOf(
                    PublicSearchSnippet(
                        title = "ECB rates",
                        snippet = "The ECB deposit facility rate is 2.25%.",
                        sourceUrl = "https://www.ecb.europa.eu/",
                    ),
                )
            }
        }
        val coordinator = OfflineFirstCoordinator(
            localLlmEngine = scriptedEngine,
            queueRepository = queueStore,
            searchClient = searchClient,
            calibratorProvider = { null },
            clock = clock,
        )
        val netFlow = MutableStateFlow(
            NetworkContext(isConnected = false, isValidated = false, isMetered = false, transport = NetworkTransport.NONE),
        )

        val vm = createViewModel(
            localLlmEngineOverride = scriptedEngine,
            offlineFirstCoordinatorOverride = coordinator,
            networkStateFlowOverride = netFlow,
        )
        vm.setRoutingStrategy(RoutingStrategy.OFFLINE_FIRST_RECONCILE)
        vm.setReviewChecksBeforeSend(true)
        vm.setTelemetryOverridePreset(DemoTelemetryPreset.OFFLINE)
        advanceUntilIdle()

        // 1. Draft while offline -> queued in store and awaiting approval
        vm.submitPrompt("Draft a reply to Sarah with today's ECB deposit rate.")
        awaitCondition {
            val t = vm.uiState.value.turns.firstOrNull()
            t != null && !t.isStreaming && t.offlineFirst?.isAwaitingApproval == true
        }
        val turnId = vm.uiState.value.turns.single().id

        // 2. Start a new chat -> active screen clears, but queued SQLite draft is preserved!
        vm.startNewChat()
        advanceUntilIdle()
        assertTrue(vm.uiState.value.turns.isEmpty())
        assertEquals(1, queueStore.listDrafts().size)
        assertEquals(1, vm.uiState.value.queuedOfflineDraftCount)

        // 3. Reopen saved offline drafts & reconnect -> review-before-send prevents auto-sync!
        vm.openSavedOfflineDrafts()
        awaitCondition { vm.uiState.value.turns.size == 1 }
        vm.setTelemetryOverridePreset(DemoTelemetryPreset.LIVE)
        netFlow.value = NetworkContext(isConnected = true, isValidated = true, isMetered = false, transport = NetworkTransport.WIFI)
        advanceUntilIdle()
        assertTrue("Review-before-send must block automatic sync until approved", queried.isEmpty())
        assertTrue(vm.uiState.value.turns.single().offlineFirst!!.isAwaitingApproval)

        // 4. Approve sync explicitly -> fetches blinded query and reconciles cleanly
        vm.approveOfflineTurnSync(turnId)
        awaitCondition {
            val t = vm.uiState.value.turns.firstOrNull()
            t != null && t.offlineFirst?.isReconciled == true && t.badge == RoutingBadgeKind.RECONCILED_SLOTS
        }
        assertEquals(listOf("European Central Bank deposit facility rate"), queried)
        assertTrue(vm.uiState.value.turns.single().answer.contains("2.25%"))
    }

    private fun enqueueSseSuccess(requestId: String, answer: String) {
        val sse = buildString {
            append("event: status\n")
            append("""data: {"stage":"searching","detail":"Web search","elapsed_ms":10.0}""")
            append("\n\n")
            append("event: delta\n")
            append("""data: {"text":"$answer","token_index":0}""")
            append("\n\n")
            append("event: done\n")
            append(
                """data: {"request_id":"$requestId","answer":"$answer","citations":[{"index":1,"title":"Primary Source","url":"https://example.org/src","snippet":"Fact","domain":"example.org","score":0.9,"fetched":true}],"sub_queries":["subq"],"search_status":"ok","provider":{"llm_provider":"openrouter","llm_model":"openai/gpt-4o-mini","search_providers":["tavily"]},"usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120,"search_queries_count":1,"llm_cost_usd":0.00003,"search_cost_usd":0.008,"total_cost_usd":0.00803,"usage_estimated":false},"timing":{"plan_ms":5.0,"search_ms":50.0,"fetch_ms":20.0,"llm_ttft_ms":40.0,"e2e_ttft_ms":115.0,"total_ms":190.0},"citation_coverage_ratio":1.0,"finish_reason":"stop"}""",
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

    private fun sha256Hex(bytes: ByteArray): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
        return digest.joinToString("") { b -> String.format(java.util.Locale.ROOT, "%02x", b) }
    }
}
