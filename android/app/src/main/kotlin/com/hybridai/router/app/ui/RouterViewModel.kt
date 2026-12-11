package com.hybridai.router.app.ui

import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.hybridai.router.app.AppContainer
import com.hybridai.router.app.RouterInitState
import com.hybridai.router.app.SettingsRepository
import com.hybridai.router.app.network.CloudResearchClient
import com.hybridai.router.app.network.CloudResearchGateway
import com.hybridai.router.app.orchestrator.DemoTelemetryOverride
import com.hybridai.router.app.orchestrator.DemoTelemetryPreset
import com.hybridai.router.app.orchestrator.ExecutionPath
import com.hybridai.router.app.orchestrator.HybridQueryOrchestrator
import com.hybridai.router.app.orchestrator.QueryExecutionUpdate
import com.hybridai.router.app.orchestrator.RoutingStrategy
import com.hybridai.router.app.orchestrator.TurnPhase
import com.hybridai.router.core.DeviceContext
import com.hybridai.router.core.PrivacyMode
import com.hybridai.router.core.ReasonCode
import com.hybridai.router.core.RouteDecision
import com.hybridai.router.core.RoutingTarget
import com.hybridai.router.ondevice.DownloadProgress
import com.hybridai.router.ondevice.EngineState
import com.hybridai.router.ondevice.LlmBackend
import com.hybridai.router.ondevice.LocalLlmEngine
import com.hybridai.router.ondevice.ModelCatalog
import com.hybridai.router.ondevice.ModelManager
import com.hybridai.router.ondevice.ModelSpec
import com.hybridai.router.telemetry.InferenceMetrics
import com.hybridai.router.telemetry.TelemetryExporter
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Unidirectional state holder for the hybrid router client screen and Settings/Models sheet.
 *
 * Lifecycle invariant: [onCleared] cancels active UI query/download jobs only; it NEVER invokes
 * [LocalLlmEngine.unload] or [LocalLlmEngine.close], which remain owned by the application-scoped
 * [AppContainer].
 */
class RouterViewModel(
    private val orchestrator: HybridQueryOrchestrator,
    private val cloudClient: CloudResearchGateway,
    private val localLlmEngine: LocalLlmEngine,
    private val modelManager: ModelManager,
    private val telemetryExporter: TelemetryExporter,
    private val telemetryExportDir: File,
    private val sessionId: String,
    private val settingsRepository: SettingsRepository,
    private val deviceContextProvider: () -> DeviceContext,
    private val routerInitStateFlow: StateFlow<RouterInitState>,
    private val awaitRouterEngine: suspend () -> Any,
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
    private val defaultDispatcher: CoroutineDispatcher = Dispatchers.Default,
    private val telemetryPollIntervalMs: Long = DEFAULT_TELEMETRY_POLL_INTERVAL_MS,
    private val unloadModelHandler: suspend () -> Unit = { localLlmEngine.unload() },
) : ViewModel() {

    private data class TurnExecutionMemory(
        val rawPrompt: String,
        val lastDecision: RouteDecision? = null,
        val lastExecutionPath: ExecutionPath = ExecutionPath.LOCAL,
        val lastLocalAnswer: String = "",
        val lastLocalLatencyMs: Double? = null,
        val lastMetrics: InferenceMetrics? = null,
        val lastModelId: String? = null,
        val lastBackend: String? = null,
        val lastLocalTtftMs: Double? = null,
        val lastCitations: List<CitationUi> = emptyList(),
        val routingStrategy: RoutingStrategy = RoutingStrategy.V1_STATIC_ML,
    )

    private class ActiveQueryContext(
        val turnId: String,
        val isDeepen: Boolean,
        val preDeepenTurn: ChatTurnUi? = null,
        val preDeepenMemory: TurnExecutionMemory? = null,
    ) {
        val cancelHandled: AtomicBoolean = AtomicBoolean(false)

        @Volatile
        var job: Job? = null
    }

    private val initialSettings = settingsRepository.currentSettings()

    private val _uiState = MutableStateFlow(
        RouterUiState(
            privacyMode = initialSettings.privacyMode,
            isRouterReady = routerInitStateFlow.value is RouterInitState.Ready,
            routerInitError = (routerInitStateFlow.value as? RouterInitState.Failed)?.message,
            settings = SettingsSheetUi(
                backendBaseUrl = initialSettings.backendBaseUrl,
                authToken = initialSettings.apiAuthToken,
                selectedBackend = initialSettings.preferredBackend,
            ),
            sessionId = sessionId,
            routingStrategy = initialSettings.routingStrategy,
            sessionCacheTurnCount = orchestrator.sessionCacheTurnCount(),
        ),
    )
    val uiState: StateFlow<RouterUiState> = _uiState.asStateFlow()

    private val turnMemories = ConcurrentHashMap<String, TurnExecutionMemory>()
    private val activeDownloadJobs = ConcurrentHashMap<String, Job>()
    private val downloadProgressMap = ConcurrentHashMap<String, DownloadProgress>()
    private val downloadLock = Any()

    private val queryStateLock = Any()
    private var activeQuery: ActiveQueryContext? = null
    private val pendingCleanupJobs = LinkedHashSet<Job>()

    private fun trackCleanupJobLocked(job: Job) {
        if (job.isCompleted) return
        pendingCleanupJobs.add(job)
        job.invokeOnCompletion {
            synchronized(queryStateLock) {
                pendingCleanupJobs.remove(job)
            }
        }
    }

    init {
        viewModelScope.launch {
            routerInitStateFlow.collect { state ->
                _uiState.update { current ->
                    when (state) {
                        RouterInitState.Loading -> current.copy(isRouterReady = false)
                        is RouterInitState.Ready -> current.copy(
                            isRouterReady = true,
                            routerInitError = null,
                        )

                        is RouterInitState.Failed -> current.copy(
                            isRouterReady = false,
                            routerInitError = state.message,
                        )
                    }
                }
            }
        }

        viewModelScope.launch(ioDispatcher) {
            runCatching { awaitRouterEngine() }
        }

        viewModelScope.launch {
            localLlmEngine.availability.collect { engineState ->
                applyEngineStateToUi(engineState)
                refreshCatalogModelsInternal()
            }
        }

        refreshTelemetry()
        refreshCatalogModels()

        if (telemetryPollIntervalMs > 0L) {
            viewModelScope.launch {
                while (isActive) {
                    delay(telemetryPollIntervalMs)
                    refreshTelemetryInternal()
                }
            }
        }
    }

    fun onPromptChanged(text: String) {
        _uiState.update { it.copy(promptInput = text) }
    }

    fun setPrivacyMode(mode: PrivacyMode) {
        settingsRepository.updatePrivacyMode(mode)
        _uiState.update { it.copy(privacyMode = mode) }
    }

    fun setRoutingStrategy(strategy: RoutingStrategy) {
        settingsRepository.updateRoutingStrategy(strategy)
        orchestrator.resetSessionState()
        _uiState.update {
            it.copy(
                routingStrategy = strategy,
                sessionCacheTurnCount = orchestrator.sessionCacheTurnCount(),
            )
        }
    }

    fun resetSessionCache() {
        orchestrator.resetSessionState()
        _uiState.update {
            it.copy(sessionCacheTurnCount = orchestrator.sessionCacheTurnCount())
        }
    }

    fun setTelemetryOverridePreset(preset: DemoTelemetryPreset) {
        setDemoTelemetryOverride(DemoTelemetryOverride.fromPreset(preset))
    }

    fun setDemoTelemetryOverride(override: DemoTelemetryOverride) {
        _uiState.update { current ->
            current.copy(
                telemetryHud = current.telemetryHud.copy(
                    isSimulatedOverride = override.isSimulated,
                    overridePreset = override.preset,
                    simulationBadgeLabel = override.activeBadgeLabel(),
                    demoOverride = override,
                ),
            )
        }
        refreshTelemetry()
    }

    fun refreshTelemetry() {
        viewModelScope.launch {
            refreshTelemetryInternal()
        }
    }

    fun submitPrompt(overridePrompt: String? = null) {
        val rawPrompt = (overridePrompt ?: _uiState.value.promptInput).trim()
        if (rawPrompt.isBlank()) {
            _uiState.update { it.copy(bannerMessage = "Enter a prompt before sending.") }
            return
        }

        val turnId = HybridQueryOrchestrator.newTurnId()
        val ctx = ActiveQueryContext(turnId = turnId, isDeepen = false)
        var jobToStart: Job? = null
        var alreadyRunning = false
        var scopeInactive = false

        synchronized(queryStateLock) {
            if (activeQuery != null) {
                alreadyRunning = true
                return@synchronized
            }
            if (!viewModelScope.isActive) {
                scopeInactive = true
                return@synchronized
            }

            val stateSnapshot = _uiState.value
            val privacyMode = stateSnapshot.privacyMode
            val routingStrategy = stateSnapshot.routingStrategy
            val demoOverride = stateSnapshot.telemetryHud.demoOverride
            val priorCleanupJobs = pendingCleanupJobs.filter { !it.isCompleted }

            turnMemories[turnId] = TurnExecutionMemory(
                rawPrompt = rawPrompt,
                routingStrategy = routingStrategy,
            )
            val initialTurn = ChatTurnUi(
                id = turnId,
                prompt = rawPrompt,
                streamingStage = "Routing on-device...",
                badge = RoutingBadgeKind.ROUTING,
                isStreaming = true,
                privacyModeUsed = privacyMode,
            )

            val job = viewModelScope.launch(start = CoroutineStart.LAZY) {
                try {
                    for (cleanupJob in priorCleanupJobs) {
                        cleanupJob.join()
                    }
                    orchestrator.executeQuery(
                        rawPrompt = rawPrompt,
                        privacyMode = privacyMode,
                        enableCascade = true,
                        demoOverride = demoOverride,
                        turnId = turnId,
                        onUpdate = { update ->
                            applyExecutionUpdate(rawPrompt = rawPrompt, update = update, activeCtx = ctx)
                        },
                        routingStrategy = routingStrategy,
                    )
                } catch (_: CancellationException) {
                    synchronized(queryStateLock) {
                        if (ctx.cancelHandled.compareAndSet(false, true)) {
                            finalizeCancelledTurn(turnId)
                        }
                    }
                } catch (t: Throwable) {
                    synchronized(queryStateLock) {
                        if (!ctx.cancelHandled.get()) {
                            finalizeUnexpectedTurnError(
                                turnId = turnId,
                                message = t.message ?: "Unexpected error while executing query.",
                            )
                        }
                    }
                } finally {
                    releaseActiveQuery(ctx)
                    refreshTelemetryInternal()
                }
            }
            ctx.job = job
            activeQuery = ctx
            _uiState.update { current ->
                current.copy(
                    promptInput = if (overridePrompt == null) "" else current.promptInput,
                    turns = current.turns + initialTurn,
                    isQueryRunning = true,
                    bannerMessage = null,
                )
            }
            jobToStart = job
        }

        if (alreadyRunning) {
            _uiState.update {
                it.copy(bannerMessage = "A query is already running. Cancel it before submitting another.")
            }
            return
        }
        if (scopeInactive) return
        jobToStart?.start()
    }

    fun cancelActiveQuery() {
        var cancelJobToStart: Job? = null
        synchronized(queryStateLock) {
            val ctx = activeQuery ?: return
            activeQuery = null
            val shouldApplyUiCancel = ctx.cancelHandled.compareAndSet(false, true)
            ctx.job?.let { job ->
                job.cancel()
                trackCleanupJobLocked(job)
            }
            if (!ctx.isDeepen && viewModelScope.isActive) {
                val cancelJob = viewModelScope.launch(defaultDispatcher, start = CoroutineStart.LAZY) {
                    runCatching { localLlmEngine.cancelActiveGeneration() }
                }
                trackCleanupJobLocked(cancelJob)
                cancelJobToStart = cancelJob
            }
            if (shouldApplyUiCancel) {
                val snapshot = ctx.preDeepenTurn
                val memorySnapshot = ctx.preDeepenMemory
                if (ctx.isDeepen && snapshot != null && memorySnapshot != null) {
                    restoreDeepenTurnAfterCancel(
                        turnId = ctx.turnId,
                        snapshot = snapshot,
                        memorySnapshot = memorySnapshot,
                    )
                } else {
                    finalizeCancelledTurn(ctx.turnId)
                }
            }
            _uiState.update { it.copy(isQueryRunning = false) }
        }
        cancelJobToStart?.start()
    }

    fun deepenTurnInCloud(turnId: String) {
        var jobToStart: Job? = null
        var bannerError: String? = null

        synchronized(queryStateLock) {
            if (activeQuery != null) {
                bannerError = "Wait for or cancel the current query first."
                return@synchronized
            }

            val stateSnapshot = _uiState.value
            val preDeepenTurn = stateSnapshot.turns.firstOrNull { it.id == turnId }
            val preDeepenMemory = turnMemories[turnId]
            val decision = preDeepenMemory?.lastDecision
            if (
                preDeepenTurn == null ||
                !preDeepenTurn.canDeepenInCloud ||
                preDeepenTurn.isStreaming ||
                preDeepenMemory == null ||
                decision == null
            ) {
                bannerError = if (preDeepenTurn == null || preDeepenMemory == null || decision == null) {
                    "Turn details are no longer available to deepen."
                } else {
                    "This turn is not eligible to deepen in cloud."
                }
                return@synchronized
            }
            if (!viewModelScope.isActive) {
                return@synchronized
            }

            val privacyMode = stateSnapshot.privacyMode
            val demoOverride = stateSnapshot.telemetryHud.demoOverride
            val priorCleanupJobs = pendingCleanupJobs.filter { !it.isCompleted }
            val ctx = ActiveQueryContext(
                turnId = turnId,
                isDeepen = true,
                preDeepenTurn = preDeepenTurn,
                preDeepenMemory = preDeepenMemory,
            )

            val job = viewModelScope.launch(start = CoroutineStart.LAZY) {
                try {
                    for (cleanupJob in priorCleanupJobs) {
                        cleanupJob.join()
                    }
                    orchestrator.deepenInCloud(
                        turnId = turnId,
                        rawPrompt = preDeepenMemory.rawPrompt,
                        originalDecision = decision,
                        previousLocalAnswer = preDeepenMemory.lastLocalAnswer,
                        previousLocalLatencyMs = preDeepenMemory.lastLocalLatencyMs,
                        currentPrivacyMode = privacyMode,
                        demoOverride = demoOverride,
                        previousExecutionPath = preDeepenMemory.lastExecutionPath,
                        previousMetrics = preDeepenMemory.lastMetrics,
                        previousModelId = preDeepenMemory.lastModelId,
                        previousBackend = preDeepenMemory.lastBackend,
                        previousLocalTtftMs = preDeepenMemory.lastLocalTtftMs,
                        onUpdate = { update ->
                            applyExecutionUpdate(
                                rawPrompt = preDeepenMemory.rawPrompt,
                                update = update,
                                activeCtx = ctx,
                            )
                        },
                        routingStrategy = preDeepenMemory.routingStrategy,
                    )
                } catch (_: CancellationException) {
                    synchronized(queryStateLock) {
                        if (ctx.cancelHandled.compareAndSet(false, true)) {
                            restoreDeepenTurnAfterCancel(
                                turnId = turnId,
                                snapshot = preDeepenTurn,
                                memorySnapshot = preDeepenMemory,
                            )
                        }
                    }
                } catch (t: Throwable) {
                    synchronized(queryStateLock) {
                        if (!ctx.cancelHandled.get()) {
                            restoreDeepenTurnAfterError(
                                turnId = turnId,
                                snapshot = preDeepenTurn,
                                memorySnapshot = preDeepenMemory,
                                message = t.message ?: "Cloud deepen failed unexpectedly.",
                            )
                        }
                    }
                } finally {
                    releaseActiveQuery(ctx)
                    refreshTelemetryInternal()
                }
            }
            ctx.job = job
            activeQuery = ctx
            _uiState.update { current ->
                current.copy(
                    isQueryRunning = true,
                    bannerMessage = null,
                    turns = current.turns.map { turn ->
                        if (turn.id == turnId) {
                            turn.copy(
                                streamingStage = "Checking privacy & network for cloud deepen...",
                                isStreaming = true,
                                canDeepenInCloud = false,
                                errorMessage = null,
                            )
                        } else {
                            turn
                        }
                    },
                )
            }
            jobToStart = job
        }

        if (bannerError != null) {
            _uiState.update { it.copy(bannerMessage = bannerError) }
            return
        }
        jobToStart?.start()
    }

    private fun releaseActiveQuery(ctx: ActiveQueryContext) {
        synchronized(queryStateLock) {
            if (activeQuery === ctx) {
                activeQuery = null
                _uiState.update { it.copy(isQueryRunning = false) }
            }
        }
    }

    fun toggleRationaleExpanded(turnId: String) {
        _uiState.update { current ->
            current.copy(
                turns = current.turns.map { turn ->
                    if (turn.id == turnId) {
                        turn.copy(isRationaleExpanded = !turn.isRationaleExpanded)
                    } else {
                        turn
                    }
                },
            )
        }
    }

    fun dismissBanner() {
        _uiState.update { it.copy(bannerMessage = null) }
    }

    fun setSettingsSheetOpen(open: Boolean) {
        _uiState.update { current ->
            current.copy(
                settings = current.settings.copy(
                    isOpen = open,
                    modelActionError = null,
                    modelActionNotice = null,
                ),
            )
        }
        if (open) {
            refreshCatalogModels()
        }
    }

    fun updateBackendBaseUrl(url: String) {
        val validationError = CloudResearchClient.normalizeBaseUrl(url).exceptionOrNull()?.message
        settingsRepository.updateBackendBaseUrl(url)
        _uiState.update { current ->
            current.copy(
                settings = current.settings.copy(
                    backendBaseUrl = url,
                    backendUrlError = validationError,
                    healthStatus = HealthCheckUi.Idle,
                ),
            )
        }
    }

    fun updateAuthToken(token: String) {
        settingsRepository.updateApiAuthToken(token)
        _uiState.update { current ->
            current.copy(settings = current.settings.copy(authToken = token))
        }
    }

    fun updateHfToken(token: String) {
        _uiState.update { current ->
            current.copy(settings = current.settings.copy(hfToken = token))
        }
    }

    fun checkBackendHealth() {
        val rawUrl = _uiState.value.settings.backendBaseUrl
        val urlValidation = CloudResearchClient.normalizeBaseUrl(rawUrl)
        if (urlValidation.isFailure) {
            val msg = urlValidation.exceptionOrNull()?.message ?: "Invalid backend URL."
            _uiState.update { current ->
                current.copy(
                    settings = current.settings.copy(
                        backendUrlError = msg,
                        healthStatus = HealthCheckUi.Error(msg),
                    ),
                )
            }
            return
        }

        settingsRepository.updateBackendBaseUrl(rawUrl)
        _uiState.update { current ->
            current.copy(
                settings = current.settings.copy(
                    backendUrlError = null,
                    healthStatus = HealthCheckUi.Checking,
                ),
            )
        }

        viewModelScope.launch {
            val result = withContext(ioDispatcher) { cloudClient.checkHealth() }
            val nextStatus = result.fold(
                onSuccess = { dto ->
                    HealthCheckUi.Ok(
                        status = dto.status,
                        llmProvider = dto.llmProvider,
                        llmConfigured = dto.llmConfigured,
                        llmModel = dto.llmModel,
                        searchProviders = dto.searchProviders,
                        routerModelId = dto.routerModelId,
                    )
                },
                onFailure = { err ->
                    HealthCheckUi.Error(err.message ?: "Backend health check failed.")
                },
            )
            _uiState.update { current ->
                current.copy(settings = current.settings.copy(healthStatus = nextStatus))
            }
        }
    }

    fun setSelectedBackend(backend: LlmBackend) {
        settingsRepository.updatePreferredBackend(backend)
        _uiState.update { current ->
            current.copy(settings = current.settings.copy(selectedBackend = backend))
        }
    }

    fun refreshCatalogModels() {
        viewModelScope.launch {
            refreshCatalogModelsInternal()
        }
    }

    fun downloadModel(spec: ModelSpec) {
        val hfToken = _uiState.value.settings.hfToken.trim().takeIf { it.isNotEmpty() }

        val job = viewModelScope.launch(start = CoroutineStart.LAZY) {
            val selfJob = coroutineContext[Job]
            try {
                downloadProgressMap[spec.id] = DownloadProgress(
                    modelId = spec.id,
                    bytesDownloaded = 0L,
                    totalBytes = spec.expectedSizeBytes,
                    resumedFromBytes = 0L,
                )
                refreshCatalogModelsInternal()

                val result = withContext(ioDispatcher) {
                    modelManager.downloadModel(
                        spec = spec,
                        authToken = hfToken,
                        onProgress = { progress ->
                            downloadProgressMap[spec.id] = progress
                            updateSingleDownloadProgress(progress)
                        },
                    )
                }

                result.fold(
                    onSuccess = { installed ->
                        _uiState.update { current ->
                            current.copy(
                                settings = current.settings.copy(
                                    modelActionError = null,
                                    modelActionNotice = "Installed ${spec.displayName} (${formatBytesMb(installed.sizeBytes)}).",
                                ),
                            )
                        }
                    },
                    onFailure = { err ->
                        if (err !is CancellationException) {
                            _uiState.update { current ->
                                current.copy(
                                    settings = current.settings.copy(
                                        modelActionError = err.message ?: "Download failed for ${spec.displayName}.",
                                        modelActionNotice = null,
                                    ),
                                )
                            }
                        }
                    },
                )
            } catch (_: CancellationException) {
                _uiState.update { current ->
                    current.copy(
                        settings = current.settings.copy(
                            modelActionNotice = "Paused/cancelled download for ${spec.displayName}.",
                        ),
                    )
                }
            } finally {
                val removed = synchronized(downloadLock) {
                    if (selfJob != null) {
                        activeDownloadJobs.remove(spec.id, selfJob)
                    } else {
                        activeDownloadJobs.remove(spec.id) != null
                    }
                }
                if (removed) {
                    downloadProgressMap.remove(spec.id)
                }
                refreshCatalogModelsInternal()
            }
        }

        val registered = synchronized(downloadLock) {
            if (activeDownloadJobs[spec.id]?.isActive == true) {
                false
            } else {
                activeDownloadJobs[spec.id] = job
                true
            }
        }
        if (!registered) {
            job.cancel()
            return
        }

        _uiState.update { current ->
            current.copy(
                settings = current.settings.copy(
                    modelActionError = null,
                    modelActionNotice = "Downloading ${spec.displayName}...",
                ),
            )
        }
        job.start()
    }

    fun cancelDownload(modelId: String) {
        val jobToCancel = synchronized(downloadLock) {
            val removed = activeDownloadJobs.remove(modelId)
            downloadProgressMap.remove(modelId)
            removed
        }
        jobToCancel?.cancel()
        refreshCatalogModels()
    }

    fun loadModel(modelId: String) {
        val preferredBackend = _uiState.value.settings.selectedBackend
        _uiState.update { current ->
            current.copy(
                settings = current.settings.copy(
                    modelActionError = null,
                    modelActionNotice = "Loading $modelId on ${preferredBackend.name}...",
                ),
            )
        }
        viewModelScope.launch {
            val configResult = withContext(ioDispatcher) {
                modelManager.buildModelConfig(
                    modelId = modelId,
                    preferredBackend = preferredBackend,
                    fallbackToCpu = true,
                )
            }
            val config = configResult.getOrElse { err ->
                _uiState.update { current ->
                    current.copy(
                        settings = current.settings.copy(
                            modelActionError = err.message ?: "Unable to build config for $modelId.",
                            modelActionNotice = null,
                        ),
                    )
                }
                return@launch
            }

            val loadResult = withContext(ioDispatcher) {
                localLlmEngine.loadModel(config)
            }
            loadResult.fold(
                onSuccess = {
                    val active = localLlmEngine.availability.value
                    val note = if (active is EngineState.Ready && active.fellBackFromGpu) {
                        "Loaded $modelId on CPU fallback (${active.fallbackReason ?: "GPU unavailable"})."
                    } else if (active is EngineState.Ready) {
                        "Loaded $modelId on ${active.activeBackend.name}."
                    } else {
                        "Loaded $modelId."
                    }
                    _uiState.update { current ->
                        current.copy(
                            settings = current.settings.copy(
                                modelActionError = null,
                                modelActionNotice = note,
                            ),
                        )
                    }
                },
                onFailure = { err ->
                    _uiState.update { current ->
                        current.copy(
                            settings = current.settings.copy(
                                modelActionError = err.message ?: "Failed to load $modelId.",
                                modelActionNotice = null,
                            ),
                        )
                    }
                },
            )
            refreshCatalogModelsInternal()
            refreshTelemetryInternal()
        }
    }

    fun unloadModel() {
        viewModelScope.launch {
            withContext(ioDispatcher) {
                runCatching { unloadModelHandler() }
            }
            _uiState.update { current ->
                current.copy(
                    settings = current.settings.copy(
                        modelActionError = null,
                        modelActionNotice = "Unloaded on-device model.",
                    ),
                )
            }
            refreshCatalogModelsInternal()
            refreshTelemetryInternal()
        }
    }

    fun deleteModel(modelId: String) {
        val jobToCancel = synchronized(downloadLock) {
            val removed = activeDownloadJobs.remove(modelId)
            downloadProgressMap.remove(modelId)
            removed
        }
        jobToCancel?.cancel()

        viewModelScope.launch {
            val currentEngine = localLlmEngine.availability.value
            val loadedId = when (currentEngine) {
                is EngineState.Ready -> currentEngine.modelId
                is EngineState.Generating -> currentEngine.modelId
                is EngineState.Loading -> currentEngine.modelId
                else -> null
            }
            if (loadedId == modelId) {
                withContext(ioDispatcher) {
                    runCatching { unloadModelHandler() }
                }
            }
            val deleted = withContext(ioDispatcher) {
                runCatching { modelManager.deleteModel(modelId) }.getOrDefault(false)
            }
            _uiState.update { current ->
                current.copy(
                    settings = current.settings.copy(
                        modelActionError = if (!deleted) "No installed files found for $modelId." else null,
                        modelActionNotice = if (deleted) "Deleted $modelId." else null,
                    ),
                )
            }
            refreshCatalogModelsInternal()
            refreshTelemetryInternal()
        }
    }

    fun updateSideloadModelId(modelId: String) {
        _uiState.update { current ->
            current.copy(settings = current.settings.copy(sideloadModelIdInput = modelId))
        }
    }

    fun updateSideloadPath(path: String) {
        _uiState.update { current ->
            current.copy(settings = current.settings.copy(sideloadPathInput = path))
        }
    }

    fun registerSideloadedModel() {
        val modelId = _uiState.value.settings.sideloadModelIdInput.trim()
        val path = _uiState.value.settings.sideloadPathInput.trim()
        if (modelId.isBlank() || path.isBlank()) {
            _uiState.update { current ->
                current.copy(
                    settings = current.settings.copy(
                        modelActionError = "Provide both model ID and .litertlm file path to sideload.",
                        modelActionNotice = null,
                    ),
                )
            }
            return
        }

        viewModelScope.launch {
            val result = withContext(ioDispatcher) {
                modelManager.registerSideloadedModel(modelId = modelId, file = File(path))
            }
            result.fold(
                onSuccess = { installed ->
                    _uiState.update { current ->
                        current.copy(
                            settings = current.settings.copy(
                                sideloadPathInput = "",
                                modelActionError = null,
                                modelActionNotice = "Registered sideloaded $modelId (${formatBytesMb(installed.sizeBytes)}).",
                            ),
                        )
                    }
                },
                onFailure = { err ->
                    _uiState.update { current ->
                        current.copy(
                            settings = current.settings.copy(
                                modelActionError = err.message ?: "Failed to register sideloaded model.",
                                modelActionNotice = null,
                            ),
                        )
                    }
                },
            )
            refreshCatalogModelsInternal()
        }
    }

    fun exportTelemetryJsonl() {
        _uiState.update { current ->
            current.copy(
                settings = current.settings.copy(telemetryExportStatus = TelemetryExportUi.Exporting),
            )
        }
        viewModelScope.launch {
            val outcome = withContext(ioDispatcher) {
                runCatching {
                    val records = telemetryExporter.readSession(sessionId)
                    if (records.isEmpty()) {
                        return@runCatching TelemetryExportUi.Error("No recorded turns in this session yet.")
                    }
                    if (!telemetryExportDir.exists()) {
                        telemetryExportDir.mkdirs()
                    }
                    val dest = File(telemetryExportDir, "hybrid_router_telemetry_${sessionId}.jsonl")
                    val exported = telemetryExporter.exportSession(sessionId, dest)
                    TelemetryExportUi.Success(
                        filePath = exported.absolutePath,
                        recordCount = records.size,
                    )
                }.getOrElse { err ->
                    TelemetryExportUi.Error(err.message ?: "Telemetry export failed.")
                }
            }
            _uiState.update { current ->
                current.copy(settings = current.settings.copy(telemetryExportStatus = outcome))
            }
        }
    }

    override fun onCleared() {
        // Cancel UI-bound coroutines only. AppContainer owns LocalLlmEngine unload/close lifecycle.
        val jobsToCancel = synchronized(queryStateLock) {
            val jobs = buildList {
                activeQuery?.job?.let(::add)
                addAll(pendingCleanupJobs)
            }
            activeQuery = null
            pendingCleanupJobs.clear()
            jobs
        }
        jobsToCancel.forEach { it.cancel() }
        synchronized(downloadLock) {
            activeDownloadJobs.values.forEach { it.cancel() }
            activeDownloadJobs.clear()
            downloadProgressMap.clear()
        }
        super.onCleared()
    }

    private suspend fun refreshTelemetryInternal() {
        val override = _uiState.value.telemetryHud.demoOverride
        val effective = withContext(ioDispatcher) {
            runCatching { override.applyTo(deviceContextProvider()) }.getOrNull()
        } ?: return
        val engineState = localLlmEngine.availability.value
        val (engineLabel, isLoaded) = formatEngineStateLabel(engineState)
        _uiState.update { current ->
            current.copy(
                telemetryHud = current.telemetryHud.copy(
                    batteryPct = effective.battery.levelPct,
                    isCharging = effective.battery.isCharging,
                    powerSaveMode = effective.battery.powerSaveMode,
                    thermalStatus = effective.thermal.resolvedEffectiveStatus(),
                    availMemMb = effective.memory.availMemMb,
                    totalMemMb = effective.memory.totalMemMb,
                    lowMemory = effective.memory.lowMemory,
                    isOnline = effective.network.isConnected,
                    isValidated = effective.network.isValidated,
                    isMetered = effective.network.isMetered,
                    transport = effective.network.transport,
                    downstreamKbps = effective.network.downstreamKbps,
                    localEngineStateLabel = engineLabel,
                    isLocalLoaded = isLoaded,
                    isSimulatedOverride = override.isSimulated,
                    overridePreset = override.preset,
                    simulationBadgeLabel = override.activeBadgeLabel(),
                ),
            )
        }
    }

    private fun applyEngineStateToUi(engineState: EngineState) {
        val (label, isLoaded) = formatEngineStateLabel(engineState)
        _uiState.update { current ->
            current.copy(
                telemetryHud = current.telemetryHud.copy(
                    localEngineStateLabel = label,
                    isLocalLoaded = isLoaded,
                ),
            )
        }
    }

    private suspend fun refreshCatalogModelsInternal() {
        val engineState = localLlmEngine.availability.value
        val loadedModelId = when (engineState) {
            is EngineState.Ready -> engineState.modelId
            is EngineState.Generating -> engineState.modelId
            else -> null
        }
        val loadingModelId = (engineState as? EngineState.Loading)?.modelId

        val items = withContext(ioDispatcher) {
            val installedMap = runCatching { modelManager.listInstalledModels() }
                .getOrDefault(emptyList())
                .associateBy { it.modelId }
            ModelCatalog.ALL.map { spec ->
                val installed = installedMap[spec.id]
                val preflight = runCatching { modelManager.checkPreflight(spec) }.getOrNull()
                val progress = downloadProgressMap[spec.id]
                CatalogModelItemUi(
                    spec = spec,
                    isInstalled = installed != null,
                    isSideloaded = installed?.isSideloaded == true,
                    installedSizeBytes = installed?.sizeBytes,
                    isLoaded = loadedModelId == spec.id,
                    isLoading = loadingModelId == spec.id,
                    isDownloading = activeDownloadJobs[spec.id]?.isActive == true || progress != null,
                    downloadProgress = progress,
                    preflight = preflight,
                )
            }
        }
        _uiState.update { current ->
            current.copy(settings = current.settings.copy(catalogModels = items))
        }
    }

    private fun updateSingleDownloadProgress(progress: DownloadProgress) {
        _uiState.update { current ->
            current.copy(
                settings = current.settings.copy(
                    catalogModels = current.settings.catalogModels.map { item ->
                        if (item.spec.id == progress.modelId) {
                            item.copy(isDownloading = true, downloadProgress = progress)
                        } else {
                            item
                        }
                    },
                ),
            )
        }
    }

    private fun applyExecutionUpdate(
        rawPrompt: String,
        update: QueryExecutionUpdate,
        activeCtx: ActiveQueryContext,
    ) {
        if (activeCtx.cancelHandled.get()) return

        val badge = resolveBadge(update)
        val rationale = buildRationaleUi(update)
        val citations = update.citations.map { c ->
            CitationUi(
                index = c.index,
                title = c.title,
                url = c.url,
                domain = c.domain,
                snippet = c.snippet,
                fetched = c.fetched,
            )
        }

        synchronized(queryStateLock) {
            if (activeCtx.cancelHandled.get()) return

            val shouldUpdateMemory = !activeCtx.isDeepen ||
                (update.phase == TurnPhase.COMPLETED && update.executionPath == ExecutionPath.USER_DEEPENED)
            if (shouldUpdateMemory) {
                val existingMem = turnMemories[update.turnId]
                val shouldRecordLocalAnswer = update.executionPath in setOf(
                    ExecutionPath.LOCAL,
                    ExecutionPath.LOCAL_CASCADE_ACCEPTED,
                    ExecutionPath.LOCAL_FALLBACK,
                ) && update.answer.isNotBlank()
                turnMemories[update.turnId] = TurnExecutionMemory(
                    rawPrompt = rawPrompt,
                    lastDecision = update.decision,
                    lastExecutionPath = update.executionPath
                        ?: existingMem?.lastExecutionPath
                        ?: ExecutionPath.LOCAL,
                    lastLocalAnswer = if (shouldRecordLocalAnswer) {
                        update.answer
                    } else {
                        existingMem?.lastLocalAnswer ?: ""
                    },
                    lastLocalLatencyMs = update.localAttemptMs ?: existingMem?.lastLocalLatencyMs,
                    lastMetrics = update.metrics ?: existingMem?.lastMetrics,
                    lastModelId = update.modelId ?: existingMem?.lastModelId,
                    lastBackend = update.backend ?: existingMem?.lastBackend,
                    lastLocalTtftMs = update.localTtftMs ?: existingMem?.lastLocalTtftMs,
                    lastCitations = citations,
                    routingStrategy = update.routingStrategy,
                )
            }

            val cacheTurnCount = orchestrator.sessionCacheTurnCount()
            _uiState.update { current ->
                current.copy(
                    sessionCacheTurnCount = cacheTurnCount,
                    turns = current.turns.map { turn ->
                        if (turn.id == update.turnId) {
                            turn.copy(
                                answer = update.answer,
                                streamingStage = if (update.isStreaming) update.streamingStage else null,
                                badge = badge,
                                routeTarget = update.decision.target,
                                rationale = rationale,
                                citations = citations,
                                canDeepenInCloud = update.canDeepenInCloud,
                                isStreaming = update.isStreaming,
                                errorMessage = update.errorMessage,
                                warnings = update.warnings,
                                privacyModeUsed = update.decision.privacyMode,
                                coGenPublicSubQueries = update.coGenPublicSubQueries,
                                coGenTokenReductionPct = update.coGenTokenReductionPct,
                                coGenPrivacyVerifiedClean = update.coGenPrivacyVerifiedClean,
                                coGenGroundedSynthesisUsed = update.coGenGroundedSynthesisUsed,
                                coGenQuasiIdentifiersDetected = update.coGenQuasiIdentifiersDetected,
                                coGenSpeculativePrefillUsed = update.coGenSpeculativePrefillUsed,
                                coGenSpeculativePrefillMs = update.coGenSpeculativePrefillMs,
                                coGenSpeculativeOverlapSavedMs = update.coGenSpeculativeOverlapSavedMs,
                            )
                        } else {
                            turn
                        }
                    },
                )
            }
        }
    }

    private fun finalizeCancelledTurn(turnId: String) {
        _uiState.update { current ->
            current.copy(
                turns = current.turns.map { turn ->
                    if (turn.id == turnId && turn.isStreaming) {
                        turn.copy(
                            isStreaming = false,
                            streamingStage = null,
                            canDeepenInCloud = false,
                            warnings = (turn.warnings + "Cancelled by user.").distinct(),
                        )
                    } else {
                        turn
                    }
                },
            )
        }
    }

    private fun restoreDeepenTurnAfterCancel(
        turnId: String,
        snapshot: ChatTurnUi,
        memorySnapshot: TurnExecutionMemory,
    ) {
        turnMemories[turnId] = memorySnapshot
        _uiState.update { current ->
            current.copy(
                turns = current.turns.map { turn ->
                    if (turn.id == turnId) {
                        snapshot.copy(
                            isStreaming = false,
                            streamingStage = null,
                            canDeepenInCloud = true,
                            isRationaleExpanded = turn.isRationaleExpanded,
                            warnings = (snapshot.warnings + "Cloud deepen cancelled by user.").distinct(),
                        )
                    } else {
                        turn
                    }
                },
            )
        }
    }

    private fun restoreDeepenTurnAfterError(
        turnId: String,
        snapshot: ChatTurnUi,
        memorySnapshot: TurnExecutionMemory,
        message: String,
    ) {
        turnMemories[turnId] = memorySnapshot
        _uiState.update { current ->
            current.copy(
                turns = current.turns.map { turn ->
                    if (turn.id == turnId) {
                        snapshot.copy(
                            isStreaming = false,
                            streamingStage = null,
                            canDeepenInCloud = true,
                            isRationaleExpanded = turn.isRationaleExpanded,
                            errorMessage = message,
                        )
                    } else {
                        turn
                    }
                },
            )
        }
    }

    private fun finalizeUnexpectedTurnError(turnId: String, message: String) {
        _uiState.update { current ->
            current.copy(
                turns = current.turns.map { turn ->
                    if (turn.id == turnId) {
                        turn.copy(
                            isStreaming = false,
                            streamingStage = null,
                            errorMessage = message,
                        )
                    } else {
                        turn
                    }
                },
            )
        }
    }

    private fun resolveBadge(update: QueryExecutionUpdate): RoutingBadgeKind {
        val decision = update.decision
        return when (update.executionPath) {
            ExecutionPath.BLOCKED_PRIVACY_NO_LOCAL,
            ExecutionPath.UNAVAILABLE_OFFLINE_NO_LOCAL,
            ExecutionPath.REJECTED_INVALID_INPUT,
            -> RoutingBadgeKind.BLOCKED

            ExecutionPath.CO_GEN_SPLIT -> RoutingBadgeKind.CO_GEN_SPLIT
            ExecutionPath.USER_DEEPENED -> RoutingBadgeKind.USER_DEEPENED
            ExecutionPath.CASCADED_TO_CLOUD -> RoutingBadgeKind.CASCADED
            ExecutionPath.LOCAL_FALLBACK -> RoutingBadgeKind.LOCAL_FALLBACK
            ExecutionPath.CLOUD, ExecutionPath.CLOUD_ERROR -> RoutingBadgeKind.CLOUD
            ExecutionPath.LOCAL,
            ExecutionPath.LOCAL_CASCADE_ACCEPTED,
            ExecutionPath.LOCAL_ERROR,
            -> when (decision.primaryReason) {
                ReasonCode.PRIVACY_PII_FORCED_LOCAL -> RoutingBadgeKind.PRIVACY_LOCAL
                ReasonCode.OFFLINE_FORCED_LOCAL -> RoutingBadgeKind.OFFLINE_LOCAL
                else -> RoutingBadgeKind.LOCAL
            }

            null -> when (decision.target) {
                RoutingTarget.LOCAL, RoutingTarget.LOCAL_THEN_CASCADE -> when (decision.primaryReason) {
                    ReasonCode.PRIVACY_PII_FORCED_LOCAL -> RoutingBadgeKind.PRIVACY_LOCAL
                    ReasonCode.OFFLINE_FORCED_LOCAL -> RoutingBadgeKind.OFFLINE_LOCAL
                    else -> RoutingBadgeKind.LOCAL
                }

                RoutingTarget.CLOUD -> RoutingBadgeKind.CLOUD
                RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL,
                RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL,
                RoutingTarget.REJECTED_INVALID_INPUT,
                -> RoutingBadgeKind.BLOCKED
            }
        }
    }

    private fun buildRationaleUi(update: QueryExecutionUpdate): RationaleUi {
        val decision = update.decision
        val metrics = update.metrics
        val piiRedacted = decision.piiScan.hasPii &&
            decision.privacyMode != PrivacyMode.ALLOW_CLOUD &&
            update.executionPath != ExecutionPath.CO_GEN_SPLIT
        return RationaleUi(
            primaryReason = decision.primaryReason.wireValue,
            reasonCodes = decision.reasonCodes.map { it.wireValue },
            explanation = decision.explanation,
            policyLevel = decision.policyLevelTriggered.wireValue,
            pCloud = decision.mlPrediction?.pCloud,
            predictedClass = decision.mlPrediction?.predictedClass?.wireValue,
            topFeatures = decision.topFeatures.map { feat ->
                FeatureBreakdownUi(
                    name = feat.name,
                    featureType = feat.featureType,
                    cloudContribution = feat.cloudContribution,
                    direction = feat.direction,
                )
            },
            piiCategories = decision.piiScan.categoriesDetected.map { it.wireValue },
            piiRedacted = piiRedacted,
            routerMs = metrics?.routerLatencyMs ?: decision.routerLatencyMs,
            ttftMs = metrics?.ttftMs ?: update.cloudTtftMs ?: update.localTtftMs,
            totalMs = metrics?.totalLatencyMs,
            localAttemptMs = update.localAttemptMs,
            cloudLatencyMs = update.cloudLatencyMs,
            decodeTokensPerSec = metrics?.decodeTokensPerSec,
            estimatedCostUsd = decision.costEstimate.expectedCostUsd,
            actualCostUsd = update.actualCostUsd,
            searchStatus = update.searchStatus,
            modelId = update.modelId,
            backend = update.backend,
            cascadeSignals = decision.cascadeResult?.triggeredSignals ?: emptyList(),
            routingStrategyLabel = update.routingStrategy.displayLabel,
            cloudExecutionMode = update.cloudExecutionMode,
            cacheHitExpected = update.cacheHitExpected,
            prewarmHint = update.prewarmHint,
            coGenPublicSubQueries = update.coGenPublicSubQueries,
            coGenTokenReductionPct = update.coGenTokenReductionPct,
            coGenPrivacyVerifiedClean = update.coGenPrivacyVerifiedClean,
            coGenGroundedSynthesisUsed = update.coGenGroundedSynthesisUsed,
            coGenQuasiIdentifiersDetected = update.coGenQuasiIdentifiersDetected,
            coGenSpeculativePrefillUsed = update.coGenSpeculativePrefillUsed,
            coGenSpeculativePrefillMs = update.coGenSpeculativePrefillMs,
            coGenSpeculativeOverlapSavedMs = update.coGenSpeculativeOverlapSavedMs,
        )
    }

    private fun formatEngineStateLabel(state: EngineState): Pair<String, Boolean> =
        when (state) {
            EngineState.Unloaded -> "Local: Unloaded" to false
            is EngineState.Loading -> "Loading ${state.modelId}..." to false
            is EngineState.Ready -> "Local: ${state.modelId} (${state.activeBackend.name})" to true
            is EngineState.Generating -> "Local: ${state.modelId} (Busy)" to true
            is EngineState.Error -> "Local: Error" to false
        }

    private fun formatBytesMb(bytes: Long): String {
        val mb = bytes.toDouble() / (1024.0 * 1024.0)
        return String.format(java.util.Locale.ROOT, "%.1f MB", mb)
    }

    class Factory(
        private val container: AppContainer,
    ) : ViewModelProvider.Factory {
        @Suppress("UNCHECKED_CAST")
        override fun <T : ViewModel> create(modelClass: Class<T>): T {
            require(modelClass.isAssignableFrom(RouterViewModel::class.java)) {
                "Unsupported ViewModel class: ${modelClass.name}"
            }
            return RouterViewModel(
                orchestrator = container.hybridQueryOrchestrator,
                cloudClient = container.cloudResearchClient,
                localLlmEngine = container.localLlmEngine,
                modelManager = container.modelManager,
                telemetryExporter = container.telemetryExporter,
                telemetryExportDir = container.telemetryExportDir,
                sessionId = container.sessionId,
                settingsRepository = container.settingsStore,
                deviceContextProvider = container.deviceContextCollector::collect,
                routerInitStateFlow = container.routerInitState,
                awaitRouterEngine = container::awaitRouterEngine,
                ioDispatcher = container.ioDispatcher,
                defaultDispatcher = container.defaultDispatcher,
                unloadModelHandler = { container.unloadLocalModelAsync().join() },
            ) as T
        }
    }

    companion object {
        const val DEFAULT_TELEMETRY_POLL_INTERVAL_MS: Long = 3_000L
    }
}
