package com.hybridai.router.app.ui

import android.os.Build
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.hybridai.router.app.AppContainer
import com.hybridai.router.app.RouterInitState
import com.hybridai.router.app.SettingsRepository
import com.hybridai.router.app.network.CloudResearchClient
import com.hybridai.router.app.network.CloudResearchGateway
import com.hybridai.router.app.offlinefirst.DiagnosticsUploader
import com.hybridai.router.app.offlinefirst.OfflineDraftStatus
import com.hybridai.router.app.offlinefirst.OfflineFirstCoordinator
import com.hybridai.router.app.offlinefirst.OfflineFirstDiagnosticEvent
import com.hybridai.router.app.offlinefirst.OfflineFirstDiagnosticsStore
import com.hybridai.router.app.offlinefirst.OfflineFirstTurnResult
import com.hybridai.router.app.orchestrator.DemoTelemetryOverride
import com.hybridai.router.app.orchestrator.DemoTelemetryPreset
import com.hybridai.router.app.orchestrator.ExecutionPath
import com.hybridai.router.app.orchestrator.HybridQueryOrchestrator
import com.hybridai.router.app.orchestrator.QueryExecutionUpdate
import com.hybridai.router.app.orchestrator.RoutingStrategy
import com.hybridai.router.app.orchestrator.TurnPhase
import com.hybridai.router.core.DeviceContext
import com.hybridai.router.core.NetworkContext
import com.hybridai.router.core.PrivacyMode
import com.hybridai.router.core.ReasonCode
import com.hybridai.router.core.RouteDecision
import com.hybridai.router.core.RoutingTarget
import com.hybridai.router.offlinefirst.DiffLineKind
import com.hybridai.router.ondevice.DownloadProgress
import com.hybridai.router.ondevice.EngineState
import com.hybridai.router.ondevice.LlmBackend
import com.hybridai.router.ondevice.LocalEngineRuntimeKind
import com.hybridai.router.ondevice.LocalLlmEngine
import com.hybridai.router.ondevice.LocalModelConfig
import com.hybridai.router.ondevice.ModelCatalog
import com.hybridai.router.ondevice.ModelManager
import com.hybridai.router.ondevice.ModelSpec
import com.hybridai.router.ondevice.SwitchableLocalLlmEngine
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
    private val offlineFirstCoordinator: OfflineFirstCoordinator? = null,
    private val networkStateFlow: StateFlow<NetworkContext>? = null,
    private val diagnosticsStore: OfflineFirstDiagnosticsStore? = null,
    private val diagnosticsUploader: DiagnosticsUploader? = null,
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
                diagnosticsGistToken = initialSettings.diagnosticsGistToken,
                diagnosticsGistUrl = initialSettings.diagnosticsGistUrl,
                diagnosticsEventCount = runCatching { diagnosticsStore?.count() ?: 0 }.getOrDefault(0),
                reviewChecksBeforeSend = initialSettings.reviewChecksBeforeSend,
                localEngineRuntime = initialSettings.localEngineRuntime,
                llamaServerBaseUrl = initialSettings.llamaServerBaseUrl,
                ggufDownloadUrl = initialSettings.ggufDownloadUrl,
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
    private var autoSyncJob: Job? = null
    private val autoSyncFailedTurnIds = ConcurrentHashMap.newKeySet<String>()
    private val approvedAutoSyncTurnIds = ConcurrentHashMap.newKeySet<String>()
    private val wasOnlineForAutoSync = AtomicBoolean(false)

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
                if (engineState is EngineState.Ready) {
                    scheduleAutoReconcilePendingDrafts()
                }
            }
        }

        networkStateFlow?.let { netFlow ->
            viewModelScope.launch {
                netFlow.collect { net ->
                    refreshTelemetryInternal()
                    val nowOnline = _uiState.value.telemetryHud.isOnline
                    val prevOnline = wasOnlineForAutoSync.getAndSet(nowOnline)
                    if (nowOnline && !prevOnline) {
                        autoSyncFailedTurnIds.clear()
                    }
                    if (nowOnline) {
                        scheduleAutoReconcilePendingDrafts()
                    }
                }
            }
        }

        refreshTelemetry()
        refreshCatalogModels()
        hydratePersistedOfflineDrafts()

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
        viewModelScope.launch {
            refreshTelemetryInternal()
            val nowOnline = _uiState.value.telemetryHud.isOnline
            val prevOnline = wasOnlineForAutoSync.getAndSet(nowOnline)
            if (nowOnline && !prevOnline) {
                autoSyncFailedTurnIds.clear()
            }
            if (nowOnline) {
                scheduleAutoReconcilePendingDrafts()
            }
        }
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
            // Pause background auto-reconciliation while a foreground user prompt runs
            autoSyncJob?.let { bgJob ->
                if (bgJob.isActive) {
                    bgJob.cancel()
                    trackCleanupJobLocked(bgJob)
                }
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
                    val currentNet = demoOverride?.network ?: deviceContextProvider().network
                    val deviceOffline = !currentNet.isConnected || !currentNet.isValidated
                    val localReady = localLlmEngine.availability.value is EngineState.Ready
                    val shouldCascadeOfflineFirst =
                        offlineFirstCoordinator != null &&
                            (routingStrategy == RoutingStrategy.V3_FULL_STACK ||
                                routingStrategy == RoutingStrategy.CO_GEN_SPLIT) &&
                            deviceOffline &&
                            localReady

                    if ((routingStrategy == RoutingStrategy.OFFLINE_FIRST_RECONCILE && offlineFirstCoordinator != null) ||
                        shouldCascadeOfflineFirst
                    ) {
                        runOfflineFirstDraft(
                            turnId = turnId,
                            rawPrompt = rawPrompt,
                            privacyMode = privacyMode,
                            activeCtx = ctx,
                        )
                    } else {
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
                    }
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
        var shouldTriggerAutoSync = false
        synchronized(queryStateLock) {
            if (activeQuery === ctx) {
                activeQuery = null
                _uiState.update { it.copy(isQueryRunning = false) }
                shouldTriggerAutoSync = true
            }
        }
        if (shouldTriggerAutoSync) {
            scheduleAutoReconcilePendingDrafts()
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

    fun toggleOfflineDiffExpanded(turnId: String) {
        _uiState.update { current ->
            current.copy(
                turns = current.turns.map { turn ->
                    val offline = turn.offlineFirst
                    if (turn.id == turnId && offline != null) {
                        turn.copy(offlineFirst = offline.copy(isDiffExpanded = !offline.isDiffExpanded))
                    } else {
                        turn
                    }
                },
            )
        }
    }

    fun setReviewChecksBeforeSend(enabled: Boolean) {
        settingsRepository.updateReviewChecksBeforeSend(enabled)
        _uiState.update { current ->
            current.copy(
                settings = current.settings.copy(reviewChecksBeforeSend = enabled),
                turns = current.turns.map { t ->
                    val offline = t.offlineFirst
                    if (offline != null && !offline.isReconciled) {
                        val awaiting = enabled &&
                            t.id !in approvedAutoSyncTurnIds &&
                            offline.checks.any { it.allowedByPrivacyGate && it.status == "pending" }
                        t.copy(offlineFirst = offline.copy(isAwaitingApproval = awaiting))
                    } else {
                        t
                    }
                },
            )
        }
        if (!enabled) {
            scheduleAutoReconcilePendingDrafts()
        }
    }

    fun approveOfflineTurnSync(turnId: String) {
        approvedAutoSyncTurnIds.add(turnId)
        autoSyncFailedTurnIds.remove(turnId)
        _uiState.update { current ->
            current.copy(
                turns = current.turns.map { t ->
                    val offline = t.offlineFirst
                    if (t.id == turnId && offline != null) {
                        t.copy(
                            errorMessage = null,
                            offlineFirst = offline.copy(isAwaitingApproval = false),
                        )
                    } else {
                        t
                    }
                },
            )
        }
        scheduleAutoReconcilePendingDrafts()
    }

    fun openSavedOfflineDrafts() {
        hydratePersistedOfflineDrafts()
    }

    fun retryOfflineAutoSync(turnId: String) {
        autoSyncFailedTurnIds.remove(turnId)
        _uiState.update { current ->
            current.copy(
                turns = current.turns.map { t ->
                    if (t.id == turnId) {
                        val resetChecks = t.offlineFirst?.checks?.map { c ->
                            if (c.allowedByPrivacyGate && c.status == "no_results") {
                                c.copy(status = "pending")
                            } else {
                                c
                            }
                        }
                        t.copy(
                            errorMessage = null,
                            offlineFirst = t.offlineFirst?.copy(
                                checks = resetChecks ?: t.offlineFirst.checks,
                            ),
                        )
                    } else {
                        t
                    }
                },
            )
        }
        scheduleAutoReconcilePendingDrafts()
    }

    internal fun scheduleAutoReconcilePendingDrafts() {
        val coordinator = offlineFirstCoordinator ?: return
        if (!viewModelScope.isActive) return

        synchronized(queryStateLock) {
            if (activeQuery != null) return
            if (autoSyncJob?.isActive == true) return

            val state = _uiState.value
            if (!state.telemetryHud.isOnline || !state.telemetryHud.isLocalLoaded) return
            val hasEligible = state.turns.any { isEligibleForAutoReconcile(it) }
            if (!hasEligible) return

            autoSyncJob = viewModelScope.launch {
                drainAutoReconcileQueue(coordinator)
            }
        }
    }

    private fun isEligibleForAutoReconcile(turn: ChatTurnUi): Boolean {
        val offline = turn.offlineFirst ?: return false
        if (offline.isReconciled || offline.isSyncing || turn.isStreaming) return false
        if (turn.id in autoSyncFailedTurnIds) return false
        if (_uiState.value.settings.reviewChecksBeforeSend && turn.id !in approvedAutoSyncTurnIds) {
            return false
        }
        return offline.checks.any { it.allowedByPrivacyGate && it.status == "pending" }
    }

    private suspend fun drainAutoReconcileQueue(coordinator: OfflineFirstCoordinator) {
        while (viewModelScope.isActive) {
            val state = _uiState.value
            if (!state.telemetryHud.isOnline || !state.telemetryHud.isLocalLoaded) break
            val busyWithForeground = synchronized(queryStateLock) { activeQuery != null }
            if (busyWithForeground) break

            val nextTurn = state.turns.firstOrNull { isEligibleForAutoReconcile(it) } ?: break
            val turnId = nextTurn.id

            _uiState.update { current ->
                current.copy(
                    turns = current.turns.map { t ->
                        if (t.id == turnId) {
                            t.copy(
                                streamingStage = "Auto-syncing blinded checks...",
                                errorMessage = null,
                                offlineFirst = t.offlineFirst?.copy(isSyncing = true),
                            )
                        } else {
                            t
                        }
                    },
                )
            }

            try {
                val result = withContext(ioDispatcher) {
                    coordinator.syncAndReconcile(
                        turnId = turnId,
                        isOnline = true,
                        manualFactOverrides = emptyMap(),
                        onStage = { stage ->
                            _uiState.update { current ->
                                current.copy(
                                    turns = current.turns.map { t ->
                                        if (t.id == turnId) {
                                            t.copy(
                                                streamingStage = stage,
                                                offlineFirst = t.offlineFirst?.copy(isSyncing = true),
                                            )
                                        } else {
                                            t
                                        }
                                    },
                                )
                            }
                        },
                        onPartialReconciled = { partialMarkdown ->
                            _uiState.update { current ->
                                current.copy(
                                    turns = current.turns.map { t ->
                                        if (t.id == turnId) t.copy(answer = partialMarkdown) else t
                                    },
                                )
                            }
                        },
                    )
                }
                result.fold(
                    onSuccess = { snapshot ->
                        autoSyncFailedTurnIds.remove(turnId)
                        recordOfflineDiagnostic(
                            eventType = "reconcile_turn",
                            modelId = snapshot.record.modelId,
                            runtimeId = snapshot.record.runtimeId,
                            ttftMs = snapshot.ttftMs,
                            totalMs = snapshot.record.reconcileLatencyMs,
                            tokens = snapshot.tokenCount,
                            tokPerSec = snapshot.decodeTokensPerSec,
                            checkCount = snapshot.record.checks.size,
                            blockedCheckCount = snapshot.record.checks.count { !it.allowedByPrivacyGate },
                            reconcileStatus = snapshot.record.reconciliation?.status,
                        )
                        val updatedTurn = mapOfflineSnapshotToTurnUi(
                            snapshot = snapshot,
                            privacyMode = _uiState.value.privacyMode,
                            expandDiffByDefault = true,
                        )
                        val notice = when {
                            snapshot.record.reconciliation == null &&
                                snapshot.record.checks.none { it.allowedByPrivacyGate } ->
                                "Checks held locally by Privacy Firewall"
                            snapshot.record.reconciliation == null ->
                                "No live evidence found – draft kept locally"
                            updatedTurn.offlineFirst?.premiseInvalidated == true ->
                                "Rewrote draft – retrieved fact changed the premise"
                            else ->
                                "Updated offline draft with live facts"
                        }
                        _uiState.update { current ->
                            current.copy(
                                turns = current.turns.map { t ->
                                    if (t.id == turnId) {
                                        updatedTurn.copy(isRationaleExpanded = t.isRationaleExpanded)
                                    } else {
                                        t
                                    }
                                },
                                snackbarMessage = notice,
                            )
                        }
                    },
                    onFailure = { err ->
                        autoSyncFailedTurnIds.add(turnId)
                        recordOfflineDiagnostic(
                            eventType = "reconcile_turn",
                            errorMessage = err.message ?: "Background auto-sync failed.",
                        )
                        _uiState.update { current ->
                            current.copy(
                                turns = current.turns.map { t ->
                                    if (t.id == turnId) {
                                        t.copy(
                                            streamingStage = null,
                                            errorMessage = err.message ?: "Background auto-sync failed.",
                                            offlineFirst = t.offlineFirst?.copy(isSyncing = false),
                                        )
                                    } else {
                                        t
                                    }
                                },
                            )
                        }
                    },
                )
            } catch (ce: CancellationException) {
                _uiState.update { current ->
                    current.copy(
                        turns = current.turns.map { t ->
                            if (t.id == turnId) {
                                t.copy(
                                    streamingStage = null,
                                    offlineFirst = t.offlineFirst?.copy(isSyncing = false),
                                )
                            } else {
                                t
                            }
                        },
                    )
                }
                throw ce
            }
        }
        refreshTelemetryInternal()
    }

    fun syncAndReconcileOfflineTurn(
        turnId: String,
        manualFactOverrides: Map<String, String> = emptyMap(),
    ) {
        val coordinator = offlineFirstCoordinator ?: return
        var jobToStart: Job? = null
        var bannerError: String? = null

        synchronized(queryStateLock) {
            if (activeQuery != null) {
                bannerError = "Wait for or cancel the current query first."
                return@synchronized
            }
            if (!viewModelScope.isActive) return@synchronized

            val isOnline = _uiState.value.telemetryHud.isOnline
            val ctx = ActiveQueryContext(turnId = turnId, isDeepen = false)
            val job = viewModelScope.launch(start = CoroutineStart.LAZY) {
                try {
                    val result = withContext(ioDispatcher) {
                        coordinator.syncAndReconcile(
                            turnId = turnId,
                            isOnline = isOnline,
                            manualFactOverrides = manualFactOverrides,
                            onStage = { stage ->
                                _uiState.update { current ->
                                    current.copy(
                                        turns = current.turns.map { t ->
                                            if (t.id == turnId) {
                                                t.copy(
                                                    streamingStage = stage,
                                                    isStreaming = true,
                                                    offlineFirst = t.offlineFirst?.copy(isSyncing = true),
                                                )
                                            } else {
                                                t
                                            }
                                        },
                                    )
                                }
                            },
                            onPartialReconciled = { partialMarkdown ->
                                _uiState.update { current ->
                                    current.copy(
                                        turns = current.turns.map { t ->
                                            if (t.id == turnId) t.copy(answer = partialMarkdown) else t
                                        },
                                    )
                                }
                            },
                        )
                    }
                    result.fold(
                        onSuccess = { snapshot ->
                            recordOfflineDiagnostic(
                                eventType = "reconcile_turn",
                                modelId = snapshot.record.modelId,
                                runtimeId = snapshot.record.runtimeId,
                                ttftMs = snapshot.ttftMs,
                                totalMs = snapshot.record.reconcileLatencyMs,
                                tokens = snapshot.tokenCount,
                                tokPerSec = snapshot.decodeTokensPerSec,
                                checkCount = snapshot.record.checks.size,
                                blockedCheckCount = snapshot.record.checks.count { !it.allowedByPrivacyGate },
                                reconcileStatus = snapshot.record.reconciliation?.status,
                            )
                            val updatedTurn = mapOfflineSnapshotToTurnUi(
                                snapshot = snapshot,
                                privacyMode = _uiState.value.privacyMode,
                                expandDiffByDefault = true,
                            )
                            _uiState.update { current ->
                                current.copy(
                                    turns = current.turns.map { t ->
                                        if (t.id == turnId) {
                                            updatedTurn.copy(isRationaleExpanded = t.isRationaleExpanded)
                                        } else {
                                            t
                                        }
                                    },
                                    bannerMessage = null,
                                )
                            }
                        },
                        onFailure = { err ->
                            recordOfflineDiagnostic(
                                eventType = "reconcile_turn",
                                errorMessage = err.message ?: "Offline reconciliation failed.",
                            )
                            _uiState.update { current ->
                                current.copy(
                                    turns = current.turns.map { t ->
                                        if (t.id == turnId) {
                                            t.copy(
                                                isStreaming = false,
                                                streamingStage = null,
                                                errorMessage = err.message ?: "Offline reconciliation failed.",
                                                offlineFirst = t.offlineFirst?.copy(isSyncing = false),
                                            )
                                        } else {
                                            t
                                        }
                                    },
                                )
                            }
                        },
                    )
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
                    turns = current.turns.map { t ->
                        if (t.id == turnId) {
                            t.copy(
                                isStreaming = true,
                                streamingStage = "Syncing privacy-approved checks...",
                                errorMessage = null,
                                offlineFirst = t.offlineFirst?.copy(isSyncing = true),
                            )
                        } else {
                            t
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

    fun selectLocalEngineRuntime(runtime: LocalEngineRuntimeKind) {
        settingsRepository.updateLocalEngineRuntime(runtime)
        _uiState.update { current ->
            current.copy(
                settings = current.settings.copy(
                    localEngineRuntime = runtime,
                    modelActionError = null,
                    modelActionNotice = "Selected ${runtime.displayLabel}.",
                ),
            )
        }
        viewModelScope.launch {
            (localLlmEngine as? SwitchableLocalLlmEngine)?.selectRuntime(runtime)
            refreshCatalogModelsInternal()
            refreshTelemetryInternal()
        }
    }

    fun updateLlamaServerBaseUrl(url: String) {
        settingsRepository.updateLlamaServerBaseUrl(url)
        _uiState.update { current ->
            current.copy(
                settings = current.settings.copy(llamaServerBaseUrl = url),
            )
        }
    }

    fun updateGgufDownloadUrl(url: String) {
        settingsRepository.updateGgufDownloadUrl(url)
        _uiState.update { current ->
            current.copy(
                settings = current.settings.copy(ggufDownloadUrl = url),
            )
        }
    }

    fun connectLlamaServer() {
        val rawUrl = _uiState.value.settings.llamaServerBaseUrl.trim()
        val preferredBackend = _uiState.value.settings.selectedBackend
        if (rawUrl.isEmpty()) {
            _uiState.update { current ->
                current.copy(
                    settings = current.settings.copy(
                        modelActionError = "Enter a llama-server URL (for example http://127.0.0.1:8080/v1).",
                        modelActionNotice = null,
                    ),
                )
            }
            return
        }
        settingsRepository.updateLocalEngineRuntime(LocalEngineRuntimeKind.LLAMA_SERVER_HTTP)
        settingsRepository.updateLlamaServerBaseUrl(rawUrl)
        _uiState.update { current ->
            current.copy(
                settings = current.settings.copy(
                    localEngineRuntime = LocalEngineRuntimeKind.LLAMA_SERVER_HTTP,
                    modelActionError = null,
                    modelActionNotice = "Connecting to llama-server at $rawUrl...",
                ),
            )
        }
        viewModelScope.launch {
            (localLlmEngine as? SwitchableLocalLlmEngine)?.selectRuntime(LocalEngineRuntimeKind.LLAMA_SERVER_HTTP)
            val loadRes = withContext(ioDispatcher) {
                localLlmEngine.loadModel(
                    LocalModelConfig(
                        modelId = ModelCatalog.OFFLINE_FIRST_QWEN3_4B_Q4KM.id,
                        modelPath = rawUrl,
                        preferredBackend = preferredBackend,
                        maxNumTokens = 4096,
                    ),
                )
            }
            loadRes.fold(
                onSuccess = {
                    _uiState.update { current ->
                        current.copy(
                            settings = current.settings.copy(
                                modelActionError = null,
                                modelActionNotice = "Connected to llama-server ($rawUrl). Ready for Offline-First testing.",
                            ),
                        )
                    }
                },
                onFailure = { err ->
                    _uiState.update { current ->
                        current.copy(
                            settings = current.settings.copy(
                                modelActionError = err.message ?: "Failed to reach llama-server at $rawUrl.",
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

    fun dismissBanner() {
        _uiState.update { it.copy(bannerMessage = null) }
    }

    fun dismissSnackbar() {
        _uiState.update { it.copy(snackbarMessage = null) }
    }

    fun startNewChat() {
        cancelActiveQuery()
        synchronized(queryStateLock) {
            autoSyncJob?.cancel()
            autoSyncJob = null
        }
        turnMemories.clear()
        autoSyncFailedTurnIds.clear()
        orchestrator.resetSessionState()
        _uiState.update {
            it.copy(
                turns = emptyList(),
                bannerMessage = null,
                sessionCacheTurnCount = orchestrator.sessionCacheTurnCount(),
            )
        }
        refreshQueuedOfflineDraftCount()
    }

    private fun refreshQueuedOfflineDraftCount() {
        val coordinator = offlineFirstCoordinator ?: return
        viewModelScope.launch {
            val count = withContext(ioDispatcher) {
                runCatching { coordinator.loadPersistedDrafts(limit = 50).size }.getOrDefault(0)
            }
            _uiState.update { it.copy(queuedOfflineDraftCount = count) }
        }
    }

    fun deleteTurn(turnId: String) {
        turnMemories.remove(turnId)
        autoSyncFailedTurnIds.remove(turnId)
        approvedAutoSyncTurnIds.remove(turnId)
        _uiState.update { current ->
            current.copy(turns = current.turns.filterNot { it.id == turnId })
        }
        offlineFirstCoordinator?.let { coordinator ->
            viewModelScope.launch(ioDispatcher) {
                runCatching { coordinator.deleteDraft(turnId) }
                refreshQueuedOfflineDraftCount()
            }
        }
    }

    fun retryTurn(turnId: String) {
        val target = _uiState.value.turns.firstOrNull { it.id == turnId } ?: return
        val prompt = target.prompt
        deleteTurn(turnId)
        submitPrompt(prompt)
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
        val effectiveSpec = if (spec.fileName.endsWith(".gguf", ignoreCase = true)) {
            val customUrl = _uiState.value.settings.ggufDownloadUrl.trim()
            val resolvedUrl = customUrl.ifBlank { spec.downloadUrl.trim() }
            if (resolvedUrl.isBlank()) {
                _uiState.update { current ->
                    current.copy(
                        settings = current.settings.copy(
                            modelActionError = "Paste a direct HTTPS or Hugging Face GGUF URL above before downloading ${spec.displayName}.",
                            modelActionNotice = null,
                        ),
                    )
                }
                return
            }
            spec.copy(downloadUrl = resolvedUrl)
        } else {
            spec
        }

        val job = viewModelScope.launch(start = CoroutineStart.LAZY) {
            val selfJob = coroutineContext[Job]
            try {
                downloadProgressMap[effectiveSpec.id] = DownloadProgress(
                    modelId = effectiveSpec.id,
                    bytesDownloaded = 0L,
                    totalBytes = effectiveSpec.expectedSizeBytes,
                    resumedFromBytes = 0L,
                )
                refreshCatalogModelsInternal()

                val result = withContext(ioDispatcher) {
                    modelManager.downloadModel(
                        spec = effectiveSpec,
                        authToken = hfToken,
                        onProgress = { progress ->
                            downloadProgressMap[effectiveSpec.id] = progress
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

            // Auto-select the matching runtime based on weight format so users never have to toggle runtimes manually.
            val targetRuntime = if (config.modelPath.endsWith(".gguf", ignoreCase = true)) {
                LocalEngineRuntimeKind.LLAMA_CPP_JNI
            } else {
                LocalEngineRuntimeKind.LITERT_LM
            }
            (localLlmEngine as? SwitchableLocalLlmEngine)?.let { switchable ->
                if (switchable.activeKind.value != targetRuntime) {
                    switchable.selectRuntime(targetRuntime)
                    settingsRepository.updateLocalEngineRuntime(targetRuntime)
                    _uiState.update { current ->
                        current.copy(settings = current.settings.copy(localEngineRuntime = targetRuntime))
                    }
                }
            }

            val loadStartNs = System.nanoTime()
            val loadResult = withContext(ioDispatcher) {
                localLlmEngine.loadModel(config)
            }
            val loadMs = ((System.nanoTime() - loadStartNs).coerceAtLeast(1L)) / 1_000_000.0
            loadResult.fold(
                onSuccess = {
                    val active = localLlmEngine.availability.value
                    val readyState = active as? EngineState.Ready
                    recordOfflineDiagnostic(
                        eventType = "model_load",
                        modelId = modelId,
                        runtimeId = readyState?.runtime ?: localLlmEngine.runtimeId,
                        requestedBackend = preferredBackend.name,
                        activeBackend = readyState?.activeBackend?.name,
                        fellBackFromGpu = readyState?.fellBackFromGpu,
                        fallbackReason = readyState?.fallbackReason,
                        loadMs = loadMs,
                    )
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
                    recordOfflineDiagnostic(
                        eventType = "model_load",
                        modelId = modelId,
                        runtimeId = localLlmEngine.runtimeId,
                        requestedBackend = preferredBackend.name,
                        loadMs = loadMs,
                        errorMessage = err.message ?: "Failed to load $modelId.",
                    )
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

    fun updateDiagnosticsGistToken(token: String) {
        val cleaned = token.trim()
        settingsRepository.updateDiagnosticsGistToken(cleaned)
        _uiState.update { current ->
            current.copy(
                settings = current.settings.copy(
                    diagnosticsGistToken = cleaned,
                    diagnosticsSyncStatus = DiagnosticsSyncUi.Idle,
                ),
            )
        }
    }

    fun readDiagnosticsJsonl(): String =
        runCatching { diagnosticsStore?.readJsonl().orEmpty() }.getOrDefault("")

    fun clearDiagnostics() {
        viewModelScope.launch {
            withContext(ioDispatcher) {
                runCatching { diagnosticsStore?.clear() }
            }
            _uiState.update { current ->
                current.copy(
                    settings = current.settings.copy(
                        diagnosticsEventCount = 0,
                        diagnosticsSyncStatus = DiagnosticsSyncUi.Idle,
                    ),
                )
            }
        }
    }

    fun syncDiagnosticsToGist(userInitiated: Boolean = true) {
        val store = diagnosticsStore ?: return
        val uploader = diagnosticsUploader ?: return
        if (!diagnosticsSyncInFlight.compareAndSet(false, true)) return

        if (userInitiated) {
            _uiState.update { current ->
                current.copy(
                    settings = current.settings.copy(diagnosticsSyncStatus = DiagnosticsSyncUi.Syncing),
                )
            }
        }
        viewModelScope.launch {
            try {
                val jsonl = withContext(ioDispatcher) { store.readJsonl() }
                if (jsonl.isBlank()) {
                    if (userInitiated) {
                        _uiState.update { current ->
                            current.copy(
                                settings = current.settings.copy(
                                    diagnosticsSyncStatus = DiagnosticsSyncUi.Error("No diagnostic events recorded yet."),
                                ),
                            )
                        }
                    }
                    return@launch
                }
                val existingId = settingsRepository.currentSettings().diagnosticsGistId.takeIf { it.isNotBlank() }
                val res = withContext(ioDispatcher) {
                    uploader.uploadJsonl(jsonlContent = jsonl, existingRemoteId = existingId)
                }
                res.fold(
                    onSuccess = { receipt ->
                        settingsRepository.updateDiagnosticsGistMeta(receipt.remoteId, receipt.remoteUrl)
                        _uiState.update { current ->
                            current.copy(
                                settings = current.settings.copy(
                                    diagnosticsGistUrl = receipt.remoteUrl,
                                    diagnosticsSyncStatus = DiagnosticsSyncUi.Synced(
                                        gistUrl = receipt.remoteUrl,
                                        uploadedLines = receipt.uploadedLines,
                                    ),
                                ),
                            )
                        }
                    },
                    onFailure = { err ->
                        if (userInitiated) {
                            _uiState.update { current ->
                                current.copy(
                                    settings = current.settings.copy(
                                        diagnosticsSyncStatus = DiagnosticsSyncUi.Error(
                                            err.message ?: "Diagnostics upload failed.",
                                        ),
                                    ),
                                )
                            }
                        }
                    },
                )
            } finally {
                diagnosticsSyncInFlight.set(false)
            }
        }
    }

    private val diagnosticsSyncInFlight = AtomicBoolean(false)

    private fun recordOfflineDiagnostic(
        eventType: String,
        modelId: String? = null,
        runtimeId: String? = null,
        requestedBackend: String? = null,
        activeBackend: String? = null,
        fellBackFromGpu: Boolean? = null,
        fallbackReason: String? = null,
        loadMs: Double? = null,
        ttftMs: Double? = null,
        totalMs: Double? = null,
        tokens: Int? = null,
        tokPerSec: Double? = null,
        checkCount: Int? = null,
        blockedCheckCount: Int? = null,
        reconcileStatus: String? = null,
        calibratedUncertainty: Double? = null,
        errorMessage: String? = null,
    ) {
        val store = diagnosticsStore ?: return
        val hud = _uiState.value.telemetryHud
        val ready = localLlmEngine.availability.value as? EngineState.Ready
        val deviceLabel = listOfNotNull(
            Build.MANUFACTURER?.takeIf { it.isNotBlank() },
            Build.MODEL?.takeIf { it.isNotBlank() },
        ).joinToString(" ").ifBlank { "Android" }

        val event = OfflineFirstDiagnosticEvent(
            eventType = eventType,
            deviceModel = deviceLabel,
            androidSdk = Build.VERSION.SDK_INT,
            modelId = modelId ?: ready?.modelId,
            runtimeId = runtimeId ?: ready?.runtime ?: localLlmEngine.runtimeId,
            requestedBackend = requestedBackend,
            activeBackend = activeBackend ?: ready?.activeBackend?.name,
            fellBackFromGpu = fellBackFromGpu ?: ready?.fellBackFromGpu,
            fallbackReason = fallbackReason ?: ready?.fallbackReason,
            loadMs = loadMs,
            ttftMs = ttftMs,
            totalMs = totalMs,
            tokens = tokens,
            tokPerSec = tokPerSec,
            checkCount = checkCount,
            blockedCheckCount = blockedCheckCount,
            reconcileStatus = reconcileStatus,
            calibratedUncertainty = calibratedUncertainty,
            availMemMb = hud.availMemMb.takeIf { it > 0 },
            thermalStatus = hud.thermalStatus.wireValue,
            batteryPct = hud.batteryPct.takeIf { it > 0 },
            isOnline = hud.isOnline,
            errorMessage = errorMessage?.take(240),
        )
        viewModelScope.launch {
            val count = withContext(ioDispatcher) {
                runCatching { store.record(event) }.getOrDefault(0)
            }
            _uiState.update { current ->
                current.copy(
                    settings = current.settings.copy(diagnosticsEventCount = count),
                )
            }
            val token = settingsRepository.currentSettings().diagnosticsGistToken
            if (token.isNotBlank() && _uiState.value.telemetryHud.isOnline) {
                syncDiagnosticsToGist(userInitiated = false)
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
        val nowOnline = effective.network.isConnected
        val prevOnline = wasOnlineForAutoSync.getAndSet(nowOnline)
        if (nowOnline && !prevOnline) {
            autoSyncFailedTurnIds.clear()
        }
        if (nowOnline && isLoaded) {
            scheduleAutoReconcilePendingDrafts()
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

        val specsToDisplay = ModelCatalog.GGUF_MODELS + ModelCatalog.ALL

        val items = withContext(ioDispatcher) {
            val installedMap = runCatching { modelManager.listInstalledModels() }
                .getOrDefault(emptyList())
                .associateBy { it.modelId }
            specsToDisplay.map { spec ->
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

    private fun hydratePersistedOfflineDrafts() {
        val coordinator = offlineFirstCoordinator ?: return
        viewModelScope.launch {
            val persisted = withContext(ioDispatcher) {
                runCatching { coordinator.loadPersistedDrafts(limit = 20) }.getOrDefault(emptyList())
            }
            if (persisted.isEmpty()) return@launch
            val privacyMode = _uiState.value.privacyMode
            val restoredTurns = persisted.map { snapshot ->
                mapOfflineSnapshotToTurnUi(
                    snapshot = snapshot,
                    privacyMode = privacyMode,
                    expandDiffByDefault = false,
                )
            }
            _uiState.update { current ->
                val existingIds = current.turns.map { it.id }.toSet()
                val newTurns = restoredTurns.filter { it.id !in existingIds }
                current.copy(
                    turns = if (newTurns.isEmpty()) current.turns else newTurns + current.turns,
                    queuedOfflineDraftCount = persisted.size,
                )
            }
            scheduleAutoReconcilePendingDrafts()
        }
    }

    private suspend fun runOfflineFirstDraft(
        turnId: String,
        rawPrompt: String,
        privacyMode: PrivacyMode,
        activeCtx: ActiveQueryContext,
    ) {
        val coordinator = offlineFirstCoordinator ?: return
        val beforeContext = runCatching { deviceContextProvider() }.getOrNull()
        val pssBefore = beforeContext?.memory?.processPssMb
        val result = withContext(ioDispatcher) {
            coordinator.draftOffline(
                turnId = turnId,
                userPrompt = rawPrompt,
                onStage = { stage ->
                    if (!activeCtx.cancelHandled.get()) {
                        _uiState.update { current ->
                            current.copy(
                                turns = current.turns.map { t ->
                                    if (t.id == turnId) t.copy(streamingStage = stage) else t
                                },
                            )
                        }
                    }
                },
                onPartialDraft = { partialMarkdown ->
                    if (!activeCtx.cancelHandled.get()) {
                        _uiState.update { current ->
                            current.copy(
                                turns = current.turns.map { t ->
                                    if (t.id == turnId) t.copy(answer = partialMarkdown) else t
                                },
                            )
                        }
                    }
                },
            )
        }
        if (activeCtx.cancelHandled.get()) return
        result.fold(
            onSuccess = { snapshot ->
                recordOfflineDiagnostic(
                    eventType = "draft_turn",
                    modelId = snapshot.record.modelId,
                    runtimeId = snapshot.record.runtimeId,
                    ttftMs = snapshot.ttftMs,
                    totalMs = snapshot.record.draftLatencyMs,
                    tokens = snapshot.tokenCount,
                    tokPerSec = snapshot.decodeTokensPerSec,
                    checkCount = snapshot.record.checks.size,
                    blockedCheckCount = snapshot.record.checks.count { !it.allowedByPrivacyGate },
                    calibratedUncertainty = snapshot.record.calibratedProbability,
                )
                runCatching {
                    val afterContext = deviceContextProvider()
                    val pssAfter = afterContext.memory.processPssMb
                    val pssDelta = if (pssBefore != null && pssAfter != null) pssAfter - pssBefore else null
                    val blockedChecks = snapshot.record.checks.filter { !it.allowedByPrivacyGate }
                    val record = com.hybridai.router.telemetry.TelemetrySessionRecord(
                        sessionId = sessionId,
                        turnId = turnId,
                        timestampUtc = com.hybridai.router.telemetry.TelemetrySessionRecord.formatUtcIso8601(),
                        promptSha256 = com.hybridai.router.telemetry.TelemetrySessionRecord.sha256Hex(rawPrompt),
                        promptCharLength = rawPrompt.codePointCount(0, rawPrompt.length),
                        estimatedInputTokens = (rawPrompt.length / 4).coerceAtLeast(1),
                        privacyMode = privacyMode.wireValue,
                        piiDetected = blockedChecks.isNotEmpty(),
                        piiCategories = blockedChecks.flatMap { it.blockReasons }.distinct(),
                        routeTarget = "LOCAL",
                        executionPath = "OFFLINE_FIRST_DRAFT",
                        primaryReason = snapshot.record.status.wireValue.uppercase(),
                        reasonCodes = listOf(snapshot.record.calibratorAction.uppercase()),
                        policyLevelTriggered = "OFFLINE_FIRST",
                        pCloud = snapshot.record.calibratedProbability,
                        predictedClass = snapshot.record.status.wireValue,
                        modelId = snapshot.record.modelId,
                        backend = snapshot.record.runtimeId,
                        routerLatencyMs = snapshot.record.calibratorLatencyMs,
                        ttftMs = snapshot.ttftMs,
                        totalLatencyMs = snapshot.record.draftLatencyMs ?: 0.0,
                        localAttemptMs = snapshot.record.draftLatencyMs,
                        tokensGenerated = snapshot.tokenCount ?: 0,
                        decodeTokensPerSec = snapshot.decodeTokensPerSec,
                        memoryPssBeforeMb = pssBefore,
                        memoryPssAfterMb = pssAfter,
                        memoryPssDeltaMb = pssDelta,
                        estimatedCostUsd = 0.0,
                        actualCostUsd = 0.0,
                        deviceContext = afterContext,
                        routingStrategy = RoutingStrategy.OFFLINE_FIRST_RECONCILE.wireValue,
                        calibratedUncertainty = snapshot.record.calibratedProbability,
                    )
                    withContext(ioDispatcher) {
                        telemetryExporter.append(record)
                    }
                }
                val turnUi = mapOfflineSnapshotToTurnUi(
                    snapshot = snapshot,
                    privacyMode = privacyMode,
                    expandDiffByDefault = false,
                )
                _uiState.update { current ->
                    current.copy(
                        turns = current.turns.map { t -> if (t.id == turnId) turnUi else t },
                    )
                }
                refreshQueuedOfflineDraftCount()
            },
            onFailure = { err ->
                recordOfflineDiagnostic(
                    eventType = "draft_turn",
                    errorMessage = err.message ?: "Offline-first draft failed.",
                )
                finalizeUnexpectedTurnError(
                    turnId = turnId,
                    message = err.message ?: "Offline-First draft failed.",
                )
            },
        )
    }

    private fun mapOfflineSnapshotToTurnUi(
        snapshot: OfflineFirstTurnResult,
        privacyMode: PrivacyMode,
        expandDiffByDefault: Boolean,
    ): ChatTurnUi {
        val rec = snapshot.record
        val badge = when (rec.status) {
            OfflineDraftStatus.LOCAL_COMPLETE -> RoutingBadgeKind.LOCAL
            OfflineDraftStatus.LOCAL_UNVERIFIED -> RoutingBadgeKind.LOCAL_UNVERIFIED
            OfflineDraftStatus.DRAFT_NEEDS_CHECK -> RoutingBadgeKind.OFFLINE_DRAFT
            OfflineDraftStatus.RECONCILED_SLOTS -> RoutingBadgeKind.RECONCILED_SLOTS
            OfflineDraftStatus.RECONCILED_PREMISE_FLIP -> RoutingBadgeKind.RECONCILED_PREMISE_FLIP
        }
        val answerText = rec.reconciliation?.updatedMarkdown ?: rec.draft.draftMarkdown
        val citations = rec.checks
            .flatMap { it.evidence }
            .filter { it.sourceUrl.isNotBlank() }
            .distinctBy { it.sourceUrl }
            .mapIndexed { idx, ev ->
                val domain = runCatching { java.net.URI(ev.sourceUrl).host.orEmpty() }.getOrDefault("")
                CitationUi(
                    index = idx + 1,
                    title = ev.title.ifBlank { ev.query },
                    url = ev.sourceUrl,
                    domain = domain,
                    snippet = ev.snippet,
                    fetched = true,
                )
            }
        val checkUis = rec.checks.map { c ->
            OfflineCheckUi(
                id = c.id,
                query = c.query,
                checkType = c.checkType,
                invalidationScope = c.invalidationScope,
                allowedByPrivacyGate = c.allowedByPrivacyGate,
                blockReasons = c.blockReasons,
                status = c.status,
                evidenceSummary = c.evidence.firstOrNull()?.snippet?.take(140),
            )
        }
        val diffUis = snapshot.diffLines.map { d ->
            val prefix = when (d.kind) {
                DiffLineKind.REMOVED -> "-"
                DiffLineKind.ADDED -> "+"
                DiffLineKind.UNCHANGED -> " "
            }
            OfflineDiffLineUi(prefix = prefix, text = d.text)
        }
        val changeSummary = rec.reconciliation?.changes
            ?.takeIf { it.isNotEmpty() }
            ?.joinToString(" · ") { "${it.checkId} (${it.outcome}): ${it.summary}" }
        val premiseInvalidated = rec.reconciliation?.status == "rewritten_premise_changed" ||
            rec.reconciliation?.changes?.any { it.outcome == "premise_invalidated" } == true
        val awaitingApproval = _uiState.value.settings.reviewChecksBeforeSend &&
            rec.reconciliation == null &&
            rec.turnId !in approvedAutoSyncTurnIds &&
            rec.checks.any { it.allowedByPrivacyGate && it.status == "pending" }
        val offlineUi = OfflineFirstTurnUi(
            answerGrounding = rec.draft.answerGrounding,
            calibratedProbability = rec.calibratedProbability,
            calibratorAction = rec.calibratorAction,
            calibratorLatencyMs = rec.calibratorLatencyMs,
            checks = checkUis,
            isReconciled = rec.reconciliation != null,
            isLocalUnverified = rec.status == OfflineDraftStatus.LOCAL_UNVERIFIED,
            reconciliationMode = rec.reconciliation?.status,
            premiseInvalidated = premiseInvalidated,
            changeSummary = changeSummary,
            originalDraftMarkdown = rec.draft.draftMarkdown,
            diffLines = diffUis,
            isDiffExpanded = expandDiffByDefault && diffUis.isNotEmpty(),
            isSyncing = false,
            createdAtMs = rec.createdAtMs,
            isAwaitingApproval = awaitingApproval,
        )
        val rationale = RationaleUi(
            primaryReason = rec.reconciliation?.status ?: rec.draft.answerGrounding,
            explanation = changeSummary
                ?: "Offline-First v1.2 draft generated locally (${rec.checks.size} check(s), " +
                "calibrated p_needs_check=${String.format(java.util.Locale.ROOT, "%.3f", rec.calibratedProbability)}).",
            policyLevel = "OFFLINE_FIRST_V12",
            routerMs = rec.calibratorLatencyMs,
            totalMs = rec.reconcileLatencyMs ?: rec.draftLatencyMs,
            localAttemptMs = rec.draftLatencyMs,
            estimatedCostUsd = 0.0,
            actualCostUsd = 0.0,
            modelId = rec.modelId,
            backend = rec.runtimeId,
            routingStrategyLabel = RoutingStrategy.OFFLINE_FIRST_RECONCILE.displayLabel,
        )
        return ChatTurnUi(
            id = rec.turnId,
            prompt = rec.userPrompt,
            answer = answerText,
            streamingStage = null,
            badge = badge,
            routeTarget = RoutingTarget.LOCAL,
            rationale = rationale,
            citations = citations,
            canDeepenInCloud = false,
            isStreaming = false,
            warnings = snapshot.warnings,
            privacyModeUsed = privacyMode,
            offlineFirst = offlineUi,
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
                offlineFirstCoordinator = container.offlineFirstCoordinator,
                networkStateFlow = container.deviceContextCollector.networkState,
                diagnosticsStore = container.offlineFirstDiagnosticsStore,
                diagnosticsUploader = container.diagnosticsUploader,
            ) as T
        }
    }

    companion object {
        const val DEFAULT_TELEMETRY_POLL_INTERVAL_MS: Long = 3_000L
    }
}
