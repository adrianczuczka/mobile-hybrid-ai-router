package com.hybridai.router.app.orchestrator

import com.hybridai.router.app.network.CitationDto
import com.hybridai.router.app.network.CloudApiError
import com.hybridai.router.app.network.CloudApiException
import com.hybridai.router.app.network.CloudErrorCodes
import com.hybridai.router.app.network.CloudResearchGateway
import com.hybridai.router.app.network.CloudStreamEvent
import com.hybridai.router.app.network.ResearchRequestDto
import com.hybridai.router.app.network.RouteContextDto
import com.hybridai.router.app.network.RouteSourceDto
import com.hybridai.router.core.CascadeDecision
import com.hybridai.router.core.CloudExecutionMode
import com.hybridai.router.core.DeviceContext
import com.hybridai.router.core.HybridRouterEngine
import com.hybridai.router.core.PiiCategory
import com.hybridai.router.core.PolicyLevel
import com.hybridai.router.core.PrefixCascadeAction
import com.hybridai.router.core.PrefixCascadeUpdate
import com.hybridai.router.core.PrivacyMode
import com.hybridai.router.core.ReasonCode
import com.hybridai.router.core.RouteDecision
import com.hybridai.router.core.RoutingTarget
import com.hybridai.router.core.StreamingCascadeMonitor
import com.hybridai.router.core.StreamingCascadeSignal
import com.hybridai.router.ondevice.EngineState
import com.hybridai.router.ondevice.LocalLlmEngine
import com.hybridai.router.ondevice.LocalStreamEvent
import com.hybridai.router.telemetry.InferenceMetrics
import com.hybridai.router.telemetry.InferenceMetricsTracker
import com.hybridai.router.telemetry.MonotonicClock
import com.hybridai.router.telemetry.SystemMonotonicClock
import com.hybridai.router.telemetry.TelemetryExporter
import com.hybridai.router.telemetry.TelemetrySessionRecord
import com.hybridai.router.telemetry.TurnMetricsHandle
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import java.util.UUID

/**
 * End-to-end hybrid on-device + cloud query orchestrator.
 *
 * Strictly depends on the [LocalLlmEngine] abstraction seam and coordinates:
 * 1. Live [DeviceContext] collection + optional non-mutating [DemoTelemetryOverride]
 * 2. On-device 7-level routing via [HybridRouterEngine]
 * 3. Hard privacy guarantees (`F13`) and offline/captive-portal safety (`F10`)
 * 4. Streaming local inference, single-hop L7 cascading (`F7`), cloud SSE with safe local fallback (`F1`),
 *    and explicit user "Deepen in Cloud" (`F8`)
 * 5. Zero-PII JSONL telemetry export (`F19`) on [ioDispatcher]
 */
class HybridQueryOrchestrator(
    private val routerEngineProvider: suspend () -> HybridRouterEngine,
    private val deviceContextProvider: () -> DeviceContext,
    private val localLlmEngine: LocalLlmEngine,
    private val cloudClient: CloudResearchGateway,
    private val metricsTracker: InferenceMetricsTracker,
    private val telemetryExporter: TelemetryExporter,
    private val sessionId: String,
    private val clock: MonotonicClock = SystemMonotonicClock,
    private val defaultDispatcher: CoroutineDispatcher = Dispatchers.Default,
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
) {

    constructor(
        routerEngine: HybridRouterEngine,
        deviceContextProvider: () -> DeviceContext,
        localLlmEngine: LocalLlmEngine,
        cloudClient: CloudResearchGateway,
        metricsTracker: InferenceMetricsTracker,
        telemetryExporter: TelemetryExporter,
        sessionId: String,
        clock: MonotonicClock = SystemMonotonicClock,
        defaultDispatcher: CoroutineDispatcher = Dispatchers.Default,
        ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
    ) : this(
        routerEngineProvider = { routerEngine },
        deviceContextProvider = deviceContextProvider,
        localLlmEngine = localLlmEngine,
        cloudClient = cloudClient,
        metricsTracker = metricsTracker,
        telemetryExporter = telemetryExporter,
        sessionId = sessionId,
        clock = clock,
        defaultDispatcher = defaultDispatcher,
        ioDispatcher = ioDispatcher,
    )

    suspend fun executeQuery(
        rawPrompt: String,
        privacyMode: PrivacyMode = PrivacyMode.STRICT_LOCAL,
        enableCascade: Boolean = true,
        demoOverride: DemoTelemetryOverride = DemoTelemetryOverride.LIVE,
        turnId: String = newTurnId(),
        maxSources: Int = DEFAULT_MAX_SOURCES,
        searchDepth: String = DEFAULT_SEARCH_DEPTH,
        onUpdate: (QueryExecutionUpdate) -> Unit = {},
    ): QueryExecutionUpdate {
        val routerEngine = routerEngineProvider()
        val effectiveContext = withContext(ioDispatcher) {
            demoOverride.applyTo(deviceContextProvider())
        }

        val turnMetrics = withContext(defaultDispatcher) {
            metricsTracker.startTurn()
        }
        val decision = withContext(defaultDispatcher) {
            routerEngine.route(
                query = rawPrompt,
                privacyMode = privacyMode,
                deviceContext = effectiveContext,
                enableCascade = enableCascade,
                requestId = turnId,
            )
        }
        val measuredRouterMs = turnMetrics.markRoutingComplete()
        if (measuredRouterMs <= 0.0 && decision.routerLatencyMs > 0.0) {
            turnMetrics.recordRouterLatencyMs(decision.routerLatencyMs)
        }

        val initialStage = when (decision.target) {
            RoutingTarget.LOCAL, RoutingTarget.LOCAL_THEN_CASCADE -> "Generating on-device..."
            RoutingTarget.CLOUD -> "Connecting to cloud research agent..."
            else -> null
        }
        onUpdate(
            QueryExecutionUpdate(
                turnId = turnId,
                phase = TurnPhase.ROUTED,
                decision = decision,
                deviceContext = effectiveContext,
                streamingStage = initialStage,
                warnings = decision.warnings,
                isStreaming = initialStage != null,
            ),
        )

        return when (decision.target) {
            RoutingTarget.REJECTED_INVALID_INPUT,
            RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL,
            RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL,
            -> handleTerminalGuard(
                turnId = turnId,
                rawPrompt = rawPrompt,
                decision = decision,
                effectiveContext = effectiveContext,
                turnMetrics = turnMetrics,
                isSimulated = demoOverride.isSimulated,
                onUpdate = onUpdate,
            )

            RoutingTarget.LOCAL -> runLocalOnly(
                turnId = turnId,
                rawPrompt = rawPrompt,
                decision = decision,
                effectiveContext = effectiveContext,
                turnMetrics = turnMetrics,
                isSimulated = demoOverride.isSimulated,
                onUpdate = onUpdate,
            )

            RoutingTarget.CLOUD -> runCloudWithSafeLocalFallback(
                turnId = turnId,
                rawPrompt = rawPrompt,
                routerEngine = routerEngine,
                decision = decision,
                effectiveContext = effectiveContext,
                demoOverride = demoOverride,
                turnMetrics = turnMetrics,
                maxSources = maxSources,
                searchDepth = searchDepth,
                onUpdate = onUpdate,
            )

            RoutingTarget.LOCAL_THEN_CASCADE -> runLocalThenCascade(
                turnId = turnId,
                rawPrompt = rawPrompt,
                routerEngine = routerEngine,
                decision = decision,
                effectiveContext = effectiveContext,
                demoOverride = demoOverride,
                turnMetrics = turnMetrics,
                maxSources = maxSources,
                searchDepth = searchDepth,
                onUpdate = onUpdate,
            )
        }
    }

    suspend fun deepenInCloud(
        turnId: String,
        rawPrompt: String,
        originalDecision: RouteDecision,
        previousLocalAnswer: String,
        previousLocalLatencyMs: Double?,
        currentPrivacyMode: PrivacyMode,
        demoOverride: DemoTelemetryOverride = DemoTelemetryOverride.LIVE,
        maxSources: Int = DEFAULT_MAX_SOURCES,
        searchDepth: String = DEFAULT_SEARCH_DEPTH,
        previousExecutionPath: ExecutionPath = ExecutionPath.LOCAL,
        previousMetrics: InferenceMetrics? = null,
        previousModelId: String? = null,
        previousBackend: String? = null,
        previousLocalTtftMs: Double? = null,
        onUpdate: (QueryExecutionUpdate) -> Unit = {},
    ): QueryExecutionUpdate {
        val routerEngine = routerEngineProvider()
        val freshContext = withContext(ioDispatcher) {
            demoOverride.applyTo(deviceContextProvider())
        }

        // L3 Offline & Captive Portal check before touching the network.
        if (!freshContext.network.isConnected || !freshContext.network.isValidated) {
            val notice = "Cannot deepen in cloud: device is offline or behind an unvalidated captive portal."
            val blocked = buildPreservedDeepenUpdate(
                turnId = turnId,
                originalDecision = originalDecision,
                freshContext = freshContext,
                previousExecutionPath = previousExecutionPath,
                previousLocalAnswer = previousLocalAnswer,
                previousLocalLatencyMs = previousLocalLatencyMs,
                previousMetrics = previousMetrics,
                previousModelId = previousModelId,
                previousBackend = previousBackend,
                previousLocalTtftMs = previousLocalTtftMs,
                notice = notice,
                cloudLatencyMs = null,
                cloudError = null,
            )
            onUpdate(blocked)
            return blocked
        }

        // L2 Privacy / PII re-evaluation under the user's current privacy mode.
        val piiScan = withContext(defaultDispatcher) { routerEngine.scanPii(rawPrompt) }
        val hasTriggerPii = if (routerEngine.policyDefaults.privacy.pinOnHighRiskOnly) {
            piiScan.hasHighRisk
        } else {
            piiScan.hasPii
        }

        if (currentPrivacyMode == PrivacyMode.STRICT_LOCAL && hasTriggerPii) {
            val cats = piiScan.categoriesDetected.joinToString(", ") { it.wireValue }
            val notice = "Deepen in Cloud blocked under Strict Local privacy mode ($cats detected). " +
                "Switch to Redact-then-Cloud to send a redacted query."
            val blocked = buildPreservedDeepenUpdate(
                turnId = turnId,
                originalDecision = originalDecision,
                freshContext = freshContext,
                previousExecutionPath = previousExecutionPath,
                previousLocalAnswer = previousLocalAnswer,
                previousLocalLatencyMs = previousLocalLatencyMs,
                previousMetrics = previousMetrics,
                previousModelId = previousModelId,
                previousBackend = previousBackend,
                previousLocalTtftMs = previousLocalTtftMs,
                notice = notice,
                cloudLatencyMs = null,
                cloudError = null,
            )
            onUpdate(blocked)
            return blocked
        }

        val piiRedacted: Boolean
        val outboundQuery: String
        val redactedCategories: List<PiiCategory>
        if (piiScan.hasPii && currentPrivacyMode != PrivacyMode.ALLOW_CLOUD) {
            val redacted = piiScan.redactedPrompt.takeIf { it.isNotBlank() }
                ?: originalDecision.sanitizedQuery?.takeIf { it.isNotBlank() }
            if (redacted == null) {
                val notice = "Deepen in Cloud blocked: unable to produce a safely redacted prompt."
                val blocked = buildPreservedDeepenUpdate(
                    turnId = turnId,
                    originalDecision = originalDecision,
                    freshContext = freshContext,
                    previousExecutionPath = previousExecutionPath,
                    previousLocalAnswer = previousLocalAnswer,
                    previousLocalLatencyMs = previousLocalLatencyMs,
                    previousMetrics = previousMetrics,
                    previousModelId = previousModelId,
                    previousBackend = previousBackend,
                    previousLocalTtftMs = previousLocalTtftMs,
                    notice = notice,
                    cloudLatencyMs = null,
                    cloudError = null,
                )
                onUpdate(blocked)
                return blocked
            }
            piiRedacted = true
            outboundQuery = redacted
            redactedCategories = piiScan.categoriesDetected
        } else {
            piiRedacted = false
            outboundQuery = rawPrompt
            redactedCategories = emptyList()
        }

        val extraWarnings = buildList {
            if (currentPrivacyMode == PrivacyMode.ALLOW_CLOUD && hasTriggerPii) {
                add(ReasonCode.PII_SENT_BY_USER_OPT_IN.wireValue)
            } else if (piiRedacted) {
                add(ReasonCode.PRIVACY_PII_REDACTED.wireValue)
            }
        }

        val deepenedDecision = originalDecision.copy(
            target = RoutingTarget.CLOUD,
            privacyMode = currentPrivacyMode,
            primaryReason = ReasonCode.USER_DEEPENED,
            reasonCodes = (listOf(ReasonCode.USER_DEEPENED) + originalDecision.reasonCodes).distinct(),
            warnings = (originalDecision.warnings + extraWarnings).distinct(),
            cloudAllowed = true,
            outboundQuery = outboundQuery,
            sanitizedQuery = if (piiRedacted) outboundQuery else originalDecision.sanitizedQuery,
            piiScan = piiScan,
        )

        val turnMetrics = withContext(defaultDispatcher) { metricsTracker.startTurn() }
        turnMetrics.recordRouterLatencyMs(originalDecision.routerLatencyMs)

        onUpdate(
            QueryExecutionUpdate(
                turnId = turnId,
                phase = TurnPhase.STREAMING_CLOUD,
                decision = deepenedDecision,
                deviceContext = freshContext,
                executionPath = ExecutionPath.USER_DEEPENED,
                answer = previousLocalAnswer,
                streamingStage = "Deepening answer with cloud web research...",
                localAttemptMs = previousLocalLatencyMs,
                userDeepened = true,
                canDeepenInCloud = false,
                isStreaming = true,
                warnings = deepenedDecision.warnings,
            ),
        )

        val deepenCloudMode = routerEngine.recommendCloudExecutionMode(
            decision = deepenedDecision,
            isUserDeepen = true,
        )
        val request = ResearchRequestDto(
            requestId = "${turnId}_deepen",
            query = outboundQuery,
            privacyMode = currentPrivacyMode,
            piiRedacted = piiRedacted,
            redactedCategories = redactedCategories,
            maxSources = maxSources,
            searchDepth = searchDepth,
            enableWebSearch = deepenCloudMode == CloudExecutionMode.CLOUD_WEB_RESEARCH,
            deviceContext = freshContext,
            routeContext = RouteContextDto(
                pCloud = originalDecision.mlPrediction?.pCloud,
                routeSource = RouteSourceDto.USER_DEEPENED,
                cascadeReason = ReasonCode.USER_DEEPENED.wireValue,
            ),
        )

        val streamOutcome = collectCloudStream(
            turnId = turnId,
            decision = deepenedDecision,
            deviceContext = freshContext,
            request = request,
            executionPathHint = ExecutionPath.USER_DEEPENED,
            localAttemptMs = previousLocalLatencyMs,
            cascadeTriggered = false,
            userDeepened = true,
            initialAnswer = previousLocalAnswer,
            onUpdate = onUpdate,
        )

        val done = streamOutcome.doneEvent
        if (done != null) {
            val rawMetrics = withContext(defaultDispatcher) { turnMetrics.finish() }
            val metrics = reconcileCloudMetrics(
                turnMetricsBase = rawMetrics,
                stageMetrics = streamOutcome.stageMetrics,
                done = done,
                extraLatencyMs = 0.0,
            )
            val result = QueryExecutionUpdate(
                turnId = turnId,
                phase = TurnPhase.COMPLETED,
                decision = deepenedDecision,
                deviceContext = freshContext,
                executionPath = ExecutionPath.USER_DEEPENED,
                answer = done.response.answer,
                citations = done.response.citations,
                subQueries = done.response.subQueries,
                searchStatus = done.response.searchStatus,
                usage = done.response.usage,
                timing = done.response.timing,
                citationCoverageRatio = done.response.citationCoverageRatio,
                metrics = metrics,
                localAttemptMs = previousLocalLatencyMs,
                cloudLatencyMs = done.clientTotalMs,
                cloudTtftMs = done.clientTtftMs,
                actualCostUsd = done.response.usage.totalCostUsd,
                modelId = done.response.provider.llmModel,
                backend = CLOUD_BACKEND_LABEL,
                cascadeTriggered = false,
                userDeepened = true,
                canDeepenInCloud = false,
                isStreaming = false,
                warnings = deepenedDecision.warnings,
            )
            appendTelemetryRecord(
                turnId = "${turnId}_deepen",
                rawPrompt = rawPrompt,
                decision = deepenedDecision,
                deviceContext = freshContext,
                metrics = metrics,
                executionPath = ExecutionPath.USER_DEEPENED,
                modelId = done.response.provider.llmModel,
                backend = CLOUD_BACKEND_LABEL,
                cascadeTriggered = false,
                userDeepened = true,
                localAttemptMs = previousLocalLatencyMs,
                cloudLatencyMs = done.clientTotalMs,
                actualCostUsd = done.response.usage.totalCostUsd,
                isSimulated = demoOverride.isSimulated,
            )
            onUpdate(result)
            return result
        }

        val err = streamOutcome.errorEvent
        val warnMsg = if (err != null) {
            "Deepen in Cloud failed (${err.error.code}: ${err.error.message}). Keeping on-device answer."
        } else {
            "Deepen in Cloud did not complete. Keeping on-device answer."
        }
        val preserved = buildPreservedDeepenUpdate(
            turnId = turnId,
            originalDecision = originalDecision,
            freshContext = freshContext,
            previousExecutionPath = previousExecutionPath,
            previousLocalAnswer = previousLocalAnswer,
            previousLocalLatencyMs = previousLocalLatencyMs,
            previousMetrics = previousMetrics,
            previousModelId = previousModelId,
            previousBackend = previousBackend,
            previousLocalTtftMs = previousLocalTtftMs,
            notice = warnMsg,
            cloudLatencyMs = err?.clientTotalMs,
            cloudError = err?.error,
        )
        onUpdate(preserved)
        return preserved
    }

    private fun buildPreservedDeepenUpdate(
        turnId: String,
        originalDecision: RouteDecision,
        freshContext: DeviceContext,
        previousExecutionPath: ExecutionPath,
        previousLocalAnswer: String,
        previousLocalLatencyMs: Double?,
        previousMetrics: InferenceMetrics?,
        previousModelId: String?,
        previousBackend: String?,
        previousLocalTtftMs: Double?,
        notice: String,
        cloudLatencyMs: Double?,
        cloudError: CloudApiError?,
    ): QueryExecutionUpdate = QueryExecutionUpdate(
        turnId = turnId,
        phase = TurnPhase.COMPLETED,
        decision = originalDecision,
        deviceContext = freshContext,
        executionPath = previousExecutionPath,
        answer = previousLocalAnswer,
        metrics = previousMetrics,
        localAttemptMs = previousLocalLatencyMs,
        cloudLatencyMs = cloudLatencyMs,
        localTtftMs = previousLocalTtftMs ?: previousMetrics?.ttftMs,
        actualCostUsd = 0.0,
        modelId = previousModelId,
        backend = previousBackend,
        cascadeTriggered = previousExecutionPath == ExecutionPath.LOCAL_FALLBACK &&
            originalDecision.target == RoutingTarget.LOCAL_THEN_CASCADE,
        canDeepenInCloud = true,
        isStreaming = false,
        warnings = (originalDecision.warnings + notice).distinct(),
        errorMessage = notice,
        cloudError = cloudError,
    )

    private suspend fun handleTerminalGuard(
        turnId: String,
        rawPrompt: String,
        decision: RouteDecision,
        effectiveContext: DeviceContext,
        turnMetrics: TurnMetricsHandle,
        isSimulated: Boolean,
        onUpdate: (QueryExecutionUpdate) -> Unit,
    ): QueryExecutionUpdate {
        val metrics = withContext(defaultDispatcher) { turnMetrics.finish() }
        val (path, message) = when (decision.target) {
            RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL -> {
                val cats = decision.piiScan.categoriesDetected.joinToString(", ") { it.wireValue }
                ExecutionPath.BLOCKED_PRIVACY_NO_LOCAL to
                    "Blocked by Strict Local privacy guard ($cats detected) with no loaded local model. " +
                    "Load an on-device model or switch to Redact-then-Cloud."
            }

            RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL -> {
                ExecutionPath.UNAVAILABLE_OFFLINE_NO_LOCAL to
                    "Unavailable offline: no validated network connection and no local model is loaded. " +
                    "Reconnect to the network or load an on-device model."
            }

            else -> {
                ExecutionPath.REJECTED_INVALID_INPUT to
                    decision.explanation.ifBlank { "Prompt must not be empty." }
            }
        }

        val update = QueryExecutionUpdate(
            turnId = turnId,
            phase = TurnPhase.COMPLETED,
            decision = decision,
            deviceContext = effectiveContext,
            executionPath = path,
            metrics = metrics,
            actualCostUsd = 0.0,
            canDeepenInCloud = false,
            isStreaming = false,
            warnings = decision.warnings,
            errorMessage = message,
        )
        appendTelemetryRecord(
            turnId = turnId,
            rawPrompt = rawPrompt,
            decision = decision,
            deviceContext = effectiveContext,
            metrics = metrics,
            executionPath = path,
            modelId = null,
            backend = null,
            actualCostUsd = 0.0,
            isSimulated = isSimulated,
        )
        onUpdate(update)
        return update
    }

    private suspend fun runLocalOnly(
        turnId: String,
        rawPrompt: String,
        decision: RouteDecision,
        effectiveContext: DeviceContext,
        turnMetrics: TurnMetricsHandle,
        isSimulated: Boolean,
        onUpdate: (QueryExecutionUpdate) -> Unit,
    ): QueryExecutionUpdate {
        val localPrompt = decision.effectivePromptForLocal ?: rawPrompt
        val (localModelId, localBackend) = activeLocalModelMeta(effectiveContext)
        val localRun = collectLocalStream(
            turnId = turnId,
            prompt = localPrompt,
            decision = decision,
            deviceContext = effectiveContext,
            phase = TurnPhase.STREAMING_LOCAL,
            executionPathHint = ExecutionPath.LOCAL,
            modelId = localModelId,
            backend = localBackend,
            onUpdate = onUpdate,
        )

        val completed = localRun.completedEvent
        if (completed != null) {
            val rawMetrics = withContext(defaultDispatcher) { turnMetrics.finish() }
            val metrics = reconcileLocalMetrics(
                turnMetricsBase = rawMetrics,
                stageMetrics = localRun.stageMetrics,
                completed = completed,
                localAttemptMs = localRun.localAttemptMs,
            )
            val warnings = buildList {
                addAll(decision.warnings)
                if (completed.cancelled) add("Generation cancelled by user.")
            }.distinct()
            val update = QueryExecutionUpdate(
                turnId = turnId,
                phase = TurnPhase.COMPLETED,
                decision = decision,
                deviceContext = effectiveContext,
                executionPath = ExecutionPath.LOCAL,
                answer = completed.fullText,
                metrics = metrics,
                localAttemptMs = localRun.localAttemptMs,
                localTtftMs = completed.ttftMs ?: metrics.ttftMs,
                actualCostUsd = 0.0,
                modelId = localModelId,
                backend = localBackend,
                canDeepenInCloud = !completed.cancelled,
                isStreaming = false,
                cancelled = completed.cancelled,
                warnings = warnings,
            )
            appendTelemetryRecord(
                turnId = turnId,
                rawPrompt = rawPrompt,
                decision = decision,
                deviceContext = effectiveContext,
                metrics = metrics,
                executionPath = ExecutionPath.LOCAL,
                modelId = localModelId,
                backend = localBackend,
                localAttemptMs = localRun.localAttemptMs,
                cloudLatencyMs = null,
                actualCostUsd = 0.0,
                isSimulated = isSimulated,
            )
            onUpdate(update)
            return update
        }

        // Local error: NEVER silently call cloud on a LOCAL decision (preserves F13/F10 invariants).
        val err = localRun.errorEvent
        val rawMetrics = withContext(defaultDispatcher) { turnMetrics.finish() }
        val totalMs = maxOf(rawMetrics.totalLatencyMs, rawMetrics.routerLatencyMs + localRun.localAttemptMs)
        val metrics = rawMetrics.copy(
            ttftMs = localRun.stageMetrics.ttftMs?.coerceIn(0.0, totalMs),
            totalLatencyMs = totalMs,
            tokensGenerated = localRun.stageMetrics.tokensGenerated,
            decodeTokensPerSec = localRun.stageMetrics.decodeTokensPerSec,
        )
        val errorMessage = if (err != null) {
            "On-device inference failed (${err.code}): ${err.message}"
        } else {
            "On-device inference ended without producing a response."
        }
        val canOfferDeepen = decision.cloudAllowed &&
            effectiveContext.network.isConnected &&
            effectiveContext.network.isValidated
        val update = QueryExecutionUpdate(
            turnId = turnId,
            phase = TurnPhase.COMPLETED,
            decision = decision,
            deviceContext = effectiveContext,
            executionPath = ExecutionPath.LOCAL_ERROR,
            answer = localRun.accumulatedText,
            metrics = metrics,
            localAttemptMs = localRun.localAttemptMs,
            localTtftMs = metrics.ttftMs,
            actualCostUsd = 0.0,
            modelId = localModelId,
            backend = localBackend,
            canDeepenInCloud = canOfferDeepen,
            isStreaming = false,
            warnings = decision.warnings,
            errorMessage = errorMessage,
        )
        appendTelemetryRecord(
            turnId = turnId,
            rawPrompt = rawPrompt,
            decision = decision,
            deviceContext = effectiveContext,
            metrics = metrics,
            executionPath = ExecutionPath.LOCAL_ERROR,
            modelId = localModelId,
            backend = localBackend,
            localAttemptMs = localRun.localAttemptMs,
            actualCostUsd = 0.0,
            isSimulated = isSimulated,
        )
        onUpdate(update)
        return update
    }

    private suspend fun runCloudWithSafeLocalFallback(
        turnId: String,
        rawPrompt: String,
        routerEngine: HybridRouterEngine,
        decision: RouteDecision,
        effectiveContext: DeviceContext,
        demoOverride: DemoTelemetryOverride,
        turnMetrics: TurnMetricsHandle,
        maxSources: Int,
        searchDepth: String,
        onUpdate: (QueryExecutionUpdate) -> Unit,
    ): QueryExecutionUpdate {
        // Hard privacy guard before opening any socket.
        val cloudQuery = decision.effectivePromptForCloud
        if (!decision.cloudAllowed || cloudQuery.isNullOrBlank()) {
            return handleTerminalGuard(
                turnId = turnId,
                rawPrompt = rawPrompt,
                decision = decision.copy(target = RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL),
                effectiveContext = effectiveContext,
                turnMetrics = turnMetrics,
                isSimulated = demoOverride.isSimulated,
                onUpdate = onUpdate,
            )
        }

        val piiRedacted = decision.piiScan.hasPii && decision.privacyMode != PrivacyMode.ALLOW_CLOUD
        val redactedCategories = if (piiRedacted) decision.piiScan.categoriesDetected else emptyList()
        val routeSource = when (decision.policyLevelTriggered) {
            PolicyLevel.L4_DEVICE_HEALTH_GUARD,
            PolicyLevel.L5_CONTEXT_WINDOW_GUARD,
            -> RouteSourceDto.DEVICE_OFFLOAD

            else -> RouteSourceDto.ML_CLOUD
        }
        val warnings = buildList {
            addAll(decision.warnings)
            if (decision.privacyMode == PrivacyMode.ALLOW_CLOUD && decision.piiScan.hasPii) {
                add(ReasonCode.PII_SENT_BY_USER_OPT_IN.wireValue)
            }
        }.distinct()

        val cloudExecutionMode = routerEngine.recommendCloudExecutionMode(decision)
        val enableWebSearch = cloudExecutionMode == CloudExecutionMode.CLOUD_WEB_RESEARCH

        val request = ResearchRequestDto(
            requestId = turnId,
            query = cloudQuery,
            privacyMode = decision.privacyMode,
            piiRedacted = piiRedacted,
            redactedCategories = redactedCategories,
            maxSources = maxSources,
            searchDepth = searchDepth,
            enableWebSearch = enableWebSearch,
            deviceContext = effectiveContext,
            routeContext = RouteContextDto(
                pCloud = decision.mlPrediction?.pCloud,
                routeSource = routeSource,
                cascadeReason = null,
            ),
        )

        val streamOutcome = collectCloudStream(
            turnId = turnId,
            decision = decision.copy(warnings = warnings),
            deviceContext = effectiveContext,
            request = request,
            executionPathHint = ExecutionPath.CLOUD,
            localAttemptMs = null,
            cascadeTriggered = false,
            userDeepened = false,
            initialAnswer = "",
            onUpdate = onUpdate,
        )

        val done = streamOutcome.doneEvent
        if (done != null) {
            val rawMetrics = withContext(defaultDispatcher) { turnMetrics.finish() }
            val metrics = reconcileCloudMetrics(
                turnMetricsBase = rawMetrics,
                stageMetrics = streamOutcome.stageMetrics,
                done = done,
                extraLatencyMs = 0.0,
            )
            val update = QueryExecutionUpdate(
                turnId = turnId,
                phase = TurnPhase.COMPLETED,
                decision = decision.copy(warnings = warnings),
                deviceContext = effectiveContext,
                executionPath = ExecutionPath.CLOUD,
                answer = done.response.answer,
                citations = done.response.citations,
                subQueries = done.response.subQueries,
                searchStatus = done.response.searchStatus,
                usage = done.response.usage,
                timing = done.response.timing,
                citationCoverageRatio = done.response.citationCoverageRatio,
                metrics = metrics,
                cloudLatencyMs = done.clientTotalMs,
                cloudTtftMs = done.clientTtftMs,
                actualCostUsd = done.response.usage.totalCostUsd,
                modelId = done.response.provider.llmModel,
                backend = CLOUD_BACKEND_LABEL,
                canDeepenInCloud = false,
                isStreaming = false,
                warnings = warnings,
            )
            appendTelemetryRecord(
                turnId = turnId,
                rawPrompt = rawPrompt,
                decision = decision.copy(warnings = warnings),
                deviceContext = effectiveContext,
                metrics = metrics,
                executionPath = ExecutionPath.CLOUD,
                modelId = done.response.provider.llmModel,
                backend = CLOUD_BACKEND_LABEL,
                cloudLatencyMs = done.clientTotalMs,
                actualCostUsd = done.response.usage.totalCostUsd,
                isSimulated = demoOverride.isSimulated,
            )
            onUpdate(update)
            return update
        }

        val cloudErrorEvent = streamOutcome.errorEvent
        val cloudError = cloudErrorEvent?.error
        val cloudElapsedMs = cloudErrorEvent?.clientTotalMs ?: streamOutcome.stageMetrics.elapsedMs
        // Re-collect fresh device/memory telemetry right before considering on-device fallback.
        val freshContext = withContext(ioDispatcher) {
            demoOverride.applyTo(deviceContextProvider())
        }
        val canFallback = cloudError != null && canSafelyFallbackToLocal(
            routerEngine = routerEngine,
            decision = decision,
            deviceContext = freshContext,
            engineState = localLlmEngine.availability.value,
            errorCode = cloudError.code,
        )

        var fallbackAttemptMs: Double? = null
        var fallbackNoticeOnDoubleFailure: String? = null
        var fallbackFailureMessage: String? = null

        if (cloudError != null && canFallback) {
            val fallbackNotice = "Cloud unavailable (${cloudError.code}): ${cloudError.message}. Answering on-device."
            val fallbackWarnings = (warnings + fallbackNotice).distinct()
            val (localModelId, localBackend) = activeLocalModelMeta(freshContext)
            onUpdate(
                QueryExecutionUpdate(
                    turnId = turnId,
                    phase = TurnPhase.FALLBACK_LOCAL,
                    decision = decision.copy(warnings = fallbackWarnings),
                    deviceContext = freshContext,
                    executionPath = ExecutionPath.LOCAL_FALLBACK,
                    streamingStage = "Cloud failed — falling back to on-device model...",
                    cloudLatencyMs = cloudElapsedMs,
                    modelId = localModelId,
                    backend = localBackend,
                    isStreaming = true,
                    warnings = fallbackWarnings,
                    cloudError = cloudError,
                ),
            )

            val localRun = collectLocalStream(
                turnId = turnId,
                prompt = rawPrompt,
                decision = decision.copy(warnings = fallbackWarnings),
                deviceContext = freshContext,
                phase = TurnPhase.FALLBACK_LOCAL,
                executionPathHint = ExecutionPath.LOCAL_FALLBACK,
                modelId = localModelId,
                backend = localBackend,
                onUpdate = onUpdate,
            )

            val localCompleted = localRun.completedEvent
            if (localCompleted != null) {
                val rawMetrics = withContext(defaultDispatcher) { turnMetrics.finish() }
                val baseMetrics = reconcileLocalMetrics(
                    turnMetricsBase = rawMetrics,
                    stageMetrics = localRun.stageMetrics,
                    completed = localCompleted,
                    localAttemptMs = localRun.localAttemptMs,
                )
                val combinedTotalMs = maxOf(
                    baseMetrics.totalLatencyMs,
                    baseMetrics.routerLatencyMs + cloudElapsedMs + localRun.localAttemptMs,
                )
                val metrics = baseMetrics.copy(
                    ttftMs = baseMetrics.ttftMs?.coerceIn(0.0, combinedTotalMs),
                    totalLatencyMs = combinedTotalMs,
                )
                val finalWarnings = (warnings +
                    "Cloud unavailable (${cloudError.code}): ${cloudError.message}. Answered on-device.")
                    .distinct()
                val update = QueryExecutionUpdate(
                    turnId = turnId,
                    phase = TurnPhase.COMPLETED,
                    decision = decision.copy(warnings = finalWarnings),
                    deviceContext = freshContext,
                    executionPath = ExecutionPath.LOCAL_FALLBACK,
                    answer = localCompleted.fullText,
                    metrics = metrics,
                    localAttemptMs = localRun.localAttemptMs,
                    cloudLatencyMs = cloudElapsedMs,
                    localTtftMs = localCompleted.ttftMs ?: metrics.ttftMs,
                    actualCostUsd = 0.0,
                    modelId = localModelId,
                    backend = localBackend,
                    canDeepenInCloud = !localCompleted.cancelled,
                    isStreaming = false,
                    cancelled = localCompleted.cancelled,
                    warnings = finalWarnings,
                    cloudError = cloudError,
                )
                appendTelemetryRecord(
                    turnId = turnId,
                    rawPrompt = rawPrompt,
                    decision = decision.copy(warnings = finalWarnings),
                    deviceContext = freshContext,
                    metrics = metrics,
                    executionPath = ExecutionPath.LOCAL_FALLBACK,
                    modelId = localModelId,
                    backend = localBackend,
                    localAttemptMs = localRun.localAttemptMs,
                    cloudLatencyMs = cloudElapsedMs,
                    actualCostUsd = 0.0,
                    isSimulated = demoOverride.isSimulated,
                )
                onUpdate(update)
                return update
            }

            // Both cloud request and on-device fallback failed: preserve both latencies and error reasons.
            fallbackAttemptMs = localRun.localAttemptMs
            fallbackNoticeOnDoubleFailure = fallbackNotice
            val localErr = localRun.errorEvent
            fallbackFailureMessage = if (localErr != null) {
                "On-device fallback also failed (${localErr.code}): ${localErr.message}"
            } else {
                "On-device fallback ended without completing."
            }
        }

        val rawMetrics = withContext(defaultDispatcher) { turnMetrics.finish() }
        val combinedTotalMs = maxOf(
            rawMetrics.totalLatencyMs,
            rawMetrics.routerLatencyMs + cloudElapsedMs + (fallbackAttemptMs ?: 0.0),
        )
        val metrics = rawMetrics.copy(
            ttftMs = null,
            totalLatencyMs = combinedTotalMs,
            tokensGenerated = 0,
            decodeTokensPerSec = null,
        )
        val finalWarnings = (warnings + listOfNotNull(fallbackNoticeOnDoubleFailure, fallbackFailureMessage))
            .distinct()
        val errorMessage = listOfNotNull(
            formatCloudErrorMessage(cloudError, decision.primaryReason),
            fallbackFailureMessage,
        ).joinToString(" ")
        val update = QueryExecutionUpdate(
            turnId = turnId,
            phase = TurnPhase.COMPLETED,
            decision = decision.copy(warnings = finalWarnings),
            deviceContext = freshContext,
            executionPath = ExecutionPath.CLOUD_ERROR,
            metrics = metrics,
            localAttemptMs = fallbackAttemptMs,
            cloudLatencyMs = cloudElapsedMs,
            actualCostUsd = 0.0,
            canDeepenInCloud = false,
            isStreaming = false,
            warnings = finalWarnings,
            errorMessage = errorMessage,
            cloudError = cloudError,
        )
        appendTelemetryRecord(
            turnId = turnId,
            rawPrompt = rawPrompt,
            decision = decision.copy(warnings = finalWarnings),
            deviceContext = freshContext,
            metrics = metrics,
            executionPath = ExecutionPath.CLOUD_ERROR,
            modelId = null,
            backend = CLOUD_BACKEND_LABEL,
            localAttemptMs = fallbackAttemptMs,
            cloudLatencyMs = cloudElapsedMs,
            actualCostUsd = 0.0,
            isSimulated = demoOverride.isSimulated,
        )
        onUpdate(update)
        return update
    }

    private suspend fun runLocalThenCascade(
        turnId: String,
        rawPrompt: String,
        routerEngine: HybridRouterEngine,
        decision: RouteDecision,
        effectiveContext: DeviceContext,
        demoOverride: DemoTelemetryOverride,
        turnMetrics: TurnMetricsHandle,
        maxSources: Int,
        searchDepth: String,
        onUpdate: (QueryExecutionUpdate) -> Unit,
    ): QueryExecutionUpdate {
        val localPrompt = decision.effectivePromptForLocal ?: rawPrompt
        val (localModelId, localBackend) = activeLocalModelMeta(effectiveContext)
        val streamingMonitor = if (decision.cloudAllowed) {
            routerEngine.createStreamingCascadeMonitor(
                prompt = rawPrompt,
                routeDecision = decision,
                hopCount = 0,
            )
        } else {
            null
        }
        val localRun = collectLocalStream(
            turnId = turnId,
            prompt = localPrompt,
            decision = decision,
            deviceContext = effectiveContext,
            phase = TurnPhase.STREAMING_LOCAL,
            executionPathHint = ExecutionPath.LOCAL_CASCADE_ACCEPTED,
            modelId = localModelId,
            backend = localBackend,
            streamingMonitor = streamingMonitor,
            onUpdate = onUpdate,
        )

        // Guarantee user-initiated coroutine cancellation always wins before any escalation work.
        currentCoroutineContext().ensureActive()

        val earlyAbortUpdate = localRun.earlyAbortUpdate
        val earlyAbortDecision = localRun.earlyAbortCascadeDecision
        val localCompleted = localRun.completedEvent
        // CRITICAL: Never escalate to cloud when the user explicitly cancelled local generation.
        if (earlyAbortDecision == null && localCompleted?.cancelled == true) {
            val rawMetrics = withContext(defaultDispatcher) { turnMetrics.finish() }
            val metrics = reconcileLocalMetrics(
                turnMetricsBase = rawMetrics,
                stageMetrics = localRun.stageMetrics,
                completed = localCompleted,
                localAttemptMs = localRun.localAttemptMs,
            )
            val warnings = (decision.warnings + "Generation cancelled by user.").distinct()
            val cancelledUpdate = QueryExecutionUpdate(
                turnId = turnId,
                phase = TurnPhase.COMPLETED,
                decision = decision,
                deviceContext = effectiveContext,
                executionPath = ExecutionPath.LOCAL_CASCADE_ACCEPTED,
                answer = localCompleted.fullText,
                metrics = metrics,
                localAttemptMs = localRun.localAttemptMs,
                localTtftMs = localCompleted.ttftMs ?: metrics.ttftMs,
                actualCostUsd = 0.0,
                modelId = localModelId,
                backend = localBackend,
                cascadeTriggered = false,
                canDeepenInCloud = false,
                isStreaming = false,
                cancelled = true,
                warnings = warnings,
            )
            appendTelemetryRecord(
                turnId = turnId,
                rawPrompt = rawPrompt,
                decision = decision,
                deviceContext = effectiveContext,
                metrics = metrics,
                executionPath = ExecutionPath.LOCAL_CASCADE_ACCEPTED,
                modelId = localModelId,
                backend = localBackend,
                cascadeTriggered = false,
                localAttemptMs = localRun.localAttemptMs,
                actualCostUsd = 0.0,
                isSimulated = demoOverride.isSimulated,
            )
            onUpdate(cancelledUpdate)
            return cancelledUpdate
        }

        // CRITICAL: Check local engine failure / abnormal termination BEFORE evaluateCascade so a native
        // crash is never misclassified as EMPTY_RESPONSE cascade or silently accepted as clean output.
        if (earlyAbortDecision == null && localCompleted == null) {
            val freshContext = withContext(ioDispatcher) {
                demoOverride.applyTo(deviceContextProvider())
            }
            val isOnlineValidated = freshContext.network.isConnected && freshContext.network.isValidated
            val rawMetrics = withContext(defaultDispatcher) { turnMetrics.finish() }
            val totalMs = maxOf(rawMetrics.totalLatencyMs, rawMetrics.routerLatencyMs + localRun.localAttemptMs)
            val metrics = rawMetrics.copy(
                ttftMs = localRun.stageMetrics.ttftMs?.coerceIn(0.0, totalMs),
                totalLatencyMs = totalMs,
                tokensGenerated = localRun.stageMetrics.tokensGenerated,
                decodeTokensPerSec = localRun.stageMetrics.decodeTokensPerSec,
            )
            val err = localRun.errorEvent
            val errorMessage = if (err != null) {
                "On-device inference failed (${err.code}): ${err.message}"
            } else {
                "Local generation ended unexpectedly without completion."
            }
            val update = QueryExecutionUpdate(
                turnId = turnId,
                phase = TurnPhase.COMPLETED,
                decision = decision,
                deviceContext = freshContext,
                executionPath = ExecutionPath.LOCAL_ERROR,
                answer = localRun.accumulatedText,
                metrics = metrics,
                localAttemptMs = localRun.localAttemptMs,
                localTtftMs = metrics.ttftMs,
                actualCostUsd = 0.0,
                modelId = localModelId,
                backend = localBackend,
                cascadeTriggered = false,
                canDeepenInCloud = decision.cloudAllowed && isOnlineValidated,
                isStreaming = false,
                warnings = decision.warnings,
                errorMessage = errorMessage,
            )
            appendTelemetryRecord(
                turnId = turnId,
                rawPrompt = rawPrompt,
                decision = decision,
                deviceContext = freshContext,
                metrics = metrics,
                executionPath = ExecutionPath.LOCAL_ERROR,
                modelId = localModelId,
                backend = localBackend,
                cascadeTriggered = false,
                localAttemptMs = localRun.localAttemptMs,
                actualCostUsd = 0.0,
                isSimulated = demoOverride.isSimulated,
            )
            onUpdate(update)
            return update
        }

        val localText = if (earlyAbortDecision != null) {
            localRun.accumulatedText
        } else {
            localCompleted!!.fullText
        }
        val effectiveLocalCompleted = localCompleted ?: LocalStreamEvent.Completed(
            fullText = localText,
            tokenCount = localRun.stageMetrics.tokensGenerated,
            ttftMs = localRun.stageMetrics.ttftMs,
            totalLatencyMs = localRun.localAttemptMs,
            decodeTokensPerSec = localRun.stageMetrics.decodeTokensPerSec,
            meanTokenLogprob = null,
            cancelled = true,
        )
        val cascadeDecision = earlyAbortDecision ?: withContext(defaultDispatcher) {
            if (streamingMonitor != null) {
                streamingMonitor.finalize(
                    fullText = localText,
                    elapsedMs = localRun.localAttemptMs,
                    routeDecision = decision,
                    meanTokenLogprob = effectiveLocalCompleted.meanTokenLogprob,
                )
            } else {
                routerEngine.evaluateCascade(
                    prompt = rawPrompt,
                    localResponse = localText,
                    routeDecision = decision,
                    hopCount = 0,
                    meanTokenLogprob = effectiveLocalCompleted.meanTokenLogprob,
                )
            }
        }
        val wasEarlyAborted = earlyAbortUpdate != null && earlyAbortDecision != null
        val corruptedEarlyAbort = earlyAbortUpdate != null &&
            earlyAbortDecision != null &&
            isCorruptedEarlyAbort(earlyAbortDecision.triggeredSignals)
        val updatedDecision = decision.withCascadeResult(cascadeDecision)
        val freshContext = withContext(ioDispatcher) {
            demoOverride.applyTo(deviceContextProvider())
        }

        val safeCloudQuery = decision.effectivePromptForCloud?.takeIf { it.isNotBlank() }
        val isOnlineValidated = freshContext.network.isConnected && freshContext.network.isValidated
        val shouldEscalateNow = cascadeDecision.shouldEscalate &&
            decision.cloudAllowed &&
            isOnlineValidated

        if (!shouldEscalateNow || safeCloudQuery == null) {
            val extraWarnings = buildList {
                addAll(updatedDecision.warnings)
                if (cascadeDecision.shouldEscalate && !isOnlineValidated) {
                    add("Cascade skipped: device is offline or behind an unvalidated network.")
                }
            }.distinct()
            val rawMetrics = withContext(defaultDispatcher) { turnMetrics.finish() }
            val metrics = reconcileLocalMetrics(
                turnMetricsBase = rawMetrics,
                stageMetrics = localRun.stageMetrics,
                completed = effectiveLocalCompleted,
                localAttemptMs = localRun.localAttemptMs,
            )
            if (wasEarlyAborted) {
                val abortSignals = cascadeDecision.triggeredSignals.joinToString(", ")
                    .ifBlank { cascadeDecision.reasonCode.wireValue }
                val unavailableReason = if (!isOnlineValidated) {
                    "device is offline or behind an unvalidated network"
                } else {
                    "cloud escalation is unavailable under current policy"
                }
                val displayedAnswer = if (corruptedEarlyAbort) "" else localText
                val errorMessage = if (corruptedEarlyAbort) {
                    "On-device output was aborted early ($abortSignals) and discarded because cloud escalation was unavailable ($unavailableReason)."
                } else {
                    "On-device output was aborted early ($abortSignals) and cloud escalation was unavailable ($unavailableReason). Showing incomplete on-device prefix."
                }
                val abortedUnavailableUpdate = QueryExecutionUpdate(
                    turnId = turnId,
                    phase = TurnPhase.COMPLETED,
                    decision = updatedDecision.copy(warnings = extraWarnings),
                    deviceContext = freshContext,
                    executionPath = ExecutionPath.LOCAL_ERROR,
                    answer = displayedAnswer,
                    metrics = metrics,
                    localAttemptMs = localRun.localAttemptMs,
                    localTtftMs = effectiveLocalCompleted.ttftMs ?: metrics.ttftMs,
                    actualCostUsd = 0.0,
                    modelId = localModelId,
                    backend = localBackend,
                    cascadeTriggered = false,
                    canDeepenInCloud = decision.cloudAllowed && isOnlineValidated,
                    isStreaming = false,
                    cancelled = true,
                    warnings = extraWarnings,
                    errorMessage = errorMessage,
                )
                appendTelemetryRecord(
                    turnId = turnId,
                    rawPrompt = rawPrompt,
                    decision = updatedDecision.copy(warnings = extraWarnings),
                    deviceContext = freshContext,
                    metrics = metrics,
                    executionPath = ExecutionPath.LOCAL_ERROR,
                    modelId = localModelId,
                    backend = localBackend,
                    cascadeTriggered = false,
                    localAttemptMs = localRun.localAttemptMs,
                    actualCostUsd = 0.0,
                    isSimulated = demoOverride.isSimulated,
                )
                onUpdate(abortedUnavailableUpdate)
                return abortedUnavailableUpdate
            }
            val acceptedUpdate = QueryExecutionUpdate(
                turnId = turnId,
                phase = TurnPhase.COMPLETED,
                decision = updatedDecision.copy(warnings = extraWarnings),
                deviceContext = freshContext,
                executionPath = ExecutionPath.LOCAL_CASCADE_ACCEPTED,
                answer = localText,
                metrics = metrics,
                localAttemptMs = localRun.localAttemptMs,
                localTtftMs = effectiveLocalCompleted.ttftMs ?: metrics.ttftMs,
                actualCostUsd = 0.0,
                modelId = localModelId,
                backend = localBackend,
                cascadeTriggered = false,
                canDeepenInCloud = true,
                isStreaming = false,
                warnings = extraWarnings,
            )
            appendTelemetryRecord(
                turnId = turnId,
                rawPrompt = rawPrompt,
                decision = updatedDecision.copy(warnings = extraWarnings),
                deviceContext = freshContext,
                metrics = metrics,
                executionPath = ExecutionPath.LOCAL_CASCADE_ACCEPTED,
                modelId = localModelId,
                backend = localBackend,
                cascadeTriggered = false,
                localAttemptMs = localRun.localAttemptMs,
                actualCostUsd = 0.0,
                isSimulated = demoOverride.isSimulated,
            )
            onUpdate(acceptedUpdate)
            return acceptedUpdate
        }

        // Hop 1 of 1: Auto-escalate to cloud research.
        val signalSummary = cascadeDecision.triggeredSignals.joinToString(", ")
            .ifBlank { cascadeDecision.reasonCode.wireValue }
        val escalatedDecision = updatedDecision.copy(
            primaryReason = ReasonCode.CASCADED_LOW_LOCAL_CONFIDENCE,
            reasonCodes = (listOf(ReasonCode.CASCADED_LOW_LOCAL_CONFIDENCE) + updatedDecision.reasonCodes).distinct(),
        )
        val escalationStageLabel = if (earlyAbortUpdate != null) {
            "Early-abort cascade at chunk ${earlyAbortUpdate.chunkIndex} ($signalSummary) — escalating to cloud..."
        } else {
            "Auto-escalating to cloud research ($signalSummary)..."
        }
        onUpdate(
            QueryExecutionUpdate(
                turnId = turnId,
                phase = TurnPhase.ESCALATING_CLOUD,
                decision = escalatedDecision,
                deviceContext = freshContext,
                executionPath = ExecutionPath.CASCADED_TO_CLOUD,
                answer = localText,
                streamingStage = escalationStageLabel,
                localAttemptMs = localRun.localAttemptMs,
                localTtftMs = effectiveLocalCompleted.ttftMs,
                cascadeTriggered = true,
                canDeepenInCloud = false,
                isStreaming = true,
                warnings = escalatedDecision.warnings,
            ),
        )

        val piiRedacted = decision.piiScan.hasPii && decision.privacyMode != PrivacyMode.ALLOW_CLOUD
        val redactedCategories = if (piiRedacted) decision.piiScan.categoriesDetected else emptyList()
        val cascadeCloudMode = routerEngine.recommendCloudExecutionMode(
            decision = escalatedDecision,
            isCascadeEscalation = true,
        )
        val request = ResearchRequestDto(
            requestId = "${turnId}_cascade",
            query = safeCloudQuery,
            privacyMode = decision.privacyMode,
            piiRedacted = piiRedacted,
            redactedCategories = redactedCategories,
            maxSources = maxSources,
            searchDepth = searchDepth,
            enableWebSearch = cascadeCloudMode == CloudExecutionMode.CLOUD_WEB_RESEARCH,
            deviceContext = freshContext,
            routeContext = RouteContextDto(
                pCloud = decision.mlPrediction?.pCloud,
                routeSource = RouteSourceDto.CASCADE_ESCALATED,
                cascadeReason = cascadeDecision.reasonCode.wireValue,
            ),
        )

        val cloudOutcome = collectCloudStream(
            turnId = turnId,
            decision = escalatedDecision,
            deviceContext = freshContext,
            request = request,
            executionPathHint = ExecutionPath.CASCADED_TO_CLOUD,
            localAttemptMs = localRun.localAttemptMs,
            cascadeTriggered = true,
            userDeepened = false,
            initialAnswer = "",
            onUpdate = onUpdate,
        )

        val done = cloudOutcome.doneEvent
        if (done != null) {
            val rawMetrics = withContext(defaultDispatcher) { turnMetrics.finish() }
            val baseCloudMetrics = reconcileCloudMetrics(
                turnMetricsBase = rawMetrics,
                stageMetrics = cloudOutcome.stageMetrics,
                done = done,
                extraLatencyMs = localRun.localAttemptMs,
            )
            val combinedTotalMs = maxOf(
                baseCloudMetrics.totalLatencyMs,
                baseCloudMetrics.routerLatencyMs + localRun.localAttemptMs + done.clientTotalMs,
            )
            // Keep ttftMs null when no cloud delta arrived (never fabricate localAttemptMs as cloud TTFT).
            val combinedTtftMs = done.clientTtftMs?.let {
                (localRun.localAttemptMs + it).coerceIn(0.0, combinedTotalMs)
            }
            val metrics = baseCloudMetrics.copy(
                ttftMs = combinedTtftMs,
                totalLatencyMs = combinedTotalMs,
            )
            val cascadedUpdate = QueryExecutionUpdate(
                turnId = turnId,
                phase = TurnPhase.COMPLETED,
                decision = escalatedDecision,
                deviceContext = freshContext,
                executionPath = ExecutionPath.CASCADED_TO_CLOUD,
                answer = done.response.answer,
                citations = done.response.citations,
                subQueries = done.response.subQueries,
                searchStatus = done.response.searchStatus,
                usage = done.response.usage,
                timing = done.response.timing,
                citationCoverageRatio = done.response.citationCoverageRatio,
                metrics = metrics,
                localAttemptMs = localRun.localAttemptMs,
                cloudLatencyMs = done.clientTotalMs,
                localTtftMs = effectiveLocalCompleted.ttftMs,
                cloudTtftMs = done.clientTtftMs,
                actualCostUsd = done.response.usage.totalCostUsd,
                modelId = done.response.provider.llmModel,
                backend = CLOUD_BACKEND_LABEL,
                cascadeTriggered = true,
                canDeepenInCloud = false,
                isStreaming = false,
                warnings = escalatedDecision.warnings,
            )
            appendTelemetryRecord(
                turnId = turnId,
                rawPrompt = rawPrompt,
                decision = escalatedDecision,
                deviceContext = freshContext,
                metrics = metrics,
                executionPath = ExecutionPath.CASCADED_TO_CLOUD,
                modelId = done.response.provider.llmModel,
                backend = CLOUD_BACKEND_LABEL,
                cascadeTriggered = true,
                localAttemptMs = localRun.localAttemptMs,
                cloudLatencyMs = done.clientTotalMs,
                actualCostUsd = done.response.usage.totalCostUsd,
                isSimulated = demoOverride.isSimulated,
            )
            onUpdate(cascadedUpdate)
            return cascadedUpdate
        }

        // Cloud cascade failed: never display corrupted early-aborted garbage as a clean local answer;
        // preserve completed local answers (or readable partial prefixes with explicit error notice).
        val cloudErrorEvent = cloudOutcome.errorEvent
        val cloudError = cloudErrorEvent?.error
        val cloudElapsedMs = cloudErrorEvent?.clientTotalMs ?: cloudOutcome.stageMetrics.elapsedMs
        val rawMetrics = withContext(defaultDispatcher) { turnMetrics.finish() }

        if (localText.isNotBlank() && !corruptedEarlyAbort) {
            val baseLocalMetrics = reconcileLocalMetrics(
                turnMetricsBase = rawMetrics,
                stageMetrics = localRun.stageMetrics,
                completed = effectiveLocalCompleted,
                localAttemptMs = localRun.localAttemptMs,
            )
            val combinedTotalMs = maxOf(
                baseLocalMetrics.totalLatencyMs,
                baseLocalMetrics.routerLatencyMs + localRun.localAttemptMs + cloudElapsedMs,
            )
            val metrics = baseLocalMetrics.copy(
                ttftMs = baseLocalMetrics.ttftMs?.coerceIn(0.0, combinedTotalMs),
                totalLatencyMs = combinedTotalMs,
            )
            val warnMsg = if (wasEarlyAborted) {
                val errDetail = if (cloudError != null) {
                    "${cloudError.code}: ${cloudError.message}"
                } else {
                    "cloud request did not complete"
                }
                "Early-abort cloud escalation failed ($errDetail). Showing incomplete aborted on-device prefix."
            } else if (cloudError != null) {
                "Auto-escalation to cloud failed (${cloudError.code}: ${cloudError.message}). Showing on-device answer."
            } else {
                "Auto-escalation to cloud did not complete. Showing on-device answer."
            }
            val preservedWarnings = (updatedDecision.warnings + warnMsg).distinct()
            val preservedUpdate = QueryExecutionUpdate(
                turnId = turnId,
                phase = TurnPhase.COMPLETED,
                decision = updatedDecision.copy(warnings = preservedWarnings),
                deviceContext = freshContext,
                executionPath = ExecutionPath.LOCAL_FALLBACK,
                answer = localText,
                metrics = metrics,
                localAttemptMs = localRun.localAttemptMs,
                cloudLatencyMs = cloudElapsedMs,
                localTtftMs = effectiveLocalCompleted.ttftMs ?: metrics.ttftMs,
                actualCostUsd = 0.0,
                modelId = localModelId,
                backend = localBackend,
                cascadeTriggered = true,
                canDeepenInCloud = true,
                isStreaming = false,
                cancelled = wasEarlyAborted,
                warnings = preservedWarnings,
                errorMessage = if (wasEarlyAborted) warnMsg else null,
                cloudError = cloudError,
            )
            appendTelemetryRecord(
                turnId = turnId,
                rawPrompt = rawPrompt,
                decision = updatedDecision.copy(warnings = preservedWarnings),
                deviceContext = freshContext,
                metrics = metrics,
                executionPath = ExecutionPath.LOCAL_FALLBACK,
                modelId = localModelId,
                backend = localBackend,
                cascadeTriggered = true,
                localAttemptMs = localRun.localAttemptMs,
                cloudLatencyMs = cloudElapsedMs,
                actualCostUsd = 0.0,
                isSimulated = demoOverride.isSimulated,
            )
            onUpdate(preservedUpdate)
            return preservedUpdate
        }

        val combinedTotalMs = maxOf(
            rawMetrics.totalLatencyMs,
            rawMetrics.routerLatencyMs + localRun.localAttemptMs + cloudElapsedMs,
        )
        val metrics = rawMetrics.copy(
            ttftMs = null,
            totalLatencyMs = combinedTotalMs,
            tokensGenerated = 0,
            decodeTokensPerSec = null,
        )
        val baseCloudErr = formatCloudErrorMessage(cloudError, updatedDecision.primaryReason)
        val errorMsg = if (corruptedEarlyAbort) {
            val abortSignals = cascadeDecision.triggeredSignals.joinToString(", ")
                .ifBlank { cascadeDecision.reasonCode.wireValue }
            "$baseCloudErr On-device prefix was aborted early ($abortSignals) and discarded."
        } else {
            baseCloudErr
        }
        val failedUpdate = QueryExecutionUpdate(
            turnId = turnId,
            phase = TurnPhase.COMPLETED,
            decision = escalatedDecision,
            deviceContext = freshContext,
            executionPath = ExecutionPath.CLOUD_ERROR,
            metrics = metrics,
            localAttemptMs = localRun.localAttemptMs,
            cloudLatencyMs = cloudElapsedMs,
            actualCostUsd = 0.0,
            cascadeTriggered = true,
            canDeepenInCloud = false,
            isStreaming = false,
            warnings = escalatedDecision.warnings,
            errorMessage = errorMsg,
            cloudError = cloudError,
        )
        appendTelemetryRecord(
            turnId = turnId,
            rawPrompt = rawPrompt,
            decision = escalatedDecision,
            deviceContext = freshContext,
            metrics = metrics,
            executionPath = ExecutionPath.CLOUD_ERROR,
            modelId = null,
            backend = CLOUD_BACKEND_LABEL,
            cascadeTriggered = true,
            localAttemptMs = localRun.localAttemptMs,
            cloudLatencyMs = cloudElapsedMs,
            actualCostUsd = 0.0,
            isSimulated = demoOverride.isSimulated,
        )
        onUpdate(failedUpdate)
        return failedUpdate
    }

    private class EarlyAbortLocalStreamException :
        CancellationException("Streaming early-abort triggered.")

    private fun isCorruptedEarlyAbort(signals: List<String>): Boolean =
        signals.any { it in CORRUPTED_EARLY_ABORT_SIGNALS }

    private data class StageMetrics(
        val elapsedMs: Double,
        val ttftMs: Double?,
        val tokensGenerated: Int,
        val decodeTokensPerSec: Double?,
    )

    private class StageMetricsRecorder(private val clock: MonotonicClock) {
        private val startNanos: Long = clock.elapsedRealtimeNanos()
        private var firstTokenNanos: Long? = null
        private var tokensGenerated: Int = 0

        fun onToken(count: Int = 1) {
            if (count <= 0) return
            if (firstTokenNanos == null) {
                firstTokenNanos = clock.elapsedRealtimeNanos()
            }
            tokensGenerated = if (tokensGenerated > Int.MAX_VALUE - count) {
                Int.MAX_VALUE
            } else {
                tokensGenerated + count
            }
        }

        fun snapshot(): StageMetrics {
            val endNanos = clock.elapsedRealtimeNanos()
            val elapsedMs = ((endNanos - startNanos) / NANOS_PER_MS).coerceAtLeast(0.0)
            val firstNs = firstTokenNanos
            val ttftMs = if (firstNs != null && tokensGenerated > 0) {
                ((firstNs - startNanos) / NANOS_PER_MS).coerceAtLeast(0.0)
            } else {
                null
            }
            val decodeTps = when {
                tokensGenerated > 1 && firstNs != null && endNanos > firstNs -> {
                    val decodeSec = (endNanos - firstNs) / NANOS_PER_SEC
                    ((tokensGenerated - 1).toDouble() / decodeSec).takeIf { it.isFinite() && it >= 0.0 }
                }

                tokensGenerated >= 1 && endNanos > startNanos -> {
                    val totalSec = (endNanos - startNanos) / NANOS_PER_SEC
                    (tokensGenerated.toDouble() / totalSec).takeIf { it.isFinite() && it >= 0.0 }
                }

                else -> null
            }
            return StageMetrics(
                elapsedMs = elapsedMs,
                ttftMs = ttftMs,
                tokensGenerated = tokensGenerated,
                decodeTokensPerSec = decodeTps,
            )
        }
    }

    private data class LocalStreamRun(
        val accumulatedText: String,
        val localAttemptMs: Double,
        val stageMetrics: StageMetrics,
        val completedEvent: LocalStreamEvent.Completed?,
        val errorEvent: LocalStreamEvent.Error?,
        val earlyAbortUpdate: PrefixCascadeUpdate? = null,
        val earlyAbortCascadeDecision: CascadeDecision? = null,
    )

    private suspend fun collectLocalStream(
        turnId: String,
        prompt: String,
        decision: RouteDecision,
        deviceContext: DeviceContext,
        phase: TurnPhase,
        executionPathHint: ExecutionPath,
        modelId: String?,
        backend: String?,
        streamingMonitor: StreamingCascadeMonitor? = null,
        onUpdate: (QueryExecutionUpdate) -> Unit,
    ): LocalStreamRun {
        val stageRecorder = StageMetricsRecorder(clock)
        val buffer = StringBuilder()
        var completed: LocalStreamEvent.Completed? = null
        var error: LocalStreamEvent.Error? = null
        var earlyAbortUpdate: PrefixCascadeUpdate? = null
        var earlyAbortCascadeDecision: CascadeDecision? = null
        var earlyAbortStageMetrics: StageMetrics? = null

        try {
            localLlmEngine.generateStream(
                prompt = prompt,
                systemPrompt = LOCAL_SYSTEM_PROMPT,
                maxTokens = DEFAULT_LOCAL_MAX_TOKENS,
            ).collect { event ->
                when (event) {
                    is LocalStreamEvent.Token -> {
                        stageRecorder.onToken(1)
                        buffer.append(event.text)
                        onUpdate(
                            QueryExecutionUpdate(
                                turnId = turnId,
                                phase = phase,
                                decision = decision,
                                deviceContext = deviceContext,
                                executionPath = executionPathHint,
                                answer = buffer.toString(),
                                streamingStage = "Generating on-device...",
                                modelId = modelId,
                                backend = backend,
                                isStreaming = true,
                                warnings = decision.warnings,
                            ),
                        )
                        if (streamingMonitor != null) {
                            val currentSnap = stageRecorder.snapshot()
                            val prefixUpdate = streamingMonitor.onChunk(
                                chunkText = event.text,
                                elapsedMs = currentSnap.elapsedMs,
                            )
                            if (prefixUpdate.action == PrefixCascadeAction.ABORT_AND_ESCALATE &&
                                prefixUpdate.cascadeDecision != null
                            ) {
                                earlyAbortUpdate = prefixUpdate
                                earlyAbortCascadeDecision = prefixUpdate.cascadeDecision
                                earlyAbortStageMetrics = currentSnap
                                // Immediately break out of .collect {} to cancel upstream callbackFlow /
                                // cold Flow without hanging on native cancel timeout or draining trailing tokens.
                                throw EarlyAbortLocalStreamException()
                            }
                        }
                    }

                    is LocalStreamEvent.Completed -> {
                        completed = event
                    }

                    is LocalStreamEvent.Error -> {
                        error = event
                    }
                }
            }
        } catch (_: EarlyAbortLocalStreamException) {
            // User-initiated cancellation ALWAYS wins over early-abort escalation.
            currentCoroutineContext().ensureActive()
            try {
                localLlmEngine.cancelActiveGeneration()
            } catch (ce: CancellationException) {
                if (!currentCoroutineContext().isActive) {
                    throw ce
                }
            } catch (_: Throwable) {
                // Best-effort local stream cancellation; still escalate to cloud cleanly.
            }
            currentCoroutineContext().ensureActive()
        } catch (ce: CancellationException) {
            // If our caller coroutine itself was cancelled, propagate cancellation strictly.
            if (!currentCoroutineContext().isActive) {
                throw ce
            }
            // Otherwise external cancelActiveGeneration() hit LiteRT-LM's pre-dispatch window:
            // normalize into a clean cancelled completion so orchestrator never cascades.
            val snap = stageRecorder.snapshot()
            completed = LocalStreamEvent.Completed(
                fullText = buffer.toString(),
                tokenCount = snap.tokensGenerated,
                ttftMs = snap.ttftMs,
                totalLatencyMs = snap.elapsedMs,
                decodeTokensPerSec = null,
                meanTokenLogprob = null,
                cancelled = true,
            )
        }

        val finalSnapshot = stageRecorder.snapshot()
        val abortedSnap = earlyAbortStageMetrics
        val stageMetrics = abortedSnap ?: finalSnapshot
        val localAttemptMs = if (abortedSnap != null) {
            maxOf(finalSnapshot.elapsedMs, abortedSnap.elapsedMs)
        } else {
            maxOf(finalSnapshot.elapsedMs, completed?.totalLatencyMs ?: 0.0)
        }
        return LocalStreamRun(
            accumulatedText = buffer.toString(),
            localAttemptMs = localAttemptMs,
            stageMetrics = stageMetrics,
            completedEvent = completed,
            errorEvent = error,
            earlyAbortUpdate = earlyAbortUpdate,
            earlyAbortCascadeDecision = earlyAbortCascadeDecision,
        )
    }

    private data class CloudStreamRun(
        val doneEvent: CloudStreamEvent.Done?,
        val errorEvent: CloudStreamEvent.Error?,
        val stageMetrics: StageMetrics,
    )

    private suspend fun collectCloudStream(
        turnId: String,
        decision: RouteDecision,
        deviceContext: DeviceContext,
        request: ResearchRequestDto,
        executionPathHint: ExecutionPath,
        localAttemptMs: Double?,
        cascadeTriggered: Boolean,
        userDeepened: Boolean,
        initialAnswer: String,
        onUpdate: (QueryExecutionUpdate) -> Unit,
    ): CloudStreamRun {
        val stageRecorder = StageMetricsRecorder(clock)
        val draftBuffer = StringBuilder()
        var latestCitations: List<CitationDto> = emptyList()
        var latestSubQueries: List<String> = emptyList()
        var latestSearchStatus: String? = null
        var firstDeltaRecorded = false
        var latestCloudTtftMs: Double? = null
        var doneEvent: CloudStreamEvent.Done? = null
        var errorEvent: CloudStreamEvent.Error? = null

        try {
            cloudClient.streamResearch(request).collect { event ->
                when (event) {
                    is CloudStreamEvent.Status -> {
                        val stageLabel = buildStageLabel(event.stage, event.detail)
                        onUpdate(
                            QueryExecutionUpdate(
                                turnId = turnId,
                                phase = TurnPhase.STREAMING_CLOUD,
                                decision = decision,
                                deviceContext = deviceContext,
                                executionPath = executionPathHint,
                                answer = if (draftBuffer.isNotEmpty()) draftBuffer.toString() else initialAnswer,
                                streamingStage = stageLabel,
                                citations = latestCitations,
                                subQueries = latestSubQueries,
                                searchStatus = latestSearchStatus,
                                localAttemptMs = localAttemptMs,
                                cloudTtftMs = latestCloudTtftMs,
                                cascadeTriggered = cascadeTriggered,
                                userDeepened = userDeepened,
                                isStreaming = true,
                                warnings = decision.warnings,
                            ),
                        )
                    }

                    is CloudStreamEvent.Sources -> {
                        latestCitations = event.citations
                        latestSubQueries = event.subQueries
                        latestSearchStatus = event.searchStatus
                        onUpdate(
                            QueryExecutionUpdate(
                                turnId = turnId,
                                phase = TurnPhase.STREAMING_CLOUD,
                                decision = decision,
                                deviceContext = deviceContext,
                                executionPath = executionPathHint,
                                answer = if (draftBuffer.isNotEmpty()) draftBuffer.toString() else initialAnswer,
                                streamingStage = "Found ${event.citations.size} sources · Synthesizing...",
                                citations = latestCitations,
                                subQueries = latestSubQueries,
                                searchStatus = latestSearchStatus,
                                localAttemptMs = localAttemptMs,
                                cloudTtftMs = latestCloudTtftMs,
                                cascadeTriggered = cascadeTriggered,
                                userDeepened = userDeepened,
                                isStreaming = true,
                                warnings = decision.warnings,
                            ),
                        )
                    }

                    is CloudStreamEvent.Delta -> {
                        if (!firstDeltaRecorded) {
                            firstDeltaRecorded = true
                            stageRecorder.onToken(1)
                            if (event.clientTtftMs != null) {
                                latestCloudTtftMs = event.clientTtftMs
                            }
                        } else {
                            stageRecorder.onToken(1)
                        }
                        draftBuffer.append(event.text)
                        onUpdate(
                            QueryExecutionUpdate(
                                turnId = turnId,
                                phase = TurnPhase.STREAMING_CLOUD,
                                decision = decision,
                                deviceContext = deviceContext,
                                executionPath = executionPathHint,
                                answer = draftBuffer.toString(),
                                streamingStage = "Streaming cited answer...",
                                citations = latestCitations,
                                subQueries = latestSubQueries,
                                searchStatus = latestSearchStatus,
                                localAttemptMs = localAttemptMs,
                                cloudTtftMs = latestCloudTtftMs,
                                cascadeTriggered = cascadeTriggered,
                                userDeepened = userDeepened,
                                isStreaming = true,
                                warnings = decision.warnings,
                            ),
                        )
                    }

                    is CloudStreamEvent.Done -> {
                        doneEvent = event
                    }

                    is CloudStreamEvent.Error -> {
                        errorEvent = event
                    }
                }
            }
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            val snap = stageRecorder.snapshot()
            val apiError = (t as? CloudApiException)?.apiError ?: CloudApiError(
                code = CloudErrorCodes.NETWORK_ERROR,
                message = t.message?.takeIf { it.isNotBlank() }
                    ?: "Unexpected cloud research error (${t::class.java.simpleName}).",
                retryable = false,
                requestId = request.requestId ?: turnId,
                httpStatus = null,
                isMidStream = firstDeltaRecorded,
            )
            errorEvent = CloudStreamEvent.Error(error = apiError, clientTotalMs = snap.elapsedMs)
        }

        return CloudStreamRun(
            doneEvent = doneEvent,
            errorEvent = errorEvent,
            stageMetrics = stageRecorder.snapshot(),
        )
    }

    private fun canSafelyFallbackToLocal(
        routerEngine: HybridRouterEngine,
        decision: RouteDecision,
        deviceContext: DeviceContext,
        engineState: EngineState,
        errorCode: String,
    ): Boolean {
        if (errorCode == CloudErrorCodes.VALIDATION_ERROR) return false
        if (engineState !is EngineState.Ready) return false
        val thresholds = routerEngine.policyDefaults.thresholds
        if (deviceContext.memory.lowMemory || deviceContext.memory.availMemMb < thresholds.minFreeRamMb) {
            return false
        }
        return decision.estimatedInputTokens <= thresholds.maxLocalInputTokens
    }

    private fun activeLocalModelMeta(context: DeviceContext): Pair<String?, String?> =
        when (val state = localLlmEngine.availability.value) {
            is EngineState.Ready -> state.modelId to state.activeBackend.name
            is EngineState.Generating -> state.modelId to state.activeBackend.name
            else -> context.localEngine.modelId to context.localEngine.backend
        }

    private fun reconcileLocalMetrics(
        turnMetricsBase: InferenceMetrics,
        stageMetrics: StageMetrics,
        completed: LocalStreamEvent.Completed,
        localAttemptMs: Double,
    ): InferenceMetrics {
        val totalMs = maxOf(turnMetricsBase.totalLatencyMs, turnMetricsBase.routerLatencyMs + localAttemptMs)
        val ttftMs = (completed.ttftMs ?: stageMetrics.ttftMs)?.coerceIn(0.0, totalMs)
        val tokenCount = maxOf(stageMetrics.tokensGenerated, completed.tokenCount)
        val decodeTps = completed.decodeTokensPerSec ?: stageMetrics.decodeTokensPerSec
        return turnMetricsBase.copy(
            ttftMs = ttftMs,
            totalLatencyMs = totalMs,
            tokensGenerated = tokenCount,
            decodeTokensPerSec = decodeTps,
        )
    }

    private fun reconcileCloudMetrics(
        turnMetricsBase: InferenceMetrics,
        stageMetrics: StageMetrics,
        done: CloudStreamEvent.Done,
        extraLatencyMs: Double,
    ): InferenceMetrics {
        val totalMs = maxOf(
            turnMetricsBase.totalLatencyMs,
            turnMetricsBase.routerLatencyMs + extraLatencyMs + done.clientTotalMs,
        )
        val ttftMs = (done.clientTtftMs ?: stageMetrics.ttftMs)?.coerceIn(0.0, totalMs)
        val tokens = if (done.response.usage.completionTokens > 0) {
            done.response.usage.completionTokens
        } else {
            stageMetrics.tokensGenerated
        }
        val decodeTps = computeDecodeTokensPerSec(
            tokens = tokens,
            ttftMs = done.clientTtftMs,
            totalCloudMs = done.clientTotalMs,
        ) ?: stageMetrics.decodeTokensPerSec
        return turnMetricsBase.copy(
            ttftMs = ttftMs,
            totalLatencyMs = totalMs,
            tokensGenerated = tokens,
            decodeTokensPerSec = decodeTps,
        )
    }

    private fun computeDecodeTokensPerSec(
        tokens: Int,
        ttftMs: Double?,
        totalCloudMs: Double,
    ): Double? {
        if (tokens <= 0 || totalCloudMs <= 0.0) return null
        val decodeMs = if (tokens > 1 && ttftMs != null && totalCloudMs > ttftMs) {
            totalCloudMs - ttftMs
        } else {
            totalCloudMs
        }
        if (decodeMs <= 0.0) return null
        val numerator = if (tokens > 1 && ttftMs != null && totalCloudMs > ttftMs) {
            (tokens - 1).toDouble()
        } else {
            tokens.toDouble()
        }
        val tps = numerator / (decodeMs / 1_000.0)
        return tps.takeIf { it.isFinite() && it >= 0.0 }
    }

    private fun formatCloudErrorMessage(
        error: CloudApiError?,
        primaryReason: ReasonCode,
    ): String {
        val localHint = if (primaryReason == ReasonCode.LOCAL_ENGINE_UNAVAILABLE) {
            " Load an on-device model in Settings for local fallback."
        } else {
            ""
        }
        if (error == null) {
            return "Cloud research request did not complete.$localHint"
        }
        return when (error.code) {
            CloudErrorCodes.LLM_PROVIDER_UNCONFIGURED ->
                "Cloud backend LLM provider is unconfigured (${error.message}). " +
                    "Set an API key on the FastAPI server or load a local model.$localHint"

            CloudErrorCodes.AUTH_ERROR ->
                "Cloud backend authentication failed (${error.message}). Check Bearer token in Settings."

            CloudErrorCodes.INVALID_BACKEND_URL ->
                "Invalid cloud backend URL (${error.message}). Update the URL in Settings."

            else ->
                "Cloud research failed (${error.code}): ${error.message}$localHint"
        }
    }

    private fun buildStageLabel(stage: String, detail: String): String {
        val title = stage.replaceFirstChar { it.uppercaseChar() }
        return if (detail.isNotBlank()) "$title: $detail" else "$title..."
    }

    private suspend fun appendTelemetryRecord(
        turnId: String,
        rawPrompt: String,
        decision: RouteDecision,
        deviceContext: DeviceContext,
        metrics: InferenceMetrics,
        executionPath: ExecutionPath,
        modelId: String?,
        backend: String?,
        cascadeTriggered: Boolean = false,
        userDeepened: Boolean = false,
        localAttemptMs: Double? = null,
        cloudLatencyMs: Double? = null,
        actualCostUsd: Double? = null,
        isSimulated: Boolean = false,
    ) {
        withContext(ioDispatcher) {
            runCatching {
                val baseRecord = TelemetrySessionRecord.fromDecision(
                    sessionId = sessionId,
                    turnId = turnId,
                    promptForHash = rawPrompt,
                    decision = decision,
                    deviceContext = deviceContext,
                    metrics = metrics,
                    executionPath = executionPath.wireValue,
                    modelId = modelId,
                    backend = backend,
                    cascadeTriggered = cascadeTriggered,
                    userDeepened = userDeepened,
                    localAttemptMs = localAttemptMs,
                    cloudLatencyMs = cloudLatencyMs,
                    actualCostUsd = actualCostUsd,
                )
                val record = if (isSimulated) {
                    baseRecord.copy(provenance = PROVENANCE_SIMULATED)
                } else {
                    baseRecord
                }
                telemetryExporter.append(record)
            }
        }
    }

    companion object {
        const val DEFAULT_LOCAL_MAX_TOKENS: Int = 512
        const val DEFAULT_MAX_SOURCES: Int = 5
        const val DEFAULT_SEARCH_DEPTH: String = "basic"
        const val CLOUD_BACKEND_LABEL: String = "CLOUD"
        const val PROVENANCE_SIMULATED: String = "[SIMULATED]"
        const val LOCAL_SYSTEM_PROMPT: String =
            "You are a concise, helpful on-device AI assistant. Answer clearly and honestly; " +
                "if you lack up-to-date real-time information, state that explicitly."

        private val CORRUPTED_EARLY_ABORT_SIGNALS: Set<String> = setOf(
            StreamingCascadeSignal.EARLY_DEGENERATE_NON_ALNUM_PREFIX.wireValue,
            StreamingCascadeSignal.EARLY_REPETITION_LOOP.wireValue,
            StreamingCascadeSignal.EARLY_GENERATION_STALL.wireValue,
        )

        private const val NANOS_PER_MS: Double = 1_000_000.0
        private const val NANOS_PER_SEC: Double = 1_000_000_000.0

        fun newTurnId(): String =
            "turn_${UUID.randomUUID().toString().replace("-", "").take(12)}"
    }
}
