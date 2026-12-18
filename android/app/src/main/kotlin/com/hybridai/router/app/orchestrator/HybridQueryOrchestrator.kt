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
import com.hybridai.router.app.network.UsageMetricsDto
import com.hybridai.router.core.CascadeDecision
import com.hybridai.router.core.CloudExecutionMode
import com.hybridai.router.core.CoGenAction
import com.hybridai.router.core.CoGenPlan
import com.hybridai.router.core.ConversationSessionState
import com.hybridai.router.core.DeviceContext
import com.hybridai.router.core.ExpectedUtilityRouter
import com.hybridai.router.core.HybridRouterEngine
import com.hybridai.router.core.IntentClass
import com.hybridai.router.core.PayloadAwareRouterClassifier
import com.hybridai.router.core.PiiCategory
import com.hybridai.router.core.PolicyLevel
import com.hybridai.router.core.PrefixCascadeAction
import com.hybridai.router.core.PrefixCascadeUpdate
import com.hybridai.router.core.PrewarmHint
import com.hybridai.router.core.PrivacyMode
import com.hybridai.router.core.ReasonCode
import com.hybridai.router.core.RetrievedPublicFact
import com.hybridai.router.core.RouteDecision
import com.hybridai.router.core.RouterClassifier
import com.hybridai.router.core.RoutingTarget
import com.hybridai.router.core.SessionCacheRouter
import com.hybridai.router.core.SessionRouteDecision
import com.hybridai.router.core.StreamingCascadeMonitor
import com.hybridai.router.core.StreamingCascadeSignal
import com.hybridai.router.core.SubQueryCoGenPlanner
import com.hybridai.router.core.ThermalStatus
import com.hybridai.router.core.UtilityPreset
import com.hybridai.router.ondevice.EngineState
import com.hybridai.router.ondevice.LocalLlmEngine
import com.hybridai.router.ondevice.LocalStreamEvent
import com.hybridai.router.ondevice.PrefilledLocalSession
import com.hybridai.router.telemetry.InferenceMetrics
import com.hybridai.router.telemetry.InferenceMetricsTracker
import com.hybridai.router.telemetry.MonotonicClock
import com.hybridai.router.telemetry.SystemMonotonicClock
import com.hybridai.router.telemetry.TelemetryExporter
import com.hybridai.router.telemetry.TelemetrySessionRecord
import com.hybridai.router.telemetry.TurnMetricsHandle
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import java.util.Locale
import java.util.UUID
import java.util.concurrent.atomic.AtomicReference

/**
 * End-to-end hybrid on-device + cloud query orchestrator.
 *
 * Strictly depends on the [LocalLlmEngine] abstraction seam and coordinates:
 * 1. Live [DeviceContext] collection + optional non-mutating [DemoTelemetryOverride]
 * 2. On-device 7-level routing via [HybridRouterEngine], v2 [ExpectedUtilityRouter],
 *    v3 [SessionCacheRouter] + [PayloadAwareRouterClassifier], and canonical baselines
 * 3. Hard privacy guarantees (`F13`) and offline/captive-portal safety (`F10`)
 * 4. Streaming local inference, single-hop L7 cascading (`F7`) + early-abort (`F25`),
 *    3-tier cloud SSE (`F24`) with safe local fallback (`F1`), and explicit user "Deepen in Cloud" (`F8`)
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
    private val payloadAwareClassifierProvider: suspend () -> PayloadAwareRouterClassifier? = { null },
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
        payloadAwareClassifier: PayloadAwareRouterClassifier? = null,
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
        payloadAwareClassifierProvider = { payloadAwareClassifier },
    )

    private val safeSessionStateId: String = sessionId.trim().ifEmpty { "default" }
    private val sessionLock = Any()
    private var sessionState: ConversationSessionState = ConversationSessionState.initial(
        sessionId = safeSessionStateId,
    )
    private var lastSessionTurnNanos: Long? = null
    private var cachedCloudTurns: Int = 0

    fun resetSessionState() {
        synchronized(sessionLock) {
            sessionState = ConversationSessionState.initial(sessionId = safeSessionStateId)
            lastSessionTurnNanos = null
            cachedCloudTurns = 0
        }
    }

    fun currentSessionState(): ConversationSessionState = synchronized(sessionLock) {
        sessionState
    }

    fun sessionCacheTurnCount(): Int = synchronized(sessionLock) {
        if (sessionState.cachedCloudPrefixTokens > 0) cachedCloudTurns else 0
    }

    private data class StrategyRoutingMeta(
        val strategy: RoutingStrategy = RoutingStrategy.V1_STATIC_ML,
        val cloudExecutionMode: CloudExecutionMode? = null,
        val cacheHitExpected: Boolean? = null,
        val prewarmHint: PrewarmHint? = null,
        val coGenPlan: CoGenPlan? = null,
    )

    private data class StrategyRoutingResult(
        val decision: RouteDecision,
        val meta: StrategyRoutingMeta,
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
        routingStrategy: RoutingStrategy = RoutingStrategy.V1_STATIC_ML,
    ): QueryExecutionUpdate {
        val routerEngine = routerEngineProvider()
        val effectiveContext = withContext(ioDispatcher) {
            demoOverride.applyTo(deviceContextProvider())
        }

        val turnMetrics = withContext(defaultDispatcher) {
            metricsTracker.startTurn()
        }
        val strategyResult = withContext(defaultDispatcher) {
            routeWithStrategy(
                routerEngine = routerEngine,
                routingStrategy = routingStrategy,
                rawPrompt = rawPrompt,
                privacyMode = privacyMode,
                effectiveContext = effectiveContext,
                enableCascade = enableCascade,
                turnId = turnId,
            )
        }
        val decision = strategyResult.decision
        val meta = strategyResult.meta
        val measuredRouterMs = turnMetrics.markRoutingComplete()
        if (measuredRouterMs <= 0.0 && decision.routerLatencyMs > 0.0) {
            turnMetrics.recordRouterLatencyMs(decision.routerLatencyMs)
        }

        val activeCoGenSplitPlan: CoGenPlan? = meta.coGenPlan?.takeIf { plan ->
            meta.strategy == RoutingStrategy.CO_GEN_SPLIT &&
                plan.action == CoGenAction.CO_GENERATE_SPLIT &&
                plan.allSubqueriesVerifiedClean &&
                plan.publicSubqueries.isNotEmpty() &&
                decision.target !in TERMINAL_NON_CLOUD_TARGETS &&
                decision.primaryReason != ReasonCode.OFFLINE_FORCED_LOCAL
        }

        val initialStage = when {
            activeCoGenSplitPlan != null -> {
                val n = activeCoGenSplitPlan.publicSubqueries.size
                "Planning verified privacy split ($n public lookup${if (n == 1) "" else "s"})..."
            }

            decision.target == RoutingTarget.LOCAL || decision.target == RoutingTarget.LOCAL_THEN_CASCADE ->
                "Generating on-device..."

            decision.target == RoutingTarget.CLOUD -> if (meta.cloudExecutionMode == CloudExecutionMode.CLOUD_DIRECT_LLM) {
                "Connecting to cloud direct LLM..."
            } else {
                "Connecting to cloud research agent..."
            }

            else -> null
        }
        onUpdate(
            QueryExecutionUpdate(
                turnId = turnId,
                phase = TurnPhase.ROUTED,
                decision = decision,
                deviceContext = effectiveContext,
                executionPath = if (activeCoGenSplitPlan != null) ExecutionPath.CO_GEN_SPLIT else null,
                streamingStage = initialStage,
                warnings = decision.warnings,
                isStreaming = initialStage != null,
                routingStrategy = meta.strategy,
                cloudExecutionMode = meta.cloudExecutionMode,
                cacheHitExpected = meta.cacheHitExpected,
                prewarmHint = meta.prewarmHint,
                coGenPublicSubQueries = activeCoGenSplitPlan?.publicSubqueries?.map { it.query }.orEmpty(),
                coGenTokenReductionPct = activeCoGenSplitPlan?.outboundTokenReductionPct,
                coGenPrivacyVerifiedClean = activeCoGenSplitPlan?.allSubqueriesVerifiedClean,
                coGenQuasiIdentifiersDetected = meta.coGenPlan?.quasiIdentifiersDetected.orEmpty(),
            ),
        )

        if (activeCoGenSplitPlan != null) {
            return runCoGenSplit(
                turnId = turnId,
                rawPrompt = rawPrompt,
                plan = activeCoGenSplitPlan,
                decision = decision,
                effectiveContext = effectiveContext,
                demoOverride = demoOverride,
                turnMetrics = turnMetrics,
                maxSources = maxSources,
                searchDepth = searchDepth,
                minFreeRamMb = routerEngine.policyDefaults.thresholds.minFreeRamMb,
                meta = meta,
                onUpdate = onUpdate,
            )
        }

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
                meta = meta,
                onUpdate = onUpdate,
            )

            RoutingTarget.LOCAL -> runLocalOnly(
                turnId = turnId,
                rawPrompt = rawPrompt,
                decision = decision,
                effectiveContext = effectiveContext,
                turnMetrics = turnMetrics,
                isSimulated = demoOverride.isSimulated,
                meta = meta,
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
                meta = meta,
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
                meta = meta,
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
        routingStrategy: RoutingStrategy = RoutingStrategy.V1_STATIC_ML,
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
                routingStrategy = routingStrategy,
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
                routingStrategy = routingStrategy,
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
                    routingStrategy = routingStrategy,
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

        val deepenCloudMode = routerEngine.recommendCloudExecutionMode(
            decision = deepenedDecision,
            isUserDeepen = true,
        )
        val deepenMeta = StrategyRoutingMeta(
            strategy = routingStrategy,
            cloudExecutionMode = deepenCloudMode.takeUnless { it == CloudExecutionMode.NONE },
        )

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
                routingStrategy = deepenMeta.strategy,
                cloudExecutionMode = deepenMeta.cloudExecutionMode,
            ),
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
            meta = deepenMeta,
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
                routingStrategy = deepenMeta.strategy,
                cloudExecutionMode = deepenMeta.cloudExecutionMode,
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
                routingStrategy = deepenMeta.strategy,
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
            routingStrategy = routingStrategy,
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
        routingStrategy: RoutingStrategy = RoutingStrategy.V1_STATIC_ML,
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
        routingStrategy = routingStrategy,
    )

    private suspend fun handleTerminalGuard(
        turnId: String,
        rawPrompt: String,
        decision: RouteDecision,
        effectiveContext: DeviceContext,
        turnMetrics: TurnMetricsHandle,
        isSimulated: Boolean,
        meta: StrategyRoutingMeta,
        onUpdate: (QueryExecutionUpdate) -> Unit,
    ): QueryExecutionUpdate {
        val metrics = withContext(defaultDispatcher) { turnMetrics.finish() }
        val (path, message) = when (decision.target) {
            RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL -> {
                val msg = if (meta.strategy == RoutingStrategy.CO_GEN_SPLIT) {
                    decision.explanation.ifBlank {
                        "Co-Gen Split requires a loaded on-device model to keep private details local. " +
                            "Load an on-device model in Settings."
                    }
                } else {
                    val cats = decision.piiScan.categoriesDetected.joinToString(", ") { it.wireValue }
                    "Blocked by Strict Local privacy guard ($cats detected) with no loaded local model. " +
                        "Load an on-device model or switch to Redact-then-Cloud."
                }
                ExecutionPath.BLOCKED_PRIVACY_NO_LOCAL to msg
            }

            RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL -> {
                val isOnlineValidated = effectiveContext.network.isConnected && effectiveContext.network.isValidated
                val msg = if (meta.strategy == RoutingStrategy.ALWAYS_LOCAL && isOnlineValidated) {
                    decision.explanation.ifBlank {
                        "Always Local strategy requires a loaded on-device model (cloud routing is disabled)."
                    }
                } else if (meta.strategy == RoutingStrategy.CO_GEN_SPLIT && isOnlineValidated) {
                    decision.explanation.ifBlank {
                        "Co-Gen Split requires a loaded on-device model for local-only requests."
                    }
                } else {
                    "Unavailable offline: no validated network connection and no local model is loaded. " +
                        "Reconnect to the network or load an on-device model."
                }
                ExecutionPath.UNAVAILABLE_OFFLINE_NO_LOCAL to msg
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
            routingStrategy = meta.strategy,
            cloudExecutionMode = null,
            cacheHitExpected = meta.cacheHitExpected,
            prewarmHint = meta.prewarmHint,
            coGenQuasiIdentifiersDetected = meta.coGenPlan?.quasiIdentifiersDetected.orEmpty(),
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
            routingStrategy = meta.strategy,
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
        meta: StrategyRoutingMeta,
        onUpdate: (QueryExecutionUpdate) -> Unit,
    ): QueryExecutionUpdate {
        val localPrompt = decision.effectivePromptForLocal ?: rawPrompt
        val (localModelId, localBackend) = activeLocalModelMeta(effectiveContext)
        val quasiIds = meta.coGenPlan?.quasiIdentifiersDetected.orEmpty()
        val localRun = collectLocalStream(
            turnId = turnId,
            prompt = localPrompt,
            decision = decision,
            deviceContext = effectiveContext,
            phase = TurnPhase.STREAMING_LOCAL,
            executionPathHint = ExecutionPath.LOCAL,
            modelId = localModelId,
            backend = localBackend,
            meta = meta,
            onUpdate = onUpdate,
            coGenQuasiIdentifiersDetected = quasiIds,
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
            val canDeepen = meta.strategy != RoutingStrategy.ALWAYS_LOCAL &&
                !(meta.strategy == RoutingStrategy.CO_GEN_SPLIT && !decision.cloudAllowed) &&
                !completed.cancelled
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
                canDeepenInCloud = canDeepen,
                isStreaming = false,
                cancelled = completed.cancelled,
                warnings = warnings,
                routingStrategy = meta.strategy,
                cloudExecutionMode = null,
                cacheHitExpected = meta.cacheHitExpected,
                prewarmHint = meta.prewarmHint,
                coGenQuasiIdentifiersDetected = quasiIds,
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
                routingStrategy = meta.strategy,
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
        val canOfferDeepen = meta.strategy != RoutingStrategy.ALWAYS_LOCAL &&
            decision.cloudAllowed &&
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
            routingStrategy = meta.strategy,
            cloudExecutionMode = null,
            cacheHitExpected = meta.cacheHitExpected,
            prewarmHint = meta.prewarmHint,
            coGenQuasiIdentifiersDetected = quasiIds,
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
            routingStrategy = meta.strategy,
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
        meta: StrategyRoutingMeta,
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
                meta = meta.copy(cloudExecutionMode = null),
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

        val cloudExecutionMode = meta.cloudExecutionMode ?: routerEngine.recommendCloudExecutionMode(decision)
        val effectiveMeta = meta.copy(
            cloudExecutionMode = cloudExecutionMode.takeUnless { it == CloudExecutionMode.NONE },
        )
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
            meta = effectiveMeta,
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
                routingStrategy = effectiveMeta.strategy,
                cloudExecutionMode = effectiveMeta.cloudExecutionMode,
                cacheHitExpected = effectiveMeta.cacheHitExpected,
                prewarmHint = effectiveMeta.prewarmHint,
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
                routingStrategy = effectiveMeta.strategy,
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
                    routingStrategy = effectiveMeta.strategy,
                    cloudExecutionMode = effectiveMeta.cloudExecutionMode,
                    cacheHitExpected = effectiveMeta.cacheHitExpected,
                    prewarmHint = effectiveMeta.prewarmHint,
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
                meta = effectiveMeta,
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
                    routingStrategy = effectiveMeta.strategy,
                    cloudExecutionMode = effectiveMeta.cloudExecutionMode,
                    cacheHitExpected = effectiveMeta.cacheHitExpected,
                    prewarmHint = effectiveMeta.prewarmHint,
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
                    routingStrategy = effectiveMeta.strategy,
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
            routingStrategy = effectiveMeta.strategy,
            cloudExecutionMode = effectiveMeta.cloudExecutionMode,
            cacheHitExpected = effectiveMeta.cacheHitExpected,
            prewarmHint = effectiveMeta.prewarmHint,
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
            routingStrategy = effectiveMeta.strategy,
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
        meta: StrategyRoutingMeta,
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
            meta = meta,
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
                routingStrategy = meta.strategy,
                cloudExecutionMode = null,
                cacheHitExpected = meta.cacheHitExpected,
                prewarmHint = meta.prewarmHint,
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
                routingStrategy = meta.strategy,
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
                routingStrategy = meta.strategy,
                cloudExecutionMode = null,
                cacheHitExpected = meta.cacheHitExpected,
                prewarmHint = meta.prewarmHint,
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
                routingStrategy = meta.strategy,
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
                    routingStrategy = meta.strategy,
                    cloudExecutionMode = null,
                    cacheHitExpected = meta.cacheHitExpected,
                    prewarmHint = meta.prewarmHint,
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
                    routingStrategy = meta.strategy,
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
                routingStrategy = meta.strategy,
                cloudExecutionMode = null,
                cacheHitExpected = meta.cacheHitExpected,
                prewarmHint = meta.prewarmHint,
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
                routingStrategy = meta.strategy,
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
        val cascadeCloudMode = routerEngine.recommendCloudExecutionMode(
            decision = escalatedDecision,
            isCascadeEscalation = true,
        )
        val escalatedMeta = meta.copy(
            cloudExecutionMode = cascadeCloudMode.takeUnless { it == CloudExecutionMode.NONE },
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
                routingStrategy = escalatedMeta.strategy,
                cloudExecutionMode = escalatedMeta.cloudExecutionMode,
                cacheHitExpected = escalatedMeta.cacheHitExpected,
                prewarmHint = escalatedMeta.prewarmHint,
            ),
        )

        val piiRedacted = decision.piiScan.hasPii && decision.privacyMode != PrivacyMode.ALLOW_CLOUD
        val redactedCategories = if (piiRedacted) decision.piiScan.categoriesDetected else emptyList()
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
            meta = escalatedMeta,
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
                routingStrategy = escalatedMeta.strategy,
                cloudExecutionMode = escalatedMeta.cloudExecutionMode,
                cacheHitExpected = escalatedMeta.cacheHitExpected,
                prewarmHint = escalatedMeta.prewarmHint,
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
                routingStrategy = escalatedMeta.strategy,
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
                routingStrategy = escalatedMeta.strategy,
                cloudExecutionMode = escalatedMeta.cloudExecutionMode,
                cacheHitExpected = escalatedMeta.cacheHitExpected,
                prewarmHint = escalatedMeta.prewarmHint,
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
                routingStrategy = escalatedMeta.strategy,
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
            routingStrategy = escalatedMeta.strategy,
            cloudExecutionMode = escalatedMeta.cloudExecutionMode,
            cacheHitExpected = escalatedMeta.cacheHitExpected,
            prewarmHint = escalatedMeta.prewarmHint,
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
            routingStrategy = escalatedMeta.strategy,
        )
        onUpdate(failedUpdate)
        return failedUpdate
    }

    private suspend fun runCoGenSplit(
        turnId: String,
        rawPrompt: String,
        plan: CoGenPlan,
        decision: RouteDecision,
        effectiveContext: DeviceContext,
        demoOverride: DemoTelemetryOverride,
        turnMetrics: TurnMetricsHandle,
        maxSources: Int,
        searchDepth: String,
        minFreeRamMb: Int,
        meta: StrategyRoutingMeta,
        onUpdate: (QueryExecutionUpdate) -> Unit,
    ): QueryExecutionUpdate {
        val subQueries = plan.publicSubqueries
        if (!plan.allSubqueriesVerifiedClean || subQueries.isEmpty() || subQueries.any { !it.privacyAudit.isClean }) {
            return runLocalOnly(
                turnId = turnId,
                rawPrompt = rawPrompt,
                decision = decision.copy(
                    primaryReason = ReasonCode.PRIVACY_PII_FORCED_LOCAL,
                    policyLevelTriggered = PolicyLevel.L2_PRIVACY_GUARD,
                    cloudAllowed = false,
                    outboundQuery = null,
                ),
                effectiveContext = effectiveContext,
                turnMetrics = turnMetrics,
                isSimulated = demoOverride.isSimulated,
                meta = meta.copy(cloudExecutionMode = null),
                onUpdate = onUpdate,
            )
        }

        val subQueryTexts = subQueries.map { it.query }
        val quasiIds = plan.quasiIdentifiersDetected
        val (localModelId, localBackend) = activeLocalModelMeta(effectiveContext)
        val speculativeEligible = shouldSpeculativelyPrefillPrivateContext(
            rawPrompt = rawPrompt,
            deviceContext = effectiveContext,
            minFreeRamMb = minFreeRamMb,
        )
        val coGenWallStartNanos = clock.elapsedRealtimeNanos()

        return coroutineScope {
            var prefillDeferred: Deferred<PrefilledLocalSession?>? = null
            var prefilledSession: PrefilledLocalSession? = null
            val speculativeSessionRef = AtomicReference<PrefilledLocalSession?>(null)

            try {
                if (speculativeEligible) {
                    val privatePreface = buildCoGenPrivatePrefacePrompt(rawPrompt)
                    prefillDeferred = async(defaultDispatcher) {
                        try {
                            val session = localLlmEngine.preparePrefilledSession(
                                prefaceUserMessage = privatePreface,
                                systemPrompt = CO_GEN_LOCAL_SYNTHESIS_SYSTEM_PROMPT,
                                maxTokens = DEFAULT_LOCAL_MAX_TOKENS,
                            )
                            if (session != null) {
                                speculativeSessionRef.set(session)
                                if (!isActive) {
                                    withContext(NonCancellable) {
                                        runCatching { session.discard() }
                                    }
                                    return@async null
                                }
                            }
                            session
                        } catch (ce: CancellationException) {
                            throw ce
                        } catch (_: Throwable) {
                            null
                        }
                    }
                }

                // Stage 1: Cloud Minimal Public Sub-Query Lookup (verified zero-PII / zero-quasi-ID only),
                // executing CONCURRENTLY with on-device private-context KV-cache prefill when eligible.
                val retrievedFacts = ArrayList<RetrievedPublicFact>(subQueries.size)
                val mergedCitations = ArrayList<CitationDto>()
                val seenCitationUrls = HashSet<String>()
                val failedWarnings = ArrayList<String>()
                var totalCloudLatencyMs = 0.0
                var totalCloudCostUsd = 0.0
                var firstCloudTtftMs: Double? = null
                var lastCloudError: CloudApiError? = null
                var totalPromptTokens = 0
                var totalCompletionTokens = 0
                var totalTokens = 0
                var totalSearchQueries = 0
                var totalLlmCostUsd = 0.0
                var totalSearchCostUsd = 0.0
                var anyUsageEstimated = false
                var hasCloudUsage = false

                for ((idx, sq) in subQueries.withIndex()) {
                    currentCoroutineContext().ensureActive()
                    onUpdate(
                        QueryExecutionUpdate(
                            turnId = turnId,
                            phase = TurnPhase.STREAMING_CLOUD,
                            decision = decision,
                            deviceContext = effectiveContext,
                            executionPath = ExecutionPath.CO_GEN_SPLIT,
                            answer = "",
                            streamingStage = "Fetching verified public fact (${idx + 1}/${subQueries.size}): \"${sq.query}\"",
                            citations = mergedCitations.toList(),
                            subQueries = subQueryTexts,
                            isStreaming = true,
                            warnings = (decision.warnings + failedWarnings).distinct(),
                            routingStrategy = RoutingStrategy.CO_GEN_SPLIT,
                            cloudExecutionMode = CloudExecutionMode.CLOUD_WEB_RESEARCH,
                            coGenPublicSubQueries = subQueryTexts,
                            coGenTokenReductionPct = plan.outboundTokenReductionPct,
                            coGenPrivacyVerifiedClean = true,
                            coGenQuasiIdentifiersDetected = quasiIds,
                        ),
                    )

                    val ephemeralReqId = "ephemeral_${UUID.randomUUID().toString().replace("-", "").take(12)}"
                    val request = ResearchRequestDto(
                        requestId = ephemeralReqId,
                        query = sq.query,
                        privacyMode = PrivacyMode.REDACT_THEN_CLOUD, // constant wire value (never reveals local strict_local toggle)
                        piiRedacted = false,
                        redactedCategories = emptyList(),
                        maxSources = maxSources,
                        searchDepth = searchDepth,
                        enableWebSearch = true,
                        deviceContext = null, // ZERO device fingerprinting (no battery %, RAM MB, kbps, or modelId)
                        routeContext = null, // ZERO side-channel (no CO_GEN_PUBLIC_SUBQUERY label or private p_cloud)
                    )

                    val lookupStage = StageMetricsRecorder(clock)
                    var doneEvent: CloudStreamEvent.Done? = null
                    var errorEvent: CloudStreamEvent.Error? = null
                    try {
                        cloudClient.streamResearch(request).collect { event ->
                            when (event) {
                                is CloudStreamEvent.Status -> {
                                    onUpdate(
                                        QueryExecutionUpdate(
                                            turnId = turnId,
                                            phase = TurnPhase.STREAMING_CLOUD,
                                            decision = decision,
                                            deviceContext = effectiveContext,
                                            executionPath = ExecutionPath.CO_GEN_SPLIT,
                                            answer = "",
                                            streamingStage = "Public lookup (${idx + 1}/${subQueries.size}): ${
                                                buildStageLabel(event.stage, event.detail)
                                            }",
                                            citations = mergedCitations.toList(),
                                            subQueries = subQueryTexts,
                                            isStreaming = true,
                                            warnings = (decision.warnings + failedWarnings).distinct(),
                                            routingStrategy = RoutingStrategy.CO_GEN_SPLIT,
                                            cloudExecutionMode = CloudExecutionMode.CLOUD_WEB_RESEARCH,
                                            coGenPublicSubQueries = subQueryTexts,
                                            coGenTokenReductionPct = plan.outboundTokenReductionPct,
                                            coGenPrivacyVerifiedClean = true,
                                            coGenQuasiIdentifiersDetected = quasiIds,
                                        ),
                                    )
                                }

                                is CloudStreamEvent.Sources,
                                is CloudStreamEvent.Delta,
                                -> {
                                    // Collect silently; never flash raw intermediate cloud fact dumps as the user answer.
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
                        val snap = lookupStage.snapshot()
                        val apiError = (t as? CloudApiException)?.apiError ?: CloudApiError(
                            code = CloudErrorCodes.NETWORK_ERROR,
                            message = t.message?.takeIf { it.isNotBlank() }
                                ?: "Unexpected cloud lookup error (${t::class.java.simpleName}).",
                            retryable = false,
                            requestId = request.requestId ?: turnId,
                            httpStatus = null,
                            isMidStream = false,
                        )
                        errorEvent = CloudStreamEvent.Error(error = apiError, clientTotalMs = snap.elapsedMs)
                    }

                    val done = doneEvent
                    if (done != null) {
                        val resp = done.response
                        totalCloudLatencyMs += done.clientTotalMs
                        if (firstCloudTtftMs == null && done.clientTtftMs != null) {
                            firstCloudTtftMs = done.clientTtftMs
                        }
                        totalCloudCostUsd += resp.usage.totalCostUsd
                        totalPromptTokens += resp.usage.promptTokens
                        totalCompletionTokens += resp.usage.completionTokens
                        totalTokens += resp.usage.totalTokens
                        totalSearchQueries += resp.usage.searchQueriesCount
                        totalLlmCostUsd += resp.usage.llmCostUsd
                        totalSearchCostUsd += resp.usage.searchCostUsd
                        if (resp.usage.usageEstimated) anyUsageEstimated = true
                        hasCloudUsage = true

                        for (citation in resp.citations) {
                            val urlKey = citation.url.trim()
                            if (urlKey.isEmpty() || seenCitationUrls.add(urlKey)) {
                                mergedCitations.add(citation.copy(index = mergedCitations.size + 1))
                            }
                        }

                        val summary = resp.answer.trim()
                        if (summary.isNotEmpty()) {
                            retrievedFacts.add(
                                RetrievedPublicFact(
                                    query = sq.query,
                                    summary = summary,
                                    citations = resp.citations.map { it.url }.filter { it.isNotBlank() },
                                ),
                            )
                        } else {
                            failedWarnings.add("Public fact lookup #${idx + 1} returned an empty summary.")
                        }
                    } else {
                        val err = errorEvent
                        totalCloudLatencyMs += err?.clientTotalMs ?: lookupStage.snapshot().elapsedMs
                        lastCloudError = err?.error
                        val detail = err?.error?.let { "${it.code}: ${it.message}" } ?: "stream did not complete"
                        failedWarnings.add("Public fact lookup #${idx + 1} failed ($detail).")
                    }
                }

                currentCoroutineContext().ensureActive()

                // Fallback if ALL cloud sub-queries failed: discard any speculative prefill cleanly
                // and answer locally on rawPrompt without leaking PII.
                if (retrievedFacts.isEmpty()) {
                    withContext(NonCancellable) {
                        prefillDeferred?.cancel()
                        runCatching { prefillDeferred?.join() }
                        speculativeSessionRef.getAndSet(null)?.let { staleSession ->
                            runCatching { staleSession.discard() }
                        }
                    }

                    val fallbackNotice = if (lastCloudError != null) {
                        "Cloud public fact lookup failed (${lastCloudError.code}: ${lastCloudError.message}). " +
                            "Falling back to local-only synthesis."
                    } else {
                        "Cloud public fact lookup unavailable. Falling back to local-only synthesis."
                    }
                    val fallbackWarnings = (decision.warnings + failedWarnings + fallbackNotice).distinct()
                    val fallbackDecision = decision.copy(warnings = fallbackWarnings)
                    val fallbackStage = "Cloud lookup failed — answering strictly on-device..."
                    onUpdate(
                        QueryExecutionUpdate(
                            turnId = turnId,
                            phase = TurnPhase.FALLBACK_LOCAL,
                            decision = fallbackDecision,
                            deviceContext = effectiveContext,
                            executionPath = ExecutionPath.LOCAL_FALLBACK,
                            streamingStage = fallbackStage,
                            cloudLatencyMs = totalCloudLatencyMs,
                            modelId = localModelId,
                            backend = localBackend,
                            isStreaming = true,
                            warnings = fallbackWarnings,
                            cloudError = lastCloudError,
                            routingStrategy = RoutingStrategy.CO_GEN_SPLIT,
                            cloudExecutionMode = CloudExecutionMode.CLOUD_WEB_RESEARCH,
                            coGenPublicSubQueries = subQueryTexts,
                            coGenTokenReductionPct = plan.outboundTokenReductionPct,
                            coGenPrivacyVerifiedClean = true,
                            coGenGroundedSynthesisUsed = false,
                            coGenQuasiIdentifiersDetected = quasiIds,
                        ),
                    )

                    val fallbackRun = collectLocalStream(
                        turnId = turnId,
                        prompt = rawPrompt,
                        decision = fallbackDecision,
                        deviceContext = effectiveContext,
                        phase = TurnPhase.FALLBACK_LOCAL,
                        executionPathHint = ExecutionPath.LOCAL_FALLBACK,
                        modelId = localModelId,
                        backend = localBackend,
                        meta = meta,
                        onUpdate = onUpdate,
                        streamingStageLabel = fallbackStage,
                        subQueries = subQueryTexts,
                        coGenPublicSubQueries = subQueryTexts,
                        coGenTokenReductionPct = plan.outboundTokenReductionPct,
                        coGenPrivacyVerifiedClean = true,
                        coGenQuasiIdentifiersDetected = quasiIds,
                    )

                    val localCompleted = fallbackRun.completedEvent
                    if (localCompleted != null) {
                        val rawMetrics = withContext(defaultDispatcher) { turnMetrics.finish() }
                        val baseLocalMetrics = reconcileLocalMetrics(
                            turnMetricsBase = rawMetrics,
                            stageMetrics = fallbackRun.stageMetrics,
                            completed = localCompleted,
                            localAttemptMs = fallbackRun.localAttemptMs,
                        )
                        val combinedTotalMs = maxOf(
                            baseLocalMetrics.totalLatencyMs,
                            baseLocalMetrics.routerLatencyMs + totalCloudLatencyMs + fallbackRun.localAttemptMs,
                        )
                        val metrics = baseLocalMetrics.copy(
                            ttftMs = baseLocalMetrics.ttftMs?.coerceIn(0.0, combinedTotalMs),
                            totalLatencyMs = combinedTotalMs,
                        )
                        val finalWarnings = buildList {
                            addAll(fallbackWarnings)
                            if (localCompleted.cancelled) add("Generation cancelled by user.")
                        }.distinct()
                        val fallbackUpdate = QueryExecutionUpdate(
                            turnId = turnId,
                            phase = TurnPhase.COMPLETED,
                            decision = decision.copy(warnings = finalWarnings),
                            deviceContext = effectiveContext,
                            executionPath = ExecutionPath.LOCAL_FALLBACK,
                            answer = localCompleted.fullText,
                            subQueries = subQueryTexts,
                            searchStatus = "co_gen_cloud_failed",
                            metrics = metrics,
                            localAttemptMs = fallbackRun.localAttemptMs,
                            cloudLatencyMs = totalCloudLatencyMs,
                            localTtftMs = localCompleted.ttftMs ?: metrics.ttftMs,
                            actualCostUsd = totalCloudCostUsd,
                            modelId = localModelId,
                            backend = localBackend,
                            canDeepenInCloud = false,
                            isStreaming = false,
                            cancelled = localCompleted.cancelled,
                            warnings = finalWarnings,
                            cloudError = lastCloudError,
                            routingStrategy = RoutingStrategy.CO_GEN_SPLIT,
                            cloudExecutionMode = CloudExecutionMode.CLOUD_WEB_RESEARCH,
                            coGenPublicSubQueries = subQueryTexts,
                            coGenTokenReductionPct = plan.outboundTokenReductionPct,
                            coGenPrivacyVerifiedClean = true,
                            coGenGroundedSynthesisUsed = false,
                            coGenQuasiIdentifiersDetected = quasiIds,
                        )
                        appendTelemetryRecord(
                            turnId = turnId,
                            rawPrompt = rawPrompt,
                            decision = decision.copy(warnings = finalWarnings),
                            deviceContext = effectiveContext,
                            metrics = metrics,
                            executionPath = ExecutionPath.LOCAL_FALLBACK,
                            modelId = localModelId,
                            backend = localBackend,
                            localAttemptMs = fallbackRun.localAttemptMs,
                            cloudLatencyMs = totalCloudLatencyMs,
                            actualCostUsd = totalCloudCostUsd,
                            isSimulated = demoOverride.isSimulated,
                            routingStrategy = RoutingStrategy.CO_GEN_SPLIT,
                        )
                        onUpdate(fallbackUpdate)
                        return@coroutineScope fallbackUpdate
                    }

                    val err = fallbackRun.errorEvent
                    val rawMetrics = withContext(defaultDispatcher) { turnMetrics.finish() }
                    val combinedTotalMs = maxOf(
                        rawMetrics.totalLatencyMs,
                        rawMetrics.routerLatencyMs + totalCloudLatencyMs + fallbackRun.localAttemptMs,
                    )
                    val metrics = rawMetrics.copy(
                        ttftMs = fallbackRun.stageMetrics.ttftMs?.coerceIn(0.0, combinedTotalMs),
                        totalLatencyMs = combinedTotalMs,
                        tokensGenerated = fallbackRun.stageMetrics.tokensGenerated,
                        decodeTokensPerSec = fallbackRun.stageMetrics.decodeTokensPerSec,
                    )
                    val errorMsg = if (err != null) {
                        "On-device fallback failed (${err.code}): ${err.message}"
                    } else {
                        "On-device fallback ended without producing a response."
                    }
                    val localErrUpdate = QueryExecutionUpdate(
                        turnId = turnId,
                        phase = TurnPhase.COMPLETED,
                        decision = fallbackDecision,
                        deviceContext = effectiveContext,
                        executionPath = ExecutionPath.LOCAL_ERROR,
                        answer = fallbackRun.accumulatedText,
                        subQueries = subQueryTexts,
                        metrics = metrics,
                        localAttemptMs = fallbackRun.localAttemptMs,
                        cloudLatencyMs = totalCloudLatencyMs,
                        localTtftMs = metrics.ttftMs,
                        actualCostUsd = totalCloudCostUsd,
                        modelId = localModelId,
                        backend = localBackend,
                        canDeepenInCloud = false,
                        isStreaming = false,
                        warnings = fallbackWarnings,
                        errorMessage = errorMsg,
                        cloudError = lastCloudError,
                        routingStrategy = RoutingStrategy.CO_GEN_SPLIT,
                        cloudExecutionMode = CloudExecutionMode.CLOUD_WEB_RESEARCH,
                        coGenPublicSubQueries = subQueryTexts,
                        coGenTokenReductionPct = plan.outboundTokenReductionPct,
                        coGenPrivacyVerifiedClean = true,
                        coGenGroundedSynthesisUsed = false,
                        coGenQuasiIdentifiersDetected = quasiIds,
                    )
                    appendTelemetryRecord(
                        turnId = turnId,
                        rawPrompt = rawPrompt,
                        decision = fallbackDecision,
                        deviceContext = effectiveContext,
                        metrics = metrics,
                        executionPath = ExecutionPath.LOCAL_ERROR,
                        modelId = localModelId,
                        backend = localBackend,
                        localAttemptMs = fallbackRun.localAttemptMs,
                        cloudLatencyMs = totalCloudLatencyMs,
                        actualCostUsd = totalCloudCostUsd,
                        isSimulated = demoOverride.isSimulated,
                        routingStrategy = RoutingStrategy.CO_GEN_SPLIT,
                    )
                    onUpdate(localErrUpdate)
                    return@coroutineScope localErrUpdate
                }

                // Stage 2: Private On-Device Grounded Synthesis (warm KV-cache if speculative prefill succeeded).
                prefilledSession = try {
                    prefillDeferred?.await()
                } catch (ce: CancellationException) {
                    throw ce
                } catch (_: Throwable) {
                    null
                }
                val warmSession = prefilledSession?.takeIf { it.isAlive }
                val useWarmPrefill = warmSession != null
                val prefillMs: Double? = warmSession?.prefillLatencyMs
                val overlapSavedMs: Double? = if (warmSession != null) {
                    minOf(warmSession.prefillLatencyMs, totalCloudLatencyMs).coerceAtLeast(0.0)
                } else {
                    null
                }
                if (!useWarmPrefill && prefilledSession != null) {
                    withContext(NonCancellable) {
                        runCatching { prefilledSession.discard() }
                    }
                    prefilledSession = null
                }

                val synthesisPrompt = if (useWarmPrefill) {
                    buildCoGenWarmFollowUpPrompt(retrievedFacts = retrievedFacts)
                } else {
                    SubQueryCoGenPlanner.buildLocalSynthesisPrompt(
                        rawPrompt = rawPrompt,
                        retrievedFacts = retrievedFacts,
                    )
                }
                val synthesisWarnings = (decision.warnings + failedWarnings).distinct()
                val synthesisDecision = decision.copy(warnings = synthesisWarnings)
                val synthesisStage = if (useWarmPrefill) {
                    "Synthesizing privately on-device with warm KV-cache (${retrievedFacts.size} live fact(s))..."
                } else {
                    "Synthesizing privately on-device with ${retrievedFacts.size} live fact(s)..."
                }
                val finalCitations = mergedCitations.toList()

                onUpdate(
                    QueryExecutionUpdate(
                        turnId = turnId,
                        phase = TurnPhase.STREAMING_LOCAL,
                        decision = synthesisDecision,
                        deviceContext = effectiveContext,
                        executionPath = ExecutionPath.CO_GEN_SPLIT,
                        answer = "",
                        streamingStage = synthesisStage,
                        citations = finalCitations,
                        subQueries = subQueryTexts,
                        cloudLatencyMs = totalCloudLatencyMs,
                        cloudTtftMs = firstCloudTtftMs,
                        modelId = localModelId,
                        backend = localBackend,
                        isStreaming = true,
                        warnings = synthesisWarnings,
                        routingStrategy = RoutingStrategy.CO_GEN_SPLIT,
                        cloudExecutionMode = CloudExecutionMode.CLOUD_WEB_RESEARCH,
                        coGenPublicSubQueries = subQueryTexts,
                        coGenTokenReductionPct = plan.outboundTokenReductionPct,
                        coGenPrivacyVerifiedClean = true,
                        coGenQuasiIdentifiersDetected = quasiIds,
                        coGenSpeculativePrefillUsed = useWarmPrefill,
                        coGenSpeculativePrefillMs = prefillMs,
                        coGenSpeculativeOverlapSavedMs = overlapSavedMs,
                    ),
                )

                val localRun = collectLocalStream(
                    turnId = turnId,
                    prompt = synthesisPrompt,
                    decision = synthesisDecision,
                    deviceContext = effectiveContext,
                    phase = TurnPhase.STREAMING_LOCAL,
                    executionPathHint = ExecutionPath.CO_GEN_SPLIT,
                    modelId = localModelId,
                    backend = localBackend,
                    meta = meta,
                    onUpdate = onUpdate,
                    systemPrompt = CO_GEN_LOCAL_SYNTHESIS_SYSTEM_PROMPT,
                    streamingStageLabel = synthesisStage,
                    citations = finalCitations,
                    subQueries = subQueryTexts,
                    coGenPublicSubQueries = subQueryTexts,
                    coGenTokenReductionPct = plan.outboundTokenReductionPct,
                    coGenPrivacyVerifiedClean = true,
                    coGenQuasiIdentifiersDetected = quasiIds,
                    prefilledSession = warmSession,
                    coGenSpeculativePrefillUsed = useWarmPrefill,
                    coGenSpeculativePrefillMs = prefillMs,
                    coGenSpeculativeOverlapSavedMs = overlapSavedMs,
                )

                val completed = localRun.completedEvent
                if (completed != null) {
                    val grounding = withContext(defaultDispatcher) {
                        SubQueryCoGenPlanner.verifyLocalSynthesisGrounding(
                            localOutput = completed.fullText,
                            retrievedFacts = retrievedFacts,
                        )
                    }
                    val wallElapsedMs =
                        ((clock.elapsedRealtimeNanos() - coGenWallStartNanos) / NANOS_PER_MS).coerceAtLeast(0.0)
                    val rawMetrics = withContext(defaultDispatcher) { turnMetrics.finish() }
                    val baseLocalMetrics = reconcileLocalMetrics(
                        turnMetricsBase = rawMetrics,
                        stageMetrics = localRun.stageMetrics,
                        completed = completed,
                        localAttemptMs = localRun.localAttemptMs,
                    )
                    val stage1WallMs = if (useWarmPrefill) {
                        maxOf(totalCloudLatencyMs, prefillMs ?: 0.0)
                    } else {
                        totalCloudLatencyMs
                    }
                    val combinedTotalMs = if (useWarmPrefill) {
                        maxOf(
                            rawMetrics.totalLatencyMs,
                            rawMetrics.routerLatencyMs + wallElapsedMs,
                            rawMetrics.routerLatencyMs + stage1WallMs + localRun.localAttemptMs,
                        )
                    } else {
                        maxOf(
                            baseLocalMetrics.totalLatencyMs,
                            baseLocalMetrics.routerLatencyMs + totalCloudLatencyMs + localRun.localAttemptMs,
                        )
                    }
                    val combinedTtftMs = (completed.ttftMs ?: localRun.stageMetrics.ttftMs)?.let { localTtft ->
                        (stage1WallMs + localTtft).coerceIn(0.0, combinedTotalMs)
                    }
                    val metrics = baseLocalMetrics.copy(
                        ttftMs = combinedTtftMs,
                        totalLatencyMs = combinedTotalMs,
                    )
                    val aggregatedUsage = if (hasCloudUsage) {
                        UsageMetricsDto(
                            promptTokens = totalPromptTokens,
                            completionTokens = totalCompletionTokens,
                            totalTokens = totalTokens,
                            searchQueriesCount = totalSearchQueries,
                            llmCostUsd = totalLlmCostUsd,
                            searchCostUsd = totalSearchCostUsd,
                            totalCostUsd = totalCloudCostUsd,
                            usageEstimated = anyUsageEstimated,
                        )
                    } else {
                        null
                    }
                    val finalWarnings = buildList {
                        addAll(synthesisWarnings)
                        if (completed.cancelled) add("Generation cancelled by user.")
                    }.distinct()
                    val completedUpdate = QueryExecutionUpdate(
                        turnId = turnId,
                        phase = TurnPhase.COMPLETED,
                        decision = decision.copy(warnings = finalWarnings),
                        deviceContext = effectiveContext,
                        executionPath = ExecutionPath.CO_GEN_SPLIT,
                        answer = completed.fullText,
                        citations = finalCitations,
                        subQueries = subQueryTexts,
                        searchStatus = if (failedWarnings.isEmpty()) "co_gen_verified" else "co_gen_partial",
                        usage = aggregatedUsage,
                        metrics = metrics,
                        localAttemptMs = localRun.localAttemptMs,
                        cloudLatencyMs = totalCloudLatencyMs,
                        localTtftMs = completed.ttftMs ?: localRun.stageMetrics.ttftMs,
                        cloudTtftMs = firstCloudTtftMs,
                        actualCostUsd = totalCloudCostUsd,
                        modelId = localModelId,
                        backend = localBackend,
                        canDeepenInCloud = false,
                        isStreaming = false,
                        cancelled = completed.cancelled,
                        warnings = finalWarnings,
                        cloudError = lastCloudError,
                        routingStrategy = RoutingStrategy.CO_GEN_SPLIT,
                        cloudExecutionMode = CloudExecutionMode.CLOUD_WEB_RESEARCH,
                        coGenPublicSubQueries = subQueryTexts,
                        coGenTokenReductionPct = plan.outboundTokenReductionPct,
                        coGenPrivacyVerifiedClean = true,
                        coGenGroundedSynthesisUsed = grounding.grounded,
                        coGenQuasiIdentifiersDetected = quasiIds,
                        coGenSpeculativePrefillUsed = useWarmPrefill,
                        coGenSpeculativePrefillMs = prefillMs,
                        coGenSpeculativeOverlapSavedMs = overlapSavedMs,
                    )
                    appendTelemetryRecord(
                        turnId = turnId,
                        rawPrompt = rawPrompt,
                        decision = decision.copy(warnings = finalWarnings),
                        deviceContext = effectiveContext,
                        metrics = metrics,
                        executionPath = ExecutionPath.CO_GEN_SPLIT,
                        modelId = localModelId,
                        backend = localBackend,
                        localAttemptMs = localRun.localAttemptMs,
                        cloudLatencyMs = totalCloudLatencyMs,
                        actualCostUsd = totalCloudCostUsd,
                        isSimulated = demoOverride.isSimulated,
                        routingStrategy = RoutingStrategy.CO_GEN_SPLIT,
                    )
                    onUpdate(completedUpdate)
                    return@coroutineScope completedUpdate
                }

                // Local synthesis failed: NEVER leak raw private prompt to cloud.
                val err = localRun.errorEvent
                val wallElapsedMs =
                    ((clock.elapsedRealtimeNanos() - coGenWallStartNanos) / NANOS_PER_MS).coerceAtLeast(0.0)
                val rawMetrics = withContext(defaultDispatcher) { turnMetrics.finish() }
                val combinedTotalMs = if (useWarmPrefill) {
                    val stage1WallMs = maxOf(totalCloudLatencyMs, prefillMs ?: 0.0)
                    maxOf(
                        rawMetrics.totalLatencyMs,
                        rawMetrics.routerLatencyMs + wallElapsedMs,
                        rawMetrics.routerLatencyMs + stage1WallMs + localRun.localAttemptMs,
                    )
                } else {
                    maxOf(
                        rawMetrics.totalLatencyMs,
                        rawMetrics.routerLatencyMs + totalCloudLatencyMs + localRun.localAttemptMs,
                    )
                }
                val metrics = rawMetrics.copy(
                    ttftMs = localRun.stageMetrics.ttftMs?.coerceIn(0.0, combinedTotalMs),
                    totalLatencyMs = combinedTotalMs,
                    tokensGenerated = localRun.stageMetrics.tokensGenerated,
                    decodeTokensPerSec = localRun.stageMetrics.decodeTokensPerSec,
                )
                val errorMessage = if (err != null) {
                    "On-device private synthesis failed (${err.code}): ${err.message}"
                } else {
                    "On-device private synthesis ended without producing a response."
                }
                val errorUpdate = QueryExecutionUpdate(
                    turnId = turnId,
                    phase = TurnPhase.COMPLETED,
                    decision = synthesisDecision,
                    deviceContext = effectiveContext,
                    executionPath = ExecutionPath.LOCAL_ERROR,
                    answer = localRun.accumulatedText,
                    citations = finalCitations,
                    subQueries = subQueryTexts,
                    metrics = metrics,
                    localAttemptMs = localRun.localAttemptMs,
                    cloudLatencyMs = totalCloudLatencyMs,
                    localTtftMs = metrics.ttftMs,
                    cloudTtftMs = firstCloudTtftMs,
                    actualCostUsd = totalCloudCostUsd,
                    modelId = localModelId,
                    backend = localBackend,
                    canDeepenInCloud = false,
                    isStreaming = false,
                    warnings = synthesisWarnings,
                    errorMessage = errorMessage,
                    cloudError = lastCloudError,
                    routingStrategy = RoutingStrategy.CO_GEN_SPLIT,
                    cloudExecutionMode = CloudExecutionMode.CLOUD_WEB_RESEARCH,
                    coGenPublicSubQueries = subQueryTexts,
                    coGenTokenReductionPct = plan.outboundTokenReductionPct,
                    coGenPrivacyVerifiedClean = true,
                    coGenGroundedSynthesisUsed = false,
                    coGenQuasiIdentifiersDetected = quasiIds,
                    coGenSpeculativePrefillUsed = useWarmPrefill,
                    coGenSpeculativePrefillMs = prefillMs,
                    coGenSpeculativeOverlapSavedMs = overlapSavedMs,
                )
                appendTelemetryRecord(
                    turnId = turnId,
                    rawPrompt = rawPrompt,
                    decision = synthesisDecision,
                    deviceContext = effectiveContext,
                    metrics = metrics,
                    executionPath = ExecutionPath.LOCAL_ERROR,
                    modelId = localModelId,
                    backend = localBackend,
                    localAttemptMs = localRun.localAttemptMs,
                    cloudLatencyMs = totalCloudLatencyMs,
                    actualCostUsd = totalCloudCostUsd,
                    isSimulated = demoOverride.isSimulated,
                    routingStrategy = RoutingStrategy.CO_GEN_SPLIT,
                )
                onUpdate(errorUpdate)
                errorUpdate
            } finally {
                withContext(NonCancellable) {
                    prefillDeferred?.cancel()
                    runCatching { prefillDeferred?.join() }
                    val refSession = speculativeSessionRef.getAndSet(null)
                    if (refSession != null) {
                        runCatching { refSession.discard() }
                    }
                    val awaitedSession = prefilledSession
                    if (awaitedSession != null && awaitedSession !== refSession) {
                        runCatching { awaitedSession.discard() }
                    }
                }
            }
        }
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
        meta: StrategyRoutingMeta = StrategyRoutingMeta(),
        onUpdate: (QueryExecutionUpdate) -> Unit,
        systemPrompt: String = LOCAL_SYSTEM_PROMPT,
        streamingStageLabel: String = "Generating on-device...",
        citations: List<CitationDto> = emptyList(),
        subQueries: List<String> = emptyList(),
        coGenPublicSubQueries: List<String> = emptyList(),
        coGenTokenReductionPct: Double? = null,
        coGenPrivacyVerifiedClean: Boolean? = null,
        coGenQuasiIdentifiersDetected: List<String> = emptyList(),
        prefilledSession: PrefilledLocalSession? = null,
        coGenSpeculativePrefillUsed: Boolean = false,
        coGenSpeculativePrefillMs: Double? = null,
        coGenSpeculativeOverlapSavedMs: Double? = null,
    ): LocalStreamRun {
        val stageRecorder = StageMetricsRecorder(clock)
        val buffer = StringBuilder()
        var completed: LocalStreamEvent.Completed? = null
        var error: LocalStreamEvent.Error? = null
        var earlyAbortUpdate: PrefixCascadeUpdate? = null
        var earlyAbortCascadeDecision: CascadeDecision? = null
        var earlyAbortStageMetrics: StageMetrics? = null

        try {
            val tokenFlow = if (prefilledSession != null) {
                prefilledSession.completeAndStream(
                    followUpPrompt = prompt,
                    maxTokens = DEFAULT_LOCAL_MAX_TOKENS,
                )
            } else {
                localLlmEngine.generateStream(
                    prompt = prompt,
                    systemPrompt = systemPrompt,
                    maxTokens = DEFAULT_LOCAL_MAX_TOKENS,
                )
            }
            tokenFlow.collect { event ->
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
                                streamingStage = streamingStageLabel,
                                citations = citations,
                                subQueries = subQueries,
                                modelId = modelId,
                                backend = backend,
                                isStreaming = true,
                                warnings = decision.warnings,
                                routingStrategy = meta.strategy,
                                cloudExecutionMode = meta.cloudExecutionMode,
                                cacheHitExpected = meta.cacheHitExpected,
                                prewarmHint = meta.prewarmHint,
                                coGenPublicSubQueries = coGenPublicSubQueries,
                                coGenTokenReductionPct = coGenTokenReductionPct,
                                coGenPrivacyVerifiedClean = coGenPrivacyVerifiedClean,
                                coGenQuasiIdentifiersDetected = coGenQuasiIdentifiersDetected,
                                coGenSpeculativePrefillUsed = coGenSpeculativePrefillUsed,
                                coGenSpeculativePrefillMs = coGenSpeculativePrefillMs,
                                coGenSpeculativeOverlapSavedMs = coGenSpeculativeOverlapSavedMs,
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
        meta: StrategyRoutingMeta = StrategyRoutingMeta(),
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
                                routingStrategy = meta.strategy,
                                cloudExecutionMode = meta.cloudExecutionMode,
                                cacheHitExpected = meta.cacheHitExpected,
                                prewarmHint = meta.prewarmHint,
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
                                routingStrategy = meta.strategy,
                                cloudExecutionMode = meta.cloudExecutionMode,
                                cacheHitExpected = meta.cacheHitExpected,
                                prewarmHint = meta.prewarmHint,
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
                        val deltaStage = if (request.enableWebSearch) {
                            "Streaming cited answer..."
                        } else {
                            "Streaming cloud direct LLM answer..."
                        }
                        onUpdate(
                            QueryExecutionUpdate(
                                turnId = turnId,
                                phase = TurnPhase.STREAMING_CLOUD,
                                decision = decision,
                                deviceContext = deviceContext,
                                executionPath = executionPathHint,
                                answer = draftBuffer.toString(),
                                streamingStage = deltaStage,
                                citations = latestCitations,
                                subQueries = latestSubQueries,
                                searchStatus = latestSearchStatus,
                                localAttemptMs = localAttemptMs,
                                cloudTtftMs = latestCloudTtftMs,
                                cascadeTriggered = cascadeTriggered,
                                userDeepened = userDeepened,
                                isStreaming = true,
                                warnings = decision.warnings,
                                routingStrategy = meta.strategy,
                                cloudExecutionMode = meta.cloudExecutionMode,
                                cacheHitExpected = meta.cacheHitExpected,
                                prewarmHint = meta.prewarmHint,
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

    private suspend fun routeWithStrategy(
        routerEngine: HybridRouterEngine,
        routingStrategy: RoutingStrategy,
        rawPrompt: String,
        privacyMode: PrivacyMode,
        effectiveContext: DeviceContext,
        enableCascade: Boolean,
        turnId: String,
    ): StrategyRoutingResult = when (routingStrategy) {
        RoutingStrategy.V1_STATIC_ML -> {
            val decision = routerEngine.route(
                query = rawPrompt,
                privacyMode = privacyMode,
                deviceContext = effectiveContext,
                enableCascade = enableCascade,
                requestId = turnId,
            )
            val cloudMode = if (decision.target == RoutingTarget.CLOUD) {
                routerEngine.recommendCloudExecutionMode(decision)
                    .takeUnless { it == CloudExecutionMode.NONE }
            } else {
                null
            }
            StrategyRoutingResult(
                decision = decision,
                meta = StrategyRoutingMeta(
                    strategy = RoutingStrategy.V1_STATIC_ML,
                    cloudExecutionMode = cloudMode,
                ),
            )
        }

        RoutingStrategy.V2_EXPECTED_UTILITY -> {
            val utilDecision = routerEngine.routeWithUtility(
                query = rawPrompt,
                privacyMode = privacyMode,
                deviceContext = effectiveContext,
                enableCascade = enableCascade,
                requestId = turnId,
                preset = UtilityPreset.BALANCED,
                earlyAbortEnabled = true,
            )
            val cloudMode = if (utilDecision.decision.target == RoutingTarget.CLOUD) {
                utilDecision.recommendedCloudMode.takeUnless { it == CloudExecutionMode.NONE }
            } else {
                null
            }
            StrategyRoutingResult(
                decision = utilDecision.decision,
                meta = StrategyRoutingMeta(
                    strategy = RoutingStrategy.V2_EXPECTED_UTILITY,
                    cloudExecutionMode = cloudMode,
                ),
            )
        }

        RoutingStrategy.V3_FULL_STACK -> routeV3FullStack(
            routerEngine = routerEngine,
            rawPrompt = rawPrompt,
            privacyMode = privacyMode,
            effectiveContext = effectiveContext,
            enableCascade = enableCascade,
            turnId = turnId,
        )

        RoutingStrategy.LOCAL_FIRST_CASCADE -> {
            val base = routerEngine.route(
                query = rawPrompt,
                privacyMode = privacyMode,
                deviceContext = effectiveContext,
                enableCascade = true,
                requestId = turnId,
            )
            val hardNonLocal = base.target in TERMINAL_NON_CLOUD_TARGETS ||
                !base.cloudAllowed ||
                base.primaryReason in HARD_UNRUNNABLE_OFFLOAD_REASONS
            if (hardNonLocal) {
                val cloudMode = if (base.target == RoutingTarget.CLOUD) {
                    routerEngine.recommendCloudExecutionMode(base)
                        .takeUnless { it == CloudExecutionMode.NONE }
                } else {
                    null
                }
                StrategyRoutingResult(
                    decision = base,
                    meta = StrategyRoutingMeta(
                        strategy = RoutingStrategy.LOCAL_FIRST_CASCADE,
                        cloudExecutionMode = cloudMode,
                    ),
                )
            } else {
                val (outbound, reasons, warnings) = resolveSafeOutboundQuery(rawPrompt, base)
                val pCloudStr = base.mlPrediction?.pCloud?.let {
                    String.format(Locale.ROOT, "%.3f", it)
                } ?: "n/a"
                val cascadeDecision = base.copy(
                    target = RoutingTarget.LOCAL_THEN_CASCADE,
                    primaryReason = ReasonCode.BORDERLINE_LOCAL_ATTEMPT_CASCADE,
                    reasonCodes = (listOf(ReasonCode.BORDERLINE_LOCAL_ATTEMPT_CASCADE) + reasons).distinct(),
                    warnings = warnings,
                    outboundQuery = outbound,
                    explanation = "Local-First Cascade strategy: attempting on-device inference first " +
                        "with streaming early-abort cascade (p_cloud=$pCloudStr).",
                )
                StrategyRoutingResult(
                    decision = cascadeDecision,
                    meta = StrategyRoutingMeta(
                        strategy = RoutingStrategy.LOCAL_FIRST_CASCADE,
                        cloudExecutionMode = null,
                    ),
                )
            }
        }

        RoutingStrategy.AVAILABILITY_HYBRID -> {
            val base = routerEngine.route(
                query = rawPrompt,
                privacyMode = privacyMode,
                deviceContext = effectiveContext,
                enableCascade = false,
                requestId = turnId,
            )
            if (base.target in TERMINAL_NON_CLOUD_TARGETS || !base.cloudAllowed) {
                StrategyRoutingResult(
                    decision = base,
                    meta = StrategyRoutingMeta(
                        strategy = RoutingStrategy.AVAILABILITY_HYBRID,
                        cloudExecutionMode = null,
                    ),
                )
            } else {
                val t = routerEngine.policyDefaults.thresholds
                val effThermal = effectiveContext.thermal.resolvedEffectiveStatus(
                    light = t.thermalHeadroomLight,
                    moderate = t.thermalHeadroomModerate,
                    severe = t.thermalHeadroomSevere,
                )
                val localCanRun = effectiveContext.localEngine.isLoaded &&
                    !effectiveContext.memory.lowMemory &&
                    effectiveContext.memory.availMemMb >= t.minFreeRamMb &&
                    effThermal.severity < t.thermalSevereMinStatus.severity &&
                    base.estimatedInputTokens <= t.maxLocalInputTokens
                if (localCanRun) {
                    val localReason = if (base.target == RoutingTarget.LOCAL) {
                        base.primaryReason
                    } else {
                        inferLocalReasonCode(base)
                    }
                    val localDecision = base.copy(
                        target = RoutingTarget.LOCAL,
                        primaryReason = localReason,
                        reasonCodes = listOf(localReason),
                        policyLevelTriggered = PolicyLevel.L6_ML_DECISION,
                        outboundQuery = null,
                        costEstimate = base.costEstimate.copy(expectedCostUsd = 0.0),
                        explanation = "Firebase-Style Availability Hybrid: local engine is loaded & healthy " +
                            "(${effectiveContext.memory.availMemMb} MB free, thermal=${effThermal.wireValue}); " +
                            "running on-device without ML pre-routing or cascade.",
                    )
                    StrategyRoutingResult(
                        decision = localDecision,
                        meta = StrategyRoutingMeta(
                            strategy = RoutingStrategy.AVAILABILITY_HYBRID,
                            cloudExecutionMode = null,
                        ),
                    )
                } else {
                    val (outbound, reasons, warnings) = resolveSafeOutboundQuery(rawPrompt, base)
                    val cloudCost = routerEngine.costEstimator.estimateForDecision(
                        target = RoutingTarget.CLOUD,
                        estimatedInputTokens = base.estimatedInputTokens,
                        pCloud = base.mlPrediction?.pCloud ?: 1.0,
                    )
                    val cloudDecision = base.copy(
                        target = RoutingTarget.CLOUD,
                        reasonCodes = reasons,
                        warnings = warnings,
                        outboundQuery = outbound,
                        costEstimate = cloudCost,
                        explanation = "Firebase-Style Availability Hybrid: local engine unavailable or constrained " +
                            "(${base.primaryReason.wireValue}); offloading to cloud web research.",
                    )
                    StrategyRoutingResult(
                        decision = cloudDecision,
                        meta = StrategyRoutingMeta(
                            strategy = RoutingStrategy.AVAILABILITY_HYBRID,
                            cloudExecutionMode = CloudExecutionMode.CLOUD_WEB_RESEARCH,
                        ),
                    )
                }
            }
        }

        RoutingStrategy.ALWAYS_LOCAL -> {
            val base = routerEngine.route(
                query = rawPrompt,
                privacyMode = privacyMode,
                deviceContext = effectiveContext,
                enableCascade = false,
                requestId = turnId,
            )
            if (base.target == RoutingTarget.REJECTED_INVALID_INPUT ||
                base.target == RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL
            ) {
                StrategyRoutingResult(
                    decision = base,
                    meta = StrategyRoutingMeta(
                        strategy = RoutingStrategy.ALWAYS_LOCAL,
                        cloudExecutionMode = null,
                    ),
                )
            } else if (effectiveContext.localEngine.isLoaded) {
                val preserveGuard = base.policyLevelTriggered == PolicyLevel.L2_PRIVACY_GUARD ||
                    base.policyLevelTriggered == PolicyLevel.L3_CONNECTIVITY_GUARD
                val primaryReason = if (preserveGuard) base.primaryReason else inferLocalReasonCode(base)
                val reasonCodes = if (preserveGuard) base.reasonCodes else listOf(primaryReason)
                val policyLevel = if (preserveGuard) base.policyLevelTriggered else PolicyLevel.L6_ML_DECISION
                val explanation = if (preserveGuard) {
                    "${base.explanation} [Always Local strategy: cloud disabled]"
                } else {
                    "Always Local strategy: strictly on-device inference (\$0 cloud; cloud disabled)."
                }
                val localDecision = base.copy(
                    target = RoutingTarget.LOCAL,
                    primaryReason = primaryReason,
                    reasonCodes = reasonCodes,
                    policyLevelTriggered = policyLevel,
                    cloudAllowed = false,
                    outboundQuery = null,
                    costEstimate = base.costEstimate.copy(expectedCostUsd = 0.0),
                    explanation = explanation,
                )
                StrategyRoutingResult(
                    decision = localDecision,
                    meta = StrategyRoutingMeta(
                        strategy = RoutingStrategy.ALWAYS_LOCAL,
                        cloudExecutionMode = null,
                    ),
                )
            } else {
                val unavailableDecision = base.copy(
                    target = RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL,
                    primaryReason = ReasonCode.UNAVAILABLE_OFFLINE_NO_LOCAL,
                    reasonCodes = listOf(ReasonCode.UNAVAILABLE_OFFLINE_NO_LOCAL, ReasonCode.LOCAL_ENGINE_UNAVAILABLE),
                    policyLevelTriggered = PolicyLevel.L4_DEVICE_HEALTH_GUARD,
                    cloudAllowed = false,
                    outboundQuery = null,
                    costEstimate = base.costEstimate.copy(expectedCostUsd = 0.0),
                    explanation = "Always Local strategy requires a loaded on-device model " +
                        "(cloud routing is disabled). Load an on-device model in Settings.",
                )
                StrategyRoutingResult(
                    decision = unavailableDecision,
                    meta = StrategyRoutingMeta(
                        strategy = RoutingStrategy.ALWAYS_LOCAL,
                        cloudExecutionMode = null,
                    ),
                )
            }
        }

        RoutingStrategy.ALWAYS_CLOUD_WEB -> {
            val base = routerEngine.route(
                query = rawPrompt,
                privacyMode = privacyMode,
                deviceContext = effectiveContext,
                enableCascade = false,
                requestId = turnId,
            )
            if (base.target in TERMINAL_NON_CLOUD_TARGETS || !base.cloudAllowed) {
                StrategyRoutingResult(
                    decision = base,
                    meta = StrategyRoutingMeta(
                        strategy = RoutingStrategy.ALWAYS_CLOUD_WEB,
                        cloudExecutionMode = null,
                    ),
                )
            } else {
                val (outbound, reasons, warnings) = resolveSafeOutboundQuery(rawPrompt, base)
                val cloudReason = if (base.target == RoutingTarget.CLOUD) {
                    base.primaryReason
                } else {
                    inferCloudReasonCode(base)
                }
                val cloudCost = routerEngine.costEstimator.estimateForDecision(
                    target = RoutingTarget.CLOUD,
                    estimatedInputTokens = base.estimatedInputTokens,
                    pCloud = base.mlPrediction?.pCloud ?: 1.0,
                )
                val cloudDecision = base.copy(
                    target = RoutingTarget.CLOUD,
                    primaryReason = cloudReason,
                    reasonCodes = (listOf(cloudReason) + reasons).distinct(),
                    warnings = warnings,
                    outboundQuery = outbound,
                    costEstimate = cloudCost,
                    explanation = "Always Cloud strategy: routing directly to cloud web research " +
                        "(honoring L1-L3 privacy & connectivity guards).",
                )
                StrategyRoutingResult(
                    decision = cloudDecision,
                    meta = StrategyRoutingMeta(
                        strategy = RoutingStrategy.ALWAYS_CLOUD_WEB,
                        cloudExecutionMode = CloudExecutionMode.CLOUD_WEB_RESEARCH,
                    ),
                )
            }
        }

        RoutingStrategy.CO_GEN_SPLIT -> {
            val base = routerEngine.route(
                query = rawPrompt,
                privacyMode = privacyMode,
                deviceContext = effectiveContext,
                enableCascade = false,
                requestId = turnId,
            )
            if (base.target == RoutingTarget.REJECTED_INVALID_INPUT) {
                StrategyRoutingResult(
                    decision = base,
                    meta = StrategyRoutingMeta(
                        strategy = RoutingStrategy.CO_GEN_SPLIT,
                        cloudExecutionMode = null,
                    ),
                )
            } else {
                val plan = SubQueryCoGenPlanner.plan(
                    rawPrompt = rawPrompt,
                    piiDetector = routerEngine.piiDetector,
                    maxSubqueries = 2,
                )
                when {
                    // Branch A: Verified private+freshness split.
                    plan.action == CoGenAction.CO_GENERATE_SPLIT &&
                        plan.allSubqueriesVerifiedClean &&
                        plan.publicSubqueries.isNotEmpty() -> {
                        val isOnlineValidated = effectiveContext.network.isConnected &&
                            effectiveContext.network.isValidated
                        val isLocalLoaded = effectiveContext.localEngine.isLoaded
                        if (!isLocalLoaded) {
                            val blockedDecision = base.copy(
                                target = RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL,
                                primaryReason = ReasonCode.BLOCKED_PRIVACY_NO_LOCAL,
                                reasonCodes = listOf(
                                    ReasonCode.BLOCKED_PRIVACY_NO_LOCAL,
                                    ReasonCode.LOCAL_ENGINE_UNAVAILABLE,
                                ),
                                policyLevelTriggered = PolicyLevel.L2_PRIVACY_GUARD,
                                cloudAllowed = false,
                                outboundQuery = null,
                                costEstimate = base.costEstimate.copy(expectedCostUsd = 0.0),
                                explanation = "Co-Gen Split requires a loaded on-device model to keep private " +
                                    "details local and synthesize live public facts safely. Load an on-device model in Settings.",
                            )
                            StrategyRoutingResult(
                                decision = blockedDecision,
                                meta = StrategyRoutingMeta(
                                    strategy = RoutingStrategy.CO_GEN_SPLIT,
                                    cloudExecutionMode = null,
                                    coGenPlan = plan,
                                ),
                            )
                        } else if (!isOnlineValidated) {
                            val offlineWarning =
                                "Device offline: live public fact lookup skipped; answering strictly on-device."
                            val offlineDecision = base.copy(
                                target = RoutingTarget.LOCAL,
                                primaryReason = ReasonCode.OFFLINE_FORCED_LOCAL,
                                reasonCodes = listOf(ReasonCode.OFFLINE_FORCED_LOCAL),
                                policyLevelTriggered = PolicyLevel.L3_CONNECTIVITY_GUARD,
                                cloudAllowed = false,
                                outboundQuery = null,
                                warnings = (base.warnings + offlineWarning).distinct(),
                                costEstimate = base.costEstimate.copy(expectedCostUsd = 0.0),
                                explanation = "Co-Gen Split offline guard: device is offline or unvalidated; " +
                                    "skipped live public fact lookup and executing strictly on-device.",
                            )
                            StrategyRoutingResult(
                                decision = offlineDecision,
                                meta = StrategyRoutingMeta(
                                    strategy = RoutingStrategy.CO_GEN_SPLIT,
                                    cloudExecutionMode = null,
                                    coGenPlan = plan,
                                ),
                            )
                        } else {
                            val sqCount = plan.publicSubqueries.size
                            val sqNoun = if (sqCount == 1) "sub-query" else "sub-queries"
                            val pctStr = String.format(Locale.ROOT, "%.0f", plan.outboundTokenReductionPct)
                            val outboundPublic = plan.publicSubqueries.joinToString(" | ") { it.query }
                            val splitCost = routerEngine.costEstimator.estimateForDecision(
                                target = RoutingTarget.CLOUD,
                                estimatedInputTokens = plan.outboundPublicTokens.coerceAtLeast(1),
                                pCloud = 1.0,
                            )
                            val splitDecision = base.copy(
                                target = RoutingTarget.LOCAL,
                                primaryReason = ReasonCode.PRIVACY_PII_FORCED_LOCAL,
                                reasonCodes = listOf(
                                    ReasonCode.PRIVACY_PII_FORCED_LOCAL,
                                    ReasonCode.CLOUD_FRESHNESS_NEEDED,
                                ),
                                policyLevelTriggered = PolicyLevel.L2_PRIVACY_GUARD,
                                cloudAllowed = false,
                                outboundQuery = outboundPublic,
                                costEstimate = splitCost,
                                explanation = "Co-Gen Privacy Split: keeping private context strictly on-device " +
                                    "while fetching $sqCount verified clean public $sqNoun via cloud web research " +
                                    "($pctStr% fewer outbound tokens).",
                            )
                            StrategyRoutingResult(
                                decision = splitDecision,
                                meta = StrategyRoutingMeta(
                                    strategy = RoutingStrategy.CO_GEN_SPLIT,
                                    cloudExecutionMode = CloudExecutionMode.CLOUD_WEB_RESEARCH,
                                    coGenPlan = plan,
                                ),
                            )
                        }
                    }

                    // Branch C: Pure public query (zero PII, zero quasi-IDs) -> full v3 stack routing.
                    plan.action == CoGenAction.FULL_CLOUD_ALLOWED -> {
                        val v3Result = routeV3FullStack(
                            routerEngine = routerEngine,
                            rawPrompt = rawPrompt,
                            privacyMode = privacyMode,
                            effectiveContext = effectiveContext,
                            enableCascade = enableCascade,
                            turnId = turnId,
                        )
                        v3Result.copy(
                            meta = v3Result.meta.copy(
                                strategy = RoutingStrategy.CO_GEN_SPLIT,
                                coGenPlan = plan,
                            ),
                        )
                    }

                    // Branch B: STRICT_LOCAL_ONLY (or fail-closed abort due to leak risk / prompt injection).
                    else -> {
                        val hasPrivacyOrAbort = plan.piiDetected ||
                            plan.quasiIdentifiersDetected.isNotEmpty() ||
                            plan.abortedDueToLeakRisk ||
                            plan.injectionStripped
                        if (effectiveContext.localEngine.isLoaded) {
                            val primaryReason = if (hasPrivacyOrAbort) {
                                ReasonCode.PRIVACY_PII_FORCED_LOCAL
                            } else {
                                inferLocalReasonCode(base)
                            }
                            val policyLevel = if (hasPrivacyOrAbort) {
                                PolicyLevel.L2_PRIVACY_GUARD
                            } else {
                                PolicyLevel.L6_ML_DECISION
                            }
                            val explanation = when {
                                plan.abortedDueToLeakRisk && plan.injectionStripped ->
                                    "Co-Gen Split fail-closed guard: prompt-injection or leak risk detected; " +
                                        "aborted cloud lookup and executing strictly on-device (0 cloud calls)."

                                plan.abortedDueToLeakRisk ->
                                    "Co-Gen Split fail-closed guard: candidate sub-query failed zero-leak privacy audit; " +
                                        "aborted cloud lookup and executing strictly on-device (0 cloud calls)."

                                hasPrivacyOrAbort ->
                                    "Co-Gen Split strict local: private context detected with no separable live public " +
                                        "fact required; executing strictly on-device (0 cloud calls)."

                                else ->
                                    "Co-Gen Split strict local: executing strictly on-device (0 cloud calls)."
                            }
                            val localDecision = base.copy(
                                target = RoutingTarget.LOCAL,
                                primaryReason = primaryReason,
                                reasonCodes = listOf(primaryReason),
                                policyLevelTriggered = policyLevel,
                                cloudAllowed = false,
                                outboundQuery = null,
                                costEstimate = base.costEstimate.copy(expectedCostUsd = 0.0),
                                explanation = explanation,
                            )
                            StrategyRoutingResult(
                                decision = localDecision,
                                meta = StrategyRoutingMeta(
                                    strategy = RoutingStrategy.CO_GEN_SPLIT,
                                    cloudExecutionMode = null,
                                    coGenPlan = plan,
                                ),
                            )
                        } else if (hasPrivacyOrAbort) {
                            val blockedExplanation = if (plan.abortedDueToLeakRisk) {
                                "Co-Gen Split fail-closed block: leak risk or prompt injection detected and no " +
                                    "on-device model is loaded. Load an on-device model in Settings."
                            } else {
                                "Co-Gen Split requires a loaded on-device model to keep private details local. " +
                                    "Load an on-device model in Settings."
                            }
                            val blockedDecision = base.copy(
                                target = RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL,
                                primaryReason = ReasonCode.BLOCKED_PRIVACY_NO_LOCAL,
                                reasonCodes = listOf(
                                    ReasonCode.BLOCKED_PRIVACY_NO_LOCAL,
                                    ReasonCode.LOCAL_ENGINE_UNAVAILABLE,
                                ),
                                policyLevelTriggered = PolicyLevel.L2_PRIVACY_GUARD,
                                cloudAllowed = false,
                                outboundQuery = null,
                                costEstimate = base.costEstimate.copy(expectedCostUsd = 0.0),
                                explanation = blockedExplanation,
                            )
                            StrategyRoutingResult(
                                decision = blockedDecision,
                                meta = StrategyRoutingMeta(
                                    strategy = RoutingStrategy.CO_GEN_SPLIT,
                                    cloudExecutionMode = null,
                                    coGenPlan = plan,
                                ),
                            )
                        } else {
                            val unavailableDecision = base.copy(
                                target = RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL,
                                primaryReason = ReasonCode.UNAVAILABLE_OFFLINE_NO_LOCAL,
                                reasonCodes = listOf(
                                    ReasonCode.UNAVAILABLE_OFFLINE_NO_LOCAL,
                                    ReasonCode.LOCAL_ENGINE_UNAVAILABLE,
                                ),
                                policyLevelTriggered = PolicyLevel.L4_DEVICE_HEALTH_GUARD,
                                cloudAllowed = false,
                                outboundQuery = null,
                                costEstimate = base.costEstimate.copy(expectedCostUsd = 0.0),
                                explanation = "Co-Gen Split requires a loaded on-device model for local-only requests. " +
                                    "Load an on-device model in Settings.",
                            )
                            StrategyRoutingResult(
                                decision = unavailableDecision,
                                meta = StrategyRoutingMeta(
                                    strategy = RoutingStrategy.CO_GEN_SPLIT,
                                    cloudExecutionMode = null,
                                    coGenPlan = plan,
                                ),
                            )
                        }
                    }
                }
            }
        }

        RoutingStrategy.OFFLINE_FIRST_RECONCILE -> {
            // RouterViewModel dispatches OFFLINE_FIRST_RECONCILE to OfflineFirstCoordinator.
            // Fallback local-only route if HybridQueryOrchestrator is invoked directly.
            val base = routerEngine.route(
                query = rawPrompt,
                privacyMode = privacyMode,
                deviceContext = effectiveContext,
                enableCascade = false,
                requestId = turnId,
            )
            val target = if (effectiveContext.localEngine.isLoaded) {
                RoutingTarget.LOCAL
            } else {
                RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL
            }
            val reason = if (effectiveContext.localEngine.isLoaded) {
                ReasonCode.OFFLINE_FORCED_LOCAL
            } else {
                ReasonCode.UNAVAILABLE_OFFLINE_NO_LOCAL
            }
            StrategyRoutingResult(
                decision = base.copy(
                    target = target,
                    primaryReason = reason,
                    reasonCodes = listOf(reason),
                    cloudAllowed = false,
                    outboundQuery = null,
                    costEstimate = base.costEstimate.copy(expectedCostUsd = 0.0),
                    explanation = "Offline-First draft mode executes locally with blinded pending checks.",
                ),
                meta = StrategyRoutingMeta(
                    strategy = RoutingStrategy.OFFLINE_FIRST_RECONCILE,
                    cloudExecutionMode = null,
                ),
            )
        }
    }

    private suspend fun routeV3FullStack(
        routerEngine: HybridRouterEngine,
        rawPrompt: String,
        privacyMode: PrivacyMode,
        effectiveContext: DeviceContext,
        enableCascade: Boolean,
        turnId: String,
    ): StrategyRoutingResult {
        val loadedV3Classifier = payloadAwareClassifierProvider()
        val activeClassifier: RouterClassifier = loadedV3Classifier ?: routerEngine.classifier
        val activeThresholds = loadedV3Classifier?.model?.thresholds ?: routerEngine.model.thresholds
        val utilityRouter = ExpectedUtilityRouter(
            classifier = activeClassifier,
            piiDetector = routerEngine.piiDetector,
            policy = routerEngine.policyDefaults,
            costEstimator = routerEngine.costEstimator,
            modelThresholds = activeThresholds,
        )
        val sessionRouter = SessionCacheRouter(utilityRouter = utilityRouter)

        val nowNanos = clock.elapsedRealtimeNanos()
        val (priorState, elapsedSeconds) = synchronized(sessionLock) {
            val elapsed = lastSessionTurnNanos?.let { prev ->
                ((nowNanos - prev).coerceAtLeast(0L)).toDouble() / NANOS_PER_SEC
            }
            sessionState to elapsed
        }
        val sessionDecision = sessionRouter.route(
            query = rawPrompt,
            sessionState = priorState,
            elapsedSeconds = elapsedSeconds,
            privacyMode = privacyMode,
            deviceContext = effectiveContext,
            enableCascade = enableCascade,
            requestId = turnId,
            preset = UtilityPreset.BALANCED,
            earlyAbortEnabled = true,
        )
        synchronized(sessionLock) {
            sessionState = sessionDecision.updatedSessionState
            lastSessionTurnNanos = nowNanos
            if (sessionDecision.finalTarget == RoutingTarget.CLOUD) {
                val extendedExisting = sessionDecision.cacheHitExpected ||
                    sessionDecision.cacheInvalidatedReason == "PREFIX_BELOW_MIN_TOKENS"
                cachedCloudTurns = if (extendedExisting) cachedCloudTurns + 1 else 1
            } else if (sessionDecision.updatedSessionState.cachedCloudPrefixTokens == 0) {
                cachedCloudTurns = 0
            }
        }
        val adaptedDecision = adaptSessionDecision(
            rawPrompt = rawPrompt,
            baseDecision = sessionDecision.baseUtilityDecision.decision,
            sessionDecision = sessionDecision,
        )
        val cloudMode = if (sessionDecision.finalTarget == RoutingTarget.CLOUD) {
            sessionDecision.finalCloudMode.takeUnless { it == CloudExecutionMode.NONE }
        } else {
            null
        }
        return StrategyRoutingResult(
            decision = adaptedDecision,
            meta = StrategyRoutingMeta(
                strategy = RoutingStrategy.V3_FULL_STACK,
                cloudExecutionMode = cloudMode,
                cacheHitExpected = sessionDecision.cacheHitExpected,
                prewarmHint = sessionDecision.prewarmHint,
            ),
        )
    }

    private fun adaptSessionDecision(
        rawPrompt: String,
        baseDecision: RouteDecision,
        sessionDecision: SessionRouteDecision,
    ): RouteDecision {
        val finalTarget = sessionDecision.finalTarget
        val reasonSummary = sessionDecision.sessionReasons.joinToString(", ")
        if (finalTarget == baseDecision.target) {
            val updatedCost = if (finalTarget == RoutingTarget.CLOUD && sessionDecision.cacheCostSavingsUsd > 0.0) {
                baseDecision.costEstimate.copy(
                    expectedCostUsd = maxOf(
                        0.0,
                        baseDecision.costEstimate.cloudEstimatedCostUsd - sessionDecision.cacheCostSavingsUsd,
                    ),
                )
            } else {
                baseDecision.costEstimate
            }
            val updatedExplanation = if (reasonSummary.isNotBlank()) {
                "${baseDecision.explanation} [v3 session: $reasonSummary]"
            } else {
                baseDecision.explanation
            }
            return baseDecision.copy(
                costEstimate = updatedCost,
                explanation = updatedExplanation,
            )
        }

        return when (finalTarget) {
            RoutingTarget.CLOUD -> {
                val (outbound, reasons, warnings) = resolveSafeOutboundQuery(rawPrompt, baseDecision)
                val expectedCostUsd = maxOf(
                    0.0,
                    baseDecision.costEstimate.cloudEstimatedCostUsd - sessionDecision.cacheCostSavingsUsd,
                )
                baseDecision.copy(
                    target = RoutingTarget.CLOUD,
                    reasonCodes = reasons,
                    warnings = warnings,
                    outboundQuery = outbound,
                    costEstimate = baseDecision.costEstimate.copy(expectedCostUsd = expectedCostUsd),
                    explanation = "${baseDecision.explanation} " +
                        "[v3 session override -> CLOUD (${sessionDecision.finalCloudMode.wireValue}): $reasonSummary]",
                )
            }

            RoutingTarget.LOCAL_THEN_CASCADE -> {
                val (outbound, reasons, warnings) = resolveSafeOutboundQuery(rawPrompt, baseDecision)
                baseDecision.copy(
                    target = RoutingTarget.LOCAL_THEN_CASCADE,
                    primaryReason = ReasonCode.BORDERLINE_LOCAL_ATTEMPT_CASCADE,
                    reasonCodes = (listOf(ReasonCode.BORDERLINE_LOCAL_ATTEMPT_CASCADE) + reasons).distinct(),
                    warnings = warnings,
                    outboundQuery = outbound,
                    explanation = "${baseDecision.explanation} " +
                        "[v3 session override -> LOCAL_THEN_CASCADE: $reasonSummary]",
                )
            }

            RoutingTarget.LOCAL -> baseDecision.copy(
                target = RoutingTarget.LOCAL,
                outboundQuery = null,
                costEstimate = baseDecision.costEstimate.copy(expectedCostUsd = 0.0),
                explanation = "${baseDecision.explanation} [v3 session override -> LOCAL: $reasonSummary]",
            )

            else -> baseDecision
        }
    }

    private fun resolveSafeOutboundQuery(
        rawPrompt: String,
        baseDecision: RouteDecision,
    ): Triple<String?, List<ReasonCode>, List<String>> {
        if (!baseDecision.cloudAllowed) {
            return Triple(null, baseDecision.reasonCodes, baseDecision.warnings)
        }
        val mode = baseDecision.privacyMode
        val piiScan = baseDecision.piiScan
        val reasons = baseDecision.reasonCodes.toMutableList()
        val warnings = baseDecision.warnings.toMutableList()

        val outbound = if ((mode == PrivacyMode.REDACT_THEN_CLOUD || mode == PrivacyMode.STRICT_LOCAL) && piiScan.hasPii) {
            if (ReasonCode.PRIVACY_PII_REDACTED !in reasons) {
                reasons.add(ReasonCode.PRIVACY_PII_REDACTED)
            }
            piiScan.redactedPrompt.ifBlank { baseDecision.sanitizedQuery }
        } else {
            rawPrompt
        }
        if (mode == PrivacyMode.ALLOW_CLOUD && piiScan.hasPii) {
            if (ReasonCode.PII_SENT_BY_USER_OPT_IN !in reasons) {
                reasons.add(ReasonCode.PII_SENT_BY_USER_OPT_IN)
            }
            if (ReasonCode.PII_SENT_BY_USER_OPT_IN.wireValue !in warnings) {
                warnings.add(ReasonCode.PII_SENT_BY_USER_OPT_IN.wireValue)
            }
        }
        return Triple(outbound, reasons.distinct(), warnings.distinct())
    }

    private fun inferLocalReasonCode(decision: RouteDecision): ReasonCode {
        val probs = decision.mlPrediction?.classProbabilities
        val p0 = probs?.get(IntentClass.LOCAL_TRANSFORM.wireValue) ?: 0.0
        val p1 = probs?.get(IntentClass.LOCAL_SIMPLE_QA.wireValue) ?: 0.0
        return if (p0 >= p1) ReasonCode.LOCAL_TRANSFORM else ReasonCode.LOCAL_SIMPLE_QA
    }

    private fun inferCloudReasonCode(decision: RouteDecision): ReasonCode {
        val probs = decision.mlPrediction?.classProbabilities
        val p2 = probs?.get(IntentClass.CLOUD_FRESHNESS.wireValue) ?: 0.0
        val p3 = probs?.get(IntentClass.CLOUD_COMPLEX_RESEARCH.wireValue) ?: 0.0
        return if (p2 >= p3) ReasonCode.CLOUD_FRESHNESS_NEEDED else ReasonCode.CLOUD_COMPLEX_RESEARCH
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
        routingStrategy: RoutingStrategy = RoutingStrategy.V1_STATIC_ML,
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
                    routingStrategy = routingStrategy.wireValue,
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
        const val SPECULATIVE_PREFILL_MIN_TOKENS: Int = 32
        const val SPECULATIVE_PREFILL_MIN_BATTERY_PCT: Int = 20
        const val LOCAL_SYSTEM_PROMPT: String =
            "You are a concise, helpful on-device AI assistant. Answer clearly and honestly; " +
                "if you lack up-to-date real-time information, state that explicitly."
        const val CO_GEN_LOCAL_SYNTHESIS_SYSTEM_PROMPT: String =
            "You are a private on-device AI assistant performing grounded hybrid synthesis. " +
                "Incorporate the verified public facts provided in the prompt together with the user's " +
                "private context to deliver a concise, accurate response without claiming you lack live data."

        private val TERMINAL_NON_CLOUD_TARGETS: Set<RoutingTarget> = setOf(
            RoutingTarget.REJECTED_INVALID_INPUT,
            RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL,
            RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL,
        )

        private val HARD_UNRUNNABLE_OFFLOAD_REASONS: Set<ReasonCode> = setOf(
            ReasonCode.LOCAL_ENGINE_UNAVAILABLE,
            ReasonCode.LOW_MEMORY_OFFLOAD_CLOUD,
            ReasonCode.THERMAL_SEVERE_OFFLOAD_CLOUD,
            ReasonCode.PROMPT_TOO_LONG_FOR_LOCAL,
        )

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

internal fun estimateTokensForSpeculativePrefill(rawPrompt: String): Int {
    val trimmed = rawPrompt.trim()
    if (trimmed.isEmpty()) return 0
    return (trimmed.length + 3) / 4
}

internal fun shouldSpeculativelyPrefillPrivateContext(
    rawPrompt: String,
    deviceContext: DeviceContext,
    minFreeRamMb: Int,
    minPromptTokens: Int = HybridQueryOrchestrator.SPECULATIVE_PREFILL_MIN_TOKENS,
): Boolean {
    if (!deviceContext.localEngine.isLoaded) return false
    if (estimateTokensForSpeculativePrefill(rawPrompt) < minPromptTokens) return false
    if (deviceContext.battery.powerSaveMode) return false
    val batteryPct = deviceContext.battery.levelPct
    if (batteryPct in 0 until HybridQueryOrchestrator.SPECULATIVE_PREFILL_MIN_BATTERY_PCT && !deviceContext.battery.isCharging) {
        return false
    }
    if (deviceContext.thermal.resolvedEffectiveStatus().severity >= ThermalStatus.MODERATE.severity) {
        return false
    }
    if (deviceContext.memory.lowMemory || deviceContext.memory.availMemMb < minFreeRamMb) {
        return false
    }
    return true
}

internal fun buildCoGenPrivatePrefacePrompt(rawPrompt: String): String = buildString {
    appendLine(
        "Hold the following private user request strictly on-device. " +
            "Do not answer yet; await the verified live public facts that will be provided in the next message.",
    )
    appendLine("Rules:")
    appendLine("- Keep all private names, identifiers, and figures accurate and strictly on-device.")
    appendLine("- When the verified public facts arrive, incorporate their exact numbers, names, dates, and statuses.")
    appendLine("- Do not claim you lack internet access or current data once the live facts are supplied.")
    appendLine("- Keep the final response concise, accurate, and directly aligned with the user's requested format.")
    appendLine()
    appendLine("[USER PRIVATE REQUEST]")
    append(rawPrompt.trim())
}

internal fun buildCoGenWarmFollowUpPrompt(retrievedFacts: List<RetrievedPublicFact>): String {
    val lines = ArrayList<String>(8 + retrievedFacts.size * 3)
    lines.add(
        "Here are the verified live public facts retrieved online. " +
            "Complete the user's private request from the previous message using ONLY these verified facts and that private context.",
    )
    lines.add("")
    lines.add("[VERIFIED PUBLIC FACTS RETRIEVED ONLINE]")
    if (retrievedFacts.isEmpty()) {
        lines.add("(No external public facts retrieved.)")
    } else {
        for (idx in retrievedFacts.indices) {
            val fact = retrievedFacts[idx]
            val qClean = fact.query.trim()
            val sClean = fact.summary.trim()
            lines.add("${idx + 1}. Query: $qClean")
            lines.add("   Fact: $sClean")
            val cleanCites = fact.citations
                .map { it.trim() }
                .filter { it.isNotEmpty() }
            if (cleanCites.isNotEmpty()) {
                lines.add("   Sources: ${cleanCites.joinToString("; ")}")
            }
        }
    }
    lines.add("")
    lines.add("[RESPONSE]")
    return lines.joinToString("\n")
}
