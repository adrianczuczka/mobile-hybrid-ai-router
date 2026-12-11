package com.hybridai.router.app.orchestrator

import com.hybridai.router.app.network.CitationDto
import com.hybridai.router.app.network.CloudApiError
import com.hybridai.router.app.network.TimingMetricsDto
import com.hybridai.router.app.network.UsageMetricsDto
import com.hybridai.router.core.CloudExecutionMode
import com.hybridai.router.core.DeviceContext
import com.hybridai.router.core.PrewarmHint
import com.hybridai.router.core.RouteDecision
import com.hybridai.router.telemetry.InferenceMetrics

enum class ExecutionPath(val wireValue: String) {
    LOCAL("LOCAL"),
    CLOUD("CLOUD"),
    CO_GEN_SPLIT("CO_GEN_SPLIT"),
    LOCAL_CASCADE_ACCEPTED("LOCAL_CASCADE_ACCEPTED"),
    CASCADED_TO_CLOUD("CASCADED_TO_CLOUD"),
    LOCAL_FALLBACK("LOCAL_FALLBACK"),
    USER_DEEPENED("USER_DEEPENED"),
    BLOCKED_PRIVACY_NO_LOCAL("BLOCKED_PRIVACY_NO_LOCAL"),
    UNAVAILABLE_OFFLINE_NO_LOCAL("UNAVAILABLE_OFFLINE_NO_LOCAL"),
    REJECTED_INVALID_INPUT("REJECTED_INVALID_INPUT"),
    CLOUD_ERROR("CLOUD_ERROR"),
    LOCAL_ERROR("LOCAL_ERROR"),
}

enum class TurnPhase {
    ROUTED,
    STREAMING_LOCAL,
    ESCALATING_CLOUD,
    STREAMING_CLOUD,
    FALLBACK_LOCAL,
    COMPLETED,
}

data class QueryExecutionUpdate(
    val turnId: String,
    val phase: TurnPhase,
    val decision: RouteDecision,
    val deviceContext: DeviceContext,
    val executionPath: ExecutionPath? = null,
    val answer: String = "",
    val streamingStage: String? = null,
    val citations: List<CitationDto> = emptyList(),
    val subQueries: List<String> = emptyList(),
    val searchStatus: String? = null,
    val usage: UsageMetricsDto? = null,
    val timing: TimingMetricsDto? = null,
    val citationCoverageRatio: Double? = null,
    val metrics: InferenceMetrics? = null,
    val localAttemptMs: Double? = null,
    val cloudLatencyMs: Double? = null,
    val localTtftMs: Double? = null,
    val cloudTtftMs: Double? = null,
    val actualCostUsd: Double? = null,
    val modelId: String? = null,
    val backend: String? = null,
    val cascadeTriggered: Boolean = false,
    val userDeepened: Boolean = false,
    val canDeepenInCloud: Boolean = false,
    val isStreaming: Boolean = true,
    val cancelled: Boolean = false,
    val warnings: List<String> = emptyList(),
    val errorMessage: String? = null,
    val cloudError: CloudApiError? = null,
    val routingStrategy: RoutingStrategy = RoutingStrategy.V1_STATIC_ML,
    val cloudExecutionMode: CloudExecutionMode? = null,
    val cacheHitExpected: Boolean? = null,
    val prewarmHint: PrewarmHint? = null,
    val coGenPublicSubQueries: List<String> = emptyList(),
    val coGenTokenReductionPct: Double? = null,
    val coGenPrivacyVerifiedClean: Boolean? = null,
    val coGenGroundedSynthesisUsed: Boolean = false,
    val coGenQuasiIdentifiersDetected: List<String> = emptyList(),
    val coGenSpeculativePrefillUsed: Boolean = false,
    val coGenSpeculativePrefillMs: Double? = null,
    val coGenSpeculativeOverlapSavedMs: Double? = null,
)
