package com.hybridai.router.app.ui

import com.hybridai.router.app.AppSettingsStore
import com.hybridai.router.app.BuildConfig
import com.hybridai.router.app.orchestrator.DemoTelemetryOverride
import com.hybridai.router.app.orchestrator.DemoTelemetryPreset
import com.hybridai.router.app.orchestrator.RoutingStrategy
import com.hybridai.router.core.CloudExecutionMode
import com.hybridai.router.core.NetworkTransport
import com.hybridai.router.core.PrewarmHint
import com.hybridai.router.core.PrivacyMode
import com.hybridai.router.core.RoutingTarget
import com.hybridai.router.core.ThermalStatus
import com.hybridai.router.ondevice.DownloadProgress
import com.hybridai.router.ondevice.LlmBackend
import com.hybridai.router.ondevice.LocalEngineRuntimeKind
import com.hybridai.router.ondevice.ModelCatalog
import com.hybridai.router.ondevice.ModelPreflightResult
import com.hybridai.router.ondevice.ModelSpec

enum class RoutingBadgeKind(val label: String) {
    ROUTING("Routing..."),
    LOCAL("Local"),
    CLOUD("Cloud Research"),
    CO_GEN_SPLIT("Privacy Split · Hybrid"),
    CASCADED("Cascaded -> Cloud"),
    USER_DEEPENED("Deepened in Cloud"),
    OFFLINE_LOCAL("Offline · Local"),
    PRIVACY_LOCAL("Privacy · Local"),
    LOCAL_FALLBACK("Cloud Failed · Local"),
    BLOCKED("Blocked"),
    OFFLINE_DRAFT("Offline Draft · Needs Sync"),
    LOCAL_UNVERIFIED("Local · Unverified"),
    RECONCILED_SLOTS("Reconciled · Slots Filled"),
    RECONCILED_PREMISE_FLIP("Reconciled · Premise Changed"),
}

data class OfflineCheckUi(
    val id: String,
    val query: String,
    val checkType: String,
    val invalidationScope: String,
    val allowedByPrivacyGate: Boolean,
    val blockReasons: List<String> = emptyList(),
    val status: String = "pending",
    val evidenceSummary: String? = null,
)

data class OfflineDiffLineUi(
    val prefix: String,
    val text: String,
)

data class OfflineFirstTurnUi(
    val answerGrounding: String,
    val calibratedProbability: Double,
    val calibratorAction: String,
    val calibratorLatencyMs: Double,
    val checks: List<OfflineCheckUi> = emptyList(),
    val isReconciled: Boolean = false,
    val isLocalUnverified: Boolean = false,
    val reconciliationMode: String? = null,
    val premiseInvalidated: Boolean = false,
    val changeSummary: String? = null,
    val originalDraftMarkdown: String = "",
    val diffLines: List<OfflineDiffLineUi> = emptyList(),
    val isDiffExpanded: Boolean = false,
    val isSyncing: Boolean = false,
    val createdAtMs: Long = 0L,
    val isAwaitingApproval: Boolean = false,
) {
    fun isStaleTtl(nowMs: Long = System.currentTimeMillis()): Boolean {
        if (isReconciled || createdAtMs <= 0L) return false
        val hasTimeSensitiveCheck = checks.any {
            it.checkType == "live_fact" || it.checkType == "external_status"
        }
        return hasTimeSensitiveCheck && (nowMs - createdAtMs) >= TTL_24H_MS
    }

    companion object {
        const val TTL_24H_MS: Long = 24L * 60L * 60L * 1000L
    }
}

data class FeatureBreakdownUi(
    val name: String,
    val featureType: String,
    val cloudContribution: Double,
    val direction: String,
)

data class RationaleUi(
    val primaryReason: String,
    val reasonCodes: List<String> = emptyList(),
    val explanation: String,
    val policyLevel: String,
    val pCloud: Double? = null,
    val predictedClass: String? = null,
    val topFeatures: List<FeatureBreakdownUi> = emptyList(),
    val piiCategories: List<String> = emptyList(),
    val piiRedacted: Boolean = false,
    val routerMs: Double = 0.0,
    val ttftMs: Double? = null,
    val totalMs: Double? = null,
    val localAttemptMs: Double? = null,
    val cloudLatencyMs: Double? = null,
    val decodeTokensPerSec: Double? = null,
    val estimatedCostUsd: Double? = null,
    val actualCostUsd: Double? = null,
    val searchStatus: String? = null,
    val modelId: String? = null,
    val backend: String? = null,
    val cascadeSignals: List<String> = emptyList(),
    val routingStrategyLabel: String? = null,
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
    val offlineFirst: OfflineFirstTurnUi? = null,
)

data class CitationUi(
    val index: Int,
    val title: String,
    val url: String,
    val domain: String,
    val snippet: String = "",
    val fetched: Boolean = false,
)

data class ChatTurnUi(
    val id: String,
    val prompt: String,
    val answer: String = "",
    val streamingStage: String? = null,
    val badge: RoutingBadgeKind = RoutingBadgeKind.ROUTING,
    val routeTarget: RoutingTarget? = null,
    val rationale: RationaleUi? = null,
    val citations: List<CitationUi> = emptyList(),
    val canDeepenInCloud: Boolean = false,
    val isStreaming: Boolean = true,
    val isRationaleExpanded: Boolean = false,
    val errorMessage: String? = null,
    val warnings: List<String> = emptyList(),
    val privacyModeUsed: PrivacyMode = PrivacyMode.STRICT_LOCAL,
    val coGenPublicSubQueries: List<String> = emptyList(),
    val coGenTokenReductionPct: Double? = null,
    val coGenPrivacyVerifiedClean: Boolean? = null,
    val coGenGroundedSynthesisUsed: Boolean = false,
    val coGenQuasiIdentifiersDetected: List<String> = emptyList(),
    val coGenSpeculativePrefillUsed: Boolean = false,
    val coGenSpeculativePrefillMs: Double? = null,
    val coGenSpeculativeOverlapSavedMs: Double? = null,
    val offlineFirst: OfflineFirstTurnUi? = null,
)

data class TelemetryHudUi(
    val batteryPct: Int = -1,
    val isCharging: Boolean = false,
    val powerSaveMode: Boolean = false,
    val thermalStatus: ThermalStatus = ThermalStatus.UNKNOWN,
    val availMemMb: Int = 0,
    val totalMemMb: Int = 0,
    val lowMemory: Boolean = false,
    val isOnline: Boolean = false,
    val isValidated: Boolean = false,
    val isMetered: Boolean = false,
    val transport: NetworkTransport = NetworkTransport.NONE,
    val downstreamKbps: Int? = null,
    val localEngineStateLabel: String = "Local: Unloaded",
    val isLocalLoaded: Boolean = false,
    val isSimulatedOverride: Boolean = false,
    val overridePreset: DemoTelemetryPreset = DemoTelemetryPreset.LIVE,
    val simulationBadgeLabel: String? = null,
    val demoOverride: DemoTelemetryOverride = DemoTelemetryOverride.LIVE,
)

sealed interface HealthCheckUi {
    data object Idle : HealthCheckUi
    data object Checking : HealthCheckUi
    data class Ok(
        val status: String,
        val llmProvider: String,
        val llmConfigured: Boolean,
        val llmModel: String?,
        val searchProviders: List<String>,
        val routerModelId: String,
    ) : HealthCheckUi

    data class Error(val message: String) : HealthCheckUi
}

data class CatalogModelItemUi(
    val spec: ModelSpec,
    val isInstalled: Boolean,
    val isSideloaded: Boolean,
    val installedSizeBytes: Long?,
    val isLoaded: Boolean,
    val isLoading: Boolean,
    val isDownloading: Boolean,
    val downloadProgress: DownloadProgress?,
    val preflight: ModelPreflightResult?,
)

sealed interface TelemetryExportUi {
    data object Idle : TelemetryExportUi
    data object Exporting : TelemetryExportUi
    data class Success(val filePath: String, val recordCount: Int) : TelemetryExportUi
    data class Error(val message: String) : TelemetryExportUi
}

sealed interface DiagnosticsSyncUi {
    data object Idle : DiagnosticsSyncUi
    data object Syncing : DiagnosticsSyncUi
    data class Synced(val gistUrl: String, val uploadedLines: Int) : DiagnosticsSyncUi
    data class Error(val message: String) : DiagnosticsSyncUi
}

data class SettingsSheetUi(
    val isOpen: Boolean = false,
    val backendBaseUrl: String = BuildConfig.DEFAULT_BACKEND_URL,
    val backendUrlError: String? = null,
    val authToken: String = "",
    val hfToken: String = "",
    val healthStatus: HealthCheckUi = HealthCheckUi.Idle,
    val catalogModels: List<CatalogModelItemUi> = emptyList(),
    val selectedBackend: LlmBackend = LlmBackend.GPU,
    val localEngineRuntime: LocalEngineRuntimeKind = LocalEngineRuntimeKind.LITERT_LM,
    val llamaServerBaseUrl: String = AppSettingsStore.DEFAULT_LLAMA_SERVER_URL,
    val ggufDownloadUrl: String = "",
    val sideloadModelIdInput: String = ModelCatalog.DEFAULT.id,
    val sideloadPathInput: String = "",
    val telemetryExportStatus: TelemetryExportUi = TelemetryExportUi.Idle,
    val diagnosticsGistToken: String = "",
    val diagnosticsGistUrl: String = "",
    val diagnosticsEventCount: Int = 0,
    val diagnosticsSyncStatus: DiagnosticsSyncUi = DiagnosticsSyncUi.Idle,
    val reviewChecksBeforeSend: Boolean = false,
    val modelActionError: String? = null,
    val modelActionNotice: String? = null,
)

data class RouterUiState(
    val promptInput: String = "",
    val privacyMode: PrivacyMode = PrivacyMode.STRICT_LOCAL,
    val turns: List<ChatTurnUi> = emptyList(),
    val isQueryRunning: Boolean = false,
    val isRouterReady: Boolean = false,
    val routerInitError: String? = null,
    val telemetryHud: TelemetryHudUi = TelemetryHudUi(),
    val settings: SettingsSheetUi = SettingsSheetUi(),
    val bannerMessage: String? = null,
    val snackbarMessage: String? = null,
    val sessionId: String = "",
    val routingStrategy: RoutingStrategy = RoutingStrategy.V1_STATIC_ML,
    val sessionCacheTurnCount: Int = 0,
    val queuedOfflineDraftCount: Int = 0,
)
