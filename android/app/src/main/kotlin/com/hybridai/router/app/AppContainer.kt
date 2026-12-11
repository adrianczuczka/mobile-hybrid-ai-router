package com.hybridai.router.app

import android.content.Context
import com.hybridai.router.app.network.CloudBackendConfig
import com.hybridai.router.app.network.CloudResearchClient
import com.hybridai.router.app.network.CloudResearchGateway
import com.hybridai.router.app.orchestrator.HybridQueryOrchestrator
import com.hybridai.router.core.HybridRouterEngine
import com.hybridai.router.core.ModelLoader
import com.hybridai.router.core.PayloadAwareModelLoader
import com.hybridai.router.core.PayloadAwareRouterClassifier
import com.hybridai.router.ondevice.LiteRtLmEngine
import com.hybridai.router.ondevice.LocalLlmEngine
import com.hybridai.router.ondevice.ModelManager
import com.hybridai.router.ondevice.toLocalEngineContext
import com.hybridai.router.telemetry.DeviceContextCollector
import com.hybridai.router.telemetry.InferenceMetricsTracker
import com.hybridai.router.telemetry.MonotonicClock
import com.hybridai.router.telemetry.SystemMonotonicClock
import com.hybridai.router.telemetry.TelemetryExporter
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import okhttp3.OkHttpClient
import java.io.Closeable
import java.io.File
import java.io.FileNotFoundException
import java.io.IOException
import java.util.UUID
import java.util.concurrent.atomic.AtomicBoolean

sealed interface RouterInitState {
    data object Loading : RouterInitState
    data class Ready(val modelId: String) : RouterInitState
    data class Failed(val message: String) : RouterInitState
}

/**
 * Manual constructor dependency injection container for `:app` (zero Hilt).
 *
 * Exclusively instantiates the production [LiteRtLmEngine] and exposes it strictly through the
 * [LocalLlmEngine] abstraction seam. Owns the application-scoped [CoroutineScope], hardware
 * telemetry monitoring, OkHttp client lifecycle, and off-main-thread [HybridRouterEngine] warmup.
 */
class AppContainer internal constructor(
    val applicationContext: Context,
    val localLlmEngine: LocalLlmEngine,
    val modelManager: ModelManager,
    val deviceContextCollector: DeviceContextCollector,
    val metricsTracker: InferenceMetricsTracker,
    val telemetryExporter: TelemetryExporter,
    val settingsStore: SettingsRepository,
    val okHttpClient: OkHttpClient,
    val sessionId: String,
    val applicationScope: CoroutineScope,
    val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
    val defaultDispatcher: CoroutineDispatcher = Dispatchers.Default,
    val clock: MonotonicClock = SystemMonotonicClock,
    private val routerEngineLoader: () -> HybridRouterEngine = {
        loadRouterEngineFromAssets(applicationContext)
    },
    private val payloadAwareClassifierLoader: () -> PayloadAwareRouterClassifier? = {
        loadPayloadAwareClassifierFromAssets(applicationContext)
    },
) : Closeable {

    private val lifecycleLock = Any()
    private val started = AtomicBoolean(false)
    private val closed = AtomicBoolean(false)

    private val _routerInitState = MutableStateFlow<RouterInitState>(RouterInitState.Loading)
    val routerInitState: StateFlow<RouterInitState> = _routerInitState.asStateFlow()

    @Volatile
    private var routerEngineDeferred: Deferred<HybridRouterEngine>? = null

    @Volatile
    private var payloadAwareClassifierDeferred: Deferred<PayloadAwareRouterClassifier?>? = null

    val telemetryExportDir: File
        get() = File(applicationContext.filesDir, "telemetry")

    val cloudResearchClient: CloudResearchGateway by lazy {
        CloudResearchClient(
            configProvider = {
                val current = settingsStore.currentSettings()
                CloudBackendConfig(
                    baseUrl = current.backendBaseUrl,
                    authToken = current.apiAuthToken.takeIf { it.isNotBlank() },
                )
            },
            okHttpClient = okHttpClient,
            clock = clock,
        )
    }

    val hybridQueryOrchestrator: HybridQueryOrchestrator by lazy {
        HybridQueryOrchestrator(
            routerEngineProvider = ::awaitRouterEngine,
            deviceContextProvider = deviceContextCollector::collect,
            localLlmEngine = localLlmEngine,
            cloudClient = cloudResearchClient,
            metricsTracker = metricsTracker,
            telemetryExporter = telemetryExporter,
            sessionId = sessionId,
            clock = clock,
            defaultDispatcher = defaultDispatcher,
            ioDispatcher = ioDispatcher,
            payloadAwareClassifierProvider = ::awaitPayloadAwareClassifier,
        )
    }

    fun start() {
        synchronized(lifecycleLock) {
            if (closed.get() || !started.compareAndSet(false, true)) return
            deviceContextCollector.startMonitoring()
        }
        ensureRouterLoadingStarted()
    }

    private fun ensureRouterLoadingStarted(): Deferred<HybridRouterEngine> {
        routerEngineDeferred?.let { return it }
        synchronized(this) {
            routerEngineDeferred?.let { return it }
            val deferred = applicationScope.async(ioDispatcher) {
                try {
                    val engine = routerEngineLoader()
                    _routerInitState.value = RouterInitState.Ready(engine.model.modelId)
                    engine
                } catch (t: Throwable) {
                    _routerInitState.value = RouterInitState.Failed(
                        t.message ?: "Failed to load on-device router artifacts.",
                    )
                    throw t
                }
            }
            routerEngineDeferred = deferred
            return deferred
        }
    }

    private fun ensurePayloadAwareLoadingStarted(): Deferred<PayloadAwareRouterClassifier?> {
        payloadAwareClassifierDeferred?.let { return it }
        synchronized(this) {
            payloadAwareClassifierDeferred?.let { return it }
            val deferred = applicationScope.async(ioDispatcher) {
                payloadAwareClassifierLoader()
            }
            payloadAwareClassifierDeferred = deferred
            return deferred
        }
    }

    suspend fun awaitRouterEngine(): HybridRouterEngine =
        ensureRouterLoadingStarted().await()

    suspend fun awaitPayloadAwareClassifier(): PayloadAwareRouterClassifier? =
        ensurePayloadAwareLoadingStarted().await()

    fun unloadLocalModelAsync(): Job =
        if (closed.get()) {
            CompletableDeferred(Unit)
        } else {
            applicationScope.launch(ioDispatcher) {
                runCatching { localLlmEngine.unload() }
            }
        }

    override fun close() {
        synchronized(lifecycleLock) {
            if (!closed.compareAndSet(false, true)) return
            runCatching { deviceContextCollector.close() }
        }
        applicationScope.cancel()
        runCatching { localLlmEngine.close() }
        runCatching { okHttpClient.dispatcher.executorService.shutdown() }
        runCatching { okHttpClient.connectionPool.evictAll() }
    }

    companion object {
        const val ROUTER_ASSETS_PREFIX: String = "router_model"
        const val ROUTER_V3_ASSETS_PREFIX: String = "router_model_v3"

        fun create(
            context: Context,
            localLlmEngine: LocalLlmEngine = LiteRtLmEngine(),
            okHttpClient: OkHttpClient = CloudResearchClient.defaultOkHttpClient(),
            sessionId: String = newSessionId(),
            applicationScope: CoroutineScope = CoroutineScope(SupervisorJob() + Dispatchers.Default),
            ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
            defaultDispatcher: CoroutineDispatcher = Dispatchers.Default,
            clock: MonotonicClock = SystemMonotonicClock,
            routerEngineLoader: (() -> HybridRouterEngine)? = null,
            payloadAwareClassifierLoader: (() -> PayloadAwareRouterClassifier?)? = null,
        ): AppContainer {
            val appContext = context.applicationContext
            val collector = DeviceContextCollector(
                context = appContext,
                localEngineContextProvider = {
                    localLlmEngine.availability.value.toLocalEngineContext(localLlmEngine.runtimeId)
                },
                clock = clock,
            )
            val metricsTracker = InferenceMetricsTracker(
                clock = clock,
                processPssMbReader = { collector.currentProcessPssMb() },
            )
            return AppContainer(
                applicationContext = appContext,
                localLlmEngine = localLlmEngine,
                modelManager = ModelManager(appContext),
                deviceContextCollector = collector,
                metricsTracker = metricsTracker,
                telemetryExporter = TelemetryExporter(appContext),
                settingsStore = AppSettingsStore(appContext),
                okHttpClient = okHttpClient,
                sessionId = sessionId,
                applicationScope = applicationScope,
                ioDispatcher = ioDispatcher,
                defaultDispatcher = defaultDispatcher,
                clock = clock,
                routerEngineLoader = routerEngineLoader ?: { loadRouterEngineFromAssets(appContext) },
                payloadAwareClassifierLoader = payloadAwareClassifierLoader ?: {
                    loadPayloadAwareClassifierFromAssets(appContext)
                },
            )
        }

        fun loadRouterEngineFromAssets(context: Context): HybridRouterEngine {
            val assets = context.assets
            fun readAsset(fileName: String): String =
                assets.open("$ROUTER_ASSETS_PREFIX/$fileName")
                    .bufferedReader(Charsets.UTF_8)
                    .use { it.readText() }
            return HybridRouterEngine.fromJsonTexts(
                modelJson = readAsset(ModelLoader.MODEL_FILENAME),
                piiRulesJson = readAsset(ModelLoader.PII_RULES_FILENAME),
                policyDefaultsJson = readAsset(ModelLoader.POLICY_DEFAULTS_FILENAME),
                pricingJson = readAsset(ModelLoader.PRICING_FILENAME),
                verifySha256 = true,
            )
        }

        fun loadPayloadAwareClassifierFromAssets(context: Context): PayloadAwareRouterClassifier? {
            val assetPath = "$ROUTER_V3_ASSETS_PREFIX/${PayloadAwareModelLoader.V2_BALANCED_MODEL_FILENAME}"
            val rawText = try {
                context.assets.open(assetPath)
                    .bufferedReader(Charsets.UTF_8)
                    .use { it.readText() }
            } catch (_: FileNotFoundException) {
                return null
            } catch (_: IOException) {
                return null
            }
            val artifact = PayloadAwareModelLoader.loadFromJsonText(
                rawText = rawText,
                verifySha256 = true,
            )
            return PayloadAwareRouterClassifier(artifact)
        }

        fun newSessionId(): String =
            "android_${UUID.randomUUID().toString().replace("-", "").take(12)}"
    }
}
