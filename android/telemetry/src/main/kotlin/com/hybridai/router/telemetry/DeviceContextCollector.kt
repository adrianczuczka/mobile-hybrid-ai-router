package com.hybridai.router.telemetry

import android.content.Context
import android.os.Build
import com.hybridai.router.core.DeviceContext
import com.hybridai.router.core.LocalEngineContext
import com.hybridai.router.core.NetworkContext
import kotlinx.coroutines.flow.StateFlow
import java.io.Closeable
import java.util.Locale

/**
 * Aggregates live Android hardware, thermal, memory, network, and local LLM availability snapshots
 * into the cross-platform [DeviceContext] DTO conforming to `shared/schemas/device_context.schema.json`.
 */
class DeviceContextCollector(
    private val batteryProvider: BatteryTelemetryProvider,
    private val thermalProvider: ThermalTelemetryProvider,
    private val networkProvider: NetworkTelemetryProvider,
    private val memoryProvider: MemoryTelemetryProvider,
    private val localEngineContextProvider: () -> LocalEngineContext = { defaultUnloadedEngineContext() },
    private val osApiLevelProvider: () -> Int = { Build.VERSION.SDK_INT },
    private val deviceModelProvider: () -> String = { resolveDeviceModel() },
) : Closeable {

    constructor(
        context: Context,
        localEngineContextProvider: () -> LocalEngineContext = { defaultUnloadedEngineContext() },
        clock: MonotonicClock = SystemMonotonicClock,
    ) : this(
        batteryProvider = BatteryTelemetryProvider(context),
        thermalProvider = ThermalTelemetryProvider(context, clock = clock),
        networkProvider = NetworkTelemetryProvider(context),
        memoryProvider = MemoryTelemetryProvider(context),
        localEngineContextProvider = localEngineContextProvider,
    )

    fun collect(): DeviceContext {
        val deviceModel = deviceModelProvider().trim().ifEmpty { FALLBACK_DEVICE_MODEL }
        val apiLevel = osApiLevelProvider().coerceAtLeast(0)
        return DeviceContext(
            platform = PLATFORM_ANDROID,
            osApiLevel = apiLevel,
            deviceModel = deviceModel,
            battery = batteryProvider.snapshot(),
            thermal = thermalProvider.snapshot(),
            memory = memoryProvider.snapshot(),
            network = networkProvider.snapshot(),
            localEngine = localEngineContextProvider(),
        )
    }

    val networkState: StateFlow<NetworkContext>
        get() = networkProvider.state

    fun currentProcessPssMb(): Int? = memoryProvider.currentProcessPssMb()

    fun startMonitoring() {
        networkProvider.register()
    }

    override fun close() {
        networkProvider.close()
        thermalProvider.close()
    }

    companion object {
        const val PLATFORM_ANDROID: String = "android"
        const val FALLBACK_DEVICE_MODEL: String = "Android Device"

        fun defaultUnloadedEngineContext(): LocalEngineContext = LocalEngineContext(
            runtime = "litert_lm",
            modelId = null,
            backend = "NONE",
            isLoaded = false,
        )

        fun resolveDeviceModel(
            manufacturer: String? = Build.MANUFACTURER,
            model: String? = Build.MODEL,
        ): String {
            val cleanMan = manufacturer?.trim().orEmpty()
            val cleanMod = model?.trim().orEmpty()
            return when {
                cleanMan.isEmpty() && cleanMod.isEmpty() -> FALLBACK_DEVICE_MODEL
                cleanMan.isEmpty() -> cleanMod
                cleanMod.isEmpty() -> cleanMan
                cleanMod.lowercase(Locale.ROOT).startsWith(cleanMan.lowercase(Locale.ROOT)) -> cleanMod
                else -> "$cleanMan $cleanMod"
            }
        }
    }
}
