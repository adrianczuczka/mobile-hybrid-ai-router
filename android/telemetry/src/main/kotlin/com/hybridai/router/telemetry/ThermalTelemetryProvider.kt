package com.hybridai.router.telemetry

import android.content.Context
import android.os.Build
import android.os.PowerManager
import androidx.annotation.RequiresApi
import com.hybridai.router.core.ThermalContext
import com.hybridai.router.core.ThermalStatus
import java.io.Closeable
import java.util.concurrent.Executor

/**
 * Collects ADPF thermal status and throttled thermal headroom (`PowerManager.getThermalHeadroom(10)`).
 *
 * Enforces:
 * - Synchronized monotonic `>= 10_000 ms` (`10_000_000_000 ns`) headroom cache to prevent OS throttling.
 * - Filters `NaN`, non-finite, and `<= 0f` headroom samples to `null`.
 * - Synthesizes `effective_status = max(status, headroomHeuristic)` (`>=0.85 LIGHT`, `>=0.95 MODERATE`, `>=1.0 SEVERE`)
 *   while preserving `UNKNOWN` on API 24–28 where thermal APIs are unavailable.
 */
class ThermalTelemetryProvider(
    private val powerManager: PowerManager?,
    private val clock: MonotonicClock = SystemMonotonicClock,
    private val sdkIntProvider: () -> Int = { Build.VERSION.SDK_INT },
    private val headroomForecastSeconds: Int = DEFAULT_FORECAST_SECONDS,
    private val minHeadroomPollIntervalNanos: Long = MIN_HEADROOM_POLL_INTERVAL_NANOS,
    private val headroomReader: ((PowerManager, Int) -> Float)? = null,
) : Closeable {

    constructor(
        context: Context,
        clock: MonotonicClock = SystemMonotonicClock,
    ) : this(
        powerManager = context.getSystemService(Context.POWER_SERVICE) as? PowerManager,
        clock = clock,
    )

    private val headroomLock = Any()
    private var hasPolledOnce: Boolean = false
    private var lastHeadroomPollNanos: Long = 0L
    private var cachedHeadroom: Double? = null

    private val listenerLock = Any()
    private var registeredListener: Any? = null

    fun snapshot(): ThermalContext {
        val sdk = sdkIntProvider()
        val pm = powerManager
        if (pm == null || sdk < Build.VERSION_CODES.Q) {
            return ThermalContext(
                status = ThermalStatus.UNKNOWN,
                headroom = null,
                effectiveStatus = ThermalStatus.UNKNOWN,
            )
        }

        val status = runCatching {
            mapPlatformThermalStatus(readCurrentThermalStatusApi29(pm))
        }.getOrDefault(ThermalStatus.UNKNOWN)

        val headroom = if (sdk >= Build.VERSION_CODES.R) {
            readThrottledHeadroom(pm)
        } else {
            null
        }

        val effectiveStatus = if (headroom != null) {
            ThermalStatus.maxStatus(status, headroomToThermalStatus(headroom))
        } else {
            status
        }

        return ThermalContext(
            status = status,
            headroom = headroom,
            effectiveStatus = effectiveStatus,
        )
    }

    private fun readThrottledHeadroom(pm: PowerManager): Double? {
        synchronized(headroomLock) {
            val nowNanos = clock.elapsedRealtimeNanos()
            val shouldPoll = !hasPolledOnce || (nowNanos - lastHeadroomPollNanos) >= minHeadroomPollIntervalNanos
            if (shouldPoll) {
                lastHeadroomPollNanos = nowNanos
                hasPolledOnce = true
                val raw: Float = runCatching {
                    val reader = headroomReader
                    if (reader != null) {
                        reader.invoke(pm, headroomForecastSeconds)
                    } else {
                        readThermalHeadroomApi30(pm, headroomForecastSeconds)
                    }
                }.getOrDefault(Float.NaN)

                cachedHeadroom = if (raw.isNaN() || !raw.isFinite() || raw <= 0f) {
                    null
                } else {
                    raw.toString().toDouble().coerceAtMost(10.0)
                }
            }
            return cachedHeadroom
        }
    }

    fun startListening(executor: Executor, onStatusChanged: (ThermalContext) -> Unit) {
        val pm = powerManager ?: return
        if (sdkIntProvider() < Build.VERSION_CODES.Q) return
        registerListenerApi29(pm, executor, onStatusChanged)
    }

    override fun close() {
        val pm = powerManager ?: return
        if (sdkIntProvider() < Build.VERSION_CODES.Q) return
        unregisterListenerApi29(pm)
    }

    @RequiresApi(Build.VERSION_CODES.Q)
    private fun readCurrentThermalStatusApi29(pm: PowerManager): Int = pm.currentThermalStatus

    @RequiresApi(Build.VERSION_CODES.R)
    private fun readThermalHeadroomApi30(pm: PowerManager, forecastSeconds: Int): Float =
        pm.getThermalHeadroom(forecastSeconds)

    @RequiresApi(Build.VERSION_CODES.Q)
    private fun registerListenerApi29(
        pm: PowerManager,
        executor: Executor,
        onStatusChanged: (ThermalContext) -> Unit,
    ) {
        synchronized(listenerLock) {
            val previous = registeredListener
            if (previous is PowerManager.OnThermalStatusChangedListener) {
                runCatching { pm.removeThermalStatusListener(previous) }
                registeredListener = null
            }
            val listener = PowerManager.OnThermalStatusChangedListener { _ ->
                onStatusChanged(snapshot())
            }
            registeredListener = listener
            val added = runCatching { pm.addThermalStatusListener(executor, listener) }
            if (added.isFailure) {
                registeredListener = null
            }
        }
    }

    @RequiresApi(Build.VERSION_CODES.Q)
    private fun unregisterListenerApi29(pm: PowerManager) {
        synchronized(listenerLock) {
            val previous = registeredListener
            registeredListener = null
            if (previous is PowerManager.OnThermalStatusChangedListener) {
                runCatching { pm.removeThermalStatusListener(previous) }
            }
        }
    }

    companion object {
        const val DEFAULT_FORECAST_SECONDS: Int = 10
        const val MIN_HEADROOM_POLL_INTERVAL_MS: Long = 10_000L
        const val MIN_HEADROOM_POLL_INTERVAL_NANOS: Long = 10_000_000_000L
        const val HEADROOM_LIGHT_THRESHOLD: Double = 0.85
        const val HEADROOM_MODERATE_THRESHOLD: Double = 0.95
        const val HEADROOM_SEVERE_THRESHOLD: Double = 1.0

        fun headroomToThermalStatus(headroom: Double?): ThermalStatus {
            if (headroom == null || headroom.isNaN() || !headroom.isFinite() || headroom <= 0.0) {
                return ThermalStatus.NONE
            }
            return when {
                headroom >= HEADROOM_SEVERE_THRESHOLD -> ThermalStatus.SEVERE
                headroom >= HEADROOM_MODERATE_THRESHOLD -> ThermalStatus.MODERATE
                headroom >= HEADROOM_LIGHT_THRESHOLD -> ThermalStatus.LIGHT
                else -> ThermalStatus.NONE
            }
        }

        fun mapPlatformThermalStatus(platformStatus: Int): ThermalStatus = when (platformStatus) {
            PowerManager.THERMAL_STATUS_NONE -> ThermalStatus.NONE
            PowerManager.THERMAL_STATUS_LIGHT -> ThermalStatus.LIGHT
            PowerManager.THERMAL_STATUS_MODERATE -> ThermalStatus.MODERATE
            PowerManager.THERMAL_STATUS_SEVERE -> ThermalStatus.SEVERE
            PowerManager.THERMAL_STATUS_CRITICAL -> ThermalStatus.CRITICAL
            PowerManager.THERMAL_STATUS_EMERGENCY -> ThermalStatus.EMERGENCY
            PowerManager.THERMAL_STATUS_SHUTDOWN -> ThermalStatus.SHUTDOWN
            else -> ThermalStatus.UNKNOWN
        }
    }
}
