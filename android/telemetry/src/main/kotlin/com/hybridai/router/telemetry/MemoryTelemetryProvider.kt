package com.hybridai.router.telemetry

import android.app.ActivityManager
import android.content.Context
import android.os.Debug
import com.hybridai.router.core.MemoryContext

/**
 * Collects live system memory headroom via [ActivityManager.getMemoryInfo] and current process PSS
 * via [Debug.getMemoryInfo].
 */
class MemoryTelemetryProvider(
    private val context: Context,
    private val activityManager: ActivityManager? =
        context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager,
    private val processPssKbReader: () -> Int = { readCurrentProcessPssKb() },
) {

    fun snapshot(): MemoryContext {
        val am = activityManager
        val availMemMb: Int
        val totalMemMb: Int
        val lowMemory: Boolean

        if (am != null) {
            val info = ActivityManager.MemoryInfo()
            val readOk = runCatching {
                am.getMemoryInfo(info)
                true
            }.getOrDefault(false)

            if (readOk) {
                availMemMb = (info.availMem / BYTES_PER_MIB).coerceIn(0L, Int.MAX_VALUE.toLong()).toInt()
                totalMemMb = (info.totalMem / BYTES_PER_MIB).coerceIn(0L, Int.MAX_VALUE.toLong()).toInt()
                lowMemory = info.lowMemory
            } else {
                availMemMb = 0
                totalMemMb = 0
                lowMemory = false
            }
        } else {
            availMemMb = 0
            totalMemMb = 0
            lowMemory = false
        }

        return MemoryContext(
            availMemMb = availMemMb,
            totalMemMb = totalMemMb,
            lowMemory = lowMemory,
            processPssMb = currentProcessPssMb(),
        )
    }

    fun currentProcessPssMb(): Int? {
        val pssKb = runCatching { processPssKbReader.invoke() }.getOrNull() ?: return null
        if (pssKb < 0) return null
        return pssKb / KIB_PER_MIB
    }

    companion object {
        private const val BYTES_PER_MIB: Long = 1_048_576L
        private const val KIB_PER_MIB: Int = 1024

        fun readCurrentProcessPssKb(): Int {
            val memInfo = Debug.MemoryInfo()
            Debug.getMemoryInfo(memInfo)
            return memInfo.totalPss
        }
    }
}
