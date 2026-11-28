package com.hybridai.router.telemetry

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.PowerManager
import com.hybridai.router.core.BatteryContext

/**
 * Collects live battery percentage, charging state, battery temperature, and power-save mode.
 *
 * Uses [BatteryManager.BATTERY_PROPERTY_CAPACITY] with fallback to sticky [Intent.ACTION_BATTERY_CHANGED]
 * when [Integer.MIN_VALUE] (or unsupported 0% on older OEM HALs) is returned.
 */
class BatteryTelemetryProvider(
    private val context: Context,
    private val batteryManager: BatteryManager? =
        context.getSystemService(Context.BATTERY_SERVICE) as? BatteryManager,
    private val powerManager: PowerManager? =
        context.getSystemService(Context.POWER_SERVICE) as? PowerManager,
) {

    fun snapshot(): BatteryContext {
        val batteryIntent: Intent? = runCatching {
            context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        }.getOrNull()

        val levelPct = readBatteryLevelPct(batteryIntent)
        val isCharging = readIsCharging(batteryIntent)
        val temperatureC = readTemperatureC(batteryIntent)
        val powerSaveMode = runCatching { powerManager?.isPowerSaveMode == true }.getOrDefault(false)

        return BatteryContext(
            levelPct = levelPct,
            isCharging = isCharging,
            temperatureC = temperatureC,
            powerSaveMode = powerSaveMode,
        )
    }

    private fun readBatteryLevelPct(batteryIntent: Intent?): Int {
        val rawCapacity = runCatching {
            batteryManager?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY) ?: Integer.MIN_VALUE
        }.getOrDefault(Integer.MIN_VALUE)

        val stickyPct: Int? = batteryIntent?.let { intent ->
            val level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
            val scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, -1)
            if (level >= 0 && scale > 0) {
                ((level.toLong() * 100L) / scale.toLong()).coerceIn(0L, 100L).toInt()
            } else {
                null
            }
        }

        return when {
            rawCapacity == Integer.MIN_VALUE || rawCapacity !in 0..100 -> stickyPct ?: -1
            rawCapacity == 0 && stickyPct != null && stickyPct > 0 -> stickyPct
            else -> rawCapacity
        }
    }

    private fun readIsCharging(batteryIntent: Intent?): Boolean {
        val intentCharging = batteryIntent?.let { intent ->
            val status = intent.getIntExtra(BatteryManager.EXTRA_STATUS, -1)
            val plugged = intent.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0)
            status == BatteryManager.BATTERY_STATUS_CHARGING ||
                status == BatteryManager.BATTERY_STATUS_FULL ||
                plugged > 0
        } ?: false

        val managerCharging = runCatching { batteryManager?.isCharging == true }.getOrDefault(false)
        return intentCharging || managerCharging
    }

    private fun readTemperatureC(batteryIntent: Intent?): Double? {
        val tenths = batteryIntent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Integer.MIN_VALUE)
            ?: Integer.MIN_VALUE
        if (tenths == Integer.MIN_VALUE) return null
        val celsius = tenths / 10.0
        return celsius.takeIf { it.isFinite() && it in -40.0..120.0 }
    }
}
