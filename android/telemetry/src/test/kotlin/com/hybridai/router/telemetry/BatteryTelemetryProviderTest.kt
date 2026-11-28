package com.hybridai.router.telemetry

import android.content.Context
import android.content.Intent
import android.os.BatteryManager
import android.os.PowerManager
import androidx.test.core.app.ApplicationProvider
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class BatteryTelemetryProviderTest {

    @Test
    fun readsPrimaryCapacityTemperatureAndPowerSaveMode() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val bm = context.getSystemService(Context.BATTERY_SERVICE) as BatteryManager
        val pm = context.getSystemService(Context.POWER_SERVICE) as PowerManager

        shadowOf(bm).setIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY, 78)
        shadowOf(bm).setIsCharging(false)
        shadowOf(pm).setIsPowerSaveMode(true)
        @Suppress("DEPRECATION")
        context.sendStickyBroadcast(
            Intent(Intent.ACTION_BATTERY_CHANGED).apply {
                putExtra(BatteryManager.EXTRA_LEVEL, 78)
                putExtra(BatteryManager.EXTRA_SCALE, 100)
                putExtra(BatteryManager.EXTRA_TEMPERATURE, 345)
                putExtra(BatteryManager.EXTRA_STATUS, BatteryManager.BATTERY_STATUS_DISCHARGING)
                putExtra(BatteryManager.EXTRA_PLUGGED, 0)
            },
        )

        val snap = BatteryTelemetryProvider(context).snapshot()
        assertEquals(78, snap.levelPct)
        assertFalse(snap.isCharging)
        assertEquals(34.5, snap.temperatureC!!, 1e-6)
        assertTrue(snap.powerSaveMode)
    }

    @Test
    fun fallsBackToStickyIntentWhenCapacityReturnsMinValue() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val bm = context.getSystemService(Context.BATTERY_SERVICE) as BatteryManager

        shadowOf(bm).setIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY, Integer.MIN_VALUE)
        @Suppress("DEPRECATION")
        context.sendStickyBroadcast(
            Intent(Intent.ACTION_BATTERY_CHANGED).apply {
                putExtra(BatteryManager.EXTRA_LEVEL, 42)
                putExtra(BatteryManager.EXTRA_SCALE, 100)
                putExtra(BatteryManager.EXTRA_STATUS, BatteryManager.BATTERY_STATUS_CHARGING)
                putExtra(BatteryManager.EXTRA_PLUGGED, BatteryManager.BATTERY_PLUGGED_USB)
                putExtra(BatteryManager.EXTRA_TEMPERATURE, 9999) // out of valid range -> null
            },
        )

        val snap = BatteryTelemetryProvider(context).snapshot()
        assertEquals(42, snap.levelPct)
        assertTrue(snap.isCharging)
        assertNull(snap.temperatureC)
    }

    @Test
    fun returnsNegativeOneWhenBothCapacityAndStickyUnavailable() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val bm = context.getSystemService(Context.BATTERY_SERVICE) as BatteryManager
        shadowOf(bm).setIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY, Integer.MIN_VALUE)
        shadowOf(bm).setIsCharging(true)

        val snap = BatteryTelemetryProvider(context).snapshot()
        assertEquals(-1, snap.levelPct)
        assertTrue(snap.isCharging)
        assertNull(snap.temperatureC)
    }

    @Test
    fun recognizesBatteryStatusFullAsCharging() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val bm = context.getSystemService(Context.BATTERY_SERVICE) as BatteryManager
        shadowOf(bm).setIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY, 100)
        shadowOf(bm).setIsCharging(false)
        @Suppress("DEPRECATION")
        context.sendStickyBroadcast(
            Intent(Intent.ACTION_BATTERY_CHANGED).apply {
                putExtra(BatteryManager.EXTRA_LEVEL, 100)
                putExtra(BatteryManager.EXTRA_SCALE, 100)
                putExtra(BatteryManager.EXTRA_STATUS, BatteryManager.BATTERY_STATUS_FULL)
                putExtra(BatteryManager.EXTRA_PLUGGED, 0)
            },
        )

        val snap = BatteryTelemetryProvider(context).snapshot()
        assertEquals(100, snap.levelPct)
        assertTrue(snap.isCharging)
    }

    @Test
    fun stickyFallbackHandlesIntMaxLevelAndScaleWithout32BitOverflow() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val bm = context.getSystemService(Context.BATTERY_SERVICE) as BatteryManager
        shadowOf(bm).setIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY, Integer.MIN_VALUE)
        @Suppress("DEPRECATION")
        context.sendStickyBroadcast(
            Intent(Intent.ACTION_BATTERY_CHANGED).apply {
                putExtra(BatteryManager.EXTRA_LEVEL, Int.MAX_VALUE)
                putExtra(BatteryManager.EXTRA_SCALE, Int.MAX_VALUE)
                putExtra(BatteryManager.EXTRA_STATUS, BatteryManager.BATTERY_STATUS_DISCHARGING)
                putExtra(BatteryManager.EXTRA_PLUGGED, 0)
            },
        )

        val snap = BatteryTelemetryProvider(context).snapshot()
        assertEquals(100, snap.levelPct)
    }
}
