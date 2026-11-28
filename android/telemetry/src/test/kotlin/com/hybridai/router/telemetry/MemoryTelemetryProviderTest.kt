package com.hybridai.router.telemetry

import android.app.ActivityManager
import android.content.Context
import androidx.test.core.app.ApplicationProvider
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class MemoryTelemetryProviderTest {

    @Test
    fun readsActivityManagerMemoryInfoAndConvertsPssKbToMb() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager

        val memInfo = ActivityManager.MemoryInfo().apply {
            availMem = 2_048L * 1_048_576L
            totalMem = 8_192L * 1_048_576L
            lowMemory = false
        }
        shadowOf(am).setMemoryInfo(memInfo)

        val provider = MemoryTelemetryProvider(
            context = context,
            processPssKbReader = { 626_688 }, // 612 MiB
        )
        val snap = provider.snapshot()
        assertEquals(2048, snap.availMemMb)
        assertEquals(8192, snap.totalMemMb)
        assertEquals(false, snap.lowMemory)
        assertEquals(612, snap.processPssMb)
    }

    @Test
    fun handlesLowMemoryAndDefaultDebugReaderWithoutCrashing() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager

        shadowOf(am).setMemoryInfo(
            ActivityManager.MemoryInfo().apply {
                availMem = 256L * 1_048_576L
                totalMem = 4_096L * 1_048_576L
                lowMemory = true
            },
        )

        // Default Debug.getMemoryInfo reader must never crash in Robolectric JVM
        val defaultProvider = MemoryTelemetryProvider(context)
        val snap = defaultProvider.snapshot()
        assertEquals(256, snap.availMemMb)
        assertTrue(snap.lowMemory)

        // Failing PSS reader safely degrades to null
        val failingProvider = MemoryTelemetryProvider(
            context = context,
            processPssKbReader = { throw RuntimeException("simulated native error") },
        )
        assertNull(failingProvider.currentProcessPssMb())
    }

    @Test
    fun clampsLongMaxMemoryValuesToIntMaxValueInsteadOfOverflowingNegative() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager

        shadowOf(am).setMemoryInfo(
            ActivityManager.MemoryInfo().apply {
                availMem = Long.MAX_VALUE
                totalMem = Long.MAX_VALUE
                lowMemory = false
            },
        )

        val snap = MemoryTelemetryProvider(context = context, processPssKbReader = { 1024 }).snapshot()
        assertEquals(Int.MAX_VALUE, snap.availMemMb)
        assertEquals(Int.MAX_VALUE, snap.totalMemMb)
    }
}
