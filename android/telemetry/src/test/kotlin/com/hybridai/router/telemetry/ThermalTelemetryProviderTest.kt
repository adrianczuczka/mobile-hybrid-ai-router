package com.hybridai.router.telemetry

import android.content.Context
import android.os.PowerManager
import androidx.test.core.app.ApplicationProvider
import com.hybridai.router.core.ThermalStatus
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

@RunWith(RobolectricTestRunner::class)
class ThermalTelemetryProviderTest {

    @Test
    @Config(sdk = [28])
    fun api28ReturnsUnknownAndNullHeadroom() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val pm = context.getSystemService(Context.POWER_SERVICE) as PowerManager
        val provider = ThermalTelemetryProvider(powerManager = pm)

        val snap = provider.snapshot()
        assertEquals(ThermalStatus.UNKNOWN, snap.status)
        assertNull(snap.headroom)
        assertEquals(ThermalStatus.UNKNOWN, snap.effectiveStatus)
    }

    @Test
    @Config(sdk = [29])
    fun api29MapsAllPlatformThermalStatusesWithNullHeadroom() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val pm = context.getSystemService(Context.POWER_SERVICE) as PowerManager
        val provider = ThermalTelemetryProvider(powerManager = pm)

        val expected = listOf(
            PowerManager.THERMAL_STATUS_NONE to ThermalStatus.NONE,
            PowerManager.THERMAL_STATUS_LIGHT to ThermalStatus.LIGHT,
            PowerManager.THERMAL_STATUS_MODERATE to ThermalStatus.MODERATE,
            PowerManager.THERMAL_STATUS_SEVERE to ThermalStatus.SEVERE,
            PowerManager.THERMAL_STATUS_CRITICAL to ThermalStatus.CRITICAL,
            PowerManager.THERMAL_STATUS_EMERGENCY to ThermalStatus.EMERGENCY,
            PowerManager.THERMAL_STATUS_SHUTDOWN to ThermalStatus.SHUTDOWN,
        )
        for ((platformVal, expectedStatus) in expected) {
            shadowOf(pm).setCurrentThermalStatus(platformVal)
            val snap = provider.snapshot()
            assertEquals(expectedStatus, snap.status)
            assertNull(snap.headroom)
            assertEquals(expectedStatus, snap.effectiveStatus)
        }
    }

    @Test
    @Config(sdk = [35])
    fun api35ThrottlesHeadroomPollingToAtLeast10SecondsAndHandlesConcurrentBurst() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val pm = context.getSystemService(Context.POWER_SERVICE) as PowerManager
        shadowOf(pm).setCurrentThermalStatus(PowerManager.THERMAL_STATUS_NONE)

        val fakeNanos = AtomicLong(1_000_000_000L)
        val pollCount = AtomicInteger(0)
        val headroomValues = floatArrayOf(0.88f, 0.97f)
        val provider = ThermalTelemetryProvider(
            powerManager = pm,
            clock = MonotonicClock { fakeNanos.get() },
            headroomReader = { _, forecast ->
                assertEquals(10, forecast)
                val idx = pollCount.getAndIncrement()
                headroomValues[minOf(idx, headroomValues.lastIndex)]
            },
        )

        // 8 concurrent threads polling within < 10s must invoke headroomReader strictly once
        val executor = Executors.newFixedThreadPool(8)
        val startGate = CountDownLatch(1)
        val doneLatch = CountDownLatch(8)
        repeat(8) {
            executor.submit {
                startGate.await(5, TimeUnit.SECONDS)
                provider.snapshot()
                doneLatch.countDown()
            }
        }
        startGate.countDown()
        assertEquals(true, doneLatch.await(5, TimeUnit.SECONDS))
        executor.shutdownNow()
        assertEquals(1, pollCount.get())

        // Still < 10_000 ms (9_999 ms elapsed) -> cached value reused
        fakeNanos.addAndGet(9_999_000_000L)
        val cachedSnap = provider.snapshot()
        assertEquals(1, pollCount.get())
        assertEquals(0.88, cachedSnap.headroom!!, 1e-5)
        assertEquals(ThermalStatus.LIGHT, cachedSnap.effectiveStatus)

        // Advance to exactly 10_000 ms -> triggers 2nd poll
        fakeNanos.addAndGet(1_000_000L)
        val freshSnap = provider.snapshot()
        assertEquals(2, pollCount.get())
        assertEquals(0.97, freshSnap.headroom!!, 1e-5)
        assertEquals(ThermalStatus.MODERATE, freshSnap.effectiveStatus)
    }

    @Test
    @Config(sdk = [35])
    fun filtersNaNZeroNegativeAndInfiniteHeadroomAndAppliesMaxHeuristic() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val pm = context.getSystemService(Context.POWER_SERVICE) as PowerManager
        shadowOf(pm).setCurrentThermalStatus(PowerManager.THERMAL_STATUS_NONE)

        val invalidValues = listOf(Float.NaN, 0f, -0.5f, Float.POSITIVE_INFINITY)
        for (bad in invalidValues) {
            val pollCount = AtomicInteger(0)
            val nowNs = AtomicLong(10_000_000_000L)
            val provider = ThermalTelemetryProvider(
                powerManager = pm,
                clock = MonotonicClock { nowNs.get() },
                headroomReader = { _, _ ->
                    pollCount.incrementAndGet()
                    bad
                },
            )
            val snap = provider.snapshot()
            assertNull("Expected null headroom for $bad", snap.headroom)
            assertEquals(ThermalStatus.NONE, snap.effectiveStatus)
            // Must still throttle even after NaN/0f
            nowNs.addAndGet(5_000_000_000L)
            provider.snapshot()
            assertEquals(1, pollCount.get())
        }

        // Exact threshold boundaries
        assertEquals(ThermalStatus.NONE, ThermalTelemetryProvider.headroomToThermalStatus(0.84))
        assertEquals(ThermalStatus.LIGHT, ThermalTelemetryProvider.headroomToThermalStatus(0.85))
        assertEquals(ThermalStatus.LIGHT, ThermalTelemetryProvider.headroomToThermalStatus(0.94))
        assertEquals(ThermalStatus.MODERATE, ThermalTelemetryProvider.headroomToThermalStatus(0.95))
        assertEquals(ThermalStatus.MODERATE, ThermalTelemetryProvider.headroomToThermalStatus(0.99))
        assertEquals(ThermalStatus.SEVERE, ThermalTelemetryProvider.headroomToThermalStatus(1.0))
        assertEquals(ThermalStatus.SEVERE, ThermalTelemetryProvider.headroomToThermalStatus(1.25))

        // max(status, headroomHeuristic): CRITICAL + 0.86 -> CRITICAL
        shadowOf(pm).setCurrentThermalStatus(PowerManager.THERMAL_STATUS_CRITICAL)
        val critProvider = ThermalTelemetryProvider(
            powerManager = pm,
            headroomReader = { _, _ -> 0.86f },
        )
        val critSnap = critProvider.snapshot()
        assertEquals(ThermalStatus.CRITICAL, critSnap.status)
        assertEquals(ThermalStatus.CRITICAL, critSnap.effectiveStatus)

        // Listener registration and idempotent close
        critProvider.startListening(Runnable::run) {}
        critProvider.close()
        critProvider.close()
    }

    @Test
    @Config(sdk = [35])
    fun exactFloat095HeadroomMapsToModerateWithoutIeee754PrecisionLoss() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val pm = context.getSystemService(Context.POWER_SERVICE) as PowerManager
        shadowOf(pm).setCurrentThermalStatus(PowerManager.THERMAL_STATUS_NONE)

        // Exact Float 0.95f widens to 0.949999988079071 if using raw.toDouble(), which must NOT miss MODERATE!
        val modProvider = ThermalTelemetryProvider(
            powerManager = pm,
            headroomReader = { _, _ -> 0.95f },
        )
        val modSnap = modProvider.snapshot()
        assertEquals(0.95, modSnap.headroom!!, 0.0)
        assertEquals(ThermalStatus.MODERATE, modSnap.effectiveStatus)

        val lightProvider = ThermalTelemetryProvider(
            powerManager = pm,
            headroomReader = { _, _ -> 0.85f },
        )
        val lightSnap = lightProvider.snapshot()
        assertEquals(0.85, lightSnap.headroom!!, 0.0)
        assertEquals(ThermalStatus.LIGHT, lightSnap.effectiveStatus)

        val severeProvider = ThermalTelemetryProvider(
            powerManager = pm,
            headroomReader = { _, _ -> 1.0f },
        )
        val severeSnap = severeProvider.snapshot()
        assertEquals(1.0, severeSnap.headroom!!, 0.0)
        assertEquals(ThermalStatus.SEVERE, severeSnap.effectiveStatus)

        // Concurrent startListening + close must be safe under listenerLock
        val pool = Executors.newFixedThreadPool(4)
        val done = CountDownLatch(20)
        repeat(10) {
            pool.submit {
                try {
                    modProvider.startListening(Runnable::run) {}
                } finally {
                    done.countDown()
                }
            }
            pool.submit {
                try {
                    modProvider.close()
                } finally {
                    done.countDown()
                }
            }
        }
        assertEquals(true, done.await(5, TimeUnit.SECONDS))
        pool.shutdownNow()
        modProvider.close()
    }
}
