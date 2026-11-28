package com.hybridai.router.telemetry

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import androidx.test.core.app.ApplicationProvider
import com.hybridai.router.core.NetworkTransport
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.annotation.Implementation
import org.robolectric.annotation.Implements
import org.robolectric.shadows.ShadowConnectivityManager
import org.robolectric.shadows.ShadowNetworkCapabilities
import java.util.concurrent.CountDownLatch
import java.util.concurrent.CyclicBarrier
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

@Implements(ConnectivityManager::class)
class ControlledShadowConnectivityManager : ShadowConnectivityManager() {
    @Implementation(minSdk = 24)
    public override fun registerDefaultNetworkCallback(networkCallback: ConnectivityManager.NetworkCallback) {
        onRegisterCallback?.invoke()
        super.registerDefaultNetworkCallback(networkCallback)
    }

    companion object {
        @Volatile
        var onRegisterCallback: (() -> Unit)? = null
    }
}

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class NetworkTelemetryProviderTest {

    @Test
    fun detectsValidatedUnmeteredWifiAndBandwidth() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val activeNetwork = cm.activeNetwork!!

        val nc = ShadowNetworkCapabilities.newInstance()
        shadowOf(nc).addCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
        shadowOf(nc).addCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)
        shadowOf(nc).addCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED)
        shadowOf(nc).addTransportType(NetworkCapabilities.TRANSPORT_WIFI)
        shadowOf(nc).setLinkDownstreamBandwidthKbps(120_000)
        shadowOf(cm).setNetworkCapabilities(activeNetwork, nc)

        val provider = NetworkTelemetryProvider(context)
        val snap = provider.snapshot()
        assertTrue(snap.isConnected)
        assertTrue(snap.isValidated)
        assertFalse(snap.isMetered)
        assertEquals(NetworkTransport.WIFI, snap.transport)
        assertEquals(120_000, snap.downstreamKbps)
    }

    @Test
    fun detectsCaptivePortalAsConnectedButUnvalidated() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val activeNetwork = cm.activeNetwork!!

        val nc = ShadowNetworkCapabilities.newInstance()
        shadowOf(nc).addCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
        // Intentionally omit NET_CAPABILITY_VALIDATED (captive portal)
        shadowOf(nc).addTransportType(NetworkCapabilities.TRANSPORT_WIFI)
        shadowOf(nc).setLinkDownstreamBandwidthKbps(25_000)
        shadowOf(cm).setNetworkCapabilities(activeNetwork, nc)

        val snap = NetworkTelemetryProvider(context).snapshot()
        assertTrue(snap.isConnected)
        assertFalse(snap.isValidated)
        assertEquals(NetworkTransport.WIFI, snap.transport)
    }

    @Test
    fun detectsSlowMeteredCellularAndZeroBandwidthAsNull() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val activeNetwork = cm.activeNetwork!!

        val nc = ShadowNetworkCapabilities.newInstance()
        shadowOf(nc).addCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
        shadowOf(nc).addCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)
        shadowOf(nc).addTransportType(NetworkCapabilities.TRANSPORT_CELLULAR)
        shadowOf(nc).setLinkDownstreamBandwidthKbps(150)
        shadowOf(cm).setNetworkCapabilities(activeNetwork, nc)

        val snap = NetworkTelemetryProvider(context).snapshot()
        assertTrue(snap.isConnected)
        assertTrue(snap.isValidated)
        assertTrue(snap.isMetered)
        assertEquals(NetworkTransport.CELLULAR, snap.transport)
        assertEquals(150, snap.downstreamKbps)

        // Zero bandwidth maps to null
        shadowOf(nc).setLinkDownstreamBandwidthKbps(0)
        shadowOf(cm).setNetworkCapabilities(activeNetwork, nc)
        assertNull(NetworkTelemetryProvider(context).snapshot().downstreamKbps)
    }

    @Test
    fun handlesOfflineAndIdempotentCallbackUnregister() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val activeNetwork = cm.activeNetwork!!
        shadowOf(cm).setNetworkCapabilities(activeNetwork, null)

        val provider = NetworkTelemetryProvider(context)
        val offline = provider.snapshot()
        assertFalse(offline.isConnected)
        assertFalse(offline.isValidated)
        assertEquals(NetworkTransport.NONE, offline.transport)
        assertNull(offline.downstreamKbps)

        provider.register()
        assertEquals(1, shadowOf(cm).networkCallbacks.size)
        // Double register must not leak a second callback
        provider.register()
        assertEquals(1, shadowOf(cm).networkCallbacks.size)

        provider.close()
        assertTrue(shadowOf(cm).networkCallbacks.isEmpty())
        // Double close is idempotent
        provider.close()
    }

    @Test
    @Config(sdk = [35], shadows = [ControlledShadowConnectivityManager::class])
    fun concurrentRegisterAndCloseNeverLeaksNetworkCallbackDeterministic() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val provider = NetworkTelemetryProvider(context)
        val pool = Executors.newFixedThreadPool(2)

        try {
            // 1. Deterministic pause-window race: Thread 2 calls close() while Thread 1 is paused inside
            // ConnectivityManager.registerDefaultNetworkCallback(...)
            val enteredRegister = CountDownLatch(1)
            val releaseRegister = CountDownLatch(1)
            val closeStarted = CountDownLatch(1)
            val done = CountDownLatch(2)

            ControlledShadowConnectivityManager.onRegisterCallback = {
                enteredRegister.countDown()
                releaseRegister.await(5, TimeUnit.SECONDS)
            }

            pool.submit {
                try {
                    provider.register()
                } finally {
                    done.countDown()
                }
            }
            assertTrue("Thread 1 did not enter registerDefaultNetworkCallback", enteredRegister.await(5, TimeUnit.SECONDS))

            pool.submit {
                try {
                    closeStarted.countDown()
                    provider.close()
                } finally {
                    done.countDown()
                }
            }
            assertTrue("Thread 2 did not start close()", closeStarted.await(5, TimeUnit.SECONDS))
            Thread.sleep(30)

            releaseRegister.countDown()
            assertTrue("Concurrent register/close threads did not complete", done.await(5, TimeUnit.SECONDS))

            ControlledShadowConnectivityManager.onRegisterCallback = null
            provider.close()
            assertTrue(
                "NetworkCallback leaked after concurrent register/close: ${shadowOf(cm).networkCallbacks}",
                shadowOf(cm).networkCallbacks.isEmpty(),
            )

            // 2. Rollback when registerDefaultNetworkCallback throws: isRegistered must revert to false
            ControlledShadowConnectivityManager.onRegisterCallback = {
                throw SecurityException("denied")
            }
            provider.register()
            assertTrue(
                "Callback must not be registered when registerDefaultNetworkCallback throws",
                shadowOf(cm).networkCallbacks.isEmpty(),
            )

            ControlledShadowConnectivityManager.onRegisterCallback = null
            provider.register()
            assertEquals(
                "Subsequent register() must succeed after rollback on prior throw",
                1,
                shadowOf(cm).networkCallbacks.size,
            )

            provider.close()
            assertTrue(
                "NetworkCallback must unregister cleanly after retry register()",
                shadowOf(cm).networkCallbacks.isEmpty(),
            )
        } finally {
            ControlledShadowConnectivityManager.onRegisterCallback = null
            provider.close()
            pool.shutdownNow()
        }
    }

    @Test
    fun highContentionRegisterAndCloseStressLeavesZeroCallbacks() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val provider = NetworkTelemetryProvider(context)
        val pool = Executors.newFixedThreadPool(2)

        try {
            repeat(50) { iter ->
                val barrier = CyclicBarrier(2)
                val done = CountDownLatch(2)
                pool.submit {
                    try {
                        barrier.await(5, TimeUnit.SECONDS)
                        provider.register()
                    } finally {
                        done.countDown()
                    }
                }
                pool.submit {
                    try {
                        barrier.await(5, TimeUnit.SECONDS)
                        provider.close()
                    } finally {
                        done.countDown()
                    }
                }
                assertTrue("Stress iter=$iter timed out", done.await(5, TimeUnit.SECONDS))
                provider.close()
                assertTrue(
                    "Leaked callback on iter=$iter: ${shadowOf(cm).networkCallbacks}",
                    shadowOf(cm).networkCallbacks.isEmpty(),
                )
            }
        } finally {
            provider.close()
            pool.shutdownNow()
        }
    }
}
