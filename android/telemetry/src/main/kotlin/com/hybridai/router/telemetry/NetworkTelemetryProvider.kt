package com.hybridai.router.telemetry

import android.annotation.SuppressLint
import android.content.Context
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import com.hybridai.router.core.NetworkContext
import com.hybridai.router.core.NetworkTransport
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.Closeable

/**
 * Monitors active network connectivity, captive-portal validation, metered status, transport, and bandwidth.
 *
 * Always checks BOTH [NetworkCapabilities.NET_CAPABILITY_INTERNET] and
 * [NetworkCapabilities.NET_CAPABILITY_VALIDATED] so captive portals never fool L3 connectivity guards.
 */
class NetworkTelemetryProvider(
    private val context: Context,
    private val connectivityManager: ConnectivityManager? =
        context.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager,
) : Closeable {

    private val callbackLock = Any()
    private var isRegistered: Boolean = false
    private val _state = MutableStateFlow(snapshot())
    val state: StateFlow<NetworkContext> = _state.asStateFlow()

    private val networkCallback = object : ConnectivityManager.NetworkCallback() {
        override fun onAvailable(network: Network) {
            _state.value = snapshot()
        }

        override fun onCapabilitiesChanged(network: Network, networkCapabilities: NetworkCapabilities) {
            _state.value = capabilitiesToContext(networkCapabilities)
        }

        override fun onLost(network: Network) {
            _state.value = snapshot()
        }

        override fun onUnavailable() {
            _state.value = OFFLINE_CONTEXT
        }
    }

    @SuppressLint("MissingPermission")
    fun snapshot(): NetworkContext {
        val cm = connectivityManager ?: return OFFLINE_CONTEXT
        return runCatching {
            val activeNetwork = cm.activeNetwork ?: return OFFLINE_CONTEXT
            val capabilities = cm.getNetworkCapabilities(activeNetwork) ?: return OFFLINE_CONTEXT
            capabilitiesToContext(capabilities)
        }.getOrDefault(OFFLINE_CONTEXT)
    }

    @SuppressLint("MissingPermission")
    fun register() {
        val cm = connectivityManager ?: return
        val newlyRegistered = synchronized(callbackLock) {
            if (isRegistered) return
            isRegistered = true
            val added = runCatching {
                cm.registerDefaultNetworkCallback(networkCallback)
            }
            if (added.isFailure) {
                isRegistered = false
                false
            } else {
                true
            }
        }
        if (newlyRegistered) {
            _state.value = snapshot()
        }
    }

    fun unregister() {
        val cm = connectivityManager ?: return
        synchronized(callbackLock) {
            if (!isRegistered) return
            isRegistered = false
            runCatching {
                cm.unregisterNetworkCallback(networkCallback)
            }
        }
    }

    override fun close() {
        unregister()
    }

    companion object {
        val OFFLINE_CONTEXT: NetworkContext = NetworkContext(
            isConnected = false,
            isValidated = false,
            isMetered = false,
            transport = NetworkTransport.NONE,
            downstreamKbps = null,
        )

        internal fun capabilitiesToContext(capabilities: NetworkCapabilities): NetworkContext {
            val hasInternet = capabilities.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
            val hasValidated = capabilities.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)
            val isConnected = hasInternet
            val isValidated = hasInternet && hasValidated
            val isMetered = !capabilities.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED)

            val transport = when {
                capabilities.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) -> NetworkTransport.WIFI
                capabilities.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) -> NetworkTransport.CELLULAR
                capabilities.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET) -> NetworkTransport.ETHERNET
                capabilities.hasTransport(NetworkCapabilities.TRANSPORT_VPN) -> NetworkTransport.VPN
                !hasInternet -> NetworkTransport.NONE
                else -> NetworkTransport.OTHER
            }

            val downstreamKbps = capabilities.linkDownstreamBandwidthKbps.takeIf { it > 0 }

            return NetworkContext(
                isConnected = isConnected,
                isValidated = isValidated,
                isMetered = isMetered,
                transport = transport,
                downstreamKbps = downstreamKbps,
            )
        }
    }
}
