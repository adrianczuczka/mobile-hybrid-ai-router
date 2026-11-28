package com.hybridai.router.app.orchestrator

import com.hybridai.router.core.DeviceContext
import com.hybridai.router.core.NetworkContext
import com.hybridai.router.core.NetworkTransport
import com.hybridai.router.core.ThermalContext
import com.hybridai.router.core.ThermalStatus

/**
 * Non-mutating Demo Telemetry Simulator presets living strictly inside `:app`.
 *
 * Applies realistic mobile stress states (offline, captive portal, poor network, low battery,
 * thermal throttling, low RAM) on top of live [DeviceContext] snapshots without mutating any OS
 * or `:telemetry` hardware provider state.
 */
enum class DemoTelemetryPreset(val displayLabel: String) {
    LIVE("Live Device"),
    OFFLINE("Offline"),
    CAPTIVE_PORTAL("Captive Portal"),
    POOR_NETWORK("Poor Net (120 kbps)"),
    LOW_BATTERY("Low Battery (10%)"),
    THERMAL_MODERATE("Thermal Moderate"),
    THERMAL_SEVERE("Thermal Severe"),
    LOW_RAM("Low RAM (256 MB)"),
}

data class DemoTelemetryOverride(
    val preset: DemoTelemetryPreset = DemoTelemetryPreset.LIVE,
    val forceOffline: Boolean = false,
    val forceCaptivePortal: Boolean = false,
    val poorNetwork: Boolean = false,
    val lowBattery: Boolean = false,
    val moderateThermal: Boolean = false,
    val severeThermal: Boolean = false,
    val lowRam: Boolean = false,
) {
    val isSimulated: Boolean
        get() = preset != DemoTelemetryPreset.LIVE ||
            forceOffline ||
            forceCaptivePortal ||
            poorNetwork ||
            lowBattery ||
            moderateThermal ||
            severeThermal ||
            lowRam

    fun activeBadgeLabel(): String? {
        if (!isSimulated) return null
        val parts = buildList {
            if (preset != DemoTelemetryPreset.LIVE) {
                add(preset.displayLabel)
            }
            when {
                forceOffline && preset != DemoTelemetryPreset.OFFLINE -> add("Offline")
                !forceOffline && forceCaptivePortal &&
                    preset != DemoTelemetryPreset.OFFLINE &&
                    preset != DemoTelemetryPreset.CAPTIVE_PORTAL -> add("Captive Portal")
                !forceOffline && !forceCaptivePortal && poorNetwork &&
                    preset != DemoTelemetryPreset.OFFLINE &&
                    preset != DemoTelemetryPreset.CAPTIVE_PORTAL &&
                    preset != DemoTelemetryPreset.POOR_NETWORK -> add("120 kbps")
            }
            if (lowBattery && preset != DemoTelemetryPreset.LOW_BATTERY) {
                add("10% Batt")
            }
            when {
                severeThermal && preset != DemoTelemetryPreset.THERMAL_SEVERE -> add("Severe Thermal")
                !severeThermal && moderateThermal &&
                    preset != DemoTelemetryPreset.THERMAL_SEVERE &&
                    preset != DemoTelemetryPreset.THERMAL_MODERATE -> add("Mod Thermal")
            }
            if (lowRam && preset != DemoTelemetryPreset.LOW_RAM) {
                add("256 MB RAM")
            }
        }
        return "SIMULATED: ${parts.joinToString(" · ")}"
    }

    /**
     * Produces a valid Draft 2020-12 [DeviceContext] overlay without mutating live hardware state.
     *
     * Note: `localEngine` always stays truthful to real `LocalLlmEngine.availability`.
     */
    fun applyTo(live: DeviceContext): DeviceContext {
        if (!isSimulated) return live
        var ctx = live
        val offline = forceOffline || preset == DemoTelemetryPreset.OFFLINE
        val captive = !offline && (forceCaptivePortal || preset == DemoTelemetryPreset.CAPTIVE_PORTAL)
        val poor = !offline && !captive && (poorNetwork || preset == DemoTelemetryPreset.POOR_NETWORK)
        val lowBatt = lowBattery || preset == DemoTelemetryPreset.LOW_BATTERY
        val sevTherm = severeThermal || preset == DemoTelemetryPreset.THERMAL_SEVERE
        val modTherm = !sevTherm && (moderateThermal || preset == DemoTelemetryPreset.THERMAL_MODERATE)
        val lowMem = lowRam || preset == DemoTelemetryPreset.LOW_RAM

        if (offline) {
            ctx = ctx.copy(
                network = NetworkContext(
                    isConnected = false,
                    isValidated = false,
                    isMetered = false,
                    transport = NetworkTransport.NONE,
                    downstreamKbps = null,
                ),
            )
        } else if (captive) {
            ctx = ctx.copy(
                network = ctx.network.copy(
                    isConnected = true,
                    isValidated = false,
                    transport = NetworkTransport.WIFI,
                ),
            )
        } else if (poor) {
            ctx = ctx.copy(
                network = ctx.network.copy(
                    isConnected = true,
                    isValidated = true,
                    isMetered = true,
                    transport = NetworkTransport.CELLULAR,
                    downstreamKbps = 120,
                ),
            )
        }

        if (lowBatt) {
            ctx = ctx.copy(
                battery = ctx.battery.copy(
                    levelPct = 10,
                    isCharging = false,
                    powerSaveMode = true,
                ),
            )
        }

        if (sevTherm) {
            ctx = ctx.copy(
                thermal = ThermalContext(
                    status = ThermalStatus.SEVERE,
                    headroom = 1.05,
                    effectiveStatus = ThermalStatus.SEVERE,
                ),
            )
        } else if (modTherm) {
            ctx = ctx.copy(
                thermal = ThermalContext(
                    status = ThermalStatus.MODERATE,
                    headroom = 0.96,
                    effectiveStatus = ThermalStatus.MODERATE,
                ),
            )
        }

        if (lowMem) {
            ctx = ctx.copy(
                memory = ctx.memory.copy(
                    availMemMb = 256,
                    totalMemMb = maxOf(ctx.memory.totalMemMb, 2048),
                    lowMemory = true,
                ),
            )
        }

        return ctx
    }

    companion object {
        val LIVE: DemoTelemetryOverride = DemoTelemetryOverride()

        fun fromPreset(preset: DemoTelemetryPreset): DemoTelemetryOverride =
            DemoTelemetryOverride(preset = preset)
    }
}
