package com.hybridai.router.app.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material.icons.filled.KeyboardArrowUp
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.hybridai.router.app.orchestrator.DemoTelemetryPreset
import com.hybridai.router.core.NetworkTransport

@Composable
fun TelemetryHudBar(
    hud: TelemetryHudUi,
    onSelectPreset: (DemoTelemetryPreset) -> Unit,
    modifier: Modifier = Modifier,
) {
    var showSimulator by rememberSaveable { mutableStateOf(false) }

    Surface(
        modifier = modifier
            .fillMaxWidth()
            .padding(horizontal = 12.dp, vertical = 4.dp),
        shape = RoundedCornerShape(14.dp),
        color = MaterialTheme.colorScheme.surfaceContainer,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 10.dp, vertical = 6.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Row(
                    modifier = Modifier
                        .weight(1f)
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    if (hud.isSimulatedOverride) {
                        Surface(
                            color = MaterialTheme.colorScheme.errorContainer,
                            shape = RoundedCornerShape(999.dp),
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Icon(
                                    imageVector = Icons.Filled.Warning,
                                    contentDescription = "Simulated telemetry active",
                                    tint = MaterialTheme.colorScheme.onErrorContainer,
                                    modifier = Modifier.size(12.dp),
                                )
                                Spacer(modifier = Modifier.width(3.dp))
                                Text(
                                    text = hud.simulationBadgeLabel ?: "SIMULATED",
                                    style = MaterialTheme.typography.labelSmall,
                                    fontWeight = FontWeight.Bold,
                                    color = MaterialTheme.colorScheme.onErrorContainer,
                                )
                            }
                        }
                    }

                    HudPill(text = formatNetworkLabel(hud), highlighted = hud.isOnline)
                    HudPill(text = formatBatteryLabel(hud))
                    HudPill(text = "Therm ${hud.thermalStatus.wireValue}")
                    HudPill(text = "RAM ${hud.availMemMb}MB")
                    HudPill(
                        text = hud.localEngineStateLabel,
                        highlighted = hud.isLocalLoaded,
                    )
                }

                TextButton(
                    onClick = { showSimulator = !showSimulator },
                ) {
                    Text(
                        text = "Simulate",
                        style = MaterialTheme.typography.labelSmall,
                    )
                    Icon(
                        imageVector = if (showSimulator) {
                            Icons.Filled.KeyboardArrowUp
                        } else {
                            Icons.Filled.KeyboardArrowDown
                        },
                        contentDescription = "Toggle Demo Telemetry Simulator",
                        modifier = Modifier.size(16.dp),
                    )
                }
            }

            AnimatedVisibility(visible = showSimulator || hud.isSimulatedOverride) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    DemoTelemetryPreset.entries.forEach { preset ->
                        FilterChip(
                            selected = hud.overridePreset == preset,
                            onClick = { onSelectPreset(preset) },
                            label = {
                                Text(
                                    text = preset.displayLabel,
                                    style = MaterialTheme.typography.labelSmall,
                                )
                            },
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun HudPill(
    text: String,
    highlighted: Boolean = false,
) {
    Surface(
        shape = RoundedCornerShape(999.dp),
        color = if (highlighted) {
            MaterialTheme.colorScheme.secondaryContainer
        } else {
            MaterialTheme.colorScheme.surface
        },
    ) {
        Text(
            text = text,
            style = MaterialTheme.typography.labelSmall,
            color = if (highlighted) {
                MaterialTheme.colorScheme.onSecondaryContainer
            } else {
                MaterialTheme.colorScheme.onSurfaceVariant
            },
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
        )
    }
}

private fun formatNetworkLabel(hud: TelemetryHudUi): String = when {
    !hud.isOnline -> "Offline"
    !hud.isValidated -> "Captive Portal"
    hud.downstreamKbps != null && hud.downstreamKbps in 1..250 ->
        "${hud.transport.wireValue} ${hud.downstreamKbps}kbps"

    hud.transport == NetworkTransport.WIFI -> "Wi-Fi"
    else -> hud.transport.wireValue
}

private fun formatBatteryLabel(hud: TelemetryHudUi): String {
    if (hud.batteryPct < 0) return "Batt --"
    val suffix = when {
        hud.isCharging -> "+"
        hud.powerSaveMode -> " Saver"
        else -> ""
    }
    return "Batt ${hud.batteryPct}%$suffix"
}
