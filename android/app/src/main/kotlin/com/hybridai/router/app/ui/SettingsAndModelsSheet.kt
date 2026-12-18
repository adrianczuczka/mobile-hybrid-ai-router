package com.hybridai.router.app.ui

import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import com.hybridai.router.ondevice.LlmBackend
import com.hybridai.router.ondevice.LocalEngineRuntimeKind
import com.hybridai.router.ondevice.ModelSpec
import java.util.Locale

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsAndModelsSheet(
    settings: SettingsSheetUi,
    onDismiss: () -> Unit,
    onBackendUrlChanged: (String) -> Unit,
    onAuthTokenChanged: (String) -> Unit,
    onHfTokenChanged: (String) -> Unit,
    onCheckHealth: () -> Unit,
    onSelectBackend: (LlmBackend) -> Unit,
    onDownloadModel: (ModelSpec) -> Unit,
    onCancelDownload: (String) -> Unit,
    onLoadModel: (String) -> Unit,
    onUnloadModel: () -> Unit,
    onDeleteModel: (String) -> Unit,
    onSideloadModelIdChanged: (String) -> Unit,
    onSideloadPathChanged: (String) -> Unit,
    onRegisterSideload: () -> Unit,
    onExportTelemetry: () -> Unit,
    onSelectLocalRuntime: (LocalEngineRuntimeKind) -> Unit = {},
    onLlamaServerUrlChanged: (String) -> Unit = {},
    onConnectLlamaServer: () -> Unit = {},
    onGgufDownloadUrlChanged: (String) -> Unit = {},
) {
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Text(
                text = "Settings, On-Device Models & Telemetry",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
            )

            // Section 1: Cloud Backend
            Text(
                text = "Cloud Research Backend",
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.SemiBold,
            )
            OutlinedTextField(
                value = settings.backendBaseUrl,
                onValueChange = onBackendUrlChanged,
                label = { Text("Backend Base URL") },
                singleLine = true,
                isError = settings.backendUrlError != null,
                supportingText = settings.backendUrlError?.let { err -> { Text(err) } },
                modifier = Modifier.fillMaxWidth(),
            )
            OutlinedTextField(
                value = settings.authToken,
                onValueChange = onAuthTokenChanged,
                label = { Text("API Bearer Token (optional)") },
                singleLine = true,
                visualTransformation = PasswordVisualTransformation(),
                modifier = Modifier.fillMaxWidth(),
            )
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Button(
                    onClick = onCheckHealth,
                    enabled = settings.healthStatus !is HealthCheckUi.Checking,
                ) {
                    Icon(
                        imageVector = Icons.Filled.Refresh,
                        contentDescription = null,
                        modifier = Modifier.size(16.dp),
                    )
                    Spacer(modifier = Modifier.width(6.dp))
                    Text("Check /v1/health")
                }

                when (val status = settings.healthStatus) {
                    HealthCheckUi.Idle -> Unit
                    HealthCheckUi.Checking -> CircularProgressIndicator(
                        modifier = Modifier.size(20.dp),
                        strokeWidth = 2.dp,
                    )

                    is HealthCheckUi.Ok -> Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        Icon(
                            imageVector = Icons.Filled.CheckCircle,
                            contentDescription = "Healthy",
                            tint = MaterialTheme.colorScheme.secondary,
                            modifier = Modifier.size(18.dp),
                        )
                        Text(
                            text = "${status.status.uppercase(Locale.ROOT)} · ${status.llmProvider} " +
                                "(${status.llmModel ?: "unconfigured"})",
                            style = MaterialTheme.typography.labelSmall,
                        )
                    }

                    is HealthCheckUi.Error -> Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        Icon(
                            imageVector = Icons.Filled.Warning,
                            contentDescription = "Unhealthy",
                            tint = MaterialTheme.colorScheme.error,
                            modifier = Modifier.size(18.dp),
                        )
                        Text(
                            text = status.message,
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.error,
                        )
                    }
                }
            }

            HorizontalDivider()

            // Section 2: On-Device Model Manager & Local Runtime
            Text(
                text = "Local Model Runtime & Models",
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.SemiBold,
            )
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                LocalEngineRuntimeKind.entries.forEach { runtime ->
                    FilterChip(
                        selected = settings.localEngineRuntime == runtime,
                        onClick = { onSelectLocalRuntime(runtime) },
                        label = { Text(runtime.displayLabel, style = MaterialTheme.typography.labelSmall) },
                    )
                }
            }
            if (settings.localEngineRuntime == LocalEngineRuntimeKind.LLAMA_SERVER_HTTP) {
                OutlinedTextField(
                    value = settings.llamaServerBaseUrl,
                    onValueChange = onLlamaServerUrlChanged,
                    label = { Text("llama-server URL (ADB reverse or LAN)") },
                    supportingText = {
                        Text("Tip: run `adb reverse tcp:8080 tcp:8080` and connect to http://127.0.0.1:8080/v1")
                    },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth(),
                )
                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Button(onClick = onConnectLlamaServer) {
                        Icon(
                            imageVector = Icons.Filled.PlayArrow,
                            contentDescription = null,
                            modifier = Modifier.size(16.dp),
                        )
                        Spacer(modifier = Modifier.width(6.dp))
                        Text("Connect llama-server")
                    }
                    OutlinedButton(onClick = onUnloadModel) {
                        Text("Disconnect")
                    }
                }
            }
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Text(
                    text = "Backend:",
                    style = MaterialTheme.typography.labelMedium,
                )
                listOf(LlmBackend.GPU, LlmBackend.CPU).forEach { backend ->
                    FilterChip(
                        selected = settings.selectedBackend == backend,
                        onClick = { onSelectBackend(backend) },
                        label = { Text(backend.name) },
                    )
                }
            }

            OutlinedTextField(
                value = settings.hfToken,
                onValueChange = onHfTokenChanged,
                label = { Text("HuggingFace Token (optional, for private/gated models)") },
                singleLine = true,
                visualTransformation = PasswordVisualTransformation(),
                modifier = Modifier.fillMaxWidth(),
            )

            OutlinedTextField(
                value = settings.ggufDownloadUrl,
                onValueChange = onGgufDownloadUrlChanged,
                label = { Text("Offline-First GGUF Download URL (HTTPS / Hugging Face)") },
                placeholder = { Text("https://huggingface.co/.../qwen3_4b_offline_first_v12_grpo-imatrix-Q4_K_M.gguf") },
                singleLine = true,
                modifier = Modifier.fillMaxWidth(),
            )

            settings.modelActionError?.let { err ->
                Text(
                    text = err,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.error,
                )
            }
            settings.modelActionNotice?.let { note ->
                Text(
                    text = note,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.primary,
                )
            }

            settings.catalogModels.forEach { item ->
                ModelCatalogCard(
                    item = item,
                    onDownload = { onDownloadModel(item.spec) },
                    onCancelDownload = { onCancelDownload(item.spec.id) },
                    onLoad = { onLoadModel(item.spec.id) },
                    onUnload = onUnloadModel,
                    onDelete = { onDeleteModel(item.spec.id) },
                )
            }

            // Sideload registration
            Text(
                text = "Sideload Local .litertlm or .gguf File",
                style = MaterialTheme.typography.labelLarge,
                fontWeight = FontWeight.SemiBold,
            )
            OutlinedTextField(
                value = settings.sideloadModelIdInput,
                onValueChange = onSideloadModelIdChanged,
                label = { Text("Model ID") },
                singleLine = true,
                modifier = Modifier.fillMaxWidth(),
            )
            OutlinedTextField(
                value = settings.sideloadPathInput,
                onValueChange = onSideloadPathChanged,
                label = { Text("Absolute .litertlm or .gguf File Path") },
                singleLine = true,
                modifier = Modifier.fillMaxWidth(),
            )
            OutlinedButton(onClick = onRegisterSideload) {
                Icon(
                    imageVector = Icons.Filled.Add,
                    contentDescription = null,
                    modifier = Modifier.size(16.dp),
                )
                Spacer(modifier = Modifier.width(6.dp))
                Text("Register Sideloaded Model")
            }

            HorizontalDivider()

            // Section 3: Zero-PII Telemetry Export
            Text(
                text = "Session Telemetry Export (Zero-PII JSONL)",
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.SemiBold,
            )
            Text(
                text = "Exports SHA-256 prompt hashes, routing decisions, latencies, costs, and device telemetry without raw prompt or PII text.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Button(
                onClick = onExportTelemetry,
                enabled = settings.telemetryExportStatus !is TelemetryExportUi.Exporting,
            ) {
                Icon(
                    imageVector = Icons.Filled.Share,
                    contentDescription = null,
                    modifier = Modifier.size(16.dp),
                )
                Spacer(modifier = Modifier.width(6.dp))
                Text("Export Telemetry JSONL")
            }

            when (val export = settings.telemetryExportStatus) {
                TelemetryExportUi.Idle -> Unit
                TelemetryExportUi.Exporting -> CircularProgressIndicator(
                    modifier = Modifier.size(18.dp),
                    strokeWidth = 2.dp,
                )

                is TelemetryExportUi.Success -> Text(
                    text = "Exported ${export.recordCount} turn(s) to:\n${export.filePath}",
                    style = MaterialTheme.typography.labelSmall,
                    fontFamily = FontFamily.Monospace,
                    color = MaterialTheme.colorScheme.secondary,
                )

                is TelemetryExportUi.Error -> Text(
                    text = export.message,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.error,
                )
            }

            Spacer(modifier = Modifier.height(16.dp))
        }
    }
}

@Composable
private fun ModelCatalogCard(
    item: CatalogModelItemUi,
    onDownload: () -> Unit,
    onCancelDownload: () -> Unit,
    onLoad: () -> Unit,
    onUnload: () -> Unit,
    onDelete: () -> Unit,
) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(10.dp),
        color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.45f),
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(10.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = item.spec.displayName,
                        style = MaterialTheme.typography.bodyMedium,
                        fontWeight = FontWeight.SemiBold,
                    )
                    val sizeMb = item.spec.expectedSizeBytes.toDouble() / (1024.0 * 1024.0)
                    val authTag = if (item.spec.requiresAuth) " · HF Auth" else " · Keyless"
                    Text(
                        text = String.format(
                            Locale.ROOT,
                            "%.0f MB · %s · Min %dMB RAM%s",
                            sizeMb,
                            item.spec.quantization,
                            item.spec.minFreeRamMb,
                            authTag,
                        ),
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                if (item.isLoaded) {
                    Icon(
                        imageVector = Icons.Filled.Check,
                        contentDescription = "Loaded",
                        tint = MaterialTheme.colorScheme.secondary,
                    )
                }
            }

            item.preflight?.let { preflight ->
                if (!preflight.canDownload || !preflight.canLoad) {
                    val hints = buildList {
                        if (!preflight.canDownload && !item.isInstalled) {
                            val availMb = preflight.availableDiskBytes.toDouble() / (1024.0 * 1024.0)
                            val reqMb = preflight.requiredDiskBytes.toDouble() / (1024.0 * 1024.0)
                            add(String.format(Locale.ROOT, "Low storage (%.0f/%.0f MB free)", availMb, reqMb))
                        }
                        if (!preflight.canLoad) {
                            add("Low RAM (${preflight.availableRamMb}/${preflight.requiredRamMb} MB free)")
                        }
                    }
                    if (hints.isNotEmpty()) {
                        Text(
                            text = "Preflight: ${hints.joinToString(" · ")}",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.error,
                        )
                    }
                }
            }

            if (item.isDownloading) {
                val fraction = item.downloadProgress?.progressFraction ?: 0f
                LinearProgressIndicator(
                    progress = { fraction },
                    modifier = Modifier.fillMaxWidth(),
                )
            }

            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                when {
                    item.isDownloading -> OutlinedButton(onClick = onCancelDownload) {
                        Icon(Icons.Filled.Close, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(modifier = Modifier.width(4.dp))
                        Text("Cancel")
                    }

                    !item.isInstalled -> Button(onClick = onDownload) {
                        Text("Download")
                    }

                    item.isLoading -> CircularProgressIndicator(
                        modifier = Modifier.size(20.dp),
                        strokeWidth = 2.dp,
                    )

                    item.isLoaded -> OutlinedButton(onClick = onUnload) {
                        Text("Unload")
                    }

                    else -> Button(onClick = onLoad) {
                        Icon(Icons.Filled.PlayArrow, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(modifier = Modifier.width(4.dp))
                        Text("Load")
                    }
                }

                if (item.isInstalled && !item.isDownloading) {
                    TextButton(onClick = onDelete) {
                        Icon(
                            imageVector = Icons.Filled.Delete,
                            contentDescription = "Delete model",
                            modifier = Modifier.size(16.dp),
                        )
                        Spacer(modifier = Modifier.width(4.dp))
                        Text("Delete")
                    }
                }
            }
        }
    }
}
