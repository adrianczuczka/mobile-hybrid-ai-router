package com.hybridai.router.app.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.clickable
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
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material.icons.filled.KeyboardArrowUp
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
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import com.hybridai.router.ondevice.LlmBackend
import com.hybridai.router.ondevice.LocalEngineRuntimeKind
import com.hybridai.router.ondevice.ModelCatalog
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
    onDiagnosticsGistTokenChanged: (String) -> Unit = {},
    onSyncDiagnosticsToGist: () -> Unit = {},
    onReadDiagnosticsJsonl: () -> String = { "" },
    onClearDiagnostics: () -> Unit = {},
    onToggleReviewChecksBeforeSend: (Boolean) -> Unit = {},
) {
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    val clipboard = LocalClipboardManager.current
    var showRuntimeSection by rememberSaveable {
        mutableStateOf(settings.localEngineRuntime == LocalEngineRuntimeKind.LLAMA_SERVER_HTTP)
    }
    var showAdvancedModels by rememberSaveable { mutableStateOf(false) }
    var showCloudBackend by rememberSaveable { mutableStateOf(false) }
    var showDiagnostics by rememberSaveable { mutableStateOf(false) }
    var copiedDiagnostics by rememberSaveable { mutableStateOf(false) }
    var showTelemetry by rememberSaveable { mutableStateOf(false) }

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
                text = "Models & Settings",
                style = MaterialTheme.typography.headlineSmall,
            )

            // Section 1 (Primary): On-Device Models right at the top
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Text(
                    text = "On-Device Models",
                    style = MaterialTheme.typography.titleMedium,
                )
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    listOf(LlmBackend.GPU, LlmBackend.CPU).forEach { backend ->
                        FilterChip(
                            selected = settings.selectedBackend == backend,
                            onClick = { onSelectBackend(backend) },
                            label = { Text(backend.name, style = MaterialTheme.typography.labelSmall) },
                        )
                    }
                }
            }

            settings.modelActionError?.let { err ->
                Surface(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(12.dp),
                    color = MaterialTheme.colorScheme.errorContainer,
                ) {
                    Text(
                        text = err,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onErrorContainer,
                        modifier = Modifier.padding(10.dp),
                    )
                }
            }
            settings.modelActionNotice?.let { note ->
                Surface(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(12.dp),
                    color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.65f),
                ) {
                    Text(
                        text = note,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onPrimaryContainer,
                        modifier = Modifier.padding(10.dp),
                    )
                }
            }

            settings.catalogModels.forEach { item ->
                val tierLabel = when (item.spec.id) {
                    ModelCatalog.OFFLINE_FIRST_QWEN3_1_7B_Q4KM.id -> "Recommended · 1.7B Fast Mobile"
                    ModelCatalog.OFFLINE_FIRST_QWEN3_4B_Q4KM.id -> "4B Higher Recall · Offline-First"
                    else -> null
                }
                ModelCatalogCard(
                    item = item,
                    tierBadgeLabel = tierLabel,
                    onDownload = { onDownloadModel(item.spec) },
                    onCancelDownload = { onCancelDownload(item.spec.id) },
                    onLoad = { onLoadModel(item.spec.id) },
                    onUnload = onUnloadModel,
                    onDelete = { onDeleteModel(item.spec.id) },
                )
            }

            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))

            // Offline-First Verification Privacy Control
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(vertical = 4.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Column(
                    modifier = Modifier
                        .weight(1f)
                        .padding(end = 12.dp),
                    verticalArrangement = Arrangement.spacedBy(2.dp),
                ) {
                    Text(
                        text = "Review checks before sending",
                        style = MaterialTheme.typography.titleSmall,
                        color = MaterialTheme.colorScheme.onSurface,
                    )
                    Text(
                        text = "Require explicit approval before blinded offline checks sync when you reconnect.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Switch(
                    checked = settings.reviewChecksBeforeSend,
                    onCheckedChange = onToggleReviewChecksBeforeSend,
                )
            }

            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))

            // Collapsible Section 2: Local Runtime & llama-server
            CollapsibleSectionHeader(
                title = "Runtime & llama-server",
                subtitle = settings.localEngineRuntime.displayLabel,
                expanded = showRuntimeSection,
                onToggle = { showRuntimeSection = !showRuntimeSection },
            )
            AnimatedVisibility(visible = showRuntimeSection) {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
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
                                Text("Run `adb reverse tcp:8080 tcp:8080` and connect to http://127.0.0.1:8080/v1")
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
                }
            }

            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))

            // Collapsible Section 3: Advanced Model Options (HF Token, Custom GGUF URL, Sideload)
            CollapsibleSectionHeader(
                title = "Tokens, Custom URL & Sideload",
                subtitle = "Optional Hugging Face token or local .gguf / .litertlm file",
                expanded = showAdvancedModels,
                onToggle = { showAdvancedModels = !showAdvancedModels },
            )
            AnimatedVisibility(visible = showAdvancedModels) {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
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
                        label = { Text("Custom GGUF URL override (optional)") },
                        placeholder = { Text("Defaults to adriczuczka/offline-first-qwen3-4b-v1.2-gguf") },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth(),
                    )
                    Text(
                        text = "Sideload Local .litertlm or .gguf File",
                        style = MaterialTheme.typography.labelLarge,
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
                }
            }

            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))

            // Collapsible Section 4: Cloud Research Backend (optional, for v1-v3 hybrid cloud modes)
            CollapsibleSectionHeader(
                title = "Cloud Research Backend",
                subtitle = settings.backendBaseUrl,
                expanded = showCloudBackend,
                onToggle = { showCloudBackend = !showCloudBackend },
            )
            AnimatedVisibility(visible = showCloudBackend) {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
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
                }
            }

            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))

            // Collapsible Section 4.5: Offline-First Phone Diagnostics & Live Gist Sync
            CollapsibleSectionHeader(
                title = "Diagnostics & Live Logs",
                subtitle = "${settings.diagnosticsEventCount} event(s) · numeric metrics only, no prompts/PII",
                expanded = showDiagnostics,
                onToggle = { showDiagnostics = !showDiagnostics },
            )
            AnimatedVisibility(visible = showDiagnostics) {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(
                        text = "Logs GPU/CPU backend, load time, TTFT, tok/s, RAM, thermal state, and sanitized errors (never prompts or drafts). Copy directly or add a GitHub 'gist' token to auto-sync to a private Gist.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Row(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        OutlinedButton(
                            onClick = {
                                val text = onReadDiagnosticsJsonl()
                                if (text.isNotBlank()) {
                                    clipboard.setText(AnnotatedString(text))
                                    copiedDiagnostics = true
                                }
                            },
                            enabled = settings.diagnosticsEventCount > 0,
                        ) {
                            Icon(
                                imageVector = if (copiedDiagnostics) Icons.Filled.Check else Icons.Filled.Share,
                                contentDescription = null,
                                modifier = Modifier.size(16.dp),
                            )
                            Spacer(modifier = Modifier.width(6.dp))
                            Text(if (copiedDiagnostics) "Copied" else "Copy Diagnostics")
                        }
                        if (settings.diagnosticsEventCount > 0) {
                            TextButton(onClick = {
                                copiedDiagnostics = false
                                onClearDiagnostics()
                            }) {
                                Text("Clear")
                            }
                        }
                    }

                    OutlinedTextField(
                        value = settings.diagnosticsGistToken,
                        onValueChange = onDiagnosticsGistTokenChanged,
                        label = { Text("GitHub Gist Token (optional, 'gist' scope)") },
                        placeholder = { Text("ghp_... or github_pat_...") },
                        singleLine = true,
                        visualTransformation = PasswordVisualTransformation(),
                        modifier = Modifier.fillMaxWidth(),
                    )

                    Button(
                        onClick = onSyncDiagnosticsToGist,
                        enabled = settings.diagnosticsGistToken.isNotBlank() &&
                            settings.diagnosticsEventCount > 0 &&
                            settings.diagnosticsSyncStatus !is DiagnosticsSyncUi.Syncing,
                    ) {
                        Icon(
                            imageVector = Icons.Filled.Refresh,
                            contentDescription = null,
                            modifier = Modifier.size(16.dp),
                        )
                        Spacer(modifier = Modifier.width(6.dp))
                        Text("Sync to Private Gist")
                    }

                    when (val sync = settings.diagnosticsSyncStatus) {
                        DiagnosticsSyncUi.Idle -> {
                            if (settings.diagnosticsGistUrl.isNotBlank()) {
                                Text(
                                    text = "Private Gist: ${settings.diagnosticsGistUrl}",
                                    style = MaterialTheme.typography.labelSmall,
                                    fontFamily = FontFamily.Monospace,
                                    color = MaterialTheme.colorScheme.secondary,
                                )
                            }
                        }

                        DiagnosticsSyncUi.Syncing -> CircularProgressIndicator(
                            modifier = Modifier.size(18.dp),
                            strokeWidth = 2.dp,
                        )

                        is DiagnosticsSyncUi.Synced -> Text(
                            text = "Synced ${sync.uploadedLines} event(s) to private Gist:\n${sync.gistUrl}",
                            style = MaterialTheme.typography.labelSmall,
                            fontFamily = FontFamily.Monospace,
                            color = MaterialTheme.colorScheme.secondary,
                        )

                        is DiagnosticsSyncUi.Error -> Text(
                            text = sync.message,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.error,
                        )
                    }
                }
            }

            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))

            // Collapsible Section 5: Zero-PII Telemetry Export
            CollapsibleSectionHeader(
                title = "Session Telemetry Export",
                subtitle = "Zero-PII JSONL routing & latency log",
                expanded = showTelemetry,
                onToggle = { showTelemetry = !showTelemetry },
            )
            AnimatedVisibility(visible = showTelemetry) {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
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
                }
            }

            Spacer(modifier = Modifier.height(20.dp))
        }
    }
}

@Composable
private fun CollapsibleSectionHeader(
    title: String,
    subtitle: String,
    expanded: Boolean,
    onToggle: () -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .clickable(onClick = onToggle)
            .padding(vertical = 6.dp, horizontal = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(
                text = title,
                style = MaterialTheme.typography.titleSmall,
                color = MaterialTheme.colorScheme.onSurface,
            )
            Text(
                text = subtitle,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 1,
            )
        }
        Icon(
            imageVector = if (expanded) Icons.Filled.KeyboardArrowUp else Icons.Filled.KeyboardArrowDown,
            contentDescription = if (expanded) "Collapse $title" else "Expand $title",
            tint = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun ModelCatalogCard(
    item: CatalogModelItemUi,
    tierBadgeLabel: String?,
    onDownload: () -> Unit,
    onCancelDownload: () -> Unit,
    onLoad: () -> Unit,
    onUnload: () -> Unit,
    onDelete: () -> Unit,
) {
    val isFeatured = tierBadgeLabel != null
    val containerColor = if (isFeatured) {
        MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.38f)
    } else {
        MaterialTheme.colorScheme.surfaceContainerLow
    }

    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(16.dp),
        color = containerColor,
        tonalElevation = if (isFeatured) 2.dp else 0.dp,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.Top,
            ) {
                Column(
                    modifier = Modifier.weight(1f),
                    verticalArrangement = Arrangement.spacedBy(3.dp),
                ) {
                    if (tierBadgeLabel != null) {
                        Surface(
                            shape = RoundedCornerShape(999.dp),
                            color = MaterialTheme.colorScheme.primary,
                        ) {
                            Text(
                                text = tierBadgeLabel,
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onPrimary,
                                modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
                            )
                        }
                    }
                    Text(
                        text = item.spec.displayName,
                        style = MaterialTheme.typography.titleSmall,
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
                    Surface(
                        shape = RoundedCornerShape(999.dp),
                        color = MaterialTheme.colorScheme.secondaryContainer,
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(4.dp),
                        ) {
                            Icon(
                                imageVector = Icons.Filled.Check,
                                contentDescription = "Loaded",
                                tint = MaterialTheme.colorScheme.onSecondaryContainer,
                                modifier = Modifier.size(14.dp),
                            )
                            Text(
                                text = "Active",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSecondaryContainer,
                            )
                        }
                    }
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
                val progress = item.downloadProgress
                val fraction = progress?.progressFraction ?: 0f
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    LinearProgressIndicator(
                        progress = { fraction },
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(6.dp)
                            .clip(RoundedCornerShape(999.dp)),
                    )
                    if (progress != null && progress.totalBytes > 0L) {
                        val doneMb = progress.bytesDownloaded.toDouble() / (1024.0 * 1024.0)
                        val totalMb = progress.totalBytes.toDouble() / (1024.0 * 1024.0)
                        Text(
                            text = String.format(
                                Locale.ROOT,
                                "%.0f%% · %.0f / %.0f MB",
                                fraction * 100f,
                                doneMb,
                                totalMb,
                            ),
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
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
