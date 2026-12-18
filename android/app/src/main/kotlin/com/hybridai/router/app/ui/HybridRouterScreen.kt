package com.hybridai.router.app.ui

import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Lock
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AssistChip
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.hybridai.router.app.orchestrator.RoutingStrategy
import com.hybridai.router.core.PrivacyMode

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun HybridRouterScreen(
    viewModel: RouterViewModel,
    modifier: Modifier = Modifier,
) {
    val uiState by viewModel.uiState.collectAsStateWithLifecycle()

    Scaffold(
        modifier = modifier.fillMaxSize(),
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text(
                            text = "Hybrid AI Router",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold,
                        )
                        Text(
                            text = if (uiState.isRouterReady) {
                                "On-device ML router ready · ${uiState.routingStrategy.displayLabel}"
                            } else {
                                "Warming router model..."
                            },
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                },
                actions = {
                    IconButton(onClick = { viewModel.refreshTelemetry() }) {
                        Icon(
                            imageVector = Icons.Filled.Refresh,
                            contentDescription = "Refresh telemetry",
                        )
                    }
                    IconButton(onClick = { viewModel.setSettingsSheetOpen(true) }) {
                        Icon(
                            imageVector = Icons.Filled.Settings,
                            contentDescription = "Settings and Models",
                        )
                    }
                },
            )
        },
        bottomBar = {
            PromptInputBar(
                promptInput = uiState.promptInput,
                isQueryRunning = uiState.isQueryRunning,
                onPromptChanged = viewModel::onPromptChanged,
                onSubmit = { viewModel.submitPrompt() },
                onCancel = viewModel::cancelActiveQuery,
            )
        },
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding),
        ) {
            TelemetryHudBar(
                hud = uiState.telemetryHud,
                onSelectPreset = viewModel::setTelemetryOverridePreset,
            )

            PrivacyModeRow(
                selectedMode = uiState.privacyMode,
                onSelectMode = viewModel::setPrivacyMode,
            )

            StrategySelectorRow(
                selectedStrategy = uiState.routingStrategy,
                sessionCacheTurnCount = uiState.sessionCacheTurnCount,
                onSelectStrategy = viewModel::setRoutingStrategy,
                onResetSessionCache = viewModel::resetSessionCache,
            )

            if (uiState.privacyMode == PrivacyMode.ALLOW_CLOUD) {
                Surface(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 12.dp, vertical = 4.dp),
                    shape = RoundedCornerShape(8.dp),
                    color = MaterialTheme.colorScheme.errorContainer,
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        Icon(
                            imageVector = Icons.Filled.Warning,
                            contentDescription = "Allow Cloud warning",
                            tint = MaterialTheme.colorScheme.onErrorContainer,
                            modifier = Modifier.size(16.dp),
                        )
                        Text(
                            text = "Allow Cloud mode permits unredacted prompts (including PII) to be sent to the cloud backend.",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onErrorContainer,
                        )
                    }
                }
            }

            val topError = uiState.routerInitError ?: uiState.bannerMessage
            if (!topError.isNullOrBlank()) {
                Surface(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 12.dp, vertical = 4.dp),
                    shape = RoundedCornerShape(8.dp),
                    color = MaterialTheme.colorScheme.secondaryContainer,
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween,
                    ) {
                        Text(
                            text = topError,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSecondaryContainer,
                            modifier = Modifier.weight(1f),
                        )
                        if (uiState.bannerMessage != null) {
                            IconButton(
                                onClick = viewModel::dismissBanner,
                                modifier = Modifier.size(24.dp),
                            ) {
                                Icon(
                                    imageVector = Icons.Filled.Close,
                                    contentDescription = "Dismiss",
                                    modifier = Modifier.size(16.dp),
                                )
                            }
                        }
                    }
                }
            }

            HorizontalDivider()

            if (uiState.turns.isEmpty()) {
                EmptyRouterState(
                    onPickSample = { sample -> viewModel.submitPrompt(sample) },
                    modifier = Modifier
                        .fillMaxWidth()
                        .weight(1f),
                )
            } else {
                LazyColumn(
                    modifier = Modifier
                        .fillMaxWidth()
                        .weight(1f),
                    contentPadding = PaddingValues(12.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    items(
                        items = uiState.turns,
                        key = { it.id },
                    ) { turn ->
                        TurnCard(
                            turn = turn,
                            isQueryRunning = uiState.isQueryRunning,
                            onToggleRationale = viewModel::toggleRationaleExpanded,
                            onDeepenInCloud = viewModel::deepenTurnInCloud,
                            isOnline = uiState.telemetryHud.isOnline,
                            onSyncOfflineTurn = viewModel::syncAndReconcileOfflineTurn,
                            onRetryOfflineAutoSync = viewModel::retryOfflineAutoSync,
                            onToggleOfflineDiff = viewModel::toggleOfflineDiffExpanded,
                        )
                    }
                }
            }
        }
    }

    if (uiState.settings.isOpen) {
        SettingsAndModelsSheet(
            settings = uiState.settings,
            onDismiss = { viewModel.setSettingsSheetOpen(false) },
            onBackendUrlChanged = viewModel::updateBackendBaseUrl,
            onAuthTokenChanged = viewModel::updateAuthToken,
            onHfTokenChanged = viewModel::updateHfToken,
            onCheckHealth = viewModel::checkBackendHealth,
            onSelectBackend = viewModel::setSelectedBackend,
            onDownloadModel = viewModel::downloadModel,
            onCancelDownload = viewModel::cancelDownload,
            onLoadModel = viewModel::loadModel,
            onUnloadModel = viewModel::unloadModel,
            onDeleteModel = viewModel::deleteModel,
            onSideloadModelIdChanged = viewModel::updateSideloadModelId,
            onSideloadPathChanged = viewModel::updateSideloadPath,
            onRegisterSideload = viewModel::registerSideloadedModel,
            onExportTelemetry = viewModel::exportTelemetryJsonl,
            onSelectLocalRuntime = viewModel::selectLocalEngineRuntime,
            onLlamaServerUrlChanged = viewModel::updateLlamaServerBaseUrl,
            onConnectLlamaServer = viewModel::connectLlamaServer,
            onGgufDownloadUrlChanged = viewModel::updateGgufDownloadUrl,
        )
    }
}

@Composable
private fun PrivacyModeRow(
    selectedMode: PrivacyMode,
    onSelectMode: (PrivacyMode) -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .horizontalScroll(rememberScrollState())
            .padding(horizontal = 12.dp, vertical = 4.dp),
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(
            imageVector = Icons.Filled.Lock,
            contentDescription = "Privacy Mode",
            modifier = Modifier.size(16.dp),
            tint = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        listOf(
            PrivacyMode.STRICT_LOCAL to "Strict Local",
            PrivacyMode.REDACT_THEN_CLOUD to "Redact -> Cloud",
            PrivacyMode.ALLOW_CLOUD to "Allow Cloud",
        ).forEach { (mode, label) ->
            FilterChip(
                selected = selectedMode == mode,
                onClick = { onSelectMode(mode) },
                label = { Text(label, style = MaterialTheme.typography.labelSmall) },
            )
        }
    }
}

@Composable
private fun StrategySelectorRow(
    selectedStrategy: RoutingStrategy,
    sessionCacheTurnCount: Int,
    onSelectStrategy: (RoutingStrategy) -> Unit,
    onResetSessionCache: () -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .horizontalScroll(rememberScrollState())
            .padding(horizontal = 12.dp, vertical = 2.dp),
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        STRATEGY_CHIP_ITEMS.forEach { (strategy, label) ->
            FilterChip(
                selected = selectedStrategy == strategy,
                onClick = { onSelectStrategy(strategy) },
                label = { Text(label, style = MaterialTheme.typography.labelSmall) },
            )
        }
        if ((selectedStrategy == RoutingStrategy.V3_FULL_STACK ||
                selectedStrategy == RoutingStrategy.CO_GEN_SPLIT) &&
            sessionCacheTurnCount > 0
        ) {
            AssistChip(
                onClick = onResetSessionCache,
                label = {
                    Text(
                        text = "Reset Cache ($sessionCacheTurnCount)",
                        style = MaterialTheme.typography.labelSmall,
                    )
                },
            )
        }
    }
}

private val STRATEGY_CHIP_ITEMS: List<Pair<RoutingStrategy, String>> = listOf(
    RoutingStrategy.OFFLINE_FIRST_RECONCILE to "Offline-First",
    RoutingStrategy.V1_STATIC_ML to "v1 Static ML",
    RoutingStrategy.V2_EXPECTED_UTILITY to "v2 Utility",
    RoutingStrategy.V3_FULL_STACK to "v3 Full Stack",
    RoutingStrategy.CO_GEN_SPLIT to "Co-Gen Split",
    RoutingStrategy.LOCAL_FIRST_CASCADE to "Local-First",
    RoutingStrategy.AVAILABILITY_HYBRID to "Firebase-Style",
    RoutingStrategy.ALWAYS_LOCAL to "Always Local",
    RoutingStrategy.ALWAYS_CLOUD_WEB to "Always Cloud",
)

@Composable
private fun EmptyRouterState(
    onPickSample: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    Box(
        modifier = modifier.padding(16.dp),
        contentAlignment = Alignment.Center,
    ) {
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Text(
                text = "Ask a question or try a routing demo:",
                style = MaterialTheme.typography.titleSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            SAMPLE_PROMPTS.forEach { (label, prompt) ->
                AssistChip(
                    onClick = { onPickSample(prompt) },
                    label = { Text(label) },
                )
            }
        }
    }
}

@Composable
private fun PromptInputBar(
    promptInput: String,
    isQueryRunning: Boolean,
    onPromptChanged: (String) -> Unit,
    onSubmit: () -> Unit,
    onCancel: () -> Unit,
) {
    Surface(
        tonalElevation = 2.dp,
        modifier = Modifier
            .fillMaxWidth()
            .imePadding()
            .navigationBarsPadding(),
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            OutlinedTextField(
                value = promptInput,
                onValueChange = onPromptChanged,
                placeholder = { Text("Ask on-device or cloud research...") },
                maxLines = 4,
                modifier = Modifier.weight(1f),
            )
            Spacer(modifier = Modifier.width(8.dp))
            if (isQueryRunning) {
                FilledIconButton(onClick = onCancel) {
                    Icon(
                        imageVector = Icons.Filled.Close,
                        contentDescription = "Cancel query",
                    )
                }
            } else {
                FilledIconButton(
                    onClick = onSubmit,
                    enabled = promptInput.isNotBlank(),
                ) {
                    Icon(
                        imageVector = Icons.AutoMirrored.Filled.Send,
                        contentDescription = "Send prompt",
                    )
                }
            }
        }
    }
}

private val SAMPLE_PROMPTS: List<Pair<String, String>> = listOf(
    "Offline-First (Private + Live)" to "Draft a concise reply to Sarah Chen at Acme Robotics (account IBAN DE89 3704 0044 0532 0130 00) confirming our Q3 budget and quoting today's European Central Bank deposit facility rate.",
    "Offline-First (Premise Check)" to "Write a brief update for our engineering team explaining that Python 3.14 removed the GIL completely by default and listing two things to verify before upgrading.",
    "Local Summarize" to "Summarize this short meeting note into two bullets: Team finished API tests early and deferred dark mode to next sprint.",
    "Cloud Web Research" to "Compare Google Cloud Spanner, CockroachDB, and Amazon Aurora DSQL for globally distributed financial workloads with citations.",
    "Privacy PII Check" to "Look up today's gold price and IRS filing dates for secret.user@example.org with SSN 123-45-6789.",
    "Co-Gen Privacy Split" to "Draft a concise reply to claire.bennett@northstar-treasury.example confirming our quarterly settlement to IBAN DE89 3704 0044 0532 0130 00, and include today's European Central Bank deposit facility rate.",
)
