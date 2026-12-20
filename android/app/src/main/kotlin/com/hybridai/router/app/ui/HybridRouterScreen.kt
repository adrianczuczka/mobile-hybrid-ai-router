package com.hybridai.router.app.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material.icons.filled.Lock
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AssistChip
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SmallFloatingActionButton
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextField
import androidx.compose.material3.TextFieldDefaults
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.hybridai.router.app.orchestrator.RoutingStrategy
import com.hybridai.router.core.PrivacyMode
import kotlinx.coroutines.launch

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun HybridRouterScreen(
    viewModel: RouterViewModel,
    modifier: Modifier = Modifier,
) {
    val uiState by viewModel.uiState.collectAsStateWithLifecycle()
    val listState = rememberLazyListState()
    val snackbarHostState = remember { SnackbarHostState() }
    val scope = rememberCoroutineScope()
    val dark = isSystemInDarkTheme()
    var controlsExpanded by rememberSaveable { mutableStateOf(false) }
    var modePickerOpen by rememberSaveable { mutableStateOf(false) }

    val showScrollToBottom by remember {
        derivedStateOf {
            val total = listState.layoutInfo.totalItemsCount
            val lastVisible = listState.layoutInfo.visibleItemsInfo.lastOrNull()?.index ?: 0
            total > 0 && lastVisible < total - 1
        }
    }

    LaunchedEffect(uiState.turns.size) {
        if (uiState.turns.isNotEmpty()) {
            listState.animateScrollToItem(uiState.turns.lastIndex)
        }
    }

    LaunchedEffect(uiState.snackbarMessage) {
        val msg = uiState.snackbarMessage
        if (!msg.isNullOrBlank()) {
            snackbarHostState.showSnackbar(msg)
            viewModel.dismissSnackbar()
        }
    }

    val onlineDotColor = when {
        uiState.telemetryHud.isSimulatedOverride -> MaterialTheme.colorScheme.error
        uiState.telemetryHud.isOnline -> if (dark) Color(0xFF5CE0CE) else Color(0xFF0D7668)
        else -> if (dark) Color(0xFFFFCA6B) else Color(0xFFB4690E)
    }

    Scaffold(
        modifier = modifier.fillMaxSize(),
        containerColor = MaterialTheme.colorScheme.background,
        snackbarHost = { SnackbarHost(hostState = snackbarHostState) },
        topBar = {
            TopAppBar(
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = MaterialTheme.colorScheme.background,
                ),
                title = {
                    Row(
                        modifier = Modifier
                            .clip(RoundedCornerShape(10.dp))
                            .clickable { modePickerOpen = true }
                            .padding(vertical = 4.dp, horizontal = 2.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(2.dp),
                    ) {
                        Text(
                            text = uiState.routingStrategy.displayLabel,
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Icon(
                            imageVector = Icons.Filled.KeyboardArrowDown,
                            contentDescription = "Switch routing mode",
                            tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.size(18.dp),
                        )
                    }
                },
                actions = {
                    // Quiet when online (just a subtle status dot); shows label only when Offline or Simulating
                    val showStatusText = !uiState.telemetryHud.isOnline || uiState.telemetryHud.isSimulatedOverride
                    Surface(
                        shape = RoundedCornerShape(999.dp),
                        color = if (showStatusText) {
                            MaterialTheme.colorScheme.surfaceContainerHigh
                        } else {
                            Color.Transparent
                        },
                        modifier = Modifier
                            .clip(RoundedCornerShape(999.dp))
                            .clickable { controlsExpanded = !controlsExpanded },
                    ) {
                        Row(
                            modifier = Modifier.padding(
                                horizontal = if (showStatusText) 10.dp else 8.dp,
                                vertical = 6.dp,
                            ),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(5.dp),
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(8.dp)
                                    .clip(CircleShape)
                                    .background(onlineDotColor),
                            )
                            if (showStatusText) {
                                Text(
                                    text = if (uiState.telemetryHud.isSimulatedOverride) {
                                        uiState.telemetryHud.overridePreset.displayLabel
                                    } else {
                                        "Offline"
                                    },
                                    style = MaterialTheme.typography.labelSmall,
                                    fontWeight = FontWeight.SemiBold,
                                )
                            }
                        }
                    }

                    if (uiState.turns.isNotEmpty()) {
                        IconButton(onClick = { viewModel.startNewChat() }) {
                            Icon(
                                imageVector = Icons.Filled.Add,
                                contentDescription = "New chat",
                            )
                        }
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
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(MaterialTheme.colorScheme.background),
            ) {
                // Thumb-zone quick starter chips right above the composer when starting fresh
                if (uiState.turns.isEmpty() && !uiState.isQueryRunning) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState())
                            .padding(horizontal = 14.dp, vertical = 4.dp),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        QUICK_SUGGESTIONS.forEach { (label, prompt) ->
                            AssistChip(
                                onClick = { viewModel.submitPrompt(prompt) },
                                shape = RoundedCornerShape(999.dp),
                                label = {
                                    Text(
                                        text = label,
                                        style = MaterialTheme.typography.labelMedium,
                                    )
                                },
                            )
                        }
                    }
                }

                PromptInputBar(
                    promptInput = uiState.promptInput,
                    isQueryRunning = uiState.isQueryRunning,
                    placeholderText = if (uiState.routingStrategy == RoutingStrategy.OFFLINE_FIRST_RECONCILE) {
                        "Ask anything – works offline"
                    } else {
                        "Ask anything..."
                    },
                    onPromptChanged = viewModel::onPromptChanged,
                    onSubmit = { viewModel.submitPrompt() },
                    onCancel = viewModel::cancelActiveQuery,
                )
            }
        },
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding),
        ) {
            AnimatedVisibility(visible = controlsExpanded || uiState.telemetryHud.isSimulatedOverride) {
                Surface(
                    modifier = Modifier.fillMaxWidth(),
                    color = MaterialTheme.colorScheme.surfaceContainerLow,
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(bottom = 8.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        TelemetryHudBar(
                            hud = uiState.telemetryHud,
                            onSelectPreset = viewModel::setTelemetryOverridePreset,
                        )
                        StrategySelectorRow(
                            selectedStrategy = uiState.routingStrategy,
                            sessionCacheTurnCount = uiState.sessionCacheTurnCount,
                            onSelectStrategy = viewModel::setRoutingStrategy,
                            onResetSessionCache = viewModel::resetSessionCache,
                        )
                        PrivacyModeRow(
                            selectedMode = uiState.privacyMode,
                            onSelectMode = viewModel::setPrivacyMode,
                        )
                    }
                }
            }

            if (uiState.privacyMode == PrivacyMode.ALLOW_CLOUD) {
                Surface(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 4.dp),
                    shape = RoundedCornerShape(12.dp),
                    color = MaterialTheme.colorScheme.errorContainer,
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Icon(
                            imageVector = Icons.Filled.Warning,
                            contentDescription = "Allow Cloud warning",
                            tint = MaterialTheme.colorScheme.onErrorContainer,
                            modifier = Modifier.size(16.dp),
                        )
                        Text(
                            text = "Allow Cloud permits unredacted prompts (including PII) to be sent to cloud.",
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
                        .padding(horizontal = 16.dp, vertical = 4.dp),
                    shape = RoundedCornerShape(12.dp),
                    color = MaterialTheme.colorScheme.secondaryContainer,
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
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
                                modifier = Modifier.size(28.dp),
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

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f),
            ) {
                if (uiState.turns.isEmpty()) {
                    MinimalEmptyState(
                        isLocalLoaded = uiState.telemetryHud.isLocalLoaded,
                        isOnline = uiState.telemetryHud.isOnline,
                        queuedOfflineDraftCount = uiState.queuedOfflineDraftCount,
                        onOpenModels = { viewModel.setSettingsSheetOpen(true) },
                        onOpenSavedDrafts = viewModel::openSavedOfflineDrafts,
                        modifier = Modifier.fillMaxSize(),
                    )
                } else {
                    LazyColumn(
                        state = listState,
                        modifier = Modifier.fillMaxSize(),
                        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 18.dp),
                        verticalArrangement = Arrangement.spacedBy(24.dp),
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
                                onApproveOfflineSync = viewModel::approveOfflineTurnSync,
                                onRetryOfflineAutoSync = viewModel::retryOfflineAutoSync,
                                onToggleOfflineDiff = viewModel::toggleOfflineDiffExpanded,
                                onOpenModels = { viewModel.setSettingsSheetOpen(true) },
                                onRetryTurn = viewModel::retryTurn,
                                onDeleteTurn = viewModel::deleteTurn,
                                onShowFeedback = { msg ->
                                    scope.launch { snackbarHostState.showSnackbar(msg) }
                                },
                            )
                        }
                    }

                    androidx.compose.animation.AnimatedVisibility(
                        visible = showScrollToBottom,
                        enter = fadeIn(),
                        exit = fadeOut(),
                        modifier = Modifier
                            .align(Alignment.BottomEnd)
                            .padding(16.dp),
                    ) {
                        SmallFloatingActionButton(
                            onClick = {
                                scope.launch {
                                    if (uiState.turns.isNotEmpty()) {
                                        listState.animateScrollToItem(uiState.turns.lastIndex)
                                    }
                                }
                            },
                            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
                            contentColor = MaterialTheme.colorScheme.onSurface,
                        ) {
                            Icon(
                                imageVector = Icons.Filled.KeyboardArrowDown,
                                contentDescription = "Scroll to latest message",
                            )
                        }
                    }
                }
            }
        }
    }

    if (modePickerOpen) {
        ModePickerSheet(
            selectedStrategy = uiState.routingStrategy,
            onSelect = { strategy ->
                viewModel.setRoutingStrategy(strategy)
                modePickerOpen = false
            },
            onDismiss = { modePickerOpen = false },
        )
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
            onDiagnosticsGistTokenChanged = viewModel::updateDiagnosticsGistToken,
            onSyncDiagnosticsToGist = { viewModel.syncDiagnosticsToGist(userInitiated = true) },
            onReadDiagnosticsJsonl = viewModel::readDiagnosticsJsonl,
            onClearDiagnostics = viewModel::clearDiagnostics,
            onToggleReviewChecksBeforeSend = viewModel::setReviewChecksBeforeSend,
        )
    }
}

@Composable
private fun MinimalEmptyState(
    isLocalLoaded: Boolean,
    isOnline: Boolean,
    queuedOfflineDraftCount: Int,
    onOpenModels: () -> Unit,
    onOpenSavedDrafts: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Box(
        modifier = modifier.padding(horizontal = 32.dp),
        contentAlignment = Alignment.Center,
    ) {
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Text(
                text = if (isOnline) "Ready offline" else "Working offline",
                style = MaterialTheme.typography.headlineSmall,
                color = MaterialTheme.colorScheme.onBackground,
                textAlign = TextAlign.Center,
            )
            Text(
                text = "Drafts stay private on your phone and update automatically once you reconnect.",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                textAlign = TextAlign.Center,
            )
            if (!isLocalLoaded) {
                Spacer(modifier = Modifier.height(6.dp))
                FilledTonalButton(onClick = onOpenModels) {
                    Text("Load local model")
                }
            }
            if (queuedOfflineDraftCount > 0) {
                Spacer(modifier = Modifier.height(4.dp))
                AssistChip(
                    onClick = onOpenSavedDrafts,
                    shape = RoundedCornerShape(999.dp),
                    label = {
                        val noun = if (queuedOfflineDraftCount == 1) "draft" else "drafts"
                        Text(
                            text = "Open saved offline $noun ($queuedOfflineDraftCount)",
                            style = MaterialTheme.typography.labelMedium,
                        )
                    },
                )
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ModePickerSheet(
    selectedStrategy: RoutingStrategy,
    onSelect: (RoutingStrategy) -> Unit,
    onDismiss: () -> Unit,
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
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text(
                text = "Choose Mode",
                style = MaterialTheme.typography.headlineSmall,
                modifier = Modifier.padding(bottom = 4.dp),
            )
            STRATEGY_CHIP_ITEMS.forEach { (strategy, _) ->
                val isSelected = strategy == selectedStrategy
                Surface(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(14.dp))
                        .clickable { onSelect(strategy) },
                    shape = RoundedCornerShape(14.dp),
                    color = if (isSelected) {
                        MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.7f)
                    } else {
                        MaterialTheme.colorScheme.surfaceContainerLow
                    },
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 14.dp, vertical = 12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween,
                    ) {
                        Column(
                            modifier = Modifier.weight(1f),
                            verticalArrangement = Arrangement.spacedBy(2.dp),
                        ) {
                            Text(
                                text = strategy.displayLabel,
                                style = MaterialTheme.typography.titleSmall,
                                color = if (isSelected) {
                                    MaterialTheme.colorScheme.onPrimaryContainer
                                } else {
                                    MaterialTheme.colorScheme.onSurface
                                },
                            )
                            Text(
                                text = strategy.description,
                                style = MaterialTheme.typography.bodySmall,
                                color = if (isSelected) {
                                    MaterialTheme.colorScheme.onPrimaryContainer.copy(alpha = 0.85f)
                                } else {
                                    MaterialTheme.colorScheme.onSurfaceVariant
                                },
                            )
                        }
                        if (isSelected) {
                            Icon(
                                imageVector = Icons.Filled.Check,
                                contentDescription = "Selected",
                                tint = MaterialTheme.colorScheme.primary,
                                modifier = Modifier.padding(start = 8.dp),
                            )
                        }
                    }
                }
            }
            Spacer(modifier = Modifier.height(16.dp))
        }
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
            .padding(horizontal = 12.dp, vertical = 2.dp),
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(
            imageVector = Icons.Filled.Lock,
            contentDescription = "Privacy Mode",
            modifier = Modifier.size(15.dp),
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

private val QUICK_SUGGESTIONS: List<Pair<String, String>> = listOf(
    "Private reply + live rate" to "Draft a concise reply to Sarah Chen at Acme Robotics (account IBAN DE89 3704 0044 0532 0130 00) confirming our Q3 budget and quoting today's European Central Bank deposit facility rate.",
    "Fact-check Python 3.14" to "Write a brief update for our engineering team explaining that Python 3.14 removed the GIL completely by default and listing two things to verify before upgrading.",
    "Summarize notes" to "Summarize this short meeting note into two bullets: Team finished API tests early and deferred dark mode to next sprint.",
)

@Composable
private fun PromptInputBar(
    promptInput: String,
    isQueryRunning: Boolean,
    placeholderText: String,
    onPromptChanged: (String) -> Unit,
    onSubmit: () -> Unit,
    onCancel: () -> Unit,
) {
    val haptics = LocalHapticFeedback.current
    Surface(
        color = MaterialTheme.colorScheme.background,
        modifier = Modifier
            .fillMaxWidth()
            .imePadding()
            .navigationBarsPadding(),
    ) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 10.dp),
        ) {
            Surface(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(28.dp),
                color = MaterialTheme.colorScheme.surfaceContainerHigh,
                tonalElevation = 1.dp,
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(start = 8.dp, end = 6.dp, top = 4.dp, bottom = 4.dp),
                    verticalAlignment = Alignment.Bottom,
                ) {
                    TextField(
                        value = promptInput,
                        onValueChange = onPromptChanged,
                        placeholder = {
                            Text(
                                text = placeholderText,
                                style = MaterialTheme.typography.bodyMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        },
                        textStyle = MaterialTheme.typography.bodyLarge,
                        maxLines = 5,
                        keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send),
                        keyboardActions = KeyboardActions(
                            onSend = {
                                if (!isQueryRunning && promptInput.isNotBlank()) {
                                    haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    onSubmit()
                                }
                            },
                        ),
                        colors = TextFieldDefaults.colors(
                            focusedContainerColor = Color.Transparent,
                            unfocusedContainerColor = Color.Transparent,
                            disabledContainerColor = Color.Transparent,
                            focusedIndicatorColor = Color.Transparent,
                            unfocusedIndicatorColor = Color.Transparent,
                            disabledIndicatorColor = Color.Transparent,
                        ),
                        modifier = Modifier.weight(1f),
                    )
                    Spacer(modifier = Modifier.width(4.dp))
                    if (isQueryRunning) {
                        FilledIconButton(
                            onClick = {
                                haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                onCancel()
                            },
                            modifier = Modifier
                                .padding(bottom = 4.dp)
                                .size(44.dp),
                        ) {
                            Icon(
                                imageVector = Icons.Filled.Close,
                                contentDescription = "Cancel query",
                            )
                        }
                    } else {
                        FilledIconButton(
                            onClick = {
                                haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                onSubmit()
                            },
                            enabled = promptInput.isNotBlank(),
                            modifier = Modifier
                                .padding(bottom = 4.dp)
                                .size(44.dp),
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
    }
}
