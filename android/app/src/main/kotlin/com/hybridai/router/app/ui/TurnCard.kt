package com.hybridai.router.app.ui

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material.icons.filled.KeyboardArrowUp
import androidx.compose.material.icons.filled.Lock
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.platform.UriHandler
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.hybridai.router.app.ui.theme.badgeColorsFor
import com.hybridai.router.core.CloudExecutionMode
import com.hybridai.router.core.RoutingTarget
import kotlinx.coroutines.delay
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import java.util.Locale

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun TurnCard(
    turn: ChatTurnUi,
    isQueryRunning: Boolean,
    onToggleRationale: (String) -> Unit,
    onDeepenInCloud: (String) -> Unit,
    modifier: Modifier = Modifier,
    isOnline: Boolean = true,
    onSyncOfflineTurn: (String, Map<String, String>) -> Unit = { _, _ -> },
    onRetryOfflineAutoSync: (String) -> Unit = {},
    onToggleOfflineDiff: (String) -> Unit = {},
    onOpenModels: () -> Unit = {},
    onRetryTurn: (String) -> Unit = {},
    onDeleteTurn: (String) -> Unit = {},
    onShowFeedback: (String) -> Unit = {},
) {
    val uriHandler = LocalUriHandler.current
    val clipboard = LocalClipboardManager.current
    val haptics = LocalHapticFeedback.current
    var copiedFeedback by remember(turn.id) { mutableStateOf(false) }

    LaunchedEffect(copiedFeedback) {
        if (copiedFeedback) {
            delay(1_800L)
            copiedFeedback = false
        }
    }

    val showDeepenButton = turn.canDeepenInCloud &&
        !turn.isStreaming &&
        !isQueryRunning &&
        (
            turn.routeTarget == RoutingTarget.LOCAL ||
                turn.routeTarget == RoutingTarget.LOCAL_THEN_CASCADE ||
                turn.badge == RoutingBadgeKind.LOCAL_FALLBACK
            )

    Column(
        modifier = modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        // Right-aligned M3 user prompt bubble
        Box(
            modifier = Modifier.fillMaxWidth(),
            contentAlignment = Alignment.CenterEnd,
        ) {
            Surface(
                modifier = Modifier.widthIn(max = 320.dp),
                shape = RoundedCornerShape(
                    topStart = 20.dp,
                    topEnd = 20.dp,
                    bottomStart = 20.dp,
                    bottomEnd = 6.dp,
                ),
                color = MaterialTheme.colorScheme.primaryContainer,
            ) {
                Text(
                    text = turn.prompt,
                    style = MaterialTheme.typography.bodyLarge,
                    color = MaterialTheme.colorScheme.onPrimaryContainer,
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                )
            }
        }

        // Clean tonal assistant response card with M3 Expressive spring resizing
        Surface(
            modifier = Modifier
                .fillMaxWidth()
                .animateContentSize(
                    animationSpec = spring(
                        dampingRatio = Spring.DampingRatioNoBouncy,
                        stiffness = Spring.StiffnessMediumLow,
                    ),
                ),
            shape = RoundedCornerShape(20.dp),
            color = MaterialTheme.colorScheme.surfaceContainerLow,
            tonalElevation = 1.dp,
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                // Header: smooth animated semantic badge + plain-English PAIR status
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    AnimatedContent(
                        targetState = turn.badge,
                        transitionSpec = { fadeIn(tween(220)) togetherWith fadeOut(tween(180)) },
                        label = "RoutingBadgeTransition",
                    ) { badge ->
                        val colors = badgeColorsFor(badge)
                        Surface(
                            shape = RoundedCornerShape(999.dp),
                            color = colors.container,
                        ) {
                            Text(
                                text = badge.label,
                                style = MaterialTheme.typography.labelMedium,
                                fontWeight = FontWeight.SemiBold,
                                color = colors.content,
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                            )
                        }
                    }

                    val humanStatus = formatHumanHeaderStatus(turn)
                    if (humanStatus.isNotEmpty()) {
                        Text(
                            text = humanStatus,
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.padding(start = 8.dp),
                        )
                    }
                }

                // Expressive linear progress bar while drafting or streaming
                if (turn.isStreaming) {
                    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        LinearProgressIndicator(
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(3.dp)
                                .clip(RoundedCornerShape(999.dp)),
                        )
                        if (!turn.streamingStage.isNullOrBlank()) {
                            Text(
                                text = turn.streamingStage,
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.primary,
                            )
                        }
                    }
                }

                if (turn.coGenPublicSubQueries.isNotEmpty()) {
                    Surface(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(14.dp),
                        color = MaterialTheme.colorScheme.secondaryContainer.copy(alpha = 0.5f),
                    ) {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 12.dp, vertical = 10.dp),
                            verticalArrangement = Arrangement.spacedBy(4.dp),
                        ) {
                            val pctText = turn.coGenTokenReductionPct?.let { pct ->
                                String.format(Locale.ROOT, " (%.0f%% smaller)", pct)
                            } ?: ""
                            val verifiedSuffix = if (turn.coGenPrivacyVerifiedClean == true) {
                                " · Verified clean"
                            } else {
                                ""
                            }
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                            ) {
                                Icon(
                                    imageVector = Icons.Filled.Lock,
                                    contentDescription = "Privacy split",
                                    tint = MaterialTheme.colorScheme.onSecondaryContainer,
                                    modifier = Modifier.size(14.dp),
                                )
                                Text(
                                    text = "Private context local · Public lookup$pctText$verifiedSuffix",
                                    style = MaterialTheme.typography.labelSmall,
                                    fontWeight = FontWeight.SemiBold,
                                    color = MaterialTheme.colorScheme.onSecondaryContainer,
                                )
                            }
                            turn.coGenPublicSubQueries.forEach { sq ->
                                Text(
                                    text = "• \"$sq\"",
                                    style = MaterialTheme.typography.labelSmall,
                                    fontFamily = FontFamily.Monospace,
                                    color = MaterialTheme.colorScheme.onSecondaryContainer,
                                )
                            }
                            if (turn.coGenGroundedSynthesisUsed) {
                                Text(
                                    text = "On-device synthesis grounded in live cloud facts",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                            if (turn.coGenSpeculativePrefillUsed) {
                                val saved = String.format(
                                    Locale.ROOT,
                                    "%.0f",
                                    (turn.coGenSpeculativeOverlapSavedMs ?: 0.0).coerceAtLeast(0.0),
                                )
                                Text(
                                    text = "Parallel KV-cache prefill overlapped with cloud (${saved}ms hidden)",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.primary,
                                )
                            }
                        }
                    }
                }

                // Assistant answer rendered with real Markdown (headings, lists, code blocks, inline checks)
                if (turn.answer.isNotBlank()) {
                    MarkdownText(
                        markdown = turn.answer,
                        onCopyCode = { onShowFeedback("Code copied") },
                    )
                }

                // Progressive-disclosure Offline-First status, Privacy Firewall & Diff card
                turn.offlineFirst?.let { offline ->
                    OfflineFirstPanel(
                        turnId = turn.id,
                        offline = offline,
                        syncStage = turn.streamingStage,
                        hasSyncError = !turn.errorMessage.isNullOrBlank(),
                        isOnline = isOnline,
                        isBusy = turn.isStreaming || isQueryRunning || offline.isSyncing,
                        onRetryAutoSync = { onRetryOfflineAutoSync(turn.id) },
                        onSyncWithOverride = { overrides -> onSyncOfflineTurn(turn.id, overrides) },
                        onToggleDiff = { onToggleOfflineDiff(turn.id) },
                    )
                }

                // PAIR graceful failure card with inline recovery actions
                if (!turn.errorMessage.isNullOrBlank()) {
                    val needsModelSetup = turn.errorMessage.contains("No local model", ignoreCase = true) ||
                        turn.errorMessage.contains("Settings", ignoreCase = true) ||
                        turn.errorMessage.contains("llama-server", ignoreCase = true)
                    Surface(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(14.dp),
                        color = MaterialTheme.colorScheme.errorContainer,
                    ) {
                        Column(
                            modifier = Modifier.padding(12.dp),
                            verticalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Row(
                                verticalAlignment = Alignment.Top,
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                Icon(
                                    imageVector = Icons.Filled.Warning,
                                    contentDescription = "Error",
                                    tint = MaterialTheme.colorScheme.onErrorContainer,
                                    modifier = Modifier.size(16.dp),
                                )
                                Text(
                                    text = turn.errorMessage,
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onErrorContainer,
                                )
                            }
                            if (!turn.isStreaming && !isQueryRunning) {
                                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                    if (needsModelSetup) {
                                        Button(onClick = onOpenModels) {
                                            Text("Open Models", style = MaterialTheme.typography.labelMedium)
                                        }
                                    }
                                    OutlinedButton(onClick = { onRetryTurn(turn.id) }) {
                                        Icon(
                                            imageVector = Icons.Filled.Refresh,
                                            contentDescription = null,
                                            modifier = Modifier.size(15.dp),
                                        )
                                        Spacer(modifier = Modifier.width(4.dp))
                                        Text("Retry", style = MaterialTheme.typography.labelMedium)
                                    }
                                }
                            }
                        }
                    }
                }

                if (turn.warnings.isNotEmpty()) {
                    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        turn.warnings.forEach { warning ->
                            Surface(
                                shape = RoundedCornerShape(10.dp),
                                color = MaterialTheme.colorScheme.tertiaryContainer.copy(alpha = 0.65f),
                            ) {
                                Text(
                                    text = warning,
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onTertiaryContainer,
                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                                )
                            }
                        }
                    }
                }

                // Compact source citation pills
                if (turn.citations.isNotEmpty()) {
                    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Text(
                            text = "Sources",
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        FlowRow(
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            turn.citations.forEach { citation ->
                                Surface(
                                    shape = RoundedCornerShape(999.dp),
                                    color = MaterialTheme.colorScheme.surfaceContainerHigh,
                                    modifier = Modifier.clickable {
                                        openSafeCitationUrl(uriHandler, citation.url)
                                    },
                                ) {
                                    Text(
                                        text = "[${citation.index}] ${citation.domain.ifBlank { citation.title }}",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = MaterialTheme.colorScheme.primary,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                                    )
                                }
                            }
                        }
                    }
                }

                // Subtle action footer: Copy, Why?, Deepen in Cloud, Delete
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(2.dp),
                    ) {
                        if (turn.answer.isNotBlank() && !turn.isStreaming) {
                            TextButton(
                                onClick = {
                                    clipboard.setText(AnnotatedString(turn.answer))
                                    haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    copiedFeedback = true
                                    onShowFeedback("Copied to clipboard")
                                },
                            ) {
                                Icon(
                                    imageVector = if (copiedFeedback) Icons.Filled.Check else Icons.Filled.Share,
                                    contentDescription = "Copy answer",
                                    modifier = Modifier.size(15.dp),
                                )
                                Spacer(modifier = Modifier.width(4.dp))
                                Text(
                                    text = if (copiedFeedback) "Copied" else "Copy",
                                    style = MaterialTheme.typography.labelMedium,
                                )
                            }
                        }
                        if (turn.rationale != null) {
                            TextButton(onClick = { onToggleRationale(turn.id) }) {
                                Icon(
                                    imageVector = Icons.Filled.Info,
                                    contentDescription = "Why routed here",
                                    modifier = Modifier.size(15.dp),
                                )
                                Spacer(modifier = Modifier.width(4.dp))
                                Text(
                                    text = "Why?",
                                    style = MaterialTheme.typography.labelMedium,
                                )
                                Icon(
                                    imageVector = if (turn.isRationaleExpanded) {
                                        Icons.Filled.KeyboardArrowUp
                                    } else {
                                        Icons.Filled.KeyboardArrowDown
                                    },
                                    contentDescription = if (turn.isRationaleExpanded) "Collapse" else "Expand",
                                    modifier = Modifier.size(15.dp),
                                )
                            }
                        }
                    }

                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        if (showDeepenButton) {
                            OutlinedButton(onClick = { onDeepenInCloud(turn.id) }) {
                                Text(
                                    text = "Deepen in Cloud",
                                    style = MaterialTheme.typography.labelMedium,
                                )
                            }
                        }
                        if (!turn.isStreaming && !isQueryRunning) {
                            IconButton(
                                onClick = { onDeleteTurn(turn.id) },
                                modifier = Modifier.size(36.dp),
                            ) {
                                Icon(
                                    imageVector = Icons.Filled.Delete,
                                    contentDescription = "Remove turn",
                                    tint = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.7f),
                                    modifier = Modifier.size(16.dp),
                                )
                            }
                        }
                    }
                }

                AnimatedVisibility(visible = turn.isRationaleExpanded && turn.rationale != null) {
                    turn.rationale?.let { rat ->
                        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.6f))
                            RationaleBreakdownPanel(rationale = rat)
                        }
                    }
                }
            }
        }
    }
}

private fun formatHumanHeaderStatus(turn: ChatTurnUi): String {
    if (turn.isStreaming) return "Working..."
    val offline = turn.offlineFirst
    if (offline != null) {
        return when {
            offline.isSyncing -> "Syncing..."
            offline.premiseInvalidated -> "Premise updated"
            offline.isReconciled -> {
                val srcCount = turn.citations.size
                if (srcCount > 0) "Updated · $srcCount source${if (srcCount == 1) "" else "s"}" else "Updated"
            }
            offline.checks.isEmpty() -> "Local · high confidence"
            else -> "${offline.checks.size} check${if (offline.checks.size == 1) "" else "s"} queued"
        }
    }
    return when (turn.badge) {
        RoutingBadgeKind.CLOUD, RoutingBadgeKind.CASCADED, RoutingBadgeKind.USER_DEEPENED -> {
            if (turn.citations.isNotEmpty()) "${turn.citations.size} sources" else "Cloud"
        }
        RoutingBadgeKind.LOCAL, RoutingBadgeKind.OFFLINE_LOCAL, RoutingBadgeKind.PRIVACY_LOCAL -> "On-device"
        RoutingBadgeKind.CO_GEN_SPLIT -> "Private split"
        else -> ""
    }
}

@Composable
private fun OfflineFirstPanel(
    turnId: String,
    offline: OfflineFirstTurnUi,
    syncStage: String?,
    hasSyncError: Boolean,
    isOnline: Boolean,
    isBusy: Boolean,
    onRetryAutoSync: () -> Unit,
    onSyncWithOverride: (Map<String, String>) -> Unit,
    onToggleDiff: () -> Unit,
) {
    val dark = isSystemInDarkTheme()
    var showOverrideDialog by remember(turnId) { mutableStateOf(false) }
    var showFirewallDetails by remember(turnId, offline.isReconciled) {
        mutableStateOf(!offline.isReconciled && offline.checks.isNotEmpty())
    }
    val firstCheck = offline.checks.firstOrNull()
    var overrideText by remember(turnId, firstCheck?.id) { mutableStateOf("") }

    val pulseAlpha = if (offline.isSyncing) {
        val transition = rememberInfiniteTransition(label = "SyncDotPulse")
        val anim by transition.animateFloat(
            initialValue = 0.35f,
            targetValue = 1.0f,
            animationSpec = infiniteRepeatable(
                animation = tween(durationMillis = 700),
                repeatMode = RepeatMode.Reverse,
            ),
            label = "PulseAlpha",
        )
        anim
    } else {
        1.0f
    }

    val hasAllowed = offline.checks.any { it.allowedByPrivacyGate }
    val statusDotColor = when {
        offline.isSyncing -> MaterialTheme.colorScheme.primary
        offline.premiseInvalidated -> MaterialTheme.colorScheme.error
        offline.isReconciled -> if (dark) Color(0xFF5CE0CE) else Color(0xFF0D7668)
        !hasAllowed && offline.checks.isNotEmpty() -> MaterialTheme.colorScheme.error
        !isOnline -> if (dark) Color(0xFFFFCA6B) else Color(0xFFB4690E)
        else -> MaterialTheme.colorScheme.primary
    }

    val statusSummary = when {
        offline.checks.isEmpty() -> "Answered locally – zero web lookups needed"
        offline.isSyncing -> syncStage ?: "Updating from live web facts..."
        offline.premiseInvalidated -> "Rewritten – retrieved fact changed the premise"
        offline.isReconciled -> "Updated automatically with live facts"
        !hasAllowed -> "Held locally – Privacy Firewall blocked private queries"
        !isOnline -> "Queued offline – auto-updates when back online"
        hasSyncError -> "Auto-sync paused – tap Retry to try again"
        else -> "Queued – auto-updating in background..."
    }

    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .animateContentSize(
                animationSpec = spring(
                    dampingRatio = Spring.DampingRatioNoBouncy,
                    stiffness = Spring.StiffnessMediumLow,
                ),
            ),
        shape = RoundedCornerShape(14.dp),
        color = MaterialTheme.colorScheme.surfaceContainer,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Box(
                    modifier = Modifier
                        .size(8.dp)
                        .alpha(pulseAlpha)
                        .clip(CircleShape)
                        .background(statusDotColor),
                )
                Text(
                    text = statusSummary,
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = FontWeight.SemiBold,
                    color = MaterialTheme.colorScheme.onSurface,
                    modifier = Modifier.weight(1f),
                )
                if (hasSyncError && isOnline && hasAllowed && !offline.isSyncing) {
                    TextButton(onClick = onRetryAutoSync, enabled = !isBusy) {
                        Text("Retry", style = MaterialTheme.typography.labelSmall)
                    }
                }
            }

            if (offline.isSyncing) {
                LinearProgressIndicator(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(3.dp)
                        .clip(RoundedCornerShape(999.dp)),
                )
            }

            offline.changeSummary?.takeIf { offline.isReconciled && it.isNotBlank() }?.let { summary ->
                Text(
                    text = summary,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }

            if (offline.checks.isNotEmpty() || offline.diffLines.isNotEmpty()) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    if (offline.checks.isNotEmpty()) {
                        TextButton(onClick = { showFirewallDetails = !showFirewallDetails }) {
                            Icon(
                                imageVector = Icons.Filled.Lock,
                                contentDescription = "Privacy Firewall",
                                modifier = Modifier.size(14.dp),
                            )
                            Spacer(modifier = Modifier.width(4.dp))
                            Text(
                                text = "Privacy (${offline.checks.size})",
                                style = MaterialTheme.typography.labelSmall,
                            )
                            Icon(
                                imageVector = if (showFirewallDetails) {
                                    Icons.Filled.KeyboardArrowUp
                                } else {
                                    Icons.Filled.KeyboardArrowDown
                                },
                                contentDescription = null,
                                modifier = Modifier.size(14.dp),
                            )
                        }
                    }

                    if (offline.diffLines.isNotEmpty()) {
                        TextButton(onClick = onToggleDiff) {
                            Text(
                                text = if (offline.isDiffExpanded) "Hide Diff" else "View Diff",
                                style = MaterialTheme.typography.labelSmall,
                            )
                        }
                    }

                    Spacer(modifier = Modifier.weight(1f))

                    if (firstCheck != null && !offline.isSyncing) {
                        TextButton(
                            onClick = { showOverrideDialog = true },
                            enabled = !isBusy,
                        ) {
                            Text(
                                text = "Test Flip",
                                style = MaterialTheme.typography.labelSmall,
                            )
                        }
                    }
                }
            }

            AnimatedVisibility(visible = showFirewallDetails && offline.checks.isNotEmpty()) {
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text(
                        text = String.format(
                            Locale.ROOT,
                            "Calibrated uncertainty %.0f%% (%s · %.2fms)",
                            offline.calibratedProbability * 100.0,
                            offline.calibratorAction,
                            offline.calibratorLatencyMs,
                        ),
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    offline.checks.forEach { check ->
                        val statusTag = if (check.allowedByPrivacyGate) "ALLOWED" else "BLOCKED"
                        val chipBg = if (check.allowedByPrivacyGate) {
                            if (dark) Color(0xFF0E4A39).copy(alpha = 0.55f) else Color(0xFFD5F7E8)
                        } else {
                            MaterialTheme.colorScheme.errorContainer
                        }
                        val chipFg = if (check.allowedByPrivacyGate) {
                            if (dark) Color(0xFFA7F3D0) else Color(0xFF065F46)
                        } else {
                            MaterialTheme.colorScheme.onErrorContainer
                        }
                        Surface(
                            modifier = Modifier.fillMaxWidth(),
                            shape = RoundedCornerShape(10.dp),
                            color = chipBg,
                        ) {
                            Column(
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 8.dp),
                                verticalArrangement = Arrangement.spacedBy(2.dp),
                            ) {
                                Text(
                                    text = "[$statusTag] ${check.id} · \"${check.query}\"",
                                    style = MaterialTheme.typography.labelSmall,
                                    fontFamily = FontFamily.Monospace,
                                    fontWeight = FontWeight.Medium,
                                    color = chipFg,
                                )
                                if (check.blockReasons.isNotEmpty()) {
                                    Text(
                                        text = "Blocked before network: ${check.blockReasons.joinToString(", ")}",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = MaterialTheme.colorScheme.error,
                                    )
                                }
                                check.evidenceSummary?.takeIf { it.isNotBlank() }?.let { snippet ->
                                    Text(
                                        text = snippet,
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                        maxLines = 2,
                                        overflow = TextOverflow.Ellipsis,
                                    )
                                }
                            }
                        }
                    }
                }
            }

            AnimatedVisibility(visible = offline.isDiffExpanded && offline.diffLines.isNotEmpty()) {
                Surface(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(10.dp),
                    color = MaterialTheme.colorScheme.surface,
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(8.dp),
                        verticalArrangement = Arrangement.spacedBy(2.dp),
                    ) {
                        offline.diffLines.forEach { line ->
                            val (bg, fg) = when (line.prefix) {
                                "-" -> MaterialTheme.colorScheme.errorContainer.copy(alpha = 0.65f) to
                                    MaterialTheme.colorScheme.onErrorContainer
                                "+" -> (if (dark) Color(0xFF0E4A39).copy(alpha = 0.55f) else Color(0xFFD5F7E8)) to
                                    (if (dark) Color(0xFFA7F3D0) else Color(0xFF065F46))
                                else -> Color.Transparent to MaterialTheme.colorScheme.onSurfaceVariant
                            }
                            Surface(
                                modifier = Modifier.fillMaxWidth(),
                                shape = RoundedCornerShape(4.dp),
                                color = bg,
                            ) {
                                Text(
                                    text = "${line.prefix} ${line.text}",
                                    style = MaterialTheme.typography.labelSmall,
                                    fontFamily = FontFamily.Monospace,
                                    color = fg,
                                    modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    if (showOverrideDialog && firstCheck != null) {
        AlertDialog(
            onDismissRequest = { showOverrideDialog = false },
            title = { Text("Test Premise Flip (${firstCheck.id})") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(
                        text = "Enter a contradicting fact for \"${firstCheck.query}\" to test local premise-flip rewriting on-device:",
                        style = MaterialTheme.typography.bodySmall,
                    )
                    OutlinedTextField(
                        value = overrideText,
                        onValueChange = { overrideText = it },
                        label = { Text("Simulated retrieved fact") },
                        placeholder = { Text("e.g. Python 3.14 kept the GIL enabled by default; free-threading is opt-in.") },
                        minLines = 3,
                        modifier = Modifier.fillMaxWidth(),
                    )
                }
            },
            confirmButton = {
                Button(
                    onClick = {
                        val cleaned = overrideText.trim()
                        if (cleaned.isNotEmpty()) {
                            showOverrideDialog = false
                            onSyncWithOverride(mapOf(firstCheck.id to cleaned))
                        }
                    },
                    enabled = overrideText.isNotBlank(),
                ) {
                    Text("Reconcile")
                }
            },
            dismissButton = {
                TextButton(onClick = { showOverrideDialog = false }) {
                    Text("Cancel")
                }
            },
        )
    }
}

@Composable
private fun RationaleBreakdownPanel(rationale: RationaleUi) {
    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        val strategyTierLine = buildString {
            rationale.routingStrategyLabel?.takeIf { it.isNotBlank() }?.let { label ->
                append("Strategy: $label")
            }
            val cloudTierLabel = when (rationale.cloudExecutionMode) {
                CloudExecutionMode.CLOUD_DIRECT_LLM -> "Direct LLM"
                CloudExecutionMode.CLOUD_WEB_RESEARCH -> "Web Research"
                else -> null
            }
            if (cloudTierLabel != null) {
                if (isNotEmpty()) append(" · ")
                append("Cloud Tier: $cloudTierLabel")
            }
        }
        if (strategyTierLine.isNotEmpty()) {
            Text(
                text = strategyTierLine,
                style = MaterialTheme.typography.labelSmall,
                fontWeight = FontWeight.Medium,
                color = MaterialTheme.colorScheme.primary,
            )
        }
        val sessionCacheLine = buildString {
            rationale.cacheHitExpected?.let { hit ->
                append("KV-cache: ${if (hit) "HIT" else "MISS"}")
            }
            rationale.prewarmHint?.let { hint ->
                if (isNotEmpty()) append(" · ")
                append("Prewarm: ${hint.wireValue}")
            }
        }
        if (sessionCacheLine.isNotEmpty()) {
            Text(
                text = sessionCacheLine,
                style = MaterialTheme.typography.labelSmall,
                fontFamily = FontFamily.Monospace,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        Text(
            text = "Reason: ${rationale.primaryReason} (${rationale.policyLevel})",
            style = MaterialTheme.typography.labelMedium,
            fontWeight = FontWeight.SemiBold,
        )
        if (rationale.explanation.isNotBlank()) {
            Text(
                text = rationale.explanation,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        val mlLine = buildString {
            rationale.pCloud?.let {
                append(String.format(Locale.ROOT, "p_cloud=%.3f", it))
            }
            rationale.predictedClass?.let {
                if (isNotEmpty()) append(" · ")
                append("class=$it")
            }
            rationale.modelId?.let {
                if (isNotEmpty()) append(" · ")
                append("model=$it")
            }
            rationale.backend?.let {
                if (isNotEmpty()) append(" ($it)")
            }
        }
        if (mlLine.isNotEmpty()) {
            Text(
                text = mlLine,
                style = MaterialTheme.typography.labelSmall,
                fontFamily = FontFamily.Monospace,
            )
        }

        val timingLine = buildString {
            append(String.format(Locale.ROOT, "router=%.2fms", rationale.routerMs))
            rationale.ttftMs?.let { append(String.format(Locale.ROOT, " · ttft=%.0fms", it)) }
            rationale.totalMs?.let { append(String.format(Locale.ROOT, " · total=%.0fms", it)) }
            rationale.localAttemptMs?.let { append(String.format(Locale.ROOT, " · local=%.0fms", it)) }
            rationale.cloudLatencyMs?.let { append(String.format(Locale.ROOT, " · cloud=%.0fms", it)) }
            rationale.decodeTokensPerSec?.let { append(String.format(Locale.ROOT, " · %.1f tok/s", it)) }
        }
        Text(
            text = timingLine,
            style = MaterialTheme.typography.labelSmall,
            fontFamily = FontFamily.Monospace,
        )

        val costValue = rationale.actualCostUsd ?: rationale.estimatedCostUsd
        if (costValue != null) {
            val costPrefix = if (rationale.actualCostUsd != null) "actual_cost" else "est_cost"
            Text(
                text = String.format(Locale.ROOT, "%s=$%.5f USD", costPrefix, costValue),
                style = MaterialTheme.typography.labelSmall,
                fontFamily = FontFamily.Monospace,
            )
        }

        if (rationale.piiCategories.isNotEmpty()) {
            val suffix = if (rationale.piiRedacted) " (redacted)" else ""
            Text(
                text = "PII: ${rationale.piiCategories.joinToString(", ")}$suffix",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.error,
            )
        }

        if (rationale.coGenPublicSubQueries.isNotEmpty()) {
            val count = rationale.coGenPublicSubQueries.size
            val noun = if (count == 1) "sub-query" else "sub-queries"
            val pctSuffix = rationale.coGenTokenReductionPct?.let { pct ->
                String.format(Locale.ROOT, " · %.0f%% smaller", pct)
            } ?: ""
            Text(
                text = "Co-Gen Split: $count verified public $noun$pctSuffix",
                style = MaterialTheme.typography.labelSmall,
                fontWeight = FontWeight.Medium,
                color = MaterialTheme.colorScheme.secondary,
            )
        }

        if (rationale.coGenSpeculativePrefillUsed) {
            val prefill = String.format(
                Locale.ROOT,
                "%.0f",
                (rationale.coGenSpeculativePrefillMs ?: 0.0).coerceAtLeast(0.0),
            )
            val saved = String.format(
                Locale.ROOT,
                "%.0f",
                (rationale.coGenSpeculativeOverlapSavedMs ?: 0.0).coerceAtLeast(0.0),
            )
            Text(
                text = "Speculative KV-cache prefill: ${prefill}ms (overlapped ${saved}ms with cloud)",
                style = MaterialTheme.typography.labelSmall,
                fontFamily = FontFamily.Monospace,
                color = MaterialTheme.colorScheme.primary,
            )
        }

        if (rationale.coGenQuasiIdentifiersDetected.isNotEmpty()) {
            Text(
                text = "Quasi-IDs kept on-device: ${rationale.coGenQuasiIdentifiersDetected.joinToString(", ")}",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }

        if (rationale.cascadeSignals.isNotEmpty()) {
            Text(
                text = "Cascade signals: ${rationale.cascadeSignals.joinToString(", ")}",
                style = MaterialTheme.typography.labelSmall,
            )
        }

        if (rationale.topFeatures.isNotEmpty()) {
            Spacer(modifier = Modifier.height(2.dp))
            Text(
                text = "Top Features:",
                style = MaterialTheme.typography.labelSmall,
                fontWeight = FontWeight.SemiBold,
            )
            rationale.topFeatures.take(5).forEach { feat ->
                Text(
                    text = String.format(
                        Locale.ROOT,
                        "• %s [%s]: %+.3f (%s)",
                        feat.name,
                        feat.featureType,
                        feat.cloudContribution,
                        feat.direction,
                    ),
                    style = MaterialTheme.typography.labelSmall,
                    fontFamily = FontFamily.Monospace,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
}

internal fun openSafeCitationUrl(uriHandler: UriHandler, rawUrl: String): Boolean {
    val trimmed = rawUrl.trim()
    if (trimmed.isEmpty() || trimmed.any { ch -> ch.code < 0x20 || ch.code == 0x7F }) {
        return false
    }
    val parsed = trimmed.toHttpUrlOrNull() ?: return false
    if ((parsed.scheme != "http" && parsed.scheme != "https") || parsed.host.isBlank()) {
        return false
    }
    return runCatching {
        uriHandler.openUri(trimmed)
        true
    }.getOrDefault(false)
}
