package com.hybridai.router.app.ui

import androidx.compose.animation.AnimatedContent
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
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Lock
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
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

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun TurnCard(
    turn: ChatTurnUi,
    isQueryRunning: Boolean,
    onToggleRationale: (String) -> Unit,
    onDeepenInCloud: (String) -> Unit,
    modifier: Modifier = Modifier,
    isOnline: Boolean = true,
    onSyncOfflineTurn: (String, Map<String, String>) -> Unit = { _, _ -> },
    onApproveOfflineSync: (String) -> Unit = {},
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
    val dark = isSystemInDarkTheme()

    var copiedFeedback by remember(turn.id) { mutableStateOf(false) }
    var inspectorOpen by remember(turn.id) { mutableStateOf(false) }
    var showOverrideDialog by remember(turn.id) { mutableStateOf(false) }
    val firstCheck = turn.offlineFirst?.checks?.firstOrNull()
    var overrideText by remember(turn.id, firstCheck?.id) { mutableStateOf("") }

    LaunchedEffect(copiedFeedback) {
        if (copiedFeedback) {
            delay(1_600L)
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

    val isActiveWork = turn.isStreaming || turn.offlineFirst?.isSyncing == true
    val pulseAlpha = if (isActiveWork) {
        val transition = rememberInfiniteTransition(label = "StatusPulse")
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

    val statusDotColor = resolveStatusDotColor(turn, isOnline, dark)
    val statusPillText = formatQuietStatusPill(turn, isOnline)

    Column(
        modifier = modifier
            .fillMaxWidth()
            .animateContentSize(
                animationSpec = spring(
                    dampingRatio = Spring.DampingRatioNoBouncy,
                    stiffness = Spring.StiffnessMediumLow,
                ),
            ),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        // Right-aligned soft user bubble
        Box(
            modifier = Modifier.fillMaxWidth(),
            contentAlignment = Alignment.CenterEnd,
        ) {
            Surface(
                modifier = Modifier.widthIn(max = 310.dp),
                shape = RoundedCornerShape(
                    topStart = 20.dp,
                    topEnd = 20.dp,
                    bottomStart = 20.dp,
                    bottomEnd = 6.dp,
                ),
                color = MaterialTheme.colorScheme.surfaceContainerHigh,
            ) {
                Text(
                    text = turn.prompt,
                    style = MaterialTheme.typography.bodyLarge,
                    color = MaterialTheme.colorScheme.onSurface,
                    modifier = Modifier.padding(horizontal = 15.dp, vertical = 10.dp),
                )
            }
        }

        // Borderless, calm assistant response directly on the canvas
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 4.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            if (isActiveWork) {
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    LinearProgressIndicator(
                        modifier = Modifier
                            .fillMaxWidth(0.55f)
                            .height(2.5.dp)
                            .clip(RoundedCornerShape(999.dp)),
                    )
                    val stage = turn.streamingStage?.takeIf { it.isNotBlank() }
                        ?: if (turn.offlineFirst?.isSyncing == true) "Updating with live facts..." else "Thinking..."
                    Text(
                        text = stage,
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }

            // Prominent warning banner when a reconciled live fact invalidated the draft's core premise
            val offlineMeta = turn.offlineFirst
            if (offlineMeta != null && offlineMeta.premiseInvalidated && offlineMeta.isReconciled) {
                Surface(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(14.dp),
                    color = MaterialTheme.colorScheme.errorContainer,
                ) {
                    Column(
                        modifier = Modifier.padding(12.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Icon(
                                imageVector = Icons.Filled.Warning,
                                contentDescription = "Premise changed",
                                tint = MaterialTheme.colorScheme.onErrorContainer,
                                modifier = Modifier.size(16.dp),
                            )
                            Text(
                                text = "Premise changed – draft rewritten",
                                style = MaterialTheme.typography.labelLarge,
                                fontWeight = FontWeight.SemiBold,
                                color = MaterialTheme.colorScheme.onErrorContainer,
                            )
                        }
                        offlineMeta.changeSummary?.takeIf { it.isNotBlank() }?.let { summary ->
                            Text(
                                text = summary,
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onErrorContainer,
                            )
                        }
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            OutlinedButton(onClick = { inspectorOpen = true }) {
                                Text("View diff", style = MaterialTheme.typography.labelMedium)
                            }
                            if (turn.answer.isNotBlank()) {
                                Button(
                                    onClick = {
                                        clipboard.setText(AnnotatedString(turn.answer))
                                        haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        copiedFeedback = true
                                        onShowFeedback("Copied updated answer")
                                    },
                                ) {
                                    Text("Copy updated", style = MaterialTheme.typography.labelMedium)
                                }
                            }
                        }
                    }
                }
            }

            // Distinct grounding eyebrow & 24h TTL staleness badge
            if (offlineMeta != null && !turn.isStreaming) {
                val isUnverifiedMemory = !offlineMeta.isReconciled && (
                    offlineMeta.isLocalUnverified || offlineMeta.answerGrounding == "unverified_memory"
                    )
                val isStale = offlineMeta.isStaleTtl()
                if (isUnverifiedMemory || isStale) {
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        if (isUnverifiedMemory) {
                            val bg = if (dark) Color(0xFF533900) else Color(0xFFFFF1C9)
                            val fg = if (dark) Color(0xFFFFDFA0) else Color(0xFF6A4500)
                            Surface(
                                shape = RoundedCornerShape(999.dp),
                                color = bg,
                                modifier = Modifier
                                    .clip(RoundedCornerShape(999.dp))
                                    .clickable { inspectorOpen = true },
                            ) {
                                Text(
                                    text = "Unverified memory · verify when online",
                                    style = MaterialTheme.typography.labelSmall,
                                    fontWeight = FontWeight.Medium,
                                    color = fg,
                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                                )
                            }
                        }
                        if (isStale) {
                            val bg = if (dark) Color(0xFF5A2B00) else Color(0xFFFFE5CC)
                            val fg = if (dark) Color(0xFFFFCC80) else Color(0xFF7A3800)
                            Surface(
                                shape = RoundedCornerShape(999.dp),
                                color = bg,
                                modifier = Modifier
                                    .clip(RoundedCornerShape(999.dp))
                                    .clickable { inspectorOpen = true },
                            ) {
                                Text(
                                    text = "Stale (>24h) · refresh when online",
                                    style = MaterialTheme.typography.labelSmall,
                                    fontWeight = FontWeight.SemiBold,
                                    color = fg,
                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                                )
                            }
                        }
                    }
                }
            }

            if (turn.answer.isNotBlank()) {
                val showUnverifiedAccent = offlineMeta != null &&
                    !offlineMeta.isReconciled &&
                    (offlineMeta.isLocalUnverified || offlineMeta.answerGrounding == "unverified_memory")
                if (showUnverifiedAccent) {
                    val accentColor = if (dark) Color(0xFFFFCA6B) else Color(0xFFB4690E)
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        Box(
                            modifier = Modifier
                                .width(3.dp)
                                .height(36.dp)
                                .background(accentColor, RoundedCornerShape(999.dp)),
                        )
                        MarkdownText(
                            markdown = turn.answer,
                            checks = offlineMeta?.checks.orEmpty(),
                            onCopyCode = { onShowFeedback("Code copied") },
                            modifier = Modifier.weight(1f),
                        )
                    }
                } else {
                    MarkdownText(
                        markdown = turn.answer,
                        checks = offlineMeta?.checks.orEmpty(),
                        onCopyCode = { onShowFeedback("Code copied") },
                    )
                }
            }

            // Interactive 3-state inline claim chips (Pending check / Verified / Blocked by privacy)
            if (offlineMeta != null && !turn.isStreaming && offlineMeta.checks.isNotEmpty()) {
                val checksById = remember(offlineMeta.checks) { offlineMeta.checks.associateBy { it.id } }
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    offlineMeta.checks.forEach { check ->
                        val resolved = resolveCheckChipState(check.id, checksById)
                        val (chipBg, chipFg) = when (resolved.state) {
                            ClaimChipState.PENDING -> (if (dark) Color(0xFF533900) else Color(0xFFFFF0C2)) to
                                (if (dark) Color(0xFFFFDFA0) else Color(0xFF6B4700))
                            ClaimChipState.VERIFIED -> (if (dark) Color(0xFF0E4A39) else Color(0xFFD5F7E8)) to
                                (if (dark) Color(0xFFA7F3D0) else Color(0xFF065F46))
                            ClaimChipState.BLOCKED_PRIVACY -> MaterialTheme.colorScheme.errorContainer to
                                MaterialTheme.colorScheme.onErrorContainer
                        }
                        Surface(
                            shape = RoundedCornerShape(999.dp),
                            color = chipBg,
                            modifier = Modifier
                                .clip(RoundedCornerShape(999.dp))
                                .clickable { inspectorOpen = true },
                        ) {
                            Text(
                                text = resolved.label,
                                style = MaterialTheme.typography.labelSmall,
                                fontWeight = FontWeight.Medium,
                                color = chipFg,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                            )
                        }
                    }
                }
            }

            // Review-before-send approval bar when enabled in Settings
            if (
                offlineMeta != null &&
                !turn.isStreaming &&
                !offlineMeta.isReconciled &&
                !offlineMeta.isSyncing &&
                offlineMeta.isAwaitingApproval
            ) {
                val allowedPending = offlineMeta.checks.filter { it.allowedByPrivacyGate && it.status == "pending" }
                if (allowedPending.isNotEmpty()) {
                    Surface(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(14.dp),
                        color = MaterialTheme.colorScheme.surfaceContainerHigh,
                    ) {
                        Column(
                            modifier = Modifier.padding(12.dp),
                            verticalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Text(
                                text = "Review ${allowedPending.size} blinded check(s) before sending",
                                style = MaterialTheme.typography.labelLarge,
                                color = MaterialTheme.colorScheme.onSurface,
                            )
                            allowedPending.forEach { check ->
                                Text(
                                    text = "• ${check.id}: \"${check.query}\"",
                                    style = MaterialTheme.typography.labelSmall,
                                    fontFamily = FontFamily.Monospace,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                Button(
                                    onClick = { onApproveOfflineSync(turn.id) },
                                    enabled = isOnline && !isQueryRunning,
                                ) {
                                    Text(
                                        text = if (isOnline) "Approve & Sync" else "Connect to Sync",
                                        style = MaterialTheme.typography.labelMedium,
                                    )
                                }
                                OutlinedButton(onClick = { inspectorOpen = true }) {
                                    Text("Inspect", style = MaterialTheme.typography.labelMedium)
                                }
                            }
                        }
                    }
                }
            }

            // Inline error recovery card (only shown when something actually failed)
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
                                OutlinedButton(
                                    onClick = {
                                        if (turn.offlineFirst != null && !turn.offlineFirst.isReconciled) {
                                            onRetryOfflineAutoSync(turn.id)
                                        } else {
                                            onRetryTurn(turn.id)
                                        }
                                    },
                                ) {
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

            // Quiet single-line status pill + Copy icon (tap pill to open full Inspector sheet)
            if (!turn.isStreaming) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    AnimatedContent(
                        targetState = statusPillText,
                        transitionSpec = { fadeIn(tween(220)) togetherWith fadeOut(tween(180)) },
                        label = "QuietStatusPillTransition",
                    ) { labelText ->
                        Surface(
                            shape = RoundedCornerShape(999.dp),
                            color = MaterialTheme.colorScheme.surfaceContainerLow,
                            modifier = Modifier
                                .clip(RoundedCornerShape(999.dp))
                                .clickable { inspectorOpen = true },
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                            ) {
                                Box(
                                    modifier = Modifier
                                        .size(7.dp)
                                        .alpha(pulseAlpha)
                                        .clip(CircleShape)
                                        .background(statusDotColor),
                                )
                                Text(
                                    text = "$labelText ›",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                    }

                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(2.dp),
                    ) {
                        if (showDeepenButton) {
                            TextButton(onClick = { onDeepenInCloud(turn.id) }) {
                                Text(
                                    text = "Deepen in Cloud",
                                    style = MaterialTheme.typography.labelSmall,
                                )
                            }
                        }
                        if (turn.answer.isNotBlank()) {
                            IconButton(
                                onClick = {
                                    clipboard.setText(AnnotatedString(turn.answer))
                                    haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    copiedFeedback = true
                                    onShowFeedback("Copied")
                                },
                                modifier = Modifier.size(36.dp),
                            ) {
                                Icon(
                                    imageVector = if (copiedFeedback) Icons.Filled.Check else Icons.Filled.Share,
                                    contentDescription = "Copy answer",
                                    tint = if (copiedFeedback) {
                                        MaterialTheme.colorScheme.primary
                                    } else {
                                        MaterialTheme.colorScheme.onSurfaceVariant
                                    },
                                    modifier = Modifier.size(16.dp),
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    // Progressive-disclosure Message Details bottom sheet (Privacy Firewall, Diff, Sources, Why?, Actions)
    if (inspectorOpen) {
        val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
        val badgeColors = badgeColorsFor(turn.badge)
        ModalBottomSheet(
            onDismissRequest = { inspectorOpen = false },
            sheetState = sheetState,
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState())
                    .padding(horizontal = 20.dp, vertical = 8.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Text(
                        text = "Message Details",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold,
                    )
                    Surface(
                        shape = RoundedCornerShape(999.dp),
                        color = badgeColors.container,
                    ) {
                        Text(
                            text = turn.badge.label,
                            style = MaterialTheme.typography.labelSmall,
                            fontWeight = FontWeight.SemiBold,
                            color = badgeColors.content,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                        )
                    }
                }

                // Offline-First Privacy Firewall & Diff details
                turn.offlineFirst?.let { offline ->
                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text(
                            text = String.format(
                                Locale.ROOT,
                                "Calibrated uncertainty: %.0f%% (%s · %.2fms)",
                                offline.calibratedProbability * 100.0,
                                offline.calibratorAction,
                                offline.calibratorLatencyMs,
                            ),
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )

                        offline.changeSummary?.takeIf { offline.isReconciled && it.isNotBlank() }?.let { summary ->
                            Text(
                                text = summary,
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurface,
                            )
                        }

                        if (offline.checks.isNotEmpty()) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                            ) {
                                Icon(
                                    imageVector = Icons.Filled.Lock,
                                    contentDescription = null,
                                    tint = MaterialTheme.colorScheme.primary,
                                    modifier = Modifier.size(16.dp),
                                )
                                Text(
                                    text = "Privacy Firewall (${offline.checks.size})",
                                    style = MaterialTheme.typography.titleSmall,
                                )
                            }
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
                                    shape = RoundedCornerShape(12.dp),
                                    color = chipBg,
                                ) {
                                    Column(
                                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
                                        verticalArrangement = Arrangement.spacedBy(3.dp),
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
                                            )
                                        }
                                    }
                                }
                            }
                        }

                        if (offline.diffLines.isNotEmpty()) {
                            Text(
                                text = "Before / After Changes",
                                style = MaterialTheme.typography.titleSmall,
                            )
                            Surface(
                                modifier = Modifier.fillMaxWidth(),
                                shape = RoundedCornerShape(12.dp),
                                color = MaterialTheme.colorScheme.surfaceContainerLow,
                            ) {
                                Column(
                                    modifier = Modifier.padding(10.dp),
                                    verticalArrangement = Arrangement.spacedBy(3.dp),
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

                // Co-Gen Split public sub-queries
                if (turn.coGenPublicSubQueries.isNotEmpty()) {
                    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Text(text = "Privacy Split Sub-Queries", style = MaterialTheme.typography.titleSmall)
                        turn.coGenPublicSubQueries.forEach { sq ->
                            Text(
                                text = "• \"$sq\"",
                                style = MaterialTheme.typography.labelSmall,
                                fontFamily = FontFamily.Monospace,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                }

                // Sources
                if (turn.citations.isNotEmpty()) {
                    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Text(text = "Sources", style = MaterialTheme.typography.titleSmall)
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

                if (turn.warnings.isNotEmpty()) {
                    turn.warnings.forEach { warning ->
                        Text(
                            text = "Note: $warning",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }

                // Technical routing rationale ("Why?")
                turn.rationale?.let { rat ->
                    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))
                    Text(text = "Why? (Routing & Latency)", style = MaterialTheme.typography.titleSmall)
                    RationaleBreakdownPanel(rationale = rat)
                }

                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))

                // Actions row inside sheet
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    if (
                        turn.offlineFirst != null &&
                        !turn.offlineFirst.isReconciled &&
                        !turn.offlineFirst.isSyncing &&
                        turn.offlineFirst.checks.any { it.allowedByPrivacyGate && it.status == "no_results" }
                    ) {
                        OutlinedButton(
                            onClick = {
                                inspectorOpen = false
                                onRetryOfflineAutoSync(turn.id)
                            },
                            enabled = !isQueryRunning && isOnline,
                        ) {
                            Icon(Icons.Filled.Refresh, contentDescription = null, modifier = Modifier.size(15.dp))
                            Spacer(modifier = Modifier.width(4.dp))
                            Text("Retry Sync")
                        }
                    }
                    if (firstCheck != null && turn.offlineFirst?.isSyncing != true) {
                        OutlinedButton(
                            onClick = {
                                inspectorOpen = false
                                showOverrideDialog = true
                            },
                            enabled = !isQueryRunning,
                        ) {
                            Text("Test Premise Flip")
                        }
                    }
                    if (!isQueryRunning) {
                        OutlinedButton(
                            onClick = {
                                inspectorOpen = false
                                onRetryTurn(turn.id)
                            },
                        ) {
                            Icon(Icons.Filled.Refresh, contentDescription = null, modifier = Modifier.size(15.dp))
                            Spacer(modifier = Modifier.width(4.dp))
                            Text("Regenerate")
                        }
                        TextButton(
                            onClick = {
                                inspectorOpen = false
                                onDeleteTurn(turn.id)
                            },
                        ) {
                            Icon(
                                imageVector = Icons.Filled.Delete,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.error,
                                modifier = Modifier.size(15.dp),
                            )
                            Spacer(modifier = Modifier.width(4.dp))
                            Text("Delete", color = MaterialTheme.colorScheme.error)
                        }
                    }
                }

                Spacer(modifier = Modifier.height(16.dp))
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
                            onSyncOfflineTurn(turn.id, mapOf(firstCheck.id to cleaned))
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
private fun resolveStatusDotColor(
    turn: ChatTurnUi,
    isOnline: Boolean,
    dark: Boolean,
): Color {
    val offline = turn.offlineFirst
    if (offline != null) {
        val allowedChecks = offline.checks.filter { it.allowedByPrivacyGate }
        val hasAllowed = allowedChecks.isNotEmpty()
        val allAllowedNoResults = hasAllowed && allowedChecks.all { it.status == "no_results" }
        return when {
            offline.isSyncing -> MaterialTheme.colorScheme.primary
            offline.premiseInvalidated -> MaterialTheme.colorScheme.error
            offline.isReconciled -> if (dark) Color(0xFF5CE0CE) else Color(0xFF0D7668)
            offline.isLocalUnverified -> if (dark) Color(0xFFFFCA6B) else Color(0xFFB4690E)
            offline.checks.isEmpty() -> if (dark) Color(0xFF5CE0CE) else Color(0xFF0D7668)
            !hasAllowed -> MaterialTheme.colorScheme.error
            offline.isStaleTtl() -> if (dark) Color(0xFFFFCA6B) else Color(0xFFB4690E)
            offline.isAwaitingApproval -> if (dark) Color(0xFFFFCA6B) else Color(0xFFB4690E)
            allAllowedNoResults -> if (dark) Color(0xFFFFCA6B) else Color(0xFFB4690E)
            !isOnline -> if (dark) Color(0xFFFFCA6B) else Color(0xFFB4690E)
            else -> MaterialTheme.colorScheme.primary
        }
    }
    return when (turn.badge) {
        RoutingBadgeKind.BLOCKED -> MaterialTheme.colorScheme.error
        RoutingBadgeKind.CLOUD, RoutingBadgeKind.CASCADED, RoutingBadgeKind.USER_DEEPENED ->
            MaterialTheme.colorScheme.primary
        RoutingBadgeKind.OFFLINE_LOCAL, RoutingBadgeKind.LOCAL_FALLBACK ->
            if (dark) Color(0xFFFFCA6B) else Color(0xFFB4690E)
        else -> if (dark) Color(0xFF5CE0CE) else Color(0xFF0D7668)
    }
}

private fun formatQuietStatusPill(turn: ChatTurnUi, isOnline: Boolean): String {
    val offline = turn.offlineFirst
    if (offline != null) {
        val allowedChecks = offline.checks.filter { it.allowedByPrivacyGate }
        val hasAllowed = allowedChecks.isNotEmpty()
        val allAllowedNoResults = hasAllowed && allowedChecks.all { it.status == "no_results" }
        val count = offline.checks.size
        val noun = if (count == 1) "check" else "checks"
        return when {
            offline.isSyncing -> "Updating with live facts"
            offline.premiseInvalidated -> "Rewritten · premise changed"
            offline.isReconciled -> {
                val src = turn.citations.size
                if (src > 0) "Updated · $src source${if (src == 1) "" else "s"}" else "Updated"
            }
            offline.isLocalUnverified -> {
                val pct = (offline.calibratedProbability * 100.0).toInt()
                "Unverified locally · $pct% uncertain"
            }
            count == 0 -> "Answered locally"
            !hasAllowed -> "Held locally · privacy guard"
            offline.isStaleTtl() -> "Stale (>24h) · $count $noun"
            offline.isAwaitingApproval -> "Awaiting approval · $count $noun"
            allAllowedNoResults -> "No live results · tap details"
            !isOnline -> "Waiting for connection · $count $noun"
            else -> "Queued · $count $noun"
        }
    }
    return when (turn.badge) {
        RoutingBadgeKind.CLOUD, RoutingBadgeKind.CASCADED, RoutingBadgeKind.USER_DEEPENED -> {
            if (turn.citations.isNotEmpty()) "Cloud · ${turn.citations.size} sources" else "Cloud"
        }
        RoutingBadgeKind.CO_GEN_SPLIT -> "Private split"
        RoutingBadgeKind.BLOCKED -> "Blocked"
        else -> "On-device"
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
