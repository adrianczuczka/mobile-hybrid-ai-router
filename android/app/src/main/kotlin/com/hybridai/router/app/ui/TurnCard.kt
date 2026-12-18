package com.hybridai.router.app.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material.icons.filled.KeyboardArrowUp
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ElevatedCard
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.platform.UriHandler
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.hybridai.router.app.ui.theme.badgeColorsFor
import com.hybridai.router.core.CloudExecutionMode
import com.hybridai.router.core.RoutingTarget
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import java.util.Locale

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
) {
    val uriHandler = LocalUriHandler.current
    val badgeColors = badgeColorsFor(turn.badge)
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
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        // User prompt bubble
        Surface(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(12.dp),
            color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.45f),
        ) {
            Text(
                text = turn.prompt,
                style = MaterialTheme.typography.bodyMedium,
                fontWeight = FontWeight.Medium,
                color = MaterialTheme.colorScheme.onPrimaryContainer,
                modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
            )
        }

        // Assistant response + routing badge + expandable rationale card
        ElevatedCard(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(14.dp),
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
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Surface(
                        shape = RoundedCornerShape(8.dp),
                        color = badgeColors.container,
                    ) {
                        Text(
                            text = turn.badge.label,
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.Bold,
                            color = badgeColors.content,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                        )
                    }

                    turn.rationale?.let { rat ->
                        Text(
                            text = formatCompactMetrics(rat),
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }

                if (turn.isStreaming && !turn.streamingStage.isNullOrBlank()) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        CircularProgressIndicator(
                            modifier = Modifier.size(14.dp),
                            strokeWidth = 2.dp,
                        )
                        Text(
                            text = turn.streamingStage,
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.primary,
                        )
                    }
                }

                if (turn.coGenPublicSubQueries.isNotEmpty()) {
                    Surface(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(10.dp),
                        color = MaterialTheme.colorScheme.secondaryContainer.copy(alpha = 0.45f),
                    ) {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 10.dp, vertical = 8.dp),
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
                            Text(
                                text = "\uD83D\uDD12 Private context kept on-device · \uD83C\uDF10 Sent to cloud$pctText$verifiedSuffix",
                                style = MaterialTheme.typography.labelSmall,
                                fontWeight = FontWeight.Bold,
                                color = MaterialTheme.colorScheme.onSecondaryContainer,
                            )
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

                if (turn.answer.isNotBlank()) {
                    SelectionContainer {
                        Text(
                            text = turn.answer,
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurface,
                        )
                    }
                }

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

                if (!turn.errorMessage.isNullOrBlank()) {
                    Surface(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(8.dp),
                        color = MaterialTheme.colorScheme.errorContainer,
                    ) {
                        Row(
                            modifier = Modifier.padding(8.dp),
                            verticalAlignment = Alignment.Top,
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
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
                    }
                }

                if (turn.warnings.isNotEmpty()) {
                    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        turn.warnings.forEach { warning ->
                            Surface(
                                shape = RoundedCornerShape(6.dp),
                                color = MaterialTheme.colorScheme.tertiaryContainer.copy(alpha = 0.6f),
                            ) {
                                Text(
                                    text = "Note: $warning",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onTertiaryContainer,
                                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                                )
                            }
                        }
                    }
                }

                if (turn.citations.isNotEmpty()) {
                    HorizontalDivider()
                    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Text(
                            text = "Sources (${turn.citations.size})",
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.SemiBold,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        turn.citations.forEach { citation ->
                            Column(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clickable { openSafeCitationUrl(uriHandler, citation.url) }
                                    .padding(vertical = 2.dp),
                            ) {
                                Text(
                                    text = "[${citation.index}] ${citation.title}",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.primary,
                                    textDecoration = TextDecoration.Underline,
                                    maxLines = 2,
                                    overflow = TextOverflow.Ellipsis,
                                )
                                if (citation.domain.isNotBlank()) {
                                    Text(
                                        text = citation.domain,
                                        style = MaterialTheme.typography.labelSmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    )
                                }
                            }
                        }
                    }
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    if (turn.rationale != null) {
                        TextButton(onClick = { onToggleRationale(turn.id) }) {
                            Icon(
                                imageVector = Icons.Filled.Info,
                                contentDescription = "Why routed here",
                                modifier = Modifier.size(16.dp),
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
                                modifier = Modifier.size(16.dp),
                            )
                        }
                    } else {
                        Spacer(modifier = Modifier.width(1.dp))
                    }

                    if (showDeepenButton) {
                        OutlinedButton(onClick = { onDeepenInCloud(turn.id) }) {
                            Text(
                                text = "Deepen in Cloud",
                                style = MaterialTheme.typography.labelMedium,
                            )
                        }
                    }
                }

                if (turn.isRationaleExpanded && turn.rationale != null) {
                    HorizontalDivider()
                    RationaleBreakdownPanel(rationale = turn.rationale)
                }
            }
        }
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
    var showOverrideDialog by remember(turnId) { mutableStateOf(false) }
    val firstCheck = offline.checks.firstOrNull()
    var overrideText by remember(turnId, firstCheck?.id) {
        mutableStateOf("")
    }

    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(10.dp),
        color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.5f),
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(10.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Text(
                text = String.format(
                    Locale.ROOT,
                    "Offline-First v1.2 · %s · p_needs_check=%.2f (%s, %.2fms)",
                    offline.answerGrounding,
                    offline.calibratedProbability,
                    offline.calibratorAction,
                    offline.calibratorLatencyMs,
                ),
                style = MaterialTheme.typography.labelSmall,
                fontFamily = FontFamily.Monospace,
                fontWeight = FontWeight.SemiBold,
                color = MaterialTheme.colorScheme.primary,
            )

            if (offline.checks.isNotEmpty()) {
                Text(
                    text = "Privacy Firewall (${offline.checks.size} check${if (offline.checks.size == 1) "" else "s"}):",
                    style = MaterialTheme.typography.labelSmall,
                    fontWeight = FontWeight.Bold,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                offline.checks.forEach { check ->
                    val statusTag = if (check.allowedByPrivacyGate) "ALLOWED" else "BLOCKED (PII)"
                    val chipBg = if (check.allowedByPrivacyGate) {
                        Color(0xFF144D36).copy(alpha = 0.16f)
                    } else {
                        MaterialTheme.colorScheme.errorContainer
                    }
                    val chipFg = if (check.allowedByPrivacyGate) {
                        MaterialTheme.colorScheme.secondary
                    } else {
                        MaterialTheme.colorScheme.onErrorContainer
                    }
                    Surface(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(8.dp),
                        color = chipBg,
                    ) {
                        Column(
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 6.dp),
                            verticalArrangement = Arrangement.spacedBy(2.dp),
                        ) {
                            Text(
                                text = "[$statusTag] ${check.id} (${check.invalidationScope}): \"${check.query}\"",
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
                                    text = "Retrieved: $snippet",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    maxLines = 2,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                    }
                }

                val hasAllowed = offline.checks.any { it.allowedByPrivacyGate }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Row(
                        modifier = Modifier.weight(1f),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        when {
                            offline.isSyncing -> {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(14.dp),
                                    strokeWidth = 2.dp,
                                )
                                Text(
                                    text = syncStage ?: "Auto-syncing blinded checks...",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.primary,
                                )
                            }

                            offline.isReconciled -> {
                                Text(
                                    text = "Auto-reconciled asynchronously",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.secondary,
                                )
                            }

                            !hasAllowed -> {
                                Text(
                                    text = "Held locally – all checks blocked by Privacy Firewall",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.error,
                                )
                            }

                            !isOnline -> {
                                Text(
                                    text = "Queued offline – will auto-reconcile when back online",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }

                            hasSyncError -> {
                                TextButton(onClick = onRetryAutoSync, enabled = !isBusy) {
                                    Text(
                                        text = "Retry Auto-Sync",
                                        style = MaterialTheme.typography.labelSmall,
                                    )
                                }
                            }

                            else -> {
                                Text(
                                    text = "Queued – auto-reconciling in background...",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.primary,
                                )
                            }
                        }
                    }

                    if (firstCheck != null && !offline.isSyncing) {
                        TextButton(
                            onClick = { showOverrideDialog = true },
                            enabled = !isBusy,
                        ) {
                            Text(
                                text = "Test Premise Flip",
                                style = MaterialTheme.typography.labelSmall,
                            )
                        }
                    }
                }
            } else {
                Text(
                    text = "Local complete – zero live checks needed (0 outbound queries).",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.secondary,
                )
            }

            if (offline.isReconciled) {
                HorizontalDivider()
                val modeHeadline = if (offline.premiseInvalidated) {
                    "Premise Invalidated – ${offline.reconciliationMode}"
                } else {
                    "Reconciled – ${offline.reconciliationMode ?: "updated_slots"}"
                }
                Text(
                    text = modeHeadline,
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = FontWeight.Bold,
                    color = if (offline.premiseInvalidated) {
                        MaterialTheme.colorScheme.error
                    } else {
                        MaterialTheme.colorScheme.secondary
                    },
                )
                offline.changeSummary?.takeIf { it.isNotBlank() }?.let { summary ->
                    Text(
                        text = summary,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                if (offline.diffLines.isNotEmpty()) {
                    TextButton(onClick = onToggleDiff) {
                        Text(
                            text = if (offline.isDiffExpanded) "Hide Before / After Diff" else "Show Before / After Diff",
                            style = MaterialTheme.typography.labelMedium,
                        )
                    }
                    if (offline.isDiffExpanded) {
                        Surface(
                            modifier = Modifier.fillMaxWidth(),
                            shape = RoundedCornerShape(8.dp),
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
                                        "-" -> MaterialTheme.colorScheme.errorContainer.copy(alpha = 0.6f) to
                                            MaterialTheme.colorScheme.onErrorContainer
                                        "+" -> Color(0xFF144D36).copy(alpha = 0.18f) to
                                            MaterialTheme.colorScheme.secondary
                                        else -> Color.Transparent to MaterialTheme.colorScheme.onSurfaceVariant
                                    }
                                    Surface(
                                        modifier = Modifier.fillMaxWidth(),
                                        color = bg,
                                    ) {
                                        Text(
                                            text = "${line.prefix} ${line.text}",
                                            style = MaterialTheme.typography.labelSmall,
                                            fontFamily = FontFamily.Monospace,
                                            color = fg,
                                            modifier = Modifier.padding(horizontal = 4.dp, vertical = 1.dp),
                                        )
                                    }
                                }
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
                        text = "Enter a contradicting or custom retrieved fact for \"${firstCheck.query}\" to test local reconciliation and premise rewrites on-device:",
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

private fun formatCompactMetrics(rationale: RationaleUi): String {
    val parts = mutableListOf(String.format(Locale.ROOT, "R %.1fms", rationale.routerMs))
    rationale.ttftMs?.let { parts.add(String.format(Locale.ROOT, "TTFT %.0fms", it)) }
    val cost = rationale.actualCostUsd ?: rationale.estimatedCostUsd
    if (cost != null) {
        parts.add(String.format(Locale.ROOT, "$%.4f", cost))
    }
    return parts.joinToString(" · ")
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
