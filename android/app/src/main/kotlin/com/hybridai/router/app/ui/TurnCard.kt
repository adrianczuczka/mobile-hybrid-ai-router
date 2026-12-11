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
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ElevatedCard
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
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
