package com.hybridai.router.app.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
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
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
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
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.delay

private sealed interface MdBlock {
    data class Heading(val level: Int, val text: String) : MdBlock
    data class Paragraph(val text: String) : MdBlock
    data class BulletItem(val marker: String, val text: String) : MdBlock
    data class Quote(val text: String) : MdBlock
    data class CodeBlock(val language: String, val code: String) : MdBlock
}

private val INLINE_TOKEN_RE = Regex(
    """\{\{check:([A-Za-z0-9_-]+)\}\}|`([^`]+)`|\*\*([^*]+)\*\*|\*([^*]+)\*""",
)
private val ORDERED_LIST_RE = Regex("""^(\d+\.)\s+(.*)$""")
private val HEADING_RE = Regex("""^(#{1,3})\s+(.*)$""")

enum class ClaimChipState {
    PENDING,
    VERIFIED,
    BLOCKED_PRIVACY,
}

data class ResolvedCheckChip(
    val checkId: String,
    val label: String,
    val state: ClaimChipState,
)

internal fun resolveCheckChipState(
    checkId: String,
    checksById: Map<String, OfflineCheckUi>,
): ResolvedCheckChip {
    val check = checksById[checkId]
    return when {
        check != null && (!check.allowedByPrivacyGate || check.status == "blocked_privacy") ->
            ResolvedCheckChip(
                checkId = checkId,
                label = "Blocked by privacy · $checkId",
                state = ClaimChipState.BLOCKED_PRIVACY,
            )
        check != null && (check.status == "synced" || check.status == "synced_override") ->
            ResolvedCheckChip(
                checkId = checkId,
                label = "Verified · $checkId",
                state = ClaimChipState.VERIFIED,
            )
        check != null && check.status == "no_results" ->
            ResolvedCheckChip(
                checkId = checkId,
                label = "No live results · $checkId",
                state = ClaimChipState.PENDING,
            )
        else ->
            ResolvedCheckChip(
                checkId = checkId,
                label = "Pending check · $checkId",
                state = ClaimChipState.PENDING,
            )
    }
}

/**
 * Lightweight, zero-dependency Material 3 Markdown renderer for AI responses.
 * Supports headings, bullet & numbered lists, blockquotes, fenced code blocks with one-tap copy,
 * bold/italic/inline-code spans, and 3-state claim pills (Pending check / Verified / Blocked by privacy)
 * replacing raw `{{check:cN}}` placeholders.
 */
@Composable
fun MarkdownText(
    markdown: String,
    modifier: Modifier = Modifier,
    checks: List<OfflineCheckUi> = emptyList(),
    onCopyCode: ((String) -> Unit)? = null,
) {
    val dark = isSystemInDarkTheme()
    val blocks = remember(markdown) { parseMarkdownBlocks(markdown) }
    val checksById = remember(checks) { checks.associateBy { it.id } }
    val pendingBg = if (dark) Color(0xFF533900) else Color(0xFFFFF0C2)
    val pendingFg = if (dark) Color(0xFFFFDFA0) else Color(0xFF6B4700)
    val verifiedBg = if (dark) Color(0xFF0E4A39) else Color(0xFFD5F7E8)
    val verifiedFg = if (dark) Color(0xFFA7F3D0) else Color(0xFF065F46)
    val blockedBg = MaterialTheme.colorScheme.errorContainer
    val blockedFg = MaterialTheme.colorScheme.onErrorContainer
    val inlineCodeBg = MaterialTheme.colorScheme.surfaceContainerHighest
    val inlineCodeFg = MaterialTheme.colorScheme.onSurface
    val palette = InlineClaimPalette(
        pendingBg = pendingBg,
        pendingFg = pendingFg,
        verifiedBg = verifiedBg,
        verifiedFg = verifiedFg,
        blockedBg = blockedBg,
        blockedFg = blockedFg,
        codeBg = inlineCodeBg,
        codeFg = inlineCodeFg,
    )

    SelectionContainer(modifier = modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.fillMaxWidth(),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            blocks.forEach { block ->
                when (block) {
                    is MdBlock.Heading -> {
                        val style = when (block.level) {
                            1 -> MaterialTheme.typography.titleMedium
                            2 -> MaterialTheme.typography.titleSmall
                            else -> MaterialTheme.typography.labelLarge
                        }
                        Text(
                            text = formatInlineMarkdown(block.text, checksById, palette),
                            style = style,
                            fontWeight = FontWeight.SemiBold,
                            color = MaterialTheme.colorScheme.onSurface,
                            modifier = Modifier.padding(top = 4.dp),
                        )
                    }

                    is MdBlock.Paragraph -> {
                        Text(
                            text = formatInlineMarkdown(block.text, checksById, palette),
                            style = MaterialTheme.typography.bodyLarge,
                            color = MaterialTheme.colorScheme.onSurface,
                        )
                    }

                    is MdBlock.BulletItem -> {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(start = 4.dp),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.Top,
                        ) {
                            Text(
                                text = block.marker,
                                style = MaterialTheme.typography.bodyLarge,
                                fontWeight = FontWeight.SemiBold,
                                color = MaterialTheme.colorScheme.primary,
                            )
                            Text(
                                text = formatInlineMarkdown(block.text, checksById, palette),
                                style = MaterialTheme.typography.bodyLarge,
                                color = MaterialTheme.colorScheme.onSurface,
                                modifier = Modifier.weight(1f),
                            )
                        }
                    }

                    is MdBlock.Quote -> {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(vertical = 2.dp),
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                        ) {
                            Box(
                                modifier = Modifier
                                    .width(3.dp)
                                    .height(22.dp)
                                    .background(
                                        color = MaterialTheme.colorScheme.primary.copy(alpha = 0.6f),
                                        shape = RoundedCornerShape(999.dp),
                                    ),
                            )
                            Text(
                                text = formatInlineMarkdown(block.text, checksById, palette),
                                style = MaterialTheme.typography.bodyMedium,
                                fontStyle = FontStyle.Italic,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.weight(1f),
                            )
                        }
                    }

                    is MdBlock.CodeBlock -> {
                        CodeBlockCard(
                            language = block.language,
                            code = block.code,
                            onCopyCode = onCopyCode,
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun CodeBlockCard(
    language: String,
    code: String,
    onCopyCode: ((String) -> Unit)?,
) {
    val clipboard = LocalClipboardManager.current
    val haptics = LocalHapticFeedback.current
    var copied by remember(code) { mutableStateOf(false) }

    LaunchedEffect(copied) {
        if (copied) {
            delay(1_600L)
            copied = false
        }
    }

    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 2.dp),
        shape = RoundedCornerShape(14.dp),
        color = MaterialTheme.colorScheme.surfaceContainerHighest,
    ) {
        Column(modifier = Modifier.fillMaxWidth()) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(MaterialTheme.colorScheme.surfaceContainerHigh)
                    .padding(start = 12.dp, end = 4.dp, top = 2.dp, bottom = 2.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Text(
                    text = language.ifBlank { "code" },
                    style = MaterialTheme.typography.labelSmall,
                    fontFamily = FontFamily.Monospace,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                TextButton(
                    onClick = {
                        clipboard.setText(AnnotatedString(code))
                        haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        copied = true
                        onCopyCode?.invoke(code)
                    },
                ) {
                    Icon(
                        imageVector = if (copied) Icons.Filled.Check else Icons.Filled.Share,
                        contentDescription = "Copy code",
                        modifier = Modifier.size(14.dp),
                    )
                    Spacer(modifier = Modifier.width(4.dp))
                    Text(
                        text = if (copied) "Copied" else "Copy",
                        style = MaterialTheme.typography.labelSmall,
                    )
                }
            }
            Text(
                text = code,
                style = MaterialTheme.typography.bodySmall,
                fontFamily = FontFamily.Monospace,
                color = MaterialTheme.colorScheme.onSurface,
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState())
                    .padding(12.dp),
            )
        }
    }
}

internal data class InlineClaimPalette(
    val pendingBg: Color,
    val pendingFg: Color,
    val verifiedBg: Color,
    val verifiedFg: Color,
    val blockedBg: Color,
    val blockedFg: Color,
    val codeBg: Color,
    val codeFg: Color,
)

internal fun formatInlineMarkdown(
    text: String,
    checksById: Map<String, OfflineCheckUi>,
    palette: InlineClaimPalette,
): AnnotatedString = buildAnnotatedString {
    var cursor = 0
    for (match in INLINE_TOKEN_RE.findAll(text)) {
        if (match.range.first > cursor) {
            append(text.substring(cursor, match.range.first))
        }
        val checkId = match.groups[1]?.value
        val codeText = match.groups[2]?.value
        val boldText = match.groups[3]?.value
        val italicText = match.groups[4]?.value

        when {
            checkId != null -> {
                val resolved = resolveCheckChipState(checkId, checksById)
                val (bg, fg) = when (resolved.state) {
                    ClaimChipState.PENDING -> palette.pendingBg to palette.pendingFg
                    ClaimChipState.VERIFIED -> palette.verifiedBg to palette.verifiedFg
                    ClaimChipState.BLOCKED_PRIVACY -> palette.blockedBg to palette.blockedFg
                }
                withStyle(
                    SpanStyle(
                        background = bg,
                        color = fg,
                        fontWeight = FontWeight.SemiBold,
                        fontFamily = FontFamily.Monospace,
                    ),
                ) {
                    append(" [${resolved.label}] ")
                }
            }

            codeText != null -> withStyle(
                SpanStyle(
                    background = palette.codeBg,
                    color = palette.codeFg,
                    fontFamily = FontFamily.Monospace,
                ),
            ) {
                append(" $codeText ")
            }

            boldText != null -> withStyle(SpanStyle(fontWeight = FontWeight.SemiBold)) {
                append(boldText)
            }

            italicText != null -> withStyle(SpanStyle(fontStyle = FontStyle.Italic)) {
                append(italicText)
            }
        }
        cursor = match.range.last + 1
    }
    if (cursor < text.length) {
        append(text.substring(cursor))
    }
}

private fun parseMarkdownBlocks(raw: String): List<MdBlock> {
    val lines = raw.replace("\r\n", "\n").lines()
    val out = mutableListOf<MdBlock>()
    val paragraphBuf = mutableListOf<String>()
    var inCodeBlock = false
    var codeLang = ""
    val codeBuf = mutableListOf<String>()

    fun flushParagraph() {
        if (paragraphBuf.isNotEmpty()) {
            out.add(MdBlock.Paragraph(paragraphBuf.joinToString("\n")))
            paragraphBuf.clear()
        }
    }

    for (line in lines) {
        val trimmed = line.trim()
        if (trimmed.startsWith("```")) {
            if (inCodeBlock) {
                out.add(MdBlock.CodeBlock(language = codeLang, code = codeBuf.joinToString("\n")))
                codeBuf.clear()
                codeLang = ""
                inCodeBlock = false
            } else {
                flushParagraph()
                inCodeBlock = true
                codeLang = trimmed.removePrefix("```").trim()
            }
            continue
        }

        if (inCodeBlock) {
            codeBuf.add(line)
            continue
        }

        if (trimmed.isEmpty()) {
            flushParagraph()
            continue
        }

        val headingMatch = HEADING_RE.matchEntire(trimmed)
        if (headingMatch != null) {
            flushParagraph()
            out.add(MdBlock.Heading(headingMatch.groupValues[1].length, headingMatch.groupValues[2]))
            continue
        }

        if (trimmed.startsWith("- ") || trimmed.startsWith("* ") || trimmed.startsWith("• ")) {
            flushParagraph()
            out.add(MdBlock.BulletItem(marker = "•", text = trimmed.drop(2).trim()))
            continue
        }

        val orderedMatch = ORDERED_LIST_RE.matchEntire(trimmed)
        if (orderedMatch != null) {
            flushParagraph()
            out.add(MdBlock.BulletItem(marker = orderedMatch.groupValues[1], text = orderedMatch.groupValues[2]))
            continue
        }

        if (trimmed.startsWith("> ")) {
            flushParagraph()
            out.add(MdBlock.Quote(trimmed.removePrefix("> ").trim()))
            continue
        }

        paragraphBuf.add(line)
    }

    if (inCodeBlock && codeBuf.isNotEmpty()) {
        out.add(MdBlock.CodeBlock(language = codeLang, code = codeBuf.joinToString("\n")))
    }
    flushParagraph()
    return out
}
