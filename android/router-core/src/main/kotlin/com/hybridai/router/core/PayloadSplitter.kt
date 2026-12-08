package com.hybridai.router.core

/**
 * Deterministic linear-time decomposition of a raw prompt into instruction vs. payload.
 *
 * Pure Kotlin JVM implementation with zero `android.*` dependencies, zero regex backtracking,
 * and zero recursion (safe under `-Xss256k` stacks and adversarial 30KB+ inputs).
 * Mirrors `router_core/src/router_core/payload_splitter.py` character-for-character and
 * code-point-for-code-point.
 */
data class PayloadSplitResult(
    val instructionText: String,
    val payloadText: String,
    val hasFencedCode: Boolean,
    val hasQuotedBlock: Boolean,
    val hasPastedMultilinePayload: Boolean,
    val payloadCharRatio: Double,
)

object PayloadSplitter {

    const val MIN_QUOTED_BLOCK_CHARS: Int = 40
    const val MAX_MULTILINE_PREFIX_CHARS: Int = 240
    const val MIN_MULTILINE_PAYLOAD_CHARS: Int = 40

    private fun cpLen(text: String): Int = text.codePointCount(0, text.length)

    private fun looksLikeQuestionList(tail: String): Boolean {
        var qMarks = 0
        var nonEmptyLines = 0
        var qLines = 0
        var lineStart = 0
        val n = tail.length
        while (lineStart <= n) {
            val nl = tail.indexOf('\n', lineStart)
            val lineEnd = if (nl == -1) n else nl
            val stripped = FeatureExtractor.trimPortable(tail.substring(lineStart, lineEnd))
            if (stripped.isNotEmpty()) {
                nonEmptyLines++
                for (k in 0 until stripped.length) {
                    if (stripped[k] == '?') qMarks++
                }
                if (stripped[stripped.length - 1] == '?') {
                    qLines++
                }
            }
            if (nl == -1) break
            lineStart = nl + 1
        }
        if (nonEmptyLines == 0) return false
        if (qMarks >= 2) return true
        return qLines >= 1 && (qLines * 2 >= nonEmptyLines)
    }

    private data class StageResult(
        val remaining: String,
        val matched: Boolean,
        val payloadCpCount: Int,
    )

    private fun extractFencedBlocks(
        rawTrimmed: String,
        payloadParts: MutableList<String>,
    ): StageResult {
        val n = rawTrimmed.length
        val out = StringBuilder(n)
        var hasFenced = false
        var payloadCp = 0
        var i = 0

        while (i < n) {
            val fenceStart = rawTrimmed.indexOf("```", i)
            if (fenceStart == -1) {
                out.append(rawTrimmed, i, n)
                break
            }
            if (fenceStart > i) {
                out.append(rawTrimmed, i, fenceStart)
            }
            hasFenced = true
            val fenceClose = rawTrimmed.indexOf("```", fenceStart + 3)
            if (fenceClose != -1) {
                val block = rawTrimmed.substring(fenceStart, fenceClose + 3)
                payloadParts.add(block)
                payloadCp += cpLen(block)
                if (out.isNotEmpty() && out[out.length - 1] != '\n') {
                    out.append('\n')
                }
                i = fenceClose + 3
            } else {
                val block = rawTrimmed.substring(fenceStart, n)
                payloadParts.add(block)
                payloadCp += cpLen(block)
                break
            }
        }

        return StageResult(
            remaining = FeatureExtractor.trimPortable(out.toString()),
            matched = hasFenced,
            payloadCpCount = payloadCp,
        )
    }

    private fun extractLongQuotedBlocks(
        text: String,
        payloadParts: MutableList<String>,
        minQuotedChars: Int,
    ): StageResult {
        if (text.isEmpty()) {
            return StageResult(remaining = "", matched = false, payloadCpCount = 0)
        }
        val n = text.length
        val out = StringBuilder(n)
        var hasQuoted = false
        var payloadCp = 0
        var i = 0

        while (i < n) {
            val ch = text[i]
            if (ch == '"') {
                val closeIdx = text.indexOf('"', i + 1)
                if (closeIdx == -1) {
                    out.append(text, i, n)
                    break
                }
                val innerLen = text.codePointCount(i + 1, closeIdx)
                if (innerLen >= minQuotedChars) {
                    val block = text.substring(i, closeIdx + 1)
                    payloadParts.add(block)
                    payloadCp += cpLen(block)
                    hasQuoted = true
                    if (out.isNotEmpty() && !FeatureExtractor.isPortableWhitespace(out[out.length - 1])) {
                        out.append(' ')
                    }
                } else {
                    out.append(text, i, closeIdx + 1)
                }
                i = closeIdx + 1
            } else if (ch == '\u201c') {
                var j = i + 1
                while (j < n && text[j] != '\u201d' && text[j] != '\u201c') {
                    j++
                }
                if (j < n && text[j] == '\u201d') {
                    val innerLen = text.codePointCount(i + 1, j)
                    if (innerLen >= minQuotedChars) {
                        val block = text.substring(i, j + 1)
                        payloadParts.add(block)
                        payloadCp += cpLen(block)
                        hasQuoted = true
                        if (out.isNotEmpty() && !FeatureExtractor.isPortableWhitespace(out[out.length - 1])) {
                            out.append(' ')
                        }
                    } else {
                        out.append(text, i, j + 1)
                    }
                    i = j + 1
                } else if (j < n && text[j] == '\u201c') {
                    out.append(text, i, j)
                    i = j
                } else {
                    out.append(text, i, n)
                    break
                }
            } else {
                out.append(ch)
                i++
            }
        }

        return StageResult(
            remaining = FeatureExtractor.trimPortable(out.toString()),
            matched = hasQuoted,
            payloadCpCount = payloadCp,
        )
    }

    private fun extractMultilinePayload(
        text: String,
        payloadParts: MutableList<String>,
        maxPrefixChars: Int,
        minPayloadChars: Int,
    ): StageResult {
        if (text.isEmpty() || text.indexOf('\n') == -1) {
            return StageResult(remaining = text, matched = false, payloadCpCount = 0)
        }
        val lines = text.split('\n')
        if (lines.size < 2) {
            return StageResult(remaining = text, matched = false, payloadCpCount = 0)
        }

        // Candidate A: short instruction line ending with ':' (not '://') followed by newline + payload
        val firstLine = FeatureExtractor.trimPortable(lines[0])
        if (firstLine.isNotEmpty() &&
            cpLen(firstLine) <= maxPrefixChars &&
            firstLine.endsWith(":") &&
            !firstLine.endsWith("://")
        ) {
            val tailA = FeatureExtractor.trimPortable(lines.subList(1, lines.size).joinToString("\n"))
            val tailACp = cpLen(tailA)
            if (tailACp >= minPayloadChars && !looksLikeQuestionList(tailA)) {
                payloadParts.add(tailA)
                return StageResult(remaining = firstLine, matched = true, payloadCpCount = tailACp)
            }
        }

        // Candidate B: short instruction prefix followed by a blank line and a long declarative payload
        var blankIdx = -1
        for (idx in 1 until lines.size - 1) {
            if (FeatureExtractor.trimPortable(lines[idx]).isEmpty()) {
                blankIdx = idx
                break
            }
        }
        if (blankIdx != -1) {
            val prefixB = FeatureExtractor.trimPortable(lines.subList(0, blankIdx).joinToString("\n"))
            val tailB = FeatureExtractor.trimPortable(lines.subList(blankIdx + 1, lines.size).joinToString("\n"))
            val tailBCp = cpLen(tailB)
            if (prefixB.isNotEmpty() &&
                cpLen(prefixB) <= maxPrefixChars &&
                tailBCp >= minPayloadChars &&
                !looksLikeQuestionList(tailB)
            ) {
                payloadParts.add(tailB)
                return StageResult(remaining = prefixB, matched = true, payloadCpCount = tailBCp)
            }
        }

        // Candidate C: short single-line question ending with '?' followed by a long declarative
        // pasted block (>= max(minPayloadChars, 80) code points) containing zero '?' characters.
        // Multi-line questions (which contain '?' in the tail) are never stripped.
        if (firstLine.isNotEmpty() && cpLen(firstLine) <= maxPrefixChars && firstLine.endsWith("?")) {
            val tailC = FeatureExtractor.trimPortable(lines.subList(1, lines.size).joinToString("\n"))
            val tailCCp = cpLen(tailC)
            val minQuestionPayload = maxOf(minPayloadChars, 80)
            if (tailCCp >= minQuestionPayload && tailC.indexOf('?') == -1) {
                payloadParts.add(tailC)
                return StageResult(remaining = firstLine, matched = true, payloadCpCount = tailCCp)
            }
        }

        return StageResult(remaining = text, matched = false, payloadCpCount = 0)
    }

    fun split(
        text: String,
        minQuotedChars: Int = MIN_QUOTED_BLOCK_CHARS,
        maxPrefixChars: Int = MAX_MULTILINE_PREFIX_CHARS,
        minPayloadChars: Int = MIN_MULTILINE_PAYLOAD_CHARS,
    ): PayloadSplitResult {
        if (text.isEmpty()) {
            return PayloadSplitResult(
                instructionText = "",
                payloadText = "",
                hasFencedCode = false,
                hasQuotedBlock = false,
                hasPastedMultilinePayload = false,
                payloadCharRatio = 0.0,
            )
        }

        val working = text.replace("\r\n", "\n").replace("\r", "\n")
        val rawTrimmed = FeatureExtractor.trimPortable(working)
        if (rawTrimmed.isEmpty()) {
            return PayloadSplitResult(
                instructionText = "",
                payloadText = "",
                hasFencedCode = false,
                hasQuotedBlock = false,
                hasPastedMultilinePayload = false,
                payloadCharRatio = 0.0,
            )
        }

        val fullCpLen = cpLen(rawTrimmed)
        val payloadParts = ArrayList<String>()

        val stage1 = extractFencedBlocks(rawTrimmed, payloadParts)
        val stage2 = extractLongQuotedBlocks(stage1.remaining, payloadParts, minQuotedChars)
        val stage3 = if (stage1.matched) {
            StageResult(remaining = stage2.remaining, matched = false, payloadCpCount = 0)
        } else {
            extractMultilinePayload(
                text = stage2.remaining,
                payloadParts = payloadParts,
                maxPrefixChars = maxPrefixChars,
                minPayloadChars = minPayloadChars,
            )
        }

        val payloadCpTotal = stage1.payloadCpCount + stage2.payloadCpCount + stage3.payloadCpCount
        val payloadCharRatio = (payloadCpTotal.toDouble() / fullCpLen.toDouble()).coerceIn(0.0, 1.0)
        val payloadText = payloadParts.joinToString("\n\n")
        val instructionText = if (stage3.remaining.isNotEmpty()) {
            stage3.remaining
        } else {
            FeatureExtractor.normalizeText(rawTrimmed)
        }

        return PayloadSplitResult(
            instructionText = instructionText,
            payloadText = payloadText,
            hasFencedCode = stage1.matched,
            hasQuotedBlock = stage2.matched,
            hasPastedMultilinePayload = stage3.matched,
            payloadCharRatio = payloadCharRatio,
        )
    }
}
