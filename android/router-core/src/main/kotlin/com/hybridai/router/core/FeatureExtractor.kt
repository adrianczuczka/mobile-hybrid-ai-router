package com.hybridai.router.core

import java.text.Normalizer
import java.util.Locale
import java.util.regex.Pattern
import kotlin.math.ceil
import kotlin.math.ln

object FeatureExtractor {

    const val WORD_TOKEN_REGEX: String = "[a-z0-9]+(?:'[a-z0-9]+)?"

    private val WORD_TOKEN_PATTERN: Pattern = Pattern.compile(WORD_TOKEN_REGEX, 0)
    private val SENTENCE_SPLIT_PATTERN: Pattern = Pattern.compile("[.!?]+|\\r?\\n+", 0)
    private val LIST_ITEM_PATTERN: Pattern = Pattern.compile("^[ \\t]*(?:[-*\\u2022]|[0-9]+[.)]) ", 0)
    private val URL_PATTERN: Pattern = Pattern.compile("https?://", 0)
    private val RECENT_YEAR_PATTERN: Pattern = Pattern.compile("(?<![a-z0-9])202[4-9](?![a-z0-9])", 0)

    val DENSE_FEATURE_NAMES: List<String> = listOf(
        "char_len_log1p",
        "word_count_log1p",
        "sentence_count",
        "avg_word_len",
        "question_mark_count",
        "has_multiple_questions",
        "newline_count",
        "list_item_count",
        "code_markup_ratio",
        "embedded_block_indicator",
        "url_count",
        "digit_ratio",
        "recent_year_count",
        "temporal_recency_cue_count",
        "comparative_research_cue_count",
        "citation_web_cue_count",
        "local_transform_prefix",
        "estimated_tokens_ratio",
    )

    val TEMPORAL_RECENCY_CUES: List<String> = listOf(
        "latest",
        "today",
        "currently",
        "recent",
        "recently",
        "this week",
        "this month",
        "this year",
        "right now",
        "breaking",
        "news",
        "price of",
        "stock price",
        "weather",
        "score",
        "release notes",
        "version",
        "up to date",
        "current",
    )

    val COMPARATIVE_RESEARCH_CUES: List<String> = listOf(
        "compare",
        "comparison",
        "versus",
        "vs",
        "trade-off",
        "tradeoff",
        "tradeoffs",
        "pros and cons",
        "benchmark",
        "benchmarks",
        "deep dive",
        "analyze",
        "analysis",
        "evaluate",
        "architecture",
        "survey",
        "report",
    )

    val CITATION_WEB_CUES: List<String> = listOf(
        "cite",
        "citation",
        "citations",
        "sources",
        "with links",
        "search the web",
        "look up",
        "find online",
        "verify online",
        "references",
    )

    val LOCAL_TRANSFORM_PREFIXES: List<String> = listOf(
        "summarize",
        "rewrite",
        "rephrase",
        "paraphrase",
        "proofread",
        "fix grammar",
        "classify",
        "categorize",
        "extract",
        "translate",
        "shorten",
        "make concise",
        "convert to",
        "format as",
        "bullet points",
        "tl;dr",
        "tldr",
        "draft an email",
        "polish",
    )

    val DEFAULT_CUE_LISTS: Map<String, List<String>> = mapOf(
        "temporal_recency" to TEMPORAL_RECENCY_CUES,
        "comparative_research" to COMPARATIVE_RESEARCH_CUES,
        "citation_web" to CITATION_WEB_CUES,
        "local_transform_prefix" to LOCAL_TRANSFORM_PREFIXES,
    )

    val DEFAULT_CUE_MATCHERS: CompiledCueMatchers = CompiledCueMatchers(DEFAULT_CUE_LISTS)

    /**
     * Exact 25-character portable Unicode whitespace set shared with Python `router_core.features`.
     * Zero-width characters (`\u200b`, `\ufeff`, `\u180e`) are intentionally excluded.
     */
    fun isPortableWhitespace(ch: Char): Boolean = when (ch) {
        ' ', '\t', '\n', '\r', '\u000b', '\u000c', '\u0085', '\u00a0', '\u1680',
        '\u2000', '\u2001', '\u2002', '\u2003', '\u2004', '\u2005', '\u2006',
        '\u2007', '\u2008', '\u2009', '\u200a', '\u2028', '\u2029', '\u202f',
        '\u205f', '\u3000',
        -> true
        else -> false
    }

    private fun isCodeMarkupChar(ch: Char): Boolean = when (ch) {
        '`', '{', '}', '[', ']', '<', '>', ';', '=', '/', '\\' -> true
        else -> false
    }

    /**
     * O(N) two-pointer trim using the exact 25-character portable whitespace set.
     * Never uses trailing-whitespace regexes.
     */
    fun trimPortable(text: String): String {
        val len = text.length
        if (len == 0) return ""
        var start = 0
        while (start < len && isPortableWhitespace(text[start])) {
            start++
        }
        if (start == len) return ""
        var end = len
        while (end > start && isPortableWhitespace(text[end - 1])) {
            end--
        }
        return if (start == 0 && end == len) text else text.substring(start, end)
    }

    /**
     * Canonical 4-step normalization: NFKC -> Locale.ROOT lowercase -> collapse portable WS -> strip ASCII space.
     */
    fun normalizeText(text: String): String {
        if (text.isEmpty()) return ""
        val nfkc = Normalizer.normalize(text, Normalizer.Form.NFKC)
        val lowered = nfkc.lowercase(Locale.ROOT)
        val len = lowered.length
        val sb = StringBuilder(len)
        var inWs = false
        for (i in 0 until len) {
            val ch = lowered[i]
            if (isPortableWhitespace(ch)) {
                if (!inWs && sb.isNotEmpty()) {
                    sb.append(' ')
                    inWs = true
                }
            } else {
                sb.append(ch)
                inWs = false
            }
        }
        if (sb.isNotEmpty() && sb[sb.length - 1] == ' ') {
            sb.setLength(sb.length - 1)
        }
        return sb.toString()
    }

    fun tokenizeWords(normalized: String): List<String> {
        if (normalized.isEmpty()) return emptyList()
        val matcher = WORD_TOKEN_PATTERN.matcher(normalized)
        val out = ArrayList<String>()
        while (matcher.find()) {
            out.add(matcher.group())
        }
        return out
    }

    fun extractWordNgrams(words: List<String>): List<String> {
        if (words.isEmpty()) return emptyList()
        val out = ArrayList<String>(words.size * 2)
        for (w in words) {
            out.add("w:$w")
        }
        for (i in 0 until words.size - 1) {
            out.add("w:${words[i]} ${words[i + 1]}")
        }
        return out
    }

    /**
     * Word-boundary 3-4 character n-grams over Unicode code points (`char_wb_per_whitespace_token_codepoints`).
     */
    fun extractCharWbNgrams(normalized: String): List<String> {
        if (normalized.isEmpty()) return emptyList()
        val grams = ArrayList<String>()
        for (token in normalized.split(' ')) {
            if (token.isEmpty()) continue
            val padded = " $token "
            val cps = padded.codePoints().toArray()
            val len = cps.size
            if (len >= 3) {
                for (i in 0 until len - 2) {
                    grams.add("c:" + String(cps, i, 3))
                }
            }
            if (len >= 4) {
                for (i in 0 until len - 3) {
                    grams.add("c:" + String(cps, i, 4))
                }
            }
        }
        return grams
    }

    fun extractTfidfTerms(normalized: String): List<String> {
        if (normalized.isEmpty()) return emptyList()
        val words = tokenizeWords(normalized)
        val terms = ArrayList<String>(words.size * 2 + normalized.length)
        terms.addAll(extractWordNgrams(words))
        terms.addAll(extractCharWbNgrams(normalized))
        return terms
    }

    fun estimateTokens(text: String, charsPerToken: Double = 4.0): Int {
        if (!charsPerToken.isFinite() || charsPerToken <= 0.0) {
            throw IllegalArgumentException("charsPerToken must be finite and > 0, got $charsPerToken")
        }
        val rawTrimmed = trimPortable(text)
        val rawLen = rawTrimmed.codePointCount(0, rawTrimmed.length)
        if (rawLen == 0) return 0
        if (charsPerToken == 4.0) return (rawLen + 3) / 4
        return ceil(rawLen.toDouble() / charsPerToken).toInt()
    }

    fun compileCuePatterns(phrases: List<String>): List<Pair<String, Pattern>> =
        phrases.map { phrase ->
            phrase to Pattern.compile("(?<![a-z0-9])" + Pattern.quote(phrase) + "(?![a-z0-9])", 0)
        }

    fun compilePrefixPattern(prefixes: List<String>): Pattern {
        val ordered = prefixes.sortedByDescending { it.length }
        val body = ordered.joinToString("|") { Pattern.quote(it) }
        return Pattern.compile("^(?:$body)(?![a-z0-9])", 0)
    }

    class CompiledCueMatchers(cueLists: Map<String, List<String>>) {
        val temporalRecency: List<Pair<String, Pattern>> =
            compileCuePatterns(cueLists.getValue("temporal_recency"))
        val comparativeResearch: List<Pair<String, Pattern>> =
            compileCuePatterns(cueLists.getValue("comparative_research"))
        val citationWeb: List<Pair<String, Pattern>> =
            compileCuePatterns(cueLists.getValue("citation_web"))
        val localTransformPrefix: Pattern =
            compilePrefixPattern(cueLists.getValue("local_transform_prefix"))
    }

    /**
     * Strictly linear-time O(N) code-point-exact equivalent of Python `_has_embedded_block`.
     * Immune to ReDoS on repeated ASCII or curly quotes.
     */
    internal fun hasEmbeddedBlock(rawTrimmed: String): Boolean {
        if (rawTrimmed.isEmpty()) return false
        if (rawTrimmed.contains("```")) return true

        val len = rawTrimmed.length
        var searchPos = 0
        while (true) {
            val idx = rawTrimmed.indexOf(':', searchPos)
            if (idx == -1) break
            val isUrlScheme = idx + 2 < len && rawTrimmed[idx + 1] == '/' && rawTrimmed[idx + 2] == '/'
            if (!isUrlScheme && (len - idx - 1) >= 60 &&
                rawTrimmed.codePointCount(idx + 1, len) >= 60
            ) {
                return true
            }
            searchPos = idx + 1
        }

        // Exact O(N) code-point equivalent of r'"[^"]{40,}"|\u201c[^\u201c\u201d]{40,}\u201d'
        var lastAsciiQuoteCp = -1
        var lastLeftCurlyCp = -1
        var cpIdx = 0
        var i = 0
        while (i < len) {
            val cp = rawTrimmed.codePointAt(i)
            when (cp) {
                '"'.code -> {
                    if (lastAsciiQuoteCp != -1 && (cpIdx - lastAsciiQuoteCp - 1) >= 40) {
                        return true
                    }
                    lastAsciiQuoteCp = cpIdx
                }
                0x201C -> {
                    lastLeftCurlyCp = cpIdx
                }
                0x201D -> {
                    if (lastLeftCurlyCp != -1 && (cpIdx - lastLeftCurlyCp - 1) >= 40) {
                        return true
                    }
                    lastLeftCurlyCp = -1
                }
            }
            i += Character.charCount(cp)
            cpIdx++
        }
        return false
    }

    private fun countCueMatches(normalized: String, patterns: List<Pair<String, Pattern>>): Double {
        if (normalized.isEmpty()) return 0.0
        var total = 0
        for ((phrase, pat) in patterns) {
            if (normalized.contains(phrase)) {
                val matcher = pat.matcher(normalized)
                while (matcher.find()) {
                    total++
                }
            }
        }
        return total.toDouble()
    }

    fun extractDenseFeatures(
        rawText: String,
        normalized: String? = null,
        wordTokens: List<String>? = null,
        cueMatchers: CompiledCueMatchers = DEFAULT_CUE_MATCHERS,
    ): DoubleArray {
        val rawTrimmed = trimPortable(rawText)
        val rawTrimmedCpLen = rawTrimmed.codePointCount(0, rawTrimmed.length)
        val norm = normalized ?: normalizeText(rawText)
        val words = wordTokens ?: tokenizeWords(norm)
        val numWords = words.size

        // 0. char_len_log1p
        val charLenLog1p = Math.log1p(rawTrimmedCpLen.toDouble())

        // 1. word_count_log1p
        val wordCountLog1p = Math.log1p(numWords.toDouble())

        // 2. sentence_count
        val sentenceCount = if (rawTrimmedCpLen == 0) {
            0.0
        } else {
            var nonEmptySegs = 0
            for (seg in SENTENCE_SPLIT_PATTERN.split(rawTrimmed, -1)) {
                if (trimPortable(seg).isNotEmpty()) {
                    nonEmptySegs++
                }
            }
            maxOf(1, nonEmptySegs).toDouble()
        }

        // 3. avg_word_len (word tokens are strictly ASCII [a-z0-9'])
        val avgWordLen = if (numWords > 0) {
            var totalWordChars = 0
            for (w in words) totalWordChars += w.length
            totalWordChars.toDouble() / numWords.toDouble()
        } else {
            0.0
        }

        // 4, 8, 11 single scan over rawTrimmed
        var qMarks = 0
        var codeMarkupCount = 0
        var asciiDigitCount = 0
        for (i in 0 until rawTrimmed.length) {
            val ch = rawTrimmed[i]
            if (ch == '?') qMarks++
            if (isCodeMarkupChar(ch)) codeMarkupCount++
            if (ch in '0'..'9') asciiDigitCount++
        }
        val questionMarkCount = qMarks.toDouble()
        val hasMultipleQuestions = if (questionMarkCount >= 2.0) 1.0 else 0.0

        // 6. newline_count & 7. list_item_count (strictly on rawText, NOT rawTrimmed)
        var newlineCountInt = 0
        for (i in 0 until rawText.length) {
            if (rawText[i] == '\n') newlineCountInt++
        }
        val newlineCount = newlineCountInt.toDouble()

        val listItemCount = if (rawText.isEmpty()) {
            0.0
        } else {
            var count = 0
            var lineStart = 0
            val n = rawText.length
            while (lineStart <= n) {
                val nl = rawText.indexOf('\n', lineStart)
                val lineEnd = if (nl == -1) n else nl
                val line = rawText.substring(lineStart, lineEnd)
                if (LIST_ITEM_PATTERN.matcher(line).lookingAt()) {
                    count++
                }
                if (nl == -1) break
                lineStart = nl + 1
            }
            count.toDouble()
        }

        val denom = maxOf(1, rawTrimmedCpLen).toDouble()

        // 8. code_markup_ratio
        val codeMarkupRatio = codeMarkupCount.toDouble() / denom

        // 9. embedded_block_indicator
        val embeddedBlockIndicator = if (hasEmbeddedBlock(rawTrimmed)) 1.0 else 0.0

        // 10. url_count
        val urlCount = if (norm.contains("://")) {
            var c = 0
            val m = URL_PATTERN.matcher(norm)
            while (m.find()) c++
            c.toDouble()
        } else {
            0.0
        }

        // 11. digit_ratio
        val digitRatio = asciiDigitCount.toDouble() / denom

        // 12. recent_year_count
        val recentYearCount = if (norm.contains("202")) {
            var c = 0
            val m = RECENT_YEAR_PATTERN.matcher(norm)
            while (m.find()) c++
            c.toDouble()
        } else {
            0.0
        }

        // 13-15. cue counts
        val temporalRecencyCueCount = countCueMatches(norm, cueMatchers.temporalRecency)
        val comparativeResearchCueCount = countCueMatches(norm, cueMatchers.comparativeResearch)
        val citationWebCueCount = countCueMatches(norm, cueMatchers.citationWeb)

        // 16. local_transform_prefix
        val localTransformPrefix =
            if (norm.isNotEmpty() && cueMatchers.localTransformPrefix.matcher(norm).lookingAt()) 1.0 else 0.0

        // 17. estimated_tokens_ratio
        val estimatedTokensRatio = minOf(4.0, (rawTrimmedCpLen.toDouble() / 4.0) / 768.0)

        return doubleArrayOf(
            charLenLog1p,
            wordCountLog1p,
            sentenceCount,
            avgWordLen,
            questionMarkCount,
            hasMultipleQuestions,
            newlineCount,
            listItemCount,
            codeMarkupRatio,
            embeddedBlockIndicator,
            urlCount,
            digitRatio,
            recentYearCount,
            temporalRecencyCueCount,
            comparativeResearchCueCount,
            citationWebCueCount,
            localTransformPrefix,
            estimatedTokensRatio,
        )
    }

    internal val LOG_4: Double = ln(4.0)
}
