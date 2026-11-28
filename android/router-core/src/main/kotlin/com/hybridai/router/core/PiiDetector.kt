package com.hybridai.router.core

import java.util.Locale
import java.util.regex.Pattern

class PiiDetector(val artifact: PiiRulesArtifact) {

    private class CompiledRule(
        val spec: PiiRuleSpec,
        val pattern: Pattern,
    )

    private class CandidateSpan(
        val startUtf16: Int,
        val endUtf16: Int,
        val cpLength: Int,
        val rawValue: String,
        val category: PiiCategory,
        val riskTier: PiiRiskTier,
        val priority: Int,
        val ruleId: String,
    )

    private val compiledRules: List<CompiledRule> = artifact.rules.map { rule ->
        val flags = ModelLoader.compilePiiRegexFlags(artifact.asciiOnly, rule.ignoreCase)
        CompiledRule(
            spec = rule,
            pattern = Pattern.compile(rule.pattern, flags),
        )
    }

    private fun passesValidator(rule: PiiRuleSpec, rawValue: String): Boolean {
        if (rule.category == PiiCategory.EMAIL && !validateEmailExtra(rawValue)) {
            return false
        }
        return when (rule.validator) {
            null -> true
            "luhn" -> validateLuhn(rawValue)
            "iban_mod97" -> validateIbanMod97(rawValue, artifact.ibanCountryLengths)
            "aba_mod10" -> validateAbaMod10(rawValue)
            "ssn_ssa_valid" -> validateSsnSsa(rawValue)
            "ipv4_valid" -> validateIpv4(rawValue)
            "ipv6_valid" -> validateIpv6(rawValue)
            "phone_valid" -> validatePhone(rawValue)
            else -> false
        }
    }

    fun scan(text: String): PiiScanResult {
        if (text.isEmpty()) return PiiScanResult.empty("")

        // 1. Find existing placeholders for idempotency and collision-free counter seeding
        val protectedStarts = ArrayList<Int>()
        val protectedEnds = ArrayList<Int>()
        val existingMaxIndices = HashMap<PiiCategory, Int>()
        val phMatcher = EXISTING_PLACEHOLDER_PATTERN.matcher(text)
        while (phMatcher.find()) {
            protectedStarts.add(phMatcher.start())
            protectedEnds.add(phMatcher.end())
            val cat = PiiCategory.fromWireValueOrNull(phMatcher.group(1))
            if (cat != null) {
                val idx = phMatcher.group(2).toInt()
                val prev = existingMaxIndices[cat] ?: 0
                if (idx > prev) existingMaxIndices[cat] = idx
            }
        }

        val candidates = ArrayList<CandidateSpan>()
        val textLen = text.length

        for (compiled in compiledRules) {
            val spec = compiled.spec
            val group = spec.matchGroup
            if (spec.validator == "iban_mod97") {
                var pos = 0
                val matcher = compiled.pattern.matcher(text)
                while (pos < textLen && matcher.find(pos)) {
                    val start = matcher.start(group)
                    val matchEnd = matcher.end(group)
                    if (start < 0 || matchEnd <= start) {
                        pos = maxOf(pos + 1, matchEnd)
                        continue
                    }
                    val rawMatch = matcher.group(group)
                    val resolved = resolveIbanCandidate(rawMatch, artifact.ibanCountryLengths)
                    if (resolved != null) {
                        val end = start + resolved.length
                        if (!overlapsProtected(start, end, protectedStarts, protectedEnds)) {
                            candidates.add(
                                CandidateSpan(
                                    startUtf16 = start,
                                    endUtf16 = end,
                                    cpLength = text.codePointCount(start, end),
                                    rawValue = resolved,
                                    category = spec.category,
                                    riskTier = spec.riskTier,
                                    priority = spec.priority,
                                    ruleId = spec.id,
                                ),
                            )
                        }
                        pos = end
                    } else if (rawMatch.contains(' ') && !rawMatch.contains('-')) {
                        pos = start + 4
                    } else {
                        pos = matchEnd
                    }
                }
                continue
            }

            val matcher = compiled.pattern.matcher(text)
            while (matcher.find()) {
                val start = matcher.start(group)
                val end = matcher.end(group)
                if (start < 0 || end <= start) continue
                if (overlapsProtected(start, end, protectedStarts, protectedEnds)) continue
                val rawValue = matcher.group(group)
                if (!passesValidator(spec, rawValue)) continue
                candidates.add(
                    CandidateSpan(
                        startUtf16 = start,
                        endUtf16 = end,
                        cpLength = text.codePointCount(start, end),
                        rawValue = rawValue,
                        category = spec.category,
                        riskTier = spec.riskTier,
                        priority = spec.priority,
                        ruleId = spec.id,
                    ),
                )
            }
        }

        if (candidates.isEmpty()) return PiiScanResult.empty(text)

        // 2. Deterministic overlap resolution: longest code-point span -> highest priority -> leftmost start -> rule_id
        candidates.sortWith(
            compareBy<CandidateSpan>(
                { -it.cpLength },
                { -it.priority },
                { it.startUtf16 },
                { it.ruleId },
            ),
        )

        val occupied = BooleanArray(textLen)
        val accepted = ArrayList<CandidateSpan>()
        for (cand in candidates) {
            var conflict = false
            for (i in cand.startUtf16 until cand.endUtf16) {
                if (occupied[i]) {
                    conflict = true
                    break
                }
            }
            if (conflict) continue
            for (i in cand.startUtf16 until cand.endUtf16) {
                occupied[i] = true
            }
            accepted.add(cand)
        }

        // 3. Left-to-right ordering, O(N) running code-point offsets, deduplicated indexed redaction
        accepted.sortBy { it.startUtf16 }

        val categoryCounters = HashMap<PiiCategory, Int>(existingMaxIndices)
        val valueToPlaceholder = HashMap<Pair<PiiCategory, String>, String>()
        val redactionMap = LinkedHashMap<String, String>()
        val spans = ArrayList<PiiSpan>(accepted.size)
        val categoriesOrder = ArrayList<PiiCategory>()
        val seenCategories = HashSet<PiiCategory>()
        var hasHighRisk = false
        var hasMediumRisk = false

        val sb = StringBuilder(textLen + accepted.size * 16)
        var cursorUtf16 = 0
        var prevUtf16 = 0
        var prevCp = 0

        for (cand in accepted) {
            prevCp += text.codePointCount(prevUtf16, cand.startUtf16)
            val startCp = prevCp
            val endCp = startCp + cand.cpLength
            prevUtf16 = cand.endUtf16
            prevCp = endCp

            val dedupKey = cand.category to cand.rawValue
            var placeholder = valueToPlaceholder[dedupKey]
            if (placeholder == null) {
                val nextIdx = (categoryCounters[cand.category] ?: 0) + 1
                categoryCounters[cand.category] = nextIdx
                placeholder = artifact.placeholderTemplate
                    .replace("{category}", cand.category.wireValue)
                    .replace("{index}", nextIdx.toString())
                valueToPlaceholder[dedupKey] = placeholder
                redactionMap[placeholder] = cand.rawValue
            }

            spans.add(
                PiiSpan(
                    category = cand.category,
                    riskTier = cand.riskTier,
                    start = startCp,
                    end = endCp,
                    placeholder = placeholder,
                    ruleId = cand.ruleId,
                ),
            )
            if (seenCategories.add(cand.category)) {
                categoriesOrder.add(cand.category)
            }
            if (cand.riskTier == PiiRiskTier.HIGH) {
                hasHighRisk = true
            } else {
                hasMediumRisk = true
            }

            sb.append(text, cursorUtf16, cand.startUtf16)
            sb.append(placeholder)
            cursorUtf16 = cand.endUtf16
        }

        sb.append(text, cursorUtf16, textLen)

        return PiiScanResult(
            hasPii = true,
            hasHighRisk = hasHighRisk,
            hasMediumRisk = hasMediumRisk,
            categoriesDetected = categoriesOrder,
            spans = spans,
            redactedPrompt = sb.toString(),
            redactionMap = redactionMap,
        )
    }

    companion object {
        private val EXISTING_PLACEHOLDER_PATTERN: Pattern =
            Pattern.compile("\\[REDACTED_([A-Z_]+)_([0-9]{1,9})\\]", 0)

        private fun isAsciiDigit(ch: Char): Boolean = ch in '0'..'9'

        private fun isAsciiHex(ch: Char): Boolean =
            ch in '0'..'9' || ch in 'a'..'f' || ch in 'A'..'F'

        /**
         * Exact equivalent of Python `bisect.bisect_right(sortedEnds, start)` over disjoint sorted spans.
         */
        internal fun overlapsProtected(
            start: Int,
            end: Int,
            protectedStarts: List<Int>,
            protectedEnds: List<Int>,
        ): Boolean {
            if (protectedStarts.isEmpty()) return false
            var lo = 0
            var hi = protectedEnds.size
            while (lo < hi) {
                val mid = (lo + hi) ushr 1
                if (protectedEnds[mid] <= start) {
                    lo = mid + 1
                } else {
                    hi = mid
                }
            }
            return lo < protectedStarts.size && protectedStarts[lo] < end
        }

        private fun matchesKnownCardIin(digits: String): Boolean {
            val n = digits.length
            if (digits[0] == '4') {
                return n == 13 || n == 16 || n == 19
            }
            val p2 = (digits[0] - '0') * 10 + (digits[1] - '0')
            val p3 = p2 * 10 + (digits[2] - '0')
            val p4 = p3 * 10 + (digits[3] - '0')
            if (p2 in 51..55 || p4 in 2221..2720) return n == 16
            if (p2 == 34 || p2 == 37) return n == 15
            if (digits.startsWith("6011") || p2 == 65 || p3 in 644..649) return n in 16..19
            if (p3 in 300..305 || p2 == 36 || p2 == 38 || p2 == 39) return n in 14..16
            if (p4 in 3528..3589) return n in 16..19
            if (p2 == 62) return n in 16..19
            if (p2 == 50 || p2 == 56 || p2 == 57 || p2 == 58 || p2 == 63 || p2 == 67) return n in 13..19
            return false
        }

        fun validateLuhn(raw: String): Boolean {
            val sb = StringBuilder(raw.length)
            for (i in 0 until raw.length) {
                val ch = raw[i]
                if (ch != ' ' && ch != '-') {
                    if (!isAsciiDigit(ch)) return false
                    sb.append(ch)
                }
            }
            val digits = sb.toString()
            if (digits.length !in 13..19) return false
            val first = digits[0]
            var hasDistinct = false
            for (i in 1 until digits.length) {
                if (digits[i] != first) {
                    hasDistinct = true
                    break
                }
            }
            if (!hasDistinct) return false
            if (!matchesKnownCardIin(digits)) return false

            var total = 0
            var doubleDigit = false
            for (i in digits.length - 1 downTo 0) {
                var d = digits[i] - '0'
                if (doubleDigit) {
                    d *= 2
                    if (d > 9) d -= 9
                }
                total += d
                doubleDigit = !doubleDigit
            }
            return (total % 10) == 0
        }

        fun validateIbanMod97(raw: String, countryLengths: Map<String, Int>): Boolean {
            val sb = StringBuilder(raw.length)
            for (i in 0 until raw.length) {
                val ch = raw[i]
                if (ch != ' ' && ch != '-') sb.append(ch)
            }
            val s = sb.toString().uppercase(Locale.ROOT)
            if (s.length < 15) return false
            val country = s.substring(0, 2)
            val expectedLen = countryLengths[country] ?: return false
            if (s.length != expectedLen) return false
            if (!isAsciiDigit(s[2]) || !isAsciiDigit(s[3])) return false
            for (i in 4 until s.length) {
                val ch = s[i]
                if (!isAsciiDigit(ch) && ch !in 'A'..'Z') return false
            }

            val rearranged = s.substring(4) + s.substring(0, 4)
            var rem = 0
            for (i in 0 until rearranged.length) {
                val ch = rearranged[i]
                rem = if (isAsciiDigit(ch)) {
                    (rem * 10 + (ch - '0')) % 97
                } else {
                    (rem * 100 + (ch.code - 55)) % 97
                }
            }
            return rem == 1
        }

        fun resolveIbanCandidate(raw: String, countryLengths: Map<String, Int>): String? {
            if (raw.length < 15) return null
            val country = raw.substring(0, 2).uppercase(Locale.ROOT)
            val expectedLen = countryLengths[country] ?: return null

            var spaceCount = 0
            var hyphenCount = 0
            for (i in 0 until raw.length) {
                when (raw[i]) {
                    ' ' -> spaceCount++
                    '-' -> hyphenCount++
                }
            }
            val strippedLen = raw.length - spaceCount - hyphenCount
            if (strippedLen == expectedLen) {
                return if (validateIbanMod97(raw, countryLengths)) raw else null
            }
            if (strippedLen < expectedLen || hyphenCount > 0 || spaceCount == 0) {
                return null
            }

            var accStripped = 0
            var prefixEnd = 0
            val tokens = raw.split(' ')
            for (idx in tokens.indices) {
                if (idx > 0) prefixEnd += 1
                val tokenLen = tokens[idx].length
                accStripped += tokenLen
                prefixEnd += tokenLen
                if (accStripped == expectedLen) {
                    val candidate = raw.substring(0, prefixEnd)
                    return if (validateIbanMod97(candidate, countryLengths)) candidate else null
                }
                if (accStripped > expectedLen) {
                    return null
                }
            }
            return null
        }

        fun validateAbaMod10(raw: String): Boolean {
            if (raw.length != 9) return false
            for (i in 0 until 9) {
                if (!isAsciiDigit(raw[i])) return false
            }
            val first = raw[0]
            var hasDistinct = false
            for (i in 1 until 9) {
                if (raw[i] != first) {
                    hasDistinct = true
                    break
                }
            }
            if (!hasDistinct) return false

            val prefix = (raw[0] - '0') * 10 + (raw[1] - '0')
            val validPrefix = (prefix in 0..12) || (prefix in 21..32) || (prefix in 61..72) || (prefix == 80)
            if (!validPrefix) return false

            val d0 = raw[0] - '0'
            val d1 = raw[1] - '0'
            val d2 = raw[2] - '0'
            val d3 = raw[3] - '0'
            val d4 = raw[4] - '0'
            val d5 = raw[5] - '0'
            val d6 = raw[6] - '0'
            val d7 = raw[7] - '0'
            val d8 = raw[8] - '0'
            val checksum = 3 * (d0 + d3 + d6) + 7 * (d1 + d4 + d7) + (d2 + d5 + d8)
            return (checksum % 10) == 0
        }

        fun validateSsnSsa(raw: String): Boolean {
            val sb = StringBuilder(9)
            for (i in 0 until raw.length) {
                val ch = raw[i]
                if (ch != '-' && ch != ' ') {
                    if (!isAsciiDigit(ch)) return false
                    sb.append(ch)
                }
            }
            if (sb.length != 9) return false
            val area = sb.substring(0, 3).toInt()
            val group = sb.substring(3, 5).toInt()
            val serial = sb.substring(5, 9).toInt()
            if (area == 0 || area == 666 || area in 900..999) return false
            return group != 0 && serial != 0
        }

        fun validateIpv4(raw: String): Boolean {
            val parts = raw.split('.')
            if (parts.size != 4) return false
            for (part in parts) {
                if (part.length !in 1..3) return false
                for (i in 0 until part.length) {
                    if (!isAsciiDigit(part[i])) return false
                }
                if (part.length > 1 && part[0] == '0') return false
                if (part.toInt() > 255) return false
            }
            return true
        }

        private fun validIpv6Group(group: String): Boolean {
            if (group.length !in 1..4) return false
            for (i in 0 until group.length) {
                if (!isAsciiHex(group[i])) return false
            }
            return true
        }

        private fun countNonOverlapping(text: String, needle: String): Int {
            var count = 0
            var idx = 0
            while (true) {
                val found = text.indexOf(needle, idx)
                if (found == -1) return count
                count++
                idx = found + needle.length
            }
        }

        fun validateIpv6(raw: String): Boolean {
            if (raw.length < 3) return false
            val doubleColonCount = countNonOverlapping(raw, "::")
            if (doubleColonCount > 1) return false

            if (raw.contains('.')) {
                if (doubleColonCount == 1) {
                    val splitIdx = raw.indexOf("::")
                    val left = raw.substring(0, splitIdx)
                    val right = raw.substring(splitIdx + 2)
                    if (left.contains('.') || right.isEmpty()) return false
                    val rightSegs = right.split(':')
                    if (!validateIpv4(rightSegs.last())) return false
                    val leftParts = if (left.isEmpty()) emptyList() else left.split(':')
                    val rightHexParts = rightSegs.subList(0, rightSegs.size - 1)
                    if (leftParts.size + rightHexParts.size > 5) return false
                    return leftParts.all(::validIpv6Group) && rightHexParts.all(::validIpv6Group)
                }
                val parts = raw.split(':')
                if (parts.size != 7 || !validateIpv4(parts.last())) return false
                return parts.subList(0, 6).all(::validIpv6Group)
            }

            if (doubleColonCount == 1) {
                val splitIdx = raw.indexOf("::")
                val left = raw.substring(0, splitIdx)
                val right = raw.substring(splitIdx + 2)
                val leftParts = if (left.isEmpty()) emptyList() else left.split(':')
                val rightParts = if (right.isEmpty()) emptyList() else right.split(':')
                val totalGroups = leftParts.size + rightParts.size
                if (totalGroups == 0 || totalGroups > 7) return false
                if (!leftParts.all(::validIpv6Group) || !rightParts.all(::validIpv6Group)) return false
                return totalGroups > 2 || raw.any(::isAsciiDigit)
            }

            val parts = raw.split(':')
            if (parts.size != 8) return false
            return parts.all(::validIpv6Group)
        }

        fun validatePhone(raw: String): Boolean {
            if (raw.contains(':')) return false
            var dotCount = 0
            val digits = ArrayList<Char>(16)
            for (i in 0 until raw.length) {
                val ch = raw[i]
                if (ch == '.') dotCount++
                if (isAsciiDigit(ch)) digits.add(ch)
            }
            if (dotCount == 3) return false
            if (digits.size !in 10..15) return false
            val first = digits[0]
            for (i in 1 until digits.size) {
                if (digits[i] != first) return true
            }
            return false
        }

        fun validateEmailExtra(raw: String): Boolean {
            if (raw.contains("..")) return false
            val atIdx = raw.indexOf('@')
            if (atIdx <= 0) return false
            val local = raw.substring(0, atIdx)
            return !(local.startsWith('.') || local.endsWith('.'))
        }
    }
}
