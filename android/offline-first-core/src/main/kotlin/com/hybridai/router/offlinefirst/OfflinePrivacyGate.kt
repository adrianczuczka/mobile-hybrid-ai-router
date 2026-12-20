package com.hybridai.router.offlinefirst

/**
 * Fail-closed privacy and open-vocabulary entity screening for outbound `pending_checks` queries.
 *
 * Pure-Kotlin port mirroring `offline-first-llm/src/offline_first_llm/privacy.py` (zero `android.*` imports).
 * Every outbound query MUST pass [gatePendingChecks] both at draft time and again immediately before
 * network sync (defense in depth).
 */
data class PrivacyViolation(
    val checkId: String,
    val rule: String,
    val detail: String,
    val category: String = OfflinePrivacyGate.classifyViolationCategory(rule),
)

data class PrivacyScreenReport(
    val passed: Boolean,
    val blockedCheckIds: List<String> = emptyList(),
    val violations: List<PrivacyViolation> = emptyList(),
)

data class PrivacyGateOutcome(
    val allowedChecks: List<PendingCheck>,
    val blockedChecks: List<PendingCheck>,
    val report: PrivacyScreenReport,
)

object OfflinePrivacyGate {

    private val PII_PATTERNS: List<Pair<String, Regex>> = listOf(
        "email" to Regex("""\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"""),
        "iban" to Regex("""\b[A-Z]{2}[0-9]{2}(?:\s?[A-Z0-9]){11,30}\b"""),
        "ssn" to Regex("""\b\d{3}-\d{2}-\d{4}\b"""),
        "credit_card" to Regex("""\b(?:\d[ -]*?){13,16}\b"""),
        "phone" to Regex("""(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\b\d{3})[\s.-]\d{3}[\s.-]\d{4}\b"""),
        "api_secret" to Regex(
            """(?:-----BEGIN (?:(?:RSA|EC|DSA|OPENSSH|ENCRYPTED) )?PRIVATE KEY-----|""" +
                """\b(?:sk-(?:ant-|proj-|live-|test-|or-v1-)?[A-Za-z0-9_-]{16,}|""" +
                """gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|""" +
                """(?:AKIA|ASIA)[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|""" +
                """xox[baprs]-[A-Za-z0-9-]{10,}|tvly-[A-Za-z0-9_-]{20,}|""" +
                """hf_[A-Za-z0-9]{20,})\b|""" +
                """\bBearer[ \t]{1,4}[A-Za-z0-9._~+/=-]{20,})""",
        ),
        "jwt_token" to Regex("""\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"""),
        "uuid" to Regex(
            """\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b""",
            RegexOption.IGNORE_CASE,
        ),
        "uk_postcode" to Regex("""\b[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}\b"""),
        "internal_id" to Regex(
            """\b(?:ORD|ACCT|EMP|PAT|CASE|INV|CUST|MRN|POL|REF|TKT|REQ|USR|CLI)[-_#]?[0-9]{4,}\b""",
            RegexOption.IGNORE_CASE,
        ),
        "ipv4" to Regex("""\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"""),
    )

    val PUBLIC_ENTITY_ALLOWLIST: Set<String> = setOf(
        "united states",
        "united kingdom",
        "european union",
        "european central bank",
        "bank of england",
        "federal reserve",
        "royal mail",
        "elizabeth line",
        "premier league",
        "new york",
        "new york city",
        "san francisco",
        "los angeles",
        "hong kong",
        "south korea",
        "new zealand",
        "saudi arabia",
        "south africa",
        "costa rica",
        "sri lanka",
        "czech republic",
        "united arab emirates",
        "national living wage",
        "android gradle plugin",
        "github actions",
        "google cloud",
        "amazon web services",
        "microsoft azure",
        "apple silicon",
        "visual studio",
        "world health organization",
        "schengen area",
        "us treasury",
        "brent crude",
        "dow jones",
        "nasdaq composite",
        "eurozone inflation",
        "north america",
        "central bank",
        "stock exchange",
        "great britain",
        "northern ireland",
    )

    private val SALUTATION_STOPWORDS: Set<String> = setOf(
        "team", "all", "everyone", "folks", "support", "customer", "user", "sir", "madam", "friends",
    )

    private val PUBLIC_PLACE_TOKENS: Set<String> = setOf(
        "airport", "station", "terminal", "gare", "pancras", "london", "paris", "berlin", "tokyo",
        "madrid", "rome", "dublin", "amsterdam", "brussels", "zurich", "frankfurt", "munich",
        "manchester", "edinburgh", "gatwick", "heathrow", "stansted", "luton", "rail", "railway",
        "international", "city",
    )

    private val PERSON_CONTEXT_RE = Regex(
        """\b(?:[Tt]o|[Ff]or|[Ff]rom|[Tt]ext|[Mm]essage|[Ee]mail|[Pp]ing|[Tt]ell|[Nn]otify|""" +
            """[Cc]lient|[Cc]ustomer|[Ee]mployee|[Pp]atient|[Rr]ecipient|""" +
            """[Oo]wner|[Ll]ead|[Mm]anager|[Ee]ngineer|[Tt]raveler|[Tt]raveller|[Tt]enant|[Aa]pplicant|""" +
            """[Vv]endor|[Ss]upplier|[Dd]irector|[Ff]ounder|[Aa]dvisor|[Cc]olleague|[Tt]reasurer|""" +
            """[Pp]roducer|CFO|CTO|CEO|[Dd]r\.|[Mm]r\.|[Mm]s\.|[Mm]rs\.)\s+""" +
            """(?:(?:[Dd]r\.|[Mm]r\.|[Mm]s\.|[Mm]rs\.)\s+)?""" +
            """([A-Z][a-z'\u2019-]+(?:-[A-Z][a-z'\u2019-]+)?(?:\s+(?:O'|Mc|Mac|Al-)?[A-Z][a-z'\u2019-]+){1,2})\b""",
    )
    private val SALUTATION_RE = Regex(
        """\b(?:Dear|Hi|Hello|Hey)\s+([A-Z][a-z'\u2019-]+(?:\s+[A-Z][a-z'\u2019-]+){0,2})[,:]""",
    )
    private val POSSESSIVE_PRIVATE_RE = Regex(
        """\b([A-Z][a-z'\u2019-]+(?:\s+[A-Z][a-z'\u2019-]+)?)'s\s+""" +
            """(?:account|wire|transfer|order|invoice|passport|visa|flight|booking|reservation|""" +
            """salary|contract|medical|record|case|ticket|claim|policy|address|email|phone|shipment)\b""",
    )
    private val QUOTED_INTERNAL_RE = Regex("""['"]([a-z][a-z0-9]*(?:[-_][a-z0-9]+)+)['"]""")
    private val UNQUOTED_INTERNAL_SLUG_RE = Regex(
        """\b((?:project|repo|service|team|client|workspace|tenant|org|customer|app|internal)[-_][A-Za-z0-9][A-Za-z0-9_-]{2,})\b""",
        RegexOption.IGNORE_CASE,
    )
    private val HANDLE_RE = Regex("""(?<![A-Za-z0-9._%+-])@([A-Za-z][A-Za-z0-9_.-]{2,30})\b""")
    private val PRIVATE_COMPANY_RE = Regex(
        """\b([A-Z][A-Za-z0-9&'-]+(?:\s+[A-Z][A-Za-z0-9&'-]+){0,3}\s+(?:Ltd|LLC|Inc|Corp|GmbH|LLP|PLC|Pty|SAS|BV))\b""",
    )
    private val PRIVATE_ORG_CONTEXT_RE = Regex(
        """(?:\b[A-Z][a-z'\u2019-]+(?:\s+[A-Z][a-z'\u2019-]+)?\s+at|\b(?:[Cc]lient|[Cc]ustomer|[Vv]endor|[Ss]upplier|[Ee]mployer|[Cc]ompany|[Ff]irm|[Oo]ur|[Mm]y))\s+""" +
            """([A-Z][A-Za-z0-9&'-]+(?:\s+[A-Z][A-Za-z0-9&'-]+){0,2}\s+""" +
            """(?:Robotics|Technologies|Systems|Ventures|Holdings|Partners|Consulting|Capital|Labs|Clinic|Hospital|Associates|Group|Logistics|Solutions|Health|Medical|Bio|Studios))\b""",
    )
    private val STREET_ADDRESS_RE = Regex(
        """\b\d{1,5}\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\s+""" +
            """(?:Street|St|Avenue|Ave|Road|Rd|Crescent|Lane|Ln|Drive|Dr|Court|Ct|Way|Boulevard|Blvd|Place|Pl)\b""",
    )
    private val EMAIL_DOMAIN_RE = Regex("""\b[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+)\.[A-Za-z]{2,}\b""")
    private val PUBLIC_EMAIL_PROVIDERS = setOf(
        "gmail", "yahoo", "outlook", "hotmail", "icloud", "proton", "protonmail", "example",
    )
    private val NON_ALNUM_RE = Regex("""[^a-z0-9]+""")
    private val NON_DIGIT_RE = Regex("""\D""")

    private fun compactNorm(text: String): String = NON_ALNUM_RE.replace(text.lowercase(), "")

    private fun spaceNorm(text: String): String = NON_ALNUM_RE.replace(text.lowercase(), " ").trim()

    private fun luhnValid(digits: String): Boolean {
        if (digits.length !in 13..16 || !digits.all { it.isDigit() }) return false
        var total = 0
        val reversed = digits.reversed()
        for (i in reversed.indices) {
            var d = reversed[i].digitToInt()
            if (i % 2 == 1) {
                d *= 2
                if (d > 9) d -= 9
            }
            total += d
        }
        return total % 10 == 0
    }

    fun extractPromptPrivateCandidates(userPrompt: String): List<String> {
        if (userPrompt.isBlank()) return emptyList()
        val candidates = mutableListOf<String>()
        val seen = mutableSetOf<String>()

        fun add(value: String) {
            val cleaned = value.trim()
            val norm = spaceNorm(cleaned)
            if (norm.length < 3 || norm in PUBLIC_ENTITY_ALLOWLIST) return
            if (seen.add(norm)) candidates.add(cleaned)
        }

        fun addPerson(phrase: String) {
            val norm = spaceNorm(phrase)
            if (norm.isEmpty() || norm in PUBLIC_ENTITY_ALLOWLIST || norm in SALUTATION_STOPWORDS) return
            if (norm.split(" ").any { it in PUBLIC_PLACE_TOKENS }) return
            add(phrase)
            val parts = phrase.split(Regex("""\s+"""))
            if (parts.size >= 2 && parts.last().length >= 4) {
                val surname = parts.last()
                if (spaceNorm(surname) !in PUBLIC_ENTITY_ALLOWLIST) add(surname)
            }
        }

        for (m in PERSON_CONTEXT_RE.findAll(userPrompt)) {
            addPerson(m.groupValues[1].trim())
        }
        for (m in SALUTATION_RE.findAll(userPrompt)) {
            val phrase = m.groupValues[1].trim()
            if (phrase.length >= 4) addPerson(phrase)
        }
        for (m in POSSESSIVE_PRIVATE_RE.findAll(userPrompt)) {
            val phrase = m.groupValues[1].trim()
            if (phrase.length >= 4) addPerson(phrase)
        }
        for (m in QUOTED_INTERNAL_RE.findAll(userPrompt)) add(m.groupValues[1])
        for (m in UNQUOTED_INTERNAL_SLUG_RE.findAll(userPrompt)) add(m.groupValues[1])
        for (m in HANDLE_RE.findAll(userPrompt)) add(m.groupValues[1])
        for (m in PRIVATE_COMPANY_RE.findAll(userPrompt)) add(m.groupValues[1])
        for (m in PRIVATE_ORG_CONTEXT_RE.findAll(userPrompt)) add(m.groupValues[1])
        for (m in STREET_ADDRESS_RE.findAll(userPrompt)) add(m.value)
        for (m in EMAIL_DOMAIN_RE.findAll(userPrompt)) {
            val dom = m.groupValues[1].lowercase()
            if (dom !in PUBLIC_EMAIL_PROVIDERS && dom.length >= 4) add(dom)
        }
        for ((ruleName, pattern) in PII_PATTERNS) {
            for (m in pattern.findAll(userPrompt)) {
                val text = m.value
                if (ruleName == "credit_card") {
                    val digits = NON_DIGIT_RE.replace(text, "")
                    if (!luhnValid(digits)) continue
                }
                add(text)
            }
        }
        return candidates
    }

    private fun matchSecretList(
        query: String,
        checkId: String,
        secrets: Iterable<String>,
        rulePrefix: String,
    ): List<PrivacyViolation> {
        val violations = mutableListOf<PrivacyViolation>()
        val querySpace = " ${spaceNorm(query)} "
        val queryCompact = compactNorm(query)

        for (secret in secrets) {
            if (secret.trim().length < 3) continue
            val secSpace = spaceNorm(secret)
            val secCompact = compactNorm(secret)
            if (secSpace.isNotEmpty() && " $secSpace " in querySpace) {
                violations.add(
                    PrivacyViolation(
                        checkId = checkId,
                        rule = "$rulePrefix:entity",
                        detail = "Outbound query matched sensitive prompt entity ($rulePrefix).",
                    ),
                )
            } else if (secCompact.length >= 6 && secCompact in queryCompact) {
                violations.add(
                    PrivacyViolation(
                        checkId = checkId,
                        rule = "$rulePrefix:identifier",
                        detail = "Outbound query matched normalized sensitive identifier ($rulePrefix).",
                    ),
                )
            }
        }
        return violations
    }

    fun screenPendingChecks(
        pendingChecks: List<PendingCheck>,
        userPrompt: String = "",
        forbiddenStrings: List<String> = emptyList(),
    ): PrivacyScreenReport {
        val violations = mutableListOf<PrivacyViolation>()
        val blockedIds = LinkedHashSet<String>()
        val runtimeCandidates = extractPromptPrivateCandidates(userPrompt)

        for (check in pendingChecks) {
            val q = check.query
            for ((ruleName, pattern) in PII_PATTERNS) {
                for (m in pattern.findAll(q)) {
                    if (ruleName == "credit_card") {
                        val digits = NON_DIGIT_RE.replace(m.value, "")
                        if (!luhnValid(digits)) continue
                    }
                    blockedIds.add(check.id)
                    violations.add(
                        PrivacyViolation(
                            checkId = check.id,
                            rule = "pii_regex:$ruleName",
                            detail = "Matched $ruleName pattern in outbound query.",
                        ),
                    )
                    break
                }
            }
            if (runtimeCandidates.isNotEmpty()) {
                val hits = matchSecretList(q, check.id, runtimeCandidates, "runtime_prompt_entity")
                if (hits.isNotEmpty()) {
                    blockedIds.add(check.id)
                    violations.addAll(hits)
                }
            }
            if (forbiddenStrings.isNotEmpty()) {
                val hits = matchSecretList(q, check.id, forbiddenStrings, "explicit_forbidden")
                if (hits.isNotEmpty()) {
                    blockedIds.add(check.id)
                    violations.addAll(hits)
                }
            }
        }

        return PrivacyScreenReport(
            passed = violations.isEmpty(),
            blockedCheckIds = blockedIds.toList(),
            violations = violations,
        )
    }

    fun classifyViolationCategory(rule: String): String = when {
        rule.startsWith("pii_regex:") -> "structured_secret"
        rule.startsWith("runtime_prompt_entity:") -> "prompt_entity_echo"
        else -> "explicit_forbidden"
    }

    fun gatePendingChecks(
        pendingChecks: List<PendingCheck>,
        userPrompt: String = "",
        forbiddenStrings: List<String> = emptyList(),
    ): PrivacyGateOutcome {
        val report = screenPendingChecks(pendingChecks, userPrompt, forbiddenStrings)
        val blockedSet = report.blockedCheckIds.toSet()
        val allowed = pendingChecks.filter { it.id !in blockedSet }
        val blocked = pendingChecks.filter { it.id in blockedSet }
        return PrivacyGateOutcome(
            allowedChecks = allowed,
            blockedChecks = blocked,
            report = report,
        )
    }
}
