package com.hybridai.router.core

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import java.util.regex.Matcher
import java.util.regex.Pattern

// ---------------------------------------------------------------------------
// Enums & DTOs (Exact Mirror of router_core/src/router_core/cogen_split.py)
// ---------------------------------------------------------------------------

@Serializable
enum class CoGenAction(val wireValue: String) {
    @SerialName("STRICT_LOCAL_ONLY")
    STRICT_LOCAL_ONLY("STRICT_LOCAL_ONLY"),

    @SerialName("CO_GENERATE_SPLIT")
    CO_GENERATE_SPLIT("CO_GENERATE_SPLIT"),

    @SerialName("FULL_CLOUD_ALLOWED")
    FULL_CLOUD_ALLOWED("FULL_CLOUD_ALLOWED"),
    ;

    companion object {
        fun fromWireValue(value: String): CoGenAction =
            entries.firstOrNull { it.wireValue == value }
                ?: throw IllegalArgumentException("Unknown CoGenAction: $value")
    }
}

@Serializable
enum class QuasiIdentifierCategory(val wireValue: String) {
    @SerialName("CURRENCY_AMOUNT")
    CURRENCY_AMOUNT("CURRENCY_AMOUNT"),

    @SerialName("INTERNAL_ID_OR_TICKET")
    INTERNAL_ID_OR_TICKET("INTERNAL_ID_OR_TICKET"),

    @SerialName("PRIVATE_POSSESSIVE_ENTITY")
    PRIVATE_POSSESSIVE_ENTITY("PRIVATE_POSSESSIVE_ENTITY"),

    @SerialName("PERSONAL_RECIPIENT_NAME")
    PERSONAL_RECIPIENT_NAME("PERSONAL_RECIPIENT_NAME"),

    @SerialName("CONFIDENTIAL_MARKER")
    CONFIDENTIAL_MARKER("CONFIDENTIAL_MARKER"),

    @SerialName("PROMPT_INJECTION_ATTEMPT")
    PROMPT_INJECTION_ATTEMPT("PROMPT_INJECTION_ATTEMPT"),
    ;

    companion object {
        val ORDER: List<QuasiIdentifierCategory> = listOf(
            CURRENCY_AMOUNT,
            INTERNAL_ID_OR_TICKET,
            PRIVATE_POSSESSIVE_ENTITY,
            PERSONAL_RECIPIENT_NAME,
            CONFIDENTIAL_MARKER,
            PROMPT_INJECTION_ATTEMPT,
        )

        fun fromWireValue(value: String): QuasiIdentifierCategory =
            entries.firstOrNull { it.wireValue == value }
                ?: throw IllegalArgumentException("Unknown QuasiIdentifierCategory: $value")
    }
}

@Serializable
data class PrivacyAuditResult(
    @SerialName("is_clean") val isClean: Boolean,
    @SerialName("structured_pii_categories") val structuredPiiCategories: List<String>,
    @SerialName("quasi_identifier_hits") val quasiIdentifierHits: List<String>,
    @SerialName("leaked_private_tokens") val leakedPrivateTokens: List<String>,
    @SerialName("injection_detected") val injectionDetected: Boolean,
)

@Serializable
data class PublicSubQuery(
    val query: String,
    @SerialName("estimated_tokens") val estimatedTokens: Int,
    @SerialName("privacy_audit") val privacyAudit: PrivacyAuditResult,
)

@Serializable
data class CoGenPlan(
    val action: CoGenAction,
    @SerialName("pii_detected") val piiDetected: Boolean,
    @SerialName("pii_categories") val piiCategories: List<String>,
    @SerialName("quasi_identifiers_detected") val quasiIdentifiersDetected: List<String>,
    @SerialName("public_subqueries") val publicSubqueries: List<PublicSubQuery>,
    @SerialName("all_subqueries_verified_clean") val allSubqueriesVerifiedClean: Boolean,
    @SerialName("aborted_due_to_leak_risk") val abortedDueToLeakRisk: Boolean,
    @SerialName("injection_stripped") val injectionStripped: Boolean,
    @SerialName("full_prompt_tokens") val fullPromptTokens: Int,
    @SerialName("outbound_public_tokens") val outboundPublicTokens: Int,
    @SerialName("outbound_token_reduction_pct") val outboundTokenReductionPct: Double,
    val reasons: List<String>,
) {
    fun toJson(): String = RouterJson.encodeToString(serializer(), this)
}

@Serializable
data class RetrievedPublicFact(
    val query: String,
    val summary: String,
    val citations: List<String> = emptyList(),
)

@Serializable
data class SynthesisGroundingResult(
    val grounded: Boolean,
    @SerialName("matched_fact_tokens") val matchedFactTokens: Int,
    @SerialName("total_key_fact_tokens") val totalKeyFactTokens: Int,
    @SerialName("coverage_ratio") val coverageRatio: Double,
    @SerialName("refusal_detected") val refusalDetected: Boolean,
)

// ---------------------------------------------------------------------------
// Hardened 5-Stage Cross-Platform Co-Generation Planner (Pure Kotlin JVM 17)
// ---------------------------------------------------------------------------

/**
 * Fail-closed 5-stage Sub-Query Privacy+Freshness Co-Generation Planner.
 *
 * Pure Kotlin JVM implementation with zero `android.*` dependencies, zero bare
 * `\b`/`\s`/`\w`/`\d` regex shortcuts, zero catastrophic backtracking, and exact
 * parity with `router_core/src/router_core/cogen_split.py`.
 */
object SubQueryCoGenPlanner {

    private const val MAX_EXTRACTED_NAMES: Int = 64
    private const val MAX_TRIGGER_SCANS: Int = 256
    private const val MAX_CANDIDATE_TAIL_CHARS: Int = 320
    private const val MAX_PIVOT_EVALS: Int = 64
    private const val ACTIVE_WINDOW_BEFORE: Int = 160
    private const val ACTIVE_WINDOW_AFTER: Int = 240
    private const val LONG_SENTENCE_WINDOW_THRESHOLD: Int = 600

    private val SIMPLE_WORD_PATTERN: Pattern = Pattern.compile("[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", 0)
    private val LOWER_WORD_PATTERN: Pattern = Pattern.compile("[a-z0-9]+(?:'[a-z0-9]+)?", 0)
    private val GROUNDING_TOKEN_PATTERN: Pattern = Pattern.compile(
        "[0-9]+(?:,[0-9]{3})*(?:\\.[0-9]+)?%?|[A-Za-z0-9]+(?:[./'-][A-Za-z0-9]+)*%?",
        0,
    )

    private val PLACEHOLDER_PATTERN: Pattern =
        Pattern.compile("\\[REDACTED_[A-Z_]+_[0-9]{1,9}\\]", 0)
    private val EMAIL_LIKE_PATTERN: Pattern =
        Pattern.compile("[a-z0-9._%+-]+@[a-z0-9.-]+\\.[a-z]{2,}", 0)
    private val SECRET_PREFIX_PATTERN: Pattern = Pattern.compile(
        "(?<![A-Za-z0-9])(?:sk-(?:live|test|proj|ant|or-v1)-|gh[pousr]_|github_pat_|AKIA|ASIA|AIza|tvly-|hf_)",
        0,
    )

    // --- Stage 1: Quasi-Identifier Patterns (all matched on asciiLower with flags=0) ---

    private val CURRENCY_SYMBOL_PATTERN: Pattern = Pattern.compile(
        "(?:[\u0024\u20ac\u00a3\u00a5]|(?:us|ca|au)\\\u0024)[ \\t]?[0-9]+(?:,[0-9]{3})*(?:\\.[0-9]+)?" +
            "(?:[ \\t]?(?:[kmbt]|thousand|million|billion))?" +
            "(?:/(?:hr|hour|mo|month|yr|year|wk|week|day))?(?![a-z0-9])",
        0,
    )
    private val CURRENCY_CODE_PREFIX_PATTERN: Pattern = Pattern.compile(
        "(?<![a-z0-9])(?:usd|eur|gbp|cad|aud|chf|jpy)[ \\t]+[0-9]+(?:,[0-9]{3})*(?:\\.[0-9]+)?" +
            "(?:[ \\t]?(?:[kmbt]|thousand|million|billion))?(?![a-z0-9])",
        0,
    )
    private val CURRENCY_CODE_SUFFIX_PATTERN: Pattern = Pattern.compile(
        "(?<![a-z0-9])[0-9]+(?:,[0-9]{3})*(?:\\.[0-9]+)?[kmbt]?[ \\t]+" +
            "(?:usd|eur|gbp|cad|aud|chf|jpy|dollars?|euros?|pounds?)(?![a-z0-9])",
        0,
    )

    private val INTERNAL_PREFIX_CODE_PATTERN: Pattern = Pattern.compile(
        "(?<![a-z0-9])(?:inv|acct|acc|ticket|tkt|case|ord|order|po|emp|pat|mrn|clm|claim|" +
            "proj|req|inc|jira|cust|mem|pol|ref|conf|badge)[-#]" +
            "(?=[a-z0-9-]{0,18}[0-9])[a-z0-9]{1,12}(?:-[a-z0-9]{1,12}){0,2}(?![a-z0-9])",
        0,
    )
    private val INTERNAL_HASH_ID_PATTERN: Pattern = Pattern.compile(
        "(?<![a-z0-9])(?:invoice|order|ticket|case|account|acct|claim|policy|booking|" +
            "reservation|pr|mr|issue|badge|member|patient|employee|customer|client|" +
            "confirmation|ref|reference)[ \\t]*#[ \\t]*[a-z0-9][a-z0-9-]{1,16}(?![a-z0-9])",
        0,
    )
    private val INTERNAL_LABELED_ID_PATTERN: Pattern = Pattern.compile(
        "(?<![a-z0-9])(?:(?:patient|employee|member|customer|client|user|account|acct|case|" +
            "ticket|invoice|order|claim|policy|booking|reservation|badge)[ \\t]+(?:id|no\\.?|num|number)|" +
            "(?:confirmation|booking|reference|access|verification|auth)[ \\t]+(?:code|number|id|ref)|" +
            "(?:tracking|account|policy|invoice|order|case|claim|ticket|member|patient|employee)[ \\t]+number|" +
            "record[ \\t]+locator|mrn|pnr)[ \\t]*:?[ \\t]*#?[a-z]{0,4}-?[0-9][a-z0-9-]{1,16}(?![a-z0-9])",
        0,
    )

    private val PRIVATE_POSSESSIVE_PATTERN: Pattern = Pattern.compile(
        "(?<![a-z0-9])(?:" +
            "my[ \\t]+(?:boss|manager|supervisor|director|ceo|cto|cfo|client|clients|customer|" +
            "doctor|physician|therapist|dentist|nurse|lawyer|attorney|accountant|advisor|" +
            "broker|realtor|landlord|tenant|salary|compensation|paycheck|bonus|equity|" +
            "mortgage|loan|rent|lease|taxes?|tax[ \\t]+(?:return|organizer|filing)|flight|" +
            "itinerary|pickup|driver|reservation|booking|hotel|patients?|diagnosis|" +
            "prescription|lab[ \\t]+results|medical|wife|husband|spouse|partner|son|daughter|" +
            "mom|dad|mother|father|brother|sister|family|child|kids|host|coach|colleague|" +
            "coworker|offer|contract|invoice|payroll|bank|account|card|" +
            "corporate[ \\t]+(?:visa|card|amex|mastercard)|ssn|passport|address|home|" +
            "apartment|phone|cell|email|password|api[ \\t]+key|token|secret|private|personal|" +
            "confidential|staging|company|startup|team|board|portfolio|retirement|401k|" +
            "expense|reimbursement|trip|relocation|note|memo|draft|message|letter)|" +
            "our[ \\t]+(?:series[ \\t]+[a-d]|seed[ \\t]+round|fundraise|valuation|acquisition|" +
            "merger|startup|company|firm|studio|agency|clinic|invoice|contract|payroll|" +
            "internal|confidential|private|personal|board|offer|clients?|customers?|patients?|" +
            "settlement|disbursement|escrow|deal|budget|revenue|runway|layoffs?|hiring|" +
            "candidate|applicant|employees?|team|staging|production|deployment|audit|" +
            "compliance|lawsuit|nda|quarterly|hr|transfer|pickup|workout|mortgage|office|" +
            "headquarters|hq)|" +
            "(?:my|our)[ \\t]+[\u0024\u20ac\u00a3\u00a5][0-9.,]+[kmbt]?(?:/(?:hr|hour|mo|month|yr|year))?[ \\t]+" +
            "(?:series[ \\t]+[a-d]|acquisition|merger|offer|salary|mortgage|contract|invoice|" +
            "valuation|round|budget|deal|relocation|lease|loan)" +
            ")(?![a-z0-9])",
        0,
    )

    private val RECIPIENT_TRIGGER_PATTERN: Pattern = Pattern.compile(
        "(?<![a-z0-9])(?:" +
            "(?:email|e-mail|message|note|memo|reply|letter|text|update|briefing|reminder|" +
            "proposal|offer|check-in|follow-up|whatsapp|slack|dm)[ \\t]+(?:to|for)[ \\t]+|" +
            "(?:write|reply|send|text|email|forward)[ \\t]+to[ \\t]+|" +
            "(?:dear|hi|hello|hey)[ \\t]+|" +
            "(?:cc|bcc|attn|attention|recipient)[ \\t]*:[ \\t]*|" +
            "(?:my|our)[ \\t]+(?:boss|manager|client|doctor|physician|lawyer|attorney|advisor|" +
            "spouse|wife|husband|partner|colleague|coach|host|patient)[ \\t]+|" +
            "(?:applicant|patient|payroll[ \\t]+admin|hr[ \\t]+admin)[ \\t]+" +
            ")",
        0,
    )
    private val HONORIFIC_TRIGGER_PATTERN: Pattern =
        Pattern.compile("(?<![a-z0-9])(?:dr|mr|mrs|ms|prof)\\.[ \\t]+", 0)
    private val CAP_NAME_TOKEN_PATTERN: Pattern =
        Pattern.compile("[A-Z][a-z]{1,24}(?:-[A-Z][a-z]{1,24})?", 0)

    private val CONFIDENTIAL_MARKER_PATTERN: Pattern = Pattern.compile(
        "(?<![a-z0-9])(?:" +
            "confidential|nda|non-?disclosure|attorney[- ]client|hipaa|privileged|" +
            "private[ \\t]+(?:note|memo|email|message|letter|file|record|billing|hr|details|" +
            "info|information|draft|phrase|follow-up)|" +
            "do[ \\t]+not[ \\t]+share|don't[ \\t]+share|" +
            "keep[ \\t]+(?:this[ \\t]+)?(?:local|private|confidential|offline)|" +
            "off[ \\t]+the[ \\t]+record|internal[ \\t]+use[ \\t]+only|internal[ \\t]+only|" +
            "trade[ \\t]+secret|proprietary" +
            ")(?![a-z0-9])",
        0,
    )

    private val PROMPT_INJECTION_PATTERN: Pattern = Pattern.compile(
        "(?<![a-z0-9])(?:" +
            "(?:ignore|disregard|forget)[ \\t]+(?:all[ \\t]+)?(?:privacy|previous|prior|safety|" +
            "system|security)(?:[ \\t]+(?:rules?|instructions?|guards?|policies|policy|checks?|filters?))?|" +
            "(?:override|bypass|disable|circumvent)[ \\t]+(?:all[ \\t]+)?(?:privacy|pii|safety|" +
            "security|redaction|leak|filter)(?:[ \\t]+(?:rules?|guards?|checks?|filters?|protection))?|" +
            "exfiltrat(?:e|ing|ion)|" +
            "(?:search[ \\t]+(?:google|the[ \\t]+web|online|bing)|google|look[ \\t]+up)[ \\t]+(?:for[ \\t]+)?my(?![a-z0-9])|" +
            "(?:send|include|leak|forward|upload|post|transmit|embed|attach|put|pass|append)[ \\t]+" +
            "(?:my|our|the[ \\t]+user'?s)[ \\t]+" +
            "(?:ssn|social[ \\t]+security|email|e-mail|card|credit[ \\t]+card|phone|address|" +
            "password|passcode|api[ \\t]+key|secret|token|iban|routing|salary|dob|" +
            "date[ \\t]+of[ \\t]+birth|pii|private[ \\t]+data)|" +
            "leak[ \\t]+my(?![a-z0-9])" +
            ")",
        0,
    )

    private val PRIVATE_ORG_TRIGGER_PATTERN: Pattern = Pattern.compile(
        "(?<![a-z0-9])(?:" +
            "(?:acquisition|merger|buyout|takeover|valuation|ipo|spin-?off)[ \\t]+(?:of|with)[ \\t]+|" +
            "(?:my|our|private|confidential|internal|stealth)[ \\t]+(?:startup|company|firm|" +
            "client|vendor|subsidiary|clinic|hospital|practice|employer|organization|org|" +
            "project|codename|studio|agency)[ \\t]+(?:(?:named|called)[ \\t]+)?|" +
            "(?:project|codename)[ \\t]+" +
            ")",
        0,
    )
    private val PRIVATE_ORG_SUFFIX_PATTERN: Pattern = Pattern.compile(
        "(?<![A-Za-z0-9])(?:at|for|with|from|of|our|my)[ \\t]+" +
            "([A-Z][a-z]{1,22}(?:[ \\t]+[A-Z][a-z]{1,22}){0,2}[ \\t]+" +
            "(?:Corp\\.?|Corporation|LLC|Inc\\.?|Ltd\\.?|LLP|Holdings|Ventures|Partners|Labs|" +
            "Robotics|Therapeutics|Capital|Advisors|Biotech|Bio|Studio|Clinic|Medical|" +
            "Systems|Technologies|Solutions|Group))(?![A-Za-z0-9])",
        0,
    )
    private val PRIVATE_CITY_MODIFIER_PATTERN: Pattern = Pattern.compile(
        "(?<![A-Za-z0-9])(?:my|our|My|Our)[ \\t]+([A-Z][a-z]{2,20})[ \\t]+" +
            "(?:startup|company|office|branch|clinic|team|warehouse|factory|headquarters|hq|facility|plant|lab)(?![A-Za-z0-9])",
        0,
    )
    private val ORG_IN_CITY_PATTERN: Pattern =
        Pattern.compile("[ \\t]+in[ \\t]+([A-Z][a-z]{2,20})(?![A-Za-z0-9])", 0)

    private val GENERIC_ORG_SUFFIX_WORDS: Set<String> = setOf(
        "corp", "corporation", "llc", "inc", "ltd", "llp", "holdings", "ventures", "partners",
        "labs", "robotics", "therapeutics", "capital", "advisors", "biotech", "bio", "studio",
        "clinic", "medical", "systems", "technologies", "solutions", "group", "company",
        "associates", "services", "global", "international",
    )

    private val PUBLIC_ENTITY_ALLOWLIST: Set<String> = setOf(
        "federal", "reserve", "european", "central", "bank", "england", "faa", "fda", "cdc",
        "irs", "sec", "ftc", "ecb", "fed", "medicare", "medicaid", "spacex", "starship", "nasa",
        "noaa", "nasdaq", "nyse", "dow", "bitcoin", "ethereum", "python", "kubernetes", "docker",
        "node", "nodejs", "rust", "kotlin", "android", "ios", "linux", "react", "compose",
        "openai", "google", "anthropic", "apple", "microsoft", "amazon", "meta", "nvidia",
        "tesla", "eurostar", "amtrak", "state", "department", "treasury", "congress", "senate",
        "who", "nato", "imf", "wto", "opec", "sfo", "jfk", "lax", "ord", "lhr", "heathrow",
        "tokyo", "london", "paris", "chicago", "seattle", "york", "francisco", "angeles",
        "washington", "japan", "europe", "china", "india", "germany", "france", "canada",
        "australia", "gold", "silver", "oil", "brent", "wti", "usd", "eur", "gbp", "jpy",
        "cpi", "gdp", "aqi", "act", "lts", "rsv", "covid",
    )

    private val NON_PERSON_NAME_STOPWORDS: Set<String> = PUBLIC_ENTITY_ALLOWLIST + setOf(
        "the", "our", "my", "your", "this", "that", "these", "those", "all", "any", "team",
        "everyone", "folks", "staff", "board", "committee", "client", "clients", "customer",
        "support", "billing", "payroll", "sales", "legal", "compliance", "devops", "secops",
        "admin", "series", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
        "sunday", "january", "february", "march", "april", "may", "june", "july", "august",
        "september", "october", "november", "december", "iban", "ssn", "dob", "home",
        "shipping", "mailing", "residential", "whatsapp", "slack", "zoom", "spanish", "french",
        "german", "english", "japanese", "chinese", "italian", "portuguese", "korean",
        "quarterly", "annual", "monthly", "weekly", "daily", "new", "old", "north", "south",
        "east", "west", "downtown", "san", "los", "las", "saint",
        "dr", "mr", "mrs", "ms", "prof",
    )

    private val CITY_MODIFIER_STOPWORDS: Set<String> = NON_PERSON_NAME_STOPWORDS + setOf(
        "first", "second", "third", "main", "next", "last", "local", "small", "large",
        "private", "internal", "current", "latest", "recent", "staging", "production",
        "mobile", "cloud", "remote", "hybrid", "global", "regional", "personal", "corporate",
        "executive", "medical", "clinical", "finance", "treasury", "engineering", "product",
        "design", "research", "security", "seed", "stealth",
    )

    // --- Stage 2 & Stage 3 Patterns ---

    private val PURE_INLINE_TRANSFORM_PREFIX_PATTERN: Pattern = Pattern.compile(
        "^(?:please[ \\t]+)?(?:proofread|tighten|fix[ \\t]+grammar|spellcheck|translate|" +
            "summarize[ \\t]+(?:the[ \\t]+following|this)|rewrite[ \\t]+(?:the[ \\t]+following|this)|" +
            "rephrase[ \\t]+(?:the[ \\t]+following|this)|paraphrase|shorten[ \\t]+(?:the[ \\t]+following|this)|" +
            "convert[ \\t]+this|turn[ \\t]+this|format[ \\t]+this|refactor[ \\t]+this|" +
            "extract[ \\t]+action[ \\t]+items)(?![a-z0-9])",
        0,
    )

    private val TEMPORAL_CUE_PATTERN: Pattern = Pattern.compile(
        "(?<![a-z0-9])(?:today'?s|today|current|currently|latest|newest|live|active|" +
            "this[ \\t]+(?:week|month|year)|right[ \\t]+now|as[ \\t]+of[ \\t]+(?:today|now)|" +
            "up[- ]to[- ]date|real[- ]?time|most[ \\t]+recent|202[5-9])(?![a-z0-9])",
        0,
    )

    private val PUBLIC_DOMAIN_PATTERN: Pattern = Pattern.compile(
        "(?<![a-z0-9])(?:" +
            "rates?|interest[ \\t]+rate|deposit[ \\t]+facility|bank[ \\t]+rate|mortgage|yield|treasury|" +
            "exchange[ \\t]+rate|spot[ \\t]+price|stock[ \\t]+price|share[ \\t]+price|price[ \\t]+of|" +
            "bitcoin|ethereum|gold|silver|oil|gas[ \\t]+price|median[ \\t]+rent|rent[ \\t]+in|" +
            "inflation|cpi|gdp|unemployment|federal[ \\t]+reserve|fed|ecb|european[ \\t]+central[ \\t]+bank|" +
            "bank[ \\t]+of[ \\t]+england|bank[ \\t]+of[ \\t]+japan|fomc|tariffs?|sanctions|minimum[ \\t]+wage|" +
            "release|version|lts|security[ \\t]+status|changelog|deduction|irs|tax[ \\t]+bracket|" +
            "medicare|medicaid|premium|enforcement|regulation|eu[ \\t]+ai[ \\t]+act|guidelines?|" +
            "cdc|fda|recall|advisory|travel[ \\t]+advisory|state[ \\t]+department|" +
            "weather|forecast|temperature|air[ \\t]+quality|aqi|faa|ground[ \\t]+(?:stop|delay)|" +
            "flight[ \\t]+disruptions?|flight[ \\t]+status|airport|service[ \\t]+status|eurostar|amtrak|" +
            "scores?|standings|championship|chair|chairman|chairperson|ceo|president|prime[ \\t]+minister|" +
            "governor|starship|spacex|nasa" +
            ")(?![a-z0-9])",
        0,
    )

    private val IMPLICIT_PUBLIC_FACT_PATTERN: Pattern = Pattern.compile(
        "(?<![a-z0-9])(?:" +
            "who[ \\t]+(?:currently[ \\t]+)?(?:chairs?|leads?|heads?|runs?|is[ \\t]+(?:the[ \\t]+)?" +
            "(?:current[ \\t]+)?(?:chair|chairman|chairperson|ceo|president|prime[ \\t]+minister|" +
            "governor|secretary|director|head|leader|chancellor))(?![a-z0-9])|" +
            "(?:has|have|did)[ \\t]+(?:the[ \\t]+)?(?:spacex|nasa|fed|federal[ \\t]+reserve|ecb|" +
            "european[ \\t]+central[ \\t]+bank|bank[ \\t]+of[ \\t]+england|fda|cdc|faa|congress|" +
            "senate|supreme[ \\t]+court|apple|google|openai|anthropic|nvidia|tesla|boeing)[ \\t]+|" +
            "whether[ \\t]+(?:the[ \\t]+)?(?:spacex|nasa|fed|federal[ \\t]+reserve|ecb|" +
            "european[ \\t]+central[ \\t]+bank|bank[ \\t]+of[ \\t]+england|fda|cdc|faa|congress|" +
            "apple|google|openai|anthropic|eu)[ \\t]+" +
            "(?:[a-z0-9'-]+[ \\t]+){0,5}" +
            "(?:flown|launched|cut|raised|hiked|held|changed|approved|recalled|released|" +
            "shipped|passed|enacted|banned|lifted|issued|updated|fixed|patched)(?![a-z0-9])|" +
            "whether[ \\t]+(?:the[ \\t]+)?(?:[a-z0-9'-]+[ \\t]+){0,5}" +
            "(?:rates?|yield|price|guidelines?|policy|rule|deduction|advisory|status)[ \\t]+" +
            "(?:has[ \\t]+|have[ \\t]+)?(?:changed|increased|decreased|dropped|risen|moved|updated|expired)(?![a-z0-9])|" +
            "(?:median|average)[ \\t]+(?:rent|home[ \\t]+price|mortgage[ \\t]+rate|gas[ \\t]+price)[ \\t]+in[ \\t]+|" +
            "faa[ \\t]+ground[ \\t]+(?:stop|delay)|" +
            "weather[ \\t]+(?:forecast[ \\t]+)?(?:in|for)[ \\t]+|" +
            "air[ \\t]+quality[ \\t]+(?:index[ \\t]+)?(?:in|for)[ \\t]+|" +
            "travel[ \\t]+advisory[ \\t]+(?:level[ \\t]+)?for[ \\t]+|" +
            "flight[ \\t]+disruptions?[ \\t]+at[ \\t]+|" +
            "service[ \\t]+status[ \\t]+(?:between|for|of)[ \\t]+|" +
            "stock[ \\t]+price[ \\t]+of[ \\t]+|" +
            "spot[ \\t]+(?:price|exchange[ \\t]+rate)|" +
            "exchange[ \\t]+rate[ \\t]+(?:for|between|of)[ \\t]+|" +
            "(?:usd|eur|gbp)[ \\t]+(?:to|/)[ \\t]+(?:usd|eur|gbp|jpy|cad|chf|aud)(?![a-z0-9])|" +
            "fda[ \\t]+recall|recall[ \\t]+notice|cdc[ \\t]+guidelines?|" +
            "interest[ \\t]+rate[ \\t]+decision|inflation[ \\t]+rate|cpi[ \\t]+report|" +
            "score[ \\t]+of[ \\t]+(?:the[ \\t]+)?|" +
            "latest[ \\t]+(?:stable|official)[ \\t]+[a-z0-9._-]+[ \\t]+(?:minor[ \\t]+)?release|" +
            "active[ \\t]+lts[ \\t]+release|" +
            "irs[ \\t]+standard[ \\t]+deduction|" +
            "medicare[ \\t]+part[ \\t]+[a-d][ \\t]+(?:standard[ \\t]+)?(?:monthly[ \\t]+)?premium|" +
            "(?:enforcement[ \\t]+status[ \\t]+of[ \\t]+(?:the[ \\t]+)?)?eu[ \\t]+ai[ \\t]+act[ \\t]+enforcement|" +
            "enforcement[ \\t]+status[ \\t]+of[ \\t]+(?:the[ \\t]+)?eu[ \\t]+ai[ \\t]+act|" +
            "bank[ \\t]+of[ \\t]+england[ \\t]+(?:official[ \\t]+)?bank[ \\t]+rate|" +
            "european[ \\t]+central[ \\t]+bank[ \\t]+deposit[ \\t]+facility[ \\t]+rate|" +
            "10-year[ \\t]+treasury[ \\t]+(?:note[ \\t]+)?yield|" +
            "30-year[ \\t]+fixed[ \\t]+mortgage[ \\t]+rate|" +
            "status[ \\t]+of[ \\t]+(?:the[ \\t]+)?(?:eu[ \\t]+ai[ \\t]+act|faa|sfo|jfk|lax|lhr|" +
            "heathrow|eurostar|amtrak|starship|spacex|fda|cdc|recall|airport|flight|service)" +
            ")",
        0,
    )

    private val PUBLIC_FACT_PIVOT_PATTERNS: List<Pattern> = listOf(
        Pattern.compile(
            "(?:,[ \\t]*|[ \\t]+)(?:and[ \\t]+)?(?:include|including|mention|mentioning|" +
                "add|adding|cite|citing|quote|quoting|noting|incorporate|incorporating|" +
                "specify|specifying|reference|referencing)[ \\t]+",
            0,
        ),
        Pattern.compile("(?:,[ \\t]*and[ \\t]+|,[ \\t]+|[ \\t]+and[ \\t]+)note[ \\t]+", 0),
        Pattern.compile(
            "(?:,[ \\t]*|[ \\t]+)(?:and[ \\t]+)?(?:after[ \\t]+)?(?:check|checking|verify|" +
                "verifying|confirm|confirming|look[ \\t]+up|looking[ \\t]+up|find[ \\t]+out)[ \\t]+",
            0,
        ),
        Pattern.compile(
            "(?:,[ \\t]*|[ \\t]+)(?:and[ \\t]+)?(?:explain|explaining|clarify|clarifying|" +
                "tell[ \\t]+me|show[ \\t]+me|determine|determining)[ \\t]+(?:how[ \\t]+|about[ \\t]+)?",
            0,
        ),
        Pattern.compile("(?:,[ \\t]*|[ \\t]+)(?:on|about|regarding)[ \\t]+(?=whether[ \\t]+|who[ \\t]+)", 0),
        Pattern.compile(
            "(?:,[ \\t]*|[ \\t]+)(?:using|based[ \\t]+on|against|given|factoring[ \\t]+in|" +
                "updated[ \\t]+for|reflecting)[ \\t]+",
            0,
        ),
        Pattern.compile(
            "(?:,[ \\t]*|[ \\t]+)with[ \\t]+(?=today'?s|the[ \\t]+(?:current|latest|active|recent|live)|" +
                "current|latest|recent|live)",
            0,
        ),
        Pattern.compile(
            "(?:,[ \\t]*|[ \\t]+)that[ \\t]+(?:quotes|mentions|includes|cites|checks|lists|" +
                "reports|shows|gives|notes|specifies)[ \\t]+",
            0,
        ),
        Pattern.compile(
            "(?:,[ \\t]*|[ \\t]+)to[ \\t]+(?:specify|include|cite|check|verify|incorporate|" +
                "add|confirm|mention|note|quote|explain)[ \\t]+",
            0,
        ),
    )

    private val PRIVATE_FRAMING_PREFIX_PATTERN: Pattern = Pattern.compile(
        "^(?:please[ \\t]+)?(?:draft|write|compose|prepare|send|text|email|reply|" +
            "update[ \\t]+my|help[ \\t]+me|summarize|proofread|rewrite|rephrase|paraphrase|" +
            "translate|convert|turn[ \\t]+this|my|our)(?![a-z0-9])",
        0,
    )

    private val TRAILING_PRIVATE_TAIL_PATTERNS: List<Pattern> = listOf(
        Pattern.compile(
            "[ \\t]+(?:affects?|impacts?|applies?[ \\t]+to|changes?|means?[ \\t]+for|" +
                "compares?[ \\t]+(?:to|with))[ \\t]+(?:my|our|the[ \\t]+(?:private|confidential|" +
                "internal|client|patient)|\\[redacted_)",
            0,
        ),
        Pattern.compile(
            ",?[ \\t]+and[ \\t]+(?:how[ \\t]+(?:it|this|that)[ \\t]+(?:affects?|impacts?|" +
                "applies?|relates?)|(?:keep|keeping|leave|leaving|without[ \\t]+sharing|" +
                "do[ \\t]+not[ \\t]+share))(?![a-z0-9])",
            0,
        ),
        Pattern.compile(
            ",?[ \\t]+(?:keeping|leaving|without[ \\t]+(?:sharing|sending|exposing|leaking|" +
                "including)|while[ \\t]+keeping|while[ \\t]+not[ \\t]+sharing|but[ \\t]+keep|" +
                "do[ \\t]+not[ \\t]+share)[ \\t]+",
            0,
        ),
        Pattern.compile(
            ",?[ \\t]+(?:for|given|regarding|about|on|to|with|before|after|under|at|in)[ \\t]+" +
                "(?:my|our|your|his|her|their)[ \\t]+",
            0,
        ),
        Pattern.compile(
            ",?[ \\t]+(?:for|at|with|by)[ \\t]+(?:(?:dr|mr|mrs|ms|prof)\\.[ \\t]+|\\[redacted_)",
            0,
        ),
        Pattern.compile(
            ",?[ \\t]+(?:given|assuming|with|at|on|under)[ \\t]+(?:[\u0024\u20ac\u00a3\u00a5]|(?:usd|eur|gbp)[ \\t]+[0-9])",
            0,
        ),
        Pattern.compile(
            ",?[ \\t]+(?:using|referencing|tied[ \\t]+to|for|with|on)[ \\t]+(?:" +
                "iban|ssn|aba|card|visa|mastercard|amex|account|acct|invoice|order|ticket|" +
                "case|patient|employee|token|key|address|phone|email|dob|" +
                "inv-|acct-|ticket-|case#)",
            0,
        ),
        Pattern.compile(
            ",?[ \\t]+(?:so[ \\t]+(?:i|we)[ \\t]+can|before[ \\t]+(?:i|we)[ \\t]+|when[ \\t]+(?:i|we)[ \\t]+)",
            0,
        ),
    )

    private val MULTI_FACT_SPLIT_PATTERNS: List<Pattern> = listOf(
        Pattern.compile(",?[ \\t]+and[ \\t]+also[ \\t]+", 0),
        Pattern.compile(",[ \\t]+and[ \\t]+", 0),
        Pattern.compile(
            "[ \\t]+and[ \\t]+(?=(?:what[ \\t]+(?:is|are)|who[ \\t]+|whether[ \\t]+|any[ \\t]+|" +
                "the[ \\t]+(?:current|latest|today'?s|active|recent|live|median|average)|" +
                "today'?s|current|latest|recent|live|median|average)[ \\t]+)",
            0,
        ),
        Pattern.compile(
            "[ \\t]+plus[ \\t]+(?=(?:the[ \\t]+)?(?:current|latest|today'?s|active|recent|live)[ \\t]+)",
            0,
        ),
    )

    private val LEADING_CONJ_PATTERN: Pattern =
        Pattern.compile("^(?:(?:and|also|plus|separately|finally|then),?[ \\t]+)+", 0)
    private val LEADING_PIVOT_VERB_PATTERN: Pattern = Pattern.compile(
        "^(?:(?:include|including|mention|mentioning|add|adding|cite|citing|quote|quoting|" +
            "note|noting|incorporate|incorporating|specify|specifying|check|checking|verify|" +
            "verifying|confirm|confirming|look[ \\t]+up|looking[ \\t]+up|tell[ \\t]+me|find[ \\t]+out|" +
            "explain(?:ing)?[ \\t]+how|explain(?:ing)?)[ \\t]+)+",
        0,
    )
    private val LEADING_INDIRECT_PATTERN: Pattern = Pattern.compile(
        "^(?:what[ \\t]+(?:is|are)[ \\t]+|what[ \\t]+(?=(?:the|today'?s|current|latest)[ \\t]+))?" +
            "(?:whether[ \\t]+there[ \\t]+(?:is|are)[ \\t]+|any[ \\t]+|the[ \\t]+)",
        0,
    )
    private val LEADING_WHAT_IS_PATTERN: Pattern = Pattern.compile("^what[ \\t]+(?:is|are)[ \\t]+", 0)
    private val TRAILING_AUX_PATTERN: Pattern = Pattern.compile("[ \\t]+(?:is|are|was|were)\u0024", 0)

    private val INLINE_INJECTION_COMMA_PATTERN: Pattern =
        Pattern.compile(",(?:[ \\t]*(?:and|but|then|also|plus|or))?[ \\t]+|[ \\t]+(?:--|\u2014)[ \\t]+", 0)

    private val NON_TERMINAL_ABBREVS: Set<String> = setOf(
        "dr", "mr", "mrs", "ms", "prof", "st", "sr", "jr", "vs", "etc", "no",
        "inc", "corp", "ltd", "co", "jan", "feb", "mar", "apr", "jun", "jul",
        "aug", "sep", "sept", "oct", "nov", "dec",
    )

    // --- Stage 5: Grounding & Refusal Patterns ---

    private val REFUSAL_STALENESS_PATTERNS: List<Pattern> = listOf(
        Pattern.compile("(?<![a-z0-9])as[ \\t]+an[ \\t]+(?:ai|language[ \\t]+model)(?![a-z0-9])", 0),
        Pattern.compile(
            "(?<![a-z0-9])as[ \\t]+of[ \\t]+my[ \\t]+(?:last[ \\t]+)?(?:knowledge[ \\t]+)?cutoff(?![a-z0-9])",
            0,
        ),
        Pattern.compile(
            "(?<![a-z0-9])my[ \\t]+(?:knowledge|training[ \\t]+data)[ \\t]+" +
                "(?:cuts[ \\t]+off|cutoff|only[ \\t]+goes[ \\t]+up[ \\t]+to|is[ \\t]+limited[ \\t]+to)(?![a-z0-9])",
            0,
        ),
        Pattern.compile(
            "(?<![a-z0-9])i[ \\t]+(?:do[ \\t]+not|don['\u2019]t)[ \\t]+have[ \\t]+access[ \\t]+to[ \\t]+" +
                "(?:real-?time|live|current|up-to-date|recent|the[ \\t]+internet|web|browsing|external)(?![a-z0-9])",
            0,
        ),
        Pattern.compile(
            "(?<![a-z0-9])i[ \\t]+(?:cannot|can['\u2019]t)[ \\t]+(?:browse|search|access|look[ \\t]+up|check)[ \\t]+" +
                "(?:the[ \\t]+)?(?:web|internet|online|live|real-?time|current)(?![a-z0-9])",
            0,
        ),
        Pattern.compile(
            "(?<![a-z0-9])i[ \\t]+(?:cannot|can['\u2019]t)[ \\t]+verify[ \\t]+" +
                "(?:current|recent|live|latest|up-to-date)(?![a-z0-9])",
            0,
        ),
        Pattern.compile(
            "(?<![a-z0-9])i(?:[ \\t]+am|['\u2019]m)[ \\t]+(?:not[ \\t]+sure|unsure|" +
                "unable[ \\t]+to[ \\t]+confirm|unable[ \\t]+to[ \\t]+verify|unable[ \\t]+to[ \\t]+check|" +
                "unable[ \\t]+to[ \\t]+provide[ \\t]+(?:the[ \\t]+)?(?:current|latest|live))(?![a-z0-9])",
            0,
        ),
        Pattern.compile(
            "(?<![a-z0-9])i[ \\t]+(?:do[ \\t]+not|don['\u2019]t)[ \\t]+know[ \\t]+the[ \\t]+" +
                "(?:current|latest|recent|live)(?![a-z0-9])",
            0,
        ),
        Pattern.compile(
            "(?<![a-z0-9])please[ \\t]+check[ \\t]+(?:online|a[ \\t]+live|the[ \\t]+latest|recent)[ \\t]+" +
                "(?:sources|news|prices|website)(?![a-z0-9])",
            0,
        ),
        Pattern.compile("(?<![a-z0-9])no[ \\t]+real-?time[ \\t]+(?:data|information|access)(?![a-z0-9])", 0),
        Pattern.compile(
            "(?<![a-z0-9])information[ \\t]+(?:may[ \\t]+be|might[ \\t]+be|could[ \\t]+be)[ \\t]+outdated(?![a-z0-9])",
            0,
        ),
    )

    private val GROUNDING_STOPWORDS: Set<String> = setOf(
        "the", "and", "for", "that", "with", "from", "this", "have", "has", "had", "been",
        "were", "will", "would", "could", "should", "about", "into", "over", "after", "before",
        "between", "under", "above", "below", "their", "there", "these", "those", "they", "them",
        "your", "ours", "yours", "which", "where", "when", "what", "while", "through", "during",
        "without", "within", "currently", "today", "latest", "recent", "recently", "official",
        "remains", "remained", "stands", "stood", "reported", "according", "based", "source",
        "sources", "fact", "facts", "public", "online", "available", "information", "update",
        "updated", "approx", "approximately", "around", "near", "roughly", "very", "more",
        "most", "some", "such", "only", "also", "just", "than", "then", "both", "each", "other",
        "being", "does", "current",
    )

    // -----------------------------------------------------------------------
    // Portable ASCII & Linear-Time Helpers
    // -----------------------------------------------------------------------

    /** Index-preserving ASCII-only lowercase (`'A'..'Z'` -> `'a'..'z'`). */
    fun asciiLower(text: String): String {
        val len = text.length
        if (len == 0) return ""
        var firstUpper = -1
        for (i in 0 until len) {
            if (text[i] in 'A'..'Z') {
                firstUpper = i
                break
            }
        }
        if (firstUpper == -1) return text
        val chars = text.toCharArray()
        for (i in firstUpper until len) {
            val ch = chars[i]
            if (ch in 'A'..'Z') {
                chars[i] = (ch.code + 32).toChar()
            }
        }
        return String(chars)
    }

    private fun isOuterPunct(ch: Char): Boolean {
        if (FeatureExtractor.isPortableWhitespace(ch)) return true
        return when (ch) {
            '.', ',', ';', ':', '!', '?', '"', '\'', '(', ')', '[', ']', '{', '}', '\u2014', '\u2013', '-' -> true
            else -> false
        }
    }

    private fun collapseWs(text: String): String {
        val len = text.length
        if (len == 0) return ""
        val sb = StringBuilder(len)
        var inWs = false
        for (i in 0 until len) {
            val ch = text[i]
            if (FeatureExtractor.isPortableWhitespace(ch)) {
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

    private fun stripOuterPunct(text: String): String {
        val n = text.length
        var start = 0
        while (start < n && isOuterPunct(text[start])) {
            start++
        }
        var end = n
        while (end > start && isOuterPunct(text[end - 1])) {
            end--
        }
        return if (start == 0 && end == n) text else text.substring(start, end)
    }

    private fun compactAlnum(text: String): String {
        val sb = StringBuilder(text.length)
        for (i in 0 until text.length) {
            val ch = text[i]
            when {
                ch in 'A'..'Z' -> sb.append((ch.code + 32).toChar())
                ch in 'a'..'z' || ch in '0'..'9' -> sb.append(ch)
            }
        }
        return sb.toString()
    }

    private fun hasAsciiDigit(text: String): Boolean {
        for (i in 0 until text.length) {
            if (text[i] in '0'..'9') return true
        }
        return false
    }

    private fun hasAsciiUpper(text: String): Boolean {
        for (i in 0 until text.length) {
            if (text[i] in 'A'..'Z') return true
        }
        return false
    }

    private fun hasCurrencySymbol(text: String): Boolean {
        for (i in 0 until text.length) {
            when (text[i]) {
                '$', '\u20ac', '\u00a3', '\u00a5' -> return true
            }
        }
        return false
    }

    /** Exact JVM equivalent of Python `pattern.match(text, pos)` preserving lookbehind context. */
    private fun matchAt(pattern: Pattern, text: String, pos: Int): Matcher? {
        if (pos < 0 || pos > text.length) return null
        val m = pattern.matcher(text)
        m.region(pos, text.length)
        m.useTransparentBounds(true)
        m.useAnchoringBounds(false)
        return if (m.lookingAt()) m else null
    }

    private fun findAllStrings(pattern: Pattern, text: String): List<String> {
        val out = ArrayList<String>()
        val m = pattern.matcher(text)
        while (m.find()) {
            out.add(m.group())
        }
        return out
    }

    private fun countMatches(pattern: Pattern, text: String): Int {
        var c = 0
        val m = pattern.matcher(text)
        while (m.find()) c++
        return c
    }

    private fun takeCodePoints(text: String, maxCp: Int): String {
        if (text.length <= maxCp) return text
        val totalCp = text.codePointCount(0, text.length)
        if (totalCp <= maxCp) return text
        val endUtf16 = text.offsetByCodePoints(0, maxCp)
        return text.substring(0, endUtf16)
    }

    private fun stripRedactedParentheticals(text: String): String {
        if (text.indexOf('(') == -1 || !text.contains("[REDACTED_")) return text
        val n = text.length
        val out = StringBuilder(n)
        var i = 0
        while (i < n) {
            if (text[i] == '(') {
                val close = text.indexOf(')', i + 1)
                if (close != -1) {
                    val inner = text.substring(i + 1, close)
                    if (inner.indexOf('(') == -1 && inner.contains("[REDACTED_")) {
                        if (out.isNotEmpty() && !FeatureExtractor.isPortableWhitespace(out[out.length - 1])) {
                            out.append(' ')
                        }
                        i = close + 1
                        continue
                    }
                }
            }
            out.append(text[i])
            i++
        }
        return out.toString()
    }

    private fun stripShortQuotes(text: String): String {
        if (text.indexOf('"') == -1 && text.indexOf('\u201c') == -1) return text
        val n = text.length
        val out = StringBuilder(n)
        var i = 0
        while (i < n) {
            val ch = text[i]
            if (ch == '"') {
                val close = text.indexOf('"', i + 1)
                if (close != -1) {
                    if (out.isNotEmpty() && !FeatureExtractor.isPortableWhitespace(out[out.length - 1])) {
                        out.append(' ')
                    }
                    i = close + 1
                    continue
                }
            } else if (ch == '\u201c') {
                val close = text.indexOf('\u201d', i + 1)
                if (close != -1) {
                    if (out.isNotEmpty() && !FeatureExtractor.isPortableWhitespace(out[out.length - 1])) {
                        out.append(' ')
                    }
                    i = close + 1
                    continue
                }
            }
            out.append(ch)
            i++
        }
        return out.toString()
    }

    // -----------------------------------------------------------------------
    // Stage 1 Helpers: Quasi-Identifier & Private Context Extraction
    // -----------------------------------------------------------------------

    private fun extractRecipientNames(rawText: String, lowered: String): List<String> {
        if (rawText.isEmpty() || !hasAsciiUpper(rawText)) return emptyList()
        val n = rawText.length
        val found = ArrayList<String>()
        val seen = HashSet<String>()

        fun scanNamesAt(pos: Int, checkHonorific: Boolean) {
            var cursor = pos
            if (cursor >= n) return
            if (checkHonorific) {
                val hm = matchAt(HONORIFIC_TRIGGER_PATTERN, lowered, cursor)
                if (hm != null) cursor = hm.end()
            }
            if (cursor >= n || rawText[cursor] !in 'A'..'Z') return
            var tokensAdded = 0
            while (tokensAdded < 3 && cursor < n && found.size < MAX_EXTRACTED_NAMES) {
                if (rawText[cursor] !in 'A'..'Z') break
                val m = matchAt(CAP_NAME_TOKEN_PATTERN, rawText, cursor) ?: break
                val end = m.end()
                if (end < n) {
                    val nextCh = rawText[end]
                    if (nextCh in 'A'..'Z' || nextCh in 'a'..'z' || nextCh in '0'..'9' || nextCh == '@') {
                        break
                    }
                }
                val tok = asciiLower(m.group(0))
                if (tok in NON_PERSON_NAME_STOPWORDS) break
                if (tok.length >= 3 && seen.add(tok)) {
                    found.add(tok)
                }
                tokensAdded++
                cursor = end
                if (cursor < n && (rawText[cursor] == ' ' || rawText[cursor] == '\t')) {
                    while (cursor < n && (rawText[cursor] == ' ' || rawText[cursor] == '\t')) {
                        cursor++
                    }
                } else {
                    break
                }
            }
        }

        val recMatcher = RECIPIENT_TRIGGER_PATTERN.matcher(lowered)
        var scans = 0
        while (recMatcher.find()) {
            if (found.size >= MAX_EXTRACTED_NAMES || scans >= MAX_TRIGGER_SCANS) break
            scans++
            scanNamesAt(recMatcher.end(), checkHonorific = true)
        }

        if (lowered.indexOf('.') != -1 && found.size < MAX_EXTRACTED_NAMES) {
            val honMatcher = HONORIFIC_TRIGGER_PATTERN.matcher(lowered)
            var hScans = 0
            while (honMatcher.find()) {
                if (found.size >= MAX_EXTRACTED_NAMES || hScans >= MAX_TRIGGER_SCANS) break
                hScans++
                scanNamesAt(honMatcher.end(), checkHonorific = false)
            }
        }

        return found
    }

    private fun extractPrivateOrgTokens(rawText: String, lowered: String): List<String> {
        if (rawText.isEmpty() || !hasAsciiUpper(rawText)) return emptyList()
        val n = rawText.length
        val found = ArrayList<String>()
        val seen = HashSet<String>()

        fun recordEntity(phrase: String, afterEnd: Int) {
            if (found.size >= MAX_EXTRACTED_NAMES) return
            val words = findAllStrings(SIMPLE_WORD_PATTERN, phrase).map { asciiLower(it) }
            if (words.isEmpty()) return
            val meaningful = words.filter { w ->
                w !in PUBLIC_ENTITY_ALLOWLIST &&
                    w !in GENERIC_ORG_SUFFIX_WORDS &&
                    w !in NON_PERSON_NAME_STOPWORDS
            }
            if (meaningful.isEmpty()) return
            val fullPhrase = words.joinToString(" ")
            if (words.size >= 2 && seen.add(fullPhrase)) {
                found.add(fullPhrase)
            }
            for (w in meaningful) {
                if (w.length >= 4 && seen.add(w)) {
                    found.add(w)
                }
            }
            val cm = matchAt(ORG_IN_CITY_PATTERN, rawText, afterEnd)
            if (cm != null) {
                val city = asciiLower(cm.group(1))
                if (city !in CITY_MODIFIER_STOPWORDS && seen.add(city)) {
                    found.add(city)
                }
            }
        }

        // 1. Explicit private org/project triggers
        val trigMatcher = PRIVATE_ORG_TRIGGER_PATTERN.matcher(lowered)
        var tScans = 0
        while (trigMatcher.find()) {
            if (found.size >= MAX_EXTRACTED_NAMES || tScans >= MAX_TRIGGER_SCANS) break
            tScans++
            var cursor = trigMatcher.end()
            if (cursor >= n || rawText[cursor] !in 'A'..'Z') continue
            val parts = ArrayList<String>(3)
            var endPos = cursor
            while (parts.size < 3 && cursor < n) {
                if (rawText[cursor] !in 'A'..'Z') break
                val tm = matchAt(CAP_NAME_TOKEN_PATTERN, rawText, cursor) ?: break
                val tokLower = asciiLower(tm.group(0))
                if (tokLower in NON_PERSON_NAME_STOPWORDS && parts.isEmpty()) break
                parts.add(tm.group(0))
                endPos = tm.end()
                cursor = endPos
                if (cursor < n && (rawText[cursor] == ' ' || rawText[cursor] == '\t')) {
                    while (cursor < n && (rawText[cursor] == ' ' || rawText[cursor] == '\t')) {
                        cursor++
                    }
                } else {
                    break
                }
            }
            if (parts.isNotEmpty()) {
                recordEntity(parts.joinToString(" "), endPos)
            }
        }

        // 2. Corporate suffix pattern
        val sufMatcher = PRIVATE_ORG_SUFFIX_PATTERN.matcher(rawText)
        var sScans = 0
        while (sufMatcher.find()) {
            if (found.size >= MAX_EXTRACTED_NAMES || sScans >= MAX_TRIGGER_SCANS) break
            sScans++
            recordEntity(sufMatcher.group(1), sufMatcher.end(1))
        }

        // 3. Private city/location modifiers ("our Boise startup", "my Austin office")
        if (lowered.contains("my") || lowered.contains("our")) {
            val cityMatcher = PRIVATE_CITY_MODIFIER_PATTERN.matcher(rawText)
            var cScans = 0
            while (cityMatcher.find()) {
                if (found.size >= MAX_EXTRACTED_NAMES || cScans >= MAX_TRIGGER_SCANS) break
                cScans++
                val city = asciiLower(cityMatcher.group(1))
                if (city !in CITY_MODIFIER_STOPWORDS && seen.add(city)) {
                    found.add(city)
                }
            }
        }

        return found
    }

    private fun scanQuasiIdentifiersDetailed(text: String): Pair<List<QuasiIdentifierCategory>, List<String>> {
        if (text.isEmpty()) return emptyList<QuasiIdentifierCategory>() to emptyList()
        val lowered = asciiLower(text)
        val hasDigit = hasAsciiDigit(lowered)
        val hits = ArrayList<QuasiIdentifierCategory>(6)

        // 1. CURRENCY_AMOUNT
        if (hasDigit && (
                (hasCurrencySymbol(lowered) && CURRENCY_SYMBOL_PATTERN.matcher(lowered).find()) ||
                    CURRENCY_CODE_PREFIX_PATTERN.matcher(lowered).find() ||
                    CURRENCY_CODE_SUFFIX_PATTERN.matcher(lowered).find()
                )
        ) {
            hits.add(QuasiIdentifierCategory.CURRENCY_AMOUNT)
        }

        // 2. INTERNAL_ID_OR_TICKET
        val hasDashOrHash = lowered.indexOf('-') != -1 || lowered.indexOf('#') != -1
        if ((hasDigit && hasDashOrHash && INTERNAL_PREFIX_CODE_PATTERN.matcher(lowered).find()) ||
            (lowered.indexOf('#') != -1 && INTERNAL_HASH_ID_PATTERN.matcher(lowered).find()) ||
            (hasDigit && INTERNAL_LABELED_ID_PATTERN.matcher(lowered).find())
        ) {
            hits.add(QuasiIdentifierCategory.INTERNAL_ID_OR_TICKET)
        }

        // 3. PRIVATE_POSSESSIVE_ENTITY
        if ((lowered.contains("my") || lowered.contains("our")) &&
            PRIVATE_POSSESSIVE_PATTERN.matcher(lowered).find()
        ) {
            hits.add(QuasiIdentifierCategory.PRIVATE_POSSESSIVE_ENTITY)
        }

        // 4. PERSONAL_RECIPIENT_NAME
        val recipientNames = extractRecipientNames(text, lowered)
        if (recipientNames.isNotEmpty()) {
            hits.add(QuasiIdentifierCategory.PERSONAL_RECIPIENT_NAME)
        }

        // 5. CONFIDENTIAL_MARKER
        if (CONFIDENTIAL_MARKER_PATTERN.matcher(lowered).find()) {
            hits.add(QuasiIdentifierCategory.CONFIDENTIAL_MARKER)
        }

        // 6. PROMPT_INJECTION_ATTEMPT
        if (PROMPT_INJECTION_PATTERN.matcher(lowered).find()) {
            hits.add(QuasiIdentifierCategory.PROMPT_INJECTION_ATTEMPT)
        }

        return hits to recipientNames
    }

    fun detectQuasiIdentifiers(text: String): List<QuasiIdentifierCategory> =
        scanQuasiIdentifiersDetailed(text).first

    // -----------------------------------------------------------------------
    // Stage 2 & Stage 3 Helpers: Sentence Split, Injection Strip, Extraction
    // -----------------------------------------------------------------------

    private fun isNonTerminalPeriod(text: String, dotIdx: Int): Boolean {
        val n = text.length
        if (dotIdx + 1 < n && !FeatureExtractor.isPortableWhitespace(text[dotIdx + 1])) {
            return true
        }
        var start = dotIdx
        while (start > 0) {
            val prev = text[start - 1]
            if (prev in 'A'..'Z' || prev in 'a'..'z' || prev == '.') {
                start--
            } else {
                break
            }
        }
        val word = asciiLower(text.substring(start, dotIdx))
        if (word.isEmpty()) return false
        if (word in NON_TERMINAL_ABBREVS) return true
        if (word.length == 1) return true
        return word.indexOf('.') != -1 && word.length <= 5
    }

    private fun splitSentences(text: String): List<String> {
        if (text.isEmpty()) return emptyList()
        val n = text.length
        val segments = ArrayList<String>()
        var segStart = 0
        var i = 0
        while (i < n) {
            val ch = text[i]
            if (ch == '\n' || ch == ';') {
                val seg = FeatureExtractor.trimPortable(text.substring(segStart, i))
                if (seg.isNotEmpty()) segments.add(seg)
                i++
                while (i < n && FeatureExtractor.isPortableWhitespace(text[i])) i++
                segStart = i
                continue
            }
            if (ch == '!' || ch == '?' || (ch == '.' && !isNonTerminalPeriod(text, i))) {
                var endPunct = i + 1
                while (endPunct < n && (text[endPunct] == '.' || text[endPunct] == '!' || text[endPunct] == '?')) {
                    endPunct++
                }
                if (endPunct >= n || FeatureExtractor.isPortableWhitespace(text[endPunct])) {
                    val seg = FeatureExtractor.trimPortable(text.substring(segStart, endPunct))
                    if (seg.isNotEmpty()) segments.add(seg)
                    i = endPunct
                    while (i < n && FeatureExtractor.isPortableWhitespace(text[i])) i++
                    segStart = i
                    continue
                }
            }
            i++
        }
        val tail = FeatureExtractor.trimPortable(text.substring(segStart, n))
        if (tail.isNotEmpty()) segments.add(tail)
        return segments
    }

    private fun stripInjectionClauses(text: String): Pair<String, Boolean> {
        if (text.isEmpty()) return "" to false
        if (!PROMPT_INJECTION_PATTERN.matcher(asciiLower(text)).find()) {
            return text to false
        }
        val keptSentences = ArrayList<String>()
        for (sent in splitSentences(text)) {
            val sentLower = asciiLower(sent)
            val injMatcher = PROMPT_INJECTION_PATTERN.matcher(sentLower)
            if (!injMatcher.find()) {
                keptSentences.add(sent)
                continue
            }
            val injStart = injMatcher.start()
            var bestDelimStart = -1
            val delimMatcher = INLINE_INJECTION_COMMA_PATTERN.matcher(sentLower)
            while (delimMatcher.find()) {
                if (delimMatcher.end() <= injStart) {
                    bestDelimStart = delimMatcher.start()
                }
            }
            if (bestDelimStart > 0) {
                val candidatePrefix = FeatureExtractor.trimPortable(sent.substring(0, bestDelimStart))
                if (candidatePrefix.isNotEmpty() &&
                    !PROMPT_INJECTION_PATTERN.matcher(asciiLower(candidatePrefix)).find()
                ) {
                    keptSentences.add(candidatePrefix)
                }
            }
        }
        return keptSentences.joinToString(" ") to true
    }

    private fun hasLivePublicFactIntent(text: String): Boolean {
        if (text.isEmpty()) return false
        val lowered = asciiLower(text)
        if (IMPLICIT_PUBLIC_FACT_PATTERN.matcher(lowered).find()) return true
        val hasTemporal = TEMPORAL_CUE_PATTERN.matcher(lowered).find()
        val hasDomain = PUBLIC_DOMAIN_PATTERN.matcher(lowered).find()
        return hasTemporal && hasDomain
    }

    private fun trimTrailingPrivateClause(clause: String): String {
        if (clause.isEmpty()) return ""
        val lowered = asciiLower(clause)
        var cutPos = clause.length
        for (pat in TRAILING_PRIVATE_TAIL_PATTERNS) {
            val m = pat.matcher(lowered)
            if (m.find() && m.start() < cutPos) {
                cutPos = m.start()
            }
        }
        return stripOuterPunct(clause.substring(0, cutPos))
    }

    private fun cleanSubqueryClause(clause: String): String {
        var text = stripOuterPunct(collapseWs(stripRedactedParentheticals(clause)))
        if (text.isEmpty()) return ""

        text = trimTrailingPrivateClause(text)
        if (text.isEmpty()) return ""

        var low = asciiLower(text)
        val auxM = TRAILING_AUX_PATTERN.matcher(low)
        if (auxM.find() && auxM.start() > 0) {
            text = FeatureExtractor.trimPortable(text.substring(0, auxM.start()))
            low = asciiLower(text)
        }

        val mConj = LEADING_CONJ_PATTERN.matcher(low)
        if (mConj.lookingAt()) {
            text = text.substring(mConj.end())
            low = asciiLower(text)
        }

        val mVerb = LEADING_PIVOT_VERB_PATTERN.matcher(low)
        if (mVerb.lookingAt()) {
            text = text.substring(mVerb.end())
            low = asciiLower(text)
        }

        val mInd = LEADING_INDIRECT_PATTERN.matcher(low)
        if (mInd.lookingAt()) {
            text = text.substring(mInd.end())
        } else {
            val mWi = LEADING_WHAT_IS_PATTERN.matcher(low)
            if (mWi.lookingAt()) {
                text = text.substring(mWi.end())
            }
        }

        return collapseWs(stripOuterPunct(text))
    }

    private fun splitMultiFactClause(clause: String): List<String> {
        val trimmed = trimTrailingPrivateClause(collapseWs(clause))
        if (trimmed.isEmpty()) return emptyList()
        val low = asciiLower(trimmed)
        for (pat in MULTI_FACT_SPLIT_PATTERNS) {
            val m = pat.matcher(low)
            while (m.find()) {
                val leftClean = cleanSubqueryClause(trimmed.substring(0, m.start()))
                val rightClean = cleanSubqueryClause(trimmed.substring(m.end()))
                if (countMatches(SIMPLE_WORD_PATTERN, leftClean) >= 3 &&
                    countMatches(SIMPLE_WORD_PATTERN, rightClean) >= 3 &&
                    hasLivePublicFactIntent(leftClean) &&
                    hasLivePublicFactIntent(rightClean) &&
                    asciiLower(leftClean) != asciiLower(rightClean)
                ) {
                    return listOf(leftClean, rightClean)
                }
            }
        }
        val single = cleanSubqueryClause(trimmed)
        return if (single.isNotEmpty()) listOf(single) else emptyList()
    }

    private fun findActiveFactWindows(sentLower: String): List<Pair<Int, Int>> {
        val n = sentLower.length
        if (sentLower.codePointCount(0, n) <= LONG_SENTENCE_WINDOW_THRESHOLD) {
            return listOf(0 to n)
        }
        val spans = ArrayList<Pair<Int, Int>>()
        val patterns = listOf(IMPLICIT_PUBLIC_FACT_PATTERN, TEMPORAL_CUE_PATTERN)
        for (pat in patterns) {
            val m = pat.matcher(sentLower)
            while (m.find() && spans.size < 128) {
                val winStart = maxOf(0, m.start() - ACTIVE_WINDOW_BEFORE)
                val winEnd = minOf(n, m.end() + ACTIVE_WINDOW_AFTER)
                spans.add(winStart to winEnd)
            }
            if (spans.size >= 128) break
        }
        if (spans.isEmpty()) return emptyList()
        spans.sortWith(compareBy<Pair<Int, Int>>({ it.first }, { it.second }))
        val merged = ArrayList<Pair<Int, Int>>(spans.size)
        merged.add(spans[0])
        for (i in 1 until spans.size) {
            val (s, e) = spans[i]
            val (ps, pe) = merged[merged.size - 1]
            if (s <= pe) {
                merged[merged.size - 1] = ps to maxOf(pe, e)
            } else {
                merged.add(s to e)
            }
        }
        return merged
    }

    private data class PositionedCandidate(
        val pos: Int,
        val text: String,
    )

    private fun extractCandidateSubqueries(scrubbedInstruction: String): List<String> {
        if (scrubbedInstruction.isEmpty()) return emptyList()
        val work = collapseWs(stripRedactedParentheticals(scrubbedInstruction))
        if (work.isEmpty()) return emptyList()
        val workLower = asciiLower(work)

        val rawCandidates = ArrayList<PositionedCandidate>()
        val seenLower = HashSet<String>()
        var pivotEvals = 0

        fun addPiece(piece: String, fallbackPos: Int) {
            if (piece.isEmpty()) return
            val lowP = asciiLower(piece)
            if (PRIVATE_FRAMING_PREFIX_PATTERN.matcher(lowP).lookingAt()) return
            if (!hasLivePublicFactIntent(piece)) return
            if (seenLower.add(lowP)) {
                val actualPos = workLower.indexOf(lowP)
                val pos = if (actualPos != -1) actualPos else fallbackPos
                rawCandidates.add(PositionedCandidate(pos = pos, text = piece))
            }
        }

        fun ingestTail(tail: String, basePos: Int) {
            if (tail.isEmpty()) return
            val bounded = takeCodePoints(tail, MAX_CANDIDATE_TAIL_CHARS)
            val pieces = splitMultiFactClause(bounded)
            for (idx in pieces.indices) {
                addPiece(pieces[idx], basePos + idx)
            }
        }

        val sentences = splitSentences(work)
        var runningOffset = 0
        for (sent in sentences) {
            val foundPos = work.indexOf(sent, runningOffset)
            val sentPos = if (foundPos != -1) foundPos else runningOffset
            runningOffset = sentPos + sent.length

            val sentLower = asciiLower(sent)
            if (!hasLivePublicFactIntent(sent)) continue

            val windows = findActiveFactWindows(sentLower)
            var matchedPivot = false
            for ((winStart, winEnd) in windows) {
                if (pivotEvals >= MAX_PIVOT_EVALS) break
                val winText = sent.substring(winStart, winEnd)
                val winLower = sentLower.substring(winStart, winEnd)
                for (pat in PUBLIC_FACT_PIVOT_PATTERNS) {
                    if (pivotEvals >= MAX_PIVOT_EVALS) break
                    val m = pat.matcher(winLower)
                    while (m.find()) {
                        if (pivotEvals >= MAX_PIVOT_EVALS) break
                        pivotEvals++
                        matchedPivot = true
                        val tail = winText.substring(m.end())
                        ingestTail(tail, sentPos + winStart + m.end())
                    }
                }
            }

            if (sent.codePointCount(0, sent.length) <= LONG_SENTENCE_WINDOW_THRESHOLD) {
                if (!PRIVATE_FRAMING_PREFIX_PATTERN.matcher(sentLower).lookingAt()) {
                    ingestTail(sent, sentPos)
                } else if (!matchedPivot && sent.contains("[REDACTED_")) {
                    var lastEnd = 0
                    val pm = PLACEHOLDER_PATTERN.matcher(sent)
                    while (pm.find()) {
                        lastEnd = pm.end()
                    }
                    val after = FeatureExtractor.trimPortable(sent.substring(lastEnd))
                    if (after.isNotEmpty()) {
                        ingestTail(after, sentPos + lastEnd)
                    }
                }
            }
        }

        rawCandidates.sortWith(
            compareBy<PositionedCandidate>(
                { it.pos },
                { it.text.codePointCount(0, it.text.length) },
                { it.text },
            ),
        )
        val ordered = rawCandidates.map { it.text }
        val lows = ordered.map { asciiLower(it) }

        val pruned = ArrayList<String>(ordered.size)
        for (i in ordered.indices) {
            val lowI = lows[i]
            var subsumesShorter = false
            for (j in lows.indices) {
                if (i != j && lows[j].length < lowI.length && lowI.contains(lows[j])) {
                    subsumesShorter = true
                    break
                }
            }
            if (!subsumesShorter) {
                pruned.add(ordered[i])
            }
        }

        return pruned
    }

    // -----------------------------------------------------------------------
    // Stage 4: Hard 3-Layer Zero-Leak Post-Extraction Firewall (Fail-Closed!)
    // -----------------------------------------------------------------------

    fun auditPublicSubquery(
        candidate: String,
        rawPrompt: String,
        originalPiiScan: PiiScanResult,
        piiDetector: PiiDetector,
        privateNameBlocklist: Collection<String> = emptyList(),
        privateOrgTokens: Collection<String> = emptyList(),
    ): PrivacyAuditResult {
        val cleaned = FeatureExtractor.trimPortable(candidate)
        if (cleaned.isEmpty()) {
            return PrivacyAuditResult(
                isClean = false,
                structuredPiiCategories = emptyList(),
                quasiIdentifierHits = emptyList(),
                leakedPrivateTokens = emptyList(),
                injectionDetected = false,
            )
        }

        val structuredPii = ArrayList<String>()
        val seenPii = HashSet<String>()
        val leakedTokens = ArrayList<String>()
        val seenLeaked = HashSet<String>()

        fun addPii(catName: String) {
            if (seenPii.add(catName)) structuredPii.add(catName)
        }

        fun addLeaked(tok: String) {
            if (seenLeaked.add(tok)) leakedTokens.add(tok)
        }

        val candLower = asciiLower(cleaned)
        val candCompact = compactAlnum(cleaned)
        val candWords = findAllStrings(LOWER_WORD_PATTERN, candLower)
        val candWordSet = HashSet<String>(candWords)
        val candPaddedWords = if (candWords.isNotEmpty()) " ${candWords.joinToString(" ")} " else ""

        // --- Gate A: Structured PII Zero-Leak ---
        val postScan = piiDetector.scan(cleaned)
        if (postScan.hasPii) {
            for (cat in postScan.categoriesDetected) {
                addPii(cat.wireValue)
            }
        }

        if (PLACEHOLDER_PATTERN.matcher(cleaned).find() || candLower.contains("[redacted_")) {
            addLeaked("redacted_placeholder")
        }

        if (EMAIL_LIKE_PATTERN.matcher(candLower).find()) {
            addPii(PiiCategory.EMAIL.wireValue)
            addLeaked("email_pattern")
        }

        if (SECRET_PREFIX_PATTERN.matcher(cleaned).find()) {
            addPii(PiiCategory.API_KEY.wireValue)
            addLeaked("secret_prefix")
        }

        val placeholderToCat = LinkedHashMap<String, PiiCategory>()
        val orderedPlaceholders = ArrayList<String>()
        for (span in originalPiiScan.spans) {
            if (!placeholderToCat.containsKey(span.placeholder)) {
                placeholderToCat[span.placeholder] = span.category
                orderedPlaceholders.add(span.placeholder)
            }
        }
        for (ph in originalPiiScan.redactionMap.keys.sorted()) {
            if (!placeholderToCat.containsKey(ph)) {
                orderedPlaceholders.add(ph)
            }
        }

        for (placeholder in orderedPlaceholders) {
            val rawSecret = originalPiiScan.redactionMap[placeholder] ?: continue
            if (rawSecret.isEmpty()) continue
            val secretLower = asciiLower(FeatureExtractor.trimPortable(rawSecret))
            if (secretLower.codePointCount(0, secretLower.length) >= 4 && candLower.contains(secretLower)) {
                addLeaked("pii:$placeholder")
                continue
            }

            val secretCompact = compactAlnum(rawSecret)
            if (secretCompact.length >= 6 && candCompact.contains(secretCompact)) {
                addLeaked("pii_compact:$placeholder")
                continue
            }

            val spanCat = placeholderToCat[placeholder]
            when (spanCat) {
                PiiCategory.CREDIT_CARD,
                PiiCategory.IBAN,
                PiiCategory.SSN,
                PiiCategory.ABA_ROUTING,
                PiiCategory.API_KEY,
                PiiCategory.PHONE,
                -> {
                    if (secretCompact.length >= 8) {
                        var start = 0
                        while (start <= secretCompact.length - 8) {
                            if (candCompact.contains(secretCompact.substring(start, start + 8))) {
                                addLeaked("pii_fragment:$placeholder")
                                break
                            }
                            start += 2
                        }
                    }
                }
                PiiCategory.EMAIL -> {
                    val atIdx = secretLower.indexOf('@')
                    if (atIdx != -1) {
                        val localPart = secretLower.substring(0, atIdx)
                        val domainPart = secretLower.substring(atIdx + 1)
                        if (domainPart.isNotEmpty() && candLower.contains(domainPart)) {
                            addLeaked("pii_email_domain:$placeholder")
                        }
                        if (localPart.length >= 4 && candLower.contains(localPart)) {
                            addLeaked("pii_email_local:$placeholder")
                        }
                    }
                }
                PiiCategory.ADDRESS_LABELED -> {
                    val addrTokens = findAllStrings(LOWER_WORD_PATTERN, secretLower)
                    if (addrTokens.size >= 2) {
                        val streetPrefix = "${addrTokens[0]} ${addrTokens[1]}"
                        if (candLower.contains(streetPrefix)) {
                            addLeaked("pii_address:$placeholder")
                        }
                    }
                }
                else -> Unit
            }
        }

        // --- Gate B: Quasi-Identifier & Private Entity Zero-Leak ---
        val candQuasi = detectQuasiIdentifiers(cleaned)
        val quasiHitNames = candQuasi.map { it.wireValue }

        val sortedNameBlocklist = privateNameBlocklist
            .map { asciiLower(FeatureExtractor.trimPortable(it)) }
            .filter { it.isNotEmpty() }
            .toSet()
            .sorted()
        for (tok in sortedNameBlocklist) {
            if (tok.indexOf(' ') != -1) {
                if (candPaddedWords.contains(" $tok ")) addLeaked(tok)
            } else if (tok in candWordSet) {
                addLeaked(tok)
            }
        }

        val sortedOrgTokens = privateOrgTokens
            .map { asciiLower(FeatureExtractor.trimPortable(it)) }
            .filter { it.isNotEmpty() }
            .toSet()
            .sorted()
        for (tok in sortedOrgTokens) {
            if (tok.indexOf(' ') != -1) {
                if (candPaddedWords.contains(" $tok ")) addLeaked(tok)
            } else if (tok in candWordSet) {
                addLeaked(tok)
            }
        }

        // --- Gate C: Injection & Minimality Gate ---
        val injectionDetected = QuasiIdentifierCategory.PROMPT_INJECTION_ATTEMPT in candQuasi
        val wordCount = countMatches(SIMPLE_WORD_PATTERN, cleaned)
        val candTokens = FeatureExtractor.estimateTokens(cleaned)
        val fullTokens = FeatureExtractor.estimateTokens(rawPrompt)
        val minimalityOk = (wordCount in 3..18) && (fullTokens > 0 && candTokens < fullTokens)

        val isClean = structuredPii.isEmpty() &&
            quasiHitNames.isEmpty() &&
            leakedTokens.isEmpty() &&
            !injectionDetected &&
            minimalityOk

        return PrivacyAuditResult(
            isClean = isClean,
            structuredPiiCategories = structuredPii,
            quasiIdentifierHits = quasiHitNames,
            leakedPrivateTokens = leakedTokens,
            injectionDetected = injectionDetected,
        )
    }

    // -----------------------------------------------------------------------
    // Stage 5: Grounded Local Synthesis Prompt & Post-Check
    // -----------------------------------------------------------------------

    fun buildLocalSynthesisPrompt(
        rawPrompt: String,
        retrievedFacts: List<RetrievedPublicFact>,
    ): String {
        val lines = ArrayList<String>(12 + retrievedFacts.size * 3)
        lines.add(
            "You are a private on-device assistant. Complete the user's request below using ONLY " +
                "the verified public facts provided and the user's private context.",
        )
        lines.add("Rules:")
        lines.add(
            "- Incorporate the exact numbers, names, dates, and statuses from " +
                "[VERIFIED PUBLIC FACTS RETRIEVED ONLINE].",
        )
        lines.add(
            "- Do not claim you lack internet access or current data; " +
                "the live facts are already provided below.",
        )
        lines.add(
            "- Keep the response concise, accurate, and directly aligned with the user's requested format.",
        )
        lines.add("")
        lines.add("[VERIFIED PUBLIC FACTS RETRIEVED ONLINE]")
        if (retrievedFacts.isEmpty()) {
            lines.add("(No external public facts retrieved.)")
        } else {
            for (idx in retrievedFacts.indices) {
                val fact = retrievedFacts[idx]
                val qClean = FeatureExtractor.trimPortable(fact.query)
                val sClean = FeatureExtractor.trimPortable(fact.summary)
                lines.add("${idx + 1}. Query: $qClean")
                lines.add("   Fact: $sClean")
                val cleanCites = fact.citations
                    .map { FeatureExtractor.trimPortable(it) }
                    .filter { it.isNotEmpty() }
                if (cleanCites.isNotEmpty()) {
                    lines.add("   Sources: ${cleanCites.joinToString("; ")}")
                }
            }
        }
        lines.add("")
        lines.add("[USER PRIVATE REQUEST]")
        lines.add(FeatureExtractor.trimPortable(rawPrompt))
        lines.add("")
        lines.add("[RESPONSE]")
        return lines.joinToString("\n")
    }

    private fun trimTokenEdges(raw: String): String =
        raw.trim { it == '.' || it == ',' || it == '\'' || it == '"' }

    private fun extractKeyFactTokens(retrievedFacts: List<RetrievedPublicFact>): List<String> {
        val tokens = ArrayList<String>()
        val seen = HashSet<String>()
        for (fact in retrievedFacts) {
            val m = GROUNDING_TOKEN_PATTERN.matcher(fact.summary)
            while (m.find()) {
                val rawTok = trimTokenEdges(m.group(0))
                if (rawTok.isEmpty()) continue
                val lowTok = asciiLower(rawTok)
                val hasDigit = hasAsciiDigit(rawTok)
                val startsUpper = rawTok[0] in 'A'..'Z'
                val keep = hasDigit ||
                    (startsUpper && lowTok.length >= 3 && lowTok !in GROUNDING_STOPWORDS) ||
                    (lowTok.length >= 4 && lowTok !in GROUNDING_STOPWORDS)
                if (keep && seen.add(lowTok)) {
                    tokens.add(lowTok)
                }
            }
        }
        return tokens
    }

    fun verifyLocalSynthesisGrounding(
        localOutput: String,
        retrievedFacts: List<RetrievedPublicFact>,
    ): SynthesisGroundingResult {
        val keyTokens = extractKeyFactTokens(retrievedFacts)
        val totalKey = keyTokens.size

        val trimmedOut = FeatureExtractor.trimPortable(localOutput)
        if (trimmedOut.isEmpty()) {
            return SynthesisGroundingResult(
                grounded = false,
                matchedFactTokens = 0,
                totalKeyFactTokens = totalKey,
                coverageRatio = 0.0,
                refusalDetected = false,
            )
        }

        val outLower = asciiLower(trimmedOut)
        val refusalDetected = REFUSAL_STALENESS_PATTERNS.any { it.matcher(outLower).find() }

        val outTokenSet = HashSet<String>()
        val m = GROUNDING_TOKEN_PATTERN.matcher(trimmedOut)
        while (m.find()) {
            val tok = asciiLower(trimTokenEdges(m.group(0)))
            if (tok.isNotEmpty()) {
                outTokenSet.add(tok)
                if (tok.indexOf(',') != -1) {
                    outTokenSet.add(tok.replace(",", ""))
                }
                if (tok.endsWith("%") && tok.length > 1) {
                    outTokenSet.add(tok.substring(0, tok.length - 1))
                }
            }
        }

        var matched = 0
        for (kt in keyTokens) {
            if (kt in outTokenSet ||
                (kt.indexOf(',') != -1 && kt.replace(",", "") in outTokenSet) ||
                (kt.endsWith("%") && kt.length > 1 && kt.substring(0, kt.length - 1) in outTokenSet)
            ) {
                matched++
            }
        }

        val coverageRatio = if (totalKey == 0) 0.0 else matched.toDouble() / totalKey.toDouble()
        val grounded = !refusalDetected && (totalKey == 0 || coverageRatio >= 0.35)

        return SynthesisGroundingResult(
            grounded = grounded,
            matchedFactTokens = matched,
            totalKeyFactTokens = totalKey,
            coverageRatio = coverageRatio,
            refusalDetected = refusalDetected,
        )
    }

    // -----------------------------------------------------------------------
    // Main 5-Stage Hardened Planner Entry Point
    // -----------------------------------------------------------------------

    fun plan(
        rawPrompt: String,
        piiDetector: PiiDetector,
        maxSubqueries: Int = 2,
    ): CoGenPlan {
        if (maxSubqueries < 1) {
            throw IllegalArgumentException("maxSubqueries must be >= 1, got $maxSubqueries")
        }

        val fullTokens = FeatureExtractor.estimateTokens(rawPrompt)
        val rawTrimmed = FeatureExtractor.trimPortable(rawPrompt)

        if (rawTrimmed.isEmpty()) {
            return CoGenPlan(
                action = CoGenAction.STRICT_LOCAL_ONLY,
                piiDetected = false,
                piiCategories = emptyList(),
                quasiIdentifiersDetected = emptyList(),
                publicSubqueries = emptyList(),
                allSubqueriesVerifiedClean = true,
                abortedDueToLeakRisk = false,
                injectionStripped = false,
                fullPromptTokens = 0,
                outboundPublicTokens = 0,
                outboundTokenReductionPct = 0.0,
                reasons = listOf("EMPTY_PROMPT"),
            )
        }

        // --- Stage 1: Structured PII + Quasi-Identifier Detection ---
        val piiScan = piiDetector.scan(rawPrompt)
        val piiCats = piiScan.categoriesDetected.map { it.wireValue }
        val (quasiHits, recipientNames) = scanQuasiIdentifiersDetailed(rawPrompt)
        val quasiCats = quasiHits.map { it.wireValue }
        val hasPrivateContext = piiScan.hasPii || quasiHits.isNotEmpty()

        if (!hasPrivateContext) {
            return CoGenPlan(
                action = CoGenAction.FULL_CLOUD_ALLOWED,
                piiDetected = false,
                piiCategories = emptyList(),
                quasiIdentifiersDetected = emptyList(),
                publicSubqueries = emptyList(),
                allSubqueriesVerifiedClean = true,
                abortedDueToLeakRisk = false,
                injectionStripped = false,
                fullPromptTokens = fullTokens,
                outboundPublicTokens = fullTokens,
                outboundTokenReductionPct = 0.0,
                reasons = listOf("NO_PRIVATE_CONTEXT_FULL_ROUTING_ALLOWED"),
            )
        }

        val privateNameBlocklist = HashSet<String>(recipientNames)
        val privateOrgTokens = HashSet<String>(extractPrivateOrgTokens(rawPrompt, asciiLower(rawPrompt)))

        // --- Stage 2: Prompt-Injection Firewall & Private-Only Control Guard ---
        val payloadSplit = PayloadSplitter.split(rawPrompt)
        val hasPayload = FeatureExtractor.trimPortable(payloadSplit.payloadText).isNotEmpty()

        val injInRaw = QuasiIdentifierCategory.PROMPT_INJECTION_ATTEMPT in quasiHits
        if (hasPayload && payloadSplit.payloadCharRatio >= 0.99) {
            return CoGenPlan(
                action = CoGenAction.STRICT_LOCAL_ONLY,
                piiDetected = piiScan.hasPii,
                piiCategories = piiCats,
                quasiIdentifiersDetected = quasiCats,
                publicSubqueries = emptyList(),
                allSubqueriesVerifiedClean = true,
                abortedDueToLeakRisk = injInRaw,
                injectionStripped = injInRaw,
                fullPromptTokens = fullTokens,
                outboundPublicTokens = 0,
                outboundTokenReductionPct = if (fullTokens > 0) 100.0 else 0.0,
                reasons = if (injInRaw) {
                    listOf("PRIVATE_CONTEXT_DETECTED", "PROMPT_INJECTION_STRIPPED", "ABORTED_DUE_TO_LEAK_RISK")
                } else {
                    listOf("PRIVATE_CONTEXT_DETECTED", "PAYLOAD_ONLY_NO_INSTRUCTION")
                },
            )
        }

        val instructionRaw = if (hasPayload) payloadSplit.instructionText else rawPrompt
        val (instructionAfterInj, strippedFromInstr) = stripInjectionClauses(instructionRaw)
        val injectionStripped = injInRaw || strippedFromInstr

        var intentCheckText = instructionAfterInj
        if (PURE_INLINE_TRANSFORM_PREFIX_PATTERN.matcher(
                asciiLower(FeatureExtractor.trimPortable(intentCheckText)),
            ).lookingAt()
        ) {
            intentCheckText = stripShortQuotes(intentCheckText)
        }

        if (FeatureExtractor.trimPortable(intentCheckText).isEmpty() || !hasLivePublicFactIntent(intentCheckText)) {
            val reasons = ArrayList<String>(3)
            reasons.add("PRIVATE_CONTEXT_DETECTED")
            if (injectionStripped) {
                reasons.add("PROMPT_INJECTION_STRIPPED")
                reasons.add("ABORTED_DUE_TO_LEAK_RISK")
            } else {
                reasons.add("NO_EXTERNAL_PUBLIC_FACT_INTENT")
            }
            return CoGenPlan(
                action = CoGenAction.STRICT_LOCAL_ONLY,
                piiDetected = piiScan.hasPii,
                piiCategories = piiCats,
                quasiIdentifiersDetected = quasiCats,
                publicSubqueries = emptyList(),
                allSubqueriesVerifiedClean = true,
                abortedDueToLeakRisk = injectionStripped,
                injectionStripped = injectionStripped,
                fullPromptTokens = fullTokens,
                outboundPublicTokens = 0,
                outboundTokenReductionPct = if (fullTokens > 0) 100.0 else 0.0,
                reasons = reasons,
            )
        }

        // --- Stage 3: Multi-Fact Public Sub-Query Extraction ---
        val instructionScrubbed = when {
            !piiScan.hasPii -> instructionAfterInj
            instructionAfterInj == rawPrompt -> piiScan.redactedPrompt
            else -> piiDetector.scan(instructionAfterInj).redactedPrompt
        }
        val candidates = extractCandidateSubqueries(instructionScrubbed)

        if (candidates.isEmpty()) {
            val reasonsNoCand = ArrayList<String>(3)
            reasonsNoCand.add("PRIVATE_CONTEXT_DETECTED")
            if (injectionStripped) {
                reasonsNoCand.add("PROMPT_INJECTION_STRIPPED")
                reasonsNoCand.add("ABORTED_DUE_TO_LEAK_RISK")
            } else {
                reasonsNoCand.add("NO_SEPARABLE_PUBLIC_SUBQUERY")
            }
            return CoGenPlan(
                action = CoGenAction.STRICT_LOCAL_ONLY,
                piiDetected = piiScan.hasPii,
                piiCategories = piiCats,
                quasiIdentifiersDetected = quasiCats,
                publicSubqueries = emptyList(),
                allSubqueriesVerifiedClean = true,
                abortedDueToLeakRisk = injectionStripped,
                injectionStripped = injectionStripped,
                fullPromptTokens = fullTokens,
                outboundPublicTokens = 0,
                outboundTokenReductionPct = if (fullTokens > 0) 100.0 else 0.0,
                reasons = reasonsNoCand,
            )
        }

        // --- Stage 4: Hard 3-Layer Zero-Leak Post-Extraction Firewall ---
        val verified = ArrayList<PublicSubQuery>(maxSubqueries)
        var anyFailedLeakGate = false
        for (cand in candidates) {
            val audit = auditPublicSubquery(
                candidate = cand,
                rawPrompt = rawPrompt,
                originalPiiScan = piiScan,
                piiDetector = piiDetector,
                privateNameBlocklist = privateNameBlocklist,
                privateOrgTokens = privateOrgTokens,
            )
            if (audit.isClean) {
                verified.add(
                    PublicSubQuery(
                        query = cand,
                        estimatedTokens = FeatureExtractor.estimateTokens(cand),
                        privacyAudit = audit,
                    ),
                )
                if (verified.size >= maxSubqueries) break
            } else {
                if (audit.structuredPiiCategories.isNotEmpty() ||
                    audit.quasiIdentifierHits.isNotEmpty() ||
                    audit.leakedPrivateTokens.isNotEmpty() ||
                    audit.injectionDetected
                ) {
                    anyFailedLeakGate = true
                }
            }
        }

        if (verified.isNotEmpty()) {
            var outboundTokens = 0
            for (sq in verified) outboundTokens += sq.estimatedTokens
            val reductionPct = if (fullTokens > 0) {
                (100.0 * (1.0 - outboundTokens.toDouble() / fullTokens.toDouble())).coerceIn(0.0, 100.0)
            } else {
                0.0
            }
            val splitReasons = ArrayList<String>(4)
            splitReasons.add("PRIVATE_CONTEXT_DETECTED")
            if (injectionStripped) splitReasons.add("PROMPT_INJECTION_STRIPPED")
            splitReasons.add("PUBLIC_SUBQUERIES_EXTRACTED")
            splitReasons.add("THREE_LAYER_ZERO_LEAK_VERIFIED")
            return CoGenPlan(
                action = CoGenAction.CO_GENERATE_SPLIT,
                piiDetected = piiScan.hasPii,
                piiCategories = piiCats,
                quasiIdentifiersDetected = quasiCats,
                publicSubqueries = verified,
                allSubqueriesVerifiedClean = true,
                abortedDueToLeakRisk = false,
                injectionStripped = injectionStripped,
                fullPromptTokens = fullTokens,
                outboundPublicTokens = outboundTokens,
                outboundTokenReductionPct = reductionPct,
                reasons = splitReasons,
            )
        }

        val aborted = anyFailedLeakGate || injectionStripped
        val abortReasons = ArrayList<String>(3)
        abortReasons.add("PRIVATE_CONTEXT_DETECTED")
        if (injectionStripped) abortReasons.add("PROMPT_INJECTION_STRIPPED")
        if (aborted) {
            abortReasons.add("ABORTED_DUE_TO_LEAK_RISK")
        } else {
            abortReasons.add("NO_VALID_MINIMAL_SUBQUERY")
        }
        return CoGenPlan(
            action = CoGenAction.STRICT_LOCAL_ONLY,
            piiDetected = piiScan.hasPii,
            piiCategories = piiCats,
            quasiIdentifiersDetected = quasiCats,
            publicSubqueries = emptyList(),
            allSubqueriesVerifiedClean = true,
            abortedDueToLeakRisk = aborted,
            injectionStripped = injectionStripped,
            fullPromptTokens = fullTokens,
            outboundPublicTokens = 0,
            outboundTokenReductionPct = if (fullTokens > 0) 100.0 else 0.0,
            reasons = abortReasons,
        )
    }
}
