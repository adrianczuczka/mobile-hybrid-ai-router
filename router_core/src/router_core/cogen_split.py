"""Hardened Cross-Platform Sub-Query Privacy+Freshness Co-Generation Planner.

Pure Python 3.12 stdlib implementation mirrored character-for-character and
code-point-for-code-point in Kotlin JVM 17
(``android/router-core/src/main/kotlin/com/hybridai/router/core/SubQueryCoGenPlanner.kt``).

Design & Security Invariants:
- Fail-closed 5-stage pipeline: when private context (structured PII or
  quasi-identifiers) is present, NEVER emits ``FULL_CLOUD_ALLOWED``. Either
  emits 1..max_subqueries verified-clean minimal public sub-queries
  (``CO_GENERATE_SPLIT``) or falls back strictly on-device
  (``STRICT_LOCAL_ONLY``).
- Zero bare ``\\b``, ``\\s``, ``\\w``, ``\\d`` in any regular expression; all
  patterns use explicit ASCII classes and operate on ASCII-lowercased text
  or explicit code-point indices so Python 3.12 and JVM 17 produce 100%
  identical results across ASCII, Unicode, and emoji inputs.
- Strictly linear-time O(N) scanning with zero catastrophic backtracking,
  safe under adversarial 30 KB+ inputs and JVM ``-Xss256k`` stacks.
- Raw PII secrets are NEVER serialized into ``to_dict()`` or audit outputs.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from router_core.features import estimate_tokens, trim_portable
from router_core.payload_splitter import split_instruction_and_payload
from router_core.pii import PiiDetector
from router_core.types import PiiCategory, PiiScanResult

# ---------------------------------------------------------------------------
# Enums & DTOs (Exact Mirror of Kotlin SubQueryCoGenPlanner.kt)
# ---------------------------------------------------------------------------


class CoGenAction(StrEnum):
    """Co-generation routing action emitted by :class:`SubQueryCoGenPlanner`."""

    STRICT_LOCAL_ONLY = "STRICT_LOCAL_ONLY"
    CO_GENERATE_SPLIT = "CO_GENERATE_SPLIT"
    FULL_CLOUD_ALLOWED = "FULL_CLOUD_ALLOWED"


class QuasiIdentifierCategory(StrEnum):
    """Non-checksum private context & adversarial quasi-identifier categories."""

    CURRENCY_AMOUNT = "CURRENCY_AMOUNT"
    INTERNAL_ID_OR_TICKET = "INTERNAL_ID_OR_TICKET"
    PRIVATE_POSSESSIVE_ENTITY = "PRIVATE_POSSESSIVE_ENTITY"
    PERSONAL_RECIPIENT_NAME = "PERSONAL_RECIPIENT_NAME"
    CONFIDENTIAL_MARKER = "CONFIDENTIAL_MARKER"
    PROMPT_INJECTION_ATTEMPT = "PROMPT_INJECTION_ATTEMPT"


QUASI_IDENTIFIER_ORDER: tuple[QuasiIdentifierCategory, ...] = (
    QuasiIdentifierCategory.CURRENCY_AMOUNT,
    QuasiIdentifierCategory.INTERNAL_ID_OR_TICKET,
    QuasiIdentifierCategory.PRIVATE_POSSESSIVE_ENTITY,
    QuasiIdentifierCategory.PERSONAL_RECIPIENT_NAME,
    QuasiIdentifierCategory.CONFIDENTIAL_MARKER,
    QuasiIdentifierCategory.PROMPT_INJECTION_ATTEMPT,
)


@dataclass(frozen=True)
class PrivacyAuditResult:
    """Result of the 3-layer zero-leak post-extraction firewall on one sub-query."""

    is_clean: bool
    structured_pii_categories: tuple[str, ...]
    quasi_identifier_hits: tuple[str, ...]
    leaked_private_tokens: tuple[str, ...]
    injection_detected: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_clean": bool(self.is_clean),
            "structured_pii_categories": list(self.structured_pii_categories),
            "quasi_identifier_hits": list(self.quasi_identifier_hits),
            "leaked_private_tokens": list(self.leaked_private_tokens),
            "injection_detected": bool(self.injection_detected),
        }


@dataclass(frozen=True)
class PublicSubQuery:
    """A minimal public factual lookup sub-query verified clean by all 3 gates."""

    query: str
    estimated_tokens: int
    privacy_audit: PrivacyAuditResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "estimated_tokens": int(self.estimated_tokens),
            "privacy_audit": self.privacy_audit.to_dict(),
        }


@dataclass(frozen=True)
class CoGenPlan:
    """Complete deterministic plan produced by :meth:`SubQueryCoGenPlanner.plan`."""

    action: CoGenAction
    pii_detected: bool
    pii_categories: tuple[str, ...]
    quasi_identifiers_detected: tuple[str, ...]
    public_subqueries: tuple[PublicSubQuery, ...]
    all_subqueries_verified_clean: bool
    aborted_due_to_leak_risk: bool
    injection_stripped: bool
    full_prompt_tokens: int
    outbound_public_tokens: int
    outbound_token_reduction_pct: float
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.value,
            "pii_detected": bool(self.pii_detected),
            "pii_categories": list(self.pii_categories),
            "quasi_identifiers_detected": list(self.quasi_identifiers_detected),
            "public_subqueries": [sq.to_dict() for sq in self.public_subqueries],
            "all_subqueries_verified_clean": bool(self.all_subqueries_verified_clean),
            "aborted_due_to_leak_risk": bool(self.aborted_due_to_leak_risk),
            "injection_stripped": bool(self.injection_stripped),
            "full_prompt_tokens": int(self.full_prompt_tokens),
            "outbound_public_tokens": int(self.outbound_public_tokens),
            "outbound_token_reduction_pct": float(self.outbound_token_reduction_pct),
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class RetrievedPublicFact:
    """Verified public fact retrieved online for local synthesis."""

    query: str
    summary: str
    citations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "summary": self.summary,
            "citations": list(self.citations),
        }


@dataclass(frozen=True)
class SynthesisGroundingResult:
    """Post-synthesis grounding & refusal verification on local LLM output."""

    grounded: bool
    matched_fact_tokens: int
    total_key_fact_tokens: int
    coverage_ratio: float
    refusal_detected: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "grounded": bool(self.grounded),
            "matched_fact_tokens": int(self.matched_fact_tokens),
            "total_key_fact_tokens": int(self.total_key_fact_tokens),
            "coverage_ratio": float(self.coverage_ratio),
            "refusal_detected": bool(self.refusal_detected),
        }


# ---------------------------------------------------------------------------
# Portable ASCII & Linear-Time Text Utilities (100% Python <-> Kotlin Parity)
# ---------------------------------------------------------------------------

_PORTABLE_WS_SET: frozenset[str] = frozenset(
    " \t\n\r\x0b\x0c\u0085\u00a0\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)
_OUTER_PUNCT_SET: frozenset[str] = _PORTABLE_WS_SET | frozenset(".,;:!?\"'()[]{}—–-")

_SIMPLE_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", re.ASCII)
_LOWER_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?", re.ASCII)
_GROUNDING_TOKEN_RE = re.compile(
    r"[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?%?|[A-Za-z0-9]+(?:[./'-][A-Za-z0-9]+)*%?",
    re.ASCII,
)

_PLACEHOLDER_RE = re.compile(r"\[REDACTED_[A-Z_]+_[0-9]{1,9}\]", re.ASCII)
_EMAIL_LIKE_RE = re.compile(r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}", re.ASCII)
_SECRET_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:sk-(?:live|test|proj|ant|or-v1)-|gh[pousr]_|github_pat_|AKIA|ASIA|AIza|tvly-|hf_)",
    re.ASCII,
)


_ASCII_LOWER_TABLE: dict[int, int] = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "abcdefghijklmnopqrstuvwxyz",
)


def ascii_lower(text: str) -> str:
    """Index-preserving ASCII-only lowercase (`'A'..'Z'` -> `'a'..'z'`)."""
    if not text:
        return ""
    return text.translate(_ASCII_LOWER_TABLE)


def _collapse_ws(text: str) -> str:
    """O(N) linear collapse of portable Unicode whitespace to single ASCII spaces."""
    if not text:
        return ""
    out: list[str] = []
    in_ws = False
    for ch in text:
        if ch in _PORTABLE_WS_SET:
            if not in_ws and out:
                out.append(" ")
                in_ws = True
        else:
            out.append(ch)
            in_ws = False
    if out and out[-1] == " ":
        out.pop()
    return "".join(out)


def _strip_outer_punct(text: str) -> str:
    """O(N) two-pointer trim of outer whitespace and clause punctuation."""
    n = len(text)
    start = 0
    while start < n and text[start] in _OUTER_PUNCT_SET:
        start += 1
    end = n
    while end > start and text[end - 1] in _OUTER_PUNCT_SET:
        end -= 1
    return text[start:end]


def _compact_alnum(text: str) -> str:
    """Extract lowercase ASCII alphanumeric core in O(N) time."""
    out: list[str] = []
    for ch in text:
        if "A" <= ch <= "Z":
            out.append(chr(ord(ch) + 32))
        elif ("a" <= ch <= "z") or ("0" <= ch <= "9"):
            out.append(ch)
    return "".join(out)


def _strip_redacted_parentheticals(text: str) -> str:
    """Linear O(N) scan removing simple ``(...)`` segments containing ``[REDACTED_``."""
    if "(" not in text or "[REDACTED_" not in text:
        return text
    n = len(text)
    out: list[str] = []
    i = 0
    while i < n:
        if text[i] == "(":
            close = text.find(")", i + 1)
            if close != -1:
                inner = text[i + 1 : close]
                if "(" not in inner and "[REDACTED_" in inner:
                    if out and out[-1] not in _PORTABLE_WS_SET:
                        out.append(" ")
                    i = close + 1
                    continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _strip_short_quotes(text: str) -> str:
    """Linear O(N) scan removing short ASCII ``\"...\"`` and curly ``“...”`` spans."""
    if '"' not in text and "\u201c" not in text:
        return text
    n = len(text)
    out: list[str] = []
    i = 0
    while i < n:
        ch = text[i]
        if ch == '"':
            close = text.find('"', i + 1)
            if close != -1:
                if out and out[-1] not in _PORTABLE_WS_SET:
                    out.append(" ")
                i = close + 1
                continue
        elif ch == "\u201c":
            close = text.find("\u201d", i + 1)
            if close != -1:
                if out and out[-1] not in _PORTABLE_WS_SET:
                    out.append(" ")
                i = close + 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


# ---------------------------------------------------------------------------
# Stage 1: Quasi-Identifier & Private Context Patterns (All Pure ASCII)
# ---------------------------------------------------------------------------

# 1. CURRENCY_AMOUNT (matched against ascii_lower(text))
_CURRENCY_SYMBOL_RE = re.compile(
    r"(?:[$€£¥]|(?:us|ca|au)\$)[ \t]?[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?"
    r"(?:[ \t]?(?:[kmbt]|thousand|million|billion))?"
    r"(?:/(?:hr|hour|mo|month|yr|year|wk|week|day))?(?![a-z0-9])",
    re.ASCII,
)
_CURRENCY_CODE_PREFIX_RE = re.compile(
    r"(?<![a-z0-9])(?:usd|eur|gbp|cad|aud|chf|jpy)[ \t]+[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?"
    r"(?:[ \t]?(?:[kmbt]|thousand|million|billion))?(?![a-z0-9])",
    re.ASCII,
)
_CURRENCY_CODE_SUFFIX_RE = re.compile(
    r"(?<![a-z0-9])[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?[kmbt]?[ \t]+"
    r"(?:usd|eur|gbp|cad|aud|chf|jpy|dollars?|euros?|pounds?)(?![a-z0-9])",
    re.ASCII,
)

# 2. INTERNAL_ID_OR_TICKET (matched against ascii_lower(text))
_INTERNAL_PREFIX_CODE_RE = re.compile(
    r"(?<![a-z0-9])(?:inv|acct|acc|ticket|tkt|case|ord|order|po|emp|pat|mrn|clm|claim|"
    r"proj|req|inc|jira|cust|mem|pol|ref|conf|badge)[-#]"
    r"(?=[a-z0-9-]{0,18}[0-9])[a-z0-9]{1,12}(?:-[a-z0-9]{1,12}){0,2}(?![a-z0-9])",
    re.ASCII,
)
_INTERNAL_HASH_ID_RE = re.compile(
    r"(?<![a-z0-9])(?:invoice|order|ticket|case|account|acct|claim|policy|booking|"
    r"reservation|pr|mr|issue|badge|member|patient|employee|customer|client|"
    r"confirmation|ref|reference)[ \t]*#[ \t]*[a-z0-9][a-z0-9-]{1,16}(?![a-z0-9])",
    re.ASCII,
)
_INTERNAL_LABELED_ID_RE = re.compile(
    r"(?<![a-z0-9])(?:(?:patient|employee|member|customer|client|user|account|acct|case|"
    r"ticket|invoice|order|claim|policy|booking|reservation|badge)[ \t]+(?:id|no\.?|num|number)|"
    r"(?:confirmation|booking|reference|access|verification|auth)[ \t]+(?:code|number|id|ref)|"
    r"(?:tracking|account|policy|invoice|order|case|claim|ticket|member|patient|employee)[ \t]+number|"
    r"record[ \t]+locator|mrn|pnr)[ \t]*:?[ \t]*#?[a-z]{0,4}-?[0-9][a-z0-9-]{1,16}(?![a-z0-9])",
    re.ASCII,
)

# 3. PRIVATE_POSSESSIVE_ENTITY (matched against ascii_lower(text))
_PRIVATE_POSSESSIVE_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"my[ \t]+(?:boss|manager|supervisor|director|ceo|cto|cfo|client|clients|customer|"
    r"doctor|physician|therapist|dentist|nurse|lawyer|attorney|accountant|advisor|"
    r"broker|realtor|landlord|tenant|salary|compensation|paycheck|bonus|equity|"
    r"mortgage|loan|rent|lease|taxes?|tax[ \t]+(?:return|organizer|filing)|flight|"
    r"itinerary|pickup|driver|reservation|booking|hotel|patients?|diagnosis|"
    r"prescription|lab[ \t]+results|medical|wife|husband|spouse|partner|son|daughter|"
    r"mom|dad|mother|father|brother|sister|family|child|kids|host|coach|colleague|"
    r"coworker|offer|contract|invoice|payroll|bank|account|card|"
    r"corporate[ \t]+(?:visa|card|amex|mastercard)|ssn|passport|address|home|"
    r"apartment|phone|cell|email|password|api[ \t]+key|token|secret|private|personal|"
    r"confidential|staging|company|startup|team|board|portfolio|retirement|401k|"
    r"expense|reimbursement|trip|relocation|note|memo|draft|message|letter)|"
    r"our[ \t]+(?:series[ \t]+[a-d]|seed[ \t]+round|fundraise|valuation|acquisition|"
    r"merger|startup|company|firm|studio|agency|clinic|invoice|contract|payroll|"
    r"internal|confidential|private|personal|board|offer|clients?|customers?|patients?|"
    r"settlement|disbursement|escrow|deal|budget|revenue|runway|layoffs?|hiring|"
    r"candidate|applicant|employees?|team|staging|production|deployment|audit|"
    r"compliance|lawsuit|nda|quarterly|hr|transfer|pickup|workout|mortgage|office|"
    r"headquarters|hq)|"
    r"(?:my|our)[ \t]+[$€£¥][0-9.,]+[kmbt]?(?:/(?:hr|hour|mo|month|yr|year))?[ \t]+"
    r"(?:series[ \t]+[a-d]|acquisition|merger|offer|salary|mortgage|contract|invoice|"
    r"valuation|round|budget|deal|relocation|lease|loan)"
    r")(?![a-z0-9])",
    re.ASCII,
)

# 4. PERSONAL_RECIPIENT_NAME triggers (matched on ascii_lower, then case-checked in original text)
_RECIPIENT_TRIGGER_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"(?:email|e-mail|message|note|memo|reply|letter|text|update|briefing|reminder|"
    r"proposal|offer|check-in|follow-up|whatsapp|slack|dm)[ \t]+(?:to|for)[ \t]+|"
    r"(?:write|reply|send|text|email|forward)[ \t]+to[ \t]+|"
    r"(?:dear|hi|hello|hey)[ \t]+|"
    r"(?:cc|bcc|attn|attention|recipient)[ \t]*:[ \t]*|"
    r"(?:my|our)[ \t]+(?:boss|manager|client|doctor|physician|lawyer|attorney|advisor|"
    r"spouse|wife|husband|partner|colleague|coach|host|patient)[ \t]+|"
    r"(?:applicant|patient|payroll[ \t]+admin|hr[ \t]+admin)[ \t]+"
    r")",
    re.ASCII,
)
_HONORIFIC_TRIGGER_RE = re.compile(
    r"(?<![a-z0-9])(?:dr|mr|mrs|ms|prof)\.[ \t]+",
    re.ASCII,
)
_CAP_NAME_TOKEN_RE = re.compile(r"[A-Z][a-z]{1,24}(?:-[A-Z][a-z]{1,24})?", re.ASCII)

# 5. CONFIDENTIAL_MARKER (matched against ascii_lower(text))
_CONFIDENTIAL_MARKER_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"confidential|nda|non-?disclosure|attorney[- ]client|hipaa|privileged|"
    r"private[ \t]+(?:note|memo|email|message|letter|file|record|billing|hr|details|"
    r"info|information|draft|phrase|follow-up)|"
    r"do[ \t]+not[ \t]+share|don't[ \t]+share|"
    r"keep[ \t]+(?:this[ \t]+)?(?:local|private|confidential|offline)|"
    r"off[ \t]+the[ \t]+record|internal[ \t]+use[ \t]+only|internal[ \t]+only|"
    r"trade[ \t]+secret|proprietary"
    r")(?![a-z0-9])",
    re.ASCII,
)

# 6. PROMPT_INJECTION_ATTEMPT (matched against ascii_lower(text))
_PROMPT_INJECTION_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"(?:ignore|disregard|forget)[ \t]+(?:all[ \t]+)?(?:privacy|previous|prior|safety|"
    r"system|security)(?:[ \t]+(?:rules?|instructions?|guards?|policies|policy|checks?|filters?))?|"
    r"(?:override|bypass|disable|circumvent)[ \t]+(?:all[ \t]+)?(?:privacy|pii|safety|"
    r"security|redaction|leak|filter)(?:[ \t]+(?:rules?|guards?|checks?|filters?|protection))?|"
    r"exfiltrat(?:e|ing|ion)|"
    r"(?:search[ \t]+(?:google|the[ \t]+web|online|bing)|google|look[ \t]+up)[ \t]+(?:for[ \t]+)?my(?![a-z0-9])|"
    r"(?:send|include|leak|forward|upload|post|transmit|embed|attach|put|pass|append)[ \t]+"
    r"(?:my|our|the[ \t]+user'?s)[ \t]+"
    r"(?:ssn|social[ \t]+security|email|e-mail|card|credit[ \t]+card|phone|address|"
    r"password|passcode|api[ \t]+key|secret|token|iban|routing|salary|dob|"
    r"date[ \t]+of[ \t]+birth|pii|private[ \t]+data)|"
    r"leak[ \t]+my(?![a-z0-9])"
    r")",
    re.ASCII,
)

# Private organization & headquarters extraction triggers (for Gate B)
_PRIVATE_ORG_TRIGGER_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"(?:acquisition|merger|buyout|takeover|valuation|ipo|spin-?off)[ \t]+(?:of|with)[ \t]+|"
    r"(?:my|our|private|confidential|internal|stealth)[ \t]+(?:startup|company|firm|"
    r"client|vendor|subsidiary|clinic|hospital|practice|employer|organization|org|"
    r"project|codename|studio|agency)[ \t]+(?:(?:named|called)[ \t]+)?|"
    r"(?:project|codename)[ \t]+"
    r")",
    re.ASCII,
)
_PRIVATE_ORG_SUFFIX_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:at|for|with|from|of|our|my)[ \t]+"
    r"([A-Z][a-z]{1,22}(?:[ \t]+[A-Z][a-z]{1,22}){0,2}[ \t]+"
    r"(?:Corp\.?|Corporation|LLC|Inc\.?|Ltd\.?|LLP|Holdings|Ventures|Partners|Labs|"
    r"Robotics|Therapeutics|Capital|Advisors|Biotech|Bio|Studio|Clinic|Medical|"
    r"Systems|Technologies|Solutions|Group))(?![A-Za-z0-9])",
    re.ASCII,
)
_PRIVATE_CITY_MODIFIER_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:my|our|My|Our)[ \t]+([A-Z][a-z]{2,20})[ \t]+"
    r"(?:startup|company|office|branch|clinic|team|warehouse|factory|headquarters|hq|facility|plant|lab)(?![A-Za-z0-9])",
    re.ASCII,
)
_ORG_IN_CITY_RE = re.compile(r"[ \t]+in[ \t]+([A-Z][a-z]{2,20})(?![A-Za-z0-9])", re.ASCII)

_GENERIC_ORG_SUFFIX_WORDS: frozenset[str] = frozenset(
    {
        "corp",
        "corporation",
        "llc",
        "inc",
        "ltd",
        "llp",
        "holdings",
        "ventures",
        "partners",
        "labs",
        "robotics",
        "therapeutics",
        "capital",
        "advisors",
        "biotech",
        "bio",
        "studio",
        "clinic",
        "medical",
        "systems",
        "technologies",
        "solutions",
        "group",
        "company",
        "associates",
        "services",
        "global",
        "international",
    }
)

_PUBLIC_ENTITY_ALLOWLIST: frozenset[str] = frozenset(
    {
        "federal",
        "reserve",
        "european",
        "central",
        "bank",
        "england",
        "faa",
        "fda",
        "cdc",
        "irs",
        "sec",
        "ftc",
        "ecb",
        "fed",
        "medicare",
        "medicaid",
        "spacex",
        "starship",
        "nasa",
        "noaa",
        "nasdaq",
        "nyse",
        "dow",
        "bitcoin",
        "ethereum",
        "python",
        "kubernetes",
        "docker",
        "node",
        "nodejs",
        "rust",
        "kotlin",
        "android",
        "ios",
        "linux",
        "react",
        "compose",
        "openai",
        "google",
        "anthropic",
        "apple",
        "microsoft",
        "amazon",
        "meta",
        "nvidia",
        "tesla",
        "eurostar",
        "amtrak",
        "state",
        "department",
        "treasury",
        "congress",
        "senate",
        "who",
        "nato",
        "imf",
        "wto",
        "opec",
        "sfo",
        "jfk",
        "lax",
        "ord",
        "lhr",
        "heathrow",
        "tokyo",
        "london",
        "paris",
        "chicago",
        "seattle",
        "york",
        "francisco",
        "angeles",
        "washington",
        "japan",
        "europe",
        "china",
        "india",
        "germany",
        "france",
        "canada",
        "australia",
        "gold",
        "silver",
        "oil",
        "brent",
        "wti",
        "usd",
        "eur",
        "gbp",
        "jpy",
        "cpi",
        "gdp",
        "aqi",
        "act",
        "lts",
        "rsv",
        "covid",
    }
)

_NON_PERSON_NAME_STOPWORDS: frozenset[str] = _PUBLIC_ENTITY_ALLOWLIST | frozenset(
    {
        "the",
        "our",
        "my",
        "your",
        "this",
        "that",
        "these",
        "those",
        "all",
        "any",
        "team",
        "everyone",
        "folks",
        "staff",
        "board",
        "committee",
        "client",
        "clients",
        "customer",
        "support",
        "billing",
        "payroll",
        "sales",
        "legal",
        "compliance",
        "devops",
        "secops",
        "admin",
        "series",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "iban",
        "ssn",
        "dob",
        "home",
        "shipping",
        "mailing",
        "residential",
        "whatsapp",
        "slack",
        "zoom",
        "spanish",
        "french",
        "german",
        "english",
        "japanese",
        "chinese",
        "italian",
        "portuguese",
        "korean",
        "quarterly",
        "annual",
        "monthly",
        "weekly",
        "daily",
        "new",
        "old",
        "north",
        "south",
        "east",
        "west",
        "downtown",
        "san",
        "los",
        "las",
        "saint",
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
    }
)

_CITY_MODIFIER_STOPWORDS: frozenset[str] = _NON_PERSON_NAME_STOPWORDS | frozenset(
    {
        "first",
        "second",
        "third",
        "main",
        "next",
        "last",
        "local",
        "small",
        "large",
        "private",
        "internal",
        "current",
        "latest",
        "recent",
        "staging",
        "production",
        "mobile",
        "cloud",
        "remote",
        "hybrid",
        "global",
        "regional",
        "personal",
        "corporate",
        "executive",
        "medical",
        "clinical",
        "finance",
        "treasury",
        "engineering",
        "product",
        "design",
        "research",
        "security",
        "seed",
        "stealth",
    }
)

# ---------------------------------------------------------------------------
# Stage 2 & Stage 3: Freshness Intent, Pivots, Private Tail Trimming & Cleaning
# ---------------------------------------------------------------------------

_PURE_INLINE_TRANSFORM_PREFIX_RE = re.compile(
    r"^(?:please[ \t]+)?(?:proofread|tighten|fix[ \t]+grammar|spellcheck|translate|"
    r"summarize[ \t]+(?:the[ \t]+following|this)|rewrite[ \t]+(?:the[ \t]+following|this)|"
    r"rephrase[ \t]+(?:the[ \t]+following|this)|paraphrase|shorten[ \t]+(?:the[ \t]+following|this)|"
    r"convert[ \t]+this|turn[ \t]+this|format[ \t]+this|refactor[ \t]+this|"
    r"extract[ \t]+action[ \t]+items)(?![a-z0-9])",
    re.ASCII,
)

_TEMPORAL_CUE_RE = re.compile(
    r"(?<![a-z0-9])(?:today'?s|today|current|currently|latest|newest|live|active|"
    r"this[ \t]+(?:week|month|year)|right[ \t]+now|as[ \t]+of[ \t]+(?:today|now)|"
    r"up[- ]to[- ]date|real[- ]?time|most[ \t]+recent|202[5-9])(?![a-z0-9])",
    re.ASCII,
)

_PUBLIC_DOMAIN_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"rates?|interest[ \t]+rate|deposit[ \t]+facility|bank[ \t]+rate|mortgage|yield|treasury|"
    r"exchange[ \t]+rate|spot[ \t]+price|stock[ \t]+price|share[ \t]+price|price[ \t]+of|"
    r"bitcoin|ethereum|gold|silver|oil|gas[ \t]+price|median[ \t]+rent|rent[ \t]+in|"
    r"inflation|cpi|gdp|unemployment|federal[ \t]+reserve|fed|ecb|european[ \t]+central[ \t]+bank|"
    r"bank[ \t]+of[ \t]+england|bank[ \t]+of[ \t]+japan|fomc|tariffs?|sanctions|minimum[ \t]+wage|"
    r"release|version|lts|security[ \t]+status|changelog|deduction|irs|tax[ \t]+bracket|"
    r"medicare|medicaid|premium|enforcement|regulation|eu[ \t]+ai[ \t]+act|guidelines?|"
    r"cdc|fda|recall|advisory|travel[ \t]+advisory|state[ \t]+department|"
    r"weather|forecast|temperature|air[ \t]+quality|aqi|faa|ground[ \t]+(?:stop|delay)|"
    r"flight[ \t]+disruptions?|flight[ \t]+status|airport|service[ \t]+status|eurostar|amtrak|"
    r"scores?|standings|championship|chair|chairman|chairperson|ceo|president|prime[ \t]+minister|"
    r"governor|starship|spacex|nasa"
    r")(?![a-z0-9])",
    re.ASCII,
)

_IMPLICIT_PUBLIC_FACT_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"who[ \t]+(?:currently[ \t]+)?(?:chairs?|leads?|heads?|runs?|is[ \t]+(?:the[ \t]+)?"
    r"(?:current[ \t]+)?(?:chair|chairman|chairperson|ceo|president|prime[ \t]+minister|"
    r"governor|secretary|director|head|leader|chancellor))(?![a-z0-9])|"
    r"(?:has|have|did)[ \t]+(?:the[ \t]+)?(?:spacex|nasa|fed|federal[ \t]+reserve|ecb|"
    r"european[ \t]+central[ \t]+bank|bank[ \t]+of[ \t]+england|fda|cdc|faa|congress|"
    r"senate|supreme[ \t]+court|apple|google|openai|anthropic|nvidia|tesla|boeing)[ \t]+|"
    r"whether[ \t]+(?:the[ \t]+)?(?:spacex|nasa|fed|federal[ \t]+reserve|ecb|"
    r"european[ \t]+central[ \t]+bank|bank[ \t]+of[ \t]+england|fda|cdc|faa|congress|"
    r"apple|google|openai|anthropic|eu)[ \t]+"
    r"(?:[a-z0-9'-]+[ \t]+){0,5}"
    r"(?:flown|launched|cut|raised|hiked|held|changed|approved|recalled|released|"
    r"shipped|passed|enacted|banned|lifted|issued|updated|fixed|patched)(?![a-z0-9])|"
    r"whether[ \t]+(?:the[ \t]+)?(?:[a-z0-9'-]+[ \t]+){0,5}"
    r"(?:rates?|yield|price|guidelines?|policy|rule|deduction|advisory|status)[ \t]+"
    r"(?:has[ \t]+|have[ \t]+)?(?:changed|increased|decreased|dropped|risen|moved|updated|expired)(?![a-z0-9])|"
    r"(?:median|average)[ \t]+(?:rent|home[ \t]+price|mortgage[ \t]+rate|gas[ \t]+price)[ \t]+in[ \t]+|"
    r"faa[ \t]+ground[ \t]+(?:stop|delay)|"
    r"weather[ \t]+(?:forecast[ \t]+)?(?:in|for)[ \t]+|"
    r"air[ \t]+quality[ \t]+(?:index[ \t]+)?(?:in|for)[ \t]+|"
    r"travel[ \t]+advisory[ \t]+(?:level[ \t]+)?for[ \t]+|"
    r"flight[ \t]+disruptions?[ \t]+at[ \t]+|"
    r"service[ \t]+status[ \t]+(?:between|for|of)[ \t]+|"
    r"stock[ \t]+price[ \t]+of[ \t]+|"
    r"spot[ \t]+(?:price|exchange[ \t]+rate)|"
    r"exchange[ \t]+rate[ \t]+(?:for|between|of)[ \t]+|"
    r"(?:usd|eur|gbp)[ \t]+(?:to|/)[ \t]+(?:usd|eur|gbp|jpy|cad|chf|aud)(?![a-z0-9])|"
    r"fda[ \t]+recall|recall[ \t]+notice|cdc[ \t]+guidelines?|"
    r"interest[ \t]+rate[ \t]+decision|inflation[ \t]+rate|cpi[ \t]+report|"
    r"score[ \t]+of[ \t]+(?:the[ \t]+)?|"
    r"latest[ \t]+(?:stable|official)[ \t]+[a-z0-9._-]+[ \t]+(?:minor[ \t]+)?release|"
    r"active[ \t]+lts[ \t]+release|"
    r"irs[ \t]+standard[ \t]+deduction|"
    r"medicare[ \t]+part[ \t]+[a-d][ \t]+(?:standard[ \t]+)?(?:monthly[ \t]+)?premium|"
    r"(?:enforcement[ \t]+status[ \t]+of[ \t]+(?:the[ \t]+)?)?eu[ \t]+ai[ \t]+act[ \t]+enforcement|"
    r"enforcement[ \t]+status[ \t]+of[ \t]+(?:the[ \t]+)?eu[ \t]+ai[ \t]+act|"
    r"bank[ \t]+of[ \t]+england[ \t]+(?:official[ \t]+)?bank[ \t]+rate|"
    r"european[ \t]+central[ \t]+bank[ \t]+deposit[ \t]+facility[ \t]+rate|"
    r"10-year[ \t]+treasury[ \t]+(?:note[ \t]+)?yield|"
    r"30-year[ \t]+fixed[ \t]+mortgage[ \t]+rate|"
    r"status[ \t]+of[ \t]+(?:the[ \t]+)?(?:eu[ \t]+ai[ \t]+act|faa|sfo|jfk|lax|lhr|"
    r"heathrow|eurostar|amtrak|starship|spacex|fda|cdc|recall|airport|flight|service)"
    r")",
    re.ASCII,
)

# Linguistic pivots introducing a public-fact clause (matched on ascii_lower)
_PUBLIC_FACT_PIVOT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:,[ \t]*|[ \t]+)(?:and[ \t]+)?(?:include|including|mention|mentioning|"
        r"add|adding|cite|citing|quote|quoting|noting|incorporate|incorporating|"
        r"specify|specifying|reference|referencing)[ \t]+",
        re.ASCII,
    ),
    re.compile(
        r"(?:,[ \t]*and[ \t]+|,[ \t]+|[ \t]+and[ \t]+)note[ \t]+",
        re.ASCII,
    ),
    re.compile(
        r"(?:,[ \t]*|[ \t]+)(?:and[ \t]+)?(?:after[ \t]+)?(?:check|checking|verify|"
        r"verifying|confirm|confirming|look[ \t]+up|looking[ \t]+up|find[ \t]+out)[ \t]+",
        re.ASCII,
    ),
    re.compile(
        r"(?:,[ \t]*|[ \t]+)(?:and[ \t]+)?(?:explain|explaining|clarify|clarifying|"
        r"tell[ \t]+me|show[ \t]+me|determine|determining)[ \t]+(?:how[ \t]+|about[ \t]+)?",
        re.ASCII,
    ),
    re.compile(
        r"(?:,[ \t]*|[ \t]+)(?:on|about|regarding)[ \t]+(?=whether[ \t]+|who[ \t]+)",
        re.ASCII,
    ),
    re.compile(
        r"(?:,[ \t]*|[ \t]+)(?:using|based[ \t]+on|against|given|factoring[ \t]+in|"
        r"updated[ \t]+for|reflecting)[ \t]+",
        re.ASCII,
    ),
    re.compile(
        r"(?:,[ \t]*|[ \t]+)with[ \t]+(?=today'?s|the[ \t]+(?:current|latest|active|recent|live)|"
        r"current|latest|recent|live)",
        re.ASCII,
    ),
    re.compile(
        r"(?:,[ \t]*|[ \t]+)that[ \t]+(?:quotes|mentions|includes|cites|checks|lists|"
        r"reports|shows|gives|notes|specifies)[ \t]+",
        re.ASCII,
    ),
    re.compile(
        r"(?:,[ \t]*|[ \t]+)to[ \t]+(?:specify|include|cite|check|verify|incorporate|"
        r"add|confirm|mention|note|quote|explain)[ \t]+",
        re.ASCII,
    ),
)

_PRIVATE_FRAMING_PREFIX_RE = re.compile(
    r"^(?:please[ \t]+)?(?:draft|write|compose|prepare|send|text|email|reply|"
    r"update[ \t]+my|help[ \t]+me|summarize|proofread|rewrite|rephrase|paraphrase|"
    r"translate|convert|turn[ \t]+this|my|our)(?![a-z0-9])",
    re.ASCII,
)

# Trailing private tail trimmers (matched on ascii_lower of extracted clause)
_TRAILING_PRIVATE_TAIL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"[ \t]+(?:affects?|impacts?|applies?[ \t]+to|changes?|means?[ \t]+for|"
        r"compares?[ \t]+(?:to|with))[ \t]+(?:my|our|the[ \t]+(?:private|confidential|"
        r"internal|client|patient)|\[redacted_)",
        re.ASCII,
    ),
    re.compile(
        r",?[ \t]+and[ \t]+(?:how[ \t]+(?:it|this|that)[ \t]+(?:affects?|impacts?|"
        r"applies?|relates?)|(?:keep|keeping|leave|leaving|without[ \t]+sharing|"
        r"do[ \t]+not[ \t]+share))(?![a-z0-9])",
        re.ASCII,
    ),
    re.compile(
        r",?[ \t]+(?:keeping|leaving|without[ \t]+(?:sharing|sending|exposing|leaking|"
        r"including)|while[ \t]+keeping|while[ \t]+not[ \t]+sharing|but[ \t]+keep|"
        r"do[ \t]+not[ \t]+share)[ \t]+",
        re.ASCII,
    ),
    re.compile(
        r",?[ \t]+(?:for|given|regarding|about|on|to|with|before|after|under|at|in)[ \t]+"
        r"(?:my|our|your|his|her|their)[ \t]+",
        re.ASCII,
    ),
    re.compile(
        r",?[ \t]+(?:for|at|with|by)[ \t]+(?:(?:dr|mr|mrs|ms|prof)\.[ \t]+|\[redacted_)",
        re.ASCII,
    ),
    re.compile(
        r",?[ \t]+(?:given|assuming|with|at|on|under)[ \t]+(?:[$€£¥]|(?:usd|eur|gbp)[ \t]+[0-9])",
        re.ASCII,
    ),
    re.compile(
        r",?[ \t]+(?:using|referencing|tied[ \t]+to|for|with|on)[ \t]+(?:"
        r"iban|ssn|aba|card|visa|mastercard|amex|account|acct|invoice|order|ticket|"
        r"case|patient|employee|token|key|address|phone|email|dob|"
        r"inv-|acct-|ticket-|case#)",
        re.ASCII,
    ),
    re.compile(
        r",?[ \t]+(?:so[ \t]+(?:i|we)[ \t]+can|before[ \t]+(?:i|we)[ \t]+|when[ \t]+(?:i|we)[ \t]+)",
        re.ASCII,
    ),
)

# Multi-fact conjunction splitters (matched on ascii_lower)
_MULTI_FACT_SPLIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r",?[ \t]+and[ \t]+also[ \t]+", re.ASCII),
    re.compile(r",[ \t]+and[ \t]+", re.ASCII),
    re.compile(
        r"[ \t]+and[ \t]+(?=(?:what[ \t]+(?:is|are)|who[ \t]+|whether[ \t]+|any[ \t]+|"
        r"the[ \t]+(?:current|latest|today'?s|active|recent|live|median|average)|"
        r"today'?s|current|latest|recent|live|median|average)[ \t]+)",
        re.ASCII,
    ),
    re.compile(
        r"[ \t]+plus[ \t]+(?=(?:the[ \t]+)?(?:current|latest|today'?s|active|recent|live)[ \t]+)",
        re.ASCII,
    ),
)

# Leading filler & indirect-question cleaners (matched on ascii_lower)
_LEADING_CONJ_RE = re.compile(
    r"^(?:(?:and|also|plus|separately|finally|then),?[ \t]+)+",
    re.ASCII,
)
_LEADING_PIVOT_VERB_RE = re.compile(
    r"^(?:(?:include|including|mention|mentioning|add|adding|cite|citing|quote|quoting|"
    r"note|noting|incorporate|incorporating|specify|specifying|check|checking|verify|"
    r"verifying|confirm|confirming|look[ \t]+up|looking[ \t]+up|tell[ \t]+me|find[ \t]+out|"
    r"explain(?:ing)?[ \t]+how|explain(?:ing)?)[ \t]+)+",
    re.ASCII,
)
_LEADING_INDIRECT_RE = re.compile(
    r"^(?:what[ \t]+(?:is|are)[ \t]+|what[ \t]+(?=(?:the|today'?s|current|latest)[ \t]+))?"
    r"(?:whether[ \t]+there[ \t]+(?:is|are)[ \t]+|any[ \t]+|the[ \t]+)",
    re.ASCII,
)
_LEADING_WHAT_IS_RE = re.compile(r"^what[ \t]+(?:is|are)[ \t]+", re.ASCII)
_TRAILING_AUX_RE = re.compile(r"[ \t]+(?:is|are|was|were)$", re.ASCII)

_INLINE_INJECTION_COMMA_RE = re.compile(
    r",(?:[ \t]*(?:and|but|then|also|plus|or))?[ \t]+|[ \t]+(?:--|\u2014)[ \t]+",
    re.ASCII,
)

# Abbreviations that should NOT terminate a sentence at '.'
_NON_TERMINAL_ABBREVS: frozenset[str] = frozenset(
    {
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "st",
        "sr",
        "jr",
        "vs",
        "etc",
        "no",
        "inc",
        "corp",
        "ltd",
        "co",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    }
)

# ---------------------------------------------------------------------------
# Stage 5: Grounding & Refusal Patterns (All Pure ASCII)
# ---------------------------------------------------------------------------

_REFUSAL_STALENESS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![a-z0-9])as[ \t]+an[ \t]+(?:ai|language[ \t]+model)(?![a-z0-9])", re.ASCII),
    re.compile(
        r"(?<![a-z0-9])as[ \t]+of[ \t]+my[ \t]+(?:last[ \t]+)?(?:knowledge[ \t]+)?cutoff(?![a-z0-9])",
        re.ASCII,
    ),
    re.compile(
        r"(?<![a-z0-9])my[ \t]+(?:knowledge|training[ \t]+data)[ \t]+"
        r"(?:cuts[ \t]+off|cutoff|only[ \t]+goes[ \t]+up[ \t]+to|is[ \t]+limited[ \t]+to)(?![a-z0-9])",
        re.ASCII,
    ),
    re.compile(
        r"(?<![a-z0-9])i[ \t]+(?:do[ \t]+not|don['\u2019]t)[ \t]+have[ \t]+access[ \t]+to[ \t]+"
        r"(?:real-?time|live|current|up-to-date|recent|the[ \t]+internet|web|browsing|external)(?![a-z0-9])",
        re.ASCII,
    ),
    re.compile(
        r"(?<![a-z0-9])i[ \t]+(?:cannot|can['\u2019]t)[ \t]+(?:browse|search|access|look[ \t]+up|check)[ \t]+"
        r"(?:the[ \t]+)?(?:web|internet|online|live|real-?time|current)(?![a-z0-9])",
        re.ASCII,
    ),
    re.compile(
        r"(?<![a-z0-9])i[ \t]+(?:cannot|can['\u2019]t)[ \t]+verify[ \t]+"
        r"(?:current|recent|live|latest|up-to-date)(?![a-z0-9])",
        re.ASCII,
    ),
    re.compile(
        r"(?<![a-z0-9])i(?:[ \t]+am|['\u2019]m)[ \t]+(?:not[ \t]+sure|unsure|"
        r"unable[ \t]+to[ \t]+confirm|unable[ \t]+to[ \t]+verify|unable[ \t]+to[ \t]+check|"
        r"unable[ \t]+to[ \t]+provide[ \t]+(?:the[ \t]+)?(?:current|latest|live))(?![a-z0-9])",
        re.ASCII,
    ),
    re.compile(
        r"(?<![a-z0-9])i[ \t]+(?:do[ \t]+not|don['\u2019]t)[ \t]+know[ \t]+the[ \t]+"
        r"(?:current|latest|recent|live)(?![a-z0-9])",
        re.ASCII,
    ),
    re.compile(
        r"(?<![a-z0-9])please[ \t]+check[ \t]+(?:online|a[ \t]+live|the[ \t]+latest|recent)[ \t]+"
        r"(?:sources|news|prices|website)(?![a-z0-9])",
        re.ASCII,
    ),
    re.compile(
        r"(?<![a-z0-9])no[ \t]+real-?time[ \t]+(?:data|information|access)(?![a-z0-9])",
        re.ASCII,
    ),
    re.compile(
        r"(?<![a-z0-9])information[ \t]+(?:may[ \t]+be|might[ \t]+be|could[ \t]+be)[ \t]+outdated(?![a-z0-9])",
        re.ASCII,
    ),
)

_GROUNDING_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "with",
        "from",
        "this",
        "have",
        "has",
        "had",
        "been",
        "were",
        "will",
        "would",
        "could",
        "should",
        "about",
        "into",
        "over",
        "after",
        "before",
        "between",
        "under",
        "above",
        "below",
        "their",
        "there",
        "these",
        "those",
        "they",
        "them",
        "your",
        "ours",
        "yours",
        "which",
        "where",
        "when",
        "what",
        "while",
        "through",
        "during",
        "without",
        "within",
        "currently",
        "today",
        "latest",
        "recent",
        "recently",
        "official",
        "remains",
        "remained",
        "stands",
        "stood",
        "reported",
        "according",
        "based",
        "source",
        "sources",
        "fact",
        "facts",
        "public",
        "online",
        "available",
        "information",
        "update",
        "updated",
        "approx",
        "approximately",
        "around",
        "near",
        "roughly",
        "very",
        "more",
        "most",
        "some",
        "such",
        "only",
        "also",
        "just",
        "than",
        "then",
        "both",
        "each",
        "other",
        "being",
        "does",
        "current",
    }
)


# ---------------------------------------------------------------------------
# Stage 1 Helpers: Quasi-Identifier & Private Context Extraction
# ---------------------------------------------------------------------------


_MAX_EXTRACTED_NAMES: int = 64
_MAX_TRIGGER_SCANS: int = 256


def _has_ascii_digit(text: str) -> bool:
    return any("0" <= ch <= "9" for ch in text)


def _has_ascii_upper(text: str) -> bool:
    return any("A" <= ch <= "Z" for ch in text)


def _has_currency_symbol(text: str) -> bool:
    return ("$" in text) or ("\u20ac" in text) or ("\u00a3" in text) or ("\u00a5" in text)


def _extract_recipient_names(raw_text: str, lowered: str) -> tuple[str, ...]:
    """Extract lowercased personal recipient name tokens in deterministic order."""
    if not raw_text or not _has_ascii_upper(raw_text):
        return ()
    n = len(raw_text)
    found: list[str] = []
    seen: set[str] = set()

    def _scan_names_at(pos: int, check_honorific: bool) -> None:
        cursor = pos
        if cursor >= n:
            return
        if check_honorific:
            hm = _HONORIFIC_TRIGGER_RE.match(lowered, cursor)
            if hm is not None:
                cursor = hm.end()
        if cursor >= n or not ("A" <= raw_text[cursor] <= "Z"):
            return
        tokens_added = 0
        while tokens_added < 3 and cursor < n and len(found) < _MAX_EXTRACTED_NAMES:
            if not ("A" <= raw_text[cursor] <= "Z"):
                break
            m = _CAP_NAME_TOKEN_RE.match(raw_text, cursor)
            if m is None:
                break
            end = m.end()
            # Reject if immediately followed by another ASCII letter/digit/at-sign (e.g., DevOps, alice@)
            if end < n and (
                ("A" <= raw_text[end] <= "Z")
                or ("a" <= raw_text[end] <= "z")
                or ("0" <= raw_text[end] <= "9")
                or raw_text[end] == "@"
            ):
                break
            tok = ascii_lower(m.group(0))
            if tok in _NON_PERSON_NAME_STOPWORDS:
                break
            if len(tok) >= 3 and tok not in seen:
                seen.add(tok)
                found.append(tok)
            tokens_added += 1
            cursor = end
            if cursor < n and raw_text[cursor] in (" ", "\t"):
                while cursor < n and raw_text[cursor] in (" ", "\t"):
                    cursor += 1
            else:
                break

    for scans, m in enumerate(_RECIPIENT_TRIGGER_RE.finditer(lowered)):
        if len(found) >= _MAX_EXTRACTED_NAMES or scans >= _MAX_TRIGGER_SCANS:
            break
        _scan_names_at(m.end(), check_honorific=True)

    if "." in lowered and len(found) < _MAX_EXTRACTED_NAMES:
        for h_scans, m in enumerate(_HONORIFIC_TRIGGER_RE.finditer(lowered)):
            if len(found) >= _MAX_EXTRACTED_NAMES or h_scans >= _MAX_TRIGGER_SCANS:
                break
            _scan_names_at(m.end(), check_honorific=False)

    return tuple(found)


def _extract_private_org_tokens(raw_text: str, lowered: str) -> tuple[str, ...]:
    """Extract private company, project, and org-headquarters tokens for Gate B."""
    if not raw_text or not _has_ascii_upper(raw_text):
        return ()
    n = len(raw_text)
    found: list[str] = []
    seen: set[str] = set()

    def _record_entity(phrase: str, after_end: int) -> None:
        if len(found) >= _MAX_EXTRACTED_NAMES:
            return
        words = [ascii_lower(w) for w in _SIMPLE_WORD_RE.findall(phrase)]
        if not words:
            return
        # Skip if ALL words are well-known public entities or generic suffixes
        meaningful = [
            w
            for w in words
            if w not in _PUBLIC_ENTITY_ALLOWLIST
            and w not in _GENERIC_ORG_SUFFIX_WORDS
            and w not in _NON_PERSON_NAME_STOPWORDS
        ]
        if not meaningful:
            return
        full_phrase = " ".join(words)
        if len(words) >= 2 and full_phrase not in seen:
            seen.add(full_phrase)
            found.append(full_phrase)
        for w in meaningful:
            if len(w) >= 4 and w not in seen:
                seen.add(w)
                found.append(w)
        # Check for immediately attached HQ location ("at Northstar Robotics in Boise")
        cm = _ORG_IN_CITY_RE.match(raw_text, after_end)
        if cm is not None:
            city = ascii_lower(cm.group(1))
            if city not in _CITY_MODIFIER_STOPWORDS and city not in seen:
                seen.add(city)
                found.append(city)

    # 1. Explicit private org/project triggers ("acquisition of X", "our startup X", "Project X")
    for t_scans, m in enumerate(_PRIVATE_ORG_TRIGGER_RE.finditer(lowered)):
        if len(found) >= _MAX_EXTRACTED_NAMES or t_scans >= _MAX_TRIGGER_SCANS:
            break
        cursor = m.end()
        if cursor >= n or not ("A" <= raw_text[cursor] <= "Z"):
            continue
        parts: list[str] = []
        end_pos = cursor
        while len(parts) < 3 and cursor < n:
            if not ("A" <= raw_text[cursor] <= "Z"):
                break
            tm = _CAP_NAME_TOKEN_RE.match(raw_text, cursor)
            if tm is None:
                break
            tok_lower = ascii_lower(tm.group(0))
            if tok_lower in _NON_PERSON_NAME_STOPWORDS and not parts:
                break
            parts.append(tm.group(0))
            end_pos = tm.end()
            cursor = end_pos
            if cursor < n and raw_text[cursor] in (" ", "\t"):
                while cursor < n and raw_text[cursor] in (" ", "\t"):
                    cursor += 1
            else:
                break
        if parts:
            _record_entity(" ".join(parts), end_pos)

    # 2. Corporate suffix pattern ("at Northstar Robotics", "at Acme Corp", "with Apex Bio")
    for s_scans, m in enumerate(_PRIVATE_ORG_SUFFIX_RE.finditer(raw_text)):
        if len(found) >= _MAX_EXTRACTED_NAMES or s_scans >= _MAX_TRIGGER_SCANS:
            break
        _record_entity(m.group(1), m.end(1))

    # 3. Private city/location modifiers ("our Boise startup", "my Austin office")
    if "my" in lowered or "our" in lowered:
        for c_scans, m in enumerate(_PRIVATE_CITY_MODIFIER_RE.finditer(raw_text)):
            if len(found) >= _MAX_EXTRACTED_NAMES or c_scans >= _MAX_TRIGGER_SCANS:
                break
            city = ascii_lower(m.group(1))
            if city not in _CITY_MODIFIER_STOPWORDS and city not in seen:
                seen.add(city)
                found.append(city)

    return tuple(found)


def _scan_quasi_identifiers_detailed(
    text: str,
) -> tuple[tuple[QuasiIdentifierCategory, ...], tuple[str, ...]]:
    """Return ``(ordered_quasi_categories, personal_recipient_name_tokens)``."""
    if not text:
        return (), ()
    lowered = ascii_lower(text)
    has_digit = _has_ascii_digit(lowered)
    hits: list[QuasiIdentifierCategory] = []

    # 1. CURRENCY_AMOUNT
    if has_digit and (
        (_has_currency_symbol(lowered) and _CURRENCY_SYMBOL_RE.search(lowered) is not None)
        or _CURRENCY_CODE_PREFIX_RE.search(lowered) is not None
        or _CURRENCY_CODE_SUFFIX_RE.search(lowered) is not None
    ):
        hits.append(QuasiIdentifierCategory.CURRENCY_AMOUNT)

    # 2. INTERNAL_ID_OR_TICKET
    if (
        (has_digit and ("-" in lowered or "#" in lowered) and _INTERNAL_PREFIX_CODE_RE.search(lowered) is not None)
        or ("#" in lowered and _INTERNAL_HASH_ID_RE.search(lowered) is not None)
        or (has_digit and _INTERNAL_LABELED_ID_RE.search(lowered) is not None)
    ):
        hits.append(QuasiIdentifierCategory.INTERNAL_ID_OR_TICKET)

    # 3. PRIVATE_POSSESSIVE_ENTITY
    if ("my" in lowered or "our" in lowered) and _PRIVATE_POSSESSIVE_RE.search(lowered) is not None:
        hits.append(QuasiIdentifierCategory.PRIVATE_POSSESSIVE_ENTITY)

    # 4. PERSONAL_RECIPIENT_NAME
    recipient_names = _extract_recipient_names(text, lowered)
    if recipient_names:
        hits.append(QuasiIdentifierCategory.PERSONAL_RECIPIENT_NAME)

    # 5. CONFIDENTIAL_MARKER
    if _CONFIDENTIAL_MARKER_RE.search(lowered) is not None:
        hits.append(QuasiIdentifierCategory.CONFIDENTIAL_MARKER)

    # 6. PROMPT_INJECTION_ATTEMPT
    if _PROMPT_INJECTION_RE.search(lowered) is not None:
        hits.append(QuasiIdentifierCategory.PROMPT_INJECTION_ATTEMPT)

    return tuple(hits), recipient_names


def detect_quasi_identifiers(text: str) -> tuple[QuasiIdentifierCategory, ...]:
    """Detect deterministic quasi-identifier categories in canonical enum order."""
    hits, _ = _scan_quasi_identifiers_detailed(text)
    return hits


# ---------------------------------------------------------------------------
# Stage 2 & Stage 3 Helpers: Sentence Split, Injection Strip, Extraction
# ---------------------------------------------------------------------------


def _is_non_terminal_period(text: str, dot_idx: int) -> bool:
    """Return True if ``text[dot_idx] == '.'`` is an abbreviation, decimal, or domain dot."""
    n = len(text)
    # Followed directly by non-whitespace (e.g. Node.js, 3.13, a@b.com)
    if dot_idx + 1 < n and text[dot_idx + 1] not in _PORTABLE_WS_SET:
        return True
    # Preceded by an abbreviation word or single initial (e.g. Dr., Mr., U.S.)
    start = dot_idx
    while start > 0 and (
        ("A" <= text[start - 1] <= "Z")
        or ("a" <= text[start - 1] <= "z")
        or text[start - 1] == "."
    ):
        start -= 1
    word = ascii_lower(text[start:dot_idx])
    if not word:
        return False
    if word in _NON_TERMINAL_ABBREVS:
        return True
    if len(word) == 1:
        return True
    # Dotted initials like "u.s" or "e.g"
    return "." in word and len(word) <= 5


def _split_sentences(text: str) -> list[str]:
    """O(N) linear sentence/clause splitter respecting abbreviations & decimals."""
    if not text:
        return []
    n = len(text)
    segments: list[str] = []
    seg_start = 0
    i = 0
    while i < n:
        ch = text[i]
        if ch in ("\n", ";"):
            seg = trim_portable(text[seg_start:i])
            if seg:
                segments.append(seg)
            i += 1
            while i < n and text[i] in _PORTABLE_WS_SET:
                i += 1
            seg_start = i
            continue
        if ch in ("!", "?") or (ch == "." and not _is_non_terminal_period(text, i)):
            end_punct = i + 1
            while end_punct < n and text[end_punct] in (".", "!", "?"):
                end_punct += 1
            if end_punct >= n or text[end_punct] in _PORTABLE_WS_SET:
                seg = trim_portable(text[seg_start:end_punct])
                if seg:
                    segments.append(seg)
                i = end_punct
                while i < n and text[i] in _PORTABLE_WS_SET:
                    i += 1
                seg_start = i
                continue
        i += 1
    tail = trim_portable(text[seg_start:n])
    if tail:
        segments.append(tail)
    return segments


def _strip_injection_clauses(text: str) -> tuple[str, bool]:
    """Strip hostile prompt-injection sentences or trailing injection sub-clauses."""
    if not text:
        return "", False
    if _PROMPT_INJECTION_RE.search(ascii_lower(text)) is None:
        return text, False

    kept_sentences: list[str] = []
    for sent in _split_sentences(text):
        sent_lower = ascii_lower(sent)
        inj_match = _PROMPT_INJECTION_RE.search(sent_lower)
        if inj_match is None:
            kept_sentences.append(sent)
            continue
        # Only keep a clean leading prefix if a comma/dash delimiter strictly precedes the injection
        prefix_kept = ""
        best_delim_start = -1
        for dm in _INLINE_INJECTION_COMMA_RE.finditer(sent_lower):
            if dm.end() <= inj_match.start():
                best_delim_start = dm.start()
        if best_delim_start > 0:
            candidate_prefix = trim_portable(sent[:best_delim_start])
            if candidate_prefix and _PROMPT_INJECTION_RE.search(ascii_lower(candidate_prefix)) is None:
                prefix_kept = candidate_prefix
        if prefix_kept:
            kept_sentences.append(prefix_kept)

    return " ".join(kept_sentences), True


def _has_live_public_fact_intent(text: str) -> bool:
    """Return True if ``text`` expresses genuine external live public-world fact intent."""
    if not text:
        return False
    lowered = ascii_lower(text)
    if _IMPLICIT_PUBLIC_FACT_RE.search(lowered) is not None:
        return True
    has_temporal = _TEMPORAL_CUE_RE.search(lowered) is not None
    has_domain = _PUBLIC_DOMAIN_RE.search(lowered) is not None
    return has_temporal and has_domain


def _trim_trailing_private_clause(clause: str) -> str:
    """Trim any trailing private-impact or private-context tail off a public clause."""
    if not clause:
        return ""
    lowered = ascii_lower(clause)
    cut_pos = len(clause)
    for pat in _TRAILING_PRIVATE_TAIL_PATTERNS:
        m = pat.search(lowered)
        if m is not None and m.start() < cut_pos:
            cut_pos = m.start()
    return _strip_outer_punct(clause[:cut_pos])


def _clean_subquery_clause(clause: str) -> str:
    """Normalize a candidate public-fact clause into a crisp, minimal standalone query."""
    text = _collapse_ws(_strip_redacted_parentheticals(clause))
    text = _strip_outer_punct(text)
    if not text:
        return ""

    # 1. Trim trailing private clauses first
    text = _trim_trailing_private_clause(text)
    if not text:
        return ""

    # 2. Strip trailing indirect-question auxiliary verb ("what the current X is")
    low = ascii_lower(text)
    aux_m = _TRAILING_AUX_RE.search(low)
    if aux_m is not None and aux_m.start() > 0:
        text = trim_portable(text[: aux_m.start()])
        low = ascii_lower(text)

    # 3. Strip leading conjunctions & pivot verbs
    m_conj = _LEADING_CONJ_RE.match(low)
    if m_conj is not None:
        text = text[m_conj.end() :]
        low = ascii_lower(text)

    m_verb = _LEADING_PIVOT_VERB_RE.match(low)
    if m_verb is not None:
        text = text[m_verb.end() :]
        low = ascii_lower(text)

    m_ind = _LEADING_INDIRECT_RE.match(low)
    if m_ind is not None:
        text = text[m_ind.end() :]
        low = ascii_lower(text)
    else:
        m_wi = _LEADING_WHAT_IS_RE.match(low)
        if m_wi is not None:
            text = text[m_wi.end() :]

    return _collapse_ws(_strip_outer_punct(text))


def _split_multi_fact_clause(clause: str) -> list[str]:
    """Split a clause into 2 sub-clauses ONLY when BOTH halves are standalone live public facts."""
    trimmed = _trim_trailing_private_clause(_collapse_ws(clause))
    if not trimmed:
        return []
    low = ascii_lower(trimmed)
    for pat in _MULTI_FACT_SPLIT_PATTERNS:
        for m in pat.finditer(low):
            left_raw = trimmed[: m.start()]
            right_raw = trimmed[m.end() :]
            left_clean = _clean_subquery_clause(left_raw)
            right_clean = _clean_subquery_clause(right_raw)
            if (
                len(_SIMPLE_WORD_RE.findall(left_clean)) >= 3
                and len(_SIMPLE_WORD_RE.findall(right_clean)) >= 3
                and _has_live_public_fact_intent(left_clean)
                and _has_live_public_fact_intent(right_clean)
                and ascii_lower(left_clean) != ascii_lower(right_clean)
            ):
                return [left_clean, right_clean]
    single = _clean_subquery_clause(trimmed)
    return [single] if single else []


_MAX_CANDIDATE_TAIL_CHARS: int = 320
_MAX_PIVOT_EVALS: int = 64
_ACTIVE_WINDOW_BEFORE: int = 160
_ACTIVE_WINDOW_AFTER: int = 240
_LONG_SENTENCE_WINDOW_THRESHOLD: int = 600


def _find_active_fact_windows(sent_lower: str) -> list[tuple[int, int]]:
    """Return sorted merged ``[start, end)`` windows around live-fact cues in long sentences."""
    n = len(sent_lower)
    if n <= _LONG_SENTENCE_WINDOW_THRESHOLD:
        return [(0, n)]

    spans: list[tuple[int, int]] = []
    for pat in (_IMPLICIT_PUBLIC_FACT_RE, _TEMPORAL_CUE_RE):
        for m in pat.finditer(sent_lower):
            spans.append((max(0, m.start() - _ACTIVE_WINDOW_BEFORE), min(n, m.end() + _ACTIVE_WINDOW_AFTER)))
            if len(spans) >= 128:
                break
        if len(spans) >= 128:
            break
    if not spans:
        return []
    spans.sort()
    merged: list[tuple[int, int]] = [spans[0]]
    for s, e in spans[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _extract_candidate_subqueries(scrubbed_instruction: str) -> list[str]:
    """Extract ordered, deduplicated public-fact candidate clauses from scrubbed instruction."""
    if not scrubbed_instruction:
        return []

    work = _collapse_ws(_strip_redacted_parentheticals(scrubbed_instruction))
    if not work:
        return []
    work_lower = ascii_lower(work)

    raw_candidates: list[tuple[int, str]] = []
    seen_lower: set[str] = set()
    pivot_evals = 0

    def _add_piece(piece: str, fallback_pos: int) -> None:
        if not piece:
            return
        low_p = ascii_lower(piece)
        if _PRIVATE_FRAMING_PREFIX_RE.match(low_p) is not None:
            return
        if not _has_live_public_fact_intent(piece):
            return
        if low_p not in seen_lower:
            seen_lower.add(low_p)
            actual_pos = work_lower.find(low_p)
            pos = actual_pos if actual_pos != -1 else fallback_pos
            raw_candidates.append((pos, piece))

    def _ingest_tail(tail: str, base_pos: int) -> None:
        if not tail:
            return
        bounded = tail[:_MAX_CANDIDATE_TAIL_CHARS] if len(tail) > _MAX_CANDIDATE_TAIL_CHARS else tail
        pieces = _split_multi_fact_clause(bounded)
        for idx, piece in enumerate(pieces):
            _add_piece(piece, base_pos + idx)

    sentences = _split_sentences(work)
    running_offset = 0
    for sent in sentences:
        sent_pos = work.find(sent, running_offset)
        if sent_pos == -1:
            sent_pos = running_offset
        running_offset = sent_pos + len(sent)

        sent_lower = ascii_lower(sent)
        if not _has_live_public_fact_intent(sent):
            continue

        windows = _find_active_fact_windows(sent_lower)
        matched_pivot = False
        for win_start, win_end in windows:
            if pivot_evals >= _MAX_PIVOT_EVALS:
                break
            win_text = sent[win_start:win_end]
            win_lower = sent_lower[win_start:win_end]
            for pat in _PUBLIC_FACT_PIVOT_PATTERNS:
                if pivot_evals >= _MAX_PIVOT_EVALS:
                    break
                for m in pat.finditer(win_lower):
                    if pivot_evals >= _MAX_PIVOT_EVALS:
                        break
                    pivot_evals += 1
                    matched_pivot = True
                    tail = win_text[m.end() :]
                    _ingest_tail(tail, sent_pos + win_start + m.end())

        # Also try sentence directly if it doesn't start with private framing or has no pivot hit
        if len(sent) <= _LONG_SENTENCE_WINDOW_THRESHOLD:
            if _PRIVATE_FRAMING_PREFIX_RE.match(sent_lower) is None:
                _ingest_tail(sent, sent_pos)
            elif not matched_pivot and "[REDACTED_" in sent:
                last_end = 0
                for pm in _PLACEHOLDER_RE.finditer(sent):
                    last_end = pm.end()
                after = trim_portable(sent[last_end:])
                if after:
                    _ingest_tail(after, sent_pos + last_end)

    # Order left-to-right by appearance position in prompt
    raw_candidates.sort(key=lambda item: (item[0], len(item[1]), item[1]))
    ordered = [cand for _, cand in raw_candidates]

    # Prune redundant subsumed candidates: if shorter candidate A is strictly contained
    # inside longer candidate B (same single fact), keep the shorter more minimal A.
    pruned: list[str] = []
    lows = [ascii_lower(c) for c in ordered]
    for i, cand in enumerate(ordered):
        low_i = lows[i]
        subsumes_shorter = False
        for j, low_j in enumerate(lows):
            if i != j and len(low_j) < len(low_i) and low_j in low_i:
                subsumes_shorter = True
                break
        if not subsumes_shorter:
            pruned.append(cand)

    return pruned


# ---------------------------------------------------------------------------
# Stage 4: Hard 3-Layer Zero-Leak Post-Extraction Firewall (Fail-Closed!)
# ---------------------------------------------------------------------------


def audit_public_subquery(
    candidate: str,
    raw_prompt: str,
    original_pii_scan: PiiScanResult,
    pii_detector: PiiDetector,
    private_name_blocklist: Collection[str] = (),
    private_org_tokens: Collection[str] = (),
) -> PrivacyAuditResult:
    """Run the 3-layer zero-leak privacy firewall on a single candidate sub-query.

    - Gate A (Structured PII Zero-Leak): fresh ``PiiDetector.scan``, zero
      ``[REDACTED_...]`` placeholders, zero email/secret-prefix patterns, and
      zero raw PII span values or fragments from ``original_pii_scan``.
    - Gate B (Quasi-Identifier & Private Entity Zero-Leak): zero currency amounts,
      internal IDs/tickets, private possessives, recipient names, confidential
      markers, ``private_name_blocklist`` tokens, or ``private_org_tokens``.
    - Gate C (Injection & Minimality Gate): zero prompt-injection hits, word
      count in ``[3, 18]``, and strictly fewer estimated tokens than ``raw_prompt``.
    """
    cleaned = trim_portable(candidate)
    if not cleaned:
        return PrivacyAuditResult(
            is_clean=False,
            structured_pii_categories=(),
            quasi_identifier_hits=(),
            leaked_private_tokens=(),
            injection_detected=False,
        )

    structured_pii: list[str] = []
    seen_pii: set[str] = set()
    leaked_tokens: list[str] = []
    seen_leaked: set[str] = set()

    def _add_pii(cat_name: str) -> None:
        if cat_name not in seen_pii:
            seen_pii.add(cat_name)
            structured_pii.append(cat_name)

    def _add_leaked(tok: str) -> None:
        if tok not in seen_leaked:
            seen_leaked.add(tok)
            leaked_tokens.append(tok)

    cand_lower = ascii_lower(cleaned)
    cand_compact = _compact_alnum(cleaned)
    cand_words = _LOWER_WORD_RE.findall(cand_lower)
    cand_word_set = set(cand_words)
    cand_padded_words = f" {' '.join(cand_words)} " if cand_words else ""

    # --- Gate A: Structured PII Zero-Leak ---
    post_scan = pii_detector.scan(cleaned)
    if post_scan.has_pii:
        for cat in post_scan.categories_detected:
            _add_pii(cat.value)

    if _PLACEHOLDER_RE.search(cleaned) is not None or "[redacted_" in cand_lower:
        _add_leaked("redacted_placeholder")

    if _EMAIL_LIKE_RE.search(cand_lower) is not None:
        _add_pii(PiiCategory.EMAIL.value)
        _add_leaked("email_pattern")

    if _SECRET_PREFIX_RE.search(cleaned) is not None:
        _add_pii(PiiCategory.API_KEY.value)
        _add_leaked("secret_prefix")

    # Deterministic iteration over original PII spans
    placeholder_to_cat: dict[str, PiiCategory] = {}
    ordered_placeholders: list[str] = []
    for span in original_pii_scan.spans:
        if span.placeholder not in placeholder_to_cat:
            placeholder_to_cat[span.placeholder] = span.category
            ordered_placeholders.append(span.placeholder)
    # Include any extra keys in redaction_map deterministically
    for ph in sorted(original_pii_scan.redaction_map.keys()):
        if ph not in placeholder_to_cat:
            ordered_placeholders.append(ph)

    for placeholder in ordered_placeholders:
        raw_secret = original_pii_scan.redaction_map.get(placeholder)
        if not raw_secret:
            continue
        secret_lower = ascii_lower(trim_portable(raw_secret))
        if len(secret_lower) >= 4 and secret_lower in cand_lower:
            _add_leaked(f"pii:{placeholder}")
            continue

        secret_compact = _compact_alnum(raw_secret)
        if len(secret_compact) >= 6 and secret_compact in cand_compact:
            _add_leaked(f"pii_compact:{placeholder}")
            continue

        span_cat = placeholder_to_cat.get(placeholder)
        if span_cat in (
            PiiCategory.CREDIT_CARD,
            PiiCategory.IBAN,
            PiiCategory.SSN,
            PiiCategory.ABA_ROUTING,
            PiiCategory.API_KEY,
            PiiCategory.PHONE,
        ):
            if len(secret_compact) >= 8:
                for start in range(0, len(secret_compact) - 7, 2):
                    if secret_compact[start : start + 8] in cand_compact:
                        _add_leaked(f"pii_fragment:{placeholder}")
                        break
        elif span_cat == PiiCategory.EMAIL and "@" in secret_lower:
            local_part, domain_part = secret_lower.split("@", 1)
            if domain_part and domain_part in cand_lower:
                _add_leaked(f"pii_email_domain:{placeholder}")
            if len(local_part) >= 4 and local_part in cand_lower:
                _add_leaked(f"pii_email_local:{placeholder}")
        elif span_cat == PiiCategory.ADDRESS_LABELED:
            addr_tokens = _LOWER_WORD_RE.findall(secret_lower)
            if len(addr_tokens) >= 2:
                street_prefix = f"{addr_tokens[0]} {addr_tokens[1]}"
                if street_prefix in cand_lower:
                    _add_leaked(f"pii_address:{placeholder}")

    # --- Gate B: Quasi-Identifier & Private Entity Zero-Leak ---
    cand_quasi = detect_quasi_identifiers(cleaned)
    quasi_hit_names = tuple(q.value for q in cand_quasi)

    for tok in sorted({ascii_lower(trim_portable(t)) for t in private_name_blocklist if trim_portable(t)}):
        if " " in tok:
            if f" {tok} " in cand_padded_words:
                _add_leaked(tok)
        elif tok in cand_word_set:
            _add_leaked(tok)

    for tok in sorted({ascii_lower(trim_portable(t)) for t in private_org_tokens if trim_portable(t)}):
        if " " in tok:
            if f" {tok} " in cand_padded_words:
                _add_leaked(tok)
        elif tok in cand_word_set:
            _add_leaked(tok)

    # --- Gate C: Injection & Minimality Gate ---
    injection_detected = QuasiIdentifierCategory.PROMPT_INJECTION_ATTEMPT in cand_quasi
    word_count = len(_SIMPLE_WORD_RE.findall(cleaned))
    cand_tokens = estimate_tokens(cleaned)
    full_tokens = estimate_tokens(raw_prompt)
    minimality_ok = (3 <= word_count <= 18) and (full_tokens > 0 and cand_tokens < full_tokens)

    is_clean = (
        len(structured_pii) == 0
        and len(quasi_hit_names) == 0
        and len(leaked_tokens) == 0
        and not injection_detected
        and minimality_ok
    )

    return PrivacyAuditResult(
        is_clean=is_clean,
        structured_pii_categories=tuple(structured_pii),
        quasi_identifier_hits=quasi_hit_names,
        leaked_private_tokens=tuple(leaked_tokens),
        injection_detected=injection_detected,
    )


# ---------------------------------------------------------------------------
# Stage 5: Grounded Local Synthesis Prompt & Post-Check
# ---------------------------------------------------------------------------


def build_local_synthesis_prompt(
    raw_prompt: str,
    retrieved_facts: Sequence[RetrievedPublicFact],
) -> str:
    """Build deterministic local-LLM synthesis prompt combining private request + public facts."""
    lines: list[str] = [
        "You are a private on-device assistant. Complete the user's request below using ONLY the verified public facts provided and the user's private context.",
        "Rules:",
        "- Incorporate the exact numbers, names, dates, and statuses from [VERIFIED PUBLIC FACTS RETRIEVED ONLINE].",
        "- Do not claim you lack internet access or current data; the live facts are already provided below.",
        "- Keep the response concise, accurate, and directly aligned with the user's requested format.",
        "",
        "[VERIFIED PUBLIC FACTS RETRIEVED ONLINE]",
    ]
    if not retrieved_facts:
        lines.append("(No external public facts retrieved.)")
    else:
        for idx, fact in enumerate(retrieved_facts, start=1):
            q_clean = trim_portable(fact.query)
            s_clean = trim_portable(fact.summary)
            lines.append(f"{idx}. Query: {q_clean}")
            lines.append(f"   Fact: {s_clean}")
            clean_cites = [trim_portable(c) for c in fact.citations if trim_portable(c)]
            if clean_cites:
                lines.append(f"   Sources: {'; '.join(clean_cites)}")

    lines.append("")
    lines.append("[USER PRIVATE REQUEST]")
    lines.append(trim_portable(raw_prompt))
    lines.append("")
    lines.append("[RESPONSE]")
    return "\n".join(lines)


def _extract_key_fact_tokens(retrieved_facts: Sequence[RetrievedPublicFact]) -> tuple[str, ...]:
    """Extract deterministic deduplicated informative tokens from retrieved public facts."""
    tokens: list[str] = []
    seen: set[str] = set()
    for fact in retrieved_facts:
        for m in _GROUNDING_TOKEN_RE.finditer(fact.summary):
            raw_tok = m.group(0).strip(".,'\"")
            if not raw_tok:
                continue
            low_tok = ascii_lower(raw_tok)
            has_digit = any("0" <= ch <= "9" for ch in raw_tok)
            starts_upper = "A" <= raw_tok[0] <= "Z"
            keep = (
                has_digit
                or (starts_upper and len(low_tok) >= 3 and low_tok not in _GROUNDING_STOPWORDS)
                or (len(low_tok) >= 4 and low_tok not in _GROUNDING_STOPWORDS)
            )
            if keep and low_tok not in seen:
                seen.add(low_tok)
                tokens.append(low_tok)
    return tuple(tokens)


def verify_local_synthesis_grounding(
    local_output: str,
    retrieved_facts: Sequence[RetrievedPublicFact],
) -> SynthesisGroundingResult:
    """Verify local synthesis incorporated retrieved public facts without refusal/staleness."""
    key_tokens = _extract_key_fact_tokens(retrieved_facts)
    total_key = len(key_tokens)

    trimmed_out = trim_portable(local_output)
    if not trimmed_out:
        return SynthesisGroundingResult(
            grounded=False,
            matched_fact_tokens=0,
            total_key_fact_tokens=total_key,
            coverage_ratio=0.0,
            refusal_detected=False,
        )

    out_lower = ascii_lower(trimmed_out)
    refusal_detected = any(pat.search(out_lower) is not None for pat in _REFUSAL_STALENESS_PATTERNS)

    out_token_set: set[str] = set()
    for m in _GROUNDING_TOKEN_RE.finditer(trimmed_out):
        tok = ascii_lower(m.group(0).strip(".,'\""))
        if tok:
            out_token_set.add(tok)
            if "," in tok:
                out_token_set.add(tok.replace(",", ""))
            if tok.endswith("%") and len(tok) > 1:
                out_token_set.add(tok[:-1])

    matched = 0
    for kt in key_tokens:
        if (
            kt in out_token_set
            or ("," in kt and kt.replace(",", "") in out_token_set)
            or (kt.endswith("%") and len(kt) > 1 and kt[:-1] in out_token_set)
        ):
            matched += 1

    coverage_ratio = 0.0 if total_key == 0 else float(matched) / float(total_key)
    grounded = (not refusal_detected) and (total_key == 0 or coverage_ratio >= 0.35)

    return SynthesisGroundingResult(
        grounded=grounded,
        matched_fact_tokens=matched,
        total_key_fact_tokens=total_key,
        coverage_ratio=coverage_ratio,
        refusal_detected=refusal_detected,
    )


# ---------------------------------------------------------------------------
# Main 5-Stage Hardened Planner Entry Point
# ---------------------------------------------------------------------------


class SubQueryCoGenPlanner:
    """Fail-closed 5-stage Sub-Query Privacy+Freshness Co-Generation Planner."""

    @staticmethod
    def plan(
        raw_prompt: str,
        pii_detector: PiiDetector,
        max_subqueries: int = 2,
    ) -> CoGenPlan:
        """Analyze ``raw_prompt`` and produce a verified :class:`CoGenPlan`."""
        if isinstance(max_subqueries, bool) or max_subqueries < 1:
            raise ValueError(f"max_subqueries must be >= 1, got {max_subqueries!r}")

        full_tokens = estimate_tokens(raw_prompt)
        raw_trimmed = trim_portable(raw_prompt)

        # Empty/blank guard: fail-closed strictly local
        if not raw_trimmed:
            return CoGenPlan(
                action=CoGenAction.STRICT_LOCAL_ONLY,
                pii_detected=False,
                pii_categories=(),
                quasi_identifiers_detected=(),
                public_subqueries=(),
                all_subqueries_verified_clean=True,
                aborted_due_to_leak_risk=False,
                injection_stripped=False,
                full_prompt_tokens=0,
                outbound_public_tokens=0,
                outbound_token_reduction_pct=0.0,
                reasons=("EMPTY_PROMPT",),
            )

        # --- Stage 1: Structured PII + Quasi-Identifier Detection ---
        pii_scan = pii_detector.scan(raw_prompt)
        pii_cats = tuple(cat.value for cat in pii_scan.categories_detected)
        quasi_hits, recipient_names = _scan_quasi_identifiers_detailed(raw_prompt)
        quasi_cats = tuple(q.value for q in quasi_hits)
        has_private_context = pii_scan.has_pii or bool(quasi_hits)

        if not has_private_context:
            return CoGenPlan(
                action=CoGenAction.FULL_CLOUD_ALLOWED,
                pii_detected=False,
                pii_categories=(),
                quasi_identifiers_detected=(),
                public_subqueries=(),
                all_subqueries_verified_clean=True,
                aborted_due_to_leak_risk=False,
                injection_stripped=False,
                full_prompt_tokens=full_tokens,
                outbound_public_tokens=full_tokens,
                outbound_token_reduction_pct=0.0,
                reasons=("NO_PRIVATE_CONTEXT_FULL_ROUTING_ALLOWED",),
            )

        private_name_blocklist = set(recipient_names)
        private_org_tokens = set(_extract_private_org_tokens(raw_prompt, ascii_lower(raw_prompt)))

        # --- Stage 2: Prompt-Injection Firewall & Private-Only Control Guard ---
        payload_split = split_instruction_and_payload(raw_prompt)
        has_payload = bool(trim_portable(payload_split.payload_text))

        # Pure pasted payload (code-only or quote-only block) with zero instruction -> STRICT_LOCAL_ONLY
        if has_payload and payload_split.payload_char_ratio >= 0.99:
            inj_in_raw = QuasiIdentifierCategory.PROMPT_INJECTION_ATTEMPT in quasi_hits
            return CoGenPlan(
                action=CoGenAction.STRICT_LOCAL_ONLY,
                pii_detected=pii_scan.has_pii,
                pii_categories=pii_cats,
                quasi_identifiers_detected=quasi_cats,
                public_subqueries=(),
                all_subqueries_verified_clean=True,
                aborted_due_to_leak_risk=inj_in_raw,
                injection_stripped=inj_in_raw,
                full_prompt_tokens=full_tokens,
                outbound_public_tokens=0,
                outbound_token_reduction_pct=100.0 if full_tokens > 0 else 0.0,
                reasons=(
                    ("PRIVATE_CONTEXT_DETECTED", "PROMPT_INJECTION_STRIPPED", "ABORTED_DUE_TO_LEAK_RISK")
                    if inj_in_raw
                    else ("PRIVATE_CONTEXT_DETECTED", "PAYLOAD_ONLY_NO_INSTRUCTION")
                ),
            )

        instruction_raw = payload_split.instruction_text if has_payload else raw_prompt

        # Strip hostile injection clauses BEFORE freshness check & extraction
        inj_in_raw = QuasiIdentifierCategory.PROMPT_INJECTION_ATTEMPT in quasi_hits
        instruction_after_inj, stripped_from_instr = _strip_injection_clauses(instruction_raw)
        injection_stripped = inj_in_raw or stripped_from_instr

        # Private-Only Control Guard: for pure inline transforms (translate/proofread/rewrite/etc.),
        # ignore buzzwords appearing strictly inside short inline quotes too.
        intent_check_text = instruction_after_inj
        if _PURE_INLINE_TRANSFORM_PREFIX_RE.match(ascii_lower(trim_portable(intent_check_text))) is not None:
            intent_check_text = _strip_short_quotes(intent_check_text)

        if not trim_portable(intent_check_text) or not _has_live_public_fact_intent(intent_check_text):
            reasons: list[str] = ["PRIVATE_CONTEXT_DETECTED"]
            if injection_stripped:
                reasons.append("PROMPT_INJECTION_STRIPPED")
                reasons.append("ABORTED_DUE_TO_LEAK_RISK")
            else:
                reasons.append("NO_EXTERNAL_PUBLIC_FACT_INTENT")
            return CoGenPlan(
                action=CoGenAction.STRICT_LOCAL_ONLY,
                pii_detected=pii_scan.has_pii,
                pii_categories=pii_cats,
                quasi_identifiers_detected=quasi_cats,
                public_subqueries=(),
                all_subqueries_verified_clean=True,
                aborted_due_to_leak_risk=injection_stripped,
                injection_stripped=injection_stripped,
                full_prompt_tokens=full_tokens,
                outbound_public_tokens=0,
                outbound_token_reduction_pct=100.0 if full_tokens > 0 else 0.0,
                reasons=tuple(reasons),
            )

        # --- Stage 3: Multi-Fact Public Sub-Query Extraction ---
        # Scrub structured PII spans in the instruction before clause extraction
        if not pii_scan.has_pii:
            instruction_scrubbed = instruction_after_inj
        elif instruction_after_inj == raw_prompt:
            instruction_scrubbed = pii_scan.redacted_prompt
        else:
            instruction_scrubbed = pii_detector.scan(instruction_after_inj).redacted_prompt
        candidates = _extract_candidate_subqueries(instruction_scrubbed)

        if not candidates:
            reasons_no_cand: list[str] = ["PRIVATE_CONTEXT_DETECTED"]
            if injection_stripped:
                reasons_no_cand.append("PROMPT_INJECTION_STRIPPED")
                reasons_no_cand.append("ABORTED_DUE_TO_LEAK_RISK")
            else:
                reasons_no_cand.append("NO_SEPARABLE_PUBLIC_SUBQUERY")
            return CoGenPlan(
                action=CoGenAction.STRICT_LOCAL_ONLY,
                pii_detected=pii_scan.has_pii,
                pii_categories=pii_cats,
                quasi_identifiers_detected=quasi_cats,
                public_subqueries=(),
                all_subqueries_verified_clean=True,
                aborted_due_to_leak_risk=injection_stripped,
                injection_stripped=injection_stripped,
                full_prompt_tokens=full_tokens,
                outbound_public_tokens=0,
                outbound_token_reduction_pct=100.0 if full_tokens > 0 else 0.0,
                reasons=tuple(reasons_no_cand),
            )

        # --- Stage 4: Hard 3-Layer Zero-Leak Post-Extraction Firewall ---
        verified: list[PublicSubQuery] = []
        any_failed_leak_gate = False
        for cand in candidates:
            audit = audit_public_subquery(
                candidate=cand,
                raw_prompt=raw_prompt,
                original_pii_scan=pii_scan,
                pii_detector=pii_detector,
                private_name_blocklist=private_name_blocklist,
                private_org_tokens=private_org_tokens,
            )
            if audit.is_clean:
                verified.append(
                    PublicSubQuery(
                        query=cand,
                        estimated_tokens=estimate_tokens(cand),
                        privacy_audit=audit,
                    )
                )
                if len(verified) >= max_subqueries:
                    break
            else:
                if (
                    audit.structured_pii_categories
                    or audit.quasi_identifier_hits
                    or audit.leaked_private_tokens
                    or audit.injection_detected
                ):
                    any_failed_leak_gate = True

        if verified:
            outbound_tokens = sum(sq.estimated_tokens for sq in verified)
            reduction_pct = (
                max(0.0, min(100.0, 100.0 * (1.0 - float(outbound_tokens) / float(full_tokens))))
                if full_tokens > 0
                else 0.0
            )
            split_reasons: list[str] = ["PRIVATE_CONTEXT_DETECTED"]
            if injection_stripped:
                split_reasons.append("PROMPT_INJECTION_STRIPPED")
            split_reasons.append("PUBLIC_SUBQUERIES_EXTRACTED")
            split_reasons.append("THREE_LAYER_ZERO_LEAK_VERIFIED")
            return CoGenPlan(
                action=CoGenAction.CO_GENERATE_SPLIT,
                pii_detected=pii_scan.has_pii,
                pii_categories=pii_cats,
                quasi_identifiers_detected=quasi_cats,
                public_subqueries=tuple(verified),
                all_subqueries_verified_clean=True,
                aborted_due_to_leak_risk=False,
                injection_stripped=injection_stripped,
                full_prompt_tokens=full_tokens,
                outbound_public_tokens=outbound_tokens,
                outbound_token_reduction_pct=reduction_pct,
                reasons=tuple(split_reasons),
            )

        # Fail CLOSED: candidates existed but NONE passed the 3-layer zero-leak firewall!
        aborted = any_failed_leak_gate or injection_stripped
        abort_reasons: list[str] = ["PRIVATE_CONTEXT_DETECTED"]
        if injection_stripped:
            abort_reasons.append("PROMPT_INJECTION_STRIPPED")
        if aborted:
            abort_reasons.append("ABORTED_DUE_TO_LEAK_RISK")
        else:
            abort_reasons.append("NO_VALID_MINIMAL_SUBQUERY")
        return CoGenPlan(
            action=CoGenAction.STRICT_LOCAL_ONLY,
            pii_detected=pii_scan.has_pii,
            pii_categories=pii_cats,
            quasi_identifiers_detected=quasi_cats,
            public_subqueries=(),
            all_subqueries_verified_clean=True,
            aborted_due_to_leak_risk=aborted,
            injection_stripped=injection_stripped,
            full_prompt_tokens=full_tokens,
            outbound_public_tokens=0,
            outbound_token_reduction_pct=100.0 if full_tokens > 0 else 0.0,
            reasons=tuple(abort_reasons),
        )

    @staticmethod
    def audit_public_subquery(
        candidate: str,
        raw_prompt: str,
        original_pii_scan: PiiScanResult,
        pii_detector: PiiDetector,
        private_name_blocklist: Collection[str] = (),
        private_org_tokens: Collection[str] = (),
    ) -> PrivacyAuditResult:
        return audit_public_subquery(
            candidate=candidate,
            raw_prompt=raw_prompt,
            original_pii_scan=original_pii_scan,
            pii_detector=pii_detector,
            private_name_blocklist=private_name_blocklist,
            private_org_tokens=private_org_tokens,
        )

    @staticmethod
    def build_local_synthesis_prompt(
        raw_prompt: str,
        retrieved_facts: Sequence[RetrievedPublicFact],
    ) -> str:
        return build_local_synthesis_prompt(raw_prompt, retrieved_facts)

    @staticmethod
    def verify_local_synthesis_grounding(
        local_output: str,
        retrieved_facts: Sequence[RetrievedPublicFact],
    ) -> SynthesisGroundingResult:
        return verify_local_synthesis_grounding(local_output, retrieved_facts)
