"""Portable text normalization, tokenization, char_wb n-grams, and 18 dense features.

Single source of truth imported by BOTH ``router_core.classifier`` and
``evals/src/router_evals/training/train_router.py`` so training, Python
inference, and Kotlin ``:router-core`` stay numerically identical (|Δp| <= 1e-6).

All regular expressions avoid bare ``\\s``, ``\\d``, ``\\w``, and ``\\b`` so
Python 3.12 and Kotlin/JVM 17 produce byte-for-byte identical outputs across
ASCII and Unicode inputs.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence

# Explicit portable whitespace class matching Python & Kotlin identically
_WS_CLASS = r"[ \t\n\r\x0b\x0c\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]"
_WS_RUN_RE = re.compile(_WS_CLASS + "+")
_PORTABLE_WS_CHARS: str = (
    " \t\n\r\x0b\x0c\u0085\u00a0\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)

# Portable ASCII word token regex (PROJECT.md §5.1)
WORD_TOKEN_REGEX = r"[a-z0-9]+(?:'[a-z0-9]+)?"
_WORD_TOKEN_RE = re.compile(WORD_TOKEN_REGEX)

# Structural dense feature regexes (explicit ASCII classes only)
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+|\r?\n+")
_LIST_ITEM_RE = re.compile(r"^[ \t]*(?:[-*\u2022]|[0-9]+[.)]) ")
_QUOTED_BLOCK_RE = re.compile(r'"[^"]{40,}"|\u201c[^\u201c\u201d]{40,}\u201d')
_URL_RE = re.compile(r"https?://")
_RECENT_YEAR_RE = re.compile(r"(?<![a-z0-9])202[4-9](?![a-z0-9])")

_CODE_MARKUP_CHARS: frozenset[str] = frozenset("`{}[]<>;=/\\")

# Exact ordered 18 dense feature names (PROJECT.md §5.1)
DENSE_FEATURE_NAMES: tuple[str, ...] = (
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

# Exact 4 canonical cue lists from PROJECT.md §5.1
TEMPORAL_RECENCY_CUES: tuple[str, ...] = (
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

COMPARATIVE_RESEARCH_CUES: tuple[str, ...] = (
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

CITATION_WEB_CUES: tuple[str, ...] = (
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

LOCAL_TRANSFORM_PREFIXES: tuple[str, ...] = (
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

DEFAULT_CUE_LISTS: dict[str, tuple[str, ...]] = {
    "temporal_recency": TEMPORAL_RECENCY_CUES,
    "comparative_research": COMPARATIVE_RESEARCH_CUES,
    "citation_web": CITATION_WEB_CUES,
    "local_transform_prefix": LOCAL_TRANSFORM_PREFIXES,
}


def compile_cue_patterns(phrases: Sequence[str]) -> tuple[tuple[str, re.Pattern[str]], ...]:
    """Compile (literal_phrase, ascii_boundary_pattern) pairs for fast exact counting."""
    return tuple(
        (p, re.compile(r"(?<![a-z0-9])" + re.escape(p) + r"(?![a-z0-9])"))
        for p in phrases
    )


def compile_prefix_pattern(prefixes: Sequence[str]) -> re.Pattern[str]:
    """Compile anchored start-of-string prefix pattern with trailing ASCII boundary."""
    ordered = sorted(prefixes, key=len, reverse=True)
    body = "|".join(re.escape(p) for p in ordered)
    return re.compile(r"^(?:" + body + r")(?![a-z0-9])")


class CompiledCueMatchers:
    """Pre-compiled regex matchers for the 4 canonical dense cue lists."""

    __slots__ = (
        "temporal_recency",
        "comparative_research",
        "citation_web",
        "local_transform_prefix",
    )

    def __init__(self, cue_lists: Mapping[str, Sequence[str]]) -> None:
        self.temporal_recency = compile_cue_patterns(cue_lists["temporal_recency"])
        self.comparative_research = compile_cue_patterns(cue_lists["comparative_research"])
        self.citation_web = compile_cue_patterns(cue_lists["citation_web"])
        self.local_transform_prefix = compile_prefix_pattern(cue_lists["local_transform_prefix"])


DEFAULT_CUE_MATCHERS = CompiledCueMatchers(DEFAULT_CUE_LISTS)


def trim_portable(text: str) -> str:
    """Strip leading and trailing whitespace using the portable 25-char Unicode set."""
    return text.strip(_PORTABLE_WS_CHARS)


def normalize_text(text: str) -> str:
    """Canonical 4-step normalization: NFKC -> lowercase -> collapse WS -> strip."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text)
    s = s.lower()
    s = _WS_RUN_RE.sub(" ", s)
    return s.strip(" ")


def tokenize_words(normalized: str) -> list[str]:
    """Extract ASCII lowercase/digit word tokens from normalized text."""
    if not normalized:
        return []
    return _WORD_TOKEN_RE.findall(normalized)


def extract_word_ngrams(words: Sequence[str]) -> list[str]:
    """Extract prefixed 1-gram and 2-gram word terms (`w:...`)."""
    terms = [f"w:{w}" for w in words]
    if len(words) > 1:
        terms.extend(f"w:{words[i]} {words[i + 1]}" for i in range(len(words) - 1))
    return terms


def extract_char_wb_ngrams(normalized: str) -> list[str]:
    """Extract word-boundary 3-4 char n-grams over Unicode code points (`c:...`).

    Splits ``normalized`` on single ASCII space ``' '``, pads each non-empty
    token as ``" " + token + " "``, and slices 3-grams and 4-grams strictly
    inside each padded token.
    """
    if not normalized:
        return []
    grams: list[str] = []
    for token in normalized.split(" "):
        if not token:
            continue
        padded = f" {token} "
        length = len(padded)
        if length >= 3:
            for i in range(length - 2):
                grams.append(f"c:{padded[i : i + 3]}")
        if length >= 4:
            for i in range(length - 3):
                grams.append(f"c:{padded[i : i + 4]}")
    return grams


def extract_tfidf_terms(normalized: str) -> list[str]:
    """Extract combined word 1-2g and char_wb 3-4g terms from normalized text."""
    if not normalized:
        return []
    words = tokenize_words(normalized)
    terms = extract_word_ngrams(words)
    terms.extend(extract_char_wb_ngrams(normalized))
    return terms


def extract_tfidf_terms_from_raw(raw_text: str) -> list[str]:
    """Canonical TF-IDF analyzer imported directly by both router_core and train_router."""
    return extract_tfidf_terms(normalize_text(raw_text))


def estimate_tokens(text: str, chars_per_token: float = 4.0) -> int:
    """Deterministic integer ceiling token estimate ``ceil(len(raw_trimmed) / chars_per_token)``."""
    if isinstance(chars_per_token, bool) or not math.isfinite(chars_per_token) or chars_per_token <= 0.0:
        raise ValueError(f"chars_per_token must be finite and > 0, got {chars_per_token!r}")
    raw_len = len(trim_portable(text))
    if raw_len == 0:
        return 0
    if chars_per_token == 4.0:
        return (raw_len + 3) // 4
    return math.ceil(raw_len / chars_per_token)


def _has_embedded_block(raw_trimmed: str) -> bool:
    if not raw_trimmed:
        return False
    if "```" in raw_trimmed:
        return True
    total_len = len(raw_trimmed)
    search_pos = 0
    while True:
        idx = raw_trimmed.find(":", search_pos)
        if idx == -1:
            break
        # Skip URL schemes like http:// or https://
        if raw_trimmed[idx + 1 : idx + 3] != "//" and (total_len - idx - 1) >= 60:
            return True
        search_pos = idx + 1
    return _QUOTED_BLOCK_RE.search(raw_trimmed) is not None


def _count_cue_matches(
    normalized: str, patterns: Sequence[tuple[str, re.Pattern[str]]]
) -> float:
    if not normalized:
        return 0.0
    total = 0
    for phrase, pat in patterns:
        if phrase in normalized:
            total += len(pat.findall(normalized))
    return float(total)


def extract_dense_features(
    raw_text: str,
    *,
    normalized: str | None = None,
    word_tokens: Sequence[str] | None = None,
    cue_matchers: CompiledCueMatchers | None = None,
) -> tuple[float, ...]:
    """Extract the exact 18 deterministic IEEE-754 float64 dense features."""
    matchers = DEFAULT_CUE_MATCHERS if cue_matchers is None else cue_matchers
    raw_trimmed = trim_portable(raw_text)
    raw_trimmed_len = len(raw_trimmed)
    norm = normalize_text(raw_text) if normalized is None else normalized
    words = tokenize_words(norm) if word_tokens is None else word_tokens
    num_words = len(words)

    # 0. char_len_log1p
    char_len_log1p = math.log1p(float(raw_trimmed_len))

    # 1. word_count_log1p
    word_count_log1p = math.log1p(float(num_words))

    # 2. sentence_count
    if raw_trimmed_len == 0:
        sentence_count = 0.0
    else:
        non_empty_segs = sum(
            1 for seg in _SENTENCE_SPLIT_RE.split(raw_trimmed) if trim_portable(seg) != ""
        )
        sentence_count = float(max(1, non_empty_segs))

    # 3. avg_word_len
    avg_word_len = (
        sum(len(w) for w in words) / float(num_words) if num_words > 0 else 0.0
    )

    # 4. question_mark_count
    question_mark_count = float(raw_trimmed.count("?"))

    # 5. has_multiple_questions
    has_multiple_questions = 1.0 if question_mark_count >= 2.0 else 0.0

    # 6. newline_count
    newline_count = float(raw_text.count("\n"))

    # 7. list_item_count
    list_item_count = (
        float(sum(1 for line in raw_text.split("\n") if _LIST_ITEM_RE.match(line) is not None))
        if raw_text
        else 0.0
    )

    # 8. code_markup_ratio
    denom = float(max(1, raw_trimmed_len))
    code_markup_count = sum(raw_trimmed.count(ch) for ch in _CODE_MARKUP_CHARS)
    code_markup_ratio = float(code_markup_count) / denom

    # 9. embedded_block_indicator
    embedded_block_indicator = 1.0 if _has_embedded_block(raw_trimmed) else 0.0

    # 10. url_count
    url_count = float(len(_URL_RE.findall(norm))) if ("://" in norm) else 0.0

    # 11. digit_ratio (strictly ASCII '0'..'9')
    ascii_digit_count = sum(raw_trimmed.count(d) for d in "0123456789")
    digit_ratio = float(ascii_digit_count) / denom

    # 12. recent_year_count
    recent_year_count = float(len(_RECENT_YEAR_RE.findall(norm))) if ("202" in norm) else 0.0

    # 13. temporal_recency_cue_count
    temporal_recency_cue_count = _count_cue_matches(norm, matchers.temporal_recency)

    # 14. comparative_research_cue_count
    comparative_research_cue_count = _count_cue_matches(norm, matchers.comparative_research)

    # 15. citation_web_cue_count
    citation_web_cue_count = _count_cue_matches(norm, matchers.citation_web)

    # 16. local_transform_prefix
    local_transform_prefix = (
        1.0 if (norm and matchers.local_transform_prefix.match(norm) is not None) else 0.0
    )

    # 17. estimated_tokens_ratio
    estimated_tokens_ratio = min(4.0, (float(raw_trimmed_len) / 4.0) / 768.0)

    return (
        char_len_log1p,
        word_count_log1p,
        sentence_count,
        avg_word_len,
        question_mark_count,
        has_multiple_questions,
        newline_count,
        list_item_count,
        code_markup_ratio,
        embedded_block_indicator,
        url_count,
        digit_ratio,
        recent_year_count,
        temporal_recency_cue_count,
        comparative_research_cue_count,
        citation_web_cue_count,
        local_transform_prefix,
        estimated_tokens_ratio,
    )
