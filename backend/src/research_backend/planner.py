"""Query planning and PII placeholder sanitization prior to web-search dispatch.

Guarantees that ``[REDACTED_*]`` placeholders (from ``router_core`` or callers)
and bare ``REDACTED_*`` variants are ALWAYS stripped both before and after
planning, so search sub-queries never leak redaction tokens to external search
providers.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from research_backend.llm.base import LlmClient, LlmMessage

MIN_SUB_QUERIES = 1
MAX_SUB_QUERIES = 3
MAX_SUB_QUERY_CHARS = 200
DEFAULT_PLANNER_TIMEOUT_S = 3.0

# Linear-time, ReDoS-free regexes with strict bounded quantifiers.
_REDACTED_BRACKET_RE = re.compile(
    r"\[[ \t]*REDACTED(?:[_\-: \t][A-Za-z0-9_\-: \t]{1,64})?[ \t]*\]",
    re.ASCII | re.IGNORECASE,
)
_REDACTED_BARE_RE = re.compile(
    r"(?<![A-Za-z0-9_])REDACTED[_\-:][A-Za-z0-9_\-:]{1,64}(?![A-Za-z0-9_\-:])",
    re.ASCII | re.IGNORECASE,
)
_LEAK_GUARD_RE = re.compile(
    r"(?:\[[ \t]*REDACTED|\bREDACTED(?:[_\-]|:[A-Za-z0-9_\-:]))",
    re.ASCII | re.IGNORECASE,
)
_EMPTY_WRAPPERS_RE = re.compile(r"\(\s*\)|\[\s*\]|\{\s*\}|\"\"|''")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_DUP_SEPARATOR_RE = re.compile(r"([,;:])(?:\s*[,;:])+")
_WORD_ALNUM_RE = re.compile(r"[^\W_]+", re.UNICODE)
_CODE_FENCE_STRIP_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_LEADING_BULLET_RE = re.compile(r"^(?:[-*•]|\d+[.)])\s+")
_COMPARE_RE = re.compile(
    r"\bcompare\s+(.{2,80}?)\s+(?:vs\.?|versus|and)\s+(.{2,80}?)(?:[?.!]|$)",
    re.IGNORECASE,
)

_BOILERPLATE_PREFIXES: tuple[str, ...] = (
    "please search the web for ",
    "search the web for ",
    "can you look up ",
    "could you look up ",
    "please look up ",
    "look up ",
    "find online ",
    "verify online ",
    "can you tell me ",
    "could you tell me ",
    "please tell me ",
    "tell me ",
    "can you ",
    "could you ",
    "please ",
)

_BOILERPLATE_SUFFIXES: tuple[str, ...] = (
    " with citations",
    " with links and citations",
    " and cite your sources",
    " cite your sources",
    " cite sources",
    " with sources",
)

# Applied ONLY when placeholders_removed > 0 so redacted-only filler queries skip search cleanly.
_RESIDUAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "at",
        "by",
        "check",
        "contact",
        "email",
        "for",
        "from",
        "here",
        "in",
        "info",
        "information",
        "is",
        "it",
        "key",
        "lookup",
        "me",
        "my",
        "number",
        "of",
        "on",
        "or",
        "our",
        "phone",
        "please",
        "search",
        "send",
        "ssn",
        "iban",
        "address",
        "dob",
        "card",
        "token",
        "ip",
        "the",
        "this",
        "to",
        "with",
        "your",
    }
)


@dataclass(frozen=True, slots=True)
class QueryPlan:
    """Result of sanitizing a user query and producing web-search sub-queries."""

    sanitized_query: str
    sub_queries: tuple[str, ...]
    placeholders_removed: int
    used_llm: bool
    skipped_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_cost_usd: float | None = None
    usage_estimated: bool = False


def strip_redacted_placeholders(text: str) -> tuple[str, int]:
    """Strip ``[REDACTED_*]`` and bare ``REDACTED_*`` placeholders cleanly in linear time.

    Returns ``(cleaned_text, placeholders_removed)``. If the query had
    placeholders stripped and contains no substantive non-stopword tokens left,
    returns ``("", placeholders_removed)``.
    """
    if not isinstance(text, str) or not text:
        return "", 0

    step1, count1 = _REDACTED_BRACKET_RE.subn(" ", text)
    step2, count2 = _REDACTED_BARE_RE.subn(" ", step1)
    removed = count1 + count2

    cleaned = step2
    if removed > 0:
        # Two passes handle nested wrappers like "([REDACTED_EMAIL_1])".
        cleaned = _EMPTY_WRAPPERS_RE.sub(" ", cleaned)
        cleaned = _EMPTY_WRAPPERS_RE.sub(" ", cleaned)

    cleaned = _CONTROL_CHARS_RE.sub(" ", cleaned)
    cleaned = " ".join(cleaned.split())
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _DUP_SEPARATOR_RE.sub(r"\1", cleaned)
    cleaned = cleaned.strip(" ,;:-–—/|")
    cleaned = " ".join(cleaned.split())

    tokens = _WORD_ALNUM_RE.findall(cleaned)
    if not tokens:
        return "", removed

    if removed > 0 and all(tok.lower() in _RESIDUAL_STOPWORDS for tok in tokens):
        return "", removed

    return cleaned, removed


def _trim_boilerplate(text: str) -> str:
    candidate = text.strip()
    lower = candidate.lower()
    for prefix in _BOILERPLATE_PREFIXES:
        if lower.startswith(prefix):
            remainder = candidate[len(prefix) :].strip()
            if len(_WORD_ALNUM_RE.findall(remainder)) >= 3:
                candidate = remainder
                lower = candidate.lower()
            break

    trimmed_no_punct = candidate.rstrip("?.!")
    trailing_punct = candidate[len(trimmed_no_punct) :]
    lower_no_punct = trimmed_no_punct.lower()
    for suffix in _BOILERPLATE_SUFFIXES:
        if lower_no_punct.endswith(suffix):
            remainder = trimmed_no_punct[: -len(suffix)].strip(" ,;:-")
            if len(_WORD_ALNUM_RE.findall(remainder)) >= 3:
                candidate = remainder + trailing_punct
            break
    return candidate


def _truncate_sub_query(text: str, max_chars: int = MAX_SUB_QUERY_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    sliced = text[:max_chars]
    last_space = sliced.rfind(" ")
    if last_space > max_chars // 2:
        return sliced[:last_space].rstrip(" ,;:-")
    return sliced.rstrip(" ,;:-")


def _finalize_sub_queries(candidates: Sequence[str], max_sub_queries: int) -> tuple[str, ...]:
    """Mandatory post-plan sanitization gate applied to BOTH LLM & deterministic sub-queries."""
    limit = max(MIN_SUB_QUERIES, min(MAX_SUB_QUERIES, int(max_sub_queries)))
    finalized: list[str] = []
    seen_keys: set[str] = set()

    for raw in candidates:
        if not isinstance(raw, str):
            continue
        cleaned, _ = strip_redacted_placeholders(raw)
        if not cleaned:
            continue
        cleaned = _LEADING_BULLET_RE.sub("", cleaned).strip().strip("\"'`")
        cleaned = _CONTROL_CHARS_RE.sub(" ", cleaned)
        cleaned = " ".join(cleaned.split())

        # Hard leak gate: never emit anything still carrying redaction tokens of any length.
        if _LEAK_GUARD_RE.search(cleaned):
            continue

        cleaned = _truncate_sub_query(cleaned, MAX_SUB_QUERY_CHARS)
        alnum_count = sum(1 for ch in cleaned if ch.isalnum())
        if alnum_count < 2:
            continue

        dedup_key = " ".join(cleaned.lower().split())
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        finalized.append(cleaned)
        if len(finalized) >= limit:
            break

    return tuple(finalized)


def extract_deterministic_sub_queries(
    sanitized_query: str,
    *,
    max_sub_queries: int = MAX_SUB_QUERIES,
) -> tuple[str, ...]:
    """Deterministically generate 1–3 focused web-search sub-queries from sanitized text."""
    limit = max(MIN_SUB_QUERIES, min(MAX_SUB_QUERIES, int(max_sub_queries)))
    if not sanitized_query.strip():
        return ()

    primary = _trim_boilerplate(sanitized_query)
    candidates: list[str] = []

    # 1. Multi-question split on '?'
    if primary.count("?") >= 2:
        parts = [p.strip(" ?;,-") for p in primary.split("?") if p.strip()]
        distinct_parts = [p for p in parts if len(_WORD_ALNUM_RE.findall(p)) >= 3]
        if len(distinct_parts) >= 2:
            candidates.extend(distinct_parts[:limit])

    # 2. Multi-clause split on ';' or multiple lines when multi-part
    if not candidates and (";" in sanitized_query or "\n" in sanitized_query):
        raw_parts = re.split(r"[;\n]+", sanitized_query)
        distinct_parts = [
            _trim_boilerplate(p.strip(" -*•"))
            for p in raw_parts
            if len(_WORD_ALNUM_RE.findall(p)) >= 3
        ]
        if len(distinct_parts) >= 2:
            candidates.extend(distinct_parts[:limit])

    # 3. Comparative query expansion (only when limit >= 2 and prompt is rich/multi-aspect)
    if not candidates:
        candidates.append(primary)
        if limit >= 2 and len(_WORD_ALNUM_RE.findall(primary)) >= 7:
            cmp_match = _COMPARE_RE.search(primary)
            if cmp_match:
                left = cmp_match.group(1).strip(" ,;:")
                right = cmp_match.group(2).strip(" ,;:")
                if len(_WORD_ALNUM_RE.findall(left)) >= 1 and len(_WORD_ALNUM_RE.findall(right)) >= 1:
                    candidates.append(f"{left} vs {right} benchmarks trade-offs")

    return _finalize_sub_queries(candidates, limit)


def _parse_llm_sub_queries(raw_text: str) -> list[str]:
    cleaned = _CODE_FENCE_STRIP_RE.sub("", raw_text.strip()).strip()
    if not cleaned:
        return []
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return []
    if isinstance(parsed, dict):
        items = parsed.get("sub_queries")
        if isinstance(items, list):
            return [item for item in items if isinstance(item, str)]
    elif isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, str)]
    return []


class QueryPlanner:
    """Two-stage query planner with unconditional pre- & post-plan PII placeholder stripping."""

    def __init__(
        self,
        *,
        llm_client: LlmClient | None = None,
        timeout_s: float = DEFAULT_PLANNER_TIMEOUT_S,
    ) -> None:
        self._llm_client = llm_client
        self._timeout_s = float(timeout_s)

    async def plan(
        self,
        query: str,
        *,
        max_sub_queries: int = MAX_SUB_QUERIES,
        use_llm: bool = False,
        request_id: str | None = None,
    ) -> QueryPlan:
        limit = max(MIN_SUB_QUERIES, min(MAX_SUB_QUERIES, int(max_sub_queries)))
        sanitized, removed = strip_redacted_placeholders(query)
        if not sanitized:
            return QueryPlan(
                sanitized_query="",
                sub_queries=(),
                placeholders_removed=removed,
                used_llm=False,
                skipped_reason="redacted_only_query" if removed > 0 else "empty_query",
            )

        if use_llm and self._llm_client is not None and self._llm_client.is_configured:
            llm_plan = await self._try_llm_plan(
                sanitized,
                limit=limit,
                placeholders_removed=removed,
                request_id=request_id,
            )
            if llm_plan is not None:
                return llm_plan

        deterministic = extract_deterministic_sub_queries(sanitized, max_sub_queries=limit)
        if not deterministic:
            return QueryPlan(
                sanitized_query=sanitized,
                sub_queries=(),
                placeholders_removed=removed,
                used_llm=False,
                skipped_reason="empty_query",
            )

        return QueryPlan(
            sanitized_query=sanitized,
            sub_queries=deterministic,
            placeholders_removed=removed,
            used_llm=False,
            skipped_reason=None,
        )

    async def _try_llm_plan(
        self,
        sanitized_query: str,
        *,
        limit: int,
        placeholders_removed: int,
        request_id: str | None,
    ) -> QueryPlan | None:
        assert self._llm_client is not None
        messages = [
            LlmMessage(
                role="system",
                content=(
                    "You decompose research questions into concise web search queries. "
                    f'Return ONLY valid JSON: {{"sub_queries": ["..."]}} with 1 to {limit} '
                    "focused queries. Never include personal data or redaction placeholders."
                ),
            ),
            LlmMessage(role="user", content=sanitized_query),
        ]
        try:
            result = await asyncio.wait_for(
                self._llm_client.complete_chat(
                    messages,
                    temperature=0.0,
                    max_tokens=160,
                    request_id=request_id,
                ),
                timeout=self._timeout_s,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            return None

        raw_candidates = _parse_llm_sub_queries(result.text)
        finalized = _finalize_sub_queries(raw_candidates, limit)
        if not finalized:
            return None

        return QueryPlan(
            sanitized_query=sanitized_query,
            sub_queries=finalized,
            placeholders_removed=placeholders_removed,
            used_llm=True,
            skipped_reason=None,
            prompt_tokens=result.usage.prompt_tokens,
            completion_tokens=result.usage.completion_tokens,
            llm_cost_usd=result.usage.reported_cost_usd,
            usage_estimated=result.usage.estimated,
        )


def plan_sub_queries(
    query: str,
    *,
    search_depth: str = "basic",
    enable_web_search: bool = True,
    max_sub_queries: int | None = None,
) -> list[str]:
    """Synchronous deterministic convenience helper for sub-query planning."""
    if not enable_web_search:
        return []
    limit = max_sub_queries if max_sub_queries is not None else (3 if search_depth == "advanced" else 2)
    sanitized, _ = strip_redacted_placeholders(query)
    if not sanitized:
        return []
    return list(extract_deterministic_sub_queries(sanitized, max_sub_queries=limit))
