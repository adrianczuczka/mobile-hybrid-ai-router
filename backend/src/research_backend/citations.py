"""Code- and Markdown-safe citation builder, verifier, and coverage calculator.

Strictly matches the ``Citation`` schema in ``shared/schemas/research_api.schema.json``
(1-based ``index``, valid ``^https?://.+`` ``url``, ``score`` in ``[0.0, 1.0]``,
``fetched`` bool, and NO extra ``provider`` field).
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

from research_backend.schemas import Citation

_HTTP_URL_RE = re.compile(r"^https?://.+$")
_INLINE_CITATION_RE = re.compile(
    r"\[([ \t]*-?[0-9]{1,9}(?:[ \t]*[,;][ \t]*-?[0-9]{1,9})*[ \t]*)\](?!\(|:)",
    re.ASCII,
)
_BLANK_LINE_RE = re.compile(r"\r?\n[ \t]*\r?\n")
_WORD_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+")
_HRULE_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")


@dataclass(frozen=True, slots=True)
class SourceCandidate:
    """Internal search/fetch source candidate prior to sequential ``Citation`` numbering."""

    title: str
    url: str
    snippet: str
    score: float
    provider: str
    fetched: bool = False
    content: str = ""


@dataclass(frozen=True, slots=True)
class CitationVerificationResult:
    """Outcome of verifying and sanitizing inline ``[n]`` citations in an LLM answer."""

    sanitized_answer: str
    citations: tuple[Citation, ...]
    cited_indices: tuple[int, ...]
    stripped_indices: tuple[int, ...]
    citation_coverage_ratio: float


def _normalize_citation_url(raw_url: str) -> tuple[str, str, str] | None:
    """Validate and return ``(dedup_key, clean_url, domain)`` or ``None`` if invalid."""
    if not isinstance(raw_url, str):
        return None
    cleaned = raw_url.strip()
    if not cleaned or not _HTTP_URL_RE.match(cleaned):
        return None
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        return None
    try:
        parsed_split = urlsplit(cleaned)
        parsed_httpx = httpx.URL(cleaned)
    except (ValueError, httpx.InvalidURL):
        return None

    scheme = parsed_httpx.scheme.lower()
    if scheme not in {"http", "https"} or scheme != parsed_split.scheme.lower():
        return None
    host = parsed_httpx.host
    if not host:
        return None
    try:
        port = parsed_split.port
    except ValueError:
        return None
    if port is not None and not (1 <= port <= 65535):
        return None

    default_port = 443 if scheme == "https" else 80
    effective_port = default_port if port is None else int(port)
    path_key = (parsed_split.path or "/").rstrip("/") or "/"
    dedup_key = f"{scheme}://{host.lower()}:{effective_port}{path_key}?{parsed_split.query}"
    domain = host.lower().rstrip(".").removeprefix("www.")
    clean_url = str(parsed_httpx.copy_with(fragment=None))
    if not _HTTP_URL_RE.match(clean_url):
        return None
    return dedup_key, clean_url, domain


def _safe_score(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.5
    numeric = float(value)
    if not math.isfinite(numeric):
        return 0.5
    return round(min(1.0, max(0.0, numeric)), 6)


def build_citations_with_excerpts(
    sources: Sequence[SourceCandidate],
    *,
    max_sources: int = 5,
) -> tuple[list[Citation], dict[int, str]]:
    """Filter, deduplicate, and number ``Citation`` objects ``1..K`` with matching fetched excerpts.

    Preserves fetched full-page text directly from the winning ``SourceCandidate``
    so IDN / URL normalization can never drop excerpts for ``fetched=True`` citations.
    """
    limit = max(1, min(10, int(max_sources)))
    deduped: dict[str, tuple[int, SourceCandidate, str, str]] = {}

    for order_idx, src in enumerate(sources):
        normalized = _normalize_citation_url(src.url)
        if normalized is None:
            continue
        dedup_key, clean_url, domain = normalized
        existing = deduped.get(dedup_key)
        if existing is None:
            deduped[dedup_key] = (order_idx, src, clean_url, domain)
        else:
            prev_order, prev_src, prev_url, prev_domain = existing
            # Keep fetched / higher-scored entry while preserving first-seen slot order.
            replace = (src.fetched and not prev_src.fetched) or (
                src.fetched == prev_src.fetched
                and _safe_score(src.score) > _safe_score(prev_src.score)
            )
            if replace:
                deduped[dedup_key] = (prev_order, src, clean_url, domain)
            else:
                deduped[dedup_key] = (prev_order, prev_src, prev_url, prev_domain)

    ordered = sorted(deduped.values(), key=lambda item: item[0])[:limit]
    citations: list[Citation] = []
    excerpts_by_index: dict[int, str] = {}
    for index, (_, src, clean_url, domain) in enumerate(ordered, start=1):
        title = " ".join(src.title.split())[:240] or domain
        snippet = " ".join(src.snippet.split())[:400]
        is_fetched = bool(src.fetched)
        citations.append(
            Citation(
                index=index,
                title=title,
                url=clean_url,
                snippet=snippet,
                domain=domain,
                score=_safe_score(src.score),
                fetched=is_fetched,
            )
        )
        if is_fetched and src.content:
            excerpts_by_index[index] = src.content
    return citations, excerpts_by_index


def build_citations(
    sources: Sequence[SourceCandidate],
    *,
    max_sources: int = 5,
) -> list[Citation]:
    """Filter, deduplicate, and number verified ``Citation`` objects ``1..K``."""
    citations, _ = build_citations_with_excerpts(sources, max_sources=max_sources)
    return citations


def _split_inline_code_spans(prose: str) -> list[tuple[bool, str]]:
    """Linear-time $O(N)$ CommonMark inline backtick span scanner (ReDoS-free).

    Pre-indexes closing backtick runs by run length so unmatched backticks
    (e.g. ``"`" * 30_000``) never trigger quadratic rescanning.
    """
    n = len(prose)
    if "`" not in prose:
        return [(False, prose)] if prose else []

    # Collect all contiguous backtick runs: (start, length)
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if prose[i] == "`":
            j = i
            while j < n and prose[j] == "`":
                j += 1
            runs.append((i, j - i))
            i = j
        else:
            i += 1

    # Map run length -> list of run indices for O(1) amortized matching via pointer
    by_len: dict[int, list[int]] = {}
    for run_idx, (_, length) in enumerate(runs):
        by_len.setdefault(length, []).append(run_idx)
    len_cursors: dict[int, int] = {length: 0 for length in by_len}

    segments: list[tuple[bool, str]] = []
    pos = 0
    run_i = 0
    total_runs = len(runs)

    while run_i < total_runs:
        start, length = runs[run_i]
        if start < pos:
            run_i += 1
            continue

        indices = by_len[length]
        cursor = len_cursors[length]
        while cursor < len(indices) and indices[cursor] <= run_i:
            cursor += 1
        len_cursors[length] = cursor

        if cursor < len(indices):
            close_run_idx = indices[cursor]
            close_start, close_len = runs[close_run_idx]
            close_end = close_start + close_len
            # CommonMark inline code spans do not cross blank lines (LF, CRLF, or whitespace-only)
            if _BLANK_LINE_RE.search(prose, start + length, close_start) is None:
                if start > pos:
                    segments.append((False, prose[pos:start]))
                segments.append((True, prose[start:close_end]))
                pos = close_end
                run_i = close_run_idx + 1
                continue

        # Unmatched backtick run: treat as ordinary prose
        run_i += 1

    if pos < n:
        segments.append((False, prose[pos:]))
    return segments


def _split_markdown_segments(text: str) -> list[tuple[bool, str, bool]]:
    """Split Markdown into ``(is_code, segment, is_fenced_block)`` in $O(N)$ time.

    Fenced code blocks (`` ``` `` or ``~~~`` with 0–3 leading spaces) and inline
    backtick spans are marked ``is_code=True`` and emitted byte-for-byte intact.
    """
    if not text:
        return []

    lines = text.splitlines(keepends=True)
    blocks: list[tuple[bool, str]] = []
    prose_buf: list[str] = []
    code_buf: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in lines:
        stripped_leading = line.lstrip(" ")
        leading_spaces = len(line) - len(stripped_leading)
        if not in_fence:
            if leading_spaces <= 3 and stripped_leading and stripped_leading[0] in ("`", "~"):
                ch = stripped_leading[0]
                run_len = 0
                while run_len < len(stripped_leading) and stripped_leading[run_len] == ch:
                    run_len += 1
                info = stripped_leading[run_len:]
                # Backtick fence info string cannot contain backticks (CommonMark)
                if run_len >= 3 and (ch == "~" or "`" not in info):
                    if prose_buf:
                        blocks.append((False, "".join(prose_buf)))
                        prose_buf.clear()
                    in_fence = True
                    fence_char = ch
                    fence_len = run_len
                    code_buf.append(line)
                    continue
            prose_buf.append(line)
        else:
            code_buf.append(line)
            if leading_spaces <= 3 and stripped_leading.startswith(fence_char * fence_len):
                rest = stripped_leading.lstrip(fence_char)
                if rest.strip() == "":
                    blocks.append((True, "".join(code_buf)))
                    code_buf.clear()
                    in_fence = False
                    fence_char = ""
                    fence_len = 0

    if prose_buf:
        blocks.append((False, "".join(prose_buf)))
    if code_buf:
        blocks.append((True, "".join(code_buf)))

    segments: list[tuple[bool, str, bool]] = []
    for is_fenced, chunk in blocks:
        if is_fenced:
            segments.append((True, chunk, True))
        else:
            for is_inline_code, sub in _split_inline_code_spans(chunk):
                segments.append((is_inline_code, sub, False))
    return segments


def _last_emitted_char(out_parts: Sequence[str], prefix: str) -> str:
    if prefix:
        return prefix[-1]
    for part in reversed(out_parts):
        if part:
            return part[-1]
    return ""


def _strip_trailing_horizontal_ws(out_parts: list[str]) -> None:
    idx = len(out_parts) - 1
    while idx >= 0:
        stripped = out_parts[idx].rstrip(" \t")
        out_parts[idx] = stripped
        if stripped:
            break
        idx -= 1


def _sanitize_prose_segment(
    prose: str,
    *,
    valid_indices: frozenset[int],
    cited_set: set[int],
    stripped_set: set[int],
) -> str:
    if not prose or "[" not in prose:
        return prose

    out_parts: list[str] = []
    last_end = 0

    for match in _INLINE_CITATION_RE.finditer(prose):
        start, end = match.span()
        raw_ids = [int(tok.strip()) for tok in re.split(r"[,;]", match.group(1)) if tok.strip()]

        valid_ids: list[int] = []
        seen_valid: set[int] = set()
        invalid_ids: list[int] = []
        for cid in raw_ids:
            if cid in valid_indices:
                if cid not in seen_valid:
                    seen_valid.add(cid)
                    valid_ids.append(cid)
                cited_set.add(cid)
            else:
                invalid_ids.append(cid)
                stripped_set.add(cid)

        if not invalid_ids:
            # All IDs valid: leave verbatim!
            out_parts.append(prose[last_end:end])
            last_end = end
            continue

        prefix = prose[last_end:start]
        if valid_ids:
            out_parts.append(prefix)
            out_parts.append("[" + ", ".join(str(i) for i in valid_ids) + "]")
            last_end = end
            continue

        # Entire bracket token is invalid -> remove cleanly without leaving " .", "  ", or trailing/leading spaces.
        next_char = prose[end] if end < len(prose) else ""
        prev_char = _last_emitted_char(out_parts, prefix)
        if next_char == "" or next_char in ".,;:!?)\r\n":
            prefix = prefix.rstrip(" \t")
            if not prefix:
                _strip_trailing_horizontal_ws(out_parts)
            out_parts.append(prefix)
            last_end = end
        elif prev_char in ("", "\n") and next_char in (" ", "\t"):
            out_parts.append(prefix)
            skip = end
            while skip < len(prose) and prose[skip] in (" ", "\t"):
                skip += 1
            last_end = skip
        else:
            # Collapse duplicate horizontal space across removal site only
            if prev_char in (" ", "\t") and next_char in (" ", "\t"):
                prefix = prefix.rstrip(" \t")
                if not prefix:
                    _strip_trailing_horizontal_ws(out_parts)
            out_parts.append(prefix)
            last_end = end

    out_parts.append(prose[last_end:])
    return "".join(out_parts)


def _split_claim_units(prose_text: str) -> list[str]:
    units: list[str] = []
    for raw_line in prose_text.splitlines():
        line = raw_line.strip()
        if not line or _HEADING_RE.match(line) or _HRULE_RE.match(line):
            continue
        if _LIST_ITEM_RE.match(line):
            cleaned_item = _LIST_ITEM_RE.sub("", line).strip()
            if cleaned_item:
                units.append(cleaned_item)
            continue

        # Split prose line into sentences without breaking decimals (2.4, 0.18.0)
        # while attaching trailing "[1]" citations to the preceding sentence.
        current_start = 0
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            if ch in ".!?":
                # Avoid splitting on decimal numbers like 3.14 or version numbers 0.18.0
                if ch == "." and i > 0 and i + 1 < n and line[i - 1].isdigit() and line[i + 1].isdigit():
                    i += 1
                    continue
                end_pos = i + 1
                while end_pos < n and line[end_pos] in ".!?\"')]}":
                    end_pos += 1
                # Attach trailing inline citations like "Claim. [1]" or "Claim. [1] [2]"
                probe = end_pos
                while probe < n:
                    ws_end = probe
                    while ws_end < n and line[ws_end] in (" ", "\t"):
                        ws_end += 1
                    cit_match = _INLINE_CITATION_RE.match(line, ws_end)
                    if cit_match is not None:
                        probe = cit_match.end()
                        continue
                    break
                if probe > end_pos:
                    end_pos = probe

                if end_pos >= n or line[end_pos].isspace():
                    segment = line[current_start:end_pos].strip()
                    if segment:
                        units.append(segment)
                    current_start = end_pos
                    while current_start < n and line[current_start].isspace():
                        current_start += 1
                    i = current_start
                    continue
            i += 1

        if current_start < n:
            tail = line[current_start:].strip()
            if tail:
                units.append(tail)

    substantive = [u for u in units if len(_WORD_TOKEN_RE.findall(u)) >= 3]
    return substantive if substantive else units


def _unit_has_valid_citation(unit: str, valid_indices: frozenset[int]) -> bool:
    for match in _INLINE_CITATION_RE.finditer(unit):
        for tok in re.split(r"[,;]", match.group(1)):
            tok_s = tok.strip()
            if not tok_s:
                continue
            val = int(tok_s)
            if val in valid_indices:
                return True
    return False


def verify_and_sanitize_citations(
    answer: str,
    citations: Sequence[Citation],
) -> CitationVerificationResult:
    """Verify inline ``[n]`` citations, strip invalid IDs, and compute coverage ratio."""
    citation_tuple = tuple(citations)
    valid_indices: frozenset[int] = frozenset(c.index for c in citation_tuple)
    cited_set: set[int] = set()
    stripped_set: set[int] = set()

    segments = _split_markdown_segments(answer)
    rebuilt_parts: list[str] = []
    prose_for_coverage_parts: list[str] = []

    for is_code, seg, is_fenced in segments:
        if is_code:
            rebuilt_parts.append(seg)
            if not is_fenced:
                # Keep inline code words in the surrounding sentence, but neutralize brackets
                # so array indexing like `arr[1]` never falsely counts as a prose citation.
                prose_for_coverage_parts.append(
                    seg.strip("`").replace("[", " ").replace("]", " ")
                )
        else:
            cleaned_seg = _sanitize_prose_segment(
                seg,
                valid_indices=valid_indices,
                cited_set=cited_set,
                stripped_set=stripped_set,
            )
            rebuilt_parts.append(cleaned_seg)
            prose_for_coverage_parts.append(cleaned_seg)

    sanitized_answer = "".join(rebuilt_parts)
    cited_indices = tuple(sorted(cited_set))
    stripped_indices = tuple(sorted(stripped_set))

    if not citation_tuple or not sanitized_answer.strip() or not cited_indices:
        coverage = 0.0
    else:
        prose_text = "".join(prose_for_coverage_parts)
        claim_units = _split_claim_units(prose_text)
        if not claim_units:
            coverage = 1.0 if cited_indices else 0.0
        else:
            cited_units = sum(
                1 for unit in claim_units if _unit_has_valid_citation(unit, valid_indices)
            )
            coverage = round(max(0.0, min(1.0, cited_units / len(claim_units))), 4)

    return CitationVerificationResult(
        sanitized_answer=sanitized_answer,
        citations=citation_tuple,
        cited_indices=cited_indices,
        stripped_indices=stripped_indices,
        citation_coverage_ratio=coverage,
    )
