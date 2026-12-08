"""Linear-time instruction vs. payload splitter for payload-aware v3 routing.

Pure Python 3.12 stdlib implementation mirroring
``android/router-core/src/main/kotlin/com/hybridai/router/core/PayloadSplitter.kt``
character-for-character and code-point-for-code-point.

Design invariants:
- Strictly O(N) linear time, single/constant-pass scanning, zero backtracking regexes,
  zero recursion (safe under adversarial 30KB+ inputs and ``-Xss256k`` JVM stacks).
- Uses the exact 25-character portable Unicode whitespace set shared with
  ``router_core.features`` and ``FeatureExtractor.kt``.
- Preserves multi-line questions without stripping them, and cleanly falls back to
  ``normalize_text(raw_text)`` if stripping leaves ``instruction_text`` blank.
"""

from __future__ import annotations

from dataclasses import dataclass

from router_core.features import normalize_text, trim_portable

MIN_QUOTED_BLOCK_CHARS: int = 40
MAX_MULTILINE_PREFIX_CHARS: int = 240
MIN_MULTILINE_PAYLOAD_CHARS: int = 40

_PORTABLE_WS_SET: frozenset[str] = frozenset(
    " \t\n\r\x0b\x0c\u0085\u00a0\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)


@dataclass(frozen=True)
class PayloadSplitResult:
    """Deterministic decomposition of a raw user prompt into instruction vs. payload."""

    instruction_text: str
    payload_text: str
    has_fenced_code: bool
    has_quoted_block: bool
    has_pasted_multiline_payload: bool
    payload_char_ratio: float


def _looks_like_question_list(tail: str) -> bool:
    """Return True if a multi-line tail looks like follow-up questions rather than pasted data."""
    q_marks = 0
    non_empty_lines = 0
    q_lines = 0
    for line in tail.split("\n"):
        stripped = trim_portable(line)
        if not stripped:
            continue
        non_empty_lines += 1
        q_marks += stripped.count("?")
        if stripped.endswith("?"):
            q_lines += 1
    if non_empty_lines == 0:
        return False
    if q_marks >= 2:
        return True
    return q_lines >= 1 and (q_lines * 2 >= non_empty_lines)


def _extract_fenced_blocks(
    raw_trimmed: str,
    payload_parts: list[str],
) -> tuple[str, bool, int]:
    """Single O(N) linear scan stripping triple-backtick fenced blocks."""
    n = len(raw_trimmed)
    out_chunks: list[str] = []
    has_fenced = False
    payload_cp = 0
    i = 0

    while i < n:
        fence_start = raw_trimmed.find("```", i)
        if fence_start == -1:
            out_chunks.append(raw_trimmed[i:])
            break
        if fence_start > i:
            out_chunks.append(raw_trimmed[i:fence_start])
        has_fenced = True
        fence_close = raw_trimmed.find("```", fence_start + 3)
        if fence_close != -1:
            block = raw_trimmed[fence_start : fence_close + 3]
            payload_parts.append(block)
            payload_cp += len(block)
            if out_chunks and not out_chunks[-1].endswith("\n"):
                out_chunks.append("\n")
            i = fence_close + 3
        else:
            block = raw_trimmed[fence_start:]
            payload_parts.append(block)
            payload_cp += len(block)
            break

    return trim_portable("".join(out_chunks)), has_fenced, payload_cp


def _extract_long_quoted_blocks(
    text: str,
    payload_parts: list[str],
    *,
    min_quoted_chars: int = MIN_QUOTED_BLOCK_CHARS,
) -> tuple[str, bool, int]:
    """Single O(N) linear scan stripping long ASCII ``"..."`` and curly ``“...”`` blocks."""
    if not text:
        return "", False, 0

    n = len(text)
    out_chunks: list[str] = []
    has_quoted = False
    payload_cp = 0
    i = 0

    while i < n:
        ch = text[i]
        if ch == '"':
            close_idx = text.find('"', i + 1)
            if close_idx == -1:
                out_chunks.append(text[i:])
                break
            inner_len = close_idx - (i + 1)
            if inner_len >= min_quoted_chars:
                block = text[i : close_idx + 1]
                payload_parts.append(block)
                payload_cp += len(block)
                has_quoted = True
                if out_chunks and out_chunks[-1] and out_chunks[-1][-1] not in _PORTABLE_WS_SET:
                    out_chunks.append(" ")
            else:
                out_chunks.append(text[i : close_idx + 1])
            i = close_idx + 1
        elif ch == "\u201c":
            j = i + 1
            while j < n and text[j] != "\u201d" and text[j] != "\u201c":
                j += 1
            if j < n and text[j] == "\u201d":
                inner_len = j - (i + 1)
                if inner_len >= min_quoted_chars:
                    block = text[i : j + 1]
                    payload_parts.append(block)
                    payload_cp += len(block)
                    has_quoted = True
                    if out_chunks and out_chunks[-1] and out_chunks[-1][-1] not in _PORTABLE_WS_SET:
                        out_chunks.append(" ")
                else:
                    out_chunks.append(text[i : j + 1])
                i = j + 1
            elif j < n and text[j] == "\u201c":
                out_chunks.append(text[i:j])
                i = j
            else:
                out_chunks.append(text[i:])
                break
        else:
            out_chunks.append(ch)
            i += 1

    return trim_portable("".join(out_chunks)), has_quoted, payload_cp


def _extract_multiline_payload(
    text: str,
    payload_parts: list[str],
    *,
    max_prefix_chars: int = MAX_MULTILINE_PREFIX_CHARS,
    min_payload_chars: int = MIN_MULTILINE_PAYLOAD_CHARS,
) -> tuple[str, bool, int]:
    """Detect pasted multi-line payloads separated by ``:\\n`` or a blank line."""
    if not text or "\n" not in text:
        return text, False, 0

    lines = text.split("\n")
    if len(lines) < 2:
        return text, False, 0

    # Candidate A: short instruction line ending with ':' (not '://') followed by newline + payload
    first_line = trim_portable(lines[0])
    if (
        first_line
        and len(first_line) <= max_prefix_chars
        and first_line.endswith(":")
        and not first_line.endswith("://")
    ):
        tail_a = trim_portable("\n".join(lines[1:]))
        if len(tail_a) >= min_payload_chars and not _looks_like_question_list(tail_a):
            payload_parts.append(tail_a)
            return first_line, True, len(tail_a)

    # Candidate B: short instruction prefix followed by a blank line and a long declarative payload
    blank_idx = -1
    for idx in range(1, len(lines) - 1):
        if trim_portable(lines[idx]) == "":
            blank_idx = idx
            break
    if blank_idx != -1:
        prefix_b = trim_portable("\n".join(lines[:blank_idx]))
        tail_b = trim_portable("\n".join(lines[blank_idx + 1 :]))
        if (
            prefix_b
            and len(prefix_b) <= max_prefix_chars
            and len(tail_b) >= min_payload_chars
            and not _looks_like_question_list(tail_b)
        ):
            payload_parts.append(tail_b)
            return prefix_b, True, len(tail_b)

    # Candidate C: short single-line question ending with '?' followed by a long declarative
    # pasted block (>= max(min_payload_chars, 80) code points) containing zero '?' characters.
    # Multi-line questions (which contain '?' in the tail) are never stripped.
    if first_line and len(first_line) <= max_prefix_chars and first_line.endswith("?"):
        tail_c = trim_portable("\n".join(lines[1:]))
        min_question_payload = max(min_payload_chars, 80)
        if len(tail_c) >= min_question_payload and "?" not in tail_c:
            payload_parts.append(tail_c)
            return first_line, True, len(tail_c)

    return text, False, 0


def split_instruction_and_payload(
    text: str,
    *,
    min_quoted_chars: int = MIN_QUOTED_BLOCK_CHARS,
    max_prefix_chars: int = MAX_MULTILINE_PREFIX_CHARS,
    min_payload_chars: int = MIN_MULTILINE_PAYLOAD_CHARS,
) -> PayloadSplitResult:
    """Split a raw prompt into ``instruction_text`` and ``payload_text`` in O(N) time."""
    if not text:
        return PayloadSplitResult(
            instruction_text="",
            payload_text="",
            has_fenced_code=False,
            has_quoted_block=False,
            has_pasted_multiline_payload=False,
            payload_char_ratio=0.0,
        )

    working = text.replace("\r\n", "\n").replace("\r", "\n")
    raw_trimmed = trim_portable(working)
    if not raw_trimmed:
        return PayloadSplitResult(
            instruction_text="",
            payload_text="",
            has_fenced_code=False,
            has_quoted_block=False,
            has_pasted_multiline_payload=False,
            payload_char_ratio=0.0,
        )

    full_cp_len = len(raw_trimmed)
    payload_parts: list[str] = []

    rem1, has_fenced_code, cp_fenced = _extract_fenced_blocks(raw_trimmed, payload_parts)
    rem2, has_quoted_block, cp_quoted = _extract_long_quoted_blocks(
        rem1,
        payload_parts,
        min_quoted_chars=min_quoted_chars,
    )

    # Do not run multiline colon/blank-line stripping after a fenced code block was removed,
    # because prompts like "We use this pattern:\n```...```\nCompare X vs Y." place the main
    # instruction after the fence while the leading colon introduced the fence itself.
    if has_fenced_code:
        rem3, has_pasted_multiline_payload, cp_multiline = rem2, False, 0
    else:
        rem3, has_pasted_multiline_payload, cp_multiline = _extract_multiline_payload(
            rem2,
            payload_parts,
            max_prefix_chars=max_prefix_chars,
            min_payload_chars=min_payload_chars,
        )

    payload_cp_total = cp_fenced + cp_quoted + cp_multiline
    payload_char_ratio = min(1.0, max(0.0, float(payload_cp_total) / float(full_cp_len)))
    payload_text = "\n\n".join(payload_parts)

    # Clean fallback if stripping removed all instruction text (e.g., code-only paste)
    instruction_text = rem3 if rem3 else normalize_text(raw_trimmed)

    return PayloadSplitResult(
        instruction_text=instruction_text,
        payload_text=payload_text,
        has_fenced_code=has_fenced_code,
        has_quoted_block=has_quoted_block,
        has_pasted_multiline_payload=has_pasted_multiline_payload,
        payload_char_ratio=payload_char_ratio,
    )
