"""On-device checksum-validated PII detector and deterministic indexed redactor.

Compiles rules from ``shared/router_model/pii_rules_v1.json`` strictly with
``re.ASCII`` for 100% offset parity with Kotlin/JVM ``java.util.regex.Pattern``.
Skips spans overlapping existing ``[REDACTED_<TYPE>_<N>]`` placeholders so
redaction is guaranteed 100% idempotent.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Mapping
from dataclasses import dataclass

from router_core.types import (
    PiiCategory,
    PiiRiskTier,
    PiiRulesArtifact,
    PiiRuleSpec,
    PiiScanResult,
    PiiSpan,
)

_EXISTING_PLACEHOLDER_RE = re.compile(r"\[REDACTED_([A-Z_]+)_([0-9]{1,9})\]", re.ASCII)
_PII_CATEGORY_BY_VALUE: dict[str, PiiCategory] = {c.value: c for c in PiiCategory}
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_HEX_STRIP_TABLE = str.maketrans("", "", "0123456789abcdefABCDEF")
_ASCII_DIGIT_RE = re.compile(r"[0-9]", re.ASCII)


# ---------------------------------------------------------------------------
# Deterministic Cross-Language Validators (Python <-> Kotlin Parity)
# ---------------------------------------------------------------------------


def _matches_known_card_iin(digits: str) -> bool:
    n = len(digits)
    if digits.startswith("4"):
        return n in (13, 16, 19)
    p2 = int(digits[:2])
    p3 = int(digits[:3])
    p4 = int(digits[:4])
    if (51 <= p2 <= 55) or (2221 <= p4 <= 2720):
        return n == 16
    if p2 in (34, 37):
        return n == 15
    if digits.startswith("6011") or p2 == 65 or (644 <= p3 <= 649):
        return 16 <= n <= 19
    if (300 <= p3 <= 305) or p2 in (36, 38, 39):
        return 14 <= n <= 16
    if 3528 <= p4 <= 3589:
        return 16 <= n <= 19
    if p2 == 62:
        return 16 <= n <= 19
    if p2 in (50, 56, 57, 58, 63, 67):
        return 13 <= n <= 19
    return False


def validate_luhn(raw: str) -> bool:
    """Validate 13..19 digit card number via known IIN/length and Luhn mod-10."""
    digits = "".join(ch for ch in raw if ch not in (" ", "-"))
    if not (13 <= len(digits) <= 19):
        return False
    if not all("0" <= ch <= "9" for ch in digits):
        return False
    if len(set(digits)) <= 1:
        return False
    if not _matches_known_card_iin(digits):
        return False

    total = 0
    double = False
    for ch in reversed(digits):
        d = ord(ch) - 48
        if double:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        double = not double
    return (total % 10) == 0


def validate_iban_mod97(raw: str, country_lengths: Mapping[str, int]) -> bool:
    """Validate ISO 13616 country length and iterative ISO 7064 Mod-97-10 checksum."""
    s = raw.replace(" ", "").replace("-", "").upper()
    if len(s) < 15:
        return False
    country = s[:2]
    expected_len = country_lengths.get(country)
    if expected_len is None or len(s) != expected_len:
        return False
    if not ("0" <= s[2] <= "9" and "0" <= s[3] <= "9"):
        return False
    for ch in s[4:]:
        if not (("0" <= ch <= "9") or ("A" <= ch <= "Z")):
            return False

    rearranged = s[4:] + s[:4]
    rem = 0
    for ch in rearranged:
        if "0" <= ch <= "9":
            rem = (rem * 10 + (ord(ch) - 48)) % 97
        else:
            val = ord(ch) - 55  # 'A' -> 10 .. 'Z' -> 35
            rem = (rem * 100 + val) % 97
    return rem == 1


def resolve_iban_candidate(
    raw: str, country_lengths: Mapping[str, int]
) -> str | None:
    """Validate an IBAN match, deterministically trimming trailing space-separated tokens.

    Unspaced and hyphen-grouped matches are validated verbatim (never trimming compound
    hyphenated IDs like ``BE68-5390-0754-7034-9999``). For space-grouped matches whose
    stripped length exceeds the ISO 13616 country length (e.g., multiple-of-4 IBANs
    followed by ordinary English words, ``EUR``, or ``2026``), walks space-delimited
    tokens left-to-right to the exact token boundary matching ``expected_len`` and
    validates ISO 7064 Mod-97-10.
    """
    if len(raw) < 15:
        return None
    country = raw[:2].upper()
    expected_len = country_lengths.get(country)
    if expected_len is None:
        return None

    space_count = raw.count(" ")
    hyphen_count = raw.count("-")
    stripped_len = len(raw) - space_count - hyphen_count
    if stripped_len == expected_len:
        return raw if validate_iban_mod97(raw, country_lengths) else None

    if stripped_len < expected_len or hyphen_count > 0 or space_count == 0:
        return None

    acc_stripped = 0
    prefix_end = 0
    for idx, token in enumerate(raw.split(" ")):
        if idx > 0:
            prefix_end += 1  # single ASCII space delimiter
        token_len = len(token)
        acc_stripped += token_len
        prefix_end += token_len
        if acc_stripped == expected_len:
            candidate = raw[:prefix_end]
            return candidate if validate_iban_mod97(candidate, country_lengths) else None
        if acc_stripped > expected_len:
            return None
    return None


def validate_aba_mod10(raw: str) -> bool:
    """Validate 9-digit US ABA routing number (Fed prefix + non-uniform + weighted mod-10)."""
    if len(raw) != 9 or not all("0" <= ch <= "9" for ch in raw):
        return False
    if len(set(raw)) <= 1:
        return False
    prefix = int(raw[0:2])
    valid_prefix = (
        (0 <= prefix <= 12)
        or (21 <= prefix <= 32)
        or (61 <= prefix <= 72)
        or (prefix == 80)
    )
    if not valid_prefix:
        return False
    d = [ord(ch) - 48 for ch in raw]
    checksum = 3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + (d[2] + d[5] + d[8])
    return (checksum % 10) == 0


def validate_ssn_ssa(raw: str) -> bool:
    """Validate US SSN against SSA area/group/serial exclusions."""
    digits = "".join(ch for ch in raw if ch not in ("-", " "))
    if len(digits) != 9 or not all("0" <= ch <= "9" for ch in digits):
        return False
    area = int(digits[0:3])
    group = int(digits[3:5])
    serial = int(digits[5:9])
    if area == 0 or area == 666 or (900 <= area <= 999):
        return False
    return group != 0 and serial != 0


def validate_ipv4(raw: str) -> bool:
    """Validate strict IPv4 (4 octets 0..255, no leading zeros on multi-digit octets)."""
    parts = raw.split(".")
    if len(parts) != 4:
        return False
    for part in parts:
        if not (1 <= len(part) <= 3):
            return False
        if not all("0" <= ch <= "9" for ch in part):
            return False
        if len(part) > 1 and part[0] == "0":
            return False
        if int(part) > 255:
            return False
    return True


def _valid_ipv6_group(group: str) -> bool:
    return 1 <= len(group) <= 4 and not group.translate(_HEX_STRIP_TABLE)


def _count_valid_ipv6_groups(segment: str) -> int:
    """Count colon-separated valid 1..4-char hex groups without allocating split lists (-1 if invalid)."""
    if not segment:
        return 0
    count = 0
    start = 0
    seg_len = len(segment)
    while True:
        colon = segment.find(":", start)
        end = seg_len if colon == -1 else colon
        grp_len = end - start
        if grp_len < 1 or grp_len > 4 or segment[start:end].translate(_HEX_STRIP_TABLE):
            return -1
        count += 1
        if colon == -1:
            return count
        start = colon + 1


def validate_ipv6(raw: str) -> bool:
    """Validate compressed, full, or IPv4-mapped IPv6 address (rejecting times and hex words)."""
    if len(raw) < 3:
        return False
    double_colon_count = raw.count("::")
    if double_colon_count > 1:
        return False
    if "." in raw:
        if double_colon_count == 1:
            left, right = raw.split("::")
            if "." in left or not right:
                return False
            last_colon = right.rfind(":")
            ipv4_tail = right if last_colon == -1 else right[last_colon + 1 :]
            if not validate_ipv4(ipv4_tail):
                return False
            left_count = _count_valid_ipv6_groups(left)
            if left_count < 0:
                return False
            right_hex_seg = "" if last_colon == -1 else right[:last_colon]
            if last_colon == 0:
                return False
            right_count = _count_valid_ipv6_groups(right_hex_seg)
            return right_count >= 0 and (left_count + right_count) <= 5
        last_colon = raw.rfind(":")
        if last_colon <= 0 or not validate_ipv4(raw[last_colon + 1 :]):
            return False
        return _count_valid_ipv6_groups(raw[:last_colon]) == 6
    if double_colon_count == 1:
        dc_idx = raw.find("::")
        left_count = _count_valid_ipv6_groups(raw[:dc_idx])
        if left_count < 0:
            return False
        right_count = _count_valid_ipv6_groups(raw[dc_idx + 2 :])
        if right_count < 0:
            return False
        total_groups = left_count + right_count
        if total_groups == 0 or total_groups > 7:
            return False
        # Reject 2-group-or-fewer compressed forms with zero ASCII digits (e.g. cafe::babe, dead::beef, a::b)
        return total_groups > 2 or _ASCII_DIGIT_RE.search(raw) is not None
    return _count_valid_ipv6_groups(raw) == 8


def validate_phone(raw: str) -> bool:
    """Validate phone match while rejecting timestamps, IPv4s, and uniform digits."""
    if ":" in raw or raw.count(".") == 3:
        return False
    digits = [ch for ch in raw if "0" <= ch <= "9"]
    if not (10 <= len(digits) <= 15):
        return False
    return len(set(digits)) > 1


def validate_email_extra(raw: str) -> bool:
    """Reject consecutive dots or leading/trailing dots in email local part."""
    if ".." in raw:
        return False
    at_idx = raw.find("@")
    if at_idx <= 0:
        return False
    local = raw[:at_idx]
    return not (local.startswith(".") or local.endswith("."))


@dataclass(frozen=True, slots=True)
class _CompiledRule:
    spec: PiiRuleSpec
    regex: re.Pattern[str]


@dataclass(frozen=True, slots=True)
class _CandidateSpan:
    start: int
    end: int
    raw_value: str
    category: PiiCategory
    risk_tier: PiiRiskTier
    priority: int
    rule_id: str


def _overlaps_protected(
    start: int,
    end: int,
    protected_starts: list[int],
    protected_ends: list[int],
) -> bool:
    """Return True if half-open ``[start, end)`` overlaps any sorted disjoint protected range."""
    if not protected_starts:
        return False
    idx = bisect.bisect_right(protected_ends, start)
    return idx < len(protected_starts) and protected_starts[idx] < end


class PiiDetector:
    """Deterministic on-device PII scanner and indexed redactor."""

    def __init__(self, artifact: PiiRulesArtifact) -> None:
        self.artifact = artifact
        self._compiled_rules: tuple[_CompiledRule, ...] = tuple(
            _CompiledRule(
                spec=rule,
                regex=re.compile(
                    rule.pattern,
                    (re.ASCII if artifact.ascii_only else 0)
                    | (re.IGNORECASE if rule.ignore_case else 0),
                ),
            )
            for rule in artifact.rules
        )

    def _passes_validator(self, rule: PiiRuleSpec, raw_value: str) -> bool:
        if rule.category == PiiCategory.EMAIL and not validate_email_extra(raw_value):
            return False
        validator = rule.validator
        if validator is None:
            return True
        if validator == "luhn":
            return validate_luhn(raw_value)
        if validator == "iban_mod97":
            return validate_iban_mod97(raw_value, self.artifact.iban_country_lengths)
        if validator == "aba_mod10":
            return validate_aba_mod10(raw_value)
        if validator == "ssn_ssa_valid":
            return validate_ssn_ssa(raw_value)
        if validator == "ipv4_valid":
            return validate_ipv4(raw_value)
        if validator == "ipv6_valid":
            return validate_ipv6(raw_value)
        if validator == "phone_valid":
            return validate_phone(raw_value)
        return False

    def scan(self, text: str) -> PiiScanResult:
        """Scan ``text`` and produce non-overlapping indexed redaction output."""
        if not text:
            return PiiScanResult.empty("")

        # Find existing placeholders to guarantee 100% idempotency and collision-free re-redaction.
        # finditer() emits strictly non-overlapping matches sorted by start (and end), enabling
        # O(log P) overlap queries via bisect_right().
        protected_starts: list[int] = []
        protected_ends: list[int] = []
        existing_max_indices: dict[PiiCategory, int] = {}
        for m in _EXISTING_PLACEHOLDER_RE.finditer(text):
            protected_starts.append(m.start())
            protected_ends.append(m.end())
            cat = _PII_CATEGORY_BY_VALUE.get(m.group(1))
            if cat is not None:
                idx = int(m.group(2))
                if idx > existing_max_indices.get(cat, 0):
                    existing_max_indices[cat] = idx

        candidates: list[_CandidateSpan] = []
        for compiled in self._compiled_rules:
            spec = compiled.spec
            group = spec.match_group
            if spec.validator == "iban_mod97":
                pos = 0
                text_len = len(text)
                while pos < text_len:
                    match = compiled.regex.search(text, pos)
                    if match is None:
                        break
                    start = match.start(group)
                    match_end = match.end(group)
                    if start < 0 or match_end <= start:
                        pos = max(pos + 1, match_end)
                        continue
                    raw_match = match.group(group)
                    resolved = resolve_iban_candidate(
                        raw_match, self.artifact.iban_country_lengths
                    )
                    if resolved is not None:
                        end = start + len(resolved)
                        if not _overlaps_protected(
                            start, end, protected_starts, protected_ends
                        ):
                            candidates.append(
                                _CandidateSpan(
                                    start=start,
                                    end=end,
                                    raw_value=resolved,
                                    category=spec.category,
                                    risk_tier=spec.risk_tier,
                                    priority=spec.priority,
                                    rule_id=spec.id,
                                )
                            )
                        pos = end
                    elif " " in raw_match and "-" not in raw_match:
                        # A failed space-grouped span may have swallowed a valid IBAN at a later token.
                        pos = start + 4
                    else:
                        pos = match_end
                continue

            for match in compiled.regex.finditer(text):
                start = match.start(group)
                end = match.end(group)
                if start < 0 or end <= start:
                    continue
                if _overlaps_protected(start, end, protected_starts, protected_ends):
                    continue
                raw_value = match.group(group)
                if not self._passes_validator(spec, raw_value):
                    continue
                candidates.append(
                    _CandidateSpan(
                        start=start,
                        end=end,
                        raw_value=raw_value,
                        category=spec.category,
                        risk_tier=spec.risk_tier,
                        priority=spec.priority,
                        rule_id=spec.id,
                    )
                )

        if not candidates:
            return PiiScanResult.empty(text)

        # Deterministic overlap resolution: longest span -> highest priority -> leftmost start -> rule_id.
        # Occupancy bitmap (Kotlin equivalent: BooleanArray(text.length)) gives O(R * N) resolution.
        candidates.sort(key=lambda c: (-(c.end - c.start), -c.priority, c.start, c.rule_id))

        occupied = bytearray(len(text))
        accepted: list[_CandidateSpan] = []
        for cand in candidates:
            if occupied.find(1, cand.start, cand.end) != -1:
                continue
            occupied[cand.start : cand.end] = b"\x01" * (cand.end - cand.start)
            accepted.append(cand)

        # Left-to-right ordering for deterministic indexed placeholder assignment
        accepted.sort(key=lambda c: c.start)

        category_counters: dict[PiiCategory, int] = dict(existing_max_indices)
        value_to_placeholder: dict[tuple[PiiCategory, str], str] = {}
        redaction_map: dict[str, str] = {}
        spans: list[PiiSpan] = []
        categories_order: list[PiiCategory] = []
        seen_categories: set[PiiCategory] = set()
        has_high_risk = False
        has_medium_risk = False

        out_chunks: list[str] = []
        cursor = 0

        for cand in accepted:
            dedup_key = (cand.category, cand.raw_value)
            placeholder = value_to_placeholder.get(dedup_key)
            if placeholder is None:
                next_idx = category_counters.get(cand.category, 0) + 1
                category_counters[cand.category] = next_idx
                placeholder = self.artifact.placeholder_template.format(
                    category=cand.category.value,
                    index=next_idx,
                )
                value_to_placeholder[dedup_key] = placeholder
                redaction_map[placeholder] = cand.raw_value

            spans.append(
                PiiSpan(
                    category=cand.category,
                    risk_tier=cand.risk_tier,
                    start=cand.start,
                    end=cand.end,
                    placeholder=placeholder,
                    rule_id=cand.rule_id,
                )
            )
            if cand.category not in seen_categories:
                seen_categories.add(cand.category)
                categories_order.append(cand.category)
            if cand.risk_tier == PiiRiskTier.HIGH:
                has_high_risk = True
            else:
                has_medium_risk = True

            out_chunks.append(text[cursor : cand.start])
            out_chunks.append(placeholder)
            cursor = cand.end

        out_chunks.append(text[cursor:])
        redacted_prompt = "".join(out_chunks)

        return PiiScanResult(
            has_pii=True,
            has_high_risk=has_high_risk,
            has_medium_risk=has_medium_risk,
            categories_detected=tuple(categories_order),
            spans=tuple(spans),
            redacted_prompt=redacted_prompt,
            redaction_map=redaction_map,
        )
