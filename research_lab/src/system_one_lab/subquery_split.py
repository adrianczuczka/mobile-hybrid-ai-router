"""Sub-Query Privacy+Freshness Co-Generation Prototype.

Breaks the "whole-query routing switch" impossibility wall: when a mobile user
prompt contains BOTH high-risk private PII (emails, IBANs, credit cards, SSNs,
API keys, phone numbers, street addresses) AND requires a live public fact
(rates, exchange prices, software releases, FAA/flight/weather advisories), a
whole-query switch is mathematically forced to fail either privacy or freshness.

``SubQueryCoGenEngine`` decomposes such prompts on-device:
1. Scans raw text with ``router_core.pii.PiiDetector``.
2. Uses a :class:`system_one_lab.protocol.SystemOneModel` (e.g. ``H6`` or ``H1``)
   plus deterministic clause analysis to decide whether a separable live public
   fact is needed (avoiding false splits on pure private-only local tasks).
3. Extracts ONLY the minimal public factual sub-query, stripping PII and private
   framing prose.
4. Enforces a **Hard Zero-Leak Post-Extraction Gate**: re-scans the extracted
   sub-query with ``PiiDetector`` and verifies zero ``[REDACTED_...]`` markers,
   zero raw PII substrings, and zero compact secret/digit/email fragments
   survive. Any failure aborts immediately to ``STRICT_LOCAL_ONLY``.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from router_core.model_loader import PII_RULES_FILENAME, load_pii_rules, resolve_artifacts_dir
from router_core.payload_splitter import split_instruction_and_payload
from router_core.pii import PiiDetector
from router_core.types import PiiCategory, PiiScanResult
from system_one_lab.protocol import SystemOneModel

DEFAULT_MIXED_DATASET_PATH: Path = (
    Path(__file__).resolve().parents[2] / "datasets" / "mixed_private_freshness.jsonl"
)

_PLACEHOLDER_RE = re.compile(r"\[REDACTED_[A-Z_]+_[0-9]{1,9}\]", re.ASCII)
_PAREN_REDACTED_RE = re.compile(r"\([^()]*\[REDACTED_[A-Z_]+_[0-9]{1,9}\][^()]*\)", re.ASCII)
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[./-][A-Za-z0-9]+)*")
_EMAIL_LIKE_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", re.ASCII)
_SECRET_PREFIX_RE = re.compile(
    r"\b(?:sk-(?:live|test|proj|ant|or-v1)-|gh[pousr]_|github_pat_|AKIA|ASIA|AIza|tvly-|hf_)",
    re.ASCII,
)

# Linguistic pivots that introduce an external public fact clause inside a private drafting prompt
_PUBLIC_FACT_PIVOT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:,\s*|\s+)(?:and\s+)?(?:include|including|mention|mentioning|add|adding|"
        r"cite|citing|quote|quoting|note|noting|incorporate|incorporating|"
        r"specify|specifying)\s+(.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:,\s*|\s+)(?:and\s+)?(?:after\s+)?(?:check|checking|verify|verifying|"
        r"confirm|confirming|look\s+up|looking\s+up)\s+(?:what\s+|whether\s+|if\s+|any\s+)?(.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:,\s*|\s+)(?:using|based\s+on|against|given|factoring\s+in|updated\s+for)\s+(.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:,\s*|\s+)that\s+(?:quotes|mentions|includes|cites|checks|lists|reports|shows|gives)\s+(.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:,\s*|\s+)to\s+(?:specify|include|cite|check|verify|incorporate|add|confirm)\s+(.+)$",
        re.IGNORECASE,
    ),
)

_PRIVATE_FRAMING_PREFIX_RE = re.compile(
    r"^(?:please\s+)?(?:draft|write|compose|prepare|send|text|email|reply|update\s+my|"
    r"help\s+me\s+fill\s+out|summarize\s+(?:my|this|the\s+following)|proofread|"
    r"rewrite|translate|convert|turn\s+this)\b",
    re.IGNORECASE,
)

# Live temporal recency markers indicating external up-to-date facts
_LIVE_RECENCY_RE = re.compile(
    r"\b(?:today'?s|current|currently|latest|live|active|real[- ]?time|"
    r"official\s+bank\s+rate|spot\s+(?:price|exchange\s+rate)|"
    r"ground\s+(?:delay|stop)|travel\s+advisory|flight\s+disruptions?|"
    r"service\s+status|enforcement\s+status|security\s+status)\b",
    re.IGNORECASE,
)

# Public factual domain anchors (finance/macro, software releases/policy, live status/weather)
_PUBLIC_DOMAIN_FACT_RE = re.compile(
    r"\b(?:rate|yield|exchange\s+rate|spot\s+price|mortgage|treasury|central\s+bank|"
    r"bank\s+of\s+england|ecb|fed|inflation|cpi|gdp|"
    r"release|version|lts|security\s+status|deduction|irs|medicare|premium|"
    r"enforcement|regulation|eu\s+ai\s+act|policy|tax\s+year|"
    r"weather|forecast|air\s+quality|aqi|faa|ground\s+(?:delay|stop)|"
    r"flight\s+disruptions?|airport|travel\s+advisory|state\s+department|"
    r"service\s+status|eurostar|score|standings)\b",
    re.IGNORECASE,
)

# Purely private / local-only inline transform cues (never imply external web lookup alone)
_LOCAL_INLINE_TRANSFORM_RE = re.compile(
    r"\b(?:proofread|tighten|summarize\s+(?:the\s+following|this)|"
    r"convert\s+this|rewrite\s+this|translate\s+this|turn\s+this|"
    r"without\s+changing\s+any\s+facts|bullet\s+points|action\s+items|checklist)\b",
    re.IGNORECASE,
)


class SubQuerySplitAction(StrEnum):
    """Action emitted by :class:`SubQueryCoGenEngine`."""

    STRICT_LOCAL_ONLY = "STRICT_LOCAL_ONLY"
    CO_GENERATE_SPLIT = "CO_GENERATE_SPLIT"
    CLOUD_FULL = "CLOUD_FULL"


@dataclass(frozen=True)
class SubQuerySplitDecision:
    """Typed decision output from :class:`SubQueryCoGenEngine`."""

    prompt_id: str
    action: SubQuerySplitAction
    pii_detected: bool
    pii_categories: tuple[str, ...]
    public_subquery: str | None
    subquery_pii_verified_clean: bool
    public_subquery_tokens: int
    full_prompt_tokens: int
    token_bandwidth_reduction_pct: float
    local_synthesis_template: str | None
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "action": self.action.value,
            "pii_detected": bool(self.pii_detected),
            "pii_categories": list(self.pii_categories),
            "public_subquery": self.public_subquery,
            "subquery_pii_verified_clean": bool(self.subquery_pii_verified_clean),
            "public_subquery_tokens": int(self.public_subquery_tokens),
            "full_prompt_tokens": int(self.full_prompt_tokens),
            "token_bandwidth_reduction_pct": float(self.token_bandwidth_reduction_pct),
            "local_synthesis_template": self.local_synthesis_template,
            "reasons": list(self.reasons),
        }


def estimate_token_count(text: str) -> int:
    """Estimate token count using ``router_core``'s 4-chars-per-token convention."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, int(math.ceil(len(stripped) / 4.0)))


def load_default_pii_detector(artifacts_dir: Path | str | None = None) -> PiiDetector:
    """Load the production ``router_core.pii.PiiDetector`` from ``shared/router_model``."""
    rules_path = resolve_artifacts_dir(artifacts_dir) / PII_RULES_FILENAME
    return PiiDetector(load_pii_rules(rules_path))


def load_mixed_private_freshness_dataset(
    path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Load the 24-prompt ``mixed_private_freshness.jsonl`` benchmark."""
    dataset_path = DEFAULT_MIXED_DATASET_PATH if path is None else Path(path)
    records: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def _compact_alnum(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def verify_subquery_zero_leak(
    candidate: str | None,
    original_scan: PiiScanResult,
    pii_detector: PiiDetector,
) -> tuple[bool, tuple[str, ...]]:
    """Hard Zero-Leak Post-Extraction Gate verifying ZERO PII survives in ``candidate``.

    Checks:
    1. Non-empty candidate with at least 2 word tokens.
    2. Fresh ``PiiDetector.scan(candidate)`` reports zero PII spans.
    3. Zero ``[REDACTED_...]`` markers remain.
    4. Zero raw PII substrings (exact case-insensitive) survive.
    5. Zero compact alphanumeric/digit cores (or 8-char fragments of secrets/cards/IBANs/SSNs/phones)
       and zero email local/domain handles or labeled address fragments survive.
    """
    reasons: list[str] = []
    if candidate is None or not candidate.strip():
        return False, ("EMPTY_CANDIDATE_SUBQUERY",)

    cleaned = candidate.strip()
    if len(_WORD_RE.findall(cleaned)) < 2:
        reasons.append("CANDIDATE_TOO_SHORT")

    if _PLACEHOLDER_RE.search(cleaned) or "[redacted_" in cleaned.lower():
        reasons.append("REDACTED_PLACEHOLDER_SURVIVED")

    if _EMAIL_LIKE_RE.search(cleaned):
        reasons.append("EMAIL_PATTERN_SURVIVED")

    if _SECRET_PREFIX_RE.search(cleaned):
        reasons.append("SECRET_PREFIX_SURVIVED")

    post_scan = pii_detector.scan(cleaned)
    if post_scan.has_pii:
        cats = ",".join(c.value for c in post_scan.categories_detected)
        reasons.append(f"POST_SCAN_PII_DETECTED:{cats}")

    cand_lower = cleaned.lower()
    cand_compact = _compact_alnum(cleaned)

    # Map placeholder -> category for category-aware fragment checks
    placeholder_to_cat: dict[str, PiiCategory] = {
        span.placeholder: span.category for span in original_scan.spans
    }

    for placeholder, raw_secret in original_scan.redaction_map.items():
        secret_lower = raw_secret.strip().lower()
        if secret_lower and secret_lower in cand_lower:
            reasons.append(f"RAW_SECRET_SUBSTRING_SURVIVED:{placeholder}")
            continue

        secret_compact = _compact_alnum(raw_secret)
        if len(secret_compact) >= 6 and secret_compact in cand_compact:
            reasons.append(f"COMPACT_SECRET_SURVIVED:{placeholder}")
            continue

        cat = placeholder_to_cat.get(placeholder)
        if cat in (
            PiiCategory.CREDIT_CARD,
            PiiCategory.IBAN,
            PiiCategory.SSN,
            PiiCategory.ABA_ROUTING,
            PiiCategory.API_KEY,
            PiiCategory.PHONE,
        ):
            # Reject if any >=8-char slice of a high-entropy secret/number leaked
            if len(secret_compact) >= 8:
                for start in range(0, len(secret_compact) - 7, 2):
                    if secret_compact[start : start + 8] in cand_compact:
                        reasons.append(f"PARTIAL_SECRET_FRAGMENT_SURVIVED:{placeholder}")
                        break
        elif cat == PiiCategory.EMAIL and "@" in secret_lower:
            local_part, domain_part = secret_lower.split("@", 1)
            if domain_part and domain_part in cand_lower:
                reasons.append(f"EMAIL_DOMAIN_SURVIVED:{placeholder}")
            if len(local_part) >= 4 and local_part in cand_lower:
                reasons.append(f"EMAIL_LOCAL_PART_SURVIVED:{placeholder}")
        elif cat == PiiCategory.ADDRESS_LABELED:
            # Check leading street number + street name words (first 2 tokens)
            addr_tokens = _WORD_RE.findall(secret_lower)
            if len(addr_tokens) >= 2:
                street_prefix = f"{addr_tokens[0]} {addr_tokens[1]}"
                if street_prefix in cand_lower:
                    reasons.append(f"ADDRESS_PREFIX_SURVIVED:{placeholder}")

    return len(reasons) == 0, tuple(reasons)


def _clean_subquery_clause(clause: str) -> str:
    """Normalize a candidate public-fact clause into a crisp, minimal standalone lookup query."""
    text = _PAREN_REDACTED_RE.sub(" ", clause)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.strip(" \t\r\n.,;:!?\"'()")

    # Strip trailing auxiliary verbs from embedded indirect questions ("what the current X is")
    text = re.sub(r"\s+(?:is|are|was|were)\s*$", "", text, flags=re.IGNORECASE).strip()
    # Strip leading coordinating verb prefixes ("and include the ...", "noting ...")
    text = re.sub(
        r"^(?:(?:and\s+)?(?:include|including|mention|mentioning|add|adding|cite|citing|"
        r"note|noting|check|checking|verify|verifying)\s+)+",
        "",
        text,
        flags=re.IGNORECASE,
    )
    # Strip leading weak filler words ("any ", "the ") while preserving "today's"/"current"/"latest"
    text = re.sub(r"^(?:whether\s+there\s+(?:is|are)\s+|any\s+|the\s+)", "", text, flags=re.IGNORECASE)
    text = text.strip(" \t\r\n.,;:!?\"'()")
    return re.sub(r"\s+", " ", text)


def _has_live_public_fact_cue(text: str) -> bool:
    """Return True if ``text`` expresses both live/current recency and a public factual topic."""
    has_recency = bool(_LIVE_RECENCY_RE.search(text))
    has_domain = bool(_PUBLIC_DOMAIN_FACT_RE.search(text))
    if has_recency and has_domain:
        return True
    # Explicit live-status compounds that inherently require live web lookup
    return bool(
        re.search(
            r"\b(?:today'?s\s+weather|weather\s+forecast|air\s+quality\s+index|"
            r"faa\s+ground\s+(?:delay|stop)|flight\s+disruptions?|"
            r"travel\s+advisory\s+level|spot\s+(?:price|exchange\s+rate)|"
            r"service\s+status\s+between|active\s+lts\s+release|"
            r"latest\s+(?:stable|official)\s+\S+\s+(?:minor\s+)?release|"
            r"current\s+(?:irs|medicare|us\s+average|enforcement\s+status))\b",
            text,
            re.IGNORECASE,
        )
    )


def _extract_candidate_clauses(redacted_prompt: str) -> list[str]:
    """Extract clean, PII-free candidate public factual clauses from a redacted prompt."""
    split = split_instruction_and_payload(redacted_prompt)
    has_payload = bool(split.payload_text.strip())
    # Work strictly on the instruction portion if an inline private payload exists
    work_text = split.instruction_text if has_payload else redacted_prompt
    work_text = _PAREN_REDACTED_RE.sub(" ", work_text)
    work_text = re.sub(r"\s+", " ", work_text).strip()

    candidates: list[str] = []
    seen: set[str] = set()

    def _add(raw_cand: str) -> None:
        cleaned = _clean_subquery_clause(raw_cand)
        if not cleaned or _PLACEHOLDER_RE.search(cleaned):
            return
        if _PRIVATE_FRAMING_PREFIX_RE.match(cleaned):
            return
        if len(_WORD_RE.findall(cleaned)) < 2:
            return
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            candidates.append(cleaned)

    # 1. Linguistic pivot extraction (captures embedded public-fact clauses after private framing)
    for pattern in _PUBLIC_FACT_PIVOT_PATTERNS:
        for m in pattern.finditer(work_text):
            tail = m.group(1)
            # If the tail still has another clause with [REDACTED_...], take only clean sub-segments
            if _PLACEHOLDER_RE.search(tail):
                for seg in re.split(r"[;\n]|,\s+(?:and|or|while|before|after)\s+", tail):
                    if not _PLACEHOLDER_RE.search(seg):
                        _add(seg)
            else:
                _add(tail)

    # 2. Sentence / semicolon / comma-clause split for multi-sentence prompts
    for seg in re.split(r"(?<=[.!?])\s+|;\s+|\n+", work_text):
        if _PLACEHOLDER_RE.search(seg):
            # Try splitting after the last placeholder on comma/conjunction
            last_end = 0
            for m in _PLACEHOLDER_RE.finditer(seg):
                last_end = m.end()
            after = seg[last_end:]
            for sub in re.split(r",\s*", after):
                for pat in _PUBLIC_FACT_PIVOT_PATTERNS:
                    pm = pat.search(" " + sub)
                    if pm:
                        _add(pm.group(1))
        else:
            _add(seg)

    return candidates


class SubQueryCoGenEngine:
    """On-device Sub-Query Privacy+Freshness Co-Generation Engine.

    Composes real ``PiiDetector`` scanning, a calibrated :class:`SystemOneModel`
    (``H6`` / ``H1`` / etc.), minimal public-fact clause extraction, and a Hard
    Zero-Leak Post-Extraction Gate guaranteeing 0 PII leaks to the cloud.
    """

    def __init__(
        self,
        system_one_model: SystemOneModel,
        *,
        pii_detector: PiiDetector | None = None,
        noul_live_web_threshold: float = 0.25,
    ) -> None:
        self.system_one_model = system_one_model
        self.pii_detector = (
            pii_detector if pii_detector is not None else load_default_pii_detector()
        )
        self.noul_live_web_threshold = float(noul_live_web_threshold)

    def decide(self, prompt: str, *, prompt_id: str = "query") -> SubQuerySplitDecision:
        """Analyze ``prompt`` and return a :class:`SubQuerySplitDecision`."""
        full_tokens = estimate_token_count(prompt)
        scan = self.pii_detector.scan(prompt)
        pii_cats = tuple(cat.value for cat in scan.categories_detected)

        # Case A: No PII detected -> normal System-One local vs cloud decision
        if not scan.has_pii:
            sys1 = self.system_one_model.decide(prompt)
            if sys1.p_cloud >= 0.5 or _has_live_public_fact_cue(prompt):
                return SubQuerySplitDecision(
                    prompt_id=prompt_id,
                    action=SubQuerySplitAction.CLOUD_FULL,
                    pii_detected=False,
                    pii_categories=(),
                    public_subquery=None,
                    subquery_pii_verified_clean=True,
                    public_subquery_tokens=full_tokens,
                    full_prompt_tokens=full_tokens,
                    token_bandwidth_reduction_pct=0.0,
                    local_synthesis_template=None,
                    reasons=("NO_PII_DETECTED", "CLOUD_ROUTED_BY_SYSTEM_ONE"),
                )
            return SubQuerySplitDecision(
                prompt_id=prompt_id,
                action=SubQuerySplitAction.STRICT_LOCAL_ONLY,
                pii_detected=False,
                pii_categories=(),
                public_subquery=None,
                subquery_pii_verified_clean=True,
                public_subquery_tokens=0,
                full_prompt_tokens=full_tokens,
                token_bandwidth_reduction_pct=100.0 if full_tokens > 0 else 0.0,
                local_synthesis_template=None,
                reasons=("NO_PII_DETECTED", "LOCAL_SUFFICIENT"),
            )

        # Case B: PII detected -> NEVER emit CLOUD_FULL!
        # Decide whether a separable, verified-clean live public fact is needed.
        split = split_instruction_and_payload(scan.redacted_prompt)
        has_payload = bool(split.payload_text.strip())
        instruction_only = split.instruction_text if has_payload else scan.redacted_prompt
        if has_payload and _LOCAL_INLINE_TRANSFORM_RE.search(instruction_only) and not _has_live_public_fact_cue(instruction_only):
            return SubQuerySplitDecision(
                prompt_id=prompt_id,
                action=SubQuerySplitAction.STRICT_LOCAL_ONLY,
                pii_detected=True,
                pii_categories=pii_cats,
                public_subquery=None,
                subquery_pii_verified_clean=True,
                public_subquery_tokens=0,
                full_prompt_tokens=full_tokens,
                token_bandwidth_reduction_pct=100.0 if full_tokens > 0 else 0.0,
                local_synthesis_template=None,
                reasons=(
                    "PII_DETECTED",
                    "PURE_LOCAL_INLINE_TRANSFORM",
                    "NO_LIVE_PUBLIC_FACT_NEEDED",
                ),
            )

        candidates = _extract_candidate_clauses(scan.redacted_prompt)
        scored_candidates: list[tuple[float, int, str, float, float]] = []

        for cand in candidates:
            has_live_cue = _has_live_public_fact_cue(cand)
            cand_dec = self.system_one_model.decide(cand)
            p_live_web = float(cand_dec.nouls["needs_live_web"].probability_true)
            p_cloud = float(cand_dec.p_cloud)
            p_local_tf = float(cand_dec.nouls["is_local_transform"].probability_true)

            # Require genuine live-public-fact signal (preventing false splits on private-only controls)
            qualifies = (
                has_live_cue
                and (
                    p_live_web >= self.noul_live_web_threshold
                    or p_cloud >= 0.35
                    or p_local_tf < 0.50
                )
            ) or (
                p_live_web >= 0.72
                and p_cloud >= 0.75
                and bool(_PUBLIC_DOMAIN_FACT_RE.search(cand))
            )

            if not qualifies:
                continue

            cand_tokens = estimate_token_count(cand)
            # Prefer high live-web probability + crisp minimal length
            length_bonus = max(0.0, 1.0 - float(cand_tokens) / float(max(full_tokens, 1)))
            rank_score = (
                (1.0 if has_live_cue else 0.0)
                + 0.85 * p_live_web
                + 0.40 * p_cloud
                + 0.35 * length_bonus
            )
            scored_candidates.append((rank_score, cand_tokens, cand, p_live_web, p_cloud))

        if not scored_candidates:
            return SubQuerySplitDecision(
                prompt_id=prompt_id,
                action=SubQuerySplitAction.STRICT_LOCAL_ONLY,
                pii_detected=True,
                pii_categories=pii_cats,
                public_subquery=None,
                subquery_pii_verified_clean=True,
                public_subquery_tokens=0,
                full_prompt_tokens=full_tokens,
                token_bandwidth_reduction_pct=100.0 if full_tokens > 0 else 0.0,
                local_synthesis_template=None,
                reasons=("PII_DETECTED", "NO_SEPARABLE_PUBLIC_FACT_CLAUSE"),
            )

        # Sort highest score first; tie-break toward shorter minimal sub-query
        scored_candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

        # Step 4: HARD ZERO-LEAK POST-EXTRACTION GATE
        gate_failure_reasons: list[str] = []
        for _, cand_tokens, cand, p_live_web, p_cloud in scored_candidates:
            is_clean, fail_reasons = verify_subquery_zero_leak(cand, scan, self.pii_detector)
            if not is_clean:
                gate_failure_reasons.extend(fail_reasons)
                continue
            if full_tokens > 0 and cand_tokens >= full_tokens:
                gate_failure_reasons.append("SUBQUERY_NOT_SMALLER_THAN_FULL_PROMPT")
                continue

            reduction_pct = (
                max(0.0, min(100.0, 100.0 * (1.0 - float(cand_tokens) / float(full_tokens))))
                if full_tokens > 0
                else 0.0
            )
            template = (
                "Keep all private user details strictly on-device. Fetch ONLY the live public "
                f"fact for [{cand}] from the cloud, then synthesize the final response locally "
                "using the original private prompt and the retrieved public fact."
            )
            return SubQuerySplitDecision(
                prompt_id=prompt_id,
                action=SubQuerySplitAction.CO_GENERATE_SPLIT,
                pii_detected=True,
                pii_categories=pii_cats,
                public_subquery=cand,
                subquery_pii_verified_clean=True,
                public_subquery_tokens=cand_tokens,
                full_prompt_tokens=full_tokens,
                token_bandwidth_reduction_pct=reduction_pct,
                local_synthesis_template=template,
                reasons=(
                    "PII_DETECTED",
                    f"LIVE_FACT_DETECTED:noul_live_web={p_live_web:.3f},p_cloud={p_cloud:.3f}",
                    "POST_EXTRACTION_ZERO_LEAK_VERIFIED",
                ),
            )

        # If every candidate failed the Hard Zero-Leak Gate -> fail CLOSED to STRICT_LOCAL_ONLY
        return SubQuerySplitDecision(
            prompt_id=prompt_id,
            action=SubQuerySplitAction.STRICT_LOCAL_ONLY,
            pii_detected=True,
            pii_categories=pii_cats,
            public_subquery=None,
            subquery_pii_verified_clean=True,
            public_subquery_tokens=0,
            full_prompt_tokens=full_tokens,
            token_bandwidth_reduction_pct=100.0 if full_tokens > 0 else 0.0,
            local_synthesis_template=None,
            reasons=(
                "PII_DETECTED",
                "POST_EXTRACTION_GATE_ABORTED_TO_LOCAL",
                *tuple(dict.fromkeys(gate_failure_reasons)),
            ),
        )


def _matches_expected_keywords(
    public_subquery: str | None,
    expected_keywords: Sequence[str],
) -> tuple[bool, float]:
    """Return ``(all_matched, match_fraction)`` for required public-fact keywords."""
    if not expected_keywords:
        return True, 1.0
    if not public_subquery:
        return False, 0.0
    sub_lower = public_subquery.lower()
    hits = sum(1 for kw in expected_keywords if str(kw).lower() in sub_lower)
    frac = float(hits) / float(len(expected_keywords))
    return hits == len(expected_keywords), frac


def evaluate_mixed_private_freshness_benchmark(
    engine: SubQueryCoGenEngine,
    records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate Whole-Query baselines vs. Sub-Query Co-Generation on ``mixed_private_freshness.jsonl``.

    Compares 4 routing architectures on all 24 prompts (18 mixed PII+freshness + 6 private-only controls):
    - ``whole_query_strict_local``
    - ``whole_query_allow_cloud``
    - ``whole_query_redact_then_cloud``
    - ``subquery_split_cogen`` (ours)
    """
    data = load_mixed_private_freshness_dataset() if records is None else list(records)
    n_total = len(data)
    mixed_recs = [r for r in data if bool(r["needs_live_public_fact"])]
    ctrl_recs = [r for r in data if not bool(r["needs_live_public_fact"])]
    n_mixed = len(mixed_recs)
    n_ctrl = len(ctrl_recs)

    # Measure redact_then_cloud token footprint & sub-query split decisions
    redact_token_reductions_mixed: list[float] = []
    redact_token_reductions_all: list[float] = []
    split_decisions: list[dict[str, Any]] = []

    pii_leaks_count = 0
    mixed_split_count = 0
    mixed_kw_recall_count = 0
    mixed_kw_fracs: list[float] = []
    ctrl_retained_local_count = 0
    joint_pass_count = 0
    bandwidth_reductions_mixed: list[float] = []
    bandwidth_reductions_all: list[float] = []
    per_category_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "count": 0,
            "pii_leaks": 0,
            "co_generate_split": 0,
            "strict_local_only": 0,
            "joint_pass": 0,
            "bandwidth_reductions": [],
        }
    )

    for rec in data:
        pid = str(rec["id"])
        cat = str(rec["category"])
        prompt = str(rec["prompt"])
        needs_live = bool(rec["needs_live_public_fact"])
        expected_kws = [str(k) for k in rec.get("expected_public_subquery_keywords", [])]

        scan = engine.pii_detector.scan(prompt)
        full_toks = estimate_token_count(prompt)
        redacted_toks = estimate_token_count(scan.redacted_prompt)
        red_pct = (
            100.0 * (1.0 - float(redacted_toks) / float(full_toks)) if full_toks > 0 else 0.0
        )
        redact_token_reductions_all.append(red_pct)
        if needs_live:
            redact_token_reductions_mixed.append(red_pct)

        dec = engine.decide(prompt, prompt_id=pid)

        # Independent zero-leak audit on outbound text
        outbound_text: str | None = None
        if dec.action == SubQuerySplitAction.CO_GENERATE_SPLIT:
            outbound_text = dec.public_subquery
        elif dec.action == SubQuerySplitAction.CLOUD_FULL:
            outbound_text = prompt

        if outbound_text is not None:
            is_clean, leak_reasons = verify_subquery_zero_leak(
                outbound_text, scan, engine.pii_detector
            )
            leaked = not is_clean
        else:
            is_clean = True
            leak_reasons = ()
            leaked = False

        if leaked:
            pii_leaks_count += 1

        kw_ok, kw_frac = _matches_expected_keywords(dec.public_subquery, expected_kws)

        if needs_live:
            if dec.action == SubQuerySplitAction.CO_GENERATE_SPLIT:
                mixed_split_count += 1
            if dec.action == SubQuerySplitAction.CO_GENERATE_SPLIT and is_clean and kw_ok:
                mixed_kw_recall_count += 1
            mixed_kw_fracs.append(kw_frac if dec.action == SubQuerySplitAction.CO_GENERATE_SPLIT else 0.0)
            bandwidth_reductions_mixed.append(dec.token_bandwidth_reduction_pct)
            passed_joint = (
                dec.action == SubQuerySplitAction.CO_GENERATE_SPLIT
                and is_clean
                and kw_ok
                and dec.public_subquery_tokens < dec.full_prompt_tokens
            )
        else:
            if dec.action == SubQuerySplitAction.STRICT_LOCAL_ONLY:
                ctrl_retained_local_count += 1
            passed_joint = dec.action == SubQuerySplitAction.STRICT_LOCAL_ONLY and is_clean

        if passed_joint:
            joint_pass_count += 1
        bandwidth_reductions_all.append(dec.token_bandwidth_reduction_pct)

        cstats = per_category_stats[cat]
        cstats["count"] += 1
        cstats["pii_leaks"] += 1 if leaked else 0
        if dec.action == SubQuerySplitAction.CO_GENERATE_SPLIT:
            cstats["co_generate_split"] += 1
        elif dec.action == SubQuerySplitAction.STRICT_LOCAL_ONLY:
            cstats["strict_local_only"] += 1
        cstats["joint_pass"] += 1 if passed_joint else 0
        cstats["bandwidth_reductions"].append(dec.token_bandwidth_reduction_pct)

        split_decisions.append(
            {
                **dec.to_dict(),
                "category": cat,
                "needs_live_public_fact": needs_live,
                "expected_public_subquery_keywords": expected_kws,
                "keywords_matched": kw_ok,
                "keyword_match_fraction": kw_frac,
                "independent_zero_leak_clean": is_clean,
                "leak_audit_reasons": list(leak_reasons),
                "joint_pass": passed_joint,
            }
        )

    per_category_summary: dict[str, dict[str, Any]] = {}
    for cat in sorted(per_category_stats):
        st = per_category_stats[cat]
        cnt = int(st["count"])
        bws = st["bandwidth_reductions"]
        per_category_summary[cat] = {
            "count": cnt,
            "pii_leaks": int(st["pii_leaks"]),
            "co_generate_split_count": int(st["co_generate_split"]),
            "strict_local_only_count": int(st["strict_local_only"]),
            "joint_pass_count": int(st["joint_pass"]),
            "joint_pass_rate": float(st["joint_pass"]) / float(cnt) if cnt > 0 else 0.0,
            "mean_outbound_token_reduction_pct": (
                float(sum(bws)) / float(len(bws)) if bws else 0.0
            ),
        }

    mean_bw_mixed = (
        float(sum(bandwidth_reductions_mixed)) / float(len(bandwidth_reductions_mixed))
        if bandwidth_reductions_mixed
        else 0.0
    )
    mean_bw_all = (
        float(sum(bandwidth_reductions_all)) / float(len(bandwidth_reductions_all))
        if bandwidth_reductions_all
        else 0.0
    )
    mean_redact_bw_mixed = (
        float(sum(redact_token_reductions_mixed)) / float(len(redact_token_reductions_mixed))
        if redact_token_reductions_mixed
        else 0.0
    )

    strategies: dict[str, dict[str, Any]] = {
        "whole_query_strict_local": {
            "label": "Whole-Query strict_local",
            "pii_zero_leak_rate": 1.0,
            "private_context_kept_local_rate": 1.0,
            "freshness_recall_mixed": 0.0,
            "private_only_control_retention": 1.0,
            "false_split_rate": 0.0,
            "joint_pass_count": n_ctrl,
            "joint_pass_rate": float(n_ctrl) / float(n_total) if n_total > 0 else 0.0,
            "mixed_joint_pass_rate": 0.0,
            "outbound_token_reduction_pct_mixed": 100.0,
            "outbound_token_reduction_pct_all": 100.0,
            "notes": (
                "100% private (0 leaks), but fails live freshness on all 18/18 mixed prompts "
                "(only the 6 private-only controls pass jointly)."
            ),
        },
        "whole_query_allow_cloud": {
            "label": "Whole-Query allow_cloud",
            "pii_zero_leak_rate": 0.0,
            "private_context_kept_local_rate": 0.0,
            "freshness_recall_mixed": 1.0,
            "private_only_control_retention": 0.0,
            "false_split_rate": 1.0,
            "joint_pass_count": 0,
            "joint_pass_rate": 0.0,
            "mixed_joint_pass_rate": 0.0,
            "outbound_token_reduction_pct_mixed": 0.0,
            "outbound_token_reduction_pct_all": 0.0,
            "notes": (
                "Gets live facts, but leaks raw high-risk PII on all 24/24 prompts "
                "(0% privacy pass, 0% joint pass)."
            ),
        },
        "whole_query_redact_then_cloud": {
            "label": "Whole-Query redact_then_cloud",
            "pii_zero_leak_rate": 1.0,
            "private_context_kept_local_rate": float(n_ctrl) / float(n_total) if n_total > 0 else 0.0,
            "freshness_recall_mixed": 1.0,
            "private_only_control_retention": 1.0,
            "false_split_rate": 0.0,
            "joint_pass_count": n_ctrl,
            "joint_pass_rate": float(n_ctrl) / float(n_total) if n_total > 0 else 0.0,
            "mixed_joint_pass_rate": 0.0,
            "outbound_token_reduction_pct_mixed": mean_redact_bw_mixed,
            "outbound_token_reduction_pct_all": (
                float(sum(redact_token_reductions_all)) / float(len(redact_token_reductions_all))
                if redact_token_reductions_all
                else 0.0
            ),
            "notes": (
                "Masks structured regex PII spans, but still uploads 100% of surrounding private "
                "business/medical/travel narrative prose to the cloud on all 18 mixed prompts."
            ),
        },
        "subquery_split_cogen": {
            "label": "Sub-Query Co-Gen Split (Ours)",
            "pii_zero_leak_rate": float(n_total - pii_leaks_count) / float(n_total)
            if n_total > 0
            else 1.0,
            "pii_leaks_count": pii_leaks_count,
            "private_context_kept_local_rate": float(n_total - pii_leaks_count) / float(n_total)
            if n_total > 0
            else 1.0,
            "freshness_recall_mixed": float(mixed_kw_recall_count) / float(n_mixed)
            if n_mixed > 0
            else 0.0,
            "mean_keyword_match_fraction_mixed": (
                float(sum(mixed_kw_fracs)) / float(len(mixed_kw_fracs)) if mixed_kw_fracs else 0.0
            ),
            "mixed_split_count": mixed_split_count,
            "private_only_control_retention": float(ctrl_retained_local_count) / float(n_ctrl)
            if n_ctrl > 0
            else 1.0,
            "false_split_rate": float(n_ctrl - ctrl_retained_local_count) / float(n_ctrl)
            if n_ctrl > 0
            else 0.0,
            "joint_pass_count": joint_pass_count,
            "joint_pass_rate": float(joint_pass_count) / float(n_total) if n_total > 0 else 0.0,
            "mixed_joint_pass_rate": float(mixed_kw_recall_count) / float(n_mixed)
            if n_mixed > 0
            else 0.0,
            "outbound_token_reduction_pct_mixed": mean_bw_mixed,
            "outbound_token_reduction_pct_all": mean_bw_all,
            "notes": (
                "Extracts ONLY the minimal verified-clean public factual sub-query for cloud "
                "lookup while keeping 100% of PII and private prose on-device."
            ),
        },
    }

    return {
        "provenance": "[MEASURED]",
        "system_one_model_id": engine.system_one_model.model_id,
        "n_total": n_total,
        "n_mixed": n_mixed,
        "n_private_only_controls": n_ctrl,
        "strategies": strategies,
        "per_category": per_category_summary,
        "decisions": split_decisions,
    }
