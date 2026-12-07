"""Comparative routing baselines: Always-Local, Always-Cloud, and Rule-Based Heuristic.

These baselines provide an honest, non-strawman comparison against the calibrated
Hybrid ML Router (`router_core`). All baselines respect strict-local PII pinning
when evaluated under `PrivacyMode.STRICT_LOCAL` unless configured otherwise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from router_core.features import normalize_text
from router_core.pii import PiiDetector
from router_core.types import PrivacyMode

_FRESHNESS_KEYWORDS_RE = re.compile(
    r"\b(?:latest|today|currently|recent|recently|breaking|news|weather|stock\s+price|"
    r"price\s+of|score|release\s+notes|this\s+week|this\s+month|this\s+year|right\s+now|"
    r"up\s+to\s+date|202[4-9])\b",
    flags=re.ASCII | re.IGNORECASE,
)

_RESEARCH_KEYWORDS_RE = re.compile(
    r"\b(?:compare|comparison|versus|vs|trade[\s-]?off|tradeoffs|pros\s+and\s+cons|"
    r"benchmark|benchmarks|deep\s+dive|analyze|analysis|evaluate|architecture|survey|"
    r"report|cite|citation|citations|sources|with\s+links|search\s+the\s+web|look\s+up)\b",
    flags=re.ASCII | re.IGNORECASE,
)


@dataclass(frozen=True)
class BaselineDecision:
    setup: str
    target: str  # "LOCAL" or "CLOUD"
    reason: str
    p_cloud_proxy: float


def route_always_local(prompt: str) -> BaselineDecision:
    """Baseline 1: Always route every prompt to the on-device model."""
    _ = prompt
    return BaselineDecision(
        setup="always_local",
        target="LOCAL",
        reason="BASELINE_ALWAYS_LOCAL",
        p_cloud_proxy=0.0,
    )


def route_always_cloud(
    prompt: str,
    *,
    pii_detector: PiiDetector | None = None,
    privacy_mode: PrivacyMode = PrivacyMode.ALLOW_CLOUD,
) -> BaselineDecision:
    """Baseline 2: Always route every prompt to the cloud research backend.

    By default (`ALLOW_CLOUD`) represents a traditional cloud-only architecture where
    every query leaves the device.
    """
    if pii_detector is not None and privacy_mode == PrivacyMode.STRICT_LOCAL:
        scan = pii_detector.scan(prompt)
        if scan.has_high_risk:
            return BaselineDecision(
                setup="always_cloud",
                target="LOCAL",
                reason="PRIVACY_PII_FORCED_LOCAL",
                p_cloud_proxy=0.0,
            )
    return BaselineDecision(
        setup="always_cloud",
        target="CLOUD",
        reason="BASELINE_ALWAYS_CLOUD",
        p_cloud_proxy=1.0,
    )


def route_heuristic_baseline(
    prompt: str,
    *,
    pii_detector: PiiDetector | None = None,
    privacy_mode: PrivacyMode = PrivacyMode.STRICT_LOCAL,
    length_threshold_chars: int = 600,
) -> BaselineDecision:
    """Baseline 3: Conventional keyword + prompt-length heuristic router.

    Represents the typical 'if-statement router' (Trap 2 in PROJECT.md):
    1. Respects high-risk PII pinning under STRICT_LOCAL.
    2. Escalates to CLOUD if freshness/research keywords appear, prompt contains
       multiple questions, or normalized length exceeds `length_threshold_chars`.
    3. Otherwise routes LOCAL.

    Notice why this realistic heuristic struggles on tricky negatives (e.g.,
    "Summarize this 2026 release note comparing two chips...") and subtle cloud
    prompts lacking explicit buzzwords — which our calibrated ML router solves.
    """
    if pii_detector is not None and privacy_mode == PrivacyMode.STRICT_LOCAL:
        scan = pii_detector.scan(prompt)
        if scan.has_high_risk:
            return BaselineDecision(
                setup="heuristic_baseline",
                target="LOCAL",
                reason="HEURISTIC_PRIVACY_PII_LOCAL",
                p_cloud_proxy=0.05,
            )

    norm = normalize_text(prompt)
    if _FRESHNESS_KEYWORDS_RE.search(norm):
        return BaselineDecision(
            setup="heuristic_baseline",
            target="CLOUD",
            reason="HEURISTIC_FRESHNESS_KEYWORD",
            p_cloud_proxy=0.85,
        )
    if _RESEARCH_KEYWORDS_RE.search(norm):
        return BaselineDecision(
            setup="heuristic_baseline",
            target="CLOUD",
            reason="HEURISTIC_RESEARCH_KEYWORD",
            p_cloud_proxy=0.80,
        )
    if norm.count("?") >= 2:
        return BaselineDecision(
            setup="heuristic_baseline",
            target="CLOUD",
            reason="HEURISTIC_MULTI_QUESTION",
            p_cloud_proxy=0.72,
        )
    if len(norm) > length_threshold_chars:
        return BaselineDecision(
            setup="heuristic_baseline",
            target="CLOUD",
            reason="HEURISTIC_LENGTH_EXCEEDED",
            p_cloud_proxy=0.68,
        )
    return BaselineDecision(
        setup="heuristic_baseline",
        target="LOCAL",
        reason="HEURISTIC_DEFAULT_LOCAL",
        p_cloud_proxy=0.15,
    )
