"""Tier 1 Feature Coverage Tests — Feature F22 (Android-to-AI Systems Learning Guide).

Verifies the externally observable documentation contract for `docs/LEARNING_GUIDE.md`
derived from `ORIGINAL_REQUEST.md` (Follow-up 2026-11-28T15:27:58Z) and `PROJECT.md § 2 F22`.
"""

from __future__ import annotations

import pathlib
import re

import pytest

from tests.e2e.harness import (
    extract_concrete_repo_paths,
    extract_markdown_headings,
    extract_markdown_links,
    parse_markdown_fences,
    require_path,
)

_CODE_FILE_SUFFIXES: tuple[str, ...] = (
    ".py",
    ".kt",
    ".kts",
    ".json",
    ".jsonl",
    ".md",
    ".svg",
    ".png",
    ".yml",
    ".yaml",
    ".toml",
)


def _matching_prose_line_numbers(prose_lines: list[tuple[int, str]], pattern: str) -> set[int]:
    rx = re.compile(pattern, re.IGNORECASE)
    return {lineno for lineno, line in prose_lines if rx.search(line)}


@pytest.mark.tier1
@pytest.mark.feature("F22")
def test_f22_learning_guide_exists_is_substantive_and_linked_from_readme(
    repo_root: pathlib.Path,
) -> None:
    """F22: docs/LEARNING_GUIDE.md exists, is substantive UTF-8 Markdown, and is linked from README.md."""
    guide_path = require_path(
        repo_root / "docs" / "LEARNING_GUIDE.md",
        "F22",
        "Android-to-AI systems learning guide docs/LEARNING_GUIDE.md",
    )
    readme_path = require_path(
        repo_root / "README.md",
        "F22",
        "root README.md referencing docs/LEARNING_GUIDE.md",
    )

    guide_bytes = guide_path.read_bytes()
    assert len(guide_bytes) >= 3_000, (
        f"Contract violation [F22]: docs/LEARNING_GUIDE.md is unexpectedly short "
        f"({len(guide_bytes)} bytes < 3000 bytes)."
    )
    guide_text = guide_bytes.decode("utf-8")

    heading_info = extract_markdown_headings(guide_text)
    h1s = [h for h in heading_info["headings"] if h["level"] == 1]
    h2s = [h for h in heading_info["headings"] if h["level"] == 2]
    assert len(h1s) >= 1, "Contract violation [F22]: docs/LEARNING_GUIDE.md must have an H1 title."
    assert len(h2s) >= 4, (
        f"Contract violation [F22]: docs/LEARNING_GUIDE.md must have >= 4 H2 sections, found {len(h2s)}."
    )

    intro = guide_text[:1_500].lower()
    assert "android" in intro, (
        "Contract violation [F22]: docs/LEARNING_GUIDE.md intro must frame concepts for Android engineers."
    )
    assert any(tok in intro for tok in ("ai", "router", "hybrid")), (
        "Contract violation [F22]: docs/LEARNING_GUIDE.md intro must reference AI / hybrid routing."
    )
    assert re.search(r"\b(?:learn\w*|guide|walkthrough|architecture|study)\b", intro), (
        "Contract violation [F22]: docs/LEARNING_GUIDE.md intro must frame the guide as a learning walkthrough."
    )

    readme_text = readme_path.read_text(encoding="utf-8")
    assert "docs/LEARNING_GUIDE.md" in readme_text or "./docs/LEARNING_GUIDE.md" in readme_text, (
        "Contract violation [F22]: README.md must explicitly reference docs/LEARNING_GUIDE.md."
    )


@pytest.mark.tier1
@pytest.mark.feature("F22")
def test_f22_learning_guide_explains_ml_classification_calibration_zero_leakage_and_pareto(
    repo_root: pathlib.Path,
) -> None:
    """F22: Guide explains calibrated classification, temperature scaling, TF-IDF+18 dense, zero-leakage, and Pareto."""
    guide_path = require_path(
        repo_root / "docs" / "LEARNING_GUIDE.md",
        "F22",
        "docs/LEARNING_GUIDE.md",
    )
    guide_text = guide_path.read_text(encoding="utf-8")
    fence_info = parse_markdown_fences(guide_text)
    prose_text = fence_info["prose_text"]
    prose_lines = fence_info["prose_lines"]

    # 1. Calibrated classification
    assert re.search(r"\bcalibrat(?:ed|ion)\b", guide_text, re.IGNORECASE) and re.search(
        r"\b(?:multinomial|logistic|classif\w*|softmax|ece|brier)\b",
        guide_text,
        re.IGNORECASE,
    ), "Contract violation [F22]: Missing substantive explanation of calibrated classification."

    # 2. Temperature scaling
    has_temp_scaling = bool(
        re.search(r"\btemperature\s+scal\w*\b", guide_text, re.IGNORECASE)
        or (
            re.search(r"\btemperature\b", guide_text, re.IGNORECASE)
            and re.search(r"\b(?:logit|softmax|calibrat\w*|entropy)\b", guide_text, re.IGNORECASE)
        )
    )
    assert has_temp_scaling, (
        "Contract violation [F22]: Missing substantive explanation of temperature scaling."
    )

    # 3. TF-IDF + 18 dense/structural features
    assert re.search(r"\btf[\s-]*idf\b", guide_text, re.IGNORECASE) and re.search(
        r"\b(?:dense\s+feature\w*|18\s+(?:dense|structural|numeric|engineered)|"
        r"structural\s+feature\w*|char\w*[\s-]*(?:n[\s-]*gram|3[\s–-]4)|word\s*\(?\s*1[\s–-]2)\b",
        guide_text,
        re.IGNORECASE,
    ), "Contract violation [F22]: Missing substantive explanation of TF-IDF + 18 dense features."

    # 4. Zero-leakage train/val/eval splits
    assert (
        re.search(r"\b(?:zero[\s-]*leakage|data\s+leakage|no[\s-]*leakage|disjoint)\b", guide_text, re.IGNORECASE)
        and re.search(r"\btrain\w*\b", guide_text, re.IGNORECASE)
        and re.search(r"\b(?:eval\w*|benchmark|held[\s-]*out)\b", guide_text, re.IGNORECASE)
        and re.search(r"\b(?:jaccard|trigram|overlap|split\w*)\b", guide_text, re.IGNORECASE)
    ), "Contract violation [F22]: Missing substantive explanation of zero-leakage train/val/eval splits."

    # 5. Pareto frontiers
    assert (
        re.search(r"\bpareto\b", guide_text, re.IGNORECASE)
        and re.search(r"\b(?:frontier\w*|trade[\s-]*off\w*|sweep)\b", guide_text, re.IGNORECASE)
        and re.search(r"\b(?:cost|usd)\b", guide_text, re.IGNORECASE)
        and re.search(r"\b(?:latency|accuracy)\b", guide_text, re.IGNORECASE)
    ), "Contract violation [F22]: Missing substantive explanation of Pareto frontiers (cost/latency/accuracy)."

    # Depth guard: concepts must span >= 5 distinct prose lines (not a single buzzword bullet)
    matched_lines: set[int] = set()
    for pat in (
        r"\bcalibrat(?:ed|ion)\b",
        r"\btemperature\b",
        r"\btf[\s-]*idf\b",
        r"\b(?:zero[\s-]*leakage|data\s+leakage|no[\s-]*leakage|disjoint|jaccard)\b",
        r"\bpareto\b",
    ):
        matched_lines |= _matching_prose_line_numbers(prose_lines, pat)
    assert len(matched_lines) >= 5 and len(prose_text.strip()) >= 1_500, (
        f"Contract violation [F22]: ML concept explanations appear on only {len(matched_lines)} prose lines (< 5)."
    )


@pytest.mark.tier1
@pytest.mark.feature("F22")
def test_f22_learning_guide_explains_android_litert_telemetry_and_kmp_systems(
    repo_root: pathlib.Path,
) -> None:
    """F22: Guide explains LiteRT-LM quantization/memory, TTFT vs total latency, ADPF telemetry, captive portal, and KMP."""
    guide_path = require_path(
        repo_root / "docs" / "LEARNING_GUIDE.md",
        "F22",
        "docs/LEARNING_GUIDE.md",
    )
    guide_text = guide_path.read_text(encoding="utf-8")
    prose_lines = parse_markdown_fences(guide_text)["prose_lines"]

    # 1. LiteRT-LM on-device constraints & quantization
    assert (
        re.search(r"\blitert[\s-]*lm\b|\blitert\b", guide_text, re.IGNORECASE)
        and re.search(
            r"\b(?:quantiz\w*|int4|int8|fp16|ram|memory|npu|gpu|cpu|filesdir|assets|on[\s-]*device)\b",
            guide_text,
            re.IGNORECASE,
        )
        and re.search(
            r"\b(?:quantiz\w*|int4|int8|memory|ram|filesdir|apk\s+size|assets)\b",
            guide_text,
            re.IGNORECASE,
        )
    ), "Contract violation [F22]: Missing explanation of LiteRT-LM on-device quantization/memory constraints."

    # 2. TTFT vs total latency
    assert re.search(r"\b(?:ttft|time[\s-]*to[\s-]*first[\s-]*token)\b", guide_text, re.IGNORECASE) and re.search(
        r"\b(?:total\s+latency|p95|p50|decode|tok/s|tokens?\s+per\s+second|prefill)\b",
        guide_text,
        re.IGNORECASE,
    ), "Contract violation [F22]: Missing explanation of TTFT vs total latency."

    # 3. ADPF thermal headroom & device telemetry
    assert (
        re.search(r"\b(?:adpf|thermal\s+headroom|getthermalheadroom)\b", guide_text, re.IGNORECASE)
        and re.search(r"\b(?:powermanager|thermal)\b", guide_text, re.IGNORECASE)
        and re.search(
            r"\b(?:throttl\w*|headroom|10\s*s|10,?000|battery|memory)\b",
            guide_text,
            re.IGNORECASE,
        )
    ), "Contract violation [F22]: Missing explanation of ADPF thermal headroom & Android device telemetry."

    # 4. ConnectivityManager captive portal / network validation
    assert re.search(
        r"\b(?:connectivitymanager|captive[\s-]*portal|net_capability_validated)\b",
        guide_text,
        re.IGNORECASE,
    ) and re.search(
        r"\b(?:offline|validated|metered|network|internet)\b",
        guide_text,
        re.IGNORECASE,
    ), "Contract violation [F22]: Missing explanation of ConnectivityManager captive-portal / network validation."

    # 5. Pure Kotlin KMP-ready :router-core
    assert re.search(r":router-core\b|\brouter-core\b", guide_text, re.IGNORECASE) and re.search(
        r"\b(?:kmp|kotlin\s+multiplatform|pure\s+kotlin|zero\s+android|platform[\s-]*agnostic|parity|1e-6)\b",
        guide_text,
        re.IGNORECASE,
    ), "Contract violation [F22]: Missing explanation of KMP-ready pure Kotlin :router-core."

    matched_lines: set[int] = set()
    for pat in (
        r"\blitert[\s-]*lm\b|\blitert\b",
        r"\b(?:ttft|time[\s-]*to[\s-]*first[\s-]*token)\b",
        r"\b(?:adpf|thermal\s+headroom|getthermalheadroom)\b",
        r"\b(?:connectivitymanager|captive[\s-]*portal|net_capability_validated)\b",
        r":router-core\b|\brouter-core\b",
    ):
        matched_lines |= _matching_prose_line_numbers(prose_lines, pat)
    assert len(matched_lines) >= 5, (
        f"Contract violation [F22]: Android systems concepts span only {len(matched_lines)} prose lines (< 5)."
    )


@pytest.mark.tier1
@pytest.mark.feature("F22")
def test_f22_learning_guide_explains_cloud_sse_ssrf_citations_and_privacy_routing(
    repo_root: pathlib.Path,
) -> None:
    """F22: Guide explains FastAPI SSE streaming, SSRF-safe fetching, citation verification, and all 3 privacy modes."""
    guide_path = require_path(
        repo_root / "docs" / "LEARNING_GUIDE.md",
        "F22",
        "docs/LEARNING_GUIDE.md",
    )
    guide_text = guide_path.read_text(encoding="utf-8")
    prose_lines = parse_markdown_fences(guide_text)["prose_lines"]

    # 1. FastAPI SSE streaming
    assert (
        re.search(r"\bfastapi\b", guide_text, re.IGNORECASE)
        and re.search(r"\b(?:sse|server[\s-]*sent\s+events?|text/event-stream)\b", guide_text, re.IGNORECASE)
        and re.search(r"(?:/v1/research/stream|\bdelta\b|\bstream\w*\b)", guide_text, re.IGNORECASE)
    ), "Contract violation [F22]: Missing substantive explanation of FastAPI SSE streaming."

    # 2. SSRF-safe fetching
    assert re.search(r"\bssrf\b", guide_text, re.IGNORECASE) and re.search(
        r"(?:169\.254|\bmetadata\b|\bloopback\b|\bprivate\b|\brfc\s*1918\b|\bredirect\w*\b|\bdns\b|\bfetch\w*\b)",
        guide_text,
        re.IGNORECASE,
    ), "Contract violation [F22]: Missing substantive explanation of SSRF-safe web fetching."

    # 3. Citation verification
    assert re.search(r"\bcitation\w*\b", guide_text, re.IGNORECASE) and re.search(
        r"(?:\bverif\w*\b|\bhallucinat\w*\b|\bstrip\w*\b|\[n\]|\bground\w*\b|\bsource\w*\b)",
        guide_text,
        re.IGNORECASE,
    ), "Contract violation [F22]: Missing substantive explanation of citation verification."

    # 4. On-device PII & ALL 3 exact privacy routing modes
    assert re.search(r"\bpii\b", guide_text, re.IGNORECASE) and re.search(
        r"\b(?:redact\w*|sanitiz\w*|luhn|checksum|on[\s-]*device)\b",
        guide_text,
        re.IGNORECASE,
    ), "Contract violation [F22]: Missing explanation of on-device PII detection/redaction."

    for mode_name in ("strict_local", "redact_then_cloud", "allow_cloud"):
        assert re.search(rf"\b{mode_name}\b", guide_text, re.IGNORECASE), (
            f"Contract violation [F22]: docs/LEARNING_GUIDE.md must document privacy mode `{mode_name}`."
        )

    # Depth guard: concepts must span >= 4 distinct prose lines outside code fences
    matched_lines: set[int] = set()
    for pat in (
        r"\b(?:fastapi|sse|server[\s-]*sent\s+events?|text/event-stream)\b|/v1/research/stream",
        r"\bssrf\b",
        r"\bcitation\w*\b",
        r"\bpii\b",
        r"\b(?:strict_local|redact_then_cloud|allow_cloud)\b",
    ):
        matched_lines |= _matching_prose_line_numbers(prose_lines, pat)
    assert len(matched_lines) >= 4, (
        f"Contract violation [F22]: Cloud SSE/SSRF/citation/privacy explanations span only "
        f"{len(matched_lines)} prose lines outside code fences (< 4)."
    )


@pytest.mark.tier1
@pytest.mark.feature("F22")
def test_f22_learning_guide_maps_concepts_to_repo_files_and_interview_talking_points(
    repo_root: pathlib.Path,
) -> None:
    """F22: Guide maps all 5 repo subsystems (>= 10 file refs) and provides Android-to-AI interview talking points."""
    guide_path = require_path(
        repo_root / "docs" / "LEARNING_GUIDE.md",
        "F22",
        "docs/LEARNING_GUIDE.md",
    )
    guide_text = guide_path.read_text(encoding="utf-8")

    # 1. All 5 major repo subsystems mapped
    for area in ("shared/", "router_core/", "backend/", "evals/", "android/"):
        assert re.search(rf"\b{re.escape(area)}", guide_text), (
            f"Contract violation [F22]: docs/LEARNING_GUIDE.md must map concepts to `{area}`."
        )

    # 2. Substantive file-level references (>= 10 distinct canonical repo file paths)
    repo_resolved = repo_root.resolve()
    distinct_file_refs: set[str] = set()
    for _, rel_path in extract_concrete_repo_paths(guide_text):
        norm_rel = pathlib.PurePosixPath(rel_path.rstrip("/")).as_posix()
        low = norm_rel.lower()
        if low.endswith(_CODE_FILE_SUFFIXES) or low in ("makefile", "license"):
            distinct_file_refs.add(norm_rel)
    for lk in extract_markdown_links(guide_text):
        if lk["kind"] == "relative" and lk["clean_target"]:
            resolved = (guide_path.parent / lk["clean_target"]).resolve()
            if resolved.is_relative_to(repo_resolved):
                canonical = resolved.relative_to(repo_resolved).as_posix()
                low = canonical.lower()
                if low.endswith(_CODE_FILE_SUFFIXES) or pathlib.PurePosixPath(canonical).name in (
                    "Makefile",
                    "LICENSE",
                ):
                    distinct_file_refs.add(canonical)
    assert len(distinct_file_refs) >= 10, (
        f"Contract violation [F22]: docs/LEARNING_GUIDE.md must map concepts to >= 10 distinct repo files; "
        f"found only {len(distinct_file_refs)}: {sorted(distinct_file_refs)}"
    )

    # 3. Interview talking points & Android-to-AI career framing
    assert re.search(
        r"\b(?:interview\w*|talking\s+point\w*|system\s+design\s+question\w*|"
        r"how\s+to\s+explain|recruiter\w*|hiring\s+manager\w*)\b",
        guide_text,
        re.IGNORECASE,
    ), "Contract violation [F22]: docs/LEARNING_GUIDE.md must include interview talking points."
    assert re.search(r"\bandroid\s+(?:dev\w*|engineer\w*)\b", guide_text, re.IGNORECASE) and re.search(
        r"\b(?:applied\s+ai|ai\s+systems|ml\s+infra|edge\s+ai|ai\s+engineer\w*|mobile\s+ai)\b",
        guide_text,
        re.IGNORECASE,
    ), "Contract violation [F22]: docs/LEARNING_GUIDE.md must frame the Android-to-AI engineering bridge."

    # 4. Verify substantive talking-point items (>= 3 bullets/numbered items or Q&A subsections)
    heading_info = extract_markdown_headings(guide_text)
    raw_lines = guide_text.splitlines()
    interview_heading_rx = re.compile(
        r"interview|talking\s+point|career|q&a|deep\s+dive|framing", re.IGNORECASE
    )
    talking_point_items = 0
    for idx, heading in enumerate(heading_info["headings"]):
        if not interview_heading_rx.search(heading["title"]):
            continue
        start_ln = heading["lineno"]
        end_ln = len(raw_lines) + 1
        for next_h in heading_info["headings"][idx + 1 :]:
            if next_h["level"] <= heading["level"]:
                end_ln = next_h["lineno"]
                break
        for ln in raw_lines[start_ln : end_ln - 1]:
            stripped = ln.strip()
            if re.match(r"^(?:[-*+]\s+|\d+[.)]\s+|#{3,6}\s+|\*\*Q|\*\*Prompt|\*\*Question)", stripped):
                talking_point_items += 1

    if talking_point_items < 3:
        # Fallback: count interview/talking-point bullets anywhere in prose
        prose_lines = parse_markdown_fences(guide_text)["prose_lines"]
        for _, line in prose_lines:
            stripped = line.strip()
            if re.match(r"^(?:[-*+]\s+|\d+[.)]\s+)", stripped) and re.search(
                r"\b(?:interview\w*|talking\s+point\w*|trade[\s-]*off\w*|why\s+we|recruiter|explain)\b",
                stripped,
                re.IGNORECASE,
            ):
                talking_point_items += 1

    assert talking_point_items >= 3, (
        f"Contract violation [F22]: Expected >= 3 substantive interview talking-point items/subsections, "
        f"found {talking_point_items}."
    )
