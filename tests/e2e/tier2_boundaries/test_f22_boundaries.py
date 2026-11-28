"""Tier 2 Boundary & Corner-Case Tests — Feature F22 (Android-to-AI Systems Learning Guide).

Verifies link integrity, concrete code-path existence, zero placeholder markers, balanced
Markdown fences, zero empty headings/sections, honest provenance framing, README link hygiene,
and complete 6-hop end-to-end walkthrough + internal anchor validity.
"""

from __future__ import annotations

import pathlib
import re

import pytest

from tests.e2e.harness import (
    extract_concrete_repo_paths,
    extract_markdown_headings,
    extract_markdown_links,
    is_gitignored_or_build_generated_path,
    parse_markdown_fences,
    require_path,
    strip_markdown_code,
)

_PLACEHOLDER_CI_RX = re.compile(
    r"\b(?:TODO|TBD|FIXME)\b|lorem\s+ipsum|coming\s+soon|\[\s*placeholder\s*\]|"
    r"\[\s*insert\b|<\s*fill\s+in\b",
    re.IGNORECASE,
)
_PLACEHOLDER_XXX_RX = re.compile(r"(?<!-)\bXXX\b(?!-XX)")


@pytest.mark.tier2
@pytest.mark.feature("F22")
def test_f22_boundary_all_relative_markdown_links_resolve_to_existing_repo_files(
    repo_root: pathlib.Path,
) -> None:
    """F22 boundary: Zero absolute local links and 100% of relative Markdown links resolve inside repo."""
    guide_path = require_path(
        repo_root / "docs" / "LEARNING_GUIDE.md",
        "F22",
        "docs/LEARNING_GUIDE.md",
    )
    guide_text = guide_path.read_text(encoding="utf-8")
    links = extract_markdown_links(guide_text)

    abs_local = [lk for lk in links if lk["kind"] == "absolute_local"]
    assert not abs_local, (
        f"Contract violation [F22]: docs/LEARNING_GUIDE.md contains non-portable absolute local links: "
        f"{[(lk['lineno'], lk['raw_target']) for lk in abs_local]}"
    )

    rel_links = [lk for lk in links if lk["kind"] == "relative"]
    assert len(rel_links) >= 1, (
        "Contract violation [F22]: docs/LEARNING_GUIDE.md must include >= 1 navigable relative Markdown link."
    )

    repo_resolved = repo_root.resolve()
    broken_links: list[str] = []
    heading_cache: dict[pathlib.Path, set[str]] = {}

    for lk in rel_links:
        clean_target = lk["clean_target"]
        if not clean_target:
            broken_links.append(f"L{lk['lineno']}: empty relative target `{lk['raw_target']}`")
            continue
        resolved = (guide_path.parent / clean_target).resolve()
        if not resolved.is_relative_to(repo_resolved):
            broken_links.append(
                f"L{lk['lineno']}: relative link `{lk['raw_target']}` escapes repository root"
            )
            continue
        if not resolved.exists():
            broken_links.append(
                f"L{lk['lineno']}: broken relative link `{lk['raw_target']}` -> {resolved}"
            )
            continue
        frag = lk["fragment"]
        if frag and resolved.is_file() and resolved.suffix.lower() == ".md":
            if resolved not in heading_cache:
                heading_cache[resolved] = extract_markdown_headings(
                    resolved.read_text(encoding="utf-8")
                )["all_anchors"]
            if frag.lower() not in heading_cache[resolved]:
                broken_links.append(
                    f"L{lk['lineno']}: broken cross-doc anchor `#{frag}` in `{lk['raw_target']}`"
                )

    assert not broken_links, (
        "Contract violation [F22]: Broken relative Markdown links in docs/LEARNING_GUIDE.md:\n"
        + "\n".join(broken_links)
    )


@pytest.mark.tier2
@pytest.mark.feature("F22")
def test_f22_boundary_referenced_code_paths_exist_and_zero_placeholder_markers(
    repo_root: pathlib.Path,
) -> None:
    """F22 boundary: Every concrete backticked repo path exists on disk and zero TODO/TBD placeholders appear."""
    guide_path = require_path(
        repo_root / "docs" / "LEARNING_GUIDE.md",
        "F22",
        "docs/LEARNING_GUIDE.md",
    )
    guide_text = guide_path.read_text(encoding="utf-8")
    prose_no_code = strip_markdown_code(guide_text)

    concrete_paths = extract_concrete_repo_paths(guide_text)
    distinct_file_paths = {
        rel_path
        for _, rel_path in concrete_paths
        if not is_gitignored_or_build_generated_path(rel_path)
        and not rel_path.endswith("/")
        and (
            "." in pathlib.Path(rel_path).name
            or pathlib.Path(rel_path).name in ("Makefile", "LICENSE")
        )
    }
    assert len(distinct_file_paths) >= 5, (
        f"Contract violation [F22]: Expected >= 5 concrete inline-code file paths in docs/LEARNING_GUIDE.md, "
        f"found {len(distinct_file_paths)}: {sorted(distinct_file_paths)}"
    )

    repo_resolved = repo_root.resolve()
    missing_paths: list[str] = []
    for lineno, rel_path in concrete_paths:
        if is_gitignored_or_build_generated_path(rel_path):
            continue
        target = (repo_root / rel_path.rstrip("/")).resolve()
        if not target.is_relative_to(repo_resolved):
            missing_paths.append(f"L{lineno}: `{rel_path}` escapes repo root")
        elif not target.exists():
            missing_paths.append(f"L{lineno}: `{rel_path}` does not exist on disk")

    assert not missing_paths, (
        "Contract violation [F22]: Concrete repo paths referenced in docs/LEARNING_GUIDE.md do not exist:\n"
        + "\n".join(missing_paths)
    )

    placeholder_hits = [m.group(0) for m in _PLACEHOLDER_CI_RX.finditer(guide_text)]
    placeholder_hits_xxx = [m.group(0) for m in _PLACEHOLDER_XXX_RX.finditer(prose_no_code)]
    assert not placeholder_hits and not placeholder_hits_xxx, (
        f"Contract violation [F22]: Placeholder/stub markers found in docs/LEARNING_GUIDE.md: "
        f"{sorted(set(placeholder_hits + placeholder_hits_xxx))}"
    )


@pytest.mark.tier2
@pytest.mark.feature("F22")
def test_f22_boundary_balanced_code_fences_and_honest_provenance_framing(
    repo_root: pathlib.Path,
) -> None:
    """F22 boundary: Balanced Markdown fences, zero empty headings/sections, and honest benchmark provenance."""
    guide_path = require_path(
        repo_root / "docs" / "LEARNING_GUIDE.md",
        "F22",
        "docs/LEARNING_GUIDE.md",
    )
    guide_text = guide_path.read_text(encoding="utf-8")

    fence_info = parse_markdown_fences(guide_text)
    assert fence_info["balanced"] is True, (
        f"Contract violation [F22]: Unclosed Markdown code fence in docs/LEARNING_GUIDE.md "
        f"opened at line {fence_info['unclosed_line']}."
    )

    heading_info = extract_markdown_headings(guide_text)
    assert not heading_info["empty_headings"], (
        f"Contract violation [F22]: Bare empty ATX headings in docs/LEARNING_GUIDE.md at lines "
        f"{heading_info['empty_headings']}."
    )
    assert not heading_info["empty_sections"], (
        f"Contract violation [F22]: Empty Markdown sections in docs/LEARNING_GUIDE.md: "
        f"{[(h['lineno'], h['title']) for h in heading_info['empty_sections']]}"
    )

    provenance_tiers = {
        "measured": bool(re.search(r"\[MEASURED\]|\bmeasured\b", guide_text, re.IGNORECASE)),
        "modeled_from_profile": bool(
            re.search(
                r"\[MODELED FROM PROFILE\]|\bmodeled\s+from\s+profile\b|"
                r"\bhardware_profiles\.json\b|\bprofile[\s-]*modeled\b",
                guide_text,
                re.IGNORECASE,
            )
        ),
        "live_measured": bool(
            re.search(
                r"\[LIVE_MEASURED\]|\blive_measured\b|\bON_DEVICE_VERIFICATION\.md\b|"
                r"\bphysical\s+(?:android\s+)?device\b",
                guide_text,
                re.IGNORECASE,
            )
        ),
    }
    matched_tier_count = sum(1 for matched in provenance_tiers.values() if matched)
    assert matched_tier_count >= 2, (
        f"Contract violation [F22]: docs/LEARNING_GUIDE.md must distinguish >= 2 benchmark provenance tiers "
        f"(measured vs profile-modeled vs live-measured); matched={provenance_tiers}."
    )
    assert re.search(
        r"\[MEASURED\]|\[MODELED FROM PROFILE\]|\[LIVE_MEASURED\]|"
        r"\bprovenance\b|\b(?:zero|no|never)\s+fabricat\w*\b|\bnot\s+faked\b",
        guide_text,
        re.IGNORECASE,
    ), "Contract violation [F22]: docs/LEARNING_GUIDE.md must include explicit benchmark provenance honesty framing."


@pytest.mark.tier2
@pytest.mark.feature("F22")
def test_f22_boundary_readme_learning_guide_link_is_valid_relative_markdown_link(
    repo_root: pathlib.Path,
) -> None:
    """F22 boundary: README.md links to docs/LEARNING_GUIDE.md via a valid relative Markdown link (non-image)."""
    readme_path = require_path(repo_root / "README.md", "F22", "root README.md")
    guide_path = require_path(
        repo_root / "docs" / "LEARNING_GUIDE.md",
        "F22",
        "docs/LEARNING_GUIDE.md",
    )

    readme_text = readme_path.read_text(encoding="utf-8")
    links = extract_markdown_links(readme_text)

    bad_abs = [
        lk
        for lk in links
        if lk["kind"] == "absolute_local" and "learning_guide" in lk["raw_target"].lower()
    ]
    assert not bad_abs, (
        f"Contract violation [F22]: README.md links to LEARNING_GUIDE.md via absolute local path: {bad_abs}"
    )

    guide_resolved = guide_path.resolve()
    matching = [
        lk
        for lk in links
        if lk["kind"] == "relative"
        and not lk["is_image"]
        and lk["clean_target"]
        and (readme_path.parent / lk["clean_target"]).resolve() == guide_resolved
    ]
    assert len(matching) >= 1, (
        "Contract violation [F22]: README.md must contain a valid relative Markdown link "
        "resolving directly to docs/LEARNING_GUIDE.md (bare text or broken path is insufficient)."
    )

    guide_anchors = extract_markdown_headings(guide_path.read_text(encoding="utf-8"))["all_anchors"]
    for lk in matching:
        assert len(lk["label"].strip()) >= 3, (
            f"Contract violation [F22]: README.md link to docs/LEARNING_GUIDE.md has empty/tiny label: {lk!r}"
        )
        if lk["fragment"]:
            assert lk["fragment"].lower() in guide_anchors, (
                f"Contract violation [F22]: README.md link fragment `#{lk['fragment']}` "
                f"not found in docs/LEARNING_GUIDE.md headings."
            )


@pytest.mark.tier2
@pytest.mark.feature("F22")
def test_f22_boundary_end_to_end_data_flow_walkthrough_covers_all_architectural_hops(
    repo_root: pathlib.Path,
) -> None:
    """F22 boundary: Data-flow walkthrough spans all 6 PROJECT.md § 1 hops and has zero broken #anchors."""
    guide_path = require_path(
        repo_root / "docs" / "LEARNING_GUIDE.md",
        "F22",
        "docs/LEARNING_GUIDE.md",
    )
    guide_text = guide_path.read_text(encoding="utf-8")

    # 1. Verify all 6 architectural hops from PROJECT.md § 1
    hop_checks = {
        "hop1_compose_app": bool(
            re.search(
                r"(?::app\b|\bcompose\b|\bhybridqueryorchestrator\b|\brouting\s+badge\b|\bchat\s+ui\b)",
                guide_text,
                re.IGNORECASE,
            )
        ),
        "hop2_android_telemetry": bool(
            re.search(
                r"(?::telemetry\b|\bbatterymanager\b|\bpowermanager\b|\bconnectivitymanager\b|\bdevicecontext\b)",
                guide_text,
                re.IGNORECASE,
            )
        ),
        "hop3_router_core_ml_pii_policy": bool(
            re.search(r"(?::router-core\b|\brouter_core\b)", guide_text, re.IGNORECASE)
            and re.search(
                r"\b(?:mlrouterclassifier|classifier|pii|routingpolicyengine|policy|cascade)\b",
                guide_text,
                re.IGNORECASE,
            )
        ),
        "hop4_ondevice_litert_lm": bool(
            re.search(
                r"(?::ondevice-llm\b|\blitertlmengine\b|\blitert[\s-]*lm\b|\.litertlm\b)",
                guide_text,
                re.IGNORECASE,
            )
        ),
        "hop5_cloud_fastapi_sse_agent": bool(
            re.search(
                r"(?:/v1/research(?:/stream)?|\bresearch_backend\b|\bfastapi\b)",
                guide_text,
                re.IGNORECASE,
            )
            and re.search(r"\b(?:sse|stream\w*|citation\w*|ssrf|search)\b", guide_text, re.IGNORECASE)
        ),
        "hop6_evals_benchmark_pareto": bool(
            re.search(
                r"(?:\bevals/|\brouter_evals\b|\bbenchmark_prompts\.jsonl\b|\bpareto\b)",
                guide_text,
                re.IGNORECASE,
            )
        ),
    }
    missing_hops = [name for name, ok in hop_checks.items() if not ok]
    assert not missing_hops, (
        f"Contract violation [F22]: docs/LEARNING_GUIDE.md data-flow walkthrough misses architectural hops: "
        f"{missing_hops}"
    )

    # 2. Explicit flow/walkthrough connectivity
    has_flow_connectivity = bool(
        re.search(r"(?:->|→|▼|flowchart|sequenceDiagram|┌─)", guide_text)
        or re.search(
            r"\b(?:data\s+flow|request\s+lifecycle|end[\s-]*to[\s-]*end|walkthrough|step\s+1)\b",
            guide_text,
            re.IGNORECASE,
        )
    )
    assert has_flow_connectivity, (
        "Contract violation [F22]: docs/LEARNING_GUIDE.md must present a connected data-flow diagram or "
        "step-by-step request lifecycle walkthrough."
    )

    # 3. Zero broken internal #anchor links
    heading_info = extract_markdown_headings(guide_text)
    valid_anchors = heading_info["all_anchors"]
    anchor_links = [lk for lk in extract_markdown_links(guide_text) if lk["kind"] == "anchor"]
    broken_anchors = [
        f"L{lk['lineno']}: `{lk['raw_target']}`"
        for lk in anchor_links
        if (lk["fragment"] or "").lower() not in valid_anchors
    ]
    assert not broken_anchors, (
        f"Contract violation [F22]: Broken internal #anchor links in docs/LEARNING_GUIDE.md: "
        f"{broken_anchors} (valid anchors={sorted(valid_anchors)})"
    )
