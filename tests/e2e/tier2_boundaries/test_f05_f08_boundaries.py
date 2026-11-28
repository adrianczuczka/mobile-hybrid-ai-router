"""Tier 2 Boundary & Corner-Case Tests: F5 through F8.

21 opaque-box boundary/edge/error/security tests:
- F5: 5 tests
- F6: 5 tests
- F7: 6 tests
- F8: 5 tests
"""

from __future__ import annotations

import copy
import json
import math
import pathlib
import re
import shutil
from typing import Any, Callable

import pytest

from tests.e2e.harness import (
    PRIVACY_MODES,
    ROUTER_CLASSES,
    AndroidSourceContractInspector,
    GradleRunner,
    HttpSseClient,
    KotlinRouterRunner,
    LiveBackendProcess,
    RouterCoreAdapter,
    assert_structured_error_envelope,
    extract_route_fields,
    load_json,
    load_jsonl,
    make_device_context,
    parse_junit_xml_dir,
    require_path,
    strip_kotlin_comments,
)


def _build_no_repeat_tokens_30_unique_10() -> str:
    """30 tokens using 10 distinct words with ZERO repeated 4-grams (ratio = 10/30 = 0.333 < 0.35)."""
    p1 = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa"]
    p2 = ["kappa", "theta", "zeta", "delta", "beta", "iota", "eta", "epsilon", "gamma", "alpha"]
    p3 = ["alpha", "gamma", "epsilon", "eta", "iota", "beta", "delta", "zeta", "theta", "kappa"]
    return " ".join(p1 + p2 + p3)


def _pad_local_transform_exact_chars(target_len: int) -> str:
    """Create a clean quoted local-transform prompt of exact trimmed character length."""
    prefix = 'Proofread and polish grammar for this short internal team status draft:\n"'
    filler = " Please update the sprint checklist and review the release notes before Friday afternoon."
    suffix = '"'
    body = prefix
    while len(body) + len(filler) + len(suffix) <= target_len:
        body += filler
    rem = target_len - len(body) - len(suffix)
    if rem > 0:
        body += (" " + "a" * (rem - 1)) if rem >= 2 else "a"
    text = (body + suffix).strip()
    assert len(text) == target_len
    return text


# =============================================================================
# Feature F5 Boundaries (5 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F5")
def test_f05_all_oov_gibberish_and_punctuation_prompt_produces_valid_calibrated_probs(
    router_adapter: RouterCoreAdapter,
) -> None:
    for prompt in ("xzqjvkmplw qzvxjmplk", "???!!!...---", "1234567890"):
        res = router_adapter.classify(prompt)
        probs = res["probabilities"]
        assert set(probs.keys()) == set(ROUTER_CLASSES)
        assert all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in probs.values()), (
            f"Invalid probabilities on OOV/punct prompt {prompt!r}: {probs}"
        )
        assert abs(sum(probs.values()) - 1.0) <= 1e-6
        assert 0.0 <= res["normalized_entropy"] <= 1.0
        assert 0.5 <= res["confidence"] <= 1.0


@pytest.mark.tier2
@pytest.mark.feature("F5")
def test_f05_nfkc_case_and_whitespace_normalization_invariance(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    a = (
        "Summarize this short engineering update into two bullets: "
        "Team finished unit tests early and deferred dark mode to next sprint."
    )
    a_upper = a.upper()
    a_fullwidth = "Ｓｕｍｍａｒｉｚｅ" + a[len("Summarize") :]
    a_trim = f"  \t {a} \t  "
    b_spaces = "  " + a_upper.replace(" ", "   ") + "  "

    assert len(a) == len(a_upper) == len(a_fullwidth)

    res_a = router_adapter.classify(a)
    res_upper = router_adapter.classify(a_upper)
    res_fw = router_adapter.classify(a_fullwidth)
    res_trim = router_adapter.classify(a_trim)

    for cls_name in ROUTER_CLASSES:
        assert abs(res_a["probabilities"][cls_name] - res_upper["probabilities"][cls_name]) <= 1e-6
        assert abs(res_a["probabilities"][cls_name] - res_fw["probabilities"][cls_name]) <= 1e-6
        assert abs(res_a["probabilities"][cls_name] - res_trim["probabilities"][cls_name]) <= 1e-6

    dec_a = router_adapter.route(
        a, privacy_mode="strict_local", device_context=healthy_device_context
    )
    dec_spaces = router_adapter.route(
        b_spaces, privacy_mode="strict_local", device_context=healthy_device_context
    )
    assert dec_a["target"] == "LOCAL" and dec_a["primary_reason"] == "LOCAL_TRANSFORM"
    assert dec_spaces["target"] == dec_a["target"] == "LOCAL"
    assert dec_spaces["primary_reason"] == "LOCAL_TRANSFORM"
    assert abs(res_a["p_cloud"] - dec_spaces["p_cloud"]) < 0.05


@pytest.mark.tier2
@pytest.mark.feature("F5")
def test_f05_dense_feature_monotonic_sensitivity_and_token_ratio_cap(
    router_adapter: RouterCoreAdapter,
) -> None:
    # Pair 1: Temporal recency
    p1_base = router_adapter.classify("Explain Android Gradle builds.")
    p1_fresh = router_adapter.classify(
        "Explain the latest Android Gradle release notes today in 2026."
    )
    assert p1_fresh["probabilities"]["CLOUD_FRESHNESS"] > p1_base["probabilities"]["CLOUD_FRESHNESS"]

    # Pair 2: Comparative + citation research
    p2_base = router_adapter.classify("Explain SQLite indexes.")
    p2_research = router_adapter.classify(
        "Compare SQLite vs DuckDB architecture trade-offs, evaluate benchmarks, and cite sources."
    )
    assert (
        p2_research["probabilities"]["CLOUD_COMPLEX_RESEARCH"]
        > p2_base["probabilities"]["CLOUD_COMPLEX_RESEARCH"]
    )

    # Pair 3: Token ratio cap (> 12,288 chars)
    long_15k = "Explain distributed consensus protocols. " * 390
    long_25k = "Explain distributed consensus protocols. " * 650
    for txt in (long_15k, long_25k):
        res = router_adapter.classify(txt)
        # Extreme 15k-26.6k synthetic stress inputs must stay bounded (strict <20 ms P95 SLA enforced on 150 prompts in F5).
        assert res["elapsed_ms"] < 200.0
        assert all(math.isfinite(v) for v in res["probabilities"].values())
        assert abs(sum(res["probabilities"].values()) - 1.0) <= 1e-6


@pytest.mark.tier2
@pytest.mark.feature("F5")
def test_f05_softmax_numerical_stability_on_extreme_repetitive_prompts(
    router_adapter: RouterCoreAdapter,
) -> None:
    extreme_prompts = [
        "latest breaking news 2026 today " * 300,
        "summarize rewrite translate proofread " * 300,
        "```python\n{}[]<>;=/\\\n```\n" * 150,
    ]
    for prompt in extreme_prompts:
        res = router_adapter.classify(prompt)
        probs = res["probabilities"]
        assert len(probs) == 4
        assert all(math.isfinite(p) and p >= 0.0 for p in probs.values())
        assert abs(sum(probs.values()) - 1.0) <= 1e-6
        assert 0.0 <= res["normalized_entropy"] <= 1.0


@pytest.mark.tier2
@pytest.mark.feature("F5")
def test_f05_probability_confidence_and_entropy_invariants_across_150_prompts(
    router_adapter: RouterCoreAdapter,
    evals_dir: pathlib.Path,
) -> None:
    bench_path = require_path(
        evals_dir / "datasets" / "benchmark_prompts.jsonl",
        "F5",
        "evals/datasets/benchmark_prompts.jsonl",
    )
    rows = load_jsonl(bench_path)
    assert len(rows) == 150
    for row in rows:
        prompt = str(row.get("prompt") or row.get("query") or row.get("text"))
        res = router_adapter.classify(prompt)
        probs = res["probabilities"]
        assert len(probs) == 4
        assert all(0.0 <= p <= 1.0 and math.isfinite(p) for p in probs.values())
        assert abs(sum(probs.values()) - 1.0) <= 1e-6
        expected_p_cloud = probs["CLOUD_FRESHNESS"] + probs["CLOUD_COMPLEX_RESEARCH"]
        assert abs(res["p_cloud"] - expected_p_cloud) <= 1e-6
        assert abs(res["confidence"] - max(expected_p_cloud, 1.0 - expected_p_cloud)) <= 1e-6
        expected_entropy = -sum(
            p * math.log(max(p, 1e-12)) for p in probs.values()
        ) / math.log(4.0)
        assert abs(res["normalized_entropy"] - expected_entropy) <= 1e-6


# =============================================================================
# Feature F6 Boundaries (5 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F6")
def test_f06_parity_on_unicode_nfkc_apostrophes_crlf_and_code_fences(
    router_adapter: RouterCoreAdapter,
    kotlin_router_runner: KotlinRouterRunner,
    healthy_device_context: dict[str, Any],
) -> None:
    prompts = [
        "Don't summarize what's in O'Reilly's 2026 guide — just list it.",
        "Line 1.\r\n- item 1\r\n- item 2\r\n\t\r\n",
        "Ｒｅｗｒｉｔｅ café naïve résumé",
        "```kotlin\nfun f(x: Int): Int = if (x > 0) x else -x\n```",
        "Why?? Is https://example.com/a?b=1&c=2 updated in 2026?",
    ]
    batch = [
        {
            "prompt": p,
            "query": p,
            "privacy_mode": "strict_local",
            "device_context": healthy_device_context,
            "enable_cascade": True,
        }
        for p in prompts
    ]
    kt_results = kotlin_router_runner.run_batch(batch)
    for p, kt in zip(prompts, kt_results):
        py = router_adapter.route(
            p, privacy_mode="strict_local", device_context=healthy_device_context
        )
        assert py["target"] == kt["target"]
        assert py["primary_reason"] == kt["primary_reason"]
        if py["estimated_tokens"] is not None and kt["estimated_tokens"] is not None:
            assert abs(py["estimated_tokens"] - kt["estimated_tokens"]) <= 1e-6
        for cls_name in ROUTER_CLASSES:
            assert abs(py["probabilities"][cls_name] - kt["probabilities"][cls_name]) <= 1e-6


@pytest.mark.tier2
@pytest.mark.feature("F6")
def test_f06_parity_on_overlapping_pii_valid_and_invalid_checksums_all_modes(
    router_adapter: RouterCoreAdapter,
    kotlin_router_runner: KotlinRouterRunner,
    healthy_device_context: dict[str, Any],
) -> None:
    prompt = (
        "Email a@b.com and a@b.com, card 4532015112830366, bad card 4532-0151-1283-0367, "
        "IBAN DE89370400440532013000, ts 2026-11-28T14:37:07Z"
    )
    for mode in PRIVACY_MODES:
        py = router_adapter.route(
            prompt, privacy_mode=mode, device_context=healthy_device_context
        )
        kt = kotlin_router_runner.run_single(
            prompt, privacy_mode=mode, device_context=healthy_device_context
        )
        assert py["target"] == kt["target"], f"mode={mode} target mismatch"
        assert py["primary_reason"] == kt["primary_reason"], f"mode={mode} reason mismatch"
        assert py["pii_detected"] is kt["pii_detected"]
        assert set(py["pii_categories"]) == set(kt["pii_categories"])
        if py["redacted_prompt"] is not None and kt["redacted_prompt"] is not None:
            assert py["redacted_prompt"] == kt["redacted_prompt"]
        for cls_name in ROUTER_CLASSES:
            assert abs(py["probabilities"][cls_name] - kt["probabilities"][cls_name]) <= 1e-6


@pytest.mark.tier2
@pytest.mark.feature("F6")
def test_f06_parity_across_exact_policy_numeric_boundaries(
    router_adapter: RouterCoreAdapter,
    kotlin_router_runner: KotlinRouterRunner,
) -> None:
    local_prompt, _ = router_adapter.find_prompt_in_p_cloud_band(0.0, 0.24)
    prompt_1028 = _pad_local_transform_exact_chars(1028)
    prompt_3072 = _pad_local_transform_exact_chars(3072)
    prompt_3076 = _pad_local_transform_exact_chars(3076)
    p_poor_net, _ = router_adapter.find_prompt_in_p_cloud_band(
        0.625, 0.765, max_freshness=0.64
    )

    pairs = [
        (local_prompt, make_device_context(avail_mem_mb=511)),
        (local_prompt, make_device_context(avail_mem_mb=512)),
        (prompt_1028, make_device_context(battery_level_pct=15, is_charging=False)),
        (prompt_1028, make_device_context(battery_level_pct=16, is_charging=False)),
        (p_poor_net, make_device_context(downstream_kbps=250)),
        (p_poor_net, make_device_context(downstream_kbps=251)),
        (prompt_3072, make_device_context()),
        (prompt_3076, make_device_context()),
        (local_prompt, make_device_context(thermal_status="MODERATE", thermal_effective_status="MODERATE")),
        (local_prompt, make_device_context(thermal_status="SEVERE", thermal_effective_status="SEVERE")),
    ]
    batch = [
        {
            "prompt": p,
            "query": p,
            "privacy_mode": "strict_local",
            "device_context": dc,
            "enable_cascade": True,
        }
        for p, dc in pairs
    ]
    kt_results = kotlin_router_runner.run_batch(batch)
    for idx, ((p, dc), kt) in enumerate(zip(pairs, kt_results)):
        py = router_adapter.route(p, privacy_mode="strict_local", device_context=dc)
        assert py["target"] == kt["target"], f"Boundary #{idx} target mismatch"
        assert py["primary_reason"] == kt["primary_reason"], f"Boundary #{idx} reason mismatch"
        for cls_name in ROUTER_CLASSES:
            assert abs(py["probabilities"][cls_name] - kt["probabilities"][cls_name]) <= 1e-6


@pytest.mark.tier2
@pytest.mark.feature("F6")
def test_f06_parity_on_cascade_evaluator_score_boundaries(
    router_adapter: RouterCoreAdapter,
    kotlin_router_runner: KotlinRouterRunner,
    healthy_device_context: dict[str, Any],
) -> None:
    prompt = "Explain how DNS caching works."
    tok30_10 = _build_no_repeat_tokens_30_unique_10()
    tok30_11 = " ".join(tok30_10.split()[:-1] + ["lambda"])
    cases = [
        ("DNS caching stores recent domain-to-IP lookups locally using TTL headers to speed up resolution.", None),
        ("It caches..", None),  # 11 chars
        ("DNS caches!.", None),  # 12 chars
        ("DNS caching stores recent domain-to-IP lookups locally using TTL headers to speed up resolution.", -1.51),
        (tok30_10, None),
        (tok30_11, None),
    ]
    for output, logprob in cases:
        py = router_adapter.evaluate_cascade(
            prompt,
            output,
            mean_token_logprob=logprob,
            privacy_mode="strict_local",
            device_context=healthy_device_context,
            is_classification=False,
        )
        kt_row = kotlin_router_runner.run_single(
            prompt,
            privacy_mode="strict_local",
            device_context=healthy_device_context,
            local_output=output,
            mean_token_logprob=logprob,
            is_classification=False,
        )
        assert "cascade" in kt_row, f"Kotlin RouterCliMain response missing cascade output: {kt_row}"
        kt_casc = kt_row["cascade"]
        assert kt_casc["should_escalate"] is py["should_escalate"]
        assert abs(kt_casc["cascade_score"] - py["cascade_score"]) <= 1e-6


@pytest.mark.tier2
@pytest.mark.feature("F6")
def test_f06_parity_on_cascade_toggle_tri_zone_and_precedence_conflicts(
    router_adapter: RouterCoreAdapter,
    kotlin_router_runner: KotlinRouterRunner,
    healthy_device_context: dict[str, Any],
) -> None:
    """Verify exact Python <-> Kotlin parity across enable_cascade=True vs False on both halves
    of the tri-zone AND across L2/L3/L4 precedence conflicts under all 3 privacy modes."""
    p_low_border, _ = router_adapter.find_prompt_in_p_cloud_band(0.385, 0.495)
    p_high_border, _ = router_adapter.find_prompt_in_p_cloud_band(0.505, 0.615)

    pii_urgent = "Check account SSN 123-45-6789 urgently."
    pii_cloud = "Compare latest 2026 cloud pricing rates with citations for alice@example.com."
    pii_local = (
        "Summarize this short meeting note into two bullets for alice@example.com: "
        "Team finished unit tests early and deferred dark mode to next sprint."
    )

    offline_severe_unloaded = make_device_context(
        is_connected=False,
        is_validated=False,
        transport="NONE",
        downstream_kbps=0,
        thermal_status="SEVERE",
        thermal_effective_status="SEVERE",
        local_is_loaded=False,
    )
    captive_severe_loaded = make_device_context(
        is_connected=True,
        is_validated=False,
        transport="WIFI",
        downstream_kbps=15000,
        thermal_status="SEVERE",
        thermal_effective_status="SEVERE",
        local_is_loaded=True,
    )
    offline_unloaded = make_device_context(
        is_connected=False,
        is_validated=False,
        transport="NONE",
        downstream_kbps=0,
        local_is_loaded=False,
    )
    severe_loaded = make_device_context(
        thermal_status="SEVERE",
        thermal_effective_status="SEVERE",
        local_is_loaded=True,
    )
    unloaded_healthy = make_device_context(local_is_loaded=False)

    matrix: list[tuple[str, str, dict[str, Any], bool]] = [
        (p_low_border, "strict_local", healthy_device_context, True),
        (p_low_border, "strict_local", healthy_device_context, False),
        (p_high_border, "strict_local", healthy_device_context, True),
        (p_high_border, "strict_local", healthy_device_context, False),
        (pii_urgent, "strict_local", offline_severe_unloaded, True),
        (pii_urgent, "strict_local", captive_severe_loaded, True),
        (pii_cloud, "redact_then_cloud", captive_severe_loaded, True),
        (pii_cloud, "allow_cloud", offline_unloaded, True),
        (pii_local, "redact_then_cloud", severe_loaded, True),
        (pii_local, "allow_cloud", unloaded_healthy, True),
    ]
    batch = [
        {
            "id": f"f06_conflict_{i}",
            "prompt": p,
            "query": p,
            "privacy_mode": mode,
            "device_context": dc,
            "enable_cascade": casc,
        }
        for i, (p, mode, dc, casc) in enumerate(matrix)
    ]
    kt_results = kotlin_router_runner.run_batch(batch)
    assert len(kt_results) == len(matrix)

    for idx, ((prompt, mode, dc, casc), kt) in enumerate(zip(matrix, kt_results)):
        py = router_adapter.route(
            prompt, privacy_mode=mode, device_context=dc, enable_cascade=casc
        )
        assert py["target"] == kt["target"], (
            f"Conflict #{idx} target mismatch: py={py['target']} kt={kt['target']}"
        )
        assert py["primary_reason"] == kt["primary_reason"], (
            f"Conflict #{idx} reason mismatch: py={py['primary_reason']} kt={kt['primary_reason']}"
        )
        assert py["pii_detected"] is kt["pii_detected"], f"Conflict #{idx} pii_detected mismatch"
        assert set(py["warnings"]) == set(kt["warnings"]), (
            f"Conflict #{idx} warnings mismatch: py={py['warnings']} kt={kt['warnings']}"
        )
        if py["sanitized_query"] is not None and kt["sanitized_query"] is not None:
            assert py["sanitized_query"] == kt["sanitized_query"], (
                f"Conflict #{idx} sanitized_query mismatch"
            )
        assert py["probabilities"] and kt["probabilities"], (
            f"Conflict #{idx} missing probabilities"
        )
        for cls_name in ROUTER_CLASSES:
            assert abs(py["probabilities"][cls_name] - kt["probabilities"][cls_name]) <= 1e-6
        assert abs(py["p_cloud"] - kt["p_cloud"]) <= 1e-6


# =============================================================================
# Feature F7 Boundaries (6 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F7")
def test_f07_logprob_signal_alone_scores_045_below_050_and_combines_above_050(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    prompt = "Explain how B-trees keep search height logarithmic."
    clean_answer = (
        "A B-tree maintains balanced multi-way nodes where every leaf sits at identical depth, "
        "guaranteeing logarithmic search, insertion, and deletion cost on block storage."
    )

    at_boundary = router_adapter.evaluate_cascade(
        prompt, clean_answer, mean_token_logprob=-1.50, device_context=healthy_device_context
    )
    assert at_boundary["cascade_score"] == pytest.approx(0.0, abs=1e-6)
    assert at_boundary["should_escalate"] is False

    below_boundary = router_adapter.evaluate_cascade(
        prompt, clean_answer, mean_token_logprob=-1.51, device_context=healthy_device_context
    )
    assert below_boundary["cascade_score"] == pytest.approx(0.45, abs=1e-6)
    assert below_boundary["should_escalate"] is False

    combined = router_adapter.evaluate_cascade(
        prompt, "Unclear.", mean_token_logprob=-1.51, device_context=healthy_device_context
    )
    assert combined["cascade_score"] >= 0.95
    assert combined["should_escalate"] is True


@pytest.mark.tier2
@pytest.mark.feature("F7")
def test_f07_short_answer_11_vs_12_char_boundary_and_classification_exemption(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    prompt = "Explain how DNS caching works."
    ans_11 = "It caches.."
    ans_12 = "DNS caches!."
    assert len(ans_11) == 11 and len(ans_12) == 12

    res_11 = router_adapter.evaluate_cascade(
        prompt, ans_11, is_classification=False, device_context=healthy_device_context
    )
    assert res_11["cascade_score"] >= 0.50 and res_11["should_escalate"] is True

    res_12 = router_adapter.evaluate_cascade(
        prompt, ans_12, is_classification=False, device_context=healthy_device_context
    )
    assert res_12["cascade_score"] == pytest.approx(0.0, abs=1e-6)
    assert res_12["should_escalate"] is False

    cls_prompt = "Classify the sentiment as Positive, Negative, or Neutral: Great battery life!"
    res_cls = router_adapter.evaluate_cascade(
        cls_prompt, "Positive", is_classification=True, device_context=healthy_device_context
    )
    assert res_cls["should_escalate"] is False


@pytest.mark.tier2
@pytest.mark.feature("F7")
def test_f07_repetition_loop_2_vs_3_repeats_and_unique_ratio_29_vs_30_tokens(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    prompt = "Explain mobile on-device inference scheduling."
    # 4-gram repeated 2x in a diverse 40-token answer (no trigger)
    repeat_2x = (
        "mobile edge neural router schedules quantized layers quickly across cores while "
        "thermal governors balance power budgets steadily because mobile edge neural router "
        "avoids unnecessary cloud roundtrips whenever battery levels remain healthy and "
        "available memory stays comfortably above threshold limits."
    )
    # 4-gram repeated 3x (triggers +0.60)
    repeat_3x = (
        "mobile edge neural router schedules work quickly then mobile edge neural router "
        "repeats decisions again until mobile edge neural router loops endlessly."
    )
    tok30_u10 = _build_no_repeat_tokens_30_unique_10()
    tok29_u10 = " ".join(tok30_u10.split()[:29])
    tok30_u11 = " ".join(tok30_u10.split()[:-1] + ["lambda"])

    assert router_adapter.evaluate_cascade(prompt, repeat_2x, device_context=healthy_device_context)["should_escalate"] is False
    r3 = router_adapter.evaluate_cascade(prompt, repeat_3x, device_context=healthy_device_context)
    assert r3["should_escalate"] is True and r3["cascade_score"] >= 0.60

    assert router_adapter.evaluate_cascade(prompt, tok29_u10, device_context=healthy_device_context)["should_escalate"] is False
    r30_10 = router_adapter.evaluate_cascade(prompt, tok30_u10, device_context=healthy_device_context)
    assert r30_10["should_escalate"] is True and r30_10["cascade_score"] >= 0.60
    assert router_adapter.evaluate_cascade(prompt, tok30_u11, device_context=healthy_device_context)["should_escalate"] is False


@pytest.mark.tier2
@pytest.mark.feature("F7")
def test_f07_cascade_never_overrides_strict_local_pii_or_offline_or_captive_portal(
    router_adapter: RouterCoreAdapter,
) -> None:
    refusal = "I do not have access to real-time data and my knowledge cutoff is outdated."

    # Positive control: same refusal MUST escalate when cloud is permitted on a clean query
    ctrl = router_adapter.evaluate_cascade(
        "Check account updates.",
        refusal,
        privacy_mode="allow_cloud",
        pii_has_high_risk=False,
        device_context=make_device_context(),
    )
    assert ctrl["should_escalate"] is True and ctrl["cascade_score"] >= 0.60, (
        f"Positive control failed [F7]: refusal did not escalate when cloud allowed: {ctrl}"
    )

    cases = [
        ("Check account updates for SSN 123-45-6789.", "strict_local", True, make_device_context()),
        ("Check account updates.", "allow_cloud", False, make_device_context(is_connected=False, is_validated=False)),
        ("Check account updates.", "allow_cloud", False, make_device_context(is_connected=True, is_validated=False)),
    ]
    for prompt, mode, has_pii, dc in cases:
        res = router_adapter.evaluate_cascade(
            prompt,
            refusal,
            privacy_mode=mode,
            pii_has_high_risk=has_pii,
            device_context=dc,
        )
        assert res["should_escalate"] is False
        assert res["decision"] != "ESCALATE_CLOUD"


@pytest.mark.tier2
@pytest.mark.feature("F7")
def test_f07_cascade_enforces_max_one_hop_limit(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    prompt = "Explain latest mobile NPU specs."
    refusal = (
        "I do not have access to real-time data and my knowledge cutoff prevents me "
        "from checking current mobile NPU specifications."
    )
    res_hop0 = router_adapter.evaluate_cascade(
        prompt,
        refusal,
        device_context=healthy_device_context,
        cascade_hop=0,
    )
    assert res_hop0["should_escalate"] is True, (
        f"Precondition failed [F7]: unambiguous refusal must escalate at cascade_hop=0; got {res_hop0}"
    )
    assert res_hop0["cascade_score"] >= 0.60

    res_hop1 = router_adapter.evaluate_cascade(
        prompt,
        refusal,
        device_context=healthy_device_context,
        cascade_hop=1,
    )
    assert res_hop1["should_escalate"] is False, (
        f"Contract violation [F7]: max 1 cascade hop violated at cascade_hop=1: {res_hop1}"
    )
    assert res_hop1["decision"] != "ESCALATE_CLOUD"


@pytest.mark.tier2
@pytest.mark.feature("F7")
def test_f07_exact_tri_zone_and_binary_threshold_boundaries_038_050_062(
    shared_dir: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Verify exact inclusive vs strict L6 threshold inequalities on real RoutingPolicyEngine
    using untouched thresholds from router_model_v1.json (tau_low=0.38, tau_high=0.62,
    default_binary_tau=0.50) and real policy_defaults_v1.json (zero mocks)."""
    model_dir = require_path(shared_dir / "router_model", "F7", "shared/router_model")
    base_model = load_json(
        require_path(model_dir / "router_model_v1.json", "F7", "router_model_v1.json")
    )
    assert base_model["thresholds"]["tau_low"] == pytest.approx(0.38, abs=1e-9)
    assert base_model["thresholds"]["tau_high"] == pytest.approx(0.62, abs=1e-9)
    assert base_model["thresholds"]["default_binary_tau"] == pytest.approx(0.50, abs=1e-9)

    for fname in ("pii_rules_v1.json", "policy_defaults_v1.json", "pricing_v1.json"):
        shutil.copy2(require_path(model_dir / fname, "F7", fname), tmp_path / fname)

    from router_core.classifier import MlRouterClassifier
    from router_core.cost import CostLatencyEstimator
    from router_core.model_loader import (
        load_pii_rules,
        load_policy_defaults,
        load_pricing,
        load_router_model,
    )
    from router_core.pii import PiiDetector
    from router_core.policy import RoutingPolicyEngine
    from router_core.types import DeviceContext

    pii_detector = PiiDetector(load_pii_rules(tmp_path / "pii_rules_v1.json"))
    policy_defaults = load_policy_defaults(tmp_path / "policy_defaults_v1.json")
    cost_estimator = CostLatencyEstimator(load_pricing(tmp_path / "pricing_v1.json"))
    healthy_ctx = DeviceContext.default_healthy()

    # (target_p_cloud, enable_cascade, require_exact_ieee754, p0_frac, p2_frac, exp_target, exp_reason)
    boundary_cases = [
        (0.38, True, True, 0.5, 0.5, "LOCAL", "LOCAL_TRANSFORM"),
        (0.3799, True, False, 0.25, 0.5, "LOCAL", "LOCAL_SIMPLE_QA"),
        (0.3801, True, False, 0.5, 0.5, "LOCAL_THEN_CASCADE", "BORDERLINE_LOCAL_ATTEMPT_CASCADE"),
        (0.6199, True, False, 0.5, 0.5, "LOCAL_THEN_CASCADE", "BORDERLINE_LOCAL_ATTEMPT_CASCADE"),
        (0.62, True, True, 0.5, 0.5, "CLOUD", "CLOUD_FRESHNESS_NEEDED"),
        (0.6201, True, False, 0.5, 0.25, "CLOUD", "CLOUD_COMPLEX_RESEARCH"),
        (0.4999, False, False, 0.5, 0.5, "LOCAL", "LOCAL_TRANSFORM"),
        (0.50, False, True, 0.5, 0.5, "CLOUD", "CLOUD_FRESHNESS_NEEDED"),
        (0.38, False, True, 0.5, 0.5, "LOCAL", "LOCAL_TRANSFORM"),
        (0.62, False, True, 0.5, 0.5, "CLOUD", "CLOUD_FRESHNESS_NEEDED"),
    ]

    model_file = tmp_path / "router_model_v1.json"
    for p_target, cascade_on, require_exact, f0, f2, exp_target, exp_reason in boundary_cases:
        variant = copy.deepcopy(base_model)
        variant["calibration"]["temperature"] = 1.0
        for spec in variant["tfidf_vocab"].values():
            spec["weights"] = [0.0, 0.0, 0.0, 0.0]
        for feat in variant["dense_features"]:
            feat["weights"] = [0.0, 0.0, 0.0, 0.0]
        p_local = 1.0 - p_target
        variant["intercepts"] = [
            math.log(p_local * f0),
            math.log(p_local * (1.0 - f0)),
            math.log(p_target * f2),
            math.log(p_target * (1.0 - f2)),
        ]
        model_file.write_text(json.dumps(variant), encoding="utf-8")

        model_art = load_router_model(model_file, verify_sha256=False)
        engine = RoutingPolicyEngine(
            classifier=MlRouterClassifier(model_art),
            pii_detector=pii_detector,
            policy=policy_defaults,
            cost_estimator=cost_estimator,
        )
        raw_dec = engine.route(
            "Explain how HTTP caching headers work.",
            privacy_mode="strict_local",
            device_context=healthy_ctx,
            enable_cascade=cascade_on,
        )
        dec = extract_route_fields(raw_dec)
        if require_exact:
            assert dec["p_cloud"] == p_target, (
                f"Expected exact float64 {p_target}, got {dec['p_cloud']:.17f}"
            )
        else:
            assert abs(dec["p_cloud"] - p_target) <= 1e-12
        assert raw_dec.effective_tau_low == pytest.approx(0.38, abs=1e-9)
        assert raw_dec.effective_tau_high == pytest.approx(0.62, abs=1e-9)
        assert raw_dec.effective_binary_tau == pytest.approx(0.50, abs=1e-9)
        assert dec["target"] == exp_target, (
            f"Threshold mismatch at p_cloud={p_target} (cascade={cascade_on}): "
            f"got {dec['target']}, expected {exp_target}"
        )
        assert dec["primary_reason"] == exp_reason, (
            f"Reason mismatch at p_cloud={p_target} (cascade={cascade_on}): "
            f"got {dec['primary_reason']}, expected {exp_reason}"
        )


# =============================================================================
# Feature F8 Boundaries (5 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F8")
def test_f08_deepen_in_cloud_blocked_when_offline_or_captive_portal(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    app_sources = android_static_inspector.read_module_sources("app", "main")
    orch_texts = [
        strip_kotlin_comments(t)
        for p, t in app_sources.items()
        if "HybridQueryOrchestrator" in p.name or "HybridQueryOrchestrator" in t
    ]
    assert orch_texts, "Contract violation [F8]: `HybridQueryOrchestrator` missing in :app/src/main"
    orch_src = "\n".join(orch_texts)
    assert re.search(r"deepen|USER_DEEPENED", orch_src, re.IGNORECASE), (
        "Contract violation [F8]: `HybridQueryOrchestrator` must handle Deepen in Cloud escalation."
    )
    assert re.search(
        r"isValidated|is_validated|isConnected|is_connected|OFFLINE|UNAVAILABLE_OFFLINE",
        orch_src,
    ), (
        "Contract violation [F8]: `HybridQueryOrchestrator` must guard Deepen in Cloud against offline/captive-portal states."
    )
    summary = parse_junit_xml_dir(
        android_dir / "app" / "build" / "test-results" / "testDebugUnitTest",
        feature="F8",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    matches = summary.matching_testcases(r"(offline|captive)")
    assert matches, (
        f"Contract violation [F8]: Expected passing `:app` offline/captive deepen-block test; saw {[tc.name for tc in summary.testcases]}"
    )


@pytest.mark.tier2
@pytest.mark.feature("F8")
def test_f08_deepen_in_cloud_blocked_under_strict_local_when_pii_present(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    app_sources = android_static_inspector.read_module_sources("app", "main")
    orch_texts = [
        strip_kotlin_comments(t)
        for p, t in app_sources.items()
        if "HybridQueryOrchestrator" in p.name or "HybridQueryOrchestrator" in t
    ]
    assert orch_texts, "Contract violation [F8]: `HybridQueryOrchestrator` missing in :app/src/main"
    orch_src = "\n".join(orch_texts)
    assert re.search(
        r"STRICT_LOCAL|PRIVACY_PII|BLOCKED_PRIVACY|hasHighRisk|cloudAllowed",
        orch_src,
    ), (
        "Contract violation [F8]: `HybridQueryOrchestrator` must guard Deepen in Cloud under strict_local PII."
    )
    summary = parse_junit_xml_dir(
        android_dir / "app" / "build" / "test-results" / "testDebugUnitTest",
        feature="F8",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    matches = summary.matching_testcases(r"(privacy|pii|strict)")
    assert matches, (
        f"Contract violation [F8]: Expected passing `:app` strict_local PII deepen-block test; saw {[tc.name for tc in summary.testcases]}"
    )


@pytest.mark.tier2
@pytest.mark.feature("F8")
def test_f08_deepen_in_cloud_not_offered_on_already_cloud_answers(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    gradle_runner.ensure_full_android_verification()
    app_sources = android_static_inspector.read_module_sources("app", "main")
    combined = "\n".join(strip_kotlin_comments(t) for t in app_sources.values())
    assert "Deepen in Cloud" in combined
    assert re.search(
        r"(canDeepen|isLocal|RoutingTarget\.LOCAL|RouteTarget\.LOCAL|target\s*==\s*.*LOCAL)",
        combined,
    ), "Contract violation [F8]: 'Deepen in Cloud' must be gated to local-origin answers only."


@pytest.mark.tier2
@pytest.mark.feature("F8")
def test_f08_deepen_in_cloud_backend_503_returns_structured_error_not_fake_answer(
    backend_server_factory: Callable[..., LiveBackendProcess],
    http_client: HttpSseClient,
    gradle_runner: GradleRunner,
    android_dir: pathlib.Path,
) -> None:
    backend = backend_server_factory(configured=False)
    res_sync = http_client.request_json(
        "POST", f"{backend.base_url}/v1/research", body={"query": "Deepen B-tree indexing explanation."}
    )
    assert_structured_error_envelope(
        res_sync, expected_statuses=(503,), expected_code="LLM_PROVIDER_UNCONFIGURED"
    )
    assert "answer" not in (res_sync.json_body or {})

    res_stream = http_client.stream_sse(
        "POST", f"{backend.base_url}/v1/research/stream", body={"query": "Deepen B-tree indexing explanation."}
    )
    assert res_stream.status == 503
    assert isinstance(res_stream.error_json, dict), (
        f"Expected JSON error envelope on HTTP 503 stream, got raw={res_stream.raw_error_body!r}"
    )
    assert isinstance(res_stream.error_json.get("error"), dict), (
        f"Missing nested `error` object in HTTP 503 envelope: {res_stream.error_json!r}"
    )
    assert res_stream.error_json["error"]["code"] == "LLM_PROVIDER_UNCONFIGURED"

    gradle_runner.ensure_full_android_verification()
    summary = parse_junit_xml_dir(
        android_dir / "app" / "build" / "test-results" / "testDebugUnitTest",
        feature="F8",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0


@pytest.mark.tier2
@pytest.mark.feature("F8")
def test_f08_deepen_in_cloud_under_allow_cloud_retains_pii_opt_in_warning(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    dec = router_adapter.route(
        "Explain B-tree indexing details for alice@example.com",
        privacy_mode="allow_cloud",
        device_context=healthy_device_context,
    )
    all_flags = set(dec["reasons"]) | set(dec["warnings"])
    assert "PII_SENT_BY_USER_OPT_IN" in all_flags
    app_and_rc = "\n".join(
        list(android_static_inspector.read_module_sources("app", "main").values())
        + list(android_static_inspector.read_module_sources("router-core", "main").values())
    )
    assert "PII_SENT_BY_USER_OPT_IN" in app_and_rc
