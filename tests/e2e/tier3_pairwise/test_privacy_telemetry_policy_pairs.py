"""Tier 3 Cross-Feature Pairwise Tests — Privacy, Telemetry, Policy, ML & Cascade Interactions.

Tests 15 genuinely distinct pairwise & multi-factor interactions across Privacy (F11-F13),
Telemetry (F9), Policy Precedence (F10), ML Classifier (F5), Cascade (F7), User Deepen (F8),
Local Engine Seam (F4), Hybrid Routing (F1), and Cloud Research Wire (F14-F15).
Every test carries `@pytest.mark.tier3` and >= 2 distinct `@pytest.mark.feature(...)` markers.
"""

from __future__ import annotations

import pathlib
import re
from typing import Any

import pytest

from tests.e2e.harness import (
    ROUTER_CLASSES,
    AndroidSourceContractInspector,
    GradleRunner,
    HttpSseClient,
    LiveBackendProcess,
    MockOpenAIServer,
    MockSearchAndSsrfServer,
    RouterCoreAdapter,
    make_device_context,
    parse_junit_xml_dir,
)


def _build_proofread_draft(target_len: int, pii_suffix: str = "") -> str:
    """Build a deterministic local-transform proofreading prompt of exact trimmed length."""
    prefix = 'Proofread and polish grammar for this short internal team status draft:\n"'
    filler = " Please update the sprint checklist and review the release notes before Friday afternoon."
    closing = f'{pii_suffix}"'
    body_budget = target_len - len(prefix) - len(closing)
    assert body_budget >= 20, f"target_len={target_len} too short for prefix + suffix"
    repeats = (body_budget // len(filler)) + 2
    body = (filler * repeats)[:body_budget]
    text = f"{prefix}{body}{closing}"
    assert len(text) == target_len and text.strip() == text
    return text


# -----------------------------------------------------------------------------
# Test #1: L2 Privacy Guard (3 Modes) x L4 Severe Thermal x Clean Control
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F13")
@pytest.mark.feature("F10")
@pytest.mark.feature("F11")
@pytest.mark.feature("F12")
def test_pair_strict_local_pii_beats_severe_thermal_vs_redact_and_allow_modes(
    router_adapter: RouterCoreAdapter,
) -> None:
    """Pair #1: L2 privacy precedence against L4 SEVERE thermal offload across all 3 privacy modes."""
    pii_prompt = (
        "Summarize this short engineering note into two bullets for alice@example.com "
        "(SSN 123-45-6789): Team fixed memory leak and updated docs."
    )
    clean_prompt = (
        "Summarize this short engineering note into two bullets: "
        "Team fixed memory leak and updated docs."
    )
    healthy_dc = make_device_context(
        thermal_status="NONE",
        thermal_effective_status="NONE",
        local_is_loaded=True,
    )
    severe_dc = make_device_context(
        thermal_status="SEVERE",
        thermal_effective_status="SEVERE",
        local_is_loaded=True,
    )

    # Positive control: clean local-transform prompt flips LOCAL -> CLOUD under SEVERE thermal
    ctrl_healthy = router_adapter.route(
        clean_prompt, privacy_mode="strict_local", device_context=healthy_dc
    )
    ctrl_severe = router_adapter.route(
        clean_prompt, privacy_mode="strict_local", device_context=severe_dc
    )
    assert ctrl_healthy["target"] == "LOCAL"
    assert ctrl_healthy["primary_reason"] == "LOCAL_TRANSFORM"
    assert ctrl_severe["target"] == "CLOUD"
    assert ctrl_severe["primary_reason"] == "THERMAL_SEVERE_OFFLOAD_CLOUD"
    assert ctrl_severe["cloud_allowed"] is True

    # 3-mode comparison on PII prompt under SEVERE thermal pressure
    by_mode: dict[str, dict[str, Any]] = {}
    for mode in ("strict_local", "redact_then_cloud", "allow_cloud"):
        by_mode[mode] = router_adapter.route(
            pii_prompt, privacy_mode=mode, device_context=severe_dc
        )

    d_strict = by_mode["strict_local"]
    assert d_strict["target"] == "LOCAL"
    assert d_strict["primary_reason"] == "PRIVACY_PII_FORCED_LOCAL"
    assert d_strict["cloud_allowed"] is False
    assert d_strict["outbound_query"] is None
    assert d_strict["policy_level_triggered"] == "L2_PRIVACY_GUARD"
    assert d_strict["has_high_risk_pii"] is True
    assert {"EMAIL", "SSN"}.issubset(set(d_strict["pii_categories"]))

    d_redact = by_mode["redact_then_cloud"]
    assert d_redact["target"] == "CLOUD"
    assert d_redact["primary_reason"] == "THERMAL_SEVERE_OFFLOAD_CLOUD"
    assert "PRIVACY_PII_REDACTED" in d_redact["reasons"]
    assert d_redact["cloud_allowed"] is True
    assert d_redact["outbound_query"] == d_redact["sanitized_query"]
    assert "[REDACTED_EMAIL_1]" in (d_redact["outbound_query"] or "")
    assert "[REDACTED_SSN_1]" in (d_redact["outbound_query"] or "")
    assert "alice@example.com" not in (d_redact["outbound_query"] or "")
    assert "123-45-6789" not in (d_redact["outbound_query"] or "")

    d_allow = by_mode["allow_cloud"]
    assert d_allow["target"] == "CLOUD"
    assert d_allow["primary_reason"] == "THERMAL_SEVERE_OFFLOAD_CLOUD"
    assert "PII_SENT_BY_USER_OPT_IN" in d_allow["warnings"]
    assert "PII_SENT_BY_USER_OPT_IN" in d_allow["reasons"]
    assert d_allow["cloud_allowed"] is True
    assert d_allow["outbound_query"] == pii_prompt

    # Classifier probabilities remain invariant across privacy modes
    assert abs(d_redact["p_cloud"] - d_strict["p_cloud"]) <= 1e-12
    assert abs(d_allow["p_cloud"] - d_strict["p_cloud"]) <= 1e-12


# -----------------------------------------------------------------------------
# Test #2: redact_then_cloud Multi-Category PII -> Cloud Planner Strip -> Wire
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F12")
@pytest.mark.feature("F13")
@pytest.mark.feature("F15")
@pytest.mark.feature("F14")
def test_pair_redact_then_cloud_pii_strips_placeholders_and_raw_pii_off_search_and_llm_wires(
    router_adapter: RouterCoreAdapter,
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
    healthy_device_context: dict[str, Any],
) -> None:
    """Pair #2: On-device multi-category redaction paired with live FastAPI sync & SSE placeholder stripping."""
    backend, mock_openai, mock_search = clean_backend_mocks
    raw_email = "analyst@example.com"
    raw_card = "4532-0151-1283-0366"
    raw_key = "ghp_1234567890abcdefghijklmnopqrstuvwxyz"
    raw_secrets = (raw_email, raw_card, raw_card.replace("-", ""), raw_key)

    prompt = (
        f"Compare 2026 edge AI inference benchmarks with citations for {raw_email} "
        f"billing card {raw_card} and token {raw_key}."
    )

    # Contrast strict_local (blocked from cloud) vs redact_then_cloud (sanitized cloud)
    strict_dec = router_adapter.route(
        prompt, privacy_mode="strict_local", device_context=healthy_device_context
    )
    assert strict_dec["target"] == "LOCAL"
    assert strict_dec["primary_reason"] == "PRIVACY_PII_FORCED_LOCAL"
    assert strict_dec["cloud_allowed"] is False
    assert strict_dec["outbound_query"] is None

    redact_dec = router_adapter.route(
        prompt, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    assert redact_dec["target"] == "CLOUD"
    assert redact_dec["primary_reason"] == "CLOUD_COMPLEX_RESEARCH"
    assert "PRIVACY_PII_REDACTED" in redact_dec["reasons"]
    assert redact_dec["cloud_allowed"] is True
    sanitized = redact_dec["outbound_query"]
    assert isinstance(sanitized, str) and sanitized == redact_dec["sanitized_query"]
    for placeholder in ("[REDACTED_EMAIL_1]", "[REDACTED_CREDIT_CARD_1]", "[REDACTED_API_KEY_1]"):
        assert placeholder in sanitized
    for secret in raw_secrets:
        assert secret not in sanitized

    payload = {
        "query": sanitized,
        "privacy_mode": "redact_then_cloud",
        "pii_redacted": True,
        "redacted_categories": ["EMAIL", "CREDIT_CARD", "API_KEY"],
    }

    # Dispatch sanitized prompt to BOTH sync /v1/research and streaming /v1/research/stream
    sync_resp = http_client.request_json(
        "POST", f"{backend.base_url}/v1/research", body=payload
    )
    assert sync_resp.status == 200 and isinstance(sync_resp.json_body, dict)
    sync_body = sync_resp.json_body
    assert sync_body.get("search_status") == "ok"
    assert len(sync_body.get("citations") or []) >= 1
    assert len(sync_body.get("sub_queries") or []) >= 1

    stream_res = http_client.stream_sse(
        "POST", f"{backend.base_url}/v1/research/stream", body=payload
    )
    assert stream_res.status == 200 and stream_res.stream_aborted is False
    sources_evs = [e for e in stream_res.events if e.event == "sources"]
    delta_evs = [e for e in stream_res.events if e.event == "delta"]
    done_evs = [e for e in stream_res.events if e.event == "done"]
    assert len(sources_evs) == 1 and len(delta_evs) >= 1 and len(done_evs) == 1
    done_body = done_evs[0].data_json
    assert isinstance(done_body, dict) and done_body.get("search_status") == "ok"

    # Full wire audit across captured search queries, raw search requests, sub_queries, and LLM requests
    captured_queries = mock_search.captured_search_queries()
    assert len(captured_queries) >= 1, "Search provider was never dispatched."
    all_sub_queries = list(sync_body.get("sub_queries") or []) + list(done_body.get("sub_queries") or [])
    for q_text in captured_queries + all_sub_queries:
        assert "[REDACTED_" not in q_text and "REDACTED_" not in q_text, (
            f"Placeholder leaked into search query: {q_text!r}"
        )
        for secret in raw_secrets:
            assert secret not in q_text, f"Raw PII leaked into search query: {q_text!r}"

    for req in mock_search.captured_requests:
        wire_blob = req.raw_body.decode("utf-8", errors="replace") + " " + req.query + " " + req.path
        assert "[REDACTED_" not in wire_blob and "REDACTED_" not in wire_blob
        for secret in raw_secrets:
            assert secret not in wire_blob

    assert len(mock_openai.captured_requests) >= 2
    for req in mock_openai.captured_requests:
        llm_blob = req.raw_body.decode("utf-8", errors="replace")
        for secret in raw_secrets:
            assert secret not in llm_blob
    for ans in (str(sync_body.get("answer") or ""), str(done_body.get("answer") or "")):
        for secret in raw_secrets:
            assert secret not in ans


# -----------------------------------------------------------------------------
# Test #3: L3 Offline Connectivity x L6 Freshness vs Local Intent
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F10")
@pytest.mark.feature("F5")
@pytest.mark.feature("F9")
def test_pair_offline_freshness_preserves_p_cloud_and_emits_staleness_only_for_cloud_intent(
    router_adapter: RouterCoreAdapter,
) -> None:
    """Pair #3: Offline L3 guard preserves exact ML probabilities and gates STALE_OR_LIMITED_OFFLINE on cloud intent."""
    fresh_prompt, _ = router_adapter.find_prompt_in_p_cloud_band(0.65, 1.0, min_freshness=0.65)
    local_prompt, _ = router_adapter.find_prompt_in_p_cloud_band(0.0, 0.24)

    online_dc = make_device_context()
    offline_loaded = make_device_context(
        is_connected=False,
        is_validated=False,
        transport="NONE",
        downstream_kbps=0,
        local_is_loaded=True,
    )
    offline_unloaded = make_device_context(
        is_connected=False,
        is_validated=False,
        transport="NONE",
        downstream_kbps=0,
        local_is_loaded=False,
    )

    on_fresh = router_adapter.route(fresh_prompt, privacy_mode="strict_local", device_context=online_dc)
    off_fresh = router_adapter.route(fresh_prompt, privacy_mode="strict_local", device_context=offline_loaded)
    off_local = router_adapter.route(local_prompt, privacy_mode="strict_local", device_context=offline_loaded)
    off_unloaded = router_adapter.route(
        fresh_prompt, privacy_mode="strict_local", device_context=offline_unloaded
    )

    assert on_fresh["target"] == "CLOUD"
    assert on_fresh["primary_reason"] == "CLOUD_FRESHNESS_NEEDED"
    assert "STALE_OR_LIMITED_OFFLINE" not in on_fresh["warnings"]

    assert off_fresh["target"] == "LOCAL"
    assert off_fresh["primary_reason"] == "OFFLINE_FORCED_LOCAL"
    assert "STALE_OR_LIMITED_OFFLINE" in off_fresh["warnings"]
    assert off_fresh["cloud_allowed"] is False
    assert off_fresh["p_cloud"] >= 0.62
    assert abs(off_fresh["p_cloud"] - on_fresh["p_cloud"]) <= 1e-12
    assert all(
        abs(off_fresh["probabilities"][cls] - on_fresh["probabilities"][cls]) <= 1e-12
        for cls in ROUTER_CLASSES
    )

    # Local-intent prompt offline must NOT emit false STALE_OR_LIMITED_OFFLINE warning
    assert off_local["target"] == "LOCAL"
    assert off_local["primary_reason"] == "OFFLINE_FORCED_LOCAL"
    assert "STALE_OR_LIMITED_OFFLINE" not in off_local["warnings"]

    # Offline + unloaded local engine degrades to UNAVAILABLE_OFFLINE_NO_LOCAL with invariant p_cloud
    assert off_unloaded["target"] == "UNAVAILABLE_OFFLINE_NO_LOCAL"
    assert off_unloaded["primary_reason"] == "UNAVAILABLE_OFFLINE_NO_LOCAL"
    assert off_unloaded["cloud_allowed"] is False
    assert abs(off_unloaded["p_cloud"] - on_fresh["p_cloud"]) <= 1e-12


# -----------------------------------------------------------------------------
# Test #4: Captive Portal x redact_then_cloud vs strict_local x Loaded/Unloaded
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F10")
@pytest.mark.feature("F13")
@pytest.mark.feature("F12")
@pytest.mark.feature("F9")
def test_pair_captive_portal_overrides_redact_then_cloud_freshness_and_l2_beats_l3_when_unloaded(
    router_adapter: RouterCoreAdapter,
) -> None:
    """Pair #4: Captive portal overrides redacted freshness cloud, while L2 beats L3 when unloaded."""
    prompt = (
        "What is the current spot price of gold per ounce today for "
        "alice@example.com (SSN 123-45-6789)?"
    )
    validated_wifi = make_device_context(
        is_connected=True, is_validated=True, transport="WIFI", downstream_kbps=25000, local_is_loaded=True
    )
    captive_loaded = make_device_context(
        is_connected=True, is_validated=False, transport="WIFI", downstream_kbps=25000, local_is_loaded=True
    )
    captive_unloaded = make_device_context(
        is_connected=True, is_validated=False, transport="WIFI", downstream_kbps=25000, local_is_loaded=False
    )

    dec_online = router_adapter.route(
        prompt, privacy_mode="redact_then_cloud", device_context=validated_wifi
    )
    assert dec_online["target"] == "CLOUD"
    assert dec_online["primary_reason"] == "CLOUD_FRESHNESS_NEEDED"
    assert "PRIVACY_PII_REDACTED" in dec_online["reasons"]
    assert dec_online["cloud_allowed"] is True
    assert dec_online["outbound_query"] == dec_online["sanitized_query"]
    assert "[REDACTED_EMAIL_1]" in (dec_online["outbound_query"] or "")
    assert "[REDACTED_SSN_1]" in (dec_online["outbound_query"] or "")
    assert "alice@example.com" not in (dec_online["outbound_query"] or "")
    assert "123-45-6789" not in (dec_online["outbound_query"] or "")

    dec_captive_loaded = router_adapter.route(
        prompt, privacy_mode="redact_then_cloud", device_context=captive_loaded
    )
    assert dec_captive_loaded["target"] == "LOCAL"
    assert dec_captive_loaded["primary_reason"] == "OFFLINE_FORCED_LOCAL"
    assert "STALE_OR_LIMITED_OFFLINE" in dec_captive_loaded["warnings"]
    assert dec_captive_loaded["cloud_allowed"] is False
    assert dec_captive_loaded["outbound_query"] is None
    assert "[REDACTED_EMAIL_1]" in (dec_captive_loaded["sanitized_query"] or "")
    assert "[REDACTED_SSN_1]" in (dec_captive_loaded["sanitized_query"] or "")

    dec_captive_unloaded_redact = router_adapter.route(
        prompt, privacy_mode="redact_then_cloud", device_context=captive_unloaded
    )
    assert dec_captive_unloaded_redact["target"] == "UNAVAILABLE_OFFLINE_NO_LOCAL"
    assert dec_captive_unloaded_redact["policy_level_triggered"] == "L3_CONNECTIVITY_GUARD"
    assert dec_captive_unloaded_redact["cloud_allowed"] is False

    dec_captive_unloaded_strict = router_adapter.route(
        prompt, privacy_mode="strict_local", device_context=captive_unloaded
    )
    assert dec_captive_unloaded_strict["target"] == "BLOCKED_PRIVACY_NO_LOCAL"
    assert dec_captive_unloaded_strict["policy_level_triggered"] == "L2_PRIVACY_GUARD"
    assert dec_captive_unloaded_strict["cloud_allowed"] is False


# -----------------------------------------------------------------------------
# Test #5: Poor-Network Soft Bias (+0.15) x Low Battery & Charging x Borderline ML
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F10")
@pytest.mark.feature("F5")
@pytest.mark.feature("F9")
def test_pair_poor_network_bias_interacts_with_low_battery_and_charging_on_borderline_ml(
    router_adapter: RouterCoreAdapter,
) -> None:
    """Pair #5: Poor-network +0.15 local bias interacts with L4 low-battery offload and charging suppression."""
    p_border, _ = router_adapter.find_prompt_in_p_cloud_band(0.39, 0.52, max_freshness=0.64)
    p_modcloud, _ = router_adapter.find_prompt_in_p_cloud_band(0.625, 0.765, max_freshness=0.64)

    profiles = {
        "healthy": make_device_context(downstream_kbps=50000, battery_level_pct=85, is_charging=False),
        "poor_good_bat": make_device_context(
            transport="CELLULAR", is_metered=True, downstream_kbps=150, battery_level_pct=80, is_charging=False
        ),
        "poor_low_bat": make_device_context(
            transport="CELLULAR", is_metered=True, downstream_kbps=150, battery_level_pct=12, is_charging=False
        ),
        "poor_low_bat_chg": make_device_context(
            transport="CELLULAR", is_metered=True, downstream_kbps=150, battery_level_pct=12, is_charging=True
        ),
    }

    border_out = {
        name: router_adapter.route(p_border, privacy_mode="strict_local", device_context=dc)
        for name, dc in profiles.items()
    }
    assert border_out["healthy"]["target"] == "LOCAL_THEN_CASCADE"
    assert border_out["healthy"]["primary_reason"] == "BORDERLINE_LOCAL_ATTEMPT_CASCADE"

    assert border_out["poor_good_bat"]["target"] == "LOCAL"
    assert "POOR_NETWORK_LOCAL_BIAS" in border_out["poor_good_bat"]["reasons"]

    assert border_out["poor_low_bat"]["target"] == "CLOUD"
    assert border_out["poor_low_bat"]["primary_reason"] == "LOW_BATTERY_OFFLOAD_CLOUD"
    assert "POOR_NETWORK_LOCAL_BIAS" in border_out["poor_low_bat"]["reasons"]
    assert border_out["poor_low_bat"]["policy_level_triggered"] == "L4_DEVICE_HEALTH_GUARD"

    assert border_out["poor_low_bat_chg"]["target"] == "LOCAL"
    assert "POOR_NETWORK_LOCAL_BIAS" in border_out["poor_low_bat_chg"]["reasons"]

    mod_out = {
        name: router_adapter.route(p_modcloud, privacy_mode="strict_local", device_context=dc)
        for name, dc in profiles.items()
    }
    assert mod_out["healthy"]["target"] == "CLOUD"
    assert mod_out["healthy"]["primary_reason"] == "CLOUD_COMPLEX_RESEARCH"

    assert mod_out["poor_good_bat"]["target"] == "LOCAL_THEN_CASCADE"
    assert mod_out["poor_good_bat"]["primary_reason"] == "BORDERLINE_LOCAL_ATTEMPT_CASCADE"
    assert "POOR_NETWORK_LOCAL_BIAS" in mod_out["poor_good_bat"]["reasons"]

    assert mod_out["poor_low_bat"]["target"] == "CLOUD"
    assert mod_out["poor_low_bat"]["primary_reason"] == "LOW_BATTERY_OFFLOAD_CLOUD"
    assert "POOR_NETWORK_LOCAL_BIAS" in mod_out["poor_low_bat"]["reasons"]


# -----------------------------------------------------------------------------
# Test #6: 2x2 Factorial — Poor-Network Freshness Override x Low-RAM Offload
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F10")
@pytest.mark.feature("F5")
@pytest.mark.feature("F9")
def test_pair_poor_network_high_freshness_override_interacts_with_low_ram_offload(
    router_adapter: RouterCoreAdapter,
) -> None:
    """Pair #6: 2x2 factorial of high-freshness vs complex-research prompts x healthy RAM vs low RAM on poor cellular."""
    p_fresh, _ = router_adapter.find_prompt_in_p_cloud_band(0.65, 1.0, min_freshness=0.65)
    p_complex, _ = router_adapter.find_prompt_in_p_cloud_band(0.625, 0.765, max_freshness=0.64)

    poor_good_ram = make_device_context(
        transport="CELLULAR", is_metered=True, downstream_kbps=120, avail_mem_mb=4096, low_memory=False
    )
    poor_low_ram = make_device_context(
        transport="CELLULAR", is_metered=True, downstream_kbps=120, avail_mem_mb=400, low_memory=False
    )

    matrix = {
        ("fresh", "good_ram"): router_adapter.route(p_fresh, device_context=poor_good_ram),
        ("fresh", "low_ram"): router_adapter.route(p_fresh, device_context=poor_low_ram),
        ("complex", "good_ram"): router_adapter.route(p_complex, device_context=poor_good_ram),
        ("complex", "low_ram"): router_adapter.route(p_complex, device_context=poor_low_ram),
    }

    assert matrix[("fresh", "good_ram")]["target"] == "CLOUD"
    assert matrix[("fresh", "good_ram")]["primary_reason"] == "CLOUD_FRESHNESS_NEEDED"
    assert "POOR_NETWORK_LOCAL_BIAS" not in matrix[("fresh", "good_ram")]["reasons"]

    assert matrix[("fresh", "low_ram")]["target"] == "CLOUD"
    assert matrix[("fresh", "low_ram")]["primary_reason"] == "LOW_MEMORY_OFFLOAD_CLOUD"
    assert "POOR_NETWORK_LOCAL_BIAS" not in matrix[("fresh", "low_ram")]["reasons"]

    assert matrix[("complex", "good_ram")]["target"] == "LOCAL_THEN_CASCADE"
    assert matrix[("complex", "good_ram")]["primary_reason"] == "BORDERLINE_LOCAL_ATTEMPT_CASCADE"
    assert "POOR_NETWORK_LOCAL_BIAS" in matrix[("complex", "good_ram")]["reasons"]

    assert matrix[("complex", "low_ram")]["target"] == "CLOUD"
    assert matrix[("complex", "low_ram")]["primary_reason"] == "LOW_MEMORY_OFFLOAD_CLOUD"
    assert "POOR_NETWORK_LOCAL_BIAS" in matrix[("complex", "low_ram")]["reasons"]


# -----------------------------------------------------------------------------
# Test #7: Borderline ML + L7 Cascade Blocked by strict_local PII vs Clean Twin
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F7")
@pytest.mark.feature("F13")
@pytest.mark.feature("F5")
@pytest.mark.feature("F11")
def test_pair_borderline_ml_cascade_blocked_by_strict_local_pii_with_clean_escalation_control(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    """Pair #7: Paired clean vs PII borderline prompts verify strict_local blocks BOTH L6 cascade & L7 escalation."""
    clean_prompt = "Has SQLite added native JSONB storage format and how do developers configure it?"
    pii_prompt = "Has SQLite added native JSONB storage format and how does bob@example.com configure it?"
    refusal_out = (
        "I do not have access to real-time documentation and my knowledge cutoff "
        "prevents verifying SQLite JSONB support."
    )
    repeat_out = (
        "sqlite jsonb format stores binary sqlite jsonb format stores binary "
        "sqlite jsonb format stores binary."
    )

    clean_route = router_adapter.route(
        clean_prompt, privacy_mode="strict_local", device_context=healthy_device_context
    )
    assert 0.38 < clean_route["p_cloud"] < 0.62
    assert clean_route["target"] == "LOCAL_THEN_CASCADE"
    assert clean_route["primary_reason"] == "BORDERLINE_LOCAL_ATTEMPT_CASCADE"
    assert clean_route["cloud_allowed"] is True

    pii_route = router_adapter.route(
        pii_prompt, privacy_mode="strict_local", device_context=healthy_device_context
    )
    assert 0.38 < pii_route["p_cloud"] < 0.62
    assert pii_route["target"] == "LOCAL"
    assert pii_route["primary_reason"] == "PRIVACY_PII_FORCED_LOCAL"
    assert pii_route["cloud_allowed"] is False
    assert pii_route["outbound_query"] is None
    assert "EMAIL" in pii_route["pii_categories"]

    for local_out in (refusal_out, repeat_out):
        clean_casc = router_adapter.evaluate_cascade(
            clean_prompt,
            local_out,
            privacy_mode="strict_local",
            device_context=healthy_device_context,
            pii_has_high_risk=False,
        )
        assert clean_casc["should_escalate"] is True
        assert clean_casc["decision"] == "ESCALATE_CLOUD"
        assert clean_casc["primary_reason"] == "CASCADED_LOW_LOCAL_CONFIDENCE"
        assert clean_casc["cascade_score"] >= 0.60

        pii_casc = router_adapter.evaluate_cascade(
            pii_prompt,
            local_out,
            privacy_mode="strict_local",
            device_context=healthy_device_context,
            pii_has_high_risk=True,
        )
        assert pii_casc["should_escalate"] is False
        assert pii_casc["decision"] == "KEEP_LOCAL_CLOUD_DISALLOWED"
        assert pii_casc["primary_reason"] == "CASCADE_BLOCKED_PRIVACY"


# -----------------------------------------------------------------------------
# Test #8: Borderline ML + Indexed Duplicate Redaction + Cascade & 1-Hop Cap
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F7")
@pytest.mark.feature("F12")
@pytest.mark.feature("F13")
@pytest.mark.feature("F5")
def test_pair_borderline_ml_cascade_allows_sanitized_escalation_under_redact_then_cloud_and_caps_one_hop(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    """Pair #8: Borderline duplicate-email prompt under redact_then_cloud allows sanitized L7 cascade and caps at 1 hop."""
    prompt = (
        "How does WebAssembly WASI handle sandboxed filesystem permissions for "
        "alice@example.com and alice@example.com (bob@example.org)?"
    )
    expected_sanitized = (
        "How does WebAssembly WASI handle sandboxed filesystem permissions for "
        "[REDACTED_EMAIL_1] and [REDACTED_EMAIL_1] ([REDACTED_EMAIL_2])?"
    )
    refusal_out = (
        "As an AI language model, I cannot verify current WASI preview 2 filesystem capabilities."
    )
    good_out = (
        "WASI enforces capability-based filesystem access via preopened directory descriptors "
        "so guest modules can only open paths explicitly granted by the host runtime."
    )

    dec_redact = router_adapter.route(
        prompt, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    assert 0.38 < dec_redact["p_cloud"] < 0.62
    assert dec_redact["target"] == "LOCAL_THEN_CASCADE"
    assert dec_redact["primary_reason"] == "BORDERLINE_LOCAL_ATTEMPT_CASCADE"
    assert "PRIVACY_PII_REDACTED" in dec_redact["reasons"]
    assert dec_redact["cloud_allowed"] is True
    assert dec_redact["outbound_query"] == expected_sanitized
    assert dec_redact["sanitized_query"] == expected_sanitized

    casc_hop0 = router_adapter.evaluate_cascade(
        prompt,
        refusal_out,
        privacy_mode="redact_then_cloud",
        device_context=healthy_device_context,
        pii_has_high_risk=True,
        cascade_hop=0,
    )
    assert casc_hop0["should_escalate"] is True
    assert casc_hop0["decision"] == "ESCALATE_CLOUD"
    assert casc_hop0["primary_reason"] == "CASCADED_LOW_LOCAL_CONFIDENCE"
    assert casc_hop0["cascade_score"] >= 0.60

    casc_hop1 = router_adapter.evaluate_cascade(
        prompt,
        refusal_out,
        privacy_mode="redact_then_cloud",
        device_context=healthy_device_context,
        pii_has_high_risk=True,
        cascade_hop=1,
    )
    assert casc_hop1["should_escalate"] is False
    assert casc_hop1["primary_reason"] == "CASCADE_MAX_HOPS_REACHED"

    casc_good = router_adapter.evaluate_cascade(
        prompt,
        good_out,
        privacy_mode="redact_then_cloud",
        device_context=healthy_device_context,
        pii_has_high_risk=True,
        cascade_hop=0,
    )
    assert casc_good["should_escalate"] is False
    assert casc_good["decision"] == "ACCEPT_LOCAL"
    assert casc_good["cascade_score"] == pytest.approx(0.0, abs=1e-6)

    # Contrast strict_local on identical prompt & refusal
    dec_strict = router_adapter.route(
        prompt, privacy_mode="strict_local", device_context=healthy_device_context
    )
    assert dec_strict["target"] == "LOCAL"
    assert dec_strict["primary_reason"] == "PRIVACY_PII_FORCED_LOCAL"
    casc_strict = router_adapter.evaluate_cascade(
        prompt,
        refusal_out,
        privacy_mode="strict_local",
        device_context=healthy_device_context,
        pii_has_high_risk=True,
        cascade_hop=0,
    )
    assert casc_strict["should_escalate"] is False
    assert casc_strict["primary_reason"] == "CASCADE_BLOCKED_PRIVACY"


# -----------------------------------------------------------------------------
# Test #9: allow_cloud Opt-In Warning Lifecycle Across L6 Local & L4 Offloads
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F13")
@pytest.mark.feature("F10")
@pytest.mark.feature("F9")
@pytest.mark.feature("F11")
def test_pair_allow_cloud_pii_preserves_opt_in_warning_only_on_l4_thermal_and_low_memory_offload(
    router_adapter: RouterCoreAdapter,
) -> None:
    """Pair #9: allow_cloud emits PII_SENT_BY_USER_OPT_IN only when offloading, and RAM beats thermal in L4."""
    prompt = (
        "Rewrite this status update politely for alice@example.com routing number 021000021: "
        "Build is green."
    )
    dc_healthy = make_device_context(avail_mem_mb=4096, low_memory=False, thermal_status="NONE")
    dc_severe = make_device_context(avail_mem_mb=4096, low_memory=False, thermal_status="SEVERE")
    dc_ram_and_severe = make_device_context(avail_mem_mb=300, low_memory=True, thermal_status="SEVERE")

    r_local = router_adapter.route(prompt, privacy_mode="allow_cloud", device_context=dc_healthy)
    assert r_local["target"] == "LOCAL"
    assert r_local["primary_reason"] == "LOCAL_TRANSFORM"
    assert r_local["cloud_allowed"] is True
    assert {"EMAIL", "ABA_ROUTING"}.issubset(set(r_local["pii_categories"]))
    assert "PII_SENT_BY_USER_OPT_IN" not in r_local["warnings"]

    r_therm = router_adapter.route(prompt, privacy_mode="allow_cloud", device_context=dc_severe)
    assert r_therm["target"] == "CLOUD"
    assert r_therm["primary_reason"] == "THERMAL_SEVERE_OFFLOAD_CLOUD"
    assert "PII_SENT_BY_USER_OPT_IN" in r_therm["warnings"]
    assert "PII_SENT_BY_USER_OPT_IN" in r_therm["reasons"]
    assert r_therm["outbound_query"] == prompt

    r_ram_therm = router_adapter.route(
        prompt, privacy_mode="allow_cloud", device_context=dc_ram_and_severe
    )
    assert r_ram_therm["target"] == "CLOUD"
    assert r_ram_therm["primary_reason"] == "LOW_MEMORY_OFFLOAD_CLOUD"
    assert "PII_SENT_BY_USER_OPT_IN" in r_ram_therm["warnings"]
    assert "PII_SENT_BY_USER_OPT_IN" in r_ram_therm["reasons"]

    r_strict_both = router_adapter.route(
        prompt, privacy_mode="strict_local", device_context=dc_ram_and_severe
    )
    assert r_strict_both["target"] == "LOCAL"
    assert r_strict_both["primary_reason"] == "PRIVACY_PII_FORCED_LOCAL"
    assert r_strict_both["cloud_allowed"] is False
    assert r_strict_both["outbound_query"] is None


# -----------------------------------------------------------------------------
# Test #10: Unloaded Local Engine x Hostile Online/Offline x 3 Privacy Modes
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F13")
@pytest.mark.feature("F10")
@pytest.mark.feature("F4")
@pytest.mark.feature("F12")
def test_pair_strict_local_pii_unloaded_engine_beats_hostile_offline_thermal_and_ram_matrix(
    router_adapter: RouterCoreAdapter,
) -> None:
    """Pair #10: Unloaded local engine precedence matrix across online/offline hostile telemetry and 3 privacy modes."""
    pii_prompt = (
        "Summarize deployment notes for ops@example.com with key "
        "sk-proj-12345678901234567890123456789012."
    )
    clean_prompt = "Summarize deployment notes for the release engineering team."

    prof_online_hostile = make_device_context(
        is_connected=True,
        is_validated=True,
        thermal_status="SEVERE",
        thermal_effective_status="SEVERE",
        low_memory=True,
        avail_mem_mb=200,
        local_is_loaded=False,
    )
    prof_offline_hostile = make_device_context(
        is_connected=False,
        is_validated=False,
        transport="NONE",
        downstream_kbps=0,
        thermal_status="SEVERE",
        thermal_effective_status="SEVERE",
        low_memory=True,
        avail_mem_mb=200,
        local_is_loaded=False,
    )

    # Profile A: Online + Hostile + Unloaded
    a_strict = router_adapter.route(
        pii_prompt, privacy_mode="strict_local", device_context=prof_online_hostile
    )
    assert a_strict["target"] == "BLOCKED_PRIVACY_NO_LOCAL"
    assert a_strict["cloud_allowed"] is False
    assert a_strict["outbound_query"] is None
    assert a_strict["policy_level_triggered"] == "L2_PRIVACY_GUARD"

    a_redact = router_adapter.route(
        pii_prompt, privacy_mode="redact_then_cloud", device_context=prof_online_hostile
    )
    assert a_redact["target"] == "CLOUD"
    assert a_redact["primary_reason"] == "LOCAL_ENGINE_UNAVAILABLE"
    assert "PRIVACY_PII_REDACTED" in a_redact["reasons"]
    assert a_redact["outbound_query"] == a_redact["sanitized_query"]
    assert "[REDACTED_EMAIL_1]" in (a_redact["outbound_query"] or "")
    assert "[REDACTED_API_KEY_1]" in (a_redact["outbound_query"] or "")
    assert "ops@example.com" not in (a_redact["outbound_query"] or "")
    assert "sk-proj-" not in (a_redact["outbound_query"] or "")

    a_allow = router_adapter.route(
        pii_prompt, privacy_mode="allow_cloud", device_context=prof_online_hostile
    )
    assert a_allow["target"] == "CLOUD"
    assert a_allow["primary_reason"] == "LOCAL_ENGINE_UNAVAILABLE"
    assert "PII_SENT_BY_USER_OPT_IN" in a_allow["warnings"]

    a_clean = router_adapter.route(
        clean_prompt, privacy_mode="strict_local", device_context=prof_online_hostile
    )
    assert a_clean["target"] == "CLOUD"
    assert a_clean["primary_reason"] == "LOCAL_ENGINE_UNAVAILABLE"

    # Profile B: Offline + Hostile + Unloaded
    b_strict = router_adapter.route(
        pii_prompt, privacy_mode="strict_local", device_context=prof_offline_hostile
    )
    assert b_strict["target"] == "BLOCKED_PRIVACY_NO_LOCAL"
    assert b_strict["policy_level_triggered"] == "L2_PRIVACY_GUARD"

    b_redact = router_adapter.route(
        pii_prompt, privacy_mode="redact_then_cloud", device_context=prof_offline_hostile
    )
    assert b_redact["target"] == "UNAVAILABLE_OFFLINE_NO_LOCAL"
    assert b_redact["policy_level_triggered"] == "L3_CONNECTIVITY_GUARD"

    b_clean = router_adapter.route(
        clean_prompt, privacy_mode="strict_local", device_context=prof_offline_hostile
    )
    assert b_clean["target"] == "UNAVAILABLE_OFFLINE_NO_LOCAL"
    assert b_clean["policy_level_triggered"] == "L3_CONNECTIVITY_GUARD"


# -----------------------------------------------------------------------------
# Test #11: 2x5 Factorial — Moderate Thermal 0.25 Gate x Charging x Power Save
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F10")
@pytest.mark.feature("F5")
@pytest.mark.feature("F9")
def test_pair_moderate_thermal_025_gate_interacts_with_charging_and_power_save_factorial(
    router_adapter: RouterCoreAdapter,
) -> None:
    """Pair #11: 2x5 factorial crossing ML p_cloud (<0.25 vs 0.255..0.375) with moderate thermal, battery, charging, power-save."""
    p_ul, r_ul = router_adapter.find_prompt_in_p_cloud_band(0.0, 0.24)
    p_ml, r_ml = router_adapter.find_prompt_in_p_cloud_band(0.255, 0.375)
    assert (r_ul["estimated_tokens"] or 0) <= 256
    assert (r_ml["estimated_tokens"] or 0) <= 256

    combos: list[tuple[str, dict[str, Any], str, str]] = [
        (
            "mod_low_discharging",
            make_device_context(thermal_status="MODERATE", battery_level_pct=12, is_charging=False),
            "CLOUD",
            "THERMAL_MODERATE_OFFLOAD_CLOUD",
        ),
        (
            "mod_low_charging",
            make_device_context(thermal_status="MODERATE", battery_level_pct=12, is_charging=True),
            "CLOUD",
            "THERMAL_MODERATE_OFFLOAD_CLOUD",
        ),
        (
            "none_low_discharging",
            make_device_context(thermal_status="NONE", battery_level_pct=12, is_charging=False),
            "CLOUD",
            "LOW_BATTERY_OFFLOAD_CLOUD",
        ),
        (
            "none_low_charging",
            make_device_context(thermal_status="NONE", battery_level_pct=12, is_charging=True),
            "LOCAL",
            "",
        ),
        (
            "none_powersave_charging",
            make_device_context(
                thermal_status="NONE", battery_level_pct=85, is_charging=True, power_save_mode=True
            ),
            "CLOUD",
            "LOW_BATTERY_OFFLOAD_CLOUD",
        ),
    ]

    for label, dc, expected_ml_target, expected_ml_reason in combos:
        out_ul = router_adapter.route(p_ul, privacy_mode="strict_local", device_context=dc)
        assert out_ul["target"] == "LOCAL", f"{label} unexpectedly offloaded ultra-local prompt: {out_ul}"
        assert out_ul["policy_level_triggered"] == "L6_ML_DECISION"

        out_ml = router_adapter.route(p_ml, privacy_mode="strict_local", device_context=dc)
        assert out_ml["target"] == expected_ml_target, (
            f"{label} mid-local target mismatch: got {out_ml['target']}, expected {expected_ml_target}"
        )
        if expected_ml_reason:
            assert out_ml["primary_reason"] == expected_ml_reason, (
                f"{label} mid-local reason mismatch: got {out_ml['primary_reason']}"
            )


# -----------------------------------------------------------------------------
# Test #12: L5 Long Context (>768 Tokens) x 3 Privacy Modes x 3 PII Categories
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F10")
@pytest.mark.feature("F12")
@pytest.mark.feature("F13")
@pytest.mark.feature("F11")
def test_pair_long_context_over_768_tokens_interacts_with_redact_allow_and_strict_local_pii(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    """Pair #12: L5 768-token context guard interacts with L2 privacy modes and 3-category PII redaction."""
    pii_tail = " Contact alice@example.com card 4532-0151-1283-0366 SSN 123-45-6789."
    short_pii = _build_proofread_draft(2800, pii_tail)
    long_pii = _build_proofread_draft(3100, pii_tail)

    d_short = router_adapter.route(
        short_pii, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    assert d_short["target"] == "LOCAL"
    assert d_short["primary_reason"] == "LOCAL_TRANSFORM"
    assert (d_short["estimated_tokens"] or 0) <= 768

    d_long_redact = router_adapter.route(
        long_pii, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    assert d_long_redact["target"] == "CLOUD"
    assert d_long_redact["primary_reason"] == "PROMPT_TOO_LONG_FOR_LOCAL"
    assert "PRIVACY_PII_REDACTED" in d_long_redact["reasons"]
    assert d_long_redact["policy_level_triggered"] == "L5_CONTEXT_WINDOW_GUARD"
    assert (d_long_redact["estimated_tokens"] or 0) > 768
    assert d_long_redact["outbound_query"] == d_long_redact["sanitized_query"]
    for tok in ("[REDACTED_EMAIL_1]", "[REDACTED_CREDIT_CARD_1]", "[REDACTED_SSN_1]"):
        assert tok in (d_long_redact["outbound_query"] or "")
    for raw in ("alice@example.com", "4532-0151-1283-0366", "123-45-6789"):
        assert raw not in (d_long_redact["outbound_query"] or "")

    d_long_allow = router_adapter.route(
        long_pii, privacy_mode="allow_cloud", device_context=healthy_device_context
    )
    assert d_long_allow["target"] == "CLOUD"
    assert d_long_allow["primary_reason"] == "PROMPT_TOO_LONG_FOR_LOCAL"
    assert "PII_SENT_BY_USER_OPT_IN" in d_long_allow["warnings"]
    assert "PII_SENT_BY_USER_OPT_IN" in d_long_allow["reasons"]
    assert d_long_allow["outbound_query"] == long_pii

    d_long_strict = router_adapter.route(
        long_pii, privacy_mode="strict_local", device_context=healthy_device_context
    )
    assert d_long_strict["target"] == "LOCAL"
    assert d_long_strict["primary_reason"] == "PRIVACY_PII_FORCED_LOCAL"
    assert d_long_strict["policy_level_triggered"] == "L2_PRIVACY_GUARD"
    assert d_long_strict["cloud_allowed"] is False
    assert d_long_strict["outbound_query"] is None


# -----------------------------------------------------------------------------
# Test #13: L3 Offline & Captive Portal Beat L5 Long Context & L4 Unloaded
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F10")
@pytest.mark.feature("F9")
@pytest.mark.feature("F1")
def test_pair_offline_and_captive_portal_beat_long_context_768_token_offload_and_unloaded_l4(
    router_adapter: RouterCoreAdapter,
) -> None:
    """Pair #13: L3 offline and captive-portal guards supersede L5 768-token offload and L4 unloaded engine."""
    long_clean = _build_proofread_draft(3100, "")

    cases = {
        "online_loaded": make_device_context(is_connected=True, is_validated=True, local_is_loaded=True),
        "offline_loaded": make_device_context(
            is_connected=False, is_validated=False, transport="NONE", downstream_kbps=0, local_is_loaded=True
        ),
        "captive_loaded": make_device_context(
            is_connected=True, is_validated=False, transport="WIFI", downstream_kbps=10000, local_is_loaded=True
        ),
        "offline_unloaded": make_device_context(
            is_connected=False, is_validated=False, transport="NONE", downstream_kbps=0, local_is_loaded=False
        ),
    }

    res = {
        k: router_adapter.route(long_clean, privacy_mode="strict_local", device_context=dc)
        for k, dc in cases.items()
    }

    assert res["online_loaded"]["target"] == "CLOUD"
    assert res["online_loaded"]["primary_reason"] == "PROMPT_TOO_LONG_FOR_LOCAL"
    assert res["online_loaded"]["policy_level_triggered"] == "L5_CONTEXT_WINDOW_GUARD"
    assert (res["online_loaded"]["estimated_tokens"] or 0) > 768

    assert res["offline_loaded"]["target"] == "LOCAL"
    assert res["offline_loaded"]["primary_reason"] == "OFFLINE_FORCED_LOCAL"
    assert res["offline_loaded"]["policy_level_triggered"] == "L3_CONNECTIVITY_GUARD"
    assert res["offline_loaded"]["cloud_allowed"] is False

    assert res["captive_loaded"]["target"] == "LOCAL"
    assert res["captive_loaded"]["primary_reason"] == "OFFLINE_FORCED_LOCAL"
    assert res["captive_loaded"]["policy_level_triggered"] == "L3_CONNECTIVITY_GUARD"
    assert res["captive_loaded"]["cloud_allowed"] is False

    assert res["offline_unloaded"]["target"] == "UNAVAILABLE_OFFLINE_NO_LOCAL"
    assert res["offline_unloaded"]["policy_level_triggered"] == "L3_CONNECTIVITY_GUARD"
    assert res["offline_unloaded"]["cloud_allowed"] is False


# -----------------------------------------------------------------------------
# Test #14: Explicit User "Deepen in Cloud" x Captive/Privacy x Live Wire x :app
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F8")
@pytest.mark.feature("F10")
@pytest.mark.feature("F12")
@pytest.mark.feature("F13")
def test_pair_deepen_in_cloud_respects_captive_portal_block_and_redact_then_cloud_wire_sanitization(
    router_adapter: RouterCoreAdapter,
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    """Pair #14: USER_DEEPENED enforces policy gates, sanitizes live SSE wire, and passes Android :app tests."""
    backend, mock_openai, mock_search = clean_backend_mocks
    prompt = (
        "Summarize this short engineering note into two bullets for alice@example.com "
        "(SSN 123-45-6789): Team fixed memory leak and updated docs."
    )

    # 1. Policy gate matrix (M1)
    captive_dc = make_device_context(is_connected=True, is_validated=False, transport="WIFI")
    offline_dc = make_device_context(is_connected=False, is_validated=False, transport="NONE", downstream_kbps=0)
    online_dc = make_device_context(is_connected=True, is_validated=True, transport="WIFI")

    assert (
        router_adapter.route(prompt, privacy_mode="redact_then_cloud", device_context=captive_dc)[
            "cloud_allowed"
        ]
        is False
    )
    assert (
        router_adapter.route(prompt, privacy_mode="allow_cloud", device_context=offline_dc)[
            "cloud_allowed"
        ]
        is False
    )
    assert (
        router_adapter.route(prompt, privacy_mode="strict_local", device_context=online_dc)[
            "cloud_allowed"
        ]
        is False
    )

    dec_redact = router_adapter.route(
        prompt, privacy_mode="redact_then_cloud", device_context=online_dc
    )
    assert dec_redact["target"] == "LOCAL"
    assert dec_redact["cloud_allowed"] is True
    sanitized_query = dec_redact["sanitized_query"]
    assert isinstance(sanitized_query, str)
    assert "[REDACTED_EMAIL_1]" in sanitized_query and "[REDACTED_SSN_1]" in sanitized_query
    assert "alice@example.com" not in sanitized_query and "123-45-6789" not in sanitized_query

    # 2. Live wire escalation via POST /v1/research/stream (M2)
    stream = http_client.stream_sse(
        "POST",
        f"{backend.base_url}/v1/research/stream",
        body={
            "query": sanitized_query,
            "privacy_mode": "redact_then_cloud",
            "pii_redacted": True,
            "redacted_categories": ["EMAIL", "SSN"],
            "route_context": {
                "p_cloud": dec_redact["p_cloud"],
                "route_source": "USER_DEEPENED",
            },
        },
    )
    assert stream.status == 200 and stream.stream_aborted is False
    sources_evs = [e for e in stream.events if e.event == "sources"]
    delta_evs = [e for e in stream.events if e.event == "delta"]
    done_evs = [e for e in stream.events if e.event == "done"]
    assert len(sources_evs) == 1 and len(delta_evs) >= 1 and len(done_evs) == 1
    assert isinstance(done_evs[0].data_json, dict) and done_evs[0].data_json.get("search_status") == "ok"

    search_queries = mock_search.captured_search_queries()
    assert len(search_queries) >= 1
    for q in search_queries:
        assert "[REDACTED_" not in q and "REDACTED_" not in q
        assert "alice@example.com" not in q and "123-45-6789" not in q
    for req in mock_openai.captured_requests:
        raw_body = req.raw_body.decode("utf-8", errors="replace")
        assert "alice@example.com" not in raw_body and "123-45-6789" not in raw_body

    # 3. Android :app HybridQueryOrchestrator contract + Gradle JUnit verification (M4)
    app_sources = android_static_inspector.read_module_sources("app", "main", strip_comments=True)
    orch_texts = [
        text for p, text in app_sources.items() if "HybridQueryOrchestrator" in p.name or "USER_DEEPENED" in text
    ]
    assert orch_texts, "Contract violation [F8]: HybridQueryOrchestrator / USER_DEEPENED missing in android/app/src/main"
    combined_orch = "\n".join(orch_texts)
    assert "USER_DEEPENED" in combined_orch
    assert re.search(r"\b(?:isValidated|isConnected|cloudAllowed)\b", combined_orch), (
        "Contract violation [F8/F10]: HybridQueryOrchestrator must gate Deepen on connectivity/cloudAllowed."
    )
    assert re.search(
        r"\b(?:STRICT_LOCAL|REDACT_THEN_CLOUD|sanitizedQuery|cloudAllowed)\b", combined_orch
    ), "Contract violation [F8/F13]: HybridQueryOrchestrator must enforce privacy mode / redaction on Deepen."

    gradle_runner.ensure_full_android_verification()
    app_junit = parse_junit_xml_dir(
        android_dir / "app" / "build" / "test-results" / "testDebugUnitTest", feature="F8"
    )
    assert app_junit.total_tests > 0 and app_junit.failures == 0 and app_junit.errors == 0 and app_junit.skipped == 0
    deepen_cases = app_junit.matching_testcases(r"deepen|privacy|offline|orchestrator")
    assert len(deepen_cases) >= 1, (
        "Contract violation [F8]: Expected passing :app unit tests covering Deepen / offline / privacy guards."
    )


# -----------------------------------------------------------------------------
# Test #15: Checksum PII vs 1-Digit-Flipped Lookalikes x 3 Modes x L4/L6
# -----------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.feature("F11")
@pytest.mark.feature("F12")
@pytest.mark.feature("F13")
@pytest.mark.feature("F10")
def test_pair_multi_category_checksum_pii_vs_invalid_lookalikes_across_privacy_modes_and_l4_l6(
    router_adapter: RouterCoreAdapter,
) -> None:
    """Pair #15: Valid Luhn+IBAN vs invalid 1-digit-flipped lookalikes + ISO timestamp across modes and thermal states."""
    mixed_prompt = (
        "Compare 2026 payment compliance rules for valid card 4532-0151-1283-0366, "
        "invalid card 4532-0151-1283-0367, valid IBAN DE89 3704 0044 0532 0130 00, "
        "invalid IBAN DE89 3704 0044 0532 0130 01, logged at 2026-11-28T14:37:07Z."
    )
    lookalike_only = (
        "Compare 2026 payment compliance rules for invalid card 4532-0151-1283-0367, "
        "invalid IBAN DE89 3704 0044 0532 0130 01, logged at 2026-11-28T14:37:07Z."
    )
    healthy_dc = make_device_context(thermal_status="NONE", thermal_effective_status="NONE")
    severe_dc = make_device_context(thermal_status="SEVERE", thermal_effective_status="SEVERE")

    for dc_name, dc, expected_cloud_reason in (
        ("healthy", healthy_dc, "CLOUD_COMPLEX_RESEARCH"),
        ("severe", severe_dc, "THERMAL_SEVERE_OFFLOAD_CLOUD"),
    ):
        for mode in ("strict_local", "redact_then_cloud", "allow_cloud"):
            d_mix = router_adapter.route(mixed_prompt, privacy_mode=mode, device_context=dc)
            assert set(d_mix["pii_categories"]) == {"CREDIT_CARD", "IBAN"}, (
                f"{dc_name}/{mode}: unexpected categories {d_mix['pii_categories']}"
            )
            san = d_mix["sanitized_query"] or ""
            assert "[REDACTED_CREDIT_CARD_1]" in san and "[REDACTED_IBAN_1]" in san
            assert "4532-0151-1283-0366" not in san and "DE89 3704 0044 0532 0130 00" not in san
            # Invalid lookalikes and ISO timestamp must remain untouched verbatim!
            assert "4532-0151-1283-0367" in san
            assert "DE89 3704 0044 0532 0130 01" in san
            assert "2026-11-28T14:37:07Z" in san

            if mode == "strict_local":
                assert d_mix["target"] == "LOCAL"
                assert d_mix["primary_reason"] == "PRIVACY_PII_FORCED_LOCAL"
            elif mode == "redact_then_cloud":
                assert d_mix["target"] == "CLOUD"
                assert d_mix["primary_reason"] == expected_cloud_reason
                assert "PRIVACY_PII_REDACTED" in d_mix["reasons"]
                assert d_mix["outbound_query"] == san
            else:
                assert d_mix["target"] == "CLOUD"
                assert d_mix["primary_reason"] == expected_cloud_reason
                assert "PII_SENT_BY_USER_OPT_IN" in d_mix["warnings"]

            d_look = router_adapter.route(lookalike_only, privacy_mode=mode, device_context=dc)
            assert d_look["has_high_risk_pii"] is False
            assert d_look["pii_categories"] == []
            assert d_look["sanitized_query"] == lookalike_only
            assert "[REDACTED_" not in (d_look["sanitized_query"] or "")
            assert d_look["target"] == "CLOUD"
            assert d_look["primary_reason"] == expected_cloud_reason
