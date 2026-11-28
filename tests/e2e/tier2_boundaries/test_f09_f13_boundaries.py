"""Tier 2 Boundary & Corner-Case Tests: F9 through F13.

27 opaque-box boundary/edge/error/security tests:
- F9:  5 tests
- F10: 5 tests
- F11: 5 tests
- F12: 6 tests
- F13: 6 tests
"""

from __future__ import annotations

import pathlib
import re
from typing import Any

import pytest

from tests.e2e.harness import (
    AndroidSourceContractInspector,
    GradleRunner,
    HttpSseClient,
    KotlinRouterRunner,
    LiveBackendProcess,
    MockOpenAIServer,
    MockSearchAndSsrfServer,
    RouterCoreAdapter,
    assert_structured_error_envelope,
    make_device_context,
    parse_junit_xml_dir,
    strip_kotlin_comments,
)


def _pad_exact_chars(prefix: str, target_len: int) -> str:
    filler = " The mobile application updates layout styles cleanly."
    text = prefix
    while len(text) + len(filler) <= target_len:
        text += filler
    rem = target_len - len(text)
    if rem > 0:
        text += (" " + "a" * (rem - 1)) if rem >= 2 else "a"
    assert len(text.strip()) == target_len
    return text.strip()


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
# Feature F9 Boundaries (5 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F9")
def test_f09_thermal_headroom_throttled_10s_and_ignores_nan_and_zero(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    guards = android_static_inspector.check_telemetry_api_guards()
    assert guards["get_thermal_headroom"]
    assert guards["headroom_10s_throttle"], "Thermal headroom polling must be cached >= 10,000 ms"
    assert guards["headroom_nan_guard"], "Thermal headroom must ignore Float.NaN / invalid values"

    summary = parse_junit_xml_dir(
        android_dir / "telemetry" / "build" / "test-results" / "testDebugUnitTest",
        feature="F9",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    matches = [
        tc
        for tc in summary.testcases
        if re.search(
            r"(throttle|cache|10s|10.?sec|nan|zero.?headroom|invalid.?headroom)",
            tc.name,
            re.IGNORECASE,
        )
    ]
    assert matches, (
        f"Contract violation [F9]: Expected passing thermal headroom throttle/NaN tests; saw {[tc.name for tc in summary.testcases]}"
    )


@pytest.mark.tier2
@pytest.mark.feature("F9")
def test_f09_thermal_headroom_heuristic_exact_thresholds_085_095_100(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    guards = android_static_inspector.check_telemetry_api_guards()
    assert guards["headroom_thresholds"], (
        "Thermal headroom heuristic must define exact 0.85 (LIGHT), 0.95 (MODERATE), 1.0 (SEVERE) thresholds"
    )
    summary = parse_junit_xml_dir(
        android_dir / "telemetry" / "build" / "test-results" / "testDebugUnitTest",
        feature="F9",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    matches = [
        tc
        for tc in summary.testcases
        if re.search(
            r"(effective|threshold|085|095|heuristic|light|moderate|severe)",
            tc.name,
            re.IGNORECASE,
        )
        and re.search(r"(thermal|headroom)", f"{tc.classname}.{tc.name}", re.IGNORECASE)
    ]
    assert matches, (
        f"Contract violation [F9]: Expected passing thermal headroom threshold tests; saw {[tc.name for tc in summary.testcases]}"
    )


@pytest.mark.tier2
@pytest.mark.feature("F9")
def test_f09_battery_min_value_sticky_fallback_and_tenths_celsius_conversion(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    guards = android_static_inspector.check_telemetry_api_guards()
    assert guards["battery_property_capacity"]
    assert guards["action_battery_changed"]
    assert guards["integer_min_value"], "Battery collector must handle Integer.MIN_VALUE fallback"
    assert guards["extra_temperature_tenths"], "Battery collector must convert EXTRA_TEMPERATURE / 10.0"

    summary = parse_junit_xml_dir(
        android_dir / "telemetry" / "build" / "test-results" / "testDebugUnitTest",
        feature="F9",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    matches = summary.matching_testcases(r"(battery|sticky|temperature)")
    assert matches


@pytest.mark.tier2
@pytest.mark.feature("F9")
def test_f09_captive_portal_internet_without_validated_marks_unvalidated(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    guards = android_static_inspector.check_telemetry_api_guards()
    assert guards["net_capability_internet"] and guards["net_capability_validated"]
    summary = parse_junit_xml_dir(
        android_dir / "telemetry" / "build" / "test-results" / "testDebugUnitTest",
        feature="F9",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    matches = summary.matching_testcases(r"(captive|validated|unvalidated|portal)")
    assert matches, (
        f"Contract violation [F9]: Expected passing captive-portal/validated test; saw {[tc.name for tc in summary.testcases]}"
    )


@pytest.mark.tier2
@pytest.mark.feature("F9")
def test_f09_monotonic_timing_handles_zero_duration_without_nan_or_infinity(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    guards = android_static_inspector.check_telemetry_api_guards()
    assert guards["elapsed_realtime_nanos"]
    assert not guards["uses_current_time_millis_for_latency"], (
        "Contract violation [F9]: Telemetry timing must use monotonic elapsedRealtimeNanos, "
        "not currentTimeMillis subtraction."
    )

    tel_sources = android_static_inspector.read_module_sources("telemetry", "main")
    timing_texts = [
        strip_kotlin_comments(txt)
        for path, txt in tel_sources.items()
        if re.search(
            r"(elapsedRealtimeNanos|tokensPerSec|tokPerSec|ttft|latency|timer|metric)",
            txt,
            re.IGNORECASE,
        )
    ]
    assert timing_texts, "Contract violation [F9]: Missing timing/latency source file in :telemetry/src/main"
    timing_src = "\n".join(timing_texts)
    assert re.search(
        r"(?:coerceAtLeast\s*\(|maxOf\s*\(|(?:>|<=|==)\s*0(?:L|\.0[fFdD]?)?\b|isFinite\s*\(|isNaN\s*\(|isInfinite\s*\()",
        timing_src,
    ), (
        "Contract violation [F9]: `:telemetry` timing/TPS code must explicitly guard zero-duration "
        "divisions (`coerceAtLeast`, `> 0`, `<= 0`, `== 0`, `maxOf`, `isFinite`/`isNaN`) to prevent NaN/Infinity."
    )

    summary = parse_junit_xml_dir(
        android_dir / "telemetry" / "build" / "test-results" / "testDebugUnitTest",
        feature="F9",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    matches = summary.matching_testcases(
        r"(timing|timer|monotonic|tps|tok.*sec|latency|ttft|zero.?duration|nan|infinit)"
    )
    assert matches, (
        "Contract violation [F9]: Expected passing `:telemetry` monotonic timing / zero-duration / TPS JUnit test; "
        f"saw {[f'{tc.classname}.{tc.name}' for tc in summary.testcases]}"
    )


# =============================================================================
# Feature F10 Boundaries (5 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F10")
def test_f10_exact_memory_boundary_511mb_vs_512mb(
    router_adapter: RouterCoreAdapter,
) -> None:
    prompt, base = router_adapter.find_prompt_in_p_cloud_band(0.0, 0.24)
    assert base["target"] == "LOCAL"
    dec_511 = router_adapter.route(
        prompt,
        privacy_mode="strict_local",
        device_context=make_device_context(avail_mem_mb=511, low_memory=False),
    )
    dec_512 = router_adapter.route(
        prompt,
        privacy_mode="strict_local",
        device_context=make_device_context(avail_mem_mb=512, low_memory=False),
    )
    assert dec_511["target"] == "CLOUD"
    assert dec_511["primary_reason"] == "LOW_MEMORY_OFFLOAD_CLOUD"
    assert dec_512["target"] == "LOCAL"
    assert dec_512["primary_reason"] != "LOW_MEMORY_OFFLOAD_CLOUD"


@pytest.mark.tier2
@pytest.mark.feature("F10")
def test_f10_exact_battery_15_vs_16_charging_override_and_256_token_gate(
    router_adapter: RouterCoreAdapter,
) -> None:
    p_257 = _pad_local_transform_exact_chars(1028)  # 257 tokens > 256
    p_256 = _pad_local_transform_exact_chars(1024)  # 256 tokens <= 256

    base_257 = router_adapter.route(p_257, device_context=make_device_context())
    base_256 = router_adapter.route(p_256, device_context=make_device_context())
    assert base_257["p_cloud"] < 0.25, f"Precondition failed: p_cloud={base_257['p_cloud']} >= 0.25"
    assert base_256["p_cloud"] < 0.25, f"Precondition failed: p_cloud={base_256['p_cloud']} >= 0.25"

    # (a) 15% not charging, 257 tokens -> CLOUD
    dec_15 = router_adapter.route(
        p_257, device_context=make_device_context(battery_level_pct=15, is_charging=False)
    )
    assert dec_15["target"] == "CLOUD" and dec_15["primary_reason"] == "LOW_BATTERY_OFFLOAD_CLOUD"

    # (b) 16% not charging, 257 tokens -> LOCAL
    dec_16 = router_adapter.route(
        p_257, device_context=make_device_context(battery_level_pct=16, is_charging=False)
    )
    assert dec_16["target"] == "LOCAL" and dec_16["primary_reason"] != "LOW_BATTERY_OFFLOAD_CLOUD"

    # (c) 10% charging -> LOCAL
    dec_chg = router_adapter.route(
        p_257,
        device_context=make_device_context(battery_level_pct=10, is_charging=True, power_save_mode=False),
    )
    assert dec_chg["target"] == "LOCAL"

    # (d) 10% not charging, 256 tokens (<= 256) -> LOCAL
    dec_small = router_adapter.route(
        p_256,
        device_context=make_device_context(battery_level_pct=10, is_charging=False, power_save_mode=False),
    )
    assert dec_small["target"] == "LOCAL"

    # (e) 0% -> CLOUD; -1 (unknown) -> LOCAL
    dec_zero = router_adapter.route(
        p_257, device_context=make_device_context(battery_level_pct=0, is_charging=False)
    )
    assert dec_zero["target"] == "CLOUD" and dec_zero["primary_reason"] == "LOW_BATTERY_OFFLOAD_CLOUD"

    dec_unk = router_adapter.route(
        p_257, device_context=make_device_context(battery_level_pct=-1, is_charging=False)
    )
    assert dec_unk["target"] == "LOCAL"


@pytest.mark.tier2
@pytest.mark.feature("F10")
def test_f10_exact_context_window_boundary_768_vs_769_tokens(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    p_768 = _pad_local_transform_exact_chars(3072)  # 768.0 tokens
    p_769 = _pad_local_transform_exact_chars(3076)  # 769.0 tokens

    dec_768 = router_adapter.route(p_768, device_context=healthy_device_context)
    dec_769 = router_adapter.route(p_769, device_context=healthy_device_context)

    assert dec_768["primary_reason"] != "PROMPT_TOO_LONG_FOR_LOCAL"
    if dec_768["estimated_tokens"] is not None:
        assert dec_768["estimated_tokens"] <= 768
    if dec_768["p_cloud"] <= 0.38:
        assert dec_768["target"] == "LOCAL"
    elif dec_768["p_cloud"] < 0.62:
        assert dec_768["target"] == "LOCAL_THEN_CASCADE"

    assert dec_769["target"] == "CLOUD"
    assert dec_769["primary_reason"] == "PROMPT_TOO_LONG_FOR_LOCAL"
    if dec_769["estimated_tokens"] is not None:
        assert dec_769["estimated_tokens"] > 768


@pytest.mark.tier2
@pytest.mark.feature("F10")
def test_f10_poor_network_250_vs_251_kbps_zero_unknown_and_freshness_override(
    router_adapter: RouterCoreAdapter,
) -> None:
    p_mod, _ = router_adapter.find_prompt_in_p_cloud_band(0.625, 0.765, max_freshness=0.64)

    dec_250 = router_adapter.route(p_mod, device_context=make_device_context(downstream_kbps=250))
    all_250 = set(dec_250["reasons"]) | set(dec_250["warnings"])
    assert "POOR_NETWORK_LOCAL_BIAS" in all_250
    assert dec_250["target"] != "CLOUD"

    dec_251 = router_adapter.route(p_mod, device_context=make_device_context(downstream_kbps=251))
    assert "POOR_NETWORK_LOCAL_BIAS" not in (set(dec_251["reasons"]) | set(dec_251["warnings"]))
    assert dec_251["target"] == "CLOUD"

    dec_0 = router_adapter.route(p_mod, device_context=make_device_context(downstream_kbps=0))
    assert "POOR_NETWORK_LOCAL_BIAS" not in (set(dec_0["reasons"]) | set(dec_0["warnings"]))
    assert dec_0["target"] == "CLOUD"

    # Freshness override (p(CLOUD_FRESHNESS) >= 0.65) stays CLOUD even at 100 kbps
    p_fresh, _ = router_adapter.find_prompt_in_p_cloud_band(0.65, 1.0, min_freshness=0.65)
    dec_fresh = router_adapter.route(p_fresh, device_context=make_device_context(downstream_kbps=100))
    assert "POOR_NETWORK_LOCAL_BIAS" not in (set(dec_fresh["reasons"]) | set(dec_fresh["warnings"]))
    assert dec_fresh["target"] == "CLOUD"


@pytest.mark.tier2
@pytest.mark.feature("F10")
def test_f10_moderate_thermal_025_gate_and_strict_l2_l3_l4_precedence_order(
    router_adapter: RouterCoreAdapter,
) -> None:
    # (a) MODERATE thermal 0.25 gate
    ultra_local, base_ul = router_adapter.find_prompt_in_p_cloud_band(0.0, 0.24)
    assert base_ul["p_cloud"] < 0.25 and base_ul["target"] == "LOCAL"
    mod_dc = make_device_context(thermal_status="MODERATE", thermal_effective_status="MODERATE")
    assert router_adapter.route(ultra_local, device_context=mod_dc)["target"] == "LOCAL"

    mid_prompt, _ = router_adapter.find_prompt_in_p_cloud_band(0.26, 0.37)
    dec_mid_mod = router_adapter.route(mid_prompt, device_context=mod_dc)
    assert dec_mid_mod["target"] == "CLOUD"
    assert dec_mid_mod["primary_reason"] == "THERMAL_MODERATE_OFFLOAD_CLOUD"

    # (b) L2 > L3 & L4
    pii_prompt = "Summarize SSN 123-45-6789 urgently."
    hostile_unloaded = make_device_context(
        is_connected=False,
        is_validated=False,
        thermal_status="SEVERE",
        thermal_effective_status="SEVERE",
        low_memory=True,
        avail_mem_mb=128,
        local_is_loaded=False,
    )
    dec_l2_block = router_adapter.route(
        pii_prompt, privacy_mode="strict_local", device_context=hostile_unloaded
    )
    assert (
        dec_l2_block["target"] == "BLOCKED_PRIVACY_NO_LOCAL"
        or dec_l2_block["primary_reason"] == "BLOCKED_PRIVACY_NO_LOCAL"
    )
    hostile_loaded = make_device_context(
        is_connected=False,
        is_validated=False,
        thermal_status="SEVERE",
        thermal_effective_status="SEVERE",
        low_memory=True,
        avail_mem_mb=128,
        local_is_loaded=True,
    )
    dec_l2_local = router_adapter.route(
        pii_prompt, privacy_mode="strict_local", device_context=hostile_loaded
    )
    assert dec_l2_local["target"] == "LOCAL" and dec_l2_local["primary_reason"] == "PRIVACY_PII_FORCED_LOCAL"

    # (c) L3 > L4
    dec_l3 = router_adapter.route(ultra_local, privacy_mode="strict_local", device_context=hostile_loaded)
    assert dec_l3["target"] == "LOCAL" and dec_l3["primary_reason"] == "OFFLINE_FORCED_LOCAL"

    # (d) L4 internal order: unloaded > memory > thermal > battery
    dec_unloaded = router_adapter.route(
        ultra_local,
        device_context=make_device_context(
            local_is_loaded=False, low_memory=True, thermal_status="SEVERE", thermal_effective_status="SEVERE"
        ),
    )
    assert dec_unloaded["primary_reason"] == "LOCAL_ENGINE_UNAVAILABLE"

    dec_mem = router_adapter.route(
        ultra_local,
        device_context=make_device_context(
            local_is_loaded=True, avail_mem_mb=300, thermal_status="SEVERE", thermal_effective_status="SEVERE"
        ),
    )
    assert dec_mem["primary_reason"] == "LOW_MEMORY_OFFLOAD_CLOUD"

    dec_therm = router_adapter.route(
        _pad_local_transform_exact_chars(1028),
        device_context=make_device_context(
            local_is_loaded=True,
            avail_mem_mb=2048,
            thermal_status="SEVERE",
            thermal_effective_status="SEVERE",
            battery_level_pct=10,
            is_charging=False,
        ),
    )
    assert dec_therm["primary_reason"] == "THERMAL_SEVERE_OFFLOAD_CLOUD"


# =============================================================================
# Feature F11 Boundaries (5 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F11")
def test_f11_rejects_one_digit_flipped_invalid_luhn_iban_and_aba_checksums(
    router_adapter: RouterCoreAdapter,
) -> None:
    invalid_cases = [
        ("Card 4532-0151-1283-0367 declined", "CREDIT_CARD"),
        ("Card 3782-822463-10006 declined", "CREDIT_CARD"),
        ("IBAN DE89 3704 0044 0532 0130 01", "IBAN"),
        ("IBAN GB82 WEST 1234 5698 7654 33", "IBAN"),
        ("Routing number 021000022", "ABA_ROUTING"),
        ("Routing number 121000359", "ABA_ROUTING"),
    ]
    for text, forbidden_cat in invalid_cases:
        scan = router_adapter.scan_pii(text)
        assert forbidden_cat not in scan["categories"], (
            f"Invalid checksum falsely accepted as {forbidden_cat} on {text!r}: {scan}"
        )


@pytest.mark.tier2
@pytest.mark.feature("F11")
def test_f11_enforces_ssa_ssn_area_group_serial_exclusions_and_valid_boundaries(
    router_adapter: RouterCoreAdapter,
) -> None:
    invalid_ssns = (
        "SSN 000-45-6789",
        "SSN 666-45-6789",
        "SSN 900-45-6789",
        "SSN 999-45-6789",
        "SSN 123-00-6789",
        "SSN 123-45-0000",
    )
    for txt in invalid_ssns:
        scan = router_adapter.scan_pii(txt)
        assert "SSN" not in scan["categories"], f"Invalid SSA SSN falsely matched on {txt!r}"

    valid_boundaries = ("SSN 665-99-9999", "SSN 667-01-0001", "SSN 899-99-9999")
    for txt in valid_boundaries:
        scan = router_adapter.scan_pii(txt)
        assert "SSN" in scan["categories"], f"Valid boundary SSA SSN missed on {txt!r}"


@pytest.mark.tier2
@pytest.mark.feature("F11")
def test_f11_phone_scanner_immune_to_iso_timestamps_unix_epochs_and_versions(
    router_adapter: RouterCoreAdapter,
) -> None:
    safe_strings = (
        "Deployed at 2026-11-28T14:37:07Z",
        "Log 2026-11-28 14:37:07.123 warning",
        "epoch_sec=1732804627",
        "epoch_ms=1732804627123",
        "Window 2025-01-01 to 2026-12-31",
        "Build 35.0.0-20261128",
    )
    for txt in safe_strings:
        scan = router_adapter.scan_pii(txt)
        assert "PHONE" not in scan["categories"], (
            f"Timestamp/epoch/version string falsely matched PHONE on {txt!r}: {scan}"
        )


@pytest.mark.tier2
@pytest.mark.feature("F11")
def test_f11_ipv4_octet_bounds_and_unlabeled_date_or_street_non_triggers(
    router_adapter: RouterCoreAdapter,
) -> None:
    bad_ips = router_adapter.scan_pii("Hosts 256.0.0.1, 192.168.1.999, and 999.999.999.999")
    assert "IP_ADDRESS" not in bad_ips["categories"]

    good_ips = router_adapter.scan_pii("Endpoints 0.0.0.0 and 255.255.255.255")
    ip_matches = [m for m in good_ips["matches"] if m["category"] == "IP_ADDRESS"]
    assert len(ip_matches) == 2

    unlabeled_date = router_adapter.scan_pii(
        "The project started on 1990-05-14 and finished on 05/14/1990."
    )
    assert "DOB_LABELED" not in unlabeled_date["categories"]

    unlabeled_street = router_adapter.scan_pii("Let us walk down Main Street after lunch.")
    assert "ADDRESS_LABELED" not in unlabeled_street["categories"]


@pytest.mark.tier2
@pytest.mark.feature("F11")
def test_f11_deterministic_overlap_resolution_longest_span_wins_zero_overlap(
    router_adapter: RouterCoreAdapter,
    kotlin_router_runner: KotlinRouterRunner,
    healthy_device_context: dict[str, Any],
) -> None:
    cases = [
        ("Pay 4532015112830366 now", "CREDIT_CARD"),
        ("Transfer DE89370400440532013000 now", "IBAN"),
        ("Contact user.123-45-6789@example.com today", "EMAIL"),
        ("Address: 742 Evergreen Terrace, Springfield, IL 62704", "ADDRESS_LABELED"),
    ]
    for text, expected_cat in cases:
        scan1 = router_adapter.scan_pii(text)
        scan2 = router_adapter.scan_pii(text)
        assert scan1["matches"] == scan2["matches"]
        spans = [m for m in scan1["matches"] if m["start"] is not None and m["end"] is not None]
        assert len(spans) == 1, f"Expected single longest winning span on {text!r}, got {spans}"
        assert spans[0]["category"] == expected_cat

        py_dec = router_adapter.route(
            text, privacy_mode="redact_then_cloud", device_context=healthy_device_context
        )
        kt_dec = kotlin_router_runner.run_single(
            text, privacy_mode="redact_then_cloud", device_context=healthy_device_context
        )
        assert py_dec["sanitized_query"] == kt_dec["sanitized_query"]


# =============================================================================
# Feature F12 Boundaries (6 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F12")
def test_f12_boundary_adjacent_and_punctuation_wrapped_pii_spans(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    query = '(alice@example.com),[bob@example.com];<carol@example.com>"123-45-6789"!'
    dec = router_adapter.route(
        query, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    assert dec["sanitized_query"] == (
        '([REDACTED_EMAIL_1]),[[REDACTED_EMAIL_2]];<[REDACTED_EMAIL_3]>"[REDACTED_SSN_1]"!'
    )


@pytest.mark.tier2
@pytest.mark.feature("F12")
def test_f12_boundary_overlapping_span_longest_match_precedence(
    router_adapter: RouterCoreAdapter,
    kotlin_router_runner: KotlinRouterRunner,
    healthy_device_context: dict[str, Any],
) -> None:
    jwt = (
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4ifQ."
        "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    )
    sk_key = "sk-proj-12345678901234567890123456789012"
    query = f"Verify token {jwt} and key {sk_key}"
    py = router_adapter.route(
        query, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    kt = kotlin_router_runner.run_single(
        query, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    sanitized = py["sanitized_query"] or ""
    assert "[REDACTED_API_KEY_1]" in sanitized
    assert "[REDACTED_API_KEY_2]" in sanitized
    assert jwt not in sanitized and sk_key not in sanitized
    assert "eyJhbGciOi" not in sanitized
    assert sanitized == kt["sanitized_query"]


@pytest.mark.tier2
@pytest.mark.feature("F12")
def test_f12_boundary_already_redacted_mixed_with_new_raw_pii(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    query = "Previous ticket [REDACTED_EMAIL_1] was escalated to newuser@example.org for urgent review."
    pass1 = router_adapter.route(
        query, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    s1 = pass1["sanitized_query"] or ""
    assert "[REDACTED_EMAIL_1]" in s1
    assert "newuser@example.org" not in s1
    assert "[REDACTED_[REDACTED" not in s1

    pass2 = router_adapter.route(
        s1, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    s2 = pass2["sanitized_query"] if pass2["sanitized_query"] is not None else s1
    assert s2 == s1
    assert pass2["has_high_risk_pii"] is False


@pytest.mark.tier2
@pytest.mark.feature("F12")
def test_f12_boundary_query_consisting_solely_of_redacted_placeholders_in_planner(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
) -> None:
    backend, _mock_openai, mock_search = clean_backend_mocks
    resp = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/research",
        body={"query": "[REDACTED_EMAIL_1] [REDACTED_SSN_1] [REDACTED_API_KEY_1]"},
    )
    assert resp.status != 500, f"Backend crashed with HTTP 500 on placeholder-only query: {resp.raw_body!r}"
    sub_queries: list[str] = []
    if resp.status == 200:
        assert resp.json_body["search_status"] in ("skipped", "degraded")
        sub_queries = list(resp.json_body.get("sub_queries") or [])
    else:
        assert_structured_error_envelope(resp, expected_statuses=(400, 422))

    for q in list(mock_search.captured_search_queries()) + sub_queries:
        assert "[REDACTED_" not in q and "REDACTED_" not in q, (
            f"Placeholder leaked into search/sub_queries on placeholder-only query: {q!r}"
        )


@pytest.mark.tier2
@pytest.mark.feature("F12")
def test_f12_boundary_unicode_and_multibyte_offsets_preserved_during_redaction(
    router_adapter: RouterCoreAdapter,
    kotlin_router_runner: KotlinRouterRunner,
    healthy_device_context: dict[str, Any],
) -> None:
    query = "🚀 Résumé für Müller — contact alice@example.com — 日本語テキスト SSN 123-45-6789 ✅"
    expected = "🚀 Résumé für Müller — contact [REDACTED_EMAIL_1] — 日本語テキスト SSN [REDACTED_SSN_1] ✅"

    py = router_adapter.route(
        query, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    kt = kotlin_router_runner.run_single(
        query, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    assert py["sanitized_query"] == expected
    assert kt["sanitized_query"] == expected


@pytest.mark.tier2
@pytest.mark.feature("F12")
def test_f12_boundary_non_pii_lookalikes_not_redacted_preserves_text(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    query = (
        "Timestamp 2026-11-28T14:30:00Z, bad card 4111-1111-1111-1112, "
        "invalid SSNs 000-12-3456 666-12-3456 900-12-3456, "
        "bad IBAN DE89370400440532013001, bad ABA 021000022, build v1.2.3.4."
    )
    dec = router_adapter.route(
        query, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    sanitized = dec["sanitized_query"] if dec["sanitized_query"] is not None else query
    assert "[REDACTED_" not in sanitized
    assert sanitized == query
    assert dec["has_high_risk_pii"] is False


# =============================================================================
# Feature F13 Boundaries (6 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F13")
def test_f13_boundary_strict_local_pii_overrides_severe_thermal_low_ram_and_long_context(
    router_adapter: RouterCoreAdapter,
) -> None:
    long_pii_prompt = _pad_exact_chars("Analyze account for SSN 123-45-6789:", 3700)
    hostile_dc = make_device_context(
        thermal_status="SEVERE",
        thermal_effective_status="SEVERE",
        low_memory=True,
        avail_mem_mb=128,
        battery_level_pct=5,
        is_charging=False,
        power_save_mode=True,
        local_is_loaded=True,
        is_connected=True,
        is_validated=True,
    )
    dec = router_adapter.route(
        long_pii_prompt, privacy_mode="strict_local", device_context=hostile_dc
    )
    assert dec["target"] == "LOCAL"
    assert dec["primary_reason"] == "PRIVACY_PII_FORCED_LOCAL"


@pytest.mark.tier2
@pytest.mark.feature("F13")
def test_f13_boundary_strict_local_pii_with_unloaded_local_overrides_l4_offload_to_block(
    router_adapter: RouterCoreAdapter,
) -> None:
    query = "Rotate token ghp_1234567890abcdefghijklmnopqrstuvwxyz immediately and check 2026 CVEs."
    hostile_unloaded = make_device_context(
        thermal_status="SEVERE",
        thermal_effective_status="SEVERE",
        low_memory=True,
        avail_mem_mb=128,
        battery_level_pct=5,
        is_charging=False,
        local_is_loaded=False,
        is_connected=True,
        is_validated=True,
    )
    dec = router_adapter.route(
        query, privacy_mode="strict_local", device_context=hostile_unloaded
    )
    assert dec["target"] != "CLOUD"
    assert (
        dec["target"] == "BLOCKED_PRIVACY_NO_LOCAL"
        or dec["primary_reason"] == "BLOCKED_PRIVACY_NO_LOCAL"
    )


@pytest.mark.tier2
@pytest.mark.feature("F13")
def test_f13_boundary_redact_then_cloud_with_offline_network_forces_local_at_l3(
    router_adapter: RouterCoreAdapter,
) -> None:
    query = "Compare latest 2026 stock news for alice@example.com"
    offline_dc = make_device_context(
        is_connected=False, is_validated=False, transport="NONE", downstream_kbps=0, local_is_loaded=True
    )
    dec = router_adapter.route(
        query, privacy_mode="redact_then_cloud", device_context=offline_dc
    )
    assert dec["target"] == "LOCAL"
    assert dec["primary_reason"] == "OFFLINE_FORCED_LOCAL"


@pytest.mark.tier2
@pytest.mark.feature("F13")
def test_f13_boundary_redact_then_cloud_for_local_transform_prompt_stays_local(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    query = "Rewrite this sentence more politely: Hi alice@example.com, thanks for sending the notes."
    dec = router_adapter.route(
        query, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    assert dec["target"] == "LOCAL"
    assert "EMAIL" in dec["pii_categories"]


@pytest.mark.tier2
@pytest.mark.feature("F13")
def test_f13_boundary_invalid_privacy_mode_rejected_with_structured_422_envelope(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
    healthy_device_context: dict[str, Any],
) -> None:
    backend, _, _ = clean_backend_mocks
    resp = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/route/explain",
        body={
            "query": "Summarize this note",
            "privacy_mode": "yolo_unrestricted",
            "device_context": healthy_device_context,
        },
    )
    assert_structured_error_envelope(
        resp, expected_statuses=(400, 422), expected_retryable=False
    )


@pytest.mark.tier2
@pytest.mark.feature("F13")
def test_f13_boundary_strict_local_blocks_cascade_escalation_on_pii_prompt(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    refusal = "I cannot answer this because my knowledge cutoff predates recent updates."
    # Positive control: same refusal MUST escalate when cloud is allowed on a clean query
    baseline_casc = router_adapter.evaluate_cascade(
        "Explain whether account qualifies under new rules",
        refusal,
        privacy_mode="allow_cloud",
        pii_has_high_risk=False,
        device_context=healthy_device_context,
    )
    assert baseline_casc["should_escalate"] is True, (
        f"Positive control failed: refusal cue did not trigger escalation when cloud allowed: {baseline_casc}"
    )

    query = "Explain whether account alice@example.com SSN 123-45-6789 qualifies under new rules"
    dec = router_adapter.route(
        query,
        privacy_mode="strict_local",
        device_context=healthy_device_context,
        enable_cascade=True,
    )
    assert dec["target"] == "LOCAL"
    assert dec["primary_reason"] == "PRIVACY_PII_FORCED_LOCAL"

    casc = router_adapter.evaluate_cascade(
        query,
        refusal,
        privacy_mode="strict_local",
        pii_has_high_risk=True,
        device_context=healthy_device_context,
    )
    assert casc["should_escalate"] is False
    assert casc["decision"] != "ESCALATE_CLOUD"
