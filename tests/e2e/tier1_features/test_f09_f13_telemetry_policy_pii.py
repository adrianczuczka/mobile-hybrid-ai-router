"""Tier 1 Feature Coverage Tests: F9 (Telemetry), F10 (Policy), F11 (PII Detector), F12 (Redaction), F13 (Privacy Modes).

27 opaque-box happy-path contract tests:
- F9:  5 tests
- F10: 6 tests
- F11: 5 tests
- F12: 6 tests
- F13: 5 tests
"""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any, Callable

import pytest

from tests.e2e.harness import (
    PII_CATEGORIES,
    PRIVACY_MODES,
    AndroidSourceContractInspector,
    GradleRunner,
    HttpSseClient,
    KotlinRouterRunner,
    LiveBackendProcess,
    MockOpenAIServer,
    MockSearchAndSsrfServer,
    RouterCoreAdapter,
    compute_quantile,
    extract_route_fields,
    load_json,
    make_device_context,
    parse_junit_xml_dir,
    require_path,
    validate_json_with_schema,
)


def _pad_local_prompt_to_exact_chars(prefix: str, target_len: int) -> str:
    """Create a clean quoted local-transform prompt of exact trimmed character length."""
    filler = " Please update the sprint checklist and review the release notes before Friday afternoon."
    suffix = '"'
    text = f'{prefix}\n"' if not prefix.endswith('"') else prefix
    while len(text) + len(filler) + len(suffix) <= target_len:
        text += filler
    rem = target_len - len(text) - len(suffix)
    if rem > 0:
        text += (" " + "a" * (rem - 1)) if rem >= 2 else "a"
    out = (text + suffix).strip()
    assert len(out) == target_len
    return out


# =============================================================================
# Feature F9: Real Android Hardware & Network Telemetry Collector (5 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F9")
def test_f09_telemetry_gradle_unit_and_robolectric_suite_passes(
    gradle_runner: GradleRunner,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    summary = parse_junit_xml_dir(
        android_dir / "telemetry" / "build" / "test-results" / "testDebugUnitTest",
        feature="F9",
    )
    assert summary.total_tests >= 5
    assert summary.failures == 0
    assert summary.errors == 0
    assert summary.skipped == 0


@pytest.mark.tier1
@pytest.mark.feature("F9")
def test_f09_device_context_dto_validates_against_shared_schema_and_api(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
    healthy_device_context: dict[str, Any],
    shared_dir: pathlib.Path,
) -> None:
    backend, _, _ = clean_backend_mocks
    schemas_dir = require_path(shared_dir / "schemas", "F9", "shared/schemas directory")
    dc_schemas = [
        p
        for p in sorted(schemas_dir.glob("*.json"))
        if any(k in p.name.lower() for k in ("device", "telemetry", "api"))
    ]
    assert dc_schemas, f"No device/telemetry/api schema found under {schemas_dir}"
    for sp in dc_schemas:
        if "device_context" in sp.name.lower():
            validate_json_with_schema(healthy_device_context, sp, feature="F9")

    resp = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/route/explain",
        body={
            "query": "Define TCP handshake briefly.",
            "privacy_mode": "strict_local",
            "device_context": healthy_device_context,
            "enable_cascade": True,
        },
    )
    assert resp.status == 200, f"API rejected valid DeviceContext DTO: {resp.raw_body!r}"
    dec = extract_route_fields(resp.json_body)
    assert dec["target"] in ("LOCAL", "CLOUD", "LOCAL_THEN_CASCADE")


@pytest.mark.tier1
@pytest.mark.feature("F9")
def test_f09_telemetry_collectors_bind_real_android_apis_and_monotonic_nanos(
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    guards = android_static_inspector.check_telemetry_api_guards()
    assert guards["battery_property_capacity"], "Missing BatteryManager.BATTERY_PROPERTY_CAPACITY"
    assert guards["get_thermal_headroom"], "Missing PowerManager.getThermalHeadroom"
    assert guards["net_capability_internet"], "Missing NET_CAPABILITY_INTERNET"
    assert guards["net_capability_validated"], "Missing NET_CAPABILITY_VALIDATED captive-portal check"
    assert guards["activity_manager_memory"], "Missing ActivityManager.getMemoryInfo"
    assert guards["debug_total_pss"], "Missing Debug.MemoryInfo.totalPss"
    assert guards["elapsed_realtime_nanos"], "Missing monotonic SystemClock.elapsedRealtimeNanos"


@pytest.mark.tier1
@pytest.mark.feature("F9")
def test_f09_production_android_code_never_uses_dead_trim_memory_running_callbacks(
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    violations = android_static_inspector.find_dead_trim_memory_usage()
    assert not violations, (
        f"Contract violation [F9]: Dead `TRIM_MEMORY_RUNNING_*` callbacks found in: {violations}"
    )


@pytest.mark.tier1
@pytest.mark.feature("F9")
def test_f09_connectivity_collector_unregisters_network_callback_on_cleanup(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    guards = android_static_inspector.check_telemetry_api_guards()
    assert guards["unregister_network_callback"], (
        "Contract violation [F9]: Connectivity collector must invoke `unregisterNetworkCallback` on cleanup."
    )
    summary = parse_junit_xml_dir(
        android_dir / "telemetry" / "build" / "test-results" / "testDebugUnitTest",
        feature="F9",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    matches = summary.matching_testcases(r"(connect|network|captive|callback)")
    assert matches, (
        f"Contract violation [F9]: Expected passing connectivity test in `:telemetry`; saw {[tc.name for tc in summary.testcases]}"
    )


# =============================================================================
# Feature F10: Telemetry-Aware Routing Policy Engine (6 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F10")
def test_f10_policy_defaults_artifact_matches_documented_thresholds(
    shared_dir: pathlib.Path,
) -> None:
    policy_path = require_path(
        shared_dir / "router_model" / "policy_defaults_v1.json",
        "F10",
        "shared/router_model/policy_defaults_v1.json",
    )
    policy = load_json(policy_path)
    assert isinstance(policy, dict)
    def _find_exact_numeric(d: Any, exact_keys: tuple[str, ...]) -> float | None:
        if isinstance(d, dict):
            for target_key in exact_keys:
                for k, v in d.items():
                    if (
                        k.lower() == target_key.lower()
                        and isinstance(v, (int, float))
                        and not isinstance(v, bool)
                    ):
                        return float(v)
            for v in d.values():
                nested = _find_exact_numeric(v, exact_keys)
                if nested is not None:
                    return nested
        elif isinstance(d, list):
            for item in d:
                nested = _find_exact_numeric(item, exact_keys)
                if nested is not None:
                    return nested
        return None

    min_ram = _find_exact_numeric(policy, ("min_free_ram_mb",))
    low_bat = _find_exact_numeric(policy, ("low_battery_pct",))
    low_bat_p = _find_exact_numeric(policy, ("low_battery_p_cloud", "low_battery_min_p_cloud"))
    low_bat_tok = _find_exact_numeric(policy, ("low_battery_token_threshold", "low_battery_min_tokens"))
    therm_mod_p = _find_exact_numeric(policy, ("thermal_moderate_p_cloud",))
    max_tok = _find_exact_numeric(policy, ("max_local_input_tokens",))
    poor_kbps = _find_exact_numeric(policy, ("poor_network_max_kbps",))
    poor_fresh = _find_exact_numeric(policy, ("poor_network_freshness_override",))
    poor_boost = _find_exact_numeric(policy, ("poor_network_threshold_boost",))
    casc_thresh = _find_exact_numeric(policy, ("escalate_threshold", "cascade_threshold"))
    max_hops = _find_exact_numeric(policy, ("max_cascade_hops",))

    assert min_ram == pytest.approx(512.0, abs=1e-6), f"Expected min_free_ram_mb=512 in {policy}"
    assert low_bat == pytest.approx(15.0, abs=1e-6), f"Expected low_battery_pct=15 in {policy}"
    assert low_bat_p == pytest.approx(0.25, abs=1e-6), f"Expected low_battery_p_cloud=0.25 in {policy}"
    assert low_bat_tok == pytest.approx(256.0, abs=1e-6), f"Expected low_battery_token_threshold=256 in {policy}"
    assert therm_mod_p == pytest.approx(0.25, abs=1e-6), f"Expected thermal_moderate_p_cloud=0.25 in {policy}"
    assert max_tok == pytest.approx(768.0, abs=1e-6), f"Expected max_local_input_tokens=768 in {policy}"
    assert poor_kbps == pytest.approx(250.0, abs=1e-6), f"Expected poor_network_max_kbps=250 in {policy}"
    assert poor_fresh == pytest.approx(0.65, abs=1e-6), f"Expected poor_network_freshness_override=0.65 in {policy}"
    assert poor_boost == pytest.approx(0.15, abs=1e-6), f"Expected poor_network_threshold_boost=0.15 in {policy}"
    assert casc_thresh == pytest.approx(0.50, abs=1e-6), f"Expected escalate_threshold=0.50 in {policy}"
    assert max_hops == pytest.approx(1.0, abs=1e-6), f"Expected max_cascade_hops=1 in {policy}"


@pytest.mark.tier1
@pytest.mark.feature("F10")
def test_f10_offline_and_captive_portal_force_local_with_staleness_warning(
    router_adapter: RouterCoreAdapter,
) -> None:
    prompt = "What are the latest 2026 breaking space exploration news headlines today?"
    offline_dc = make_device_context(
        is_connected=False, is_validated=False, transport="NONE", downstream_kbps=0, local_is_loaded=True
    )
    captive_dc = make_device_context(
        is_connected=True, is_validated=False, transport="WIFI", downstream_kbps=15000, local_is_loaded=True
    )

    for label, dc in (("offline", offline_dc), ("captive_portal", captive_dc)):
        dec = router_adapter.route(prompt, privacy_mode="strict_local", device_context=dc)
        assert dec["target"] == "LOCAL", f"[{label}] expected LOCAL, got {dec}"
        assert dec["primary_reason"] == "OFFLINE_FORCED_LOCAL", f"[{label}] wrong reason: {dec}"
        assert "STALE_OR_LIMITED_OFFLINE" in dec["warnings"], (
            f"[{label}] missing STALE_OR_LIMITED_OFFLINE warning: {dec['warnings']}"
        )


@pytest.mark.tier1
@pytest.mark.feature("F10")
def test_f10_local_engine_unloaded_offloads_to_cloud(
    router_adapter: RouterCoreAdapter,
) -> None:
    prompt, base_dec = router_adapter.find_prompt_in_p_cloud_band(0.0, 0.24)
    assert base_dec["target"] == "LOCAL", f"Baseline healthy decision expected LOCAL: {base_dec}"
    dc = make_device_context(local_is_loaded=False)
    dec = router_adapter.route(prompt, privacy_mode="strict_local", device_context=dc)
    assert dec["target"] == "CLOUD"
    assert dec["primary_reason"] == "LOCAL_ENGINE_UNAVAILABLE"


@pytest.mark.tier1
@pytest.mark.feature("F10")
def test_f10_low_memory_and_severe_thermal_offload_to_cloud(
    router_adapter: RouterCoreAdapter,
) -> None:
    prompt, base_dec = router_adapter.find_prompt_in_p_cloud_band(0.0, 0.24)
    assert base_dec["target"] == "LOCAL", f"Baseline healthy decision expected LOCAL: {base_dec}"
    cases = [
        (make_device_context(avail_mem_mb=300, low_memory=False), "LOW_MEMORY_OFFLOAD_CLOUD"),
        (make_device_context(avail_mem_mb=2048, low_memory=True), "LOW_MEMORY_OFFLOAD_CLOUD"),
        (make_device_context(thermal_status="SEVERE", thermal_effective_status="SEVERE"), "THERMAL_SEVERE_OFFLOAD_CLOUD"),
        (make_device_context(thermal_status="CRITICAL", thermal_effective_status="CRITICAL"), "THERMAL_SEVERE_OFFLOAD_CLOUD"),
    ]
    for dc, expected_reason in cases:
        dec = router_adapter.route(prompt, privacy_mode="strict_local", device_context=dc)
        assert dec["target"] == "CLOUD", f"Expected CLOUD for {expected_reason}, got {dec}"
        assert dec["primary_reason"] == expected_reason


@pytest.mark.tier1
@pytest.mark.feature("F10")
def test_f10_low_battery_and_power_save_offload_heavy_prompt_to_cloud(
    router_adapter: RouterCoreAdapter,
) -> None:
    heavy_local_prompt = _pad_local_prompt_to_exact_chars(
        "Proofread and polish grammar for this short internal team status draft:", 1200
    )
    base_dec = router_adapter.route(
        heavy_local_prompt, privacy_mode="strict_local", device_context=make_device_context()
    )
    assert base_dec["target"] == "LOCAL" and base_dec["p_cloud"] < 0.25, (
        f"Baseline healthy decision expected LOCAL with p_cloud < 0.25: {base_dec}"
    )

    low_bat_dc = make_device_context(battery_level_pct=10, is_charging=False, power_save_mode=False)
    power_save_dc = make_device_context(battery_level_pct=80, is_charging=False, power_save_mode=True)

    for dc in (low_bat_dc, power_save_dc):
        dec = router_adapter.route(heavy_local_prompt, privacy_mode="strict_local", device_context=dc)
        assert dec["target"] == "CLOUD"
        assert dec["primary_reason"] == "LOW_BATTERY_OFFLOAD_CLOUD"


@pytest.mark.tier1
@pytest.mark.feature("F10")
def test_f10_context_window_guard_offloads_prompt_over_768_tokens(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    long_prompt = _pad_local_prompt_to_exact_chars(
        "Proofread and polish grammar for this short internal team status draft:", 3200
    )
    dec = router_adapter.route(
        long_prompt, privacy_mode="strict_local", device_context=healthy_device_context
    )
    assert dec["target"] == "CLOUD"
    assert dec["primary_reason"] == "PROMPT_TOO_LONG_FOR_LOCAL"
    if dec["estimated_tokens"] is not None:
        assert dec["estimated_tokens"] > 768


# =============================================================================
# Feature F11: On-Device Checksum-Validated PII Detector (5 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F11")
def test_f11_pii_rules_artifact_declares_all_10_categories_and_portable_regexes(
    shared_dir: pathlib.Path,
) -> None:
    rules_path = require_path(
        shared_dir / "router_model" / "pii_rules_v1.json",
        "F11",
        "shared/router_model/pii_rules_v1.json",
    )
    rules_doc = load_json(rules_path)
    rules = rules_doc if isinstance(rules_doc, list) else rules_doc.get("rules", [])
    assert isinstance(rules, list) and len(rules) >= 10

    declared_categories = {
        str(r.get("category") or r.get("type") or "").upper() for r in rules if isinstance(r, dict)
    }
    assert set(PII_CATEGORIES).issubset(declared_categories), (
        f"Missing PII categories: {set(PII_CATEGORIES) - declared_categories}"
    )

    validators_seen: set[str] = set()
    risks_seen: set[str] = set()
    for rule in rules:
        pat = rule.get("pattern") or rule.get("regex")
        assert isinstance(pat, str) and pat
        re.compile(pat)
        assert "(?P<" not in pat, f"Non-portable Python named group `(?P<` in {pat!r}"
        assert "(?#" not in pat, f"Non-portable regex comment `(?#` in {pat!r}"
        assert "*+" not in pat and "++" not in pat, f"Non-portable possessive quantifier in {pat!r}"
        validator = rule.get("validator") or rule.get("checksum")
        if isinstance(validator, str) and validator:
            validators_seen.add(validator.lower())
        risk = rule.get("risk_tier") or rule.get("risk") or rule.get("tier")
        if isinstance(risk, str) and risk:
            risks_seen.add(risk.upper())

    for req_val in ("luhn", "iban_mod97", "aba_mod10", "ssn_ssa_valid"):
        assert any(req_val in v for v in validators_seen), (
            f"Missing checksum validator `{req_val}` in pii_rules_v1.json ({validators_seen})"
        )
    assert "HIGH" in risks_seen and "MEDIUM" in risks_seen


@pytest.mark.tier1
@pytest.mark.feature("F11")
def test_f11_detects_checksum_validated_credit_card_iban_aba_and_ssn(
    router_adapter: RouterCoreAdapter,
) -> None:
    cases = [
        ("Charge Visa 4532-0151-1283-0366 or Amex 3782-822463-10005.", "CREDIT_CARD", 2),
        ("Wire to DE89 3704 0044 0532 0130 00 or GB82 WEST 1234 5698 7654 32.", "IBAN", 2),
        ("Direct deposit routing number 021000021 for payroll.", "ABA_ROUTING", 1),
        ("Tax form SSN: 123-45-6789.", "SSN", 1),
    ]
    for text, expected_cat, expected_count in cases:
        scan = router_adapter.scan_pii(text)
        assert scan["has_high_risk"] is True, f"Expected high-risk PII for {text!r}: {scan}"
        cat_matches = [m for m in scan["matches"] if m["category"] == expected_cat]
        assert len(cat_matches) == expected_count, (
            f"Expected {expected_count} {expected_cat} matches in {text!r}, got {cat_matches}"
        )


@pytest.mark.tier1
@pytest.mark.feature("F11")
def test_f11_detects_api_keys_aws_github_jwt_and_pem_secrets(
    router_adapter: RouterCoreAdapter,
) -> None:
    secrets = [
        "Key: sk-proj-abcdefghijklmnopqrstuvwxyz0123456789",
        "Token: ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        "AWS: AKIAIOSFODNN7EXAMPLE",
        "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAtest\n-----END RSA PRIVATE KEY-----",
    ]
    for secret_text in secrets:
        scan = router_adapter.scan_pii(secret_text)
        assert scan["has_high_risk"] is True, f"Failed to flag secret as HIGH risk: {secret_text!r}"
        assert "API_KEY" in scan["categories"], (
            f"Expected API_KEY category for {secret_text!r}, got {scan['categories']}"
        )


@pytest.mark.tier1
@pytest.mark.feature("F11")
def test_f11_detects_email_phone_ip_labeled_dob_and_labeled_address(
    router_adapter: RouterCoreAdapter,
) -> None:
    cases = [
        ("Email jane.doe+work@example-corp.org today.", "EMAIL", 1),
        ("Call +1 (415) 555-0192 or 212-555-0147.", "PHONE", 2),
        ("Nodes 203.0.113.42 and 2001:0db8:85a3:0000:0000:8a2e:0370:7334 responded.", "IP_ADDRESS", 2),
        ("Patient DOB: 1990-05-14.", "DOB_LABELED", 1),
        ("Home Address: 742 Evergreen Terrace, Springfield, IL 62704", "ADDRESS_LABELED", 1),
    ]
    for text, expected_cat, expected_count in cases:
        scan = router_adapter.scan_pii(text)
        cat_matches = [m for m in scan["matches"] if m["category"] == expected_cat]
        assert len(cat_matches) == expected_count, (
            f"Expected {expected_count} {expected_cat} in {text!r}, got {scan}"
        )
        for m in cat_matches:
            if m["start"] is not None and m["end"] is not None and m["text"] is not None:
                assert text[m["start"] : m["end"]] == m["text"]


@pytest.mark.tier1
@pytest.mark.feature("F11")
def test_f11_clean_technical_prompts_zero_false_positives_and_under_2ms_p95(
    router_adapter: RouterCoreAdapter,
) -> None:
    benign_prompts = [
        "Upgrade Kotlin to v2.4.21 and AGP 8.13.2 before release.",
        "Release date 2026-11-28 targets 1920x1080 displays cleanly.",
        "Compare RFC 7064 checksum math against CRC-32.",
        "Search query pricing is $0.008 per Tavily basic request.",
        "Explain how HTTP/2 multiplexing reduces head-of-line blocking.",
        "Summarize the trade-offs of INT4 vs FP16 quantization on ARM.",
        "List 5 ways to reduce Android APK download size below 40 MB.",
        "Benchmark latency P50 = 3.2 ms and P95 = 11.4 ms on Pixel 9.",
        "Convert CSV column timestamps to UTC ISO-8601 strings.",
        "Explain Android ActivityManager totalPss memory accounting.",
    ]
    # Warmup
    for text in benign_prompts[:3]:
        router_adapter.scan_pii(text)

    latencies_ms: list[float] = []
    for i in range(150):
        text = benign_prompts[i % len(benign_prompts)]
        scan = router_adapter.scan_pii(text)
        latencies_ms.append(float(scan["scan_latency_ms"]))
        assert scan["has_high_risk"] is False, (
            f"False-positive HIGH risk PII on benign prompt {text!r}: {scan['matches']}"
        )

    p95 = compute_quantile(latencies_ms, 0.95)
    assert p95 < 2.0, f"PII scanner P95 latency {p95:.3f} ms violated <2 ms SLA"


# =============================================================================
# Feature F12: Deterministic Indexed PII Redaction (6 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F12")
def test_f12_single_category_indexed_placeholders_1_based(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    query = "Email alice@example.com and cc bob@example.com about the latest Q4 release notes."
    dec = router_adapter.route(
        query, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    sanitized = dec["sanitized_query"]
    assert sanitized is not None
    assert "[REDACTED_EMAIL_1]" in sanitized
    assert "[REDACTED_EMAIL_2]" in sanitized
    assert sanitized.index("[REDACTED_EMAIL_1]") < sanitized.index("[REDACTED_EMAIL_2]")
    assert "[REDACTED_EMAIL_0]" not in sanitized
    assert "alice@example.com" not in sanitized
    assert "bob@example.com" not in sanitized
    assert sanitized == (
        "Email [REDACTED_EMAIL_1] and cc [REDACTED_EMAIL_2] about the latest Q4 release notes."
    )


@pytest.mark.tier1
@pytest.mark.feature("F12")
def test_f12_duplicate_raw_value_reuses_same_placeholder_index(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    query = (
        "Send report to alice@example.com; confirm with bob@example.com; "
        "reply-all to alice@example.com."
    )
    dec = router_adapter.route(
        query, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    sanitized = dec["sanitized_query"]
    assert sanitized is not None
    assert sanitized.count("[REDACTED_EMAIL_1]") == 2
    assert sanitized.count("[REDACTED_EMAIL_2]") == 1
    assert "[REDACTED_EMAIL_3]" not in sanitized
    assert sanitized == (
        "Send report to [REDACTED_EMAIL_1]; confirm with [REDACTED_EMAIL_2]; "
        "reply-all to [REDACTED_EMAIL_1]."
    )


@pytest.mark.tier1
@pytest.mark.feature("F12")
def test_f12_multi_category_independent_per_category_indexing(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    query = (
        "Client dev@acme.org has SSN 123-45-6789, card 4532-0151-1283-0366, "
        "IBAN DE89370400440532013000, and key sk-proj-1234567890abcdef1234567890abcdef."
    )
    dec = router_adapter.route(
        query, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    sanitized = dec["sanitized_query"]
    assert sanitized is not None
    for token in (
        "[REDACTED_EMAIL_1]",
        "[REDACTED_SSN_1]",
        "[REDACTED_CREDIT_CARD_1]",
        "[REDACTED_IBAN_1]",
        "[REDACTED_API_KEY_1]",
    ):
        assert token in sanitized, f"Missing expected placeholder {token} in {sanitized!r}"
    for raw_secret in (
        "dev@acme.org",
        "123-45-6789",
        "4532-0151-1283-0366",
        "DE89370400440532013000",
        "sk-proj-1234567890abcdef1234567890abcdef",
    ):
        assert raw_secret not in sanitized
    assert {"EMAIL", "SSN", "CREDIT_CARD", "IBAN", "API_KEY"}.issubset(
        set(dec["pii_categories"])
    )


@pytest.mark.tier1
@pytest.mark.feature("F12")
def test_f12_redaction_is_idempotent_on_already_redacted_text(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    query = "Compare 2026 cloud costs for alice@example.com with SSN 123-45-6789 and ABA 021000021"
    pass1 = router_adapter.route(
        query, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    sanitized_1 = pass1["sanitized_query"]
    assert sanitized_1 is not None
    assert "[REDACTED_EMAIL_1]" in sanitized_1
    assert "[REDACTED_SSN_1]" in sanitized_1
    assert "[REDACTED_ABA_ROUTING_1]" in sanitized_1

    pass2 = router_adapter.route(
        sanitized_1, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    sanitized_2 = pass2["sanitized_query"] if pass2["sanitized_query"] is not None else sanitized_1
    assert sanitized_2 == sanitized_1
    assert pass2["has_high_risk_pii"] is False
    assert "[REDACTED_[REDACTED" not in sanitized_2


@pytest.mark.tier1
@pytest.mark.feature("F12")
def test_f12_cloud_planner_strips_redacted_placeholders_before_web_search(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
) -> None:
    backend, _mock_openai, mock_search = clean_backend_mocks
    resp = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/research",
        body={
            "query": (
                "Compare 2026 edge GPU benchmarks for [REDACTED_EMAIL_1] "
                "account [REDACTED_API_KEY_1] and [REDACTED_SSN_1]"
            )
        },
    )
    assert resp.status == 200, f"/v1/research failed: {resp.raw_body!r}"
    body = resp.json_body
    captured_queries = mock_search.captured_search_queries()
    assert len(captured_queries) >= 1
    assert isinstance(body.get("sub_queries"), list) and len(body["sub_queries"]) >= 1

    all_queries = list(captured_queries) + list(body["sub_queries"])
    for q in all_queries:
        assert "[REDACTED_" not in q, f"Redacted placeholder leaked to web search query: {q!r}"
        assert "REDACTED_" not in q, f"Partial redacted placeholder leaked to web search query: {q!r}"
        assert "REDACTED_EMAIL" not in q
        assert "REDACTED_API_KEY" not in q
        assert "REDACTED_SSN" not in q

    joined_lower = " ".join(captured_queries).lower()
    assert any(term in joined_lower for term in ("gpu", "benchmark", "edge", "2026")), (
        f"Search queries lost domain terms after stripping placeholders: {captured_queries}"
    )


@pytest.mark.tier1
@pytest.mark.feature("F12")
def test_f12_in_memory_redaction_no_disk_persistence_and_kt_parity(
    backend_server_factory: Callable[..., LiveBackendProcess],
    mock_openai_server: MockOpenAIServer,
    mock_search_server: MockSearchAndSsrfServer,
    http_client: HttpSseClient,
    kotlin_router_runner: KotlinRouterRunner,
    healthy_device_context: dict[str, Any],
    tmp_path: pathlib.Path,
) -> None:
    isolated_cwd = tmp_path / "backend_cwd"
    isolated_cwd.mkdir()
    backend = backend_server_factory(
        configured=True,
        mock_openai_url=mock_openai_server.base_url,
        mock_search_url=mock_search_server.base_url,
        cwd=isolated_cwd,
    )
    canary_email = "canary.pii.99182@example.net"
    canary_key = "sk-canaryToken9876543210abcdef123456"
    query = f"Audit {canary_email} with secret {canary_key} and SSN 123-45-6789."

    resp = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/route/explain",
        body={
            "query": query,
            "privacy_mode": "redact_then_cloud",
            "device_context": healthy_device_context,
        },
    )
    assert resp.status == 200
    py_dec = extract_route_fields(resp.json_body)
    kt_dec = kotlin_router_runner.run_single(
        query, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )

    assert py_dec["sanitized_query"] == kt_dec["sanitized_query"]
    for tok in ("[REDACTED_EMAIL_1]", "[REDACTED_API_KEY_1]", "[REDACTED_SSN_1]"):
        assert tok in (py_dec["sanitized_query"] or "")

    logs = backend.read_logs()
    combined_logs = logs["stdout"] + "\n" + logs["stderr"]
    assert canary_email not in combined_logs
    assert canary_key not in combined_logs

    for written_file in isolated_cwd.rglob("*"):
        if written_file.is_file():
            content = written_file.read_text(encoding="utf-8", errors="ignore")
            assert canary_email not in content, f"Raw PII persisted on disk in {written_file}"
            assert canary_key not in content, f"Raw API key persisted on disk in {written_file}"


# =============================================================================
# Feature F13: Configurable Privacy Routing Modes (5 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F13")
def test_f13_default_privacy_mode_is_strict_local_forcing_pii_to_local(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
    shared_dir: pathlib.Path,
) -> None:
    policy_path = require_path(
        shared_dir / "router_model" / "policy_defaults_v1.json",
        "F13",
        "shared/router_model/policy_defaults_v1.json",
    )
    policy = load_json(policy_path)
    assert isinstance(policy, dict)
    privacy_cfg = policy.get("privacy") if isinstance(policy.get("privacy"), dict) else policy
    default_mode = (
        privacy_cfg.get("default_mode")
        or privacy_cfg.get("default_privacy_mode")
        or policy.get("default_privacy_mode")
    )
    assert str(default_mode).lower() == "strict_local", (
        f"policy_defaults_v1.json must set default privacy mode to `strict_local`, got {default_mode!r} in {policy}"
    )

    query = (
        "Look up today's latest 2026 financial news with citations for "
        "SSN 123-45-6789 and email ceo@corp.com"
    )
    dec = router_adapter.route(query, device_context=healthy_device_context)
    assert dec["target"] == "LOCAL"
    assert dec["primary_reason"] == "PRIVACY_PII_FORCED_LOCAL"
    assert dec["has_high_risk_pii"] is True
    assert {"SSN", "EMAIL"}.issubset(set(dec["pii_categories"]))


@pytest.mark.tier1
@pytest.mark.feature("F13")
def test_f13_strict_local_blocks_when_local_engine_unloaded_zero_cloud_leak(
    router_adapter: RouterCoreAdapter,
) -> None:
    query = "Analyze live 2026 fraud trends with citations for Visa 4532-0151-1283-0366"
    dc = make_device_context(local_is_loaded=False)
    dec = router_adapter.route(query, privacy_mode="strict_local", device_context=dc)
    assert dec["target"] != "CLOUD"
    assert (
        dec["target"] == "BLOCKED_PRIVACY_NO_LOCAL"
        or dec["primary_reason"] == "BLOCKED_PRIVACY_NO_LOCAL"
    )
    assert dec["has_high_risk_pii"] is True
    assert "CREDIT_CARD" in dec["pii_categories"]


@pytest.mark.tier1
@pytest.mark.feature("F13")
def test_f13_redact_then_cloud_permits_cloud_with_sanitized_query(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    query = (
        "Compare 2026 international tax treaties and cite official sources for "
        "client alice@example.com with SSN 123-45-6789."
    )
    dec = router_adapter.route(
        query, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    assert dec["target"] == "CLOUD"
    all_codes = set(dec["reasons"]) | set(dec["warnings"])
    assert "PRIVACY_PII_REDACTED" in all_codes
    sanitized = dec["sanitized_query"] or ""
    assert "[REDACTED_EMAIL_1]" in sanitized
    assert "[REDACTED_SSN_1]" in sanitized
    assert "alice@example.com" not in sanitized
    assert "123-45-6789" not in sanitized


@pytest.mark.tier1
@pytest.mark.feature("F13")
def test_f13_allow_cloud_permits_cloud_with_explicit_opt_in_warning(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    query = (
        "Compare latest 2026 cloud GPU benchmarks with citations for "
        "api key sk-proj-1234567890abcdef1234567890abcdef."
    )
    dec = router_adapter.route(
        query, privacy_mode="allow_cloud", device_context=healthy_device_context
    )
    assert dec["target"] == "CLOUD"
    all_codes = set(dec["reasons"]) | set(dec["warnings"])
    assert "PII_SENT_BY_USER_OPT_IN" in all_codes
    assert "API_KEY" in dec["pii_categories"]


@pytest.mark.tier1
@pytest.mark.feature("F13")
def test_f13_non_pii_cloud_prompt_unaffected_across_all_privacy_modes(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    query = (
        "Compare the 2026 architecture trade-offs between Rust async runtimes "
        "and Go goroutines with web citations."
    )
    privacy_flags = {
        "PRIVACY_PII_FORCED_LOCAL",
        "BLOCKED_PRIVACY_NO_LOCAL",
        "PRIVACY_PII_REDACTED",
        "PII_SENT_BY_USER_OPT_IN",
    }
    for mode in PRIVACY_MODES:
        dec = router_adapter.route(
            query, privacy_mode=mode, device_context=healthy_device_context
        )
        assert dec["target"] == "CLOUD", f"Clean cloud prompt diverted under mode={mode}: {dec}"
        assert dec["primary_reason"] not in privacy_flags
        assert not (privacy_flags & set(dec["warnings"]))
