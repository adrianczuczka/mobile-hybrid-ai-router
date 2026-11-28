"""Tier 4 Real-World E2E Scenarios — Module 3: Privacy-by-Design Wire Forensics (S7-S9).

Provides live wire-level, log-level, and disk-level zero-leak proof across all three
privacy routing modes (`strict_local`, `redact_then_cloud`, `allow_cloud`) and L7 cascade
isolation under hostile telemetry pressure.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Callable

import pytest

from tests.e2e.harness import (
    ROUTER_CLASSES,
    HttpSseClient,
    KotlinRouterRunner,
    LiveBackendProcess,
    MockOpenAIServer,
    MockSearchAndSsrfServer,
    RouterCoreAdapter,
    aba_mod10_valid,
    extract_route_fields,
    iban_mod97_valid,
    luhn_valid,
    make_device_context,
    ssn_ssa_valid,
)


@pytest.mark.tier4
@pytest.mark.feature("F1")
@pytest.mark.feature("F10")
@pytest.mark.feature("F11")
@pytest.mark.feature("F13")
def test_scenario_s07_strict_local_zero_egress_wire_proof_under_hostile_pressure(
    router_adapter: RouterCoreAdapter,
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
) -> None:
    """S7: Zero-egress wire proof across 6 checksum-validated PII types x 2 engine states under hostile telemetry."""
    backend, mock_openai, mock_search = clean_backend_mocks

    # Pre-validate synthetic secrets via independent checksum oracles
    assert ssn_ssa_valid("123-45-6789")
    assert luhn_valid("4532-0151-1283-0366")
    assert luhn_valid("3782-822463-10005")
    assert iban_mod97_valid("DE89 3704 0044 0532 0130 00")
    assert aba_mod10_valid("021000021")

    pii_prompts: list[tuple[str, str, set[str]]] = [
        ("SSN", "Look up the latest 2026 tax filing deadlines today for SSN 123-45-6789 with citations.", {"SSN"}),
        ("VISA", "Search the web for current fraud alerts today on Visa 4532-0151-1283-0366.", {"CREDIT_CARD"}),
        ("AMEX", "Compare latest rewards news for Amex card 3782-822463-10005 with sources.", {"CREDIT_CARD"}),
        ("IBAN", "Find current SEPA wire transfer fees today for IBAN DE89 3704 0044 0532 0130 00.", {"IBAN"}),
        ("ABA", "Check latest FedNow clearing status today for ABA routing 021000021.", {"ABA_ROUTING"}),
        (
            "EMAIL_SECRETS",
            (
                "Look up latest GitHub security advisories today for ops@corp-example.org with keys "
                "sk-proj-abc1234567890123456789012345, ghp_1234567890abcdef1234567890abcdef1234, "
                "and AKIAIOSFODNN7EXAMPLE."
            ),
            {"EMAIL", "API_KEY"},
        ),
    ]

    hostile_loaded = make_device_context(
        thermal_status="SEVERE",
        thermal_headroom=1.05,
        thermal_effective_status="SEVERE",
        avail_mem_mb=200,
        low_memory=True,
        battery_level_pct=8,
        is_charging=False,
        power_save_mode=True,
        local_is_loaded=True,
    )
    hostile_unloaded = make_device_context(
        thermal_status="SEVERE",
        thermal_headroom=1.05,
        thermal_effective_status="SEVERE",
        avail_mem_mb=200,
        low_memory=True,
        battery_level_pct=8,
        is_charging=False,
        power_save_mode=True,
        local_is_loaded=False,
    )

    def _client_dispatch(prompt_text: str, dc: dict[str, Any]) -> tuple[dict[str, Any], int | None]:
        dec = router_adapter.route(prompt_text, privacy_mode="strict_local", device_context=dc)
        if dec["target"] == "CLOUD" and dec["cloud_allowed"]:
            resp = http_client.request_json(
                "POST", f"{backend.base_url}/v1/research", body={"query": dec["outbound_query"] or prompt_text}
            )
            return dec, resp.status
        return dec, None

    # Execute all 12 hostile PII runs (6 prompts x 2 local engine states)
    for label, p_text, expected_cats in pii_prompts:
        dec_loaded, status_loaded = _client_dispatch(p_text, hostile_loaded)
        assert dec_loaded["target"] == "LOCAL", f"[{label}/loaded] expected LOCAL, got {dec_loaded['target']}"
        assert dec_loaded["primary_reason"] == "PRIVACY_PII_FORCED_LOCAL"
        assert dec_loaded["cloud_allowed"] is False and dec_loaded["has_high_risk_pii"] is True
        assert expected_cats.issubset(set(dec_loaded["pii_categories"]))
        assert status_loaded is None

        dec_unloaded, status_unloaded = _client_dispatch(p_text, hostile_unloaded)
        assert dec_unloaded["target"] == "BLOCKED_PRIVACY_NO_LOCAL"
        assert dec_unloaded["primary_reason"] == "BLOCKED_PRIVACY_NO_LOCAL"
        assert dec_unloaded["cloud_allowed"] is False
        assert status_unloaded is None

    # Zero wire egress across ALL 12 hostile PII executions
    assert len(mock_openai.captured_requests) == 0
    assert len(mock_search.captured_requests) == 0

    # Positive control: PII-stripped twin under identical hostile loaded telemetry DOES hit live cloud wire
    clean_control = "Look up the latest 2026 tax filing deadlines today for federal filers with citations."
    dec_ctrl, status_ctrl = _client_dispatch(clean_control, hostile_loaded)
    assert dec_ctrl["target"] == "CLOUD" and dec_ctrl["cloud_allowed"] is True
    assert status_ctrl == 200
    assert len(mock_openai.captured_requests) >= 1 and len(mock_search.captured_requests) >= 1


@pytest.mark.tier4
@pytest.mark.feature("F11")
@pytest.mark.feature("F12")
@pytest.mark.feature("F13")
@pytest.mark.feature("F14")
@pytest.mark.feature("F15")
def test_scenario_s08_redact_then_cloud_end_to_end_wire_logs_and_disk_sanitization(
    router_adapter: RouterCoreAdapter,
    backend_server_factory: Callable[..., LiveBackendProcess],
    mock_openai_server: MockOpenAIServer,
    mock_search_server: MockSearchAndSsrfServer,
    http_client: HttpSseClient,
    healthy_device_context: dict[str, Any],
    tmp_path: pathlib.Path,
) -> None:
    """S8: 5-surface forensic sweep (LLM wire, search wire, mock access logs, backend logs, disk) under redact_then_cloud."""
    raw_secrets = (
        "alice.chen@acme-corp.example",
        "123-45-6789",
        "4532-0151-1283-0366",
        "4532015112830366",
        "DE89 3704 0044 0532 0130 00",
        "DE89370400440532013000",
        "sk-proj-99887766554433221100aabbccdd",
    )
    prompt = (
        "Compare the latest 2026 cloud compliance benchmarks and cite sources for "
        "alice.chen@acme-corp.example, SSN 123-45-6789, Visa 4532-0151-1283-0366, "
        "IBAN DE89 3704 0044 0532 0130 00, and token sk-proj-99887766554433221100aabbccdd."
    )

    isolated_tmp = tmp_path / "backend_tmp"
    isolated_tmp.mkdir(parents=True, exist_ok=True)
    backend = backend_server_factory(
        configured=True,
        mock_openai_url=mock_openai_server.base_url,
        mock_search_url=mock_search_server.base_url,
        env_overrides={
            "TMPDIR": str(isolated_tmp),
            "TEMP": str(isolated_tmp),
            "TMP": str(isolated_tmp),
        },
    )

    # 1. On-device routing & deterministic indexed redaction + idempotency
    decision = router_adapter.route(
        prompt, privacy_mode="redact_then_cloud", device_context=healthy_device_context
    )
    assert decision["target"] == "CLOUD" and decision["cloud_allowed"] is True
    assert "PRIVACY_PII_REDACTED" in decision["reasons"]
    assert {"EMAIL", "SSN", "CREDIT_CARD", "IBAN", "API_KEY"}.issubset(set(decision["pii_categories"]))

    sanitized = decision["sanitized_query"]
    assert isinstance(sanitized, str)
    for ph in (
        "[REDACTED_EMAIL_1]",
        "[REDACTED_SSN_1]",
        "[REDACTED_CREDIT_CARD_1]",
        "[REDACTED_IBAN_1]",
        "[REDACTED_API_KEY_1]",
    ):
        assert ph in sanitized
    for secret in raw_secrets:
        assert secret not in sanitized
    assert router_adapter.redact_pii(sanitized)["redacted_text"] == sanitized

    # 2. Dispatch sanitized prompt to BOTH sync /v1/research and streaming /v1/research/stream
    req_payload = {
        "query": sanitized,
        "privacy_mode": "redact_then_cloud",
        "pii_redacted": True,
        "redacted_categories": decision["pii_categories"],
    }
    sync_resp = http_client.request_json("POST", f"{backend.base_url}/v1/research", body=req_payload)
    assert sync_resp.status == 200 and isinstance(sync_resp.json_body, dict)

    stream_res = http_client.stream_sse("POST", f"{backend.base_url}/v1/research/stream", body=req_payload)
    assert stream_res.status == 200 and stream_res.stream_aborted is False
    done_evs = [e for e in stream_res.events if e.event == "done"]
    assert len(done_evs) == 1 and isinstance(done_evs[0].data_json, dict)

    # 3. Persist sanitized client audit trace
    audit_path = tmp_path / "client_audit.jsonl"
    audit_path.write_text(
        json.dumps({"sanitized_query": sanitized, "sync": sync_resp.json_body, "done": done_evs[0].data_json}) + "\n",
        encoding="utf-8",
    )

    # 4. Five-surface forensic sweep
    # Surface 1: LLM wire
    assert len(mock_openai_server.captured_requests) >= 2
    for req in mock_openai_server.captured_requests:
        blob = (
            req.raw_body.decode("utf-8", errors="replace")
            + " "
            + json.dumps(req.headers)
            + " "
            + req.path
            + " "
            + req.query
        )
        for secret in raw_secrets:
            assert secret not in blob, f"Raw secret {secret!r} leaked onto LLM wire!"

    # Surface 2: Search wire + planner placeholder stripping
    captured_q = mock_search_server.captured_search_queries()
    assert len(captured_q) >= 2
    for q_str in captured_q:
        assert "[REDACTED_" not in q_str and "REDACTED_" not in q_str
        for secret in raw_secrets:
            assert secret not in q_str
    for req in mock_search_server.captured_requests:
        blob = (
            req.raw_body.decode("utf-8", errors="replace")
            + " "
            + json.dumps(req.headers)
            + " "
            + req.path
            + " "
            + req.query
        )
        assert "[REDACTED_" not in blob and "REDACTED_" not in blob
        for secret in raw_secrets:
            assert secret not in blob, f"Raw secret {secret!r} leaked onto search wire!"

    # Surface 3: Mock server access logs
    combined_access = "\n".join(mock_openai_server.access_logs + mock_search_server.access_logs)
    for secret in raw_secrets:
        assert secret not in combined_access

    # Surface 4: Backend process stdout/stderr logs
    backend_logs = backend.read_logs()
    combined_backend_logs = backend_logs["stdout"] + "\n" + backend_logs["stderr"]
    for secret in raw_secrets:
        assert secret not in combined_backend_logs

    # Surface 5: Isolated tmp_path disk files
    for disk_file in tmp_path.rglob("*"):
        if disk_file.is_file():
            content = disk_file.read_text(encoding="utf-8", errors="replace")
            for secret in raw_secrets:
                assert secret not in content, f"Raw secret {secret!r} persisted to disk file {disk_file}!"


@pytest.mark.tier4
@pytest.mark.feature("F7")
@pytest.mark.feature("F11")
@pytest.mark.feature("F13")
@pytest.mark.feature("F14")
def test_scenario_s09_allow_cloud_opt_in_audit_and_cascade_privacy_isolation(
    router_adapter: RouterCoreAdapter,
    kotlin_router_runner: KotlinRouterRunner,
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
    healthy_device_context: dict[str, Any],
) -> None:
    """S9: allow_cloud 3-way opt-in audit, strict_local L2+L7 cascade privacy isolation, and clean cascade positive control."""
    backend, mock_openai, mock_search = clean_backend_mocks

    # Part A: allow_cloud opt-in audit across Python, Kotlin, /v1/route/explain, and live /v1/research
    opt_in_prompt = (
        "Compare the latest 2026 edge AI security standards with citations for "
        "alice.chen@acme-corp.example and SSN 123-45-6789."
    )
    py_opt = router_adapter.route(
        opt_in_prompt, privacy_mode="allow_cloud", device_context=healthy_device_context
    )
    kt_opt = kotlin_router_runner.run_single(
        opt_in_prompt, privacy_mode="allow_cloud", device_context=healthy_device_context
    )
    api_opt_resp = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/route/explain",
        body={
            "query": opt_in_prompt,
            "privacy_mode": "allow_cloud",
            "device_context": healthy_device_context,
            "enable_cascade": True,
        },
    )
    assert api_opt_resp.status == 200 and isinstance(api_opt_resp.json_body, dict)
    api_opt = extract_route_fields(api_opt_resp.json_body)

    for label, dec in (("py", py_opt), ("kt", kt_opt), ("api", api_opt)):
        assert dec["target"] == "CLOUD", f"[{label}] allow_cloud target={dec['target']}"
        assert dec["cloud_allowed"] is True
        assert "PII_SENT_BY_USER_OPT_IN" in dec["warnings"]
    for cls in ROUTER_CLASSES:
        assert abs(py_opt["probabilities"][cls] - kt_opt["probabilities"][cls]) <= 1e-6
        assert abs(py_opt["probabilities"][cls] - api_opt["probabilities"][cls]) <= 1e-6

    r_opt = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/research",
        body={"query": opt_in_prompt, "privacy_mode": "allow_cloud"},
    )
    assert r_opt.status == 200 and len(mock_openai.captured_requests) >= 1

    # Part B: strict_local blocks BOTH L2 initial routing AND L7 cascade escalation (zero wire egress)
    mock_openai.reset()
    mock_search.reset()
    strict_pii_prompt = (
        "Explain our compliance status for alice.chen@acme-corp.example and SSN 123-45-6789."
    )
    refusal_output = (
        "I am sorry, as an AI language model I do not have access to real-time or current information."
    )

    py_l2 = router_adapter.route(
        strict_pii_prompt, privacy_mode="strict_local", device_context=healthy_device_context
    )
    kt_l2_and_l7 = kotlin_router_runner.run_single(
        strict_pii_prompt,
        privacy_mode="strict_local",
        device_context=healthy_device_context,
        local_output=refusal_output,
    )
    assert py_l2["target"] == "LOCAL" and py_l2["primary_reason"] == "PRIVACY_PII_FORCED_LOCAL"
    assert py_l2["cloud_allowed"] is False
    assert kt_l2_and_l7["target"] == "LOCAL" and kt_l2_and_l7["primary_reason"] == "PRIVACY_PII_FORCED_LOCAL"

    py_casc_blocked = router_adapter.evaluate_cascade(
        strict_pii_prompt,
        refusal_output,
        privacy_mode="strict_local",
        device_context=healthy_device_context,
        pii_has_high_risk=True,
    )
    assert py_casc_blocked["should_escalate"] is False
    assert py_casc_blocked["decision"] != "ESCALATE_CLOUD"
    assert "cascade" in kt_l2_and_l7, (
        f"Kotlin RouterCliMain omitted cascade result when local_output/local_response was supplied: {kt_l2_and_l7}"
    )
    assert kt_l2_and_l7["cascade"]["should_escalate"] is False
    assert kt_l2_and_l7["cascade"]["decision"] != "ESCALATE_CLOUD"

    if py_casc_blocked["should_escalate"]:
        http_client.request_json("POST", f"{backend.base_url}/v1/research", body={"query": strict_pii_prompt})
    assert len(mock_openai.captured_requests) == 0 and len(mock_search.captured_requests) == 0

    # Part C: Positive control — clean borderline prompt refusal DOES escalate to live cloud
    clean_prompt, clean_route = router_adapter.find_prompt_in_p_cloud_band(0.38, 0.62)
    assert clean_route["target"] == "LOCAL_THEN_CASCADE" and clean_route["has_high_risk_pii"] is False

    casc_clean = router_adapter.evaluate_cascade(
        clean_prompt,
        refusal_output,
        privacy_mode="strict_local",
        device_context=healthy_device_context,
        pii_has_high_risk=False,
    )
    assert casc_clean["should_escalate"] is True
    assert casc_clean["decision"] == "ESCALATE_CLOUD"
    assert casc_clean["cascade_score"] >= 0.50
    assert "CASCADED_LOW_LOCAL_CONFIDENCE" in casc_clean["reasons"]

    r_casc = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/research",
        body={
            "query": clean_prompt,
            "route_context": {"route_source": "CASCADE_ESCALATED", "p_cloud": clean_route["p_cloud"]},
        },
    )
    assert r_casc.status == 200 and len(mock_openai.captured_requests) >= 1
