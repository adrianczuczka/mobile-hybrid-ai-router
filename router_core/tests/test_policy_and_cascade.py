"""Comprehensive tests for L1-L6 RoutingPolicyEngine conflict matrix, L7 CascadeEvaluator, and CostLatencyEstimator."""

from __future__ import annotations

from dataclasses import replace

import pytest

from router_core.cascade import CascadeEvaluator
from router_core.cost import CostLatencyEstimator
from router_core.engine import HybridRouterEngine
from router_core.types import (
    BatteryContext,
    CascadeAction,
    CascadeSignal,
    DeviceContext,
    LocalEngineContext,
    MemoryContext,
    NetworkContext,
    NetworkTransport,
    PolicyLevel,
    PrivacyMode,
    ReasonCode,
    RoutingTarget,
    ThermalContext,
    ThermalStatus,
)

from .conftest import make_analytical_model


def _make_fixed_p_cloud_engine(
    *,
    p_probs: tuple[float, float, float, float],
    real_pii_rules,
    real_policy_defaults,
    real_pricing,
) -> HybridRouterEngine:
    """Create a deterministic HybridRouterEngine whose classifier outputs exact target probabilities."""
    import math

    logits = tuple(math.log(max(p, 1e-12)) for p in p_probs)
    model = make_analytical_model(
        temperature=1.0,
        vocab={},
        dense_weights={},
        intercepts=(logits[0], logits[1], logits[2], logits[3]),
    )
    return HybridRouterEngine(
        model=model,
        pii_rules=real_pii_rules,
        policy_defaults=real_policy_defaults,
        pricing=real_pricing,
    )


class TestPolicyPrecedenceConflictMatrix:
    def test_l1_empty_and_unicode_blank_rejected(
        self, real_engine: HybridRouterEngine, healthy_context: DeviceContext
    ) -> None:
        for blank in ("", "   ", "\t\r\n\u00a0\u3000"):
            d = real_engine.route(blank, device_context=healthy_context)
            assert d.target == RoutingTarget.REJECTED_INVALID_INPUT
            assert d.primary_reason == ReasonCode.INVALID_EMPTY_PROMPT
            assert d.policy_level_triggered == PolicyLevel.L1_INPUT_VALIDATION
            assert d.cloud_allowed is False
            assert d.outbound_query is None
            assert d.sanitized_query is None
            assert d.ml_prediction is None

    def test_l2_strict_local_pii_loaded_and_unloaded_even_offline(
        self, real_engine: HybridRouterEngine, healthy_context: DeviceContext
    ) -> None:
        prompt = "Look up today's gold price and email analyst@example.org."
        # Loaded -> LOCAL forced by privacy
        d1 = real_engine.route(
            prompt, privacy_mode=PrivacyMode.STRICT_LOCAL, device_context=healthy_context
        )
        assert d1.target == RoutingTarget.LOCAL
        assert d1.primary_reason == ReasonCode.PRIVACY_PII_FORCED_LOCAL
        assert d1.policy_level_triggered == PolicyLevel.L2_PRIVACY_GUARD
        assert d1.cloud_allowed is False
        assert d1.outbound_query is None
        assert d1.effective_prompt_for_cloud is None
        assert d1.effective_prompt_for_local == prompt
        assert "[REDACTED_EMAIL_1]" in (d1.sanitized_query or "")
        import json

        assert "analyst@example.org" not in json.dumps(d1.to_dict())
        assert "analyst@example.org" not in repr(d1)

        # Unloaded + offline -> STILL BLOCKED_PRIVACY_NO_LOCAL (L2 beats L3!)
        unloaded_offline = replace(
            healthy_context,
            local_engine=LocalEngineContext(runtime="none", model_id=None, backend="NONE", is_loaded=False),
            network=NetworkContext(is_connected=False, is_validated=False, is_metered=False, transport=NetworkTransport.NONE, downstream_kbps=0),
        )
        d2 = real_engine.route(
            prompt, privacy_mode=PrivacyMode.STRICT_LOCAL, device_context=unloaded_offline
        )
        assert d2.target == RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL
        assert d2.primary_reason == ReasonCode.BLOCKED_PRIVACY_NO_LOCAL
        assert d2.cloud_allowed is False
        assert d2.outbound_query is None
        assert d2.effective_prompt_for_local is None
        assert "analyst@example.org" not in json.dumps(d2.to_dict())
        assert "analyst@example.org" not in repr(d2)

    def test_l2_redact_then_cloud_and_allow_cloud_online_vs_offline(
        self, real_engine: HybridRouterEngine, healthy_context: DeviceContext
    ) -> None:
        prompt = "Look up today's gold price and email analyst@example.org."

        # Online REDACT_THEN_CLOUD -> CLOUD with redacted outbound_query
        d_red = real_engine.route(
            prompt, privacy_mode=PrivacyMode.REDACT_THEN_CLOUD, device_context=healthy_context
        )
        assert d_red.target == RoutingTarget.CLOUD
        assert d_red.cloud_allowed is True
        assert ReasonCode.PRIVACY_PII_REDACTED in d_red.reason_codes
        assert d_red.outbound_query == d_red.sanitized_query
        assert "analyst@example.org" not in (d_red.outbound_query or "")

        # Offline REDACT_THEN_CLOUD + loaded -> LOCAL (OFFLINE_FORCED_LOCAL), no PRIVACY_PII_REDACTED
        offline = replace(
            healthy_context,
            network=NetworkContext(is_connected=False, is_validated=False, is_metered=False, transport=NetworkTransport.NONE, downstream_kbps=0),
        )
        d_off = real_engine.route(
            prompt, privacy_mode=PrivacyMode.REDACT_THEN_CLOUD, device_context=offline
        )
        assert d_off.target == RoutingTarget.LOCAL
        assert d_off.primary_reason == ReasonCode.OFFLINE_FORCED_LOCAL
        assert d_off.cloud_allowed is False
        assert d_off.outbound_query is None
        assert d_off.effective_prompt_for_cloud is None
        assert d_off.effective_prompt_for_local == prompt
        assert ReasonCode.PRIVACY_PII_REDACTED not in d_off.reason_codes
        import json

        assert "analyst@example.org" not in json.dumps(d_off.to_dict())
        assert "analyst@example.org" not in repr(d_off)

        # Online ALLOW_CLOUD -> CLOUD with raw query + warning
        d_allow = real_engine.route(
            prompt, privacy_mode=PrivacyMode.ALLOW_CLOUD, device_context=healthy_context
        )
        assert d_allow.target == RoutingTarget.CLOUD
        assert "analyst@example.org" in (d_allow.outbound_query or "")
        assert ReasonCode.PII_SENT_BY_USER_OPT_IN.value in d_allow.warnings

    def test_l3_offline_captive_portal_and_unloaded(
        self, real_engine: HybridRouterEngine, healthy_context: DeviceContext
    ) -> None:
        cloud_q = "What is the current spot price of gold per ounce today?"
        local_q = "What is the time complexity of binary search on a sorted array?"

        # Captive portal (connected=True, validated=False)
        captive = replace(
            healthy_context,
            network=NetworkContext(is_connected=True, is_validated=False, is_metered=False, transport=NetworkTransport.WIFI, downstream_kbps=10000),
        )
        d_cap = real_engine.route(cloud_q, device_context=captive)
        assert d_cap.target == RoutingTarget.LOCAL
        assert d_cap.primary_reason == ReasonCode.OFFLINE_FORCED_LOCAL
        assert ReasonCode.STALE_OR_LIMITED_OFFLINE.value in d_cap.warnings

        # Offline on local query -> NO stale warning
        d_loc_off = real_engine.route(local_q, device_context=captive)
        assert d_loc_off.target == RoutingTarget.LOCAL
        assert d_loc_off.primary_reason == ReasonCode.OFFLINE_FORCED_LOCAL
        assert ReasonCode.STALE_OR_LIMITED_OFFLINE.value not in d_loc_off.warnings

        # Offline + unloaded local -> UNAVAILABLE_OFFLINE_NO_LOCAL
        off_unloaded = replace(
            captive,
            local_engine=LocalEngineContext(runtime="none", model_id=None, backend="NONE", is_loaded=False),
        )
        d_unavail = real_engine.route(local_q, device_context=off_unloaded)
        assert d_unavail.target == RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL
        assert d_unavail.primary_reason == ReasonCode.UNAVAILABLE_OFFLINE_NO_LOCAL
        assert d_unavail.outbound_query is None

    def test_l3_poor_network_bias_and_freshness_exemption_and_zero_none_guard(
        self, healthy_context: DeviceContext, real_pii_rules, real_policy_defaults, real_pricing
    ) -> None:
        # Case A: p_cloud = 0.70 (p_fresh = 0.20 < 0.65) -> poor network 120 kbps boosts tau_high 0.62 -> 0.77
        eng_non_fresh = _make_fixed_p_cloud_engine(
            p_probs=(0.15, 0.15, 0.20, 0.50),
            real_pii_rules=real_pii_rules,
            real_policy_defaults=real_policy_defaults,
            real_pricing=real_pricing,
        )
        poor = replace(
            healthy_context,
            network=NetworkContext(is_connected=True, is_validated=True, is_metered=True, transport=NetworkTransport.CELLULAR, downstream_kbps=120),
        )
        d_poor = eng_non_fresh.route("Test query.", device_context=poor)
        assert d_poor.effective_tau_low == pytest.approx(0.53)
        assert d_poor.effective_tau_high == pytest.approx(0.77)
        assert d_poor.effective_binary_tau == pytest.approx(0.65)
        assert d_poor.target == RoutingTarget.LOCAL_THEN_CASCADE
        assert ReasonCode.POOR_NETWORK_LOCAL_BIAS in d_poor.reason_codes

        # downstream_kbps == 0 or None MUST NOT trigger poor-network bias
        for kbps in (0, None):
            net_unknown = replace(poor, network=replace(poor.network, downstream_kbps=kbps))
            d_unk = eng_non_fresh.route("Test query.", device_context=net_unknown)
            assert d_unk.effective_tau_high == pytest.approx(0.62)
            assert ReasonCode.POOR_NETWORK_LOCAL_BIAS not in d_unk.reason_codes
            assert d_unk.target == RoutingTarget.CLOUD

        # Case B: p_fresh = 0.70 >= 0.65 -> exempt from poor-network bias
        eng_fresh = _make_fixed_p_cloud_engine(
            p_probs=(0.10, 0.10, 0.70, 0.10),
            real_pii_rules=real_pii_rules,
            real_policy_defaults=real_policy_defaults,
            real_pricing=real_pricing,
        )
        d_exempt = eng_fresh.route("Test query.", device_context=poor)
        assert d_exempt.effective_tau_high == pytest.approx(0.62)
        assert ReasonCode.POOR_NETWORK_LOCAL_BIAS not in d_exempt.reason_codes
        assert d_exempt.target == RoutingTarget.CLOUD

    def test_l4_device_health_suborder_thermal_headroom_memory_and_battery(
        self, healthy_context: DeviceContext, real_pii_rules, real_policy_defaults, real_pricing
    ) -> None:
        eng_p24 = _make_fixed_p_cloud_engine(
            p_probs=(0.38, 0.38, 0.12, 0.12),  # p_cloud = 0.24
            real_pii_rules=real_pii_rules,
            real_policy_defaults=real_policy_defaults,
            real_pricing=real_pricing,
        )
        eng_p25 = _make_fixed_p_cloud_engine(
            p_probs=(0.375, 0.375, 0.125, 0.125),  # p_cloud = 0.25
            real_pii_rules=real_pii_rules,
            real_policy_defaults=real_policy_defaults,
            real_pricing=real_pricing,
        )

        # 4a unloaded engine beats low RAM
        unloaded_lowram = replace(
            healthy_context,
            local_engine=LocalEngineContext(runtime="none", model_id=None, backend="NONE", is_loaded=False),
            memory=MemoryContext(avail_mem_mb=200, total_mem_mb=4096, low_memory=True, process_pss_mb=100),
        )
        assert eng_p24.route("Short question.", device_context=unloaded_lowram).primary_reason == ReasonCode.LOCAL_ENGINE_UNAVAILABLE

        # 4b low RAM (< 512) beats thermal SEVERE
        lowram_severe = replace(
            healthy_context,
            memory=MemoryContext(avail_mem_mb=511, total_mem_mb=4096, low_memory=False, process_pss_mb=100),
            thermal=ThermalContext(status=ThermalStatus.SEVERE, headroom=1.05, effective_status=ThermalStatus.SEVERE),
        )
        assert eng_p24.route("Short question.", device_context=lowram_severe).primary_reason == ReasonCode.LOW_MEMORY_OFFLOAD_CLOUD

        # 4c headroom heuristics: 0.85 LIGHT (local), 0.95 MODERATE (p_cloud 0.24 local vs 0.25 cloud), 1.0 SEVERE (cloud)
        t_light = replace(healthy_context, thermal=ThermalContext(status=ThermalStatus.NONE, headroom=0.86, effective_status=None))
        assert eng_p25.route("Short question.", device_context=t_light).target == RoutingTarget.LOCAL

        t_mod = replace(healthy_context, thermal=ThermalContext(status=ThermalStatus.NONE, headroom=0.95, effective_status=None))
        assert eng_p24.route("Short question.", device_context=t_mod).target == RoutingTarget.LOCAL
        d_mod25 = eng_p25.route("Short question.", device_context=t_mod)
        assert d_mod25.target == RoutingTarget.CLOUD
        assert d_mod25.primary_reason == ReasonCode.THERMAL_MODERATE_OFFLOAD_CLOUD

        t_sev = replace(healthy_context, thermal=ThermalContext(status=ThermalStatus.NONE, headroom=1.0, effective_status=None))
        d_sev = eng_p24.route("Short question.", device_context=t_sev)
        assert d_sev.target == RoutingTarget.CLOUD
        assert d_sev.primary_reason == ReasonCode.THERMAL_SEVERE_OFFLOAD_CLOUD

        # 4d battery: unplugged 15% triggers on p_cloud >= 0.25 OR tokens > 256; charging or -1 does not; power_save triggers
        b_low = replace(healthy_context, battery=BatteryContext(level_pct=15, is_charging=False, temperature_c=30.0, power_save_mode=False))
        assert eng_p24.route("Short question.", device_context=b_low).target == RoutingTarget.LOCAL
        assert eng_p25.route("Short question.", device_context=b_low).primary_reason == ReasonCode.LOW_BATTERY_OFFLOAD_CLOUD
        long_257 = "word " * 220  # 1100 chars -> 275 tokens > 256
        assert eng_p24.route(long_257, device_context=b_low).primary_reason == ReasonCode.LOW_BATTERY_OFFLOAD_CLOUD

        b_chg = replace(healthy_context, battery=BatteryContext(level_pct=10, is_charging=True, temperature_c=30.0, power_save_mode=False))
        assert eng_p25.route("Short question.", device_context=b_chg).target == RoutingTarget.LOCAL

        b_unk = replace(healthy_context, battery=BatteryContext(level_pct=-1, is_charging=False, temperature_c=None, power_save_mode=False))
        assert eng_p25.route("Short question.", device_context=b_unk).target == RoutingTarget.LOCAL

        b_ps = replace(healthy_context, battery=BatteryContext(level_pct=70, is_charging=False, temperature_c=30.0, power_save_mode=True))
        assert eng_p25.route("Short question.", device_context=b_ps).primary_reason == ReasonCode.LOW_BATTERY_OFFLOAD_CLOUD

    def test_l5_context_window_768_vs_769_tokens_and_l6_trizone(
        self, healthy_context: DeviceContext, real_pii_rules, real_policy_defaults, real_pricing
    ) -> None:
        eng_local = _make_fixed_p_cloud_engine(
            p_probs=(0.80, 0.10, 0.05, 0.05),
            real_pii_rules=real_pii_rules,
            real_policy_defaults=real_policy_defaults,
            real_pricing=real_pricing,
        )
        exact_768 = "a" * (768 * 4)  # 3072 chars -> 768 tokens
        over_769 = "a" * (768 * 4 + 1)  # 3073 chars -> 769 tokens
        assert eng_local.route(exact_768, device_context=healthy_context).target == RoutingTarget.LOCAL
        d_over = eng_local.route(over_769, device_context=healthy_context)
        assert d_over.target == RoutingTarget.CLOUD
        assert d_over.primary_reason == ReasonCode.PROMPT_TOO_LONG_FOR_LOCAL
        assert d_over.policy_level_triggered == PolicyLevel.L5_CONTEXT_WINDOW_GUARD

        # L6 tri-zone with cascade on vs off
        eng_mid = _make_fixed_p_cloud_engine(
            p_probs=(0.24, 0.24, 0.27, 0.25),  # p_cloud = 0.52 in (0.38, 0.62)
            real_pii_rules=real_pii_rules,
            real_policy_defaults=real_policy_defaults,
            real_pricing=real_pricing,
        )
        d_on = eng_mid.route("Mid query.", device_context=healthy_context, enable_cascade=True)
        assert d_on.target == RoutingTarget.LOCAL_THEN_CASCADE
        assert d_on.primary_reason == ReasonCode.BORDERLINE_LOCAL_ATTEMPT_CASCADE

        d_off = eng_mid.route("Mid query.", device_context=healthy_context, enable_cascade=False)
        assert d_off.target == RoutingTarget.CLOUD
        assert d_off.primary_reason == ReasonCode.CLOUD_FRESHNESS_NEEDED


class TestL7CascadeAndCostEstimator:
    def test_cascade_all_signals_and_hard_gates(
        self, real_engine: HybridRouterEngine, healthy_context: DeviceContext
    ) -> None:
        ev = CascadeEvaluator(real_engine.policy_defaults)
        ok_decision = real_engine.route("Explain HTTP/2 header compression.", device_context=healthy_context)
        assert ok_decision.cloud_allowed is True

        # 1. Refusal cue (+0.60)
        c1 = ev.evaluate(
            prompt="What is the latest status?",
            local_response="As an AI, I cannot browse the web for current information.",
            route_decision=ok_decision,
        )
        assert c1.action == CascadeAction.ESCALATE_CLOUD
        assert c1.should_escalate is True
        assert c1.cascade_score == pytest.approx(0.60)
        assert CascadeSignal.REFUSAL_OR_STALENESS_CUE.value in c1.triggered_signals

        # 2. Both 4-gram repetition AND low diversity -> +0.60 added ONCE (NOT 1.20!)
        c2 = ev.evaluate(
            prompt="Explain caching.",
            local_response="cache hit miss rate " * 10,
            route_decision=ok_decision,
        )
        assert c2.should_escalate is True
        assert c2.cascade_score == pytest.approx(0.60)
        assert CascadeSignal.REPETITION_LOOP.value in c2.triggered_signals
        assert CascadeSignal.LOW_UNIQUE_TOKEN_RATIO.value in c2.triggered_signals

        # 3. Low diversity on < 30 tokens does NOT trigger diversity signal
        c3 = ev.evaluate(
            prompt="Explain caching.",
            local_response="one two three four five six seven eight nine ten eleven twelve",
            route_decision=ok_decision,
        )
        assert c3.should_escalate is False
        assert c3.cascade_score == pytest.approx(0.0)

        # 4. Empty output ALWAYS adds +0.50 even on classification prompts
        c4 = ev.evaluate(
            prompt="Classify sentiment: great app",
            local_response="   \n\t ",
            route_decision=ok_decision,
        )
        assert c4.should_escalate is True
        assert c4.cascade_score == pytest.approx(0.50)
        assert CascadeSignal.EMPTY_RESPONSE.value in c4.triggered_signals

        # 5. Short non-empty output: escalates on general prompt, accepted on classification prompt
        c5_gen = ev.evaluate(
            prompt="Explain how TCP flow control works.",
            local_response="Not sure.",
            route_decision=ok_decision,
        )
        assert c5_gen.should_escalate is True
        assert CascadeSignal.DEGENERATE_SHORT_OUTPUT.value in c5_gen.triggered_signals

        c5_cls = ev.evaluate(
            prompt="Is this review positive or negative? 'Loved the fast shipping!'",
            local_response="Positive",
            route_decision=ok_decision,
        )
        assert c5_cls.should_escalate is False
        assert c5_cls.cascade_score == pytest.approx(0.0)

        # 6. Logprob alone (+0.45 < 0.50) accepts; combined with short (+0.95) escalates
        c6_alone = ev.evaluate(
            prompt="Explain how TCP flow control works.",
            local_response="TCP uses a sliding receive window advertised by the receiver to prevent buffer overflow.",
            route_decision=ok_decision,
            mean_token_logprob=-1.6,
        )
        assert c6_alone.should_escalate is False
        assert c6_alone.cascade_score == pytest.approx(0.45)
        assert CascadeSignal.LOW_MEAN_LOGPROB.value in c6_alone.triggered_signals

        c6_both = ev.evaluate(
            prompt="Explain how TCP flow control works.",
            local_response="Maybe.",
            route_decision=ok_decision,
            mean_token_logprob=-1.6,
        )
        assert c6_both.should_escalate is True
        assert c6_both.cascade_score == pytest.approx(0.95)

        # 7. Hard Gate: hop_count >= 1
        c_hop = ev.evaluate(
            prompt="Anything",
            local_response="",
            route_decision=ok_decision,
            hop_count=1,
        )
        assert c_hop.should_escalate is False
        assert c_hop.reason_code == ReasonCode.CASCADE_MAX_HOPS_REACHED

        # 8. Hard Gate: cloud_allowed=False (PII & Offline)
        pii_dec = real_engine.route(
            "Email analyst@example.org today's news.",
            privacy_mode=PrivacyMode.STRICT_LOCAL,
            device_context=healthy_context,
        )
        c_pii = ev.evaluate(
            prompt="Email analyst@example.org today's news.",
            local_response="",
            route_decision=pii_dec,
        )
        assert c_pii.action == CascadeAction.KEEP_LOCAL_CLOUD_DISALLOWED
        assert c_pii.should_escalate is False
        assert c_pii.reason_code == ReasonCode.CASCADE_BLOCKED_PRIVACY

        offline_ctx = replace(
            healthy_context,
            network=NetworkContext(is_connected=False, is_validated=False, is_metered=False, transport=NetworkTransport.NONE, downstream_kbps=0),
        )
        off_dec = real_engine.route("Today's gold price?", device_context=offline_ctx)
        c_off = ev.evaluate(
            prompt="Today's gold price?",
            local_response="",
            route_decision=off_dec,
        )
        assert c_off.action == CascadeAction.KEEP_LOCAL_CLOUD_DISALLOWED
        assert c_off.reason_code == ReasonCode.CASCADE_BLOCKED_OFFLINE

    def test_cost_latency_estimator_arithmetic_and_fallback(self, real_pricing) -> None:
        est = CostLatencyEstimator(real_pricing)
        assert est.compute_llm_cost_usd("local/on-device", 10000, 5000) == 0.0
        # google/gemini-2.5-flash: 0.15/1M in, 0.60/1M out
        assert est.compute_llm_cost_usd("google/gemini-2.5-flash", 1_000_000, 1_000_000) == pytest.approx(0.75)
        # Fallback unknown model: 0.50/1M in, 1.50/1M out
        assert est.compute_llm_cost_usd("unknown/custom-llm", 1_000_000, 1_000_000) == pytest.approx(2.00)
        assert est.compute_search_cost_usd("tavily_basic", 2) == pytest.approx(0.016)
        assert est.compute_search_cost_usd("wikipedia", 5) == 0.0

        c_loc = est.estimate_for_decision(target=RoutingTarget.LOCAL, estimated_input_tokens=100, p_cloud=0.1)
        assert c_loc.local_estimated_cost_usd == 0.0
        assert c_loc.expected_cost_usd == 0.0
        assert c_loc.cloud_estimated_cost_usd > 0.0

        c_cld = est.estimate_for_decision(target=RoutingTarget.CLOUD, estimated_input_tokens=100, p_cloud=0.9)
        assert c_cld.expected_cost_usd == pytest.approx(c_cld.cloud_estimated_cost_usd)

        c_cas = est.estimate_for_decision(target=RoutingTarget.LOCAL_THEN_CASCADE, estimated_input_tokens=100, p_cloud=0.5)
        assert c_cas.expected_cost_usd == pytest.approx(0.5 * c_cas.cloud_estimated_cost_usd)

    def test_f01_bug3_zero_raw_pii_leak_across_all_targets_and_pin_on_high_risk_only_false(
        self, healthy_context: DeviceContext, real_pii_rules, real_policy_defaults, real_pricing
    ) -> None:
        import json

        # Borderline p_cloud=0.50 -> LOCAL_THEN_CASCADE
        eng_mid = _make_fixed_p_cloud_engine(
            p_probs=(0.25, 0.25, 0.25, 0.25),
            real_pii_rules=real_pii_rules,
            real_policy_defaults=real_policy_defaults,
            real_pricing=real_pricing,
        )
        secret_prompt = "Explain TCP congestion control for secret.user@example.org SSN 123-45-6789."
        dec = eng_mid.route(
            secret_prompt,
            privacy_mode=PrivacyMode.REDACT_THEN_CLOUD,
            device_context=healthy_context,
            enable_cascade=True,
        )
        assert dec.target == RoutingTarget.LOCAL_THEN_CASCADE
        assert dec.cloud_allowed is True
        assert ReasonCode.PRIVACY_PII_REDACTED in dec.reason_codes
        assert dec.outbound_query == dec.sanitized_query
        assert dec.effective_prompt_for_cloud == dec.sanitized_query
        assert dec.effective_prompt_for_local == secret_prompt
        for raw_secret in ("secret.user@example.org", "123-45-6789"):
            assert raw_secret not in (dec.outbound_query or "")
            assert raw_secret not in json.dumps(dec.to_dict())
            assert raw_secret not in repr(dec)

        # BUG-3: pin_on_high_risk_only=False with medium-risk IP_ADDRESS
        strict_all_pii_policy = replace(
            real_policy_defaults,
            privacy=replace(real_policy_defaults.privacy, pin_on_high_risk_only=False),
        )
        eng_all = _make_fixed_p_cloud_engine(
            p_probs=(0.25, 0.25, 0.25, 0.25),
            real_pii_rules=real_pii_rules,
            real_policy_defaults=strict_all_pii_policy,
            real_pricing=real_pricing,
        )
        ip_prompt = "Check server 192.168.1.42 diagnostics for slow queries."
        dec_ip_red = eng_all.route(
            ip_prompt,
            privacy_mode=PrivacyMode.REDACT_THEN_CLOUD,
            device_context=healthy_context,
            enable_cascade=True,
        )
        assert dec_ip_red.target == RoutingTarget.LOCAL_THEN_CASCADE
        assert dec_ip_red.outbound_query == dec_ip_red.sanitized_query
        assert dec_ip_red.effective_prompt_for_cloud == dec_ip_red.sanitized_query
        assert "192.168.1.42" not in json.dumps(dec_ip_red.to_dict())
        assert "192.168.1.42" not in repr(dec_ip_red)

        dec_ip_strict = eng_all.route(
            ip_prompt,
            privacy_mode=PrivacyMode.STRICT_LOCAL,
            device_context=healthy_context,
            enable_cascade=True,
        )
        assert dec_ip_strict.target == RoutingTarget.LOCAL
        assert dec_ip_strict.primary_reason == ReasonCode.PRIVACY_PII_FORCED_LOCAL
        assert dec_ip_strict.outbound_query is None
        assert "192.168.1.42" not in json.dumps(dec_ip_strict.to_dict())
        c_ip = eng_all.evaluate_cascade(
            prompt=ip_prompt,
            local_response="",
            route_decision=dec_ip_strict,
        )
        assert c_ip.action == CascadeAction.KEEP_LOCAL_CLOUD_DISALLOWED
        assert c_ip.reason_code == ReasonCode.CASCADE_BLOCKED_PRIVACY

        # L1 rejected empty prompt -> CascadeEvaluator returns INVALID_EMPTY_PROMPT
        empty_dec = eng_all.route("   ", device_context=healthy_context)
        c_empty = eng_all.evaluate_cascade(
            prompt="   ",
            local_response="",
            route_decision=empty_dec,
        )
        assert c_empty.action == CascadeAction.KEEP_LOCAL_CLOUD_DISALLOWED
        assert c_empty.reason_code == ReasonCode.INVALID_EMPTY_PROMPT

    def test_f08_f10_cascade_curly_apostrophe_classification_fp_garbage_and_validation(
        self,
        real_engine: HybridRouterEngine,
        healthy_context: DeviceContext,
        real_pii_rules,
        real_policy_defaults,
        real_pricing,
    ) -> None:
        ev = CascadeEvaluator(real_engine.policy_defaults)
        ok_decision = real_engine.route("Explain HTTP/2.", device_context=healthy_context)

        # F-08: Curly apostrophe U+2019 in refusal cues
        for refusal in (
            "I don\u2019t have access to real-time data.",
            "I can\u2019t browse the web for current prices.",
            "I can\u2019t verify latest news right now.",
            "I don\u2019t know the current stock price.",
        ):
            c = ev.evaluate(prompt="Latest price?", local_response=refusal, route_decision=ok_decision)
            assert c.action == CascadeAction.ESCALATE_CLOUD
            assert c.should_escalate is True
            assert c.cascade_score == pytest.approx(0.60)

        # F-10d: Technical prompts containing "tag" / "label" are NOT classification prompts
        assert not ev.is_classification_prompt("Explain how HTML tag parsing works in browsers.")
        assert not ev.is_classification_prompt("Explain Kubernetes pod label selectors in detail.")
        assert ev.is_classification_prompt("Classify this review: great app")
        assert ev.is_classification_prompt("Is this positive or negative?")

        c_tech = ev.evaluate(
            prompt="Explain how HTML tag parsing works in browsers.",
            local_response="IDK.",
            route_decision=ok_decision,
        )
        assert c_tech.should_escalate is True
        assert c_tech.cascade_score == pytest.approx(0.50)

        # F-10e: Pure emoji / punctuation garbage triggers DEGENERATE_SHORT_OUTPUT (+0.50)
        for garbage in ("!!!!!!!!!!!!", "🚀 🚀 🚀 🚀 🚀 🚀", "................................"):
            c_g = ev.evaluate(
                prompt="Explain TCP flow control.",
                local_response=garbage,
                route_decision=ok_decision,
            )
            assert c_g.should_escalate is True
            assert c_g.cascade_score == pytest.approx(0.50)
            assert CascadeSignal.DEGENERATE_SHORT_OUTPUT.value in c_g.triggered_signals

        # F-10c: Negative hop_count raises ValueError
        with pytest.raises(ValueError, match="hop_count"):
            ev.evaluate(
                prompt="Test",
                local_response="Good answer with enough characters.",
                route_decision=ok_decision,
                hop_count=-1,
            )

        # F-10c: Invalid tau_*_override bounds & ordering raise ValueError
        for kwargs in (
            {"tau_low_override": -0.5},
            {"tau_high_override": 1.5},
            {"tau_high_override": float("nan")},
            {"tau_low_override": float("inf")},
            {"binary_tau_override": -0.1},
            {"binary_tau_override": 1.1},
            {"tau_low_override": 0.8, "tau_high_override": 0.2},
            {"tau_low_override": 0.8},  # > default tau_high 0.62
        ):
            with pytest.raises(ValueError):
                real_engine.route("Explain TCP.", device_context=healthy_context, **kwargs)  # type: ignore[arg-type]

        # F-10c: ThermalContext.to_dict clamps headroom to <= 10.0 while resolving SEVERE
        hot = ThermalContext(status=ThermalStatus.NONE, headroom=15.0)
        assert hot.resolved_effective_status() == ThermalStatus.SEVERE
        hot_dict = hot.to_dict()
        assert hot_dict["headroom"] == 10.0
        assert hot_dict["effective_status"] == ThermalStatus.SEVERE.value

        # F-10f: chars_per_token_estimate threshold config is wired into token estimation
        custom_policy = replace(
            real_policy_defaults,
            thresholds=replace(real_policy_defaults.thresholds, chars_per_token_estimate=1.0),
        )
        eng_custom = _make_fixed_p_cloud_engine(
            p_probs=(0.80, 0.10, 0.05, 0.05),
            real_pii_rules=real_pii_rules,
            real_policy_defaults=custom_policy,
            real_pricing=real_pricing,
        )
        d_custom = eng_custom.route("x" * 1000, device_context=healthy_context)
        assert d_custom.estimated_input_tokens == 1000
        assert d_custom.target == RoutingTarget.CLOUD
        assert d_custom.primary_reason == ReasonCode.PROMPT_TOO_LONG_FOR_LOCAL


class TestIteration3PolicyAndCascadeRegressions:
    def test_bug_r2_1_n03_n05c_non_latin_accept_garbage_escalate_and_contracted_refusals(
        self, real_engine: HybridRouterEngine, healthy_context: DeviceContext
    ) -> None:
        ev = CascadeEvaluator(real_engine.policy_defaults)
        ok_decision = real_engine.route("Explain binary search.", device_context=healthy_context)
        assert ok_decision.cloud_allowed is True

        # BUG-R2-1 / N-03: All 8 valid non-Latin scripts (>=12 code points) stay ACCEPT_LOCAL
        non_latin_responses = (
            "今日の東京の天気は晴れです。とても気持ちがいいですね。",                          # Japanese
            "机器学习可以在移动设备上本地运行，从而保护用户隐私并降低延迟。",                  # Chinese
            "오늘 서울의 날씨는 맑고 기온은 십오 도입니다.",                                   # Korean
            "Фотосинтез — это процесс превращения энергии света в химическую энергию.",       # Russian
            "مرحباً بكم في موجه الذكاء الاصطناعي الهجين على الهاتف المحمول.",                  # Arabic
            "Η δυαδική αναζήτηση έχει λογαριθμική χρονική πολυπλοκότητα.",                     # Greek
            "बाइनरी सर्च सॉर्टेड एरे पर लॉगरिदमिक समय में काम करता है।",                          # Hindi
            "חיפוש בינארי פועל בזמן לוגריתמי על מערך ממוין היטב.",                             # Hebrew
        )
        for resp in non_latin_responses:
            c = ev.evaluate(
                prompt="Explain binary search.",
                local_response=resp,
                route_decision=ok_decision,
            )
            assert c.action == CascadeAction.ACCEPT_LOCAL, f"Unexpected escalation for {resp!r}"
            assert c.should_escalate is False
            assert c.cascade_score == pytest.approx(0.0)
            assert c.triggered_signals == ()

        # Short non-Latin (<12 code points): escalates on non-classification, accepted on classification
        for short_nl in ("はい。", "肯定", "Да"):
            c_gen = ev.evaluate(
                prompt="Explain binary search.",
                local_response=short_nl,
                route_decision=ok_decision,
            )
            assert c_gen.action == CascadeAction.ESCALATE_CLOUD
            assert c_gen.should_escalate is True
            assert c_gen.cascade_score == pytest.approx(0.50)
            assert CascadeSignal.DEGENERATE_SHORT_OUTPUT.value in c_gen.triggered_signals

            c_cls = ev.evaluate(
                prompt="Classify the sentiment of this review: great product",
                local_response=short_nl,
                route_decision=ok_decision,
            )
            assert c_cls.action == CascadeAction.ACCEPT_LOCAL
            assert c_cls.should_escalate is False
            assert c_cls.cascade_score == pytest.approx(0.0)

        # Pure emoji, punctuation, symbol, and No/Nl non-decimal garbage ALWAYS escalate (+0.50)
        for garbage in (
            "!!!!!!!!!!!!",
            "🚀 🚀 🚀 🚀 🚀",
            "©®™±÷×©®™±÷×",
            "①②③④⑤⑥⑦⑧⑨⑩⑪⑫",
            "ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩⅪⅫ",
        ):
            for prompt in ("Explain TCP flow control.", "Classify sentiment: ok"):
                c_g = ev.evaluate(
                    prompt=prompt,
                    local_response=garbage,
                    route_decision=ok_decision,
                )
                assert c_g.action == CascadeAction.ESCALATE_CLOUD
                assert c_g.should_escalate is True
                assert c_g.cascade_score == pytest.approx(0.50)
                assert CascadeSignal.DEGENERATE_SHORT_OUTPUT.value in c_g.triggered_signals

        # N-05c: Contracted straight and curly apostrophe uncertainty cues escalate (+0.60)
        contracted_refusals = (
            "I'm not sure what the latest stock price is.",
            "I\u2019m unable to verify the current version.",
            "I'm unsure whether that release shipped today.",
            "I\u2019m unable to confirm the latest policy.",
        )
        for refusal in contracted_refusals:
            c_ref = ev.evaluate(
                prompt="Latest version?",
                local_response=refusal,
                route_decision=ok_decision,
            )
            assert c_ref.action == CascadeAction.ESCALATE_CLOUD
            assert c_ref.should_escalate is True
            assert c_ref.cascade_score == pytest.approx(0.60)
            assert CascadeSignal.REFUSAL_OR_STALENESS_CUE.value in c_ref.triggered_signals

        # Benign contraction does not trigger false escalation
        c_ok = ev.evaluate(
            prompt="Explain binary search.",
            local_response="I'm sure that binary search runs in O(log n) time on sorted arrays.",
            route_decision=ok_decision,
        )
        assert c_ok.action == CascadeAction.ACCEPT_LOCAL
        assert c_ok.should_escalate is False
        assert c_ok.cascade_score == pytest.approx(0.0)

    def test_bug_r2_2_binary_tau_override_pareto_sweep_and_validation(
        self,
        real_engine: HybridRouterEngine,
        healthy_context: DeviceContext,
        real_pii_rules,
        real_policy_defaults,
        real_pricing,
    ) -> None:
        # Synthetic fixed-probability checks with enable_cascade=False outside [0.38, 0.62]
        eng_36 = _make_fixed_p_cloud_engine(
            p_probs=(0.32, 0.32, 0.10, 0.26),  # p_cloud = 0.36 < 0.38
            real_pii_rules=real_pii_rules,
            real_policy_defaults=real_policy_defaults,
            real_pricing=real_pricing,
        )
        d_lo = eng_36.route(
            "Test.", device_context=healthy_context, enable_cascade=False, binary_tau_override=0.05
        )
        assert d_lo.target == RoutingTarget.CLOUD
        assert d_lo.primary_reason == ReasonCode.CLOUD_COMPLEX_RESEARCH
        assert d_lo.effective_binary_tau == pytest.approx(0.05)

        d_eq = eng_36.route(
            "Test.", device_context=healthy_context, enable_cascade=False, binary_tau_override=0.36
        )
        assert d_eq.target == RoutingTarget.CLOUD

        d_hi = eng_36.route(
            "Test.", device_context=healthy_context, enable_cascade=False, binary_tau_override=0.37
        )
        assert d_hi.target == RoutingTarget.LOCAL

        eng_65 = _make_fixed_p_cloud_engine(
            p_probs=(0.15, 0.20, 0.15, 0.50),  # p_cloud = 0.65 > 0.62
            real_pii_rules=real_pii_rules,
            real_policy_defaults=real_policy_defaults,
            real_pricing=real_pricing,
        )
        d_90 = eng_65.route(
            "Test.", device_context=healthy_context, enable_cascade=False, binary_tau_override=0.90
        )
        assert d_90.target == RoutingTarget.LOCAL
        assert d_90.primary_reason == ReasonCode.LOCAL_SIMPLE_QA
        assert d_90.effective_binary_tau == pytest.approx(0.90)

        # Real engine prompts + full monotonic M5 Pareto sweep across [0.05 .. 0.95]
        q_low = "How does Tailscale NAT traversal establish direct peer-to-peer WireGuard tunnels?"
        q_high = (
            "Compare Google Cloud Spanner, CockroachDB, and Amazon Aurora "
            "for global financial ledgers with cited benchmarks."
        )
        assert (
            real_engine.route(
                q_low, device_context=healthy_context, enable_cascade=False, binary_tau_override=0.05
            ).target
            == RoutingTarget.CLOUD
        )
        assert (
            real_engine.route(
                q_low, device_context=healthy_context, enable_cascade=False, binary_tau_override=0.50
            ).target
            == RoutingTarget.LOCAL
        )
        assert (
            real_engine.route(
                q_high, device_context=healthy_context, enable_cascade=False, binary_tau_override=0.90
            ).target
            == RoutingTarget.LOCAL
        )
        assert (
            real_engine.route(
                q_high, device_context=healthy_context, enable_cascade=False, binary_tau_override=0.50
            ).target
            == RoutingTarget.CLOUD
        )

        taus = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
        for q in (q_low, q_high):
            cloud_flags = [
                real_engine.route(
                    q, device_context=healthy_context, enable_cascade=False, binary_tau_override=tau
                ).target
                == RoutingTarget.CLOUD
                for tau in taus
            ]
            assert cloud_flags[0] is True
            assert cloud_flags[-1] is False
            for prev, curr in zip(cloud_flags, cloud_flags[1:], strict=False):
                assert not (not prev and curr), f"Non-monotonic sweep for {q!r}: {cloud_flags}"

        # Poor-network +0.15 boost with enable_cascade=False + monotonic cap at binary_tau_override=1.0
        poor = replace(
            healthy_context,
            network=NetworkContext(
                is_connected=True,
                is_validated=True,
                is_metered=True,
                transport=NetworkTransport.CELLULAR,
                downstream_kbps=120,
            ),
        )
        eng_15 = _make_fixed_p_cloud_engine(
            p_probs=(0.45, 0.40, 0.05, 0.10),  # p_cloud = 0.15, p_fresh = 0.05 < 0.65
            real_pii_rules=real_pii_rules,
            real_policy_defaults=real_policy_defaults,
            real_pricing=real_pricing,
        )
        d_poor = eng_15.route(
            "Test.", device_context=poor, enable_cascade=False, binary_tau_override=0.05
        )
        assert d_poor.effective_binary_tau == pytest.approx(0.20)
        assert d_poor.target == RoutingTarget.LOCAL
        assert ReasonCode.POOR_NETWORK_LOCAL_BIAS in d_poor.reason_codes

        d_poor_cap = eng_65.route(
            "Test.", device_context=poor, enable_cascade=False, binary_tau_override=1.0
        )
        assert d_poor_cap.effective_binary_tau == pytest.approx(1.0)
        assert d_poor_cap.target == RoutingTarget.LOCAL

        # Invalid binary_tau_override validation raises ValueError
        invalid_cases: tuple[dict[str, object], ...] = (
            {"enable_cascade": False, "binary_tau_override": float("nan")},
            {"enable_cascade": False, "binary_tau_override": float("inf")},
            {"enable_cascade": False, "binary_tau_override": float("-inf")},
            {"enable_cascade": False, "binary_tau_override": -0.1},
            {"enable_cascade": False, "binary_tau_override": 1.1},
            {"enable_cascade": False, "binary_tau_override": True},
            {"enable_cascade": False, "binary_tau_override": False},
            {"enable_cascade": True, "binary_tau_override": float("nan")},
            {"enable_cascade": True, "binary_tau_override": True},
            {"enable_cascade": True, "binary_tau_override": 0.05},  # < default tau_low 0.38
            {"enable_cascade": True, "binary_tau_override": 0.90},  # > default tau_high 0.62
            {
                "enable_cascade": True,
                "tau_low_override": 0.30,
                "tau_high_override": 0.40,
                "binary_tau_override": 0.50,
            },
        )
        for kwargs in invalid_cases:
            with pytest.raises(ValueError):
                real_engine.route("Explain TCP.", device_context=healthy_context, **kwargs)  # type: ignore[arg-type]

        # Valid in-range binary_tau_override & omitted binary_tau clamping when cascade enabled
        d_ok1 = real_engine.route(
            "Explain TCP.", device_context=healthy_context, enable_cascade=True, binary_tau_override=0.45
        )
        assert d_ok1.effective_binary_tau == pytest.approx(0.45)

        d_ok2 = real_engine.route(
            "Explain TCP.",
            device_context=healthy_context,
            enable_cascade=True,
            tau_low_override=0.10,
            tau_high_override=0.90,
            binary_tau_override=0.15,
        )
        assert d_ok2.effective_binary_tau == pytest.approx(0.15)

        d_clamp = real_engine.route(
            "Explain TCP.",
            device_context=healthy_context,
            enable_cascade=True,
            tau_low_override=0.60,
            tau_high_override=0.80,
        )
        assert d_clamp.effective_binary_tau == pytest.approx(0.60)
