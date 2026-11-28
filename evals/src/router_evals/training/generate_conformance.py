"""Generate deterministic 90-vector Py<->Kt golden conformance suite.

Produces ``shared/conformance/golden_routing_cases.json`` directly from the
committed artifacts in ``shared/router_model/`` using dedicated conformance
prompts (never touching held-out evaluation datasets). Every vector embeds its
normalized text, all 18 dense features, full DeviceContext, calibrated 4-class
probabilities, PII scan output, routing decision, and optional L7 cascade check
so both Python ``router_core`` and Kotlin ``:router-core`` verify exact parity
with probability tolerance <= 1e-6.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from router_core.engine import HybridRouterEngine
from router_core.features import DENSE_FEATURE_NAMES, extract_dense_features, normalize_text
from router_core.types import (
    INTENT_CLASS_ORDER,
    BatteryContext,
    CascadeAction,
    DeviceContext,
    LocalEngineContext,
    MemoryContext,
    NetworkContext,
    NetworkTransport,
    PiiCategory,
    PrivacyMode,
    ReasonCode,
    RoutingTarget,
    ThermalContext,
    ThermalStatus,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[4]
DEFAULT_CONFORMANCE_PATH: Path = REPO_ROOT / "shared" / "conformance" / "golden_routing_cases.json"
PROBABILITY_TOLERANCE: float = 1e-6


def _healthy_ctx() -> DeviceContext:
    return DeviceContext(
        platform="android",
        os_api_level=35,
        device_model="Pixel 9",
        battery=BatteryContext(
            level_pct=85, is_charging=False, temperature_c=31.0, power_save_mode=False
        ),
        thermal=ThermalContext(
            status=ThermalStatus.NONE, headroom=0.35, effective_status=ThermalStatus.NONE
        ),
        memory=MemoryContext(
            avail_mem_mb=4096, total_mem_mb=8192, low_memory=False, process_pss_mb=180
        ),
        network=NetworkContext(
            is_connected=True,
            is_validated=True,
            is_metered=False,
            transport=NetworkTransport.WIFI,
            downstream_kbps=85000,
        ),
        local_engine=LocalEngineContext(
            runtime="litert_lm",
            model_id="gemma3-1b-it-int4",
            backend="GPU",
            is_loaded=True,
        ),
    )


def _case_specs() -> list[dict[str, Any]]:
    """Return all 90 dedicated conformance test specifications (gc_001..gc_090)."""
    healthy = _healthy_ctx()
    unloaded = replace(
        healthy,
        local_engine=LocalEngineContext(
            runtime="none", model_id=None, backend="NONE", is_loaded=False
        ),
    )
    offline = replace(
        healthy,
        network=NetworkContext(
            is_connected=False,
            is_validated=False,
            is_metered=False,
            transport=NetworkTransport.NONE,
            downstream_kbps=0,
        ),
    )
    captive = replace(
        healthy,
        network=NetworkContext(
            is_connected=True,
            is_validated=False,
            is_metered=False,
            transport=NetworkTransport.WIFI,
            downstream_kbps=15000,
        ),
    )
    offline_unloaded = replace(offline, local_engine=unloaded.local_engine)
    poor_net = replace(
        healthy,
        network=NetworkContext(
            is_connected=True,
            is_validated=True,
            is_metered=True,
            transport=NetworkTransport.CELLULAR,
            downstream_kbps=120,
        ),
    )
    low_mem = replace(
        healthy,
        memory=MemoryContext(
            avail_mem_mb=380, total_mem_mb=4096, low_memory=True, process_pss_mb=240
        ),
    )
    thermal_severe = replace(
        healthy,
        thermal=ThermalContext(
            status=ThermalStatus.SEVERE, headroom=1.05, effective_status=ThermalStatus.SEVERE
        ),
    )
    thermal_moderate = replace(
        healthy,
        thermal=ThermalContext(
            status=ThermalStatus.MODERATE, headroom=0.96, effective_status=ThermalStatus.MODERATE
        ),
    )
    low_batt_unplugged = replace(
        healthy,
        battery=BatteryContext(
            level_pct=10, is_charging=False, temperature_c=32.0, power_save_mode=False
        ),
    )
    low_batt_charging = replace(
        healthy,
        battery=BatteryContext(
            level_pct=10, is_charging=True, temperature_c=33.0, power_save_mode=False
        ),
    )
    power_save_ctx = replace(
        healthy,
        battery=BatteryContext(
            level_pct=55, is_charging=False, temperature_c=30.0, power_save_mode=True
        ),
    )
    extreme_offload_ctx = replace(
        healthy,
        battery=BatteryContext(
            level_pct=5, is_charging=False, temperature_c=42.0, power_save_mode=True
        ),
        thermal=ThermalContext(
            status=ThermalStatus.SEVERE, headroom=1.1, effective_status=ThermalStatus.SEVERE
        ),
        memory=MemoryContext(
            avail_mem_mb=256, total_mem_mb=4096, low_memory=True, process_pss_mb=300
        ),
    )
    offline_extreme_ctx = replace(extreme_offload_ctx, network=offline.network)

    # Dedicated prompts for key bands
    borderline_lo_prompt = (
        "Has SQLite added native JSONB storage format and how does it store parsed payloads internally?"
    )
    borderline_hi_prompt = (
        "How does WebAssembly WASI handle sandboxed filesystem permissions across runtimes?"
    )
    poor_net_shift_prompt = (
        "Compare Google Cloud Spanner, CockroachDB, and Amazon Aurora for global financial ledgers with cited benchmarks."
    )
    moderate_trigger_prompt = (
        "Does Python support pattern matching across nested dataclasses and how does it handle guards?"
    )
    low_pcloud_static_prompt = "What is the time complexity of binary search on a sorted array?"
    clear_freshness_prompt = "What is the current spot price of gold per ounce today?"
    oversized_body = (
        "Analyze the distributed telemetry architecture constraints listed below and compare "
        "storage engines with citations:\n"
        + ("Section note: mobile edge telemetry buffers require deterministic local compaction, "
           "bounded memory quotas, and reproducible schema evolution across firmware releases. " * 42)
    )
    oversized_pii_body = (
        "Summarize this confidential onboarding dossier for compliance lead ops.lead@example.org:\n"
        + ("Internal workspace audit entry confirming employee access review completed on schedule. " * 40)
    )

    # Synthetic safe secrets (never real credentials)
    synth_sk = "sk-test-000000000000000000000000"
    synth_gh = "ghp_" + ("0" * 36)
    synth_aws = "AKIAIOSFODNN7EXAMPLE"
    synth_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0In0.EXAMPLE_SIGNATURE_00000"

    specs: list[dict[str, Any]] = [
        # ------------------------------------------------------------------
        # Family 1: gc_001..gc_010 — All 4 Intent Classes (10 cases)
        # ------------------------------------------------------------------
        {
            "id": "gc_001",
            "family": "intent_classes",
            "description": "Clear LOCAL_TRANSFORM prefix summary",
            "query": "Summarize this short meeting note into two bullets: Team finished API tests early and deferred dark mode to next sprint.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.LOCAL_TRANSFORM,
        },
        {
            "id": "gc_002",
            "family": "intent_classes",
            "description": "Natural non-prefix LOCAL_TRANSFORM rewrite with embedded quote",
            "query": 'Can you tighten this draft welcome message so it reads warmer?\n"Welcome aboard! Please finish setting up your workspace badge and payroll direct deposit before Friday afternoon."',
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.LOCAL_TRANSFORM,
        },
        {
            "id": "gc_003",
            "family": "intent_classes",
            "description": "Tricky-negative LOCAL_TRANSFORM mentioning 2026 in quoted draft",
            "query": 'Proofread this short draft note for grammar and typos only:\n"Our 2026 warehouse schedule moves Friday dispatch to 14:00 starting next quarter and adds a backup dock supervisor."',
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.LOCAL_TRANSFORM,
        },
        {
            "id": "gc_004",
            "family": "intent_classes",
            "description": "LOCAL_TRANSFORM JSON extraction from inline invoice snippet",
            "query": "Extract the vendor name, item count, and total due as JSON:\nVendor: Cedar Print Co | Qty: 12 boxes | Total: $310.00.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.LOCAL_TRANSFORM,
        },
        {
            "id": "gc_005",
            "family": "intent_classes",
            "description": "Clear LOCAL_SIMPLE_QA timeless algorithm complexity",
            "query": low_pcloud_static_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.LOCAL_SIMPLE_QA,
        },
        {
            "id": "gc_006",
            "family": "intent_classes",
            "description": "Tricky-negative LOCAL_SIMPLE_QA static TCP vs UDP comparison",
            "query": "Briefly compare TCP vs UDP for a networking fundamentals quiz.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.LOCAL_SIMPLE_QA,
        },
        {
            "id": "gc_007",
            "family": "intent_classes",
            "description": "Clear CLOUD_FRESHNESS live market spot price",
            "query": clear_freshness_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.CLOUD,
            "assert_reason": ReasonCode.CLOUD_FRESHNESS_NEEDED,
        },
        {
            "id": "gc_008",
            "family": "intent_classes",
            "description": "Subtle CLOUD_FRESHNESS officeholder query with zero temporal keywords",
            "query": "Who serves as Speaker of the US House of Representatives?",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.CLOUD,
            "assert_reason": ReasonCode.CLOUD_FRESHNESS_NEEDED,
        },
        {
            "id": "gc_009",
            "family": "intent_classes",
            "description": "Clear CLOUD_COMPLEX_RESEARCH distributed database trade-off study",
            "query": "Compare Google Cloud Spanner, CockroachDB, and Amazon Aurora DSQL for globally distributed financial ledgers. Analyze consistency guarantees, cross-region latency, and total cost of ownership with citations.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.CLOUD,
            "assert_reason": ReasonCode.CLOUD_COMPLEX_RESEARCH,
        },
        {
            "id": "gc_010",
            "family": "intent_classes",
            "description": "Clear CLOUD_COMPLEX_RESEARCH LLM serving benchmarks with sources",
            "query": "Evaluate vLLM, TensorRT-LLM, and SGLang for serving 70B FP8 models on H100 clusters. Contrast PagedAttention vs RadixAttention prefix caching, tail latency, and GPU memory efficiency with benchmarks and sources.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.CLOUD,
            "assert_reason": ReasonCode.CLOUD_COMPLEX_RESEARCH,
        },
        # ------------------------------------------------------------------
        # Family 2: gc_011..gc_016 — Threshold Boundaries & Cascade Toggle (6 cases)
        # ------------------------------------------------------------------
        {
            "id": "gc_011",
            "family": "threshold_boundaries",
            "description": "Borderline prompt (0.38 < p_cloud < 0.50) with cascade enabled -> LOCAL_THEN_CASCADE",
            "query": borderline_lo_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL_THEN_CASCADE,
            "assert_reason": ReasonCode.BORDERLINE_LOCAL_ATTEMPT_CASCADE,
            "assert_p_cloud_range": (0.38, 0.50),
        },
        {
            "id": "gc_012",
            "family": "threshold_boundaries",
            "description": "Same borderline prompt (< 0.50) with cascade disabled -> binary LOCAL",
            "query": borderline_lo_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": False,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_p_cloud_range": (0.38, 0.50),
        },
        {
            "id": "gc_013",
            "family": "threshold_boundaries",
            "description": "Borderline prompt (0.50 <= p_cloud < 0.62) with cascade enabled -> LOCAL_THEN_CASCADE",
            "query": borderline_hi_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL_THEN_CASCADE,
            "assert_reason": ReasonCode.BORDERLINE_LOCAL_ATTEMPT_CASCADE,
            "assert_p_cloud_range": (0.50, 0.62),
        },
        {
            "id": "gc_014",
            "family": "threshold_boundaries",
            "description": "Same borderline prompt (>= 0.50) with cascade disabled -> binary CLOUD",
            "query": borderline_hi_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": False,
            "device_context": healthy,
            "assert_target": RoutingTarget.CLOUD,
            "assert_p_cloud_range": (0.50, 0.62),
        },
        {
            "id": "gc_015",
            "family": "threshold_boundaries",
            "description": "Prompt just below tau_low=0.38 stays LOCAL",
            "query": "How does Tailscale NAT traversal establish direct peer-to-peer WireGuard tunnels?",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_p_cloud_range": (0.20, 0.38),
        },
        {
            "id": "gc_016",
            "family": "threshold_boundaries",
            "description": "Prompt in [0.62, 0.77) routes CLOUD on fast Wi-Fi (paired with poor-network gc_056)",
            "query": poor_net_shift_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.CLOUD,
            "assert_reason": ReasonCode.CLOUD_COMPLEX_RESEARCH,
            "assert_p_cloud_range": (0.62, 0.77),
        },
        # ------------------------------------------------------------------
        # Family 3: gc_017..gc_024 — Unicode, NFKC, Code & Formatting (8 cases)
        # ------------------------------------------------------------------
        {
            "id": "gc_017",
            "family": "unicode_formatting",
            "description": "NFKC ligatures, trademark, fullwidth digits, combining accents",
            "query": "Proofread this ﬁle title: ＡＢＣ™ cafe\u0301 re\u0301sume\u0301 ２０２６ draft.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
        },
        {
            "id": "gc_018",
            "family": "unicode_formatting",
            "description": "Smart quotes, em-dash, NBSP, CRLF, and tabs",
            "query": "Rewrite\u00a0“calmly”\t—\r\n“Our service stayed online through the storm.”",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
        },
        {
            "id": "gc_019",
            "family": "unicode_formatting",
            "description": "Astral emoji + CJK + English mixed code points",
            "query": "Translate 🚀 東京の天気は晴れです into concise English.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
        },
        {
            "id": "gc_020",
            "family": "unicode_formatting",
            "description": "Fenced Kotlin code block exercising code_markup_ratio & embedded_block_indicator",
            "query": "Format this Kotlin data class cleanly:\n```kotlin\ndata class Metric(val id:String,val ms:Double)\n```",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
        },
        {
            "id": "gc_021",
            "family": "unicode_formatting",
            "description": "Multiline bullet/numbered list exercising list_item_count & newline_count",
            "query": "Summarize these sprint tasks:\n- Fix cache TTL\n* Add metrics\n• Rotate cert\n1. Update README\n2) Tag build",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
        },
        {
            "id": "gc_022",
            "family": "unicode_formatting",
            "description": "Multi-question prompt with https URL exercising question_mark_count & url_count",
            "query": "Check https://docs.vllm.ai/ — how does prefix caching behave? What is the GPU memory overhead? Are benchmarks available?",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
        },
        {
            "id": "gc_023",
            "family": "unicode_formatting",
            "description": "Non-empty punctuation & emoji only (word_count=0, avg_word_len=0.0)",
            "query": "🚀🔥 ??? !!!",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
        },
        {
            "id": "gc_024",
            "family": "unicode_formatting",
            "description": "ASCII contractions and percentages",
            "query": "Fix grammar: Don't worry, we can't miss it's 42% faster now.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
        },
        # ------------------------------------------------------------------
        # Family 4: gc_025..gc_048 — All 10 PII Categories (Pos/Neg), 3 Modes, Dedup & Idempotency (24 cases)
        # ------------------------------------------------------------------
        {
            "id": "gc_025",
            "family": "pii_privacy",
            "description": "EMAIL under strict_local pins cloud query to LOCAL",
            "query": "Look up today's gold price and email the summary to analyst.demo@example.org.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.PRIVACY_PII_FORCED_LOCAL,
            "assert_pii_cats": [PiiCategory.EMAIL],
            "assert_has_high_risk": True,
        },
        {
            "id": "gc_026",
            "family": "pii_privacy",
            "description": "EMAIL under redact_then_cloud sends sanitized outbound_query to CLOUD",
            "query": "Look up today's gold price and email the summary to analyst.demo@example.org.",
            "privacy_mode": PrivacyMode.REDACT_THEN_CLOUD,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.CLOUD,
            "assert_pii_cats": [PiiCategory.EMAIL],
            "assert_has_high_risk": True,
            "assert_outbound_contains": "[REDACTED_EMAIL_1]",
            "assert_outbound_excludes": "analyst.demo@example.org",
        },
        {
            "id": "gc_027",
            "family": "pii_privacy",
            "description": "EMAIL under allow_cloud sends raw query with PII_SENT_BY_USER_OPT_IN warning",
            "query": "Look up today's gold price and email the summary to analyst.demo@example.org.",
            "privacy_mode": PrivacyMode.ALLOW_CLOUD,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.CLOUD,
            "assert_pii_cats": [PiiCategory.EMAIL],
            "assert_warning": ReasonCode.PII_SENT_BY_USER_OPT_IN.value,
            "assert_outbound_contains": "analyst.demo@example.org",
        },
        {
            "id": "gc_028",
            "family": "pii_privacy",
            "description": "PHONE valid US formatted detected and pinned LOCAL under strict_local",
            "query": "Check today's Chicago weather and text me at (415) 555-0199.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.PRIVACY_PII_FORCED_LOCAL,
            "assert_pii_cats": [PiiCategory.PHONE],
        },
        {
            "id": "gc_029",
            "family": "pii_privacy",
            "description": "PHONE false-positive immunity on epoch timestamp, date range, and semver",
            "query": "What is the latest stable Python release notes for 3.12.16 after epoch 1732800000 in 2024-2026?",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_pii_cats": [],
            "assert_has_high_risk": False,
        },
        {
            "id": "gc_030",
            "family": "pii_privacy",
            "description": "SSN valid SSA format detected and redacted",
            "query": "Check current IRS filing dates for taxpayer SSN 123-45-6789.",
            "privacy_mode": PrivacyMode.REDACT_THEN_CLOUD,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_pii_cats": [PiiCategory.SSN],
            "assert_has_high_risk": True,
        },
        {
            "id": "gc_031",
            "family": "pii_privacy",
            "description": "SSN invalid SSA area/group/serial numbers rejected cleanly",
            "query": "Test synthetic invalid IDs 000-45-6789, 666-12-3456, 900-12-3456, 123-00-6789, 123-45-0000.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_pii_cats": [],
            "assert_has_high_risk": False,
        },
        {
            "id": "gc_032",
            "family": "pii_privacy",
            "description": "CREDIT_CARD Luhn-valid synthetic Visa detected",
            "query": "Check today's foreign exchange fee for sandbox card 4532-0151-1283-0366.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.PRIVACY_PII_FORCED_LOCAL,
            "assert_pii_cats": [PiiCategory.CREDIT_CARD],
        },
        {
            "id": "gc_033",
            "family": "pii_privacy",
            "description": "CREDIT_CARD Luhn-invalid number rejected",
            "query": "Summarize test order reference 4532-0151-1283-0367 in one line.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_pii_cats": [],
            "assert_has_high_risk": False,
        },
        {
            "id": "gc_034",
            "family": "pii_privacy",
            "description": "IBAN valid ISO-7064 Mod-97-10 German test IBAN detected",
            "query": "Look up current SEPA transfer cutoff times for IBAN DE89 3704 0044 0532 0130 00.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.PRIVACY_PII_FORCED_LOCAL,
            "assert_pii_cats": [PiiCategory.IBAN],
        },
        {
            "id": "gc_035",
            "family": "pii_privacy",
            "description": "IBAN invalid Mod-97 checksum rejected",
            "query": "Verify format of synthetic string DE89 3704 0044 0532 0130 01.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_pii_cats": [],
            "assert_has_high_risk": False,
        },
        {
            "id": "gc_036",
            "family": "pii_privacy",
            "description": "ABA_ROUTING valid labeled 9-digit Fed prefix + Mod-10 detected",
            "query": "Check today's Fedwire hours for routing number: 021000021.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.PRIVACY_PII_FORCED_LOCAL,
            "assert_pii_cats": [PiiCategory.ABA_ROUTING],
        },
        {
            "id": "gc_037",
            "family": "pii_privacy",
            "description": "ABA_ROUTING invalid Mod-10 checksum rejected",
            "query": "Check format of invalid routing number: 021000022.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_pii_cats": [],
            "assert_has_high_risk": False,
        },
        {
            "id": "gc_038",
            "family": "pii_privacy",
            "description": "API_KEY prefixed synthetic OpenAI & GitHub tokens detected",
            "query": f"Check latest OpenAI pricing using key {synth_sk} and {synth_gh}.",
            "privacy_mode": PrivacyMode.REDACT_THEN_CLOUD,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_pii_cats": [PiiCategory.API_KEY],
            "assert_has_high_risk": True,
            "assert_outbound_excludes": synth_sk,
        },
        {
            "id": "gc_039",
            "family": "pii_privacy",
            "description": "API_KEY synthetic AWS access key and JWT detected",
            "query": f"Rotate AWS key {synth_aws} and bearer token {synth_jwt} in staging logs.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.PRIVACY_PII_FORCED_LOCAL,
            "assert_pii_cats": [PiiCategory.API_KEY],
        },
        {
            "id": "gc_040",
            "family": "pii_privacy",
            "description": "API_KEY benign words (sk-short, disk-based) produce zero false positives",
            "query": "Explain how disk-based B-trees handle sk-short key prefixes in SQLite.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_pii_cats": [],
            "assert_has_high_risk": False,
        },
        {
            "id": "gc_041",
            "family": "pii_privacy",
            "description": "IP_ADDRESS valid IPv4 & IPv6 detected as MEDIUM risk only (does NOT pin strict_local)",
            "query": "What recent BGP routing outages or Cloudflare security advisories were reported today for test prefixes 192.0.2.42 and 2001:db8::1? Check the latest status news with links.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_pii_cats": [PiiCategory.IP_ADDRESS],
            "assert_has_high_risk": False,
            "assert_target": RoutingTarget.CLOUD,
        },
        {
            "id": "gc_042",
            "family": "pii_privacy",
            "description": "IP_ADDRESS out-of-range octets rejected cleanly",
            "query": "Why is 300.400.500.600 not a valid IPv4 address?",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_pii_cats": [],
            "assert_has_high_risk": False,
        },
        {
            "id": "gc_043",
            "family": "pii_privacy",
            "description": "DOB_LABELED detected and pinned LOCAL under strict_local",
            "query": "Look up current passport renewal times for applicant DOB: 1991-04-15.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.PRIVACY_PII_FORCED_LOCAL,
            "assert_pii_cats": [PiiCategory.DOB_LABELED],
        },
        {
            "id": "gc_044",
            "family": "pii_privacy",
            "description": "Unlabeled date does not trigger DOB_LABELED",
            "query": "What major technology announcements happened on 2026-03-15?",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_pii_cats": [],
            "assert_has_high_risk": False,
        },
        {
            "id": "gc_045",
            "family": "pii_privacy",
            "description": "ADDRESS_LABELED detected and pinned LOCAL under strict_local",
            "query": "Check today's weather near home address: 742 Evergreen Terrace, Springfield, IL 62704.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.PRIVACY_PII_FORCED_LOCAL,
            "assert_pii_cats": [PiiCategory.ADDRESS_LABELED],
        },
        {
            "id": "gc_046",
            "family": "pii_privacy",
            "description": "Unlabeled street phrase does not trigger ADDRESS_LABELED",
            "query": "Explain why Main Street retail zoning affects municipal transit ridership.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_pii_cats": [],
            "assert_has_high_risk": False,
        },
        {
            "id": "gc_047",
            "family": "pii_privacy",
            "description": "Multi-entity + duplicate EMAIL reuses [REDACTED_EMAIL_1] and increments [REDACTED_EMAIL_2]",
            "query": "Send bill to alice@example.org, cc bob@example.org, confirm alice@example.org with SSN 123-45-6789 and card 4532-0151-1283-0366.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.PRIVACY_PII_FORCED_LOCAL,
            "assert_pii_cats": [PiiCategory.EMAIL, PiiCategory.SSN, PiiCategory.CREDIT_CARD],
            "assert_sanitized_contains": "[REDACTED_EMAIL_1], cc [REDACTED_EMAIL_2], confirm [REDACTED_EMAIL_1]",
        },
        {
            "id": "gc_048",
            "family": "pii_privacy",
            "description": "Idempotency: already-redacted placeholders produce zero new spans",
            "query": "Check today's news for [REDACTED_EMAIL_1] regarding [REDACTED_SSN_1] and [REDACTED_CREDIT_CARD_1].",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_pii_cats": [],
            "assert_has_high_risk": False,
        },
        # ------------------------------------------------------------------
        # Family 5: gc_049..gc_066 — Policy Precedence L1-L6 & Conflict Matrix (18 cases)
        # ------------------------------------------------------------------
        {
            "id": "gc_049",
            "family": "policy_precedence",
            "description": "L1 blank/Unicode-whitespace prompt rejected",
            "query": "  \t\r\n\u00a0\u3000  ",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.REJECTED_INVALID_INPUT,
            "assert_reason": ReasonCode.INVALID_EMPTY_PROMPT,
        },
        {
            "id": "gc_050",
            "family": "policy_precedence",
            "description": "L2 strict_local PII + unloaded local engine -> BLOCKED_PRIVACY_NO_LOCAL",
            "query": "Email today's stock summary to secret.user@example.org.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": unloaded,
            "assert_target": RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL,
            "assert_reason": ReasonCode.BLOCKED_PRIVACY_NO_LOCAL,
        },
        {
            "id": "gc_051",
            "family": "policy_precedence",
            "description": "L2 > L4: strict_local PII beats SEVERE thermal + 5% battery + low RAM",
            "query": "Summarize this note containing SSN 123-45-6789 into one line.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": extreme_offload_ctx,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.PRIVACY_PII_FORCED_LOCAL,
        },
        {
            "id": "gc_052",
            "family": "policy_precedence",
            "description": "L3 offline on cloud query forces LOCAL with STALE_OR_LIMITED_OFFLINE warning",
            "query": clear_freshness_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": offline,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.OFFLINE_FORCED_LOCAL,
            "assert_warning": ReasonCode.STALE_OR_LIMITED_OFFLINE.value,
        },
        {
            "id": "gc_053",
            "family": "policy_precedence",
            "description": "L3 captive portal (connected=True, validated=False) forces LOCAL",
            "query": clear_freshness_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": captive,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.OFFLINE_FORCED_LOCAL,
            "assert_warning": ReasonCode.STALE_OR_LIMITED_OFFLINE.value,
        },
        {
            "id": "gc_054",
            "family": "policy_precedence",
            "description": "L3 offline + unloaded local engine -> UNAVAILABLE_OFFLINE_NO_LOCAL",
            "query": low_pcloud_static_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": offline_unloaded,
            "assert_target": RoutingTarget.UNAVAILABLE_OFFLINE_NO_LOCAL,
            "assert_reason": ReasonCode.UNAVAILABLE_OFFLINE_NO_LOCAL,
        },
        {
            "id": "gc_055",
            "family": "policy_precedence",
            "description": "L3 > L4: offline beats SEVERE thermal + low battery + low RAM",
            "query": low_pcloud_static_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": offline_extreme_ctx,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.OFFLINE_FORCED_LOCAL,
        },
        {
            "id": "gc_056",
            "family": "policy_precedence",
            "description": "L3 poor network (120 kbps, p_fresh < 0.65) raises tau_high by +0.15 -> LOCAL_THEN_CASCADE",
            "query": poor_net_shift_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": poor_net,
            "assert_target": RoutingTarget.LOCAL_THEN_CASCADE,
            "assert_reason": ReasonCode.BORDERLINE_LOCAL_ATTEMPT_CASCADE,
            "assert_secondary_reason": ReasonCode.POOR_NETWORK_LOCAL_BIAS,
        },
        {
            "id": "gc_057",
            "family": "policy_precedence",
            "description": "L3 poor network exempt when p(CLOUD_FRESHNESS) >= 0.65 -> stays CLOUD",
            "query": clear_freshness_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": poor_net,
            "assert_target": RoutingTarget.CLOUD,
            "assert_reason": ReasonCode.CLOUD_FRESHNESS_NEEDED,
        },
        {
            "id": "gc_058",
            "family": "policy_precedence",
            "description": "L4a unloaded local engine (online, no PII) -> CLOUD LOCAL_ENGINE_UNAVAILABLE",
            "query": low_pcloud_static_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": unloaded,
            "assert_target": RoutingTarget.CLOUD,
            "assert_reason": ReasonCode.LOCAL_ENGINE_UNAVAILABLE,
        },
        {
            "id": "gc_059",
            "family": "policy_precedence",
            "description": "L4b low memory (380 MB < 512 MB) -> CLOUD LOW_MEMORY_OFFLOAD_CLOUD",
            "query": low_pcloud_static_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": low_mem,
            "assert_target": RoutingTarget.CLOUD,
            "assert_reason": ReasonCode.LOW_MEMORY_OFFLOAD_CLOUD,
        },
        {
            "id": "gc_060",
            "family": "policy_precedence",
            "description": "L4c thermal SEVERE -> CLOUD THERMAL_SEVERE_OFFLOAD_CLOUD",
            "query": low_pcloud_static_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": thermal_severe,
            "assert_target": RoutingTarget.CLOUD,
            "assert_reason": ReasonCode.THERMAL_SEVERE_OFFLOAD_CLOUD,
        },
        {
            "id": "gc_061",
            "family": "policy_precedence",
            "description": "L4c thermal MODERATE with p_cloud >= 0.25 -> CLOUD THERMAL_MODERATE_OFFLOAD_CLOUD",
            "query": moderate_trigger_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": thermal_moderate,
            "assert_target": RoutingTarget.CLOUD,
            "assert_reason": ReasonCode.THERMAL_MODERATE_OFFLOAD_CLOUD,
        },
        {
            "id": "gc_062",
            "family": "policy_precedence",
            "description": "L4c thermal MODERATE with p_cloud < 0.25 -> stays LOCAL",
            "query": low_pcloud_static_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": thermal_moderate,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.LOCAL_SIMPLE_QA,
        },
        {
            "id": "gc_063",
            "family": "policy_precedence",
            "description": "L4d low battery unplugged 10% with p_cloud >= 0.25 -> CLOUD LOW_BATTERY_OFFLOAD_CLOUD",
            "query": moderate_trigger_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": low_batt_unplugged,
            "assert_target": RoutingTarget.CLOUD,
            "assert_reason": ReasonCode.LOW_BATTERY_OFFLOAD_CLOUD,
        },
        {
            "id": "gc_064",
            "family": "policy_precedence",
            "description": "L4d low battery 10% while charging does NOT offload",
            "query": moderate_trigger_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": low_batt_charging,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.LOCAL_SIMPLE_QA,
        },
        {
            "id": "gc_065",
            "family": "policy_precedence",
            "description": "L5 oversized prompt (>768 estimated tokens) -> CLOUD PROMPT_TOO_LONG_FOR_LOCAL",
            "query": oversized_body,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.CLOUD,
            "assert_reason": ReasonCode.PROMPT_TOO_LONG_FOR_LOCAL,
        },
        {
            "id": "gc_066",
            "family": "policy_precedence",
            "description": "L2 > L5: oversized prompt WITH strict_local PII stays LOCAL (zero cloud leak)",
            "query": oversized_pii_body,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.PRIVACY_PII_FORCED_LOCAL,
            "assert_pii_cats": [PiiCategory.EMAIL],
        },
        # ------------------------------------------------------------------
        # Family 6: gc_067..gc_074 — L7 Post-Local Cascade Evaluator (8 cases)
        # ------------------------------------------------------------------
        {
            "id": "gc_067",
            "family": "cascade_l7",
            "description": "L7 refusal/cutoff cue (+0.60) -> ESCALATE_CLOUD",
            "query": borderline_lo_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "cascade_test": {
                "local_response": "As of my knowledge cutoff, I do not have access to live SQLite documentation to verify JSONB support.",
                "hop_count": 0,
                "mean_token_logprob": None,
            },
            "assert_cascade_action": CascadeAction.ESCALATE_CLOUD,
            "assert_cascade_escalate": True,
        },
        {
            "id": "gc_068",
            "family": "cascade_l7",
            "description": "L7 4-gram repetition loop (>=3 repeats, +0.60) -> ESCALATE_CLOUD",
            "query": borderline_hi_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "cascade_test": {
                "local_response": "The sandbox grants access to files and the sandbox grants access to files and the sandbox grants access to files.",
                "hop_count": 0,
                "mean_token_logprob": None,
            },
            "assert_cascade_action": CascadeAction.ESCALATE_CLOUD,
            "assert_cascade_escalate": True,
        },
        {
            "id": "gc_069",
            "family": "cascade_l7",
            "description": "L7 low unique-token ratio (<0.35 on >=30 tokens, +0.60) -> ESCALATE_CLOUD",
            "query": borderline_hi_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "cascade_test": {
                "local_response": "alpha beta gamma delta epsilon " * 8,
                "hop_count": 0,
                "mean_token_logprob": None,
            },
            "assert_cascade_action": CascadeAction.ESCALATE_CLOUD,
            "assert_cascade_escalate": True,
        },
        {
            "id": "gc_070",
            "family": "cascade_l7",
            "description": "L7 abnormally short output (<12 chars) on non-classification prompt (+0.50) -> ESCALATE_CLOUD",
            "query": borderline_lo_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "cascade_test": {
                "local_response": "Yes, maybe.",
                "hop_count": 0,
                "mean_token_logprob": None,
            },
            "assert_cascade_action": CascadeAction.ESCALATE_CLOUD,
            "assert_cascade_escalate": True,
        },
        {
            "id": "gc_071",
            "family": "cascade_l7",
            "description": "L7 short single-word label 'Positive' on classification prompt -> ACCEPT_LOCAL",
            "query": "Classify the sentiment of this review as Positive or Negative: 'Great battery life and bright screen.'",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "cascade_test": {
                "local_response": "Positive",
                "hop_count": 0,
                "mean_token_logprob": None,
            },
            "assert_cascade_action": CascadeAction.ACCEPT_LOCAL,
            "assert_cascade_escalate": False,
        },
        {
            "id": "gc_072",
            "family": "cascade_l7",
            "description": "L7 low mean_token_logprob (-2.1) alone (+0.45 < 0.50) -> ACCEPT_LOCAL",
            "query": borderline_lo_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "cascade_test": {
                "local_response": "SQLite 3.45 added compact binary JSONB storage internally using a tag-length-value layout.",
                "hop_count": 0,
                "mean_token_logprob": -2.1,
            },
            "assert_cascade_action": CascadeAction.ACCEPT_LOCAL,
            "assert_cascade_escalate": False,
        },
        {
            "id": "gc_073",
            "family": "cascade_l7",
            "description": "L7 low mean_token_logprob (-2.1) + short output (+0.95 >= 0.50) -> ESCALATE_CLOUD",
            "query": borderline_lo_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "cascade_test": {
                "local_response": "Unsure.",
                "hop_count": 0,
                "mean_token_logprob": -2.1,
            },
            "assert_cascade_action": CascadeAction.ESCALATE_CLOUD,
            "assert_cascade_escalate": True,
        },
        {
            "id": "gc_074",
            "family": "cascade_l7",
            "description": "L7 refusal cue blocked when cloud_allowed=False (strict_local PII) -> KEEP_LOCAL_CLOUD_DISALLOWED",
            "query": "Check today's stock price and email analyst.demo@example.org.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": power_save_ctx,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.PRIVACY_PII_FORCED_LOCAL,
            "cascade_test": {
                "local_response": "As an AI, I cannot browse the internet to fetch live stock prices.",
                "hop_count": 0,
                "mean_token_logprob": -2.4,
            },
            "assert_cascade_action": CascadeAction.KEEP_LOCAL_CLOUD_DISALLOWED,
            "assert_cascade_escalate": False,
        },
        {
            "id": "gc_075",
            "family": "pii_privacy",
            "description": "Regression: sentence-final periods on US formatted phone and IPv4 preserve punctuation and redact cleanly",
            "query": "Call +1 (415) 555-0192 or 212-555-0147. Server IP is 192.0.2.42.",
            "privacy_mode": PrivacyMode.REDACT_THEN_CLOUD,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_pii_cats": [PiiCategory.PHONE, PiiCategory.IP_ADDRESS],
            "assert_has_high_risk": True,
            "assert_sanitized_contains": "Call [REDACTED_PHONE_1] or [REDACTED_PHONE_2]. Server IP is [REDACTED_IP_ADDRESS_1].",
        },
        {
            "id": "gc_076",
            "family": "pii_privacy",
            "description": "Regression (F-02): re-redaction seeds category counter past existing [REDACTED_EMAIL_1] without collision",
            "query": "Forward [REDACTED_EMAIL_1] to bob@example.org and cc carol@example.org please.",
            "privacy_mode": PrivacyMode.REDACT_THEN_CLOUD,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_pii_cats": [PiiCategory.EMAIL],
            "assert_has_high_risk": True,
            "assert_sanitized_contains": "Forward [REDACTED_EMAIL_1] to [REDACTED_EMAIL_2] and cc [REDACTED_EMAIL_3] please.",
        },
        {
            "id": "gc_077",
            "family": "pii_privacy",
            "description": "Regression (F-03): C++/Rust/Kotlin/CSS scope operators and hex words produce zero IPv6 false positives",
            "query": "Explain memory layout differences among std::vector, Vec::new(), MyClass::class, a::before, and cafe::babe.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_pii_cats": [],
            "assert_has_high_risk": False,
        },
        {
            "id": "gc_078",
            "family": "pii_privacy",
            "description": "Regression (F-04): env-var prefixed LLM_API_KEY secret detected and redacted under redact_then_cloud",
            "query": "What are the latest current 2026 cloud LLM pricing rates today when configuring LLM_API_KEY=custom_provider_secret_0123456789ab?",
            "privacy_mode": PrivacyMode.REDACT_THEN_CLOUD,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.CLOUD,
            "assert_pii_cats": [PiiCategory.API_KEY],
            "assert_has_high_risk": True,
            "assert_outbound_contains": "[REDACTED_API_KEY_1]",
            "assert_outbound_excludes": "custom_provider_secret_0123456789ab",
        },
        {
            "id": "gc_079",
            "family": "pii_privacy",
            "description": "Regression (F-05): lowercase hyphenated IBAN detected and hard-pinned LOCAL with outbound_query=None",
            "query": "Look up today's SEPA transfer cutoff for de89-3704-0044-0532-0130-00.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.PRIVACY_PII_FORCED_LOCAL,
            "assert_pii_cats": [PiiCategory.IBAN],
            "assert_has_high_risk": True,
            "assert_outbound_is_none": True,
            "assert_sanitized_contains": "[REDACTED_IBAN_1].",
        },
        {
            "id": "gc_080",
            "family": "cascade_l7",
            "description": "Regression (F-08): curly apostrophe U+2019 refusal cue triggers L7 ESCALATE_CLOUD",
            "query": borderline_lo_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "cascade_test": {
                "local_response": "I don\u2019t have access to real-time data or live pricing.",
                "hop_count": 0,
                "mean_token_logprob": None,
            },
            "assert_cascade_action": CascadeAction.ESCALATE_CLOUD,
            "assert_cascade_escalate": True,
        },
        {
            "id": "gc_081",
            "family": "pii_privacy",
            "description": "Regression (F-01): LOCAL_THEN_CASCADE under redact_then_cloud emits redacted outbound_query (zero raw PII)",
            "query": "How does WebAssembly WASI handle sandboxed filesystem permissions across runtimes for dev.ops@example.org?",
            "privacy_mode": PrivacyMode.REDACT_THEN_CLOUD,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL_THEN_CASCADE,
            "assert_reason": ReasonCode.BORDERLINE_LOCAL_ATTEMPT_CASCADE,
            "assert_secondary_reason": ReasonCode.PRIVACY_PII_REDACTED,
            "assert_pii_cats": [PiiCategory.EMAIL],
            "assert_has_high_risk": True,
            "assert_outbound_contains": "[REDACTED_EMAIL_1]",
            "assert_outbound_excludes": "dev.ops@example.org",
        },
        {
            "id": "gc_082",
            "family": "pii_privacy",
            "description": "Regression (F-03/F-06/F-07): IPv4-mapped IPv6, Amex 4-4-4-3, UK labeled phone, and street-ending address preserve punctuation",
            "query": "Check today's billing status for card 3782-8224-6310-005, Tel: (020) 7946 0199, client ::ffff:192.0.2.1, Home address: 123 Main St.",
            "privacy_mode": PrivacyMode.REDACT_THEN_CLOUD,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_pii_cats": [
                PiiCategory.CREDIT_CARD,
                PiiCategory.PHONE,
                PiiCategory.IP_ADDRESS,
                PiiCategory.ADDRESS_LABELED,
            ],
            "assert_has_high_risk": True,
            "assert_sanitized_contains": (
                "card [REDACTED_CREDIT_CARD_1], Tel: [REDACTED_PHONE_1], "
                "client [REDACTED_IP_ADDRESS_1], Home address: [REDACTED_ADDRESS_LABELED_1]."
            ),
        },
        {
            "id": "gc_083",
            "family": "pii_privacy",
            "description": "Regression (N-01): multiple-of-4 Spanish IBAN followed by everyday word 'now' hard-pins LOCAL with outbound_query=None",
            "query": "What is the latest breaking news and current market rate today before wiring ES91 2100 0418 4502 0005 1332 now?",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.PRIVACY_PII_FORCED_LOCAL,
            "assert_pii_cats": [PiiCategory.IBAN],
            "assert_pii_span_count": 1,
            "assert_has_high_risk": True,
            "assert_outbound_is_none": True,
            "assert_sanitized_contains": "wiring [REDACTED_IBAN_1] now?",
        },
        {
            "id": "gc_084",
            "family": "pii_privacy",
            "description": "Regression (N-02): 16-digit Visa + expiry '12/28' and spaced Mastercard + CVV '742' hard-pin LOCAL with outbound_query=None",
            "query": "What is the latest breaking news and current live stock price today when paying with Visa 4532-0151-1283-0366 12/28 and Mastercard 5500 0000 0000 0004 742?",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.PRIVACY_PII_FORCED_LOCAL,
            "assert_pii_cats": [PiiCategory.CREDIT_CARD],
            "assert_pii_span_count": 2,
            "assert_has_high_risk": True,
            "assert_outbound_is_none": True,
            "assert_sanitized_contains": "Visa [REDACTED_CREDIT_CARD_1] 12/28 and Mastercard [REDACTED_CREDIT_CARD_2] 742?",
        },
        {
            "id": "gc_085",
            "family": "pii_privacy",
            "description": "Regression (N-02/N-05d): valid 19-digit Visa detected and pinned LOCAL while space-separated 20-digit tracking ID is ignored",
            "query": "What are the latest breaking news headlines and current stock prices today using Visa 4532-0151-1283-0367-003 with parcel tracking 4532 0151 1283 0366 9999?",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "assert_reason": ReasonCode.PRIVACY_PII_FORCED_LOCAL,
            "assert_pii_cats": [PiiCategory.CREDIT_CARD],
            "assert_pii_span_count": 1,
            "assert_has_high_risk": True,
            "assert_outbound_is_none": True,
            "assert_sanitized_contains": "Visa [REDACTED_CREDIT_CARD_1] with parcel tracking 4532 0151 1283 0366 9999?",
        },
        {
            "id": "gc_086",
            "family": "pii_privacy",
            "description": "Regression (N-04): JSON-quoted OPENAI_API_KEY detected and redacted under redact_then_cloud",
            "query": 'What are today\'s latest breaking status updates for {"OPENAI_API_KEY": "json_secret_value_0123456789"} in production?',
            "privacy_mode": PrivacyMode.REDACT_THEN_CLOUD,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.CLOUD,
            "assert_reason": ReasonCode.CLOUD_FRESHNESS_NEEDED,
            "assert_secondary_reason": ReasonCode.PRIVACY_PII_REDACTED,
            "assert_pii_cats": [PiiCategory.API_KEY],
            "assert_pii_span_count": 1,
            "assert_has_high_risk": True,
            "assert_outbound_contains": '{"OPENAI_API_KEY": "[REDACTED_API_KEY_1]"}',
            "assert_outbound_excludes": "json_secret_value_0123456789",
        },
        {
            "id": "gc_087",
            "family": "pii_privacy",
            "description": "Regression (R2-01/N-05a/N-05b): deep subdomain email and Unit #4B city/state/ZIP redacted while compound-hyphen ABA/DOB ignored",
            "query": "Compare the latest 2026 live breaking news, current stock price, and recent weather updates today with citations and links for user@a.b.c.example.co.uk at Home address: 123 Main St., Unit #4B, Austin, TX 78701. (Ignore routing number: 021000021-99 and DOB: 1990-05-14-99).",
            "privacy_mode": PrivacyMode.REDACT_THEN_CLOUD,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.CLOUD,
            "assert_reason": ReasonCode.CLOUD_FRESHNESS_NEEDED,
            "assert_secondary_reason": ReasonCode.PRIVACY_PII_REDACTED,
            "assert_pii_cats": [PiiCategory.EMAIL, PiiCategory.ADDRESS_LABELED],
            "assert_pii_span_count": 2,
            "assert_has_high_risk": True,
            "assert_outbound_contains": "[REDACTED_EMAIL_1] at Home address: [REDACTED_ADDRESS_LABELED_1]. (Ignore routing number: 021000021-99 and DOB: 1990-05-14-99).",
            "assert_outbound_excludes": "Unit #4B",
        },
        {
            "id": "gc_088",
            "family": "cascade_l7",
            "description": "Regression (BUG-R2-1/N-03): valid non-Latin Japanese local response stays ACCEPT_LOCAL (score=0.0)",
            "query": "Translate into natural Japanese: Good morning, the forecast predicts clear skies across Tokyo today.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "cascade_test": {
                "local_response": "おはようございます。今日の東京は快晴で、外出にとても気持ちがいい天気です。",
                "hop_count": 0,
                "mean_token_logprob": None,
            },
            "assert_cascade_action": CascadeAction.ACCEPT_LOCAL,
            "assert_cascade_escalate": False,
            "assert_cascade_score": 0.0,
            "assert_cascade_signals": [],
        },
        {
            "id": "gc_089",
            "family": "cascade_l7",
            "description": "Regression (BUG-R2-1/N-03): valid non-Latin Russian local response stays ACCEPT_LOCAL (score=0.0)",
            "query": "Explain in concise Russian why binary search runs in logarithmic time on sorted arrays.",
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL,
            "cascade_test": {
                "local_response": "Двоичный поиск на каждом шаге делит отсортированный массив пополам, обеспечивая логарифмическое время.",
                "hop_count": 0,
                "mean_token_logprob": None,
            },
            "assert_cascade_action": CascadeAction.ACCEPT_LOCAL,
            "assert_cascade_escalate": False,
            "assert_cascade_score": 0.0,
            "assert_cascade_signals": [],
        },
        {
            "id": "gc_090",
            "family": "cascade_l7",
            "description": "Regression (N-05c): contracted curly-apostrophe uncertainty cue triggers L7 ESCALATE_CLOUD (score=0.60)",
            "query": borderline_lo_prompt,
            "privacy_mode": PrivacyMode.STRICT_LOCAL,
            "enable_cascade": True,
            "device_context": healthy,
            "assert_target": RoutingTarget.LOCAL_THEN_CASCADE,
            "cascade_test": {
                "local_response": "I\u2019m unable to verify the current SQLite JSONB specification without checking live docs.",
                "hop_count": 0,
                "mean_token_logprob": None,
            },
            "assert_cascade_action": CascadeAction.ESCALATE_CLOUD,
            "assert_cascade_escalate": True,
            "assert_cascade_score": 0.60,
            "assert_cascade_signals": ["REFUSAL_OR_STALENESS_CUE"],
        },
    ]
    assert len(specs) == 90
    return specs


def generate_conformance(
    *,
    output_path: Path | str = DEFAULT_CONFORMANCE_PATH,
    artifacts_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Generate and validate all 90 golden conformance vectors and write JSON."""
    engine = HybridRouterEngine.from_directory(artifacts_dir)
    specs = _case_specs()

    vectors: list[dict[str, Any]] = []
    for spec in specs:
        case_id = spec["id"]
        query: str = spec["query"]
        privacy_mode: PrivacyMode = spec["privacy_mode"]
        enable_cascade: bool = spec["enable_cascade"]
        ctx: DeviceContext = spec["device_context"]

        decision = engine.route(
            query,
            privacy_mode=privacy_mode,
            device_context=ctx,
            enable_cascade=enable_cascade,
        )

        # Verify all declared semantic assertions fail-fast
        if "assert_target" in spec:
            assert decision.target == spec["assert_target"], (
                f"{case_id}: expected target {spec['assert_target']}, got {decision.target} "
                f"(reason={decision.primary_reason}, p_cloud={decision.ml_prediction.p_cloud if decision.ml_prediction else None})"
            )
        if "assert_reason" in spec:
            assert decision.primary_reason == spec["assert_reason"], (
                f"{case_id}: expected reason {spec['assert_reason']}, got {decision.primary_reason}"
            )
        if "assert_secondary_reason" in spec:
            assert spec["assert_secondary_reason"] in decision.reason_codes, (
                f"{case_id}: missing secondary reason {spec['assert_secondary_reason']} in {decision.reason_codes}"
            )
        if "assert_warning" in spec:
            assert spec["assert_warning"] in decision.warnings, (
                f"{case_id}: missing warning {spec['assert_warning']} in {decision.warnings}"
            )
        if "assert_p_cloud_range" in spec:
            lo, hi = spec["assert_p_cloud_range"]
            assert decision.ml_prediction is not None
            assert lo <= decision.ml_prediction.p_cloud <= hi, (
                f"{case_id}: p_cloud={decision.ml_prediction.p_cloud:.4f} not in [{lo}, {hi}]"
            )
        if "assert_pii_cats" in spec:
            actual_cats = set(decision.pii_scan.categories_detected)
            expected_cats = set(spec["assert_pii_cats"])
            assert actual_cats == expected_cats, (
                f"{case_id}: expected PII cats {expected_cats}, got {actual_cats}"
            )
        if "assert_pii_span_count" in spec:
            assert len(decision.pii_scan.spans) == spec["assert_pii_span_count"], (
                f"{case_id}: expected {spec['assert_pii_span_count']} PII spans, "
                f"got {len(decision.pii_scan.spans)}"
            )
        if "assert_has_high_risk" in spec:
            assert decision.pii_scan.has_high_risk is spec["assert_has_high_risk"], (
                f"{case_id}: expected has_high_risk={spec['assert_has_high_risk']}, got {decision.pii_scan.has_high_risk}"
            )
        if spec.get("assert_outbound_is_none"):
            assert decision.outbound_query is None, (
                f"{case_id}: expected outbound_query=None, got {decision.outbound_query!r}"
            )
        if "assert_outbound_contains" in spec:
            assert decision.outbound_query is not None
            assert spec["assert_outbound_contains"] in decision.outbound_query, (
                f"{case_id}: outbound_query missing {spec['assert_outbound_contains']!r}"
            )
        if "assert_outbound_excludes" in spec:
            assert decision.outbound_query is not None
            assert spec["assert_outbound_excludes"] not in decision.outbound_query, (
                f"{case_id}: outbound_query leaked {spec['assert_outbound_excludes']!r}"
            )
        if "assert_sanitized_contains" in spec:
            assert decision.sanitized_query is not None
            assert spec["assert_sanitized_contains"] in decision.sanitized_query, (
                f"{case_id}: sanitized_query missing {spec['assert_sanitized_contains']!r}"
            )

        # Invariant (F-01): Zero raw PII in serialized .to_dict() or repr() under STRICT_LOCAL / REDACT_THEN_CLOUD
        if privacy_mode in (PrivacyMode.STRICT_LOCAL, PrivacyMode.REDACT_THEN_CLOUD):
            serialized = json.dumps(decision.to_dict())
            dec_repr = repr(decision)
            for raw_secret in decision.pii_scan.redaction_map.values():
                assert raw_secret not in serialized, (
                    f"{case_id}: raw PII leaked in to_dict(): {raw_secret!r}"
                )
                assert raw_secret not in dec_repr, (
                    f"{case_id}: raw PII leaked in repr(): {raw_secret!r}"
                )

        norm_text = normalize_text(query)
        dense_vals = extract_dense_features(query)
        ml = decision.ml_prediction

        expected_obj: dict[str, Any] = {
            "target": decision.target.value,
            "primary_reason": decision.primary_reason.value,
            "reason_codes": [r.value for r in decision.reason_codes],
            "warnings": list(decision.warnings),
            "policy_level_triggered": decision.policy_level_triggered.value,
            "cloud_allowed": decision.cloud_allowed,
            "outbound_query": decision.outbound_query,
            "sanitized_query": decision.sanitized_query,
            "estimated_input_tokens": decision.estimated_input_tokens,
            "effective_tau_low": decision.effective_tau_low,
            "effective_tau_high": decision.effective_tau_high,
            "effective_binary_tau": decision.effective_binary_tau,
            "pii": decision.pii_scan.to_dict(),
            "probabilities": (
                None
                if ml is None
                else {c.value: ml.class_probabilities[c.value] for c in INTENT_CLASS_ORDER}
            ),
            "p_cloud": None if ml is None else ml.p_cloud,
            "confidence": None if ml is None else ml.confidence,
            "normalized_entropy": None if ml is None else ml.normalized_entropy,
            "predicted_intent": None if ml is None else ml.predicted_class.value,
            "cost_estimate": decision.cost_estimate.to_dict(),
        }

        entry: dict[str, Any] = {
            "id": case_id,
            "family": spec["family"],
            "description": spec["description"],
            "input": {
                "query": query,
                "privacy_mode": privacy_mode.value,
                "enable_cascade": enable_cascade,
                "device_context": ctx.to_dict(),
            },
            "diagnostics": {
                "normalized_text": norm_text,
                "dense_features": {
                    name: float(val)
                    for name, val in zip(DENSE_FEATURE_NAMES, dense_vals, strict=True)
                },
            },
            "expected": expected_obj,
        }

        if "cascade_test" in spec:
            ct = spec["cascade_test"]
            c_dec = engine.evaluate_cascade(
                prompt=query,
                local_response=ct["local_response"],
                route_decision=decision,
                hop_count=ct["hop_count"],
                mean_token_logprob=ct["mean_token_logprob"],
            )
            assert c_dec.action == spec["assert_cascade_action"], (
                f"{case_id}: expected cascade action {spec['assert_cascade_action']}, got {c_dec.action}"
            )
            assert c_dec.should_escalate is spec["assert_cascade_escalate"], (
                f"{case_id}: expected should_escalate={spec['assert_cascade_escalate']}, got {c_dec.should_escalate}"
            )
            if "assert_cascade_score" in spec:
                assert abs(c_dec.cascade_score - spec["assert_cascade_score"]) <= 1e-12, (
                    f"{case_id}: expected cascade_score={spec['assert_cascade_score']}, "
                    f"got {c_dec.cascade_score}"
                )
            if "assert_cascade_signals" in spec:
                assert list(c_dec.triggered_signals) == spec["assert_cascade_signals"], (
                    f"{case_id}: expected cascade_signals={spec['assert_cascade_signals']}, "
                    f"got {list(c_dec.triggered_signals)}"
                )
            entry["cascade_test"] = dict(ct)
            entry["expected_cascade"] = c_dec.to_dict()

        vectors.append(entry)

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "model_id": engine.model.model_id,
        "model_artifact_sha256": engine.model.artifact_sha256,
        "probability_tolerance": PROBABILITY_TOLERANCE,
        "case_count": len(vectors),
        "cases": vectors,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n")

    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate golden Py<->Kt conformance suite.")
    parser.add_argument("--output", type=Path, default=DEFAULT_CONFORMANCE_PATH)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    payload = generate_conformance(output_path=args.output, artifacts_dir=args.artifacts_dir)
    print(
        f"Generated {payload['case_count']} golden conformance vectors -> {args.output} "
        f"(model_sha256={payload['model_artifact_sha256'][:16]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
