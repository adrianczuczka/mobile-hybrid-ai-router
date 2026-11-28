"""Latency SLA (<5 ms P95, <15 ms P99) and ReDoS pathological input stress tests."""

from __future__ import annotations

import json
import time
from dataclasses import replace

from router_core.engine import HybridRouterEngine
from router_core.pii import PiiDetector
from router_core.types import DeviceContext, PrivacyMode

from .conftest import CONFORMANCE_PATH


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def test_router_latency_sla_p95_under_5ms(
    real_engine: HybridRouterEngine, healthy_context: DeviceContext
) -> None:
    suite = json.loads(CONFORMANCE_PATH.read_text(encoding="utf-8"))
    corpus: list[str] = [
        c["input"]["query"]
        for c in suite["cases"]
        if c["input"]["query"].strip()
    ]
    # Include a realistic 600-token (~2400-char) prompt and a PII-heavy prompt
    corpus.append(
        "Analyze the distributed mobile caching strategy below:\n"
        + ("Cache entries expire after 300 seconds unless pinned by offline sync jobs. " * 32)
    )
    corpus.append(
        "Email alice@example.org or bob@example.org, call (415) 555-0199, SSN 123-45-6789, "
        "card 4532-0151-1283-0366, IBAN DE89 3704 0044 0532 0130 00, routing number: 021000021."
    )

    # Warmup
    for prompt in corpus[:20]:
        real_engine.route(prompt, privacy_mode=PrivacyMode.STRICT_LOCAL, device_context=healthy_context)

    timings_ms: list[float] = []
    iterations = 240
    for i in range(iterations):
        prompt = corpus[i % len(corpus)]
        t0 = time.perf_counter_ns()
        real_engine.route(
            prompt, privacy_mode=PrivacyMode.STRICT_LOCAL, device_context=healthy_context
        )
        timings_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)

    p50 = _percentile(timings_ms, 50.0)
    p95 = _percentile(timings_ms, 95.0)
    p99 = _percentile(timings_ms, 99.0)
    assert p50 < 3.0, f"P50 latency {p50:.3f} ms exceeded 3.0 ms"
    assert p95 < 5.0, f"P95 latency {p95:.3f} ms exceeded 5.0 ms target"
    assert p99 < 15.0, f"P99 latency {p99:.3f} ms exceeded 15.0 ms budget"


def test_pii_and_router_redos_stress_under_25ms(
    real_engine: HybridRouterEngine, healthy_context: DeviceContext
) -> None:
    full_route_payload = ("Compare latest 2026 " + "a" * 50 + " ") * 80
    whitespace_route_payloads = [
        "dob" + (" " * 20000) + "X",
        "phone" + (" " * 20000) + "X",
        "routing number" + (" " * 20000) + "X",
        "ssn" + (" " * 20000) + "X",
        "address: 123 Main St" + (" " * 20000) + "X",
    ]
    curly_quote_payload = "\u201c" * 10000
    pathological_inputs = [
        "address: " + ("1234 " * 1000) + "NotAStreet",
        "-----BEGIN PRIVATE KEY-----" + ("A" * 5000),
        "-----BEGIN PRIVATE KEY-----" * 370,
        "a@" + ("a." * 2000) + "com",
        "sk-" + ("a" * 5000) + "!",
        "1234-5678-" * 500,
        "2001:" * 1000,
        "ES91 " + ("1234 " * 1000) + "now",
        '{"OPENAI_API_KEY": "' + ("a" * 5000) + '"}',
        *whitespace_route_payloads,
        curly_quote_payload,
        full_route_payload,
    ]
    for payload in pathological_inputs:
        t0 = time.perf_counter_ns()
        real_engine.scan_pii(payload)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        assert elapsed_ms < 25.0, f"ReDoS stress took {elapsed_ms:.2f} ms on {payload[:40]!r}"

    # R3-NOTE-1: 30 KB dotted email payload (15,000 word boundaries) — assert both
    # email rule directly (< 5.0 ms) and full 19-rule linear scan (< 60.0 ms).
    email_30k = "a@" + ("a." * 15000) + "com"
    email_rule = next(r for r in real_engine.pii_rules.rules if r.id == "email")
    email_only_detector = PiiDetector(replace(real_engine.pii_rules, rules=(email_rule,)))

    t0 = time.perf_counter_ns()
    email_only_res = email_only_detector.scan(email_30k)
    email_only_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    assert not email_only_res.has_pii
    assert email_only_ms < 5.0, f"Direct email rule took {email_only_ms:.2f} ms on 30 KB payload"

    t0 = time.perf_counter_ns()
    full_30k_res = real_engine.scan_pii(email_30k)
    full_30k_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    assert not full_30k_res.has_pii
    assert full_30k_ms < 60.0, f"Full 19-rule scan took {full_30k_ms:.2f} ms on 30 KB email payload"

    t0 = time.perf_counter_ns()
    real_engine.route(full_route_payload, device_context=healthy_context)
    route_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    assert route_ms < 25.0, f"Full route ReDoS stress took {route_ms:.2f} ms"

    # R3-01 & R3-02: End-to-end HybridRouterEngine.route() on 20 KB whitespace & 10 KB curly-quote payloads
    for payload in (*whitespace_route_payloads, curly_quote_payload):
        t0 = time.perf_counter_ns()
        real_engine.route(payload, device_context=healthy_context)
        e2e_route_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        assert e2e_route_ms < 50.0, (
            f"End-to-end route ReDoS stress took {e2e_route_ms:.2f} ms on {payload[:40]!r}"
        )


def test_c1_r4_01_dense_pii_linear_cpu_under_250ms(
    real_engine: HybridRouterEngine, healthy_context: DeviceContext
) -> None:
    """C1-R4-01: Dense multi-span PII & protected-range inputs must scale linearly in O(R*N) CPU time."""
    ipv6_32kb = "::1 " * 8000
    protected_ipv6_32kb = "[REDACTED_A_1] " * 1066 + "::1 " * 4000
    email_32kb = "a@b.co " * 4571
    ipv6_64kb = "::1 " * 16000

    # 32 KB dense IPv6 (8,000 spans) — both scan_pii() and end-to-end route()
    t0 = time.process_time_ns()
    scan_32k = real_engine.scan_pii(ipv6_32kb)
    scan_32k_cpu_ms = (time.process_time_ns() - t0) / 1_000_000.0
    assert len(scan_32k.spans) == 8000
    assert scan_32k.redacted_prompt == "[REDACTED_IP_ADDRESS_1] " * 8000
    assert scan_32k_cpu_ms < 250.0, f"32 KB ::1 scan_pii took {scan_32k_cpu_ms:.2f} ms CPU"

    t0 = time.process_time_ns()
    dec_32k = real_engine.route(ipv6_32kb, device_context=healthy_context)
    route_32k_cpu_ms = (time.process_time_ns() - t0) / 1_000_000.0
    assert len(dec_32k.pii_scan.spans) == 8000
    assert dec_32k.pii_scan.redacted_prompt == "[REDACTED_IP_ADDRESS_1] " * 8000
    assert route_32k_cpu_ms < 250.0, f"32 KB ::1 route() took {route_32k_cpu_ms:.2f} ms CPU"

    # 32 KB 1,066 protected placeholders + 4,000 IPv6 spans
    t0 = time.process_time_ns()
    prot_res = real_engine.scan_pii(protected_ipv6_32kb)
    prot_cpu_ms = (time.process_time_ns() - t0) / 1_000_000.0
    assert len(prot_res.spans) == 4000
    assert prot_res.redacted_prompt == "[REDACTED_A_1] " * 1066 + "[REDACTED_IP_ADDRESS_1] " * 4000
    assert prot_cpu_ms < 250.0, f"32 KB protected+::1 scan_pii took {prot_cpu_ms:.2f} ms CPU"

    # 32 KB 4,571 emails
    t0 = time.process_time_ns()
    email_res = real_engine.scan_pii(email_32kb)
    email_cpu_ms = (time.process_time_ns() - t0) / 1_000_000.0
    assert len(email_res.spans) == 4571
    assert email_res.redacted_prompt == "[REDACTED_EMAIL_1] " * 4571
    assert email_cpu_ms < 250.0, f"32 KB email scan_pii took {email_cpu_ms:.2f} ms CPU"

    # 64 KB dense IPv6 (16,000 spans) — linear (~2x vs 32 KB, never quadratic ~4x / 8.5s)
    t0 = time.process_time_ns()
    scan_64k = real_engine.scan_pii(ipv6_64kb)
    scan_64k_cpu_ms = (time.process_time_ns() - t0) / 1_000_000.0
    assert len(scan_64k.spans) == 16000
    assert scan_64k.redacted_prompt == "[REDACTED_IP_ADDRESS_1] " * 16000
    assert scan_64k_cpu_ms < 500.0, f"64 KB ::1 scan_pii took {scan_64k_cpu_ms:.2f} ms CPU"
    assert (scan_64k_cpu_ms / max(scan_32k_cpu_ms, 1.0)) < 3.2, (
        f"Non-linear scaling 32 KB -> 64 KB: {scan_32k_cpu_ms:.2f} ms -> {scan_64k_cpu_ms:.2f} ms"
    )
