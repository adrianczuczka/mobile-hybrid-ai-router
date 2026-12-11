"""Comprehensive tests for all 10 PII categories, checksums, false positives, redaction & security."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import replace

import pytest

from router_core.engine import HybridRouterEngine
from router_core.pii import (
    PiiDetector,
    _overlaps_protected,
    resolve_iban_candidate,
    validate_aba_mod10,
    validate_iban_mod97,
    validate_ipv4,
    validate_ipv6,
    validate_luhn,
    validate_phone,
    validate_ssn_ssa,
)
from router_core.types import (
    DeviceContext,
    PiiCategory,
    PiiRiskTier,
    PrivacyMode,
    ReasonCode,
    RoutingTarget,
)


@pytest.fixture(scope="module")
def detector(real_pii_rules) -> PiiDetector:
    return PiiDetector(real_pii_rules)


class TestDeterministicValidators:
    def test_luhn(self) -> None:
        assert validate_luhn("4532-0151-1283-0366")
        assert validate_luhn("4111-1111-1111-1111")
        assert not validate_luhn("4532-0151-1283-0367")
        assert not validate_luhn("4111-1111-1111-1112")
        assert not validate_luhn("0000-0000-0000-0000")
        assert not validate_luhn("12345")

    def test_iban_mod97(self, real_pii_rules) -> None:
        lens = real_pii_rules.iban_country_lengths
        assert validate_iban_mod97("DE89 3704 0044 0532 0130 00", lens)
        assert validate_iban_mod97("GB82 WEST 1234 5698 7654 32", lens)
        assert validate_iban_mod97("FR14 2004 1010 0505 0001 3M02 606", lens)
        assert not validate_iban_mod97("DE89 3704 0044 0532 0130 01", lens)  # bad checksum
        assert not validate_iban_mod97("DE89 3704 0044 0532 0130", lens)  # wrong length
        assert not validate_iban_mod97("ZZ89 3704 0044 0532 0130 00", lens)  # unknown country

    def test_aba_mod10(self) -> None:
        assert validate_aba_mod10("021000021")  # JPMorgan NY valid Fed prefix + mod-10
        assert not validate_aba_mod10("021000022")  # fails checksum
        assert not validate_aba_mod10("151000026")  # invalid Fed prefix (15)
        assert not validate_aba_mod10("000000000")  # all-zeros rejected (F-10a)
        assert not validate_aba_mod10("111111111")  # uniform digits rejected

    def test_ssn_ssa(self) -> None:
        assert validate_ssn_ssa("123-45-6789")
        assert not validate_ssn_ssa("000-45-6789")
        assert not validate_ssn_ssa("666-12-3456")
        assert not validate_ssn_ssa("900-12-3456")
        assert not validate_ssn_ssa("123-00-6789")
        assert not validate_ssn_ssa("123-45-0000")

    def test_ipv4_and_ipv6(self) -> None:
        assert validate_ipv4("192.0.2.42")
        assert validate_ipv4("0.0.0.0")
        assert not validate_ipv4("256.1.2.3")
        assert not validate_ipv4("01.02.03.04")
        assert validate_ipv6("2001:db8::1")
        assert validate_ipv6("::1")
        assert validate_ipv6("fe80::1")
        assert validate_ipv6("fc00::")
        assert validate_ipv6("::ffff:192.0.2.1")
        assert validate_ipv6("2001:db8::192.0.2.1")
        assert validate_ipv6("0:0:0:0:0:ffff:192.0.2.1")
        assert validate_ipv6("2001:0db8:85a3:0000:0000:8a2e:0370:7334")
        assert not validate_ipv6("12:34:56")
        assert not validate_ipv6("2001::db8::1")
        assert not validate_ipv6("cafe::babe")
        assert not validate_ipv6("dead::beef")
        assert not validate_ipv6("a::b")
        assert not validate_ipv6("::ffff:999.0.2.1")

    def test_phone_validator(self) -> None:
        assert validate_phone("(415) 555-0199")
        assert validate_phone("+1 415 555 0199")
        assert not validate_phone("111-111-1111")
        assert not validate_phone("12:34:567890")
        assert not validate_phone("192.168.0.100")


class TestAllTenPiiCategoriesAndNegatives:
    def test_email_positive_trailing_period_and_double_dot_negative(
        self, detector: PiiDetector
    ) -> None:
        res = detector.scan("Contact jane.doe@example.org. For details.")
        assert res.has_high_risk
        assert res.categories_detected == (PiiCategory.EMAIL,)
        assert res.redacted_prompt == "Contact [REDACTED_EMAIL_1]. For details."

        bad = detector.scan("Invalid foo..bar@example.org and foo@bar.com.123")
        assert not bad.has_pii

    def test_phone_positive_and_timestamp_false_positive_immunity(
        self, detector: PiiDetector
    ) -> None:
        res = detector.scan("Call (415) 555-0199 or +44 20 7946 0199 today.")
        assert res.has_high_risk
        assert res.categories_detected == (PiiCategory.PHONE,)
        assert len(res.spans) == 2

        safe = detector.scan(
            "Build 0.18.0 Kotlin 2.4.21 Python 3.12.16 on 2026-11-28 at 14:53:28 epoch 1732800000 range 2024-2026."
        )
        assert not safe.has_pii

    def test_ssn_positive_and_ssa_invalids(self, detector: PiiDetector) -> None:
        res = detector.scan("Taxpayer SSN: 123-45-6789 on file.")
        assert res.has_high_risk
        assert res.categories_detected == (PiiCategory.SSN,)
        assert res.redacted_prompt == "Taxpayer SSN: [REDACTED_SSN_1] on file."

        bad = detector.scan("Bad SSNs 000-45-6789 666-12-3456 912-34-5678 123-00-4567 123-45-0000.")
        assert not bad.has_pii

    def test_credit_card_luhn_positive_and_negative(self, detector: PiiDetector) -> None:
        res = detector.scan("Sandbox Visa 4532-0151-1283-0366 failed.")
        assert res.has_high_risk
        assert res.categories_detected == (PiiCategory.CREDIT_CARD,)
        assert "[REDACTED_CREDIT_CARD_1]" in res.redacted_prompt

        bad = detector.scan("Invalid cards 4532-0151-1283-0367 and 1234-5678-9012-3456.")
        assert not bad.has_pii

    def test_iban_positive_and_negative(self, detector: PiiDetector) -> None:
        res = detector.scan("Wire IBAN DE89 3704 0044 0532 0130 00 please.")
        assert res.has_high_risk
        assert res.categories_detected == (PiiCategory.IBAN,)
        assert "[REDACTED_IBAN_1]" in res.redacted_prompt

        bad = detector.scan("Invalid IBAN DE89 3704 0044 0532 0130 01.")
        assert not bad.has_pii

    def test_aba_routing_labeled_vs_unlabeled(self, detector: PiiDetector) -> None:
        res = detector.scan("Bank routing number: 021000021 for ACH transfer.")
        assert res.has_high_risk
        assert res.categories_detected == (PiiCategory.ABA_ROUTING,)
        assert "[REDACTED_ABA_ROUTING_1]" in res.redacted_prompt

        unlabeled = detector.scan("Order #021000021 shipped yesterday.")
        assert not unlabeled.has_pii

        bad_check = detector.scan("Bank routing number: 021000022.")
        assert not bad_check.has_pii

    def test_api_keys_jwt_pem_and_benign_negatives(self, detector: PiiDetector) -> None:
        synth_sk = "sk-test-000000000000000000000000"
        synth_gh = "ghp_" + ("0" * 36)
        synth_aws = "AKIAIOSFODNN7EXAMPLE"
        synth_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0In0.EXAMPLE_SIGNATURE_00000"
        synth_pem = "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBK\n-----END PRIVATE KEY-----"

        for secret in (synth_sk, synth_gh, synth_aws, synth_jwt, synth_pem):
            res = detector.scan(f"Debug token {secret} in logs")
            assert res.has_high_risk, f"Missed secret: {secret}"
            assert PiiCategory.API_KEY in res.categories_detected
            assert secret not in res.redacted_prompt

        benign = detector.scan("Use disk-based storage and sk-short labels.")
        assert not benign.has_pii

    def test_dob_and_address_labeled_vs_unlabeled(self, detector: PiiDetector) -> None:
        dob_res = detector.scan("Patient DOB: 1988-07-19 cleared.")
        assert dob_res.has_high_risk
        assert dob_res.categories_detected == (PiiCategory.DOB_LABELED,)
        assert "[REDACTED_DOB_LABELED_1]" in dob_res.redacted_prompt

        addr_res = detector.scan("Home address: 742 Evergreen Terrace, Springfield, IL 62704.")
        assert addr_res.has_high_risk
        assert addr_res.categories_detected == (PiiCategory.ADDRESS_LABELED,)
        assert "[REDACTED_ADDRESS_LABELED_1]" in addr_res.redacted_prompt

        unlabeled = detector.scan("Released on 2026-11-28 near Evergreen Terrace.")
        assert not unlabeled.has_pii

    def test_ip_address_is_medium_risk_only(self, detector: PiiDetector) -> None:
        res = detector.scan("Compare DNS 192.0.2.42 and 2001:db8::1 latency.")
        assert res.has_pii
        assert res.has_medium_risk
        assert not res.has_high_risk
        assert res.categories_detected == (PiiCategory.IP_ADDRESS,)
        assert all(s.risk_tier == PiiRiskTier.MEDIUM for s in res.spans)
        assert res.redacted_prompt == "Compare DNS [REDACTED_IP_ADDRESS_1] and [REDACTED_IP_ADDRESS_2] latency."

        bad = detector.scan("Bogus IP 300.400.500.600 and time 12:34:56.")
        assert not bad.has_pii


class TestDeduplicationIdempotencyAndSecurity:
    def test_indexed_deduplication_and_strict_idempotency(self, detector: PiiDetector) -> None:
        prompt = (
            "Send report to alice@example.org, cc bob@example.org, "
            "and confirm back to alice@example.org with SSN 123-45-6789."
        )
        first = detector.scan(prompt)
        assert first.redacted_prompt == (
            "Send report to [REDACTED_EMAIL_1], cc [REDACTED_EMAIL_2], "
            "and confirm back to [REDACTED_EMAIL_1] with SSN [REDACTED_SSN_1]."
        )
        assert first.redaction_map == {
            "[REDACTED_EMAIL_1]": "alice@example.org",
            "[REDACTED_EMAIL_2]": "bob@example.org",
            "[REDACTED_SSN_1]": "123-45-6789",
        }

        # Second pass on already-redacted text MUST be 100% idempotent
        second = detector.scan(first.redacted_prompt)
        assert not second.has_pii
        assert second.redacted_prompt == first.redacted_prompt
        assert second.spans == ()

    def test_serialized_to_dict_never_leaks_raw_secrets(self, detector: PiiDetector) -> None:
        secret_email = "top.secret.user@example.org"
        secret_ssn = "123-45-6789"
        secret_key = "sk-test-999999999999999999999999"
        res = detector.scan(f"Email {secret_email}, SSN {secret_ssn}, key {secret_key}")
        wire_json = json.dumps(res.to_dict())
        assert secret_email not in wire_json
        assert secret_ssn not in wire_json
        assert secret_key not in wire_json
        assert "redaction_map" not in res.to_dict()
        # repr() must also not leak raw secrets via redaction_map
        assert secret_key not in repr(res)

    def test_emoji_prefix_codepoint_offsets(self, detector: PiiDetector) -> None:
        text = "🚀 Email: test@example.org!"
        res = detector.scan(text)
        assert len(res.spans) == 1
        span = res.spans[0]
        assert text[span.start : span.end] == "test@example.org"
        assert span.start == 9
        assert span.end == 25

    def test_sentence_final_punctuation_regression_all_categories(
        self, detector: PiiDetector
    ) -> None:
        # Explicit regressions for trailing sentence period on phone_us_formatted & ip_ipv4
        phone_res = detector.scan("Call +1 (415) 555-0192 or 212-555-0147.")
        assert phone_res.has_high_risk
        assert len(phone_res.spans) == 2
        assert phone_res.redacted_prompt == "Call [REDACTED_PHONE_1] or [REDACTED_PHONE_2]."

        ip_res = detector.scan("Server IP is 192.0.2.42.")
        assert ip_res.has_medium_risk and not ip_res.has_high_risk
        assert len(ip_res.spans) == 1
        assert ip_res.redacted_prompt == "Server IP is [REDACTED_IP_ADDRESS_1]."

        # False-positive guards must remain intact
        fp_res = detector.scan(
            "Check 2026-11-28 14:53:28 0.18.0 1732800000 1.2.3.4.5 415.555.0199.1 foo@bar.com.123."
        )
        assert not fp_res.has_pii

        # Every category ending with . , ; ! ? ) ] matches cleanly without eating punctuation
        cases = (
            (PiiCategory.EMAIL, "Reach jane.doe@example.org"),
            (PiiCategory.PHONE, "Call 212-555-0147"),
            (PiiCategory.PHONE, "Call +1 (415) 555-0192"),
            (PiiCategory.SSN, "SSN 123-45-6789"),
            (PiiCategory.CREDIT_CARD, "Card 4532-0151-1283-0366"),
            (PiiCategory.IBAN, "IBAN DE89 3704 0044 0532 0130 00"),
            (PiiCategory.ABA_ROUTING, "Routing number: 021000021"),
            (PiiCategory.API_KEY, "Key sk-test-000000000000000000000000"),
            (PiiCategory.API_KEY, "Authorization: Bearer test_token_000000000000000000"),
            (PiiCategory.API_KEY, "api_key=test_secret_000000000000000"),
            (PiiCategory.DOB_LABELED, "DOB: 1991-04-15"),
            (PiiCategory.ADDRESS_LABELED, "Home address: 742 Evergreen Terrace, Springfield, IL 62704"),
            (PiiCategory.IP_ADDRESS, "Server IP is 192.0.2.42"),
            (PiiCategory.IP_ADDRESS, "Server IPv6 is 2001:db8::1"),
        )
        for expected_cat, base in cases:
            for punct in (".", ",", ";", "!", "?", ")", "]"):
                text = f"({base}{punct}" if punct == ")" else (
                    f"[{base}{punct}" if punct == "]" else f"{base}{punct}"
                )
                scan = detector.scan(text)
                assert expected_cat in scan.categories_detected, f"Missed {expected_cat} in {text!r}"
                assert scan.redacted_prompt.endswith(punct), (
                    f"Trailing {punct!r} eaten in {text!r} -> {scan.redacted_prompt!r}"
                )

    def test_re_redaction_placeholder_numbering_collision_guard(
        self, detector: PiiDetector
    ) -> None:
        # F-02: Existing placeholders seed per-category counters so new PII never collides
        res1 = detector.scan("Forward [REDACTED_EMAIL_1] to bob@example.org please.")
        assert res1.redacted_prompt == "Forward [REDACTED_EMAIL_1] to [REDACTED_EMAIL_2] please."
        assert res1.redaction_map == {"[REDACTED_EMAIL_2]": "bob@example.org"}

        res2 = detector.scan(
            "Compare [REDACTED_EMAIL_2] with alice@example.org and bob@example.org."
        )
        assert res2.redacted_prompt == (
            "Compare [REDACTED_EMAIL_2] with [REDACTED_EMAIL_3] and [REDACTED_EMAIL_4]."
        )
        assert res2.redaction_map == {
            "[REDACTED_EMAIL_3]": "alice@example.org",
            "[REDACTED_EMAIL_4]": "bob@example.org",
        }

    def test_ipv6_code_false_positive_immunity_and_ipv4_mapped_support(
        self, detector: PiiDetector
    ) -> None:
        # F-03: Zero false positives on C++, Rust, Kotlin, CSS, hex words, and prefixed tokens
        non_ips = (
            "How does std::vector resize in C++?",
            "Compare std::string vs std::string_view.",
            "Use Vec::new() and HashMap::new() in Rust.",
            "Use MyClass::class and String::length in Kotlin.",
            "Style a::before and div::after and td::first-line.",
            "Call foo::bar and cafe::babe and dead::beef and a::b and ::global_fn().",
            "IPv6:2001:db8::1 is the gateway.",
            "log2001:db8::1 failed",
            "Wall clock time is 12:34:56.",
        )
        for text in non_ips:
            res = detector.scan(text)
            assert not res.has_pii, f"Unexpected PII FP on {text!r}: {res.redacted_prompt!r}"

        # True positives including IPv4-mapped IPv6 and bracketed URLs
        true_ips = (
            ("2001:db8::1", "[REDACTED_IP_ADDRESS_1]"),
            ("Gateway is 2001:db8::1.", "Gateway is [REDACTED_IP_ADDRESS_1]."),
            ("Link fe80::1 active.", "Link [REDACTED_IP_ADDRESS_1] active."),
            ("Loopback ::1 ok.", "Loopback [REDACTED_IP_ADDRESS_1] ok."),
            ("Prefix fc00:: allocated.", "Prefix [REDACTED_IP_ADDRESS_1] allocated."),
            (
                "Client address ::ffff:192.0.2.1 connected.",
                "Client address [REDACTED_IP_ADDRESS_1] connected.",
            ),
            (
                "2001:0db8:85a3:0000:0000:8a2e:0370:7334",
                "[REDACTED_IP_ADDRESS_1]",
            ),
            (
                "https://[2001:db8::1]:8443/api",
                "https://[[REDACTED_IP_ADDRESS_1]]:8443/api",
            ),
        )
        for raw, expected in true_ips:
            res = detector.scan(raw)
            assert res.has_medium_risk and not res.has_high_risk, raw
            assert res.redacted_prompt == expected, f"{raw!r} -> {res.redacted_prompt!r}"

    def test_env_var_prefixed_api_keys_lowercase_hyphen_iban_extended_cards_and_spans(
        self, detector: PiiDetector
    ) -> None:
        # F-04: Prefixed env-var secrets
        env_secrets = (
            "LLM_API_KEY=my_nonprefixed_provider_secret_123456",
            "OPENAI_API_KEY=custom_secret_token_0123456789ab",
            "TAVILY_API_KEY=custom_search_token_0123456789ab",
            "BRAVE_API_KEY=BSA_custom_brave_token_0123456789",
            "DB_SECRET_KEY=prod_database_secret_0123456789",
            "GITHUB_ACCESS_TOKEN=custom_gh_token_0123456789ab",
            "MY_AUTH_TOKEN=custom_auth_token_0123456789abcd",
        )
        for env_pair in env_secrets:
            res = detector.scan(f"Set {env_pair} in .env")
            assert res.has_high_risk and PiiCategory.API_KEY in res.categories_detected, env_pair

        # F-05: Lowercase and hyphenated IBANs
        for iban in (
            "de89 3704 0044 0532 0130 00",
            "DE89-3704-0044-0532-0130-00",
            "de89370400440532013000",
            "gb82 west 1234 5698 7654 32",
        ):
            res = detector.scan(f"Wire to {iban}.")
            assert res.has_high_risk and PiiCategory.IBAN in res.categories_detected, iban
            assert res.redacted_prompt == "Wire to [REDACTED_IBAN_1]."

        # F-06: Extended valid Luhn card formats + 20-digit tracking ID guard
        for card in (
            "3782-8224-6310-005",
            "4111 1111 1111 9",
            "36000000000008",
            "5018000000007",
            "675900000000005",
        ):
            res = detector.scan(f"Card {card}.")
            assert res.has_high_risk and PiiCategory.CREDIT_CARD in res.categories_detected, card
            assert res.redacted_prompt == "Card [REDACTED_CREDIT_CARD_1]."
        assert not detector.scan("Tracking ID 4532-0151-1283-0366-9999 dispatched.").has_pii

        # F-07: address_labeled trailing period, phone_labeled structured bounds, ssn_labeled compound ID
        assert (
            detector.scan("Home address: 123 Main St.").redacted_prompt
            == "Home address: [REDACTED_ADDRESS_LABELED_1]."
        )
        assert (
            detector.scan("Home address: 742 Evergreen Terrace.").redacted_prompt
            == "Home address: [REDACTED_ADDRESS_LABELED_1]."
        )
        assert (
            detector.scan("Mailing address: 100 Oak Ave.").redacted_prompt
            == "Mailing address: [REDACTED_ADDRESS_LABELED_1]."
        )
        assert (
            detector.scan("Home address: 123 Main St. Apt 4B.").redacted_prompt
            == "Home address: [REDACTED_ADDRESS_LABELED_1]."
        )
        assert (
            detector.scan("Phone: 415-555-0192. 2 apples left.").redacted_prompt
            == "Phone: [REDACTED_PHONE_1]. 2 apples left."
        )
        assert (
            detector.scan("Phone: 415-555-0192 (2)").redacted_prompt
            == "Phone: [REDACTED_PHONE_1] (2)"
        )
        assert (
            detector.scan("Tel: (020) 7946 0199 for London office.").redacted_prompt
            == "Tel: [REDACTED_PHONE_1] for London office."
        )
        assert not detector.scan("SSN: 123-45-6789-00 is a compound ID.").has_pii
        assert not detector.scan("Routing number: 000000000.").has_pii


class TestIteration3PiiRegressions:
    def test_r2_01_email_deep_subdomains_and_adversarial_dotted_inputs(
        self, detector: PiiDetector
    ) -> None:
        # Positive deep subdomains + 22-label boundary vs 23-label rejection
        res1 = detector.scan("Contact user@a.b.c.example.co.uk for details.")
        assert res1.has_high_risk is True
        assert res1.categories_detected == (PiiCategory.EMAIL,)
        assert res1.redacted_prompt == "Contact [REDACTED_EMAIL_1] for details."

        res2 = detector.scan("Reach dev@sub1.sub2.sub3.sub4.example.co.uk.")
        assert res2.has_high_risk is True
        assert res2.redacted_prompt == "Reach [REDACTED_EMAIL_1]."

        email_22_labels = "user@l0." + ".".join(f"s{i}" for i in range(1, 21)) + ".com"
        res22 = detector.scan(f"Mail {email_22_labels} now.")
        assert res22.has_high_risk is True
        assert res22.categories_detected == (PiiCategory.EMAIL,)
        assert res22.redacted_prompt == "Mail [REDACTED_EMAIL_1] now."

        email_23_labels = "user@l0." + ".".join(f"s{i}" for i in range(1, 22)) + ".com"
        assert not detector.scan(f"Mail {email_23_labels} now.").has_pii

        # Adversarial 4 KB dotted inputs stay strictly < 25.0 ms across all 19 rules
        for payload in (
            "a@" + ("a." * 2000) + "com",
            "a@" + ("aa." * 2000) + "com",
        ):
            t0 = time.perf_counter_ns()
            res = detector.scan(payload)
            elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            assert not res.has_pii
            assert elapsed_ms < 25.0, f"Email scan took {elapsed_ms:.2f} ms"

        # R3-NOTE-1: Adversarial 30 KB dotted input (15,000 word boundaries) — assert both
        # direct email rule (< 5.0 ms) and full 19-rule linear scan (< 60.0 ms).
        payload_30k = "a@" + ("a." * 15000) + "com"
        email_rule = next(r for r in detector.artifact.rules if r.id == "email")
        email_only_detector = PiiDetector(replace(detector.artifact, rules=(email_rule,)))

        t0 = time.perf_counter_ns()
        res_email = email_only_detector.scan(payload_30k)
        email_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        assert not res_email.has_pii
        assert email_ms < 5.0, f"Direct email rule took {email_ms:.2f} ms on 30 KB payload"

        t0 = time.perf_counter_ns()
        res_30k = detector.scan(payload_30k)
        full_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        assert not res_30k.has_pii
        assert full_ms < 60.0, f"Full 19-rule scan took {full_ms:.2f} ms on 30 KB payload"

    def test_n01_multiple_of_4_ibans_trailing_words_adjacent_and_strict_local_zero_leak(
        self,
        detector: PiiDetector,
        real_engine: HybridRouterEngine,
        healthy_context: DeviceContext,
    ) -> None:
        mult4_ibans = (
            "BE68 5390 0754 7034",                     # 16
            "AT61 1904 3002 3457 3201",                # 20
            "LU28 0019 4006 4475 0000",                # 20
            "ES91 2100 0418 4502 0005 1332",           # 24
            "SE45 5000 0000 0583 9825 7466",           # 24
            "CZ65 0800 0000 1920 0014 5399",           # 24
            "PL61 1090 1014 0000 0712 1981 2874",      # 28
            "HU42 1177 3016 1111 1018 0000 0000",      # 28
            "LC55 HEMM 0001 0001 0012 0012 0002 3015", # 32
        )
        trailing_words = ("now", "for", "by", "is", "and", "EUR", "2026")
        for iban_spaced in mult4_ibans:
            variants = (
                iban_spaced,
                iban_spaced.lower(),
                iban_spaced.replace(" ", "-"),
                iban_spaced.replace(" ", "-").lower(),
                iban_spaced.replace(" ", ""),
                iban_spaced.replace(" ", "").lower(),
            )
            for variant in variants:
                for word in trailing_words:
                    res = detector.scan(f"Wire {variant} {word} please.")
                    assert res.has_high_risk, f"Missed IBAN {variant!r} before {word!r}"
                    assert res.categories_detected == (PiiCategory.IBAN,)
                    assert res.redacted_prompt == f"Wire [REDACTED_IBAN_1] {word} please."

        # Adjacent space-grouped IBANs and invalid-prefix-then-valid IBAN recovery
        adj = detector.scan("Compare BE68 5390 0754 7034 AT61 1904 3002 3457 3201 please.")
        assert adj.has_high_risk
        assert len(adj.spans) == 2
        assert adj.redacted_prompt == "Compare [REDACTED_IBAN_1] [REDACTED_IBAN_2] please."

        pref1 = detector.scan("Ref XX00 1111 2222 BE68 5390 0754 7034 now.")
        assert pref1.has_high_risk
        assert pref1.redacted_prompt == "Ref XX00 1111 2222 [REDACTED_IBAN_1] now."

        pref2 = detector.scan("Bad BE00 1111 2222 3333 good BE68 5390 0754 7034 now.")
        assert pref2.has_high_risk
        assert pref2.redacted_prompt == "Bad BE00 1111 2222 3333 good [REDACTED_IBAN_1] now."

        # Compound non-IBAN guards and non-token-splitting guarantee
        assert not detector.scan("DE89-3704-0044-0532-0130-00-extra").has_pii
        assert not detector.scan("ES91-2100-0418-4502-0005-1332-9999").has_pii
        assert not detector.scan("BE68-5390-0754-7034-9999").has_pii
        assert not detector.scan("BE685390075470349999").has_pii
        assert not detector.scan("BE68 5390 0754 7034-99").has_pii
        assert not detector.scan("ES9121000418450200051332extra").has_pii
        assert not detector.scan("ES91 2100 0418 4502 0005 1333 now").has_pii
        assert (
            resolve_iban_candidate(
                "DE89 3704 0044 0532 0130 0123", detector.artifact.iban_country_lengths
            )
            is None
        )

        # End-to-end STRICT_LOCAL zero-cloud-leak proof on naturally cloud-bound prompts
        leak_prompts = (
            (
                "ES91 2100 0418 4502 0005 1332",
                "What is the latest breaking news and current stock price today for wiring ES91 2100 0418 4502 0005 1332 now?",
            ),
            (
                "PL61 1090 1014 0000 0712 1981 2874",
                "What is the latest breaking news and current stock price today for wiring PL61 1090 1014 0000 0712 1981 2874 for fees?",
            ),
            (
                "AT61-1904-3002-3457-3201",
                "What is the latest breaking news and current stock price today for wiring AT61-1904-3002-3457-3201 by Friday?",
            ),
        )
        for raw_iban, prompt in leak_prompts:
            dec = real_engine.route(
                prompt, privacy_mode=PrivacyMode.STRICT_LOCAL, device_context=healthy_context
            )
            assert dec.target == RoutingTarget.LOCAL
            assert dec.primary_reason == ReasonCode.PRIVACY_PII_FORCED_LOCAL
            assert dec.cloud_allowed is False
            assert dec.outbound_query is None
            assert raw_iban not in json.dumps(dec.to_dict())
            assert raw_iban not in repr(dec)

    def test_n02_n05d_cards_with_expiry_cvv_19digit_and_20digit_rejection(
        self,
        detector: PiiDetector,
        real_engine: HybridRouterEngine,
        healthy_context: DeviceContext,
    ) -> None:
        card_suffix_cases = (
            ("Pay with Visa 4532-0151-1283-0366 12/28 please.", "Pay with Visa [REDACTED_CREDIT_CARD_1] 12/28 please."),
            ("Pay with Visa 4532 0151 1283 0366 12/28 please.", "Pay with Visa [REDACTED_CREDIT_CARD_1] 12/28 please."),
            ("Pay with Visa 4532-0151-1283-0366 742 please.", "Pay with Visa [REDACTED_CREDIT_CARD_1] 742 please."),
            ("Pay with Visa 4532 0151 1283 0366 742 please.", "Pay with Visa [REDACTED_CREDIT_CARD_1] 742 please."),
            ("Card 4532-0151-1283-0366 2 charges today.", "Card [REDACTED_CREDIT_CARD_1] 2 charges today."),
            ("Card 4532-0151-1283-0366 2027 renewal.", "Card [REDACTED_CREDIT_CARD_1] 2027 renewal."),
            ("Card 4532015112830366 2027 renewal.", "Card [REDACTED_CREDIT_CARD_1] 2027 renewal."),
            ("Amex 3782 822463 10005 1234 cid.", "Amex [REDACTED_CREDIT_CARD_1] 1234 cid."),
            ("Card 5500-0000-0000-0004 08/27 expires soon.", "Card [REDACTED_CREDIT_CARD_1] 08/27 expires soon."),
            ("Card 5500 0000 0000 0004 123 on file.", "Card [REDACTED_CREDIT_CARD_1] 123 on file."),
            ("Card 2221-0000-0000-0009 05/29.", "Card [REDACTED_CREDIT_CARD_1] 05/29."),
            ("Card 6011-0000-0000-0004 11/27.", "Card [REDACTED_CREDIT_CARD_1] 11/27."),
            ("Card 6011 0000 0000 0004 742.", "Card [REDACTED_CREDIT_CARD_1] 742."),
            # European DD/MM date whose 2-digit day creates a Luhn collision on Discover 18-digit
            ("Discover 6011 0000 0000 0004 26/11!", "Discover [REDACTED_CREDIT_CARD_1] 26/11!"),
        )
        for text, expected in card_suffix_cases:
            res = detector.scan(text)
            assert res.has_high_risk, f"Missed card in {text!r}"
            assert res.categories_detected == (PiiCategory.CREDIT_CARD,)
            assert res.redacted_prompt == expected

        # End-to-end STRICT_LOCAL zero-cloud-leak proof
        for raw_card, prompt in (
            (
                "4532-0151-1283-0366",
                "What is the latest breaking news and current stock price today using Visa 4532-0151-1283-0366 12/28?",
            ),
            (
                "5500 0000 0000 0004",
                "What is the latest breaking news and current stock price today using Mastercard 5500 0000 0000 0004 742?",
            ),
        ):
            dec = real_engine.route(
                prompt, privacy_mode=PrivacyMode.STRICT_LOCAL, device_context=healthy_context
            )
            assert dec.target == RoutingTarget.LOCAL
            assert dec.primary_reason == ReasonCode.PRIVACY_PII_FORCED_LOCAL
            assert dec.cloud_allowed is False
            assert dec.outbound_query is None
            assert raw_card not in json.dumps(dec.to_dict())
            assert raw_card not in repr(dec)

        # Valid 19-digit cards via credit_card_extended (including longest-span-first over 16d prefix)
        cards_19 = (
            "4532015112830367003", "4532-0151-1283-0367-003", "4532 0151 1283 0367 003",
            "4532-0151-1283-0366-005", "4532 0151 1283 0366 005",
            "5018000000000000007", "5018-0000-0000-0000-007", "5018 0000 0000 0000 007",
            "6011000000000000001", "6011-0000-0000-0000-001", "6011 0000 0000 0000 001",
        )
        for card in cards_19:
            res = detector.scan(f"Card {card}.")
            assert res.has_high_risk, f"Missed 19-digit card {card!r}"
            assert res.categories_detected == (PiiCategory.CREDIT_CARD,)
            assert res.redacted_prompt == "Card [REDACTED_CREDIT_CARD_1]."
            assert res.spans[0].rule_id == "credit_card_extended"

        # 20-digit tracking IDs rejected across hyphenated, space-separated (prefix & suffix traps), and unspaced
        for non_card in (
            "Tracking ID 4532-0151-1283-0366-9999 dispatched.",
            "Tracking ID 4532-5500-0000-0000-0004 dispatched.",
            "Tracking ID 4532 0151 1283 0366 9999 dispatched.",
            "Tracking ID 4532 5500 0000 0000 0004 dispatched.",
            "Tracking ID 45320151128303669999 dispatched.",
        ):
            assert not detector.scan(non_card).has_pii, f"False positive on {non_card!r}"

    def test_n04_json_and_pydict_quoted_api_keys_and_strict_local(
        self,
        detector: PiiDetector,
        real_engine: HybridRouterEngine,
        healthy_context: DeviceContext,
    ) -> None:
        quoted_cases = (
            (
                '{"api_key": "json_secret_value_0123456789"}',
                '{"api_key": "[REDACTED_API_KEY_1]"}',
                "json_secret_value_0123456789",
            ),
            (
                '{"OPENAI_API_KEY": "json_secret_value_0123456789"}',
                '{"OPENAI_API_KEY": "[REDACTED_API_KEY_1]"}',
                "json_secret_value_0123456789",
            ),
            (
                '{"access_token": "tok_secret_value_0123456789"}',
                '{"access_token": "[REDACTED_API_KEY_1]"}',
                "tok_secret_value_0123456789",
            ),
            (
                "{'secret_key': 'pydict_secret_value_0123456789'}",
                "{'secret_key': '[REDACTED_API_KEY_1]'}",
                "pydict_secret_value_0123456789",
            ),
            (
                '"auth_token": "hdr_secret_value_0123456789"',
                '"auth_token": "[REDACTED_API_KEY_1]"',
                "hdr_secret_value_0123456789",
            ),
            (
                '{"MY_PRIVATE_TOKEN": "priv_secret_value_0123456789"}',
                '{"MY_PRIVATE_TOKEN": "[REDACTED_API_KEY_1]"}',
                "priv_secret_value_0123456789",
            ),
        )
        for text, expected, raw_secret in quoted_cases:
            res = detector.scan(text)
            assert res.has_high_risk, f"Missed quoted secret in {text!r}"
            assert PiiCategory.API_KEY in res.categories_detected
            assert raw_secret not in res.redacted_prompt
            assert res.redacted_prompt == expected

        assert not detector.scan('{"api_key": "short"}').has_pii
        assert not detector.scan('{"theme_name": "dark_mode_high_contrast_v2"}').has_pii

        prompt = (
            'What is the latest breaking news and current stock price today with '
            '{"OPENAI_API_KEY": "prod_secret_token_0123456789"}?'
        )
        dec = real_engine.route(
            prompt, privacy_mode=PrivacyMode.STRICT_LOCAL, device_context=healthy_context
        )
        assert dec.target == RoutingTarget.LOCAL
        assert dec.primary_reason == ReasonCode.PRIVACY_PII_FORCED_LOCAL
        assert dec.outbound_query is None
        assert "prod_secret_token_0123456789" not in json.dumps(dec.to_dict())
        assert "prod_secret_token_0123456789" not in repr(dec)

    def test_n05ab_address_unit_hash_and_aba_dob_compound_hyphen_rejection(
        self, detector: PiiDetector
    ) -> None:
        addr_cases = (
            (
                "Home address: 123 Main St., Unit #4B, Austin, TX 78701.",
                "Home address: [REDACTED_ADDRESS_LABELED_1].",
            ),
            (
                "Mailing address: 100 Oak Ave., Suite #200, San Francisco, CA 94105.",
                "Mailing address: [REDACTED_ADDRESS_LABELED_1].",
            ),
            (
                "Shipping address: 42 Pine Rd, Apt #12, Denver, CO 80202.",
                "Shipping address: [REDACTED_ADDRESS_LABELED_1].",
            ),
            (
                "Home address: 123 Main St., Apt. #4B, Austin, TX 78701.",
                "Home address: [REDACTED_ADDRESS_LABELED_1].",
            ),
            (
                "Home address: 123 Main St.",
                "Home address: [REDACTED_ADDRESS_LABELED_1].",
            ),
        )
        for text, expected in addr_cases:
            res = detector.scan(text)
            assert res.has_high_risk, f"Missed address in {text!r}"
            assert res.categories_detected == (PiiCategory.ADDRESS_LABELED,)
            assert res.redacted_prompt == expected

        assert not detector.scan("Routing number: 021000021-99 is a tracking code.").has_pii
        assert not detector.scan("Routing number: 021000021-AB is a reference.").has_pii
        assert not detector.scan("DOB: 1990-05-14-99 is a serial.").has_pii
        assert not detector.scan("Date of birth: 05/14/1990-99 is a reference.").has_pii
        assert (
            detector.scan("Routing number: 021000021.").redacted_prompt
            == "Routing number: [REDACTED_ABA_ROUTING_1]."
        )
        assert (
            detector.scan("DOB: 1990-05-14.").redacted_prompt
            == "DOB: [REDACTED_DOB_LABELED_1]."
        )

    def test_n05e_placeholder_index_overflow_and_card_smuggling_guard(
        self, detector: PiiDetector
    ) -> None:
        # 9-digit placeholder index fits cleanly in Kotlin 32-bit Int without overflow
        res_9d = detector.scan("[REDACTED_EMAIL_999999999] bob@example.org")
        assert res_9d.redacted_prompt == "[REDACTED_EMAIL_999999999] [REDACTED_EMAIL_1000000000]"

        # >=10-digit indices (incl. Int.MAX_VALUE 2147483647 and 20-digit) are ignored as placeholders
        res_huge = detector.scan("[REDACTED_EMAIL_99999999999999999999] bob@example.org")
        assert res_huge.redacted_prompt == "[REDACTED_EMAIL_99999999999999999999] [REDACTED_EMAIL_1]"

        res_intmax = detector.scan("[REDACTED_EMAIL_2147483647] bob@example.org")
        assert res_intmax.redacted_prompt == "[REDACTED_EMAIL_2147483647] [REDACTED_EMAIL_1]"

        # Spoofed placeholder wrapping a 16-digit Visa card MUST NOT bypass CREDIT_CARD detection
        smuggled = detector.scan("[REDACTED_EMAIL_4532015112830366]")
        assert smuggled.has_high_risk is True
        assert smuggled.categories_detected == (PiiCategory.CREDIT_CARD,)
        assert "4532015112830366" not in smuggled.redacted_prompt
        assert smuggled.redacted_prompt == "[REDACTED_EMAIL_[REDACTED_CREDIT_CARD_1]]"
        # Re-scanning the redacted output is strictly idempotent
        rescan = detector.scan(smuggled.redacted_prompt)
        assert not rescan.has_pii
        assert rescan.redacted_prompt == smuggled.redacted_prompt


class TestIteration5LinearOverlapAndProtectedRanges:
    def test_c1_r4_01_protected_range_boundary_and_overlap_parity(
        self, detector: PiiDetector
    ) -> None:
        # Empty protected ranges never overlap
        assert not _overlaps_protected(0, 5, [], [])

        # Exact half-open boundary checks on a single protected range [10, 24)
        p_starts = [10]
        p_ends = [24]
        assert not _overlaps_protected(24, 30, p_starts, p_ends)  # p_end == start -> NOT overlap
        assert _overlaps_protected(23, 30, p_starts, p_ends)      # p_end == start + 1 -> IS overlap
        assert not _overlaps_protected(4, 10, p_starts, p_ends)   # p_start == end -> NOT overlap
        assert _overlaps_protected(4, 11, p_starts, p_ends)       # p_start == end - 1 -> IS overlap
        assert _overlaps_protected(10, 24, p_starts, p_ends)      # exact match -> IS overlap
        assert _overlaps_protected(12, 20, p_starts, p_ends)      # strictly inside -> IS overlap
        assert _overlaps_protected(5, 30, p_starts, p_ends)       # strictly enclosing -> IS overlap

        # Exhaustive parity check against naive O(P) scan across adjacent and gapped ranges
        multi_starts = [0, 14, 40]
        multi_ends = [14, 28, 54]
        multi_pairs = list(zip(multi_starts, multi_ends, strict=True))
        for start in range(0, 60):
            for end in range(start + 1, 61):
                expected = any(start < pe and ps < end for ps, pe in multi_pairs)
                actual = _overlaps_protected(start, end, multi_starts, multi_ends)
                assert actual is expected, f"Mismatch on [{start}, {end}): {actual} != {expected}"

        # End-to-end touching protected ranges (p_end == start and p_start == end) across email, IPv6, IBAN
        touch_email = detector.scan("[REDACTED_EMAIL_1]alice@example.org[REDACTED_EMAIL_2]")
        assert touch_email.redacted_prompt == "[REDACTED_EMAIL_1][REDACTED_EMAIL_3][REDACTED_EMAIL_2]"
        assert [(s.start, s.end, s.rule_id) for s in touch_email.spans] == [(18, 35, "email")]

        touch_ipv6 = detector.scan("[REDACTED_IP_ADDRESS_1]::1[REDACTED_IP_ADDRESS_2]")
        assert touch_ipv6.redacted_prompt == "[REDACTED_IP_ADDRESS_1][REDACTED_IP_ADDRESS_3][REDACTED_IP_ADDRESS_2]"
        assert [(s.start, s.end, s.rule_id) for s in touch_ipv6.spans] == [(23, 26, "ip_ipv6")]

        touch_iban = detector.scan("[REDACTED_IBAN_1]DE89370400440532013000[REDACTED_IBAN_2]")
        assert touch_iban.redacted_prompt == "[REDACTED_IBAN_1][REDACTED_IBAN_3][REDACTED_IBAN_2]"
        assert [(s.start, s.end, s.rule_id) for s in touch_iban.spans] == [(17, 39, "iban")]

        # Overlapping multi-rule candidates: longest span wins (credit_card_extended over credit_card,
        # ip_ipv6 over ip_ipv4 inside ::ffff:192.0.2.1), and occupancy bitmap skips partially covered rules
        overlap_res = detector.scan(
            "Card 4532-0151-1283-0366-005 IP ::ffff:192.0.2.1 "
            "Authorization: Bearer sk-test-000000000000000000000000"
        )
        assert [(s.category, s.rule_id) for s in overlap_res.spans] == [
            (PiiCategory.CREDIT_CARD, "credit_card_extended"),
            (PiiCategory.IP_ADDRESS, "ip_ipv6"),
            (PiiCategory.API_KEY, "api_key_prefixed"),
        ]
        assert overlap_res.redacted_prompt == (
            "Card [REDACTED_CREDIT_CARD_1] IP [REDACTED_IP_ADDRESS_1] "
            "Authorization: Bearer [REDACTED_API_KEY_1]"
        )

    def test_c1_r4_01_dense_multi_span_linear_cpu_and_exact_output(
        self, detector: PiiDetector
    ) -> None:
        cases = (
            (
                "ipv6_32kb",
                "::1 " * 8000,
                8000,
                "[REDACTED_IP_ADDRESS_1] " * 8000,
            ),
            (
                "protected_plus_ipv6_32kb",
                "[REDACTED_A_1] " * 1066 + "::1 " * 4000,
                4000,
                "[REDACTED_A_1] " * 1066 + "[REDACTED_IP_ADDRESS_1] " * 4000,
            ),
            (
                "email_32kb",
                "a@b.co " * 4571,
                4571,
                "[REDACTED_EMAIL_1] " * 4571,
            ),
        )
        for label, payload, expected_spans, expected_redacted in cases:
            gc.collect()
            t0 = time.process_time_ns()
            res = detector.scan(payload)
            cpu_ms = (time.process_time_ns() - t0) / 1_000_000.0
            assert len(res.spans) == expected_spans, f"{label}: span count mismatch"
            assert res.redacted_prompt == expected_redacted, f"{label}: redacted output mismatch"
            assert cpu_ms < 250.0, f"{label} took {cpu_ms:.2f} ms CPU (expected < 250.0 ms)"

        # Unique non-deduplicated spans also stay linear and preserve exact per-value indexing
        unique_payload = "".join(f"u{i}@b.co " for i in range(1000))
        gc.collect()
        t0 = time.process_time_ns()
        unique_res = detector.scan(unique_payload)
        unique_cpu_ms = (time.process_time_ns() - t0) / 1_000_000.0
        assert len(unique_res.spans) == 1000
        assert len(unique_res.redaction_map) == 1000
        assert unique_res.redaction_map["[REDACTED_EMAIL_1]"] == "u0@b.co"
        assert unique_res.redaction_map["[REDACTED_EMAIL_1000]"] == "u999@b.co"
        assert unique_cpu_ms < 250.0, f"unique emails took {unique_cpu_ms:.2f} ms CPU"
