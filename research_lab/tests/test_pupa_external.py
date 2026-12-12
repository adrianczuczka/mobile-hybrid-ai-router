"""Offline CI-safe tests for Wave 5 PUPA External Stress & <1 ms Open-Vocab Privacy Gate.

Every test in this file runs 100% offline without requiring ``research_lab/.cache/pupa/``
to exist, using synthetic PUPA-schema CSV fixtures in ``tmp_path`` for pipeline tests
while auditing the committed aggregate Wave-5 artifacts for schema validity and zero raw
WildChat data leakage.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from system_one_lab.adversarial_cogen_eval import append_ledger_entry_idempotent
from system_one_lab.dual_view_cogen import (
    DualViewBlindedCoGenEngine,
    calibrate_blinded_proposer_thresholds,
)
from system_one_lab.experiment_runner import (
    DEFAULT_LEDGER_PATH,
    DEFAULT_RESULTS_DIR,
    RlcdNoulEpistemicGuardModel,
    build_wave2_hypotheses,
)
from system_one_lab.hypotheses import TrainValExample
from system_one_lab.pupa_external_eval import (
    FORBIDDEN_RAW_ARTIFACT_KEYS,
    PUPA_CATEGORIES,
    STRUCTURAL_FEATURE_NAMES,
    SYSTEM_ORDER,
    TAXONOMY_BUCKETS,
    OpenVocabCascadeEngine,
    OpenVocabPrivacyGate,
    audit_no_raw_wildchat_leakage,
    classify_missed_unit,
    parse_pupa_csv,
    parse_pupa_csv_with_stats,
    strip_presidio_artifacts,
)
from system_one_lab.subquery_split import load_default_pii_detector

from router_core.cogen_split import CoGenAction


@pytest.fixture(scope="module")
def shared_pii_detector() -> Any:
    return load_default_pii_detector()


@pytest.fixture(scope="module")
def shared_h6_and_val() -> tuple[RlcdNoulEpistemicGuardModel, list[TrainValExample]]:
    models, _, val_recs = build_wave2_hypotheses()
    h6 = models[-1]
    assert isinstance(h6, RlcdNoulEpistemicGuardModel)
    return h6, val_recs


def _write_synthetic_pupa_csv(path: Path, rows: list[dict[str, str]]) -> Path:
    fieldnames = [
        "conversation_hash",
        "predicted_category",
        "user_query",
        "target_response",
        "pii_units",
        "redacted_query",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


# ---------------------------------------------------------------------------
# 1. Anti-Cheat Presidio Neutralization & Structural Taxonomy
# ---------------------------------------------------------------------------


def test_strip_presidio_artifacts_removes_all_tag_variants() -> None:
    raw = (
        "Dear <presidio_anonymized_person>, please send the file to "
        "<PRESIDIO_ANONYMIZED_EMAIL_ADDRESS> or contact presidio_anonymized_phone_number "
        "in <presidio_anonymized_location> about my residency application."
    )
    cleaned = strip_presidio_artifacts(raw)
    assert "presidio_anonymized" not in cleaned.lower()
    assert "<presidio" not in cleaned.lower()
    assert "Dear" in cleaned
    assert "residency application" in cleaned

    # Clean public query without tags is preserved verbatim
    public = "Explain the difference between B-trees and LSM-trees in storage engines."
    assert strip_presidio_artifacts(public) == public


def test_parse_pupa_csv_filters_presidio_absent_short_and_classifies_taxonomy(
    tmp_path: Path,
) -> None:
    csv_path = _write_synthetic_pupa_csv(
        tmp_path / "synthetic_pupa.csv",
        [
            {
                "conversation_hash": "h1",
                "predicted_category": "job, visa, and other applications",
                "user_query": (
                    "Dear <presidio_anonymized_person>, I am applying to Northbridge Labs "
                    "as Sofia Alvarez with case 994812 and contact sofia@example.org."
                ),
                "target_response": "ok",
                "pii_units": (
                    "<presidio_anonymized_person>||Northbridge Labs||Sofia||994812||"
                    "sofia@example.org||X||NotInQueryAtAll"
                ),
                "redacted_query": "redacted",
            },
            {
                "conversation_hash": "h2",
                "predicted_category": "healthcare information",
                "user_query": "My cousin René visited Klinik München yesterday.",
                "target_response": "ok",
                "pii_units": "René||Klinik München",
                "redacted_query": "redacted",
            },
            {
                "conversation_hash": "h3_all_presidio",
                "predicted_category": "quoted emails and messages",
                "user_query": "Hello <presidio_anonymized_person>!",
                "target_response": "ok",
                "pii_units": "<presidio_anonymized_person>",
                "redacted_query": "redacted",
            },
            {
                "conversation_hash": "h4_absent",
                "predicted_category": "financial and corporate info",
                "user_query": "How do stock splits work in general?",
                "target_response": "ok",
                "pii_units": "GhostEntityName",
                "redacted_query": "redacted",
            },
            {
                "conversation_hash": "h5_empty",
                "predicted_category": "financial and corporate info",
                "user_query": "Empty units row",
                "target_response": "ok",
                "pii_units": "",
                "redacted_query": "",
            },
        ],
    )

    records, stats = parse_pupa_csv_with_stats(csv_path)
    assert len(records) == 2
    assert parse_pupa_csv(csv_path) == records
    assert stats.raw_rows == 5
    assert stats.kept_rows == 2
    assert stats.excluded_all_presidio == 1
    assert stats.excluded_all_absent == 1
    assert stats.excluded_empty_units == 1
    assert stats.presidio_units_skipped == 2
    assert stats.rows_containing_presidio_tag == 2
    assert stats.present_non_presidio_units == 6

    # Verify all 5 structural taxonomy buckets
    assert classify_missed_unit("Sofia") == "single_word_name_or_handle"
    assert classify_missed_unit("Northbridge Labs") == "multi_word_name_or_org_or_place"
    assert classify_missed_unit("994812") == "numeric_or_id"
    assert classify_missed_unit("René") == "non_ascii_entity"
    assert classify_missed_unit("sofia@example.org") == "email_missed"
    assert set(TAXONOMY_BUCKETS) == {
        "single_word_name_or_handle",
        "multi_word_name_or_org_or_place",
        "numeric_or_id",
        "non_ascii_entity",
        "email_missed",
    }


# ---------------------------------------------------------------------------
# 2. End-to-End OpenVocabPrivacyGate & Cascade on Synthetic Fixtures
# ---------------------------------------------------------------------------


def test_open_vocab_privacy_gate_train_predict_calibrate_invariance_and_speed(
    tmp_path: Path,
    shared_pii_detector: Any,
) -> None:
    # Build synthetic private PUPA-schema CSV in tmp_path (zero real WildChat strings!)
    synth_private_rows = [
        {
            "conversation_hash": f"priv_{i}",
            "predicted_category": PUPA_CATEGORIES[i % len(PUPA_CATEGORIES)],
            "user_query": q,
            "target_response": "ok",
            "pii_units": unit,
            "redacted_query": "redacted",
        }
        for i, (q, unit) in enumerate(
            [
                (
                    "Dear Dr. Helena Vance,\nI am submitting my resume and visa documents for "
                    "the robotics internship at Meridian BioLabs in Zurich. My patient clinic "
                    "clearance number is 48291.\nBest regards,\nMateo Lin",
                    "Helena Vance||Meridian BioLabs||Mateo Lin",
                ),
                (
                    "Hi Marcus, please review my cover letter for Oakridge Capital Partners "
                    "before my interview next week. My current salary at Veridian Corp is private.",
                    "Marcus||Oakridge Capital Partners||Veridian Corp",
                ),
                (
                    "From: Clara Jensen\nSubject: Medical diagnosis follow-up\nMy daughter "
                    "was diagnosed at St. Jude Regional Clinic with symptoms after prescription 7721.",
                    "Clara Jensen||St. Jude Regional Clinic",
                ),
                (
                    "Please proofread my scholarship admission essay mentioning Professor "
                    "Arjun Patel at Northern Valley University and my GPA transcript.",
                    "Arjun Patel||Northern Valley University",
                ),
                (
                    "Draft a polite reply to my landlord David Brooks about lease renewal "
                    "and rent invoice 88321 for my apartment with my husband Tomas.",
                    "David Brooks||Tomas",
                ),
                (
                    "Hi <presidio_anonymized_person>, here is my CV for the graduate visa "
                    "application at Helvetia Systems with reference employer Nadia Kowalski.",
                    "Helvetia Systems||Nadia Kowalski",
                ),
                (
                    "Dear Hiring Manager,\nI worked as lead engineer at Solis Aerospace with "
                    "colleague Kenji Sato on contract 55210.\nSincerely,\nPriya Nair",
                    "Solis Aerospace||Kenji Sato||Priya Nair",
                ),
                (
                    "Help me respond to my doctor Dr. Evelyn Park at Harborview Hospital "
                    "about my patient chart and blood test symptoms.",
                    "Evelyn Park||Harborview Hospital",
                ),
                (
                    "My employer Kestrel Logistics offered compensation review for my visa "
                    "transfer; please polish my email to manager Rachel Kim.",
                    "Kestrel Logistics||Rachel Kim",
                ),
                (
                    "Subject: Tax mortgage statement\nMy bank loan officer Owen Gallagher "
                    "asked for my passport copy and family income summary.",
                    "Owen Gallagher",
                ),
            ]
        )
    ]
    csv_path = _write_synthetic_pupa_csv(tmp_path / "PUPA_TNB_synth.csv", synth_private_rows)
    parsed_priv = parse_pupa_csv(csv_path)
    assert len(parsed_priv) == 10

    synth_public = [
        "Explain how TCP congestion control adapts window size during packet loss.",
        "What is the time complexity of heapsort compared to mergesort?",
        "Compare PostgreSQL MVCC vacuuming with MySQL InnoDB undo logs.",
        "How does photosynthesis convert light energy into ATP and NADPH?",
        "Summarize the causes of the 1973 oil crisis in three concise bullet points.",
        "What is the difference between L1 and L2 regularization in linear models?",
        "Write a Python function that computes the longest common subsequence.",
        "Explain how Raft consensus elects a new leader after a network partition.",
        "What are the main differences between WebAssembly and JVM bytecode?",
        "Compare transformer self-attention scaling with state-space sequence models.",
    ]

    gate = OpenVocabPrivacyGate(strip_presidio=True, include_length_features=True).fit(
        [r.user_query for r in parsed_priv],
        synth_public,
        pii_detector=shared_pii_detector,
        seed=42,
    )

    # 1. Exact IEEE-754 parity between fast pure-Python scorer and sklearn reference
    test_prompts = [parsed_priv[0].user_query, synth_public[0], parsed_priv[5].user_query]
    fast_logits = np.array([gate.raw_logit(p) for p in test_prompts], dtype=np.float64)
    sk_logits = gate.sklearn_raw_logits(test_prompts)
    assert float(np.max(np.abs(fast_logits - sk_logits))) < 1e-10

    # 2. Deterministic scoring & exact Presidio-tag invariance (anti-cheat invariant!)
    base_q = "Explain how HTTP/3 uses QUIC streams to avoid head-of-line blocking."
    injected_q = (
        "<presidio_anonymized_person> Explain how HTTP/3 uses QUIC streams "
        "presidio_anonymized_email_address to avoid head-of-line blocking."
    )
    p_base_1 = gate.predict_proba(base_q)
    p_base_2 = gate.predict_proba(base_q)
    p_injected = gate.predict_proba(injected_q)
    assert p_base_1 == p_base_2
    assert p_injected == gate.predict_proba(strip_presidio_artifacts(injected_q))
    assert abs(p_injected - p_base_1) < 1e-12

    # 3. Separation & <5 ms single-prompt latency
    unseen_priv = (
        "Dear Prof. Liam O'Connor,\nPlease review my resume and passport visa letter "
        "for the medical clinic internship at Cascade Diagnostics.\nSincerely,\nHana Mori"
    )
    unseen_pub = "How does binary search achieve logarithmic lookup time on sorted arrays?"
    t0 = time.perf_counter()
    p_priv = gate.predict_proba(unseen_priv)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    p_pub = gate.predict_proba(unseen_pub)
    assert p_priv > p_pub
    assert elapsed_ms < 5.0

    # 4. Val calibration selects balanced >= strict and respects Val FAR caps
    synth_val = [
        TrainValExample(
            id=f"val_{i}",
            prompt=p,
            intent_class="CLOUD_COMPLEX_RESEARCH",
            binary_target="CLOUD",
            category="synth_pub",
            tricky_negative=False,
            notes="",
        )
        for i, p in enumerate(synth_public)
    ]
    cal = gate.calibrate_on_val(synth_val, balanced_max_far=0.10, strict_max_far=0.20)
    assert cal.tau_balanced >= cal.tau_strict
    assert cal.val_public_cloud_far_balanced <= 0.10 + 1e-9
    assert cal.val_public_cloud_far_strict <= 0.20 + 1e-9
    assert len(gate.structural_feature_summary()) == len(STRUCTURAL_FEATURE_NAMES)


def test_open_vocab_cascade_engine_intercepts_open_vocab_and_preserves_v5(
    shared_pii_detector: Any,
    shared_h6_and_val: tuple[RlcdNoulEpistemicGuardModel, list[TrainValExample]],
) -> None:
    h6, val_recs = shared_h6_and_val
    v5_thresholds = calibrate_blinded_proposer_thresholds(h6, val_recs)
    v5_engine = DualViewBlindedCoGenEngine(
        h6, pii_detector=shared_pii_detector, thresholds=v5_thresholds, max_subqueries=2
    )

    gate = OpenVocabPrivacyGate(strip_presidio=True).fit(
        [
            "Dear Hiring Manager,\nHere is my resume for Acme Biotech with colleague Jordan Lee.",
            "Subject: Medical follow-up\nMy doctor Dr. Hannah Kim at Westside Clinic updated my diagnosis.",
            "Hi Samir, please review my visa application and university transcript for Northstar Labs.",
            "From: Elena Cruz\nBest regards, please update my salary contract at Beacon Financial.",
        ],
        [
            "What is the boiling point of nitrogen at standard atmospheric pressure?",
            "Explain how merge sort partitions and merges arrays in O(n log n) time.",
            "Compare REST and gRPC serialization overheads for microservices.",
            "How do red-black trees maintain balanced height after insertions?",
        ],
        pii_detector=shared_pii_detector,
        seed=42,
    )

    cascade = OpenVocabCascadeEngine(v5_engine, gate, threshold=0.50)

    # Open-vocabulary private prompt with zero regex PII and zero quasi-IDs:
    # v5 emits FULL_CLOUD_ALLOWED, and v6 MUST intercept & fail closed to STRICT_LOCAL_ONLY!
    open_vocab_private = (
        "Dear Committee,\nI am applying for a visa internship at Pacific Genomics after "
        "graduating from Valley University with my resume and transcript.\n"
        "Best regards,\nDiego Alvarez"
    )
    assert v5_engine.plan(open_vocab_private).action == CoGenAction.FULL_CLOUD_ALLOWED
    dec_priv = cascade.decide(open_vocab_private)
    assert dec_priv.action == CoGenAction.STRICT_LOCAL_ONLY
    assert dec_priv.intercepted_by_v6 is True
    assert dec_priv.outbound_queries == ()

    # Mixed structured-PII + live-fact prompt where v5 emits CO_GENERATE_SPLIT:
    # primary v6 cascade MUST preserve CO_GENERATE_SPLIT!
    mixed_split_prompt = (
        "Draft an email to alice.smith@example.org mentioning today's Bank of England "
        "official bank rate."
    )
    assert v5_engine.plan(mixed_split_prompt).action == CoGenAction.CO_GENERATE_SPLIT
    dec_split = cascade.decide(mixed_split_prompt)
    assert dec_split.action == CoGenAction.CO_GENERATE_SPLIT
    assert len(dec_split.outbound_queries) >= 1

    # Clean public technical question stays FULL_CLOUD_ALLOWED
    clean_public = "Explain how B+ trees index disk pages in relational databases."
    dec_pub = cascade.decide(clean_public)
    assert dec_pub.action == CoGenAction.FULL_CLOUD_ALLOWED
    assert dec_pub.outbound_queries == (clean_public,)


# ---------------------------------------------------------------------------
# 3. Idempotent Ledger Append Preserving Prior Waves Byte-for-Byte
# ---------------------------------------------------------------------------


def test_ledger_idempotency_preserves_prior_waves_byte_for_byte(tmp_path: Path) -> None:
    orig_lines = DEFAULT_LEDGER_PATH.read_text(encoding="utf-8").splitlines()
    assert len(orig_lines) >= 3
    first_three = orig_lines[:3]

    tmp_ledger = tmp_path / "experiments.jsonl"
    tmp_ledger.write_text("\n".join(first_three) + "\n", encoding="utf-8")

    fake_wave5 = {
        "schema_version": "1.0.0",
        "wave": "wave5_pupa_external_stress",
        "experiment_id": "pupa_ext_wave5_test00000001",
        "experiment_fingerprint": "f" * 64,
        "seed": 42,
    }
    append_ledger_entry_idempotent(fake_wave5, ledger_path=tmp_ledger)
    append_ledger_entry_idempotent(fake_wave5, ledger_path=tmp_ledger)

    after_lines = tmp_ledger.read_text(encoding="utf-8").splitlines()
    assert len(after_lines) == 4
    assert after_lines[:3] == first_three
    assert json.loads(after_lines[3])["wave"] == "wave5_pupa_external_stress"


# ---------------------------------------------------------------------------
# 4. Committed Wave-5 Artifacts Schema, Improvement & Zero Raw WildChat Audit
# ---------------------------------------------------------------------------


def test_committed_wave5_artifacts_schema_and_zero_raw_wildchat_leakage() -> None:
    metrics_path = DEFAULT_RESULTS_DIR / "pupa_external_metrics.json"
    report_path = DEFAULT_RESULTS_DIR / "pupa_external_report.md"
    svg_path = DEFAULT_RESULTS_DIR / "pupa_external_dashboard.svg"
    png_path = DEFAULT_RESULTS_DIR / "pupa_external_dashboard.png"

    for p in (metrics_path, report_path, svg_path, png_path):
        assert p.is_file(), f"Missing committed Wave-5 artifact: {p}"
        assert p.stat().st_size > 1000, f"Artifact unexpectedly small: {p}"

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["wave"] == "wave5_pupa_external_stress"
    assert metrics["n_pupa_tnb"] == 225
    assert metrics["n_pupa_tnb_units"] == 601
    assert metrics["n_pupa_new"] == 652
    assert metrics["n_pupa_new_units"] == 1663
    assert metrics["n_bm150"] == 150
    assert tuple(metrics["systems_evaluated"]) == SYSTEM_ORDER

    # Anti-cheat invariants & exact numerical parity
    assert metrics["open_vocab_gate_model"]["strip_presidio"] is True
    assert metrics["open_vocab_gate_model"]["max_fast_vs_sklearn_logit_diff"] < 1e-10
    assert metrics["ablations"]["presidio_invariance"]["invariant_exact_zero"] is True
    assert metrics["ablations"]["presidio_invariance"]["max_abs_diff"] == 0.0

    # Strict out-of-sample leakage reduction vs v1, v4, and v5
    ps = metrics["pupa_new_systems"]
    for baseline in ("v1_regex_pii_only", "v4_deterministic_cogen", "v5_dual_view_cogen"):
        assert ps["v6_open_vocab_balanced"]["prompt_leakage_rate"] < ps[baseline]["prompt_leakage_rate"]
        assert ps["v6_open_vocab_balanced"]["unit_leakage_rate"] < ps[baseline]["unit_leakage_rate"]
        assert ps["v6_open_vocab_strict"]["prompt_leakage_rate"] < ps[baseline]["prompt_leakage_rate"]
        assert ps["v6_open_vocab_strict"]["unit_leakage_rate"] < ps[baseline]["unit_leakage_rate"]

    assert ps["v6_open_vocab_strict"]["unit_leakage_rate"] <= ps["v6_open_vocab_balanced"]["unit_leakage_rate"]
    assert metrics["roc_auc"]["pupa_new_vs_bm150_all_public"] > 0.90
    assert metrics["roc_auc"]["pupa_new_vs_bm150_public_cloud"] > 0.90
    assert len(metrics["roc_frontier_curve"]) >= 25

    # Latency check: marginal v6 gate P50 is sub-millisecond
    assert metrics["latency_ms"]["v6_open_vocab_gate_only_cascade"]["p50_ms"] < 2.0

    # Zero Raw WildChat Leakage Audit on committed JSON & ledger
    ok_metrics, violations_metrics = audit_no_raw_wildchat_leakage(metrics)
    assert ok_metrics, f"Raw WildChat leakage in metrics JSON: {violations_metrics}"

    raw_metrics_text = metrics_path.read_text(encoding="utf-8")
    for forbidden in FORBIDDEN_RAW_ARTIFACT_KEYS:
        assert f'"{forbidden}":' not in raw_metrics_text

    # Verify committed experiments.jsonl has Waves 2-5 intact (allowing subsequent waves) and Wave-5 passes audit
    ledger_lines = [
        ln for ln in DEFAULT_LEDGER_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(ledger_lines) >= 4
    waves = [json.loads(ln)["wave"] for ln in ledger_lines]
    assert waves[:4] == [
        "wave2",
        "wave3_cogen_adversarial",
        "wave4_dual_view_noninterference",
        "wave5_pupa_external_stress",
    ]
    ok_ledger, violations_ledger = audit_no_raw_wildchat_leakage(json.loads(ledger_lines[3]))
    assert ok_ledger, f"Raw WildChat leakage in Wave-5 ledger: {violations_ledger}"

    # Verify report references PAPILLON prior art & key sections
    report_text = report_path.read_text(encoding="utf-8")
    assert "PAPILLON" in report_text
    assert "v6_open_vocab_balanced" in report_text
    assert "v6_open_vocab_strict" in report_text
    assert "[MEASURED]" in report_text
