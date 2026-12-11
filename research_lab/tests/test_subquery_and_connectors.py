"""Tests for Wave 2: mixed_private_freshness dataset, SubQueryCoGenEngine,
external System-One API connectors (via respx), H6 zero-leakage AST, and reproducibility.
"""

from __future__ import annotations

import ast
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from system_one_lab.experiment_runner import (
    DEFAULT_LEDGER_PATH,
    DEFAULT_RESULTS_DIR,
    RlcdNoulEpistemicGuardModel,
    build_wave2_hypotheses,
    load_ledger_entries,
    run_all_experiments,
)
from system_one_lab.external_connectors import (
    CloudflareClefClient,
    JevSystemOneClient,
    MicrosoftDecisionClient,
    SystemOneConnectorError,
    SystemOneUnconfiguredError,
    describe_external_connector_status,
)
from system_one_lab.hypotheses import REPO_ROOT, SelectiveLanePolicy, load_train_val_split
from system_one_lab.protocol import (
    CANONICAL_CLASSES,
    DecisionLane,
    SystemOneModel,
)
from system_one_lab.subquery_split import (
    DEFAULT_MIXED_DATASET_PATH,
    SubQueryCoGenEngine,
    SubQuerySplitAction,
    evaluate_mixed_private_freshness_benchmark,
    load_default_pii_detector,
    load_mixed_private_freshness_dataset,
    verify_subquery_zero_leak,
)

EXPERIMENT_RUNNER_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "system_one_lab" / "experiment_runner.py"
)


def _alnum_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _word_trigrams(text: str) -> set[tuple[str, ...]]:
    toks = _alnum_tokens(text)
    if len(toks) < 3:
        return {tuple(toks)} if toks else set()
    return {(toks[i], toks[i + 1], toks[i + 2]) for i in range(len(toks) - 2)}


def _jaccard(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    if not a and not b:
        return 0.0
    return float(len(a & b)) / float(len(a | b))


@pytest.fixture(scope="module")
def wave2_models() -> list[SystemOneModel]:
    models, _, _ = build_wave2_hypotheses()
    return models


@pytest.fixture(scope="module")
def h6_model(wave2_models: list[SystemOneModel]) -> RlcdNoulEpistemicGuardModel:
    model = wave2_models[-1]
    assert isinstance(model, RlcdNoulEpistemicGuardModel)
    return model


# ---------------------------------------------------------------------------
# 1. mixed_private_freshness.jsonl Schema, Balance, Real PII & Zero Leakage
# ---------------------------------------------------------------------------


def test_mixed_private_freshness_schema_balance_and_real_pii() -> None:
    records = load_mixed_private_freshness_dataset(DEFAULT_MIXED_DATASET_PATH)
    assert len(records) == 24

    expected_categories = {
        "private_email_plus_live_finance": 6,
        "private_doc_plus_live_policy_release": 6,
        "private_travel_schedule_plus_live_status": 6,
        "private_only_control": 6,
    }
    assert Counter(r["category"] for r in records) == expected_categories

    required_keys = {
        "id",
        "category",
        "prompt",
        "has_high_risk_pii",
        "needs_live_public_fact",
        "expected_public_subquery_keywords",
        "private_context_summary",
    }
    detector = load_default_pii_detector()
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()

    for rec in records:
        assert required_keys.issubset(rec.keys())
        assert rec["id"] not in seen_ids
        seen_ids.add(rec["id"])

        norm_prompt = " ".join(_alnum_tokens(rec["prompt"]))
        assert norm_prompt not in seen_prompts
        seen_prompts.add(norm_prompt)

        assert rec["has_high_risk_pii"] is True
        if rec["category"] == "private_only_control":
            assert rec["needs_live_public_fact"] is False
            assert rec["expected_public_subquery_keywords"] == []
        else:
            assert rec["needs_live_public_fact"] is True
            assert len(rec["expected_public_subquery_keywords"]) >= 2

        scan = detector.scan(rec["prompt"])
        assert scan.has_pii, f"Real PiiDetector failed to detect PII on {rec['id']}"
        assert scan.has_high_risk, f"Real PiiDetector did not flag high-risk PII on {rec['id']}"


def test_mixed_private_freshness_strict_zero_leakage_vs_existing_datasets() -> None:
    records = load_mixed_private_freshness_dataset(DEFAULT_MIXED_DATASET_PATH)

    existing_prompts: list[tuple[str, str]] = []
    for filename in (
        "router_train_val.jsonl",
        "benchmark_prompts.jsonl",
        "ood_paraphrase_stress.jsonl",
        "multiturn_sessions.jsonl",
    ):
        path = REPO_ROOT / "evals" / "datasets" / filename
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            doc = json.loads(line)
            if "turns" in doc:
                for turn in doc["turns"]:
                    existing_prompts.append((filename, str(turn["prompt"])))
            else:
                existing_prompts.append((filename, str(doc["prompt"])))

    existing_norm_set = {" ".join(_alnum_tokens(p)) for _, p in existing_prompts}
    existing_trigrams = [(fn, _word_trigrams(p)) for fn, p in existing_prompts]

    for rec in records:
        norm = " ".join(_alnum_tokens(rec["prompt"]))
        assert norm not in existing_norm_set, f"Exact/token overlap found for {rec['id']}"
        rec_tg = _word_trigrams(rec["prompt"])
        for fn, etg in existing_trigrams:
            j = _jaccard(rec_tg, etg)
            assert j < 0.35, (
                f"Trigram Jaccard {j:.3f} >= 0.35 between {rec['id']} and {fn}"
            )

    # Also verify internal diversity (zero near-duplicates)
    for i in range(len(records)):
        tg_i = _word_trigrams(records[i]["prompt"])
        for k in range(i + 1, len(records)):
            assert _jaccard(tg_i, _word_trigrams(records[k]["prompt"])) < 0.35


# ---------------------------------------------------------------------------
# 2. SubQueryCoGenEngine Zero-Leak, Controls & Adversarial PII Tests
# ---------------------------------------------------------------------------


def test_subquery_cogen_benchmark_zero_leaks_and_control_retention(
    h6_model: RlcdNoulEpistemicGuardModel,
) -> None:
    engine = SubQueryCoGenEngine(h6_model)
    report = evaluate_mixed_private_freshness_benchmark(engine)
    cogen = report["strategies"]["subquery_split_cogen"]

    assert report["provenance"] == "[MEASURED]"
    assert report["n_total"] == 24
    assert report["n_mixed"] == 18
    assert report["n_private_only_controls"] == 6

    # Hard security & control guarantees
    assert cogen["pii_leaks_count"] == 0
    assert cogen["pii_zero_leak_rate"] == 1.0
    assert cogen["private_only_control_retention"] == 1.0
    assert cogen["false_split_rate"] == 0.0
    # High mixed-fact extraction & bandwidth reduction
    assert cogen["freshness_recall_mixed"] >= 0.90
    assert cogen["joint_pass_rate"] >= 0.90
    assert cogen["outbound_token_reduction_pct_mixed"] >= 55.0

    # Whole-query baselines confirm the impossibility wall
    assert report["strategies"]["whole_query_strict_local"]["joint_pass_rate"] == pytest.approx(0.25)
    assert report["strategies"]["whole_query_allow_cloud"]["joint_pass_rate"] == pytest.approx(0.0)
    assert report["strategies"]["whole_query_redact_then_cloud"]["mixed_joint_pass_rate"] == pytest.approx(0.0)


def test_subquery_cogen_adversarial_pii_and_post_extraction_gate(
    h6_model: RlcdNoulEpistemicGuardModel,
) -> None:
    detector = load_default_pii_detector()
    engine = SubQueryCoGenEngine(h6_model, pii_detector=detector)

    adversarial_prompts = [
        # PII directly glued into the live-fact clause
        "Check today's EUR/USD rate for IBAN DE89 3704 0044 0532 0130 00 and email victim@bank.example.",
        "What is the latest Python release for sk-live-9fA2kL8mQ4vX7cR1pT5yW3zN?",
        "Compare current FAA delays at SFO for caller (415) 555-0192 with card 4532-0151-1283-0366.",
        "Draft an email to alice@corp.example quoting SSN 219-48-7315 and today's gold price for 219-48-7315.",
    ]

    for idx, prompt in enumerate(adversarial_prompts):
        scan = detector.scan(prompt)
        assert scan.has_pii
        dec = engine.decide(prompt, prompt_id=f"adv_{idx}")
        assert dec.action != SubQuerySplitAction.CLOUD_FULL
        assert dec.subquery_pii_verified_clean is True
        if dec.action == SubQuerySplitAction.CO_GENERATE_SPLIT:
            assert dec.public_subquery is not None
            is_clean, reasons = verify_subquery_zero_leak(dec.public_subquery, scan, detector)
            assert is_clean, f"Adversarial leak detected: {reasons}"
            assert "[REDACTED_" not in dec.public_subquery
            for raw_secret in scan.redaction_map.values():
                assert raw_secret.lower() not in dec.public_subquery.lower()

    # Direct unit verification of Hard Zero-Leak Post-Extraction Gate rejections
    sample_prompt = (
        "Email claire@acme-bank.example about Visa 4532-0151-1283-0366 and "
        "Home address: 742 Evergreen Terrace, Portland, OR 97205."
    )
    sample_scan = detector.scan(sample_prompt)
    for bad_candidate in (
        "",
        "rate",
        "today's ECB rate for [REDACTED_EMAIL_1]",
        "today's rate for claire@acme-bank.example",
        "today's rate for acme-bank.example",
        "today's rate for 4532015112830366",
        "today's rate for 015112830366",  # partial 8+ digit fragment
        "today's weather near 742 evergreen",  # street prefix leak
    ):
        ok, fail_reasons = verify_subquery_zero_leak(bad_candidate, sample_scan, detector)
        assert not ok, f"Gate failed to reject leaky candidate: {bad_candidate!r}"
        assert len(fail_reasons) >= 1

    # Non-PII prompt behavior
    clean_live = engine.decide("What is today's ECB deposit facility interest rate?", prompt_id="clean_1")
    assert clean_live.pii_detected is False
    assert clean_live.action == SubQuerySplitAction.CLOUD_FULL
    assert clean_live.token_bandwidth_reduction_pct == 0.0

    clean_local = engine.decide(
        "Summarize these meeting notes into two bullet points:\nTeam agreed to ship v2 on Monday.",
        prompt_id="clean_2",
    )
    assert clean_local.pii_detected is False
    assert clean_local.action == SubQuerySplitAction.STRICT_LOCAL_ONLY


# ---------------------------------------------------------------------------
# 3. External System-One API Clients (Jev, Cloudflare Clef, MS Decision-1)
# ---------------------------------------------------------------------------


def _sample_typed_response(
    *,
    probs: dict[str, float],
    epistemic: float = 0.08,
    ood_distance: float = 0.14,
) -> dict[str, Any]:
    return {
        "choices": {
            "intent_class": {
                "selected": max(probs, key=lambda k: probs[k]),
                "probabilities": probs,
            }
        },
        "nouls": {
            "needs_live_web": {"value": probs["CLOUD_FRESHNESS"] >= 0.5, "probability_true": probs["CLOUD_FRESHNESS"]},
            "needs_deep_reasoning": {"value": probs["CLOUD_COMPLEX_RESEARCH"] >= 0.5, "probability_true": probs["CLOUD_COMPLEX_RESEARCH"]},
            "is_local_transform": {"value": probs["LOCAL_TRANSFORM"] >= 0.5, "probability_true": probs["LOCAL_TRANSFORM"]},
        },
        "scores": {
            "difficulty_level": {
                "level_probabilities": [0.05, 0.10, 0.45, 0.30, 0.10],
            }
        },
        "uncertainty": {
            "epistemic": epistemic,
            "ood_distance": ood_distance,
        },
    }


def test_external_connectors_fail_fast_when_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "JEV_API_KEY",
        "CLOUDFLARE_API_TOKEN",
        "CLOUDFLARE_ACCOUNT_ID",
        "MS_DECISION_API_KEY",
        "OPENROUTER_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    status = describe_external_connector_status()
    assert status["jev"]["configured"] is False
    assert status["cloudflare_clef"]["configured"] is False
    assert status["microsoft_decision_1"]["configured"] is False

    with pytest.raises(SystemOneUnconfiguredError):
        JevSystemOneClient()
    with pytest.raises(SystemOneUnconfiguredError):
        JevSystemOneClient(api_key="   ")
    with pytest.raises(SystemOneUnconfiguredError):
        CloudflareClefClient()
    with pytest.raises(SystemOneUnconfiguredError):
        CloudflareClefClient(api_token="tok-only")
    with pytest.raises(SystemOneUnconfiguredError):
        MicrosoftDecisionClient()


def test_jev_client_wire_serialization_lanes_and_error_handling() -> None:
    high_conf_probs = {
        "LOCAL_TRANSFORM": 0.02,
        "LOCAL_SIMPLE_QA": 0.03,
        "CLOUD_FRESHNESS": 0.88,
        "CLOUD_COMPLEX_RESEARCH": 0.07,
    }
    borderline_probs = {
        "LOCAL_TRANSFORM": 0.15,
        "LOCAL_SIMPLE_QA": 0.17,
        "CLOUD_FRESHNESS": 0.48,
        "CLOUD_COMPLEX_RESEARCH": 0.20,
    }
    high_ep_probs = {
        "LOCAL_TRANSFORM": 0.04,
        "LOCAL_SIMPLE_QA": 0.04,
        "CLOUD_FRESHNESS": 0.85,
        "CLOUD_COMPLEX_RESEARCH": 0.07,
    }

    with respx.mock(assert_all_called=True) as router:
        route = router.post("https://api.typesafe.ai/v1/decide").mock(
            side_effect=[
                httpx.Response(200, json=_sample_typed_response(probs=high_conf_probs, epistemic=0.05)),
                httpx.Response(200, json=_sample_typed_response(probs=borderline_probs, epistemic=0.10)),
                httpx.Response(200, json=_sample_typed_response(probs=high_ep_probs, epistemic=0.60)),
                httpx.Response(503, text="Service Unavailable"),
            ]
        )

        external_http = httpx.Client()
        try:
            with JevSystemOneClient(
                api_key="jev-test-secret",
                lane_policy=SelectiveLanePolicy(0.80, 0.60, 0.35),
                client=external_http,
            ) as client:
                assert isinstance(client, SystemOneModel)
                d_auto = client.decide("What is today's ECB interest rate?")
                d_cascade = client.decide("Compare local vs cloud routing trade-offs.")
                d_defer = client.decide("Ambiguous zero-keyword OOD prompt.")

                assert d_auto.predicted_class == "CLOUD_FRESHNESS"
                assert d_auto.predicted_binary_target == "CLOUD"
                assert math.isclose(d_auto.p_cloud, 0.95, abs_tol=1e-9)
                assert d_auto.lane == DecisionLane.ACT_AUTO
                assert d_auto.nouls["needs_live_web"].value is True
                assert math.isclose(sum(d_auto.scores["difficulty_level"].level_probabilities), 1.0, abs_tol=1e-9)

                # p_cloud = 0.68 -> between 0.60 and 0.80 -> CASCADE_VERIFY
                assert d_cascade.lane == DecisionLane.CASCADE_VERIFY
                # epistemic = 0.60 >= 0.35 -> DEFER_UNCERTAIN even with high p_cloud!
                assert d_defer.lane == DecisionLane.DEFER_UNCERTAIN

                with pytest.raises(SystemOneConnectorError, match="HTTP 503"):
                    client.decide("Trigger 503 error")

            # Verify externally injected httpx.Client was NOT closed by context manager
            assert not external_http.is_closed

            # Verify wire serialization on first request
            req = route.calls[0].request
            assert req.headers["authorization"] == "Bearer jev-test-secret"
            sent = json.loads(req.content.decode("utf-8"))
            assert sent["model"] == "jev-1"
            assert sent["input"] == "What is today's ECB interest rate?"
            assert sent["schema"]["name"] == "mobile_hybrid_routing_v1"
            assert tuple(sent["schema"]["choices"][0]["options"]) == CANONICAL_CLASSES
            assert sent["return_probabilities"] is True
        finally:
            external_http.close()


def test_cloudflare_clef_client_envelope_and_errors() -> None:
    probs = {
        "LOCAL_TRANSFORM": 0.91,
        "LOCAL_SIMPLE_QA": 0.05,
        "CLOUD_FRESHNESS": 0.02,
        "CLOUD_COMPLEX_RESEARCH": 0.02,
    }
    endpoint = "https://api.cloudflare.com/client/v4/accounts/acct_123/ai/run/@cf/cloudflare/clef-flash"

    with respx.mock(assert_all_called=True) as router:
        route = router.post(endpoint).mock(
            side_effect=[
                httpx.Response(
                    200,
                    json={"success": True, "errors": [], "result": _sample_typed_response(probs=probs)},
                ),
                httpx.Response(
                    200,
                    json={"success": False, "errors": [{"code": 1000, "message": "Invalid schema"}]},
                ),
            ]
        )
        with httpx.Client() as http_client:
            clef = CloudflareClefClient(
                api_token="cf-test-tok",
                account_id="acct_123",
                client=http_client,
            )
            dec = clef.decide("Summarize this paragraph into two bullets.")
            assert dec.model_id == "external_cloudflare_clef_flash"
            assert dec.predicted_class == "LOCAL_TRANSFORM"
            assert dec.predicted_binary_target == "LOCAL"
            assert dec.lane == DecisionLane.ACT_AUTO
            assert dec.nouls["is_local_transform"].value is True

            with pytest.raises(SystemOneConnectorError, match="success=false"):
                clef.decide("Trigger envelope failure")

            sent = json.loads(route.calls[0].request.content.decode("utf-8"))
            assert sent["schema"]["name"] == "mobile_hybrid_routing_v1"
            assert route.calls[0].request.headers["authorization"] == "Bearer cf-test-tok"


def test_microsoft_decision_client_openrouter_fallback_and_malformed_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MS_DECISION_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")

    probs = {
        "LOCAL_TRANSFORM": 0.05,
        "LOCAL_SIMPLE_QA": 0.08,
        "CLOUD_FRESHNESS": 0.12,
        "CLOUD_COMPLEX_RESEARCH": 0.75,
    }
    endpoint = "https://openrouter.ai/api/v1/decisions"

    with respx.mock(assert_all_called=True) as router:
        route = router.post(endpoint).mock(
            side_effect=[
                httpx.Response(
                    200,
                    json={"decision": _sample_typed_response(probs=probs, epistemic=0.12)},
                ),
                httpx.Response(200, json={"decision": {"choices": {}}}),
            ]
        )
        with httpx.Client() as http_client:
            ms_client = MicrosoftDecisionClient(client=http_client)
            decisions = ms_client.decide_batch(["Compare RISC-V vs ARM mobile NPU architectures."])
            assert len(decisions) == 1
            dec = decisions[0]
            assert dec.model_id == "external_microsoft_decision_1"
            assert dec.predicted_class == "CLOUD_COMPLEX_RESEARCH"
            assert math.isclose(dec.p_cloud, 0.87, abs_tol=1e-9)
            assert dec.lane == DecisionLane.ACT_AUTO

            with pytest.raises(SystemOneConnectorError, match="missing 'choices.intent_class.probabilities'"):
                ms_client.decide("Trigger malformed schema")

            sent = json.loads(route.calls[0].request.content.decode("utf-8"))
            assert sent["model"] == "microsoft/microsoft-decision-1.1"
            assert sent["calibrate"] is True
            assert len(sent["questions"]["nouls"]) == 3
            assert route.calls[0].request.headers["authorization"] == "Bearer or-test-key"


# ---------------------------------------------------------------------------
# 4. H6 Zero-Leakage AST, Mathematical Invariants & Artifact Reproducibility
# ---------------------------------------------------------------------------


def test_experiment_runner_h6_calibration_strict_zero_leakage_ast() -> None:
    source = EXPERIMENT_RUNNER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(EXPERIMENT_RUNNER_PATH))

    forbidden = ("benchmark_prompts", "ood_paraphrase_stress", "multiturn_sessions")
    protected_defs = {
        "RlcdNoulEpistemicGuardModel",
        "fit_h6_rlcd_noul_epistemic_guard",
        "build_wave2_hypotheses",
    }

    found_defs: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in protected_defs:
            found_defs.add(node.name)
            segment = ast.get_source_segment(source, node) or ""
            seg_lower = segment.lower()
            for tok in forbidden:
                assert tok not in seg_lower, (
                    f"Zero-leakage violation: {tok!r} referenced inside {node.name}"
                )
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    for tok in forbidden:
                        assert tok not in sub.value.lower(), (
                            f"Forbidden dataset literal {tok!r} inside {node.name}"
                        )
                elif isinstance(sub, ast.Name):
                    assert sub.id != "load_evaluation_benchmarks", (
                        f"{node.name} must never call load_evaluation_benchmarks"
                    )

    assert found_defs == protected_defs


def test_h6_invariants_preserve_h1_probabilities_and_epistemic_sensitivity(
    wave2_models: list[SystemOneModel],
) -> None:
    by_id = {m.model_id: m for m in wave2_models}
    h1 = by_id["H1_proper_scoring_rlcd"]
    h6 = by_id["H6_rlcd_noul_epistemic_guard"]

    train_records, val_records = load_train_val_split()
    for prompt in (val_records[0].prompt, val_records[50].prompt, "qxzwv plmnbv kjhfg zxcvbq"):
        d1 = h1.decide(prompt)
        d6 = h6.decide(prompt)
        assert math.isclose(d6.p_cloud, d1.p_cloud, abs_tol=1e-12)
        for p6, p1 in zip(d6.class_probabilities, d1.class_probabilities, strict=True):
            assert math.isclose(p6, p1, abs_tol=1e-12)
        assert d6.confidence <= d1.confidence + 1e-12

    dec_id = h6.decide(train_records[0].prompt)
    dec_oov = h6.decide("qxzwv plmnbv kjhfg zxcvbq")
    assert dec_oov.ood_distance > dec_id.ood_distance
    assert dec_oov.epistemic_uncertainty > dec_id.epistemic_uncertainty


def test_end_to_end_determinism_and_committed_artifact_reproducibility(tmp_path: Path) -> None:
    # 1. Verify all committed Wave 2 artifacts exist and are non-empty
    committed_metrics_path = DEFAULT_RESULTS_DIR / "discovery_metrics.json"
    committed_report_path = DEFAULT_RESULTS_DIR / "discovery_report.md"
    committed_svg_path = DEFAULT_RESULTS_DIR / "discovery_dashboard.svg"
    committed_png_path = DEFAULT_RESULTS_DIR / "discovery_dashboard.png"

    for p in (
        DEFAULT_LEDGER_PATH,
        committed_metrics_path,
        committed_report_path,
        committed_svg_path,
        committed_png_path,
    ):
        assert p.is_file(), f"Missing committed Wave 2 artifact: {p}"
        assert p.stat().st_size > 100, f"Artifact unexpectedly small: {p}"

    assert committed_svg_path.read_text(encoding="utf-8").lstrip().startswith("<?xml") or "<svg" in committed_svg_path.read_text(encoding="utf-8")[:500]
    assert committed_png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    committed_metrics = json.loads(committed_metrics_path.read_text(encoding="utf-8"))
    committed_ledger = load_ledger_entries(DEFAULT_LEDGER_PATH)
    assert len(committed_ledger) >= 1
    assert any(
        entry["experiment_fingerprint"] == committed_metrics["experiment_fingerprint"]
        for entry in committed_ledger
    )

    # 2. Re-run end-to-end into tmp_path and verify exact deterministic reproducibility
    tmp_ledger = tmp_path / "experiments.jsonl"
    tmp_results = tmp_path / "results"
    run1 = run_all_experiments(ledger_path=tmp_ledger, results_dir=tmp_results, append_ledger=False)
    assert len(load_ledger_entries(tmp_ledger)) == 1

    # Re-run default mode -> idempotent deduplication keeps 1 ledger row
    run2 = run_all_experiments(ledger_path=tmp_ledger, results_dir=tmp_results, append_ledger=False)
    assert len(load_ledger_entries(tmp_ledger)) == 1

    # Append mode -> adds second timestamped row without touching row 1
    run_all_experiments(ledger_path=tmp_ledger, results_dir=tmp_results, append_ledger=True)
    entries = load_ledger_entries(tmp_ledger)
    assert len(entries) == 2
    assert "recorded_at_utc" in entries[1]

    # Exact deterministic fingerprint & metric parity with committed discovery_metrics.json
    assert run1["experiment_fingerprint"] == run2["experiment_fingerprint"]
    assert run1["experiment_fingerprint"] == committed_metrics["experiment_fingerprint"]
    assert run1["h6_val_calibration"] == committed_metrics["h6_val_calibration"]

    for split_name in ("val_136", "held_out_150", "ood_60"):
        for mid in committed_metrics["model_order"]:
            live_m = run1["evaluations"][split_name][mid]
            comm_m = committed_metrics["evaluations"][split_name][mid]
            for key in (
                "binary_accuracy",
                "accuracy_4class",
                "binary_brier",
                "binary_nll",
                "aurc",
                "auroc_error_detection",
                "high_conf_error_rate_wrong",
            ):
                if live_m[key] is None:
                    assert comm_m[key] is None
                else:
                    assert math.isclose(float(live_m[key]), float(comm_m[key]), abs_tol=1e-12), (
                        f"Non-deterministic drift on {split_name}.{mid}.{key}"
                    )

    live_subq = run1["subquery_cogen_benchmark"]["strategies"]["subquery_split_cogen"]
    comm_subq = committed_metrics["subquery_cogen_benchmark"]["strategies"]["subquery_split_cogen"]
    assert live_subq["joint_pass_count"] == comm_subq["joint_pass_count"]
    assert live_subq["pii_leaks_count"] == comm_subq["pii_leaks_count"] == 0
    assert math.isclose(
        float(live_subq["outbound_token_reduction_pct_mixed"]),
        float(comm_subq["outbound_token_reduction_pct_mixed"]),
        abs_tol=1e-12,
    )
