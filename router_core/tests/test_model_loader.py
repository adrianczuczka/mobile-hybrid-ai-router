"""Tests for artifact loading, SHA-256 tamper detection, structural validation, and JSON Schemas."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

from router_core.engine import HybridRouterEngine
from router_core.model_loader import (
    MODEL_FILENAME,
    PII_RULES_FILENAME,
    POLICY_DEFAULTS_FILENAME,
    PRICING_FILENAME,
    load_pii_rules,
    load_policy_defaults,
    load_pricing,
    load_router_model,
    resolve_artifacts_dir,
    stamp_model_sha256_json,
    verify_model_sha256_text,
)
from router_core.types import (
    ArtifactValidationError,
    DeviceContext,
    ModelIntegrityError,
    PrivacyMode,
)

from .conftest import make_analytical_model, write_stamped_model_json


def test_all_four_json_schemas_are_valid_draft_2020_12(schemas_dir: Path) -> None:
    expected = (
        "device_context.schema.json",
        "router_model.schema.json",
        "routing_decision.schema.json",
        "research_api.schema.json",
    )
    for filename in expected:
        schema_path = schemas_dir / filename
        assert schema_path.is_file(), f"Missing schema: {schema_path}"
        schema_doc = json.loads(schema_path.read_text(encoding="utf-8"))
        assert schema_doc["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        jsonschema.Draft202012Validator.check_schema(schema_doc)


def test_default_artifacts_load_and_pass_json_schemas(schemas_dir: Path) -> None:
    artifacts_dir = resolve_artifacts_dir()
    model_path = artifacts_dir / MODEL_FILENAME
    model = load_router_model(model_path, verify_sha256=True)
    assert model.schema_version == "1.0.0"
    assert model.temperature > 0.0
    assert len(model.dense_features) == 18

    model_schema = json.loads((schemas_dir / "router_model.schema.json").read_text(encoding="utf-8"))
    model_doc = json.loads(model_path.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(model_schema).validate(model_doc)

    pii_rules = load_pii_rules(artifacts_dir / PII_RULES_FILENAME)
    assert len(pii_rules.rules) == 19
    assert {"credit_card", "credit_card_extended"}.issubset({r.id for r in pii_rules.rules})
    assert load_policy_defaults(artifacts_dir / POLICY_DEFAULTS_FILENAME).policy_id == "mobile-hybrid-policy-v1"
    assert load_pricing(artifacts_dir / PRICING_FILENAME).currency == "USD"


def test_serialized_dtos_validate_against_device_and_decision_schemas(
    real_engine: HybridRouterEngine,
    healthy_context: DeviceContext,
    schemas_dir: Path,
) -> None:
    dc_schema = json.loads((schemas_dir / "device_context.schema.json").read_text(encoding="utf-8"))
    rd_schema = json.loads((schemas_dir / "routing_decision.schema.json").read_text(encoding="utf-8"))
    dc_validator = jsonschema.Draft202012Validator(dc_schema)
    rd_validator = jsonschema.Draft202012Validator(rd_schema)

    dc_validator.validate(healthy_context.to_dict())
    roundtrip = DeviceContext.from_dict(healthy_context.to_dict())
    assert roundtrip.to_dict() == healthy_context.to_dict()

    prompts = [
        ("", PrivacyMode.STRICT_LOCAL),
        ("Summarize this short meeting recap in two bullets.", PrivacyMode.STRICT_LOCAL),
        ("Email me at alex@example.org about today's S&P 500 price.", PrivacyMode.STRICT_LOCAL),
        ("Email me at alex@example.org about today's S&P 500 price.", PrivacyMode.REDACT_THEN_CLOUD),
        ("Compare Cloud Spanner vs CockroachDB consistency with citations.", PrivacyMode.ALLOW_CLOUD),
    ]
    for prompt, mode in prompts:
        decision = real_engine.route(
            prompt,
            privacy_mode=mode,
            device_context=healthy_context,
            request_id="req-schema-test",
        )
        rd_validator.validate(decision.to_dict())


def test_tamper_detection_raises_model_integrity_error(tmp_path: Path) -> None:
    model = make_analytical_model()
    model_file, digest = write_stamped_model_json(tmp_path / "model.json", model)
    loaded = load_router_model(model_file, verify_sha256=True)
    assert loaded.artifact_sha256 == digest

    raw_lf_bytes = model_file.read_bytes()
    raw_lf_text = raw_lf_bytes.decode("utf-8")

    # 1-byte tamper in temperature must fail SHA-256 verification
    tampered = raw_lf_text.replace("1.5", "1.6", 1)
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_bytes(tampered.encode("utf-8"))
    with pytest.raises(ModelIntegrityError):
        load_router_model(tampered_path, verify_sha256=True)

    # BUG-1: CRLF, CR-only, and single-byte \r insertion MUST fail SHA-256 verification
    crlf_path = tmp_path / "crlf.json"
    crlf_path.write_bytes(raw_lf_bytes.replace(b"\n", b"\r\n"))
    with pytest.raises(ModelIntegrityError):
        load_router_model(crlf_path, verify_sha256=True)

    cr_path = tmp_path / "cr.json"
    cr_path.write_bytes(raw_lf_bytes.replace(b"\n", b"\r"))
    with pytest.raises(ModelIntegrityError):
        load_router_model(cr_path, verify_sha256=True)

    one_cr_path = tmp_path / "one_cr.json"
    one_cr_path.write_bytes(raw_lf_bytes.replace(b"\n", b"\r\n", 1))
    with pytest.raises(ModelIntegrityError):
        load_router_model(one_cr_path, verify_sha256=True)

    # Missing hash fails verification
    with pytest.raises(ModelIntegrityError):
        verify_model_sha256_text('{"artifact_sha256": ""}')

    # BUG-2: Duplicate, nested, non-top-level, and non-JSON spoofing attacks MUST fail
    import hashlib

    # Non-JSON payload with matching forged SHA
    non_json_template = 'NOT JSON AT ALL "artifact_sha256": "" PAYLOAD'
    forged_non_json_sha = hashlib.sha256(non_json_template.encode("utf-8")).hexdigest()
    non_json_forged = non_json_template.replace('""', f'"{forged_non_json_sha}"', 1)
    with pytest.raises(ModelIntegrityError):
        verify_model_sha256_text(non_json_forged)

    # Nested-only artifact_sha256 (missing top-level)
    nested_only_tmpl = '{"metadata": {"artifact_sha256": ""}}\n'
    nested_sha = hashlib.sha256(nested_only_tmpl.encode("utf-8")).hexdigest()
    with pytest.raises(ModelIntegrityError):
        verify_model_sha256_text(nested_only_tmpl.replace('""', f'"{nested_sha}"', 1))

    # Nested forged key before corrupted top-level key
    nested_before_tmpl = '{"metadata": {"artifact_sha256": ""}, "artifact_sha256": "TAMPERED"}\n'
    nested_before_sha = hashlib.sha256(nested_before_tmpl.encode("utf-8")).hexdigest()
    with pytest.raises(ModelIntegrityError):
        verify_model_sha256_text(nested_before_tmpl.replace('""', f'"{nested_before_sha}"', 1))

    # Duplicate top-level key
    dup_tmpl = '{"artifact_sha256": "", "artifact_sha256": "deadbeef"}\n'
    dup_sha = hashlib.sha256(dup_tmpl.encode("utf-8")).hexdigest()
    with pytest.raises(ModelIntegrityError):
        verify_model_sha256_text(dup_tmpl.replace('""', f'"{dup_sha}"', 1))

    # JSON array root with forged key
    arr_tmpl = '[{"artifact_sha256": ""}]\n'
    arr_sha = hashlib.sha256(arr_tmpl.encode("utf-8")).hexdigest()
    with pytest.raises(ModelIntegrityError):
        verify_model_sha256_text(arr_tmpl.replace('""', f'"{arr_sha}"', 1))


def test_structural_validation_rejects_bad_temperature_thresholds_and_dense_order(
    tmp_path: Path,
) -> None:
    model = make_analytical_model()
    model_file, _ = write_stamped_model_json(tmp_path / "base.json", model)
    base_doc = json.loads(model_file.read_text(encoding="utf-8"))

    # Bad temperature <= 0
    bad_temp = dict(base_doc, calibration={"temperature": 0.0})
    text, _ = stamp_model_sha256_json(bad_temp)
    p1 = tmp_path / "bad_temp.json"
    p1.write_text(text, encoding="utf-8")
    with pytest.raises(ArtifactValidationError):
        load_router_model(p1)

    # Bad thresholds tau_low > tau_high
    bad_thresh = dict(
        base_doc,
        thresholds={"tau_low": 0.70, "tau_high": 0.30, "default_binary_tau": 0.50},
    )
    text, _ = stamp_model_sha256_json(bad_thresh)
    p2 = tmp_path / "bad_thresh.json"
    p2.write_text(text, encoding="utf-8")
    with pytest.raises(ArtifactValidationError):
        load_router_model(p2)

    # Reordered dense features
    swapped_dense = list(base_doc["dense_features"])
    swapped_dense[0], swapped_dense[1] = swapped_dense[1], swapped_dense[0]
    bad_dense = dict(base_doc, dense_features=swapped_dense)
    text, _ = stamp_model_sha256_json(bad_dense)
    p3 = tmp_path / "bad_dense.json"
    p3.write_text(text, encoding="utf-8")
    with pytest.raises(ArtifactValidationError):
        load_router_model(p3)


def test_bug_r2_3_strict_rfc8259_duplicates_metadata_roundtrip_and_non_utf8(
    tmp_path: Path,
) -> None:
    import hashlib

    def _forge_sha(raw_with_empty_sha: str) -> str:
        digest = hashlib.sha256(raw_with_empty_sha.encode("utf-8")).hexdigest()
        return raw_with_empty_sha.replace('"artifact_sha256": ""', f'"artifact_sha256": "{digest}"', 1)

    model = make_analytical_model()
    base_path, base_digest = write_stamped_model_json(tmp_path / "base.json", model)
    base_raw = base_path.read_bytes().decode("utf-8")
    base_empty = base_raw.replace(
        f'"artifact_sha256": "{base_digest}"', '"artifact_sha256": ""', 1
    )

    # Case A1: Unicode-escaped duplicate top-level "\u0061rtifact_sha256" + "artifact_sha256"
    forged_u = _forge_sha(
        base_empty.replace("{\n", '{\n  "\\u0061rtifact_sha256": "EVIL_FIRST_KEY",\n', 1)
    )
    p_u = tmp_path / "dup_unicode_sha.json"
    p_u.write_bytes(forged_u.encode("utf-8"))
    with pytest.raises(ModelIntegrityError):
        verify_model_sha256_text(forged_u)
    with pytest.raises(ModelIntegrityError):
        load_router_model(p_u, verify_sha256=True)
    with pytest.raises(ArtifactValidationError):
        load_router_model(p_u, verify_sha256=False)

    # Case A2: Solo Unicode-escaped "\u0061rtifact_sha256"
    solo_u_empty = base_empty.replace('"artifact_sha256": ""', '"\\u0061rtifact_sha256": ""', 1)
    solo_u_sha = hashlib.sha256(solo_u_empty.encode("utf-8")).hexdigest()
    solo_u_forged = solo_u_empty.replace(
        '"\\u0061rtifact_sha256": ""', f'"\\u0061rtifact_sha256": "{solo_u_sha}"', 1
    )
    with pytest.raises(ModelIntegrityError):
        verify_model_sha256_text(solo_u_forged)

    # Case B: Duplicate "calibration" top-level key
    forged_cal = _forge_sha(
        base_empty.replace(
            '"calibration": {',
            '"calibration": {"temperature": 999.0},\n  "calibration": {',
            1,
        )
    )
    p_cal = tmp_path / "dup_cal.json"
    p_cal.write_bytes(forged_cal.encode("utf-8"))
    with pytest.raises(ModelIntegrityError):
        verify_model_sha256_text(forged_cal)
    with pytest.raises(ModelIntegrityError):
        load_router_model(p_cal, verify_sha256=True)
    with pytest.raises(ArtifactValidationError):
        load_router_model(p_cal, verify_sha256=False)

    # Case C: Non-RFC-8259 NaN, Infinity, -Infinity in metadata
    for tok in ("NaN", "Infinity", "-Infinity"):
        idx = base_empty.rfind("}")
        assert idx > 0
        with_meta_empty = (
            base_empty[:idx].rstrip()
            + f',\n  "metadata": {{\n    "selected_C": {tok}\n  }}\n}}\n'
        )
        forged_tok = _forge_sha(with_meta_empty)
        p_tok = tmp_path / f"bad_{tok.lower().replace('-', 'neg_')}.json"
        p_tok.write_bytes(forged_tok.encode("utf-8"))
        with pytest.raises(ModelIntegrityError):
            verify_model_sha256_text(forged_tok)
        with pytest.raises(ModelIntegrityError):
            load_router_model(p_tok, verify_sha256=True)
        with pytest.raises(ArtifactValidationError):
            load_router_model(p_tok, verify_sha256=False)

    base_doc = json.loads(base_raw)
    for bad_float in (float("nan"), float("inf"), float("-inf")):
        bad_doc = dict(base_doc, metadata={"selected_C": bad_float})
        with pytest.raises(ArtifactValidationError):
            stamp_model_sha256_json(bad_doc)

    # Case D: stamp -> verify -> load round-trip with "artifact_sha256" in metadata string VALUES
    meta_val_doc = dict(
        base_doc,
        metadata={
            "field_name": "artifact_sha256",
            "note": 'references "artifact_sha256" field',
            "example": '"artifact_sha256": ""',
        },
    )
    stamped_text, digest = stamp_model_sha256_json(meta_val_doc)
    assert verify_model_sha256_text(stamped_text) == digest
    p_meta = tmp_path / "meta_val.json"
    p_meta.write_bytes(stamped_text.encode("utf-8"))
    loaded_meta = load_router_model(p_meta, verify_sha256=True)
    assert loaded_meta.artifact_sha256 == digest
    assert loaded_meta.metadata["field_name"] == "artifact_sha256"

    # Nested object KEY named "artifact_sha256" MUST still be rejected by both stamp & verify
    nested_key_doc = dict(base_doc, metadata={"artifact_sha256": "foo"})
    with pytest.raises(ArtifactValidationError):
        stamp_model_sha256_json(nested_key_doc)

    # Case E: Invalid raw non-UTF-8 bytes wrap cleanly into ModelIntegrityError / ArtifactValidationError
    p_bad_utf8 = tmp_path / "bad_utf8.json"
    p_bad_utf8.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(ModelIntegrityError):
        load_router_model(p_bad_utf8, verify_sha256=True)
    with pytest.raises(ArtifactValidationError):
        load_router_model(p_bad_utf8, verify_sha256=False)
    with pytest.raises(ArtifactValidationError):
        load_pii_rules(p_bad_utf8)
    with pytest.raises(ArtifactValidationError):
        load_policy_defaults(p_bad_utf8)
    with pytest.raises(ArtifactValidationError):
        load_pricing(p_bad_utf8)

    # Other 3 loaders also enforce strict RFC-8259 JSON (no duplicate keys or NaN)
    p_dup = tmp_path / "dup.json"
    p_dup.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
    for loader in (load_pii_rules, load_policy_defaults, load_pricing):
        with pytest.raises(ArtifactValidationError):
            loader(p_dup)


def test_c1_r4_02_deeply_nested_json_arrays_never_raise_recursion_error(
    tmp_path: Path,
) -> None:
    """C1-R4-02: Depth-1200/2000 nested JSON arrays must raise domain errors, never RecursionError."""
    import hashlib

    for depth in (1200, 2000):
        # 1. Depth-N nested empty JSON array with mismatched SHA -> ModelIntegrityError (never RecursionError)
        nested_payload = (
            '{"artifact_sha256":"' + ("0" * 64) + '","a":' + ("[" * depth) + ("]" * depth) + "}"
        )
        with pytest.raises(ModelIntegrityError):
            verify_model_sha256_text(nested_payload)

        nested_file = tmp_path / f"nested_{depth}.json"
        nested_file.write_bytes(nested_payload.encode("utf-8"))
        with pytest.raises(ModelIntegrityError):
            load_router_model(nested_file, verify_sha256=True)

        # 2. Depth-N nested JSON array hiding an "artifact_sha256" key at the bottom (both raw & forged SHA)
        hidden_key_mismatched = (
            '{"artifact_sha256":"'
            + ("0" * 64)
            + '","a":'
            + ("[" * depth)
            + '{"artifact_sha256":"x"}'
            + ("]" * depth)
            + "}"
        )
        with pytest.raises(ModelIntegrityError, match="Nested 'artifact_sha256'"):
            verify_model_sha256_text(hidden_key_mismatched)

        hidden_key_empty = (
            '{"artifact_sha256":"","a":'
            + ("[" * depth)
            + '{"artifact_sha256":"x"}'
            + ("]" * depth)
            + "}"
        )
        forged_digest = hashlib.sha256(hidden_key_empty.encode("utf-8")).hexdigest()
        hidden_key_forged = hidden_key_empty.replace(
            '"artifact_sha256":""', f'"artifact_sha256":"{forged_digest}"', 1
        )
        with pytest.raises(ModelIntegrityError, match="Nested 'artifact_sha256'"):
            verify_model_sha256_text(hidden_key_forged)

        hidden_file = tmp_path / f"nested_hidden_key_{depth}.json"
        hidden_file.write_bytes(hidden_key_forged.encode("utf-8"))
        with pytest.raises(ModelIntegrityError, match="Nested 'artifact_sha256'"):
            load_router_model(hidden_file, verify_sha256=True)

    # 3. stamp_model_sha256_json on depth-1200 nested Python list -> ArtifactValidationError (never RecursionError)
    nested_list_1200: list[object] = []
    cursor = nested_list_1200
    for _ in range(1199):
        nxt: list[object] = []
        cursor.append(nxt)
        cursor = nxt
    with pytest.raises(ArtifactValidationError):
        stamp_model_sha256_json({"a": nested_list_1200})

    # 4. stamp_model_sha256_json with hidden "artifact_sha256" key at depth 1200 -> ArtifactValidationError
    nested_key_list_1200: list[object] = []
    cursor = nested_key_list_1200
    for _ in range(1199):
        nxt = []
        cursor.append(nxt)
        cursor = nxt
    cursor.append({"artifact_sha256": "x"})
    with pytest.raises(ArtifactValidationError, match="Nested 'artifact_sha256'"):
        stamp_model_sha256_json({"a": nested_key_list_1200})

    # 5. Self-referential cyclic list terminates cleanly and raises ArtifactValidationError
    cyclic_list: list[object] = []
    cyclic_list.append(cyclic_list)
    with pytest.raises(ArtifactValidationError):
        stamp_model_sha256_json({"a": cyclic_list})
