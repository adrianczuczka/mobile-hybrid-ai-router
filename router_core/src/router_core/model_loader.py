"""Artifact discovery, zero-float-drift SHA-256 verification, and structural loaders.

All 4 shared JSON artifacts in ``shared/router_model/`` are parsed and validated
using Python 3.12 stdlib only. ``artifact_sha256`` verification operates directly
on the raw UTF-8 text bytes with the top-level 64-hex digest cleared to ``""``
so Python and Kotlin/JVM never suffer float or Unicode re-serialization drift.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from router_core.features import DENSE_FEATURE_NAMES
from router_core.types import (
    INTENT_CLASS_ORDER,
    ArtifactValidationError,
    CascadeConfig,
    CascadeWeights,
    DenseFeatureSpec,
    FallbackCloudRates,
    LlmModelPricing,
    ModelIntegrityError,
    ModelThresholds,
    PiiCategory,
    PiiRiskTier,
    PiiRulesArtifact,
    PiiRuleSpec,
    PolicyDefaultsArtifact,
    PolicyThresholds,
    PreflightAssumptions,
    PricingArtifact,
    PrivacyConfig,
    PrivacyMode,
    RouterModelArtifact,
    SearchProviderPricing,
    StreamingCascadeConfig,
    TfidfTermSpec,
    ThermalStatus,
    UtilityPolicyConfig,
    UtilityPreset,
    UtilityPresetWeights,
)

ARTIFACTS_DIR_ENV = "ROUTER_ARTIFACTS_DIR"
MODEL_FILENAME = "router_model_v1.json"
PII_RULES_FILENAME = "pii_rules_v1.json"
POLICY_DEFAULTS_FILENAME = "policy_defaults_v1.json"
PRICING_FILENAME = "pricing_v1.json"

_SHA_FIELD_RE = re.compile(r'("artifact_sha256"[ \t\r\n]*:[ \t\r\n]*")([0-9a-f]{64})(")')
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_VALID_VALIDATORS = frozenset(
    {None, "luhn", "iban_mod97", "aba_mod10", "ssn_ssa_valid", "ipv4_valid", "ipv6_valid", "phone_valid"}
)


def _loads_strict_json(raw_text: str, *, error_cls: type[Exception]) -> Any:
    """Parse strict RFC-8259 JSON, rejecting NaN/Infinity constants and duplicate object keys."""

    def _reject_constant(constant: str) -> Any:
        raise error_cls(f"Non-RFC-8259 JSON constant not allowed: {constant!r}")

    def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, value in pairs:
            if key in obj:
                raise error_cls(f"Duplicate JSON object key not allowed: {key!r}")
            obj[key] = value
        return obj

    try:
        return json.loads(
            raw_text,
            parse_constant=_reject_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except error_cls:
        raise
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise error_cls(f"Invalid strict RFC-8259 JSON: {exc}") from exc


def _read_utf8_raw(file_path: Path, *, error_cls: type[Exception]) -> str:
    """Read raw file bytes as strict UTF-8 without newline translation."""
    try:
        return file_path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise error_cls(f"Artifact file {file_path} is not valid UTF-8: {exc}") from exc


def _has_nested_key(obj: Any, target_key: str) -> bool:
    """Return True if ``target_key`` appears as an object key anywhere below root level."""
    stack: list[tuple[Any, bool]] = [(obj, True)]
    seen_non_root_ids: set[int] = set()
    while stack:
        current, is_root = stack.pop()
        if isinstance(current, Mapping):
            if not is_root:
                obj_id = id(current)
                if obj_id in seen_non_root_ids:
                    continue
                seen_non_root_ids.add(obj_id)
            for k, v in current.items():
                if not is_root and k == target_key:
                    return True
                stack.append((v, False))
        elif isinstance(current, (list, tuple)):
            if not is_root:
                obj_id = id(current)
                if obj_id in seen_non_root_ids:
                    continue
                seen_non_root_ids.add(obj_id)
            for item in current:
                stack.append((item, False))
    return False


def _preceding_non_ws_char(text: str, pos: int) -> str:
    """Return the closest character before ``pos`` skipping RFC-8259 whitespace, or ``""``."""
    i = pos - 1
    while i >= 0 and text[i] in (" ", "\t", "\r", "\n"):
        i -= 1
    return text[i] if i >= 0 else ""


def resolve_artifacts_dir(artifacts_dir: Path | str | None = None) -> Path:
    """Resolve ``shared/router_model`` via arg -> env var -> parent walk."""
    if artifacts_dir is not None:
        resolved = Path(artifacts_dir).expanduser().resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"Artifacts directory does not exist: {resolved}")
        return resolved

    env_val = os.environ.get(ARTIFACTS_DIR_ENV)
    if env_val:
        resolved = Path(env_val).expanduser().resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(
                f"{ARTIFACTS_DIR_ENV} points to a non-existent directory: {resolved}"
            )
        return resolved

    current = Path(__file__).resolve()
    for parent in current.parents:
        candidate = parent / "shared" / "router_model"
        if candidate.is_dir() and (
            (candidate / MODEL_FILENAME).is_file()
            or (candidate / POLICY_DEFAULTS_FILENAME).is_file()
        ):
            return candidate

    raise FileNotFoundError(
        "Could not locate shared/router_model directory. Set ROUTER_ARTIFACTS_DIR or pass artifacts_dir."
    )


def stamp_model_sha256_json(payload: Mapping[str, Any]) -> tuple[str, str]:
    """Serialize model dict as strict RFC-8259 JSON with canonical raw-UTF-8 ``artifact_sha256``.

    Returns ``(final_json_text, sha256_hex_digest)``.
    """
    copy_payload = dict(payload)
    copy_payload["artifact_sha256"] = ""
    if _has_nested_key(copy_payload, "artifact_sha256"):
        raise ArtifactValidationError(
            "Nested 'artifact_sha256' object key is not allowed in router model artifact."
        )
    try:
        raw_empty = (
            json.dumps(
                copy_payload,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )
    except (TypeError, ValueError, RecursionError) as exc:
        raise ArtifactValidationError(
            f"Router model payload cannot be serialized as strict RFC-8259 JSON: {exc}"
        ) from exc
    # With indent=2, top-level keys ALWAYS begin with '\n  "', whereas nested keys have >=4
    # spaces and string values escape newlines as '\\n', guaranteeing a unique top-level hit.
    sentinel = '\n  "artifact_sha256": ""'
    if raw_empty.count(sentinel) != 1:
        raise ArtifactValidationError(
            "Expected exactly one top-level artifact_sha256 placeholder during serialization."
        )
    digest = hashlib.sha256(raw_empty.encode("utf-8")).hexdigest()
    final_text = raw_empty.replace(sentinel, f'\n  "artifact_sha256": "{digest}"', 1)
    return final_text, digest


def _verify_model_sha256_and_parse(raw_text: str) -> tuple[str, dict[str, Any]]:
    """Verify strict RFC-8259 JSON + raw-UTF-8 ``artifact_sha256`` in a single parse."""
    parsed = _loads_strict_json(raw_text, error_cls=ModelIntegrityError)
    if not isinstance(parsed, dict):
        raise ModelIntegrityError("Router model JSON root must be an object.")
    if _has_nested_key(parsed, "artifact_sha256"):
        raise ModelIntegrityError(
            "Nested 'artifact_sha256' object key is not allowed in router model artifact."
        )
    top_sha = parsed.get("artifact_sha256")
    if not isinstance(top_sha, str) or not _HEX64_RE.match(top_sha):
        raise ModelIntegrityError(
            "Missing or malformed 64-hex top-level 'artifact_sha256' field in router model artifact."
        )
    # In valid RFC-8259 JSON, an unescaped object key must be preceded (modulo [ \t\r\n])
    # by '{' or ','. Quotes inside JSON string literals are always preceded by '\'.
    matches = [
        m
        for m in _SHA_FIELD_RE.finditer(raw_text)
        if _preceding_non_ws_char(raw_text, m.start()) in ("{", ",")
    ]
    if len(matches) != 1:
        raise ModelIntegrityError(
            "Expected exactly one top-level 64-hex 'artifact_sha256' field in router model artifact."
        )
    match = matches[0]
    recorded_sha = match.group(2)
    if recorded_sha != top_sha:
        raise ModelIntegrityError(
            "Top-level JSON 'artifact_sha256' field does not match verified raw digest token."
        )
    canonical_text = raw_text[: match.start(2)] + raw_text[match.end(2) :]
    actual_sha = hashlib.sha256(canonical_text.encode("utf-8")).hexdigest()
    if not hmac.compare_digest(actual_sha, recorded_sha):
        raise ModelIntegrityError(
            f"Router model SHA-256 mismatch: expected {recorded_sha}, computed {actual_sha}."
        )
    return recorded_sha, parsed


def verify_model_sha256_text(raw_text: str) -> str:
    """Verify raw-UTF-8 ``artifact_sha256`` directly on strict RFC-8259 file text.

    Raises ``ModelIntegrityError`` if the hash is missing, duplicated,
    non-top-level, invalid/non-RFC-8259 JSON, or does not match the raw UTF-8 digest.
    """
    verified_sha, _ = _verify_model_sha256_and_parse(raw_text)
    return verified_sha


def _require_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ArtifactValidationError(f"Expected numeric value for '{name}', got {type(val).__name__}.")
    f = float(val)
    if not math.isfinite(f):
        raise ArtifactValidationError(f"Expected finite float for '{name}', got {val!r}.")
    return f


def _require_four_weights(raw: Any, name: str) -> tuple[float, float, float, float]:
    if not isinstance(raw, list) or len(raw) != 4:
        raise ArtifactValidationError(f"Expected 4 weights for '{name}'.")
    w = tuple(_require_finite_float(x, f"{name}[{i}]") for i, x in enumerate(raw))
    return (w[0], w[1], w[2], w[3])


def load_router_model(path: Path | str, *, verify_sha256: bool = True) -> RouterModelArtifact:
    """Load, verify SHA-256 integrity, and structurally validate ``router_model_v1.json``."""
    file_path = Path(path)
    raw_text = _read_utf8_raw(
        file_path,
        error_cls=ModelIntegrityError if verify_sha256 else ArtifactValidationError,
    )
    if verify_sha256:
        verified_sha, doc = _verify_model_sha256_and_parse(raw_text)
    else:
        verified_sha = ""
        raw_doc = _loads_strict_json(raw_text, error_cls=ArtifactValidationError)
        if not isinstance(raw_doc, dict):
            raise ArtifactValidationError("Router model JSON root must be an object.")
        doc = raw_doc

    schema_version = str(doc.get("schema_version", ""))
    if schema_version != "1.0.0":
        raise ArtifactValidationError(f"Unsupported router model schema_version: {schema_version!r}")

    model_id = str(doc.get("model_id", ""))
    if not model_id:
        raise ArtifactValidationError("model_id must be non-empty.")

    architecture = str(doc.get("architecture", ""))
    if architecture != "tfidf_dense_multinomial_logreg":
        raise ArtifactValidationError(f"Unsupported architecture: {architecture!r}")

    trained_at_utc = str(doc.get("trained_at_utc", ""))
    if not trained_at_utc:
        raise ArtifactValidationError("trained_at_utc must be non-empty.")

    train_dataset_sha256 = str(doc.get("train_dataset_sha256", ""))
    if not _HEX64_RE.match(train_dataset_sha256):
        raise ArtifactValidationError("train_dataset_sha256 must be a 64-char lowercase hex string.")

    artifact_sha256 = str(doc.get("artifact_sha256", ""))
    if verify_sha256 and artifact_sha256 != verified_sha:
        raise ModelIntegrityError("Parsed artifact_sha256 disagrees with verified raw digest.")

    expected_classes = [c.value for c in INTENT_CLASS_ORDER]
    classes = doc.get("classes")
    if classes != expected_classes:
        raise ArtifactValidationError(f"classes must equal {expected_classes}, got {classes!r}")

    calibration = doc.get("calibration")
    if not isinstance(calibration, dict):
        raise ArtifactValidationError("calibration must be an object.")
    temperature = _require_finite_float(calibration.get("temperature"), "calibration.temperature")
    if temperature <= 0.0:
        raise ArtifactValidationError(f"calibration.temperature must be > 0, got {temperature}")

    raw_thresholds = doc.get("thresholds")
    if not isinstance(raw_thresholds, dict):
        raise ArtifactValidationError("thresholds must be an object.")
    tau_low = _require_finite_float(raw_thresholds.get("tau_low"), "thresholds.tau_low")
    tau_high = _require_finite_float(raw_thresholds.get("tau_high"), "thresholds.tau_high")
    default_binary_tau = _require_finite_float(
        raw_thresholds.get("default_binary_tau"), "thresholds.default_binary_tau"
    )
    if not (0.0 <= tau_low <= default_binary_tau <= tau_high <= 1.0):
        raise ArtifactValidationError(
            f"Thresholds must satisfy 0 <= tau_low <= default_binary_tau <= tau_high <= 1, "
            f"got ({tau_low}, {default_binary_tau}, {tau_high})"
        )
    thresholds = ModelThresholds(
        tau_low=tau_low, tau_high=tau_high, default_binary_tau=default_binary_tau
    )

    text_preprocessing = doc.get("text_preprocessing")
    if not isinstance(text_preprocessing, dict):
        raise ArtifactValidationError("text_preprocessing must be an object.")
    if text_preprocessing.get("char_mode") != "char_wb_per_whitespace_token_codepoints":
        raise ArtifactValidationError(
            f"Unsupported char_mode: {text_preprocessing.get('char_mode')!r}"
        )

    raw_cues = doc.get("cue_lists")
    if not isinstance(raw_cues, dict):
        raise ArtifactValidationError("cue_lists must be an object.")
    required_cue_keys = (
        "temporal_recency",
        "comparative_research",
        "citation_web",
        "local_transform_prefix",
    )
    cue_lists: dict[str, tuple[str, ...]] = {}
    for key in required_cue_keys:
        vals = raw_cues.get(key)
        if not isinstance(vals, list) or not vals or not all(isinstance(v, str) and v for v in vals):
            raise ArtifactValidationError(f"cue_lists.{key} must be a non-empty list of strings.")
        cue_lists[key] = tuple(vals)

    raw_vocab = doc.get("tfidf_vocab")
    if not isinstance(raw_vocab, dict) or not raw_vocab:
        raise ArtifactValidationError("tfidf_vocab must be a non-empty object.")
    tfidf_vocab: dict[str, TfidfTermSpec] = {}
    seen_indices: set[int] = set()
    for term, spec in raw_vocab.items():
        if not isinstance(term, str) or not (term.startswith("w:") or term.startswith("c:")):
            raise ArtifactValidationError(f"Invalid tfidf_vocab key: {term!r}")
        if not isinstance(spec, dict):
            raise ArtifactValidationError(f"Invalid tfidf_vocab entry for {term!r}")
        idx = spec.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
            raise ArtifactValidationError(f"Invalid index for tfidf_vocab[{term!r}]: {idx!r}")
        if idx in seen_indices:
            raise ArtifactValidationError(f"Duplicate tfidf_vocab index {idx} on {term!r}")
        seen_indices.add(idx)
        idf = _require_finite_float(spec.get("idf"), f"tfidf_vocab[{term!r}].idf")
        if idf <= 0.0:
            raise ArtifactValidationError(f"idf must be > 0 for {term!r}, got {idf}")
        weights = _require_four_weights(spec.get("weights"), f"tfidf_vocab[{term!r}].weights")
        tfidf_vocab[term] = TfidfTermSpec(index=idx, idf=idf, weights=weights)

    raw_dense = doc.get("dense_features")
    if not isinstance(raw_dense, list) or len(raw_dense) != len(DENSE_FEATURE_NAMES):
        raise ArtifactValidationError(
            f"dense_features must have exact length {len(DENSE_FEATURE_NAMES)}."
        )
    dense_specs: list[DenseFeatureSpec] = []
    for i, (expected_name, item) in enumerate(zip(DENSE_FEATURE_NAMES, raw_dense, strict=True)):
        if not isinstance(item, dict):
            raise ArtifactValidationError(f"dense_features[{i}] must be an object.")
        name = str(item.get("name", ""))
        if name != expected_name:
            raise ArtifactValidationError(
                f"dense_features[{i}].name must be {expected_name!r}, got {name!r}"
            )
        mean = _require_finite_float(item.get("mean"), f"dense_features[{i}].mean")
        std = _require_finite_float(item.get("std"), f"dense_features[{i}].std")
        if std <= 0.0:
            raise ArtifactValidationError(f"dense_features[{i}].std must be > 0, got {std}")
        weights = _require_four_weights(item.get("weights"), f"dense_features[{i}].weights")
        dense_specs.append(DenseFeatureSpec(name=name, mean=mean, std=std, weights=weights))

    intercepts = _require_four_weights(doc.get("intercepts"), "intercepts")
    metadata = doc.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ArtifactValidationError("metadata must be an object if provided.")

    return RouterModelArtifact(
        schema_version=schema_version,
        model_id=model_id,
        architecture=architecture,
        trained_at_utc=trained_at_utc,
        train_dataset_sha256=train_dataset_sha256,
        artifact_sha256=artifact_sha256,
        classes=(
            expected_classes[0],
            expected_classes[1],
            expected_classes[2],
            expected_classes[3],
        ),
        temperature=temperature,
        thresholds=thresholds,
        text_preprocessing=text_preprocessing,
        cue_lists=cue_lists,
        tfidf_vocab=tfidf_vocab,
        dense_features=tuple(dense_specs),
        intercepts=intercepts,
        metadata=metadata,
    )


def load_pii_rules(path: Path | str) -> PiiRulesArtifact:
    """Load and structurally validate ``pii_rules_v1.json``."""
    file_path = Path(path)
    raw_text = _read_utf8_raw(file_path, error_cls=ArtifactValidationError)
    doc = _loads_strict_json(raw_text, error_cls=ArtifactValidationError)
    if not isinstance(doc, dict):
        raise ArtifactValidationError("pii_rules_v1.json root must be an object.")

    engine_flags = doc.get("engine_flags", {})
    ascii_only = bool(engine_flags.get("ascii_only", True))
    validator_cfg = doc.get("validator_config", {})
    iban_lengths_raw = validator_cfg.get("iban_country_lengths", {})
    if not isinstance(iban_lengths_raw, dict) or not iban_lengths_raw:
        raise ArtifactValidationError("validator_config.iban_country_lengths must be non-empty.")
    iban_lengths = {str(k).upper(): int(v) for k, v in iban_lengths_raw.items()}

    raw_rules = doc.get("rules")
    if not isinstance(raw_rules, list) or not raw_rules:
        raise ArtifactValidationError("pii_rules_v1.json 'rules' must be a non-empty list.")

    rules: list[PiiRuleSpec] = []
    seen_ids: set[str] = set()
    for entry in raw_rules:
        rule_id = str(entry["id"])
        if rule_id in seen_ids:
            raise ArtifactValidationError(f"Duplicate PII rule id: {rule_id!r}")
        seen_ids.add(rule_id)
        category = PiiCategory(str(entry["category"]))
        risk_tier = PiiRiskTier(str(entry["risk_tier"]))
        priority = int(entry["priority"])
        pattern = str(entry["pattern"])
        ignore_case = bool(entry.get("ignore_case", False))
        match_group = int(entry.get("match_group", 0))
        validator = entry.get("validator")
        if validator not in _VALID_VALIDATORS:
            raise ArtifactValidationError(f"Unknown PII validator {validator!r} on rule {rule_id!r}")
        flags = (re.ASCII if ascii_only else 0) | (re.IGNORECASE if ignore_case else 0)
        try:
            compiled = re.compile(pattern, flags)
        except re.error as exc:
            raise ArtifactValidationError(f"Invalid regex in PII rule {rule_id!r}: {exc}") from exc
        if match_group < 0 or match_group > compiled.groups:
            raise ArtifactValidationError(
                f"match_group={match_group} out of bounds for rule {rule_id!r} (groups={compiled.groups})"
            )
        rules.append(
            PiiRuleSpec(
                id=rule_id,
                category=category,
                risk_tier=risk_tier,
                priority=priority,
                pattern=pattern,
                ignore_case=ignore_case,
                match_group=match_group,
                validator=None if validator is None else str(validator),
            )
        )

    return PiiRulesArtifact(
        schema_version=str(doc["schema_version"]),
        rules_version=str(doc["rules_version"]),
        ascii_only=ascii_only,
        placeholder_template=str(doc["placeholder_template"]),
        overlap_policy=str(doc["overlap_policy"]),
        iban_country_lengths=iban_lengths,
        rules=tuple(rules),
    )


def load_policy_defaults(path: Path | str) -> PolicyDefaultsArtifact:
    """Load and structurally validate ``policy_defaults_v1.json``."""
    file_path = Path(path)
    raw_text = _read_utf8_raw(file_path, error_cls=ArtifactValidationError)
    doc = _loads_strict_json(raw_text, error_cls=ArtifactValidationError)
    if not isinstance(doc, dict):
        raise ArtifactValidationError("policy_defaults_v1.json root must be an object.")

    t = doc["thresholds"]
    chars_per_token = _require_finite_float(
        t["chars_per_token_estimate"], "chars_per_token_estimate"
    )
    if chars_per_token <= 0.0:
        raise ArtifactValidationError(
            f"chars_per_token_estimate must be > 0, got {chars_per_token}"
        )
    thresholds = PolicyThresholds(
        min_free_ram_mb=int(t["min_free_ram_mb"]),
        min_free_ram_before_load_mb=int(t["min_free_ram_before_load_mb"]),
        low_battery_pct=int(t["low_battery_pct"]),
        low_battery_p_cloud=_require_finite_float(t["low_battery_p_cloud"], "low_battery_p_cloud"),
        low_battery_token_threshold=int(t["low_battery_token_threshold"]),
        thermal_moderate_p_cloud=_require_finite_float(
            t["thermal_moderate_p_cloud"], "thermal_moderate_p_cloud"
        ),
        thermal_severe_min_status=ThermalStatus(str(t["thermal_severe_min_status"])),
        thermal_headroom_light=_require_finite_float(
            t["thermal_headroom_light"], "thermal_headroom_light"
        ),
        thermal_headroom_moderate=_require_finite_float(
            t["thermal_headroom_moderate"], "thermal_headroom_moderate"
        ),
        thermal_headroom_severe=_require_finite_float(
            t["thermal_headroom_severe"], "thermal_headroom_severe"
        ),
        max_local_input_tokens=int(t["max_local_input_tokens"]),
        chars_per_token_estimate=chars_per_token,
        poor_network_max_kbps=int(t["poor_network_max_kbps"]),
        poor_network_freshness_override=_require_finite_float(
            t["poor_network_freshness_override"], "poor_network_freshness_override"
        ),
        poor_network_threshold_boost=_require_finite_float(
            t["poor_network_threshold_boost"], "poor_network_threshold_boost"
        ),
        max_effective_threshold=_require_finite_float(
            t["max_effective_threshold"], "max_effective_threshold"
        ),
    )

    p = doc["privacy"]
    privacy = PrivacyConfig(
        default_mode=PrivacyMode(str(p["default_mode"])),
        pin_on_high_risk_only=bool(p["pin_on_high_risk_only"]),
    )

    c = doc["cascade"]
    w = c["weights"]
    weights = CascadeWeights(
        refusal_staleness_cue=_require_finite_float(w["refusal_staleness_cue"], "refusal_staleness_cue"),
        repetition_or_low_diversity=_require_finite_float(
            w["repetition_or_low_diversity"], "repetition_or_low_diversity"
        ),
        degenerate_short_output=_require_finite_float(
            w["degenerate_short_output"], "degenerate_short_output"
        ),
        low_mean_logprob=_require_finite_float(w["low_mean_logprob"], "low_mean_logprob"),
    )

    patterns = tuple(str(pat) for pat in c["refusal_staleness_patterns"])
    for pat in patterns:
        try:
            re.compile(pat, re.ASCII | re.IGNORECASE)
        except re.error as exc:
            raise ArtifactValidationError(
                f"Invalid cascade refusal_staleness_pattern {pat!r}: {exc}"
            ) from exc

    cascade = CascadeConfig(
        enabled_by_default=bool(c["enabled_by_default"]),
        max_cascade_hops=int(c["max_cascade_hops"]),
        escalate_threshold=_require_finite_float(c["escalate_threshold"], "escalate_threshold"),
        weights=weights,
        repetition_ngram_size=int(c["repetition_ngram_size"]),
        repetition_min_repeats=int(c["repetition_min_repeats"]),
        low_diversity_min_tokens=int(c["low_diversity_min_tokens"]),
        low_diversity_max_unique_ratio=_require_finite_float(
            c["low_diversity_max_unique_ratio"], "low_diversity_max_unique_ratio"
        ),
        min_non_classification_chars=int(c["min_non_classification_chars"]),
        min_mean_token_logprob=_require_finite_float(
            c["min_mean_token_logprob"], "min_mean_token_logprob"
        ),
        classification_prompt_prefixes=tuple(str(x) for x in c["classification_prompt_prefixes"]),
        refusal_staleness_patterns=patterns,
        classification_prompt_phrases=tuple(
            str(x) for x in c.get("classification_prompt_phrases", ())
        ),
    )

    utility_policy = _parse_optional_utility_policy(doc.get("utility_policy"))
    streaming_cascade = _parse_optional_streaming_cascade(doc.get("streaming_cascade"))

    return PolicyDefaultsArtifact(
        schema_version=str(doc["schema_version"]),
        policy_id=str(doc["policy_id"]),
        thresholds=thresholds,
        privacy=privacy,
        cascade=cascade,
        utility_policy=utility_policy,
        streaming_cascade=streaming_cascade,
    )


def _require_prob_vec4(raw: Any, field_name: str) -> tuple[float, float, float, float]:
    if not isinstance(raw, list) or len(raw) != 4:
        raise ArtifactValidationError(f"{field_name} must be a 4-element numeric list.")
    vals = tuple(_require_finite_float(x, f"{field_name}[{i}]") for i, x in enumerate(raw))
    for i, v in enumerate(vals):
        if not (0.0 <= v <= 1.0):
            raise ArtifactValidationError(f"{field_name}[{i}] must be in [0.0, 1.0], got {v}")
    return (vals[0], vals[1], vals[2], vals[3])


def _require_non_neg_float(raw: Any, field_name: str) -> float:
    val = _require_finite_float(raw, field_name)
    if val < 0.0:
        raise ArtifactValidationError(f"{field_name} must be >= 0.0, got {val}")
    return val


def _require_strict_int(raw: Any, field_name: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ArtifactValidationError(
            f"{field_name} must be an integer, got {type(raw).__name__}: {raw!r}"
        )
    return int(raw)


def _require_strict_bool(raw: Any, field_name: str) -> bool:
    if not isinstance(raw, bool):
        raise ArtifactValidationError(
            f"{field_name} must be a boolean, got {type(raw).__name__}: {raw!r}"
        )
    return raw


def _require_strict_str(raw: Any, field_name: str) -> str:
    if not isinstance(raw, str):
        raise ArtifactValidationError(
            f"{field_name} must be a string, got {type(raw).__name__}: {raw!r}"
        )
    return raw


def _parse_utility_preset(raw: Any, field_name: str) -> UtilityPreset:
    text = _require_strict_str(raw, field_name)
    try:
        return UtilityPreset(text)
    except ValueError as exc:
        raise ArtifactValidationError(f"Invalid {field_name}: {text!r}") from exc


def _parse_optional_utility_policy(raw: Any) -> UtilityPolicyConfig:
    defaults = UtilityPolicyConfig()
    if raw is None:
        return defaults
    if not isinstance(raw, dict):
        raise ArtifactValidationError("policy_defaults.utility_policy must be an object.")

    default_preset = (
        _parse_utility_preset(raw["default_preset"], "utility_policy.default_preset")
        if "default_preset" in raw
        else defaults.default_preset
    )
    q_acc = (
        _require_prob_vec4(raw["q_local_accepted"], "utility_policy.q_local_accepted")
        if "q_local_accepted" in raw
        else defaults.q_local_accepted
    )
    q_rej = (
        _require_prob_vec4(raw["q_local_rejected"], "utility_policy.q_local_rejected")
        if "q_local_rejected" in raw
        else defaults.q_local_rejected
    )
    rho = (
        _require_prob_vec4(raw["cascade_trigger_rate"], "utility_policy.cascade_trigger_rate")
        if "cascade_trigger_rate" in raw
        else defaults.cascade_trigger_rate
    )
    q_cloud = (
        _require_prob_vec4(raw["q_cloud"], "utility_policy.q_cloud")
        if "q_cloud" in raw
        else defaults.q_cloud
    )
    q_cloud_direct = (
        _require_prob_vec4(raw["q_cloud_direct"], "utility_policy.q_cloud_direct")
        if "q_cloud_direct" in raw
        else defaults.q_cloud_direct
    )
    for i in range(4):
        if q_rej[i] > q_acc[i]:
            raise ArtifactValidationError(
                f"utility_policy.q_local_rejected[{i}] ({q_rej[i]}) must be <= "
                f"q_local_accepted[{i}] ({q_acc[i]})."
            )

    early_abort_alpha = (
        _require_finite_float(raw["early_abort_alpha"], "utility_policy.early_abort_alpha")
        if "early_abort_alpha" in raw
        else defaults.early_abort_alpha
    )
    if not (0.0 < early_abort_alpha <= 1.0):
        raise ArtifactValidationError(
            f"utility_policy.early_abort_alpha must be in (0.0, 1.0], got {early_abort_alpha}"
        )

    ref_cost = (
        _require_finite_float(
            raw["reference_cloud_cost_usd"], "utility_policy.reference_cloud_cost_usd"
        )
        if "reference_cloud_cost_usd" in raw
        else defaults.reference_cloud_cost_usd
    )
    if ref_cost <= 0.0:
        raise ArtifactValidationError(
            f"utility_policy.reference_cloud_cost_usd must be > 0, got {ref_cost}"
        )

    ref_lat = (
        _require_finite_float(raw["reference_latency_ms"], "utility_policy.reference_latency_ms")
        if "reference_latency_ms" in raw
        else defaults.reference_latency_ms
    )
    if ref_lat <= 0.0:
        raise ArtifactValidationError(
            f"utility_policy.reference_latency_ms must be > 0, got {ref_lat}"
        )

    cloud_base_penalty = (
        _require_non_neg_float(raw["cloud_base_penalty"], "utility_policy.cloud_base_penalty")
        if "cloud_base_penalty" in raw
        else defaults.cloud_base_penalty
    )
    direct_ctx_tok = (
        _require_strict_int(
            raw["direct_llm_context_overhead_tokens"],
            "utility_policy.direct_llm_context_overhead_tokens",
        )
        if "direct_llm_context_overhead_tokens" in raw
        else defaults.direct_llm_context_overhead_tokens
    )
    direct_out_tok = (
        _require_strict_int(
            raw["direct_llm_output_tokens"], "utility_policy.direct_llm_output_tokens"
        )
        if "direct_llm_output_tokens" in raw
        else defaults.direct_llm_output_tokens
    )
    if direct_ctx_tok < 0 or direct_out_tok < 0:
        raise ArtifactValidationError("utility_policy direct LLM token counts must be >= 0.")

    presets: dict[UtilityPreset, UtilityPresetWeights] = dict(defaults.presets)
    if "presets" in raw:
        presets_raw = raw["presets"]
        if not isinstance(presets_raw, dict):
            raise ArtifactValidationError("utility_policy.presets must be an object.")
        for key, val in presets_raw.items():
            preset_enum = _parse_utility_preset(key, f"utility_policy.presets.{key}")
            if not isinstance(val, dict):
                raise ArtifactValidationError(f"utility_policy.presets.{key} must be an object.")
            for weight_key in ("lambda_cost", "lambda_latency", "lambda_device", "gamma_cascade"):
                if weight_key not in val:
                    raise ArtifactValidationError(
                        f"Missing required field utility_policy.presets.{key}.{weight_key}"
                    )
            presets[preset_enum] = UtilityPresetWeights(
                lambda_cost=_require_non_neg_float(
                    val["lambda_cost"], f"utility_policy.presets.{key}.lambda_cost"
                ),
                lambda_latency=_require_non_neg_float(
                    val["lambda_latency"], f"utility_policy.presets.{key}.lambda_latency"
                ),
                lambda_device=_require_non_neg_float(
                    val["lambda_device"], f"utility_policy.presets.{key}.lambda_device"
                ),
                gamma_cascade=_require_non_neg_float(
                    val["gamma_cascade"], f"utility_policy.presets.{key}.gamma_cascade"
                ),
            )

    return UtilityPolicyConfig(
        default_preset=default_preset,
        q_local_accepted=q_acc,
        q_local_rejected=q_rej,
        cascade_trigger_rate=rho,
        q_cloud=q_cloud,
        q_cloud_direct=q_cloud_direct,
        early_abort_alpha=early_abort_alpha,
        reference_cloud_cost_usd=ref_cost,
        reference_latency_ms=ref_lat,
        cloud_base_penalty=cloud_base_penalty,
        direct_llm_context_overhead_tokens=direct_ctx_tok,
        direct_llm_output_tokens=direct_out_tok,
        presets=presets,
    )


def _parse_optional_streaming_cascade(raw: Any) -> StreamingCascadeConfig:
    defaults = StreamingCascadeConfig()
    if raw is None:
        return defaults
    if not isinstance(raw, dict):
        raise ArtifactValidationError("policy_defaults.streaming_cascade must be an object.")

    enabled = (
        _require_strict_bool(raw["enabled"], "streaming_cascade.enabled")
        if "enabled" in raw
        else defaults.enabled
    )
    checkpoint_interval = (
        _require_strict_int(
            raw["checkpoint_chunk_interval"], "streaming_cascade.checkpoint_chunk_interval"
        )
        if "checkpoint_chunk_interval" in raw
        else defaults.checkpoint_chunk_interval
    )
    if checkpoint_interval < 1:
        raise ArtifactValidationError(
            f"streaming_cascade.checkpoint_chunk_interval must be >= 1, got {checkpoint_interval}"
        )
    checkpoint_char_stride = (
        _require_strict_int(
            raw["checkpoint_char_stride"], "streaming_cascade.checkpoint_char_stride"
        )
        if "checkpoint_char_stride" in raw
        else defaults.checkpoint_char_stride
    )
    if checkpoint_char_stride < 1:
        raise ArtifactValidationError(
            f"streaming_cascade.checkpoint_char_stride must be >= 1, got {checkpoint_char_stride}"
        )
    sentence_min_chars = (
        _require_strict_int(
            raw["sentence_boundary_min_chars"], "streaming_cascade.sentence_boundary_min_chars"
        )
        if "sentence_boundary_min_chars" in raw
        else defaults.sentence_boundary_min_chars
    )
    if sentence_min_chars < 0:
        raise ArtifactValidationError(
            f"streaming_cascade.sentence_boundary_min_chars must be >= 0, got {sentence_min_chars}"
        )
    prefix_thresh = (
        _require_finite_float(
            raw["prefix_escalate_threshold"], "streaming_cascade.prefix_escalate_threshold"
        )
        if "prefix_escalate_threshold" in raw
        else defaults.prefix_escalate_threshold
    )
    if not (0.0 <= prefix_thresh <= 1.0):
        raise ArtifactValidationError(
            f"streaming_cascade.prefix_escalate_threshold must be in [0.0, 1.0], got {prefix_thresh}"
        )
    ex_ante_thresh = (
        _require_finite_float(
            raw["ex_ante_p_cloud_threshold"], "streaming_cascade.ex_ante_p_cloud_threshold"
        )
        if "ex_ante_p_cloud_threshold" in raw
        else defaults.ex_ante_p_cloud_threshold
    )
    if not (0.0 <= ex_ante_thresh <= 1.0):
        raise ArtifactValidationError(
            f"streaming_cascade.ex_ante_p_cloud_threshold must be in [0.0, 1.0], got {ex_ante_thresh}"
        )

    min_logprob_tokens = (
        _require_strict_int(raw["min_logprob_tokens"], "streaming_cascade.min_logprob_tokens")
        if "min_logprob_tokens" in raw
        else defaults.min_logprob_tokens
    )
    if min_logprob_tokens < 1:
        raise ArtifactValidationError(
            f"streaming_cascade.min_logprob_tokens must be >= 1, got {min_logprob_tokens}"
        )
    degen_min_chars = (
        _require_strict_int(
            raw["degenerate_non_alnum_min_chars"],
            "streaming_cascade.degenerate_non_alnum_min_chars",
        )
        if "degenerate_non_alnum_min_chars" in raw
        else defaults.degenerate_non_alnum_min_chars
    )
    if degen_min_chars < 1:
        raise ArtifactValidationError(
            f"streaming_cascade.degenerate_non_alnum_min_chars must be >= 1, got {degen_min_chars}"
        )

    max_prefill = (
        _require_finite_float(raw["max_prefill_stall_ms"], "streaming_cascade.max_prefill_stall_ms")
        if "max_prefill_stall_ms" in raw
        else defaults.max_prefill_stall_ms
    )
    max_inter = (
        _require_finite_float(
            raw["max_inter_token_stall_ms"], "streaming_cascade.max_inter_token_stall_ms"
        )
        if "max_inter_token_stall_ms" in raw
        else defaults.max_inter_token_stall_ms
    )
    if max_prefill <= 0.0 or max_inter <= 0.0:
        raise ArtifactValidationError("streaming_cascade stall thresholds must be > 0.0.")

    return StreamingCascadeConfig(
        enabled=enabled,
        checkpoint_chunk_interval=checkpoint_interval,
        checkpoint_char_stride=checkpoint_char_stride,
        sentence_boundary_min_chars=sentence_min_chars,
        prefix_escalate_threshold=prefix_thresh,
        weight_refusal_staleness=(
            _require_non_neg_float(
                raw["weight_refusal_staleness"], "streaming_cascade.weight_refusal_staleness"
            )
            if "weight_refusal_staleness" in raw
            else defaults.weight_refusal_staleness
        ),
        weight_repetition_or_low_diversity=(
            _require_non_neg_float(
                raw["weight_repetition_or_low_diversity"],
                "streaming_cascade.weight_repetition_or_low_diversity",
            )
            if "weight_repetition_or_low_diversity" in raw
            else defaults.weight_repetition_or_low_diversity
        ),
        weight_degenerate_non_alnum=(
            _require_non_neg_float(
                raw["weight_degenerate_non_alnum"], "streaming_cascade.weight_degenerate_non_alnum"
            )
            if "weight_degenerate_non_alnum" in raw
            else defaults.weight_degenerate_non_alnum
        ),
        weight_generation_stall=(
            _require_non_neg_float(
                raw["weight_generation_stall"], "streaming_cascade.weight_generation_stall"
            )
            if "weight_generation_stall" in raw
            else defaults.weight_generation_stall
        ),
        weight_low_mean_logprob=(
            _require_non_neg_float(
                raw["weight_low_mean_logprob"], "streaming_cascade.weight_low_mean_logprob"
            )
            if "weight_low_mean_logprob" in raw
            else defaults.weight_low_mean_logprob
        ),
        weight_marginal_logprob=(
            _require_non_neg_float(
                raw["weight_marginal_logprob"], "streaming_cascade.weight_marginal_logprob"
            )
            if "weight_marginal_logprob" in raw
            else defaults.weight_marginal_logprob
        ),
        ex_ante_p_cloud_threshold=ex_ante_thresh,
        ex_ante_uncertainty_boost_weight=(
            _require_non_neg_float(
                raw["ex_ante_uncertainty_boost_weight"],
                "streaming_cascade.ex_ante_uncertainty_boost_weight",
            )
            if "ex_ante_uncertainty_boost_weight" in raw
            else defaults.ex_ante_uncertainty_boost_weight
        ),
        marginal_logprob_threshold=(
            _require_finite_float(
                raw["marginal_logprob_threshold"], "streaming_cascade.marginal_logprob_threshold"
            )
            if "marginal_logprob_threshold" in raw
            else defaults.marginal_logprob_threshold
        ),
        min_logprob_tokens=min_logprob_tokens,
        degenerate_non_alnum_min_chars=degen_min_chars,
        max_prefill_stall_ms=max_prefill,
        max_inter_token_stall_ms=max_inter,
    )


def load_pricing(path: Path | str) -> PricingArtifact:
    """Load and structurally validate ``pricing_v1.json``."""
    file_path = Path(path)
    raw_text = _read_utf8_raw(file_path, error_cls=ArtifactValidationError)
    doc = _loads_strict_json(raw_text, error_cls=ArtifactValidationError)
    if not isinstance(doc, dict):
        raise ArtifactValidationError("pricing_v1.json root must be an object.")

    currency = str(doc["currency"])
    if currency != "USD":
        raise ArtifactValidationError(f"Unsupported pricing currency: {currency!r}")

    assumptions_raw = doc["preflight_assumptions"]
    assumptions = PreflightAssumptions(
        assumed_cloud_search_queries=int(assumptions_raw["assumed_cloud_search_queries"]),
        assumed_cloud_output_tokens=int(assumptions_raw["assumed_cloud_output_tokens"]),
        assumed_cloud_context_overhead_tokens=int(
            assumptions_raw["assumed_cloud_context_overhead_tokens"]
        ),
    )

    fallback_raw = doc["fallback_cloud_rates"]
    fallback = FallbackCloudRates(
        input_per_1m_usd=_require_finite_float(
            fallback_raw["input_per_1m_usd"], "fallback_cloud_rates.input_per_1m_usd"
        ),
        output_per_1m_usd=_require_finite_float(
            fallback_raw["output_per_1m_usd"], "fallback_cloud_rates.output_per_1m_usd"
        ),
    )

    llm_models: dict[str, LlmModelPricing] = {}
    for model_id, m in doc["llm_models"].items():
        in_rate = _require_finite_float(m["input_per_1m_usd"], f"{model_id}.input_per_1m_usd")
        out_rate = _require_finite_float(m["output_per_1m_usd"], f"{model_id}.output_per_1m_usd")
        if in_rate < 0.0 or out_rate < 0.0:
            raise ArtifactValidationError(f"Negative pricing rate on model {model_id!r}")
        llm_models[str(model_id)] = LlmModelPricing(
            model_id=str(model_id),
            provider=str(m["provider"]),
            deployment=str(m["deployment"]),
            input_per_1m_usd=in_rate,
            output_per_1m_usd=out_rate,
            context_window_tokens=int(m["context_window_tokens"]),
            notes=str(m.get("notes", "")),
        )

    search_providers: dict[str, SearchProviderPricing] = {}
    for prov_id, sp in doc["search_providers"].items():
        rate = _require_finite_float(sp["cost_per_query_usd"], f"{prov_id}.cost_per_query_usd")
        if rate < 0.0:
            raise ArtifactValidationError(f"Negative search cost on provider {prov_id!r}")
        search_providers[str(prov_id)] = SearchProviderPricing(
            provider_id=str(prov_id),
            cost_per_query_usd=rate,
            requires_api_key=bool(sp["requires_api_key"]),
            notes=str(sp.get("notes", "")),
        )

    default_cloud_model = str(doc["default_cloud_model"])
    if default_cloud_model not in llm_models:
        raise ArtifactValidationError(
            f"default_cloud_model {default_cloud_model!r} not found in llm_models"
        )
    default_search_provider = str(doc["default_search_provider"])
    if default_search_provider not in search_providers:
        raise ArtifactValidationError(
            f"default_search_provider {default_search_provider!r} not found in search_providers"
        )

    return PricingArtifact(
        schema_version=str(doc["schema_version"]),
        pricing_version=str(doc["pricing_version"]),
        currency=currency,
        default_cloud_model=default_cloud_model,
        default_search_provider=default_search_provider,
        preflight_assumptions=assumptions,
        fallback_cloud_rates=fallback,
        llm_models=llm_models,
        search_providers=search_providers,
    )
