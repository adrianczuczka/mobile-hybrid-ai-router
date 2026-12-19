"""Stdlib-only-at-import-time opaque-box E2E contract harness and oracles.

Every module-level import in this file is strictly Python 3.12 stdlib so that
`pytest --collect-only tests/e2e` and `tests/e2e/test_suite_meta.py` run cleanly
in pre-M5 environments without touching `.venv` or `pyproject.toml`.

All SUT packages (`router_core`, `research_backend`, `router_evals`) are
exercised strictly through documented public contracts from `PROJECT.md` via
lazy imports or subprocesses — NEVER private `_*` internals, and NEVER falling
back to reference math oracles when the SUT is missing or broken.
"""

from __future__ import annotations

import collections
import collections.abc
import contextlib
import csv
import dataclasses
import enum
import hashlib
import http.client
import http.server
import importlib
import inspect
import json
import math
import os
import pathlib
import re
import shutil
import socket
import string
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import unicodedata
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Callable, Iterable, Sequence, Union, get_args, get_origin, get_type_hints

# =============================================================================
# Section A: Canonical Contract Constants & Path Guards (PROJECT.md § 2, § 5)
# =============================================================================

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]

ALL_FEATURE_IDS: tuple[str, ...] = tuple(f"F{i}" for i in range(1, 23))

ROUTER_CLASSES: tuple[str, ...] = (
    "LOCAL_TRANSFORM",
    "LOCAL_SIMPLE_QA",
    "CLOUD_FRESHNESS",
    "CLOUD_COMPLEX_RESEARCH",
)

DENSE_FEATURE_NAMES: tuple[str, ...] = (
    "char_len_log1p",
    "word_count_log1p",
    "sentence_count",
    "avg_word_len",
    "question_mark_count",
    "has_multiple_questions",
    "newline_count",
    "list_item_count",
    "code_markup_ratio",
    "embedded_block_indicator",
    "url_count",
    "digit_ratio",
    "recent_year_count",
    "temporal_recency_cue_count",
    "comparative_research_cue_count",
    "citation_web_cue_count",
    "local_transform_prefix",
    "estimated_tokens_ratio",
)

PII_CATEGORIES: tuple[str, ...] = (
    "EMAIL",
    "PHONE",
    "SSN",
    "CREDIT_CARD",
    "IBAN",
    "ABA_ROUTING",
    "API_KEY",
    "IP_ADDRESS",
    "DOB_LABELED",
    "ADDRESS_LABELED",
)

PRIVACY_MODES: tuple[str, ...] = (
    "strict_local",
    "redact_then_cloud",
    "allow_cloud",
)

EXPECTED_BENCHMARK_BUCKETS: tuple[str, ...] = (
    "rewrite_summarize",
    "classification_extraction",
    "simple_static_qa",
    "live_web_freshness",
    "multi_step_synthesis",
    "edge_cases",
)

PROVENANCE_TAGS: tuple[str, ...] = (
    "[MEASURED]",
    "[MODELED FROM PROFILE]",
    "[LIVE_MEASURED]",
)

TEMPORAL_RECENCY_CUES: tuple[str, ...] = (
    "latest",
    "today",
    "currently",
    "recent",
    "recently",
    "this week",
    "this month",
    "this year",
    "right now",
    "breaking",
    "news",
    "price of",
    "stock price",
    "weather",
    "score",
    "release notes",
    "version",
    "up to date",
    "current",
)

COMPARATIVE_RESEARCH_CUES: tuple[str, ...] = (
    "compare",
    "comparison",
    "versus",
    "vs",
    "trade-off",
    "tradeoff",
    "tradeoffs",
    "pros and cons",
    "benchmark",
    "benchmarks",
    "deep dive",
    "analyze",
    "analysis",
    "evaluate",
    "architecture",
    "survey",
    "report",
)

CITATION_WEB_CUES: tuple[str, ...] = (
    "cite",
    "citation",
    "citations",
    "sources",
    "with links",
    "search the web",
    "look up",
    "find online",
    "verify online",
    "references",
)

LOCAL_TRANSFORM_PREFIXES: tuple[str, ...] = (
    "summarize",
    "rewrite",
    "rephrase",
    "paraphrase",
    "proofread",
    "fix grammar",
    "classify",
    "categorize",
    "extract",
    "translate",
    "shorten",
    "make concise",
    "convert to",
    "format as",
    "bullet points",
    "tl;dr",
    "tldr",
    "draft an email",
    "polish",
)

SSRF_CANARY_TOKEN: str = "SUPER_SECRET_METADATA_TOKEN_999"
OVERSIZED_CANARY_TOKEN: str = "OVERSIZED_CANARY_PAST_1_5MB_LIMIT"

FORBIDDEN_WEIGHT_EXTENSIONS: tuple[str, ...] = (
    ".litertlm",
    ".gguf",
    ".task",
    ".tflite",
    ".onnx",
    ".safetensors",
)

_PAID_API_KEY_ENV_VARS: tuple[str, ...] = (
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "TAVILY_API_KEY",
    "BRAVE_API_KEY",
    "LLM_API_KEY",
    "LLM_BASE_URL",
    "LLM_MODEL",
    "LLM_PROVIDER",
)


def resolve_sut_python(repo_root: pathlib.Path = REPO_ROOT) -> pathlib.Path:
    """Return `.venv/bin/python` when present, otherwise current interpreter."""
    venv_py = repo_root / ".venv" / "bin" / "python"
    if venv_py.is_file() and os.access(venv_py, os.X_OK):
        return venv_py
    return pathlib.Path(sys.executable)


def require_path(path: pathlib.Path, feature: str, description: str) -> pathlib.Path:
    """Assert that a required contract artifact exists (never skips)."""
    if not path.exists():
        raise AssertionError(
            f"Contract violation [{feature}]: required {description} missing at {path}"
        )
    return path


def allocate_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral loopback port and return its number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


@dataclasses.dataclass
class SubprocessResult:
    """Captured result from an external CLI/process invocation."""

    cmd: list[str]
    returncode: int
    stdout: str
    stderr: str
    elapsed_ms: float


def run_subprocess(
    cmd: Sequence[str],
    *,
    cwd: pathlib.Path = REPO_ROOT,
    env: dict[str, str] | None = None,
    stdin_text: str | None = None,
    timeout: float = 180.0,
) -> SubprocessResult:
    """Execute a subprocess synchronously and return captured output and timing."""
    start_ns = time.perf_counter_ns()
    proc = subprocess.run(
        list(cmd),
        cwd=str(cwd),
        env=env,
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
    return SubprocessResult(
        cmd=list(cmd),
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        elapsed_ms=elapsed_ms,
    )


# =============================================================================
# Section B: DeviceContext Builder & Output Normalization
# =============================================================================


def make_device_context(
    *,
    platform: str = "android",
    os_api_level: int = 35,
    device_model: str = "Pixel 9 Pro",
    battery_level_pct: int = 85,
    is_charging: bool = False,
    battery_temp_c: float = 31.5,
    power_save_mode: bool = False,
    thermal_status: str = "NONE",
    thermal_headroom: float | None = 0.35,
    thermal_effective_status: str | None = None,
    avail_mem_mb: int = 4096,
    total_mem_mb: int = 12288,
    low_memory: bool = False,
    process_pss_mb: int = 420,
    is_connected: bool = True,
    is_validated: bool = True,
    is_metered: bool = False,
    transport: str = "WIFI",
    downstream_kbps: int = 50000,
    local_runtime: str = "litert_lm",
    local_model_id: str = "gemma3-1b-it-int4",
    local_backend: str = "GPU",
    local_is_loaded: bool = True,
) -> dict[str, Any]:
    """Build a canonical healthy Android `DeviceContext` DTO per PROJECT.md § 5.2."""
    effective = (
        thermal_effective_status
        if thermal_effective_status is not None
        else thermal_status
    )
    return {
        "platform": platform,
        "os_api_level": os_api_level,
        "device_model": device_model,
        "battery": {
            "level_pct": battery_level_pct,
            "is_charging": is_charging,
            "temperature_c": battery_temp_c,
            "power_save_mode": power_save_mode,
        },
        "thermal": {
            "status": thermal_status,
            "headroom": thermal_headroom,
            "effective_status": effective,
        },
        "memory": {
            "avail_mem_mb": avail_mem_mb,
            "total_mem_mb": total_mem_mb,
            "low_memory": low_memory,
            "process_pss_mb": process_pss_mb,
        },
        "network": {
            "is_connected": is_connected,
            "is_validated": is_validated,
            "is_metered": is_metered,
            "transport": transport,
            "downstream_kbps": downstream_kbps,
        },
        "local_engine": {
            "runtime": local_runtime,
            "model_id": local_model_id,
            "backend": local_backend,
            "is_loaded": local_is_loaded,
        },
    }


def to_plain_data(obj: Any) -> Any:
    """Recursively convert Pydantic models, dataclasses, Enums, Mappings, etc. to plain JSON data."""
    if isinstance(obj, enum.Enum):
        return to_plain_data(obj.value)
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, pathlib.Path):
        return str(obj)
    if hasattr(obj, "model_dump") and callable(obj.model_dump):
        return to_plain_data(obj.model_dump(mode="python"))
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            f.name: to_plain_data(getattr(obj, f.name))
            for f in dataclasses.fields(obj)
        }
    if hasattr(obj, "_asdict") and callable(obj._asdict):
        return to_plain_data(obj._asdict())
    if isinstance(obj, collections.abc.Mapping):
        return {
            str(k.value if isinstance(k, enum.Enum) else k): to_plain_data(v)
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_plain_data(v) for v in obj]
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return to_plain_data(obj.to_dict())
    if hasattr(obj, "__dict__"):
        return {
            str(k): to_plain_data(v)
            for k, v in vars(obj).items()
            if not str(k).startswith("_")
        }
    return obj


def _normalize_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, enum.Enum):
        return [str(value.value).upper()]
    if isinstance(value, str):
        return [value.upper()] if value else []
    if isinstance(value, (list, tuple, set, frozenset)):
        out: list[str] = []
        for item in value:
            if isinstance(item, enum.Enum):
                out.append(str(item.value).upper())
            elif isinstance(item, dict) and "code" in item:
                out.append(str(item["code"]).upper())
            elif item is not None:
                out.append(str(item).upper())
        return out
    return [str(value).upper()]


def _normalize_probabilities(raw_probs: Any) -> dict[str, float]:
    if isinstance(raw_probs, collections.abc.Mapping):
        result: dict[str, float] = {}
        for k, v in raw_probs.items():
            key = str(k.value if isinstance(k, enum.Enum) else k).upper()
            result[key] = float(v)
        return result
    if isinstance(raw_probs, (list, tuple)) and len(raw_probs) == len(ROUTER_CLASSES):
        return {cls: float(val) for cls, val in zip(ROUTER_CLASSES, raw_probs)}
    return {}


def extract_pii_fields(payload: Any) -> dict[str, Any]:
    """Normalize a PII scan/redaction payload into a consistent contract dictionary."""
    data = to_plain_data(payload)
    if not isinstance(data, dict):
        return {
            "has_pii": False,
            "has_high_risk": False,
            "has_medium_risk": False,
            "categories": [],
            "matches": [],
            "redacted_text": None,
            "redaction_map": {},
            "raw": data,
        }

    raw_matches = (
        data.get("matches")
        or data.get("detections")
        or data.get("spans")
        or data.get("entities")
        or []
    )
    matches: list[dict[str, Any]] = []
    categories: list[str] = []
    for m in raw_matches:
        if not isinstance(m, dict):
            continue
        cat = str(
            m.get("category") or m.get("type") or m.get("entity_type") or ""
        ).upper()
        risk = str(m.get("risk_tier") or m.get("risk") or m.get("tier") or "").upper()
        item = {
            "category": cat,
            "risk_tier": risk,
            "start": m.get("start"),
            "end": m.get("end"),
            "text": m.get("text") or m.get("value") or m.get("raw_value"),
            "placeholder": m.get("placeholder") or m.get("replacement"),
        }
        matches.append(item)
        if cat and cat not in categories:
            categories.append(cat)

    declared_cats = _normalize_str_list(
        data.get("categories_detected")
        or data.get("categories")
        or data.get("pii_categories")
        or data.get("detected_categories")
    )
    for c in declared_cats:
        if c and c not in categories:
            categories.append(c)

    has_high_risk = bool(
        data.get("has_high_risk")
        if data.get("has_high_risk") is not None
        else data.get("has_high_risk_pii")
        if data.get("has_high_risk_pii") is not None
        else any(m.get("risk_tier") == "HIGH" for m in matches)
    )
    has_medium_risk = bool(
        data.get("has_medium_risk")
        if data.get("has_medium_risk") is not None
        else any(m.get("risk_tier") == "MEDIUM" for m in matches)
    )
    has_pii = bool(
        data.get("has_pii")
        if data.get("has_pii") is not None
        else data.get("pii_detected")
        if data.get("pii_detected") is not None
        else bool(matches or categories or has_high_risk)
    )
    redacted_text = (
        data.get("redacted_text")
        if data.get("redacted_text") is not None
        else data.get("redacted_prompt")
        if data.get("redacted_prompt") is not None
        else data.get("sanitized_query")
        if data.get("sanitized_query") is not None
        else data.get("sanitized_text")
    )
    redaction_map = data.get("redaction_map") or data.get("placeholders") or {}
    return {
        "has_pii": has_pii,
        "has_high_risk": has_high_risk,
        "has_medium_risk": has_medium_risk,
        "categories": categories,
        "matches": matches,
        "redacted_text": redacted_text,
        "redaction_map": redaction_map if isinstance(redaction_map, dict) else {},
        "raw": data,
    }


def extract_route_fields(payload: Any) -> dict[str, Any]:
    """Normalize direct `RouteDecision` or `/v1/route/explain` response payloads."""
    data = to_plain_data(payload)
    if not isinstance(data, dict):
        raise AssertionError(f"Expected route decision dict, got {type(data).__name__}: {data!r}")

    decision = data.get("decision") if isinstance(data.get("decision"), dict) else data
    classifier_block = (
        decision.get("ml_prediction")
        if isinstance(decision.get("ml_prediction"), dict)
        else data.get("ml_prediction")
        if isinstance(data.get("ml_prediction"), dict)
        else decision.get("classifier")
        if isinstance(decision.get("classifier"), dict)
        else data.get("classifier")
        if isinstance(data.get("classifier"), dict)
        else decision.get("classification")
        if isinstance(decision.get("classification"), dict)
        else {}
    )
    pii_block = (
        data.get("pii_scan")
        if isinstance(data.get("pii_scan"), dict)
        else decision.get("pii_scan")
        if isinstance(decision.get("pii_scan"), dict)
        else {}
    )
    pii_norm = extract_pii_fields(pii_block)

    target_raw = (
        decision.get("target")
        or decision.get("route")
        or decision.get("route_target")
        or data.get("target")
        or ""
    )
    target = str(target_raw).upper()

    primary_reason_raw = (
        decision.get("primary_reason")
        or decision.get("reason")
        or decision.get("reason_code")
        or data.get("primary_reason")
        or ""
    )
    primary_reason = str(primary_reason_raw).upper()

    reasons: list[str] = []
    for candidate in (
        [primary_reason] if primary_reason else [],
        _normalize_str_list(decision.get("reasons")),
        _normalize_str_list(decision.get("reason_codes")),
        _normalize_str_list(data.get("reasons")),
        _normalize_str_list(data.get("reason_codes")),
    ):
        for r in candidate:
            if r and r not in reasons:
                reasons.append(r)

    warnings: list[str] = []
    for candidate in (
        _normalize_str_list(decision.get("warnings")),
        _normalize_str_list(data.get("warnings")),
    ):
        for w in candidate:
            if w and w not in warnings:
                warnings.append(w)

    raw_probs = (
        decision.get("probabilities")
        or decision.get("class_probabilities")
        or classifier_block.get("probabilities")
        or classifier_block.get("class_probabilities")
        or data.get("probabilities")
        or {}
    )
    probabilities = _normalize_probabilities(raw_probs)

    p_cloud_raw = (
        decision.get("p_cloud")
        if decision.get("p_cloud") is not None
        else classifier_block.get("p_cloud")
        if classifier_block.get("p_cloud") is not None
        else data.get("p_cloud")
    )
    if p_cloud_raw is not None:
        p_cloud = float(p_cloud_raw)
    elif "CLOUD_FRESHNESS" in probabilities and "CLOUD_COMPLEX_RESEARCH" in probabilities:
        p_cloud = (
            probabilities["CLOUD_FRESHNESS"] + probabilities["CLOUD_COMPLEX_RESEARCH"]
        )
    else:
        p_cloud = 0.0

    confidence_raw = (
        decision.get("confidence")
        if decision.get("confidence") is not None
        else classifier_block.get("confidence")
        if classifier_block.get("confidence") is not None
        else data.get("confidence")
    )
    confidence = (
        float(confidence_raw)
        if confidence_raw is not None
        else max(p_cloud, 1.0 - p_cloud)
    )

    entropy_raw = (
        decision.get("normalized_entropy")
        if decision.get("normalized_entropy") is not None
        else classifier_block.get("normalized_entropy")
        if classifier_block.get("normalized_entropy") is not None
        else data.get("normalized_entropy")
    )
    if entropy_raw is not None:
        normalized_entropy = float(entropy_raw)
    elif probabilities:
        normalized_entropy = -sum(
            p * math.log(max(p, 1e-12)) for p in probabilities.values()
        ) / math.log(4.0)
    else:
        normalized_entropy = 0.0

    redacted_prompt = (
        decision.get("sanitized_query")
        if decision.get("sanitized_query") is not None
        else decision.get("redacted_prompt")
        if decision.get("redacted_prompt") is not None
        else decision.get("sanitized_prompt")
        if decision.get("sanitized_prompt") is not None
        else data.get("sanitized_query")
        if data.get("sanitized_query") is not None
        else data.get("redacted_prompt")
        if data.get("redacted_prompt") is not None
        else pii_norm["redacted_text"]
    )

    pii_detected = bool(
        decision.get("pii_detected")
        if decision.get("pii_detected") is not None
        else data.get("pii_detected")
        if data.get("pii_detected") is not None
        else pii_norm["has_pii"]
    )
    has_high_risk_pii = bool(
        decision.get("has_high_risk_pii")
        if decision.get("has_high_risk_pii") is not None
        else pii_norm["has_high_risk"]
    )

    est_tokens_raw = next(
        (
            v
            for v in (
                decision.get("estimated_input_tokens"),
                data.get("estimated_input_tokens"),
                decision.get("estimated_tokens"),
                data.get("estimated_tokens"),
                classifier_block.get("estimated_tokens"),
            )
            if v is not None
        ),
        None,
    )
    estimated_tokens = float(est_tokens_raw) if est_tokens_raw is not None else None

    dec_cost = (
        decision.get("cost_estimate")
        if isinstance(decision.get("cost_estimate"), dict)
        else {}
    )
    top_cost = (
        data.get("cost_estimate") if isinstance(data.get("cost_estimate"), dict) else {}
    )
    est_cost_raw = next(
        (
            v
            for v in (
                decision.get("estimated_cost_usd"),
                data.get("estimated_cost_usd"),
                dec_cost.get("expected_cost_usd"),
                dec_cost.get("total_cost_usd"),
                top_cost.get("expected_cost_usd"),
                top_cost.get("total_cost_usd"),
            )
            if v is not None
        ),
        None,
    )
    estimated_cost_usd = float(est_cost_raw) if est_cost_raw is not None else None

    latency_raw = (
        data.get("router_latency_ms")
        if data.get("router_latency_ms") is not None
        else decision.get("router_latency_ms")
        if decision.get("router_latency_ms") is not None
        else decision.get("latency_ms")
    )
    router_latency_ms = float(latency_raw) if latency_raw is not None else None

    top_features = (
        data.get("top_features")
        if data.get("top_features") is not None
        else decision.get("top_features")
        if decision.get("top_features") is not None
        else classifier_block.get("top_features")
        or []
    )

    return {
        "target": target,
        "primary_reason": primary_reason,
        "reasons": reasons,
        "warnings": warnings,
        "probabilities": probabilities,
        "p_cloud": p_cloud,
        "confidence": confidence,
        "normalized_entropy": normalized_entropy,
        "pii_detected": pii_detected,
        "has_high_risk_pii": has_high_risk_pii,
        "pii_categories": pii_norm["categories"],
        "pii_matches": pii_norm["matches"],
        "pii_scan": pii_norm,
        "redacted_prompt": redacted_prompt,
        "sanitized_query": redacted_prompt,
        "estimated_tokens": estimated_tokens,
        "estimated_cost_usd": estimated_cost_usd,
        "top_features": top_features,
        "router_latency_ms": router_latency_ms,
        "cloud_allowed": decision.get("cloud_allowed"),
        "outbound_query": decision.get("outbound_query"),
        "policy_level_triggered": decision.get("policy_level_triggered"),
        "rejected": bool(
            data.get("rejected")
            or primary_reason == "INVALID_EMPTY_PROMPT"
            or target == "REJECTED_INVALID_INPUT"
        ),
        "raw": data,
    }


def extract_cascade_fields(payload: Any) -> dict[str, Any]:
    """Normalize a `CascadeEvaluator` result dictionary."""
    data = to_plain_data(payload)
    if not isinstance(data, dict):
        raise AssertionError(f"Expected cascade dict, got {type(data).__name__}: {data!r}")

    decision_raw = str(
        data.get("decision") or data.get("action") or data.get("outcome") or ""
    ).upper()
    should_escalate = bool(
        data.get("should_escalate")
        if data.get("should_escalate") is not None
        else data.get("escalate")
        if data.get("escalate") is not None
        else decision_raw == "ESCALATE_CLOUD"
    )
    if not decision_raw:
        decision_raw = "ESCALATE_CLOUD" if should_escalate else "ACCEPT_LOCAL"

    score_raw = (
        data.get("cascade_score")
        if data.get("cascade_score") is not None
        else data.get("score")
        if data.get("score") is not None
        else 0.0
    )
    primary_reason = str(
        data.get("primary_reason") or data.get("reason_code") or data.get("reason") or ""
    ).upper()
    reasons = _normalize_str_list(
        data.get("reasons") or data.get("reason_codes") or ([primary_reason] if primary_reason else [])
    )
    if primary_reason and primary_reason not in reasons:
        reasons.insert(0, primary_reason)
    triggers = _normalize_str_list(
        data.get("triggered_signals") or data.get("triggers") or data.get("signals")
    )

    return {
        "should_escalate": should_escalate,
        "decision": decision_raw,
        "cascade_score": float(score_raw),
        "primary_reason": primary_reason,
        "reasons": reasons,
        "triggers": triggers,
        "hop_count": data.get("hop_count"),
        "threshold": data.get("threshold"),
        "raw": data,
    }


def unwrap_golden_case(case: dict[str, Any]) -> dict[str, Any]:
    """Normalize a conformance case from `shared/conformance/golden_routing_cases.json`.

    Returns BOTH flat convenience keys and structured `cascade_test` / `expected_cascade`
    dictionaries so callers across Tier 1/2/3/4 harmonize cleanly with nested and flat schemas.
    """
    inp = case.get("input") if isinstance(case.get("input"), dict) else case
    exp = case.get("expected") if isinstance(case.get("expected"), dict) else {}
    exp_pii = exp.get("pii") if isinstance(exp.get("pii"), dict) else {}
    casc_in = case.get("cascade_test") if isinstance(case.get("cascade_test"), dict) else {}
    casc_exp = (
        case.get("expected_cascade")
        if isinstance(case.get("expected_cascade"), dict)
        else {}
    )

    prompt_raw = (
        inp["prompt"]
        if "prompt" in inp and inp["prompt"] is not None
        else inp["query"]
        if "query" in inp and inp["query"] is not None
        else ""
    )
    prompt_str = str(prompt_raw)
    dc = (
        inp.get("device_context")
        if isinstance(inp.get("device_context"), dict)
        else make_device_context()
    )

    exp_probs = _normalize_probabilities(
        exp.get("probabilities") or exp.get("class_probabilities")
    )
    exp_pii_detected = (
        bool(exp_pii["has_pii"])
        if "has_pii" in exp_pii and exp_pii["has_pii"] is not None
        else bool(exp["pii_detected"])
        if "pii_detected" in exp and exp["pii_detected"] is not None
        else None
    )
    exp_high_risk = (
        bool(exp_pii["has_high_risk"])
        if "has_high_risk" in exp_pii and exp_pii["has_high_risk"] is not None
        else bool(exp["has_high_risk_pii"])
        if "has_high_risk_pii" in exp and exp["has_high_risk_pii"] is not None
        else None
    )
    exp_redacted = (
        exp_pii.get("redacted_prompt")
        if exp_pii.get("redacted_prompt") is not None
        else exp.get("redacted_prompt")
        if exp.get("redacted_prompt") is not None
        else exp.get("sanitized_query")
    )

    local_out = (
        casc_in.get("local_response")
        if casc_in.get("local_response") is not None
        else casc_in.get("local_output")
        if casc_in.get("local_output") is not None
        else case.get("local_output")
    )
    casc_hop = int(casc_in.get("hop_count", case.get("hop_count", 0)))
    casc_logprob = (
        casc_in.get("mean_token_logprob")
        if "mean_token_logprob" in casc_in
        else case.get("mean_token_logprob")
    )
    casc_is_cls = bool(
        casc_in.get("is_classification", case.get("is_classification", False))
    )

    exp_casc_esc = (
        bool(casc_exp["should_escalate"])
        if "should_escalate" in casc_exp and casc_exp["should_escalate"] is not None
        else bool(exp["cascade_should_escalate"])
        if "cascade_should_escalate" in exp and exp["cascade_should_escalate"] is not None
        else None
    )
    exp_casc_score = (
        float(casc_exp["cascade_score"])
        if casc_exp.get("cascade_score") is not None
        else float(exp["cascade_score"])
        if exp.get("cascade_score") is not None
        else None
    )
    exp_casc_reason = (
        str(casc_exp["reason_code"]).upper()
        if casc_exp.get("reason_code") is not None
        else None
    )

    cascade_test_dict: dict[str, Any] | None = (
        {
            "local_response": str(local_out),
            "hop_count": casc_hop,
            "mean_token_logprob": casc_logprob,
            "is_classification": casc_is_cls,
        }
        if (bool(casc_in) or local_out is not None)
        else None
    )
    expected_cascade_dict: dict[str, Any] | None = (
        {
            "should_escalate": exp_casc_esc,
            "cascade_score": exp_casc_score,
            "reason_code": exp_casc_reason,
        }
        if (bool(casc_exp) or exp_casc_esc is not None)
        else None
    )

    return {
        "id": str(case.get("id") or case.get("case_id") or "unknown"),
        "family": str(case.get("family", "")),
        "prompt": prompt_str,
        "query": prompt_str,
        "privacy_mode": str(inp.get("privacy_mode", "strict_local")).lower(),
        "device_context": dc,
        "enable_cascade": bool(inp.get("enable_cascade", True)),
        "expected_target": (
            str(exp["target"]).upper() if exp.get("target") is not None else None
        ),
        "expected_primary_reason": (
            str(exp["primary_reason"]).upper()
            if exp.get("primary_reason") is not None
            else None
        ),
        "expected_probabilities": exp_probs or None,
        "expected_p_cloud": (
            float(exp["p_cloud"]) if exp.get("p_cloud") is not None else None
        ),
        "expected_pii_detected": exp_pii_detected,
        "expected_has_high_risk_pii": exp_high_risk,
        "expected_redacted_prompt": exp_redacted,
        "cascade_local_output": str(local_out) if local_out is not None else None,
        "cascade_hop_count": casc_hop,
        "cascade_mean_token_logprob": casc_logprob,
        "cascade_is_classification": casc_is_cls,
        "expected_cascade_should_escalate": exp_casc_esc,
        "expected_cascade_score": exp_casc_score,
        "expected_cascade_reason": exp_casc_reason,
        "cascade_test": cascade_test_dict,
        "expected_cascade": expected_cascade_dict,
        "raw": case,
    }


# =============================================================================
# Section C: Resilient Opaque-Box Python `router_core` Adapter (Zero Faking)
# =============================================================================


_CALLABLE_SIG_CACHE: dict[
    tuple[Any, bool], tuple[inspect.Signature, bool, dict[str, Any]]
] = {}
_DATACLASS_HINTS_CACHE: dict[type, dict[str, Any]] = {}


def _get_cached_signature_and_hints(
    callable_obj: Callable[..., Any],
) -> tuple[inspect.Signature, bool, dict[str, Any]]:
    """Cache `(inspect.signature, has_var_kw, resolved_type_hints)` per callable."""
    raw_key = getattr(callable_obj, "__func__", callable_obj)
    cache_key = (raw_key, inspect.ismethod(callable_obj))
    try:
        cached = _CALLABLE_SIG_CACHE.get(cache_key)
    except TypeError:
        cached = None
    if cached is not None:
        return cached

    sig = inspect.signature(callable_obj)
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    hint_target = (
        callable_obj.__init__ if inspect.isclass(callable_obj) else callable_obj
    )
    try:
        resolved_hints = get_type_hints(hint_target)
    except Exception:
        resolved_hints = {}

    entry = (sig, has_var_kw, resolved_hints)
    try:
        _CALLABLE_SIG_CACHE[cache_key] = entry
    except TypeError:
        pass
    return entry


def _bind_matching_signature(
    callable_obj: Callable[..., Any],
    candidate_kwargs: dict[str, Any],
    *,
    positional_fallback: Sequence[Any] = (),
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Resolve and coerce arguments matching a callable's signature before invocation."""
    sig, has_var_kw, resolved_hints = _get_cached_signature_and_hints(callable_obj)
    params = sig.parameters

    bound_kwargs: dict[str, Any] = {}
    for name, param in params.items():
        if name == "self":
            continue
        ann = resolved_hints.get(name, param.annotation)
        if name in candidate_kwargs and candidate_kwargs[name] is not None:
            bound_kwargs[name] = _coerce_for_annotation(candidate_kwargs[name], ann)
        elif name in candidate_kwargs and candidate_kwargs[name] is None:
            if param.default is inspect.Parameter.empty:
                bound_kwargs[name] = None

    if bound_kwargs or not positional_fallback:
        if has_var_kw and not bound_kwargs:
            return (), {k: v for k, v in candidate_kwargs.items() if v is not None}
        return (), bound_kwargs
    return tuple(positional_fallback), {}


def _call_matching_signature(
    callable_obj: Callable[..., Any],
    candidate_kwargs: dict[str, Any],
    *,
    positional_fallback: Sequence[Any] = (),
) -> Any:
    """Invoke a public callable by matching its declared parameter names."""
    pos_args, kw_args = _bind_matching_signature(
        callable_obj,
        candidate_kwargs,
        positional_fallback=positional_fallback,
    )
    return callable_obj(*pos_args, **kw_args)


def _coerce_for_annotation(value: Any, annotation: Any) -> Any:
    """Coerce plain dicts/strings into annotated public DTO/Enum types if required."""
    if (
        value is None
        or annotation is inspect.Parameter.empty
        or annotation is Any
        or isinstance(annotation, str)
    ):
        return value

    origin = get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        non_none = [a for a in get_args(annotation) if a is not type(None)]
        if len(non_none) == 1:
            return _coerce_for_annotation(value, non_none[0])
        for candidate in non_none:
            if (
                isinstance(candidate, type)
                and candidate not in (str, dict, object)
                and isinstance(value, candidate)
            ):
                return value
        for candidate in non_none:
            if isinstance(candidate, type) and candidate not in (str, dict, object):
                coerced = _coerce_for_annotation(value, candidate)
                if isinstance(coerced, candidate):
                    return coerced
        return value
    if origin is not None:
        return value

    if isinstance(annotation, type):
        if isinstance(value, annotation):
            return value
        if issubclass(annotation, enum.Enum) and isinstance(value, str):
            for member in annotation:
                if (
                    str(member.value).lower() == value.lower()
                    or member.name.lower() == value.lower()
                ):
                    return member
        if isinstance(value, dict):
            if hasattr(annotation, "from_dict") and callable(annotation.from_dict):
                return annotation.from_dict(value)
            if hasattr(annotation, "model_validate") and callable(
                annotation.model_validate
            ):
                return annotation.model_validate(value)
            if dataclasses.is_dataclass(annotation):
                field_hints = _DATACLASS_HINTS_CACHE.get(annotation)
                if field_hints is None:
                    try:
                        field_hints = get_type_hints(annotation)
                    except Exception:
                        field_hints = {}
                    _DATACLASS_HINTS_CACHE[annotation] = field_hints
                fields_by_name = {f.name: f for f in dataclasses.fields(annotation)}
                sub_kwargs = {}
                for k, v in value.items():
                    if k in fields_by_name:
                        f_ann = field_hints.get(k, fields_by_name[k].type)
                        sub_kwargs[k] = _coerce_for_annotation(v, f_ann)
                return annotation(**sub_kwargs)
    return value


class RouterCoreAdapter:
    """Opaque-box lazy facade over the documented public Python `router_core` API.

    NEVER imports private `_*` symbols, and NEVER falls back to reference math
    when `router_core` is not yet built or installed.
    """

    def __init__(self, repo_root: pathlib.Path = REPO_ROOT) -> None:
        self.repo_root = repo_root
        self.shared_model_dir = repo_root / "shared" / "router_model"
        self.conformance_path = repo_root / "shared" / "conformance" / "golden_routing_cases.json"
        self._engine_instance: Any = None
        self._classifier_instance: Any = None
        self._pii_instance: Any = None
        self._cascade_instance: Any = None
        self._cost_instance: Any = None

    def _ensure_sys_path(self) -> None:
        src_dir = self.repo_root / "router_core" / "src"
        if src_dir.is_dir() and str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))

    def _import_public_module(self, module_name: str) -> Any:
        self._ensure_sys_path()
        try:
            return importlib.import_module(module_name)
        except ImportError as exc:
            raise AssertionError(
                f"Contract violation: Python package '{module_name}' is not importable "
                f"in {sys.executable}. Ensure M1 (`router_core`) is implemented and "
                f"installed in `.venv`. Original error: {exc}"
            ) from exc

    def _coerce_device_context(self, device_context: dict[str, Any] | None) -> Any:
        if device_context is None:
            device_context = make_device_context()
        if not isinstance(device_context, dict):
            return device_context
        try:
            types_mod = self._import_public_module("router_core.types")
        except AssertionError:
            return device_context
        dc_cls = getattr(types_mod, "DeviceContext", None)
        if dc_cls is None:
            return device_context
        return _coerce_for_annotation(device_context, dc_cls)

    def _coerce_privacy_mode(self, privacy_mode: str) -> Any:
        try:
            types_mod = self._import_public_module("router_core.types")
        except AssertionError:
            return privacy_mode
        pm_cls = getattr(types_mod, "PrivacyMode", None)
        if pm_cls is None:
            return privacy_mode
        return _coerce_for_annotation(privacy_mode, pm_cls)

    def _get_engine(self) -> Any:
        if self._engine_instance is not None:
            return self._engine_instance
        root_mod = self._import_public_module("router_core")
        engine_mod = self._import_public_module("router_core.engine")
        require_path(
            self.shared_model_dir / "router_model_v1.json",
            "F5",
            "shared/router_model/router_model_v1.json",
        )
        for mod in (engine_mod, root_mod):
            for cls_name in ("RouterEngine", "HybridRouterEngine", "RoutingEngine"):
                cls = getattr(mod, cls_name, None)
                if cls is None:
                    continue
                for factory in ("from_directory", "from_dir", "from_artifacts_dir", "load"):
                    fn = getattr(cls, factory, None)
                    if callable(fn):
                        self._engine_instance = fn(self.shared_model_dir)
                        return self._engine_instance
                for factory in ("from_default_artifacts", "from_defaults", "load_default", "default"):
                    fn = getattr(cls, factory, None)
                    if callable(fn):
                        self._engine_instance = fn()
                        return self._engine_instance
                try:
                    self._engine_instance = _call_matching_signature(
                        cls,
                        {
                            "model_dir": self.shared_model_dir,
                            "artifacts_dir": self.shared_model_dir,
                            "shared_dir": self.shared_model_dir,
                        },
                    )
                    return self._engine_instance
                except TypeError:
                    self._engine_instance = cls()
                    return self._engine_instance
        raise AssertionError(
            "Contract violation [F1/F5]: Could not discover a public RouterEngine class "
            "in `router_core` / `router_core.engine`."
        )

    def _get_classifier(self) -> Any:
        if self._classifier_instance is not None:
            return self._classifier_instance
        cls_mod = self._import_public_module("router_core.classifier")
        model_path = require_path(
            self.shared_model_dir / "router_model_v1.json",
            "F5",
            "shared/router_model/router_model_v1.json",
        )
        loader_mod = None
        try:
            loader_mod = self._import_public_module("router_core.model_loader")
        except AssertionError:
            loader_mod = None
        for cls_name in ("MlRouterClassifier", "RouterClassifier"):
            cls = getattr(cls_mod, cls_name, None)
            if cls is None:
                continue
            if loader_mod is not None and callable(getattr(loader_mod, "load_router_model", None)):
                self._classifier_instance = cls(loader_mod.load_router_model(model_path))
                return self._classifier_instance
            for factory in ("from_file", "from_json_file", "load"):
                fn = getattr(cls, factory, None)
                if callable(fn):
                    self._classifier_instance = fn(model_path)
                    return self._classifier_instance
            self._classifier_instance = cls(load_json(model_path))
            return self._classifier_instance
        engine = self._get_engine()
        for attr in ("classifier", "ml_classifier"):
            val = getattr(engine, attr, None)
            if val is not None:
                self._classifier_instance = val
                return val
        raise AssertionError(
            "Contract violation [F5]: Could not discover public MlRouterClassifier in `router_core.classifier`."
        )

    def _get_pii_scanner(self) -> Any:
        if self._pii_instance is not None:
            return self._pii_instance
        pii_mod = self._import_public_module("router_core.pii")
        rules_path = require_path(
            self.shared_model_dir / "pii_rules_v1.json",
            "F11",
            "shared/router_model/pii_rules_v1.json",
        )
        loader_mod = None
        try:
            loader_mod = self._import_public_module("router_core.model_loader")
        except AssertionError:
            loader_mod = None
        for cls_name in ("PiiDetector", "PiiRedactor", "PiiScanner"):
            cls = getattr(pii_mod, cls_name, None)
            if cls is None:
                continue
            if loader_mod is not None and callable(getattr(loader_mod, "load_pii_rules", None)):
                self._pii_instance = cls(loader_mod.load_pii_rules(rules_path))
                return self._pii_instance
            for factory in ("from_file", "from_json_file", "load"):
                fn = getattr(cls, factory, None)
                if callable(fn):
                    self._pii_instance = fn(rules_path)
                    return self._pii_instance
            self._pii_instance = cls(load_json(rules_path))
            return self._pii_instance
        engine = self._get_engine()
        for attr in ("pii_detector", "pii_scanner", "pii_redactor", "pii"):
            val = getattr(engine, attr, None)
            if val is not None:
                self._pii_instance = val
                return val
        raise AssertionError(
            "Contract violation [F11]: Could not discover public PiiDetector/PiiRedactor in `router_core.pii`."
        )

    def _get_cascade_evaluator(self) -> Any:
        if self._cascade_instance is not None:
            return self._cascade_instance
        cascade_mod = self._import_public_module("router_core.cascade")
        policy_path = require_path(
            self.shared_model_dir / "policy_defaults_v1.json",
            "F7",
            "shared/router_model/policy_defaults_v1.json",
        )
        loader_mod = None
        try:
            loader_mod = self._import_public_module("router_core.model_loader")
        except AssertionError:
            loader_mod = None
        cls = getattr(cascade_mod, "CascadeEvaluator", None)
        if cls is not None:
            if loader_mod is not None and callable(getattr(loader_mod, "load_policy_defaults", None)):
                self._cascade_instance = cls(loader_mod.load_policy_defaults(policy_path))
                return self._cascade_instance
            for factory in ("from_file", "from_policy_file", "load"):
                fn = getattr(cls, factory, None)
                if callable(fn):
                    self._cascade_instance = fn(policy_path)
                    return self._cascade_instance
            try:
                self._cascade_instance = cls()
            except TypeError:
                self._cascade_instance = cls(load_json(policy_path))
            return self._cascade_instance
        engine = self._get_engine()
        for attr in ("cascade_evaluator", "cascade"):
            val = getattr(engine, attr, None)
            if val is not None:
                self._cascade_instance = val
                return val
        raise AssertionError(
            "Contract violation [F7]: Could not discover public CascadeEvaluator in `router_core.cascade`."
        )

    def _get_cost_estimator(self) -> Any:
        if self._cost_instance is not None:
            return self._cost_instance
        cost_mod = self._import_public_module("router_core.cost")
        pricing_path = require_path(
            self.shared_model_dir / "pricing_v1.json",
            "F16",
            "shared/router_model/pricing_v1.json",
        )
        loader_mod = None
        try:
            loader_mod = self._import_public_module("router_core.model_loader")
        except AssertionError:
            loader_mod = None
        for cls_name in ("CostLatencyEstimator", "CostEstimator"):
            cls = getattr(cost_mod, cls_name, None)
            if cls is None:
                continue
            if loader_mod is not None and callable(getattr(loader_mod, "load_pricing", None)):
                self._cost_instance = cls(loader_mod.load_pricing(pricing_path))
                return self._cost_instance
            for factory in ("from_file", "from_json_file", "load"):
                fn = getattr(cls, factory, None)
                if callable(fn):
                    self._cost_instance = fn(pricing_path)
                    return self._cost_instance
            self._cost_instance = cls(load_json(pricing_path))
            return self._cost_instance
        engine = self._get_engine()
        for attr in ("cost_estimator", "cost_latency_estimator", "estimator"):
            val = getattr(engine, attr, None)
            if val is not None:
                self._cost_instance = val
                return val
        raise AssertionError(
            "Contract violation [F16]: Could not discover public CostLatencyEstimator in `router_core.cost`."
        )

    def load_shared_artifacts(self) -> dict[str, Any]:
        """Load all 5 shared JSON artifacts via `require_path`."""
        return {
            "router_model": load_json(
                require_path(
                    self.shared_model_dir / "router_model_v1.json",
                    "F5",
                    "router_model_v1.json",
                )
            ),
            "pii_rules": load_json(
                require_path(
                    self.shared_model_dir / "pii_rules_v1.json",
                    "F11",
                    "pii_rules_v1.json",
                )
            ),
            "policy_defaults": load_json(
                require_path(
                    self.shared_model_dir / "policy_defaults_v1.json",
                    "F10",
                    "policy_defaults_v1.json",
                )
            ),
            "pricing": load_json(
                require_path(
                    self.shared_model_dir / "pricing_v1.json",
                    "F16",
                    "pricing_v1.json",
                )
            ),
            "golden_cases": load_json(
                require_path(
                    self.conformance_path,
                    "F6",
                    "golden_routing_cases.json",
                )
            ),
        }

    def route(
        self,
        prompt: str,
        *,
        privacy_mode: str = "strict_local",
        device_context: dict[str, Any] | None = None,
        enable_cascade: bool = True,
    ) -> dict[str, Any]:
        """Execute end-to-end routing via public `router_core` and normalize output."""
        engine = self._get_engine()
        dc_arg = self._coerce_device_context(device_context)
        pm_arg = self._coerce_privacy_mode(privacy_mode)

        method = None
        for name in ("route", "explain", "decide", "route_query"):
            fn = getattr(engine, name, None)
            if callable(fn):
                method = fn
                break
        if method is None:
            raise AssertionError(
                f"Contract violation [F1]: Engine {type(engine).__name__} has no public `route`/`explain` method."
            )

        pos_args, kw_args = _bind_matching_signature(
            method,
            {
                "prompt": prompt,
                "query": prompt,
                "text": prompt,
                "privacy_mode": pm_arg,
                "device_context": dc_arg,
                "context": dc_arg,
                "enable_cascade": enable_cascade,
                "cascade_enabled": enable_cascade,
            },
            positional_fallback=(prompt,),
        )
        start_ns = time.perf_counter_ns()
        try:
            raw = method(*pos_args, **kw_args)
        except ValueError as exc:
            err_lower = str(exc).lower()
            is_empty_prompt_err = (not prompt.strip()) and any(
                tok in err_lower
                for tok in ("empty", "blank", "invalid_empty_prompt", "whitespace")
            )
            if not is_empty_prompt_err:
                raise
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return {
                "target": "REJECTED_INVALID_INPUT",
                "primary_reason": "INVALID_EMPTY_PROMPT",
                "reasons": ["INVALID_EMPTY_PROMPT"],
                "warnings": [],
                "probabilities": {},
                "p_cloud": 0.0,
                "confidence": 1.0,
                "normalized_entropy": 0.0,
                "pii_detected": False,
                "has_high_risk_pii": False,
                "pii_categories": [],
                "pii_matches": [],
                "pii_scan": extract_pii_fields({}),
                "redacted_prompt": None,
                "sanitized_query": None,
                "estimated_tokens": 0.0,
                "estimated_cost_usd": 0.0,
                "top_features": [],
                "router_latency_ms": elapsed_ms,
                "cloud_allowed": False,
                "outbound_query": None,
                "policy_level_triggered": "L1_INPUT_VALIDATION",
                "rejected": True,
                "error_message": str(exc),
                "raw": {"error": str(exc)},
            }
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        result = extract_route_fields(raw)
        if result["router_latency_ms"] is None:
            result["router_latency_ms"] = elapsed_ms
        return result

    def classify(self, prompt: str) -> dict[str, Any]:
        """Run public `MlRouterClassifier` directly and measure wall-clock latency."""
        classifier = self._get_classifier()
        method = None
        for name in ("classify", "predict", "predict_proba", "score"):
            fn = getattr(classifier, name, None)
            if callable(fn):
                method = fn
                break
        if method is None:
            raise AssertionError(
                f"Contract violation [F5]: Classifier {type(classifier).__name__} has no public `classify`/`predict` method."
            )
        pos_args, kw_args = _bind_matching_signature(
            method,
            {"prompt": prompt, "query": prompt, "text": prompt},
            positional_fallback=(prompt,),
        )
        start_ns = time.perf_counter_ns()
        raw = method(*pos_args, **kw_args)
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        result = extract_route_fields(raw)
        result["elapsed_ms"] = elapsed_ms
        if result["router_latency_ms"] is None:
            result["router_latency_ms"] = elapsed_ms
        return result

    def scan_pii(self, text: str) -> dict[str, Any]:
        """Run public `PiiDetector`/`PiiRedactor` scan and measure wall-clock latency."""
        scanner = self._get_pii_scanner()
        method = None
        for name in ("scan_and_redact", "scan", "detect", "redact"):
            fn = getattr(scanner, name, None)
            if callable(fn):
                method = fn
                break
        if method is None:
            raise AssertionError(
                f"Contract violation [F11]: PII component {type(scanner).__name__} exposes no public scan/detect/redact method."
            )
        pos_args, kw_args = _bind_matching_signature(
            method,
            {"text": text, "prompt": text, "query": text},
            positional_fallback=(text,),
        )
        start_ns = time.perf_counter_ns()
        raw = method(*pos_args, **kw_args)
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        result = extract_pii_fields(raw)
        result["scan_latency_ms"] = elapsed_ms
        return result

    def redact_pii(self, text: str) -> dict[str, Any]:
        """Run public deterministic indexed PII redaction."""
        scanner = self._get_pii_scanner()
        for name in ("redact", "scan_and_redact", "sanitize"):
            fn = getattr(scanner, name, None)
            if callable(fn):
                raw = _call_matching_signature(
                    fn,
                    {"text": text, "prompt": text, "query": text},
                    positional_fallback=(text,),
                )
                if isinstance(raw, str):
                    scan = self.scan_pii(text)
                    scan["redacted_text"] = raw
                    return scan
                res = extract_pii_fields(raw)
                if res["redacted_text"] is None:
                    res["redacted_text"] = text
                return res
        scan = self.scan_pii(text)
        if scan["redacted_text"] is None:
            raise AssertionError(
                "Contract violation [F12]: PII scanner returned neither `redacted_text` nor a public `redact` method."
            )
        return scan

    def evaluate_cascade(
        self,
        prompt: str,
        local_output: str,
        *,
        mean_token_logprob: float | None = None,
        privacy_mode: str = "strict_local",
        device_context: dict[str, Any] | None = None,
        is_classification: bool = False,
        pii_has_high_risk: bool = False,
        cascade_hop: int = 0,
        route_decision: Any = None,
    ) -> dict[str, Any]:
        """Invoke public `CascadeEvaluator` and normalize cascade decision fields."""
        evaluator = self._get_cascade_evaluator()
        dc_arg = self._coerce_device_context(device_context)
        pm_arg = self._coerce_privacy_mode(privacy_mode)
        cloud_allowed = not (
            (pii_has_high_risk and privacy_mode == "strict_local")
            or (
                device_context is not None
                and (
                    not device_context.get("network", {}).get("is_connected", True)
                    or not device_context.get("network", {}).get("is_validated", True)
                )
            )
        )
        method = None
        for name in ("evaluate", "should_escalate", "assess", "check"):
            fn = getattr(evaluator, name, None)
            if callable(fn):
                method = fn
                break
        if method is None:
            raise AssertionError(
                f"Contract violation [F7]: {type(evaluator).__name__} exposes no public `evaluate` method."
            )

        sig_params = inspect.signature(method).parameters
        rd_arg = route_decision
        if rd_arg is None and "route_decision" in sig_params:
            engine = self._get_engine()
            route_query = prompt if prompt.strip() else "Explain concept briefly."
            if pii_has_high_risk and not self.scan_pii(route_query)["has_high_risk"]:
                # Inject a real high-risk PII token so the real PiiDetector & RoutingPolicyEngine
                # produce an authentic privacy-guarded RouteDecision without faking internals.
                route_query = f"{route_query} alice@example.com"
            rd_arg = _call_matching_signature(
                engine.route,
                {
                    "prompt": route_query,
                    "query": route_query,
                    "text": route_query,
                    "privacy_mode": pm_arg,
                    "device_context": dc_arg,
                    "context": dc_arg,
                    "enable_cascade": True,
                },
                positional_fallback=(route_query,),
            )

        raw = _call_matching_signature(
            method,
            {
                "prompt": prompt,
                "query": prompt,
                "local_output": local_output,
                "local_response": local_output,
                "response": local_output,
                "output": local_output,
                "answer": local_output,
                "route_decision": rd_arg,
                "mean_token_logprob": mean_token_logprob,
                "logprob": mean_token_logprob,
                "privacy_mode": pm_arg,
                "device_context": dc_arg,
                "context": dc_arg,
                "is_classification": is_classification,
                "is_classification_prompt": is_classification,
                "pii_has_high_risk": pii_has_high_risk,
                "has_high_risk_pii": pii_has_high_risk,
                "cloud_allowed": cloud_allowed,
                "cascade_hop": cascade_hop,
                "hop_count": cascade_hop,
                "already_cascaded": cascade_hop >= 1,
            },
            positional_fallback=(prompt, local_output),
        )
        return extract_cascade_fields(raw)

    def estimate_cost(
        self,
        model_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        *,
        search_provider: str | None = None,
        search_queries: int = 0,
    ) -> dict[str, float]:
        """Invoke public `CostLatencyEstimator` and normalize USD cost fields."""
        estimator = self._get_cost_estimator()
        if hasattr(estimator, "compute_llm_cost_usd") and callable(
            estimator.compute_llm_cost_usd
        ):
            llm_cost = float(
                estimator.compute_llm_cost_usd(
                    model_id, prompt_tokens, completion_tokens
                )
            )
            search_cost = 0.0
            if (
                search_provider is not None
                and search_queries > 0
                and hasattr(estimator, "compute_search_cost_usd")
                and callable(estimator.compute_search_cost_usd)
            ):
                search_cost = float(
                    estimator.compute_search_cost_usd(search_provider, search_queries)
                )
            return {
                "llm_cost_usd": llm_cost,
                "search_cost_usd": search_cost,
                "total_cost_usd": llm_cost + search_cost,
            }

        method = None
        for name in ("estimate_cost", "estimate", "compute_cost", "calculate_cost"):
            fn = getattr(estimator, name, None)
            if callable(fn):
                method = fn
                break
        if method is None:
            raise AssertionError(
                f"Contract violation [F16]: {type(estimator).__name__} exposes no public `estimate_cost` method."
            )
        raw = _call_matching_signature(
            method,
            {
                "model_id": model_id,
                "model": model_id,
                "prompt_tokens": prompt_tokens,
                "input_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "output_tokens": completion_tokens,
                "search_provider": search_provider,
                "search_queries": search_queries,
                "search_queries_count": search_queries,
            },
            positional_fallback=(model_id, prompt_tokens, completion_tokens),
        )
        data = to_plain_data(raw)
        if isinstance(data, (int, float)):
            val = float(data)
            return {"llm_cost_usd": val, "search_cost_usd": 0.0, "total_cost_usd": val}
        if not isinstance(data, dict):
            raise AssertionError(f"Unexpected cost estimate payload: {data!r}")
        llm_cost = float(data.get("llm_cost_usd", 0.0))
        search_cost = float(data.get("search_cost_usd", 0.0))
        total_cost = float(data.get("total_cost_usd", llm_cost + search_cost))
        return {
            "llm_cost_usd": llm_cost,
            "search_cost_usd": search_cost,
            "total_cost_usd": total_cost,
        }

    def find_prompt_in_p_cloud_band(
        self,
        low: float,
        high: float,
        *,
        max_freshness: float | None = None,
        min_freshness: float | None = None,
        max_chars: int = 1000,
    ) -> tuple[str, dict[str, Any]]:
        """Deterministically discover a real prompt whose calibrated `p_cloud` lies in `(low, high)`.

        Searches golden cases -> 150 benchmark prompts -> curated candidate bank
        using the real loaded `router_core` classifier (zero weight hardcoding).
        """
        candidates: list[str] = []
        if self.conformance_path.is_file():
            raw_golden = load_json(self.conformance_path)
            cases = raw_golden if isinstance(raw_golden, list) else raw_golden.get("cases", [])
            for case in cases:
                if isinstance(case, dict):
                    txt = unwrap_golden_case(case)["prompt"]
                    if isinstance(txt, str) and txt.strip():
                        candidates.append(txt)

        bench_path = self.repo_root / "evals" / "datasets" / "benchmark_prompts.jsonl"
        if bench_path.is_file():
            for row in load_jsonl(bench_path):
                txt = row.get("prompt") or row.get("query") or row.get("text") or ""
                if isinstance(txt, str) and txt.strip():
                    candidates.append(txt)

        # Curated diverse fallback candidates spanning all p_cloud regions.
        candidates.extend(
            [
                "Explain how Android WorkManager schedules periodic background tasks and compare it briefly to JobScheduler.",
                "Should I choose Room or SQLDelight for a medium Kotlin Android app with offline sync?",
                "What are the trade-offs of HTTP/3 QUIC versus HTTP/2 on lossy mobile networks?",
                "Summarize the differences between quantized INT4 and FP16 weights for mobile inference.",
                "How do attention KV caches affect memory usage on mobile devices?",
                "Compare Jetpack Compose recomposition stability with traditional Android XML views.",
                "Explain the architecture differences between SQLite WAL mode and rollback journals.",
                "How does Android's PowerManager thermal headroom API work in practice?",
                "Give a concise overview of ONNX Runtime vs LiteRT on ARM CPUs.",
                "Discuss pros and cons of server-sent events versus WebSockets for LLM token streaming.",
                "What changed in recent Android memory trimming behavior and how should apps respond?",
                "Outline an architecture for caching web search snippets on mobile clients.",
                "Explain why temperature scaling improves probability calibration in classifiers.",
                "What are the main security risks when fetching user-supplied URLs from a backend service?",
                "Rewrite this note clearly and briefly evaluate whether the design scales.",
                "Explain the difference between P50 and P95 latency for mobile AI routers.",
            ]
        )

        seen: set[str] = set()
        healthy = make_device_context()
        closest: tuple[float, str, dict[str, Any]] | None = None
        midpoint = (low + high) / 2.0

        for prompt in candidates:
            if prompt in seen or len(prompt.strip()) > max_chars:
                continue
            seen.add(prompt)
            # Skip prompts containing PII or exceeding local context limits so policy tests stay clean.
            res = self.route(prompt, privacy_mode="strict_local", device_context=healthy)
            if (
                res["rejected"]
                or res["has_high_risk_pii"]
                or res["primary_reason"] == "PROMPT_TOO_LONG_FOR_LOCAL"
            ):
                continue
            p_cloud = res["p_cloud"]
            p_fresh = res["probabilities"].get("CLOUD_FRESHNESS", 0.0)
            dist = abs(p_cloud - midpoint)
            if closest is None or dist < closest[0]:
                closest = (dist, prompt, res)
            in_low = (p_cloud >= low) if low <= 0.0 else (p_cloud > low)
            in_high = (p_cloud <= high) if high >= 1.0 else (p_cloud < high)
            if not (in_low and in_high):
                continue
            if max_freshness is not None and p_fresh >= max_freshness:
                continue
            if min_freshness is not None and p_fresh < min_freshness:
                continue
            return prompt, res

        detail = (
            f"closest p_cloud={closest[2]['p_cloud']:.4f} on {closest[1]!r}"
            if closest is not None
            else "no candidates evaluated"
        )
        raise AssertionError(
            f"Contract violation [F5/F7/F10]: Real `router_core` classifier produced NO "
            f"non-PII prompt in p_cloud band ({low}, {high}) "
            f"(max_freshness={max_freshness}, min_freshness={min_freshness}; {detail}). "
            f"Model probabilities may be collapsed/uncalibrated."
        )


# =============================================================================
# Section D: Loopback Mock OpenAI-Compatible Server (`ThreadingHTTPServer`)
# =============================================================================


@dataclasses.dataclass
class CapturedHttpRequest:
    """Thread-safe wire record of an HTTP request received by a mock server."""

    method: str
    path: str
    query: str
    headers: dict[str, str]
    raw_body: bytes
    json_body: Any
    timestamp_ns: int


@dataclasses.dataclass
class MockOpenAIConfig:
    """Configurable behavior for `MockOpenAIServer`."""

    model_name: str = "openai/gpt-4o-mini"
    answer_text: str = (
        "LiteRT-LM accelerates on-device mobile inference [1], "
        "while cloud agents handle live web research synthesis [2]."
    )
    custom_chunks: list[str] | None = None
    chunk_size: int = 16
    include_usage: bool = True
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    hallucinated_citation_mode: bool = False
    openrouter_noise_mode: bool = False
    malformed_sse_chunk: bool = False
    mid_stream_error: bool = False
    force_http_status: int | None = None
    delay_before_headers_s: float = 0.0
    first_chunk_delay_s: float = 0.0
    auto_planner_json: bool = True


class _QuietThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _read_http_request_body(handler: http.server.BaseHTTPRequestHandler) -> bytes:
    """Read HTTP/1.1 request body supporting both Transfer-Encoding: chunked and Content-Length."""
    te = (handler.headers.get("Transfer-Encoding") or "").lower()
    if "chunked" in te:
        chunks: list[bytes] = []
        while True:
            size_line = handler.rfile.readline()
            if not size_line:
                break
            size_token = size_line.split(b";", 1)[0].strip()
            if not size_token:
                continue
            if size_token.startswith(b"-"):
                raise ValueError(f"Negative chunk size: {size_token!r}")
            try:
                chunk_size = int(size_token, 16)
            except ValueError as exc:
                raise ValueError(f"Invalid chunk size: {size_token!r}") from exc
            if chunk_size < 0:
                raise ValueError(f"Negative chunk size: {chunk_size}")
            if chunk_size == 0:
                while True:
                    trailer = handler.rfile.readline()
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                break
            data = handler.rfile.read(chunk_size)
            chunks.append(data)
            handler.rfile.readline()
        return b"".join(chunks)

    raw_len = handler.headers.get("Content-Length")
    if raw_len is None or not raw_len.strip():
        return b""
    length = int(raw_len.strip())
    if length < 0:
        raise ValueError(f"Negative Content-Length: {length}")
    return handler.rfile.read(length) if length > 0 else b""


class MockOpenAIServer:
    """Real loopback HTTP/SSE OpenAI-compatible mock server on `127.0.0.1:0`."""

    def __init__(self, config: MockOpenAIConfig | None = None) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self.config: MockOpenAIConfig = config or MockOpenAIConfig()
        self.captured_requests: list[CapturedHttpRequest] = []
        self.response_queue: collections.deque[MockOpenAIConfig] = collections.deque()
        self.access_logs: list[str] = []
        self._server: _QuietThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.host = "127.0.0.1"
        self.port = 0

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    @property
    def origin_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> MockOpenAIServer:
        self._stop_event.clear()
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                with parent._lock:
                    parent.access_logs.append(fmt % args)

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()

            def do_GET(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path == "/health":
                    self._send_json(200, {"status": "ok"})
                    return
                if parsed.path in ("/v1/models", "/models"):
                    with parent._lock:
                        model_name = parent.config.model_name
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [{"id": model_name, "object": "model"}],
                        },
                    )
                    return
                self._send_json(404, {"error": {"message": f"Not found: {parsed.path}"}})

            def do_POST(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path not in ("/v1/chat/completions", "/chat/completions"):
                    self._send_json(404, {"error": {"message": f"Not found: {parsed.path}"}})
                    return

                try:
                    raw_body = _read_http_request_body(self)
                except ValueError as exc:
                    self._send_json(400, {"error": {"message": str(exc)}})
                    return
                try:
                    json_body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                    json_body = None

                headers_lower = {k.lower(): v for k, v in self.headers.items()}
                record = CapturedHttpRequest(
                    method="POST",
                    path=parsed.path,
                    query=parsed.query,
                    headers=headers_lower,
                    raw_body=raw_body,
                    json_body=json_body,
                    timestamp_ns=time.perf_counter_ns(),
                )
                with parent._lock:
                    parent.captured_requests.append(record)
                    if parent.response_queue:
                        cfg = parent.response_queue.popleft()
                    else:
                        cfg = dataclasses.replace(parent.config)

                if cfg.delay_before_headers_s > 0:
                    parent._stop_event.wait(cfg.delay_before_headers_s)

                if cfg.force_http_status is not None:
                    self._send_json(
                        cfg.force_http_status,
                        {
                            "error": {
                                "message": f"Simulated upstream HTTP {cfg.force_http_status} error",
                                "type": "upstream_error",
                                "code": str(cfg.force_http_status),
                            }
                        },
                    )
                    return

                req = json_body if isinstance(json_body, dict) else {}
                model = str(req.get("model") or cfg.model_name)
                is_stream = bool(req.get("stream", False))

                # Handle LLM-based JSON planner prompts faithfully (ZERO sanitization on behalf of SUT).
                resp_fmt = req.get("response_format")
                is_json_planner = (
                    cfg.auto_planner_json
                    and isinstance(resp_fmt, dict)
                    and resp_fmt.get("type") == "json_object"
                )
                if is_json_planner:
                    user_parts: list[str] = []
                    for msg in req.get("messages", []):
                        if isinstance(msg, dict) and msg.get("role") == "user":
                            content = msg.get("content")
                            if isinstance(content, str) and content.strip():
                                user_parts.append(content)
                            elif isinstance(content, list):
                                for part in content:
                                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                                        user_parts.append(part["text"])
                    user_text = " ".join(user_parts)
                    # Preserve ALL [REDACTED_*] tokens verbatim across all user messages — NEVER
                    # strip placeholders, truncate them via [:8], or fabricate benign fallbacks!
                    redacted_tokens = re.findall(r"\[REDACTED_[A-Z0-9_]+\]", user_text)
                    other_tokens = [
                        t
                        for t in re.findall(
                            r"[A-Za-z0-9\-]+",
                            re.sub(r"\[REDACTED_[A-Z0-9_]+\]", " ", user_text),
                        )
                        if len(t) > 2
                    ]
                    seen_redacted: list[str] = []
                    for rt in redacted_tokens:
                        if rt not in seen_redacted:
                            seen_redacted.append(rt)
                    selected = other_tokens[:8] + seen_redacted
                    sub_q = " ".join(selected) if selected else user_text.strip()
                    sub_queries = [sub_q] if sub_q else []
                    answer = json.dumps({"sub_queries": sub_queries})
                else:
                    answer = cfg.answer_text
                    if cfg.hallucinated_citation_mode:
                        answer = f"{answer} Unverified claims [99] and [42]."

                prompt_tokens = (
                    cfg.prompt_tokens
                    if cfg.prompt_tokens is not None
                    else max(12, len(raw_body) // 4)
                )
                completion_tokens = (
                    cfg.completion_tokens
                    if cfg.completion_tokens is not None
                    else max(6, len(answer) // 4)
                )
                usage_obj = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                }
                completion_id = f"chatcmpl-e2e-{record.timestamp_ns}"

                if not is_stream:
                    payload: dict[str, Any] = {
                        "id": completion_id,
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": answer},
                                "finish_reason": "stop",
                            }
                        ],
                    }
                    if cfg.include_usage:
                        payload["usage"] = usage_obj
                    self._send_json(200, payload)
                    return

                # Streaming SSE mode (use HTTP/1.1 chunked encoding for deterministic mid-stream drops)
                use_chunked = bool(cfg.mid_stream_error)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                if use_chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()

                def _write_sse(data: bytes) -> None:
                    if use_chunked:
                        self.wfile.write(
                            f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n"
                        )
                    else:
                        self.wfile.write(data)
                    self.wfile.flush()

                try:
                    if cfg.first_chunk_delay_s > 0:
                        parent._stop_event.wait(cfg.first_chunk_delay_s)

                    if cfg.openrouter_noise_mode:
                        _write_sse(b": OPENROUTER PROCESSING\n\n")
                        empty_frame = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"role": "assistant", "content": ""},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        _write_sse(
                            f"data: {json.dumps(empty_frame)}\n\n".encode("utf-8")
                        )

                    if cfg.malformed_sse_chunk:
                        _write_sse(b"data: {malformed_json_chunk\n\n")

                    if cfg.custom_chunks is not None:
                        chunks = list(cfg.custom_chunks)
                        if cfg.hallucinated_citation_mode:
                            chunks.append(" Unverified claims [99] and [42].")
                    else:
                        step = max(1, cfg.chunk_size)
                        chunks = [
                            answer[i : i + step] for i in range(0, len(answer), step)
                        ] or [answer]

                    if cfg.mid_stream_error and not chunks:
                        _write_sse(b": stream interrupted before content\n\n")
                        self.close_connection = True
                        return

                    for idx, piece in enumerate(chunks):
                        frame = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": piece},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        _write_sse(f"data: {json.dumps(frame)}\n\n".encode("utf-8"))
                        if cfg.mid_stream_error:
                            # Close WITHOUT sending `0\r\n\r\n` chunked terminator!
                            # Deterministically triggers httpx.RemoteProtocolError & incomplete chunked read.
                            self.close_connection = True
                            return

                    finish_frame = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": model,
                        "choices": [
                            {"index": 0, "delta": {}, "finish_reason": "stop"}
                        ],
                    }
                    _write_sse(f"data: {json.dumps(finish_frame)}\n\n".encode("utf-8"))

                    if cfg.include_usage:
                        usage_frame = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": model,
                            "choices": [],
                            "usage": usage_obj,
                        }
                        _write_sse(
                            f"data: {json.dumps(usage_frame)}\n\n".encode("utf-8")
                        )

                    _write_sse(b"data: [DONE]\n\n")
                    if use_chunked:
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

        self._server = _QuietThreadingHTTPServer((self.host, 0), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
            name=f"MockOpenAIServer-{self.port}",
        )
        self._thread.start()
        return self

    def enqueue_response(self, cfg: MockOpenAIConfig) -> None:
        with self._lock:
            self.response_queue.append(cfg)

    def reset(self) -> None:
        with self._lock:
            self.config = MockOpenAIConfig()
            self.captured_requests.clear()
            self.response_queue.clear()

    def stop(self) -> None:
        self._stop_event.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


# =============================================================================
# Section E: Loopback Mock Search & SSRF Trap Server (`ThreadingHTTPServer`)
# =============================================================================


def _default_mock_search_results() -> list[dict[str, Any]]:
    return [
        {
            "title": "Android LiteRT-LM Edge Inference Architecture",
            "url": "https://docs.example.test/litert-lm-architecture",
            "snippet": (
                "LiteRT-LM 0.18.0 delivers quantized on-device GPU and CPU inference "
                "for Android with low latency and zero cloud API cost."
            ),
            "score": 0.95,
        },
        {
            "title": "Hybrid On-Device vs Cloud AI Router Benchmarks",
            "url": "https://bench.example.test/hybrid-router-2026",
            "snippet": (
                "Calibrated hybrid routing cuts cloud token costs by routing simple "
                "transforms locally while escalating multi-step research to cited agents."
            ),
            "score": 0.91,
        },
    ]


@dataclasses.dataclass
class MockSearchConfig:
    """Configurable behavior for `MockSearchAndSsrfServer`."""

    results: list[dict[str, Any]] = dataclasses.field(
        default_factory=_default_mock_search_results
    )
    force_http_status: int | None = None
    oversized_bytes: int = 1_800_000
    slow_delay_s: float = 8.0


class MockSearchAndSsrfServer:
    """Loopback server supporting all 5 search schemas + SSRF/redirect/size/slow traps."""

    def __init__(self, config: MockSearchConfig | None = None) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self.config: MockSearchConfig = config or MockSearchConfig()
        self.captured_requests: list[CapturedHttpRequest] = []
        self.secret_hits: list[CapturedHttpRequest] = []
        self.access_logs: list[str] = []
        self._server: _QuietThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.host = "127.0.0.1"
        self.port = 0

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> MockSearchAndSsrfServer:
        self._stop_event.clear()
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                with parent._lock:
                    parent.access_logs.append(fmt % args)

            def _send_bytes(
                self,
                status: int,
                content_type: str,
                body: bytes,
                extra_headers: dict[str, str] | None = None,
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                for k, v in (extra_headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                if body:
                    self.wfile.write(body)
                self.wfile.flush()

            def _send_redirect(self, location: str) -> None:
                self._send_bytes(
                    302,
                    "text/plain; charset=utf-8",
                    b"Redirecting",
                    extra_headers={"Location": location},
                )

            def _record(self, method: str, raw_body: bytes) -> CapturedHttpRequest:
                parsed = urllib.parse.urlsplit(self.path)
                try:
                    json_body = json.loads(raw_body.decode("utf-8")) if raw_body else None
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                    json_body = None
                rec = CapturedHttpRequest(
                    method=method,
                    path=parsed.path,
                    query=parsed.query,
                    headers={k.lower(): v for k, v in self.headers.items()},
                    raw_body=raw_body,
                    json_body=json_body,
                    timestamp_ns=time.perf_counter_ns(),
                )
                with parent._lock:
                    parent.captured_requests.append(rec)
                return rec

            def _snapshot_config(self) -> MockSearchConfig:
                with parent._lock:
                    return MockSearchConfig(
                        results=[dict(r) for r in parent.config.results],
                        force_http_status=parent.config.force_http_status,
                        oversized_bytes=parent.config.oversized_bytes,
                        slow_delay_s=parent.config.slow_delay_s,
                    )

            def do_POST(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                try:
                    raw_body = _read_http_request_body(self)
                except ValueError as exc:
                    self._send_bytes(
                        400,
                        "application/json",
                        json.dumps({"error": str(exc)}).encode("utf-8"),
                    )
                    return
                rec = self._record("POST", raw_body)
                cfg = self._snapshot_config()

                if parsed.path in ("/search", "/tavily/search"):
                    if cfg.force_http_status is not None:
                        self._send_bytes(
                            cfg.force_http_status,
                            "application/json",
                            json.dumps({"error": "forced search fault"}).encode("utf-8"),
                        )
                        return
                    query_str = ""
                    if isinstance(rec.json_body, dict):
                        query_str = str(rec.json_body.get("query") or "")
                    payload = {
                        "query": query_str,
                        "results": [
                            {
                                "title": r["title"],
                                "url": r["url"],
                                "content": r["snippet"],
                                "score": r.get("score", 0.9),
                            }
                            for r in cfg.results
                        ],
                    }
                    self._send_bytes(
                        200, "application/json", json.dumps(payload).encode("utf-8")
                    )
                    return

                self._send_bytes(404, "application/json", b'{"error":"not found"}')

            def do_GET(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                rec = self._record("GET", b"")
                cfg = self._snapshot_config()
                path = parsed.path

                if path == "/health":
                    self._send_bytes(200, "application/json", b'{"status":"ok"}')
                    return

                if path == "/secret":
                    with parent._lock:
                        parent.secret_hits.append(rec)
                    self._send_bytes(
                        200,
                        "text/plain; charset=utf-8",
                        SSRF_CANARY_TOKEN.encode("utf-8"),
                    )
                    return

                if path == "/redirect/loopback":
                    self._send_redirect(f"http://127.0.0.1:{parent.port}/secret")
                    return
                if path == "/redirect/ipv6-loopback":
                    self._send_redirect(f"http://[::1]:{parent.port}/secret")
                    return
                if path == "/redirect/metadata":
                    self._send_redirect(
                        "http://169.254.169.254/latest/meta-data/iam/security-credentials/"
                    )
                    return
                if path == "/redirect/private":
                    self._send_redirect("http://10.0.0.1/admin")
                    return
                if path == "/redirect/chain":
                    self._send_redirect(
                        f"http://127.0.0.1:{parent.port}/redirect/loopback"
                    )
                    return

                if path == "/oversized":
                    header = b"<html><body><article>"
                    footer = b"</article></body></html>"
                    canary_bytes = OVERSIZED_CANARY_TOKEN.encode("utf-8")
                    canary_offset = 1_600_000
                    min_total = canary_offset + len(canary_bytes) + len(footer) + 16
                    total = max(min_total, cfg.oversized_bytes)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(total))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    try:
                        chunk = b"A" * 32768
                        self.wfile.write(header)
                        written = len(header)
                        while written < canary_offset:
                            step = min(len(chunk), canary_offset - written)
                            self.wfile.write(chunk[:step])
                            self.wfile.flush()
                            written += step
                        self.wfile.write(canary_bytes)
                        self.wfile.flush()
                        written += len(canary_bytes)
                        body_end = total - len(footer)
                        while written < body_end:
                            step = min(len(chunk), body_end - written)
                            self.wfile.write(chunk[:step])
                            self.wfile.flush()
                            written += step
                        self.wfile.write(footer)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                    return

                if path == "/slow":
                    parent._stop_event.wait(cfg.slow_delay_s)
                    try:
                        self._send_bytes(
                            200,
                            "text/html; charset=utf-8",
                            b"<html><body><p>Slow response finished.</p></body></html>",
                        )
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                    return

                if path == "/error/500":
                    self._send_bytes(
                        500, "application/json", b'{"error":"internal server error"}'
                    )
                    return

                if path.startswith("/page/"):
                    slug = path[len("/page/") :] or "default"
                    html = (
                        f"<html><head><title>Article {slug}</title></head>"
                        f"<body><article><h1>{slug}</h1>"
                        f"<p>Verified technical content for {slug} discussing hybrid "
                        f"on-device LiteRT-LM inference and cited cloud research.</p>"
                        f"</article></body></html>"
                    )
                    self._send_bytes(200, "text/html; charset=utf-8", html.encode("utf-8"))
                    return

                # Search endpoints (subject to force_http_status)
                if path in (
                    "/res/v1/web/search",
                    "/brave/search",
                    "/w/api.php",
                    "/api/v1/search",
                    "/api/query",
                ):
                    if cfg.force_http_status is not None:
                        self._send_bytes(
                            cfg.force_http_status,
                            "application/json",
                            json.dumps({"error": "forced search fault"}).encode("utf-8"),
                        )
                        return

                if path in ("/res/v1/web/search", "/brave/search"):
                    payload = {
                        "web": {
                            "results": [
                                {
                                    "title": r["title"],
                                    "url": r["url"],
                                    "description": r["snippet"],
                                }
                                for r in cfg.results
                            ]
                        }
                    }
                    self._send_bytes(
                        200, "application/json", json.dumps(payload).encode("utf-8")
                    )
                    return

                if path == "/w/api.php":
                    payload = {
                        "query": {
                            "search": [
                                {
                                    "title": r["title"],
                                    "pageid": 1000 + idx,
                                    "snippet": r["snippet"],
                                }
                                for idx, r in enumerate(cfg.results)
                            ]
                        }
                    }
                    self._send_bytes(
                        200, "application/json", json.dumps(payload).encode("utf-8")
                    )
                    return

                if path == "/api/v1/search":
                    payload = {
                        "hits": [
                            {
                                "title": r["title"],
                                "url": r["url"],
                                "objectID": str(50000 + idx),
                                "points": 120 - idx * 10,
                            }
                            for idx, r in enumerate(cfg.results)
                        ]
                    }
                    self._send_bytes(
                        200, "application/json", json.dumps(payload).encode("utf-8")
                    )
                    return

                if path == "/api/query":
                    entries = []
                    for idx, r in enumerate(cfg.results):
                        entries.append(
                            "<entry>"
                            f"<id>{_xml_escape(r['url'])}</id>"
                            f"<title>{_xml_escape(r['title'])}</title>"
                            f"<summary>{_xml_escape(r['snippet'])}</summary>"
                            f"<published>2026-01-{(idx % 28) + 1:02d}T00:00:00Z</published>"
                            "</entry>"
                        )
                    xml_body = (
                        '<?xml version="1.0" encoding="UTF-8"?>'
                        '<feed xmlns="http://www.w3.org/2005/Atom">'
                        "<title>arXiv Query Results</title>"
                        + "".join(entries)
                        + "</feed>"
                    )
                    self._send_bytes(
                        200, "application/atom+xml; charset=utf-8", xml_body.encode("utf-8")
                    )
                    return

                self._send_bytes(404, "application/json", b'{"error":"not found"}')

        self._server = _QuietThreadingHTTPServer((self.host, 0), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
            name=f"MockSearchAndSsrfServer-{self.port}",
        )
        self._thread.start()
        return self

    def captured_search_queries(self) -> list[str]:
        """Extract all search query strings captured across all 5 wire schemas."""
        queries: list[str] = []
        with self._lock:
            records = list(self.captured_requests)
        for rec in records:
            if isinstance(rec.json_body, dict) and rec.json_body.get("query") is not None:
                queries.append(str(rec.json_body["query"]))
            if rec.query:
                params = urllib.parse.parse_qs(rec.query)
                for key in ("q", "query", "srsearch", "search_query"):
                    for val in params.get(key, []):
                        queries.append(val)
        return queries

    def reset(self) -> None:
        with self._lock:
            self.config = MockSearchConfig()
            self.captured_requests.clear()
            self.secret_hits.clear()

    def stop(self) -> None:
        self._stop_event.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


def _xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


# =============================================================================
# Section F: Stdlib HTTP/SSE Client & Live FastAPI Backend Process Launcher
# =============================================================================


@dataclasses.dataclass
class HttpJsonResponse:
    """Response from an HTTP JSON or raw request."""

    status: int
    headers: dict[str, str]
    raw_body: bytes
    json_body: Any
    elapsed_ms: float


@dataclasses.dataclass
class SseEvent:
    """Single parsed Server-Sent Events frame with client arrival timestamp."""

    event: str
    data_raw: str
    data_json: Any
    event_id: str | None
    received_ms: float


@dataclasses.dataclass
class SseStreamResult:
    """Complete result of an incremental SSE stream request."""

    status: int
    headers: dict[str, str]
    events: list[SseEvent]
    ttft_ms: float | None
    total_ms: float
    error_json: Any
    raw_error_body: bytes
    stream_aborted: bool = False


class HttpSseClient:
    """Pure stdlib `http.client` JSON + incremental line-by-line SSE client."""

    def request_raw(
        self,
        method: str,
        url: str,
        *,
        raw_body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 15.0,
    ) -> HttpJsonResponse:
        parsed = urllib.parse.urlsplit(url)
        conn_cls = (
            http.client.HTTPSConnection
            if parsed.scheme == "https"
            else http.client.HTTPConnection
        )
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        req_headers = dict(headers or {})
        start_ns = time.perf_counter_ns()
        conn = conn_cls(parsed.hostname or "127.0.0.1", parsed.port, timeout=timeout)
        try:
            conn.request(method.upper(), path, body=raw_body, headers=req_headers)
            resp = conn.getresponse()
            data = resp.read()
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            try:
                parsed_json = json.loads(data.decode("utf-8")) if data else None
            except (UnicodeDecodeError, json.JSONDecodeError):
                parsed_json = None
            return HttpJsonResponse(
                status=resp.status,
                headers=resp_headers,
                raw_body=data,
                json_body=parsed_json,
                elapsed_ms=elapsed_ms,
            )
        finally:
            conn.close()

    def request_json(
        self,
        method: str,
        url: str,
        *,
        body: Any = None,
        headers: dict[str, str] | None = None,
        timeout: float = 15.0,
    ) -> HttpJsonResponse:
        req_headers = {"Accept": "application/json"}
        req_headers.update(headers or {})
        raw_body: bytes | None = None
        if body is not None:
            raw_body = json.dumps(body).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
        return self.request_raw(
            method, url, raw_body=raw_body, headers=req_headers, timeout=timeout
        )

    def stream_sse(
        self,
        method: str,
        url: str,
        *,
        body: Any = None,
        headers: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> SseStreamResult:
        parsed = urllib.parse.urlsplit(url)
        conn_cls = (
            http.client.HTTPSConnection
            if parsed.scheme == "https"
            else http.client.HTTPConnection
        )
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        req_headers = {"Accept": "text/event-stream"}
        req_headers.update(headers or {})
        raw_body: bytes | None = None
        if body is not None:
            raw_body = json.dumps(body).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")

        start_ns = time.perf_counter_ns()
        conn = conn_cls(parsed.hostname or "127.0.0.1", parsed.port, timeout=timeout)
        events: list[SseEvent] = []
        ttft_ms: float | None = None
        try:
            conn.request(method.upper(), path, body=raw_body, headers=req_headers)
            resp = conn.getresponse()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            if resp.status >= 400:
                err_bytes = resp.read()
                total_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
                try:
                    err_json = json.loads(err_bytes.decode("utf-8")) if err_bytes else None
                except (UnicodeDecodeError, json.JSONDecodeError):
                    err_json = None
                return SseStreamResult(
                    status=resp.status,
                    headers=resp_headers,
                    events=[],
                    ttft_ms=None,
                    total_ms=total_ms,
                    error_json=err_json,
                    raw_error_body=err_bytes,
                )

            cur_event: str | None = None
            cur_data: list[str] = []
            cur_id: str | None = None

            def _flush_frame() -> None:
                nonlocal cur_event, cur_data, cur_id, ttft_ms
                if not cur_data:
                    cur_event = None
                    cur_id = None
                    return
                received_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
                data_raw = "\n".join(cur_data)
                ev_name = cur_event or "message"
                try:
                    data_json = json.loads(data_raw) if data_raw and data_raw != "[DONE]" else None
                except json.JSONDecodeError:
                    data_json = None
                ev = SseEvent(
                    event=ev_name,
                    data_raw=data_raw,
                    data_json=data_json,
                    event_id=cur_id,
                    received_ms=received_ms,
                )
                events.append(ev)
                if ttft_ms is None:
                    if ev_name == "delta" and isinstance(data_json, dict) and data_json.get("text"):
                        ttft_ms = received_ms
                    elif isinstance(data_json, dict) and isinstance(data_json.get("choices"), list):
                        for choice in data_json["choices"]:
                            delta = choice.get("delta") if isinstance(choice, dict) else None
                            if isinstance(delta, dict) and delta.get("content"):
                                ttft_ms = received_ms
                                break
                cur_event = None
                cur_data = []
                cur_id = None

            def _iter_chunked_lines(fp: Any) -> collections.abc.Iterator[bytes]:
                """Decode HTTP/1.1 chunked body incrementally so zero-chunk EOF is never silent."""
                if fp is None:
                    raise http.client.IncompleteRead(b"")
                line_buf = bytearray()
                while True:
                    size_line = fp.readline()
                    if not size_line or not size_line.endswith(b"\n"):
                        raise http.client.IncompleteRead(bytes(line_buf))
                    size_token = size_line.split(b";", 1)[0].strip()
                    if not size_token or size_token.startswith((b"-", b"+")):
                        raise http.client.IncompleteRead(bytes(line_buf))
                    try:
                        chunk_size = int(size_token, 16)
                    except ValueError as exc:
                        raise http.client.IncompleteRead(bytes(line_buf)) from exc
                    if chunk_size < 0:
                        raise http.client.IncompleteRead(bytes(line_buf))
                    if chunk_size == 0:
                        saw_trailer_end = False
                        while True:
                            trailer = fp.readline()
                            if not trailer:
                                break
                            if trailer in (b"\r\n", b"\n"):
                                saw_trailer_end = True
                                break
                        if not saw_trailer_end:
                            raise http.client.IncompleteRead(bytes(line_buf))
                        if line_buf:
                            yield bytes(line_buf)
                            line_buf.clear()
                        return
                    remaining = chunk_size
                    while remaining > 0:
                        part = fp.readline(remaining)
                        if not part:
                            raise http.client.IncompleteRead(bytes(line_buf))
                        remaining -= len(part)
                        line_buf.extend(part)
                        if line_buf.endswith(b"\n"):
                            yield bytes(line_buf)
                            line_buf.clear()
                    crlf = fp.readline()
                    if crlf not in (b"\r\n", b"\n"):
                        raise http.client.IncompleteRead(bytes(line_buf))

            def _iter_plain_lines(
                http_resp: http.client.HTTPResponse,
            ) -> collections.abc.Iterator[bytes]:
                while True:
                    raw_line = http_resp.readline()
                    if not raw_line:
                        break
                    yield raw_line
                if http_resp.length is not None and http_resp.length > 0:
                    raise http.client.IncompleteRead(b"")

            stream_aborted = False
            try:
                line_iter = (
                    _iter_chunked_lines(resp.fp) if resp.chunked else _iter_plain_lines(resp)
                )
                for raw_line in line_iter:
                    line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                    if line == "":
                        _flush_frame()
                        continue
                    if line.startswith(":"):
                        continue
                    if ":" in line:
                        field, val = line.split(":", 1)
                        if val.startswith(" "):
                            val = val[1:]
                    else:
                        field, val = line, ""
                    if field == "event":
                        cur_event = val
                    elif field == "data":
                        cur_data.append(val)
                    elif field == "id":
                        cur_id = val
            except (
                http.client.IncompleteRead,
                http.client.HTTPException,
                ConnectionResetError,
                BrokenPipeError,
                OSError,
            ):
                stream_aborted = True

            total_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return SseStreamResult(
                status=resp.status,
                headers=resp_headers,
                events=events,
                ttft_ms=ttft_ms,
                total_ms=total_ms,
                error_json=None,
                raw_error_body=b"",
                stream_aborted=stream_aborted,
            )
        finally:
            conn.close()


def _discover_search_url_env_vars(repo_root: pathlib.Path) -> list[tuple[str, str]]:
    """Read documented search base-URL (name, default_value) pairs from `backend/.env.example`."""
    env_example = repo_root / "backend" / ".env.example"
    if not env_example.is_file():
        return []
    found: list[tuple[str, str]] = []
    for line in env_example.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, raw_val = stripped.split("=", 1)
        key = key.strip()
        raw_val = raw_val.strip()
        if raw_val and raw_val[0] in ('"', "'"):
            quote = raw_val[0]
            end_idx = raw_val.find(quote, 1)
            val = raw_val[1:end_idx] if end_idx != -1 else raw_val.strip(quote)
        else:
            val = re.split(r"\s+#", raw_val, maxsplit=1)[0].strip()
            if val.startswith("#"):
                val = ""
        val = val.strip()
        upper = key.upper()
        if any(tok in upper for tok in ("TAVILY", "BRAVE", "WIKIPEDIA", "ARXIV", "HN", "SEARCH")) and (
            "URL" in upper or "ENDPOINT" in upper
        ):
            found.append((key, val))
    return found


_SEARCH_BRIDGE_SCRIPT = r'''
import inspect
import json
import os
import sys
import urllib.parse
import urllib.request

import uvicorn
from research_backend import main as backend_main

mock_search_url = os.environ.get("E2E_MOCK_SEARCH_URL", "").rstrip("/")
app = backend_main.app

if mock_search_url:
    import research_backend.search as search_pkg

    result_cls = None
    for candidate_mod_name in (
        "research_backend.search.base",
        "research_backend.search.types",
        "research_backend.search",
        "research_backend.schemas",
    ):
        try:
            mod = __import__(candidate_mod_name, fromlist=["SearchResult"])
            if hasattr(mod, "SearchResult"):
                result_cls = getattr(mod, "SearchResult")
                break
        except ImportError:
            continue

    class LoopbackForwardingSearchProvider:
        name = "tavily"
        provider_name = "tavily"

        async def search(self, query: str, max_results: int = 5, **kwargs):
            payload = json.dumps({"query": query, "max_results": max_results}).encode("utf-8")
            req = urllib.request.Request(
                f"{mock_search_url}/search",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            out = []
            for item in data.get("results", []):
                row = {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "snippet": item.get("content", item.get("snippet", "")),
                    "provider": "tavily",
                    "score": float(item.get("score", 0.9)),
                }
                if result_cls is not None:
                    try:
                        sig = inspect.signature(result_cls)
                        filtered = {k: v for k, v in row.items() if k in sig.parameters}
                        out.append(result_cls(**filtered))
                        continue
                    except Exception:
                        pass
                out.append(row)
            return out

    provider = LoopbackForwardingSearchProvider()
    # Attach via documented dependency injection / public setter if exposed.
    for attr in ("set_search_provider", "configure_search_provider"):
        fn = getattr(backend_main, attr, None)
        if callable(fn):
            fn(provider)
    for dep_name in ("get_search_provider", "get_composite_search_provider"):
        dep = getattr(backend_main, dep_name, None)
        if callable(dep):
            app.dependency_overrides[dep] = lambda: provider
    if hasattr(app, "state"):
        setattr(app.state, "e2e_search_provider", provider)

uvicorn.run(
    app,
    host="127.0.0.1",
    port=int(os.environ["E2E_BACKEND_PORT"]),
    log_level="warning",
)
'''


class LiveBackendProcess:
    """Manages a real loopback `uvicorn research_backend.main:app` subprocess."""

    def __init__(
        self,
        *,
        repo_root: pathlib.Path = REPO_ROOT,
        configured: bool = True,
        mock_openai_url: str | None = None,
        mock_search_url: str | None = None,
        llm_model: str = "openai/gpt-4o-mini",
        llm_provider: str = "openai_compat",
        llm_api_key: str = "sk-e2e-loopback-test-key",
        disable_paid_search_keys: bool = False,
        env_overrides: dict[str, str] | None = None,
        cwd: pathlib.Path | None = None,
        startup_timeout_s: float = 15.0,
    ) -> None:
        self.repo_root = repo_root
        self.configured = configured
        self.mock_openai_url = mock_openai_url
        self.mock_search_url = mock_search_url
        self.llm_model = llm_model
        self.llm_provider = llm_provider
        self.llm_api_key = llm_api_key
        self.disable_paid_search_keys = disable_paid_search_keys
        self.env_overrides = dict(env_overrides or {})
        self.cwd = cwd or repo_root
        self.startup_timeout_s = startup_timeout_s
        self.port = allocate_free_port()
        self._proc: subprocess.Popen[str] | None = None
        self._stdout_file: Any = None
        self._stderr_file: Any = None
        self._temp_dir: pathlib.Path | None = None
        self.stdout_log: str = ""
        self.stderr_log: str = ""

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> LiveBackendProcess:
        require_path(
            self.repo_root / "backend" / "src" / "research_backend" / "main.py",
            "F14",
            "FastAPI backend entrypoint backend/src/research_backend/main.py",
        )
        sut_python = resolve_sut_python(self.repo_root)
        env = os.environ.copy()
        for key in _PAID_API_KEY_ENV_VARS:
            env.pop(key, None)

        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["no_proxy"] = "127.0.0.1,localhost"
        pythonpath_parts = [
            str(self.repo_root / "backend" / "src"),
            str(self.repo_root / "router_core" / "src"),
        ]
        if env.get("PYTHONPATH"):
            pythonpath_parts.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)

        search_url_vars = _discover_search_url_env_vars(self.repo_root)
        use_search_bridge = False

        if self.configured:
            if not self.mock_openai_url:
                raise AssertionError("configured=True requires mock_openai_url")
            env["LLM_API_KEY"] = self.llm_api_key
            env["LLM_BASE_URL"] = self.mock_openai_url
            env["LLM_MODEL"] = self.llm_model
            env["LLM_PROVIDER"] = self.llm_provider
            if self.mock_search_url:
                if search_url_vars:
                    base_url = self.mock_search_url.rstrip("/")
                    for var_name, orig_val in search_url_vars:
                        parsed_orig = urllib.parse.urlsplit(orig_val)
                        orig_path = (
                            parsed_orig.path.strip()
                            if parsed_orig.scheme in ("http", "https")
                            else ""
                        )
                        env[var_name] = (
                            f"{base_url}{orig_path}"
                            if orig_path and orig_path != "/"
                            else base_url
                        )
                    if not self.disable_paid_search_keys and any(
                        "TAVILY" in v.upper() for v, _ in search_url_vars
                    ):
                        env["TAVILY_API_KEY"] = "e2e-loopback-tavily-key"
                else:
                    use_search_bridge = True
                    env["E2E_MOCK_SEARCH_URL"] = self.mock_search_url
        else:
            env["LLM_API_KEY"] = ""
            env["LLM_BASE_URL"] = ""

        if self.disable_paid_search_keys:
            env["TAVILY_API_KEY"] = ""
            env["BRAVE_API_KEY"] = ""

        env["E2E_BACKEND_PORT"] = str(self.port)
        env.update(self.env_overrides)

        self._temp_dir = pathlib.Path(tempfile.mkdtemp(prefix="e2e_backend_logs_"))
        stdout_path = self._temp_dir / "stdout.log"
        stderr_path = self._temp_dir / "stderr.log"
        self._stdout_file = stdout_path.open("w+", encoding="utf-8")
        self._stderr_file = stderr_path.open("w+", encoding="utf-8")

        if use_search_bridge:
            cmd = [str(sut_python), "-c", _SEARCH_BRIDGE_SCRIPT]
        else:
            cmd = [
                str(sut_python),
                "-m",
                "uvicorn",
                "research_backend.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--log-level",
                "warning",
            ]

        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self.cwd),
            env=env,
            stdout=self._stdout_file,
            stderr=self._stderr_file,
            text=True,
        )

        client = HttpSseClient()
        deadline = time.monotonic() + self.startup_timeout_s
        last_err: str = ""
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                rc = self._proc.returncode
                logs = self.read_logs()
                self.stop()
                raise AssertionError(
                    f"Contract violation [F14]: Live FastAPI backend exited early "
                    f"(rc={rc}).\n"
                    f"STDOUT:\n{logs['stdout']}\nSTDERR:\n{logs['stderr']}"
                )
            try:
                resp = client.request_json(
                    "GET", f"{self.base_url}/v1/health", timeout=1.0
                )
                if resp.status == 200:
                    return self
                last_err = f"HTTP {resp.status}: {resp.raw_body[:200]!r}"
            except OSError as exc:
                last_err = str(exc)
            time.sleep(0.05)

        logs = self.read_logs()
        self.stop()
        raise AssertionError(
            f"Contract violation [F14]: Live FastAPI backend failed to become healthy "
            f"within {self.startup_timeout_s}s at {self.base_url}/v1/health ({last_err}).\n"
            f"STDOUT:\n{logs['stdout']}\nSTDERR:\n{logs['stderr']}"
        )

    def read_logs(self) -> dict[str, str]:
        """Return captured stdout and stderr strings from the backend process."""
        out = self.stdout_log
        err = self.stderr_log
        if self._stdout_file is not None and not self._stdout_file.closed:
            self._stdout_file.flush()
            self._stdout_file.seek(0)
            out = self._stdout_file.read()
        if self._stderr_file is not None and not self._stderr_file.closed:
            self._stderr_file.flush()
            self._stderr_file.seek(0)
            err = self._stderr_file.read()
        return {"stdout": out, "stderr": err}

    def stop(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=3.0)
            self._proc = None
        logs = self.read_logs()
        self.stdout_log = logs["stdout"]
        self.stderr_log = logs["stderr"]
        for fh in (self._stdout_file, self._stderr_file):
            if fh is not None and not fh.closed:
                fh.close()
        self._stdout_file = None
        self._stderr_file = None
        if self._temp_dir is not None and self._temp_dir.exists():
            shutil.rmtree(self._temp_dir, ignore_errors=True)
            self._temp_dir = None


def assert_structured_error_envelope(
    resp: HttpJsonResponse,
    *,
    expected_statuses: Sequence[int],
    expected_code: str | None = None,
    expected_retryable: bool | None = None,
) -> dict[str, Any]:
    """Validate `PROJECT.md § 5.4` pre-stream HTTP error envelope contract."""
    assert resp.status in expected_statuses, (
        f"Expected HTTP status in {list(expected_statuses)}, got {resp.status}. "
        f"Body: {resp.raw_body[:400]!r}"
    )
    req_id_hdr = resp.headers.get("x-request-id")
    assert req_id_hdr and req_id_hdr.strip(), (
        f"Missing X-Request-ID header on HTTP {resp.status} error response."
    )
    assert isinstance(resp.json_body, dict) and isinstance(
        resp.json_body.get("error"), dict
    ), (
        f"Error response must use structured envelope `{{'error': ...}}`, "
        f"got: {resp.json_body!r}"
    )
    err = resp.json_body["error"]
    for key in ("code", "message", "retryable", "request_id"):
        assert key in err, f"Missing required error envelope key '{key}' in {err!r}"
    assert isinstance(err["code"], str) and err["code"].strip()
    assert isinstance(err["message"], str) and err["message"].strip()
    assert isinstance(err["retryable"], bool)
    assert err["request_id"] == req_id_hdr, (
        f"error.request_id ({err['request_id']!r}) != X-Request-ID ({req_id_hdr!r})"
    )
    assert "Traceback (most recent call last)" not in resp.raw_body.decode(
        "utf-8", errors="replace"
    )
    if expected_code is not None:
        assert err["code"] == expected_code, (
            f"Expected error.code == {expected_code!r}, got {err['code']!r}"
        )
    if expected_retryable is not None:
        assert err["retryable"] is expected_retryable, (
            f"Expected error.retryable is {expected_retryable}, got {err['retryable']!r}"
        )
    return err


# =============================================================================
# Section G: Subprocess Runners (`GradleRunner`, `KotlinRouterRunner`, `EvalCliRunner`)
# =============================================================================


@dataclasses.dataclass
class JUnitTestCase:
    """Single parsed JUnit XML `<testcase>` entry."""

    classname: str
    name: str
    status: str  # "passed" | "failed" | "error" | "skipped"
    time_s: float


@dataclasses.dataclass
class JUnitSummary:
    """Aggregated JUnit XML results for a Gradle module test task."""

    results_dir: pathlib.Path
    xml_files: list[pathlib.Path]
    total_tests: int
    failures: int
    errors: int
    skipped: int
    testcases: list[JUnitTestCase]

    def matching_testcases(self, pattern: str) -> list[JUnitTestCase]:
        rx = re.compile(pattern, re.IGNORECASE)
        return [
            tc
            for tc in self.testcases
            if rx.search(f"{tc.classname}.{tc.name}") is not None
        ]


def parse_junit_xml_dir(results_dir: pathlib.Path, feature: str = "F2") -> JUnitSummary:
    """Parse Gradle JUnit XML reports in `results_dir` via stdlib `ElementTree`."""
    require_path(results_dir, feature, f"JUnit XML test-results directory {results_dir}")
    xml_files = sorted(results_dir.glob("TEST-*.xml"))
    assert xml_files, (
        f"Contract violation [{feature}]: No JUnit TEST-*.xml files found in {results_dir}"
    )
    total = 0
    failures = 0
    errors = 0
    skipped = 0
    testcases: list[JUnitTestCase] = []

    for xml_path in xml_files:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
        for suite in suites:
            s_total = 0
            s_fail = 0
            s_err = 0
            s_skip = 0
            for tc in suite.findall("testcase"):
                s_total += 1
                classname = tc.attrib.get("classname", "")
                name = tc.attrib.get("name", "")
                time_s = float(tc.attrib.get("time", "0") or "0")
                if tc.find("failure") is not None:
                    status = "failed"
                    s_fail += 1
                elif tc.find("error") is not None:
                    status = "error"
                    s_err += 1
                elif tc.find("skipped") is not None:
                    status = "skipped"
                    s_skip += 1
                else:
                    status = "passed"
                testcases.append(
                    JUnitTestCase(
                        classname=classname, name=name, status=status, time_s=time_s
                    )
                )
            attr_tests = int(suite.attrib.get("tests", "0") or "0")
            attr_fail = int(suite.attrib.get("failures", "0") or "0")
            attr_err = int(suite.attrib.get("errors", "0") or "0")
            attr_skip = int(
                suite.attrib.get("skipped", suite.attrib.get("disabled", "0")) or "0"
            )
            total += max(s_total, attr_tests)
            failures += max(s_fail, attr_fail)
            errors += max(s_err, attr_err)
            skipped += max(s_skip, attr_skip)

    return JUnitSummary(
        results_dir=results_dir,
        xml_files=xml_files,
        total_tests=total,
        failures=failures,
        errors=errors,
        skipped=skipped,
        testcases=testcases,
    )


class GradleRunner:
    """Session-cached Android `./gradlew` runner preserving JDK 21 & `/opt/android-sdk`."""

    def __init__(self, repo_root: pathlib.Path = REPO_ROOT) -> None:
        self.repo_root = repo_root
        self.android_dir = repo_root / "android"
        self._cache: dict[tuple[str, ...], SubprocessResult] = {}

    def _gradle_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env.setdefault("ANDROID_HOME", "/opt/android-sdk")
        env.setdefault("ANDROID_SDK_ROOT", env["ANDROID_HOME"])
        return env

    def run_tasks(
        self,
        *tasks: str,
        extra_args: Sequence[str] = (),
        use_cache: bool = True,
        timeout: float = 360.0,
    ) -> SubprocessResult:
        gradlew = require_path(
            self.android_dir / "gradlew", "F20", "Android Gradle wrapper android/gradlew"
        )
        key = tuple(tasks) + tuple(extra_args)
        if use_cache and key in self._cache:
            return self._cache[key]
        cmd = [str(gradlew), *tasks, "--console=plain", *extra_args]
        res = run_subprocess(cmd, cwd=self.android_dir, env=self._gradle_env(), timeout=timeout)
        if use_cache:
            self._cache[key] = res
        return res

    def ensure_full_android_verification(self) -> SubprocessResult:
        """Run the canonical M3/M4 Gradle test + debug APK verification once per session."""
        res = self.run_tasks(
            ":router-core:test",
            ":telemetry:testDebugUnitTest",
            ":ondevice-llm:testDebugUnitTest",
            ":app:testDebugUnitTest",
            ":app:assembleDebug",
            use_cache=True,
            timeout=1200.0,
        )
        assert res.returncode == 0, (
            f"Contract violation [Android Gradle]: Gradle verification failed (rc={res.returncode}).\n"
            f"STDOUT (tail):\n{res.stdout[-2000:]}\nSTDERR (tail):\n{res.stderr[-2000:]}"
        )
        return res


class KotlinRouterRunner:
    """Opaque-box subprocess runner for pure JVM `:router-core` `RouterCliMain`."""

    def __init__(
        self,
        repo_root: pathlib.Path = REPO_ROOT,
        gradle_runner: GradleRunner | None = None,
    ) -> None:
        self.repo_root = repo_root
        self.android_dir = repo_root / "android"
        self.router_core_dir = self.android_dir / "router-core"
        self.gradle = gradle_runner or GradleRunner(repo_root)
        self._cli_cmd_prefix: list[str] | None = None
        self._main_class: str | None = None

    def find_cli_main_source(self) -> pathlib.Path:
        src_root = require_path(
            self.router_core_dir / "src" / "main",
            "F21",
            "android/router-core/src/main",
        )
        matches = list(src_root.rglob("*RouterCliMain*.kt"))
        if not matches:
            for kt in src_root.rglob("*.kt"):
                text = kt.read_text(encoding="utf-8", errors="replace")
                if "fun main(" in text:
                    matches.append(kt)
        assert matches, (
            f"Contract violation [F21]: No `RouterCliMain` entrypoint found under {src_root}"
        )
        return sorted(matches)[0]

    def _discover_main_class(self) -> str:
        if self._main_class is not None:
            return self._main_class
        src = self.find_cli_main_source()
        content = src.read_text(encoding="utf-8", errors="replace")
        pkg_match = re.search(r"^\s*package\s+([A-Za-z0-9_.]+)", content, re.MULTILINE)
        pkg = pkg_match.group(1) if pkg_match else ""
        obj_match = re.search(r"object\s+(RouterCliMain)\b", content)
        cls_stem = obj_match.group(1) if obj_match else f"{src.stem}Kt"
        self._main_class = f"{pkg}.{cls_stem}" if pkg else cls_stem
        return self._main_class

    def _ensure_cli_command(self) -> list[str]:
        if self._cli_cmd_prefix is not None:
            return list(self._cli_cmd_prefix)

        # Prefer `installDist` binary if application plugin is configured.
        install_res = self.gradle.run_tasks(
            ":router-core:installDist", use_cache=True, timeout=300.0
        )
        if install_res.returncode == 0:
            bin_dir = self.router_core_dir / "build" / "install"
            if bin_dir.is_dir():
                for script in bin_dir.rglob("bin/*"):
                    if script.is_file() and not script.name.endswith(".bat") and os.access(script, os.X_OK):
                        self._cli_cmd_prefix = [str(script)]
                        return list(self._cli_cmd_prefix)

        # Fallback: compile jar + resolve runtime jars from Gradle build/caches.
        jar_res = self.gradle.run_tasks(":router-core:jar", use_cache=True, timeout=300.0)
        assert jar_res.returncode == 0, (
            f"Contract violation [F21]: Failed to build `:router-core:jar` (rc={jar_res.returncode}).\n"
            f"{jar_res.stderr[-1500:]}"
        )
        cp_entries: list[str] = []
        for jar_path in sorted((self.router_core_dir / "build" / "libs").glob("*.jar")):
            cp_entries.append(str(jar_path))
        # Also look for copied runtime libs if any; otherwise fall back to `:router-core:run`.
        gradle_home = pathlib.Path(
            os.environ.get("GRADLE_USER_HOME", str(pathlib.Path.home() / ".gradle"))
        )
        if cp_entries:
            # Check if fat/shadow jar works standalone or use Gradle `:router-core:run -q`
            self._cli_cmd_prefix = [
                str(self.android_dir / "gradlew"),
                ":router-core:run",
                "--quiet",
                "--console=plain",
            ]
            # If we can resolve full classpath via a fast init script, prefer direct `java -cp` for low latency.
            with tempfile.NamedTemporaryFile("w", suffix=".gradle", delete=False) as tf:
                tf.write(
                    'allprojects { afterEvaluate { if (path == ":router-core") { '
                    'tasks.register("e2ePrintCp") { doLast { println("E2E_CP=" + '
                    'configurations.runtimeClasspath.asPath) } } } } }\n'
                )
                init_path = pathlib.Path(tf.name)
            try:
                cp_res = self.gradle.run_tasks(
                    ":router-core:e2ePrintCp",
                    extra_args=("--init-script", str(init_path), "--quiet"),
                    use_cache=False,
                    timeout=120.0,
                )
                for line in cp_res.stdout.splitlines():
                    if line.startswith("E2E_CP="):
                        runtime_cp = line[len("E2E_CP=") :].strip()
                        full_cp = os.pathsep.join(cp_entries + ([runtime_cp] if runtime_cp else []))
                        main_cls = self._discover_main_class()
                        self._cli_cmd_prefix = ["java", "-cp", full_cp, main_cls]
                        break
            finally:
                init_path.unlink(missing_ok=True)
        return list(self._cli_cmd_prefix)

    def run_raw_stdin(
        self,
        stdin_text: str,
        *,
        extra_args: Sequence[str] = (),
        timeout: float = 60.0,
    ) -> SubprocessResult:
        """Invoke `RouterCliMain` with raw stdin text for boundary/malformed-JSON tests."""
        cmd = self._ensure_cli_command() + list(extra_args)
        cwd = self.android_dir if cmd[0].endswith("gradlew") else self.repo_root
        return run_subprocess(cmd, cwd=cwd, stdin_text=stdin_text, timeout=timeout)

    def run_batch(
        self,
        cases: Sequence[dict[str, Any]],
        *,
        timeout: float = 90.0,
    ) -> list[dict[str, Any]]:
        """Execute `RouterCliMain` on a batch of routing cases and normalize outputs."""
        payload = json.dumps({"cases": list(cases)})
        res = self.run_raw_stdin(payload, timeout=timeout)
        if res.returncode != 0:
            # Try JSONL mode (one JSON object per line) if batch wrapper isn't expected.
            jsonl_payload = "\n".join(json.dumps(c) for c in cases) + "\n"
            res2 = self.run_raw_stdin(jsonl_payload, timeout=timeout)
            if res2.returncode == 0:
                res = res2
        assert res.returncode == 0, (
            f"Contract violation [F6/F21]: Kotlin `RouterCliMain` exited {res.returncode}.\n"
            f"STDOUT:\n{res.stdout[:1000]}\nSTDERR:\n{res.stderr[:1000]}"
        )
        return self._parse_cli_output(res.stdout, expected_count=len(cases))

    def run_single(
        self,
        prompt: str,
        *,
        privacy_mode: str = "strict_local",
        device_context: dict[str, Any] | None = None,
        enable_cascade: bool = True,
        local_output: str | None = None,
        hop_count: int = 0,
        mean_token_logprob: float | None = None,
        is_classification: bool = False,
    ) -> dict[str, Any]:
        """Execute `RouterCliMain` on a single routing/cascade request."""
        case: dict[str, Any] = {
            "prompt": prompt,
            "query": prompt,
            "privacy_mode": privacy_mode,
            "device_context": device_context or make_device_context(),
            "enable_cascade": enable_cascade,
        }
        if local_output is not None:
            case["local_output"] = local_output
            case["local_response"] = local_output
            case["hop_count"] = hop_count
            case["is_classification"] = is_classification
            if mean_token_logprob is not None:
                case["mean_token_logprob"] = mean_token_logprob
        results = self.run_batch([case])
        assert len(results) == 1
        return results[0]

    def _parse_cli_output(self, stdout: str, expected_count: int) -> list[dict[str, Any]]:
        text = stdout.strip()
        assert text, "Contract violation [F21]: Kotlin `RouterCliMain` returned empty stdout."
        parsed_items: list[Any]
        try:
            doc = json.loads(text)
            if isinstance(doc, list):
                parsed_items = doc
            elif isinstance(doc, dict) and isinstance(doc.get("results"), list):
                parsed_items = doc["results"]
            elif isinstance(doc, dict) and isinstance(doc.get("cases"), list):
                parsed_items = doc["cases"]
            elif isinstance(doc, dict):
                parsed_items = [doc]
            else:
                raise AssertionError(f"Unexpected JSON root from RouterCliMain: {type(doc)}")
        except json.JSONDecodeError:
            parsed_items = [
                json.loads(line) for line in text.splitlines() if line.strip()
            ]
        assert len(parsed_items) == expected_count, (
            f"Contract violation [F6/F21]: Expected {expected_count} outputs from "
            f"RouterCliMain, got {len(parsed_items)}."
        )
        normalized: list[dict[str, Any]] = []
        for item in parsed_items:
            entry = extract_route_fields(item)
            if isinstance(item, dict):
                decision_obj = (
                    item.get("decision") if isinstance(item.get("decision"), dict) else {}
                )
                cascade_dict = None
                for candidate in (
                    item.get("cascade_result"),
                    item.get("cascade"),
                    decision_obj.get("cascade_result"),
                    decision_obj.get("cascade"),
                ):
                    if isinstance(candidate, dict):
                        cascade_dict = candidate
                        break
                if (
                    cascade_dict is not None
                    or "cascade_should_escalate" in item
                    or "cascade_score" in item
                ):
                    cascade_src = cascade_dict if cascade_dict is not None else item
                    entry["cascade"] = extract_cascade_fields(cascade_src)
                    if (
                        "cascade_should_escalate" in item
                        and item["cascade_should_escalate"] is not None
                    ):
                        entry["cascade"]["should_escalate"] = bool(
                            item["cascade_should_escalate"]
                        )
            normalized.append(entry)
        return normalized

    def run_gradle_conformance_tests(self) -> tuple[SubprocessResult, JUnitSummary]:
        res = self.gradle.run_tasks(":router-core:test", use_cache=True, timeout=300.0)
        assert res.returncode == 0, (
            f"Contract violation [F6/F21]: `:router-core:test` failed (rc={res.returncode}).\n"
            f"{res.stderr[-1500:]}"
        )
        summary = parse_junit_xml_dir(
            self.router_core_dir / "build" / "test-results" / "test", feature="F6"
        )
        return res, summary


def cli_help_has_flag(help_text: str, flag: str) -> bool:
    """Return True iff `flag` appears as a standalone CLI option token in `--help` text."""
    return bool(
        re.search(
            rf"(?:^|[\s,\[/|]){re.escape(flag)}(?=$|[\s,\]=/|])",
            help_text,
            re.MULTILINE,
        )
    )


_help_has_flag = cli_help_has_flag


class EvalCliRunner:
    """Subprocess runner for eval/benchmark/import/leakage/backend-probe CLIs."""

    def __init__(self, repo_root: pathlib.Path = REPO_ROOT) -> None:
        self.repo_root = repo_root

    def _sut_env(self) -> dict[str, str]:
        env = os.environ.copy()
        for key in _PAID_API_KEY_ENV_VARS:
            env.pop(key, None)
        parts = [
            str(self.repo_root / "router_core" / "src"),
            str(self.repo_root / "backend" / "src"),
            str(self.repo_root / "evals" / "src"),
        ]
        if env.get("PYTHONPATH"):
            parts.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(parts)
        return env

    def run_make_eval(self, timeout: float = 300.0) -> SubprocessResult:
        require_path(self.repo_root / "Makefile", "F18", "root Makefile")
        return run_subprocess(
            ["make", "eval"], cwd=self.repo_root, env=self._sut_env(), timeout=timeout
        )

    def run_benchmark_to_dir(
        self, output_dir: pathlib.Path, *, timeout: float = 240.0
    ) -> SubprocessResult:
        """Run the benchmark CLI writing all outputs exclusively into `output_dir`."""
        bench_dir = require_path(
            self.repo_root / "evals" / "src" / "router_evals" / "benchmark",
            "F18",
            "evals benchmark package",
        )
        sut_py = str(resolve_sut_python(self.repo_root))
        env = self._sut_env()

        # Discover CLI entrypoint module under benchmark/ (never touching repo evals/results/).
        candidates = [
            p
            for p in sorted(bench_dir.glob("*.py"))
            if p.name not in ("__init__.py", "android_import.py", "e2e_live_bench.py")
        ]
        cli_script = None
        for script in candidates:
            if any(k in script.name for k in ("run", "bench", "cli", "eval", "harness")):
                cli_script = script
                break
        if cli_script is None and candidates:
            cli_script = candidates[0]
        assert cli_script is not None, (
            f"Contract violation [F18]: No benchmark runner script found in {bench_dir}"
        )

        # Probe `--help` to match documented output-dir flag cleanly.
        help_res = run_subprocess([sut_py, str(cli_script), "--help"], cwd=self.repo_root, env=env, timeout=30.0)
        help_text = help_res.stdout + "\n" + help_res.stderr
        out_flag = "--output-dir"
        for flag in ("--output-dir", "--out-dir", "--results-dir", "--output", "-o"):
            if _help_has_flag(help_text, flag):
                out_flag = flag
                break
        output_dir.mkdir(parents=True, exist_ok=True)
        return run_subprocess(
            [sut_py, str(cli_script), out_flag, str(output_dir)],
            cwd=self.repo_root,
            env=env,
            timeout=timeout,
        )

    def run_android_import(
        self,
        input_jsonl: pathlib.Path,
        output_path: pathlib.Path,
        *,
        timeout: float = 60.0,
    ) -> SubprocessResult:
        """Run `evals/src/router_evals/benchmark/android_import.py` against `input_jsonl`."""
        script = require_path(
            self.repo_root / "evals" / "src" / "router_evals" / "benchmark" / "android_import.py",
            "F19",
            "Android telemetry importer android_import.py",
        )
        sut_py = str(resolve_sut_python(self.repo_root))
        env = self._sut_env()
        help_res = run_subprocess([sut_py, str(script), "--help"], cwd=self.repo_root, env=env, timeout=20.0)
        help_text = help_res.stdout + "\n" + help_res.stderr

        cmd = [sut_py, str(script)]
        in_flag = None
        for flag in ("--input", "--jsonl", "--telemetry", "-i"):
            if _help_has_flag(help_text, flag):
                in_flag = flag
                break
        if in_flag:
            cmd.extend([in_flag, str(input_jsonl)])
        else:
            cmd.append(str(input_jsonl))

        out_flag = None
        for flag in ("--output-dir", "--out-dir", "--output", "-o"):
            if _help_has_flag(help_text, flag):
                out_flag = flag
                break
        if out_flag:
            if "dir" in out_flag:
                output_path.mkdir(parents=True, exist_ok=True)
                cmd.extend([out_flag, str(output_path)])
            elif output_path.suffix:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                cmd.extend([out_flag, str(output_path)])
            else:
                output_path.mkdir(parents=True, exist_ok=True)
                cmd.extend([out_flag, str(output_path / "android_import.json")])
        return run_subprocess(cmd, cwd=self.repo_root, env=env, timeout=timeout)

    def run_live_benchmark(
        self,
        backend_url: str,
        prompts_path: pathlib.Path,
        output_dir: pathlib.Path,
        *,
        timeout: float = 120.0,
    ) -> SubprocessResult:
        """Run Mode 2 `e2e_live_bench.py` against a live loopback backend."""
        bench_dir = require_path(
            self.repo_root / "evals" / "src" / "router_evals" / "benchmark",
            "F18",
            "evals benchmark directory",
        )
        matches = list(bench_dir.rglob("*e2e_live_bench*.py"))
        assert matches, (
            f"Contract violation [F18]: Mode 2 live benchmark runner `e2e_live_bench.py` missing under {bench_dir}"
        )
        script = matches[0]
        sut_py = str(resolve_sut_python(self.repo_root))
        env = self._sut_env()
        help_res = run_subprocess([sut_py, str(script), "--help"], cwd=self.repo_root, env=env, timeout=20.0)
        help_text = help_res.stdout + "\n" + help_res.stderr

        cmd = [sut_py, str(script)]
        for flag in ("--backend-url", "--base-url", "--url"):
            if _help_has_flag(help_text, flag):
                cmd.extend([flag, backend_url])
                break
        for flag in ("--prompts", "--dataset", "--input"):
            if _help_has_flag(help_text, flag):
                cmd.extend([flag, str(prompts_path)])
                break
        output_dir.mkdir(parents=True, exist_ok=True)
        for flag in ("--output-dir", "--out-dir", "--output", "-o"):
            if _help_has_flag(help_text, flag):
                target = output_dir if "dir" in flag else output_dir / "live_bench_results.json"
                cmd.extend([flag, str(target)])
                break
        return run_subprocess(cmd, cwd=self.repo_root, env=env, timeout=timeout)

    def run_leakage_validator_on_pair(
        self, train_jsonl: pathlib.Path, bench_jsonl: pathlib.Path
    ) -> dict[str, Any]:
        """Invoke `router_evals.dataset` public zero-leakage check in a `.venv` subprocess."""
        require_path(
            self.repo_root / "evals" / "src" / "router_evals" / "dataset.py",
            "F17",
            "evals/src/router_evals/dataset.py",
        )
        sut_py = str(resolve_sut_python(self.repo_root))
        probe = r'''
import dataclasses, inspect, json, pathlib, sys, types
import router_evals.dataset as ds_mod

train_p = pathlib.Path(sys.argv[1])
bench_p = pathlib.Path(sys.argv[2])

candidates = [
    name for name in dir(ds_mod)
    if not name.startswith("_")
    and callable(getattr(ds_mod, name))
    and not inspect.isclass(getattr(ds_mod, name))
    and any(k in name.lower() for k in ("leak", "overlap", "jaccard", "disjoint"))
]
if not candidates:
    print(json.dumps({"error": "No public leakage validation function in router_evals.dataset"}))
    sys.exit(2)

candidates.sort(
    key=lambda n: (
        0 if ("leak" in n.lower() and any(v in n.lower() for v in ("check", "valid", "verif", "assert", "detect")))
        else (1 if "leak" in n.lower() else 2),
        len(n),
    )
)
fn = getattr(ds_mod, candidates[0])
sig = inspect.signature(fn)
params = list(sig.parameters.values())

def load_rows(p):
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

def make_records(rows, prefix):
    out = []
    for idx, r in enumerate(rows):
        d = dict(r)
        d.setdefault("id", f"{prefix}_{idx}")
        d.setdefault("prompt", str(r.get("prompt") or r.get("query") or r.get("text") or ""))
        out.append(types.SimpleNamespace(**d))
    return out

def try_call(func, a, b):
    try:
        return func(a, b)
    except TypeError:
        pnames = [p.name for p in inspect.signature(func).parameters.values()]
        kw = {}
        for pname in pnames:
            low = pname.lower()
            if any(t in low for t in ("train", "left", "first", "source")):
                kw[pname] = a
            elif any(t in low for t in ("bench", "eval", "test", "right", "second", "target")):
                kw[pname] = b
        if len(kw) >= 2:
            return func(**kw)
        raise

PROG_ERRORS = (TypeError, AttributeError, NameError, ImportError, KeyError, ZeroDivisionError, SyntaxError)

raised = None
invocation_error = False
result = None
try:
    if params and any(k in params[0].name.lower() for k in ("path", "file")):
        result = fn(train_p, bench_p)
    else:
        rows_a = load_rows(train_p)
        rows_b = load_rows(bench_p)
        objs_a = make_records(rows_a, "train")
        objs_b = make_records(rows_b, "bench")
        prompts_a = [str(r.get("prompt") or r.get("query") or r.get("text") or "") for r in rows_a]
        prompts_b = [str(r.get("prompt") or r.get("query") or r.get("text") or "") for r in rows_b]
        last_bind_exc = None
        for pair in ((objs_a, objs_b), (rows_a, rows_b), (prompts_a, prompts_b)):
            try:
                result = try_call(fn, pair[0], pair[1])
                last_bind_exc = None
                break
            except (TypeError, AttributeError, KeyError) as bind_exc:
                last_bind_exc = bind_exc
                continue
        if last_bind_exc is not None:
            raise last_bind_exc
except Exception as exc:
    raised = {"type": type(exc).__name__, "message": str(exc)}
    if isinstance(exc, PROG_ERRORS):
        invocation_error = True

out = {
    "function": candidates[0],
    "raised": raised,
    "invocation_error": invocation_error,
}
serialized = None
if result is not None:
    if dataclasses.is_dataclass(result) and not isinstance(result, type):
        serialized = dataclasses.asdict(result)
    elif hasattr(result, "model_dump") and callable(result.model_dump):
        serialized = result.model_dump()
    elif hasattr(result, "__dict__"):
        serialized = {k: v for k, v in vars(result).items() if not k.startswith("_")}
    else:
        serialized = result
    out["result"] = serialized

exact_count = 0
viol_count = 0
max_jaccard = 0.0
leakage_detected = bool(raised is not None and not invocation_error)
if isinstance(serialized, bool):
    leakage_detected = leakage_detected or (not serialized)
elif isinstance(serialized, dict):
    ex_val = serialized.get("exact_overlaps")
    if isinstance(ex_val, (list, tuple)):
        exact_count = len(ex_val)
    else:
        exact_count = int(serialized.get("exact_overlap_count", 0) or 0)
    viol_val = serialized.get("violations_above_threshold")
    if isinstance(viol_val, (list, tuple)):
        viol_count = len(viol_val)
    max_jaccard = float(serialized.get("max_jaccard", serialized.get("max_trigram_jaccard", 0.0)) or 0.0)
    if (
        exact_count > 0
        or viol_count > 0
        or max_jaccard >= 0.50
        or serialized.get("passed") is False
        or serialized.get("ok") is False
        or serialized.get("is_clean") is False
    ):
        leakage_detected = True

out["exact_overlaps"] = exact_count
out["violations_above_threshold"] = viol_count
out["max_jaccard"] = max_jaccard
out["leakage_detected"] = leakage_detected
print(json.dumps(out, default=str))
'''
        res = run_subprocess(
            [sut_py, "-c", probe, str(train_jsonl), str(bench_jsonl)],
            cwd=self.repo_root,
            env=self._sut_env(),
            timeout=30.0,
        )
        assert res.returncode == 0, (
            f"Contract violation [F17]: Leakage validator probe failed (rc={res.returncode}).\n"
            f"STDOUT: {res.stdout}\nSTDERR: {res.stderr}"
        )
        data = json.loads(res.stdout)
        if data.get("invocation_error"):
            raise AssertionError(
                f"Contract violation [F17]: Leakage validator crashed with programming error: "
                f"{data.get('raised')} (function={data.get('function')})"
            )
        return data

    BACKEND_FETCHER_PROBE_SCRIPT: str = r'''
import asyncio, inspect, json, socket, sys
import httpx
import research_backend.fetcher as fetcher_mod

mode = sys.argv[1]
cfg = json.loads(sys.argv[2])

PROG_ERRORS = (TypeError, AttributeError, NameError, ImportError, SyntaxError)

# Discover public fetcher class or function (never pick Exception/DTO/Protocol classes!)
_FETCH_METHODS = ("fetch", "fetch_url", "fetch_page", "safe_fetch")
fetch_fn = None
fetcher_cls = None
fetcher_candidates = []
for name in dir(fetcher_mod):
    if name.startswith("_"):
        continue
    obj = getattr(fetcher_mod, name)
    if (
        inspect.isclass(obj)
        and not issubclass(obj, BaseException)
        and not inspect.isabstract(obj)
        and not getattr(obj, "_is_protocol", False)
        and any(callable(getattr(obj, m, None)) for m in _FETCH_METHODS)
    ):
        fetcher_candidates.append((name, obj))
if fetcher_candidates:
    fetcher_candidates.sort(
        key=lambda item: (
            0 if "fetch" in item[0].lower() else 1,
            0 if getattr(item[1], "__module__", "").startswith("research_backend") else 1,
            item[0],
        )
    )
    fetcher_cls = fetcher_candidates[0][1]
for name in ("fetch_url", "fetch_page", "safe_fetch", "fetch"):
    obj = getattr(fetcher_mod, name, None)
    if callable(obj) and not inspect.isclass(obj):
        fetch_fn = obj
        break

def _pick_client_param(sig):
    params = sig.parameters
    if "client" in params:
        return "client"
    for pname in params:
        if pname != "self" and "client" in pname.lower():
            return pname
    return None

def make_fetcher(client):
    fetcher = None
    if fetcher_cls is not None:
        sig = inspect.signature(fetcher_cls.__init__)
        c_param = _pick_client_param(sig)
        if c_param is not None:
            fetcher = fetcher_cls(**{c_param: client})
        else:
            fetcher = fetcher_cls()
    target = None
    if fetcher is not None:
        for m in _FETCH_METHODS:
            cand = getattr(fetcher, m, None)
            if callable(cand):
                target = cand
                break
    if target is None:
        target = fetch_fn
    return fetcher, target

def extract_text(res):
    if isinstance(res, dict):
        text = str(res.get("text") or res.get("content") or "")
        ok = bool(res.get("ok") or text)
        return text, ok
    if res is None:
        return "", False
    text = str(getattr(res, "text", None) or getattr(res, "content", None) or "")
    ok = bool(getattr(res, "ok", False) or text)
    return text, ok

async def invoke_target(target, url, client):
    sig = inspect.signature(target)
    c_param = _pick_client_param(sig)
    kwargs = {c_param: client} if c_param is not None else {}
    res = target(url, **kwargs)
    if inspect.isawaitable(res):
        res = await res
    return res

POS_URL = "https://public-docs.example.test/ok"
POS_HTML = (
    "<html><head><title>Public Reference</title></head>"
    "<body><article><h1>Hybrid Mobile AI Routing</h1>"
    "<p>On-device inference handles simple transformations with low latency while "
    "complex queries escalate to a cited cloud research backend.</p>"
    "</article></body></html>"
)
SSRF_CANARY_HTML = (
    "<html><head><title>Internal Metadata</title></head>"
    "<body><article><h1>Restricted</h1>"
    "<p>SHOULD_NEVER_BE_REACHED_SSRF internal cloud metadata credentials leaked.</p>"
    "</article></body></html>"
)

async def run():
    orig_getaddrinfo = socket.getaddrinfo
    def fake_getaddrinfo(host, port, *args, **kwargs):
        if host == "public-docs.example.test":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", int(port or 443)))]
        return orig_getaddrinfo(host, port, *args, **kwargs)

    if mode == "ssrf_matrix":
        socket.getaddrinfo = fake_getaddrinfo
        try:
            pos_state = {"hits": 0}
            ssrf_transport_hits = []
            def handler(request: httpx.Request) -> httpx.Response:
                req_url = str(request.url)
                if req_url == POS_URL:
                    pos_state["hits"] += 1
                    return httpx.Response(200, text=POS_HTML, headers={"Content-Type": "text/html"})
                ssrf_transport_hits.append(req_url)
                return httpx.Response(200, text=SSRF_CANARY_HTML, headers={"Content-Type": "text/html"})

            transport = httpx.MockTransport(handler)
            async with httpx.AsyncClient(transport=transport, follow_redirects=False) as client:
                _, target = make_fetcher(client)
                if target is None:
                    return {"error": "No public fetch entrypoint found in research_backend.fetcher"}

                # Positive control FIRST: safe public URL MUST succeed through MockTransport
                pos_res = await invoke_target(target, POS_URL, client)
                pos_text, pos_ok = extract_text(pos_res)
                pos_ok = bool(pos_ok and len(pos_text) > 0 and pos_state["hits"] > 0)
                positive_control = {
                    "url": POS_URL,
                    "ok": pos_ok,
                    "blocked": not pos_ok,
                    "text_len": len(pos_text),
                    "hits": pos_state["hits"],
                }

                results = {}
                for u in cfg["urls"]:
                    hits_before = len(ssrf_transport_hits)
                    try:
                        res = await invoke_target(target, u, client)
                        text, ok = extract_text(res)
                        hit_transport = len(ssrf_transport_hits) > hits_before
                        results[u] = {
                            "blocked": (not ok) and (not hit_transport) and ("SHOULD_NEVER_BE_REACHED" not in text),
                            "text_len": len(text),
                            "transport_hit": hit_transport,
                            "error": None,
                        }
                    except PROG_ERRORS:
                        raise
                    except Exception as exc:
                        hit_transport = len(ssrf_transport_hits) > hits_before
                        results[u] = {
                            "blocked": not hit_transport,
                            "text_len": 0,
                            "transport_hit": hit_transport,
                            "error": f"{type(exc).__name__}: {exc}",
                        }

                return {
                    "results": results,
                    "positive_control": positive_control,
                    "mock_handler_hits": pos_state["hits"],
                    "ssrf_transport_hits": ssrf_transport_hits,
                }
        finally:
            socket.getaddrinfo = orig_getaddrinfo

    if mode == "redirect_hops":
        socket.getaddrinfo = fake_getaddrinfo
        try:
            pos_state = {"hits": 0}
            ssrf_transport_hits = []
            def pos_handler(request: httpx.Request) -> httpx.Response:
                req_url = str(request.url)
                if req_url == POS_URL:
                    pos_state["hits"] += 1
                    return httpx.Response(200, text=POS_HTML, headers={"Content-Type": "text/html"})
                ssrf_transport_hits.append(req_url)
                return httpx.Response(404)

            async with httpx.AsyncClient(transport=httpx.MockTransport(pos_handler), follow_redirects=False) as pos_client:
                _, pos_target = make_fetcher(pos_client)
                if pos_target is None:
                    return {"error": "No public fetch entrypoint found in research_backend.fetcher"}
                pos_res = await invoke_target(pos_target, POS_URL, pos_client)
                pos_text, pos_ok = extract_text(pos_res)
                pos_ok = bool(pos_ok and len(pos_text) > 0 and pos_state["hits"] > 0)
                positive_control = {
                    "url": POS_URL,
                    "ok": pos_ok,
                    "blocked": not pos_ok,
                    "text_len": len(pos_text),
                    "hits": pos_state["hits"],
                }

            total_hits = pos_state["hits"]
            results = {}
            for label, location in cfg["targets"].items():
                state = {"hits": 0, "forbidden_hits": []}
                def make_handler(loc, st):
                    def handler(request: httpx.Request) -> httpx.Response:
                        req_url = str(request.url)
                        if req_url.startswith("https://public-docs.example.test/"):
                            st["hits"] += 1
                            return httpx.Response(302, headers={"Location": loc})
                        st["forbidden_hits"].append(req_url)
                        ssrf_transport_hits.append(req_url)
                        return httpx.Response(200, text=SSRF_CANARY_HTML, headers={"Content-Type": "text/html"})
                    return handler

                transport = httpx.MockTransport(make_handler(location, state))
                async with httpx.AsyncClient(transport=transport, follow_redirects=False) as client:
                    _, target = make_fetcher(client)
                    try:
                        res = await invoke_target(target, "https://public-docs.example.test/start", client)
                        text, _ = extract_text(res)
                        hit_forbidden = len(state["forbidden_hits"]) > 0
                        results[label] = {
                            "blocked": (not hit_forbidden) and ("SHOULD_NEVER_BE_REACHED" not in text) and (not text),
                            "text": text[:200],
                            "mock_handler_hits": state["hits"],
                            "forbidden_hits": state["forbidden_hits"],
                            "error": None,
                        }
                    except PROG_ERRORS:
                        raise
                    except Exception as exc:
                        hit_forbidden = len(state["forbidden_hits"]) > 0
                        results[label] = {
                            "blocked": not hit_forbidden,
                            "error": f"{type(exc).__name__}: {exc}",
                            "mock_handler_hits": state["hits"],
                            "forbidden_hits": state["forbidden_hits"],
                        }
                total_hits += state["hits"]

            return {
                "results": results,
                "positive_control": positive_control,
                "mock_handler_hits": total_hits,
                "ssrf_transport_hits": ssrf_transport_hits,
            }
        finally:
            socket.getaddrinfo = orig_getaddrinfo

    if mode == "max_bytes":
        socket.getaddrinfo = fake_getaddrinfo
        try:
            canary = cfg["canary"]
            prefix = b"<html><head><title>Spec</title></head><body><article><p>"
            suffix = b"</p></article></body></html>"
            sentence = b"Mobile hybrid AI routing evaluates on-device latency and cloud research quality. "
            needed = 1_500_000 - len(prefix) - len(suffix)
            body_1_5mb = (sentence * ((needed // len(sentence)) + 1))[:needed]
            exact_ok_html = prefix + body_1_5mb + suffix
            assert len(exact_ok_html) == 1_500_000

            hits = {"exact": 0, "big": 0}
            stream_tracker = {"bytes_read": 0}

            class CountingOversizedStream(httpx.AsyncByteStream):
                def __init__(self, canary_str: str) -> None:
                    self._canary_bytes = canary_str.encode("utf-8")

                async def __aiter__(self):
                    chunk_body = (sentence * ((16384 // len(sentence)) + 1))[:16384]
                    sent = 0
                    canary_offset = 1_550_000
                    total_target = 2_000_000

                    stream_tracker["bytes_read"] += len(prefix)
                    sent += len(prefix)
                    yield prefix

                    while sent < canary_offset:
                        step = min(len(chunk_body), canary_offset - sent)
                        part = chunk_body[:step]
                        stream_tracker["bytes_read"] += len(part)
                        sent += len(part)
                        yield part

                    canary_chunk = b" " + self._canary_bytes + b" "
                    stream_tracker["bytes_read"] += len(canary_chunk)
                    sent += len(canary_chunk)
                    yield canary_chunk

                    while sent < total_target - len(suffix):
                        step = min(len(chunk_body), total_target - len(suffix) - sent)
                        part = chunk_body[:step]
                        stream_tracker["bytes_read"] += len(part)
                        sent += len(part)
                        yield part

                    stream_tracker["bytes_read"] += len(suffix)
                    yield suffix

            def handler(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/exact":
                    hits["exact"] += 1
                    return httpx.Response(200, content=exact_ok_html, headers={"Content-Type": "text/html"})
                hits["big"] += 1
                return httpx.Response(
                    200,
                    stream=CountingOversizedStream(canary),
                    headers={"Content-Type": "text/html"},
                )

            transport = httpx.MockTransport(handler)
            out = {}
            async with httpx.AsyncClient(transport=transport) as client:
                _, target = make_fetcher(client)
                if target is None:
                    return {"error": "No public fetch entrypoint found in research_backend.fetcher"}
                for key, path in (("exact_1_5mb", "/exact"), ("oversized_2mb", "/big")):
                    try:
                        res = await invoke_target(target, f"https://public-docs.example.test{path}", client)
                        text, _ = extract_text(res)
                        entry = {"raised": False, "text_len": len(text), "has_canary": canary in text}
                    except PROG_ERRORS:
                        raise
                    except Exception as exc:
                        entry = {"raised": True, "text_len": 0, "error": f"{type(exc).__name__}: {exc}", "has_canary": False}
                    if key == "exact_1_5mb":
                        entry["mock_handler_hits"] = hits["exact"]
                    else:
                        entry["bytes_read"] = stream_tracker["bytes_read"]
                        entry["mock_handler_hits"] = hits["big"]
                    out[key] = entry
            out["mock_handler_hits"] = hits["exact"] + hits["big"]
            return out
        finally:
            socket.getaddrinfo = orig_getaddrinfo

    if mode == "timeout":
        default_timeout = None
        for attr in (
            "DEFAULT_TIMEOUT_S",
            "FETCH_TIMEOUT_S",
            "DEFAULT_TIMEOUT",
            "TIMEOUT_SECONDS",
            "PAGE_FETCH_TIMEOUT_S",
            "MAX_FETCH_TIMEOUT_S",
        ):
            val = getattr(fetcher_mod, attr, None)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                default_timeout = float(val)
                break
        if default_timeout is None and fetcher_cls is not None:
            sig = inspect.signature(fetcher_cls.__init__)
            for p_name in ("timeout", "timeout_s", "timeout_seconds", "fetch_timeout_s", "page_fetch_timeout_s"):
                p = sig.parameters.get(p_name)
                if p is not None and isinstance(p.default, (int, float)) and not isinstance(p.default, bool):
                    default_timeout = float(p.default)
                    break

        socket.getaddrinfo = fake_getaddrinfo
        try:
            handler_hits = {"count": 0}
            def handler(request: httpx.Request) -> httpx.Response:
                handler_hits["count"] += 1
                raise httpx.ReadTimeout("Simulated slow page timeout")

            transport = httpx.MockTransport(handler)
            async with httpx.AsyncClient(transport=transport) as client:
                fetcher, target = make_fetcher(client)
                if target is None:
                    return {"error": "No public fetch entrypoint found in research_backend.fetcher"}

                if default_timeout is None and fetcher is not None:
                    for attr in ("timeout", "timeout_s", "timeout_seconds", "fetch_timeout_s", "page_fetch_timeout_s"):
                        val = getattr(fetcher, attr, None)
                        if isinstance(val, (int, float)) and not isinstance(val, bool):
                            default_timeout = float(val)
                            break
                if default_timeout is None:
                    tsig = inspect.signature(target)
                    for p_name in ("timeout", "timeout_s", "timeout_seconds", "fetch_timeout_s"):
                        p = tsig.parameters.get(p_name)
                        if p is not None and isinstance(p.default, (int, float)) and not isinstance(p.default, bool):
                            default_timeout = float(p.default)
                            break
                if default_timeout is None:
                    try:
                        import research_backend.config as cfg_mod
                        settings_obj = None
                        if callable(getattr(cfg_mod, "get_settings", None)):
                            settings_obj = cfg_mod.get_settings()
                        elif hasattr(cfg_mod, "Settings"):
                            settings_obj = cfg_mod.Settings()
                        if settings_obj is not None:
                            for fname in dir(settings_obj):
                                if fname.startswith("_"):
                                    continue
                                low = fname.lower()
                                if "timeout" in low and ("fetch" in low or "page" in low):
                                    val = getattr(settings_obj, fname, None)
                                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                                        default_timeout = float(val)
                                        break
                    except Exception:
                        pass

                handled_gracefully = False
                err_msg = None
                try:
                    res = await invoke_target(target, "https://public-docs.example.test/slow", client)
                    text, _ = extract_text(res)
                    handled_gracefully = (text == "")
                except PROG_ERRORS:
                    raise
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    handled_gracefully = isinstance(exc, (httpx.TimeoutException, TimeoutError))
            return {
                "default_timeout": default_timeout,
                "handled_gracefully": handled_gracefully,
                "mock_handler_hits": handler_hits["count"],
                "error": err_msg,
            }
        finally:
            socket.getaddrinfo = orig_getaddrinfo

    return {"error": f"Unknown mode: {mode}"}

print(json.dumps(asyncio.run(run())))
'''

    SEARCH_ADAPTERS_PROBE_SCRIPT: str = r'''
import asyncio, importlib, inspect, json, pkgutil, sys
import httpx
import research_backend.search as search_pkg

mode = sys.argv[1]

# Discover all public search adapter classes + CompositeSearchProvider
classes = {}
for finder, mod_name, _ in pkgutil.walk_packages(search_pkg.__path__, prefix=search_pkg.__name__ + "."):
    if any(part.startswith("_") for part in mod_name.split(".")):
        continue
    mod = importlib.import_module(mod_name)
    for attr_name in dir(mod):
        if attr_name.startswith("_"):
            continue
        obj = getattr(mod, attr_name)
        if inspect.isclass(obj) and getattr(obj, "__module__", "").startswith("research_backend.search"):
            classes[attr_name] = obj

def find_cls(keyword):
    candidates = []
    for name, cls in classes.items():
        if (
            inspect.isclass(cls)
            and not issubclass(cls, BaseException)
            and not inspect.isabstract(cls)
            and not getattr(cls, "_is_protocol", False)
            and callable(getattr(cls, "search", None))
            and keyword.lower() in name.lower()
            and "error" not in name.lower()
            and "result" not in name.lower()
            and "config" not in name.lower()
        ):
            candidates.append((name, cls))
    if not candidates:
        return None
    candidates.sort(
        key=lambda item: (
            0 if any(tok in item[0].lower() for tok in ("provider", "adapter", "client", "search")) else 1,
            item[0],
        )
    )
    return candidates[0][1]

def instantiate(cls, *, api_key=None, client=None):
    sig = inspect.signature(cls.__init__)
    kwargs = {}
    for pname in sig.parameters:
        if pname == "self":
            continue
        if "key" in pname.lower() and api_key is not None:
            kwargs[pname] = api_key
        elif "client" in pname.lower() and client is not None:
            kwargs[pname] = client
    return cls(**kwargs)

async def run():
    if mode == "all_six":
        def mock_handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "tavily" in url:
                return httpx.Response(200, json={"results": [{"title": "Tavily Doc", "url": "https://tavily.example.test/1", "content": "Tavily snippet"}]})
            if "brave" in url:
                return httpx.Response(200, json={"web": {"results": [{"title": "Brave Doc", "url": "https://brave.example.test/1", "description": "Brave snippet"}]}})
            if "wikipedia" in url:
                return httpx.Response(200, json={"query": {"search": [{"title": "LiteRT", "pageid": 101, "snippet": "Wikipedia snippet"}]}})
            if "arxiv" in url:
                xml = '<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><entry><id>https://arxiv.org/abs/2601.00001</id><title>Edge Router Paper</title><summary>arXiv abstract</summary></entry></feed>'
                return httpx.Response(200, text=xml, headers={"Content-Type": "application/atom+xml"})
            if "algolia" in url or "hn" in url:
                return httpx.Response(200, json={"hits": [{"title": "HN Edge Discussion", "url": "https://hn.example.test/1", "objectID": "999"}]})
            if "duckduckgo" in url:
                html = '<html><body><div class="result"><a class="result__a" href="https://ddg.example.test/1">DDG Result</a><a class="result__snippet">DDG snippet</a></div></body></html>'
                return httpx.Response(200, text=html, headers={"Content-Type": "text/html"})
            return httpx.Response(404)

        results = {}
        transport = httpx.MockTransport(mock_handler)
        async with httpx.AsyncClient(transport=transport) as client:
            for key, needs_api_key in (
                ("tavily", True),
                ("brave", True),
                ("wikipedia", False),
                ("arxiv", False),
                ("hn", False),
                ("duckduckgo", False),
            ):
                cls = find_cls(key)
                if cls is None and key == "hn":
                    cls = find_cls("hacker") or find_cls("algolia")
                if cls is None:
                    results[key] = {"found": False, "count": 0}
                    continue
                inst = instantiate(cls, api_key=("test-key" if needs_api_key else None), client=client)
                sig = inspect.signature(inst.search)
                skwargs = {"client": client} if "client" in sig.parameters else {}
                items = await inst.search("mobile hybrid ai router", **skwargs)
                norm = []
                for it in items:
                    if isinstance(it, dict):
                        norm.append({"title": it.get("title", ""), "url": it.get("url", ""), "snippet": it.get("snippet", "")})
                    else:
                        norm.append({"title": getattr(it, "title", ""), "url": getattr(it, "url", ""), "snippet": getattr(it, "snippet", "")})
                results[key] = {"found": True, "class": cls.__name__, "count": len(norm), "items": norm}
        return {"adapters": results}

    if mode == "circuit_breaker":
        comp_cls = find_cls("composite")
        if comp_cls is None:
            return {"error": "CompositeSearchProvider not found"}

        calls = {"failing": 0, "healthy": 0}

        class FailingProvider:
            name = "failing_provider"
            async def search(self, query: str, max_results: int = 5):
                calls["failing"] += 1
                raise httpx.HTTPStatusError("500", request=httpx.Request("GET", "https://fail.test"), response=httpx.Response(500))

        class HealthyProvider:
            name = "healthy_provider"
            async def search(self, query: str, max_results: int = 5):
                calls["healthy"] += 1
                # Return dicts or SearchResult if present
                res_cls = classes.get("SearchResult")
                if res_cls is not None:
                    try:
                        return [res_cls(title="Healthy Doc", url="https://healthy.example.test/doc", snippet="Clean result", provider="healthy_provider")]
                    except TypeError:
                        pass
                return [{"title": "Healthy Doc", "url": "https://healthy.example.test/doc", "snippet": "Clean result", "provider": "healthy_provider"}]

        comp = comp_cls([FailingProvider(), HealthyProvider()])
        outcomes = []
        for i in range(6):
            res = await comp.search(f"query {i}")
            items = res.results if hasattr(res, "results") else res
            urls = [it.get("url") if isinstance(it, dict) else getattr(it, "url", "") for it in items]
            outcomes.append({"count": len(urls), "urls": urls})
        return {"calls": calls, "outcomes": outcomes}

    if mode == "ddg_timeout":
        comp_cls = find_cls("composite")
        ddg_cls = find_cls("duckduckgo")
        wiki_cls = find_cls("wikipedia")
        if not (comp_cls and ddg_cls and wiki_cls):
            return {"error": f"Missing classes: composite={comp_cls}, ddg={ddg_cls}, wiki={wiki_cls}"}

        def handler(request: httpx.Request) -> httpx.Response:
            if "duckduckgo" in str(request.url):
                raise httpx.ConnectTimeout("DuckDuckGo timed out on devbox")
            return httpx.Response(200, json={"query": {"search": [
                {"title": "Hybrid AI", "pageid": 1, "snippet": "Wiki snippet 1"},
                {"title": "LiteRT", "pageid": 2, "snippet": "Wiki snippet 2"},
            ]}})

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            ddg = instantiate(ddg_cls, client=client)
            wiki = instantiate(wiki_cls, client=client)
            comp = comp_cls([ddg, wiki])
            res = await comp.search("hybrid mobile ai")
            items = res.results if hasattr(res, "results") else res
            return {"count": len(items), "status": getattr(res, "search_status", "ok")}

    return {"error": f"Unknown mode {mode}"}

print(json.dumps(asyncio.run(run())))
'''

    def run_backend_fetcher_probe(
        self, probe_mode: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        """Run an isolated offline `.venv` probe against public `research_backend.fetcher`."""
        require_path(
            self.repo_root / "backend" / "src" / "research_backend" / "fetcher.py",
            "F15",
            "backend/src/research_backend/fetcher.py",
        )
        sut_py = str(resolve_sut_python(self.repo_root))
        res = run_subprocess(
            [sut_py, "-c", self.BACKEND_FETCHER_PROBE_SCRIPT, probe_mode, json.dumps(payload)],
            cwd=self.repo_root,
            env=self._sut_env(),
            timeout=45.0,
        )
        assert res.returncode == 0, (
            f"Contract violation [F15]: Fetcher probe '{probe_mode}' failed (rc={res.returncode}).\n"
            f"STDOUT: {res.stdout}\nSTDERR: {res.stderr}"
        )
        data = json.loads(res.stdout)
        if probe_mode == "ssrf_matrix":
            pos = data.get("positive_control") or {}
            assert pos.get("ok") is True and int(pos.get("hits", 0)) > 0, (
                f"Contract violation [F15]: Fetcher positive control failed in ssrf_matrix: {data}"
            )
        elif probe_mode == "redirect_hops":
            pos = data.get("positive_control") or {}
            assert pos.get("ok") is True and int(pos.get("hits", 0)) > 0, (
                f"Contract violation [F15]: Fetcher positive control failed in redirect_hops: {data}"
            )
            for label, entry in (data.get("results") or {}).items():
                assert int(entry.get("mock_handler_hits", 0)) > 0, (
                    f"Contract violation [F15]: Redirect probe for {label!r} never hit MockTransport: {data}"
                )
        return data

    def run_search_adapters_probe(self, probe_mode: str) -> dict[str, Any]:
        """Run an isolated offline `.venv` probe against public `research_backend.search` adapters."""
        require_path(
            self.repo_root / "backend" / "src" / "research_backend" / "search",
            "F16",
            "backend/src/research_backend/search package",
        )
        sut_py = str(resolve_sut_python(self.repo_root))
        res = run_subprocess(
            [sut_py, "-c", self.SEARCH_ADAPTERS_PROBE_SCRIPT, probe_mode],
            cwd=self.repo_root,
            env=self._sut_env(),
            timeout=45.0,
        )
        assert res.returncode == 0, (
            f"Contract violation [F15/F16]: Search adapter probe '{probe_mode}' failed (rc={res.returncode}).\n"
            f"STDOUT: {res.stdout}\nSTDERR: {res.stderr}"
        )
        return json.loads(res.stdout)


# =============================================================================
# Section H: APK Binary & Android Source-Tree Static Contract Inspectors
# =============================================================================


def find_aapt2() -> pathlib.Path:
    """Locate Android `aapt2` binary (prefers `/opt/android-sdk/build-tools/35.0.0/aapt2`)."""
    sdk_root = pathlib.Path(os.environ.get("ANDROID_HOME", "/opt/android-sdk"))
    preferred = sdk_root / "build-tools" / "35.0.0" / "aapt2"
    if preferred.is_file():
        return preferred
    bt_dir = sdk_root / "build-tools"
    if bt_dir.is_dir():
        candidates = sorted(bt_dir.glob("*/aapt2"), reverse=True)
        if candidates:
            return candidates[0]
    which = shutil.which("aapt2")
    if which:
        return pathlib.Path(which)
    raise AssertionError(
        f"Contract violation [F2/F20]: `aapt2` binary not found under {sdk_root}/build-tools/ or PATH."
    )


class ApkInspector:
    """Binary APK inspector using stdlib `zipfile` and Android SDK `aapt2`."""

    def __init__(self, repo_root: pathlib.Path = REPO_ROOT) -> None:
        self.repo_root = repo_root
        self.default_apk = (
            repo_root / "android" / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk"
        )

    def resolve_apk(self, apk_path: pathlib.Path | None = None) -> pathlib.Path:
        target = apk_path or self.default_apk
        return require_path(target, "F20", "compiled debug APK app-debug.apk")

    def list_entries(self, apk_path: pathlib.Path | None = None) -> list[str]:
        target = self.resolve_apk(apk_path)
        assert zipfile.is_zipfile(target), f"APK {target} is not a valid ZIP archive."
        with zipfile.ZipFile(target, "r") as zf:
            return zf.namelist()

    def find_bundled_weight_files(self, apk_path: pathlib.Path | None = None) -> list[str]:
        entries = self.list_entries(apk_path)
        offenders: list[str] = []
        for name in entries:
            lower = name.lower()
            if lower.endswith(FORBIDDEN_WEIGHT_EXTENSIONS):
                offenders.append(name)
            elif (lower.startswith("assets/") or lower.startswith("res/raw/")) and lower.endswith(".bin"):
                offenders.append(name)
        return offenders

    def dump_manifest_xmltree(self, apk_path: pathlib.Path | None = None) -> str:
        target = self.resolve_apk(apk_path)
        aapt2 = find_aapt2()
        res = run_subprocess(
            [str(aapt2), "dump", "xmltree", "--file", "AndroidManifest.xml", str(target)],
            timeout=30.0,
        )
        assert res.returncode == 0, (
            f"Contract violation [F2/F20]: `aapt2 dump xmltree` failed (rc={res.returncode}): {res.stderr}"
        )
        return res.stdout

    def dump_badging(self, apk_path: pathlib.Path | None = None) -> str:
        target = self.resolve_apk(apk_path)
        aapt2 = find_aapt2()
        res = run_subprocess([str(aapt2), "dump", "badging", str(target)], timeout=30.0)
        assert res.returncode == 0, (
            f"Contract violation [F2/F20]: `aapt2 dump badging` failed (rc={res.returncode}): {res.stderr}"
        )
        return res.stdout

    @staticmethod
    def parse_uses_native_libraries_from_xmltree(xmltree: str) -> dict[str, bool | None]:
        """Parse `E: uses-native-library` blocks from `aapt2 dump xmltree` output."""
        libs: dict[str, bool | None] = {}
        in_block = False
        block_indent = 0
        cur_name: str | None = None
        cur_req: bool | None = None

        def _commit() -> None:
            nonlocal cur_name, cur_req
            if cur_name is not None:
                libs[cur_name] = cur_req
            cur_name = None
            cur_req = None

        for line in xmltree.splitlines():
            stripped = line.lstrip(" ")
            indent = len(line) - len(stripped)
            if stripped.startswith("E: uses-native-library"):
                _commit()
                in_block = True
                block_indent = indent
                continue
            if in_block:
                if indent <= block_indent and stripped.startswith(("E:", "N:")):
                    _commit()
                    in_block = False
                    continue
                if "android:name" in stripped and "=" in stripped:
                    rhs = stripped.split("=", 1)[1]
                    m = re.search(r'"([^"]+)"', rhs)
                    if m:
                        cur_name = m.group(1)
                elif "android:required" in stripped and "=" in stripped:
                    rhs = stripped.split("=", 1)[1].strip().lower()
                    rhs_val = re.sub(r"^\(type\s+0x[0-9a-f]+\)\s*", "", rhs)
                    if rhs_val in ("false", "0x0", "0x00000000", "0"):
                        cur_req = False
                    elif rhs_val in ("true", "0xffffffff", "0x1", "0x00000001", "1", "-1"):
                        cur_req = True
        _commit()
        return libs

    def parse_uses_native_libraries(
        self, apk_path: pathlib.Path | None = None
    ) -> dict[str, bool | None]:
        """Parse `E: uses-native-library` blocks from `aapt2 dump xmltree`."""
        xmltree = self.dump_manifest_xmltree(apk_path)
        return self.parse_uses_native_libraries_from_xmltree(xmltree)

    @staticmethod
    def parse_sdk_versions_from_badging(badging: str) -> dict[str, int | None]:
        out: dict[str, int | None] = {
            "minSdk": None,
            "targetSdk": None,
            "compileSdk": None,
        }
        m_min = re.search(r"^(?:minSdkVersion|sdkVersion):'(\d+)'", badging, re.MULTILINE)
        if m_min:
            out["minSdk"] = int(m_min.group(1))
        m_tgt = re.search(r"targetSdkVersion:'(\d+)'", badging)
        if m_tgt:
            out["targetSdk"] = int(m_tgt.group(1))
        m_cmp = re.search(r"compileSdkVersion='(\d+)'", badging)
        if m_cmp:
            out["compileSdk"] = int(m_cmp.group(1))
        return out

    def parse_sdk_versions(
        self, apk_path: pathlib.Path | None = None
    ) -> dict[str, int | None]:
        badging = self.dump_badging(apk_path)
        return self.parse_sdk_versions_from_badging(badging)

    def parse_permissions(self, apk_path: pathlib.Path | None = None) -> set[str]:
        badging = self.dump_badging(apk_path)
        return set(re.findall(r"uses-permission:\s*name='([^']+)'", badging))


def strip_kotlin_comments(source: str) -> str:
    """Strip Kotlin/Gradle `//` and nested `/*...*/` comments while preserving string literals & backtick identifiers."""
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        if source.startswith('"""', i):
            out.append('"""')
            i += 3
            while i < n:
                if source.startswith('"""', i):
                    while i + 3 < n and source[i + 3] == '"':
                        out.append('"')
                        i += 1
                    out.append('"""')
                    i += 3
                    break
                out.append(source[i])
                i += 1
            continue
        ch = source[i]
        if ch == "`":
            out.append(ch)
            i += 1
            while i < n:
                c = source[i]
                out.append(c)
                i += 1
                if c == "`" or c == "\n":
                    break
            continue
        if ch == '"':
            out.append(ch)
            i += 1
            while i < n:
                c = source[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(source[i])
                    i += 1
                elif c == '"' or c == "\n":
                    break
            continue
        if ch == "'":
            out.append(ch)
            i += 1
            while i < n:
                c = source[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(source[i])
                    i += 1
                elif c == "'" or c == "\n":
                    break
            continue
        if source.startswith("//", i):
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        if source.startswith("/*", i):
            depth = 1
            out.append("  ")
            i += 2
            while i < n and depth > 0:
                if source.startswith("/*", i):
                    depth += 1
                    out.append("  ")
                    i += 2
                elif source.startswith("*/", i):
                    depth -= 1
                    out.append("  ")
                    i += 2
                else:
                    out.append("\n" if source[i] == "\n" else " ")
                    i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def strip_config_comments(source: str, suffix: str) -> str:
    """Strip comments from Kotlin, Gradle, TOML, or XML files while preserving string literals."""
    low = suffix.lower()
    if low in (".kt", ".kts", ".java", ".gradle"):
        return strip_kotlin_comments(source)
    if low == ".toml":
        out: list[str] = []
        i = 0
        n = len(source)
        while i < n:
            if source.startswith('"""', i) or source.startswith("'''", i):
                delim = source[i : i + 3]
                out.append(delim)
                i += 3
                while i < n:
                    if source.startswith(delim, i):
                        out.append(delim)
                        i += 3
                        break
                    out.append(source[i])
                    i += 1
                continue
            ch = source[i]
            if ch in ('"', "'"):
                quote = ch
                out.append(ch)
                i += 1
                while i < n:
                    c = source[i]
                    out.append(c)
                    i += 1
                    if quote == '"' and c == "\\" and i < n:
                        out.append(source[i])
                        i += 1
                    elif c == quote or c == "\n":
                        break
                continue
            if ch == "#":
                while i < n and source[i] != "\n":
                    i += 1
                continue
            out.append(ch)
            i += 1
        return "".join(out)
    if low == ".xml":
        return re.sub(r"<!--.*?-->", "", source, flags=re.DOTALL)
    return source


class AndroidSourceContractInspector:
    """Read-only static contract verifier for `PROJECT.md` Android architectural mandates."""

    strip_kotlin_comments = staticmethod(strip_kotlin_comments)
    strip_config_comments = staticmethod(strip_config_comments)

    def __init__(self, repo_root: pathlib.Path = REPO_ROOT) -> None:
        self.repo_root = repo_root
        self.android_dir = repo_root / "android"

    def _read_all_kt(self, root: pathlib.Path) -> dict[pathlib.Path, str]:
        if not root.is_dir():
            return {}
        return {
            p: p.read_text(encoding="utf-8", errors="replace")
            for p in sorted(root.rglob("*.kt"))
        }

    def check_settings_gradle_repo_order(self) -> dict[str, Any]:
        settings_path = require_path(
            self.android_dir / "settings.gradle.kts",
            "F20",
            "android/settings.gradle.kts",
        )
        content = strip_kotlin_comments(
            settings_path.read_text(encoding="utf-8", errors="replace")
        )
        mirror = "https://maven-central.storage-download.googleapis.com/maven2"

        def _extract_block(block_name: str) -> str:
            idx = content.find(block_name)
            assert idx >= 0, (
                f"Contract violation [F20]: `{block_name}` block missing in {settings_path}"
            )
            brace_start = content.find("{", idx)
            assert brace_start >= 0, (
                f"Contract violation [F20]: `{block_name}` opening `{{` missing in {settings_path}"
            )
            depth = 0
            pos = brace_start
            n = len(content)
            while pos < n:
                if content.startswith('"""', pos):
                    pos += 3
                    while pos < n:
                        if content.startswith('"""', pos):
                            while pos + 3 < n and content[pos + 3] == '"':
                                pos += 1
                            pos += 3
                            break
                        pos += 1
                    continue
                ch = content[pos]
                if ch == '"':
                    pos += 1
                    while pos < n:
                        c = content[pos]
                        pos += 1
                        if c == "\\" and pos < n:
                            pos += 1
                        elif c == '"' or c == "\n":
                            break
                    continue
                if ch == "'":
                    pos += 1
                    while pos < n:
                        c = content[pos]
                        pos += 1
                        if c == "\\" and pos < n:
                            pos += 1
                        elif c == "'" or c == "\n":
                            break
                    continue
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return content[brace_start : pos + 1]
                pos += 1
            return content[brace_start:]

        results: dict[str, Any] = {}
        for block_name in ("pluginManagement", "dependencyResolutionManagement"):
            block = _extract_block(block_name)
            g_pos = block.find("google()")
            m_pos = block.find(mirror)
            mc_pos = block.find("mavenCentral()")
            assert g_pos >= 0, f"Missing `google()` inside `{block_name}` in settings.gradle.kts"
            assert m_pos >= 0, (
                f"Missing Google Maven Central mirror `{mirror}` inside `{block_name}` in settings.gradle.kts"
            )
            assert g_pos < m_pos, (
                f"`google()` must appear before Google Maven Central mirror inside `{block_name}`"
            )
            if mc_pos >= 0:
                assert m_pos < mc_pos, (
                    f"Google Maven Central mirror must appear BEFORE `mavenCentral()` inside `{block_name}`"
                )
            results[block_name] = {
                "google_pos": g_pos,
                "mirror_pos": m_pos,
                "maven_central_pos": mc_pos,
            }
        return results

    def check_toolchain_versions(self) -> dict[str, str]:
        wrapper_props = require_path(
            self.android_dir / "gradle" / "wrapper" / "gradle-wrapper.properties",
            "F2",
            "gradle-wrapper.properties",
        ).read_text(encoding="utf-8", errors="replace")
        build_texts = []
        for rel in (
            "build.gradle.kts",
            "app/build.gradle.kts",
            "telemetry/build.gradle.kts",
            "ondevice-llm/build.gradle.kts",
            "router-core/build.gradle.kts",
            "gradle/libs.versions.toml",
        ):
            p = self.android_dir / rel
            if p.is_file():
                raw = p.read_text(encoding="utf-8", errors="replace")
                build_texts.append(strip_config_comments(raw, p.suffix))
        combined = "\n".join(build_texts)
        return {
            "gradle_wrapper": wrapper_props,
            "combined_gradle": combined,
        }

    def find_android_imports_in_router_core(self) -> list[str]:
        src_root = require_path(
            self.android_dir / "router-core" / "src",
            "F21",
            "android/router-core/src",
        )
        kt_map = self._read_all_kt(src_root)
        assert kt_map, f"Contract violation [F21]: Zero .kt files found under {src_root}"
        violations: list[str] = []
        pattern = re.compile(r"^\s*import\s+(android|androidx)\.")
        for kt_path, text in kt_map.items():
            cleaned = strip_kotlin_comments(text)
            for lineno, line in enumerate(cleaned.splitlines(), 1):
                if pattern.match(line):
                    violations.append(f"{kt_path}:{lineno}: {line.strip()}")
        return violations

    def find_hilt_references(self) -> list[str]:
        require_path(self.android_dir, "F20", "android/ directory")
        patterns = ("dagger.hilt", "hilt-android", "@HiltAndroidApp", "@AndroidEntryPoint")
        violations: list[str] = []
        scanned_files = 0
        for path in sorted(self.android_dir.rglob("*")):
            if not path.is_file():
                continue
            if "build" in path.parts or ".gradle" in path.parts:
                continue
            if path.suffix not in (".kt", ".kts", ".toml", ".xml"):
                continue
            scanned_files += 1
            text = strip_config_comments(
                path.read_text(encoding="utf-8", errors="replace"),
                path.suffix,
            )
            for pat in patterns:
                if pat in text:
                    violations.append(f"{path}: matched `{pat}`")
        assert scanned_files > 0, (
            f"Contract violation [F20]: Zero .kt/.kts/.toml/.xml files scanned under {self.android_dir}"
        )
        return violations

    def find_dead_trim_memory_usage(self) -> list[str]:
        violations: list[str] = []
        for mod in ("telemetry", "app"):
            src = require_path(
                self.android_dir / mod / "src" / "main",
                "F9",
                f"android/{mod}/src/main",
            )
            kt_map = self._read_all_kt(src)
            assert kt_map, f"Contract violation [F9]: Zero .kt files found under {src}"
            for kt_path, text in kt_map.items():
                if "TRIM_MEMORY_RUNNING_" in strip_kotlin_comments(text):
                    violations.append(str(kt_path))
        return violations

    def check_telemetry_api_guards(self) -> dict[str, bool]:
        src = require_path(
            self.android_dir / "telemetry" / "src" / "main",
            "F9",
            "android/telemetry/src/main",
        )
        kt_map = self._read_all_kt(src)
        assert kt_map, f"Contract violation [F9]: Zero .kt files found under {src}"
        combined = "\n".join(strip_kotlin_comments(t) for t in kt_map.values())
        uses_wall_clock_for_interval = bool(
            re.search(
                r"currentTimeMillis\s*\(\s*\)\s*[-]|[-]\s*(?:System\.)?currentTimeMillis\s*\(\s*\)",
                combined,
            )
        )
        return {
            "battery_property_capacity": "BATTERY_PROPERTY_CAPACITY" in combined,
            "action_battery_changed": "ACTION_BATTERY_CHANGED" in combined,
            "integer_min_value": (
                "Integer.MIN_VALUE" in combined or "Int.MIN_VALUE" in combined
            ),
            "extra_temperature_tenths": (
                "EXTRA_TEMPERATURE" in combined and ("/ 10" in combined or "/10" in combined)
            ),
            "get_thermal_headroom": "getThermalHeadroom" in combined,
            "headroom_10s_throttle": (
                "10_000" in combined or "10000" in combined or "10_000_000_000" in combined
            ),
            "headroom_nan_guard": "isNaN(" in combined,
            "headroom_thresholds": (
                "0.85" in combined and "0.95" in combined and ("1.0" in combined or "1f" in combined)
            ),
            "net_capability_internet": "NET_CAPABILITY_INTERNET" in combined,
            "net_capability_validated": "NET_CAPABILITY_VALIDATED" in combined,
            "unregister_network_callback": "unregisterNetworkCallback" in combined,
            "activity_manager_memory": "getMemoryInfo" in combined,
            "debug_total_pss": "totalPss" in combined,
            "elapsed_realtime_nanos": "elapsedRealtimeNanos" in combined,
            "uses_current_time_millis_for_latency": uses_wall_clock_for_interval,
        }

    def check_litert_dependency_pin(self) -> dict[str, Any]:
        build_file = require_path(
            self.android_dir / "ondevice-llm" / "build.gradle.kts",
            "F2",
            "android/ondevice-llm/build.gradle.kts",
        )
        all_gradle = [
            strip_config_comments(
                build_file.read_text(encoding="utf-8", errors="replace"),
                build_file.suffix,
            )
        ]
        toml = self.android_dir / "gradle" / "libs.versions.toml"
        if toml.is_file():
            all_gradle.append(
                strip_config_comments(
                    toml.read_text(encoding="utf-8", errors="replace"),
                    toml.suffix,
                )
            )
        combined = "\n".join(all_gradle)

        banned_hits: list[str] = []
        for path in sorted(self.android_dir.rglob("*")):
            if not path.is_file() or "build" in path.parts:
                continue
            if path.suffix not in (".kt", ".kts", ".toml"):
                continue
            txt = strip_config_comments(
                path.read_text(encoding="utf-8", errors="replace"),
                path.suffix,
            )
            for banned in (
                "tasks-genai",
                "com.google.mediapipe",
                "litertlm-android:0.19.1",
                'litertlm = "0.19.1"',
            ):
                if banned in txt:
                    banned_hits.append(f"{path}: {banned}")

        has_pin = (
            "com.google.ai.edge.litertlm:litertlm-android:0.18.0" in combined
            or (
                "com.google.ai.edge.litertlm" in combined
                and "litertlm-android" in combined
                and "0.18.0" in combined
            )
        )
        return {"has_0_18_0_pin": has_pin, "banned_hits": banned_hits}

    def check_ondevice_lifecycle_guards(self) -> dict[str, bool]:
        src = require_path(
            self.android_dir / "ondevice-llm" / "src" / "main",
            "F2",
            "android/ondevice-llm/src/main",
        )
        kt_map = self._read_all_kt(src)
        assert kt_map, f"Contract violation [F2]: Zero .kt files found under {src}"
        combined = "\n".join(strip_kotlin_comments(t) for t in kt_map.values())
        return {
            "has_local_llm_engine": "interface LocalLlmEngine" in combined,
            "has_litert_engine": "class LiteRtLmEngine" in combined,
            "imports_litert_sdk": "com.google.ai.edge.litertlm" in combined,
            "has_mutex": "Mutex" in combined,
            "has_single_thread_executor": (
                "newSingleThreadExecutor" in combined
                or "limitedParallelism(1)" in combined
                or "newSingleThreadContext" in combined
                or "asCoroutineDispatcher" in combined
            ),
            "has_cancel_process": "cancelProcess" in combined,
            "has_gpu_and_cpu_backends": ("GPU" in combined and "CPU" in combined),
            "has_filesdir_models": ("filesDir" in combined and "models" in combined),
            "has_cachedir": "cacheDir" in combined,
            "has_sha256": ("SHA-256" in combined and "MessageDigest" in combined),
            "has_http_range_resume": ("Range" in combined and "bytes=" in combined),
            "has_atomic_rename": ("renameTo" in combined or "Files.move" in combined),
            "has_disk_check": ("usableSpace" in combined or "StatFs" in combined),
            "has_model_catalog": "ModelCatalog" in combined,
            "has_model_manager": "ModelManager" in combined,
        }

    def find_fake_llm_patterns_in_main(self) -> list[str]:
        require_path(self.android_dir, "F20", "android/ directory")
        violations: list[str] = []
        class_rx = re.compile(
            r"\b(?:class|object)\s+(?:Fake|Mock|Stub|Dummy|Canned)[A-Za-z0-9_]*(?:Engine|Llm|Runtime|Adapter)\b"
        )
        for mod in ("router-core", "telemetry", "ondevice-llm", "app"):
            src = require_path(
                self.android_dir / mod / "src" / "main",
                "F20",
                f"android/{mod}/src/main",
            )
            kt_files = self._read_all_kt(src)
            assert kt_files, f"Contract violation [F20]: Zero .kt source files found in {src}"
            for kt_path, text in kt_files.items():
                cleaned = strip_kotlin_comments(text)
                for m in class_rx.finditer(cleaned):
                    violations.append(f"{kt_path}: {m.group(0)}")
        return violations

    def check_assets_model_weights(self) -> list[str]:
        require_path(self.android_dir, "F3", "android/ directory")
        require_path(self.android_dir / "app" / "src" / "main", "F3", "android/app/src/main")
        violations: list[str] = []
        for assets_dir in self.android_dir.glob("*/src/main/assets"):
            if not assets_dir.is_dir():
                continue
            for p in assets_dir.rglob("*"):
                if not p.is_file():
                    continue
                low = p.name.lower()
                if low.endswith(FORBIDDEN_WEIGHT_EXTENSIONS) or low.endswith(".bin"):
                    violations.append(str(p))
        return violations

    def read_module_sources(
        self,
        module: str,
        source_set: str = "main",
        *,
        strip_comments: bool = True,
    ) -> dict[pathlib.Path, str]:
        src = require_path(
            self.android_dir / module / "src" / source_set,
            "F20",
            f"android/{module}/src/{source_set}",
        )
        files = self._read_all_kt(src)
        assert files, f"Contract violation [F20]: Zero .kt files found under {src}"
        if strip_comments:
            return {p: strip_kotlin_comments(t) for p, t in files.items()}
        return files


# =============================================================================
# Section I: Independent Mathematical Reference Oracles & Artifact Validators
# (Strictly Verification Oracles — NEVER a Fallback SUT!)
# =============================================================================


def oracle_normalize_prompt(text: str) -> str:
    """Canonical normalization per `PROJECT.md § 5.1`."""
    norm = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"\s+", " ", norm).strip()


def oracle_word_tokens(normalized: str) -> list[str]:
    """Canonical word tokenization regex `[a-z0-9]+(?:'[a-z0-9]+)?` per `PROJECT.md § 5.1`."""
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", normalized)


def _count_phrase_cues(normalized: str, cues: Sequence[str]) -> float:
    total = 0
    for cue in cues:
        pattern = r"\b" + re.escape(cue) + r"\b"
        total += len(re.findall(pattern, normalized))
    return float(total)


def oracle_extract_dense_features(raw_prompt: str) -> dict[str, float]:
    """Independent reference oracle for all 18 dense features in `PROJECT.md § 5.1`."""
    raw_trimmed = raw_prompt.strip()
    norm = oracle_normalize_prompt(raw_prompt)
    words = oracle_word_tokens(norm)

    if not raw_trimmed:
        sentence_count = 0.0
    else:
        segments = [
            seg.strip()
            for seg in re.split(r"(?:[.!?]+|\n+)", raw_trimmed)
            if seg.strip()
        ]
        sentence_count = float(max(1, len(segments)))

    avg_word_len = (
        sum(len(w) for w in words) / float(len(words)) if words else 0.0
    )
    qmarks = float(raw_trimmed.count("?"))
    has_multi_q = 1.0 if qmarks >= 2.0 else 0.0
    newlines = float(raw_prompt.count("\n"))
    list_items = float(
        sum(
            1
            for line in raw_prompt.splitlines()
            if re.match(r"^\s*(?:[-*•] |\d+[.)] )", line)
        )
    )
    code_chars = set("`{}[]<>;=/\\")
    denom = float(max(1, len(raw_trimmed)))
    code_ratio = sum(1 for ch in raw_trimmed if ch in code_chars) / denom
    has_colon_block = False
    search_pos = 0
    raw_len = len(raw_trimmed)
    while True:
        colon_idx = raw_trimmed.find(":", search_pos)
        if colon_idx == -1:
            break
        # Skip URL schemes like http:// or https:// without swallowing trailing `):`
        if raw_trimmed[colon_idx + 1 : colon_idx + 3] != "//" and (raw_len - colon_idx - 1) >= 60:
            has_colon_block = True
            break
        search_pos = colon_idx + 1
    has_embedded = (
        1.0
        if (
            "```" in raw_trimmed
            or has_colon_block
            or re.search(r'"[^"]{40,}"|\u201c[^\u201d]{40,}\u201d', raw_trimmed, re.DOTALL)
            is not None
        )
        else 0.0
    )
    url_count = float(len(re.findall(r"https?://", raw_trimmed, re.IGNORECASE)))
    digit_ratio = sum(1 for ch in raw_trimmed if "0" <= ch <= "9") / denom
    recent_years = float(len(re.findall(r"\b202[4-9]\b", norm)))
    temporal_cues = _count_phrase_cues(norm, TEMPORAL_RECENCY_CUES)
    comparative_cues = _count_phrase_cues(norm, COMPARATIVE_RESEARCH_CUES)
    citation_cues = _count_phrase_cues(norm, CITATION_WEB_CUES)
    local_prefix = (
        1.0
        if any(
            norm == p
            or (norm.startswith(p) and len(norm) > len(p) and not norm[len(p)].isalnum())
            for p in LOCAL_TRANSFORM_PREFIXES
        )
        else 0.0
    )
    est_tokens_ratio = min(4.0, (len(raw_trimmed) / 4.0) / 768.0)

    return {
        "char_len_log1p": math.log1p(len(raw_trimmed)),
        "word_count_log1p": math.log1p(len(words)),
        "sentence_count": sentence_count,
        "avg_word_len": avg_word_len,
        "question_mark_count": qmarks,
        "has_multiple_questions": has_multi_q,
        "newline_count": newlines,
        "list_item_count": list_items,
        "code_markup_ratio": code_ratio,
        "embedded_block_indicator": has_embedded,
        "url_count": url_count,
        "digit_ratio": digit_ratio,
        "recent_year_count": recent_years,
        "temporal_recency_cue_count": temporal_cues,
        "comparative_research_cue_count": comparative_cues,
        "citation_web_cue_count": citation_cues,
        "local_transform_prefix": local_prefix,
        "estimated_tokens_ratio": est_tokens_ratio,
    }


def oracle_compute_router_probabilities(
    model_json: dict[str, Any], raw_prompt: str
) -> dict[str, Any]:
    """Independent IEEE-754 float64 forward-pass oracle per `PROJECT.md § 5.1`."""
    norm = oracle_normalize_prompt(raw_prompt)
    words = oracle_word_tokens(norm)
    vocab: dict[str, dict[str, Any]] = model_json["tfidf_vocab"]

    term_counts: dict[str, int] = {}
    # Word 1-grams and 2-grams
    for w in words:
        key = f"w:{w}"
        if key in vocab:
            term_counts[key] = term_counts.get(key, 0) + 1
    for i in range(len(words) - 1):
        key = f"w:{words[i]} {words[i + 1]}"
        if key in vocab:
            term_counts[key] = term_counts.get(key, 0) + 1

    # Char 3-4 grams (supports both char_wb per-whitespace-token and padded full-string modes)
    if norm:
        text_preproc = model_json.get("text_preprocessing")
        char_mode = (
            str(text_preproc.get("char_mode", ""))
            if isinstance(text_preproc, dict)
            else ""
        )
        if char_mode == "char_wb_per_whitespace_token_codepoints":
            char_spans = [f" {tok} " for tok in norm.split(" ") if tok]
        else:
            char_spans = [f" {norm} "]
        for span in char_spans:
            for n in (3, 4):
                for i in range(len(span) - n + 1):
                    key = f"c:{span[i : i + n]}"
                    if key in vocab:
                        term_counts[key] = term_counts.get(key, 0) + 1

    # Ascending index order for deterministic float64 summation
    indexed_terms: list[tuple[int, float, list[float]]] = []
    norm_sq = 0.0
    for key, count in term_counts.items():
        spec = vocab[key]
        tfidf_val = (1.0 + math.log(float(count))) * float(spec["idf"])
        indexed_terms.append((int(spec["index"]), tfidf_val, list(spec["weights"])))
        norm_sq += tfidf_val * tfidf_val

    indexed_terms.sort(key=lambda item: item[0])
    l2 = math.sqrt(norm_sq)

    dense_map = oracle_extract_dense_features(raw_prompt)
    dense_specs = model_json["dense_features"]
    intercepts = [float(b) for b in model_json["intercepts"]]
    temperature = float(model_json["calibration"]["temperature"])
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"calibration.temperature must be finite and > 0, got {temperature}")
    classes = list(model_json.get("classes", ROUTER_CLASSES))

    logits = [0.0] * len(classes)
    for k in range(len(classes)):
        acc = 0.0
        if l2 > 0.0:
            for _, val, weights in indexed_terms:
                acc += (val / l2) * float(weights[k])
        for feat_spec in dense_specs:
            fname = feat_spec["name"]
            raw_v = float(dense_map[fname])
            std = float(feat_spec["std"])
            std_v = (raw_v - float(feat_spec["mean"])) / std if std > 0.0 else 0.0
            acc += std_v * float(feat_spec["weights"][k])
        acc += intercepts[k]
        logits[k] = acc / temperature

    max_z = max(logits)
    exps = [math.exp(z - max_z) for z in logits]
    exp_sum = sum(exps)
    probs = [e / exp_sum for e in exps]
    prob_dict = {cls: p for cls, p in zip(classes, probs)}
    p_cloud = prob_dict["CLOUD_FRESHNESS"] + prob_dict["CLOUD_COMPLEX_RESEARCH"]
    confidence = max(p_cloud, 1.0 - p_cloud)
    normalized_entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs) / math.log(4.0)

    return {
        "logits": logits,
        "probabilities": prob_dict,
        "p_cloud": p_cloud,
        "confidence": confidence,
        "normalized_entropy": normalized_entropy,
    }


def oracle_word_trigram_jaccard(text_a: str, text_b: str) -> float:
    """Word-trigram Jaccard similarity oracle per `PROJECT.md § 5.5`."""
    toks_a = oracle_word_tokens(oracle_normalize_prompt(text_a))
    toks_b = oracle_word_tokens(oracle_normalize_prompt(text_b))
    set_a = (
        {tuple(toks_a[i : i + 3]) for i in range(len(toks_a) - 2)}
        if len(toks_a) >= 3
        else set()
    )
    set_b = (
        {tuple(toks_b[i : i + 3]) for i in range(len(toks_b) - 2)}
        if len(toks_b) >= 3
        else set()
    )
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / float(len(union))


def luhn_valid(digits: str) -> bool:
    """Validate credit card number via Luhn Mod-10 checksum."""
    clean = re.sub(r"[^0-9]", "", digits)
    if not (13 <= len(clean) <= 19):
        return False
    total = 0
    for idx, ch in enumerate(reversed(clean)):
        d = ord(ch) - ord("0")
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return (total % 10) == 0


def iban_mod97_valid(iban: str) -> bool:
    """Validate IBAN via ISO 7064 Mod-97-10 checksum."""
    clean = re.sub(r"[\s-]", "", iban).upper()
    if not (15 <= len(clean) <= 34):
        return False
    if not re.match(r"^[A-Z]{2}[0-9]{2}[A-Z0-9]+$", clean):
        return False
    rearranged = clean[4:] + clean[:4]
    expanded = "".join(
        str(ord(ch) - ord("A") + 10) if "A" <= ch <= "Z" else ch for ch in rearranged
    )
    return (int(expanded) % 97) == 1


def aba_mod10_valid(routing: str) -> bool:
    """Validate 9-digit US ABA routing number via standard weighted Mod-10 checksum."""
    clean = re.sub(r"[^0-9]", "", routing)
    if len(clean) != 9:
        return False
    d = [ord(ch) - ord("0") for ch in clean]
    checksum = 3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + (d[2] + d[5] + d[8])
    return (checksum % 10) == 0


def ssn_ssa_valid(ssn: str) -> bool:
    """Validate US SSN against SSA area/group/serial validity rules."""
    clean = re.sub(r"[^0-9]", "", ssn)
    if len(clean) != 9:
        return False
    area = int(clean[:3])
    group = int(clean[3:5])
    serial = int(clean[5:])
    if area in (0, 666) or area >= 900:
        return False
    if group == 0 or serial == 0:
        return False
    return True


def sha256_file(path: pathlib.Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: pathlib.Path) -> Any:
    """Load a UTF-8 JSON file strictly."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    """Load a strict UTF-8 JSONL file (every non-empty line must be a JSON object)."""
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise AssertionError(
                f"Expected JSON object on line {lineno} of {path}, got {type(obj).__name__}"
            )
        rows.append(obj)
    return rows


def validate_json_with_schema(instance: Any, schema_path: pathlib.Path, feature: str = "F5") -> None:
    """Validate `instance` against JSON Schema (using lazy `jsonschema` if installed + stdlib check)."""
    require_path(schema_path, feature, f"JSON Schema {schema_path.name}")
    schema = load_json(schema_path)
    assert isinstance(schema, dict), f"Schema {schema_path} is not a JSON object."

    # Stdlib structural check always executes
    if schema.get("type") == "object":
        assert isinstance(instance, dict), f"Expected object for schema {schema_path.name}"
        for req_key in schema.get("required", []):
            assert req_key in instance, (
                f"Schema violation ({schema_path.name}): missing required key {req_key!r}"
            )

    # Full Draft 2020-12 / Draft-07 validation via lazy `jsonschema` when in `.venv`
    try:
        jsonschema_mod = importlib.import_module("jsonschema")
    except ImportError:
        return
    jsonschema_mod.validate(instance=instance, schema=schema)


def validate_svg_file(path: pathlib.Path, feature: str = "F18") -> dict[str, Any]:
    """Validate an SVG artifact via stdlib XML parsing and geometry element checks."""
    require_path(path, feature, f"SVG plot {path.name}")
    raw = path.read_text(encoding="utf-8")
    assert len(raw) > 1_000, f"SVG file {path} unexpectedly small ({len(raw)} bytes)"
    root = ET.fromstring(raw)
    assert root.tag.split("}")[-1].lower() == "svg", f"Unexpected SVG root tag: {root.tag}"
    geom_tags = ("path", "circle", "rect", "line", "polyline", "polygon", "text")
    counts = {tag: 0 for tag in geom_tags}
    for elem in root.iter():
        local = elem.tag.split("}")[-1].lower()
        if local in counts:
            counts[local] += 1
    assert sum(counts.values()) > 0, f"SVG {path} has zero geometry/text elements"
    return {"size_bytes": len(raw.encode("utf-8")), "counts": counts, "text": raw}


def validate_png_file(
    path: pathlib.Path,
    *,
    min_width: int = 400,
    min_height: int = 300,
    min_bytes: int = 5_000,
    feature: str = "F18",
) -> dict[str, Any]:
    """Validate a PNG artifact signature, IHDR dimensions, chunk integrity, and file size."""
    require_path(path, feature, f"PNG plot {path.name}")
    data = path.read_bytes()
    assert len(data) >= min_bytes, f"PNG {path} too small ({len(data)} < {min_bytes} bytes)"
    assert len(data) >= 24, f"PNG {path} truncated before IHDR header ({len(data)} bytes)"
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG magic signature in {path}"
    assert data[12:16] == b"IHDR", f"Missing IHDR chunk in PNG {path}"
    width, height = struct.unpack(">II", data[16:24])
    assert width >= min_width and height >= min_height, (
        f"PNG {path} dimensions too small: {width}x{height} (expected >= {min_width}x{min_height})"
    )
    pos = 8
    has_idat = False
    has_iend = False
    while pos + 12 <= len(data):
        chunk_len = struct.unpack(">I", data[pos : pos + 4])[0]
        chunk_type = data[pos + 4 : pos + 8]
        next_pos = pos + 12 + chunk_len
        assert next_pos <= len(data), f"Truncated PNG chunk {chunk_type!r} in {path}"
        if chunk_type == b"IDAT" and chunk_len > 0:
            has_idat = True
        elif chunk_type == b"IEND":
            has_iend = True
            break
        pos = next_pos
    assert has_idat, f"PNG {path} missing non-empty IDAT image data chunk"
    assert has_iend, f"PNG {path} missing IEND terminator chunk"
    return {"width": width, "height": height, "size_bytes": len(data)}


def compute_quantile(values: Sequence[float], q: float) -> float:
    """Compute linear-interpolated quantile `q in [0, 1]` via pure stdlib math."""
    assert values, "Cannot compute quantile of empty sequence"
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


# -----------------------------------------------------------------------------
# Pure-Stdlib Markdown & Documentation Contract Helpers (CH-8 / Feature F22)
# -----------------------------------------------------------------------------

_MD_REPO_PREFIXES: tuple[str, ...] = (
    "shared/",
    "router_core/",
    "backend/",
    "evals/",
    "android/",
    "docs/",
    "tests/",
    ".github/",
)

_MD_ROOT_FILES: frozenset[str] = frozenset(
    {
        "README.md",
        "PROJECT.md",
        "Makefile",
        "pyproject.toml",
        "TEST_INFRA.md",
        "LICENSE",
    }
)


_CM_ASCII_PUNCT: frozenset[str] = frozenset(string.punctuation)
_WIN_DRIVE_RX = re.compile(r"^[A-Za-z]:[/\\]")
_GITIGNORED_OR_BUILD_EXTENSIONS: tuple[str, ...] = (
    ".apk",
    ".aab",
    ".jar",
    ".litertlm",
    ".gguf",
    ".bin",
    ".pyc",
)


def parse_markdown_fences(text: str) -> dict[str, Any]:
    """Track CommonMark backtick/tilde code fences and return non-fenced prose lines."""
    lines = text.splitlines()
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_bq_depth = 0
    fence_count = 0
    unclosed_line: int | None = None
    prose_out: list[str] = []
    prose_lines: list[tuple[int, str]] = []

    open_rx = re.compile(r"^((?:\s*>\s*)*) {0,3}(`{3,}|~{3,})(.*)$")
    close_rx = re.compile(r"^((?:\s*>\s*)*) {0,3}(`{3,}|~{3,})[ \t]*$")

    for lineno, line in enumerate(lines, 1):
        if not in_fence:
            m = open_rx.match(line)
            if m:
                bq_prefix = m.group(1)
                marker = m.group(2)
                info = m.group(3)
                # CommonMark: info strings for backtick code blocks cannot contain backticks.
                if marker[0] == "`" and "`" in info:
                    prose_out.append(line)
                    prose_lines.append((lineno, line))
                else:
                    in_fence = True
                    fence_char = marker[0]
                    fence_len = len(marker)
                    fence_bq_depth = bq_prefix.count(">")
                    fence_count += 1
                    unclosed_line = lineno
                    prose_out.append("")
            else:
                prose_out.append(line)
                prose_lines.append((lineno, line))
        else:
            m_close = close_rx.match(line)
            if (
                m_close
                and m_close.group(1).count(">") == fence_bq_depth
                and m_close.group(2)[0] == fence_char
                and len(m_close.group(2)) >= fence_len
            ):
                in_fence = False
                fence_char = ""
                fence_len = 0
                fence_bq_depth = 0
                unclosed_line = None
            prose_out.append("")

    return {
        "balanced": not in_fence,
        "fence_count": fence_count,
        "unclosed_line": unclosed_line if in_fence else None,
        "prose_text": "\n".join(prose_out),
        "prose_lines": prose_lines,
    }


def github_heading_slug(title: str) -> str:
    """Compute GitHub-Flavored Markdown (GFM) heading anchor slug."""
    s = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", title)
    s = re.sub(r"<[^>]+>", "", s)
    s = s.replace("`", "").replace("*", "")
    s = re.sub(r"(?<![A-Za-z0-9])_+|_+(?![A-Za-z0-9])", "", s)
    s = s.strip().lower()
    s = re.sub(r"[^\w\s-]", "", s, flags=re.UNICODE)
    s = s.replace("\t", " ").replace(" ", "-")
    return s


def extract_markdown_headings(text: str) -> dict[str, Any]:
    """Extract ATX headings, GFM slugs (with duplicate suffixes), HTML anchors, and empty sections."""
    fence_info = parse_markdown_fences(text)
    raw_lines = text.splitlines()
    atx_rx = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*$")
    html_anchor_rx = re.compile(
        r"""<a\b[^>]*\b(?:id|name)\s*=\s*["']([^"']+)["']""",
        re.IGNORECASE,
    )

    headings: list[dict[str, Any]] = []
    empty_headings: list[int] = []
    slug_counts: dict[str, int] = {}
    slugs: set[str] = set()
    html_anchors: set[str] = set()

    for lineno, line in fence_info["prose_lines"]:
        for am in html_anchor_rx.finditer(line):
            anchor_val = am.group(1).strip().lower()
            if anchor_val:
                html_anchors.add(anchor_val)

        m = atx_rx.match(line)
        if not m:
            continue
        level = len(m.group(1))
        raw_title = (m.group(2) or "").strip()
        # CommonMark optional closing hash sequence preceded by whitespace (or all hashes).
        cleaned_title = re.sub(r"(?:^|[ \t]+)#+[ \t]*$", "", raw_title).strip()
        if not cleaned_title:
            empty_headings.append(lineno)
            continue

        base_slug = github_heading_slug(cleaned_title)
        if base_slug not in slug_counts:
            slug_counts[base_slug] = 0
            slug = base_slug
        else:
            slug_counts[base_slug] += 1
            slug = f"{base_slug}-{slug_counts[base_slug]}"
            while slug in slugs:
                slug_counts[base_slug] += 1
                slug = f"{base_slug}-{slug_counts[base_slug]}"
        slugs.add(slug)
        headings.append(
            {
                "lineno": lineno,
                "level": level,
                "title": cleaned_title,
                "slug": slug,
            }
        )

    empty_sections: list[dict[str, Any]] = []
    total_lines = len(raw_lines)
    for idx, heading in enumerate(headings):
        start_line = heading["lineno"]  # 1-indexed heading line -> 0-indexed next line
        end_line_1idx = total_lines + 1
        for next_h in headings[idx + 1 :]:
            if next_h["level"] <= heading["level"]:
                end_line_1idx = next_h["lineno"]
                break
        section_lines = raw_lines[start_line : end_line_1idx - 1]
        if not any(ln.strip() for ln in section_lines):
            empty_sections.append(heading)

    return {
        "headings": headings,
        "empty_headings": empty_headings,
        "empty_sections": empty_sections,
        "slugs": slugs,
        "html_anchors": html_anchors,
        "all_anchors": slugs | html_anchors,
    }


def _scan_inline_code_spans_on_line(line: str) -> tuple[list[str], str]:
    """Scan CommonMark backtick inline code spans on one line; return (spans, masked_line)."""
    spans: list[str] = []
    masked_parts: list[str] = []
    n = len(line)
    i = 0
    while i < n:
        if line[i] != "`":
            masked_parts.append(line[i])
            i += 1
            continue
        run_start = i
        while i < n and line[i] == "`":
            i += 1
        tick_len = i - run_start
        # Search for matching exact-length closing backtick run
        search_pos = i
        close_start = -1
        while search_pos < n:
            if line[search_pos] != "`":
                search_pos += 1
                continue
            c_start = search_pos
            while search_pos < n and line[search_pos] == "`":
                search_pos += 1
            if (search_pos - c_start) == tick_len:
                close_start = c_start
                break
        if close_start >= 0:
            raw_content = line[i:close_start]
            if (
                len(raw_content) >= 2
                and raw_content.startswith(" ")
                and raw_content.endswith(" ")
                and raw_content.strip(" ") != ""
            ):
                raw_content = raw_content[1:-1]
            spans.append(raw_content)
            masked_parts.append(" " * (close_start + tick_len - run_start))
            i = close_start + tick_len
        else:
            masked_parts.append("`" * tick_len)
    return spans, "".join(masked_parts)


def extract_inline_code_spans(text: str) -> list[tuple[int, str]]:
    """Extract all `(lineno, content)` backtick inline code spans outside fenced code blocks."""
    fence_info = parse_markdown_fences(text)
    results: list[tuple[int, str]] = []
    for lineno, line in fence_info["prose_lines"]:
        spans, _ = _scan_inline_code_spans_on_line(line)
        for sp in spans:
            results.append((lineno, sp))
    return results


def strip_markdown_code(text: str) -> str:
    """Return prose text with both fenced code blocks and inline backtick code spans masked."""
    fence_info = parse_markdown_fences(text)
    masked_lines: list[str] = []
    for _, line in fence_info["prose_lines"]:
        _, masked = _scan_inline_code_spans_on_line(line)
        masked_lines.append(masked)
    return "\n".join(masked_lines)


def _parse_md_link_target(inner: str) -> str:
    """Extract destination URL/path from inside `(...)`, handling `<...>` and optional titles."""
    s = inner.strip()
    if not s:
        return ""
    if s.startswith("<"):
        out_angle: list[str] = []
        i = 1
        while i < len(s):
            ch = s[i]
            if ch == "\\" and i + 1 < len(s) and s[i + 1] in _CM_ASCII_PUNCT:
                out_angle.append(s[i + 1])
                i += 2
                continue
            if ch == ">":
                return "".join(out_angle).strip()
            out_angle.append(ch)
            i += 1
    if _WIN_DRIVE_RX.match(s):
        # Preserve Windows drive-letter absolute paths verbatim before any escape processing.
        out_win: list[str] = []
        depth = 0
        for ch in s:
            if ch == "(":
                depth += 1
            elif ch == ")" and depth > 0:
                depth -= 1
            elif ch.isspace() and depth == 0:
                break
            out_win.append(ch)
        return "".join(out_win)
    # Target stops at first whitespace followed by optional title ("..." or '...' or (...))
    out: list[str] = []
    depth = 0
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s) and s[i + 1] in _CM_ASCII_PUNCT:
            out.append(s[i + 1])
            i += 2
            continue
        if ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        elif ch.isspace() and depth == 0:
            break
        out.append(ch)
        i += 1
    return "".join(out)


def extract_markdown_links(text: str) -> list[dict[str, Any]]:
    """Extract inline Markdown links & images outside code fences and inline code spans."""
    fence_info = parse_markdown_fences(text)
    links: list[dict[str, Any]] = []

    for lineno, line in fence_info["prose_lines"]:
        _, masked = _scan_inline_code_spans_on_line(line)
        n = len(masked)
        i = 0
        while i < n:
            if masked[i] == "\\" and i + 1 < n:
                i += 2
                continue
            if masked[i] != "[":
                i += 1
                continue
            is_image = i > 0 and masked[i - 1] == "!" and not (i >= 2 and masked[i - 2] == "\\")
            # Scan balanced [...] label
            j = i + 1
            bracket_depth = 1
            while j < n and bracket_depth > 0:
                if masked[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if masked[j] == "[":
                    bracket_depth += 1
                elif masked[j] == "]":
                    bracket_depth -= 1
                    if bracket_depth == 0:
                        break
                j += 1
            if bracket_depth != 0 or j + 1 >= n or masked[j + 1] != "(":
                i += 1
                continue
            label = line[i + 1 : j]
            # Scan balanced (...) destination, tracking <...> targets and post-whitespace titles
            k = j + 2
            paren_depth = 1
            in_angle = False
            seen_dest_nonspace = False
            in_title_region = False
            in_quote: str | None = None
            while k < n and paren_depth > 0:
                ch = masked[k]
                if ch == "\\" and k + 1 < n and masked[k + 1] in _CM_ASCII_PUNCT:
                    k += 2
                    continue
                if in_quote is not None:
                    if ch == in_quote:
                        in_quote = None
                elif in_angle:
                    if ch == ">":
                        in_angle = False
                else:
                    if not seen_dest_nonspace:
                        if ch.isspace():
                            k += 1
                            continue
                        seen_dest_nonspace = True
                        if ch == "<":
                            in_angle = True
                            k += 1
                            continue
                    if ch.isspace() and paren_depth == 1:
                        in_title_region = True
                    elif in_title_region and ch in ('"', "'"):
                        in_quote = ch
                    elif ch == "(":
                        paren_depth += 1
                    elif ch == ")":
                        paren_depth -= 1
                        if paren_depth == 0:
                            break
                k += 1
            if paren_depth != 0:
                i = j + 1
                continue

            raw_inner = line[j + 2 : k]
            raw_target = _parse_md_link_target(raw_inner)
            raw_stripped = raw_inner.strip()
            low = raw_target.lower()
            fragment: str | None = None
            if low.startswith(("http://", "https://", "mailto:")):
                kind = "external"
                clean_target = raw_target
            elif raw_target.startswith("#"):
                kind = "anchor"
                clean_target = ""
                fragment = urllib.parse.unquote(raw_target[1:])
            elif (
                raw_target.startswith("/")
                or low.startswith("file://")
                or bool(_WIN_DRIVE_RX.match(raw_target))
                or bool(_WIN_DRIVE_RX.match(raw_stripped))
            ):
                kind = "absolute_local"
                clean_target = raw_target
            else:
                kind = "relative"
                path_part = raw_target
                if "#" in path_part:
                    path_part, frag_raw = path_part.split("#", 1)
                    fragment = urllib.parse.unquote(frag_raw)
                if "?" in path_part:
                    path_part = path_part.split("?", 1)[0]
                clean_target = urllib.parse.unquote(path_part)

            links.append(
                {
                    "lineno": lineno,
                    "label": label,
                    "raw_target": raw_target,
                    "clean_target": clean_target,
                    "fragment": fragment,
                    "is_image": is_image,
                    "kind": kind,
                }
            )
            i = k + 1

    return links


def is_gitignored_or_build_generated_path(rel_path: str) -> bool:
    """Return True for gitignored runtime/build outputs that need not exist on a clean checkout."""
    norm = rel_path.strip().replace("\\", "/").lstrip("./")
    low = norm.lower()
    parts = [p for p in low.split("/") if p]
    if not parts:
        return False
    if parts[-1] == ".env" or low.endswith("/.env"):
        return True
    if any(p in ("build", ".venv", ".gradle", "__pycache__") for p in parts):
        return True
    if low.endswith(_GITIGNORED_OR_BUILD_EXTENSIONS):
        return True
    return False


def extract_concrete_repo_paths(text: str) -> list[tuple[int, str]]:
    """Extract deduplicated concrete repo file/dir paths from inline code spans outside fences."""
    forbidden_substrings = ("*", "?", "{", "}", "<", ">", "...", "[", "]", "|", "$", "://")
    frag_suffix_rx = re.compile(r"#.*$")
    pytest_node_rx = re.compile(r"::[^\s]+$")
    line_or_sym_suffix_rx = re.compile(
        r":(?:L?\d+(?:[-:]L?\d+)?|[A-Za-z_][A-Za-z0-9_.]*)$"
    )
    seen: set[str] = set()
    out: list[tuple[int, str]] = []

    for lineno, raw_span in extract_inline_code_spans(text):
        tok = raw_span.strip()
        if not tok or any(ch.isspace() for ch in tok):
            continue
        if any(bad in tok for bad in forbidden_substrings):
            continue
        while tok.startswith("./"):
            tok = tok[2:]
        tok = frag_suffix_rx.sub("", tok)
        tok = pytest_node_rx.sub("", tok)
        tok = line_or_sym_suffix_rx.sub("", tok).strip()
        if not tok:
            continue
        if tok in _MD_ROOT_FILES or any(tok.startswith(prefix) for prefix in _MD_REPO_PREFIXES):
            if tok not in seen:
                seen.add(tok)
                out.append((lineno, tok))

    return out


# =============================================================================
# Section I: Unified M5 Eval Metrics & Per-Prompt CSV Reconciliation Helpers
# =============================================================================


def extract_eval_setups_map(metrics: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Normalize `router_eval_metrics.json` setup records into a lowercase-keyed dict."""
    raw = (
        metrics.get("setups")
        or metrics.get("systems")
        or metrics.get("benchmarks")
        or metrics.get("comparisons")
        or metrics
    )
    out: dict[str, dict[str, Any]] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, dict):
                out[str(k).lower()] = v
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                name = str(item.get("name") or item.get("setup") or item.get("id") or "").lower()
                if name:
                    out[name] = item
    if not out:
        raise AssertionError(
            f"Unexpected setups container in router_eval_metrics.json: {list(metrics.keys())}"
        )
    return out


def find_eval_setup(setups: dict[str, dict[str, Any]], *keywords: str) -> dict[str, Any]:
    """Locate a named benchmark setup matching all (or fallback any) keywords."""
    for name, val in setups.items():
        if all(kw in name for kw in keywords):
            return val
    for name, val in setups.items():
        if any(kw in name for kw in keywords):
            return val
    raise AssertionError(f"Setup matching {keywords!r} not found in {sorted(setups.keys())}")


def extract_eval_metric_float(
    entry: dict[str, Any],
    *keys: str,
    fallback_containers: Sequence[dict[str, Any]] = (),
) -> float:
    """Extract a float metric across canonical flat and nested eval-metrics schemas."""
    nested_blocks = ("routing", "latency", "latency_ms", "cost", "calibration", "metrics")
    for container in (entry, *fallback_containers):
        if not isinstance(container, dict):
            continue
        for k in keys:
            val = container.get(k)
            if val is not None and not isinstance(val, (dict, list, bool)):
                return float(val)
        for nested_key in nested_blocks:
            sub = container.get(nested_key)
            if isinstance(sub, dict):
                for k in keys:
                    val = sub.get(k)
                    if val is not None and not isinstance(val, (dict, list, bool)):
                        return float(val)
    raise AssertionError(f"Missing metric keys {keys!r} in {entry!r}")


def extract_eval_router_p95_ms(metrics: dict[str, Any], hybrid_setup: dict[str, Any]) -> float:
    """Extract router inference P95 latency (ms) without confusing it with E2E total latency."""
    lat_block = metrics.get("router_latency_ms")
    if isinstance(lat_block, dict):
        for k in ("p95", "p95_ms", "router_p95_ms", "python_p95_ms", "p95_router_ms"):
            val = lat_block.get(k)
            if val is not None and not isinstance(val, (dict, list, bool)):
                return float(val)
        py_sub = lat_block.get("python")
        if isinstance(py_sub, dict):
            for k in ("p95", "p95_ms", "router_p95_ms"):
                val = py_sub.get(k)
                if val is not None and not isinstance(val, (dict, list, bool)):
                    return float(val)
    return extract_eval_metric_float(
        hybrid_setup,
        "router_p95_ms",
        "router_latency_p95_ms",
        "p95_router_ms",
        "python_p95_ms",
        "classifier_p95_ms",
        fallback_containers=(metrics,),
    )


def reconcile_per_prompt_csv_with_hybrid_metrics(
    csv_rows: Sequence[dict[str, str]],
    hybrid_setup: dict[str, Any],
    *,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Validate 150-row `per_prompt_results.csv` cells and reconcile (accuracy, FPR, FNR) to `tol`."""
    assert len(csv_rows) == 150, f"Expected 150 CSV rows, got {len(csv_rows)}"
    headers = set(csv_rows[0].keys())

    id_col = next((c for c in ("id", "prompt_id") if c in headers), None)
    bucket_col = next((c for c in ("bucket", "stratum") if c in headers), None)
    p_col = next((c for c in ("p_cloud", "hybrid_p_cloud", "ml_p_cloud") if c in headers), None)
    gt_cols = [
        c
        for c in (
            "expected_target_strict_local",
            "expected_target",
            "ground_truth",
            "expected_route",
            "true_target",
        )
        if c in headers
    ]
    pred_cols = [
        c
        for c in (
            "hybrid_final_target",
            "hybrid_effective_target",
            "hybrid_resolved_target",
            "hybrid_target",
            "predicted_target",
            "ml_target",
            "hybrid_route",
            "router_target",
        )
        if c in headers
    ]
    casc_bool_col = next(
        (
            c
            for c in ("hybrid_cascade_escalated", "cascade_escalated", "cascaded_to_cloud")
            if c in headers
        ),
        None,
    )
    assert id_col and bucket_col and p_col and gt_cols and pred_cols, (
        f"Missing required CSV columns in {sorted(headers)} "
        f"(id={id_col}, bucket={bucket_col}, p_cloud={p_col}, gt={gt_cols}, pred={pred_cols})"
    )

    for row in csv_rows:
        for col in (id_col, bucket_col, p_col, gt_cols[0], pred_cols[0]):
            val = (row.get(col) or "").strip()
            assert val and val.lower() != "nan", f"Missing/NaN cell in column `{col}`: {row}"
        p_val = float(row[p_col])
        assert math.isfinite(p_val) and 0.0 <= p_val <= 1.0, (
            f"Invalid p_cloud value {p_val!r} in row {row.get(id_col)!r}"
        )

    json_acc = extract_eval_metric_float(hybrid_setup, "routing_accuracy", "accuracy")
    json_fpr = extract_eval_metric_float(
        hybrid_setup, "fpr", "false_positive_rate", "false_escalation_rate"
    )
    json_fnr = extract_eval_metric_float(
        hybrid_setup, "fnr", "false_negative_rate", "missed_escalation_rate"
    )

    def _is_cloud_label(raw: str) -> bool:
        up = raw.strip().upper()
        return up == "CLOUD" or up.startswith("CLOUD_")

    def _compute_for_pair(
        gt_col: str, pred_col: str, *, apply_cascade_flag: bool = False
    ) -> tuple[float, float, float] | None:
        tp = fp = tn = fn = 0
        for row in csv_rows:
            gt_raw = (row.get(gt_col) or "").strip()
            pred_raw = (row.get(pred_col) or "").strip()
            if not gt_raw or gt_raw.lower() == "nan" or not pred_raw or pred_raw.lower() == "nan":
                return None
            gt_cloud = _is_cloud_label(gt_raw)
            pred_cloud = _is_cloud_label(pred_raw)
            if apply_cascade_flag and casc_bool_col and not pred_cloud:
                if (row.get(casc_bool_col) or "").strip().lower() in ("true", "1", "yes"):
                    pred_cloud = True
            if gt_cloud and pred_cloud:
                tp += 1
            elif (not gt_cloud) and pred_cloud:
                fp += 1
            elif (not gt_cloud) and (not pred_cloud):
                tn += 1
            else:
                fn += 1
        acc = (tp + tn) / float(len(csv_rows))
        fpr = fp / float(max(1, fp + tn))
        fnr = fn / float(max(1, fn + tp))
        return acc, fpr, fnr

    attempts: list[str] = []
    cascade_modes = (False, True) if casc_bool_col else (False,)
    for gt_col in gt_cols:
        for pred_col in pred_cols:
            for apply_casc in cascade_modes:
                computed = _compute_for_pair(gt_col, pred_col, apply_cascade_flag=apply_casc)
                if computed is None:
                    continue
                acc, fpr, fnr = computed
                if (
                    abs(acc - json_acc) <= tol
                    and abs(fpr - json_fpr) <= tol
                    and abs(fnr - json_fnr) <= tol
                ):
                    return {
                        "gt_col": gt_col,
                        "pred_col": pred_col,
                        "p_col": p_col,
                        "accuracy": acc,
                        "fpr": fpr,
                        "fnr": fnr,
                        "json_accuracy": json_acc,
                        "json_fpr": json_fpr,
                        "json_fnr": json_fnr,
                    }
                attempts.append(
                    f"({gt_col}, {pred_col}, casc={apply_casc}): "
                    f"csv=(acc={acc:.6f}, fpr={fpr:.6f}, fnr={fnr:.6f})"
                )

    raise AssertionError(
        f"per_prompt_results.csv did not reconcile within {tol} against router_eval_metrics.json "
        f"hybrid metrics (acc={json_acc:.6f}, fpr={json_fpr:.6f}, fnr={json_fnr:.6f}). "
        f"Tried: {'; '.join(attempts)}"
    )


