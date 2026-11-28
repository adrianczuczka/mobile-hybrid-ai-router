"""Shared pytest fixtures for router_core unit, conformance, and SLA tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from router_core.engine import HybridRouterEngine
from router_core.features import DEFAULT_CUE_LISTS, DENSE_FEATURE_NAMES, WORD_TOKEN_REGEX
from router_core.model_loader import (
    PII_RULES_FILENAME,
    POLICY_DEFAULTS_FILENAME,
    PRICING_FILENAME,
    load_pii_rules,
    load_policy_defaults,
    load_pricing,
    resolve_artifacts_dir,
    stamp_model_sha256_json,
)
from router_core.types import (
    BatteryContext,
    DenseFeatureSpec,
    DeviceContext,
    LocalEngineContext,
    MemoryContext,
    ModelThresholds,
    NetworkContext,
    NetworkTransport,
    RouterModelArtifact,
    TfidfTermSpec,
    ThermalContext,
    ThermalStatus,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMAS_DIR = REPO_ROOT / "shared" / "schemas"
ARTIFACTS_DIR = REPO_ROOT / "shared" / "router_model"
CONFORMANCE_PATH = REPO_ROOT / "shared" / "conformance" / "golden_routing_cases.json"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def schemas_dir() -> Path:
    return SCHEMAS_DIR


@pytest.fixture(scope="session")
def real_engine() -> HybridRouterEngine:
    return HybridRouterEngine.default()


@pytest.fixture(scope="session")
def real_pii_rules():
    return load_pii_rules(resolve_artifacts_dir() / PII_RULES_FILENAME)


@pytest.fixture(scope="session")
def real_policy_defaults():
    return load_policy_defaults(resolve_artifacts_dir() / POLICY_DEFAULTS_FILENAME)


@pytest.fixture(scope="session")
def real_pricing():
    return load_pricing(resolve_artifacts_dir() / PRICING_FILENAME)


@pytest.fixture
def healthy_context() -> DeviceContext:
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


def make_analytical_model(
    *,
    temperature: float = 1.5,
    vocab: dict[str, TfidfTermSpec] | None = None,
    dense_weights: dict[str, tuple[float, float, float, float]] | None = None,
    intercepts: tuple[float, float, float, float] = (0.1, -0.1, 0.2, -0.2),
) -> RouterModelArtifact:
    """Construct a small hand-verifiable RouterModelArtifact for exact math unit tests."""
    tfidf_vocab = (
        vocab
        if vocab is not None
        else {
            "w:summarize": TfidfTermSpec(index=0, idf=2.0, weights=(3.0, -0.5, -1.5, -1.0)),
            "w:latest": TfidfTermSpec(index=1, idf=2.5, weights=(-1.0, -1.0, 3.0, 0.5)),
            "w:compare": TfidfTermSpec(index=2, idf=1.8, weights=(-1.0, -0.8, 0.2, 3.2)),
            "c: sum": TfidfTermSpec(index=3, idf=1.5, weights=(1.2, 0.0, -0.6, -0.6)),
        }
    )
    dw = dense_weights or {}
    dense_specs = tuple(
        DenseFeatureSpec(
            name=name,
            mean=0.0,
            std=1.0,
            weights=dw.get(name, (0.0, 0.0, 0.0, 0.0)),
        )
        for name in DENSE_FEATURE_NAMES
    )
    return RouterModelArtifact(
        schema_version="1.0.0",
        model_id="analytical-test-v1",
        architecture="tfidf_dense_multinomial_logreg",
        trained_at_utc="2026-11-28T00:00:00Z",
        train_dataset_sha256="0" * 64,
        artifact_sha256="a" * 64,
        classes=(
            "LOCAL_TRANSFORM",
            "LOCAL_SIMPLE_QA",
            "CLOUD_FRESHNESS",
            "CLOUD_COMPLEX_RESEARCH",
        ),
        temperature=temperature,
        thresholds=ModelThresholds(tau_low=0.38, tau_high=0.62, default_binary_tau=0.50),
        text_preprocessing={
            "lowercase": True,
            "unicode_norm": "NFKC",
            "collapse_whitespace": True,
            "word_token_regex": WORD_TOKEN_REGEX,
            "word_ngram_range": [1, 2],
            "char_wb_ngram_range": [3, 4],
            "char_mode": "char_wb_per_whitespace_token_codepoints",
            "sublinear_tf": True,
            "l2_normalize_tfidf": True,
        },
        cue_lists=DEFAULT_CUE_LISTS,
        tfidf_vocab=tfidf_vocab,
        dense_features=dense_specs,
        intercepts=intercepts,
        metadata={},
    )


def write_stamped_model_json(path: Path, model: RouterModelArtifact) -> tuple[Path, str]:
    """Serialize a RouterModelArtifact to disk with a valid raw-UTF-8 artifact_sha256."""
    payload: dict[str, Any] = {
        "schema_version": model.schema_version,
        "model_id": model.model_id,
        "architecture": model.architecture,
        "trained_at_utc": model.trained_at_utc,
        "train_dataset_sha256": model.train_dataset_sha256,
        "artifact_sha256": "",
        "classes": list(model.classes),
        "calibration": {"temperature": model.temperature},
        "thresholds": {
            "tau_low": model.thresholds.tau_low,
            "tau_high": model.thresholds.tau_high,
            "default_binary_tau": model.thresholds.default_binary_tau,
        },
        "text_preprocessing": dict(model.text_preprocessing),
        "cue_lists": {k: list(v) for k, v in model.cue_lists.items()},
        "tfidf_vocab": {
            term: {
                "index": spec.index,
                "idf": spec.idf,
                "weights": list(spec.weights),
            }
            for term, spec in model.tfidf_vocab.items()
        },
        "dense_features": [
            {
                "name": spec.name,
                "mean": spec.mean,
                "std": spec.std,
                "weights": list(spec.weights),
            }
            for spec in model.dense_features
        ],
        "intercepts": list(model.intercepts),
    }
    text, digest = stamp_model_sha256_json(payload)
    path.write_text(text, encoding="utf-8")
    return path, digest
