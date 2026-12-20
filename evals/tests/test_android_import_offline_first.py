"""Tests for unified 9-strategy Android telemetry import including offline_first_reconcile (H2.3)."""

from __future__ import annotations

import json
from pathlib import Path

from router_evals.benchmark.android_import import import_android_telemetry


def test_import_android_telemetry_includes_offline_first_reconcile_pss_and_uncertainty(
    tmp_path: Path,
) -> None:
    jsonl_path = tmp_path / "session.jsonl"
    records = [
        {
            "schema_version": "1.0.0",
            "provenance": "[LIVE_MEASURED]",
            "session_id": "android_test_1",
            "turn_id": "turn_1",
            "route_target": "LOCAL",
            "routing_strategy": "offline_first_reconcile",
            "primary_reason": "DRAFT_NEEDS_CHECK",
            "backend": "llama_cpp_jni",
            "router_latency_ms": 0.42,
            "ttft_ms": 620.0,
            "total_latency_ms": 2100.0,
            "decode_tokens_per_sec": 18.5,
            "memory_pss_before_mb": 1400,
            "memory_pss_after_mb": 1520,
            "memory_pss_delta_mb": 120,
            "estimated_cost_usd": 0.0,
            "actual_cost_usd": 0.0,
            "calibrated_uncertainty": 0.87,
            "device_context": {
                "device_model": "Pixel 10 Pro XL",
                "os_api_level": 36,
                "memory": {"process_pss_mb": 1520},
                "thermal": {"effective_status": "NONE"},
            },
        },
        {
            "schema_version": "1.0.0",
            "provenance": "[LIVE_MEASURED]",
            "session_id": "android_test_1",
            "turn_id": "turn_2",
            "route_target": "CLOUD",
            "routing_strategy": "v3_full_stack",
            "primary_reason": "ML_CLOUD",
            "backend": "CLOUD",
            "router_latency_ms": 0.85,
            "ttft_ms": 840.0,
            "total_latency_ms": 1750.0,
            "memory_pss_before_mb": 420,
            "memory_pss_after_mb": 430,
            "memory_pss_delta_mb": 10,
            "estimated_cost_usd": 0.0012,
            "actual_cost_usd": 0.0011,
            "device_context": {
                "device_model": "Pixel 10 Pro XL",
                "os_api_level": 36,
                "memory": {"process_pss_mb": 430},
                "thermal": {"effective_status": "NONE"},
            },
        },
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    summary = import_android_telemetry(jsonl_path)
    assert summary["valid_records"] == 2
    assert "offline_first_reconcile" in summary["by_strategy"]
    assert "v3_full_stack" in summary["by_strategy"]

    of_stats = summary["by_strategy"]["offline_first_reconcile"]
    assert of_stats["count"] == 1
    assert of_stats["process_pss_mb"]["p50"] == 1520.0
    assert of_stats["memory_pss_delta_mb"]["p50"] == 120.0
    assert of_stats["calibrated_uncertainty"]["p50"] == 0.87
    assert of_stats["total_cost_usd"] == 0.0
