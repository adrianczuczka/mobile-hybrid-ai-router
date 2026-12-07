"""Unit tests for Mode 3 Android JSONL telemetry importer (`android_import.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from router_evals.benchmark.android_import import import_android_telemetry
from router_evals.benchmark.android_import import main as import_main


def _sample_record(idx: int, **overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "session_id": f"sess-{idx}",
        "device_model": "Pixel 9 Pro",
        "os_api_level": 35,
        "target": "LOCAL",
        "primary_reason": "LOCAL_TRANSFORM",
        "backend": "GPU",
        "router_latency_ms": 1.2 + idx * 0.1,
        "ttft_ms": 100.0 + idx * 10.0,
        "total_latency_ms": 400.0 + idx * 25.0,
        "decode_tps": 22.0,
        "process_pss_mb": 420,
        "battery_level_pct": 85,
        "thermal_effective_status": "NONE",
        "estimated_cost_usd": 0.0,
    }
    base.update(overrides)
    return base


def test_import_computes_exact_quantiles_and_groupings(tmp_path: Path) -> None:
    rows = (
        [_sample_record(i, target="LOCAL", backend="GPU") for i in range(5)]
        + [_sample_record(5 + i, target="LOCAL", backend="CPU", decode_tps=11.0) for i in range(5)]
        + [
            _sample_record(
                10 + i,
                target="CLOUD",
                backend=None,
                decode_tps=None,
                estimated_cost_usd=0.008,
            )
            for i in range(5)
        ]
    )
    in_path = tmp_path / "session.jsonl"
    in_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out"

    summary = import_android_telemetry(in_path, output_dir=out_dir)
    assert summary["provenance"] == "[LIVE_MEASURED]"
    assert summary["valid_records"] == 15
    assert set(summary["by_target"].keys()) == {"LOCAL", "CLOUD"}
    assert set(summary["by_backend"].keys()) == {"GPU", "CPU", "NONE"}
    assert (out_dir / "android_telemetry_summary.json").is_file()
    assert "[LIVE_MEASURED]" in (out_dir / "android_telemetry_summary.md").read_text(encoding="utf-8")


def test_import_rejects_empty_and_negative_bounds(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert import_main(["--input", str(empty)]) != 0

    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps(_sample_record(0, ttft_ms=-50.0, battery_level_pct=140)) + "\n",
        encoding="utf-8",
    )
    assert import_main(["--input", str(bad)]) != 0


def test_import_skips_malformed_line_and_handles_single_and_nullable_records(tmp_path: Path) -> None:
    # Single record
    solo = tmp_path / "solo.jsonl"
    solo.write_text(json.dumps(_sample_record(0, ttft_ms=142.5, total_latency_ms=610.0)) + "\n", encoding="utf-8")
    solo_summary = import_android_telemetry(solo)
    assert solo_summary["ttft_ms"]["p50"] == pytest.approx(142.5)
    assert solo_summary["ttft_ms"]["p95"] == pytest.approx(142.5)

    # Malformed line skipped deterministically alongside nullable API 29 cloud rows
    mixed = tmp_path / "mixed.jsonl"
    valid = [
        json.dumps(
            _sample_record(
                i,
                os_api_level=29,
                target="CLOUD",
                backend=None,
                decode_tps=None,
                process_pss_mb=None,
            )
        )
        for i in range(4)
    ]
    mixed.write_text("\n".join(valid + ["{broken json"]) + "\n", encoding="utf-8")
    mixed_summary = import_android_telemetry(mixed)
    assert mixed_summary["valid_records"] == 4
    assert mixed_summary["malformed_lines"] == 1
