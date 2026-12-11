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


def test_import_groups_by_routing_strategy_and_preserves_legacy_markdown(tmp_path: Path) -> None:
    # 1. Legacy JSONL lacking routing_strategy defaults cleanly to UNSPECIFIED without altering Markdown
    legacy_path = tmp_path / "legacy.jsonl"
    legacy_rows = [_sample_record(i, target="LOCAL") for i in range(3)]
    legacy_path.write_text("\n".join(json.dumps(r) for r in legacy_rows) + "\n", encoding="utf-8")
    legacy_out = tmp_path / "legacy_out"
    legacy_summary = import_android_telemetry(legacy_path, output_dir=legacy_out)
    assert set(legacy_summary["by_strategy"].keys()) == {"UNSPECIFIED"}
    assert legacy_summary["by_strategy"]["UNSPECIFIED"]["count"] == 3
    legacy_md = (legacy_out / "android_telemetry_summary.md").read_text(encoding="utf-8")
    assert "By Routing Strategy" not in legacy_md

    # 2. Mixed strategies + null/blank/missing routing_strategy grouped accurately with Markdown table
    rows = [
        _sample_record(
            0,
            routing_strategy="v3_full_stack_session_aware",
            target="LOCAL",
            ttft_ms=110.0,
            estimated_cost_usd=0.0,
        ),
        _sample_record(
            1,
            routing_strategy="v3_full_stack_session_aware",
            target="CLOUD",
            backend=None,
            decode_tps=None,
            ttft_ms=420.0,
            estimated_cost_usd=0.012,
        ),
        _sample_record(
            2,
            routing_strategy="  availability_hybrid  ",
            target="LOCAL",
            ttft_ms=130.0,
            estimated_cost_usd=0.0,
        ),
        _sample_record(3, routing_strategy=None, target="LOCAL", ttft_ms=140.0),
        _sample_record(4, routing_strategy="   ", target="LOCAL", ttft_ms=150.0),
        _sample_record(5, target="LOCAL", ttft_ms=160.0),
    ]
    strat_path = tmp_path / "strategies.jsonl"
    strat_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    strat_out = tmp_path / "strat_out"

    summary = import_android_telemetry(strat_path, output_dir=strat_out)
    assert set(summary["by_strategy"].keys()) == {
        "UNSPECIFIED",
        "availability_hybrid",
        "v3_full_stack_session_aware",
    }
    v3_grp = summary["by_strategy"]["v3_full_stack_session_aware"]
    assert v3_grp["count"] == 2
    assert v3_grp["ttft_ms"]["p50"] == pytest.approx(265.0)
    assert v3_grp["cost_per_1k_usd"] == pytest.approx(6.0)
    assert summary["by_strategy"]["availability_hybrid"]["count"] == 1
    assert summary["by_strategy"]["UNSPECIFIED"]["count"] == 3

    strat_md = (strat_out / "android_telemetry_summary.md").read_text(encoding="utf-8")
    assert "## By Routing Strategy (`[LIVE_MEASURED]`)" in strat_md
    assert "`v3_full_stack_session_aware`" in strat_md
    assert "`availability_hybrid`" in strat_md
    assert "`UNSPECIFIED`" in strat_md

