"""Mode 3 Android On-Device Telemetry JSONL Importer (`[LIVE_MEASURED]`).

Ingests session JSONL traces exported by the Android `:telemetry` `TelemetryExporter`,
validates numeric bounds strictly (rejecting negative latencies, NaN/Inf, or out-of-range
battery percentages), handles malformed lines and nullable API-29/CLOUD fields cleanly,
and emits grouped `[LIVE_MEASURED]` quantile reports (JSON + Markdown).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from router_evals.benchmark.run_benchmarks import compute_quantile

_NON_NEGATIVE_FIELDS: tuple[str, ...] = (
    "router_latency_ms",
    "ttft_ms",
    "total_latency_ms",
    "decode_tps",
    "decode_tokens_per_sec",
    "process_pss_mb",
    "memory_pss_before_mb",
    "memory_pss_after_mb",
    "estimated_cost_usd",
    "actual_cost_usd",
    "calibrated_uncertainty",
)


def _as_optional_float(value: Any, field_name: str) -> tuple[float | None, str | None]:
    if value is None:
        return None, None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, f"field '{field_name}' must be numeric or null"
    f = float(value)
    if not math.isfinite(f):
        return None, f"field '{field_name}' must be finite"
    return f, None


def _validate_and_normalize_record(
    raw: Any, line_no: int
) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(raw, dict):
        return None, f"line {line_no}: expected JSON object"

    target = str(raw.get("target") or raw.get("route_target") or "").strip().upper()
    if not target:
        return None, f"line {line_no}: missing required 'target'"

    # Reject any negative or non-finite non-negative metric fields
    parsed_nums: dict[str, float | None] = {}
    for fname in _NON_NEGATIVE_FIELDS:
        if fname in raw:
            val, err = _as_optional_float(raw.get(fname), fname)
            if err is not None:
                return None, f"line {line_no}: {err}"
            if val is not None and val < 0.0:
                return None, f"line {line_no}: field '{fname}' must be >= 0"
            parsed_nums[fname] = val

    # Validate battery percentage bounds [0, 100] when present and non-null
    batt_raw = raw.get("battery_level_pct")
    batt_val, batt_err = _as_optional_float(batt_raw, "battery_level_pct")
    if batt_err is not None:
        return None, f"line {line_no}: {batt_err}"
    if batt_val is not None and not (0.0 <= batt_val <= 100.0):
        return None, f"line {line_no}: field 'battery_level_pct' out of range [0, 100]"

    # Validate os_api_level when present and non-null
    raw_device_ctx = raw.get("device_context")
    device_ctx: dict[str, Any] = raw_device_ctx if isinstance(raw_device_ctx, dict) else {}
    api_raw = raw.get("os_api_level") if "os_api_level" in raw else device_ctx.get("os_api_level")
    api_val, api_err = _as_optional_float(api_raw, "os_api_level")
    if api_err is not None:
        return None, f"line {line_no}: {api_err}"
    if api_val is not None and api_val < 1.0:
        return None, f"line {line_no}: field 'os_api_level' must be >= 1"

    pss_delta_val, pss_delta_err = _as_optional_float(
        raw.get("memory_pss_delta_mb"), "memory_pss_delta_mb"
    )
    if pss_delta_err is not None:
        return None, f"line {line_no}: {pss_delta_err}"

    raw_nested_mem = device_ctx.get("memory")
    nested_mem: dict[str, Any] = raw_nested_mem if isinstance(raw_nested_mem, dict) else {}
    nested_pss_val, nested_pss_err = _as_optional_float(
        nested_mem.get("process_pss_mb"), "device_context.memory.process_pss_mb"
    )
    if nested_pss_err is not None:
        return None, f"line {line_no}: {nested_pss_err}"

    process_pss_mb = (
        parsed_nums["process_pss_mb"]
        if parsed_nums.get("process_pss_mb") is not None
        else (
            parsed_nums["memory_pss_after_mb"]
            if parsed_nums.get("memory_pss_after_mb") is not None
            else nested_pss_val
        )
    )

    decode_tps = (
        parsed_nums["decode_tps"]
        if parsed_nums.get("decode_tps") is not None
        else parsed_nums.get("decode_tokens_per_sec")
    )
    cost_usd = (
        parsed_nums["actual_cost_usd"]
        if parsed_nums.get("actual_cost_usd") is not None
        else parsed_nums.get("estimated_cost_usd")
    )
    backend_raw = raw.get("backend")
    backend = (
        str(backend_raw).strip().upper()
        if isinstance(backend_raw, str) and backend_raw.strip()
        else "NONE"
    )
    strategy_raw = raw.get("routing_strategy")
    routing_strategy = (
        strategy_raw.strip()
        if isinstance(strategy_raw, str) and strategy_raw.strip()
        else "UNSPECIFIED"
    )

    device_model = str(raw.get("device_model") or device_ctx.get("device_model") or "unknown")
    raw_nested_thermal = device_ctx.get("thermal")
    nested_thermal: dict[str, Any] = (
        raw_nested_thermal if isinstance(raw_nested_thermal, dict) else {}
    )
    thermal_status = str(
        raw.get("thermal_effective_status")
        or nested_thermal.get("effective_status")
        or "UNKNOWN"
    ).strip().upper()

    return {
        "session_id": str(raw.get("session_id") or "unknown"),
        "device_model": device_model,
        "os_api_level": int(api_val) if api_val is not None else None,
        "target": target,
        "routing_strategy": routing_strategy,
        "primary_reason": str(raw.get("primary_reason") or "UNKNOWN").strip().upper(),
        "backend": backend,
        "router_latency_ms": parsed_nums.get("router_latency_ms"),
        "ttft_ms": parsed_nums.get("ttft_ms"),
        "total_latency_ms": parsed_nums.get("total_latency_ms"),
        "decode_tps": decode_tps,
        "process_pss_mb": process_pss_mb,
        "memory_pss_delta_mb": pss_delta_val,
        "calibrated_uncertainty": parsed_nums.get("calibrated_uncertainty"),
        "battery_level_pct": batt_val,
        "thermal_effective_status": thermal_status,
        "cost_usd": cost_usd if cost_usd is not None else 0.0,
    }, None


def _summarize_series(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "p50": None, "p95": None, "mean": None, "min": None, "max": None}
    return {
        "count": len(values),
        "p50": compute_quantile(values, 0.50),
        "p95": compute_quantile(values, 0.95),
        "mean": sum(values) / len(values),
        "min": min(values),
        "max": max(values),
    }


def _summarize_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    router_vals = [float(r["router_latency_ms"]) for r in records if r["router_latency_ms"] is not None]
    ttft_vals = [float(r["ttft_ms"]) for r in records if r["ttft_ms"] is not None]
    total_vals = [float(r["total_latency_ms"]) for r in records if r["total_latency_ms"] is not None]
    tps_vals = [float(r["decode_tps"]) for r in records if r["decode_tps"] is not None]
    pss_vals = [float(r["process_pss_mb"]) for r in records if r["process_pss_mb"] is not None]
    pss_delta_vals = [
        float(r["memory_pss_delta_mb"])
        for r in records
        if r.get("memory_pss_delta_mb") is not None
    ]
    unc_vals = [
        float(r["calibrated_uncertainty"])
        for r in records
        if r.get("calibrated_uncertainty") is not None
    ]
    total_cost = sum(float(r["cost_usd"]) for r in records)
    n = len(records)
    return {
        "count": n,
        "router_latency_ms": _summarize_series(router_vals),
        "ttft_ms": _summarize_series(ttft_vals),
        "total_latency_ms": _summarize_series(total_vals),
        "decode_tps": _summarize_series(tps_vals),
        "process_pss_mb": _summarize_series(pss_vals),
        "memory_pss_delta_mb": _summarize_series(pss_delta_vals),
        "calibrated_uncertainty": _summarize_series(unc_vals),
        "total_cost_usd": total_cost,
        "cost_per_1k_usd": (total_cost * 1000.0 / n) if n else 0.0,
    }


def _render_markdown(summary: dict[str, Any]) -> str:
    overall = summary["overall"]
    ttft = overall["ttft_ms"]
    tot = overall["total_latency_ms"]
    rlat = overall["router_latency_ms"]
    tps = overall["decode_tps"]

    def _fmt(v: float | None, suffix: str = "") -> str:
        return f"{v:.2f}{suffix}" if v is not None else "N/A"

    lines = [
        "# Android On-Device Telemetry Summary `[LIVE_MEASURED]`",
        "",
        f"- **Source File**: `{summary['input_path']}`",
        f"- **Valid Records**: `{summary['valid_records']}` (malformed lines skipped: `{summary['malformed_lines']}`, bounds-rejected: `{summary['rejected_records']}`)",
        f"- **Router Latency `[LIVE_MEASURED]`**: P50 = `{_fmt(rlat['p50'], ' ms')}`, P95 = `{_fmt(rlat['p95'], ' ms')}`",
        f"- **TTFT `[LIVE_MEASURED]`**: P50 = `{_fmt(ttft['p50'], ' ms')}`, P95 = `{_fmt(ttft['p95'], ' ms')}`",
        f"- **Total Latency `[LIVE_MEASURED]`**: P50 = `{_fmt(tot['p50'], ' ms')}`, P95 = `{_fmt(tot['p95'], ' ms')}`",
        f"- **Decode Throughput `[LIVE_MEASURED]`**: P50 = `{_fmt(tps['p50'], ' tok/s')}`, P95 = `{_fmt(tps['p95'], ' tok/s')}`",
        f"- **Estimated Cost/1k Queries**: `${overall['cost_per_1k_usd']:.2f}`",
        "",
        "## Breakdown by Target (`LOCAL` vs `CLOUD`) `[LIVE_MEASURED]`",
        "",
        "| Target | Count | Router P50 ms | TTFT P50 ms | TTFT P95 ms | Total P50 ms | Total P95 ms | Decode P50 tok/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tgt, grp in sorted(summary["by_target"].items()):
        lines.append(
            f"| `{tgt}` | {grp['count']} | {_fmt(grp['router_latency_ms']['p50'])} | "
            f"{_fmt(grp['ttft_ms']['p50'])} | {_fmt(grp['ttft_ms']['p95'])} | "
            f"{_fmt(grp['total_latency_ms']['p50'])} | {_fmt(grp['total_latency_ms']['p95'])} | "
            f"{_fmt(grp['decode_tps']['p50'])} |"
        )

    lines.extend(
        [
            "",
            "## Breakdown by Backend (`GPU` vs `CPU` vs `NONE`) `[LIVE_MEASURED]`",
            "",
            "| Backend | Count | TTFT P50 ms | TTFT P95 ms | Total P50 ms | Total P95 ms | Decode P50 tok/s |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for bkend, grp in sorted(summary["by_backend"].items()):
        lines.append(
            f"| `{bkend}` | {grp['count']} | {_fmt(grp['ttft_ms']['p50'])} | "
            f"{_fmt(grp['ttft_ms']['p95'])} | {_fmt(grp['total_latency_ms']['p50'])} | "
            f"{_fmt(grp['total_latency_ms']['p95'])} | {_fmt(grp['decode_tps']['p50'])} |"
        )

    by_strategy = summary.get("by_strategy", {})
    if any(strat != "UNSPECIFIED" for strat in by_strategy):
        lines.extend(
            [
                "",
                "## By Routing Strategy (`[LIVE_MEASURED]`)",
                "",
                "| Strategy | Count | Router P50 ms | TTFT P50 ms | TTFT P95 ms | Total P50 ms | Total P95 ms | Decode P50 tok/s | Cost/1k USD |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for strat, grp in sorted(by_strategy.items()):
            lines.append(
                f"| `{strat}` | {grp['count']} | {_fmt(grp['router_latency_ms']['p50'])} | "
                f"{_fmt(grp['ttft_ms']['p50'])} | {_fmt(grp['ttft_ms']['p95'])} | "
                f"{_fmt(grp['total_latency_ms']['p50'])} | {_fmt(grp['total_latency_ms']['p95'])} | "
                f"{_fmt(grp['decode_tps']['p50'])} | ${grp['cost_per_1k_usd']:.2f} |"
            )

    lines.append("")
    return "\n".join(lines)


def import_android_telemetry(
    input_path: Path,
    *,
    output_dir: Path | None = None,
    output_file: Path | None = None,
) -> dict[str, Any]:
    """Parse, validate, aggregate, and export `[LIVE_MEASURED]` Android telemetry summary."""
    if not input_path.is_file():
        raise ValueError(f"Telemetry input file does not exist: {input_path}")

    raw_text = input_path.read_text(encoding="utf-8")
    if not raw_text.strip():
        raise ValueError(f"Telemetry JSONL file is empty (0 records): {input_path}")

    valid_records: list[dict[str, Any]] = []
    malformed_lines: list[str] = []
    rejected_reasons: list[str] = []

    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            malformed_lines.append(f"line {line_no}: invalid JSON ({exc.msg})")
            continue
        norm, err = _validate_and_normalize_record(obj, line_no)
        if err is not None or norm is None:
            rejected_reasons.append(err or f"line {line_no}: invalid record")
            continue
        valid_records.append(norm)

    if not valid_records:
        detail = "; ".join((malformed_lines + rejected_reasons)[:5])
        raise ValueError(
            f"No valid telemetry records found in {input_path} "
            f"(malformed={len(malformed_lines)}, rejected={len(rejected_reasons)}): {detail}"
        )

    def _group_by(key: str) -> dict[str, dict[str, Any]]:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in valid_records:
            buckets[str(rec[key])].append(rec)
        return {k: _summarize_group(v) for k, v in sorted(buckets.items())}

    overall = _summarize_group(valid_records)
    summary: dict[str, Any] = {
        "schema_version": "1.0.0",
        "provenance": "[LIVE_MEASURED]",
        "input_path": str(input_path),
        "record_count": len(valid_records),
        "valid_records": len(valid_records),
        "malformed_lines": len(malformed_lines),
        "rejected_records": len(rejected_reasons),
        "warnings": (malformed_lines + rejected_reasons)[:25],
        "overall": overall,
        "ttft_ms": overall["ttft_ms"],
        "total_latency_ms": overall["total_latency_ms"],
        "router_latency_ms": overall["router_latency_ms"],
        "decode_tps": overall["decode_tps"],
        "by_target": _group_by("target"),
        "by_strategy": _group_by("routing_strategy"),
        "by_backend": _group_by("backend"),
        "by_primary_reason": _group_by("primary_reason"),
        "by_device_model": _group_by("device_model"),
        "by_thermal_status": _group_by("thermal_effective_status"),
    }

    md_text = _render_markdown(summary)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "android_telemetry_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        (output_dir / "android_telemetry_summary.md").write_text(md_text, encoding="utf-8")
    elif output_file is not None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Import Android TelemetryExporter JSONL traces into [LIVE_MEASURED] quantile reports."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        required=True,
        help="Path to Android session telemetry JSONL file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write android_telemetry_summary.json and android_telemetry_summary.md.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Optional single JSON output file path (ignored if --output-dir is set).",
    )
    args = parser.parse_args(argv)

    try:
        summary = import_android_telemetry(
            args.input,
            output_dir=args.output_dir,
            output_file=args.output if args.output_dir is None else None,
        )
    except ValueError as exc:
        print(f"Error importing Android telemetry: {exc}", file=sys.stderr)
        return 1

    ttft = summary["ttft_ms"]
    tot = summary["total_latency_ms"]
    print(
        f"[LIVE_MEASURED] Imported {summary['valid_records']} Android telemetry records "
        f"(malformed={summary['malformed_lines']}, rejected={summary['rejected_records']}): "
        f"TTFT P50={ttft['p50']} ms / P95={ttft['p95']} ms, "
        f"Total P50={tot['p50']} ms / P95={tot['p95']} ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
