"""Mode 2 Live Runtime Benchmark Runner (`[LIVE_MEASURED]`).

Executes `HybridRouterEngine` on a prompt JSONL dataset and dispatches real
`POST /v1/research/stream` SSE requests to a live FastAPI backend for cloud-routed
prompts, capturing true client-side monotonic TTFT, total latency, citations,
token/search USD cost, and clean HTTP 503 / error accounting with zero fabrication.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from router_core.engine import HybridRouterEngine
from router_core.types import DeviceContext, PrivacyMode, RoutingTarget
from router_evals.benchmark.run_benchmarks import compute_quantile
from router_evals.dataset import DEFAULT_BENCHMARK_PATH


def _load_prompt_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            prompt = str(obj.get("prompt") or obj.get("query") or obj.get("text") or "").strip()
            if not prompt:
                raise ValueError(f"{path}:{line_no}: missing prompt")
            rows.append(
                {
                    "id": str(obj.get("id") or f"row_{line_no}"),
                    "bucket": str(obj.get("bucket") or obj.get("stratum") or "unknown"),
                    "prompt": prompt,
                    "expected_target": str(
                        obj.get("expected_target_strict_local")
                        or obj.get("expected_target")
                        or ""
                    ).upper(),
                }
            )
    if not rows:
        raise ValueError(f"{path}: no prompts found")
    return rows


def _stream_cloud_research(
    client: httpx.Client,
    *,
    backend_url: str,
    query: str,
    timeout_s: float,
) -> dict[str, Any]:
    """Call POST /v1/research/stream and measure true monotonic client TTFT and total latency."""
    endpoint = f"{backend_url.rstrip('/')}/v1/research/stream"
    payload = {
        "query": query,
    }
    t0 = time.perf_counter_ns()
    ttft_ms: float | None = None
    done_payload: dict[str, Any] | None = None
    error_payload: dict[str, Any] | None = None
    delta_chunks = 0

    try:
        with client.stream(
            "POST",
            endpoint,
            json=payload,
            headers={"Accept": "text/event-stream"},
            timeout=timeout_s,
        ) as resp:
            if resp.status_code != 200:
                raw_body = resp.read().decode("utf-8", errors="replace")
                total_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                err_code = f"HTTP_{resp.status_code}"
                err_msg = raw_body[:300]
                try:
                    parsed = json.loads(raw_body)
                    if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
                        err_code = str(parsed["error"].get("code") or err_code)
                        err_msg = str(parsed["error"].get("message") or err_msg)
                except Exception:
                    pass
                return {
                    "status": "error",
                    "http_status": resp.status_code,
                    "error_code": err_code,
                    "error_message": err_msg,
                    "ttft_ms": None,
                    "total_latency_ms": total_ms,
                    "cost_usd": 0.0,
                    "citations_count": 0,
                }

            event_name = "message"
            data_lines: list[str] = []

            def _flush_event() -> None:
                nonlocal ttft_ms, done_payload, error_payload, delta_chunks
                if not data_lines:
                    return
                raw_data = "\n".join(data_lines)
                try:
                    data = json.loads(raw_data)
                except Exception:
                    return
                if not isinstance(data, dict):
                    return
                if event_name == "delta":
                    txt = str(data.get("text") or "")
                    if txt:
                        delta_chunks += 1
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                elif event_name == "done":
                    done_payload = data
                elif event_name == "error":
                    error_payload = data

            for line in resp.iter_lines():
                if line == "":
                    _flush_event()
                    event_name = "message"
                    data_lines = []
                elif line.startswith("event:"):
                    event_name = line[len("event:") :].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[len("data:") :].strip())
            _flush_event()
    except httpx.HTTPError as exc:
        total_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        return {
            "status": "error",
            "http_status": None,
            "error_code": type(exc).__name__,
            "error_message": str(exc),
            "ttft_ms": ttft_ms,
            "total_latency_ms": total_ms,
            "cost_usd": 0.0,
            "citations_count": 0,
        }

    total_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    if error_payload is not None:
        return {
            "status": "error",
            "http_status": 200,
            "error_code": str(error_payload.get("code") or "SSE_ERROR"),
            "error_message": str(error_payload.get("message") or "SSE stream error"),
            "ttft_ms": ttft_ms,
            "total_latency_ms": total_ms,
            "cost_usd": 0.0,
            "citations_count": 0,
        }

    if done_payload is None:
        return {
            "status": "error",
            "http_status": 200,
            "error_code": "MISSING_DONE_EVENT",
            "error_message": "SSE stream ended without a done event.",
            "ttft_ms": ttft_ms,
            "total_latency_ms": total_ms,
            "cost_usd": 0.0,
            "citations_count": 0,
        }

    raw_usage = done_payload.get("usage")
    usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
    raw_citations = done_payload.get("citations")
    citations: list[Any] = raw_citations if isinstance(raw_citations, list) else []
    measured_ttft = ttft_ms if ttft_ms is not None else total_ms
    return {
        "status": "ok",
        "http_status": 200,
        "error_code": None,
        "error_message": None,
        "request_id": done_payload.get("request_id"),
        "search_status": done_payload.get("search_status"),
        "ttft_ms": measured_ttft,
        "total_latency_ms": total_ms,
        "delta_chunks": delta_chunks,
        "citations_count": len(citations),
        "llm_cost_usd": float(usage.get("llm_cost_usd") or 0.0),
        "search_cost_usd": float(usage.get("search_cost_usd") or 0.0),
        "cost_usd": float(usage.get("total_cost_usd") or 0.0),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
    }


def run_live_benchmark(
    *,
    backend_url: str,
    prompts_path: Path,
    output_dir: Path,
    privacy_mode: PrivacyMode = PrivacyMode.STRICT_LOCAL,
    timeout_s: float = 30.0,
) -> tuple[dict[str, Any], int]:
    """Run Mode 2 live benchmark against `backend_url` and write `[LIVE_MEASURED]` reports."""
    rows = _load_prompt_rows(prompts_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    engine = HybridRouterEngine.default()
    device_ctx = DeviceContext.default_healthy()

    records: list[dict[str, Any]] = []
    router_latencies_ms: list[float] = []
    cloud_ttfts_ms: list[float] = []
    cloud_totals_ms: list[float] = []
    cloud_costs_usd: list[float] = []
    cloud_attempted = 0
    cloud_succeeded = 0
    cloud_failed = 0
    local_routed = 0

    with httpx.Client(timeout=timeout_s) as client:
        for row in rows:
            t0 = time.perf_counter_ns()
            dec = engine.route(
                row["prompt"],
                device_context=device_ctx,
                privacy_mode=privacy_mode,
                enable_cascade=False,
            )
            r_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            router_latencies_ms.append(r_ms)

            if dec.target == RoutingTarget.CLOUD:
                cloud_attempted += 1
                outbound = dec.outbound_query or row["prompt"]
                res = _stream_cloud_research(
                    client,
                    backend_url=backend_url,
                    query=outbound,
                    timeout_s=timeout_s,
                )
                if res["status"] == "ok":
                    cloud_succeeded += 1
                    if res["ttft_ms"] is not None:
                        cloud_ttfts_ms.append(float(res["ttft_ms"]))
                    cloud_totals_ms.append(float(res["total_latency_ms"]))
                    cloud_costs_usd.append(float(res["cost_usd"]))
                else:
                    cloud_failed += 1
                records.append(
                    {
                        "id": row["id"],
                        "bucket": row["bucket"],
                        "routed_target": "CLOUD",
                        "primary_reason": dec.primary_reason.value,
                        "router_latency_ms": r_ms,
                        **res,
                    }
                )
            else:
                local_routed += 1
                records.append(
                    {
                        "id": row["id"],
                        "bucket": row["bucket"],
                        "routed_target": dec.target.value,
                        "primary_reason": dec.primary_reason.value,
                        "status": "local_routed",
                        "http_status": None,
                        "error_code": None,
                        "error_message": None,
                        "router_latency_ms": r_ms,
                        "ttft_ms": r_ms,
                        "total_latency_ms": r_ms,
                        "cost_usd": 0.0,
                        "citations_count": 0,
                    }
                )

    total_cost = sum(cloud_costs_usd)
    scale_1k = (1000.0 / len(rows)) if rows else 0.0
    errors = [
        {
            "id": r["id"],
            "http_status": r.get("http_status"),
            "error_code": r.get("error_code"),
            "error_message": r.get("error_message"),
        }
        for r in records
        if r.get("status") == "error"
    ]

    summary: dict[str, Any] = {
        "schema_version": "1.0.0",
        "provenance": "[LIVE_MEASURED]",
        "mode": "mode2_live_runtime_benchmark",
        "backend_url": backend_url,
        "prompts_file": str(prompts_path),
        "total_prompts": len(rows),
        "local_routed": local_routed,
        "cloud_attempted": cloud_attempted,
        "cloud_succeeded": cloud_succeeded,
        "cloud_failed": cloud_failed,
        "router_latency_ms": {
            "p50_ms": compute_quantile(router_latencies_ms, 0.50),
            "p95_ms": compute_quantile(router_latencies_ms, 0.95),
            "mean_ms": sum(router_latencies_ms) / len(router_latencies_ms),
        },
        "cloud_ttft_ms": {
            "p50_ms": compute_quantile(cloud_ttfts_ms, 0.50),
            "p95_ms": compute_quantile(cloud_ttfts_ms, 0.95),
            "count": len(cloud_ttfts_ms),
        },
        "cloud_total_latency_ms": {
            "p50_ms": compute_quantile(cloud_totals_ms, 0.50),
            "p95_ms": compute_quantile(cloud_totals_ms, 0.95),
            "count": len(cloud_totals_ms),
        },
        "cost_summary": {
            "total_cost_usd": total_cost,
            "projected_cost_per_1k_usd": total_cost * scale_1k,
        },
        "errors": errors,
        "records": records,
    }

    md_lines = [
        "# Mode 2 Live Runtime Benchmark Report `[LIVE_MEASURED]`",
        "",
        f"- **Backend URL**: `{backend_url}`",
        f"- **Prompts Evaluated**: `{len(rows)}` (`local_routed={local_routed}`, `cloud_attempted={cloud_attempted}`, `cloud_succeeded={cloud_succeeded}`, `cloud_failed={cloud_failed}`)",
        f"- **Router Latency `[LIVE_MEASURED]`**: P50 = `{summary['router_latency_ms']['p50_ms']:.3f} ms`, P95 = `{summary['router_latency_ms']['p95_ms']:.3f} ms`",
        f"- **Cloud SSE TTFT `[LIVE_MEASURED]`**: P50 = `{summary['cloud_ttft_ms']['p50_ms']:.1f} ms`, P95 = `{summary['cloud_ttft_ms']['p95_ms']:.1f} ms` (n={len(cloud_ttfts_ms)})",
        f"- **Cloud Total Latency `[LIVE_MEASURED]`**: P50 = `{summary['cloud_total_latency_ms']['p50_ms']:.1f} ms`, P95 = `{summary['cloud_total_latency_ms']['p95_ms']:.1f} ms`",
        f"- **Measured Cloud Cost**: `${total_cost:.6f}` total (`${total_cost * scale_1k:.2f}/1k` projected)",
        "",
    ]
    if errors:
        md_lines.extend(["## Recorded Cloud Errors", ""])
        for err in errors:
            md_lines.append(
                f"- `{err['id']}`: HTTP `{err['http_status']}` `{err['error_code']}` — {err['error_message']}"
            )
        md_lines.append("")

    (output_dir / "live_bench_results.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "live_bench_summary.md").write_text("\n".join(md_lines), encoding="utf-8")

    exit_code = 2 if (cloud_attempted > 0 and cloud_succeeded == 0) else 0
    return summary, exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Mode 2 live runtime benchmark against a running FastAPI research backend."
    )
    parser.add_argument(
        "--backend-url",
        type=str,
        required=True,
        help="Base URL of the running FastAPI research backend (e.g. http://127.0.0.1:8000).",
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        default=DEFAULT_BENCHMARK_PATH,
        help="Path to JSONL prompt file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evals/results/live_bench"),
        help="Directory to write [LIVE_MEASURED] JSON and Markdown reports.",
    )
    parser.add_argument(
        "--privacy-mode",
        type=str,
        default="strict_local",
        choices=("strict_local", "redact_then_cloud", "allow_cloud"),
        help="Privacy routing mode applied before dispatching cloud queries.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-request HTTP/SSE timeout in seconds.",
    )
    args = parser.parse_args(argv)

    try:
        summary, exit_code = run_live_benchmark(
            backend_url=args.backend_url,
            prompts_path=args.prompts,
            output_dir=args.output_dir,
            privacy_mode=PrivacyMode(args.privacy_mode),
            timeout_s=args.timeout,
        )
    except Exception as exc:
        print(f"[LIVE_MEASURED] Live benchmark failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"[LIVE_MEASURED] Evaluated {summary['total_prompts']} prompts "
        f"(local={summary['local_routed']}, cloud_ok={summary['cloud_succeeded']}, "
        f"cloud_failed={summary['cloud_failed']}); "
        f"cloud TTFT P50={summary['cloud_ttft_ms']['p50_ms']:.1f} ms"
    )
    if summary["errors"]:
        first = summary["errors"][0]
        print(
            f"[LIVE_MEASURED] Cloud errors recorded ({len(summary['errors'])}): "
            f"HTTP {first['http_status']} {first['error_code']} ({first['error_message']})",
            file=sys.stderr,
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
