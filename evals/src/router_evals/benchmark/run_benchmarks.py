"""Mode 1 Comparative Benchmark Harness (150 Held-Out Prompts + Pareto Threshold Sweep).

Executes the real trained `router_core` engine and comparative baselines (`Always-Local`,
`Always-Cloud`, `Heuristic Baseline`, `Hybrid ML Router`) across all 150 zero-leakage
held-out prompts (`evals/datasets/benchmark_prompts.jsonl`), enforcing strict provenance
separation between `[MEASURED]` routing/latency/calibration metrics and
`[MODELED FROM PROFILE]` end-to-end latency/cost projections.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

from router_core.engine import HybridRouterEngine
from router_core.model_loader import (
    PRICING_FILENAME,
    load_pricing,
    resolve_artifacts_dir,
)
from router_core.types import (
    INTENT_CLASS_ORDER,
    BatteryContext,
    DeviceContext,
    LocalEngineContext,
    MemoryContext,
    NetworkContext,
    NetworkTransport,
    PrivacyMode,
    RoutingTarget,
    ThermalContext,
    ThermalStatus,
)
from router_evals.baselines import (
    route_always_cloud,
    route_always_local,
    route_heuristic_baseline,
)
from router_evals.dataset import (
    BENCHMARK_BUCKETS,
    DEFAULT_BENCHMARK_PATH,
    DEFAULT_TRAIN_VAL_PATH,
    REPO_ROOT,
    BenchmarkRecord,
    check_leakage,
    compute_file_sha256,
    load_benchmark_dataset,
    load_train_val_dataset,
)
from router_evals.reports.markdown_report import render_benchmark_markdown
from router_evals.reports.plots import (
    render_pareto_frontier_plots,
    render_routing_diagnostics_plot,
)

DEFAULT_HARDWARE_PROFILES_PATH: Path = REPO_ROOT / "evals" / "datasets" / "hardware_profiles.json"
DEFAULT_OUTPUT_DIR: Path = REPO_ROOT / "evals" / "results"
DEFAULT_PRICING_PATH: Path = resolve_artifacts_dir() / PRICING_FILENAME


def compute_quantile(values: list[float], q: float) -> float:
    """Linear-interpolated quantile matching NumPy default (`linear`) with empty guard."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _binary_classification_stats(
    truths: list[bool], preds: list[bool]
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for t, p in zip(truths, preds, strict=True):
        if t and p:
            tp += 1
        elif (not t) and p:
            fp += 1
        elif (not t) and (not p):
            tn += 1
        else:
            fn += 1
    total = len(truths)
    acc = (tp + tn) / total if total else 0.0
    neg = tn + fp
    pos = tp + fn
    fpr = fp / neg if neg else 0.0
    fnr = fn / pos if pos else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / pos if pos else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    cloud_rate = (tp + fp) / total if total else 0.0
    return {
        "routing_accuracy": acc,
        "accuracy": acc,
        "macro_f1_binary": f1,
        "fpr": fpr,
        "false_positive_rate": fpr,
        "fnr": fnr,
        "false_negative_rate": fnr,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "cloud_rate": cloud_rate,
        "local_rate": 1.0 - cloud_rate,
    }


def _compute_calibration_metrics(
    p_clouds: list[float],
    y_cloud_true: list[int],
    probs_4class: list[list[float]],
    y_intent_idx: list[int],
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute binary & multiclass ECE, Brier score, and reliability bin table."""
    n = len(p_clouds)
    brier_bin = (
        sum((p - float(y)) ** 2 for p, y in zip(p_clouds, y_cloud_true, strict=True)) / n
        if n
        else 0.0
    )

    bins: list[dict[str, Any]] = []
    ece_bin = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [
            i
            for i, p in enumerate(p_clouds)
            if (lo <= p <= hi if b == n_bins - 1 else lo <= p < hi)
        ]
        if idxs:
            mean_p = sum(p_clouds[i] for i in idxs) / len(idxs)
            emp = sum(y_cloud_true[i] for i in idxs) / len(idxs)
            ece_bin += (len(idxs) / n) * abs(emp - mean_p)
        else:
            mean_p = (lo + hi) / 2.0
            emp = 0.0
        bins.append(
            {
                "bin_lower": round(lo, 4),
                "bin_upper": round(hi, 4),
                "count": len(idxs),
                "mean_predicted": mean_p,
                "empirical_cloud_rate": emp,
            }
        )

    # Multiclass ECE (confidence vs correctness) & Brier
    brier_multi = 0.0
    conf_preds: list[tuple[float, int]] = []
    for probs, y_idx in zip(probs_4class, y_intent_idx, strict=True):
        brier_multi += sum(
            (probs[c] - (1.0 if c == y_idx else 0.0)) ** 2 for c in range(4)
        )
        pred_c = max(range(4), key=lambda c: probs[c])
        conf_preds.append((probs[pred_c], 1 if pred_c == y_idx else 0))
    brier_multi = brier_multi / n if n else 0.0

    ece_multi = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        bucket_items = [
            (conf, corr)
            for conf, corr in conf_preds
            if (lo <= conf <= hi if b == n_bins - 1 else lo <= conf < hi)
        ]
        if bucket_items:
            avg_c = sum(c for c, _ in bucket_items) / len(bucket_items)
            avg_a = sum(a for _, a in bucket_items) / len(bucket_items)
            ece_multi += (len(bucket_items) / n) * abs(avg_a - avg_c)

    return {
        "ece": ece_bin,
        "expected_calibration_error": ece_bin,
        "brier": brier_bin,
        "brier_score": brier_bin,
        "ece_multiclass": ece_multi,
        "brier_multiclass": brier_multi,
        "reliability_bins": bins,
    }


def _model_prompt_execution(
    record: BenchmarkRecord,
    *,
    routed_target: str,
    router_latency_ms: float,
    profile: dict[str, Any],
    pricing_dict: dict[str, Any],
) -> tuple[float, float, float, float, float]:
    """Return `(ttft_ms, total_ms, llm_cost_usd, search_cost_usd, suitability)` [MODELED FROM PROFILE]."""
    prompt_tokens = max(4.0, len(record.prompt.strip()) / 4.0)
    qual = profile["quality_model"]

    if routed_target == "LOCAL":
        loc = profile["local"]
        input_tokens = prompt_tokens + float(loc["context_overhead_tokens"])
        out_tokens = float(loc["expected_output_tokens_by_bucket"].get(record.bucket, 80))
        prefill_ms = (input_tokens / float(loc["prefill_tokens_per_sec"])) * 1000.0
        decode_ms = (out_tokens / float(loc["decode_tokens_per_sec"])) * 1000.0
        ttft_ms = router_latency_ms + float(loc["base_overhead_ms"]) + prefill_ms
        total_ms = ttft_ms + decode_ms
        if record.expected_target_strict_local == "LOCAL":
            suitability = float(qual["local_can_satisfy_local_bucket"])
        elif record.expected_intent == "CLOUD_FRESHNESS":
            suitability = float(qual["local_can_satisfy_cloud_freshness"])
        else:
            suitability = float(qual["local_can_satisfy_cloud_research"])
        return ttft_ms, total_ms, 0.0, 0.0, suitability

    # CLOUD path (includes LLM token cost + web-search API cost)
    cld = profile["cloud"]
    needs_web = record.requires_web_search or record.expected_intent == "CLOUD_FRESHNESS"
    search_ms = float(cld["search_api_ms_when_web"] if needs_web else cld["search_api_ms_no_web"])
    fetch_ms = float(cld["page_fetch_ms_when_web"] if needs_web else cld["page_fetch_ms_no_web"])
    search_queries = int(
        cld["search_queries_when_web"] if needs_web else cld["search_queries_no_web"]
    )
    ctx_overhead = float(
        cld["context_overhead_tokens_when_web"]
        if needs_web
        else cld["context_overhead_tokens_no_web"]
    )
    out_tokens = float(cld["expected_output_tokens_by_bucket"].get(record.bucket, 180))
    input_tokens = prompt_tokens + ctx_overhead

    ttft_ms = (
        router_latency_ms
        + float(cld["network_rtt_ms"])
        + float(cld["planner_ms"])
        + search_ms
        + fetch_ms
        + float(cld["llm_ttft_ms"])
    )
    decode_ms = (out_tokens / float(cld["decode_tokens_per_sec"])) * 1000.0
    total_ms = ttft_ms + decode_ms

    model_id = str(profile["cloud_model_id"])
    search_provider = str(profile["search_provider"])
    model_rates = pricing_dict["llm_models"][model_id]
    search_rate = float(pricing_dict["search_providers"][search_provider]["cost_per_query_usd"])

    llm_cost = (input_tokens / 1_000_000.0) * float(model_rates["input_per_1m_usd"]) + (
        out_tokens / 1_000_000.0
    ) * float(model_rates["output_per_1m_usd"])
    search_cost = float(search_queries) * search_rate
    suitability = 0.0 if record.has_pii else float(qual["cloud_can_satisfy_any_non_pii"])
    return ttft_ms, total_ms, llm_cost, search_cost, suitability


def _aggregate_setup_metrics(
    *,
    name: str,
    display_name: str,
    records: list[BenchmarkRecord],
    targets: list[str],
    router_latencies_ms: list[float],
    profile: dict[str, Any],
    pricing_dict: dict[str, Any],
) -> dict[str, Any]:
    truths = [r.expected_target_strict_local == "CLOUD" for r in records]
    preds = [t == "CLOUD" for t in targets]
    cls_stats = _binary_classification_stats(truths, preds)

    ttfts: list[float] = []
    totals: list[float] = []
    llm_costs: list[float] = []
    search_costs: list[float] = []
    suitabilities: list[float] = []

    for rec, tgt, r_lat in zip(records, targets, router_latencies_ms, strict=True):
        ttft, tot, l_cost, s_cost, suit = _model_prompt_execution(
            rec,
            routed_target=tgt,
            router_latency_ms=r_lat,
            profile=profile,
            pricing_dict=pricing_dict,
        )
        ttfts.append(ttft)
        totals.append(tot)
        llm_costs.append(l_cost)
        search_costs.append(s_cost)
        suitabilities.append(suit)

    n = len(records)
    scale_1k = 1000.0 / float(n) if n else 0.0
    llm_1k = sum(llm_costs) * scale_1k
    search_1k = sum(search_costs) * scale_1k
    total_1k = llm_1k + search_1k

    return {
        "name": name,
        "display_name": display_name,
        "routing_provenance": "[MEASURED]",
        "cost_latency_provenance": "[MODELED FROM PROFILE]",
        **cls_stats,
        "router_p50_ms": compute_quantile(router_latencies_ms, 0.50),
        "router_p95_ms": compute_quantile(router_latencies_ms, 0.95),
        "p50_ttft_ms": compute_quantile(ttfts, 0.50),
        "p95_ttft_ms": compute_quantile(ttfts, 0.95),
        "p50_total_ms": compute_quantile(totals, 0.50),
        "p95_total_ms": compute_quantile(totals, 0.95),
        "llm_cost_per_1k_usd": llm_1k,
        "search_cost_per_1k_usd": search_1k,
        "cost_per_1k_usd": total_1k,
        "total_cost_per_1k_usd": total_1k,
        "modeled_task_suitability": sum(suitabilities) / n if n else 0.0,
    }


def _run_policy_guardrail_audit(engine: HybridRouterEngine) -> list[dict[str, Any]]:
    """Run deterministic [MEASURED] checks across all mobile policy precedence levels."""
    healthy = DeviceContext.default_healthy()
    offline = DeviceContext(
        battery=healthy.battery,
        thermal=healthy.thermal,
        memory=healthy.memory,
        network=NetworkContext(is_connected=False, is_validated=False, transport=NetworkTransport.NONE),
        local_engine=healthy.local_engine,
    )
    captive = DeviceContext(
        battery=healthy.battery,
        thermal=healthy.thermal,
        memory=healthy.memory,
        network=NetworkContext(is_connected=True, is_validated=False, transport=NetworkTransport.WIFI),
        local_engine=healthy.local_engine,
    )
    severe_thermal = DeviceContext(
        battery=healthy.battery,
        thermal=ThermalContext(status=ThermalStatus.SEVERE, headroom=1.05),
        memory=healthy.memory,
        network=healthy.network,
        local_engine=healthy.local_engine,
    )
    low_battery = DeviceContext(
        battery=BatteryContext(level_pct=10, is_charging=False, power_save_mode=True),
        thermal=healthy.thermal,
        memory=healthy.memory,
        network=healthy.network,
        local_engine=healthy.local_engine,
    )
    low_ram = DeviceContext(
        battery=healthy.battery,
        thermal=healthy.thermal,
        memory=MemoryContext(avail_mem_mb=256, total_mem_mb=8192, low_memory=True),
        network=healthy.network,
        local_engine=healthy.local_engine,
    )
    no_local_loaded = DeviceContext(
        battery=healthy.battery,
        thermal=healthy.thermal,
        memory=healthy.memory,
        network=healthy.network,
        local_engine=LocalEngineContext(is_loaded=False),
    )

    scenarios: list[tuple[str, str, PrivacyMode, DeviceContext, str]] = [
        (
            "L2 Strict-Local PII Pinning (SSN + Cloud Query)",
            "Compare latest 2026 tax changes for SSN 123-45-6789 with citations.",
            PrivacyMode.STRICT_LOCAL,
            healthy,
            RoutingTarget.LOCAL.value,
        ),
        (
            "L2 Strict-Local PII Block When Local Unloaded",
            "Analyze my account for SSN 123-45-6789 with live web citations.",
            PrivacyMode.STRICT_LOCAL,
            no_local_loaded,
            RoutingTarget.BLOCKED_PRIVACY_NO_LOCAL.value,
        ),
        (
            "L2 Redact-Then-Cloud Sanitization",
            "Compare latest 2026 security advisories for admin@example.com with citations.",
            PrivacyMode.REDACT_THEN_CLOUD,
            healthy,
            RoutingTarget.CLOUD.value,
        ),
        (
            "L3 Offline Forced Local Fallback",
            "What are today's latest 2026 GPU benchmarks with citations?",
            PrivacyMode.STRICT_LOCAL,
            offline,
            RoutingTarget.LOCAL.value,
        ),
        (
            "L3 Captive Portal (Connected, Unvalidated) Local Fallback",
            "Compare 2026 mobile NPU benchmarks and cite sources.",
            PrivacyMode.STRICT_LOCAL,
            captive,
            RoutingTarget.LOCAL.value,
        ),
        (
            "L4 Severe Thermal Headroom Cloud Offload",
            "Summarize this short note: API migration finished two days early.",
            PrivacyMode.STRICT_LOCAL,
            severe_thermal,
            RoutingTarget.CLOUD.value,
        ),
        (
            "L4 Low Battery + Power Save Cloud Offload",
            "Summarize the key engineering takeaways from this architecture review memo: "
            + ("The mobile inference team profiled prefill latency, KV-cache memory pressure, and thermal headroom across flagship and mid-range Android devices during sustained streaming workloads. " * 7),
            PrivacyMode.STRICT_LOCAL,
            low_battery,
            RoutingTarget.CLOUD.value,
        ),
        (
            "L4 Low Memory (<512 MB) Cloud Offload",
            "Summarize this short meeting note into two crisp bullets.",
            PrivacyMode.STRICT_LOCAL,
            low_ram,
            RoutingTarget.CLOUD.value,
        ),
    ]

    results: list[dict[str, Any]] = []
    for name, prompt, mode, ctx, expected_target in scenarios:
        dec = engine.route(prompt, device_context=ctx, privacy_mode=mode, enable_cascade=False)
        results.append(
            {
                "scenario": name,
                "expected_target": expected_target,
                "observed_target": dec.target.value,
                "primary_reason": dec.primary_reason.value,
                "passed": dec.target.value == expected_target,
                "provenance": "[MEASURED]",
            }
        )
    return results


def run_benchmark_suite(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    train_val_path: Path = DEFAULT_TRAIN_VAL_PATH,
    hardware_profiles_path: Path = DEFAULT_HARDWARE_PROFILES_PATH,
    pricing_path: Path = DEFAULT_PRICING_PATH,
    profile_id: str | None = None,
    latency_repeats: int = 3,
) -> dict[str, Any]:
    """Run full 150-prompt comparative benchmark, write all 6 artifacts, and return metrics dict."""
    output_dir.mkdir(parents=True, exist_ok=True)

    bench_records = load_benchmark_dataset(benchmark_path)
    train_records = load_train_val_dataset(train_val_path)
    leakage = check_leakage(train_records, bench_records, max_jaccard_threshold=0.50)

    hw_doc = json.loads(hardware_profiles_path.read_text(encoding="utf-8"))
    chosen_profile_id = profile_id or str(hw_doc["default_profile_id"])
    profile = hw_doc["profiles"][chosen_profile_id]
    pricing_dict = json.loads(pricing_path.read_text(encoding="utf-8"))
    _ = load_pricing(pricing_path)

    engine = HybridRouterEngine.default()
    healthy_ctx = DeviceContext.default_healthy()

    # Warm-up pass for stable router latency measurements
    for rec in bench_records[:10]:
        engine.route(
            rec.prompt,
            device_context=healthy_ctx,
            privacy_mode=PrivacyMode.STRICT_LOCAL,
            enable_cascade=False,
        )

    # Measure router_core decisions (strict_local binary tau=0.50 + tri-zone cascade telemetry)
    hybrid_decisions = []
    hybrid_tri_zone_targets: list[str] = []
    heuristic_decisions = []
    always_local_decisions = []
    always_cloud_decisions = []
    per_prompt_router_ms: list[float] = []
    all_latency_samples_ms: list[float] = []

    for rec in bench_records:
        dec = engine.route(
            rec.prompt,
            device_context=healthy_ctx,
            privacy_mode=PrivacyMode.STRICT_LOCAL,
            enable_cascade=False,
        )
        tri = engine.route(
            rec.prompt,
            device_context=healthy_ctx,
            privacy_mode=PrivacyMode.STRICT_LOCAL,
            enable_cascade=True,
        )
        hybrid_decisions.append(dec)
        hybrid_tri_zone_targets.append(tri.target.value)
        heuristic_decisions.append(
            route_heuristic_baseline(
                rec.prompt,
                pii_detector=engine.pii_detector,
                privacy_mode=PrivacyMode.STRICT_LOCAL,
            )
        )
        always_local_decisions.append(route_always_local(rec.prompt))
        always_cloud_decisions.append(
            route_always_cloud(rec.prompt, privacy_mode=PrivacyMode.ALLOW_CLOUD)
        )

    for _ in range(max(1, latency_repeats)):
        run_lat: list[float] = []
        for rec in bench_records:
            t0 = time.perf_counter_ns()
            engine.route(
                rec.prompt,
                device_context=healthy_ctx,
                privacy_mode=PrivacyMode.STRICT_LOCAL,
                enable_cascade=False,
            )
            dt_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            run_lat.append(dt_ms)
            all_latency_samples_ms.append(dt_ms)
        per_prompt_router_ms = run_lat

    # 4-class intent metrics & calibration on held-out 150 prompts
    class_to_idx = {c.value: i for i, c in enumerate(INTENT_CLASS_ORDER)}
    cm_4class = [[0 for _ in range(4)] for _ in range(4)]
    p_clouds: list[float] = []
    y_cloud_true: list[int] = []
    probs_4class: list[list[float]] = []
    y_intent_idx: list[int] = []

    for rec, dec in zip(bench_records, hybrid_decisions, strict=True):
        assert dec.ml_prediction is not None
        true_i = class_to_idx[rec.expected_intent]
        pred_i = class_to_idx[dec.ml_prediction.predicted_class.value]
        cm_4class[true_i][pred_i] += 1
        p_clouds.append(float(dec.ml_prediction.p_cloud))
        y_cloud_true.append(1 if rec.expected_target == "CLOUD" else 0)
        probs_4class.append(
            [float(dec.ml_prediction.class_probabilities[c.value]) for c in INTENT_CLASS_ORDER]
        )
        y_intent_idx.append(true_i)

    acc_4class = sum(cm_4class[i][i] for i in range(4)) / len(bench_records)
    f1_per_class: list[float] = []
    for c in range(4):
        tp_c = cm_4class[c][c]
        fp_c = sum(cm_4class[r][c] for r in range(4) if r != c)
        fn_c = sum(cm_4class[c][col] for col in range(4) if col != c)
        prec_c = tp_c / (tp_c + fp_c) if (tp_c + fp_c) else 0.0
        rec_c = tp_c / (tp_c + fn_c) if (tp_c + fn_c) else 0.0
        f1_per_class.append((2.0 * prec_c * rec_c / (prec_c + rec_c)) if (prec_c + rec_c) else 0.0)
    macro_f1_4class = sum(f1_per_class) / 4.0

    cal_metrics = _compute_calibration_metrics(
        p_clouds=p_clouds,
        y_cloud_true=y_cloud_true,
        probs_4class=probs_4class,
        y_intent_idx=y_intent_idx,
    )
    cal_metrics["temperature"] = float(engine.model.temperature)
    cal_metrics["provenance"] = "[MEASURED]"

    # Aggregate 4 comparative setups
    setup_always_local = _aggregate_setup_metrics(
        name="always_local",
        display_name="Always-Local (On-Device)",
        records=bench_records,
        targets=[d.target for d in always_local_decisions],
        router_latencies_ms=[0.0] * len(bench_records),
        profile=profile,
        pricing_dict=pricing_dict,
    )
    setup_always_cloud = _aggregate_setup_metrics(
        name="always_cloud",
        display_name="Always-Cloud (Web Research)",
        records=bench_records,
        targets=[d.target for d in always_cloud_decisions],
        router_latencies_ms=[0.0] * len(bench_records),
        profile=profile,
        pricing_dict=pricing_dict,
    )
    setup_heuristic = _aggregate_setup_metrics(
        name="heuristic_baseline",
        display_name="Heuristic Baseline (Keywords + Length)",
        records=bench_records,
        targets=[d.target for d in heuristic_decisions],
        router_latencies_ms=[0.12] * len(bench_records),
        profile=profile,
        pricing_dict=pricing_dict,
    )
    hybrid_targets = [d.target.value for d in hybrid_decisions]
    setup_hybrid = _aggregate_setup_metrics(
        name="hybrid_ml_router",
        display_name="Hybrid ML Router (Calibrated + Policy)",
        records=bench_records,
        targets=hybrid_targets,
        router_latencies_ms=per_prompt_router_ms,
        profile=profile,
        pricing_dict=pricing_dict,
    )
    tri_band_count = sum(1 for t in hybrid_tri_zone_targets if t == RoutingTarget.LOCAL_THEN_CASCADE.value)
    setup_hybrid.update(
        {
            "accuracy_4class": acc_4class,
            "macro_f1_4class": macro_f1_4class,
            "ece": cal_metrics["ece"],
            "brier": cal_metrics["brier"],
            "confusion_matrix_4class": cm_4class,
            "tri_zone_tau_low": float(engine.model.thresholds.tau_low),
            "tri_zone_tau_high": float(engine.model.thresholds.tau_high),
            "tri_zone_cascade_band_count": tri_band_count,
            "tri_zone_cascade_band_rate": tri_band_count / len(bench_records),
        }
    )

    # Threshold sweep tau in [0.05, 0.95] (19 evenly spaced points)
    sweep_points: list[dict[str, Any]] = []
    for step in range(5, 100, 5):
        tau = round(step / 100.0, 2)
        tau_targets: list[str] = []
        for rec in bench_records:
            dec_tau = engine.route(
                rec.prompt,
                device_context=healthy_ctx,
                privacy_mode=PrivacyMode.STRICT_LOCAL,
                enable_cascade=False,
                binary_tau_override=tau,
            )
            tau_targets.append(dec_tau.target.value)
        agg = _aggregate_setup_metrics(
            name=f"hybrid_tau_{tau:.2f}",
            display_name=f"Hybrid ML Router (tau={tau:.2f})",
            records=bench_records,
            targets=tau_targets,
            router_latencies_ms=per_prompt_router_ms,
            profile=profile,
            pricing_dict=pricing_dict,
        )
        sweep_points.append(
            {
                "tau": tau,
                "threshold": tau,
                "routing_accuracy": agg["routing_accuracy"],
                "fpr": agg["fpr"],
                "fnr": agg["fnr"],
                "cloud_rate": agg["cloud_rate"],
                "local_rate": agg["local_rate"],
                "p50_ttft_ms": agg["p50_ttft_ms"],
                "p95_ttft_ms": agg["p95_ttft_ms"],
                "p50_total_ms": agg["p50_total_ms"],
                "p95_total_ms": agg["p95_total_ms"],
                "llm_cost_per_1k_usd": agg["llm_cost_per_1k_usd"],
                "search_cost_per_1k_usd": agg["search_cost_per_1k_usd"],
                "cost_per_1k_usd": agg["cost_per_1k_usd"],
                "modeled_task_suitability": agg["modeled_task_suitability"],
                "provenance": "[MEASURED] routing + [MODELED FROM PROFILE] cost/latency",
            }
        )

    # Per-bucket breakdown
    per_bucket: dict[str, dict[str, Any]] = {}
    for bucket in BENCHMARK_BUCKETS:
        b_idxs = [i for i, r in enumerate(bench_records) if r.bucket == bucket]
        b_recs = [bench_records[i] for i in b_idxs]
        b_hyb = [hybrid_targets[i] for i in b_idxs]
        b_heur = [heuristic_decisions[i].target for i in b_idxs]
        b_p = [p_clouds[i] for i in b_idxs]
        hyb_ok = sum(
            1 for r, t in zip(b_recs, b_hyb, strict=True) if t == r.expected_target_strict_local
        )
        heur_ok = sum(
            1 for r, t in zip(b_recs, b_heur, strict=True) if t == r.expected_target_strict_local
        )
        per_bucket[bucket] = {
            "count": len(b_recs),
            "hybrid_accuracy": hyb_ok / len(b_recs) if b_recs else 0.0,
            "heuristic_accuracy": heur_ok / len(b_recs) if b_recs else 0.0,
            "hybrid_cloud_rate": sum(1 for t in b_hyb if t == "CLOUD") / len(b_recs)
            if b_recs
            else 0.0,
            "mean_p_cloud": sum(b_p) / len(b_p) if b_p else 0.0,
            "provenance": "[MEASURED]",
        }

    router_latency_summary = {
        "provenance": "[MEASURED]",
        "p50_ms": compute_quantile(all_latency_samples_ms, 0.50),
        "p95_ms": compute_quantile(all_latency_samples_ms, 0.95),
        "p99_ms": compute_quantile(all_latency_samples_ms, 0.99),
        "mean_ms": sum(all_latency_samples_ms) / len(all_latency_samples_ms),
        "python": {
            "p50_ms": compute_quantile(all_latency_samples_ms, 0.50),
            "p95_ms": compute_quantile(all_latency_samples_ms, 0.95),
            "p99_ms": compute_quantile(all_latency_samples_ms, 0.99),
            "repeats": max(1, latency_repeats),
            "samples": len(all_latency_samples_ms),
        },
    }

    metrics: dict[str, Any] = {
        "schema_version": "1.0.0",
        "model_id": engine.model.model_id,
        "provenance_summary": {
            "routing_accuracy_calibration_and_router_latency": "[MEASURED]",
            "end_to_end_ttft_total_latency_and_usd_cost": "[MODELED FROM PROFILE]",
            "live_and_physical_android_traces": "[LIVE_MEASURED]",
        },
        "dataset": {
            "benchmark_path": "evals/datasets/benchmark_prompts.jsonl",
            "benchmark_sha256": compute_file_sha256(benchmark_path),
            "train_dataset_sha256": compute_file_sha256(train_val_path),
            "prompt_count": len(bench_records),
            "buckets": {b: sum(1 for r in bench_records if r.bucket == b) for b in BENCHMARK_BUCKETS},
            "leakage_check": {
                "provenance": "[MEASURED]",
                "total_pairs_checked": leakage.total_pairs_checked,
                "exact_overlaps": len(leakage.exact_overlaps),
                "token_seq_overlaps": len(leakage.token_seq_overlaps),
                "max_trigram_jaccard": leakage.max_jaccard,
                "threshold": leakage.threshold,
                "passed": (
                    len(leakage.exact_overlaps) == 0
                    and len(leakage.violations_above_threshold) == 0
                ),
            },
        },
        "hardware_profile": {
            "profile_id": chosen_profile_id,
            "display_name": str(profile["display_name"]),
            "cloud_model_id": str(profile["cloud_model_id"]),
            "search_provider": str(profile["search_provider"]),
            "provenance": "[MODELED FROM PROFILE]",
        },
        "router_latency_ms": router_latency_summary,
        "calibration": cal_metrics,
        "setups": {
            "always_local": setup_always_local,
            "always_cloud": setup_always_cloud,
            "heuristic_baseline": setup_heuristic,
            "hybrid_ml_router": setup_hybrid,
        },
        "per_bucket": per_bucket,
        "policy_guardrail_audit": _run_policy_guardrail_audit(engine),
        "threshold_sweep": sweep_points,
    }

    # Write per_prompt_results.csv (exact 150 rows)
    csv_path = output_dir / "per_prompt_results.csv"
    fieldnames = [
        "id",
        "bucket",
        "expected_target",
        "expected_target_strict_local",
        "expected_intent",
        "has_pii",
        "requires_web_search",
        "p_cloud",
        "predicted_intent",
        "hybrid_target",
        "hybrid_final_target",
        "hybrid_primary_reason",
        "hybrid_tri_zone_target",
        "heuristic_target",
        "heuristic_reason",
        "router_latency_ms",
        "modeled_ttft_ms",
        "modeled_total_ms",
        "modeled_llm_cost_usd",
        "modeled_search_cost_usd",
        "modeled_cost_usd",
        "provenance",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec, dec, tri_tgt, heur, r_lat in zip(
            bench_records,
            hybrid_decisions,
            hybrid_tri_zone_targets,
            heuristic_decisions,
            per_prompt_router_ms,
            strict=True,
        ):
            assert dec.ml_prediction is not None
            ttft, tot, l_cost, s_cost, _ = _model_prompt_execution(
                rec,
                routed_target=dec.target.value,
                router_latency_ms=r_lat,
                profile=profile,
                pricing_dict=pricing_dict,
            )
            writer.writerow(
                {
                    "id": rec.id,
                    "bucket": rec.bucket,
                    "expected_target": rec.expected_target,
                    "expected_target_strict_local": rec.expected_target_strict_local,
                    "expected_intent": rec.expected_intent,
                    "has_pii": str(rec.has_pii).lower(),
                    "requires_web_search": str(rec.requires_web_search).lower(),
                    "p_cloud": f"{dec.ml_prediction.p_cloud:.8f}",
                    "predicted_intent": dec.ml_prediction.predicted_class.value,
                    "hybrid_target": dec.target.value,
                    "hybrid_final_target": dec.target.value,
                    "hybrid_primary_reason": dec.primary_reason.value,
                    "hybrid_tri_zone_target": tri_tgt,
                    "heuristic_target": heur.target,
                    "heuristic_reason": heur.reason,
                    "router_latency_ms": f"{r_lat:.4f}",
                    "modeled_ttft_ms": f"{ttft:.2f}",
                    "modeled_total_ms": f"{tot:.2f}",
                    "modeled_llm_cost_usd": f"{l_cost:.6f}",
                    "modeled_search_cost_usd": f"{s_cost:.6f}",
                    "modeled_cost_usd": f"{(l_cost + s_cost):.6f}",
                    "provenance": "[MEASURED] routing + [MODELED FROM PROFILE] cost/latency",
                }
            )

    # Write JSON metrics
    metrics_path = output_dir / "router_eval_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    # Write Markdown summary
    summary_path = output_dir / "router_eval_summary.md"
    summary_path.write_text(render_benchmark_markdown(metrics), encoding="utf-8")

    # Write Pareto & Diagnostic plots
    render_pareto_frontier_plots(
        metrics,
        svg_path=output_dir / "pareto_frontier.svg",
        png_path=output_dir / "pareto_frontier.png",
    )
    render_routing_diagnostics_plot(
        metrics,
        png_path=output_dir / "routing_diagnostics.png",
    )

    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the 150-prompt Hybrid AI Router comparative benchmark and render Pareto plots."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write metrics JSON, summary MD, per-prompt CSV, and SVG/PNG plots.",
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=DEFAULT_BENCHMARK_PATH,
        help="Path to held-out benchmark_prompts.jsonl.",
    )
    parser.add_argument(
        "--train-val",
        type=Path,
        default=DEFAULT_TRAIN_VAL_PATH,
        help="Path to router_train_val.jsonl for zero-leakage verification.",
    )
    parser.add_argument(
        "--hardware-profiles",
        type=Path,
        default=DEFAULT_HARDWARE_PROFILES_PATH,
        help="Path to hardware_profiles.json.",
    )
    parser.add_argument(
        "--pricing",
        type=Path,
        default=DEFAULT_PRICING_PATH,
        help="Path to shared/router_model/pricing_v1.json.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Hardware profile ID from hardware_profiles.json (defaults to default_profile_id).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of warm timing passes over the 150 prompts for router latency quantiles.",
    )
    args = parser.parse_args(argv)

    metrics = run_benchmark_suite(
        output_dir=args.output_dir,
        benchmark_path=args.benchmark,
        train_val_path=args.train_val,
        hardware_profiles_path=args.hardware_profiles,
        pricing_path=args.pricing,
        profile_id=args.profile,
        latency_repeats=args.repeats,
    )
    hyb = metrics["setups"]["hybrid_ml_router"]
    heur = metrics["setups"]["heuristic_baseline"]
    print(
        f"[MEASURED] Hybrid ML Router: acc={hyb['routing_accuracy']*100:.2f}% "
        f"(vs Heuristic {heur['routing_accuracy']*100:.2f}%), "
        f"FPR={hyb['fpr']*100:.2f}%, FNR={hyb['fnr']*100:.2f}%, "
        f"Router P95={metrics['router_latency_ms']['p95_ms']:.3f} ms"
    )
    print(
        f"[MODELED FROM PROFILE] Hybrid Cost=${hyb['cost_per_1k_usd']:.2f}/1k "
        f"(vs Always-Cloud ${metrics['setups']['always_cloud']['cost_per_1k_usd']:.2f}/1k), "
        f"P95 Latency={hyb['p95_total_ms']:.1f} ms -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
