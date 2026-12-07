"""Publication-quality headless Matplotlib plots for Pareto frontiers and routing diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def render_pareto_frontier_plots(
    metrics: dict[str, Any],
    *,
    svg_path: Path,
    png_path: Path,
) -> None:
    """Render two-panel Pareto frontier plots (Accuracy vs Cost/1k and Accuracy vs P95 Latency)."""
    setups = metrics["setups"]
    sweep = metrics["threshold_sweep"]
    profile_name = metrics["hardware_profile"]["display_name"]

    taus = [float(pt["tau"]) for pt in sweep]
    sweep_acc = [float(pt["routing_accuracy"]) * 100.0 for pt in sweep]
    sweep_cost = [float(pt["cost_per_1k_usd"]) for pt in sweep]
    sweep_p95 = [float(pt["p95_total_ms"]) for pt in sweep]

    fig, (ax_cost, ax_lat) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    # Left panel: Accuracy vs Cost per 1,000 queries
    ax_cost.plot(
        sweep_cost,
        sweep_acc,
        color="#1D4ED8",
        linewidth=2.2,
        marker="o",
        markersize=4.0,
        alpha=0.85,
        label="ML Threshold Sweep (tau 0.05..0.95)",
        zorder=2,
    )

    marker_specs = [
        ("always_local", "Always-Local", "#64748B", "s", 90),
        ("always_cloud", "Always-Cloud", "#DC2626", "D", 85),
        ("heuristic_baseline", "Heuristic Baseline", "#D97706", "^", 105),
        ("hybrid_ml_router", "Hybrid ML Router (tau=0.50)", "#059669", "*", 210),
    ]
    for key, label, color, marker, size in marker_specs:
        s = setups[key]
        x_val = float(s["cost_per_1k_usd"])
        y_val = float(s["routing_accuracy"]) * 100.0
        ax_cost.scatter(
            [x_val],
            [y_val],
            color=color,
            marker=marker,
            s=size,
            edgecolors="#111827",
            linewidths=0.9,
            label=label,
            zorder=4,
        )
        offset_x = 0.25 if x_val < max(sweep_cost + [1.0]) * 0.7 else -2.8
        offset_y = -4.2 if key == "always_local" else (2.4 if key == "hybrid_ml_router" else -3.8)
        ax_cost.annotate(
            f"{label}\n({y_val:.1f}%, ${x_val:.2f}/1k)",
            xy=(x_val, y_val),
            xytext=(x_val + offset_x, max(35.0, min(101.0, y_val + offset_y))),
            fontsize=7.8,
            color="#111827",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#F8FAFC", "ec": color, "alpha": 0.92},
            arrowprops={"arrowstyle": "->", "color": color, "lw": 0.9},
            zorder=5,
        )

    for target_tau in (0.15, 0.85):
        idx = min(range(len(taus)), key=lambda i: abs(taus[i] - target_tau))
        ax_cost.annotate(
            f"tau={taus[idx]:.2f}",
            xy=(sweep_cost[idx], sweep_acc[idx]),
            xytext=(sweep_cost[idx] + 0.3, sweep_acc[idx] - 5.5),
            fontsize=7.5,
            color="#1E3A8A",
        )

    ax_cost.set_title(
        "Routing Accuracy [MEASURED] vs Cost/1k Queries [MODELED FROM PROFILE]",
        fontsize=9.5,
        fontweight="bold",
        pad=10,
    )
    ax_cost.set_xlabel("Total Cost per 1,000 Queries (USD, LLM + Web Search) [MODELED FROM PROFILE]", fontsize=8.5)
    ax_cost.set_ylabel("Routing Accuracy on 150 Held-Out Prompts (%) [MEASURED]", fontsize=8.5)
    ax_cost.set_ylim(30.0, 105.0)
    ax_cost.grid(True, linestyle="--", alpha=0.35)
    ax_cost.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    # Right panel: Accuracy vs P95 Total Latency
    ax_lat.plot(
        sweep_p95,
        sweep_acc,
        color="#1D4ED8",
        linewidth=2.2,
        marker="o",
        markersize=4.0,
        alpha=0.85,
        label="ML Threshold Sweep (tau 0.05..0.95)",
        zorder=2,
    )

    max_lat = max(sweep_p95 + [float(setups["always_cloud"]["p95_total_ms"]), 1.0])
    for key, label, color, marker, size in marker_specs:
        s = setups[key]
        x_val = float(s["p95_total_ms"])
        y_val = float(s["routing_accuracy"]) * 100.0
        ax_lat.scatter(
            [x_val],
            [y_val],
            color=color,
            marker=marker,
            s=size,
            edgecolors="#111827",
            linewidths=0.9,
            label=label,
            zorder=4,
        )
        dx = max_lat * 0.04 if x_val < max_lat * 0.6 else -max_lat * 0.30
        dy = 2.6 if key == "hybrid_ml_router" else (-5.2 if key == "heuristic_baseline" else -4.2)
        ax_lat.annotate(
            f"{label}\n({y_val:.1f}%, {x_val:.0f} ms)",
            xy=(x_val, y_val),
            xytext=(max(0.0, x_val + dx), max(35.0, min(101.0, y_val + dy))),
            fontsize=7.8,
            color="#111827",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#F8FAFC", "ec": color, "alpha": 0.92},
            arrowprops={"arrowstyle": "->", "color": color, "lw": 0.9},
            zorder=5,
        )

    ax_lat.set_title(
        "Routing Accuracy [MEASURED] vs P95 Latency [MODELED FROM PROFILE]",
        fontsize=9.5,
        fontweight="bold",
        pad=10,
    )
    ax_lat.set_xlabel("P95 Total Response Latency (ms) [MODELED FROM PROFILE]", fontsize=8.5)
    ax_lat.set_ylabel("Routing Accuracy on 150 Held-Out Prompts (%) [MEASURED]", fontsize=8.5)
    ax_lat.set_ylim(30.0, 105.0)
    ax_lat.grid(True, linestyle="--", alpha=0.35)
    ax_lat.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    fig.suptitle(
        f"Hybrid On-Device + Cloud AI Router Pareto Frontier\n"
        f"[MEASURED] 150-Prompt Held-Out Routing  ×  [MODELED FROM PROFILE] {profile_name}",
        fontsize=11.0,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))

    svg_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg", metadata={"Date": None})
    fig.savefig(png_path, format="png", dpi=160)
    plt.close(fig)


def render_routing_diagnostics_plot(
    metrics: dict[str, Any],
    *,
    png_path: Path,
) -> None:
    """Render 3-panel [MEASURED] diagnostics: reliability curve, 4x4 confusion matrix, per-bucket accuracy."""
    cal = metrics["calibration"]
    hybrid = metrics["setups"]["hybrid_ml_router"]
    per_bucket = metrics["per_bucket"]

    fig, (ax_cal, ax_cm, ax_bkt) = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel 1: Calibration Reliability Curve
    bins = cal["reliability_bins"]
    conf_pts = [float(b["mean_predicted"]) for b in bins if int(b["count"]) > 0]
    acc_pts = [float(b["empirical_cloud_rate"]) for b in bins if int(b["count"]) > 0]
    ax_cal.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#94A3B8", linewidth=1.3, label="Perfect Calibration")
    ax_cal.plot(conf_pts, acc_pts, marker="o", color="#2563EB", linewidth=2.0, label="Calibrated ML Router")
    ax_cal.set_title(
        f"Reliability Curve [MEASURED]\nECE={cal['ece']:.4f}, Brier={cal['brier']:.4f}, T={cal['temperature']:.3f}",
        fontsize=9.2,
        fontweight="bold",
    )
    ax_cal.set_xlabel("Predicted p(CLOUD)", fontsize=8.5)
    ax_cal.set_ylabel("Empirical CLOUD Frequency", fontsize=8.5)
    ax_cal.set_xlim(0.0, 1.0)
    ax_cal.set_ylim(0.0, 1.05)
    ax_cal.grid(True, linestyle="--", alpha=0.35)
    ax_cal.legend(loc="upper left", fontsize=7.8)

    # Panel 2: 4x4 Confusion Matrix (Held-Out 150 Prompts)
    cm = np.array(hybrid["confusion_matrix_4class"], dtype=int)
    short_labels = ["LOC_XFORM", "LOC_QA", "CLD_FRESH", "CLD_RSRCH"]
    im = ax_cm.imshow(cm, cmap="Blues", aspect="auto")
    ax_cm.set_xticks(range(4))
    ax_cm.set_yticks(range(4))
    ax_cm.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=7.8)
    ax_cm.set_yticklabels(short_labels, fontsize=7.8)
    ax_cm.set_xlabel("Predicted Intent", fontsize=8.5)
    ax_cm.set_ylabel("True Intent", fontsize=8.5)
    ax_cm.set_title(
        f"4-Class Confusion Matrix [MEASURED]\n4-Class Acc={hybrid['accuracy_4class']*100:.1f}%, Macro-F1={hybrid['macro_f1_4class']:.3f}",
        fontsize=9.2,
        fontweight="bold",
    )
    max_cell = int(cm.max()) if cm.size else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            txt_color = "#FFFFFF" if val > max_cell * 0.55 else "#0F172A"
            ax_cm.text(j, i, str(val), ha="center", va="center", color=txt_color, fontsize=9.0, fontweight="bold")
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    # Panel 3: Per-Bucket Accuracy Comparison (Heuristic vs Hybrid ML)
    bucket_names = list(per_bucket.keys())
    short_buckets = [
        b.replace("rewrite_summarize", "Rewrite/\nSumm")
        .replace("classification_extraction", "Classify/\nExtract")
        .replace("simple_static_qa", "Static\nQA")
        .replace("live_web_freshness", "Live Web\nFresh")
        .replace("multi_step_synthesis", "Multi-Step\nResearch")
        .replace("edge_cases", "Edge\nCases")
        for b in bucket_names
    ]
    heur_vals = [float(per_bucket[b]["heuristic_accuracy"]) * 100.0 for b in bucket_names]
    hyb_vals = [float(per_bucket[b]["hybrid_accuracy"]) * 100.0 for b in bucket_names]
    x = np.arange(len(bucket_names))
    width = 0.36
    ax_bkt.bar(x - width / 2, heur_vals, width, color="#F59E0B", label="Heuristic Baseline")
    ax_bkt.bar(x + width / 2, hyb_vals, width, color="#059669", label="Hybrid ML Router")
    ax_bkt.set_xticks(x)
    ax_bkt.set_xticklabels(short_buckets, fontsize=7.6)
    ax_bkt.set_ylim(0.0, 112.0)
    ax_bkt.set_ylabel("Routing Accuracy (%) [MEASURED]", fontsize=8.5)
    ax_bkt.set_title("Per-Bucket Accuracy (25 Prompts Each) [MEASURED]", fontsize=9.2, fontweight="bold")
    ax_bkt.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_bkt.legend(loc="lower right", fontsize=7.8)

    fig.suptitle(
        "Hybrid AI Router — Held-Out 150-Prompt Diagnostic Audit [MEASURED]",
        fontsize=11.0,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, format="png", dpi=160)
    plt.close(fig)
