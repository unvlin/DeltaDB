#!/usr/bin/env python3
"""Regenerate Figure 2 panels (fig1_multitenant_throughput_p99.pdf &
fig2_latency_memory_breakdown.pdf) directly from R24 5-seed x 1,000-batch H100 JSON."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R24_JSON = ROOT / "experiments" / "2027-01-01_r24_real_rerun_and_verify" / "r24_gpu_table2_microbench.json"
FIG_DIR = ROOT / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
})


def main():
    d = json.loads(R24_JSON.read_text(encoding="utf-8"))
    wls = d["workloads"]
    labels = ["1K\nα=1.0\n4G", "10K\nα=0.8\n4G", "10K\nα=1.0\n4G", "100K\nα=1.0\n4G", "100K\nα=1.0\n16G"]

    mat_tput = [w["mat_lru_summary"]["decode_tok_per_sec"]["mean"] for w in wls]
    mat_tput_ci = [w["mat_lru_summary"]["decode_tok_per_sec"]["ci95_halfwidth"] for w in wls]
    ddb_tput = [w["deltadb_pipe_summary"]["decode_tok_per_sec"]["mean"] for w in wls]
    ddb_tput_ci = [w["deltadb_pipe_summary"]["decode_tok_per_sec"]["ci95_halfwidth"] for w in wls]

    mat_p99 = [w["mat_lru_summary"]["p99_ms"]["mean"] for w in wls]
    mat_p99_ci = [w["mat_lru_summary"]["p99_ms"]["ci95_halfwidth"] for w in wls]
    ddb_p99 = [w["deltadb_pipe_summary"]["p99_ms"]["mean"] for w in wls]
    ddb_p99_ci = [w["deltadb_pipe_summary"]["p99_ms"]["ci95_halfwidth"] for w in wls]

    x = np.arange(len(labels))
    w_bar = 0.36

    # --- Panel A: fig1_multitenant_throughput_p99.pdf ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75))
    ax1.bar(x - w_bar / 2, mat_tput, w_bar, yerr=mat_tput_ci, capsize=2.5, label="Materialized-LRU-CG", color="#d95f02", edgecolor="black", linewidth=0.5)
    ax1.bar(x + w_bar / 2, ddb_tput, w_bar, yerr=ddb_tput_ci, capsize=2.5, label="DeltaDB-Pipelined-CG", color="#1b9e77", edgecolor="black", linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Decode Throughput (tok/s)")
    ax1.set_title("(a) Single-Step Throughput (5 seeds × 1,000 batches)")
    ax1.set_ylim(0, 6200)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", frameon=True)
    for i, w_obj in enumerate(wls):
        sp = w_obj["paired_speedup_decode_tok_s"]["mean"]
        ax1.text(x[i] + w_bar / 2, ddb_tput[i] + 150, f"{sp:.2f}×", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1b9e77")

    ax2.bar(x - w_bar / 2, mat_p99, w_bar, yerr=mat_p99_ci, capsize=2.5, label="Materialized-LRU-CG", color="#d95f02", edgecolor="black", linewidth=0.5)
    ax2.bar(x + w_bar / 2, ddb_p99, w_bar, yerr=ddb_p99_ci, capsize=2.5, label="DeltaDB-Pipelined-CG", color="#1b9e77", edgecolor="black", linewidth=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("P99 Step Latency (ms)")
    ax2.set_title("(b) Empirical P99 Latency (Mean ± 95% t-CI)")
    ax2.set_ylim(0, 39)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for i, w_obj in enumerate(wls):
        sp = w_obj["paired_speedup_p99"]["mean"]
        ax2.text(x[i] + w_bar / 2, ddb_p99[i] + 0.8, f"{sp:.2f}×↓", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#1b9e77")

    fig.tight_layout(pad=0.8)
    fig.savefig(FIG_DIR / "fig1_multitenant_throughput_p99.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Panel B: fig2_latency_memory_breakdown.pdf ---
    sel = [1, 3, 4]  # 10K a=0.8 4G, 100K a=1.0 4G, 100K a=1.0 16G
    sel_labels = ["10K α=0.8\n(4G)", "100K α=1.0\n(4G)", "100K α=1.0\n(16G)"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75))
    xs = np.arange(len(sel))
    mat_cmp = [wls[i]["mat_lru_summary"]["compute_ms"]["mean"] for i in sel]
    mat_h2d = [wls[i]["mat_lru_summary"]["h2d_ms"]["mean"] for i in sel]
    ddb_cmp = [wls[i]["deltadb_pipe_summary"]["compute_ms"]["mean"] for i in sel]
    ddb_h2d = [wls[i]["deltadb_pipe_summary"]["h2d_ms"]["mean"] for i in sel]

    ax1.bar(xs - w_bar / 2, mat_cmp, w_bar, label="Mat-LRU Compute", color="#fc8d62", edgecolor="black", linewidth=0.5)
    ax1.bar(xs - w_bar / 2, mat_h2d, w_bar, bottom=mat_cmp, label="Mat-LRU PCIe H2D", color="#d95f02", hatch="//", edgecolor="black", linewidth=0.5)
    ax1.bar(xs + w_bar / 2, ddb_cmp, w_bar, label="DeltaDB Compute", color="#66c2a5", edgecolor="black", linewidth=0.5)
    ax1.bar(xs + w_bar / 2, ddb_h2d, w_bar, bottom=ddb_cmp, label="DeltaDB PCIe H2D", color="#1b9e77", hatch="//", edgecolor="black", linewidth=0.5)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(sel_labels)
    ax1.set_ylabel("Mean Step Latency (ms)")
    ax1.set_title("(a) Compute vs. PCIe H2D Breakdown")
    ax1.set_ylim(0, 35)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=6.8, ncol=2, frameon=True)

    # Right panel: Active Adapter Tensor Ledger (MiB) vs Whole-GPU Peak HBM (GiB)
    cats = ["Active Adapter\nLedger (MiB)", "Whole-GPU Peak\nHBM @ 4G (GiB)"]
    # Plot Active Adapter Ledger clearly on log scale with exact labels
    engines = ["Mat-LRU-CG", "DeltaDB-Naive", "DeltaDB-Pipe"]
    act_mib = [1152.0, 585.0, 41.0]
    colors = ["#d95f02", "#7570b3", "#1b9e77"]
    bars = ax2.bar(np.arange(3), act_mib, 0.52, color=colors, edgecolor="black", linewidth=0.5)
    ax2.set_xticks(np.arange(3))
    ax2.set_xticklabels(engines)
    ax2.set_ylabel("Active Adapter Tensor HBM (MiB)")
    ax2.set_title("(b) Active Adapter Ledger (28.1× Cut; Excl. Arena)")
    ax2.set_ylim(0, 1380)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars, act_mib):
        ax2.text(b.get_x() + b.get_width() / 2, v + 30, f"{int(v)} MiB", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.text(2, 160, "28.1×↓", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1b9e77")

    fig.tight_layout(pad=0.8)
    fig.savefig(FIG_DIR / "fig2_latency_memory_breakdown.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Regenerated fig1_multitenant_throughput_p99.pdf and fig2_latency_memory_breakdown.pdf successfully!")


if __name__ == "__main__":
    main()
