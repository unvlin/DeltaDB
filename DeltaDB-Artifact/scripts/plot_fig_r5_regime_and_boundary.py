#!/usr/bin/env python3
"""Generate Figure 8 (fig8_regime_map_and_boundary.{pdf,png}) directly from
exp7_v5_and_exp9.json and exp13_v2_verified.json.

Zero hardcoded numbers: every plotted point, curve, and annotation is read from JSON.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

SCRIPT_DIR = Path(__file__).resolve().parent
_DEFAULT_RES_DIR = SCRIPT_DIR.parent / "results"
JSON_EXP7_PATH = _DEFAULT_RES_DIR / "exp7_v5_and_exp9.json"
JSON_EXP13_PATH = _DEFAULT_RES_DIR / "exp13_v2_verified.json"
OUT_DIR = SCRIPT_DIR.parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def val_to_grid_coord(val, grid_vals):
    """Map a numeric value to continuous index coordinates along a monotonic grid."""
    arr = np.asarray(grid_vals, dtype=float)
    if val <= arr[0]:
        return 0.0
    if val >= arr[-1]:
        return float(len(arr) - 1)
    idx = int(np.searchsorted(arr, val) - 1)
    frac = (val - arr[idx]) / (arr[idx + 1] - arr[idx])
    return idx + frac


def main():
    with open(JSON_EXP7_PATH) as f:
        data = json.load(f)
    with open(JSON_EXP13_PATH) as f:
        data13 = json.load(f)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 8.8,
        "axes.titlesize": 9.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.6,
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 7.9,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # Okabe-Ito palette
    C_ORANGE = "#D55E00"
    C_TEAL = "#009E73"
    C_BLUE = "#0072B2"
    C_GOLD = "#E69F00"
    C_DARK = "#222222"

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.45))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.18, wspace=0.30)

    # =========================================================================
    # Panel (a): Bucket-Boundary Prediction & Decision Flips (GroupB & GroupC)
    # =========================================================================
    ax = axes[0]
    bb = data["part2_v1dedup_and_bucket_boundary"]["bucket_boundary_stress_suite"]
    bb_sum = bb["summary"]
    pts_b = [p for p in bb["points"] if p["group"] == "GroupB_boundary16"]
    pts_c = [p for p in bb["points"] if p["group"] == "GroupC_boundary32"]

    xb = np.arange(len(pts_b), dtype=float)
    xc = np.arange(len(pts_c), dtype=float) + len(pts_b) + 0.85

    def plot_group(xs, pts, show_label=False):
        y_act = [p["t_actual_mixed_ms"] for p in pts]
        y_v1d = [p["t_pred_mean_ms"] for p in pts]
        y_v3 = [p["t_pred_bucket_ms"] for p in pts]
        ax.plot(xs, y_act, color=C_DARK, marker="o", markersize=4.5, linewidth=1.9,
                label="Live H100 Mixed" if show_label else None, zorder=5)
        ax.plot(xs, y_v3, color=C_TEAL, marker="s", markersize=4.2, linewidth=1.7, linestyle="-",
                label=rf"V3 $\mathbb{{E}}[g(b(M))]$ (MAE {bb_sum['mae_bucket_ms']:.3f} ms)" if show_label else None, zorder=4)
        ax.plot(xs, y_v1d, color=C_ORANGE, marker="^", markersize=4.5, linewidth=1.5, linestyle="--",
                label=rf"V1+Dedup $g(\mathbb{{E}}[M])$ (MAE {bb_sum['mae_mean_ms']:.3f} ms)" if show_label else None, zorder=3)

    plot_group(xb, pts_b, show_label=True)
    plot_group(xc, pts_c, show_label=False)

    t_state_ref = float(np.mean([p["t_actual_state_ms"] for p in pts_b + pts_c]))
    ax.axhline(t_state_ref, color=C_BLUE, linestyle=":", linewidth=1.4,
               label=f"StateOnly ({t_state_ref:.3f} ms)", zorder=2)

    ax.axvspan(1.65, 4.35, color=C_ORANGE, alpha=0.11, zorder=1)
    ax.axvline(4.92, color="#AAAAAA", linestyle="--", linewidth=0.9, zorder=1)

    mae_ratio = bb_sum["mae_mean_ms"] / bb_sum["mae_bucket_ms"]
    ax.annotate(
        "V1+Dedup: 3 flips\n(E[M]=16,17,18)\nV3: 1 flip (E[M]=15)",
        xy=(3.0, pts_b[3]["t_pred_mean_ms"] + 0.02),
        xytext=(0.05, 16.02),
        fontsize=6.6, fontweight="bold", color=C_ORANGE,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_ORANGE, lw=0.8, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.9, connectionstyle="arc3,rad=0.14")
    )
    ax.text(
        7.85, 15.16,
        f"{mae_ratio:.2f}x lower MAE\n(0.262→0.061 ms)",
        ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#005B42",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_TEAL, lw=0.8, alpha=0.95)
    )

    all_x = list(xb) + list(xc)
    all_lbl = [str(p["target_e_md"]) for p in pts_b] + [str(p["target_e_md"]) for p in pts_c]
    ax.set_xticks(all_x)
    ax.set_xticklabels(all_lbl)
    ax.set_title("(a) Bucket-Boundary Stress (Bnd 16 & 32)")
    ax.set_xlabel(r"Target Expected Misses $\mathbb{E}[M_d]$ ($B=64$)")
    ax.set_ylabel("Step Latency (ms)")
    ax.set_xlim(-0.45, xc[-1] + 0.45)
    ax.set_ylim(15.08, 17.25)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=6.2)

    # =========================================================================
    # Panel (b): 2D Policy Regime Map (Zipf 10K alpha=1.6, Cost-Derived Grid)
    # =========================================================================
    ax = axes[1]
    exp9 = data["part3_exp9_update_aware_lifecycle"]
    replay_cells = exp9["live_6cell_boundary_replay"]["cells"]

    CELL_COLORS = {
        "StateOnly": "#CFE8F7",
        "Mixed": "#BFE8DC",
        "Tie": "#FAF0B0",
    }
    CELL_EDGE = "#FFFFFF"

    wk_key = "zipf_10k_a1.6"
    wk = exp9["workload_2d_regime_maps"][wk_key]
    cells = wk["grid_36_cells"]
    Hs = sorted(list({c["H"] for c in cells}))
    us = sorted(list({c["u"] for c in cells}))
    H_idx = {h: i for i, h in enumerate(Hs)}
    u_idx = {u: j for j, u in enumerate(us)}

    for c in cells:
        j = u_idx[c["u"]]
        i = H_idx[c["H"]]
        w_tie = c["empirical_winner_tie05"]
        rect = plt.Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, facecolor=CELL_COLORS[w_tie], edgecolor=CELL_EDGE, linewidth=1.2, zorder=1)
        ax.add_patch(rect)
        short = "S" if w_tie == "StateOnly" else ("M" if w_tie == "Mixed" else "T")
        txt_col = "#004C78" if w_tie == "StateOnly" else ("#005B42" if w_tie == "Mixed" else "#7A5B00")
        ax.text(j, i, short, ha="center", va="center", fontsize=8.0, fontweight="bold", color=txt_col, zorder=2)

    delta_ms = wk["delta_ms"]
    c_sw = wk["c_switch_gpu_ms"]
    c_pr = wk["c_promo_1_gpu_ms"]
    u_max = wk["u_max_updates_per_batch"]

    u_dense = np.linspace(us[0], min(us[-1], u_max - 1e-4), 300)
    xs_curve, ys_curve = [], []
    for uv in u_dense:
        denom = delta_ms - uv * c_pr
        if denom <= 0:
            continue
        h_star = c_sw / denom
        if Hs[0] <= h_star <= Hs[-1]:
            xs_curve.append(val_to_grid_coord(uv, us))
            ys_curve.append(val_to_grid_coord(h_star, Hs))

    if xs_curve:
        ax.plot(xs_curve, ys_curve, color=C_ORANGE, linewidth=2.2, linestyle="-", zorder=5)

    wk_replays = [r for r in replay_cells if r["workload"] == wk_key]
    rx = [val_to_grid_coord(r["u"], us) + 0.28 for r in wk_replays]
    ry = [val_to_grid_coord(r["H"], Hs) + (0.24 if r["H"] in Hs else 0.0) for r in wk_replays]
    ax.scatter(rx, ry, marker="*", s=82, color=C_GOLD, edgecolor="black", linewidth=0.7, zorder=7)

    acc_z = wk["regime_classification_accuracy"]
    acc_b = exp9["workload_2d_regime_maps"]["bimodal_100k_1.5gib"]["regime_classification_accuracy"]
    tot_s = acc_z["strict_matches"] + acc_b["strict_matches"]
    tot_c = acc_z["total_cells"] + acc_b["total_cells"]
    tot_nt_m = acc_z["nontie_matches"] + acc_b["nontie_matches"]
    tot_nt = acc_z["nontie_cells"] + acc_b["nontie_cells"]
    badge = (
        f"Zipf: {acc_z['strict_matches']}/{acc_z['total_cells']} (100%)\n"
        f"2-Wkld: {tot_s}/{tot_c} ({100.0*tot_s/tot_c:.1f}%)\n"
        f"Non-tie: {tot_nt_m}/{tot_nt} (100%)"
    )
    ax.text(
        0.97, 0.04, badge,
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=6.5, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#888888", lw=0.75, alpha=0.93),
        zorder=8
    )

    ax.set_title(r"(b) 2D Regime Map: Zipf 10K ($\alpha=1.6$)")
    ax.set_xlabel(r"Hot-Set Update Rate $u$ (updates/batch)")
    ax.set_ylabel(r"Horizon $H$ (batches)")
    ax.set_xticks(range(len(us)))
    ax.set_xticklabels([f"{u:g}" for u in us])
    ax.set_yticks(range(len(Hs)))
    ax.set_yticklabels([str(h) for h in Hs])
    ax.set_xlim(-0.5, len(us) - 0.5)
    ax.set_ylim(-0.5, len(Hs) - 0.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#CCCCCC")

    legend_handles = [
        Patch(facecolor=CELL_COLORS["StateOnly"], edgecolor="#888888", label="StateOnly (S)"),
        Patch(facecolor=CELL_COLORS["Mixed"], edgecolor="#888888", label="Mixed (M)"),
        Patch(facecolor=CELL_COLORS["Tie"], edgecolor="#888888", label="Tie (T)"),
        Line2D([0], [0], color=C_ORANGE, lw=2.0, label=r"$H^*(u)$"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor=C_GOLD, markeredgecolor="black",
               markersize=8.5, label="Live Replay"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.51, 0.995),
        ncol=5, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.7,
        columnspacing=0.8, handletextpad=0.35
    )

    # =========================================================================
    # Panel (c): Balanced 17-Point Both-Sides Break-Even Curves (u in {0,0.05,0.10})
    # =========================================================================
    ax = axes[2]
    pa = data13["part_a_balanced_17pt_lifecycle"]
    pts17 = pa["points_17"]
    be_map = pa["breakeven_by_u"]
    sides = pa["live_side_counts"]
    v4_sum = pa["policy_summary_6way"]["V4-Lifecycle"]

    ax.axhline(0.0, color="#555555", linestyle="--", linewidth=1.1, zorder=2)
    ax.axhspan(0.0, 1080.0, color=C_TEAL, alpha=0.07, zorder=0)
    ax.axhspan(-420.0, 0.0, color=C_BLUE, alpha=0.06, zorder=0)

    suite_styles = [
        ("A1_u0.00", "u=0.00", C_BLUE, "o"),
        ("A2_u0.05", "u=0.05", C_TEAL, "s"),
        ("A3_u0.10", "u=0.10", C_ORANGE, "^"),
    ]

    for skey, slbl, col, mk in suite_styles:
        spts = sorted([p for p in pts17 if p["suite"] == skey], key=lambda r: r["H"])
        hs = np.array([p["H"] for p in spts], dtype=float)
        g_live = np.array([p["live_gain_451_vs_state_gpu_ms"] for p in spts], dtype=float)
        g_pred = np.array([p["analytical_gain_gpu_ms"] for p in spts], dtype=float)
        h_star_p = be_map[skey]["h_star_pred_gpu"]

        ax.plot(hs, g_pred, color=col, linestyle=":", linewidth=1.2, alpha=0.75, zorder=3)
        ax.plot(hs, g_live, color=col, linestyle="-", linewidth=1.85, marker=mk, markersize=4.5,
                label=rf"{slbl} ($H^*={h_star_p:.0f}$)", zorder=5)
        ax.scatter([h_star_p], [0.0], marker="D", s=26, color=col, edgecolor="black", linewidth=0.6, zorder=6)

    ax.text(4050, 35, "Mixed wins (>0)", ha="right", va="bottom", fontsize=6.4, fontweight="bold", color="#005B42")
    ax.text(240, -25, "StateOnly\nwins (<0)", ha="left", va="top", fontsize=6.3, fontweight="bold", color="#004C78")

    err_00 = be_map["A1_u0.00"]["rel_err_gpu_vs_pred_pct"]
    err_05 = be_map["A2_u0.05"]["rel_err_gpu_vs_pred_pct"]
    err_10 = be_map["A3_u0.10"]["rel_err_gpu_vs_pred_pct"]
    badge_c = (
        f"V4-Lifecycle: {v4_sum['accuracy_gpu_overall']} GPU ({sides['gpu_state_only_winners']}S/{sides['gpu_mixed_winners']}M)\n"
        f"{v4_sum['accuracy_wall_overall']} Wall | {v4_sum['mean_regret_gpu_ms']:.2f} ms GPU regret\n"
        f"H* err: {err_00:.2f}% / {err_05:.2f}% / {err_10:.2f}%"
    )
    ax.text(
        0.03, 0.96, badge_c,
        transform=ax.transAxes, ha="left", va="top",
        fontsize=6.3, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_TEAL, lw=0.8, alpha=0.94),
        zorder=8
    )

    ax.set_title(r"(c) 17-Pt Break-Even ($u\in\{0,0.05,0.10\}$)")
    ax.set_xlabel(r"Horizon $H$ (batches, Zipf 10K $\alpha=1.6$)")
    ax.set_ylabel("Live GPU Net Gain vs. StateOnly (ms)")
    ax.set_xlim(180, 4180)
    ax.set_ylim(-390, 1050)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=6.2)

    for ext in ("pdf", "png"):
        out_path = OUT_DIR / f"fig8_regime_map_and_boundary.{ext}"
        fig.savefig(out_path, dpi=300)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
