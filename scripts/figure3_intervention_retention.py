"""
Figure 3 (manuscript Figure 3) — Intervention retention analysis.

  a) Dot plot: risk reduction (ΔR) for income-only, health-only, and
     combined interventions, ordered by superlinearity.
  b) Income intervention sweep stratified by health level.

Inputs (relative to NHB-pipeline/):
  data/matrices_health_income_pre/{CC}_binned_data_averaged_transition_matrix.npy
  data/mappings/combined_mapping.json

Output:
  output/figure3_intervention_retention.pdf
  output/figure3_intervention_retention.png
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(__file__))
from utils import adjust_transition_matrix, to_matrix_idx, retention_at_t

# ── Paths ────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MATRIX_DIR   = os.path.join(BASE, "data", "matrices_health_income_pre")
MAPPING_FILE = os.path.join(BASE, "data", "mappings", "combined_mapping.json")
OUTPUT_DIR   = os.path.join(BASE, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

T_MAX  = 10
T_EVAL = 5

# ── Style ────────────────────────────────────────────────────────────────────
CLR = {"income": "#2b6a99", "health": "#b05a3a", "combined": "#333333"}
HEALTH_PCT = {1: '0–20%', 2: '20–40%', 3: '40–60%'}

TITLE_FS  = 19
LABEL_FS  = 16
TICK_FS   = 13
LEGEND_FS = 12
PANEL_FS  = 21


def main():
    matplotlib.rcParams["font.family"] = "serif"
    matplotlib.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif",
                                          "serif"]

    # ── Load mapping ─────────────────────────────────────────────────────────
    with open(MAPPING_FILE) as f:
        raw_mapping = json.load(f)

    import ast
    mapping = {}
    for key, val in raw_mapping.items():
        inc, hlth = ast.literal_eval(key)
        mapping[(inc, hlth)] = val

    print(f"Mapping: {len(mapping)} states  |  "
          f"income bins 0–{max(k[0] for k in mapping)}  |  "
          f"health bins {min(k[1] for k in mapping)}"
          f"–{max(k[1] for k in mapping)}")

    # ── Key states & threshold ───────────────────────────────────────────────
    ORIGIN_INC  = 1
    ORIGIN_HLTH = 1

    BASELINE    = mapping[(ORIGIN_INC, ORIGIN_HLTH)]
    INCOME_ONLY = mapping[(5, ORIGIN_HLTH)]
    HEALTH_ONLY = mapping[(ORIGIN_INC, 2)]
    COMBINED    = mapping[(5, 2)]

    above_threshold_mapped = sorted(
        idx for (inc, hlth), idx in mapping.items()
        if inc >= 10 and hlth >= 3
    )

    print(f"Above-threshold states: {len(above_threshold_mapped)} / "
          f"{len(mapping)}")

    # ── Discover countries & load matrices ───────────────────────────────────
    country_files = sorted(
        f for f in os.listdir(MATRIX_DIR)
        if f.endswith("_binned_data_averaged_transition_matrix.npy")
    )
    countries = [f.split("_")[0] for f in country_files]
    print(f"Found {len(countries)} countries: {', '.join(countries)}")

    adj_matrices = {}
    for cc, fname in zip(countries, country_files):
        adj_matrices[cc] = adjust_transition_matrix(
            np.load(os.path.join(MATRIX_DIR, fname))
        )

    # ── Part 1: Fixed interventions ──────────────────────────────────────────
    rows_p1 = []
    for cc in countries:
        P = adj_matrices[cc]
        rb = retention_at_t(P, BASELINE,    above_threshold_mapped, T_EVAL)
        ri = retention_at_t(P, INCOME_ONLY, above_threshold_mapped, T_EVAL)
        rh = retention_at_t(P, HEALTH_ONLY, above_threshold_mapped, T_EVAL)
        rc = retention_at_t(P, COMBINED,    above_threshold_mapped, T_EVAL)

        dR_i = ri - rb
        dR_h = rh - rb
        dR_c = rc - rb
        superlin = dR_c - (dR_i + dR_h)

        rows_p1.append(dict(
            country=cc,
            retention_baseline=rb, retention_income=ri,
            retention_health=rh,   retention_combined=rc,
            dR_income=dR_i,        dR_health=dR_h,
            dR_combined=dR_c,      superlinearity=superlin,
        ))

    df = pd.DataFrame(rows_p1)

    # ── Part 2: Sweep income intervention by health level ────────────────────
    HEALTH_LEVELS = [1, 2, 3]
    INC_SWEEP = range(1, 16)

    sweep3 = {}
    baseline_arr = []

    for cc in countries:
        baseline_arr.append(
            retention_at_t(adj_matrices[cc], BASELINE,
                           above_threshold_mapped, T_EVAL)
        )

    for h in HEALTH_LEVELS:
        sweep3[h] = {}
        for s in INC_SWEEP:
            inc_bin = ORIGIN_INC + s
            m_val = mapping.get((inc_bin, h))
            vals = []
            for cc in countries:
                P = adj_matrices[cc]
                vals.append(
                    retention_at_t(P, m_val, above_threshold_mapped, T_EVAL)
                    if m_val else np.nan
                )
            sweep3[h][s] = vals

    # ── Plot ─────────────────────────────────────────────────────────────────
    # Drop PT (if present) as in original
    df_plot = df[df["country"] != "PT"].copy()

    fig = plt.figure(figsize=(12, 4), dpi=150)
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.22,
                           width_ratios=[1.3, 1])

    # ── Panel a: Dot plot ────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])

    df_sorted = df_plot.sort_values("superlinearity",
                                     ascending=False).reset_index(drop=True)
    x = np.arange(len(df_sorted))

    for i, row in df_sorted.iterrows():
        vals = [row["dR_income"], row["dR_health"], row["dR_combined"]]
        ax1.plot([i, i], [min(vals), max(vals)], color="#dddddd", lw=0.8,
                 zorder=1)

    ax1.scatter(x, df_sorted["dR_income"], color=CLR["income"], s=50,
                zorder=3, label=r"$\Delta R_{\mathrm{income}}$")
    ax1.scatter(x, df_sorted["dR_health"], color=CLR["health"], s=50,
                zorder=3, label=r"$\Delta R_{\mathrm{health}}$")
    ax1.scatter(x, df_sorted["dR_combined"], color=CLR["combined"], s=60,
                zorder=4, marker="D",
                label=r"$\Delta R_{\mathrm{combined}}$")

    for i, row in df_sorted.iterrows():
        additive = row["dR_income"] + row["dR_health"]
        ax1.plot(i, additive, marker="_", color="#aaaaaa", markersize=10,
                 markeredgewidth=1.5, zorder=2)
    ax1.plot([], [], marker="_", color="#aaaaaa", markersize=10,
             markeredgewidth=1.5, linestyle="None",
             label=r"$\Delta R_i + \Delta R_h$ (additive)")

    ax1.axhline(0, color="black", lw=0.6, ls=":", alpha=0.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(df_sorted["country"], fontsize=TICK_FS, rotation=45,
                        ha="right")
    ax1.set_ylabel(r"Five year risk reduction ", fontsize=LABEL_FS)
    ax1.tick_params(axis='y', labelsize=TICK_FS)
    ax1.legend(loc="upper right", fontsize=LEGEND_FS, frameon=True,
               facecolor='white', edgecolor="#cccccc", framealpha=0.9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", alpha=0.2, lw=0.5)
    ax1.set_title("Post-Intervention Poverty Return Risk",
                  fontsize=TITLE_FS, pad=12)
    ax1.text(0.02, 0.98, "a)", transform=ax1.transAxes,
             fontsize=PANEL_FS, fontweight='bold', va='top')

    # ── Panel b: Income sweep by health status ───────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])

    health_colors = [CLR["income"], CLR["combined"], CLR["health"]]
    x_pct = np.array(list(INC_SWEEP)) * 5

    for h, clr in zip(HEALTH_LEVELS, health_colors):
        means = np.array([np.nanmean(sweep3[h][s]) for s in INC_SWEEP])
        stds  = np.array([np.nanstd(sweep3[h][s])  for s in INC_SWEEP])
        ax2.plot(x_pct, means, "-o", color=clr, markersize=5, lw=1.8,
                 zorder=3, label=f"Health {HEALTH_PCT[h]}")
        ax2.fill_between(x_pct, means - stds, means + stds, color=clr,
                         alpha=0.12)

    ax2.set_xlabel("Income intervention size (percentile increase)",
                   fontsize=LABEL_FS)
    ax2.set_ylabel(f"Five year retention probability", fontsize=LABEL_FS)
    ax2.set_xlim(x_pct[0] - 1, x_pct[-1] + 1)
    ax2.set_xticks(x_pct)
    ax2.set_xticklabels([f"+{v}%" for v in x_pct], fontsize=TICK_FS)
    ax2.tick_params(axis='y', labelsize=TICK_FS)
    ax2.legend(loc="lower right", fontsize=LEGEND_FS, frameon=True,
               facecolor='white', edgecolor="#cccccc", framealpha=0.9,
               title_fontsize=LEGEND_FS)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", alpha=0.2, lw=0.5)
    ax2.set_title("Income Intervention by Health Level",
                  fontsize=TITLE_FS, pad=12)
    ax2.text(0.02, 0.98, "b)", transform=ax2.transAxes,
             fontsize=PANEL_FS, fontweight='bold', va='top')

    fig.savefig(os.path.join(OUTPUT_DIR,
                             "figure3_intervention_retention.png"),
                dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUTPUT_DIR,
                             "figure3_intervention_retention.pdf"),
                dpi=300, bbox_inches="tight")
    print("Saved figure3_intervention_retention.pdf/.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
