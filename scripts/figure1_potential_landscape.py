"""
Figure 1 (manuscript Figure 1) — Three-panel potential landscape.

  a) 1-D Income potential (Netherlands)
  b) 2-D Income × Health potential (Poland)
  c) Trappedness vs AROPE deprivation scatterplot (all countries)

Inputs (relative to NHB-pipeline/):
  data/matrices_income/NL_dim0_interval1.npy
  data/matrices_income/NL_income_std.npy           (uncertainty band)
  data/matrices_edu_income/NL_binned_transition_matrix.npy
  data/mappings/global_statespace_mapping.json     (PE040 mapping)
  data/matrices_health_income_during/PL_binned_data_averaged_transition_matrix.npy
  data/mappings/combined_mapping.json
  data/csv/arope.csv                               (bundled AROPE rates)
  data/csv/mfpt_trappedness.csv                    (computed by compute_derived_data.py)

Output:
  output/figure1_potential_landscape.pdf
  output/figure1_potential_landscape.png
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.colors as mcolors
from scipy.ndimage import gaussian_filter
from scipy.interpolate import griddata, CubicSpline
from scipy.signal import argrelextrema

# Add parent so we can import utils
sys.path.insert(0, os.path.dirname(__file__))
from utils import (compute_1d_potential, edu_pot, health_pot,
                   adjust_transition_matrix)


# ── AROPE data: fetch from Eurostat and cache ────────────────────────────────
#
# To refresh the bundled arope.csv from the Eurostat API, uncomment the
# following block and run this script.  It will overwrite data/csv/arope.csv
# with the latest values.  Once saved, the live fetch is no longer needed.
#
# import requests
#
# def fetch_arope_eurostat(year=2019):
#     """Fetch AROPE (% of total population) from Eurostat JSON API."""
#     url = (
#         "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
#         "ilc_peps01n"
#         f"?format=JSON&lang=en&unit=PC&age=TOTAL&sex=T&time={year}"
#     )
#     print(f"Fetching AROPE data for {year} from Eurostat...")
#     resp = requests.get(url, timeout=30)
#     resp.raise_for_status()
#     data = resp.json()
#
#     geo_index = data["dimension"]["geo"]["category"]["index"]
#     values = data["value"]
#     geo_pos = data["id"].index("geo")
#     n_dims = len(data["id"])
#
#     arope = {}
#     for geo_code, geo_idx in geo_index.items():
#         flat_idx = 0
#         stride = 1
#         for d in range(n_dims - 1, -1, -1):
#             dim_name = data["id"][d]
#             dim_size = len(data["dimension"][dim_name]["category"]["index"])
#             if d == geo_pos:
#                 flat_idx += geo_idx * stride
#             stride *= dim_size
#         str_idx = str(flat_idx)
#         if str_idx in values:
#             arope[geo_code] = values[str_idx]
#     return arope
#
# def refresh_arope_csv(csv_path, years=(2019, 2018, 2020)):
#     """Fetch AROPE from Eurostat and save as CSV."""
#     for year in years:
#         try:
#             arope_data = fetch_arope_eurostat(year)
#             if len(arope_data) > 10:
#                 rows = [{"country": k, "arope": v, "year": year}
#                         for k, v in arope_data.items()]
#                 pd.DataFrame(rows).to_csv(csv_path, index=False)
#                 print(f"  Saved {len(rows)} countries for {year} → {csv_path}")
#                 return
#         except Exception as e:
#             print(f"  Failed for {year}: {e}")
#     raise RuntimeError("Could not fetch AROPE from Eurostat for any year")
#
# # Uncomment the next line to regenerate arope.csv:
# # refresh_arope_csv(os.path.join(
# #     os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
# #     "data", "csv", "arope.csv"))
#

# ── Resolve paths relative to NHB-pipeline/ ─────────────────────────────────
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INCOME_MATRIX       = os.path.join(BASE, "data", "matrices_income",
                                   "NL_dim0_interval1.npy")
INCOME_STD_NPY      = os.path.join(BASE, "data", "matrices_income",
                                   "NL_income_std.npy")

EDU_INC_MATRIX      = os.path.join(BASE, "data", "matrices_edu_income",
                                   "NL_binned_transition_matrix.npy")
EDU_MAPPING         = os.path.join(BASE, "data", "mappings",
                                   "global_statespace_mapping.json")

HEALTH_INC_MATRIX   = os.path.join(BASE, "data",
                                   "matrices_health_income_during",
                                   "PL_binned_data_averaged_transition_matrix.npy")
HEALTH_MAPPING      = os.path.join(BASE, "data", "mappings",
                                   "combined_mapping.json")

AROPE_CSV           = os.path.join(BASE, "data", "csv", "arope.csv")
MFPT_CSV            = os.path.join(BASE, "data", "csv", "mfpt_trappedness.csv")

OUTPUT_DIR          = os.path.join(BASE, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

country_names = {
    "AT": "Austria", "BE": "Belgium", "BG": "Bulgaria", "CH": "Switzerland",
    "CY": "Cyprus", "CZ": "Czechia", "DK": "Denmark", "EE": "Estonia",
    "EL": "Greece", "ES": "Spain", "FI": "Finland", "FR": "France",
    "HR": "Croatia", "HU": "Hungary", "IE": "Ireland", "IT": "Italy",
    "LT": "Lithuania", "LU": "Luxembourg", "LV": "Latvia", "MT": "Malta",
    "NL": "Netherlands", "NO": "Norway", "PL": "Poland", "PT": "Portugal",
    "RO": "Romania", "RS": "Serbia", "SI": "Slovenia", "SK": "Slovakia",
}


# ── Build the trappedness dataframe ──────────────────────────────────────────

def build_trappedness_df():
    arope_df = pd.read_csv(AROPE_CSV)
    arope_data = dict(zip(arope_df["country"], arope_df["arope"]))
    arope_year = int(arope_df["year"].iloc[0])

    mfpt_df = pd.read_csv(MFPT_CSV)
    # The CSV may have column "mfpt_pre" (computed) or
    # "mean_escape_time_precovid" (from original MC simulation output).
    if "mfpt_pre" in mfpt_df.columns:
        mfpt_col = "mfpt_pre"
    elif "mean_escape_time_precovid" in mfpt_df.columns:
        mfpt_col = "mean_escape_time_precovid"
    else:
        raise ValueError(f"MFPT CSV has unexpected columns: {list(mfpt_df.columns)}")

    mfpt_data = dict(zip(mfpt_df["country"], mfpt_df[mfpt_col]))

    rows = []
    for code, mfpt_val in mfpt_data.items():
        arope_val = arope_data.get(code)
        if arope_val is not None and not np.isnan(mfpt_val):
            rows.append({
                "country": code,
                "name": country_names.get(code, code),
                "mfpt_pre": mfpt_val,
                "arope": arope_val,
            })
    df = pd.DataFrame(rows).sort_values("arope")
    return df, arope_year


# ── Main plotting function ───────────────────────────────────────────────────

def main():
    # Load matrices and compute potentials
    income_matrix = np.load(INCOME_MATRIX)
    edu_inc_matrix = np.load(EDU_INC_MATRIX)
    health_inc_matrix = np.load(HEALTH_INC_MATRIX)

    income_states, income_potential = compute_1d_potential(income_matrix)
    edu_x, edu_y, edu_potential = edu_pot(edu_inc_matrix, EDU_MAPPING,
                                          "NL_binned")
    health_x, health_y, health_potential = health_pot(health_inc_matrix,
                                                       HEALTH_MAPPING)
    income_std = np.load(INCOME_STD_NPY)

    df, arope_year = build_trappedness_df()

    # Highlight pairs for panel c
    highlight_pairs = [("IE", "PT"), ("LV", "EL"), ("CZ", "FI")]
    pair_colors = ["#d95f02", "#7570b3", "#1b9e77"]
    highlighted = {c for pair in highlight_pairs for c in pair}

    # ── Style ────────────────────────────────────────────────────────────────
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.4,
        "grid.color": "#cccccc",
    })

    TITLE_SIZE = 16
    LABEL_SIZE = 14
    TICK_SIZE = 12
    ANNOT_SIZE = 11
    PANEL_LABEL_SIZE = 18
    QUAD_SIZE = 9

    fig = plt.figure(figsize=(15, 4), dpi=600)
    gs = fig.add_gridspec(1, 4, wspace=0.12, width_ratios=[1, 1, 1, 0.05])
    axs = np.array([fig.add_subplot(gs[0, j]) for j in [0, 1, 2]])
    cbar_ax = fig.add_subplot(gs[0, 3])

    # ═══ PANEL a) — Income potential ═════════════════════════════════════════
    percentile_labels = np.arange(0, 101, 20)

    smoothed_income = gaussian_filter(income_potential, sigma=1.0)
    income_ticks = np.interp(percentile_labels, [0, 100],
                             [income_states[0], income_states[-1]])

    axs[0].plot(income_states, smoothed_income, color="black")
    if income_std is not None:
        axs[0].fill_between(income_states,
                            smoothed_income - income_std,
                            smoothed_income + income_std,
                            alpha=0.2, color="black")

    axs[0].text(0.05, 0.95, "a)", transform=axs[0].transAxes,
                fontsize=PANEL_LABEL_SIZE, fontweight="bold", va="top", ha="left")
    axs[0].set_title("Income", fontsize=TITLE_SIZE, pad=3)
    axs[0].grid(True, linestyle='--', alpha=0.7)
    y_min, y_max = axs[0].get_ylim()
    y_ticks = np.linspace(y_min, y_max, 6)
    axs[0].set_yticks(y_ticks)
    axs[0].set_yticklabels([f"{y:.1f}" for y in y_ticks], fontsize=TICK_SIZE)
    axs[0].set_ylabel("Potential", fontsize=LABEL_SIZE)
    axs[0].set_xticks(income_ticks)
    axs[0].set_xticklabels(percentile_labels, fontsize=TICK_SIZE)
    axs[0].set_xlabel("Income Percentile", fontsize=LABEL_SIZE)
    axs[0].grid(True, which='both', linestyle='--', alpha=0.4)
    axs[0].set_box_aspect(1)

    # ═══ PANEL b) — Income-Health potential ══════════════════════════════════
    def smooth_scattered_data(x, y, z, sigma=1.0, grid_size=100):
        xi = np.linspace(min(x), max(x), grid_size)
        yi = np.linspace(min(y), max(y), grid_size)
        xi_grid, yi_grid = np.meshgrid(xi, yi)
        zi_grid = griddata((x, y), z, (xi_grid, yi_grid), method='linear')
        zi_smooth = gaussian_filter(zi_grid, sigma=sigma)
        return xi_grid, yi_grid, zi_smooth

    health_xi, health_yi, health_zi = smooth_scattered_data(
        health_x, health_y, health_potential, sigma=1.0)
    health_ticks = np.interp(percentile_labels, [0, 100],
                             [min(health_x), max(health_x)])
    health_contour = axs[1].contourf(health_xi, health_yi, health_zi,
                                      cmap="viridis")
    axs[1].contour(health_xi, health_yi, health_zi, colors='black',
                   linewidths=0.5, alpha=0.5)

    axs[1].text(0.05, 0.95, "b)", transform=axs[1].transAxes,
                fontsize=PANEL_LABEL_SIZE, fontweight="bold", va="top",
                ha="left", color="white")
    axs[1].set_title("Income-Health", fontsize=TITLE_SIZE, pad=3)
    axs[1].grid(False)

    y_ticks_health = np.linspace(axs[1].get_ylim()[0], axs[1].get_ylim()[1], 5)
    health_tick_labels = np.linspace(1, 5, 5)
    axs[1].set_yticks(y_ticks_health)
    axs[1].set_yticklabels([f"{y:.0f}" for y in health_tick_labels],
                           fontsize=TICK_SIZE)
    axs[1].set_ylabel("Reported Health", fontsize=LABEL_SIZE)
    axs[1].yaxis.set_label_position("left")
    axs[1].yaxis.tick_left()

    axs[1].set_xticks(health_ticks)
    axs[1].set_xticklabels(percentile_labels, fontsize=TICK_SIZE)
    axs[1].set_xlabel("Income Percentile", fontsize=LABEL_SIZE)
    axs[1].grid(True, which='both', linestyle='--', alpha=0.4)
    axs[1].set_box_aspect(1)

    # ── Panel a) add-on: extrema markers + stylized pathway on panel b) ──
    smooth_y = smoothed_income
    order = 3
    local_min_idx = argrelextrema(smooth_y, np.less, order=order)[0]
    local_max_idx = argrelextrema(smooth_y, np.greater, order=order)[0]
    if len(local_min_idx) == 0 and len(local_max_idx) == 0:
        local_min_idx = np.array([np.argmin(smooth_y)])
        local_max_idx = np.array([np.argmax(smooth_y)])

    axs[0].scatter(income_states[local_min_idx], smooth_y[local_min_idx],
                   s=80, c="black", edgecolors="white", linewidth=1.2,
                   zorder=10, label="Stable equilibrium")
    axs[0].scatter(income_states[local_max_idx], smooth_y[local_max_idx],
                   s=80, c="white", edgecolors="black", linewidth=1.5,
                   zorder=10, label="Unstable equilibrium")
    axs[0].legend(fontsize=8, loc="lower right", framealpha=0.9,
                  edgecolor="#cccccc", handletextpad=0.4)

    # Stylized arrow on panel b)
    waypoints = np.array([[2, 1.1], [1.5, 3], [15, 3]])
    t = np.array([0, 0.5, 1])
    cs_x = CubicSpline(t, waypoints[:, 0], bc_type='natural')
    cs_y = CubicSpline(t, waypoints[:, 1], bc_type='natural')
    t_fine = np.linspace(0, 1, 300)
    sx, sy = cs_x(t_fine), cs_y(t_fine)

    axs[1].plot(sx, sy, color="white", lw=2, alpha=0.9, zorder=10,
                path_effects=[pe.withStroke(linewidth=3.5, foreground="black",
                                           alpha=0.35)])
    axs[1].annotate(
        "", xy=(sx[-1], sy[-1]), xytext=(sx[-10], sy[-10]),
        arrowprops=dict(arrowstyle="->,head_width=0.4,head_length=0.3",
                        color="white", lw=2,
                        path_effects=[pe.withStroke(linewidth=3.5,
                                                    foreground="black",
                                                    alpha=0.35)]),
        zorder=11)

    # ═══ PANEL c) — Trappedness vs Deprivation scatterplot ═══════════════════
    ax = axs[2]
    ax.set_box_aspect(1)

    x_trap = df["arope"].values
    y_trap = df["mfpt_pre"].values
    labels_trap = df["country"].values

    for i, code in enumerate(labels_trap):
        if code in highlighted:
            ax.scatter(x_trap[i], y_trap[i], s=100, c="white",
                       edgecolors="#333333", linewidth=1.5, zorder=6)
        else:
            ax.scatter(x_trap[i], y_trap[i], s=55, c="#a6bddb",
                       edgecolors="white", linewidth=0.6, zorder=5, alpha=0.8)

    nudge = {
        "NL": (-13, 6), "AT": (-13, -10), "SK": (-8, -10),
        "FR": (7, -8), "CH": (7, -8), "CY": (7, 4),
        "BE": (7, 4), "LU": (7, 4), "HU": (7, -8),
        "MT": (7, -8), "PT": (7, -8), "EE": (7, -8),
        "ES": (-8, -10), "LV": (7, -10), "IT": (7, 4),
        "LT": (7, 4), "IE": (-15, 4), "HR": (7, 4),
        "EL": (7, 4), "RO": (7, 4), "BG": (7, 4),
        "RS": (7, -8), "DK": (7, -8), "NO": (7, 4),
        "SI": (7, -8), "FI": (7, -8), "CZ": (7, 4),
        "PL": (7, 4),
    }
    for i, code in enumerate(labels_trap):
        dx, dy = nudge.get(code, (7, 4))
        weight = "bold" if code in highlighted else "normal"
        color = "#111111" if code in highlighted else "#555555"
        ax.annotate(
            code, (x_trap[i], y_trap[i]),
            textcoords="offset points", xytext=(dx, dy),
            fontsize=ANNOT_SIZE, fontweight=weight, color=color,
            path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
            zorder=7,
        )

    for idx, (c1, c2) in enumerate(highlight_pairs):
        rows_c1 = df[df["country"] == c1]
        rows_c2 = df[df["country"] == c2]
        if rows_c1.empty or rows_c2.empty:
            continue
        col = pair_colors[idx]
        for r in [rows_c1.iloc[0], rows_c2.iloc[0]]:
            ax.scatter(r["arope"], r["mfpt_pre"], s=120, c=col,
                       edgecolors="white", linewidth=1.2, zorder=8)

    ax.text(0.05, 0.95, "c)", transform=ax.transAxes,
            fontsize=PANEL_LABEL_SIZE, fontweight="bold", va="top", ha="left")
    ax.set_xlabel(f"AROPE Rate (%, {arope_year})", fontsize=LABEL_SIZE,
                  labelpad=8)
    ax.set_ylabel("Expected Escape Time (years)", fontsize=LABEL_SIZE,
                  labelpad=8)
    ax.set_title("Trappedness vs Deprivation", fontsize=TITLE_SIZE, pad=3)
    ax.tick_params(labelsize=TICK_SIZE)

    med_x, med_y = np.median(x_trap), np.median(y_trap)
    ax.axhline(med_y, color="#e8e8e8", lw=0.8, ls=":", zorder=1)
    ax.axvline(med_x, color="#e8e8e8", lw=0.8, ls=":", zorder=1)

    qkw = dict(fontsize=QUAD_SIZE, color="#777777", fontstyle="italic",
               ha="center")
    ax.text(med_x - (med_x - x_trap.min()) / 2,
            med_y + (y_trap.max() - med_y) - 0.5,
            "Low deprivation,\nhigh trappedness", **qkw, va="center")
    ax.text(med_x + (x_trap.max() - med_x),
            med_y - (med_y - y_trap.min()) / 2 - 1,
            "High deprivation,\nlow trappedness", **qkw, va="center")

    ax.set_xlim(x_trap.min() - 2, x_trap.max() + 5)
    ax.set_ylim(0.5, y_trap.max() + 0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ═══ Colorbar ════════════════════════════════════════════════════════════
    cbar = fig.colorbar(health_contour, cax=cbar_ax)
    cbar.set_label('Potential Value', fontsize=LABEL_SIZE)
    cbar.ax.tick_params(labelsize=TICK_SIZE)

    fig.savefig(os.path.join(OUTPUT_DIR, "figure1_potential_landscape.pdf"),
                dpi=600, bbox_inches="tight")
    fig.savefig(os.path.join(OUTPUT_DIR, "figure1_potential_landscape.png"),
                dpi=600, bbox_inches="tight")
    print("Saved figure1_potential_landscape.pdf/.png")


if __name__ == "__main__":
    main()
