"""
Figure 2 (manuscript Figure 2) — Combined overlay PES (pre vs during COVID) + European maps.

  Row 1:  [NL overlay]  [PL overlay]  [FR overlay]
  Row 2:  [Recovery time map]  [Mobility change map]

Inputs (relative to NHB-pipeline/):
  data/matrices_health_income_pre/{CC}_binned_data_averaged_transition_matrix.npy
  data/matrices_health_income_during/{CC}_binned_data_averaged_transition_matrix.npy
  data/mappings/combined_mapping.json
  data/csv/recovery_results.csv
  data/csv/normalized_mobility_comparison.csv

Output:
  output/figure2_covid_overlay_maps.pdf
  output/figure2_covid_overlay_maps.png
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter
from scipy.interpolate import griddata
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd

sys.path.insert(0, os.path.dirname(__file__))
from utils import compute_2d_potential

# ── Paths ────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PRE_COVID_FOLDER   = os.path.join(BASE, "data", "matrices_health_income_pre")
DURING_COVID_FOLDER = os.path.join(BASE, "data", "matrices_health_income_during")
MAPPING_PATH       = os.path.join(BASE, "data", "mappings",
                                  "combined_mapping.json")
RECOVERY_CSV       = os.path.join(BASE, "data", "csv", "recovery_results.csv")
MOBILITY_CSV       = os.path.join(BASE, "data", "csv",
                                  "normalized_mobility_comparison.csv")
OUTPUT_DIR         = os.path.join(BASE, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

COUNTRY_CODES = ['NL', 'PL', 'FR']
COUNTRY_NAMES = {'NL': 'Netherlands', 'PL': 'Poland', 'FR': 'France'}

# ── Shared palette ───────────────────────────────────────────────────────────
FILL_PRE  = '#2b6a99'
FILL_DUR  = '#b05a3a'
LINE_PRE  = '#1a4e72'
LINE_DUR  = '#7a3520'

RECOVERY_CMAP = mcolors.LinearSegmentedColormap.from_list(
    'warm_seq', ['#fde8d0', '#e8a97a', '#b05a3a', '#6b2a14'], N=256)

MOBILITY_CMAP = mcolors.LinearSegmentedColormap.from_list(
    'blue_terra_div', ['#1a4e72', '#2b6a99', '#8cb8d4', '#f0ece8',
                       '#e8a97a', '#b05a3a', '#7a3520'], N=256)

TITLE_FS  = 18
LABEL_FS  = 15
TICK_FS   = 13
CLABEL_FS = 12
PANEL_FS  = 19
CBAR_FS   = 12
CBAR_LABEL_FS = 13

SOV_A3_CODES = {
    'SI': 'SVN', 'HU': 'HUN', 'LV': 'LVA', 'RS': 'SRB', 'EE': 'EST',
    'FR': 'FRA', 'HR': 'HRV', 'PL': 'POL', 'FI': 'FIN', 'LU': 'LUX',
    'DK': 'DNK', 'IT': 'ITA', 'EL': 'GRC', 'LT': 'LTU', 'NO': 'NOR',
    'CZ': 'CZE', 'IE': 'IRL', 'SK': 'SVK', 'BE': 'BEL', 'ES': 'ESP',
    'RO': 'ROU', 'AT': 'AUT', 'PT': 'PRT', 'CH': 'CHE', 'NL': 'NLD',
    'CY': 'CYP', 'BG': 'BGR', 'MT': 'MLT', 'DE': 'DEU', 'SE': 'SWE',
}

GEOJSON_URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
               "master/geojson/ne_10m_admin_0_countries.geojson")


# ── Helpers ──────────────────────────────────────────────────────────────────

def _gridify(x, y, z, resolution=80):
    x_scaled = x * (100 / x.max())
    xi = np.linspace(x_scaled.min(), x_scaled.max(), resolution)
    yi = np.linspace(y.min(), y.max(), resolution)
    Xi, Yi = np.meshgrid(xi, yi)
    Zi = griddata((x_scaled, y), z, (Xi, Yi), method='cubic')
    return Xi, Yi, Zi


def _select_max_divergence_levels(Zi_pre, Zi_dur, n_select, n_candidates=60):
    vmin = min(np.nanmin(Zi_pre), np.nanmin(Zi_dur))
    vmax = max(np.nanmax(Zi_pre), np.nanmax(Zi_dur))
    candidates = np.linspace(vmin, vmax, n_candidates)
    scores = np.array([
        np.nanmean((Zi_pre > lev) != (Zi_dur > lev))
        for lev in candidates
    ])
    ranked_idx = np.argsort(-scores)
    selected = []
    min_spacing = (vmax - vmin) / (n_select * 1.8)
    for idx in ranked_idx:
        lev = candidates[idx]
        if all(abs(lev - s) > min_spacing for s in selected):
            selected.append(lev)
        if len(selected) >= n_select:
            break
    return np.sort(selected)


def _load_europe():
    world = gpd.read_file(GEOJSON_URL)
    return world[world['ADM0_A3'].isin(list(SOV_A3_CODES.values()))]


# ── Main figure ──────────────────────────────────────────────────────────────

def plot_combined(num_contours=2, num_filled=1, sigma=1.2, fill_alpha=0.30):

    fig = plt.figure(figsize=(18, 13), dpi=150)

    outer = gridspec.GridSpec(2, 1, figure=fig,
                              height_ratios=[1, 1.3], hspace=0.02)

    gs_top = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=outer[0], wspace=0.06)

    gs_bot = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=outer[1],
        height_ratios=[1, 0.04], hspace=0.01, wspace=0.06)

    # ── Row 0: Overlay landscapes ────────────────────────────────────────────
    panel_idx = 0
    for i, cc in enumerate(COUNTRY_CODES):
        ax = fig.add_subplot(gs_top[0, i])

        pre_path = os.path.join(PRE_COVID_FOLDER,
            f"{cc}_binned_data_averaged_transition_matrix.npy")
        dur_path = os.path.join(DURING_COVID_FOLDER,
            f"{cc}_binned_data_averaged_transition_matrix.npy")

        x, y, pot_pre = compute_2d_potential(pre_path, MAPPING_PATH)
        _, _, pot_dur = compute_2d_potential(dur_path, MAPPING_PATH)

        Xi, Yi, Zi_pre = _gridify(x, y, pot_pre)
        _, _, Zi_dur = _gridify(x, y, pot_dur)
        Zi_pre_s = gaussian_filter(Zi_pre, sigma=sigma)
        Zi_dur_s = gaussian_filter(Zi_dur, sigma=sigma)

        levels = _select_max_divergence_levels(
            Zi_pre_s, Zi_dur_s, n_select=num_contours)

        fill_levels = levels[:num_filled]
        for lev in sorted(fill_levels, reverse=True):
            ax.contourf(Xi, Yi, Zi_pre_s,
                        levels=[np.nanmin(Zi_pre_s) - 1, lev],
                        colors=[FILL_PRE], alpha=fill_alpha)
            ax.contourf(Xi, Yi, Zi_dur_s,
                        levels=[np.nanmin(Zi_dur_s) - 1, lev],
                        colors=[FILL_DUR], alpha=fill_alpha)

        c_pre = ax.contour(Xi, Yi, Zi_pre_s, levels=levels,
                           colors=LINE_PRE, linewidths=2.0, linestyles='solid')
        ax.clabel(c_pre, inline=True, fontsize=CLABEL_FS, fmt='%.1f',
                  colors=LINE_PRE)

        c_dur = ax.contour(Xi, Yi, Zi_dur_s, levels=levels,
                           colors=LINE_DUR, linewidths=2.0, linestyles='dashed')
        ax.clabel(c_dur, inline=True, fontsize=CLABEL_FS, fmt='%.1f',
                  colors=LINE_DUR)

        ax.set_title(COUNTRY_NAMES[cc], fontsize=TITLE_FS, pad=12)

        ax.set_xlabel("Income Percentile", fontsize=LABEL_FS, labelpad=8)
        ax.xaxis.set_label_position('top')
        ax.xaxis.tick_top()
        ax.set_xticks(np.linspace(0, 100, 6))
        ax.tick_params(labelsize=TICK_FS)
        ax.tick_params(axis='x', top=True, bottom=False,
                       labeltop=True, labelbottom=False, pad=4)

        ax.grid(True, ls='--', alpha=0.2)
        ax.text(0.03, 0.97, f"{chr(97 + panel_idx)})",
                transform=ax.transAxes, fontsize=PANEL_FS,
                fontweight='bold', va='top')

        if i == 0:
            ax.set_ylabel("Self-Reported Health", fontsize=LABEL_FS)
        else:
            ax.set_ylabel("")
            ax.set_yticklabels([])

        ax.set_yticks([1, 2, 3, 4, 5])

        if i == 2:
            ax.legend(
                handles=[
                    Patch(facecolor=FILL_PRE, alpha=0.55,
                          edgecolor=LINE_PRE, linewidth=1.5,
                          label='Pre-COVID (2003–2019)'),
                    Patch(facecolor=FILL_DUR, alpha=0.55,
                          edgecolor=LINE_DUR, linewidth=1.5,
                          linestyle='--', label='During-COVID (2019–2024)'),
                ],
                loc='upper center', fontsize=11, frameon=True,
                facecolor='white', edgecolor='#cccccc', framealpha=0.9)

        panel_idx += 1

    # ── Row 1: Maps with horizontal colorbars below ──────────────────────────
    europe = _load_europe()

    # -- Recovery map --
    recovery_data = pd.read_csv(RECOVERY_CSV)
    recovery_data['SOV_A3'] = recovery_data['country'].map(SOV_A3_CODES)
    europe_recov = europe.merge(recovery_data[['SOV_A3', 'recovery_time']],
                                left_on='ADM0_A3', right_on='SOV_A3',
                                how='left')

    ax_rec = fig.add_subplot(gs_bot[0, 0], projection=ccrs.PlateCarree())
    ax_rec.set_extent([-10, 40, 35, 70], crs=ccrs.PlateCarree())
    europe_recov.plot(column='recovery_time', cmap=RECOVERY_CMAP,
                      legend=False, ax=ax_rec, transform=ccrs.PlateCarree(),
                      edgecolor='black', linewidth=0.6)
    ax_rec.coastlines(resolution='10m', linewidth=0.8, color='darkgray')
    ax_rec.add_feature(cfeature.BORDERS.with_scale('10m'),
                       linestyle='-', linewidth=0.8, edgecolor='darkgray')
    ax_rec.gridlines(draw_labels=False, linewidth=0.3, color='gray', alpha=0.4)
    ax_rec.text(0.03, 0.97, f"{chr(97 + panel_idx)})",
                transform=ax_rec.transAxes, fontsize=PANEL_FS,
                fontweight='bold', va='top', color='black')
    panel_idx += 1

    cax_rec = fig.add_subplot(gs_bot[1, 0])
    sm_rec = plt.cm.ScalarMappable(
        cmap=RECOVERY_CMAP,
        norm=mcolors.Normalize(
            vmin=europe_recov['recovery_time'].min(),
            vmax=europe_recov['recovery_time'].max()))
    sm_rec.set_array([])
    cb_rec = fig.colorbar(sm_rec, cax=cax_rec, orientation='horizontal')
    cb_rec.set_label('Recovery Time (years)', fontsize=CBAR_LABEL_FS)
    cb_rec.ax.tick_params(labelsize=CBAR_FS)
    cax_rec.text(0.5, -3.5, "Expected Recovery Time",
                 transform=cax_rec.transAxes, fontsize=TITLE_FS,
                 ha='center', va='top')

    # -- Mobility map --
    mobility_data = pd.read_csv(MOBILITY_CSV)
    mobility_col = 'difference_in_net_mobility_index'
    mobility_data['SOV_A3'] = mobility_data['country'].map(SOV_A3_CODES)
    europe_mob = europe.merge(mobility_data[['SOV_A3', mobility_col]],
                              left_on='ADM0_A3', right_on='SOV_A3',
                              how='left')

    vabs = europe_mob[mobility_col].abs().max()
    norm_mob = mcolors.TwoSlopeNorm(vmin=-vabs, vcenter=0, vmax=vabs)

    ax_mob = fig.add_subplot(gs_bot[0, 1], projection=ccrs.PlateCarree())
    ax_mob.set_extent([-10, 40, 35, 70], crs=ccrs.PlateCarree())
    europe_mob.plot(column=mobility_col, cmap=MOBILITY_CMAP, norm=norm_mob,
                    legend=False, ax=ax_mob, transform=ccrs.PlateCarree(),
                    edgecolor='black', linewidth=0.6)
    ax_mob.coastlines(resolution='10m', linewidth=0.8, color='darkgray')
    ax_mob.add_feature(cfeature.BORDERS.with_scale('10m'),
                       linestyle='-', linewidth=0.8, edgecolor='darkgray')
    ax_mob.gridlines(draw_labels=False, linewidth=0.3, color='gray', alpha=0.4)
    ax_mob.text(0.03, 0.97, f"{chr(97 + panel_idx)})",
                transform=ax_mob.transAxes, fontsize=PANEL_FS,
                fontweight='bold', va='top', color='black')

    cax_mob = fig.add_subplot(gs_bot[1, 1])
    sm_mob = plt.cm.ScalarMappable(cmap=MOBILITY_CMAP, norm=norm_mob)
    sm_mob.set_array([])
    cb_mob = fig.colorbar(sm_mob, cax=cax_mob, orientation='horizontal')
    cb_mob.set_label('Change in Net Mobility', fontsize=CBAR_LABEL_FS)
    cb_mob.ax.tick_params(labelsize=CBAR_FS)
    cax_mob.text(0.5, -3.5, "Change in Mobility Ratio",
                 transform=cax_mob.transAxes, fontsize=TITLE_FS,
                 ha='center', va='top')

    return fig


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
    })
    fig = plot_combined(num_contours=2, num_filled=1)
    fig.savefig(os.path.join(OUTPUT_DIR, "figure2_covid_overlay_maps.pdf"),
                dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUTPUT_DIR, "figure2_covid_overlay_maps.png"),
                dpi=300, bbox_inches="tight")
    print("Saved figure2_covid_overlay_maps.pdf/.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
