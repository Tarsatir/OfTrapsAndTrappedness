# Replication Package — Inferring Poverty Landscapes

This repository reproduces all figures from the paper using pre-estimated
transition matrices. It does **not** include the underlying micro-data.

## Data Availability

The transition matrices used in this study were estimated from the
[EU-SILC](https://ec.europa.eu/eurostat/web/microdata/european-union-statistics-on-income-and-living-conditions)
longitudinal micro-data using
[Pomegranate](https://pomegranate.readthedocs.io/) (Schreiber, 2018).
EU-SILC micro-data are available to researchers under licence from Eurostat;
we are therefore unable to share anything at higher granularity than the
aggregated transition matrices provided here.

## Setup

```bash
pip install -r requirements.txt
```

> **Note:** Figure 2 requires [Cartopy](https://scitools.org.uk/cartopy/)
> which depends on system libraries (GEOS, PROJ). On macOS:
> `brew install geos proj` before `pip install cartopy`.

## Reproducing the Figures

```bash
# Full pipeline: compute derived data from matrices, then plot all figures
python run_all.py

# Or individually
python run_all.py --figure 1       # Potential landscape (3-panel)
python run_all.py --figure 2       # COVID overlay + European maps
python run_all.py --figure 3       # Intervention retention analysis

# Compute derived CSVs only (no plotting)
python run_all.py --compute-only

# Plot only (skip recomputation, use existing CSVs)
python run_all.py --skip-compute
```

The pipeline first regenerates three intermediate CSV files from the
transition matrices (`recovery_results.csv`, `normalized_mobility_comparison.csv`,
`mfpt_trappedness.csv`), then produces all figures.  Pre-computed versions
of these CSVs are included so that `--skip-compute` works out of the box.

> **Note:** The MFPT computation uses Monte Carlo simulation (50 000 runs)
> and is therefore stochastic.  Re-running `compute_derived_data.py` will
> produce values that differ slightly from the bundled CSV.  The bundled
> version matches the values reported in the paper.

Output files are written to `output/`.

## Repository Structure

```
NHB-pipeline/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── run_all.py                              # Master entry point
├── scripts/
│   ├── utils.py                            # Shared: potential, MFPT, retention
│   ├── compute_derived_data.py             # Regenerate CSVs from matrices
│   ├── fetch_arope.py                      # Refresh AROPE from Eurostat API
│   ├── figure1_potential_landscape.py      # Fig 1: income + health + scatter
│   ├── figure2_covid_overlay_maps.py       # Fig 2: COVID contours + maps
│   └── figure3_intervention_retention.py   # Fig 3: intervention analysis
├── data/
│   ├── matrices_income/                    # 1-D income transition matrices
│   │   ├── NL_dim0_interval1.npy
│   │   └── NL_income_std.npy              # Uncertainty band for Fig 1a
│   ├── matrices_edu_income/                # 2-D income × education matrices
│   ├── matrices_health_income_pre/         # 2-D income × health (2003–2019)
│   ├── matrices_health_income_during/      # 2-D income × health (2019–2024)
│   ├── mappings/
│   │   ├── combined_mapping.json
│   │   └── global_statespace_mapping.json
│   └── csv/
│       ├── arope.csv                       # AROPE rates (Eurostat, bundled)
│       ├── recovery_results.csv            # COVID recovery times (computed)
│       ├── normalized_mobility_comparison.csv  # Mobility changes (computed)
│       └── mfpt_trappedness.csv            # Escape times (computed)
└── output/                                 # Generated figures (PDF + PNG)
```

## Derived Data

Three CSV files are computed from the transition matrices by
`scripts/compute_derived_data.py` (called automatically by `run_all.py`):

| File | Algorithm | Input matrices |
|------|-----------|----------------|
| `recovery_results.csv` | Perturb steady state with COVID matrix (3 steps), iterate with pre-COVID matrix until KL divergence < 0.01 | `matrices_health_income_pre/` + `matrices_health_income_during/` |
| `normalized_mobility_comparison.csv` | Bidirectional MFPT between low- and high-income states; net mobility index = (up - down) / (up + down) | Same as above |
| `mfpt_trappedness.csv` | Monte Carlo simulation (50 000 runs) of escape time from state 1 with 90% confidence intervals | `matrices_health_income_pre/` |

AROPE rates are fetched from the Eurostat API and bundled in `arope.csv`.
To refresh: `python scripts/fetch_arope.py`.

## Figure Descriptions

### Figure 1 — Potential Landscape
Three-panel overview: **(a)** 1-D income potential for the Netherlands with
uncertainty band and equilibrium markers, **(b)** 2-D income × health
potential energy surface for Poland, **(c)** scatter plot of expected poverty
escape time (MFPT) vs AROPE deprivation rate across European countries.

### Figure 2 — COVID Impact
**(a–c)** Overlay of pre-COVID and during-COVID potential energy surfaces for
the Netherlands, Poland, and France, showing how basin geometry shifted.
**(d)** European map of expected recovery times from the COVID shock.
**(e)** European map of changes in net income mobility.

### Figure 3 — Intervention Retention
**(a)** Country-level dot plot comparing income-only, health-only, and
combined intervention effects on 5-year poverty return risk, ordered by
superlinearity. **(b)** Income intervention sweep showing retention
probability by starting health level.

## License

MIT — see [LICENSE](LICENSE).
