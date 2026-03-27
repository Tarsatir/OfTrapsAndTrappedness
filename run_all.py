#!/usr/bin/env python3
"""
Reproduce all paper figures.

Usage:
    python run_all.py                    # compute derived data + all figures
    python run_all.py --figure 1         # generate only figure 1
    python run_all.py --figure 2
    python run_all.py --figure 3
    python run_all.py --skip-compute     # skip derived-data step, plot only
    python run_all.py --compute-only     # regenerate CSVs without plotting
"""

import argparse
import importlib
import sys
import os

# Ensure scripts/ is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "scripts"))

FIGURES = {
    1: "scripts.figure1_potential_landscape",
    2: "scripts.figure2_covid_overlay_maps",
    3: "scripts.figure3_intervention_retention",
}


def run_compute():
    print(f"\n{'='*60}")
    print("  Computing derived data from transition matrices")
    print(f"{'='*60}\n")
    mod = importlib.import_module("scripts.compute_derived_data")
    mod.main()


def run_figure(figure_num):
    module_name = FIGURES[figure_num]
    print(f"\n{'='*60}")
    print(f"  Figure {figure_num}: {module_name}")
    print(f"{'='*60}\n")
    mod = importlib.import_module(module_name)
    mod.main()


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce paper figures.")
    parser.add_argument("--figure", type=int, choices=[1, 2, 3],
                        help="Generate only this figure (default: all)")
    parser.add_argument("--skip-compute", action="store_true",
                        help="Skip derived-data computation (use existing CSVs)")
    parser.add_argument("--compute-only", action="store_true",
                        help="Only regenerate derived CSVs, do not plot")
    args = parser.parse_args()

    if not args.skip_compute:
        run_compute()

    if args.compute_only:
        return

    if args.figure:
        run_figure(args.figure)
    else:
        for num in sorted(FIGURES):
            run_figure(num)

    print(f"\nAll outputs written to: "
          f"{os.path.join(os.path.dirname(__file__), 'output')}/")


if __name__ == "__main__":
    main()
