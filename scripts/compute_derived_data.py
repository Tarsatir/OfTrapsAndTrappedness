#!/usr/bin/env python3
"""
Compute all derived data files from the bundled transition matrices.

This script regenerates the intermediate CSV files that the figure scripts
consume.  It reads only from data/ and writes only to data/csv/.

Outputs:
  data/csv/recovery_results.csv          — COVID recovery times per country
  data/csv/normalized_mobility_comparison.csv — mobility ratio changes
  data/csv/mfpt_trappedness.csv          — MFPT escape times per country

Usage:
    python scripts/compute_derived_data.py           # all three
    python scripts/compute_derived_data.py --only recovery
    python scripts/compute_derived_data.py --only mobility
    python scripts/compute_derived_data.py --only mfpt
"""

import argparse
import json
import os
import numpy as np
import pandas as pd
from scipy.special import rel_entr

# ── Paths (relative to NHB-pipeline/) ────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PRE_COVID_DIR    = os.path.join(BASE, "data", "matrices_health_income_pre")
DURING_COVID_DIR = os.path.join(BASE, "data", "matrices_health_income_during")
CSV_DIR          = os.path.join(BASE, "data", "csv")
os.makedirs(CSV_DIR, exist_ok=True)


# ═════════════════════════════════════════════════════════════════════════════
# RECOVERY TIME COMPUTATION
# Algorithm: perturb steady state with COVID matrix (3 steps), then iterate
# with pre-COVID matrix until KL divergence drops below tolerance.
# ═════════════════════════════════════════════════════════════════════════════

def _normalize_matrix(matrix):
    row_sums = matrix.sum(axis=1)
    return matrix / row_sums[:, np.newaxis]


def _smooth_matrix(M, epsilon=1e-5):
    M_smooth = M + epsilon
    return _normalize_matrix(M_smooth)


def _power_iteration(matrix, max_iter=1000, tol=1e-10):
    n = matrix.shape[0]
    state = np.ones(n) / n
    for _ in range(max_iter):
        new_state = state @ matrix
        new_state = new_state / new_state.sum()
        if np.max(np.abs(new_state - state)) < tol:
            return new_state
        state = new_state
    return state


def _kl_divergence(p, q):
    p = p / np.sum(p)
    q = q / np.sum(q)
    return np.sum(rel_entr(p, q))


def _check_absorbing_states(M1, M2):
    absorbing1 = []
    absorbing2 = []
    for i in range(M1.shape[0]):
        if M1[i, i] > 0.99 and np.sum(M1[i, :]) - M1[i, i] < 0.01:
            absorbing1.append(i)
        if M2[i, i] > 0.99 and np.sum(M2[i, :]) - M2[i, i] < 0.01:
            absorbing2.append(i)
    return list(set(absorbing1) & set(absorbing2))


def _analyze_matrix_structure(M):
    absorbing_states = []
    for i in range(M.shape[0]):
        if M[i, i] > 0.99 and np.sum(M[i, :]) - M[i, i] < 0.01:
            absorbing_states.append(i)
    weak_connections = []
    for i in range(M.shape[0]):
        for j in range(M.shape[0]):
            if i != j and M[i, j] < 1e-6 and M[j, i] < 1e-6:
                weak_connections.append((i, j))
    return {"absorbing_states": absorbing_states,
            "weak_connections": weak_connections}


def _trim_matrix(matrix, target_size):
    if matrix.shape == target_size:
        return matrix
    elif matrix.shape[0] > target_size[0]:
        return matrix[:target_size[0], :target_size[1]]
    else:
        raise ValueError("Target size is larger than original matrix.")


def _compute_recovery_time(M, M_perturbed, error_tolerance=1e-2,
                           max_iterations=1000, smoothing_epsilon=1e-5):
    try:
        M = _smooth_matrix(M, smoothing_epsilon)
        M_perturbed = _smooth_matrix(M_perturbed, smoothing_epsilon)
        common_absorbing = _check_absorbing_states(M, M_perturbed)

        ss_original = _power_iteration(M)
        ss_perturbed = _power_iteration(M_perturbed)

        if np.allclose(ss_original, ss_perturbed, rtol=1e-6):
            return 0, {"identical_steady_states": True,
                       "common_absorbing": common_absorbing}

        structure_analysis = _analyze_matrix_structure(M)
        state = ss_original.copy()

        # Apply perturbation (3 steps with COVID matrix)
        for _ in range(3):
            state = state @ M_perturbed
            state = state / np.sum(state)

        initial_kl = _kl_divergence(state, ss_original)

        diagnostics = {
            "identical_steady_states": False,
            "initial_kl": float(initial_kl),
            "absorbing_states": structure_analysis["absorbing_states"],
            "common_absorbing": common_absorbing,
        }

        iterations = 0
        while (_kl_divergence(state, ss_original) > error_tolerance
               and iterations < max_iterations):
            old_state = state.copy()
            state = state @ M
            state = state / np.sum(state)
            if np.allclose(state, old_state, rtol=1e-10):
                return max_iterations, diagnostics
            iterations += 1

        return (iterations if iterations < max_iterations
                else max_iterations), diagnostics
    except Exception as e:
        return max_iterations, {"error": str(e)}


def compute_recovery_csv():
    """Generate data/csv/recovery_results.csv from pre/during-COVID matrices."""
    print("Computing recovery times...")
    pre_files = {f[:2]: f for f in os.listdir(PRE_COVID_DIR)
                 if f.endswith("_averaged_transition_matrix.npy")}
    dur_files = {f[:2]: f for f in os.listdir(DURING_COVID_DIR)
                 if f.endswith("_averaged_transition_matrix.npy")}
    common = sorted(set(pre_files) & set(dur_files))

    rows = []
    for cc in common:
        M = np.load(os.path.join(PRE_COVID_DIR, pre_files[cc]))
        M_p = np.load(os.path.join(DURING_COVID_DIR, dur_files[cc]))
        target = (min(M.shape[0], M_p.shape[0]),
                  min(M.shape[1], M_p.shape[1]))
        M = _trim_matrix(M, target)
        M_p = _trim_matrix(M_p, target)

        recovery_time, _ = _compute_recovery_time(
            M, M_p, error_tolerance=1e-2, max_iterations=1000,
            smoothing_epsilon=5e-4)
        rows.append({"country": cc, "recovery_time": recovery_time,
                     "max_iterations_reached": recovery_time == 1000})
        print(f"  {cc}: {recovery_time} iterations")

    out = os.path.join(CSV_DIR, "recovery_results.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"  → {out}  ({len(rows)} countries)")


# ═════════════════════════════════════════════════════════════════════════════
# MOBILITY COMPARISON
# Bidirectional MFPT between low and high states, pre vs during COVID.
# ═════════════════════════════════════════════════════════════════════════════

def _simulate_mean_first_passage_time(P, start_state, target_set,
                                      num_simulations=1000):
    """Monte Carlo fallback when the fundamental matrix is singular."""
    n = P.shape[0]
    total_steps = 0
    for _ in range(num_simulations):
        current_state = start_state
        steps = 0
        max_steps = 10000
        while current_state not in target_set and steps < max_steps:
            probs = P[current_state, :]
            current_state = np.random.choice(n, p=probs)
            steps += 1
        total_steps += min(steps, max_steps)
    return total_steps / num_simulations


def _compute_mfpt_single(P, start_state, target_states, epsilon=1e-2,
                         max_iterations=1000):
    """Mean first passage time from one state to a target set."""
    n = P.shape[0]
    if not np.allclose(P.sum(axis=1), 1.0):
        P = P / P.sum(axis=1)[:, np.newaxis]

    target_set = set(target_states)
    if start_state in target_set:
        return 0.0

    non_target = [i for i in range(n) if i not in target_set]

    P_noisy = P.copy()
    for i in non_target:
        if np.isclose(np.sum(P[i, :]), 1.0):
            P_noisy[i, :] = (1 - epsilon) * P[i, :] + epsilon / n
            P_noisy[i, :] = P_noisy[i, :] / np.sum(P_noisy[i, :])

    try:
        Q = P_noisy[np.ix_(non_target, non_target)]
        I = np.eye(len(non_target))
        N = np.linalg.inv(I - Q)
        start_idx = non_target.index(start_state)
        return np.sum(N[start_idx, :])
    except np.linalg.LinAlgError:
        return _simulate_mean_first_passage_time(
            P_noisy, start_state, target_set, max_iterations)


def _compute_bidirectional_mfpt(P, low_states, high_states, epsilon=1e-2,
                                max_iterations=1000, diagonal_factor=10.0):
    n = P.shape[0]
    P_adj = P.copy()
    for i in range(n):
        P_adj[i, i] = P_adj[i, i] / diagonal_factor
        P_adj[i, :] = P_adj[i, :] / np.sum(P_adj[i, :])

    up = [_compute_mfpt_single(P_adj, s, high_states, epsilon, max_iterations)
          for s in low_states if s not in high_states]
    down = [_compute_mfpt_single(P_adj, s, low_states, epsilon, max_iterations)
            for s in high_states if s not in low_states]

    return (np.mean(up) if up else np.nan,
            np.mean(down) if down else np.nan)


def _process_country_matrices(folder, max_low=10, min_high=45,
                              diagonal_factor=1.0):
    rows = []
    for fname in sorted(os.listdir(folder)):
        if not fname.endswith("_averaged_transition_matrix.npy"):
            continue
        cc = fname[:2]
        P = np.load(os.path.join(folder, fname))
        n = P.shape[0]
        low = list(range(0, min(max_low + 1, n)))
        high = list(range(min_high, n))
        if not low or not high:
            continue
        up, down = _compute_bidirectional_mfpt(
            P, low, high, diagonal_factor=diagonal_factor)
        net = (up - down) / (down + up) if not (np.isnan(up) or np.isnan(down)) else np.nan
        rows.append({"country": cc, "upward_mfpt": up,
                     "downward_mfpt": down, "net_mobility_index": net})
    return pd.DataFrame(rows)


def compute_mobility_csv():
    """Generate data/csv/normalized_mobility_comparison.csv."""
    print("Computing mobility comparison...")
    max_low, min_high, diagonal_factor = 10, 45, 1.0

    pre_df = _process_country_matrices(
        PRE_COVID_DIR, max_low, min_high, diagonal_factor)
    dur_df = _process_country_matrices(
        DURING_COVID_DIR, max_low, min_high, diagonal_factor)

    merged = pd.merge(
        pre_df[["country", "upward_mfpt", "downward_mfpt",
                "net_mobility_index"]],
        dur_df[["country", "upward_mfpt", "downward_mfpt",
                "net_mobility_index"]],
        on="country", suffixes=("_precovid", "_duringcovid"))
    merged["difference_in_net_mobility_index"] = (
        merged["net_mobility_index_duringcovid"]
        - merged["net_mobility_index_precovid"])

    out = os.path.join(CSV_DIR, "normalized_mobility_comparison.csv")
    merged.to_csv(out, index=False)
    print(f"  → {out}  ({len(merged)} countries)")


# ═════════════════════════════════════════════════════════════════════════════
# MFPT TRAPPEDNESS (for Figure 1c scatter)
# Monte Carlo simulation of escape time from state 1 using the 2-D
# health × income transition matrices.  This matches the procedure in
# 11 Pretty_Plots.ipynb → compare_escape_times(start_states=[1]).
# ═════════════════════════════════════════════════════════════════════════════

def _simulate_escape_time_with_ci(P, start_states, num_simulations=50000,
                                  ci_level=0.9):
    """Monte Carlo escape-time estimation with confidence intervals."""
    n = P.shape[0]
    start_set = set(start_states)
    target_set = set(range(n)) - start_set
    all_steps = np.zeros(num_simulations)
    max_steps = 10000

    for i in range(num_simulations):
        current_state = np.random.choice(start_states)
        steps = 0
        while current_state not in target_set and steps < max_steps:
            probs = P[current_state, :]
            probs = probs / np.sum(probs)
            current_state = np.random.choice(n, p=probs)
            steps += 1
        all_steps[i] = min(steps, max_steps)

    valid_steps = all_steps[all_steps < max_steps]
    use_steps = valid_steps if len(valid_steps) >= 0.95 * num_simulations else all_steps

    mean_time = np.mean(use_steps)
    alpha = 1 - ci_level
    ci_lower = np.percentile(use_steps, alpha / 2 * 100)
    ci_upper = np.percentile(use_steps, (1 - alpha / 2) * 100)
    cv = np.std(use_steps) / mean_time if mean_time > 0 else 0
    return mean_time, ci_lower, ci_upper, cv


def compute_mfpt_csv():
    """
    Generate data/csv/mfpt_trappedness.csv — escape times per country.

    Uses Monte Carlo simulation (50 000 runs) of escape from state 1 on
    the pre-COVID health × income transition matrices.  This reproduces
    the procedure that generated escape_times_comparison_state1_ci90.csv.

    Note: results are stochastic and will differ slightly from the bundled
    CSV on each run.
    """
    print("Computing MFPT trappedness values (MC simulation, start_state=1)...")

    start_states = [1]
    ci_level = 0.9

    rows = []
    for fname in sorted(os.listdir(PRE_COVID_DIR)):
        if not fname.endswith("_averaged_transition_matrix.npy"):
            continue
        cc = fname[:2]
        P = np.load(os.path.join(PRE_COVID_DIR, fname))

        # Normalise if needed
        row_sums = np.sum(P, axis=1)
        if not np.allclose(row_sums, 1.0, rtol=1e-5, atol=1e-8):
            P = P / row_sums[:, np.newaxis]

        n = P.shape[0]
        valid = [s for s in start_states if s < n]
        if not valid:
            continue

        mean_t, ci_lo, ci_hi, cv = _simulate_escape_time_with_ci(
            P, valid, num_simulations=50000, ci_level=ci_level)
        rows.append({
            "country": cc,
            "mean_escape_time_precovid": round(mean_t, 5),
            "ci_lower_precovid": ci_lo,
            "ci_upper_precovid": ci_hi,
        })
        print(f"  {cc}: {mean_t:.2f}  90% CI [{ci_lo:.0f}, {ci_hi:.0f}]")

    out = os.path.join(CSV_DIR, "mfpt_trappedness.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"  → {out}  ({len(rows)} countries)")


# ═════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Compute derived data from transition matrices.")
    parser.add_argument("--only", choices=["recovery", "mobility", "mfpt"],
                        help="Compute only one dataset (default: all)")
    args = parser.parse_args()

    if args.only == "recovery" or args.only is None:
        compute_recovery_csv()
    if args.only == "mobility" or args.only is None:
        compute_mobility_csv()
    if args.only == "mfpt" or args.only is None:
        compute_mfpt_csv()

    print("\nDone.")


if __name__ == "__main__":
    main()
