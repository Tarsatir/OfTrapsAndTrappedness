"""
Shared utility functions for potential landscape analysis.

All plotting scripts import from here to avoid code duplication.
"""

import ast
import numpy as np
import json
from scipy.linalg import eig


# ── Transition-matrix regularisation ─────────────────────────────────────────

def adjust_transition_matrix(matrix, diag_value=0.1, epsilon=1e-6):
    """
    Regularise a raw transition matrix:
      1. Blend with a uniform matrix (controlled by epsilon).
      2. Set diagonal to `diag_value` and re-normalise rows.
    """
    matrix = matrix.astype(float)
    n = matrix.shape[0]
    matrix = (1 - n * epsilon) * matrix + epsilon * np.ones_like(matrix)
    np.fill_diagonal(matrix, 0)
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalised = np.divide(matrix, row_sums, where=row_sums != 0)
    adjusted = normalised * (1 - diag_value)
    np.fill_diagonal(adjusted, diag_value)
    return adjusted / adjusted.sum(axis=1, keepdims=True)


# ── Potential from steady state ──────────────────────────────────────────────

def compute_1d_potential(transition_matrix, regularization=1e-10):
    """Compute 1-D potential V = -ln(π) from a transition matrix."""
    eigvals, eigvecs = eig(transition_matrix.T)
    idx = np.argmin(np.abs(eigvals - 1))
    steady_state = np.real(eigvecs[:, idx])
    steady_state = np.abs(steady_state)
    steady_state = np.maximum(steady_state, regularization)
    steady_state /= steady_state.sum()
    potential = -np.log(steady_state + regularization)
    states = np.arange(len(potential))
    return states, potential


def compute_2d_potential(transition_matrix_path, mapping_path):
    """
    Compute 2-D (income × health) potential from a transition matrix
    and a combined_mapping.json file.

    Returns arrays (x_income, y_health, potential).
    """
    transition_matrix = np.load(transition_matrix_path)
    transition_matrix = adjust_transition_matrix(transition_matrix)

    eigvals, eigvecs = eig(transition_matrix.T)
    idx = np.argmin(np.abs(eigvals - 1))
    steady_state = np.real(eigvecs[:, idx])
    steady_state = np.abs(steady_state)
    steady_state = np.maximum(steady_state, 1e-15)
    steady_state /= steady_state.sum()

    with open(mapping_path, 'r') as f:
        mapping = json.load(f)

    x_values, y_values, z_values = [], [], []
    for state_key, state_idx in mapping.items():
        coords = ast.literal_eval(state_key)
        x_values.append(coords[0])
        y_values.append(coords[1])
        z_values.append(steady_state[state_idx - 1])

    z_array = np.array(z_values)
    potential_z = -np.log(z_array + 1e-15)
    potential_z = np.nan_to_num(
        potential_z, nan=np.nanmax(potential_z[np.isfinite(potential_z)]))
    return np.array(x_values), np.array(y_values), potential_z


def edu_pot(transition_matrix, mapping_path, country_name):
    """
    Compute 2-D (income × education) potential using a
    global_statespace_mapping.json file (PE040 dimension).
    """
    eigvals, eigvecs = eig(transition_matrix.T)
    steady_state = eigvecs[:, np.isclose(eigvals, 1)].real.flatten()
    if steady_state.size == 0:
        raise ValueError("No eigenvector found corresponding to eigenvalue 1.")
    steady_state /= steady_state.sum()

    with open(mapping_path, 'r') as json_file:
        global_mapping = json.load(json_file)

    if country_name not in global_mapping or 'statespace_mapping' not in global_mapping[country_name]:
        raise ValueError(f"Statespace mapping not found for country: {country_name}")

    statespace_mapping = global_mapping[country_name]['statespace_mapping']
    mapping_dict = {int(k): tuple(v) for k, v in statespace_mapping.items()}

    x_values, y_values, z_values = [], [], []
    for state, (py010g, pe040) in mapping_dict.items():
        x_values.append(py010g)
        y_values.append(pe040)
        z_values.append(steady_state[state] if state < len(steady_state) else 0)
    potential_z = -np.log(np.array(z_values) + 1e-10)

    return np.array(x_values), np.array(y_values), potential_z


def health_pot(transition_matrix, mapping_path):
    """
    Compute 2-D (income × health) potential from a transition matrix
    and a combined_mapping.json file.  Applies regularisation internally.
    """
    transition_matrix = adjust_transition_matrix(transition_matrix)

    eigvals, eigvecs = eig(transition_matrix.T)
    idx = np.argmin(np.abs(eigvals - 1))
    steady_state = np.real(eigvecs[:, idx])
    steady_state = np.abs(steady_state)
    steady_state = np.maximum(steady_state, 1e-15)
    steady_state /= steady_state.sum()

    with open(mapping_path, 'r') as json_file:
        mapping = json.load(json_file)

    x_values, y_values, z_values = [], [], []
    for state_key, state_idx in mapping.items():
        coords = ast.literal_eval(state_key)
        x_values.append(coords[0])
        y_values.append(coords[1])
        idx = state_idx - 1
        z_values.append(steady_state[idx])

    z_array = np.array(z_values)
    potential_z = -np.log(z_array + 1e-15)
    potential_z = np.nan_to_num(
        potential_z, nan=np.nanmax(potential_z[np.isfinite(potential_z)]))
    return np.array(x_values), np.array(y_values), potential_z


# ── Intervention analysis helpers ────────────────────────────────────────────

def to_matrix_idx(mapping_val, matrix_size):
    """1-indexed mapping value → 0-indexed matrix row/col."""
    idx = mapping_val - 1
    return idx if 0 <= idx < matrix_size else None


def retention_at_t(P, start_mapped, above_mapped, t):
    """
    Probability of being in any of `above_mapped` states at exactly step *t*,
    starting from `start_mapped`.
    """
    n = P.shape[0]
    start_idx = to_matrix_idx(start_mapped, n)
    if start_idx is None:
        return np.nan
    above_idx = np.array(
        [to_matrix_idx(m, n) for m in above_mapped
         if to_matrix_idx(m, n) is not None]
    )
    state = np.zeros(n)
    state[start_idx] = 1.0
    for _ in range(t):
        state = state @ P
    return float(state[above_idx].sum())
