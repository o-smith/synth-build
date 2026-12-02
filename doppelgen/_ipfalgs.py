"""Pairwise log-linear IPF following synthpop's syn.ipf.

Uniform joint start, consistent smoothed targets and independent within-bin
numeric draws. No donor-row resampling is involved.
"""
from dataclasses import dataclass
from itertools import combinations
from math import prod

import numpy as np
import pandas as pd

IPF_VERSION = "pairwise-quantile-v2"
IPF_MARGIN_TOLERANCE = 1e-3
IPF_CELL_COUNT_TOLERANCE = 1e-3
IPF_MARGIN_COUNT_TOLERANCE = 1.0


class IPFConvergenceError(RuntimeError):
    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        super().__init__(
            f"IPF did not converge after {diagnostics['ipf_iterations']} sweeps; "
            f"maximum margin residual={diagnostics['ipf_residual']:.8g}; "
            f"cell-count change={diagnostics['ipf_cell_count_change']:.8g}"
        )


@dataclass
class Discretization:
    columns: list
    codes: np.ndarray
    pools: dict
    bins: dict
    shape: tuple


def discretize(targetdata, data_type_info, max_bins=5):
    """Retain every valid row; collapse tied edges and unoccupied intervals.

    Pools contain single-column values, never records. Constants have one level.
    The experiment runner uses the same discretization to estimate allocations.
    """
    if not isinstance(max_bins, (int, np.integer)) or max_bins < 1:
        raise ValueError("max_bins must be a positive integer")
    if len(targetdata) == 0 or len(targetdata.columns) == 0:
        raise ValueError("IPF requires nonempty input")
    columns = list(targetdata.columns)
    codes, pools, bins, shape = [], {}, {}, []
    for col in columns:
        values = targetdata[col].to_numpy()
        if pd.isna(values).any():
            raise ValueError(f"IPF input column {col!r} contains missing values")
        kind = data_type_info[col]["type"]
        if kind == "continuous":
            values = values.astype(float)
            if not np.isfinite(values).all():
                raise ValueError(f"IPF input column {col!r} contains nonfinite values")
            edges = np.unique(np.quantile(values, np.linspace(0, 1, max_bins + 1)))
            # Right-closed intervals, including the minimum in the first bin.
            raw = np.searchsorted(edges[1:-1], values, side="left")
            _, code = np.unique(raw, return_inverse=True)
            bins[col] = edges
            pools[col] = [values[code == i] for i in range(int(code.max()) + 1)]
        elif kind in {"categorical_ordered", "categorical_unordered"}:
            code, levels = pd.factorize(values, sort=False)
            pools[col] = [np.asarray([level]) for level in levels]
        else:
            raise ValueError(f"Unsupported IPF column type: {kind!r}")
        codes.append(code)
        shape.append(len(pools[col]))
    return Discretization(columns, np.column_stack(codes), pools, bins, tuple(shape))


def estimate_cells(targetdata, data_type_info, max_bins=5):
    return prod(discretize(targetdata, data_type_info, max_bins).shape)


def _ipf(targetdata, data_type_info, max_iters=5000, tol=IPF_MARGIN_TOLERANCE, max_bins=5,
         prior_mass=1.0, max_cells=5_000_000,
         cell_tol=IPF_CELL_COUNT_TOLERANCE, margin_count_tol=IPF_MARGIN_COUNT_TOLERANCE):
    """Fit all pairwise margins (one-way when only one variable varies).

    A total prior count of prior_mass is spread uniformly over each margin.
    The targets are consistent projections of an empirical + uniform mixture.
    Stop when the largest sweep-to-sweep change in fitted cell COUNTS is
    below cell_tol, as in synthpop/mipfp. Additionally check ALL margins after
    that complete sweep: absolute probability error < tol and count error
    < margin_count_tol. Cell stability alone is not evidence of margin fit.
    """
    if prior_mass < 0 or not np.isfinite(prior_mass):
        raise ValueError("prior_mass must be finite and nonnegative")
    if max_iters < 1 or tol <= 0 or not np.isfinite(tol):
        raise ValueError("max_iters and tol must be positive")
    if any(v <= 0 or not np.isfinite(v) for v in (cell_tol, margin_count_tol)):
        raise ValueError("cell_tol and margin_count_tol must be finite and positive")
    binned = discretize(targetdata, data_type_info, max_bins)
    cells = prod(binned.shape)
    if cells > max_cells:
        raise ValueError(f"IPF table requires {cells} cells, exceeding max_cells={max_cells}")
    table = np.full(binned.shape, 1.0 / cells, dtype=np.float64)
    active = [axis for axis, size in enumerate(binned.shape) if size > 1]
    axes_list = list(combinations(active, 2)) if len(active) > 1 else [(a,) for a in active]
    margins, broadcast_shapes = {}, {}
    total_count = len(targetdata) + prior_mass
    effective_tol = min(tol, margin_count_tol / total_count)
    indices = list(range(table.ndim))

    def marginal(axes):
        # einsum reduces directly into the small margin without constructing
        # a transposed dense table or an array of Cartesian cell coordinates.
        return np.einsum(table, indices, list(axes), optimize=False)

    for axes in axes_list:
        marginal_shape = tuple(binned.shape[a] for a in axes)
        flat = np.ravel_multi_index(binned.codes[:, axes].T, marginal_shape)
        counts = np.bincount(flat, minlength=prod(marginal_shape)).reshape(marginal_shape)
        margins[axes] = (counts + prior_mass / counts.size) / (len(targetdata) + prior_mass)
        broadcast_shapes[axes] = tuple(binned.shape[a] if a in axes else 1 for a in range(table.ndim))
    residual, iteration, cell_change = 0.0, 0, 0.0
    converged = not margins
    previous = np.empty_like(table) if margins else None
    difference = np.empty_like(table) if margins else None
    for iteration in range(1, max_iters + 1) if margins else []:
        np.copyto(previous, table)
        for axes, target in margins.items():
            current = marginal(axes)
            scale = np.divide(target, current, out=np.zeros_like(target), where=current > 0)
            table *= scale.reshape(broadcast_shapes[axes])
        np.subtract(table, previous, out=difference)
        np.abs(difference, out=difference)
        cell_change = float(difference.max()) * total_count
        # Avoid a second scan for every margin until the standard stopping
        # condition holds; always measure final residuals on exhaustion too.
        if cell_change < cell_tol or iteration == max_iters:
            residual = max(float(np.max(np.abs(marginal(a) - target)))
                           for a, target in margins.items())
            converged = cell_change < cell_tol and residual < effective_tol
            if converged:
                break
    diagnostics = {
        "ipf_version": IPF_VERSION, "ipf_converged": converged,
        "ipf_iterations": iteration, "ipf_residual": residual,
        "ipf_prior_mass": float(prior_mass), "ipf_tolerance": float(effective_tol),
        "ipf_margin_probability_tolerance": float(tol),
        "ipf_margin_count_tolerance": float(margin_count_tol),
        "ipf_margin_count_residual": residual * total_count,
        "ipf_cell_count_change": cell_change,
        "ipf_cell_count_tolerance": float(cell_tol),
        "ipf_stopping_rule": "synthpop-count-change-plus-margin-guard",
        "ipf_max_iters": int(max_iters), "ipf_cells_estimated": cells,
        "ipf_levels": "x".join(map(str, binned.shape)),
        "ipf_rows_retained": len(targetdata),
    }
    if not diagnostics["ipf_converged"]:
        raise IPFConvergenceError(diagnostics)
    return binned, margins, table, diagnostics
