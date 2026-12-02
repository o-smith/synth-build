"""Metric collection helpers for benchmark experiments."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

CORE_METRICS = (
    "mean_ks",
    "E_corr",
    "E_spearman",
    "E_tail_plus",
    "E_tail_minus",
    "tail_coexceedance_q90",
    "tail_coexceedance_q95",
    "tail_coexceedance_q975",
    "energy_distance",
)


def nan_metrics(names: tuple[str, ...] = CORE_METRICS) -> dict[str, float]:
    return {name: math.nan for name in names}


def _common_non_constant(real, synthetic):
    real_stds = real.std(numeric_only=True)
    synthetic_stds = synthetic.std(numeric_only=True)
    real_cols = real_stds[real_stds > 0].index
    synthetic_cols = synthetic_stds[synthetic_stds > 0].index
    return real_cols.intersection(synthetic_cols)


def _rank_correlation_error(real, synthetic) -> float:
    cols = _common_non_constant(real, synthetic)
    if len(cols) == 0:
        return 0.0
    real_corr = real[cols].corr(method="spearman").fillna(0.0)
    synth_corr = synthetic[cols].corr(method="spearman").fillna(0.0)
    return float(np.linalg.norm((real_corr - synth_corr).to_numpy(), "fro"))


def _tail_coexceedance_matrix(frame, *, quantile: float) -> np.ndarray:
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    thresholds = numeric.quantile(float(quantile))
    exceed = numeric.gt(thresholds, axis="columns").to_numpy(dtype=float)
    if exceed.shape[0] == 0:
        return np.zeros((exceed.shape[1], exceed.shape[1]))
    return (exceed.T @ exceed) / float(exceed.shape[0])


def _tail_coexceedance_error(real, synthetic, *, quantile: float) -> float:
    cols = _common_non_constant(real, synthetic)
    if len(cols) < 2:
        return 0.0
    real_matrix = _tail_coexceedance_matrix(real[cols], quantile=quantile)
    synthetic_matrix = _tail_coexceedance_matrix(synthetic[cols], quantile=quantile)
    diff = np.abs(real_matrix - synthetic_matrix)
    upper = np.triu_indices_from(diff, k=1)
    return float(np.mean(diff[upper])) if len(upper[0]) else 0.0


def compute_core_metrics(generator: Any) -> dict[str, float]:
    """Compute the primary controlled-benchmark metrics."""
    _, mean_ks = generator.ks_scores(n_jobs=1)
    upper_tail, lower_tail = generator.tail_movement_difference()
    real = generator.encoded_target_data
    synthetic = generator.synthetic_samples_encoded
    return {
        "mean_ks": float(mean_ks),
        "E_corr": float(generator.correlation_difference_frobenius_norm()),
        "E_spearman": _rank_correlation_error(real, synthetic),
        "E_tail_plus": float(upper_tail),
        "E_tail_minus": float(lower_tail),
        "tail_coexceedance_q90": _tail_coexceedance_error(
            real, synthetic, quantile=0.90
        ),
        "tail_coexceedance_q95": _tail_coexceedance_error(
            real, synthetic, quantile=0.95
        ),
        "tail_coexceedance_q975": _tail_coexceedance_error(
            real, synthetic, quantile=0.975
        ),
        "energy_distance": float(generator.energy_distance()),
    }


def _add_generic_aggregate(out: dict[str, float], metric: dict, target: str) -> None:
    out["aggregate_target"] = target
    out["aggregate_ks"] = float(metric.get("ks_product", metric.get("ks")))
    out["aggregate_rel_total_error"] = float(metric["rel_total_error"])
    out["aggregate_signed_rel_total_error"] = float(metric["signed_rel_total_error"])
    out["aggregate_tail_sum_ratio"] = float(metric["tail_sum_ratio"])
    out["aggregate_tail_signed_rel_error"] = float(metric["tail_signed_rel_error"])
    out["aggregate_tail_share_diff"] = float(metric["tail_share_diff"])
    out["aggregate_peak_rel_error_q"] = float(metric["peak_rel_error_q"])


def compute_aggregate_metrics(generator: Any, aggregate_info: dict) -> dict[str, float]:
    """Compute original-unit product, generic aggregate, and selected sum diagnostics."""
    out = {}
    if {"area_col", "intensity_col"}.issubset(aggregate_info):
        product = generator.energy_product_metric(
            aggregate_info["area_col"],
            aggregate_info["intensity_col"],
            area_transform=aggregate_info.get("area_transform", "identity"),
            intensity_transform=aggregate_info.get("intensity_transform", "identity"),
        )
        out.update(
            {
                "product_ks": float(product["ks_product"]),
                "product_rel_total_error": float(product["rel_total_error"]),
                "product_signed_rel_total_error": float(
                    product["signed_rel_total_error"]
                ),
                "product_tail_ratio": float(product["tail_ratio"]),
                "product_tail_sum_ratio": float(product["tail_sum_ratio"]),
                "product_tail_signed_rel_error": float(
                    product["tail_signed_rel_error"]
                ),
                "product_tail_share_diff": float(product["tail_share_diff"]),
                "product_peak_rel_error_q": float(product["peak_rel_error_q"]),
            }
        )
        if 'current_energy_rating' in generator.targetdata:
            out.update(epc_targeting_metrics(generator.targetdata, generator.synthetic_samples, aggregate_info))
        _add_generic_aggregate(
            out,
            product,
            aggregate_info.get("aggregate_target", "floor_area_x_energy_intensity"),
        )

    if "aggregate_col" in aggregate_info:
        aggregate = generator.column_sum_metric(
            aggregate_info["aggregate_col"],
            transform=aggregate_info.get("aggregate_transform", "identity"),
        )
        _add_generic_aggregate(
            out,
            aggregate,
            aggregate_info.get("aggregate_target", aggregate_info["aggregate_col"]),
        )

    for label, (col, transform) in aggregate_info.get("sum_metrics", {}).items():
        metric = generator.column_sum_metric(col, transform=transform)
        out[f"{label}_ks"] = float(metric["ks"])
        out[f"{label}_rel_total_error"] = float(metric["rel_total_error"])
        out[f"{label}_signed_rel_total_error"] = float(metric["signed_rel_total_error"])
        out[f"{label}_tail_sum_ratio"] = float(metric["tail_sum_ratio"])
        out[f"{label}_tail_signed_rel_error"] = float(metric["tail_signed_rel_error"])
        out[f"{label}_tail_share_diff"] = float(metric["tail_share_diff"])
        out[f"{label}_peak_rel_error_q"] = float(metric["peak_rel_error_q"])
    out.update(direct_decomposition(
        aggregate_values(generator.targetdata, aggregate_info),
        aggregate_values(generator.synthetic_samples, aggregate_info)))
    return out


def numeric_or_nan(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return float(np.nan)


AGGREGATE_EPS = 1e-12


def aggregate_values(frame: pd.DataFrame, info: dict) -> np.ndarray:
    """Return the original-unit quantity used by the published aggregate metric."""
    def values(col, transform):
        raw = pd.to_numeric(frame[col], errors='raise').to_numpy(dtype=float)
        if transform == 'pow10':
            return np.power(10., raw)
        if transform == 'identity':
            return raw
        raise ValueError(f'Unsupported aggregate transform: {transform}')
    if 'area_col' in info:
        result = values(info['area_col'], info.get('area_transform', 'identity')) * values(
            info['intensity_col'], info.get('intensity_transform', 'identity'))
    else:
        result = values(info['aggregate_col'], info.get('aggregate_transform', 'identity'))
    if not np.isfinite(result).all():
        raise ValueError('Aggregate values must be finite')
    return result


def observed_aggregate_stats(real: np.ndarray) -> dict:
    threshold = float(np.quantile(real, .95))
    total = float(real.sum())
    tail = float(real[real > threshold].sum())
    return {'observed_total': total, 'observed_tail_total': tail,
            'observed_tail_threshold': threshold,
            'observed_tail_share': tail / (abs(total) + AGGREGATE_EPS)}


def recover_decomposition(total_error: float, tail_error: float, observed: dict) -> dict:
    """Exact decomposition from saved errors, including their original epsilons."""
    tail = float(tail_error) * (abs(observed['observed_tail_total']) + AGGREGATE_EPS) / (
        abs(observed['observed_total']) + AGGREGATE_EPS)
    return {**observed, 'tail_contribution': tail,
            'body_contribution': float(total_error) - tail,
            'total_contribution': float(total_error)}


def direct_decomposition(real: np.ndarray, synthetic: np.ndarray) -> dict:
    observed = observed_aggregate_stats(real)
    total = observed['observed_total']
    tail_difference = synthetic[synthetic > observed['observed_tail_threshold']].sum() - observed['observed_tail_total']
    tail = float(tail_difference / (abs(total) + AGGREGATE_EPS))
    error = float((synthetic.sum() - total) / (abs(total) + AGGREGATE_EPS))
    return {**observed, 'tail_contribution': tail, 'body_contribution': error-tail,
            'total_contribution': error}


def epc_targeting_metrics(real_frame, synthetic_frame, info) -> dict:
    """Energy assigned to the predeclared EPC E/F/G group; no retrofit savings model."""
    real = aggregate_values(real_frame, info)
    synthetic = aggregate_values(synthetic_frame, info)
    out = {}
    for prefix, frame, vals in [('observed', real_frame, real), ('synthetic', synthetic_frame, synthetic)]:
        if frame['current_energy_rating'].isna().any():
            raise ValueError('Missing EPC rating in targeting evaluation')
        mask = frame['current_energy_rating'].isin(['E', 'F', 'G']).to_numpy()
        total, group = float(vals.sum()), float(vals[mask].sum())
        out[f'{prefix}_energy_total'] = total
        out[f'{prefix}_efg_energy'] = group
        out[f'{prefix}_efg_share'] = group / total if total != 0 else math.nan
    observed_group = out['observed_efg_energy']
    out['efg_energy_relative_error'] = (out['synthetic_efg_energy'] - observed_group) / abs(observed_group) if observed_group != 0 else math.nan
    out['efg_share_error_pp'] = 100 * (out['synthetic_efg_share'] - out['observed_efg_share'])
    out['efg_denominator_status'] = 'ok' if observed_group != 0 and out['observed_energy_total'] != 0 and out['synthetic_energy_total'] != 0 else 'undefined'
    return out
