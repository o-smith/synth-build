"""Fixed, energy-oriented diagnostics; independent of benchmark scoring/provenance."""

from __future__ import annotations

from itertools import combinations, product

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

AUDIT_VERSION = "classical-relationships-v1"
METHODS = ("IPF", "GCopula", "Vine", "BayesianNet")
EPC_BANDS = ("A-C", "D", "E-G")
HEATING_BANDS = ("Mains Gas Boiler", "Electric Heating", "Other descriptions")


def positive(values, name):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f"{name}: requires nonempty finite positive values; no rows discarded")
    return values


def tail_share(values, q=.95):
    values = positive(values, "contributions")
    return float(values[values > np.quantile(values, q)].sum() / values.sum())


def permute_cohort(intensity, mask, rng):
    result = intensity.copy()
    result[mask] = rng.permutation(intensity[mask])
    return result


def tail_permutation(area, intensity, *, repeats=1000, seed=20260909):
    area, intensity = positive(area, "area"), positive(intensity, "intensity")
    if len(area) != len(intensity) or repeats < 2:
        raise ValueError("Matching lengths and at least two permutations are required")
    y = positive(area * intensity, "energy")
    mask = y > np.quantile(y, .95)
    a, i = area[mask], intensity[mask]
    expected = (a.sum() * i.mean() - np.dot(a, i)) / y.sum() if len(a) else 0.
    rng = np.random.default_rng(seed)
    errors = []
    ordered = np.sort(i)
    for _ in range(repeats):
        shuffled = rng.permutation(i)
        if not np.array_equal(ordered, np.sort(shuffled)):
            raise AssertionError("Permutation changed the scalar support")
        errors.append(float((np.dot(a, shuffled) - np.dot(a, i)) / y.sum()))
    errors = np.asarray(errors)
    se = float(errors.std(ddof=1) / np.sqrt(repeats))
    if abs(errors.mean() - expected) > 5 * se + 1e-12:
        raise ValueError("Permutation mean differs from analytic expectation by more than 5 MC SE")
    return {
        "n": len(y), "tail_records": int(mask.sum()), "threshold": float(np.quantile(y, .95)),
        "repeats": repeats, "seed": seed, "expected_error": float(expected),
        "mean_error": float(errors.mean()), "p05": float(np.quantile(errors, .05)),
        "p95": float(np.quantile(errors, .95)), "monte_carlo_se": se,
        "marginals_preserved": True, "original_body_unchanged": True,
        "errors": errors.tolist(),
    }


def area_cuts(area):
    """Observed quartiles, collapsing ties; open outer intervals retain every row."""
    area = positive(area, "area")
    cuts = np.unique(np.quantile(area, [.25, .5, .75]))
    # Constant variables have a single occupied group.
    return cuts[(cuts > area.min()) & (cuts < area.max())]


def area_groups(area, cuts):
    return np.searchsorted(cuts, positive(area, "area"), side="left")


def conditional_geometry(real_area, real_volume, synthetic_area, synthetic_volume):
    ra, rv = positive(real_area, "observed area"), positive(real_volume, "observed volume")
    sa, sv = positive(synthetic_area, "synthetic area"), positive(synthetic_volume, "synthetic volume")
    if len(ra) != len(rv) or len(sa) != len(sv):
        raise ValueError("Area and volume lengths differ")
    cuts = area_cuts(ra)
    rg, sg = area_groups(ra, cuts), area_groups(sa, cuts)
    # Form the ratio first: subtracting separately rounded logarithms can create
    # artificial KS differences even when V/A is exactly constant.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        rr = np.log10(positive(rv / ra, "observed volume/area"))
        sr = np.log10(positive(sv / sa, "synthetic volume/area"))
    records, weighted = [], 0.
    for group in range(len(cuts) + 1):
        r, s = rr[rg == group], sr[sg == group]
        weight = len(r) / len(ra)
        distance = float(ks_2samp(r, s).statistic) if len(s) else 1.
        weighted += weight * distance
        row = {"area_band": group + 1, "observed_n": len(r), "synthetic_n": len(s),
               "observed_weight": weight, "conditional_ks": distance, "synthetic_empty": not len(s)}
        for label, values in (("observed", r), ("synthetic", s)):
            for name, q in (("p05", .05), ("median", .5), ("p95", .95)):
                row[f"{label}_{name}"] = float(np.quantile(values, q)) if len(values) else None
        records.append(row)
    return float(weighted), records, cuts


def grouped_attributes(frame, cuts):
    rating = frame["current_energy_rating"]
    if not rating.isin(list("ABCDEFG")).all() or frame["mainheat_desc"].isna().any():
        raise ValueError("Invalid EPC/heating category; no rows discarded")
    epc = rating.map({**dict.fromkeys("ABC", "A-C"), "D": "D", **dict.fromkeys("EFG", "E-G")})
    heat = frame["mainheat_desc"].where(frame["mainheat_desc"].isin(HEATING_BANDS[:2]), HEATING_BANDS[2])
    return pd.DataFrame({"epc_band": epc.to_numpy(), "heating_band": heat.to_numpy(),
                         "area_band": area_groups(frame.floor_area, cuts) + 1})


def joint_discrepancies(real, synthetic, levels):
    """TV on all cells plus marginal/pairwise checks; absent cells have probability zero."""
    cols = list(levels)
    if not len(real) or not len(synthetic):
        raise ValueError("Cannot compare empty tables")
    for frame in (real, synthetic):
        for col in cols:
            if not frame[col].isin(levels[col]).all():
                raise ValueError(f"Unknown levels in {col}")
    counts = []
    for values in product(*(levels[col] for col in cols)):
        r = int(np.logical_and.reduce([real[c].to_numpy() == v for c, v in zip(cols, values, strict=True)]).sum())
        s = int(np.logical_and.reduce([synthetic[c].to_numpy() == v for c, v in zip(cols, values, strict=True)]).sum())
        counts.append({**dict(zip(cols, values, strict=True)), "observed_n": r, "synthetic_n": s,
                       "observed_probability": r / len(real), "synthetic_probability": s / len(synthetic)})
    table = pd.DataFrame(counts)
    scores = {}
    for size in range(1, len(cols) + 1):
        for subset in combinations(cols, size):
            marginal = table.groupby(list(subset))[["observed_probability", "synthetic_probability"]].sum()
            scores["tv_" + "__".join(subset)] = float(
                .5 * np.abs(marginal.observed_probability - marginal.synthetic_probability).sum())
    return scores, counts


def physical_audit_frame(frame):
    result = frame.copy()
    for label, logcol in (("floor_area", "log_net_total_floor_area"), ("volume", "log_volume")):
        if label not in result:
            with np.errstate(over="ignore", invalid="ignore"):
                result[label] = np.power(10., pd.to_numeric(result[logcol], errors="raise"))
        positive(result[label], label)
    return result


def relationship_audit(real, synthetic):
    real, synthetic = physical_audit_frame(real), physical_audit_frame(synthetic)
    score, geometry, cuts = conditional_geometry(real.floor_area, real.volume, synthetic.floor_area, synthetic.volume)
    joint, counts = joint_discrepancies(grouped_attributes(real, cuts), grouped_attributes(synthetic, cuts),
                                      {"epc_band": EPC_BANDS, "heating_band": HEATING_BANDS,
                                       "area_band": range(1, len(cuts) + 2)})
    return {"geometry_conditional_ks": score, "joint_tv": joint["tv_epc_band__heating_band__area_band"],
            "empty_synthetic_geometry_groups": sum(r["synthetic_empty"] for r in geometry),
            "area_cuts": cuts.tolist(), "geometry": geometry, "joint_counts": counts, "joint_scores": joint}
