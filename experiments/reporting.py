"""Summaries and energy diagnostics for completed experiments."""

from pathlib import Path

import numpy as np
import pandas as pd

from .checkpoints import atomic_json
from .datasets import load_harrow_base, load_non_domestic_base
from .framing import EPC_BANDS, METHODS, tail_permutation, tail_share
from .runner import write_rows_csv


def write_experiment_results(directory, experiment, profile, rows):
    directory = Path(directory)
    write_rows_csv(directory / f"{experiment}_{profile}.csv", rows)
    if experiment != "real_aggregate":
        return
    successful = [r for r in rows if r["status"] == "ok"]
    write_rows_csv(directory / f"aggregate_decomposition_{profile}.csv", successful)
    domestic = [
        r
        for r in successful
        if r["dataset"] == "harrow"
        and r["preprocessing"] == "log"
        and r["method"] in METHODS
    ]
    write_rows_csv(directory / f"epc_targeting_{profile}.csv", domestic)
    scores, counts = [], []
    for row in domestic:
        audit = row["_audit"]
        ident = {k: row[k] for k in ("method", "run", "dataset_seed", "model_seed")}
        scores.append(
            {
                **ident,
                **{
                    k: audit[k]
                    for k in (
                        "geometry_conditional_ks",
                        "joint_tv",
                        "empty_synthetic_geometry_groups",
                    )
                },
            }
        )
        counts.extend({**ident, **cell} for cell in audit["joint_counts"])
    framing = directory / "framing"
    framing.mkdir(exist_ok=True)
    for name, data in (("audit_scores", scores), ("joint_counts", counts)):
        if data:
            pd.DataFrame(data).to_csv(framing / f"{name}.csv", index=False)


def analyse_inputs(directory):
    """Full-stock concentration and the pairing control; no generators are fitted."""
    output = Path(directory) / "framing"
    output.mkdir(parents=True, exist_ok=True)
    domestic = load_harrow_base()
    atomic_json(
        output / "tail_permutation.json",
        tail_permutation(domestic.floor_area, domestic.energy_intensity),
    )
    series = {"harrow": domestic.energy_total_proxy, "harrow_area": domestic.floor_area}
    series.update(
        {
            key: load_non_domestic_base(key).floor_area
            for key in ("hospitality", "shop", "warehouse")
        }
    )
    curves, summary = [], []
    for dataset, values in series.items():
        ordered = np.sort(values.to_numpy())[::-1]
        curves.extend(
            {"dataset": dataset, "rank": i + 1, "n": len(values), "share": float(v)}
            for i, v in enumerate(np.cumsum(ordered) / ordered.sum())
        )
        summary.append(
            {
                "dataset": dataset,
                "full_n": len(values),
                "full_tail_share": tail_share(values),
            }
        )
    pd.DataFrame(curves).to_csv(output / "concentration_curves.csv", index=False)
    pd.DataFrame(summary).to_csv(output / "concentration_summary.csv", index=False)


def epc_frequencies(counts):
    """Average replicate percentages; observed samples are shared across methods."""
    group = counts.groupby(["method", "run", "epc_band"])[
        ["observed_n", "synthetic_n"]
    ].sum()
    totals = group.groupby(level=["method", "run"]).transform("sum")
    percentages = 100 * group / totals
    rows = [
        {
            "Method": "Observed",
            **percentages.loc["IPF", "observed_n"].groupby("epc_band").mean().to_dict(),
        }
    ]
    for method in METHODS:
        rows.append(
            {
                "Method": method,
                **percentages.loc[method, "synthetic_n"]
                .groupby("epc_band")
                .mean()
                .to_dict(),
            }
        )
    return pd.DataFrame(rows)[["Method", *EPC_BANDS]]


def write_summary_tables(source, output, profile="paper"):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(source / f"real_aggregate_{profile}.csv")
    summaries = []
    for keys, group in frame.groupby(["dataset", "preprocessing", "method"]):
        for metric in (
            "aggregate_signed_rel_total_error",
            "aggregate_tail_signed_rel_error",
            "aggregate_peak_rel_error_q",
        ):
            values = group.loc[group.status == "ok", metric].dropna() * 100
            summaries.append(
                dict(zip(("dataset", "preprocessing", "method"), keys, strict=True))
                | {
                    "metric": metric,
                    "expected_replicates": len(group),
                    "completed_replicates": len(values),
                    "mean_signed_error_percent": values.mean(),
                    "mae_percent": values.abs().mean(),
                    "p05_percent": values.quantile(0.05),
                    "p95_percent": values.quantile(0.95),
                }
            )
    pd.DataFrame(summaries).to_csv(output / "aggregate_summary.csv", index=False)
    frequencies = epc_frequencies(pd.read_csv(source / "framing/joint_counts.csv"))
    frequencies.to_csv(output / "epc_frequencies.csv", index=False)
    frequencies.to_latex(
        output / "epc_frequencies.tex", index=False, float_format="%.1f", escape=True
    )
    return frequencies
