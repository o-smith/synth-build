"""Check complete result grids before presenting them as paper figures."""

from pathlib import Path

import pandas as pd

from .config import EXPERIMENTS
from .framing import METHODS
from .runner import build_tasks


def validate_paper_results(directory):
    directory = Path(directory)
    real = None
    for experiment in EXPERIMENTS:
        path = directory / f"{experiment}_paper.csv"
        frame = pd.read_csv(path)
        keys = ["dataset", "method", "run", "dataset_seed", "model_seed"]
        keys += (
            ["preprocessing"]
            if experiment == "real_aggregate"
            else ["nu", "rho", "dim", "requested_n", "geometry_seed"]
        )
        expected = pd.DataFrame(build_tasks(experiment=experiment, profile="paper"))
        actual_keys = frame[keys].sort_values(keys).reset_index(drop=True)
        expected_keys = expected[keys].sort_values(keys).reset_index(drop=True)
        try:
            pd.testing.assert_frame_equal(actual_keys, expected_keys, check_dtype=False)
        except AssertionError as exc:
            raise ValueError(
                f"Incomplete or different paper grid: {experiment}"
            ) from exc
        allowed_skip = (
            (frame.method == "IPF")
            & (experiment == "student_t_dim_continuation")
            & (frame.dim == 16)
        )
        bad = (frame.status != "ok") & ~(
            allowed_skip
            & (frame.status == "skipped")
            & (frame.error == "ipf_cell_budget")
        )
        if bad.any():
            raise ValueError(f"Unresolved experiment outcomes: {experiment}")
        if experiment == "real_aggregate":
            real = frame
    identifiers = [
        "dataset",
        "method",
        "run",
        "dataset_seed",
        "model_seed",
        "preprocessing",
    ]
    decomposition = pd.read_csv(directory / "aggregate_decomposition_paper.csv")
    try:
        pd.testing.assert_frame_equal(
            real[identifiers].sort_values(identifiers).reset_index(drop=True),
            decomposition[identifiers].sort_values(identifiers).reset_index(drop=True),
            check_dtype=False,
        )
    except AssertionError as exc:
        raise ValueError(
            "Energy decomposition does not cover the real-data grid"
        ) from exc
    expected = real[
        (real.dataset == "harrow")
        & (real.preprocessing == "log")
        & real.method.isin(METHODS)
    ]
    keys = ["method", "run", "dataset_seed", "model_seed"]
    for filename in ("epc_targeting_paper.csv", "framing/audit_scores.csv"):
        frame = pd.read_csv(directory / filename)
        try:
            pd.testing.assert_frame_equal(
                frame[keys].sort_values(keys).reset_index(drop=True),
                expected[keys].sort_values(keys).reset_index(drop=True),
                check_dtype=False,
            )
        except AssertionError as exc:
            raise ValueError(f"Incomplete building-group results: {filename}") from exc
