"""Dataset builders used by the benchmark runner and figure scripts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from doppelgen.testdata import (
    construct_fixed_student_t_geometry,
    construct_fixed_student_t_mix,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HARROW_PATH = REPO_ROOT / "data" / "test_data" / "harrow.csv"
NON_DOMESTIC_PATHS = {
    "hospitality": REPO_ROOT / "data" / "test_data" / "hospitality.parquet",
    "shop": REPO_ROOT / "data" / "test_data" / "shop.parquet",
    "warehouse": REPO_ROOT / "data" / "test_data" / "warehouse.parquet",
}

HARROW_CATEGORICAL_INFO = {
    "current_energy_rating": {
        "type": "categorical_ordered",
        "order": ["A", "B", "C", "D", "E", "F", "G"],
    },
    "windows_descr": {"type": "categorical_unordered"},
    "mainheat_desc": {"type": "categorical_unordered"},
}
NON_DOMESTIC_CATEGORICAL_COLS = [
    "carbe_activity",
    "best_building_age_period",
    "ngd_constructionmaterial",
]


def infer_data_type_info(data: pd.DataFrame) -> dict:
    """Infer the minimal data_type_info map expected by doppelgen generators."""
    info = {}
    for col in data.columns:
        if col in HARROW_CATEGORICAL_INFO:
            info[col] = HARROW_CATEGORICAL_INFO[col]
        elif pd.api.types.is_object_dtype(data[col]) or isinstance(
            data[col].dtype, pd.CategoricalDtype
        ):
            info[col] = {"type": "categorical_unordered"}
        else:
            info[col] = {"type": "continuous"}
    return info


def fixed_student_t_dataset(
    *,
    n_samples: int,
    dim: int,
    nu: float,
    K: int,
    rho: float,
    alpha: float,
    mean_scale: float,
    geometry_seed: int,
    sample_seed: int,
    geometry_dim: int | None = None,
    n_categorical_axes: int = 0,
) -> tuple[pd.DataFrame, dict, dict]:
    """Build a fixed-geometry Student-t mixture dataset and metadata."""
    cat_axes = list(range(min(int(n_categorical_axes), int(dim)))) or None
    data = construct_fixed_student_t_mix(
        n=int(n_samples),
        dim=int(dim),
        nu=float(nu),
        K=int(K),
        alpha=float(alpha),
        rho=float(rho),
        mean_scale=float(mean_scale),
        geometry_seed=int(geometry_seed),
        sample_seed=int(sample_seed),
        geometry_dim=geometry_dim,
        categorical_axes=cat_axes,
    )
    data_type_info = {
        col: {
            "type": "categorical_unordered"
            if cat_axes and int(col[3:]) in cat_axes
            else "continuous"
        }
        for col in data.columns
    }
    geometry = construct_fixed_student_t_geometry(
        dim=int(geometry_dim if geometry_dim is not None else dim),
        K=int(K),
        alpha=float(alpha),
        mean_scale=float(mean_scale),
        random_state=int(geometry_seed),
    )
    metadata = {
        "geometry_seed": int(geometry_seed),
        "sample_seed": int(sample_seed),
        "rho": float(rho),
        "alpha": float(alpha),
        "K_eff": float(geometry.K_eff),
        "mean_scale": float(mean_scale),
        "geometry_dim": int(geometry.dim),
        "tail_index": float(1.0 / float(nu)),
    }
    return data, data_type_info, metadata


def _pow10_series(series: pd.Series) -> pd.Series:
    return np.power(10.0, pd.to_numeric(series, errors="coerce"))


def _read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def load_harrow_base(path: Path = HARROW_PATH) -> pd.DataFrame:
    """Load Harrow data and add physical-unit columns derived from log10 fields."""
    data = pd.read_csv(path)
    data = data.drop(columns=["geometry"], errors="ignore")
    numeric_cols = [col for col in data.columns if col not in HARROW_CATEGORICAL_INFO]
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data["storeys_above"] = _pow10_series(data["log_storeys_above"])
    data["volume"] = _pow10_series(data["log_volume"])
    data["floor_area"] = _pow10_series(data["log_net_total_floor_area"])
    data["log_energy_intensity"] = data["log_energy_consumption_current"]
    data["energy_intensity"] = _pow10_series(data["log_energy_intensity"])
    data["log_energy_total_proxy"] = (
        data["log_net_total_floor_area"] + data["log_energy_intensity"]
    )
    data["energy_total_proxy"] = data["floor_area"] * data["energy_intensity"]
    data["co2"] = _pow10_series(data["log_co2_emissions_current"])
    data["co2_intensity"] = data["co2"] / data["floor_area"].replace(0, np.nan)
    data["log_co2_intensity"] = (
        data["log_co2_emissions_current"] - data["log_net_total_floor_area"]
    )
    return data.replace([np.inf, -np.inf], np.nan).dropna()


def harrow_dataset(
    *,
    preprocessing: str = "log",
    n_samples: int | None = None,
    random_state: int | None = None,
) -> tuple[pd.DataFrame, dict, dict]:
    """Return Harrow data for fitting plus aggregate metadata for original-unit scoring."""
    data = load_harrow_base()
    preprocessing = str(preprocessing).lower()

    if preprocessing == "physical":
        columns = [
            "current_energy_rating",
            "windows_descr",
            "mainheat_desc",
            "nondomestic_percentage",
            "storeys_above",
            "volume",
            "floor_area",
            "energy_intensity",
            "co2",
            "co2_intensity",
        ]
        aggregate_info = {
            "area_col": "floor_area",
            "intensity_col": "energy_intensity",
            "area_transform": "identity",
            "intensity_transform": "identity",
            "sum_metrics": {
                "energy_intensity": ("energy_intensity", "identity"),
                "floor_area": ("floor_area", "identity"),
                "co2": ("co2", "identity"),
            },
        }
    elif preprocessing == "log":
        columns = [
            "current_energy_rating",
            "windows_descr",
            "mainheat_desc",
            "nondomestic_percentage",
            "log_storeys_above",
            "log_volume",
            "log_net_total_floor_area",
            "log_energy_intensity",
            "log_co2_emissions_current",
            "log_co2_intensity",
        ]
        aggregate_info = {
            "area_col": "log_net_total_floor_area",
            "intensity_col": "log_energy_intensity",
            "area_transform": "pow10",
            "intensity_transform": "pow10",
            "sum_metrics": {
                "energy_intensity": ("log_energy_intensity", "pow10"),
                "floor_area": ("log_net_total_floor_area", "pow10"),
                "co2": ("log_co2_emissions_current", "pow10"),
            },
        }
    else:
        raise ValueError("preprocessing must be 'log' or 'physical'.")

    data = data[columns].dropna()
    if n_samples is not None and int(n_samples) < len(data):
        data = data.sample(n=int(n_samples), random_state=random_state)
    data = data.reset_index(drop=True)
    return data, infer_data_type_info(data), aggregate_info


def load_non_domestic_base(dataset: str) -> pd.DataFrame:
    """Load one non-domestic subtype and derive clean physical/log area fields."""
    dataset = str(dataset).lower()
    if dataset not in NON_DOMESTIC_PATHS:
        known = ", ".join(sorted(NON_DOMESTIC_PATHS))
        raise ValueError(f"Unknown non-domestic dataset '{dataset}'. Choose {known}.")

    data = _read_parquet(NON_DOMESTIC_PATHS[dataset])
    columns = [
        *NON_DOMESTIC_CATEGORICAL_COLS,
        "ndr_storeys",
        "floor_space_area_gia",
    ]
    data = data[columns].copy()
    data["storeys"] = pd.to_numeric(data["ndr_storeys"], errors="coerce")
    data["floor_area"] = pd.to_numeric(data["floor_space_area_gia"], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    data = data[(data["storeys"] > 0) & (data["floor_area"] > 0)].copy()
    data["log_storeys"] = np.log10(data["storeys"])
    data["log_floor_area"] = np.log10(data["floor_area"])
    return data.reset_index(drop=True)


def non_domestic_dataset(
    dataset: str,
    *,
    preprocessing: str = "log",
    n_samples: int | None = None,
    random_state: int | None = None,
) -> tuple[pd.DataFrame, dict, dict]:
    """Return non-domestic data and floor-area aggregate metadata."""
    data = load_non_domestic_base(dataset)
    preprocessing = str(preprocessing).lower()
    if n_samples is not None and int(n_samples) < len(data):
        data = data.sample(n=int(n_samples), random_state=random_state)

    if preprocessing == "physical":
        columns = [
            *NON_DOMESTIC_CATEGORICAL_COLS,
            "storeys",
            "floor_area",
        ]
        aggregate_info = {
            "aggregate_target": "floor_area",
            "aggregate_col": "floor_area",
            "aggregate_transform": "identity",
            "sum_metrics": {
                "floor_area": ("floor_area", "identity"),
            },
        }
    elif preprocessing == "log":
        columns = [
            *NON_DOMESTIC_CATEGORICAL_COLS,
            "log_storeys",
            "log_floor_area",
        ]
        aggregate_info = {
            "aggregate_target": "floor_area",
            "aggregate_col": "log_floor_area",
            "aggregate_transform": "pow10",
            "sum_metrics": {
                "floor_area": ("log_floor_area", "pow10"),
            },
        }
    else:
        raise ValueError("preprocessing must be 'log' or 'physical'.")

    data = data[columns].dropna().reset_index(drop=True)
    return data, infer_data_type_info(data), aggregate_info
