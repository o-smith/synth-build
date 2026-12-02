"""Shared benchmark runner for paper experiments."""

from __future__ import annotations

import csv
import math
import multiprocessing as mp
import os
import platform
import traceback
from collections.abc import Callable
from pathlib import Path
from queue import Empty
from time import perf_counter, sleep

from doppelgen._ipfalgs import IPFConvergenceError, estimate_cells
from doppelgen.testdata import construct_fixed_student_t_geometry

from .datasets import (
    NON_DOMESTIC_PATHS,
    fixed_student_t_dataset,
    harrow_dataset,
    non_domestic_dataset,
)
from .methods import MethodSpec, method_specs
from .config import (
    profile_settings,
    load_method_config,
    HARROW_IPF_BINS,
    HARROW_IPF_MAX_CELLS,
)
from .framing import METHODS as CLASSICAL_METHODS, relationship_audit
from .metrics import compute_aggregate_metrics, compute_core_metrics, nan_metrics
from .resources import configure_cpu_threads

DEFAULT_OUTPUT_DIR = Path("outputs") / "experiments"
DEFAULT_IPF_MAX_CELLS = 5_000_000
DEFAULT_SMOKE_IPF_MAX_CELLS = 5_000_000
DEFAULT_PAPER_IPF_MAX_CELLS = 25_000_000
DEFAULT_IPF_TARGET_BINS = 5
DEFAULT_IPF_MIN_BINS = 4
PROCESS_START_METHOD_CHOICES = ("auto", "fork", "forkserver", "spawn")
PAPER_SURFACE_NUS = [1.2, 1.4, 1.6, 1.8, 2.2, 2.8, 3.5, 5.5, 10.0]
STUDENT_T_NU_GRID = PAPER_SURFACE_NUS
STUDENT_T_SELECTED_NUS = [1.4, 2.8, 10.0]
STUDENT_T_DEFAULT_K = 8
STUDENT_T_DEFAULT_RHO = 0.75
STUDENT_T_RHO_VALUES = [0.0, 0.25, 0.5, 0.75, 0.9]
STUDENT_T_DEFAULT_ALPHA = 0.1
STUDENT_T_DEFAULT_MEAN_SCALE = 4.0
STUDENT_T_DIM_VALUES = [4, 8, 12, 16]

CANONICAL_FIELDNAMES = [
    "experiment",
    "profile",
    "dataset",
    "anchor",
    "run",
    "method",
    "dataset_seed",
    "model_seed",
    "requested_n",
    "source_n",
    "effective_n",
    "n_samples",
    "dim",
    "nu",
    "K",
    "rho",
    "alpha",
    "K_eff",
    "geometry_seed",
    "sample_seed",
    "geometry_dim",
    "mean_scale",
    "tail_index",
    "n_categorical_axes",
    "categorical_share",
    "preprocessing",
    "aggregate_target",
    "timeout_s",
    "ipf_bins_requested",
    "ipf_bins_min",
    "ipf_bins_used",
    "ipf_cells_estimated",
    "ipf_max_cells",
    "ipf_version",
    "ipf_converged",
    "ipf_iterations",
    "ipf_residual",
    "ipf_prior_mass",
    "ipf_tolerance",
    "ipf_margin_probability_tolerance",
    "ipf_margin_count_tolerance",
    "ipf_margin_count_residual",
    "ipf_cell_count_change",
    "ipf_cell_count_tolerance",
    "ipf_stopping_rule",
    "ipf_max_iters",
    "ipf_levels",
    "ipf_rows_retained",
    "fit_time",
    "sample_time",
    "status",
    "error",
    "traceback",
    "mean_ks",
    "E_corr",
    "E_spearman",
    "E_tail_plus",
    "E_tail_minus",
    "tail_coexceedance_q90",
    "tail_coexceedance_q95",
    "tail_coexceedance_q975",
    "energy_distance",
    "product_ks",
    "product_rel_total_error",
    "product_signed_rel_total_error",
    "product_tail_ratio",
    "product_tail_sum_ratio",
    "product_tail_signed_rel_error",
    "product_tail_share_diff",
    "product_peak_rel_error_q",
    "aggregate_ks",
    "aggregate_rel_total_error",
    "aggregate_signed_rel_total_error",
    "aggregate_tail_sum_ratio",
    "aggregate_tail_signed_rel_error",
    "aggregate_tail_share_diff",
    "aggregate_peak_rel_error_q",
    "energy_intensity_ks",
    "energy_intensity_rel_total_error",
    "energy_intensity_signed_rel_total_error",
    "energy_intensity_tail_sum_ratio",
    "energy_intensity_tail_signed_rel_error",
    "energy_intensity_tail_share_diff",
    "energy_intensity_peak_rel_error_q",
    "floor_area_ks",
    "floor_area_rel_total_error",
    "floor_area_signed_rel_total_error",
    "floor_area_tail_sum_ratio",
    "floor_area_tail_signed_rel_error",
    "floor_area_tail_share_diff",
    "floor_area_peak_rel_error_q",
    "co2_ks",
    "co2_rel_total_error",
    "co2_signed_rel_total_error",
    "co2_tail_sum_ratio",
    "co2_tail_signed_rel_error",
    "co2_tail_share_diff",
    "co2_peak_rel_error_q",
]


def _task_ipf_bins(task: dict) -> int | None:
    value = task.get("ipf_bins_requested")
    if value in (None, ""):
        return None
    return int(value)


def _enabled_specs(task: dict) -> list[MethodSpec]:
    return method_specs(
        profile=task["profile"],
        ipf_bins=_task_ipf_bins(task),
        include_ctgan=task.get("include_ctgan", True),
        include_transformer=task.get("include_transformer", True),
        method_config=task.get("method_config"),
    )


def _get_spec(task: dict) -> MethodSpec:
    for spec in _enabled_specs(task):
        if spec.name == task["method"]:
            return spec
    raise KeyError(f"Unknown method '{task['method']}'.")


def _anchor_for_nu(nu: float) -> str:
    return f"nu_{float(nu):g}"


def _student_t_geometry_metadata(
    settings: dict, *, geometry_seed: int, geometry_dim: int
) -> dict:
    geometry = construct_fixed_student_t_geometry(
        dim=int(geometry_dim),
        K=int(settings["student_t_K"]),
        alpha=float(settings["student_t_alpha"]),
        mean_scale=float(settings["student_t_mean_scale"]),
        random_state=int(geometry_seed),
    )
    return {
        "geometry_seed": int(geometry_seed),
        "alpha": float(settings["student_t_alpha"]),
        "K_eff": float(geometry.K_eff),
        "mean_scale": float(settings["student_t_mean_scale"]),
        "geometry_dim": int(geometry.dim),
    }


def build_tasks(
    *,
    experiment: str,
    profile: str,
    seed: int = 20260428,
    include_ctgan: bool = True,
    include_transformer: bool = True,
    method_config: dict | None = None,
    ipf_max_cells: int | None = None,
    ipf_target_bins: int | None = None,
    ipf_min_bins: int | None = None,
) -> list[dict]:
    """Build deterministic task dictionaries for the requested experiment."""
    experiment = str(experiment).lower()
    settings = profile_settings(profile)
    method_config = method_config or load_method_config(profile)
    if ipf_max_cells is not None:
        settings["ipf_max_cells"] = int(ipf_max_cells)
    if ipf_target_bins is not None:
        settings["ipf_target_bins"] = int(ipf_target_bins)
    if ipf_min_bins is not None:
        settings["ipf_min_bins"] = int(ipf_min_bins)
    specs = method_specs(
        profile=profile,
        ipf_bins=settings["ipf_target_bins"],
        include_ctgan=include_ctgan,
        include_transformer=include_transformer,
        method_config=method_config,
    )
    tasks: list[dict] = []

    def add_task(base: dict, method_index: int, spec: MethodSpec) -> None:
        task = {
            **base,
            "method": spec.name,
            "include_ctgan": include_ctgan,
            "include_transformer": include_transformer,
            "method_config": method_config,
            "model_seed": int(base["dataset_seed"]) + 100 + method_index,
            "requested_n": base.get("n_samples", ""),
            "timeout_s": settings["modern_timeout_s"]
            if spec.modern
            else settings["timeout_s"],
        }
        if spec.name == "IPF":
            task.update(
                {
                    "ipf_max_cells": settings["ipf_max_cells"],
                    "ipf_bins_requested": settings["ipf_target_bins"],
                    "ipf_bins_min": settings["ipf_min_bins"],
                }
            )
        if "categorical_share" not in task and task.get("dim") not in (None, ""):
            task["categorical_share"] = float(
                task.get("n_categorical_axes", 0)
            ) / float(task["dim"])
        if spec.name == "IPF" and task["dataset"] == "harrow":
            task.update(
                ipf_bins_requested=HARROW_IPF_BINS,
                ipf_bins_min=HARROW_IPF_BINS,
                ipf_max_cells=HARROW_IPF_MAX_CELLS,
                ipf_max_iters=5000,
            )
        tasks.append(task)

    if experiment == "student_t_nu_sweep":
        geometry_seed = seed + 900_000
        geometry_dim = int(settings["dim"])
        geometry_metadata = _student_t_geometry_metadata(
            settings, geometry_seed=geometry_seed, geometry_dim=geometry_dim
        )
        for run in range(settings["student_t_nu_sweep_runs"]):
            for nu_index, nu in enumerate(settings["student_t_nus"]):
                sample_seed = seed + run * 10000 + nu_index * 100
                base = {
                    **geometry_metadata,
                    "experiment": experiment,
                    "profile": profile,
                    "dataset": "student_t",
                    "anchor": _anchor_for_nu(float(nu)),
                    "run": run,
                    "dataset_seed": sample_seed,
                    "sample_seed": sample_seed,
                    "n_samples": settings["n_samples"],
                    "source_n": settings["n_samples"],
                    "dim": settings["dim"],
                    "nu": float(nu),
                    "K": int(settings["student_t_K"]),
                    "rho": float(settings["student_t_default_rho"]),
                    "tail_index": float(1.0 / float(nu)),
                    "n_categorical_axes": 0,
                }
                for method_index, spec in enumerate(specs):
                    add_task(base, method_index, spec)
    elif experiment == "student_t_n_continuation":
        geometry_seed = seed + 901_000
        geometry_dim = int(settings["dim"])
        source_n = max(settings["n_values"])
        geometry_metadata = _student_t_geometry_metadata(
            settings, geometry_seed=geometry_seed, geometry_dim=geometry_dim
        )
        for run in range(settings.get("n_continuation_runs", settings["runs"])):
            for nu_index, nu in enumerate(settings["student_t_selected_nus"]):
                sample_seed = seed + run * 10000 + nu_index * 1000
                for n_samples in settings["n_values"]:
                    base = {
                        **geometry_metadata,
                        "experiment": experiment,
                        "profile": profile,
                        "dataset": "student_t",
                        "anchor": _anchor_for_nu(float(nu)),
                        "run": run,
                        "dataset_seed": sample_seed,
                        "sample_seed": sample_seed,
                        "n_samples": int(n_samples),
                        "source_n": int(source_n),
                        "dim": settings["dim"],
                        "nu": float(nu),
                        "K": int(settings["student_t_K"]),
                        "rho": float(settings["student_t_default_rho"]),
                        "tail_index": float(1.0 / float(nu)),
                        "n_categorical_axes": 0,
                    }
                    for method_index, spec in enumerate(specs):
                        add_task(base, method_index, spec)
    elif experiment == "student_t_dim_continuation":
        geometry_seed = seed + 902_000
        geometry_dim = max(settings["student_t_dim_values"])
        geometry_metadata = _student_t_geometry_metadata(
            settings, geometry_seed=geometry_seed, geometry_dim=geometry_dim
        )
        for run in range(settings["runs"]):
            for nu_index, nu in enumerate(settings["student_t_selected_nus"]):
                sample_seed = seed + run * 10000 + nu_index * 1000
                for dim in settings["student_t_dim_values"]:
                    base = {
                        **geometry_metadata,
                        "experiment": experiment,
                        "profile": profile,
                        "dataset": "student_t",
                        "anchor": _anchor_for_nu(float(nu)),
                        "run": run,
                        "dataset_seed": sample_seed,
                        "sample_seed": sample_seed,
                        "n_samples": settings["n_samples"],
                        "source_n": settings["n_samples"],
                        "dim": int(dim),
                        "nu": float(nu),
                        "K": int(settings["student_t_K"]),
                        "rho": float(settings["student_t_default_rho"]),
                        "tail_index": float(1.0 / float(nu)),
                        "n_categorical_axes": 0,
                    }
                    for method_index, spec in enumerate(specs):
                        add_task(base, method_index, spec)
    elif experiment == "student_t_rho_continuation":
        geometry_seed = seed + 903_000
        geometry_dim = int(settings["dim"])
        geometry_metadata = _student_t_geometry_metadata(
            settings, geometry_seed=geometry_seed, geometry_dim=geometry_dim
        )
        for run in range(settings["runs"]):
            for nu_index, nu in enumerate(settings["student_t_selected_nus"]):
                sample_seed = seed + run * 10000 + nu_index * 1000
                for rho in settings["student_t_rho_values"]:
                    base = {
                        **geometry_metadata,
                        "experiment": experiment,
                        "profile": profile,
                        "dataset": "student_t",
                        "anchor": _anchor_for_nu(float(nu)),
                        "run": run,
                        "dataset_seed": sample_seed,
                        "sample_seed": sample_seed,
                        "n_samples": settings["n_samples"],
                        "source_n": settings["n_samples"],
                        "dim": settings["dim"],
                        "nu": float(nu),
                        "K": int(settings["student_t_K"]),
                        "rho": float(rho),
                        "tail_index": float(1.0 / float(nu)),
                        "n_categorical_axes": 0,
                    }
                    for method_index, spec in enumerate(specs):
                        add_task(base, method_index, spec)
    elif experiment == "real_aggregate":
        real_datasets = ["harrow", *sorted(NON_DOMESTIC_PATHS)]
        for run in range(settings["runs"]):
            for dataset_index, dataset in enumerate(real_datasets):
                for prep_index, preprocessing in enumerate(settings["preprocessing"]):
                    dataset_seed = (
                        seed + run * 10000 + dataset_index * 1000 + prep_index * 100
                    )
                    base = {
                        "experiment": experiment,
                        "profile": profile,
                        "dataset": dataset,
                        "run": run,
                        "dataset_seed": dataset_seed,
                        "n_samples": settings["harrow_samples"],
                        "preprocessing": preprocessing,
                    }
                    for method_index, spec in enumerate(specs):
                        add_task(base, method_index, spec)
    else:
        raise ValueError(f"Unknown experiment '{experiment}'.")

    return tasks


def _base_row(task: dict) -> dict:
    keys = [
        "experiment",
        "profile",
        "dataset",
        "anchor",
        "run",
        "method",
        "dataset_seed",
        "model_seed",
        "requested_n",
        "source_n",
        "effective_n",
        "n_samples",
        "dim",
        "nu",
        "K",
        "rho",
        "alpha",
        "K_eff",
        "geometry_seed",
        "sample_seed",
        "geometry_dim",
        "mean_scale",
        "tail_index",
        "n_categorical_axes",
        "categorical_share",
        "preprocessing",
        "aggregate_target",
        "timeout_s",
        "ipf_bins_requested",
        "ipf_bins_min",
        "ipf_max_cells",
    ]
    return {key: task.get(key, "") for key in keys}


def _nan_row(
    task: dict, *, status: str, error: str = "", extra: dict | None = None
) -> dict:
    row = _base_row(task)
    if extra:
        row.update(extra)
    row.update(
        {
            "status": status,
            "fit_time": math.nan,
            "sample_time": math.nan,
            "error": error,
            "traceback": row.get("traceback", ""),
        }
    )
    row.update(nan_metrics())
    return row


def estimate_ipf_cells(target_data, data_type_info: dict, bins: int) -> int:
    """Count actual occupied quantile/category levels before dense allocation."""
    return estimate_cells(target_data, data_type_info, bins)


def resolve_ipf_fit_params(
    fit_params: dict,
    target_data,
    data_type_info: dict,
    *,
    max_cells: int = DEFAULT_IPF_MAX_CELLS,
    min_bins: int = DEFAULT_IPF_MIN_BINS,
) -> tuple[dict | None, dict]:
    """Resolve IPF bins under the cell budget, or return None if unsafe."""
    desired_bins = int(fit_params.get("max_bins", DEFAULT_IPF_TARGET_BINS))
    min_bins = int(min_bins)
    if min_bins < 1:
        raise ValueError("min_bins must be positive.")
    if desired_bins < min_bins:
        desired_bins = min_bins
    max_cells = int(max_cells)
    metadata = {
        "ipf_bins_requested": desired_bins,
        "ipf_bins_min": min_bins,
        "ipf_bins_used": "",
        "ipf_cells_estimated": "",
        "ipf_max_cells": max_cells,
    }

    for bins in range(desired_bins, min_bins - 1, -1):
        cells = estimate_ipf_cells(target_data, data_type_info, bins)
        if cells <= max_cells:
            resolved = dict(fit_params)
            resolved["max_bins"] = bins
            resolved["max_cells"] = max_cells
            metadata["ipf_bins_used"] = bins
            metadata["ipf_cells_estimated"] = cells
            return resolved, metadata

    metadata["ipf_cells_estimated"] = estimate_ipf_cells(
        target_data, data_type_info, min_bins
    )
    return None, metadata


def _load_task_dataset_with_metadata(task: dict):
    requested_n = int(task.get("requested_n", task.get("n_samples")))
    source_n = int(task.get("source_n") or requested_n)
    row_metadata = {}

    if task["dataset"] == "student_t":
        target_data, data_type_info, row_metadata = fixed_student_t_dataset(
            n_samples=source_n,
            dim=task["dim"],
            nu=task["nu"],
            K=task["K"],
            rho=task["rho"],
            alpha=task["alpha"],
            mean_scale=task["mean_scale"],
            geometry_seed=task["geometry_seed"],
            sample_seed=task.get("sample_seed", task["dataset_seed"]),
            geometry_dim=task.get("geometry_dim") or task["dim"],
            n_categorical_axes=task.get("n_categorical_axes", 0),
        )
        aggregate_info = None
    elif task["dataset"] == "harrow":
        target_data, data_type_info, aggregate_info = harrow_dataset(
            preprocessing=task["preprocessing"],
            n_samples=source_n,
            random_state=task["dataset_seed"],
        )
    elif task["dataset"] in NON_DOMESTIC_PATHS:
        target_data, data_type_info, aggregate_info = non_domestic_dataset(
            task["dataset"],
            preprocessing=task["preprocessing"],
            n_samples=source_n,
            random_state=task["dataset_seed"],
        )
    else:
        raise ValueError(f"Unknown dataset '{task['dataset']}'.")

    if requested_n < len(target_data):
        target_data = target_data.iloc[:requested_n].reset_index(drop=True)
    return target_data, data_type_info, aggregate_info, row_metadata


def _load_task_dataset(task: dict):
    target_data, data_type_info, aggregate_info, _ = _load_task_dataset_with_metadata(
        task
    )
    return target_data, data_type_info, aggregate_info


def run_task(task: dict) -> dict:
    """Fit one method on one dataset/regime and return one metrics row."""
    configure_cpu_threads(1)
    spec = _get_spec(task)
    row = _base_row(task)
    generator = None
    try:
        target_data, data_type_info, aggregate_info, row_metadata = (
            _load_task_dataset_with_metadata(task)
        )

        if (
            spec.max_rows is not None
            and len(target_data) > spec.max_rows
            and not task.get("allow_max_rows_exceeded", False)
        ):
            return _nan_row(
                task,
                status="skipped",
                error=f"max_rows={spec.max_rows}",
                extra={"effective_n": len(target_data), "n_samples": len(target_data)},
            )

        row = _base_row(task)
        row["requested_n"] = task.get("requested_n", task.get("n_samples", ""))
        row["effective_n"] = len(target_data)
        row["n_samples"] = len(target_data)
        row.update(row_metadata)
        generator = spec.build(
            target_data, data_type_info, random_state=task["model_seed"]
        )
        fit_params = dict(spec.fit_params)

        if spec.name == "IPF":
            if "ipf_max_iters" in task:
                fit_params["max_iters"] = int(task["ipf_max_iters"])
            fit_params, ipf_metadata = resolve_ipf_fit_params(
                fit_params,
                target_data,
                data_type_info,
                max_cells=task.get("ipf_max_cells", DEFAULT_IPF_MAX_CELLS),
                min_bins=task.get("ipf_bins_min", DEFAULT_IPF_MIN_BINS),
            )
            row.update(ipf_metadata)
            if fit_params is None:
                row.update(nan_metrics())
                row.update(
                    {
                        "status": "skipped",
                        "fit_time": math.nan,
                        "sample_time": math.nan,
                        "error": "ipf_cell_budget",
                        "traceback": "",
                    }
                )
                return row

        fit_start = perf_counter()
        generator.fit(**fit_params)
        row["fit_time"] = perf_counter() - fit_start
        if spec.name == "IPF":
            row.update(generator.diagnostics)

        sample_start = perf_counter()
        generator.generate_samples(len(target_data))
        row["sample_time"] = perf_counter() - sample_start

        row.update(compute_core_metrics(generator))
        if aggregate_info is not None:
            row.update(compute_aggregate_metrics(generator, aggregate_info))

        if (
            task["dataset"] == "harrow"
            and task["preprocessing"] == "log"
            and spec.name in CLASSICAL_METHODS
        ):
            row["_audit"] = relationship_audit(
                generator.targetdata, generator.synthetic_samples
            )
        if spec.name == "BayesianNet":
            row["_sampling_order"] = list(
                __import__("networkx").topological_sort(generator.G)
            )
        row["status"] = "ok"
        row["error"] = ""
        row["traceback"] = ""
        return row
    except Exception as exc:
        if spec.name == "IPF" and generator is not None:
            row.update(getattr(generator, "diagnostics", {}))
        row = _nan_row(
            task,
            status="nonconverged" if isinstance(exc, IPFConvergenceError) else "failed",
            error=f"{type(exc).__name__}: {exc}",
            extra=row,
        )
        row["traceback"] = traceback.format_exc(limit=4)
        return row


def _callable_process_main(func, arg, queue) -> None:
    try:
        queue.put({"ok": True, "result": func(arg)})
    except BaseException as exc:
        queue.put(
            {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=4),
            }
        )


def _probe_process_main(queue) -> None:
    queue.put({"ok": True})


def _start_method_candidates(
    process_start_method: str = "auto",
    *,
    available_methods: list[str] | None = None,
) -> list[str]:
    """Return candidate multiprocessing start methods in preference order."""
    requested = str(process_start_method or "auto").lower()
    if requested not in PROCESS_START_METHOD_CHOICES:
        choices = ", ".join(PROCESS_START_METHOD_CHOICES)
        raise ValueError(
            f"Unknown process start method '{process_start_method}'. Choose {choices}."
        )

    available = set(available_methods or mp.get_all_start_methods())
    if requested != "auto":
        if requested not in available:
            raise ValueError(
                f"Process start method '{requested}' is not available on "
                f"{platform.system() or 'this platform'}."
            )
        return [requested]

    # Prefer methods that do not fork the already-imported parent process. This
    # avoids macOS Objective-C/Torch crashes and is still suitable for Linux.
    preferred = ["forkserver", "spawn", "fork"]
    return [method for method in preferred if method in available]


def _probe_mp_context(method: str, *, timeout_s: float = 10.0) -> None:
    """Verify a context can start a small child and return a payload."""
    ctx = mp.get_context(method)
    queue = ctx.Queue()
    process = ctx.Process(target=_probe_process_main, args=(queue,))
    process.start()
    process.join(timeout=float(timeout_s))
    if process.is_alive():
        _terminate_process(process)
        raise RuntimeError(f"process start method '{method}' probe timed out")

    try:
        payload = _read_process_payload(queue)
    except Empty as exc:
        raise RuntimeError(
            f"process start method '{method}' probe exited with code "
            f"{process.exitcode} without returning a result"
        ) from exc
    if not payload.get("ok"):
        raise RuntimeError(f"process start method '{method}' probe failed")


def resolve_process_start_method(process_start_method: str = "auto") -> str:
    """Resolve and probe the multiprocessing start method for this environment."""
    candidates = _start_method_candidates(process_start_method)
    errors = []
    for method in candidates:
        try:
            _probe_mp_context(method)
            return method
        except Exception as exc:
            errors.append(f"{method}: {type(exc).__name__}: {exc}")
            if process_start_method != "auto":
                break

    detail = "; ".join(errors) if errors else "no start methods available"
    raise RuntimeError(
        f"Could not start a multiprocessing child with "
        f"process_start_method={process_start_method!r}: {detail}"
    )


def _mp_context(process_start_method: str = "auto"):
    return mp.get_context(resolve_process_start_method(process_start_method))


def _terminate_process(process) -> None:
    process.terminate()
    process.join(timeout=5)
    if process.is_alive() and hasattr(process, "kill"):
        process.kill()
        process.join(timeout=5)


def _finish_process(process) -> None:
    """Allow completed workers to release their own threads and subprocesses."""
    process.join(timeout=5)
    if process.is_alive():
        _terminate_process(process)


def _read_process_payload(queue, *, timeout_s: float = 2.0) -> dict:
    return queue.get(timeout=float(timeout_s))


def _row_from_payload(task: dict, payload: dict, *, start_method: str = "") -> dict:
    """Convert a child-process payload into a result row."""
    if payload.get("ok"):
        return payload["result"]

    row = _nan_row(
        task, status="failed", error=payload.get("error", "child process failed")
    )
    row["traceback"] = payload.get("traceback", "")
    if start_method and not row["error"]:
        row["error"] = f"child process failed using start_method={start_method}"
    return row


def _call_with_timeout(
    func,
    arg,
    *,
    timeout_s: float,
    timeout_result,
    process_start_method: str = "auto",
):
    resolved_method = resolve_process_start_method(process_start_method)
    ctx = mp.get_context(resolved_method)
    queue = ctx.Queue()
    process = ctx.Process(target=_callable_process_main, args=(func, arg, queue))
    process.start()
    deadline = perf_counter() + float(timeout_s)

    while process.is_alive():
        remaining = deadline - perf_counter()
        if remaining <= 0:
            _terminate_process(process)
            return timeout_result
        try:
            payload = _read_process_payload(queue, timeout_s=min(0.1, remaining))
        except Empty:
            continue

        _finish_process(process)
        queue.close()
        if payload.get("ok"):
            return payload["result"]
        raise RuntimeError(payload.get("error", "child process failed"))

    try:
        payload = _read_process_payload(queue)
    except Empty as exc:
        raise RuntimeError(
            f"child process exited with code {process.exitcode} without returning "
            f"a result using start_method={resolved_method}"
        ) from exc

    if payload.get("ok"):
        return payload["result"]
    raise RuntimeError(payload.get("error", "child process failed"))


def _timeout_row(task: dict) -> dict:
    return _nan_row(
        task,
        status="timeout",
        error=f"timeout_s={task.get('timeout_s')}",
    )


def run_task_with_timeout(task: dict, *, process_start_method: str = "auto") -> dict:
    timeout_s = float(task.get("timeout_s") or 0)
    if timeout_s <= 0:
        return run_task(task)
    try:
        return _call_with_timeout(
            run_task,
            task,
            timeout_s=timeout_s,
            timeout_result=_timeout_row(task),
            process_start_method=process_start_method,
        )
    except Exception as exc:
        row = _nan_row(task, status="failed", error=f"{type(exc).__name__}: {exc}")
        row["traceback"] = traceback.format_exc(limit=4)
        return row


def _start_task_process(ctx, task: dict, *, start_method: str) -> dict:
    queue = ctx.Queue()
    process = ctx.Process(target=_callable_process_main, args=(run_task, task, queue))
    process.start()
    return {
        "task": task,
        "queue": queue,
        "process": process,
        "started_at": perf_counter(),
        "start_method": start_method,
    }


def _row_from_completed_process(item: dict) -> dict:
    process = item["process"]
    task = item["task"]
    process.join(timeout=0)
    try:
        payload = _read_process_payload(item["queue"])
    except Empty:
        return _nan_row(
            task,
            status="failed",
            error=(
                f"exitcode={process.exitcode}; no result; "
                f"start_method={item.get('start_method', '')}"
            ),
        )

    return _row_from_payload(
        task, payload, start_method=str(item.get("start_method", ""))
    )


def _run_process_tasks(
    tasks: list[dict],
    *,
    workers: int,
    process_start_method: str = "auto",
    progress_callback: Callable[[dict], None] | None = None,
    progress_state: dict | None = None,
    phase: str = "tasks",
) -> list[dict]:
    if not tasks:
        return []
    resolved_method = resolve_process_start_method(process_start_method)
    ctx = mp.get_context(resolved_method)
    pending = list(tasks)
    running: list[dict] = []
    rows: list[dict] = []
    if progress_state is None:
        progress_state = {
            "completed": 0,
            "total": len(tasks),
            "started_at": perf_counter(),
            "status_counts": {},
        }

    while pending or running:
        while pending and len(running) < workers:
            running.append(
                _start_task_process(ctx, pending.pop(0), start_method=resolved_method)
            )

        now = perf_counter()
        for item in running[:]:
            task = item["task"]
            process = item["process"]
            timeout_s = float(task.get("timeout_s") or 0)
            try:
                payload = _read_process_payload(item["queue"], timeout_s=0.001)
            except Empty:
                payload = None

            if payload is not None:
                _finish_process(process)
                item["queue"].close()
                row = _row_from_payload(
                    task, payload, start_method=str(item.get("start_method", ""))
                )
                rows.append(row)
                running.remove(item)
                _emit_progress(
                    progress_callback,
                    progress_state,
                    task=task,
                    row=row,
                    phase=phase,
                    task_seconds=now - item["started_at"],
                )
            elif (
                process.is_alive()
                and timeout_s > 0
                and now - item["started_at"] > timeout_s
            ):
                _terminate_process(process)
                row = _timeout_row(task)
                rows.append(row)
                running.remove(item)
                _emit_progress(
                    progress_callback,
                    progress_state,
                    task=task,
                    row=row,
                    phase=phase,
                    task_seconds=now - item["started_at"],
                )
            elif not process.is_alive():
                row = _row_from_completed_process(item)
                rows.append(row)
                running.remove(item)
                _emit_progress(
                    progress_callback,
                    progress_state,
                    task=task,
                    row=row,
                    phase=phase,
                    task_seconds=now - item["started_at"],
                )

        if pending or running:
            sleep(0.1)

    return rows


def _emit_progress(
    progress_callback: Callable[[dict], None] | None,
    progress_state: dict,
    *,
    task: dict,
    row: dict,
    phase: str,
    task_seconds: float,
) -> None:
    """Update progress counters and call the optional progress callback."""
    status = str(row.get("status", "unknown"))
    status_counts = progress_state.setdefault("status_counts", {})
    status_counts[status] = int(status_counts.get(status, 0)) + 1
    progress_state["completed"] = int(progress_state.get("completed", 0)) + 1
    if progress_callback is None:
        return

    event = {
        "completed": progress_state["completed"],
        "total": progress_state.get("total", progress_state["completed"]),
        "phase": phase,
        "status": status,
        "status_counts": dict(status_counts),
        "elapsed_s": perf_counter() - float(progress_state["started_at"]),
        "task_s": float(task_seconds),
        "task": task,
        "row": row,
    }
    progress_callback(event)


def run_tasks(
    tasks: list[dict],
    *,
    workers: int = 1,
    modern_workers: int = 1,
    ipf_workers: int = 2,
    process_start_method: str = "auto",
    progress_callback: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Run tasks with per-task child-process timeouts."""
    if not tasks:
        return []

    resolved_method = resolve_process_start_method(process_start_method)

    modern_tasks = [task for task in tasks if _get_spec(task).serial_only]
    ipf_tasks = [task for task in tasks if task["method"] == "IPF"]
    classical_tasks = [
        task
        for task in tasks
        if task["method"] != "IPF" and not _get_spec(task).serial_only
    ]
    rows: list[dict] = []
    progress_state = {
        "completed": 0,
        "total": len(tasks),
        "started_at": perf_counter(),
        "status_counts": {},
    }

    if ipf_tasks:
        rows.extend(
            _run_process_tasks(
                ipf_tasks,
                workers=max(1, int(ipf_workers)),
                process_start_method=resolved_method,
                progress_callback=progress_callback,
                progress_state=progress_state,
                phase="ipf",
            )
        )
    if classical_tasks:
        rows.extend(
            _run_process_tasks(
                classical_tasks,
                workers=max(1, int(workers)),
                process_start_method=resolved_method,
                progress_callback=progress_callback,
                progress_state=progress_state,
                phase="parallel",
            )
        )
    if modern_tasks:
        rows.extend(
            _run_process_tasks(
                modern_tasks,
                workers=max(1, int(modern_workers)),
                process_start_method=resolved_method,
                progress_callback=progress_callback,
                progress_state=progress_state,
                phase="modern",
            )
        )
    return rows


def _fieldnames_for_rows(rows: list[dict]) -> list[str]:
    fieldnames = list(CANONICAL_FIELDNAMES)
    for row in rows:
        for key in row:
            if not key.startswith("_") and key not in fieldnames:
                fieldnames.append(key)
    return fieldnames


def write_rows_csv(
    path: os.PathLike[str] | str, rows: list[dict], *, append: bool = False
) -> None:
    """Write rows to CSV with a stable schema, validating append compatibility."""
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = _fieldnames_for_rows(rows)

    mode = "a" if append and path.exists() else "w"
    write_header = mode == "w"
    if mode == "a":
        with path.open(newline="") as handle:
            existing_header = next(csv.reader(handle), [])
        if existing_header != fieldnames:
            raise ValueError(
                f"Cannot append to {path}: existing header does not match the canonical result schema."
            )

    with path.open(mode, newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n"
        )
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def default_output_path(experiment: str, profile: str) -> Path:
    return DEFAULT_OUTPUT_DIR / f"{experiment}_{profile}.csv"
