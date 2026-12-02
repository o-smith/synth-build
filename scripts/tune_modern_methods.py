#!/usr/bin/env python
"""Tune CPU-constrained CTGAN and Transformer configs for paper experiments."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
for _name in THREAD_ENV_VARS:
    os.environ[_name] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-doppelgen")

import optuna

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.resources import configure_cpu_threads  # noqa: E402
from experiments.config import output_directory
from experiments.runner import (  # noqa: E402
    DEFAULT_SMOKE_IPF_MAX_CELLS,
    STUDENT_T_DEFAULT_ALPHA,
    STUDENT_T_DEFAULT_K,
    STUDENT_T_DEFAULT_MEAN_SCALE,
    STUDENT_T_DEFAULT_RHO,
    STUDENT_T_SELECTED_NUS,
    resolve_process_start_method,
    run_task_with_timeout,
)

OUTPUT_DIR = REPO_ROOT / "outputs" / "tuning"
OBJECTIVE_NAME = "mean(mean_ks + E_tail_plus + E_corr / dim)"
METHOD_NAMES = {
    "ctgan": "CTGAN",
    "transformer": "Transformer",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["smoke", "paper"], default="smoke")
    parser.add_argument(
        "--method", choices=["ctgan", "transformer", "all"], default="all"
    )
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260428)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--process-start-method",
        choices=["auto", "fork", "forkserver", "spawn"],
        default="auto",
        help=(
            "Multiprocessing start method for tuning child processes. "
            "'auto' prefers forkserver, then spawn, then fork."
        ),
    )
    return parser.parse_args()


def _profile_tuning_settings(profile: str) -> dict[str, Any]:
    if profile == "smoke":
        return {
            "n_samples": 80,
            "dim": 5,
            "anchors": [{"anchor": "nu_2.8", "nu": 2.8}],
            "K": STUDENT_T_DEFAULT_K,
            "rho": STUDENT_T_DEFAULT_RHO,
            "alpha": STUDENT_T_DEFAULT_ALPHA,
            "mean_scale": STUDENT_T_DEFAULT_MEAN_SCALE,
            "trials": 2,
            "timeout_s": 300,
        }
    if profile == "paper":
        return {
            "n_samples": 1000,
            "dim": 5,
            "anchors": [
                {"anchor": f"nu_{nu:g}", "nu": float(nu)}
                for nu in STUDENT_T_SELECTED_NUS
            ],
            "K": STUDENT_T_DEFAULT_K,
            "rho": STUDENT_T_DEFAULT_RHO,
            "alpha": STUDENT_T_DEFAULT_ALPHA,
            "mean_scale": STUDENT_T_DEFAULT_MEAN_SCALE,
            "trials": 50,
            "timeout_s": 1800,
        }
    raise ValueError(f"Unknown profile '{profile}'.")


def _ctgan_params(trial: optuna.Trial, profile: str) -> dict[str, Any]:
    epochs = [1, 2] if profile == "smoke" else [25, 50, 100]
    batch_sizes = [50] if profile == "smoke" else [50, 100, 200]
    dim_options = {
        "32x32": (32, 32),
        "64x64": (64, 64),
        "64x32": (64, 32),
        "128x64": (128, 64),
        "128x128": (128, 128),
    }
    generator_dim = dim_options[
        trial.suggest_categorical("generator_dim", list(dim_options))
    ]
    discriminator_dim = dim_options[
        trial.suggest_categorical("discriminator_dim", list(dim_options))
    ]
    return {
        "epochs": trial.suggest_categorical("epochs", epochs),
        "batch_size": trial.suggest_categorical("batch_size", batch_sizes),
        "pac": 1,
        "embedding_dim": trial.suggest_categorical("embedding_dim", [32, 64, 128]),
        "generator_dim": generator_dim,
        "discriminator_dim": discriminator_dim,
        "verbose": False,
        "cuda": False,
    }


def _transformer_params(trial: optuna.Trial, profile: str) -> dict[str, Any]:
    epochs = [1, 2] if profile == "smoke" else [20, 50, 100]
    model_pairs = {
        "32x2": (32, 2),
        "64x4": (64, 4),
        "96x4": (96, 4),
        "128x4": (128, 4),
        "192x4": (192, 4),
    }
    d_model, nhead = model_pairs[
        trial.suggest_categorical("model_pair", list(model_pairs))
    ]
    return {
        "min_bins": 2,
        "max_bins": trial.suggest_categorical("max_bins", [25, 50, 100]),
        "d_model": d_model,
        "nhead": nhead,
        "num_layers": trial.suggest_int("num_layers", 1, 4),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "epochs": trial.suggest_categorical("epochs", epochs),
        "mask_prob": trial.suggest_categorical("mask_prob", [0.15, 0.25, 0.35, 0.45]),
        "lr": trial.suggest_categorical("lr", [1e-3, 5e-4, 2e-4]),
        "dropout": trial.suggest_categorical("dropout", [0.1, 0.2, 0.3]),
        "verbose": False,
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


def _task_for_anchor(
    *,
    method_name: str,
    params: dict[str, Any],
    profile: str,
    settings: dict[str, Any],
    seed: int,
    trial_number: int,
    anchor_index: int,
    anchor: dict[str, Any],
) -> dict[str, Any]:
    return {
        "experiment": "modern_tuning",
        "profile": profile,
        "dataset": "student_t",
        "anchor": anchor["anchor"],
        "run": 0,
        "method": method_name,
        "dataset_seed": seed + anchor_index * 1000,
        "sample_seed": seed + anchor_index * 1000,
        "geometry_seed": seed + 910_000,
        "model_seed": seed + trial_number * 10000 + anchor_index,
        "requested_n": settings["n_samples"],
        "source_n": settings["n_samples"],
        "n_samples": settings["n_samples"],
        "dim": settings["dim"],
        "nu": float(anchor["nu"]),
        "K": int(settings["K"]),
        "rho": float(settings["rho"]),
        "alpha": float(settings["alpha"]),
        "mean_scale": float(settings["mean_scale"]),
        "geometry_dim": settings["dim"],
        "tail_index": float(1.0 / float(anchor["nu"])),
        "n_categorical_axes": 0,
        "timeout_s": settings["timeout_s"],
        "ipf_max_cells": DEFAULT_SMOKE_IPF_MAX_CELLS,
        "include_ctgan": method_name == "CTGAN",
        "include_transformer": method_name == "Transformer",
        "method_config": {"methods": {method_name: {"params": params}}},
    }


def _score_row(row: dict[str, Any]) -> float:
    if row.get("status") != "ok":
        return 1_000_000.0
    try:
        mean_ks = float(row["mean_ks"])
        e_tail = float(row["E_tail_plus"])
        e_corr = float(row["E_corr"]) / max(1.0, float(row["dim"]))
    except Exception:
        return 1_000_000.0
    score = mean_ks + e_tail + e_corr
    return score if math.isfinite(score) else 1_000_000.0


def _suggest_params(method: str, trial: optuna.Trial, profile: str) -> dict[str, Any]:
    if method == "ctgan":
        return _ctgan_params(trial, profile)
    if method == "transformer":
        return _transformer_params(trial, profile)
    raise ValueError(f"Unknown method '{method}'.")


def tune_method(
    method: str,
    *,
    profile: str,
    trials: int,
    seed: int,
    process_start_method: str = "auto",
) -> dict[str, Any]:
    settings = _profile_tuning_settings(profile)
    method_name = METHOD_NAMES[method]
    trial_records = []

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(method, trial, profile)
        trial.set_user_attr("resolved_params", _jsonable(params))
        print(
            "tuning_trial_start "
            f"method={method_name} profile={profile} "
            f"trial={trial.number + 1}/{trials} params={json.dumps(_jsonable(params), sort_keys=True)}",
            flush=True,
        )
        scores = []
        rows = []
        for anchor_index, anchor in enumerate(settings["anchors"]):
            print(
                "tuning_anchor_start "
                f"method={method_name} trial={trial.number + 1}/{trials} "
                f"anchor={anchor['anchor']} nu={anchor['nu']} K={settings['K']}",
                flush=True,
            )
            task = _task_for_anchor(
                method_name=method_name,
                params=params,
                profile=profile,
                settings=settings,
                seed=seed,
                trial_number=trial.number,
                anchor_index=anchor_index,
                anchor=anchor,
            )
            row = run_task_with_timeout(task, process_start_method=process_start_method)
            score = _score_row(row)
            rows.append(
                {
                    "anchor": anchor["anchor"],
                    "status": row.get("status"),
                    "error": row.get("error", ""),
                    "score": score,
                }
            )
            scores.append(score)
            print(
                "tuning_anchor_done "
                f"method={method_name} trial={trial.number + 1}/{trials} "
                f"anchor={anchor['anchor']} status={row.get('status')} "
                f"score={score:.6g} error={row.get('error', '')}",
                flush=True,
            )
        value = float(sum(scores) / len(scores))
        trial_records.append(
            {
                "number": trial.number,
                "value": value,
                "params": _jsonable(params),
                "rows": rows,
            }
        )
        print(
            "tuning_trial_done "
            f"method={method_name} profile={profile} "
            f"trial={trial.number + 1}/{trials} value={value:.6g}",
            flush=True,
        )
        return value

    sampler = optuna.samplers.TPESampler(seed=seed + (0 if method == "ctgan" else 1000))
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=trials, n_jobs=1, gc_after_trial=True)

    best_params = study.best_trial.user_attrs["resolved_params"]
    return {
        "params": best_params,
        "score": float(study.best_value),
        "trials": trial_records,
    }


def main() -> int:
    args = parse_args()
    configure_cpu_threads(1)

    settings = _profile_tuning_settings(args.profile)
    trials = args.trials if args.trials is not None else settings["trials"]
    methods = ["ctgan", "transformer"] if args.method == "all" else [args.method]
    output = args.output or OUTPUT_DIR / f"modern_method_config_{args.profile}.json"
    output_directory(output.parent)
    if output.exists():
        raise ValueError(f"Output already exists: {output}; choose a new output file")
    resolved_start_method = resolve_process_start_method(args.process_start_method)
    print(f"process_start_method={resolved_start_method}")

    result = {
        "profile": args.profile,
        "seed": args.seed,
        "trials_per_method": trials,
        "objective": OBJECTIVE_NAME,
        "process_start_method": resolved_start_method,
        "methods": {},
    }
    for method in methods:
        result["methods"][METHOD_NAMES[method]] = tune_method(
            method,
            profile=args.profile,
            trials=trials,
            seed=args.seed,
            process_start_method=resolved_start_method,
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
