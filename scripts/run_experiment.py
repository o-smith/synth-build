#!/usr/bin/env python
"""Run the published experiments or a small check of the same workflow."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-doppelgen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.checkpoints import Checkpoints, atomic_json, filter_tasks, fingerprint
from experiments.config import EXPERIMENTS, load_method_config, output_directory
from experiments.reporting import analyse_inputs, write_experiment_results
from experiments.runner import build_tasks, run_tasks


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["all", *EXPERIMENTS], default="all")
    parser.add_argument("--profile", choices=["smoke", "paper"], default="smoke")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=20260428)
    parser.add_argument("--method-config", type=Path)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["IPF", "GCopula", "Vine", "BayesianNet", "CTGAN", "Transformer"],
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["harrow", "hospitality", "shop", "warehouse", "student_t"],
    )
    parser.add_argument("--preprocessing", nargs="+", choices=["log", "physical"])
    parser.add_argument(
        "--runs",
        nargs="+",
        type=int,
        help="Zero-based replicate indices; filtering preserves seeds.",
    )
    parser.add_argument("--nus", nargs="+", type=float)
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Concurrent non-IPF classical fits (default: 4).",
    )
    parser.add_argument("--ipf-workers", type=int, default=1)
    parser.add_argument("--modern-workers", type=int, default=1)
    parser.add_argument(
        "--process-start-method",
        choices=["auto", "fork", "forkserver", "spawn"],
        default="auto",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if min(args.workers, args.ipf_workers, args.modern_workers) < 1:
        parser.error("Worker counts must be positive")
    if args.retry_failed and not args.resume:
        parser.error("--retry-failed requires --resume")
    return args


def selected_tasks(args, experiment):
    tasks = build_tasks(
        experiment=experiment,
        profile=args.profile,
        seed=args.seed,
        method_config=load_method_config(args.profile, args.method_config),
    )
    tasks = filter_tasks(tasks, methods=args.methods)
    # Filters can intentionally exclude an entire experiment in an 'all' run.
    for field, selected in (
        ("dataset", args.datasets),
        ("preprocessing", args.preprocessing),
        ("run", args.runs),
        ("nu", args.nus),
    ):
        if selected is not None:
            tasks = [t for t in tasks if t.get(field) in selected]
    return tasks


def main(argv=None):
    args = parse_args(argv)
    output = output_directory(args.output_dir or ROOT / "outputs" / args.profile)
    experiments = EXPERIMENTS if args.experiment == "all" else (args.experiment,)
    batches = {name: selected_tasks(args, name) for name in experiments}
    batches = {name: tasks for name, tasks in batches.items() if tasks}
    if not batches:
        raise ValueError("No tasks match the requested filters")
    if args.dry_run:
        print(
            json.dumps(
                {
                    "output": str(output),
                    "tasks": {name: len(tasks) for name, tasks in batches.items()},
                },
                indent=2,
            )
        )
        return 0
    output.mkdir(parents=True, exist_ok=True)
    failed = False
    for name, tasks in batches.items():
        manifest_path = output / f"{name}.manifest.json"
        provenance = fingerprint(tasks)
        manifest = {"provenance": provenance, "tasks": tasks}
        if manifest_path.exists():
            if not args.resume:
                raise ValueError(
                    f"Run exists: {manifest_path}; use --resume or a new output directory"
                )
            if json.loads(manifest_path.read_text()) != manifest:
                raise ValueError(
                    "Run settings, inputs or code changed; choose a new output directory"
                )
        checkpoints = Checkpoints(output / "checkpoints" / name, provenance)
        pending = checkpoints.pending(
            tasks, resume=args.resume, retry_failed=args.retry_failed
        )
        atomic_json(manifest_path, manifest)
        print(f"{name}: {len(pending)} pending / {len(tasks)} tasks", flush=True)

        def on_progress(event):
            checkpoints.save(event)
            task, row = event["task"], event["row"]
            print(
                f"{event['completed']}/{len(pending)} {task['method']} {task['dataset']} "
                f"run={task['run']} status={row['status']} seconds={event['task_s']:.1f}",
                flush=True,
            )

        run_tasks(
            pending,
            workers=args.workers,
            ipf_workers=args.ipf_workers,
            modern_workers=args.modern_workers,
            process_start_method=args.process_start_method,
            progress_callback=on_progress,
        )
        rows = checkpoints.rows(tasks)
        write_experiment_results(output, name, args.profile, rows)
        failed |= any(r["status"] not in {"ok", "skipped"} for r in rows)
    analyse_inputs(output)
    print(f"Results: {output}", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
