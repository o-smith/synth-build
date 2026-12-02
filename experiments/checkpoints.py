"""Content-addressed, atomic experiment checkpoints and seed-preserving filters."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .datasets import HARROW_PATH, NON_DOMESTIC_PATHS

ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION_FILES = [
    "doppelgen/_ipfalgs.py",
    "doppelgen/generators.py",
    "doppelgen/base.py",
    "doppelgen/_statfuncs.py",
    "doppelgen/testdata.py",
    "experiments/datasets.py",
    "experiments/metrics.py",
    "experiments/methods.py",
    "experiments/runner.py",
    "doppelgen/_transformer_base.py",
    "experiments/framing.py",
    "experiments/config.py",
    "experiments/reporting.py",
    "config/experiments.json",
    "config/methods.json",
    "pyproject.toml",
    "poetry.lock",
]


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(tasks):
    paths = {ROOT / path for path in IMPLEMENTATION_FILES}
    for task in tasks:
        if task["dataset"] == "harrow":
            paths.add(HARROW_PATH)
        elif task["dataset"] in NON_DOMESTIC_PATHS:
            paths.add(NON_DOMESTIC_PATHS[task["dataset"]])
    return {str(p.relative_to(ROOT)): file_hash(p) for p in sorted(paths)}


def digest_json(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def task_id(task):
    # Includes all conditions, seeds, algorithm settings and embedded method config.
    return digest_json(task)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def filter_tasks(tasks, *, methods=None, datasets=None, preprocessing=None):
    """Call AFTER building canonical tasks, so filtering cannot change seeds."""
    selections = {
        "method": methods,
        "dataset": datasets,
        "preprocessing": preprocessing,
    }
    for key, wanted in selections.items():
        if wanted:
            unknown = set(wanted) - {t.get(key) for t in tasks}
            if unknown:
                raise ValueError(f"Unknown {key} selection: {sorted(unknown)}")
    return [
        t
        for t in tasks
        if all(not wanted or t.get(key) in wanted for key, wanted in selections.items())
    ]


class Checkpoints:
    def __init__(self, directory, provenance):
        self.directory = Path(directory)
        self.provenance = provenance
        self.provenance_id = digest_json(provenance)

    def path(self, task):
        return self.directory / f"{task_id(task)}.json"

    def read(self, task):
        path = self.path(task)
        if not path.exists():
            return None
        saved = json.loads(path.read_text())
        if saved["task"] != task or saved["provenance_id"] != self.provenance_id:
            raise ValueError(
                f"Incompatible checkpoint {path}; use a new output directory"
            )
        return saved

    def save(self, event):
        atomic_json(
            self.path(event["task"]),
            {
                "task": event["task"],
                "row": event["row"],
                "task_s": event["task_s"],
                "provenance_id": self.provenance_id,
            },
        )

    def pending(self, tasks, *, resume=True, retry_failed=False):
        pending = []
        for task in tasks:
            saved = self.read(task)
            if saved is None:
                pending.append(task)
            elif not resume:
                raise ValueError(
                    f"Checkpoint already exists: {self.path(task)}; use --resume"
                )
            elif retry_failed and saved["row"]["status"] not in {"ok", "skipped"}:
                pending.append(task)
        return pending

    def rows(self, tasks):
        rows = []
        for task in tasks:
            saved = self.read(task)
            if saved is None:
                raise ValueError(f"Missing checkpoint for {task_id(task)}")
            rows.append(saved["row"])
        return rows
