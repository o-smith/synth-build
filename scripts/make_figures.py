#!/usr/bin/env python
"""Regenerate the current paper figures and frequency table without fitting models."""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-doppelgen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.checkpoints import file_hash
from experiments.config import output_directory
from experiments.reporting import write_summary_tables
from experiments.validation import validate_paper_results
from scripts.benchmark_plots import (
    make_real_aggregate,
    make_student_t_continuations,
    make_student_t_nu_composite,
)
from scripts.framing_reporting import audit_figure, concentration_figure
from scripts.paper_reporting import headline, targeting


def verify_reference(source):
    manifest = source / "manifest.json"
    if (
        source.resolve() == (ROOT / "results/reference").resolve()
        and not manifest.exists()
    ):
        raise ValueError("Reference manifest is missing")
    if manifest.exists():
        for name, expected in json.loads(manifest.read_text())["files"].items():
            if file_hash(source / name) != expected:
                raise ValueError(f"Reference result changed: {name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/reference")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/figures")
    args = parser.parse_args(argv)
    output = output_directory(args.output_dir)
    source = args.results.resolve()
    verify_reference(source)
    validate_paper_results(source)
    # These figures describe complete paper runs, not smoke tests or filtered subsets.
    for name in (
        "real_aggregate",
        "student_t_nu_sweep",
        "student_t_n_continuation",
        "student_t_dim_continuation",
        "student_t_rho_continuation",
        "aggregate_decomposition",
        "epc_targeting",
    ):
        if not (source / f"{name}_paper.csv").exists():
            raise ValueError(f"Missing complete paper results: {name}")
    output.mkdir(parents=True, exist_ok=True)
    headline("paper", source, output)
    targeting("paper", source, output)
    make_real_aggregate("paper", output, experiment_dir=source)
    make_student_t_nu_composite("paper", output, experiment_dir=source)
    make_student_t_continuations("paper", output, experiment_dir=source)
    concentration_figure(source / "framing", output, include_pairing=False)
    audit_figure(source / "framing", output)
    write_summary_tables(source, output / "tables")
    print(f"Nine figures and summary tables written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
