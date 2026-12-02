"""Published evidence, input integrity and isolated execution contracts."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pandas as pd

from experiments.config import ROOT, load_method_config, output_directory
from experiments.reporting import epc_frequencies
from experiments.runner import build_tasks
from experiments.validation import validate_paper_results
from scripts.make_figures import verify_reference


class ReleaseTests(unittest.TestCase):
    def test_complete_reference_and_input_checksums(self):
        reference = ROOT / "results/reference"
        verify_reference(reference)
        validate_paper_results(reference)
        manifest = json.loads((reference / "manifest.json").read_text())
        for name, expected in manifest["inputs"].items():
            self.assertEqual(
                hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), expected
            )

    def test_published_energy_and_frequency_numbers(self):
        reference = ROOT / "results/reference"
        data = pd.read_csv(reference / "aggregate_decomposition_paper.csv")
        data = data[(data.dataset == "harrow") & (data.preprocessing == "log")]
        bn = data[data.method == "BayesianNet"]
        self.assertEqual(f"{100 * bn.total_contribution.mean():.1f}", "-15.5")
        self.assertEqual(
            f"{100 * bn.aggregate_tail_signed_rel_error.mean():.1f}", "-58.8"
        )
        self.assertTrue((bn.total_contribution < 0).all())
        for method, expected in (("IPF", "8.5"), ("GCopula", "4.9")):
            self.assertEqual(
                f"{100 * data.loc[data.method == method, 'total_contribution'].abs().mean():.1f}",
                expected,
            )
        group = pd.read_csv(reference / "epc_targeting_paper.csv")
        self.assertEqual(
            f"{group.loc[group.method == 'GCopula', 'efg_share_error_pp'].mean():.1f}",
            "27.1",
        )
        frequency = epc_frequencies(
            pd.read_csv(reference / "framing/joint_counts.csv")
        ).set_index("Method")
        self.assertEqual(f"{frequency.loc['Observed', 'E-G']:.1f}", "29.2")
        self.assertEqual(f"{frequency.loc['GCopula', 'E-G']:.1f}", "54.6")

    def test_selected_training_and_domestic_ipf_settings_are_defaults(self):
        for block in load_method_config("paper")["methods"].values():
            self.assertEqual(block["params"]["epochs"], 100)
        for block in load_method_config("smoke")["methods"].values():
            self.assertEqual(block["params"]["epochs"], 1)
        tasks = build_tasks(experiment="real_aggregate", profile="paper")
        for task in tasks:
            if task["method"] == "IPF" and task["dataset"] == "harrow":
                self.assertEqual(task["ipf_bins_requested"], 4)
                self.assertEqual(task["ipf_max_cells"], 2_000_000)
                self.assertEqual(task["ipf_max_iters"], 5000)

    def test_outputs_cannot_target_reference_inputs_or_manuscripts(self):
        for name in (
            "results/reference",
            "data",
            "overleaf",
            "paper-assets",
            "outputs/../overleaf",
        ):
            with self.assertRaises(ValueError):
                output_directory(ROOT / name)
        self.assertEqual(output_directory(ROOT / "outputs/test"), ROOT / "outputs/test")

    def test_bn_seed_is_independent_of_python_hash_seed(self):
        code = """import hashlib
import numpy as np
import pandas as pd
from doppelgen.generators import BayesianNetworkGenerator
rng = np.random.default_rng(17)
root = rng.normal(size=300)
data = pd.DataFrame({"root": root, **{name: root + rng.normal(size=300) for name in ["area", "volume", "intensity", "storeys"]}})
model = BayesianNetworkGenerator(data, {c: {"type": "continuous"} for c in data}, random_state=9)
model.fit()
print(hashlib.sha256(model.generate_samples(100).to_csv(index=False).encode()).hexdigest())
"""
        outputs = []
        for seed in ("1", "99"):
            env = {
                **os.environ,
                "PYTHONHASHSEED": seed,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            }
            outputs.append(
                subprocess.check_output(
                    [sys.executable, "-B", "-c", code], cwd=ROOT, env=env, text=True
                ).strip()
            )
        self.assertEqual(outputs[0], outputs[1])

    def test_incomplete_grid_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            data = pd.read_csv(ROOT / "results/reference/real_aggregate_paper.csv")
            data.iloc[:-1].to_csv(
                Path(directory) / "real_aggregate_paper.csv", index=False
            )
            with self.assertRaisesRegex(ValueError, "Incomplete or different"):
                validate_paper_results(directory)
