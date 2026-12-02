import tempfile
import unittest
import numpy as np
import pandas as pd
from experiments.checkpoints import Checkpoints, filter_tasks, task_id
from experiments.metrics import (
    direct_decomposition,
    observed_aggregate_stats,
    recover_decomposition,
    epc_targeting_metrics,
)
from experiments.runner import build_tasks


class MetricTests(unittest.TestCase):
    def test_exact_decomposition_with_ties_and_empty_tail(self):
        for real, synthetic in [
            (np.array([1.0, 2, 3, 4, 40]), np.array([1.0, 2, 3, 4, 20])),
            (np.ones(10), np.array([1.0] * 9 + [5.0])),
        ]:
            obs = observed_aggregate_stats(real)
            direct = direct_decomposition(real, synthetic)
            tail_sum = synthetic[synthetic > obs["observed_tail_threshold"]].sum()
            tail_error = (tail_sum - obs["observed_tail_total"]) / (
                abs(obs["observed_tail_total"]) + 1e-12
            )
            recovered = recover_decomposition(
                direct["total_contribution"], tail_error, obs
            )
            self.assertAlmostEqual(
                recovered["tail_contribution"], direct["tail_contribution"]
            )
            self.assertAlmostEqual(
                recovered["body_contribution"] + recovered["tail_contribution"],
                direct["total_contribution"],
            )
        self.assertEqual(
            observed_aggregate_stats(np.ones(10))["observed_tail_total"], 0
        )

    def test_targeting_uses_energy_group_and_percentage_point_units(self):
        real = pd.DataFrame(
            {
                "a": [10.0, 20.0, 30.0],
                "i": [2.0, 3.0, 4.0],
                "current_energy_rating": ["D", "E", "G"],
            }
        )
        synth = pd.DataFrame(
            {
                "a": [10.0, 20.0, 30.0],
                "i": [2.0, 3.0, 4.0],
                "current_energy_rating": ["D", "D", "G"],
            }
        )
        info = {"area_col": "a", "intensity_col": "i"}
        result = epc_targeting_metrics(real, synth, info)
        self.assertEqual(result["observed_efg_energy"], 180.0)
        self.assertAlmostEqual(result["efg_energy_relative_error"], -1 / 3)
        self.assertAlmostEqual(result["efg_share_error_pp"], -30.0)
        # Identical overall totals do not imply correct allocation across groups.
        self.assertEqual(
            result["observed_energy_total"], result["synthetic_energy_total"]
        )
        real["current_energy_rating"] = "A"
        self.assertTrue(
            np.isnan(
                epc_targeting_metrics(real, synth, info)["efg_energy_relative_error"]
            )
        )

    def test_filters_do_not_reassign_model_seeds(self):
        tasks = build_tasks(experiment="real_aggregate", profile="smoke")
        filtered = filter_tasks(
            tasks,
            methods=["Vine", "BayesianNet"],
            datasets=["harrow"],
            preprocessing=["log"],
        )
        self.assertEqual(len(filtered), 2)
        for task in filtered:
            self.assertIn(task, tasks)
            self.assertEqual(
                task["model_seed"] - task["dataset_seed"],
                {"Vine": 102, "BayesianNet": 103}[task["method"]],
            )
        with self.assertRaises(ValueError):
            filter_tasks(tasks, methods=["Typo"])

    def test_checkpoint_resume_rejects_incompatible_inputs_and_retries_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            task = {"dataset": "harrow", "method": "IPF", "model_seed": 1}
            store = Checkpoints(directory, {"data": "abc"})
            store.save({"task": task, "row": {"status": "timeout"}, "task_s": 300})
            self.assertEqual(store.pending([task]), [])
            self.assertEqual(store.pending([task], retry_failed=True), [task])
            self.assertNotEqual(task_id(task), task_id({**task, "model_seed": 2}))
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                Checkpoints(directory, {"data": "changed"}).read(task)
            with self.assertRaises(ValueError):
                store.rows([{**task, "model_seed": 2}])
