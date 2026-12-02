import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from doppelgen.testdata import (
    construct_fixed_student_t_geometry,
    construct_fixed_student_t_mix,
    fixed_student_t_scale_matrices,
)
from experiments.datasets import (
    fixed_student_t_dataset,
    harrow_dataset,
    non_domestic_dataset,
)
from experiments.methods import method_specs
from experiments.runner import (
    STUDENT_T_DEFAULT_K,
    STUDENT_T_NU_GRID,
    STUDENT_T_RHO_VALUES,
    STUDENT_T_SELECTED_NUS,
    _call_with_timeout,
    _load_task_dataset,
    _read_process_payload,
    _start_method_candidates,
    build_tasks,
    estimate_ipf_cells,
    resolve_ipf_fit_params,
    resolve_process_start_method,
    run_tasks,
    write_rows_csv,
)
from scripts.tune_modern_methods import (
    _ctgan_params,
    _profile_tuning_settings,
    _score_row,
    _transformer_params,
)


def _write_after_result(path):
    from multiprocessing.util import Finalize

    Finalize(None, _finish_marker, args=(path,), exitpriority=0)
    return "complete"


def _finish_marker(path):
    time.sleep(0.2)
    Path(path).write_text("clean shutdown")


class ExperimentTests(unittest.TestCase):
    def test_worker_shutdown_completes_after_returning_result(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "finished"
            result = _call_with_timeout(
                _write_after_result, str(marker), timeout_s=10, timeout_result="timeout"
            )
            self.assertEqual(result, "complete")
            self.assertEqual(marker.read_text(), "clean shutdown")

    def test_fixed_student_t_geometry_is_seeded_and_reusable(self):
        first = construct_fixed_student_t_geometry(
            dim=5, K=8, alpha=0.1, mean_scale=4.0, random_state=123
        )
        second = construct_fixed_student_t_geometry(
            dim=5, K=8, alpha=0.1, mean_scale=4.0, random_state=123
        )

        np.testing.assert_allclose(first.weights, second.weights)
        np.testing.assert_allclose(first.means, second.means)
        np.testing.assert_allclose(first.scales, second.scales)
        np.testing.assert_allclose(first.base_correlation, second.base_correlation)
        self.assertAlmostEqual(first.K_eff, second.K_eff)

    def test_fixed_student_t_nu_changes_samples_not_geometry(self):
        kwargs = dict(
            n=50,
            dim=5,
            K=8,
            geometry_seed=123,
            sample_seed=456,
            geometry_dim=5,
        )
        low_nu = construct_fixed_student_t_mix(nu=1.4, **kwargs)
        high_nu = construct_fixed_student_t_mix(nu=10.0, **kwargs)
        geometry = construct_fixed_student_t_geometry(dim=5, K=8, random_state=123)

        self.assertEqual(low_nu.shape, high_nu.shape)
        self.assertFalse(low_nu.equals(high_nu))
        self.assertAlmostEqual(
            geometry.K_eff,
            construct_fixed_student_t_geometry(dim=5, K=8, random_state=123).K_eff,
        )

    def test_fixed_student_t_rho_controls_scale_correlation(self):
        geometry = construct_fixed_student_t_geometry(dim=4, K=8, random_state=123)
        independent = fixed_student_t_scale_matrices(geometry, rho=0.0)
        dependent = fixed_student_t_scale_matrices(geometry, rho=0.75)

        self.assertTrue(
            np.allclose(
                independent[0],
                np.diag(np.diag(independent[0])),
            )
        )
        self.assertGreater(
            np.abs(dependent[0] - np.diag(np.diag(dependent[0]))).sum(), 0
        )

    def test_fixed_student_t_dataset_returns_metadata(self):
        data, data_type_info, metadata = fixed_student_t_dataset(
            n_samples=20,
            dim=3,
            nu=2.8,
            K=8,
            rho=0.75,
            alpha=0.1,
            mean_scale=4.0,
            geometry_seed=123,
            sample_seed=456,
            geometry_dim=5,
            n_categorical_axes=1,
        )

        self.assertEqual(len(data), 20)
        self.assertEqual(data_type_info["Dim0"]["type"], "categorical_unordered")
        self.assertEqual(data_type_info["Dim1"]["type"], "continuous")
        self.assertEqual(metadata["geometry_seed"], 123)
        self.assertEqual(metadata["sample_seed"], 456)
        self.assertEqual(metadata["geometry_dim"], 5)
        self.assertGreater(metadata["K_eff"], 1.0)

    def test_harrow_dataset_adds_log_aggregate_columns(self):
        data, data_type_info, aggregate_info = harrow_dataset(
            preprocessing="log",
            n_samples=25,
            random_state=123,
        )

        self.assertEqual(len(data), 25)
        self.assertIn("log_energy_intensity", data.columns)
        self.assertNotIn("log_energy_total_proxy", data.columns)
        self.assertEqual(
            data_type_info["current_energy_rating"]["type"], "categorical_ordered"
        )
        self.assertEqual(aggregate_info["area_transform"], "pow10")
        self.assertEqual(aggregate_info["intensity_col"], "log_energy_intensity")

    def test_harrow_product_scores_area_weighted_energy_intensity(self):
        log_data, _, log_aggregate = harrow_dataset(
            preprocessing="log",
            n_samples=25,
            random_state=123,
        )
        physical_data, _, physical_aggregate = harrow_dataset(
            preprocessing="physical",
            n_samples=25,
            random_state=123,
        )

        log_product = (
            10 ** log_data[log_aggregate["area_col"]]
            * 10 ** log_data[log_aggregate["intensity_col"]]
        )
        physical_product = (
            physical_data[physical_aggregate["area_col"]]
            * physical_data[physical_aggregate["intensity_col"]]
        )

        self.assertGreater(
            log_product.sum(), (10 ** log_data["log_energy_intensity"]).sum()
        )
        self.assertGreater(
            physical_product.sum(), physical_data["energy_intensity"].sum()
        )

    def test_non_domestic_dataset_builds_log_and_physical_floor_area_targets(self):
        log_data, log_info, log_aggregate = non_domestic_dataset(
            "shop",
            preprocessing="log",
            n_samples=50,
            random_state=123,
        )
        physical_data, physical_info, physical_aggregate = non_domestic_dataset(
            "shop",
            preprocessing="physical",
            n_samples=50,
            random_state=123,
        )

        self.assertEqual(len(log_data), 50)
        self.assertEqual(len(physical_data), 50)
        self.assertIn("log_floor_area", log_data.columns)
        self.assertIn("floor_area", physical_data.columns)
        self.assertEqual(log_info["carbe_activity"]["type"], "categorical_unordered")
        self.assertEqual(physical_info["floor_area"]["type"], "continuous")
        self.assertEqual(log_aggregate["aggregate_target"], "floor_area")
        self.assertEqual(log_aggregate["aggregate_transform"], "pow10")
        self.assertEqual(physical_aggregate["aggregate_transform"], "identity")
        self.assertTrue((physical_data["floor_area"] > 0).all())
        self.assertAlmostEqual(
            float((10 ** log_data["log_floor_area"]).sum()),
            float(physical_data["floor_area"].sum()),
        )

    def test_paper_student_t_nu_sweep_varies_only_nu(self):
        tasks = build_tasks(
            experiment="student_t_nu_sweep",
            profile="paper",
            seed=123,
        )

        self.assertEqual(len(tasks), 100 * len(STUDENT_T_NU_GRID) * 6)
        self.assertEqual(sorted({task["nu"] for task in tasks}), STUDENT_T_NU_GRID)
        self.assertEqual({task["K"] for task in tasks}, {STUDENT_T_DEFAULT_K})
        self.assertEqual({task["rho"] for task in tasks}, {0.75})
        self.assertEqual(len({task["geometry_seed"] for task in tasks}), 1)

    def test_student_t_n_continuation_tasks_are_nested_by_seed(self):
        tasks = build_tasks(
            experiment="student_t_n_continuation",
            profile="paper",
            seed=123,
        )

        self.assertEqual(len(tasks), 10 * 3 * 4 * 6)
        self.assertEqual(sorted({task["nu"] for task in tasks}), STUDENT_T_SELECTED_NUS)
        self.assertEqual({task["source_n"] for task in tasks}, {3000})

        grouped = {}
        for task in tasks:
            grouped.setdefault((task["run"], task["nu"]), set()).add(
                task["sample_seed"]
            )
        self.assertTrue(all(len(seeds) == 1 for seeds in grouped.values()))

    def test_student_t_dim_continuation_uses_nested_max_geometry(self):
        tasks = build_tasks(
            experiment="student_t_dim_continuation",
            profile="paper",
            seed=123,
        )

        self.assertEqual({task["dim"] for task in tasks}, {4, 8, 12, 16})
        self.assertEqual({task["geometry_dim"] for task in tasks}, {16})

        ipf_tasks = [
            task
            for task in tasks
            if task["method"] == "IPF" and task["run"] == 0 and task["nu"] == 1.4
        ]
        small = next(task for task in ipf_tasks if task["dim"] == 4)
        large = next(task for task in ipf_tasks if task["dim"] == 8)
        small_data, _, _ = _load_task_dataset(small)
        large_data, _, _ = _load_task_dataset(large)
        pd.testing.assert_frame_equal(small_data, large_data.iloc[:, :4])

    def test_student_t_rho_continuation_uses_rho_grid(self):
        tasks = build_tasks(
            experiment="student_t_rho_continuation",
            profile="paper",
            seed=123,
        )

        self.assertEqual(sorted({task["rho"] for task in tasks}), STUDENT_T_RHO_VALUES)
        self.assertEqual(sorted({task["nu"] for task in tasks}), STUDENT_T_SELECTED_NUS)

    def test_smoke_real_aggregate_covers_harrow_and_non_domestic_datasets(self):
        tasks = build_tasks(
            experiment="real_aggregate",
            profile="smoke",
            seed=123,
        )

        self.assertEqual(len(tasks), 48)
        self.assertEqual(
            {task["dataset"] for task in tasks},
            {"harrow", "hospitality", "shop", "warehouse"},
        )
        self.assertEqual(
            {task["preprocessing"] for task in tasks},
            {"log", "physical"},
        )

    def test_paper_real_aggregate_row_count(self):
        tasks = build_tasks(
            experiment="real_aggregate",
            profile="paper",
            seed=123,
        )

        self.assertEqual(len(tasks), 960)

    def test_ipf_cell_estimator_and_budget_skip(self):
        data, data_type_info, _ = harrow_dataset(
            preprocessing="log",
            n_samples=120,
            random_state=123,
        )

        cells_8 = estimate_ipf_cells(data, data_type_info, 8)
        cells_4 = estimate_ipf_cells(data, data_type_info, 4)
        fit_params, metadata = resolve_ipf_fit_params(
            {"max_bins": 8},
            data,
            data_type_info,
            max_cells=cells_8,
            min_bins=4,
        )

        self.assertEqual(fit_params["max_bins"], 8)
        self.assertEqual(metadata["ipf_bins_requested"], 8)
        self.assertEqual(metadata["ipf_bins_min"], 4)
        self.assertEqual(metadata["ipf_bins_used"], 8)

        fit_params, metadata = resolve_ipf_fit_params(
            {"max_bins": 8},
            data,
            data_type_info,
            max_cells=cells_4,
            min_bins=4,
        )

        self.assertEqual(fit_params["max_bins"], 4)
        self.assertEqual(metadata["ipf_bins_used"], 4)

        fit_params, metadata = resolve_ipf_fit_params(
            {"max_bins": 8},
            data,
            data_type_info,
            max_cells=cells_4 - 1,
            min_bins=4,
        )

        self.assertIsNone(fit_params)
        self.assertEqual(metadata["ipf_cells_estimated"], cells_4)

    def test_write_rows_csv_rejects_append_schema_mismatch(self):
        path = Path(tempfile.gettempdir()) / "doppelgen_schema_mismatch.csv"
        if path.exists():
            path.unlink()

        write_rows_csv(path, [{"experiment": "x", "method": "A"}])
        with self.assertRaises(ValueError):
            write_rows_csv(
                path, [{"experiment": "x", "method": "A", "extra": 1}], append=True
            )

    def test_call_with_timeout_returns_timeout_result(self):
        result = _call_with_timeout(
            time.sleep,
            0.5,
            timeout_s=0.05,
            timeout_result={"status": "timeout"},
        )

        self.assertEqual(result["status"], "timeout")

    def test_process_payload_reader_uses_blocking_get(self):
        class FakeQueue:
            def __init__(self):
                self.timeout = None

            def get(self, timeout):
                self.timeout = timeout
                return {"ok": True, "result": "done"}

            def get_nowait(self):
                raise AssertionError("get_nowait should not be used")

        queue = FakeQueue()
        payload = _read_process_payload(queue, timeout_s=0.25)

        self.assertEqual(payload["result"], "done")
        self.assertEqual(queue.timeout, 0.25)

    def test_auto_process_start_method_prefers_safe_contexts(self):
        self.assertEqual(
            _start_method_candidates(
                "auto", available_methods=["fork", "forkserver", "spawn"]
            ),
            ["forkserver", "spawn", "fork"],
        )
        self.assertEqual(
            _start_method_candidates("auto", available_methods=["fork", "spawn"]),
            ["spawn", "fork"],
        )
        self.assertEqual(
            _start_method_candidates("auto", available_methods=["fork"]),
            ["fork"],
        )

    def test_explicit_process_start_method_must_be_available(self):
        self.assertEqual(
            _start_method_candidates("spawn", available_methods=["fork", "spawn"]),
            ["spawn"],
        )
        with self.assertRaises(ValueError):
            _start_method_candidates("forkserver", available_methods=["fork", "spawn"])

    def test_resolve_process_start_method_falls_back_for_auto(self):
        calls = []

        def fake_candidates(method):
            self.assertEqual(method, "auto")
            return ["forkserver", "spawn", "fork"]

        def fake_probe(method):
            calls.append(method)
            if method == "forkserver":
                raise PermissionError("blocked")

        with (
            patch("experiments.runner._start_method_candidates", fake_candidates),
            patch("experiments.runner._probe_mp_context", fake_probe),
        ):
            resolved = resolve_process_start_method("auto")

        self.assertEqual(resolved, "spawn")
        self.assertEqual(calls, ["forkserver", "spawn"])

    def test_explicit_process_start_method_does_not_fallback(self):
        def fake_candidates(method):
            self.assertEqual(method, "forkserver")
            return ["forkserver"]

        with (
            patch("experiments.runner._start_method_candidates", fake_candidates),
            patch(
                "experiments.runner._probe_mp_context",
                side_effect=PermissionError("blocked"),
            ),
            self.assertRaises(RuntimeError),
        ):
            resolve_process_start_method("forkserver")

    def test_run_tasks_calls_progress_callback_once_per_row(self):
        task = next(
            task
            for task in build_tasks(
                experiment="student_t_nu_sweep",
                profile="smoke",
                include_ctgan=False,
                include_transformer=False,
            )
            if task["method"] == "IPF"
        )
        events = []

        rows = run_tasks(
            [task],
            workers=1,
            process_start_method="auto",
            progress_callback=events.append,
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["completed"], 1)
        self.assertEqual(events[0]["total"], 1)
        self.assertEqual(events[0]["status"], rows[0]["status"])
        self.assertEqual(events[0]["status_counts"], {rows[0]["status"]: 1})

    def test_run_tasks_uses_modern_worker_phase(self):
        tasks = build_tasks(experiment="student_t_nu_sweep", profile="smoke", seed=123)
        classical = next(task for task in tasks if task["method"] == "IPF")
        modern = next(task for task in tasks if task["method"] == "CTGAN")
        calls = []

        def fake_run_process_tasks(tasks, *, workers, phase, **kwargs):
            calls.append((phase, workers, [task["method"] for task in tasks]))
            return [{"status": "ok", "method": task["method"]} for task in tasks]

        with (
            patch(
                "experiments.runner.resolve_process_start_method", return_value="fork"
            ),
            patch(
                "experiments.runner._run_process_tasks",
                side_effect=fake_run_process_tasks,
            ),
        ):
            rows = run_tasks(
                [classical, modern],
                workers=3,
                modern_workers=2,
                process_start_method="auto",
            )

        self.assertEqual(len(rows), 2)
        self.assertEqual(calls[0], ("ipf", 2, ["IPF"]))
        self.assertEqual(calls[1], ("modern", 2, ["CTGAN"]))

    def test_method_config_overrides_modern_params(self):
        config = {
            "methods": {
                "CTGAN": {
                    "params": {"epochs": 7, "generator_dim": [32, 16], "cuda": True}
                },
                "Transformer": {"params": {"epochs": 9, "d_model": 64, "nhead": 4}},
            }
        }
        specs = {
            spec.name: spec
            for spec in method_specs(profile="smoke", method_config=config)
        }

        self.assertEqual(specs["CTGAN"].params["epochs"], 7)
        self.assertEqual(specs["CTGAN"].params["generator_dim"], (32, 16))
        self.assertFalse(specs["CTGAN"].params["cuda"])
        self.assertEqual(specs["Transformer"].params["epochs"], 9)
        self.assertEqual(specs["Transformer"].params["d_model"], 64)
        self.assertEqual(specs["Transformer"].params["nhead"], 4)

    def test_paper_tuning_uses_expanded_epoch_choices(self):
        class RecordingTrial:
            def __init__(self):
                self.choices = {}

            def suggest_categorical(self, name, choices):
                self.choices[name] = list(choices)
                return choices[0]

            def suggest_int(self, name, low, high):
                self.choices[name] = list(range(low, high + 1))
                return low

        ctgan_trial = RecordingTrial()
        _ctgan_params(ctgan_trial, "paper")
        self.assertEqual(_profile_tuning_settings("paper")["trials"], 50)
        self.assertEqual(_profile_tuning_settings("paper")["timeout_s"], 1800)
        self.assertEqual(ctgan_trial.choices["epochs"], [25, 50, 100])
        self.assertEqual(ctgan_trial.choices["batch_size"], [50, 100, 200])
        self.assertEqual(ctgan_trial.choices["embedding_dim"], [32, 64, 128])

        transformer_trial = RecordingTrial()
        _transformer_params(transformer_trial, "paper")
        self.assertEqual(transformer_trial.choices["epochs"], [20, 50, 100])
        self.assertEqual(transformer_trial.choices["max_bins"], [25, 50, 100])
        self.assertEqual(transformer_trial.choices["num_layers"], [1, 2, 3, 4])

    def test_tuning_objective_scores_paper_composite(self):
        row = {
            "status": "ok",
            "mean_ks": 0.1,
            "E_tail_plus": 0.2,
            "E_corr": 1.5,
            "dim": 5,
        }
        self.assertAlmostEqual(_score_row(row), 0.6)
        self.assertEqual(_score_row({"status": "failed"}), 1_000_000.0)
