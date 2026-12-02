import unittest
import os
from joblib import Parallel, delayed
from unittest.mock import patch

import numpy as np
import pandas as pd

from doppelgen._statfuncs import _approximate_energy_distance
from doppelgen.base import Generator
from doppelgen.generators import (
    BayesianNetworkGenerator,
    CTGANGenerator,
    GCGenerator,
    TransformerGenerator,
    VineGenerator,
)


class FixedGenerator(Generator):
    def fit(self) -> None:
        return None

    def sample(self, num_points: int) -> pd.DataFrame:
        return self.encoded_target_data.iloc[:num_points].copy()


class ReproducibilityTests(unittest.TestCase):
    def test_bayesian_network_continuous_root_sampling_is_seeded(self):
        target = pd.DataFrame(
            {
                "x": np.linspace(0.0, 1.0, 40),
                "y": np.linspace(0.0, 2.0, 40),
            }
        )
        data_type_info = {
            "x": {"type": "continuous"},
            "y": {"type": "continuous"},
        }

        first = BayesianNetworkGenerator(target, data_type_info, random_state=11)
        second = BayesianNetworkGenerator(target, data_type_info, random_state=11)
        first.fit()
        second.fit()

        pd.testing.assert_frame_equal(
            first.generate_samples(20),
            second.generate_samples(20),
        )

    def test_bayesian_network_categorical_root_sampling_is_seeded(self):
        target = pd.DataFrame(
            {
                "category": ["a", "b", "a", "c", "b", "a", "c", "c"],
                "value": [1.0, 2.0, 1.5, 4.0, 2.5, 1.2, 4.5, 4.2],
            }
        )
        data_type_info = {
            "category": {"type": "categorical_unordered"},
            "value": {"type": "continuous"},
        }

        first = BayesianNetworkGenerator(target, data_type_info, random_state=17)
        second = BayesianNetworkGenerator(target, data_type_info, random_state=17)
        first.fit()
        second.fit()

        pd.testing.assert_frame_equal(
            first.generate_samples(12),
            second.generate_samples(12),
        )

    def test_gaussian_copula_sampling_is_seeded(self):
        target = pd.DataFrame(
            {
                "x": np.linspace(0.0, 1.0, 40),
                "y": np.linspace(1.0, 2.0, 40),
            }
        )
        data_type_info = {
            "x": {"type": "continuous"},
            "y": {"type": "continuous"},
        }

        first = GCGenerator(target, data_type_info, random_state=123)
        second = GCGenerator(target, data_type_info, random_state=123)
        first.fit()
        second.fit()

        pd.testing.assert_frame_equal(
            first.generate_samples(12),
            second.generate_samples(12),
        )

    def test_vine_sampling_is_seeded(self):
        target = pd.DataFrame(
            {
                "x": np.linspace(0.0, 1.0, 40),
                "y": np.linspace(1.0, 2.0, 40),
            }
        )
        data_type_info = {
            "x": {"type": "continuous"},
            "y": {"type": "continuous"},
        }

        first = VineGenerator(target, data_type_info, random_state=123)
        second = VineGenerator(target, data_type_info, random_state=123)
        first.fit()
        second.fit()

        pd.testing.assert_frame_equal(
            first.generate_samples(12),
            second.generate_samples(12),
        )

    def test_transformer_sampling_is_seeded(self):
        target = pd.DataFrame(
            {
                "x": np.linspace(0.0, 1.0, 12),
                "y": np.linspace(1.0, 2.0, 12),
            }
        )
        data_type_info = {
            "x": {"type": "continuous"},
            "y": {"type": "continuous"},
        }
        params = dict(
            min_bins=2,
            max_bins=4,
            d_model=8,
            nhead=2,
            num_layers=1,
            batch_size=4,
            epochs=1,
            dropout=0.1,
            verbose=False,
            random_state=123,
        )

        first = TransformerGenerator(target, data_type_info, **params)
        second = TransformerGenerator(target, data_type_info, **params)
        first.fit()
        second.fit()

        pd.testing.assert_frame_equal(
            first.generate_samples(8),
            second.generate_samples(8),
        )

    def test_approximate_energy_distance_is_seeded(self):
        x = np.arange(120, dtype=float).reshape(60, 2)
        y = np.arange(120, 240, dtype=float).reshape(60, 2)

        first = _approximate_energy_distance(x, y, sample_size=20, random_state=29)
        second = _approximate_energy_distance(x, y, sample_size=20, random_state=29)

        self.assertEqual(first, second)

    def test_generator_energy_distance_is_repeatable(self):
        target = pd.DataFrame(
            {
                "x": np.linspace(0.0, 1.0, 1200),
                "y": np.linspace(1.0, 2.0, 1200),
            }
        )
        synthetic = pd.DataFrame(
            {
                "x": np.linspace(0.5, 1.5, 1200),
                "y": np.linspace(1.5, 2.5, 1200),
            }
        )
        data_type_info = {
            "x": {"type": "continuous"},
            "y": {"type": "continuous"},
        }
        generator = FixedGenerator(target, data_type_info, random_state=31)
        generator.synthetic_samples_encoded = synthetic

        first = generator.energy_distance()
        second = generator.energy_distance()

        self.assertEqual(first, second)

    def test_product_metric_reports_tail_mass_and_pow10_transform(self):
        target = pd.DataFrame(
            {
                "log_area": np.log10([1.0, 2.0, 100.0, 200.0]),
                "log_eui": np.log10([1.0, 1.0, 10.0, 10.0]),
            }
        )
        synthetic = pd.DataFrame(
            {
                "log_area": np.log10([1.0, 2.0, 50.0, 100.0]),
                "log_eui": np.log10([1.0, 1.0, 10.0, 10.0]),
            }
        )
        data_type_info = {
            "log_area": {"type": "continuous"},
            "log_eui": {"type": "continuous"},
        }
        generator = FixedGenerator(target, data_type_info, random_state=31)
        generator.synthetic_samples_encoded = synthetic

        metric = generator.energy_product_metric(
            "log_area",
            "log_eui",
            area_transform="pow10",
            intensity_transform="pow10",
            tail_q=0.5,
        )

        self.assertIn("tail_sum_ratio", metric)
        self.assertIn("tail_signed_rel_error", metric)
        self.assertIn("signed_rel_total_error", metric)
        self.assertIn("tail_share_diff", metric)
        self.assertAlmostEqual(metric["tail_sum_ratio"], 1000.0 / 3000.0)
        self.assertAlmostEqual(metric["tail_signed_rel_error"], -2000.0 / 3000.0)

    def test_column_sum_metric_reports_distribution_and_peak_errors(self):
        target = pd.DataFrame({"log_area": np.log10([1.0, 2.0, 100.0, 200.0])})
        synthetic = pd.DataFrame({"log_area": np.log10([1.0, 2.0, 50.0, 100.0])})
        data_type_info = {"log_area": {"type": "continuous"}}
        generator = FixedGenerator(target, data_type_info, random_state=31)
        generator.synthetic_samples_encoded = synthetic

        metric = generator.column_sum_metric(
            "log_area",
            transform="pow10",
            tail_q=0.5,
            peak_q=0.75,
        )

        self.assertIn("ks", metric)
        self.assertIn("peak_rel_error_q", metric)
        self.assertAlmostEqual(metric["tail_sum_ratio"], 100.0 / 300.0)
        self.assertAlmostEqual(metric["tail_signed_rel_error"], -200.0 / 300.0)

    def test_ctgan_random_state_uses_sdv_setter(self):
        target = pd.DataFrame(
            {
                "x": np.linspace(0.0, 1.0, 20),
                "category": ["a", "b"] * 10,
            }
        )
        data_type_info = {
            "x": {"type": "continuous"},
            "category": {"type": "categorical_unordered"},
        }
        instances = []

        class FakeCTGAN:
            def __init__(self, metadata, **params):
                if "random_state" in params:
                    raise AssertionError(
                        "random_state should not be passed to SDV constructor"
                    )
                self.metadata = metadata
                self.params = params
                self.seed = None
                instances.append(self)

            def _set_random_state(self, random_state):
                self.seed = random_state

            def fit(self, data):
                self.fit_shape = data.shape
                self.worker_pids = Parallel(n_jobs=-1)(
                    delayed(os.getpid)() for _ in range(3)
                )

        with patch("doppelgen.generators.CTGANSynthesizer", FakeCTGAN):
            generator = CTGANGenerator(
                target,
                data_type_info,
                random_state=123,
                epochs=1,
                cuda=False,
            )
            generator.fit()

        self.assertEqual(instances[0].seed, 123)
        self.assertEqual(instances[0].fit_shape, target.shape)
        self.assertEqual(instances[0].worker_pids, [os.getpid()] * 3)


if __name__ == "__main__":
    unittest.main()
