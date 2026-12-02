import unittest
import numpy as np
import pandas as pd
from experiments.framing import (
    area_cuts,
    area_groups,
    conditional_geometry,
    joint_discrepancies,
    permute_cohort,
    relationship_audit,
    tail_permutation,
    tail_share,
)


def example():
    a = np.linspace(10.0, 500.0, 200)
    return pd.DataFrame(
        {
            "floor_area": a,
            "volume": a * 3.0,
            "current_energy_rating": np.tile(list("CDEF"), 50),
            "mainheat_desc": np.tile(["Mains Gas Boiler", "Electric Heating"], 100),
        }
    )


class ScientificTests(unittest.TestCase):
    def test_permutation_preserves_marginals_and_body(self):
        area = np.arange(1.0, 101.0)
        intensity = 100 / area + np.arange(100.0)
        mask = area * intensity > np.quantile(area * intensity, 0.95)
        shuffled = permute_cohort(intensity, mask, np.random.default_rng(3))
        np.testing.assert_array_equal(np.sort(shuffled), np.sort(intensity))
        np.testing.assert_array_equal(shuffled[~mask], intensity[~mask])
        result = tail_permutation(area, intensity, repeats=2000, seed=3)
        expected = (
            area[mask].sum() * intensity[mask].mean()
            - (area[mask] * intensity[mask]).sum()
        ) / (area * intensity).sum()
        self.assertAlmostEqual(result["expected_error"], expected)
        self.assertLess(
            abs(result["mean_error"] - expected), 5 * result["monte_carlo_se"]
        )

    def test_constant_tail_has_no_events_or_change(self):
        self.assertEqual(tail_share(np.ones(100)), 0)
        result = tail_permutation(np.ones(100), np.ones(100), repeats=10)
        self.assertEqual(result["tail_records"], 0)
        self.assertEqual(result["errors"], [0.0] * 10)

    def test_identical_records_zero_both_scores(self):
        result = relationship_audit(example(), example())
        self.assertEqual(result["geometry_conditional_ks"], 0)
        self.assertEqual(result["joint_tv"], 0)

    def test_broken_geometry_with_exact_marginals_is_detected(self):
        real = example()
        synthetic = real.copy()
        synthetic["volume"] = synthetic.volume.to_numpy()[::-1]
        np.testing.assert_array_equal(np.sort(real.volume), np.sort(synthetic.volume))
        self.assertGreater(
            relationship_audit(real, synthetic)["geometry_conditional_ks"], 0.8
        )

    def test_three_way_difference_with_identical_pairwise_margins(self):
        real = pd.DataFrame(
            [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)], columns=list("abc")
        )
        synthetic = real.copy()
        synthetic["c"] = 1 - synthetic.c
        scores, counts = joint_discrepancies(
            real, synthetic, dict.fromkeys("abc", [0, 1])
        )
        self.assertEqual(scores["tv_a__b__c"], 1)
        self.assertTrue(
            all(value == 0 for key, value in scores.items() if key != "tv_a__b__c")
        )
        self.assertEqual(len(counts), 8)

    def test_tied_and_constant_area_and_outer_extrema(self):
        self.assertEqual(len(area_cuts(np.ones(20))), 0)
        cuts = area_cuts(np.array([1.0] * 10 + [2.0] * 10 + [3.0] * 10))
        self.assertEqual(len(cuts), 1)
        groups = area_groups([0.01, 1, 2, 3, 1e6], cuts)
        self.assertEqual(list(groups), [0, 0, 0, 1, 1])

    def test_missing_synthetic_groups_penalised_and_flagged(self):
        a = np.arange(1.0, 101.0)
        score, rows, _ = conditional_geometry(a, a * 3, np.ones(100), np.ones(100) * 3)
        self.assertEqual(sum(r["synthetic_empty"] for r in rows), 3)
        self.assertAlmostEqual(score, 0.75)

    def test_invalid_numbers_and_categories_are_not_silently_dropped(self):
        for value in (np.inf, np.nan, 0.0, -1.0):
            synthetic = example()
            synthetic.loc[0, "volume"] = value
            with self.assertRaises(ValueError):
                relationship_audit(example(), synthetic)
        synthetic = example()
        synthetic.loc[0, "current_energy_rating"] = "Unknown"
        with self.assertRaises(ValueError):
            relationship_audit(example(), synthetic)
