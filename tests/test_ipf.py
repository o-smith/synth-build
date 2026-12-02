"""Statistical and allocation regressions for synthetic pairwise IPF."""

import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from doppelgen._ipfalgs import IPFConvergenceError, _ipf, discretize
from doppelgen.generators import IPFGenerator
from experiments.runner import estimate_ipf_cells, resolve_ipf_fit_params


class IPFTests(unittest.TestCase):
    def test_default_matches_count_scale_reference_with_margin_guard(self):
        # Independent count-table implementation of mipfp's stopping rule.
        cells = np.array(list(product([0, 1], repeat=3)))
        counts = np.array([400, 0, 3, 0, 0, 2, 0, 400])
        data = pd.DataFrame(np.repeat(cells, counts, axis=0), columns=list("abc"))
        info = {c: {"type": "categorical_unordered"} for c in data}
        b, margins, table, diag = _ipf(data, info)
        total = len(data) + 1
        reference = np.ones(b.shape)
        for _iteration in range(1, 5001):
            previous = reference.copy()
            for axes, target in margins.items():
                reduce = tuple(a for a in range(3) if a not in axes)
                current = reference.sum(axis=reduce)
                shape = tuple(b.shape[a] if a in axes else 1 for a in range(3))
                reference *= (target * total / current).reshape(shape)
            change = np.max(np.abs(reference - previous))
            error = max(
                np.max(
                    np.abs(
                        reference.sum(axis=tuple(a for a in range(3) if a not in axes))
                        - target * total
                    )
                )
                for axes, target in margins.items()
            )
            if change < 1e-3 and error < min(1.0, 1e-3 * total):
                break
        self.assertEqual(diag["ipf_iterations"], _iteration)
        np.testing.assert_allclose(table, reference / total, atol=1e-12)
        self.assertLess(diag["ipf_cell_count_change"], 1e-3)
        self.assertLess(diag["ipf_margin_count_residual"], 1.0)

    def test_cell_stability_does_not_override_margin_guard(self):
        data = pd.DataFrame(
            {
                "a": [0] * 90 + [1] * 10,
                "b": [0] * 80 + [1] * 20,
                "c": [0] * 70 + [1] * 30,
            }
        )
        info = {c: {"type": "categorical_unordered"} for c in data}
        with self.assertRaises(IPFConvergenceError) as caught:
            _ipf(data, info, max_iters=1, cell_tol=1e6, tol=1e-12)
        self.assertLess(caught.exception.diagnostics["ipf_cell_count_change"], 1e6)
        self.assertGreater(caught.exception.diagnostics["ipf_residual"], 1e-12)

    def test_minima_zeros_ties_and_constants_are_retained(self):
        data = pd.DataFrame(
            {
                "x": [0.0] * 92 + list(range(1, 9)),
                "y": np.arange(100.0),
                "c": ["fixed"] * 100,
            }
        )
        info = {
            "x": {"type": "continuous"},
            "y": {"type": "continuous"},
            "c": {"type": "categorical_unordered"},
        }
        b = discretize(data, info)
        self.assertEqual(b.codes.shape, (100, 3))
        self.assertEqual(sum(map(len, b.pools["x"])), 100)
        self.assertIn(0.0, np.concatenate(b.pools["x"]))
        self.assertEqual(b.shape, (1, 5, 1))
        g = IPFGenerator(data, info, random_state=7)
        g.fit()
        sample = g.generate_samples(1000)
        self.assertTrue((sample.c == "fixed").all())
        self.assertTrue(sample.x.isin(data.x).all())
        self.assertTrue((sample.x > 0).any())
        self.assertEqual(g.diagnostics["ipf_rows_retained"], 100)

    def test_pairwise_fit_is_not_donor_bootstrap(self):
        data = pd.DataFrame(
            [[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]], columns=list("abc")
        )
        info = {c: {"type": "categorical_unordered"} for c in data}
        g = IPFGenerator(data, info, random_state=12)
        g.fit()
        np.testing.assert_allclose(g.contingency_table, np.full((2, 2, 2), 1 / 8))
        synthetic = g.generate_samples(1000)
        self.assertEqual(
            set(map(tuple, synthetic.to_numpy())), set(product([0, 1], repeat=3))
        )
        g2 = IPFGenerator(data, info, random_state=12)
        g2.fit()
        pd.testing.assert_frame_equal(synthetic, g2.generate_samples(1000))

    def test_smoothed_fit_matches_independent_loglinear_optimization(self):
        cells = np.array(list(product([0, 1], repeat=3)))
        counts = np.array([12, 2, 7, 1, 3, 15, 4, 6])
        data = pd.DataFrame(np.repeat(cells, counts, axis=0), columns=list("abc"))
        info = {c: {"type": "categorical_unordered"} for c in data}
        b, margins, table, diag = _ipf(data, info, tol=1e-10)
        # Independently maximize the two-way multinomial log-linear likelihood.
        design = np.column_stack(
            [
                cells,
                cells[:, 0] * cells[:, 1],
                cells[:, 0] * cells[:, 2],
                cells[:, 1] * cells[:, 2],
            ]
        )
        target = (counts + 1 / 8) / (counts.sum() + 1)

        def objective(theta):
            logits = design @ theta
            logp = logits - logsumexp(logits)
            return -target @ logp, design.T @ (np.exp(logp) - target)

        fit = minimize(
            objective, np.zeros(6), jac=True, method="BFGS", options={"gtol": 1e-10}
        )
        probs = np.exp(design @ fit.x - logsumexp(design @ fit.x))
        # Factorization uses first-seen category order, here canonical 0 then 1.
        np.testing.assert_allclose(table.ravel(), probs, atol=1e-8)
        for axes, target_margin in margins.items():
            actual = table.sum(axis=tuple(a for a in range(3) if a not in axes))
            np.testing.assert_allclose(actual, target_margin, atol=1e-10)
        self.assertLess(diag["ipf_residual"], 1e-10)

    def test_budget_guard_precedes_dense_allocation(self):
        data = pd.DataFrame(np.tile(np.arange(100.0), (4, 1)).T)
        info = {c: {"type": "continuous"} for c in data}
        self.assertEqual(estimate_ipf_cells(data, info, 5), 625)
        params, meta = resolve_ipf_fit_params(
            {"max_bins": 5}, data, info, max_cells=256
        )
        self.assertEqual(params, {"max_bins": 4, "max_cells": 256})
        self.assertEqual(meta["ipf_cells_estimated"], 256)
        with (
            patch(
                "doppelgen._ipfalgs.np.full", side_effect=AssertionError("allocated")
            ),
            self.assertRaisesRegex(ValueError, "exceeding"),
        ):
            _ipf(data, info, max_cells=100)

    def test_invalid_input_and_nonconvergence_block_sampling(self):
        data = pd.DataFrame(
            {"x": [0.0, 0, 1, 2, 3], "y": [0.0, 1, 1, 2, 4], "z": [4.0, 1, 0, 3, 5]}
        )
        info = {c: {"type": "continuous"} for c in data}
        g = IPFGenerator(data, info, random_state=1)
        with self.assertRaises(IPFConvergenceError):
            g.fit(max_bins=3, max_iters=1, tol=1e-12)
        with self.assertRaises(RuntimeError):
            g.generate_samples(2)
        missing_category = pd.DataFrame({"c": ["a", None, "b"]})
        bad = IPFGenerator(missing_category, {"c": {"type": "categorical_unordered"}})
        with self.assertRaisesRegex(ValueError, "missing"):
            bad.fit()
        data.loc[0, "x"] = np.nan
        with self.assertRaisesRegex(ValueError, "missing"):
            discretize(data, info)


if __name__ == "__main__":
    unittest.main()
