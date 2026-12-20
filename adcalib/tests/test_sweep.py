"""Checks for the controlled two-factor sweep."""
import unittest

import numpy as np

from calibration import Impressions
from experiment import simulate
from sweep import BUDGETS, SHIFTS, cell, check_control, render


class SweepTests(unittest.TestCase):
    def test_full_catalog_is_a_true_control_and_catches_one_flip(self):
        splits, info = simulate(seed=42, k=20, categories=4, slots=5,
                                train_n=3600, validation_n=250, test_n=300)
        check_control(splits, info)
        first, second = cell(splits, info)
        for field in ("coverage", "n", "raw", "global", "grouped"):
            self.assertEqual(first[field], second[field])
        splits["autoregressive"][1].y[0] ^= True
        with self.assertRaises(AssertionError):
            check_control(splits, info)

    def test_partial_catalog_is_not_a_control(self):
        with self.assertRaisesRegex(AssertionError, "full catalog"):
            check_control({}, {"retrieval": {}, "candidate_count": 12, "categories": 10, "slots": 14})

    def test_grid_and_no_support_output(self):
        self.assertEqual(BUDGETS, (4, 12, 40, 140))
        self.assertEqual(SHIFTS, (0., .15))
        obs = Impressions(np.array([.2, .4]), np.array([0, 1]), np.array(["new", "high"]))
        splits = {key: (obs, obs) for key in ("two_tower", "autoregressive")}
        info = {"candidate_count": 140, "retrieval": {
            k: {"oracle_best_in_candidates": 1.} for k in splits}}
        rows = cell(splits, info)
        self.assertTrue(all(r["raw"] is None and r["n"] == 0 for r in rows))
        self.assertIn("| 0 | — | — | — | — |", render(42, {0.: rows}))


if __name__ == "__main__":
    unittest.main()
