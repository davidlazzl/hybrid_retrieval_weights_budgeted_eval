import os
import tempfile
import unittest
from pathlib import Path

for env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[env] = "1"

import numpy as np

from calibration import Impressions, bins, calibrated, comparison, ece, evaluate, summarize
from experiment import read_logged, requests, simulate, true_ctr
from models import Decoder, TwoTower, item_vectors, select, softmax


class RetrievalTests(unittest.TestCase):
    def test_click_likelihood_learns_both_code_positions(self):
        # Topic chosen by 1st feature, suffix chosen by signed preference.
        attrs = np.array([[[-1.], [1.]], [[-1.], [1.]]])
        x = np.array([[1., 0., -1.], [1., 0., 1.], [0., 1., -1.], [0., 1., 1.]])
        labels = np.arange(4)
        tower = TwoTower.fit(x, item_vectors(attrs), labels, np.random.default_rng(1))
        decoder = Decoder.fit(x, attrs, labels)
        joint = decoder.probabilities(x, attrs)
        np.testing.assert_allclose(joint.reshape(4, 2, 2).sum(2), softmax(x @ decoder.prefix))
        for p in (joint, tower.probabilities(x, item_vectors(attrs))):
            np.testing.assert_allclose(p.sum(1), 1.)
            np.testing.assert_array_equal(p.argmax(1), labels)
        # A new slot has support without retraining an ID lookup table.
        expanded = np.zeros((2, 3, 1))
        expanded[:, :2] = attrs
        p = decoder.probabilities(x, expanded)
        self.assertEqual(p.shape, (4, 6))
        self.assertTrue((p > 0).all())
        np.testing.assert_allclose(p.sum(1), 1.)

    def test_single_observation_matches_oracle(self):
        rng = np.random.default_rng(123)
        x = requests(rng, 20, 4)
        items = item_vectors(rng.normal(size=(4, 5, 3)))
        latent = rng.normal(size=len(items))
        logged = rng.integers(0, 20, 20)
        p = true_ctr(x, items, 4, latent, .3)
        obs = true_ctr(x, items, 4, latent, .3, logged)
        np.testing.assert_allclose(obs, p[np.arange(20), logged])

    def test_impossible_budget_and_tie_rule(self):
        x = requests(np.random.default_rng(1), 1, 2)
        items = item_vectors(np.zeros((2, 2, 3)))
        for k in [0, 5]:
            with self.assertRaises(ValueError):
                select(x, items, np.ones((1, 4)), np.zeros(7), 2, k)
        ids, winner, p = select(x, items, np.ones((1, 4)), np.zeros(7), 2, 2)
        np.testing.assert_array_equal(ids, [[0, 1]])
        self.assertEqual(winner[0], 0)
        self.assertEqual(p[0], .5)


class CalibrationTests(unittest.TestCase):
    def test_bin_boundary_and_weighted_ece(self):
        p = np.array([0., .01, .025, 1.])
        y = np.array([1., 0., 0., 1.])
        np.testing.assert_array_equal(bins(p), [0, 0, 1, 12])
        self.assertAlmostEqual(ece(p, y), (.99 + .025) / 4)
        stats, table = summarize(p, y, p)
        self.assertAlmostEqual(stats["oracle_ece"], 0.)
        self.assertAlmostEqual(stats["brier"], (1 + .01**2 + .025**2) / 4)
        self.assertEqual(sum(b["n"] for b in table), 4)
        self.assertEqual(sum(b["clicks"] for b in table), 2)

    def test_test_labels_cannot_change_predictions_and_absent_groups_fall_back(self):
        validation = Impressions(np.full(200, .8), np.arange(200) % 2, np.repeat("high", 200))
        p = np.array([.3, .8, .6])
        group = np.array(["new", "low", "high"])
        a, params = calibrated(validation, Impressions(p, np.zeros(3), group))
        b, _ = calibrated(validation, Impressions(p, np.ones(3), group))
        for method in a:
            np.testing.assert_array_equal(a[method], b[method])
        self.assertTrue(params["groups"]["new"]["fallback_to_global"])
        np.testing.assert_array_equal(a["global"][:2], a["grouped"][:2])
        self.assertLess(abs(a["global"][1] - .5), .1)

    def test_no_false_zero_for_absent_low_cohort(self):
        obs = Impressions(np.array([.15, .7]), np.array([0, 1]), np.array(["high", "high"]))
        r = evaluate({"logged": (obs, obs)}, np.random.default_rng(2), 10, False)
        self.assertNotIn("low_ece", r["metrics"]["logged/raw"])
        self.assertEqual(r["metrics"]["logged/raw"]["low_n"], 0)
        self.assertEqual(r["comparisons"]["logged/grouped minus logged/raw (low)"]["status"],
                         "no_support")

    def test_paired_resampling_has_zero_width_for_identical_predictions(self):
        obs = Impressions(np.array([.1, .2, .9]), np.array([1, 0, 1]), np.repeat("low", 3))
        value = comparison((obs.p, obs), (obs.p, obs), "low", np.random.default_rng(8), 100)
        self.assertEqual(value["ci95"], [0., 0.])

    def test_reject_missing_click_and_invalid_probabilities(self):
        for p, y in [(np.nan, 1), (1.1, 0), (-.1, 1), (.5, -1), (.4, np.nan)]:
            with self.assertRaises(ValueError):
                Impressions(np.array([p]), np.array([y]), np.array(["low"]))


class PipelineTests(unittest.TestCase):
    def test_temporal_isolation_of_training_and_validation(self):
        args = dict(seed=4, train_n=3000, validation_n=200, test_n=240, categories=4, slots=6, k=4)
        baseline, info = simulate(**args, shift=0.)
        shifted, other = simulate(**args, shift=1.)
        self.assertEqual(info["ranker_weights"], other["ranker_weights"])
        for key, (val, test) in baseline.items():
            np.testing.assert_array_equal(val.p, shifted[key][0].p)
            np.testing.assert_array_equal(val.y, shifted[key][0].y)
            np.testing.assert_array_equal(test.p, shifted[key][1].p)
            self.assertFalse(np.array_equal(test.truth, shifted[key][1].truth))
        report = evaluate(baseline, np.random.default_rng(14), 10, paired=True)
        self.assertEqual(len(report["metrics"]), 6)
        for stats in report["metrics"].values():
            self.assertEqual(stats["high_n"] + stats["low_n"] + stats["new_n"], 240)

    def test_csv_rejects_inconsistent_history_and_unobserved_labels(self):
        header = "split,timestamp,request_id,policy,group,prob,clicked\n"
        val = "validation,10,x,ads,low,0.05,1\n"
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = Path(tmp) / "impressions.csv"
            path.write_text(header + val + "test,11,y,ads,high,0.08,0\n", encoding="utf-8")
            v, t = read_logged(path)["ads"]
            self.assertEqual(v.y[0], 1)
            self.assertEqual(t.y[0], 0)
            self.assertIsNone(t.truth)
            for bad in ("test,10,y,ads,high,0.08,0", "test,11,x,ads,high,0.08,0",
                        "test,11,y,ads,high,0.08,", "test,11,y,ads,bogus,0.08,0",
                        "test,11,y,other,low,0.08,0"):
                path.write_text(header + val + bad + "\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_logged(path)


if __name__ == "__main__":
    unittest.main()
