import json
import unittest
from xml.etree import ElementTree

import benchmark as b


class ReplicationTests(unittest.TestCase):
    def test_recompute_from_committed_metrics(self):
        for path in sorted((b.HERE / "results").glob("*.json")):
            with self.subTest(path=path.name):
                saved = json.loads(path.read_text(encoding="utf-8"))
                reports = {int(seed): {"metrics": row, "seed": int(seed), "source": saved["dataset"]}
                           for seed, row in saved["scores"].items()}
                result = b.aggregate(reports, saved["dataset"])
                for key in ("scores", "means", "paired", "seeds"):
                    b.verify(result[key], saved[key])
                svg = b.chart(result)
                ElementTree.fromstring(svg)
                self.assertEqual(svg, path.with_suffix(".svg").read_text(encoding="utf-8"))

    def test_drift_is_visible(self):
        for bad in (float("nan"), 0.2, "1", [], [1, 2]):
            with self.assertRaises(ValueError):
                b.verify({"delta": [1]}, {"delta": bad})
        with self.assertRaises(ValueError):
            b.verify([1.0], [float("nan")])
        with self.assertRaises(ValueError):
            b.verify({"mean": 0.1}, {"mean": 0.15})

    def test_reject_mislabeled_run(self):
        with self.assertRaisesRegex(ValueError, "seed mismatch"):
            b.aggregate({b.SEEDS[0]: {"seed": 999}}, "synthetic")
        with self.assertRaisesRegex(ValueError, "mix data"):
            b.aggregate({b.SEEDS[0]: {"seed": b.SEEDS[0], "source": "unknown"}}, "synthetic")
