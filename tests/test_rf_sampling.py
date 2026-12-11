"""Check the sampling and summary helpers against the original protocol."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "code" / "rf_sampling_check.py"
spec = importlib.util.spec_from_file_location("rf_sampling_check", SCRIPT)
rf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rf)


class SamplingTest(unittest.TestCase):
    def test_sampling_order(self):
        labels = np.repeat([0, 1], [6000, 7000])
        for seed in rf.SEEDS:
            with self.subTest(seed=seed):
                rng = np.random.RandomState(seed)
                expected = rng.permutation(np.r_[
                    rng.choice(np.flatnonzero(labels == 0), 5000, replace=False),
                    rng.choice(np.flatnonzero(labels == 1), 5000, replace=False),
                ])
                np.testing.assert_array_equal(rf.sample_indices(labels, seed), expected)

    def test_summary(self):
        rows = [{"accuracy": a} for a in (0.8, 0.9, 1.0, 1.0, 0.8)]
        result = rf.summarize(rows)
        self.assertAlmostEqual(result["mean"], 0.9)
        self.assertAlmostEqual(result["sample_sd"], np.std(
            [row["accuracy"] for row in rows], ddof=1
        ))
        self.assertEqual(result["clipped_t_interval"][1], 1.0)


if __name__ == "__main__":
    unittest.main()
