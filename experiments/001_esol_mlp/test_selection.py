"""Run with python experiments/001_esol_mlp/test_selection.py."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as lab


class SelectionTest(unittest.TestCase):
    def test_ignores_test_error_and_other_splits(self):
        key = lab.split_key("esol", ["CO", "CC"], 0.1, 0.1)
        runs = [
            {"split": key, "validation_rmse": 0.6, "test RMSE": 0.1},
            {"split": key, "validation_rmse": 0.5, "test RMSE": 0.9},
            {"split": key, "validation_rmse": np.nan},
            {"split": lab.split_key("esol", ["CC", "CO"], 0.1, 0.1), "validation_rmse": 0.01},
            {"split": lab.split_key("esol", ["CO", "CC"], 0.2, 0.1), "validation_rmse": 0.01},
        ]
        self.assertEqual(lab.best_validation_run(runs, key), 1)
        self.assertIsNone(lab.best_validation_run(runs[2:], key))

    def test_changing_test_labels_cannot_change_validation(self):
        torch.set_num_threads(1)
        x = np.arange(200).reshape(100, 2)
        y = np.arange(100) / 100
        opts = dict(hidden=8, layers=1, max_epochs=5)
        first = lab.train_eval(x, y, ["C"] * len(y), **opts)
        y[lab.split_indices(len(y))[2]] += 100
        second = lab.train_eval(x, y, ["C"] * len(y), **opts)
        self.assertTrue(np.isfinite(first["validation_rmse"]))
        self.assertEqual(first["validation_rmse"], second["validation_rmse"])
        self.assertNotEqual(first["test_rmse"], second["test_rmse"])


if __name__ == "__main__":
    unittest.main()
