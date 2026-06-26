"""Dumb baseline = always predict the TRAINING-set mean.

WHY this exists (the principle):
A model is only meaningful if it beats "knowing nothing but the average". If your
fancy MLP can't beat predicting the mean, it has learned nothing useful. So this
predict-mean RMSE is the BAR your model must clear (SPEC acceptance #4).

It uses the SAME split as your train.py (via src/datasets/esol.py), so the numbers
are comparable. Run it first; write the number into results.md as your baseline.
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np

from src.datasets.esol import load_esol, split_indices


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    # Root Mean Squared Error: sqrt(mean((truth - pred)^2)). Same units as logS.
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(a: np.ndarray, b: np.ndarray) -> float:
    # Mean Absolute Error: mean(|truth - pred|). Less sensitive to big outliers.
    return float(np.mean(np.abs(a - b)))


def main() -> None:
    smiles, y = load_esol()
    train, val, test = split_indices(len(y), seed=0)

    # The baseline "model": one number, the mean of the training targets.
    mean = float(y[train].mean())
    pred = np.full(len(test), mean)

    print(f"n={len(y)}  train={len(train)} val={len(val)} test={len(test)}")
    print(f"train-mean logS = {mean:.3f}")
    print(f"PREDICT-MEAN BASELINE (test):  RMSE={rmse(y[test], pred):.3f}  MAE={mae(y[test], pred):.3f}")
    print("\n>> Your MLP must beat this test RMSE to pass acceptance #4.")


if __name__ == "__main__":
    main()
