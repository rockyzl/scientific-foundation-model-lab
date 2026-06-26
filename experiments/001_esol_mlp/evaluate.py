"""Evaluate the trained MLP on the TEST set (touched once) + prediction plot.

PRINCIPLE (NOTES §7): the test set is the honesty check — only used here, at the end.
Run AFTER train.py. Writes prediction_plot.png and prints test RMSE/MAE.
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from featurize import load_features
from src.datasets.esol import split_indices
from train import MLP

HERE = pathlib.Path(__file__).resolve().parent


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def main() -> None:
    ckpt = torch.load(HERE / "best.pt", weights_only=False)
    X, y, smiles = load_features()
    train, val, test = split_indices(len(y), seed=0)  # same deterministic split

    Xs = np.clip((X - ckpt["mean"]) / ckpt["std"], -5.0, 5.0)  # same transform as train.py
    model = MLP(ckpt["d_in"], ckpt["hidden"])
    model.load_state_dict(ckpt["state"])
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(Xs[test], dtype=torch.float32)).numpy()

    yt = y[test]
    print(f"TEST  RMSE = {rmse(yt, pred):.3f}   MAE = {mae(yt, pred):.3f}")
    print(f"baseline RMSE = 2.193  ->  {'BEAT IT ✅' if rmse(yt, pred) < 2.193 else 'did NOT beat it ❌'}")

    # predicted vs true scatter
    plt.figure()
    plt.scatter(yt, pred, s=14, alpha=0.6)
    lim = [min(yt.min(), pred.min()) - 0.5, max(yt.max(), pred.max()) + 0.5]
    plt.plot(lim, lim, "k--", linewidth=1)
    plt.xlabel("true logS")
    plt.ylabel("predicted logS")
    plt.title("ESOL MLP — predicted vs true (test)")
    plt.savefig(HERE / "prediction_plot.png", dpi=120, bbox_inches="tight")

    # largest-error molecules
    err = np.abs(pred - yt)
    worst = np.argsort(err)[::-1][:5]
    smiles_test = [smiles[i] for i in test]
    print("\nlargest errors:")
    for o in worst:
        print(f"  true={yt[o]:6.2f} pred={pred[o]:6.2f} |err|={err[o]:.2f}  {smiles_test[o][:50]}")


if __name__ == "__main__":
    main()
