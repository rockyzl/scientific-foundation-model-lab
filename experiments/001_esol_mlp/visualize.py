"""Visualize the whole M1 pipeline as one figure: data -> molecule->numbers ->
model -> training -> results. Run after train.py + evaluate.py.

Output: pipeline_overview.png  (a one-page picture of what the model does).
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
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw

from featurize import load_features
from src.datasets.esol import split_indices
from train import MLP

HERE = pathlib.Path(__file__).resolve().parent


def box(ax, x, label, color):
    ax.text(x, 0.5, label, ha="center", va="center", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.5", fc=color, ec="black"))


def main() -> None:
    X, y, smiles = load_features()
    train, val, test = split_indices(len(y), seed=0)
    ckpt = torch.load(HERE / "best.pt", weights_only=False)
    Xs = np.clip((X - ckpt["mean"]) / ckpt["std"], -5.0, 5.0)
    model = MLP(ckpt["d_in"], ckpt["hidden"])
    model.load_state_dict(ckpt["state"])
    model.eval()
    with torch.no_grad():
        pred_test = model(torch.tensor(Xs[test], dtype=torch.float32)).numpy()
    yt = y[test]
    rmse = float(np.sqrt(np.mean((yt - pred_test) ** 2)))

    # pick a representative (median-error) test molecule for the walkthrough
    err = np.abs(pred_test - yt)
    ex_local = int(np.argsort(err)[len(err) // 2])
    ex = test[ex_local]
    ex_mol = Chem.MolFromSmiles(smiles[ex])
    with torch.no_grad():
        ex_pred = float(model(torch.tensor(Xs[ex][None, :], dtype=torch.float32)).numpy()[0])
    ex_true = float(y[ex])

    fig = plt.figure(figsize=(12, 12))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 0.6, 1], hspace=0.45, wspace=0.25)
    fig.suptitle("Milestone 1 — how the ESOL solubility model works", fontsize=15, weight="bold")

    # Step 1: the data
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(y, bins=40, color="#6aa3d5", edgecolor="white")
    ax1.axvline(y[train].mean(), color="red", ls="--", label=f"mean baseline ({y[train].mean():.1f})")
    ax1.set_title("Step 1 — the data: 1128 molecules' water solubility (logS)")
    ax1.set_xlabel("logS (more negative = less soluble)")
    ax1.set_ylabel("count")
    ax1.legend(fontsize=8)

    # Step 2: molecule -> numbers
    ax2 = fig.add_subplot(gs[0, 1])
    try:
        ax2.imshow(Draw.MolToImage(ex_mol, size=(360, 230)))
    except Exception:
        ax2.text(0.5, 0.5, "(molecule image unavailable)", ha="center")
    ax2.axis("off")
    ax2.set_title("Step 2 — one molecule → ~210 numbers (RDKit)")
    cap = (f"MolWt={Descriptors.MolWt(ex_mol):.0f}   LogP={Descriptors.MolLogP(ex_mol):.2f}\n"
           f"H-donors={Descriptors.NumHDonors(ex_mol)}   H-acc={Descriptors.NumHAcceptors(ex_mol)}\n"
           f"TPSA={Descriptors.TPSA(ex_mol):.0f}   rings={Descriptors.RingCount(ex_mol)}   ...(~210 total)")
    ax2.text(0.5, -0.08, cap, ha="center", va="top", transform=ax2.transAxes, fontsize=9, family="monospace")

    # Step 3: the model (architecture)
    ax3 = fig.add_subplot(gs[1, :])
    for x, lbl, c in [(0.10, "molecule\n210 numbers", "#cfe8cf"),
                      (0.37, "256\n+ ReLU", "#ffe6a7"),
                      (0.64, "256\n+ ReLU", "#ffe6a7"),
                      (0.90, "1 number\n= logS", "#f6b8b8")]:
        box(ax3, x, lbl, c)
    for x0, x1 in [(0.10, 0.37), (0.37, 0.64), (0.64, 0.90)]:
        ax3.annotate("", xy=(x1 - 0.07, 0.5), xytext=(x0 + 0.07, 0.5),
                     arrowprops=dict(arrowstyle="->", lw=1.5))
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.axis("off")
    ax3.set_title('Step 3 — the model: a small "weighted-formula" network (MLP), ~tens of thousands of knobs')

    # Step 4: training (reuse the saved loss curve)
    ax4 = fig.add_subplot(gs[2, 0])
    lc = HERE / "loss_curve.png"
    if lc.exists():
        ax4.imshow(plt.imread(lc))
    ax4.axis("off")
    ax4.set_title("Step 4 — training: tune knobs to shrink error; stop when val flattens")

    # Step 5: results
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.scatter(yt, pred_test, s=16, alpha=0.6, color="#6aa3d5")
    lim = [min(yt.min(), pred_test.min()) - 0.5, max(yt.max(), pred_test.max()) + 0.5]
    ax5.plot(lim, lim, "k--", lw=1)
    ax5.scatter([ex_true], [ex_pred], color="red", s=70, zorder=5, label="example molecule")
    ax5.set_title(f"Step 5 — results: test RMSE {rmse:.2f}  (baseline 2.19)")
    ax5.set_xlabel("true logS")
    ax5.set_ylabel("predicted logS")
    ax5.legend(fontsize=8)

    out = HERE / "pipeline_overview.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"saved {out}")
    print(f"example molecule: {smiles[ex]}  true={ex_true:.2f} pred={ex_pred:.2f}")


if __name__ == "__main__":
    main()
