"""Hand-written training loop for the ESOL MLP (reference implementation, commented).

No HF Trainer / no Lightning — every step is explicit (NOTES.md explains the why).
Run: `python experiments/001_esol_mlp/train.py`  -> saves best.pt + loss_curve.png
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")  # no display needed; just save PNGs
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from featurize import load_features
from src.datasets.esol import split_indices

SEED = 0
HERE = pathlib.Path(__file__).resolve().parent


class MLP(nn.Module):
    """descriptors -> hidden -> hidden -> 1. ReLU is the nonlinearity (NOTES §3)."""

    def __init__(self, d_in: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no-save", action="store_true", help="don't overwrite best.pt (for lr ablations)")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # 1. data -> features (drop unparseable molecules) -> same fixed split as baseline
    X, y, _ = load_features()
    train, val, test = split_indices(len(y), seed=SEED)

    # 2. standardize features using TRAIN stats ONLY (test/val must stay unseen).
    #    Robust: constant columns get no scaling, and we CLIP to [-5,5] because a few
    #    RDKit descriptors (e.g. Ipc) explode to ~1e30 for some molecules and would
    #    otherwise blow up training (this is a real, classic failure — see results.md).
    mean = X[train].mean(axis=0)
    std = X[train].std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    Xs = np.clip((X - mean) / std, -5.0, 5.0)

    def t(a):
        return torch.tensor(a, dtype=torch.float32)

    Xtr, ytr = t(Xs[train]), t(y[train])
    Xva, yva = t(Xs[val]), t(y[val])

    # 3. model + loss + optimizer
    model = MLP(X.shape[1])
    crit = nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    # 4. training loop with early stopping on validation loss
    bs, n = 64, len(train)
    best, best_state, bad, patience = float("inf"), None, 0, 30
    tr_hist, va_hist = [], []
    for epoch in range(500):
        model.train()
        for i in range(0, n, bs):
            idx = torch.randperm(n)[i:i + bs]  # simple shuffled mini-batches
            opt.zero_grad()
            loss = crit(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            tr_loss = crit(model(Xtr), ytr).item()
            va_loss = crit(model(Xva), yva).item()
        tr_hist.append(tr_loss)
        va_hist.append(va_loss)
        if va_loss < best - 1e-4:
            best, bad = va_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    # 5. save best checkpoint (+ scaler so evaluate.py can reuse it) and the loss curve.
    #    Skip saving for ablation runs so they don't clobber the good model.
    if not args.no_save:
        torch.save(
            {"state": best_state, "mean": mean, "std": std, "d_in": X.shape[1], "hidden": 256},
            HERE / "best.pt",
        )
        (HERE / "loss_history.json").write_text(json.dumps({"train": tr_hist, "val": va_hist}))
        plt.figure()
        plt.plot(tr_hist, label="train")
        plt.plot(va_hist, label="val")
        plt.xlabel("epoch")
        plt.ylabel("MSE")
        plt.title("ESOL MLP — train vs val loss")
        plt.legend()
        plt.savefig(HERE / "loss_curve.png", dpi=120, bbox_inches="tight")

    print(f"lr={args.lr:g}  epochs run = {len(tr_hist)} (early-stopped)")
    print(f"best val MSE = {best:.3f}  (val RMSE = {best ** 0.5:.3f})")
    if not args.no_save:
        print("saved best.pt + loss_curve.png ; now run evaluate.py")


if __name__ == "__main__":
    main()
