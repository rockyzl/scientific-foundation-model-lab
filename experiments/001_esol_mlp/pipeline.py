"""Parametrized ESOL pipeline — the real engine behind the teaching app.

Every knob the app exposes maps to a real step here. No hidden magic: the app
just calls featurize() + train_eval() with the user's settings and shows what
actually happened.
"""
from __future__ import annotations

import hashlib
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem import Descriptors

from src.datasets.esol import load_esol, split_indices

# A small, human-readable descriptor set (the "curated" option).
CURATED = ["MolWt", "MolLogP", "NumHDonors", "NumHAcceptors", "TPSA",
           "NumRotatableBonds", "RingCount", "FractionCSP3"]
_ALL = list(Descriptors.descList)  # ~210 (name, fn)


def load_raw():
    return load_esol()  # (smiles, y)


def featurize(smiles, which: str = "all"):
    """SMILES -> (X, ok, names). which='curated' (~8) or 'all' (~210)."""
    fns = [(n, f) for (n, f) in _ALL if n in CURATED] if which == "curated" else _ALL
    rows, ok = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is None:
            ok.append(False)
            continue
        vals = []
        for _n, f in fns:
            try:
                vals.append(float(f(m)))
            except Exception:
                vals.append(np.nan)
        rows.append(vals)
        ok.append(True)
    X = np.nan_to_num(np.asarray(rows, float), nan=0.0, posinf=0.0, neginf=0.0)
    return X, np.asarray(ok, bool), [n for n, _ in fns]


class MLP(nn.Module):
    def __init__(self, d_in: int, hidden: int = 256, layers: int = 2):
        super().__init__()
        mods, d = [], d_in
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        mods += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _mae(a, b):
    return float(np.mean(np.abs(a - b)))


def feature_importance(X, y, seed: int = 0):
    """Rank features by RandomForest importance — the 'variable selection' signal.
    Returns (importances, order) where order[0] is the most important feature index."""
    from sklearn.ensemble import RandomForestRegressor

    Xc = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    rf = RandomForestRegressor(n_estimators=120, random_state=seed, n_jobs=-1)
    rf.fit(Xc, y)
    imp = rf.feature_importances_
    return imp, np.argsort(imp)[::-1]


def split_key(dataset, smiles, val_frac, test_frac):
    """Same ordered rows and fractions imply the same split under the app's fixed seed."""
    digest = hashlib.sha256("\n".join(smiles).encode()).hexdigest()
    return (dataset, digest, val_frac, test_frac)


def best_validation_run(runs, key):
    """Return the original history index. Never consult test scores for ranking."""
    candidates = [(run["validation_rmse"], i) for i, run in enumerate(runs)
                  if run.get("split") == key and np.isfinite(run.get("validation_rmse", np.nan))]
    return min(candidates)[1] if candidates else None


def train_eval(X, y, smiles, *, keep_idx=None, test_frac=0.1, val_frac=0.1, hidden=256,
               layers=2, lr=1e-3, max_epochs=300, patience=30, clip=True, seed=0, progress=None):
    """Run the real train/val/test pipeline and return everything the app shows."""
    if keep_idx is not None:
        X = X[:, list(keep_idx)]
    tr, va, te = split_indices(len(y), seed=seed, val_frac=val_frac, test_frac=test_frac)

    # standardize with TRAIN stats only; optionally clip extreme descriptors
    mean = X[tr].mean(axis=0)
    std = X[tr].std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    Xs = (X - mean) / std
    if clip:
        Xs = np.clip(Xs, -5.0, 5.0)

    torch.manual_seed(seed)
    np.random.seed(seed)
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    Xtr, ytr = t(Xs[tr]), t(y[tr])
    Xva, yva = t(Xs[va]), t(y[va])

    model = MLP(X.shape[1], hidden, layers)
    crit = nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    best, best_state, bad = float("inf"), None, 0
    trh, vah = [], []
    exploded = False
    n, bs = len(tr), 64
    for _ep in range(max_epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = crit(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            trl = crit(model(Xtr), ytr).item()
            val = crit(model(Xva), yva).item()
        trh.append(trl)
        vah.append(val)
        if progress is not None:
            progress("epoch", ep=_ep + 1, total=max_epochs, train=float(trl), val=float(val))
        if not np.isfinite(val):
            exploded = True
            break
        if val < best - 1e-4:
            best, bad = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(t(Xs[te])).numpy()
    yt = y[te]
    baseline_rmse = _rmse(yt, np.full(len(te), float(y[tr].mean())))

    return {
        "history": {"train": trh, "val": vah},
        "epochs": len(trh),
        "exploded": exploded,
        "validation_rmse": (float(np.sqrt(best)) if best_state and not exploded else float("nan")),
        "test_rmse": (_rmse(yt, pred) if np.all(np.isfinite(pred)) else float("nan")),
        "test_mae": (_mae(yt, pred) if np.all(np.isfinite(pred)) else float("nan")),
        "baseline_rmse": baseline_rmse,
        "pred": np.asarray(pred, float),
        "ytrue": np.asarray(yt, float),
        "smiles_test": [smiles[i] for i in te],
        "n_features": int(X.shape[1]),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
    }


if __name__ == "__main__":  # quick self-test
    s, y = load_raw()
    X, ok, names = featurize(s, "all")
    r = train_eval(X, y[ok], [a for a, o in zip(s, ok) if o])
    print(f"features={r['n_features']} params={r['n_params']} epochs={r['epochs']} "
          f"test_rmse={r['test_rmse']:.3f} baseline={r['baseline_rmse']:.3f}")
