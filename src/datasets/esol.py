"""ESOL (Delaney) dataset loader + fixed-seed split.

Shared by `baseline.py` and your `train.py` so every model is compared on the SAME
split (otherwise the comparison is meaningless).

⚠️ Column trap: 'ESOL predicted log solubility in mols per litre' is the OLD Delaney
model's PREDICTION — NOT the label. The target is the MEASURED column below.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

REPO = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_CSV = REPO / "data" / "delaney-processed.csv"

SMILES_COL = "smiles"
TARGET_COL = "measured log solubility in mols per litre"


def load_esol(csv_path: pathlib.Path = DEFAULT_CSV):
    """Return (smiles: list[str], y: np.ndarray[float]) of measured logS."""
    df = pd.read_csv(csv_path)
    smiles = df[SMILES_COL].astype(str).tolist()
    y = df[TARGET_COL].to_numpy(dtype=float)
    return smiles, y


def split_indices(n: int, seed: int = 0, val_frac: float = 0.1, test_frac: float = 0.1):
    """Deterministic train/val/test index split (fixed seed => reproducible)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    test = idx[:n_test]
    val = idx[n_test:n_test + n_val]
    train = idx[n_test + n_val:]
    return train, val, test
