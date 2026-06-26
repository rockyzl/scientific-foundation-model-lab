"""SMILES -> fixed-length numeric feature vectors (RDKit descriptors).

PRINCIPLE (NOTES.md §2): a neural net eats numbers, not text. Each SMILES becomes a
fixed-length vector of molecular descriptors (MolWt, LogP, #H-donors, TPSA, ...).
We use RDKit's full 2D descriptor list (~210 numbers per molecule).
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

from src.datasets.esol import load_esol

# Each entry is (descriptor_name, function(mol) -> float). ~210 descriptors.
_DESCRIPTORS = list(Descriptors.descList)


def smiles_to_features(smiles: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, ok): X has one row per VALID molecule (in order); ok[i] is False
    if RDKit could not parse smiles[i]. Non-finite descriptor values -> 0.
    """
    rows: list[list[float]] = []
    ok: list[bool] = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            ok.append(False)
            continue
        vals: list[float] = []
        for _name, fn in _DESCRIPTORS:
            try:
                vals.append(float(fn(mol)))
            except Exception:
                vals.append(np.nan)  # some descriptors fail on some molecules
        rows.append(vals)
        ok.append(True)
    X = np.nan_to_num(np.asarray(rows, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    return X, np.asarray(ok, dtype=bool)


def load_features():
    """Convenience: ESOL -> (X, y, smiles) keeping only molecules RDKit could parse.
    X[i] aligns with y[i] and smiles[i]."""
    smiles, y = load_esol()
    X, ok = smiles_to_features(smiles)
    smiles_valid = [s for s, keep in zip(smiles, ok) if keep]
    return X, y[ok], smiles_valid
