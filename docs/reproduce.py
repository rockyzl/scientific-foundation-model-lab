"""Run one fixed ESOL comparison with the app's engine. No feature search."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import rdkit
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments" / "001_esol_mlp"))
import pipeline as lab
from src.datasets.esol import DEFAULT_CSV


def main():
    torch.set_num_threads(1)
    smiles, y = lab.load_raw()
    features, ok, _ = lab.featurize(smiles, "all")
    names = pd.read_csv(DEFAULT_CSV)["Compound ID"].to_numpy()[ok]
    y = y[ok]
    valid_smiles = [s.strip() for s, good in zip(smiles, ok) if good]
    train, val, test = lab.split_indices(len(y), seed=0)
    run = lab.train_eval(features, y, valid_smiles, seed=0)
    assert not run["exploded"]
    np.testing.assert_array_equal(run["ytrue"], y[test])
    mean = y[train].mean()
    predictions = run["pred"]
    errors = abs(predictions - y[test])
    naive = abs(mean - y[test])
    rows = pd.DataFrame({
        "source_index": np.flatnonzero(ok)[test],
        "compound": names[test],
        "measured_logS": y[test],
        "mean_guess": mean,
        "model_logS": predictions,
        "mean_abs_error": naive,
        "model_abs_error": errors,
    })
    rows.to_csv(HERE / "test-predictions.csv", index=False, float_format="%.7f")
    summary = {
        "versions": {"torch": str(torch.__version__), "rdkit": rdkit.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "seed": 0, "input_rows": len(smiles), "train": len(train),
        "validation": len(val), "test": len(test),
        "descriptors": run["n_features"], "epochs": run["epochs"],
        "mean_guess": float(mean), "baseline_rmse": run["baseline_rmse"],
        "model_rmse": run["test_rmse"], "baseline_mae": float(naive.mean()),
        "model_mae": run["test_mae"], "model_closer": int((errors < naive).sum()),
        "mean_closer": int((naive < errors).sum()), "ties": int((errors == naive).sum()),
    }
    text = json.dumps(summary, indent=2)
    (HERE / "benchmark.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
