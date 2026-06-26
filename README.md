# Scientific Foundation Model Lab

A **step-by-step ML teaching *and* training tool** — you click through a real machine-
learning pipeline one stage at a time, every step explains itself and is tunable, and it
**actually trains models on real data** (not a slideshow).

First task (M1): predict a molecule's **water solubility** (`logS`) from its structure.

- **Dual-use**: ① teaching (each step explains what/why + the risks, in plain language);
  ② a real tool (really trains, keeps a run history, lets you pick the best model).
- Part of the **scifm** series — the hands-on / capability arm of the Science FM Atlas.
  Long-term aim: bring this muscle to **flow-battery electrolyte** R&D.

## Run it

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build
streamlit run experiments/001_esol_mlp/app.py                        # opens http://localhost:8501
```
(Datasets are committed under `data/`, so it runs out of the box.)

## The wizard (7 steps, you click through)

`🎯 开始 → ① 加载数据 → ② EDA → ③ 特征工程(选 X 列) → ④ 建模训练 → ⑤ 评估 → ⑥ 变量&模型选择 → ⑦ 总结`

Each step: a one-line "what this does", the relevant **controls** (adjust → re-run), the
**output of that step**, and a **risk/考量** note. Choices flow forward (e.g. EDA's
correlation ranking pre-selects which columns become X).

- **① 加载数据** — pick a dataset, see rows/cols, which column is **Y**, each column's role, source brief.
- **② EDA** — target distribution; per-column distribution + skew; **each column's correlation with Y** (→ suggests X).
- **③ 特征工程** — choose feature source + **tick exactly which columns are X** (corr + RandomForest-importance shown as guidance); train/val/test split; standardize + clip.
- **④ 建模** — a PyTorch MLP (architecture/lr/layers tunable); **live train-vs-val loss curve** (see overfitting happen).
- **⑤ 评估** — predicted-vs-true on the held-out test set; RMSE/MAE vs a predict-mean baseline.
- **⑥ 变量 & 模型选择** — RF feature importances; a **run-history table** of every version you trained + "auto-pick best".
- **⑦ 总结** — plain-language recap. (`📖 术语` expander explains FM-era terms.)

## Datasets (switchable in step 1)

| key | dataset | molecules | Y column | source |
|---|---|---|---|---|
| `esol` | ESOL / Delaney | 1,128 | `measured log solubility...` | Delaney 2004, via MoleculeNet/DeepChem (small standard benchmark) |
| `aqsoldb` | AqSolDB | 9,982 | `Solubility` | Sorkun 2019, *Scientific Data* (largest curated aqueous-solubility set) |

Both predict **logS** (log₁₀ solubility, mol/L; more negative = less soluble). Add more in the `DATASETS` dict in `app.py`.

## Design principles (also the template for future projects)

1. **Make every detail visible + adjustable** — if it's not shown in the UI, assume it wasn't done.
2. **Step-by-step, not auto-run-everything** — you advance manually; each step shows its result before the next.
3. **Real data, real PyTorch / RandomForest** — no fake numbers.
4. **Plain language** — minimal jargon; terms pitched to the user's level (solid classical ML; learning the FM era).
5. **Steps compose** — EDA → feature selection → model → evaluation.
6. Matplotlib labels stay **English** (no CJK font on the box → 方块); Chinese lives in markdown.

## Files

```
experiments/001_esol_mlp/
  app.py         # the Streamlit wizard (the product)
  pipeline.py    # the real engine: featurize / feature_importance / train_eval
  baseline.py train.py evaluate.py visualize.py   # standalone CLI versions
  NOTES.md SPEC.md results.md                       # principle / spec / evidence
src/datasets/esol.py   # ESOL loader + fixed split
data/                  # delaney-processed.csv, aqsoldb.csv
requirements.txt
```

## Status / next

- ✅ **M1 done** — solubility MLP wizard, ESOL + AqSolDB, full pipeline visible & tunable.
- Next ideas: model choice in step 4 (Linear / RandomForest / MLP) to compare; later milestones
  (GNN, 3D/Uni-Mol, MACE features); eventually retarget to flow-battery electrolyte properties.
