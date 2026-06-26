# Milestone 1 — ESOL MLP baseline (hand-written)

**Goal:** build the full training loop yourself and get the real "training feel".
**No HF Trainer, no Lightning** — that's the point of M1.

- **Data:** ESOL (~1128 molecules, SMILES → measured log solubility `logS`).
- **Features:** RDKit descriptors → small MLP. (Graphs come in M3 — don't jump ahead.)
- **Build yourself:** Dataset · DataLoader · MLP · MSE loss · Adam · train loop ·
  train/val/test split · early stopping · checkpoint · a train-vs-val loss curve.

## Acceptance criteria (ALL must pass — this is what makes it mentor-graded)
1. All hand-written, **fixed seed, reproducible**, no Trainer/Lightning. Test set touched **once**.
2. train/val/test split; **plot train vs val loss** and explain where overfit starts +
   which epoch early-stopping fires.
3. Two ablations recorded: **lr ×10 and ÷10** — what happened each time.
4. Report **test RMSE & MAE**, and it must **beat a dumb baseline (predict the mean)** —
   proves the model actually learned something.
5. **prediction-vs-true scatter**; name the molecules with the largest errors.
6. 200-word **"what I learned / got burned by"**.

## Deliverables (`experiments/001_esol_mlp/`)
```
featurize.py        # SMILES -> RDKit descriptors (handle NaN / failed parses)
train.py            # the hand-written training loop
evaluate.py         # RMSE / MAE + prediction plot
results.md          # answers: did it learn? how strong is the baseline?
                    #          where are the big errors? what's the next step?
loss_curve.png
prediction_plot.png
```

## Done =
Ping the mentor → I reproduce your result (Checker pass) → we open Milestone 2
(`002_solubility_model_comparison`, where seed-variance becomes the rule).
