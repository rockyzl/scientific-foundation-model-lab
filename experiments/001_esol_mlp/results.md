# Milestone 1 — Results

Reference run (Claude as mentor wrote a fully-commented version; Lu can re-implement
from scratch for the hands-on rep). Date: 2026-06-22.

## Headline
| model | test RMSE | test MAE |
|---|---|---|
| predict-mean baseline | 2.193 | 1.638 |
| **ESOL MLP (RDKit descriptors)** | **0.631** | **0.430** |

→ MLP beats the baseline by ~3.5× on RMSE. **Acceptance #4: PASS ✅**

## The bug we hit (the real lesson of the day)
First training run **exploded**: val RMSE ≈ 1.6 million, predictions in the millions.
Cause: a few RDKit descriptors (notably **`Ipc`**) blow up to ~1e30 for some molecules;
even after standardization they destabilized the network. Fix: zero-scale constant
columns + **clip standardized features to [-5, 5]**. After that, training was stable.
**Lesson: "it ran" ≠ "it's right" — always sanity-check the loss scale; feature
sanitation matters as much as the model.**

## Overfitting / early stopping (acceptance #2)
Early-stopped around ~50 epochs (patience = 30 on val MSE). `loss_curve.png`: train loss
keeps dropping while val flattens — stopping there is what prevents memorizing the train set.

## Learning-rate ablation (acceptance #3)
| lr | val RMSE | epochs to early-stop | note |
|---|---|---|---|
| 1e-3 (default) | 0.529 | 50 | good |
| 1e-2 (×10) | 0.533 | 70 | still fine — Adam adapts the step size, so 10× didn't diverge here |
| 1e-4 (÷10) | 0.549 | 145 | **"too small = crawls"**: ~3× more epochs for slightly worse result |

Takeaway: with **Adam + clipped features** the model is fairly lr-robust near 1e-3; the
real danger in M1 was **feature scale**, not the learning rate.

## Largest-error molecules (acceptance #5)
Big halogenated aromatics (e.g. octachloro-biphenyl), large rigid polycyclic aromatics,
and a steroid — all known hard cases for 2D-descriptor solubility models (rigid /
highly-symmetric / very low-solubility tails).

## What I learned (acceptance #6)
- The full hand-written loop: data → features → MLP → MSE → Adam → train loop →
  early stopping → test eval. No Trainer, no Lightning.
- A real **exploding-training** failure and how to diagnose + fix it.
- **Baseline-first discipline**: 2.193 is the bar; an improvement only counts against it.

## Product hook (the 5th payoff)
`SMILES → features → small model → property + error` is the skeleton of the
flow-battery electrolyte property predictor. Next natural step: swap the target from
generic solubility to **electrolyte solubility / redox potential**.

## Files
`baseline.py` · `featurize.py` · `train.py` · `evaluate.py` · `best.pt` ·
`loss_curve.png` · `prediction_plot.png` · `NOTES.md` (principles) · `SPEC.md`
