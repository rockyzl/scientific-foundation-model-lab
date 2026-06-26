# Milestone 1 — Principles (read this BEFORE you code)

This file is the "原理" layer: what each step is and **why**. The point of M1 is not a
good solubility model — it's that you understand every moving part of training one.

## What we're doing
Predict a molecule's **water solubility** (`measured logS`, ESOL/Delaney dataset) from
its **structure** (SMILES). It's a regression: input = molecule, output = one number.
M1 is the simplest honest version: descriptors → a small neural net.

## The pipeline, step by step

**1. Data.** ESOL = 1128 molecules, each with a SMILES and a measured logS.
Target column = `measured log solubility in mols per litre`. ⚠️ There's also an
`ESOL predicted ...` column — that's an OLD model's guess, NOT the label. Don't train on it.

**2. Featurization (SMILES → numbers).** A neural net eats fixed-length number vectors,
not text. RDKit computes molecular **descriptors** — hand-derived quantities like
molecular weight, logP, # H-bond donors, polar surface area, ring count. Each molecule →
one vector of ~6–200 numbers. *Why standardize (subtract mean / divide std)?* Because
descriptors live on wildly different scales (MW ~100s, #donors ~0–5); without scaling, the
big-magnitude features dominate the gradients. Some SMILES fail to parse → handle them
(drop, record a mask) instead of crashing.

**3. Model — MLP (multi-layer perceptron).** A stack: `Linear → ReLU → Linear`. A `Linear`
layer is `y = Wx + b` (a learned weighted sum). The **ReLU** (`max(0,x)`) is the
nonlinearity — *without it, stacking Linears collapses to one Linear* and you can only fit
straight lines. Input dim = #descriptors, output dim = 1 (the predicted logS).

**4. Loss — MSE** (mean squared error). Measures how wrong predictions are; squaring
punishes big misses harder. Training = make this number small.

**5. Optimizer — Adam (gradient descent).** Principle: compute the gradient of the loss
w.r.t. every weight (which way is "downhill"), then step the weights a little in that
direction. **Learning rate** = step size. Too big → you overshoot/diverge; too small →
you crawl. (You'll *see* this in the lr ablation, SPEC #3.)

**6. Training loop.** For each epoch, for each batch: forward (predict) → compute loss →
`zero_grad` → `backward` (backprop computes gradients) → `step` (update weights). Repeat.

**7. Overfitting + validation.** If train loss keeps dropping but **val** loss starts
rising, the model is memorizing the training set, not learning the pattern. That's why you
hold out val (tune on it) and test (touch ONCE, at the very end — your honesty check).

**8. Early stopping.** Keep the checkpoint with the best val loss; stop when val hasn't
improved for N epochs. It's a literal stopping criterion against overfit.

**9. Baseline.** Predict the training mean for everyone → **test RMSE = 2.193** (already
computed by `baseline.py`). If your MLP can't beat 2.193, it learned nothing (acceptance #4).

**10. Metrics.** RMSE (`sqrt(mean((y-ŷ)²))`, same units as logS, outlier-sensitive) and
MAE (`mean(|y-ŷ|)`, robust). Report both on test.

## By the end you should be able to answer
- Where did overfitting start, and how did early stopping respond?
- What did lr×10 and lr÷10 each do?
- Which molecules had the largest errors, and any guess why?
- Did you beat 2.193? by how much?

## Product hook (the 5th payoff)
This exact pattern — `SMILES → features → small model → property + error` — is the
skeleton of the flow-battery electrolyte property predictor later. M1 is the toy version
of a real screening tool. Same code grows into ChemGraph input.
