# Scientific Foundation Model Lab

> **Goal:** become an AI Research Engineer who can **read, reproduce, and improve**
> Scientific Foundation Models — not "learn AI". The test: given any new molecular
> dataset or model repo, I can train a baseline, pick the right representation, run a
> foundation model, add a small improvement, and **know whether it actually helped.**

The hands-on / capability arm of **scifm**. (`../scifm-01-registry/` = the "does it
actually run" registry/ledger; this lab = "can I build / modify it".) One family,
**one shared flow-battery electrolyte dataset** (Week 11 — the scifm moat thesis).
Not a separate lab.

## Why this lab (one artifact, five payoffs)

This is **first a self-learning project**, and every milestone is structured so the
**same artifact** serves all five — no tradeoff between them:

1. **Learn** — you write the core code by hand; you understand every moving part.
2. **Capability** — real model train/design/reproduce muscle (the current gap).
3. **Experience** — a real repo with runs, results, and decisions.
4. **Showcase** — something to put on GitHub / LinkedIn / the site.
5. **Product** — each piece has a hook into ChemGraph / flow-battery screening.

**Per-experiment convention (every `NNN_*/` folder carries all three):**
- `NOTES.md` — the **principle / 原理**: what each step is and *why* (write/read this first).
- `results.md` — the **evidence**: numbers, what worked, what failed, did it beat baseline.
- a **product hook** — one line in NOTES on how it feeds ChemGraph / flow-battery.

Mentor does setup + spec + review; **you write the learning-critical code.** Every step
gets explained as we go — understanding > velocity.

## The loop
```
public molecular data → baseline → graph model → 3D model
→ foundation-model inference → one small improvement → technical note
```

## 4-week core (do this first — each is a standalone win)
- **W1 — `experiments/001_esol_mlp/`** — hand-written ESOL solubility trainer (no HF
  Trainer / Lightning). Spec: `experiments/001_esol_mlp/SPEC.md`.
- **W2 — `002_solubility_model_comparison/`** — RF vs MLP(descriptors) vs MLP(fingerprint), with seed variance.
- **W3 — `003_gnn_esol/`** — first GNN (PyTorch Geometric); graph vs descriptor.
- **W4 — `004_mace_features/`** — RDKit vs RDKit+MACE features: first real "does the physics feature help?" cycle.

## +4 optional (W5–8)
3D conformer pipeline → MACE-MDP inference → Uni-Mol reproduction → a mini technical note.
W9–12 stretch: QM9, equivariance experiment, the flow-battery candidate dataset, a ChemGraph plugin.

## Three rules baked in (Checker flags — non-negotiable)
1. **Smoke-test niche repos on Day 1.** Before betting weeks on MACE-MDP (a personal
   repo), confirm it installs + runs on ONE molecule; fallback = official MACE
   foundation, or `xtb` for dipole. Don't discover breakage in Week 5.
2. **Seed variance is law.** Any "X beats Y" = mean±std over **≥3 seeds**; an
   improvement counts only if it clears the baseline's own variance. No noise-as-result.
3. **Aim improvements at the wedge.** The "own improvement" targets **solubility /
   redox potential** (flow-battery figures of merit), not dipole.

## Mentor contract
Each milestone: mentor writes the spec + acceptance criteria → you build → mentor
Checker-reviews your code AND your "did it beat baseline" claim. **Pace by milestone,
not calendar** — a busy week just means the next milestone lands later, not failure.

## Cadence
~4–5 hrs/week: 90min read · 120min code · 60min write-up. **At least one commit + one
result note per milestone.** The enemy is thinking a lot and leaving no commit.

## Success criteria (8 weeks)
1. Take a new molecular dataset → train a baseline yourself.
2. Judge which of descriptor / fingerprint / GNN / 3D fits the problem.
3. Run a scientific foundation model end-to-end.
4. Use a foundation model's output as a feature in your own model.
5. Write a clear experiment report.
6. Wire a result into ChemGraph / flow-battery candidate screening.
