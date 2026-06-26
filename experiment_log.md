# Experiment Log

One row per experiment. The point is to work like a research engineer — every run
leaves a trace: what you tried, whether it beat the baseline, and the next idea.
Fill a row the same day you run it. (A run with no row didn't happen.)

| Date | Experiment | Dataset | Model | Target | Test metric | Beat baseline? | What worked | What failed | Next idea |
|------|-----------|---------|-------|--------|-------------|----------------|-------------|------------|-----------|
| 2026-06-22 | 001_esol_mlp | ESOL (1128) | RDKit desc → MLP | logS | RMSE 0.631 / MAE 0.430 | YES (baseline 2.193) | clip features [-5,5] → stable; descriptors+MLP enough | 1st run exploded (Ipc descriptor ~1e30 → val RMSE 1.6M) | M2: RF vs MLP(desc) vs MLP(fingerprint), seed variance |
