# Scientific Foundation Model Lab

**Can a molecule's structure help predict how well it dissolves in water?** I built an interactive lab where a researcher can compare a neural network with a simple guess, inspect every miss and decide what to test next.

On one fixed ESOL test split, the model came closer to the measured value for **98 of 113 molecules**. Using the training average was better for the other 15.

![Each mark is one test molecule. The model was closer for 98, the mean for 15. Mean absolute error fell from 1.638 to 0.399 logS units.](docs/test-comparison.png)

[Inspect all 113 predictions](docs/test-predictions.csv) · [Check the run settings and results](docs/benchmark.json) · [Reproduce this run](docs/reproduce.py)

## Where would the model mislead you?

For **glycerol**, the model was close to the measurement and the average was far off. For **gentisin**, the simple average was closer. Both are in the [test table](docs/test-predictions.csv). Sort by `model_abs_error` to find the cases worth investigating before using a prediction to prioritize an experiment.

![Predicted versus measured logS for all 113 test rows. Glycerol is close to the diagonal while gentisin is a large miss.](docs/prediction-errors.png)

The target, **logS**, is a logarithmic measure of solubility. A one-unit error means a factor of ten in concentration. The mean absolute error was 0.399 logS for the model and 1.638 for the baseline. These are results from one random split of a public dataset. New chemical families and laboratory decisions would need separate validation.

## How the comparison stays fair

- **Train** on 902 molecules using 217 RDKit descriptors and a PyTorch neural network. The baseline predicts the mean of these training measurements for every molecule.
- **Select** the checkpoint on 113 validation molecules. The app uses training data for feature guidance and ranks comparable runs by validation error. Changing test labels cannot improve a run's validation score.
- **Evaluate** the fixed configuration on the remaining 113 molecules. The [test file](experiments/001_esol_mlp/test_selection.py) checks the selection logic. Exploring test scores while tuning would weaken the comparison.

## Run the example or explore the lab

The example uses the [app's training engine](experiments/001_esol_mlp/pipeline.py) and data included in this repository. The [earlier command-line experiment](experiments/001_esol_mlp/results.md) is a separate run.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python docs/reproduce.py
python experiments/001_esol_mlp/test_selection.py
streamlit run experiments/001_esol_mlp/app.py
```

The [interactive app](experiments/001_esol_mlp/app.py) uses Chinese controls. Pick a dataset, explore the measurements, select features, train a model, examine its errors, compare configurations and review the summary. The example script regenerates the JSON and CSV above with seed 0. See the recorded library versions when comparing runs.

## Datasets (switchable in step 1)

| key | dataset | molecules | Y column | source |
|---|---|---|---|---|
| `esol` | ESOL / Delaney | 1,128 | `measured log solubility...` | Delaney 2004, via MoleculeNet/DeepChem (small standard benchmark) |
| `aqsoldb` | AqSolDB | 9,982 | `Solubility` | Sorkun 2019, *Scientific Data* |

Both predict **logS** (log₁₀ solubility, mol/L; more negative = less soluble). The results above use ESOL only.
