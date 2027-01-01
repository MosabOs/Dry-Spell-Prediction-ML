# Dry Spell Prediction — Machine Learning Project

A reproducible machine-learning project for predicting dry-spell warning labels from historical climate and temporal information in **Gadarif State, Sudan**.

This repository documents the complete workflow: dataset inspection, exploratory data analysis, preprocessing and feature engineering, model experiments, diagnostics, final model selection, and test-set inference.

> **Project status:** The final model and test predictions have been generated and locally verified. The official 2026 competition submission schema has not been confirmed in this project. The generated CSV is therefore a reproducible prediction artifact, not a claim of compliance with an official submission format.

## Project at a glance

| Item | Description |
|---|---|
| Task | Binary classification |
| Target | `dryspell_warn_7d` |
| Study area | Gadarif State, Sudan |
| Training observations | 2,214 |
| Test observations | 738 |
| Raw climate features | 16 |
| Final feature set | 4 temporal features |
| Validation strategy | Chronological split |
| Final model | Temporal-Only |
| Decision threshold | 0.85 |

## 1. Problem statement

The goal is to predict the binary target `dryspell_warn_7d` using historical observations.

The project treats this as a forward-looking classification task. A useful warning should identify potential dry-spell risk early enough to support planning; detecting an event only after it has happened would have limited practical value.

The precise operational definition of a dry spell and the real-world availability time of every climate variable are not established by the dataset files alone. This repository therefore does not claim that all operational-leakage questions have been resolved.

## 2. Dataset

The integrated dataset contains climate variables supplied as separate training and test CSV files. The training data includes the target file `solution_train.csv`; test labels are unavailable.

| Dataset | Rows | Columns |
|---|---:|---:|
| Integrated training data | 2,214 | 18 |
| Integrated test data | 738 | 17 |

The integrated datasets contain a date field and 16 climate features. The target column is `dryspell_warn_7d` and is present only in the training data.

### Temporal coverage

- Training: 2002-07-01 to 2019-10-31
- Test: 2020-07-01 to 2025-10-31
- Model-development split: training observations through 2015 for training, and 2016–2019 for validation.

The chronological split evaluates models on later observations rather than randomly mixing dates across training and validation.

### Climate variables

The source files cover soil moisture, dew point, maximum surface temperature, sea-level pressure, sea-surface temperature, water deficit, surface pressure, temperature, and vapour pressure deficit.

Missing values are present in the test data and were investigated during data understanding and preprocessing. Missingness is not assumed to be random without evidence.

## 3. Project workflow

The work is organized into six notebooks and reusable Python modules.

| Notebook | Purpose |
|---|---|
| `01_dataset_understanding.ipynb` | Inspect raw datasets, schemas, date coverage, alignment, and missingness |
| `02_exploratory_data_analysis.ipynb` | Explore target distribution, feature distributions, temporal patterns, and relationships |
| `03_data_preprocessing.ipynb` | Prepare data and engineer temporal and climate-derived features |
| `04_model_training.ipynb` | Train and compare candidate models using chronological validation |
| `05_model_diagnostics_and_robustness.ipynb` | Examine model behavior, temporal performance, calibration, and robustness |
| `06_final_model_selection_and_submission.ipynb` | Select and fit the final model, generate test predictions, and verify saved artifacts |

### Reusable source modules

- `src/data_loader.py` — dataset loading, standardization, and merging utilities.
- `src/feature_engineering.py` — temporal, lag/rolling, and domain-informed feature engineering.
- `src/model_evaluation.py` — model evaluation utilities.
- `src/model_tuning.py` — Random Forest tuning utilities.

## 4. Feature engineering

The project investigated several feature groups:

- **Calendar features:** `month`, `day_of_year`, `day_of_year_sin`, and `day_of_year_cos`.
- **Lag and rolling features:** features based on previous observations, with calculations grouped by year where implemented.
- **Domain-informed features:** changes in soil moisture and water deficit, temperature–dew-point spread, and sea-surface-temperature contrast.
- **Additional climate indicators:** derived indicators representing atmospheric moisture and thermal or soil-atmosphere stress.

Lag and rolling windows are based on previous observations. They should not automatically be interpreted as exact calendar-day windows when the observation sequence contains gaps.

Feature availability at the actual warning-issuance time remains an important limitation to verify with the competition or data provider.

## 5. Model experiments and selection

Multiple model and feature configurations were investigated. The experiments used chronological validation to better reflect prediction on future observations.

The final selection in Notebook 06 is a **Temporal-Only** model using four calendar-derived features:

- `month`
- `day_of_year`
- `day_of_year_sin`
- `day_of_year_cos`

The selected decision threshold is **0.85**.

This is a deliberate operating-point choice that prioritizes detecting positive warning cases (high recall) over maximizing overall accuracy. It should not be described as the configuration with the highest accuracy.

## 6. Validation results

The selected model's reported validation metrics at threshold 0.85 are:

| Metric | Validation result |
|---|---:|
| Accuracy | 0.8862 |
| Precision | 0.3855 |
| Recall | 0.8649 |
| F1-score | 0.5333 |

### Important baseline comparison

The validation set is imbalanced. An all-negative classifier achieves an accuracy of approximately **0.9248**, which is higher than the selected model's accuracy of **0.8862**.

Consequently, the selected model does **not** outperform the all-negative baseline on accuracy. Its rationale is the substantially higher ability to identify positive cases, reflected in its recall. This trade-off must be considered when judging the model for an operational warning use case.

These are validation results, not test-set metrics. Test labels are unavailable, so test accuracy, precision, recall, and F1 cannot be calculated from the supplied data.

## 7. Final model and test predictions

After selecting the configuration, the final model was fitted using all **2,214 labeled training observations** and the four temporal features.

The model generated predictions for all **738 test observations**:

| Predicted class | Count |
|---|---:|
| Positive (`1`) | 106 |
| Negative (`0`) | 632 |
| Total | 738 |

The prediction file contains:

- `date`
- `prediction`
- `probability`

The final prediction artifact is `data/processed/final_test_predictions.csv`.

The saved model and metadata are:

- `models/final_model/temporal_only_final_model.joblib`
- `models/final_model/final_model_metadata.json`

The final notebook records integrity checks for the prediction file and verifies that predictions reproduced after reloading the saved model match the original predictions.

> The data and model artifacts are intentionally excluded from normal Git tracking by `.gitignore`. They must be available locally, or distributed through the project's designated artifact/release process, for the full workflow to run. Cloning the repository alone does not download these ignored files.

## 8. Repository structure

```text
Dry-Spell-Prediction-ML/
├── notebooks/
│   ├── 01_dataset_understanding.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_data_preprocessing.ipynb
│   ├── 04_model_training.ipynb
│   ├── 05_model_diagnostics_and_robustness.ipynb
│   └── 06_final_model_selection_and_submission.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── model_evaluation.py
│   └── model_tuning.py
├── data/                  # Local data; ignored by Git
├── models/                # Local model artifacts; ignored by Git
├── reports/               # Reserved for project reports
├── config.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 9. Installation and reproducibility

### Requirements

- Python 3.12 (the project environment used during development)
- Git
- Jupyter Notebook or JupyterLab

### Setup

Clone the repository:

```bash
git clone https://github.com/MosabOs/Dry-Spell-Prediction-ML.git
cd Dry-Spell-Prediction-ML
```

Create and activate a virtual environment.

**Windows — Git Bash:**

```bash
python -m venv .venv
source .venv/Scripts/activate
```

**Windows — PowerShell:**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the pinned dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Launch Jupyter:

```bash
jupyter notebook
```

Open and run the notebooks in numerical order, beginning with `01_dataset_understanding.ipynb`.

### Data and model artifacts

Because `data/` and `models/` are ignored by Git, make sure the required input CSV files and saved artifacts are present in the expected local paths before running notebooks that depend on them. The Git history alone does not contain these ignored files.

For reproducibility, use the project's pinned `requirements.txt` rather than installing unpinned package versions.

## 10. Limitations

- Test labels are unavailable; therefore, no test-set performance metrics are reported.
- The selected model's validation accuracy is lower than the all-negative baseline. Its selection prioritizes recall, not accuracy.
- The validation set is used for model and threshold selection; it is not an independent external test of generalization.
- The exact operational definition of the target and the timing at which each climate feature becomes available should be confirmed with the data provider or competition organizers.
- The generated prediction CSV has not been confirmed against an official 2026 submission schema.
- The model's usefulness for real agricultural decisions requires further temporal, geographic, and operational validation.

## 11. Future work

- Confirm the official target definition, warning horizon, and submission format.
- Verify feature availability at the intended prediction time and investigate potential operational leakage.
- Evaluate the model on additional independent time periods or locations when suitable labeled data becomes available.
- Revisit the accuracy–recall trade-off using the competition's confirmed evaluation metric and the intended cost of missed warnings versus false alarms.
- Improve artifact documentation and provide a fully reproducible environment and data-access procedure.

## 12. Author

**Mosab Os**  
Computer Engineering | Machine Learning and AI

GitHub: [MosabOs](https://github.com/MosabOs)  
Project repository: [Dry-Spell-Prediction-ML](https://github.com/MosabOs/Dry-Spell-Prediction-ML)

---

*This repository documents data analysis, feature engineering, model experimentation, validation, and reproducible inference. Reported results are limited to the supplied data and the validation procedure described above.*
