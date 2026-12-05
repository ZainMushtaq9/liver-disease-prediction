# Liver Disease Prediction — Indian Liver Patient Dataset

Predicting liver disease from routine blood-test features: age, gender and
nine laboratory measurements for 583 patients.

## Headline result

**Random Forest — test accuracy 0.7607**, the best honest accuracy on the
held-out test set (117 patients), and the best of the four models at
recognising healthy patients (no-liver recall 0.4118).

The honest context: 71.4% of patients have liver disease, so a classifier
that always predicts liver disease already scores 0.7094 accuracy without
learning anything. Random Forest also has the best test ROC-AUC (0.8310).
Logistic Regression (0.8235) is degenerate — it predicts liver disease for
every test row (liver recall 1.0000, no-liver recall 0.0000), so its
accuracy is exactly the dummy baseline's 0.7094. This is a below-95%
ceiling topic: the best accuracy is about 76%, and the report states why.

## Results (test set, n = 117)

| Model | Train acc | CV acc | Test acc | Precision | Recall (liver) | Recall (no liver) | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.7146 | 0.7146 | 0.7094 | 0.7094 | 1.0000 | 0.0000 | 0.8300 | 0.8235 |
| **Random Forest** | 1.0000 | 0.7125 | **0.7607** | 0.7895 | 0.9036 | 0.4118 | 0.8427 | 0.8310 |
| Gradient Boosting | 0.7983 | 0.7125 | 0.6923 | 0.7196 | 0.9277 | 0.1176 | 0.8105 | 0.7746 |
| XGBoost | 0.9742 | 0.7060 | 0.7094 | 0.7475 | 0.8916 | 0.2647 | 0.8132 | 0.7732 |
| Dummy (always liver) | — | — | 0.7094 | — | 1.0000 | 0.0000 | — | 0.5000 |

- Random Forest memorises the training set (train accuracy 1.0000 vs test
  0.7607) but still gives the best test result.
- Gradient Boosting scores below the dummy baseline on test accuracy
  (0.6923); XGBoost ties the dummy exactly (0.7094).
- Cross-validated accuracy for all four models sits at 0.7060–0.7146 —
  the same narrow band as the test scores. Verdict: ceiling-limited.

## What the notebook does

- Scores a dummy always-predict-the-majority-class baseline **before**
  any real model, and judges every model against it.
- Reports recall for **both** classes, so an all-positive model cannot
  hide behind accuracy or ROC-AUC.
- Engineers five features: direct-to-total bilirubin ratio, AST/ALT
  ratio, bilirubin per albumin, and log transforms of total bilirubin and
  aspartate aminotransferase (the enzyme values are extremely skewed —
  aspartate aminotransferase max 4929 vs median 42).
- Tunes all four models with grid search on ROC-AUC under 5-fold
  stratified cross-validation, inside a leakage-safe preprocessing
  pipeline (median imputation + scaling, one-hot encoding for gender).

## Prediction demo

The notebook's final cell predicts the first 3 held-out test rows with
the best-by-ROC-AUC model (Random Forest, test ROC-AUC 0.8310): **2/3 correct** — rows 1
and 2 (liver disease) correct, row 3 predicted liver disease but truly no
liver disease. The honest headline stays Random Forest at 0.7607.

## Figures

![Feature distributions by class](figures/feature-distributions.png)

![Correlation heatmap](figures/correlation-heatmap.png)

![ROC curves on the held-out test set](figures/roc-curves.png)

![Confusion matrices for all four models](figures/confusion-matrices.png)

![Random Forest feature importance](figures/rf-feature-importance.png)

![XGBoost feature importance](figures/xgboost-feature-importance.png)

## Files

- `21-liver-disease-prediction-github.ipynb` — the full executed
  notebook: 36 code cells, stored outputs, no markdown cells.
- `REPORT.md` — full report: gap, innovation, methodology, dataset,
  results, validation, prediction demo, future plan, references,
  reproducibility.
- `figures/` — the notebook's own plot outputs as PNG files.
- `data/indian_liver_patient.csv` — the dataset (583 patients, 11 columns).

## Reproducibility

Run the notebook top to bottom with `indian_liver_patient.csv` in the
same folder. Python 3, pandas, NumPy, matplotlib, seaborn, scikit-learn,
XGBoost. Fixed `random_state=42` throughout, so re-running reproduces the
same split and numbers. The notebook writes `results_summary.csv` itself.
