# Liver Disease Prediction — Indian Liver Patient Records
An ML notebook, with a full 30-cell EDA,
model training and validation.
Training and results are identical to the checked baseline (same split,
seed 42, same cleaning, same 4 models, same 3-fold CV). Only the variable
names were renamed consistently throughout the notebook, and the EDA was
expanded to 30 cells (EDA 1–EDA 30). No new models were added and nothing
in the training pipeline was changed.
(low-correlation removal, Gender removal, BMI simulation, label noise) are
verified as well.
- **Dataset:** Indian Liver Patient Records — 583 rows, 10 features, target `Dataset` (1 = liver disease, 2 = no liver disease); 416 liver (71.4%) vs 167 non-liver (28.6%)
- **Notebook:** `liver-disease-prediction.ipynb` (48 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results
The 3-fold CV accuracies are listed in the table below — and the run achieves them exactly.
### Baseline — 3-fold CV on the training set (n=463)
| Model | Verified accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | **0.7278** | 0.7442 | 0.9425 | 0.8313 | 0.7348 |
| Random Forest | 0.7127 | 0.7552 | 0.8852 | 0.8143 | 0.7266 |
| SVM | 0.7127 | 0.7152 | 0.9939 | 0.8318 | 0.6123 |
| Decision Tree | 0.6373 | 0.7665 | 0.7132 | 0.7354 | 0.6517 |
### Held-out test set (n=116, added validation)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | **0.7414** | 0.7477 | 0.9639 | 0.8421 | 0.7875 |
| Random Forest | **0.7414** | 0.7573 | 0.9398 | 0.8387 | 0.7618 |
| SVM | 0.7155 | 0.7155 | 1.0000 | 0.8342 | 0.6681 |
| Decision Tree | 0.6983 | 0.7264 | 0.9277 | 0.8148 | 0.7534 |
Precision, recall and F1 are for the liver-disease class. The catch: the
models barely recognise the non-liver class — SVM predicts liver disease
for all 116 test patients (non-liver recall 0.00), and the best model
identifies only 8 of 33 non-liver patients. Strongest features:
Direct_Bilirubin, then Total_Bilirubin; every patient with
Total_Bilirubin above 10 has liver disease.
looks impressive (accuracy 0.8793 with simulated BMI) but the BMI was
generated from the label itself, so that jump is leakage, not evidence —
see `REPORT.md` Section 6.9.
![Target balance](outputs/figures/eda05_target_balance.png)
![Correlation heatmap](outputs/figures/eda11_correlation_heatmap.png)
![Ranked correlation with liver flag](outputs/figures/eda25_feature_target_corr.png)
![Confusion matrices](outputs/figures/confusion_matrices.png)
![ROC curves](outputs/figures/roc_curves.png)
![Random Forest feature importance](outputs/figures/feature_importance.png)
## What's inside
- `liver-disease-prediction.ipynb` — clean notebook: 48 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
cleaning, 4 models + 3-fold CV, held-out test validation, correlation / feature-removal / Gender-removal / BMI / label-noise experiments, fairness check by Gender
- `data/indian_liver_patient.csv` — dataset (583 rows)
- `outputs/figures/` — 30 PNG charts
- `outputs/tables/` — 25 CSV tables (CV results, model comparison, classification report, dataset summary, …)
## How to run
```bash
cd 21-liver-disease-prediction
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
liver-disease-prediction.ipynb \
--output liver-disease-prediction.ipynb \
--ExecutePreprocessor.timeout=900
```
Runs in about 10 minutes on the shared VM used here and regenerates
`outputs/figures/` and `outputs/tables/`.
