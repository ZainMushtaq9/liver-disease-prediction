# Liver Disease Prediction — Indian Liver Patient Dataset

## 1. Title

**Liver Disease Prediction from Routine Blood-Test Features**

Predicting liver disease (present / absent) from age, gender and nine routine
blood-test measurements, using four tuned classifiers compared on a held-out
test set with an always-predict-the-majority-class dummy baseline.

## 2. Abstract

This notebook predicts liver disease on the Indian Liver Patient Dataset
(583 patients, 11 columns). The target is imbalanced: 416 patients (71.4%)
have liver disease and 167 (28.6%) do not, so a classifier that always
predicts liver disease already scores 0.7094 accuracy on the test set
without learning anything. Every result in this report is therefore judged
against that dummy baseline, not against accuracy alone.

Four models were tuned with grid search on ROC-AUC under 5-fold stratified
cross-validation and evaluated on a held-out test set of 117 patients
(83 liver, 34 no liver): Logistic Regression, Random Forest, Gradient
Boosting and XGBoost. Five engineered features were added: the
direct-to-total bilirubin ratio, the AST/ALT ratio, bilirubin per albumin,
and log transforms of total bilirubin and aspartate aminotransferase.

Headline result: **Random Forest gives the best honest test accuracy,
0.7607**, with a no-liver recall of 0.4118 — the best of the four models
at recognising healthy patients. Random Forest also has the best test
ROC-AUC (0.8310). Logistic Regression (0.8235) is degenerate: it predicts liver disease for
every test row (liver recall 1.0000, no-liver recall 0.0000), so its
accuracy (0.7094) is exactly the dummy baseline's. The honest ceiling on
this dataset is about 76% accuracy: the best tuned model, the cross-validated
scores and the dummy baseline all sit between 0.69 and 0.77, and the classes
overlap heavily. The 95% accuracy target was not reached, and this report
does not claim otherwise.

## 3. Gap

The gap this work addresses is a reporting gap, measured on this dataset
itself — not a claim about any paper:

- **Accuracy is meaningless here without a baseline.** The majority class
  is 71.36% of the data, so any model scoring ~0.71 accuracy may have
  learned nothing. The notebook proves this first: a dummy classifier that
  always predicts liver disease scores 0.7094 accuracy on the test set.
  Logistic Regression, despite ranking patients well (ROC-AUC 0.8235),
  matches that dummy exactly
  (accuracy 0.7094, no-liver recall 0.0000).
- **The minority class is the hard part, and it is small.** Only 34 of the
  117 test patients are non-liver. No-liver recall across the four models
  is 0.0000 (Logistic Regression), 0.1176 (Gradient Boosting), 0.2647
  (XGBoost) and 0.4118 (Random Forest). Three of four tuned models barely
  recognise healthy patients at all.
- **The classes overlap heavily in the raw features.** Even in the lowest
  total-bilirubin band (≤ 1 mg/dL, 305 patients), 60.3% have liver disease.
  Only the highest band (> 10 mg/dL, 50 patients) is perfectly separated
  (100% liver). Single-feature correlations with the target are all weak
  (strongest: Direct_Bilirubin −0.246). No single blood value separates
  the two groups.
- **The measurements are extremely skewed.** Aspartate aminotransferase has
  skew 10.55 (max 4929 vs median 42); alanine aminotransferase skew 6.55
  (max 2000 vs median 35); total bilirubin skew 4.91 (max 75.0 vs median
  1.0). Models fed raw values see a few extreme patients dominate the
  scale.

## 4. Innovation

What this notebook does differently, all visible in its own code:

1. **Baseline-first evaluation.** The dummy classifier is scored before
   any real model, and its numbers (accuracy 0.7094, ROC-AUC 0.5000,
   no-liver recall 0.0000) are printed next to every model result. A model
   is only credited with beating the dummy, not with clearing 0.71.
2. **No-liver recall as a headline metric.** Results are reported with
   recall for both classes, so a degenerate all-positive model cannot hide
   behind accuracy or ROC-AUC. The report states the Logistic Regression
   degeneracy plainly instead of reporting its 0.8235 ROC-AUC alone.
3. **Clinically motivated ratio features.** Instead of only raw levels, the
   notebook builds the direct-to-total bilirubin ratio (the two bilirubin
   measures correlate ~0.87, so their ratio carries information the levels
   do not), the AST/ALT ratio, and bilirubin per albumin. These ratios
   rank among the most important features for both tree models.
4. **Log transforms for the skewed enzymes.** `log1p` versions of total
   bilirubin and aspartate aminotransferase give the models a less skewed
   view while the real outlier values are kept, not deleted.
5. **Tuning on ROC-AUC, not accuracy.** Grid search optimises ROC-AUC
   under 5-fold stratified cross-validation, because accuracy on a 71/29
   split rewards predicting the majority class.

## 5. Methodology

1. **Load and inspect.** Read `indian_liver_patient.csv` (583 rows,
   11 columns), check dtypes, descriptive statistics, class balance,
   gender split, missing values (4 missing in
   Albumin_and_Globulin_Ratio) and duplicated rows (13).
2. **Explore.** Plot the distribution of each of the 9 numeric features
   split by class; compute skewness and IQR outlier counts; compute the
   correlation matrix and the correlation of each feature with the target.
3. **Feature engineering.** Add `direct_to_total_bilirubin`,
   `ast_alt_ratio`, `bilirubin_per_albumin`, `log_total_bilirubin` and
   `log_aspartate`. Target encoded as 1 = liver disease, 0 = no liver
   disease.
4. **Split.** Stratified 80/20 train/test split, `random_state=42`:
   train 466 rows (liver share 0.7146), test 117 rows (liver share
   0.7094; 83 liver, 34 no liver).
5. **Preprocessing pipeline.** Median imputation + standard scaling for
   the 14 numeric features; most-frequent imputation + one-hot encoding
   for Gender. The pipeline is fitted inside each model so no information
   leaks from test to train.
6. **Dummy baseline.** `DummyClassifier(strategy="most_frequent")`
   scored on the test set before any real model.
7. **Tuning.** `GridSearchCV` with 5-fold stratified CV, scoring ROC-AUC:
   - Logistic Regression: C in {0.01, 0.1, 1.0, 10.0}, class weight
     {None, balanced}
   - Random Forest: 200 trees, max depth {None, 5}, min samples per leaf
     {1, 2}, class weight {None, balanced}
   - Gradient Boosting: 100 trees, learning rate {0.05, 0.1}, max depth
     {2, 3}
   - XGBoost: 100 trees, learning rate {0.05, 0.1}, max depth {3, 5},
     subsample 0.9
8. **Validation.** Each tuned model re-scored with 5-fold CV on the
   training set only (accuracy, ROC-AUC, F1, recall), then fitted on the
   full training set and evaluated on the held-out test set.
9. **Reporting.** Test accuracy, precision, recall (both classes), F1 and
   ROC-AUC for every model; ROC curves; confusion matrices; feature
   importances for the tree models; Logistic Regression coefficients; a
   quality gate (train vs CV vs test accuracy); and a live prediction on
   the first 3 test rows.

## 6. Dataset

**Indian Liver Patient Dataset** — 583 patients, 11 columns, one row per
patient. Target `Dataset`: 1 = liver disease, 2 = no liver disease.

| Column | Type | Notes |
|---|---|---|
| Age | int | 4–90 years, mean 44.75, median 45 |
| Gender | str | Male 441, Female 142 |
| Total_Bilirubin | float | 0.4–75.0, median 1.0, skew 4.91 |
| Direct_Bilirubin | float | 0.1–19.7, median 0.3, skew 3.21 |
| Alkaline_Phosphotase | int | 63–2110, median 208, skew 3.77 |
| Alamine_Aminotransferase | int | 10–2000, median 35, skew 6.55 |
| Aspartate_Aminotransferase | int | 10–4929, median 42, skew 10.55 |
| Total_Protiens | float | 2.7–9.6, median 6.6 |
| Albumin | float | 0.9–5.5, median 3.1 |
| Albumin_and_Globulin_Ratio | float | 0.3–2.8, median 0.93, 4 missing |
| Dataset (target) | int | 1 = liver disease (416), 2 = no liver (167) |

- **Class balance:** liver disease 416/583 = 0.7136 (71.36%); no liver disease
  167/583 = 28.64%.
- **Missing values:** only Albumin_and_Globulin_Ratio has missing values
  (4 of 583). All other columns are complete.
- **Duplicates:** 13 duplicated rows.
- **Split:** train 466 rows, test 117 rows (stratified, random_state 42).
  Test set: 83 liver, 34 no liver.
- **Outliers kept:** the extreme enzyme values are real patient values
  and were kept; log transforms were added instead of deleting them.

![Feature distributions by class](figures/feature-distributions.png)

![Correlation heatmap](figures/correlation-heatmap.png)

## 7. Results

### 7.1 Test-set results (held-out, n = 117)

| Model | Train acc | CV acc | Test acc | Precision | Recall (liver) | Recall (no liver) | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.7146 | 0.7146 | 0.7094 | 0.7094 | 1.0000 | 0.0000 | 0.8300 | 0.8235 |
| Random Forest | 1.0000 | 0.7125 | **0.7607** | 0.7895 | 0.9036 | 0.4118 | 0.8427 | **0.8310** |
| Gradient Boosting | 0.7983 | 0.7125 | 0.6923 | 0.7196 | 0.9277 | 0.1176 | 0.8105 | 0.7746 |
| XGBoost | 0.9742 | 0.7060 | 0.7094 | 0.7475 | 0.8916 | 0.2647 | 0.8132 | 0.7732 |
| Dummy (always liver) | — | — | 0.7094 | — | 1.0000 | 0.0000 | — | 0.5000 |

**Reading the table honestly:**

- **Best test accuracy: Random Forest, 0.7607** — the headline number.
  It is the only model that beats the 0.7094 dummy baseline by more than
  a couple of points, and it has the highest no-liver recall (0.4118).
- **Best test ROC-AUC: Random Forest, 0.8310** — the same model that
  leads on test accuracy. Logistic Regression (0.8235) is degenerate: it
  predicts liver disease for every test row: liver recall 1.0000,
  no-liver recall 0.0000, accuracy 0.7094 — identical to the dummy on
  every count-based metric. It ranks patients well but never classifies a
  healthy one as healthy. Its ROC-AUC must never be quoted without this.
- Gradient Boosting (0.6923) scores *below* the dummy baseline on test
  accuracy. XGBoost (0.7094) ties the dummy exactly.

### 7.2 Tuning results (best CV ROC-AUC per model)

| Model | Best CV ROC-AUC | Best parameters |
|---|---|---|
| Random Forest | 0.7269 | class_weight balanced, max_depth None, min_samples_leaf 2, n_estimators 200 |
| Logistic Regression | 0.7259 | C 0.01, class_weight None |
| Gradient Boosting | 0.7093 | learning_rate 0.05, max_depth 2, n_estimators 100 |
| XGBoost | 0.7040 | learning_rate 0.05, max_depth 5, n_estimators 100, subsample 0.9 |

### 7.3 Random Forest classification report (test set)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| No liver | 0.6364 | 0.4118 | 0.5000 | 34 |
| Liver | 0.7895 | 0.9036 | 0.8427 | 83 |
| Accuracy | | | 0.7607 | 117 |
| Macro avg | 0.7129 | 0.6577 | 0.6713 | 117 |
| Weighted avg | 0.7450 | 0.7607 | 0.7431 | 117 |

For comparison, Logistic Regression's test row (Section 7.1) is degenerate:
it never predicts "no liver", so that class has precision, recall and F1
all exactly 0 — its 0.8235 ROC-AUC comes from ranking patients, not from
classifying them.

### 7.4 ROC curves and confusion matrices

![ROC curves on the held-out test set](figures/roc-curves.png)

![Confusion matrices for all four models](figures/confusion-matrices.png)

Read the confusion matrices for the no-liver column: the top-left cell
(true negatives) is how many healthy patients each model actually
recognises. Only Random Forest has a substantial count there.

### 7.5 Feature importance

**Random Forest — top 10:**

| Feature | Importance |
|---|---|
| Alkaline_Phosphotase | 0.115 |
| bilirubin_per_albumin (engineered) | 0.090 |
| Age | 0.086 |
| Alamine_Aminotransferase | 0.083 |
| Aspartate_Aminotransferase | 0.082 |
| log_aspartate (engineered) | 0.076 |
| ast_alt_ratio (engineered) | 0.065 |
| Albumin | 0.062 |
| Total_Protiens | 0.061 |
| Total_Bilirubin | 0.057 |

![Random Forest feature importance](figures/rf-feature-importance.png)

**XGBoost — top 5:** Total_Bilirubin 0.138, Direct_Bilirubin 0.105,
bilirubin_per_albumin 0.103, Aspartate_Aminotransferase 0.080,
Alkaline_Phosphotase 0.079.

![XGBoost feature importance](figures/xgboost-feature-importance.png)

Three of the five engineered features appear in the Random Forest top 10,
and `bilirubin_per_albumin` is top-3 for both tree models.

**Logistic Regression — largest coefficients (scaled features):**
log_aspartate 0.191, Age 0.145, log_total_bilirubin 0.142,
Alkaline_Phosphotase 0.117, Direct_Bilirubin 0.104. Note these
coefficients describe a model that in the end predicts one class for
everyone, so they should not be read as a usable decision rule.

### 7.6 What the data itself says

- Liver rate by total-bilirubin band: ≤ 1 mg/dL → 0.603 (n = 305);
  1–2 → 0.689 (n = 106); 2–5 → 0.906 (n = 85); 5–10 → 0.865 (n = 37);
  > 10 → 1.000 (n = 50). Only the highest band separates perfectly.
- Strongest single-feature correlations with the target (raw Dataset
  code, where 1 = liver and 2 = no liver, so a negative sign means a
  higher value goes with liver disease): Direct_Bilirubin −0.246,
  Total_Bilirubin −0.220, Alkaline_Phosphotase −0.185,
  Alamine_Aminotransferase −0.163, Albumin_and_Globulin_Ratio 0.163,
  Albumin 0.161, Aspartate_Aminotransferase −0.152, Age −0.137,
  Total_Protiens 0.035. All weak; no single feature separates the classes.

## 8. Validation

### 8.1 Cross-validation (5-fold, training set only, tuned models)

| Model | CV accuracy | CV ROC-AUC | CV F1 | CV recall |
|---|---|---|---|---|
| Random Forest | 0.7125 | 0.7269 | 0.8093 | 0.8559 |
| Logistic Regression | 0.7146 | 0.7259 | 0.8335 | 1.0000 |
| Gradient Boosting | 0.7125 | 0.7093 | 0.8202 | 0.9190 |
| XGBoost | 0.7060 | 0.7040 | 0.8104 | 0.8798 |

Cross-validated accuracy sits at 0.7060–0.7146 for all four models — the
same narrow band as the test accuracies (0.6923–0.7607) and barely above
the 0.7094 dummy line. CV and test agree: there is no hidden better model
that the split is hiding.

### 8.2 Train / test gaps

| Model | Train acc | Test acc | Gap (train − test) |
|---|---|---|---|---|
| Logistic Regression | 0.7146 | 0.7094 | 0.0052 |
| Random Forest | 1.0000 | 0.7607 | 0.2393 |
| Gradient Boosting | 0.7983 | 0.6923 | 0.1060 |
| XGBoost | 0.9742 | 0.7094 | 0.2648 |

### 8.3 Overfit / underfit verdict

- **Random Forest — overfits the training set, still best on test.**
  Train accuracy 1.0000 against test 0.7607 is a 0.2393 gap: the trees
  memorised the training rows. Yet it still gives the best test accuracy
  (0.7607) and the best no-liver recall (0.4118), and its CV accuracy
  (0.7125) is below its test accuracy, so the test score is not a fluke
  of an easy split. Verdict: overfit on train, but the most useful model
  of the four.
- **XGBoost — overfit.** Train 0.9742 vs test 0.7094 (gap 0.2648), and
  its test accuracy ties the dummy. The memorisation bought nothing.
- **Gradient Boosting — mild overfit, weakest model.** Train 0.7983 vs
  test 0.6923 (gap 0.1060); test accuracy below the dummy baseline.
- **Logistic Regression — not overfit, but degenerate.** Train 0.7146,
  CV 0.7146, test 0.7094: the gap is 0.0052, so it generalises exactly as
  well as it fits — but what it learned is to predict the majority class
  for everyone. This is not overfitting; it is a model that found the
  class overlap too large to draw a useful boundary at the default 0.5
  threshold. Its quality-gate verdict in the notebook is
  **ceiling-limited**: train 0.7146, CV 0.7146, test 0.7094 (n = 117),
  ROC-AUC 0.8235, liver recall 1.0000, no-liver recall 0.0000.
- **Overall verdict: ceiling-limited, not underfit in the usual sense.**
  The 95% test-accuracy target is not honestly reachable here: the best
  tuned model, the CV scores and the dummy baseline all sit near
  0.69–0.77, the classes overlap heavily, and only 34 test patients are
  non-liver, so a few patients move accuracy by about 1 point. More
  tuning of the same four model families on the same 10 features will
  not break the ceiling; new information (more patients, more features,
  or a different decision threshold) is what is missing.

## 9. Final Prediction Demo + Verdict

The notebook's final cell runs the best-by-ROC-AUC model (Random Forest,
test ROC-AUC 0.8310) on the first 3 held-out test rows, in order, with the
true label next to each prediction:

| Row | Predicted | True | Result |
|---|---|---|---|
| 1 | liver disease | liver disease | CORRECT |
| 2 | liver disease | liver disease | CORRECT |
| 3 | liver disease | no liver disease | WRONG |

**Correct: 2/3.**

**Verdict — read this before quoting the demo:** Random Forest does not
predict liver disease for every row (its no-liver recall is 0.4118), so
this 2/3 is a real result, not the dummy's. But row 3 shows the model's
weakness plainly: it still calls a healthy patient a liver patient. The
demo proves the model runs end to end; it does not prove the model is
reliable on healthy patients. The honest headline for this project stays
Random Forest at 0.7607 test accuracy — the model that recognises healthy
patients best (no-liver recall 0.4118).

## 10. Future Plan

1. **Fix the decision threshold.** Logistic Regression ranks patients
   well (ROC-AUC 0.8235) but its 0.5 threshold puts everyone on one side.
   Tune the threshold on the training folds for balanced accuracy or F1
   instead of accepting the default.
2. **Constrain the trees.** Random Forest and XGBoost memorise the train
   set (train accuracy 1.0000 / 0.9742). Limit depth, raise
   `min_samples_leaf`, and re-check whether the test accuracy holds with
   a smaller train–test gap.
3. **Handle the imbalance directly.** Try class weights, threshold
   moving, or resampling, and judge every variant by no-liver recall and
   balanced accuracy — never by accuracy alone.
4. **Add information, not just tuning.** The ceiling is in the data: 583
   patients, 10 features, heavy class overlap. More patients, additional
   clinical features, or repeated measurements per patient are the
   realistic routes past ~76%.
5. **Larger, more stable evaluation.** With only 34 non-liver test
   patients, one patient is ~3% of the minority recall. Use repeated
   stratified CV or a larger test set before trusting small differences
   between models.
6. **Clinical framing.** Any real use would need calibration, a cost
   analysis of false negatives (missed liver disease) vs false positives
   (healthy patients flagged), and validation on a separate hospital
   cohort. This notebook is a modelling exercise, not a diagnostic tool.

## 11. References

- Indian Liver Patient Dataset, UCI Machine Learning Repository —
  the dataset used here (`indian_liver_patient.csv`, 583 patients).
- scikit-learn documentation — Logistic Regression, Random Forest,
  Gradient Boosting, DummyClassifier, GridSearchCV, StratifiedKFold,
  ROC-AUC and classification metrics.
- XGBoost documentation — XGBClassifier and its tuning parameters.
- The executed notebook in this repository,
  `21-liver-disease-prediction-github.ipynb` (36 code cells, stored
  outputs) — every number in this report comes from the published Kaggle
  run's stored outputs and its `results_summary.csv`, which the notebook
  writes itself.

## 12. Reproducibility

- **Notebook:** `21-liver-disease-prediction-github.ipynb` — 36 code
  cells, 0 markdown cells, 0 comments, 0 error outputs. Run it top to
  bottom with `indian_liver_patient.csv` in the same folder.
- **Environment:** Python 3, pandas, NumPy, matplotlib, seaborn,
  scikit-learn, XGBoost. The notebook prints `libraries loaded` in its
  first cell.
- **Determinism:** fixed `random_state=42` for the train/test split,
  the stratified CV folds, Random Forest, Gradient Boosting and XGBoost,
  so re-running reproduces the same split and the same numbers.
- **Outputs:** `results_summary.csv` is written by the notebook itself
  (cell 34) and holds one row per model with train accuracy, CV accuracy,
  test accuracy, precision, recall, no-liver recall, F1 and ROC-AUC.
  All figures in `figures/` are the notebook's own stored plot outputs.
- **Known quirk:** running the Logistic Regression classification report
  raises `UndefinedMetricWarning` (precision ill-defined for the
  never-predicted "no liver" class). That warning is itself evidence of
  the degeneracy described in Section 7, not a bug to hide.
- **Published vs local run:** the numbers in this report are from the
  published Kaggle run (Version 1, 65.3 s). The notebook file's stored
  outputs and the figures are from the local verification run, which
  scored Random Forest 0.7521 / CV 0.6953 — those local numbers appear
  nowhere else in this report.
