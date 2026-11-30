# Liver Disease Prediction — Indian Liver Patient Records
## Complete Report
**Notebook:** `liver-disease-prediction.ipynb` (48 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 29 November 2026
**Seed used everywhere:** 42
**What changed in this rebuild:**
training and results are identical to the checked baseline — same split
(stratified 80/20, seed 42), same cleaning (`dropna`, Gender label-encoded),
same 4 models with the same settings, same 3-fold cross-validation, and the
same verified numbers. Only the variable names were renamed consistently
throughout the notebook, and the EDA was expanded to exactly 30 cells
(EDA 1–30). No new models were added and nothing in the training pipeline
was changed.
removing low-correlation features, removing Gender, the BMI simulation and
the label-noise test) are all verified as well, with their quirks kept
and flagged in Section 8.
**No-markdown rebuild (user rule):** the notebook is 48 code cells only
(0 markdown cells), each EDA code cell starting with a short
`print("EDA N")` line. It was re-executed end-to-end and the results match
the baseline exactly (see Section 5).
**One execution-only change:** the calls `cross_validate(..., n_jobs=-1)`.
On this VM that setting stalls (a single Logistic Regression 3-fold pass
took 55 s with `n_jobs=-1` vs 5 s with `n_jobs=1`, same result
0.7277894 either way), so the notebook uses `n_jobs=1`. Parallelism does
not change the numbers, and the verified CV accuracies below match the
the stated values to 4 decimal places.
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Indian Liver Patient Records |
| Models | Logistic Regression, Decision Tree, Random Forest, SVM (RBF, `probability=True`) |
**Important note on the file and its claim:** The downloaded source `.ipynb` contains
**35 cells (20 markdown, 15 code) and 0 stored outputs** (all execution counts
are empty). That means **no accuracy can be read from the file's outputs** —
there is no executed result in the file to copy. However, the file's
**markdown text does state numbers**: the "Error Percentage from Accuracy"
table lists CV accuracies of Logistic Regression 0.7278, SVM 0.7127,
Random Forest 0.7127 and Decision Tree 0.6373, and later markdown cells state
the Gender-removal results (Logistic Regression 66.38%, F1 0.59; SVM F1 0.486)
and the label-noise table (~71.6% / ~68.1% / ~69.8% accuracy at 5% / 10% / 20%
error).
the code. Nothing in
this report is copied from a claim that does not exist in the file.
What the code does (by cell number in the downloaded file):
- **Cell 2:** imports (pandas, numpy, matplotlib, seaborn, scikit-learn, joblib).
- **Cell 3:** loads `data`.
- **Cell 4:** `info()`, missing values, target distribution, count plot.
- **Cell 5:** `dropna()`, Gender label-encoded, `X` = all columns except `Dataset`, `y` = 1 if `Dataset == 1` else 0.
- **Cell 6:** train/test split (80/20, stratified, seed 42).
- **Cell 7:** the 4 models (Logistic Regression `max_iter=2000`, Decision Tree `max_depth=5`, Random Forest `n_estimators=200`, SVM RBF `probability=True`).
- **Cell 8:** 3-fold StratifiedKFold CV (shuffle, seed 42) through a `StandardScaler` + model Pipeline, scoring accuracy, precision, recall, F1, ROC-AUC; results sorted by F1.
- **Cells 10–11 (markdown):** error-percentage table and conclusion; top 3 models by F1.
- **Cell 13:** correlation matrix of features + target, with heatmap.
- **Cell 17:** features with |correlation| < 0.05 removed, models run with the same 3-fold CV.
- **Cell 20:** Gender removed; models fitted **directly, without a scaler and without stratification** in the split; accuracy (%) and weighted F1 on the test set.
- **Cell 25:** a 7-row simulated BMI dataset (BMI 21 vs 27), histogram + boxplot by class.
- **Cell 28:** BMI simulated from the label (27 if liver, 21 if not) and added as a feature; Logistic Regression (`solver="liblinear"`, unscaled) with vs without BMI.
- **Cell 32:** label noise — 5%, 10%, 20% of training labels flipped; Logistic Regression (`liblinear`, unscaled) accuracy and F1 on the test set.
---
## 2. Dataset
| Item | Detail |
|---|---|
| Dataset | Indian Liver Patient Records (ILPD) |
| Dataset license | CC0-1.0 (shown by the the CLI on download) |
| Local copy in this repo | `data/indian_liver_patient.csv` (583 rows, 24 KB) |
| Rows | **583** (579 after `dropna()`) |
| Columns | **11** — Age, Gender, Total_Bilirubin, Direct_Bilirubin, Alkaline_Phosphotase, Alamine_Aminotransferase, Aspartate_Aminotransferase, Total_Protiens, Albumin, Albumin_and_Globulin_Ratio, **Dataset** (target) |
| Target | `Dataset`: 1 = liver disease, 2 = no liver disease. The notebook maps it to `liver_target`: 1 = liver disease, 0 = no liver disease |
| Target distribution (raw) | 1 (liver): **416 (71.4%)**; 2 (no liver): **167 (28.6%)**. Liver patients are the majority — the imbalance runs the other way from most medical datasets |
| Target distribution (after `dropna`) | 1: **414**; 0: **165** |
| Gender | Male 441, Female 142 |
| Duplicated rows | 13 (kept — the does not de-duplicate, so neither does this run) |
| Literal missing values (NaN) | **4 in total, all in Albumin_and_Globulin_Ratio (0.69%)**; 0 in every other column. 2 missing in liver patients, 2 in non-liver patients |
| Cleaning (exactly as source) | `dropna()` removes those 4 rows → 579 rows; Gender label-encoded (Female = 0, Male = 1) |
| Train / test split | 80/20, stratified, seed 42 → train **463** (331 liver, 132 non-liver), test **116** (83 liver, 33 non-liver) |
### Descriptive statistics (raw, 583 rows; full table: `outputs/tables/dataset_summary.csv`)
| Column | Mean | Std | Min | 25% | Median | 75% | Max |
|---|---|---|---|---|---|---|---|
| Age | 44.75 | 16.19 | 4 | 33 | 45 | 58 | 90 |
| Total_Bilirubin | 3.30 | 6.21 | 0.4 | 0.8 | 1.0 | 2.6 | 75.0 |
| Direct_Bilirubin | 1.49 | 2.81 | 0.1 | 0.2 | 0.3 | 1.3 | 19.7 |
| Alkaline_Phosphotase | 290.58 | 242.94 | 63 | 175.5 | 208 | 298 | 2110 |
| Alamine_Aminotransferase | 80.71 | 182.62 | 10 | 23 | 35 | 60.5 | 2000 |
| Aspartate_Aminotransferase | 109.91 | 288.92 | 10 | 25 | 42 | 87 | 4929 |
| Total_Protiens | 6.48 | 1.09 | 2.7 | 5.8 | 6.6 | 7.2 | 9.6 |
| Albumin | 3.14 | 0.80 | 0.9 | 2.6 | 3.1 | 3.8 | 5.5 |
| Albumin_and_Globulin_Ratio | 0.95 | 0.32 | 0.3 | 0.7 | 0.93 | 1.1 | 2.8 |
The enzyme and bilirubin columns are extremely right-skewed with huge
outliers (Aspartate_Aminotransferase max 4929 vs median 42; Total_Bilirubin
max 75 vs median 1.0). The models use them as-is, exactly —
no log transform, no outlier removal, no clipping.
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only
(no markdown heading — the notebook has 0 markdown cells). Each EDA code cell
starts with a short `print("EDA N")` line so the numbering is visible from the
code alone. Every cell produces a real output (table or chart). All EDA
cells work on a copy of the raw data (`liver_eda_df`), so they cannot change
the training data or the results. Correlations in EDA 10/11/25 are computed
on the raw 583 rows (Gender as a 0/1 code); the model correlation in Section 4
is computed on the cleaned 579 rows, exactly — the two
differ only in the third decimal place.
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 583 rows × 11 columns; Gender is the only non-numeric column |
| 2 | First 10 rows | `head(10)` | Real patient records; bilirubin and enzyme values vary widely |
| 3 | Last 10 rows | `tail(10)` | Nothing unusual at the end of the file |
| 4 | Descriptive statistics | `describe()` | Mean Age ≈ 45; Aspartate_Aminotransferase max 4929 vs median 42 |
| 5 | Target balance | Counts, % and bar chart | 416 liver (71.4%) vs 167 non-liver (28.6%) — liver is the majority class |
| 6 | Missing values | Literal NaNs per column | Only Albumin_and_Globulin_Ratio has any: 4 (0.69%) |
| 7 | Duplicates and unique values | Duplicates, unique counts, min/max | 13 duplicated rows; Gender has 2 values; Age 4–90 |
| 8 | Histograms of all features | 9 histograms | Bilirubin and both enzymes strongly right-skewed; Total_Protiens roughly bell-shaped |
| 9 | Boxplots and outliers (IQR rule) | IQR outlier counts + 9 boxplots | Most outliers in Total_Bilirubin (84) and Direct_Bilirubin (81); Age and Albumin have 0; outliers kept — they are real values |
| 10 | Correlation matrix (numbers) | Full correlation table | Direct_Bilirubin–Total_Bilirubin 0.87; no other pair above 0.55 |
| 11 | Correlation heatmap | Heatmap of the same matrix | The two bilirubin columns form the darkest block |
| 12 | Total_Bilirubin by Dataset | Histograms + KDE by Dataset | Liver median ≈ 1.6 vs ≈ 0.8 non-liver, with a very long tail |
| 13 | Direct_Bilirubin by Dataset | Histograms + KDE by Dataset | Same pattern, sharper: liver median ≈ 0.6 vs ≈ 0.2 |
| 14 | Alkaline_Phosphotase by Dataset | Histograms + KDE by Dataset | Liver shifted higher, heavy overlap |
| 15 | Age by Dataset | Histograms + KDE by Dataset | Liver mean 46.2 vs 41.2; large overlap |
| 16 | Total vs Direct Bilirubin | Scatter plot, coloured by Dataset | The two bilirubins rise together; no clean dividing line |
| 17 | Age vs Total_Bilirubin | Scatter plot, coloured by Dataset | High bilirubin at any age is usually liver disease |
| 18 | Boxplot — Total_Bilirubin by Dataset | Boxplot | Liver box sits clearly higher |
| 19 | Boxplot — Albumin by Dataset | Boxplot | Albumin lower in liver patients (mean 3.06 vs 3.34) |
| 20 | Group means by Dataset | Mean per feature, both groups | Biggest gaps: Aspartate_Aminotransferase +97.0, Alkaline_Phosphotase +99.3, Alamine_Aminotransferase +66.0, Total_Bilirubin +3.02; Albumin −0.28, A/G ratio −0.12 |
| 21 | Gender distribution by Dataset | Liver rate by Gender + bar chart | Male 441 (liver rate 0.735) vs Female 142 (liver rate 0.648) |
| 22 | Age bands vs liver rate | Bands + rate table and chart | ≤30: 0.557 (n=115); 31–40: 0.740 (n=127); 41–50: 0.746 (n=134); 51–60: 0.796 (n=108); 61+: 0.727 (n=99) |
| 23 | Total_Bilirubin bands vs liver rate | Bands + rate table and chart | ≤1: 0.603 (n=305); 1–2: 0.689 (n=106); 2–5: 0.906 (n=85); 5–10: 0.865 (n=37); >10: **1.000 (n=50)** — every patient with Total_Bilirubin above 10 has liver disease |
| 24 | Albumin bands vs liver rate | Bands + rate table and chart | ≤2.5: 0.791 (n=139); 2.5–3.5: 0.746 (n=256); 3.5–4.0: 0.672 (n=116); >4.0: 0.514 (n=72) — liver rate falls as Albumin rises |
| 25 | Correlation of every feature with liver flag, ranked | Ranked table + bar chart | Direct_Bilirubin 0.246, Total_Bilirubin 0.220, Alkaline_Phosphotase 0.185, Alamine_Aminotransferase 0.163, Aspartate_Aminotransferase 0.152, Age 0.137, Gender 0.082, Total_Protiens −0.035, Albumin −0.161, A/G ratio −0.163 |
| 26 | Pair relationships | Pair plot (both bilirubins, Albumin, Age) | Bilirubin pair separates best; Albumin helps in combination |
| 27 | Alamine vs Aspartate enzymes | Scatter plot, log scales, by Dataset | The two enzymes rise together over 2 orders of magnitude |
| 28 | Total_Protiens by Dataset | Histograms + KDE by Dataset | Nearly identical distributions — the weakest feature (see EDA 25) |
| 29 | Albumin_and_Globulin_Ratio by Dataset | Histograms + KDE by Dataset | Lower in liver patients; the only column with missing values |
| 30 | Missing values by Dataset | Missing counts per column, split by Dataset | 2 missing A/G-ratio values in each group; `dropna()` removes 4 rows total |
**Main EDA conclusions:** the bilirubin pair is the strongest signal
(Direct_Bilirubin correlation 0.246, Total_Bilirubin 0.220; every patient
with Total_Bilirubin above 10 has liver disease). Albumin and the A/G ratio
are the only negatively correlated features. Total_Protiens is nearly
uncorrelated with the target (−0.035) and its distributions overlap almost
completely. The target is imbalanced the other way round from usual:
liver patients are 71% of the data, which is why the models below reach
high recall for liver disease while barely recognising the non-liver class.
---
## 4. Models
no other feature engineering. The baseline models run inside a
`StandardScaler` + model Pipeline, fitted on the training set only — exactly
 (cell 8).
| Model | Settings (base) | Features |
|---|---|---|
| Logistic Regression | `max_iter=2000`, seed 42 | Scaled |
| Decision Tree | `max_depth=5`, seed 42 | Scaled |
| Random Forest | `n_estimators=200`, seed 42 | Scaled |
| SVM | RBF kernel, `probability=True`, seed 42 | Scaled |
### Baseline evaluation (the own design)
The notebook evaluates the 4 models with **3-fold StratifiedKFold CV
(shuffle, seed 42) on the training set (n=463)** and never scores them on
the held-out test set. This run keeps that CV exactly as the
baseline, and **adds** a held-out test evaluation (test set n=116) as
validation, using the same Pipelines fitted on the training set — the
baseline numbers are not changed by the addition.
### Follow-up experiments (all verified)
| Experiment | What changes | Source's method (kept) |
|---|---|---|
| Remove low-correlation features | Drop `Total_Protiens` (\|r\| < 0.05) | Same 3-fold CV, same Pipelines |
| Remove Gender | Drop `Gender` | Models fitted **directly, no scaler, unstratified split** (the code, kept as-is) |
| BMI simulation | 7-row simulated BMI table | Histogram + boxplot, |
| Add simulated BMI | BMI drawn from the label (27 if liver, 21 if not) | Logistic Regression `liblinear`, unscaled, no stratify |
| Label noise | Flip 5% / 10% / 20% of training labels | Logistic Regression `liblinear`, unscaled, stratified split |
---
## 5. Results accuracy
there is no executed result in the file to copy. Its claim lives in the
file's **markdown** table ("Error Percentage from Accuracy"), which lists
CV accuracies.
"Verified" column is the 3-fold CV on the training set (n=463) produced
by running the code. They agree to 4 decimal places for every model.
| Model | Verified accuracy (3-fold CV, train n=463) | Verified precision (CV) | Verified recall (CV) | Verified F1 (CV) | Verified ROC-AUC (CV) |
|---|---|---|---|---|---|
| Logistic Regression | **0.7278** | 0.7442 | 0.9425 | 0.8313 | 0.7348 |
| Random Forest | **0.7127** | 0.7552 | 0.8852 | 0.8143 | 0.7266 |
| SVM | **0.7127** | 0.7152 | 0.9939 | 0.8318 | 0.6123 |
| Decision Tree | **0.6373** | 0.7665 | 0.7132 | 0.7354 | 0.6517 |
Full table: `outputs/tables/cv_results.csv` (per-fold values: `outputs/tables/cv_fold_table.csv`).
**Best CV accuracy (0.7278):** Logistic Regression.
**Best CV F1 (0.8318):** SVM — driven by recall 0.9939, the highest recall
**Best CV ROC-AUC (0.7348):** Logistic Regression; SVM's ROC-AUC is only
0.6123 despite its high F1, because it predicts liver disease for almost
everyone (see Section 6.2).
### Held-out test set (n=116, added validation — not in the notebook)
| Model | Test accuracy | Test precision | Test recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | **0.7414** | 0.7477 | 0.9639 | 0.8421 | 0.7875 |
| Random Forest | **0.7414** | 0.7573 | 0.9398 | 0.8387 | 0.7618 |
| SVM | 0.7155 | 0.7155 | **1.0000** | 0.8342 | 0.6681 |
| Decision Tree | 0.6983 | 0.7264 | 0.9277 | 0.8148 | 0.7534 |
Full table: `outputs/tables/model_comparison.csv`. Precision, recall and F1
here are for the **liver-disease class (1)**. Test accuracy is close to CV
accuracy for every model, so the CV estimate was honest. Note the test set
is small (116 patients, only 33 without liver disease), so a few patients
move these numbers by ~1 percentage point each.
---
## 6. Model validation
### 6.1 3-fold cross-validation (training set, n=463) — the baseline
StratifiedKFold, 3 splits, shuffle, seed 42. Full table: `outputs/tables/cv_fold_table.csv`.
| Model | CV Accuracy mean | CV Accuracy scores (folds 1–3) | CV F1 mean | CV F1 scores |
|---|---|---|---|---|
| Logistic Regression | 0.7278 | 0.7613, 0.7403, 0.6818 | 0.8313 | 0.8560, 0.8413, 0.7967 |
| Random Forest | 0.7127 | 0.7161, 0.7403, 0.6818 | 0.8143 | 0.8182, 0.8387, 0.7860 |
| SVM | 0.7127 | 0.7161, 0.7078, 0.7143 | 0.8318 | 0.8346, 0.8289, 0.8321 |
| Decision Tree | 0.6373 | 0.5742, 0.6883, 0.6494 | 0.7354 | 0.6857, 0.7931, 0.7273 |
Fold 3 is the hardest for every model except SVM, and the Decision Tree is
the least stable across folds (accuracy 0.574–0.688). With only 3 folds,
each fold is ~154 patients, so these means are noisy — the test set in
Section 5 is the better check, and it agrees.
### 6.2 Confusion matrices (test set, n=116; rows = true, columns = predicted; 1 = liver disease)
| Model | [[TN, FP], [FN, TP]] |
|---|---|
| Logistic Regression | [[6, 27], [3, 80]] |
| Random Forest | [[8, 25], [5, 78]] |
| SVM | [[0, 33], [0, 83]] |
| Decision Tree | [[4, 29], [6, 77]] |
Chart: `outputs/figures/confusion_matrices.png`.
**The headline weakness is the non-liver class:** the models correctly
identify only 0–8 of the 33 patients without liver disease. SVM identifies
**none** — it predicts liver disease for all 116 test patients, which is
why its recall is 1.0 and its accuracy (0.7155) is exactly the liver share
of the test set (83/116). High recall here is cheap: it comes from
almost never saying "no liver disease".
### 6.3 ROC-AUC (test set, n=116)
| Model | ROC-AUC |
|---|---|
| Logistic Regression | **0.7875** |
| Random Forest | 0.7618 |
| Decision Tree | 0.7534 |
| SVM | 0.6681 |
Chart: `outputs/figures/roc_curves.png`. Logistic Regression is the best
ranker; SVM is the worst despite its high F1, because its predicted
probabilities barely separate the classes.
### 6.4 Classification report (test set)
Full table: `outputs/tables/classification_report.csv`. Positive class = liver disease (1).
| Model | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| Logistic Regression | Non-liver (0) | 0.6667 | 0.1818 | 0.2857 | 33 |
| Logistic Regression | Liver (1) | 0.7477 | 0.9639 | 0.8421 | 83 |
| Random Forest | Non-liver (0) | 0.6154 | 0.2424 | 0.3478 | 33 |
| Random Forest | Liver (1) | 0.7573 | 0.9398 | 0.8387 | 83 |
| SVM | Non-liver (0) | 0.0000 | 0.0000 | 0.0000 | 33 |
| SVM | Liver (1) | 0.7155 | 1.0000 | 0.8342 | 83 |
| Decision Tree | Non-liver (0) | 0.4000 | 0.1212 | 0.1860 | 33 |
| Decision Tree | Liver (1) | 0.7264 | 0.9277 | 0.8148 | 83 |
### 6.5 Feature importance and coefficients
Random Forest feature importance (full table: `outputs/tables/feature_importance.csv`):
Alkaline_Phosphotase 0.1540, Age 0.1386, Aspartate_Aminotransferase 0.1293,
Alamine_Aminotransferase 0.1208, Total_Bilirubin 0.1047, Albumin 0.0923,
Total_Protiens 0.0866, Albumin_and_Globulin_Ratio 0.0787,
Direct_Bilirubin 0.0754, Gender 0.0196.
Logistic Regression coefficients, by absolute value (scaled features;
full table: `outputs/tables/lr_coefficients.csv`):
Alamine_Aminotransferase 1.1699, Albumin −0.8248,
Aspartate_Aminotransferase 0.7891, Direct_Bilirubin 0.7178,
Total_Protiens 0.6756, Total_Bilirubin 0.3820,
Albumin_and_Globulin_Ratio 0.3554, Age 0.3502,
Alkaline_Phosphotase 0.2560, Gender 0.0549.
Note the two methods disagree about the ranking (Random Forest puts
Alkaline_Phosphotase first; Logistic Regression puts Alamine first), and
both rank Total_Protiens far above its near-zero correlation — a reminder
that importance is not the same as a direct relationship with the target.
### 6.6 Correlation analysis (source Point 2)
Correlation of each feature with the target, cleaned data (579 rows;
full table: `outputs/tables/correlation_with_target.csv`):
| Feature | Correlation with target |
|---|---|
| Direct_Bilirubin | 0.2463 |
| Total_Bilirubin | 0.2202 |
| Alkaline_Phosphotase | 0.1834 |
| Alamine_Aminotransferase | 0.1631 |
| Aspartate_Aminotransferase | 0.1518 |
| Age | 0.1332 |
| Gender | 0.0813 |
| Total_Protiens | −0.0336 |
| Albumin | −0.1598 |
| Albumin_and_Globulin_Ratio | −0.1631 |
Chart: `outputs/figures/correlation_target_heatmap.png`. These are the
Total_Protiens ≈ −0.03 and Gender ≈ 0.08 as the weakest features).
### 6.7 Removing weakly correlated features (source Point 3)
Only `Total_Protiens` has |correlation| < 0.05, so only it is removed.
3-fold CV on the training set (full table: `outputs/tables/reduced_cv_results.csv`):
| Model | Accuracy before | Accuracy after | F1 before | F1 after |
|---|---|---|---|---|
| Logistic Regression | 0.7278 | 0.7062 | 0.8313 | 0.8178 |
| Random Forest | 0.7127 | 0.6977 | 0.8143 | 0.8034 |
| SVM | 0.7127 | 0.7127 | 0.8318 | 0.8318 |
| Decision Tree | 0.6373 | 0.6567 | 0.7354 | 0.7547 |
Random Forest get slightly worse, SVM is unchanged, Decision Tree improves
slightly. Removing the weak feature did not help overall, so all features
are kept — as the concludes.
### 6.8 Removing Gender (source Point 3, extended)
Verified exactly as the does it — models fitted directly with no
scaler, on an **unstratified** 80/20 split (test set 73 liver / 43 non-liver,
unlike the stratified 83/33). Accuracy (%) and weighted F1
(full table: `outputs/tables/gender_removal_results.csv`):
| Model | Accuracy (%) | F1 (weighted) |
|---|---|---|
| Logistic Regression | 66.38 | 0.590 |
| Random Forest | 63.79 | 0.587 |
| SVM | 62.93 | 0.486 |
| Decision Tree | 61.21 | 0.516 |
66.38%, F1 0.59; SVM F1 0.486). **Caveat:** the comparison is confounded —
the Gender-removed run uses a different, unstratified test split *and* no
scaling, so its drop mixes three changes at once (losing Gender, losing
the scaler, and a different test set). It does not isolate Gender's value.
### 6.9 BMI simulation and adding BMI (source Point 4)
BMI 27: 1 healthy / 3 diseased) is verified with its histogram and
boxplot (`outputs/figures/bmi_simulation_hist.png`,
`outputs/figures/bmi_simulation_box.png`). It is 7 hand-written rows, not
patient data, so it shows nothing about real patients.
Adding simulated BMI as a feature (full table: `outputs/tables/bmi_experiment.csv`):
| Setting (Logistic Regression, `liblinear`, unscaled, unstratified split) | Accuracy | F1 |
|---|---|---|
| Without BMI | 0.6379 | 0.7742 |
| With simulated BMI | **0.8793** | 0.9125 |
**This jump is not evidence that BMI helps.** The simulated BMI was
generated *from the label itself* (`27` if liver, `21` if not, plus noise),
so it leaks the answer into the features — a feature built from the target
will always "improve" the model.
useful is therefore not supported by this experiment; it only shows that
label-derived features inflate accuracy. Real BMI data would be needed to
test the claim.
### 6.10 Label noise (source Point 5)
Flipping 5% / 10% / 20% of training labels, Logistic Regression
(`liblinear`, unscaled), test set n=116
(full table: `outputs/tables/noise_robustness.csv`):
| Label error % | Accuracy | F1 |
|---|---|---|
| 5% | 0.7155 | 0.8235 |
| 10% | 0.6810 | 0.8042 |
| 20% | 0.6983 | 0.8045 |
accuracy; F1 ~82.4% / ~80.4% / ~80.4%). Performance degrades at 10%
error and does not fall further at 20% — the model is fairly robust to
this much label noise, but the non-monotonic 10% → 20% step shows how
noisy a 116-patient test set is.
### 6.11 Fairness check (test set, by Gender)
Full table: `outputs/tables/fairness_gender.csv`. Recall here is recall
for the liver-disease class within each gender group.
| Model | Gender | n | Liver cases | Accuracy | Recall (liver) |
|---|---|---|---|---|---|
| Logistic Regression | Female | 34 | 24 | 0.7059 | 0.9167 |
| Logistic Regression | Male | 82 | 59 | 0.7561 | 0.9831 |
| Random Forest | Female | 34 | 24 | 0.7941 | 0.9583 |
| Random Forest | Male | 82 | 59 | 0.7195 | 0.9322 |
| SVM | Female | 34 | 24 | 0.7059 | 1.0000 |
| SVM | Male | 82 | 59 | 0.7195 | 1.0000 |
| Decision Tree | Female | 34 | 24 | 0.7353 | 1.0000 |
| Decision Tree | Male | 82 | 59 | 0.6829 | 0.8983 |
Accuracy differs by gender mainly because the groups have different
liver shares (Female 24/34 = 0.71, Male 59/82 = 0.72 — nearly equal, so
the accuracy gaps come from the tiny non-liver counts: 10 women and
23 men without liver disease). With only 10 non-liver women in the test
set, these per-group numbers are very noisy and no fairness conclusion
should be drawn from them.
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (150 dpi);
tables are CSV.
### Figures — `outputs/figures/` (30 files)
| File | Content |
|---|---|
| `eda05_target_balance.png` | Target bar chart (416 vs 167) |
| `eda08_histograms.png` | Histograms of all 9 numeric features |
| `eda09_boxplots.png` | Boxplots of all 9 numeric features |
| `eda11_correlation_heatmap.png` | Correlation heatmap (raw data) |
| `eda12_total_bilirubin_by_target.png` | Total_Bilirubin distribution by Dataset |
| `eda13_direct_bilirubin_by_target.png` | Direct_Bilirubin distribution by Dataset |
| `eda14_alkaline_phosphotase_by_target.png` | Alkaline_Phosphotase distribution by Dataset |
| `eda15_age_by_target.png` | Age distribution by Dataset |
| `eda16_bilirubin_scatter.png` | Total vs Direct Bilirubin, coloured by Dataset |
| `eda17_age_vs_bilirubin.png` | Age vs Total_Bilirubin, coloured by Dataset |
| `eda18_total_bilirubin_box_by_target.png` | Boxplot, Total_Bilirubin by Dataset |
| `eda19_albumin_box_by_target.png` | Boxplot, Albumin by Dataset |
| `eda21_gender_by_target.png` | Liver rate by Gender |
| `eda22_age_bands.png` | Liver rate by age band |
| `eda23_bilirubin_bands.png` | Liver rate by Total_Bilirubin band |
| `eda24_albumin_bands.png` | Liver rate by Albumin band |
| `eda25_feature_target_corr.png` | Ranked correlation of each feature with liver flag |
| `eda26_pairplot.png` | Pair plot (both bilirubins, Albumin, Age) |
| `eda27_enzymes_scatter.png` | Alamine vs Aspartate enzymes, log scales, by Dataset |
| `eda28_total_protiens_by_target.png` | Total_Protiens distribution by Dataset |
| `eda29_ag_ratio_by_target.png` | Albumin_and_Globulin_Ratio distribution by Dataset |
| `eda30_missing_by_target.png` | Missing values per column |
| `confusion_matrices.png` | Confusion matrices, all 4 models (test set) |
| `roc_curves.png` | ROC curves, all 4 models (test set) |
| `feature_importance.png` | Random Forest feature importance |
| `lr_coefficients.png` | Logistic Regression coefficients |
| `correlation_target_heatmap.png` | Correlation heatmap (cleaned data + target) |
| `bmi_simulation_hist.png` | Simulated BMI histogram by class (n=7) |
| `bmi_simulation_box.png` | Simulated BMI boxplot by class (n=7) |
| `noise_robustness.png` | Logistic Regression accuracy/F1 vs label error % |
### Tables — `outputs/tables/` (25 files)
| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics (`describe()`, raw data) |
| `target_distribution.csv` | Dataset counts and percentages |
| `missing_counts.csv` | Literal NaNs per column |
| `unique_values.csv` | Unique counts, min/max per column |
| `outliers_iqr.csv` | IQR outlier counts per feature |
| `correlation_matrix.csv` | Full correlation matrix (raw data) |
| `group_means_by_target.csv` | Mean per feature, by Dataset, with difference |
| `eda21_gender_rate.csv` | Patient counts and liver rate by Gender |
| `eda22_age_bands.csv` | Patient counts and liver rate by age band |
| `eda23_bilirubin_bands.csv` | Patient counts and liver rate by Total_Bilirubin band |
| `eda24_albumin_bands.csv` | Patient counts and liver rate by Albumin band |
| `eda25_feature_target_corr.csv` | Ranked correlation of each feature with liver flag |
| `eda30_missing_by_target.csv` | Missing A/G-ratio values, split by Dataset |
| `cv_results.csv` | 3-fold CV means — 4 models (the baseline) |
| `cv_fold_table.csv` | Per-fold CV accuracy, precision, recall, F1, ROC-AUC |
| `model_comparison.csv` | Test accuracy, precision, recall, F1, ROC-AUC — 4 models |
| `classification_report.csv` | Precision, recall, F1 per class, all 4 models (test set) |
| `feature_importance.csv` | Random Forest feature importance |
| `lr_coefficients.csv` | Logistic Regression coefficients |
| `correlation_with_target.csv` | Correlation of each feature with the target (cleaned data) |
| `reduced_cv_results.csv` | 3-fold CV after removing Total_Protiens |
| `gender_removal_results.csv` | Accuracy (%) and weighted F1 without Gender |
| `bmi_experiment.csv` | Logistic Regression with vs without simulated BMI |
| `noise_robustness.csv` | Accuracy and F1 at 5% / 10% / 20% label error |
| `fairness_gender.csv` | Accuracy and liver recall by Gender (test set) |
### Other files in this folder
| File | Content |
|---|---|
| `liver-disease-prediction.ipynb` | **The new notebook** — 48 code cells, 0 markdown cells, executed, no errors |
| `data/indian_liver_patient.csv` | The dataset (583 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
as numbers written in its markdown cells, not as executed output. The
verified CV accuracies match those markdown numbers exactly, but there
a held-out test accuracy at all.
2. **The models barely recognise the non-liver class.** Test recall for
non-liver patients is 0.18 (Logistic Regression), 0.24 (Random Forest),
0.12 (Decision Tree) and 0.00 (SVM). A model that calls almost everyone
"liver disease" looks good on liver recall and F1 but is useless for
ruling disease out. Accuracy near 0.71–0.74 is barely above the 0.715
you get by predicting liver disease for everyone.
3. **Small, old, single-source dataset.** 583 patients from one Indian
liver-patient collection (UCI/2017). Results do not generalise
to other populations, hospitals or time periods.
4. **Extreme skew and outliers are ignored.** Enzyme values reach 4929
(median 42) and bilirubin 75 (median 1.0); the notebook uses them raw and
so does this run. Scaling helps the linear/SVM models, but no
transform or outlier treatment was tested.
5. **The BMI result is leakage, not evidence.** Simulated BMI was drawn
from the label, so the 0.8793 accuracy with BMI says nothing about real
BMI.
experiment.
6. **The Gender-removal comparison is confounded.** It changes the split
(unstratified), drops the scaler, and drops Gender all at once, so the
accuracy drop cannot be attributed to Gender alone.
7. **Single test split, 3-fold CV.** The test set has only 116 patients
(33 non-liver). A different split moves the numbers — see the fold
table in Section 6.1, where Decision Tree accuracy ranges 0.574–0.688.
8. **Duplicates kept, 4 rows dropped.** 13 duplicated rows are kept because
the keeps them; `dropna()` deletes 4 rows instead of imputing
the A/G ratio. Either choice is a judgement call, kept here for fidelity.
9. **No calibration, no threshold tuning, no external test set.** The 0.5
decision threshold was not tuned, and no separate hospital or
population was used to check the model.
10. **Not a medical device.** This is a learning / portfolio notebook. It
must not be used to diagnose liver disease or to make treatment decisions.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 21-liver-disease-prediction
# 2. Use the project Python environment (sklearn, pandas, matplotlib, seaborn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
liver-disease-prediction.ipynb \
--output liver-disease-prediction.ipynb \
--ExecutePreprocessor.timeout=900
```
The notebook reads `data/indian_liver_patient.csv` if present; if the file
`data`.
Running it regenerates all files under `outputs/figures/` and
`outputs/tables/`. Runtime is about 10 minutes on the shared VM used here
(most of it the two 3-fold CV passes plus the Random Forest fits), less on
a quiet machine.
---
