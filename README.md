# Loan Defaulter Prediction — Banking Credit Risk Classification

## 1. Project Overview
Credit risk assessment and loan default prediction are critical binary classification problems in the banking and financial services sector. Accurately identifying borrowers likely to default (`loan_default = 1`) versus repay (`loan_default = 0`) enables financial institutions to minimize non-performing assets (NPAs), optimize credit pricing, and maintain regulatory compliance.

### Project Documentation Index (`documentation/`)
* **[API & Module Reference](documentation/api_documentation.md)** — Python package interfaces (`src/`) and REST inference schema (`POST /api/v1/predict-default`).
* **[Model Card & Explainability Report](documentation/model_explanation.md)** — Model architecture rationale, feature drivers, odds ratios, and threshold trade-offs.
* **[Production Deployment & MLOps Guide](documentation/deployment_guide.md)** — Environment setup, batch/FastAPI scoring examples, and drift monitoring checklist.
* **[Executive Capstone Report](documentation/project_report.md)** — End-to-end progression across Sprints 1–6 and banking underwriting recommendations.

### Dataset Summary (Synthetic Banking Dataset)
* **Total Records:** 1,000 rows (0 duplicate records)
* **Structure:** 7 predictor features + 1 binary target column (`loan_default`)
* **Data Generation:** System-generated synthetic banking dataset

| Column Name | Data Type | Sample Values | Domain & Observed Characteristics |
| :--- | :--- | :--- | :--- |
| `annual_income` | Numeric (`float`) | `104768.76`, `28046.52` | Borrower's yearly income; right-skewed with upper-tail outliers up to ~$500k. |
| `employment_status` | Categorical (`object`) | `Employed`, `Self-employed`, `Unemployed`, `Other` | Nominal employment category; strong default-rate variation across groups. |
| `credit_score` | Numeric (`float`) | `474.48`, `538.07` | Continuous creditworthiness indicator (observed range ~350–550). |
| `debt_to_income_ratio` | Numeric (`float`) | `0.451`, `0.0438`, `0.775` | Ratio of existing debt payments to income (bounded between 0.0 and 0.8). |
| `number_of_existing_loans` | Numeric (`float`) | `-1.54`, `0.723`, `2.15` | **Synthetic Artifact Note:** Contained negative and fractional Gaussian noise; clipped at `0` and rounded to integers. |
| `loan_amount_requested` | Numeric (`float`) | `51369.18`, `4609.62` | Principal loan amount sought by the applicant; right-skewed distribution. |
| `loan_purpose` | Categorical (`object`) | `Home Improvement`, `Medical Expenses`, `Business`, `Major Purchase`, `Debt Consolidation`, `Other` | Nominal category indicating intended use of funds. |
| `loan_default` *(Target)* | Binary (`int`) | `0` (Non-Default), `1` (Default) | Moderately imbalanced binary target (~80% non-default, ~20% default). |

---

## 2. Sprint 1: Literature Review & Methodology Foundation

### A. Data Preprocessing & Synthetic Data Handling
1. **Handling Synthetic Anomalies & Domain Constraints:**
   * Synthetic tabular datasets generated via statistical distributions often introduce impossible domain values (e.g., negative or continuous float values for `number_of_existing_loans`).
   * **Best Practice:** Apply domain-constrained validation rules—clipping negative values at `0` and rounding to whole integers while enforcing non-negative boundaries on financial fields.
2. **Class Imbalance Mitigation:**
   * Loan default datasets are moderately imbalanced (~80/20 split). Standard classifiers biased toward overall accuracy fail to catch minority-class defaulters.
   * **Best Practice:** Use **Stratified K-Fold Cross-Validation** to preserve class ratios across folds and apply algorithmic **class weighting** (`class_weight='balanced'` or balanced sample weights) strictly *inside* training folds to prevent data leakage.
3. **Feature Scaling & Encoding:**
   * **Tree-based models** (Random Forest, Gradient Boosting) handle skewed financial distributions natively.
   * **Linear models** (Logistic Regression) require `RobustScaler` (scaling via median and IQR to resist income/loan outliers) alongside **One-Hot Encoding** for nominal categories.

### B. Feature Engineering Techniques for Credit Scoring
Financial domain literature demonstrates that interaction ratios outperform raw features in credit default modeling:

* **Loan-to-Income Ratio (LTI):**

$$
\text{LTI} = \frac{\text{loan\_amount\_requested}}{\text{annual\_income}}
$$

* **Estimated Total Debt Burden:**

$$
\text{Total Debt Load} = (\text{annual\_income} \times \text{debt\_to\_income\_ratio}) + \text{loan\_amount\_requested}
$$

* **Income per Existing Loan:**

$$
\text{Income per Loan} = \frac{\text{annual\_income}}{\max(0, \text{number\_of\_existing\_loans}) + 1}
$$

* **Credit Score & DTI Interaction:**

$$
\text{Credit Score Interaction} = \text{credit\_score} \times (1 - \text{debt\_to\_income\_ratio})
$$

### C. Evaluation Metrics for Imbalanced Classification
Because a naive majority-class model achieves **80.0% accuracy** while catching **0% of defaults**, model evaluation prioritizes minority-class discrimination, recall, and probability calibration:

1. **ROC-AUC:** Measures overall ranking separation across all classification thresholds.
2. **PR-AUC (Precision-Recall AUC):** Evaluates minority-class precision-recall trade-offs reliably under class imbalance.
3. **Recall (Sensitivity) & F2-Score:**

$$
\text{Recall} = \frac{TP}{TP + FN}
$$

   Prioritizes minimizing **False Negatives** (approving borrowers who default), which carry far greater financial cost in banking than False Positives.
4. **Brier Score:** Evaluates probability calibration quality, essential when predicted probabilities are used for Expected Credit Loss ($\text{ECL} = \text{PD} \times \text{LGD} \times \text{EAD}$).

---

## 3. Sprint 2: Exploratory Data Analysis (EDA) Findings (`eda.ipynb`)

### Key Data Quality & Distribution Insights
* **Target Imbalance & Baseline Floor:** Exactly **800 rows (80.0%)** are non-defaulters (`0`) and **200 rows (20.0%)** are defaulters (`1`), establishing an **80.0% majority-class accuracy floor**.
* **Synthetic Artifact Rectified:** `number_of_existing_loans` followed a symmetric Gaussian bell curve centered near `0` (ranging from `-3` to `+3`); clipping at `0` and rounding to integers restored business realism while preserving weak standalone correlation (`-0.09`).
* **Primary Numeric Predictors:** `credit_score` (`+0.35` correlation), `debt_to_income_ratio` (`-0.28`), and `annual_income` (`+0.24`) showed the clearest separation between non-defaulters and defaulters in histograms and boxplots.
* **Primary Categorical Predictor:** `employment_status` exhibited sharp default-rate variation (`Employed` at ~23%–24% vs. `Self-employed` at ~10%, `Unemployed` at ~7.5%, and `Other` at ~5%), whereas `loan_purpose` stayed within a narrower 16%–23% band.
* **Skewness & Multicollinearity:** `annual_income` and `loan_amount_requested` exhibited strong right skewness and upper-tail outliers, motivating `RobustScaler`. Pairwise predictor correlations remained below `0.50`, confirming no severe multicollinearity.

---

## 4. Sprint 3: Preprocessing Pipeline & Feature Engineering (`src/preprocessing.py` & `src/feature_engineering.py`)

### Architecture & Implementation
* **Leakage-Free Pipeline:** Built a modular scikit-learn `Pipeline` and `ColumnTransformer` fitted strictly on the stratified 80% training split (`n = 800`) before transforming the 20% holdout test split (`n = 200`).
* **Domain Feature Creation:** Engineered 6 credit-risk features (`loan_to_income_ratio`, `estimated_existing_debt`, `estimated_total_debt`, `total_debt_to_income_ratio`, `income_per_existing_loan`, and `credit_score_x_dti`).
* **Feature Importance & Embedded Selection:** Applied `VarianceThreshold` and `SelectFromModel` (backed by a balanced `RandomForestClassifier`, threshold `0.75*mean`), retaining the **top 11 predictors**. Four engineered features ranked in the **Top 5 overall predictors**, with `loan_to_income_ratio` boosting Mutual Information to **`0.0567`** compared to **`0.0001`** for raw `annual_income`.

---

## 5. Sprint 4: Baseline Model Development & Model Experimentation (`src/models.py` & `src/advanced_models.py`)

### Candidate Model Architectures
Three distinct model families were evaluated using **Stratified 5-Fold Cross-Validation** on `X_train` (`n = 800`) and benchmarked on the holdout test set (`n = 200`):
1. **Baseline Logistic Regression (`class_weight='balanced'`):** Linear log-odds scorecard serving as the interpretable banking benchmark.
2. **Random Forest (`Advanced_RandomForest_Bagging`):** Parallel bagging ensemble of 300 decorrelated trees (`max_depth=8`, `min_samples_leaf=4`, `class_weight='balanced'`) designed to reduce variance.
3. **Gradient Boosting (`Advanced_GradientBoosting`):** Sequential boosting ensemble of 200 shallow trees (`max_depth=3`, `learning_rate=0.05`, `subsample=0.8`) trained with balanced sample weights.

### Holdout Test Set Performance Comparison (`n = 200`, Default Threshold `0.50`)

| Model | Accuracy | Precision | Recall | F1-Score | F2-Score | ROC-AUC | PR-AUC | Brier Score | TP / FP / TN / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Logistic Regression** | 0.7500 | 0.4265 | **0.7250** | **0.5370** | **0.6360** | **0.8370** | **0.6313** | 0.1639 | 29 / 39 / 121 / 11 |
| **Random Forest (Bagging)** | **0.7750** | **0.4528** | 0.6000 | 0.5161 | 0.5634 | 0.8205 | 0.5430 | **0.1406** | 24 / 29 / 131 / 16 |
| **Gradient Boosting** | 0.7700 | 0.4464 | 0.6250 | 0.5208 | 0.5787 | 0.7986 | 0.4704 | 0.1550 | 25 / 31 / 129 / 15 |

### Key Takeaways & Winner Selection
* **Winner Selected (by CV ROC-AUC):** `Baseline_LogisticRegression` (`CV ROC-AUC = 0.8262`, `Test ROC-AUC = 0.8370`, `Test Recall = 0.7250`).
* **Architectural Insight:** Because the synthetic dataset follows smooth, monotonic decision boundaries across `credit_score` and `loan_to_income_ratio` with a modest sample size (`n = 800` training rows), regularized Logistic Regression generalizes better than untuned tree ensembles—catching **29 of 40** test defaulters (`11 FN`) compared to **24–25** for the tree ensembles.
* **Calibration Trade-off:** Random Forest achieved the lowest **Brier Score (`0.1406`)**, indicating stronger raw probability calibration, which motivates hyperparameter regularization and classification threshold optimization in **Sprint 5**.

---

## 6. Sprint 5: Cross-Validation, Hyperparameter Tuning & Threshold Optimization (`src/model_optimization.py`)

### Methodology & Overfitting Diagnosis
Full end-to-end scikit-learn `Pipeline` objects (`BankingFeatureEngineer` → `ColumnTransformer` → `VarianceThreshold` → `SelectFromModel` → `Classifier`) were tuned using **Stratified 5-Fold `GridSearchCV`** (`random_state=42`). Generalization risk was explicitly diagnosed via `Overfit_Gap = Train_ROC_AUC - Val_ROC_AUC` (`< 0.03` Low Risk, `0.03–0.10` Moderate Risk, `> 0.10` High Risk), and classification cutoffs were optimized via **Out-of-Fold (OOF) F2-Score**.

| Tuned Model Pipeline | Train ROC-AUC | Val ROC-AUC (± Std) | Overfit Gap | Risk Status | Val PR-AUC | Optimal Threshold | Optimal Hyperparameters |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Tuned Logistic Regression** | 0.8409 | **0.8286 ± 0.0210** | **0.0123** | Low Risk | **0.5942** | **0.49** | `C=0.5`, `penalty='l1'` |
| **Tuned Gradient Boosting** | 0.8834 | 0.8181 ± 0.0241 | 0.0653 | Moderate Risk | 0.5424 | 0.33 | lr=0.02, max_depth=2, min_samples_leaf=8, n_estimators=100 |
| **Tuned Random Forest** | 0.9744 | 0.8102 ± 0.0305 | 0.1642 | High Risk | 0.5281 | 0.25 | max_depth=10, min_samples_leaf=6, max_features=0.5, n_estimators=200 |


### Final Holdout Test Performance at OOF-Optimized Thresholds (n = 200)

| Tuned Model Pipeline | Threshold | Accuracy | Precision | Recall | F1-Score | F2-Score | ROC-AUC | PR-AUC | Brier Score | TP / FP / TN / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tuned Logistic Regression** | **0.49** | **0.7500** | **0.4286** | 0.7500 | **0.5455** | 0.6522 | **0.8364** | **0.6136** | 0.1650 | 30 / 40 / 120 / 10 |
| **Tuned Gradient Boosting** | 0.33 | 0.6350 | 0.3429 | **0.9000** | 0.4966 | 0.6792 | 0.8289 | **0.6136** | 0.1686 | 36 / 69 / 91 / 4 |
| **Tuned Random Forest** | 0.25 | 0.6900 | 0.3804 | 0.8750 | 0.5303 | **0.6944** | 0.8233 | 0.5438 | **0.1427** | 35 / 57 / 103 / 5 |

* **Final Selected Production Pipeline:** `Tuned_LogisticRegression (C=0.5, L1 penalty, threshold 0.49)`, selected for highest **Validation ROC-AUC (0.8286)**, highest **Validation PR-AUC (0.5942)**, and minimal overfitting **(Overfit_Gap = 0.0123)**. See Model Card & Explainability Report for full details.

## 7. Repository Structure & How to Reproduce
```text
loan-defaulter-prediction/
├── README.md                          # Project overview, sprint summaries & documentation index
├── eda.ipynb                          # Sprint 2: Exploratory Data Analysis notebook
├── requirements.txt                   # Python dependencies
├── main.py                            # End-to-end training, tuning & validation entry point
├── data/
│   ├── loan_default_data.csv          # Raw synthetic dataset (1,000 rows, 8 columns)
│   └── processed/                     # Stratified, scaled & feature-selected CSV splits
├── src/
│   ├── __init__.py
│   ├── preprocessing.py               # Sprint 3 Issue 1: Data cleaning & ColumnTransformer
│   ├── feature_engineering.py         # Sprint 3 Issue 2: Domain features & selection
│   ├── models.py                      # Sprint 4 Issue 1: Baseline benchmark models
│   ├── advanced_models.py             # Sprint 4 Issue 2: Bagging & Boosting comparison
│   └── model_optimization.py          # Sprint 5 Issue 1: Fold-safe GridSearchCV & threshold tuning
├── documentation/                     # Sprint 6: Comprehensive technical & deployment docs
│   ├── api_documentation.md           # Module & REST inference API specification
│   ├── model_explanation.md           # Model card, feature drivers & threshold analysis
│   ├── deployment_guide.md            # Production setup, scoring snippets & MLOps monitoring
│   └── project_report.md              # Executive capstone summary across Sprints 1–6
├── models/                            # Saved end-to-end .joblib pipelines & metadata JSON
└── reports/                           # Saved CSV/JSON evaluation & tuning reports
```

## Steps to Reproduce

1. **Install Dependencies:** pip install -r requirements.txt
2. **Run the End-to-End Pipeline:** python main.py
3. **Generated Artifacts:**

	* `models/final_optimized_model.joblib & final_model_metadata.json:` Deployable end-to-end pipeline and optimal 0.49 decision threshold.

	* `reports/sprint5_cv_tuning_summary.csv, sprint5_test_tuned_thresh.csv, & sprint5_optimization_report.json:` Cross-validation, overfitting gap, and holdout test reports.

## 8. Key References & Industry Standards

1. **Basel Committee on Banking Supervision (BCBS):** Studies on the Validation of Internal Rating Systems — Standards for Probability of Default (PD) modeling, discriminatory power, and calibration.

2. **Breiman, L. (2001):** Random Forests, Machine Learning, 45(1), 5–32.

3. **Friedman, J. H. (2001):** Greedy Function Approximation: A Gradient Boosting Machine, Annals of Statistics, 29(5), 1189–1232.

4. **Siddiqi, N. (2017):** Intelligent Credit Scoring: Building and Implementing Better Credit Risk Scorecards, Wiley & Sons.




