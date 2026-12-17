# Loan Defaulter Prediction — Banking Credit Risk Classification

## 1. Project Overview
Credit risk assessment and loan default prediction are critical binary classification problems in the banking and financial services sector. Accurately identifying borrowers likely to default (`loan_default = 1`) versus repay (`loan_default = 0`) enables financial institutions to minimize non-performing assets (NPAs), optimize credit pricing, and maintain regulatory compliance.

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

### Holdout Test Set Performance Comparison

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

## 6. Repository Structure & How to Reproduce

```text
loan-defaulter-prediction/
├── README.md                          # Project documentation & sprint summaries
