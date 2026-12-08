# Loan Defaulter Prediction

# Comprehensive Literature Review:  

## 1. Project Overview
Credit risk assessment and loan default prediction are critical binary classification problems in the banking and financial services sector. Accurately identifying borrowers likely to default (`loan_default = 1`) versus repay (`loan_default = 0`) enables financial institutions to minimize non-performing assets (NPAs), optimize credit pricing, and maintain regulatory compliance.

### Dataset Summary (Synthetic Banking Dataset)
* **Total Records:** 1,000 rows
* **Structure:** 7 predictor features + 1 binary target column (`loan_default`)
* **Data Generation:** System-generated synthetic dataset

| Column Name | Data Type | Sample Values | Domain & Observed Characteristics |
| :--- | :--- | :--- | :--- |
| `annual_income` | Numeric (`float`) | `104768.76`, `28046.52` | Borrower's yearly income; continuous scale requiring outlier inspection. |
| `employment_status` | Categorical (`object`) | `Employed`, `Self-employed`, `Unemployed` | Nominal employment category; requires encoding (One-Hot / Target Encoding). |
| `credit_score` | Numeric (`float`) | `474.48`, `538.07` | Continuous creditworthiness indicator (observed range ~356.25–549.01). |
| `debt_to_income_ratio` | Numeric (`float`) | `0.451`, `0.0438`, `0.775` | Ratio of debt payments to income; key financial stress indicator. |
| `number_of_existing_loans` | Numeric (`float`) | `-1.54`, `0.723`, `2.15` | Contains negative and fractional values (likely Gaussian noise from synthetic generation) requiring domain-rule cleaning/clipping. |
| `loan_amount_requested` | Numeric (`float`) | `51369.18`, `4609.62` | Principal loan amount sought by the applicant. |
| `loan_purpose` | Categorical (`object`) | `Home Improvement`, `Medical Expenses`, `Business`, `Major Purchase`, `Debt Consolidation` | Nominal category indicating intended use of funds. |
| `loan_default` *(Target)* | Binary (`int`) | `0` (Non-Default), `1` (Default) | Imbalanced binary target (~20% default rate observed). |

---

## 2. Best Practices in Credit Risk Classification

### A. Data Preprocessing & Synthetic Data Handling
1. **Handling Synthetic Anomalies & Domain Constraints:**
   * Synthetic tabular datasets generated via statistical distributions often introduce impossible domain values (e.g., negative or continuous float values for `number_of_existing_loans`).
   * **Best Practice:** Apply domain-constrained validation rules—either clipping negative values at `0` and rounding to integers, or treating raw continuous values carefully after verifying synthetic generation rules.
2. **Class Imbalance Mitigation:**
   * Loan default datasets are inherently imbalanced (defaults represent a minority class). Standard classifiers biased toward overall accuracy often fail to catch defaulters.
   * **Best Practice:** Use **Stratified K-Fold Cross-Validation** to preserve class ratios across folds. Apply **SMOTE** (Synthetic Minority Over-sampling Technique), **ADASYN**, or algorithmic **class weighting** (`class_weight='balanced'`, `scale_pos_weight`) strictly *inside* training folds to prevent data leakage.
3. **Feature Scaling & Encoding:**
   * **Tree-based models** (Random Forest, XGBoost, LightGBM) are invariant to monotonic feature scaling and handle skewed financial distributions (`annual_income`, `loan_amount_requested`) natively.
   * **Linear & Distance-based models** (Logistic Regression, SVM, Neural Networks) require `RobustScaler` or `StandardScaler` alongside **One-Hot Encoding** (for low-cardinality nominal features like `employment_status` and `loan_purpose`).

---

### B. Feature Engineering Techniques for Credit Scoring
Financial domain literature consistently demonstrates that interaction ratios outperform raw features in credit default modeling:

* **Loan-to-Income Ratio (LTI):**
  
         `LTI = loan_amount_requested / annual_income`
    
  Measures immediate repayment burden relative to gross earning capacity.
* **Estimated Total Debt Burden:**
  
         `Total Debt Load = (annual_income * debt_to_income_ratio) + loan_amount_requested`
  
  Captures combined existing debt obligations plus the new requested facility.
* **Credit Score Risk Tiers (Binning / Weight of Evidence):**
  Grouping continuous `credit_score` values into risk bands or applying **Weight of Evidence (WoE)** transformations—an industry standard in banking scorecards—improves interpretability and monotonic risk capture.
* **Income per Existing Loan:**
  
        `Income per Loan = annual_income / (max(0, number_of_existing_loans) + 1)`
  
  Adjusts income capacity by existing credit line count.

---

### C. Candidate Model Architectures
A structured benchmark progression from interpretable baselines to high-performing ensembles is recommended:

| Model Family | Specific Algorithms | Strengths in Banking / Credit Risk | Limitations |
| :--- | :--- | :--- | :--- |
| **Linear Baseline** | Logistic Regression (L1/L2 Regularized) | Regulatory gold standard; produces calibrated probabilities and clear log-odds coefficients. | Assumes linear decision boundaries; requires scaling and outlier treatment. |
| **Bagging Ensembles** | Random Forest, Extra Trees | Resistant to overfitting on small datasets (1,000 rows); captures non-linear interactions. | Less interpretable; can struggle with extreme class imbalance without tuning. |
| **Gradient Boosting** | XGBoost, LightGBM, CatBoost | State-of-the-art performance on tabular financial data; supports built-in imbalance weighting (`scale_pos_weight`). | Prone to overfitting on small sample sizes (`n = 1,000`) if tree depth and learning rate are not regularized. |
| **Explainability Layer** | SHAP (SHapley Additive exPlanations) | Bridges black-box ensemble accuracy with banking compliance by providing local and global feature attributions. | Computationally heavier for large datasets (fast on 1,000 rows). |

---

### D. Evaluation Metrics for Imbalanced Classification
Accuracy is misleading for loan default prediction (e.g., a naive model predicting `0` for all borrowers achieves ~80% accuracy while missing 100% of defaults). Evaluation must prioritize minority-class discrimination and cost-sensitive trade-offs:

1. **ROC-AUC (Area Under the Receiver Operating Characteristic Curve):** Measures overall ranking ability across all classification thresholds.
2. **PR-AUC (Precision-Recall AUC):** More informative than ROC-AUC when the positive class (`loan_default = 1`) is rare.
3. **Recall (Sensitivity / True Positive Rate):**
   $$\text{Recall} = \frac{TP}{TP + FN}$$
   Critical in banking because **False Negatives** (approving a borrower who defaults) carry a much higher direct financial loss than **False Positives** (rejecting a creditworthy borrower).
4. **F1-Score & F2-Score:** Harmonic mean of Precision and Recall; **F2-Score** weights Recall higher than Precision, aligning with asymmetric credit loss costs.
5. **Brier Score / Log-Loss:** Evaluates probability calibration, which is essential if predicted probabilities are used to calculate Expected Credit Loss ($\text{ECL} = \text{PD} \times \text{LGD} \times \text{EAD}$).

---

## 3. Roadmap & Methodology Selection

* **Sprint 1 (Current):** Literature review, problem framing, schema audit, and metric selection (`README.md`).
* **Sprint 2:** Exploratory Data Analysis (EDA), cleaning synthetic anomalies in `number_of_existing_loans`, statistical distribution checks, and correlation analysis.
* **Sprint 3:** Preprocessing pipeline (`ColumnTransformer`), domain feature engineering (`LTI`, `Total Debt Load`), and Stratified K-Fold setup.
* **Sprint 4 & 5:** Baseline modeling (Logistic Regression) vs. Ensemble benchmarking (Random Forest, XGBoost, LightGBM) with hyperparameter tuning and threshold optimization.
* **Sprint 6:** Documentation - Model explainability (SHAP summary & force plots) and final deployment/reporting.

---

## 4. Exploratory Data Analysis (EDA) Findings

### Key Data Quality & Distribution Insights
* **Dataset Completeness:** 1,000 rows and 8 columns with zero duplicate records.
* **Synthetic Anomaly Rectified:** `number_of_existing_loans` contained negative and continuous float values (Gaussian noise centered near `0`); values were clipped at `0` and rounded to whole integers.
* **Primary Numeric Predictors:** `credit_score` (`+0.35` correlation), `debt_to_income_ratio` (`-0.28`), and `annual_income` (`+0.24`) show the strongest separation between non-defaulters (`0`) and defaulters (`1`).
* **Primary Categorical Predictor:** `employment_status` exhibits sharp default rate variation, with `Employed` applicants showing the highest default rate (~23%–24%) compared to `Self-employed` (~10%), `Unemployed` (~7.5%), and `Other` (~5%).
* **Skewness & Multicollinearity:** `annual_income` and `loan_amount_requested` are heavily right-skewed with upper-tail outliers, warranting `RobustScaler` or log transformations in Sprint 3. No severe multicollinearity exists between predictors (all pairwise $|r| < 0.50$).
