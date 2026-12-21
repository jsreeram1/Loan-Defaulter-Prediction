# Model Card & Explainability Report

## 1. Model Details
* **Model Name:** `Tuned_LogisticRegression` (L1-Regularized Logistic Regression Pipeline)
* **Task:** Binary Classification (`0 = Non-Default`, `1 = Default`)
* **Training Data:** 800 stratified borrower records (from 1,000-row synthetic banking dataset)
* **Holdout Test Data:** 200 stratified borrower records (160 non-defaults, 40 defaults)
* **Optimal Hyperparameters:** `C = 0.5`, `penalty = 'l1'`, `solver = 'liblinear'`, `class_weight = 'balanced'`
* **Optimal Decision Threshold:** `0.49` (calibrated via Out-of-Fold F2-Score maximization)

---

## 2. Why `Tuned_LogisticRegression` Was Selected
1. **Superior Validation & Holdout Discrimination:** Achieved the highest **Validation ROC-AUC (`0.8286 ± 0.0210`)**, highest **Validation PR-AUC (`0.5942`)**, and highest **Holdout Test ROC-AUC (`0.8364`)**.
2. **Lowest Overfitting Risk:** Exhibited an **Overfit Gap (`Train_ROC_AUC - Val_ROC_AUC`) of just `0.0123`** (`Low Risk < 0.03`), outperforming `Tuned_GradientBoosting` (`0.0653`, Moderate Risk) and `Tuned_RandomForest` (`0.1642`, High Risk).
3. **Regulatory Transparency:** Produces direct log-odds coefficients and odds ratios, satisfying banking model-risk governance and adverse-action notice requirements.

---

## 3. Feature Importance & Risk Drivers
Across linear log-odds coefficients, Mutual Information, and tree-based Gini importance, model predictions are governed by the following top features:

| Rank | Feature Name | Origin | Linear Log-Odds Coef | Odds Ratio | Business Interpretation |
| :---: | :--- | :--- | :---: | :---: | :--- |
| 1 | `num__credit_score` | Raw | `+1.7905` | `5.99` | Primary separating signal in the synthetic dataset. |
| 2 | `num__loan_amount_requested` | Raw | `-0.8737` | `0.42` | Principal facility size requested by applicant. |
| 3 | `num__estimated_existing_debt` | Engineered | `+0.5576` | `1.75` | Captures total existing annual debt load (`income * DTI`). |
| 4 | `num__income_per_existing_loan` | Engineered | `+0.5030` | `1.65` | Measures borrower income capacity per active loan. |
| 5 | `num__total_debt_to_income_ratio` | Engineered | `-0.2634` | `0.77` | Post-loan debt burden relative to gross annual income. |
| 6 | `num__loan_to_income_ratio` | Engineered | `-0.2290` | `0.80` | Affordability ratio; boosted Mutual Information 19x over raw income. |

---

## 4. Threshold Policy & Confusion Matrix Analysis (`n = 200` Holdout Test)
* **At Threshold `0.49` (`Tuned_LogisticRegression`):**
  * **True Positives (`TP = 30`):** Correctly flags **75.0%** of actual loan defaulters prior to disbursement.
  * **False Negatives (`FN = 10`):** Only 10 defaulters slip through (compared to 22 under unweighted Logistic Regression).
  * **True Negatives (`TN = 120`) & False Positives (`FP = 40`):** Maintains **75.0% overall accuracy** and **0.6522 F2-Score**.
* **Alternative High-Sensitivity Policy:** If the bank prioritizes maximum default capture during economic downturns, `Tuned_GradientBoosting` at threshold **`0.33`** achieves **90.0% Recall (`36 TP / 4 FN`)** at the trade-off of higher manual review volume (`69 FP`).

---

## 5. Limitations & Ethical Considerations
* **Synthetic Data Inversion:** Because the training dataset was system-generated, certain synthetic relationships (such as higher `credit_score` correlating positively with default) invert real-world credit bureau behavior. **This model must be retrained on historical bank ledger data before live production underwriting.**
* **Sample Size Constraint:** Trained on `n = 800` records; periodic retraining is required as live loan volume scales.
