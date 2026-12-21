# Executive Capstone Report: Loan Defaulter Prediction

## 1. Executive Summary
This project delivers an end-to-end machine learning classification pipeline for **banking loan default prediction**. Across six structured sprints—spanning literature review, exploratory data analysis, leakage-free feature engineering, multi-architecture benchmarking, and cross-validated hyperparameter optimization—the final **`Tuned_LogisticRegression`** pipeline achieved **0.8364 Holdout ROC-AUC**, **0.6136 PR-AUC**, and **75.0% Default Recall** (`30 of 40` defaulters detected) while maintaining a minimal **0.0123 train-validation overfitting gap**.

---

## 2. Progression Across Sprints

| Sprint | Deliverable | Key Technical Milestone |
| :--- | :--- | :--- |
| **Sprint 1** | `README.md` | Synthesized credit-risk literature, imbalanced metric framework (ROC-AUC, PR-AUC, Recall, F2, Brier Score), and banking ratios. |
| **Sprint 2** | `eda.ipynb` | Audited 1,000 rows (80/20 class split), identified and rectified negative Gaussian artifacts in `number_of_existing_loans`, and verified feature correlations. |
| **Sprint 3** | `src/preprocessing.py`, `src/feature_engineering.py` | Built leak-free `ColumnTransformer` (`RobustScaler` + `OneHotEncoder`), engineered 6 banking ratios (`loan_to_income_ratio` boosted Mutual Information 19x), and embedded `SelectFromModel`. |
| **Sprint 4** | `src/models.py`, `src/advanced_models.py` | Benchmarked Majority Dummy (`0.5000` AUC), Balanced Logistic Regression (`0.8370` AUC), Random Forest (`0.8205` AUC), and Gradient Boosting (`0.7986` AUC). |
| **Sprint 5** | `src/model_optimization.py` | Executed fold-safe Stratified 5-Fold `GridSearchCV`, diagnosed overfitting gaps, and tuned F2 decision thresholds (`0.49` optimal cutoff). |
| **Sprint 6** | `documentation/` | Compiled complete API documentation, model card, deployment guide, and executive project report. |

---

## 3. End-to-End Performance Evolution (Holdout Test Set, `n = 200`)

| Model Stage | Decision Threshold | Accuracy | Precision | Recall | F1-Score | F2-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Majority Baseline | 0.50 | 0.8000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2000 |
| Sprint 4 Untuned Gradient Boosting | 0.50 | 0.7700 | 0.4464 | 0.6250 | 0.5208 | 0.5787 | 0.7986 | 0.4704 |
| Sprint 4 Untuned Random Forest | 0.50 | 0.7750 | 0.4528 | 0.6000 | 0.5161 | 0.5634 | 0.8205 | 0.5430 |
| **Sprint 5 Final Tuned Logistic Regression** | **0.49** | **0.7500** | **0.4286** | **0.7500** | **0.5455** | **0.6522** | **0.8364** | **0.6136** |

---

## 4. Business Recommendations
1. **Deploy `Tuned_LogisticRegression` (`threshold = 0.49`) for Primary Underwriting:** Captures 3 out of 4 potential defaulters while providing transparent log-odds explanations for credit officers.
2. **Use Dual-Threshold Routing:** Route applicants with `default_probability >= 0.65` to automatic decline, `0.35 - 0.65` to manual underwriting review, and `< 0.35` to instant approval.
3. **Retrain on Live Core Banking Data:** Replace synthetic training records with historical internal loan performance data prior to live customer deployment.
