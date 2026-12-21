# API & Module Reference Documentation

## 1. Overview
The **Loan Defaulter Prediction** system provides both a modular Python package (`src/`) for batch training/scoring and a production-ready REST inference specification for real-time credit underwriting.

---

## 2. Python Package Reference (`src/`)

### A. `src.feature_engineering`
* **`load_raw_data(data_path: Path) -> pd.DataFrame`**
  * Loads `.csv` or `.xlsx` raw applicant records, strips header whitespace, and removes duplicate rows.
* **`BankingFeatureEngineer(include_engineered: bool = True)`**
  * Custom scikit-learn `BaseEstimator, TransformerMixin` that clips negative synthetic artifacts in `number_of_existing_loans` at `0` (rounded to integers) and computes six credit-risk ratios:
    * `loan_to_income_ratio` = `loan_amount_requested / annual_income`
    * `estimated_existing_debt` = `annual_income * debt_to_income_ratio`
    * `estimated_total_debt` = `estimated_existing_debt + loan_amount_requested`
    * `total_debt_to_income_ratio` = `estimated_total_debt / annual_income`
    * `income_per_existing_loan` = `annual_income / (number_of_existing_loans + 1)`
    * `credit_score_x_dti` = `credit_score * (1 - debt_to_income_ratio)`
* **`build_feature_engineering_pipeline(...) -> Pipeline`**
  * Returns an end-to-end scikit-learn `Pipeline` chaining `BankingFeatureEngineer`, `ColumnTransformer` (`SimpleImputer` + `RobustScaler` for numerics; `SimpleImputer` + `OneHotEncoder` for categoricals), `VarianceThreshold`, and `SelectFromModel` (`RandomForestClassifier`).

### B. `src.model_optimization`
* **`load_raw_train_test_splits(data_path: Path, test_size: float = 0.2, random_state: int = 42)`**
  * Splits raw applicant records using stratified sampling (`80%` train / `20%` holdout test) prior to fitting transformations.
* **`run_hyperparameter_optimization(X_train, X_test, y_train, y_test, random_state: int = 42) -> Dict`**
  * Executes leak-free Stratified 5-Fold `GridSearchCV` across `Tuned_LogisticRegression`, `Tuned_RandomForest`, and `Tuned_GradientBoosting`, computes `Overfit_Gap`, tunes decision thresholds via Out-of-Fold (OOF) `F2-Score`, and returns summary DataFrames alongside the winning `Pipeline`.
* **`save_optimization_artifacts(opt_results: Dict, models_dir: Path, reports_dir: Path) -> None`**
  * Serializes `final_optimized_model.joblib`, `final_model_metadata.json`, and CSV/JSON evaluation reports.

---

## 3. Inference Scoring API Specification

### Endpoint: `POST /api/v1/predict-default`
Accepts raw borrower application attributes and runs the serialized end-to-end pipeline (`models/final_optimized_model.joblib`) with decision threshold **`0.49`**.

#### Request Payload Schema (`application/json`)

| Field | Type | Required | Constraints / Allowed Values | Example |
| :--- | :--- | :---: | :--- | :--- |
| `annual_income` | `float` | Yes | `>= 0.0` | `85000.00` |
| `employment_status` | `string` | Yes | `Employed`, `Self-employed`, `Unemployed`, `Other` | `"Employed"` |
| `credit_score` | `float` | Yes | `300.0` to `850.0` | `512.50` |
| `debt_to_income_ratio` | `float` | Yes | `0.0` to `1.0` | `0.22` |
| `number_of_existing_loans` | `int` | Yes | `>= 0` | `1` |
| `loan_amount_requested` | `float` | Yes | `> 0.0` | `25000.00` |
| `loan_purpose` | `string` | Yes | `Home Improvement`, `Medical Expenses`, `Business`, `Major Purchase`, `Debt Consolidation`, `Other` | `"Debt Consolidation"` |

#### Example Request
```json
{
  "annual_income": 85000.00,
  "employment_status": "Employed",
  "credit_score": 512.50,
  "debt_to_income_ratio": 0.22,
  "number_of_existing_loans": 1,
  "loan_amount_requested": 25000.00,
  "loan_purpose": "Debt Consolidation"
}
```

#### Example Response (`200 OK`)
```json
{
  "model_version": "Tuned_LogisticRegression_v1.0",
  "default_probability": 0.6142,
  "decision_threshold": 0.49,
  "predicted_default": 1,
  "risk_tier": "High Risk - Manual Underwriting Review",
  "top_contributing_factors": [
    "credit_score",
    "loan_to_income_ratio",
    "estimated_existing_debt"
  ]
}
```
