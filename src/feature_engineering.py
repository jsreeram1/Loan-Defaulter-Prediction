from pathlib import Path
from typing import Dict, List, Tuple
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, VarianceThreshold, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

TARGET_COL = "loan_default"

RAW_NUMERIC_COLS = [
    "annual_income",
    "credit_score",
    "debt_to_income_ratio",
    "number_of_existing_loans",
    "loan_amount_requested",
]

ENGINEERED_NUMERIC_COLS = [
    "loan_to_income_ratio",
    "estimated_existing_debt",
    "estimated_total_debt",
    "total_debt_to_income_ratio",
    "income_per_existing_loan",
    "credit_score_x_dti",
]

ALL_NUMERIC_COLS = RAW_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS

CATEGORICAL_COLS = [
    "employment_status",
    "loan_purpose",
]


class BankingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Cleans synthetic artifacts and creates domain-specific credit risk features"""

    def __init__(self, include_engineered: bool = True):
        self.include_engineered = include_engineered

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # 1. Clean synthetic anomalies in number_of_existing_loans
        if "number_of_existing_loans" in df.columns:
            df["number_of_existing_loans"] = (
                pd.to_numeric(df["number_of_existing_loans"], errors="coerce")
                .clip(lower=0)
                .round()
         )

        # 2. Enforce non-negative domain boundaries on numeric fields
        for col in ["annual_income", "loan_amount_requested", "debt_to_income_ratio", "credit_score"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").clip(lower=0)

        # 3. Standardize categorical text
        for col in CATEGORICAL_COLS:
            if col in df.columns:
                df[col] = (
                    df[col]
                    .astype(str)
                    .str.strip()
                    .replace({"nan": np.nan, "None": np.nan, "": np.nan})
                )

        # 4. Create domain features if enabled
        if self.include_engineered:
            income = df["annual_income"]
            loan_amt = df["loan_amount_requested"]
            dti = df["debt_to_income_ratio"]
            credit = df["credit_score"]
            existing_loans = df["number_of_existing_loans"].fillna(0)

            safe_income = income.replace(0, np.nan)

            df["loan_to_income_ratio"] = loan_amt / safe_income
            df["estimated_existing_debt"] = income * dti
            df["estimated_total_debt"] = df["estimated_existing_debt"] + loan_amt
            df["total_debt_to_income_ratio"] = df["estimated_total_debt"] / safe_income
            df["income_per_existing_loan"] = income / (existing_loans + 1.0)
            df["credit_score_x_dti"] = credit * (1.0 - dti)

        return df


def load_raw_data(data_path: Path) -> pd.DataFrame:
    """Loads CSV or Excel dataset and cleans header whitespace."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {data_path.resolve()}")

    df = pd.read_csv(data_path) if data_path.suffix.lower() == ".csv" else pd.read_excel(data_path)
    df.columns = [c.strip() for c in df.columns]
    return df.drop_duplicates().reset_index(drop=True)


def build_feature_engineering_pipeline(
    include_engineered: bool = True,
    use_feature_selection: bool = True,
    selection_threshold: str = "0.75*mean",
    random_state: int = 42,
) -> Pipeline:
    """Constructs an end-to-end Pipeline with cleaning, feature creation, scaling, encoding, and selection.""
     
    numeric_cols = ALL_NUMERIC_COLS if include_engineered else RAW_NUMERIC_COLS

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )

    steps = [
        ("feature_engineering", BankingFeatureEngineer(include_engineered=include_engineered)),
        ("preprocessor", preprocessor),
    ]

    if use_feature_selection:
        steps.append(("variance_filter", VarianceThreshold(threshold=0.0)))
        steps.append(
            (
                "feature_selector",
                SelectFromModel(
                    estimator=RandomForestClassifier(
                        n_estimators=200,
                        random_state=random_state,
                        class_weight="balanced",
                        n_jobs=-1,
                    ),
                    threshold=selection_threshold,
                ),
            )
        )

    return Pipeline(steps=steps)


def get_selected_feature_names(fitted_pipeline: Pipeline) -> List[str]:
    """Extracts exact feature names surviving preprocessing and feature selection."""
    names = np.array(fitted_pipeline.named_steps["preprocessor"].get_feature_names_out())

    if "variance_filter" in fitted_pipeline.named_steps:
        names = names[fitted_pipeline.named_steps["variance_filter"].get_support()]

    if "feature_selector" in fitted_pipeline.named_steps:
        names = names[fitted_pipeline.named_steps["feature_selector"].get_support()]

    return list(names)


def compute_feature_rankings(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> pd.DataFrame:
    """Computes Mutual Information and Random Forest importance across all candidate features."""
    prep_only = build_feature_engineering_pipeline(
        include_engineered=True, use_feature_selection=False, random_state=random_state
    )
    X_all = prep_only.fit_transform(X_train, y_train)
    all_names = list(prep_only.named_steps["preprocessor"].get_feature_names_out())

    mi_scores = mutual_info_classif(X_all, y_train, random_state=random_state)
    rf = RandomForestClassifier(
        n_estimators=200, random_state=random_state, class_weight="balanced", n_jobs=-1
    )
    rf.fit(X_all, y_train)

    return (
        pd.DataFrame(
            {
                "Feature": all_names,
                "RF_Importance": rf.feature_importances_,
                "Mutual_Info": mi_scores,
            }
        )
        .sort_values(by="RF_Importance", ascending=False)
        .reset_index(drop=True)
    )


def validate_feature_engineering_impact(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Compares Baseline (raw features only) vs. Enhanced (engineered + selected features)
    using Stratified 5-Fold Cross-Validation.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision"}

    configs = {
        "1. Baseline (Raw Features Only)": build_feature_engineering_pipeline(
            include_engineered=False, use_feature_selection=False, random_state=random_state
        ),
        "2. Enhanced (Engineered + Selected)": build_feature_engineering_pipeline(
            include_engineered=True, use_feature_selection=True, random_state=random_state
        ),
    }

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=random_state
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=8, class_weight="balanced", random_state=random_state, n_jobs=-1
        ),
    }

    rows = []
    for config_name, feat_pipe in configs.items():
        for model_name, clf in models.items():
            eval_pipe = Pipeline(steps=feat_pipe.steps + [("classifier", clf)])
            scores = cross_validate(eval_pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
            rows.append(
                {
                    "Feature_Set": config_name,
                    "Model": model_name,
                    "CV_ROC_AUC": round(scores["test_roc_auc"].mean(), 4),
                    "CV_PR_AUC": round(scores["test_pr_auc"].mean(), 4),
                }
            )

    return pd.DataFrame(rows)


def run_feature_engineering_workflow(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, object]:
    """Executes stratified split, CV validation, feature selection, and train/test transformation.""" 
    df_clean = df.dropna(subset=[TARGET_COL]).copy()
    X = df_clean.drop(columns=[TARGET_COL])
    y = df_clean[TARGET_COL].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    validation_df = validate_feature_engineering_impact(X_train, y_train, random_state=random_state)
    rankings_df = compute_feature_rankings(X_train, y_train, random_state=random_state)

    final_pipeline = build_feature_engineering_pipeline(
       include_engineered=True,
       use_feature_selection=True,
       selection_threshold="0.75*mean",
       random_state=random_state,
    )

    X_train_sel = final_pipeline.fit_transform(X_train, y_train)
    X_test_sel = final_pipeline.transform(X_test)
    selected_features = get_selected_feature_names(final_pipeline)

    X_train_df = pd.DataFrame(X_train_sel, columns=selected_features, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_sel, columns=selected_features, index=X_test.index)

    return {
       "X_train": X_train_df,
       "X_test": X_test_df,
       "y_train": y_train,
       "y_test": y_test,
       "pipeline": final_pipeline,
       "selected_features": selected_features,
       "rankings": rankings_df,
       "validation": validation_df,
    }

    def save_artifacts(
    results: Dict[str, object],
    data_out_dir: Path = Path("data/processed"),
    model_out_dir: Path = Path("models"),
    ) -> None:
    """Saves selected datasets, fitted pipeline, and selected feature list for reuse."""
    data_out_dir.mkdir(parents=True, exist_ok=True)
    model_out_dir.mkdir(parents=True, exist_ok=True)

    results["X_train"].assign(loan_default=results["y_train"].values).to_csv(
    data_out_dir / "train_selected.csv", index=False
    )
    results["X_test"].assign(loan_default=results["y_test"].values).to_csv(
    data_out_dir / "test_selected.csv", index=False
    )

    joblib.dump(results["pipeline"], model_out_dir / "feature_engineering_pipeline.joblib")
    with open(model_out_dir / "selected_features.json", "w", encoding="utf-8") as f:
    json.dump(results["selected_features"], f, indent=2)
