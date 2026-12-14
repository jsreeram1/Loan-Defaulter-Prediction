from pathlib import Path
from typing import Tuple, List
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

# Feature definitions grounded in Sprint 2 EDA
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
    "estimated_total_debt",
    "income_per_existing_loan",
]

ALL_NUMERIC_COLS = RAW_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS

CATEGORICAL_COLS = [
    "employment_status",
    "loan_purpose",
]


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Applies domain-informed cleaning and banking feature engineering:
    1. Clips negative synthetic artifacts in 'number_of_existing_loans' at 0 and rounds to integers.
    2. Clips negative values in income, loan amount, and DTI if unseen data introduces them.
    3. Engineers underwriting interaction features:
       - loan_to_income_ratio
       - estimated_total_debt
       - income_per_existing_loan
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # 1. Rectify synthetic noise in number_of_existing_loans (clip at 0, round to integer)
        if "number_of_existing_loans" in df.columns:
            df["number_of_existing_loans"] = (
                pd.to_numeric(df["number_of_existing_loans"], errors="coerce")
                .clip(lower=0)
                .round()
            )

        # 2. Enforce non-negative domain boundaries on core financial columns
        for col in ["annual_income", "loan_amount_requested", "debt_to_income_ratio", "credit_score"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").clip(lower=0)

        # 3. Engineer domain interaction features (with safe division guards)
        safe_income = df["annual_income"].replace(0, np.nan)
        df["loan_to_income_ratio"] = df["loan_amount_requested"] / safe_income

        df["estimated_total_debt"] = (
            df["annual_income"] * df["debt_to_income_ratio"]
        ) + df["loan_amount_requested"]

        df["income_per_existing_loan"] = df["annual_income"] / (
            df["number_of_existing_loans"].fillna(0) + 1.0
        )

        # 4. Standardize categorical whitespace/casing
        for col in CATEGORICAL_COLS:
            if col in df.columns:
                df[col] = (
                    df[col]
                    .astype(str)
                    .str.strip()
                    .replace({"nan": np.nan, "None": np.nan, "": np.nan})
                )

        return df


def load_raw_data(data_path: Path) -> pd.DataFrame:
    """Loads CSV or Excel dataset and cleans column header whitespace."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {data_path.resolve()}")

    if data_path.suffix.lower() == ".csv":
        df = pd.read_csv(data_path)
    else:
        df = pd.read_excel(data_path)

    df.columns = [c.strip() for c in df.columns]
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def build_preprocessing_pipeline() -> Pipeline:
    """
    Constructs a leakage-free scikit-learn preprocessing pipeline:
    - Domain cleaning & feature engineering
    - Numeric pipeline: Median imputation + RobustScaler (handles skewed income/loan outliers)
    - Categorical pipeline: Most-frequent imputation + OneHotEncoder
    """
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
            ("num", numeric_transformer, ALL_NUMERIC_COLS),
            ("cat", categorical_transformer, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )

    full_pipeline = Pipeline(
        steps=[
            ("feature_engineering", DomainFeatureEngineer()),
            ("preprocessor", preprocessor),
        ]
    )

    return full_pipeline


def prepare_train_test_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, Pipeline, List[str]]:
    """
    Splits data using stratified sampling (preserving the ~80/20 class split),
    fits the preprocessing pipeline strictly on X_train, transforms X_train & X_test,
    and returns transformed DataFrames along with the fitted pipeline.
    """
    df_clean = df.dropna(subset=[TARGET_COL]).copy()
    X = df_clean.drop(columns=[TARGET_COL])
    y = df_clean[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    pipeline = build_preprocessing_pipeline()

    # Fit ONLY on training data to prevent data leakage
    X_train_processed = pipeline.fit_transform(X_train)
    X_test_processed = pipeline.transform(X_test)

    # Extract readable feature names after OneHotEncoding
    feature_names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())

    X_train_df = pd.DataFrame(X_train_processed, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_processed, columns=feature_names, index=X_test.index)

    return X_train_df, X_test_df, y_train, y_test, pipeline, feature_names
