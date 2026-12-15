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

from src.feature_engineering import BankingFeatureEngineer, ENGINEERED_NUMERIC_COLS

TARGET_COL = "loan_default"

RAW_NUMERIC_COLS = [
    "annual_income",
    "credit_score",
    "debt_to_income_ratio",
    "number_of_existing_loans",
    "loan_amount_requested",
]

ALL_NUMERIC_COLS = RAW_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS

CATEGORICAL_COLS = [
    "employment_status",
    "loan_purpose",
]


class DataCleaner(BaseEstimator, TransformerMixin):
    """Cleans synthetic artifacts and standardizes text categories prior to feature engineering."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Rectify negative/fractional synthetic artifacts in number_of_existing_loans
        if "number_of_existing_loans" in df.columns:
            df["number_of_existing_loans"] = (
                pd.to_numeric(df["number_of_existing_loans"], errors="coerce")
                .clip(lower=0)
                .round()
            )

        # Enforce non-negative domain boundaries
        for col in ["annual_income", "loan_amount_requested", "debt_to_income_ratio", "credit_score"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").clip(lower=0)

        # Clean whitespace and literal 'nan' strings in categorical columns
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
    """Loads CSV or Excel dataset and strips column header whitespace."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {data_path.resolve()}")

    df = pd.read_csv(data_path) if data_path.suffix.lower() == ".csv" else pd.read_excel(data_path)
    df.columns = [c.strip() for c in df.columns]
    return df.drop_duplicates().reset_index(drop=True)


def build_preprocessing_pipeline() -> Pipeline:
    """Builds the end-to-end cleaning, feature engineering, imputation, scaling, and encoding pipeline."""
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

    return Pipeline(
        steps=[
            ("cleaner", DataCleaner()),
            ("feature_engineering", BankingFeatureEngineer()),
            ("preprocessor", preprocessor),
        ]
    )


def prepare_train_test_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, Pipeline, List[str]]:
    """Splits dataset with stratification and fits preprocessing strictly on X_train."""
    df_clean = df.dropna(subset=[TARGET_COL]).copy()
    X = df_clean.drop(columns=[TARGET_COL])
    y = df_clean[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    pipeline = build_preprocessing_pipeline()
    X_train_processed = pipeline.fit_transform(X_train)
    X_test_processed = pipeline.transform(X_test)

    feature_names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())

    X_train_df = pd.DataFrame(X_train_processed, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_processed, columns=feature_names, index=X_test.index)

    return X_train_df, X_test_df, y_train, y_test, pipeline, feature_names
