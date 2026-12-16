from pathlib import Path
from typing import Dict, Tuple
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

TARGET_COL = "loan_default"


def load_processed_splits(
    processed_dir: Path = Path("data/processed"),
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Loads preprocessed and feature-selected train/test datasets from Sprint 3."""
    train_path = processed_dir / "train_selected.csv"
    test_path = processed_dir / "test_selected.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Processed datasets not found in '{processed_dir.resolve()}'. "
            "Run Sprint 3 preprocessing/feature engineering first."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL].astype(int)

    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL].astype(int)

    return X_train, X_test, y_train, y_test


def get_baseline_models(random_state: int = 42) -> Dict[str, object]:
    """
    Returns baseline classifiers for binary loan default prediction:
    1. DummyClassifier (Most Frequent): Naive majority-class floor (~80% accuracy, 0% recall).
    2. LogisticRegression (Unweighted): Standard linear baseline at default 0.5 threshold.
    3. LogisticRegression (Balanced): Cost-sensitive linear baseline handling 80/20 imbalance.
    """
    return {
        "Dummy_Majority_Baseline": DummyClassifier(strategy="most_frequent"),
        "LogisticRegression_Standard": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
        ),
        "LogisticRegression_Balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        ),
    }


def evaluate_binary_classifier(
    model_name: str,
    model: object,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, object]:
    """Computes comprehensive credit-risk classification metrics on holdout test data."""
    y_pred = model.predict(X_test)
    y_prob = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else y_pred.astype(float)
    )

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    return {
        "Model": model_name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1_Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "F2_Score": round(fbeta_score(y_test, y_pred, beta=2, zero_division=0), 4),
        "ROC_AUC": round(roc_auc_score(y_test, y_prob), 4),
        "PR_AUC": round(average_precision_score(y_test, y_prob), 4),
        "Brier_Score": round(brier_score_loss(y_test, y_prob), 4),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }


def run_baseline_benchmark(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    random_state: int = 42,
) -> Dict[str, object]:
    """
    Trains and evaluates baseline models using:
    1. Stratified 5-Fold Cross-Validation on X_train
    2. Holdout Test Set Evaluation on X_test
    3. Feature coefficient inspection for the primary Logistic Regression baseline
    """
    models = get_baseline_models(random_state=random_state)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }

    cv_rows = []
    test_rows = []
    fitted_models = {}

    for name, clf in models.items():
        # Cross-validation on training split
        cv_res = cross_validate(clf, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        cv_rows.append(
            {
                "Model": name,
                "CV_Accuracy": round(cv_res["test_accuracy"].mean(), 4),
                "CV_Recall": round(cv_res["test_recall"].mean(), 4),
                "CV_F1": round(cv_res["test_f1"].mean(), 4),
                "CV_ROC_AUC": round(cv_res["test_roc_auc"].mean(), 4),
                "CV_PR_AUC": round(cv_res["test_pr_auc"].mean(), 4),
            }
        )

        # Fit on full training split & evaluate on holdout test split
        clf.fit(X_train, y_train)
        fitted_models[name] = clf
        test_rows.append(evaluate_binary_classifier(name, clf, X_test, y_test))

    # Extract coefficients from primary balanced baseline for interpretability
    primary_baseline = fitted_models["LogisticRegression_Balanced"]
    coef_df = (
        pd.DataFrame(
            {
                "Feature": X_train.columns,
                "Coefficient": primary_baseline.coef_[0],
                "Odds_Ratio": np.exp(primary_baseline.coef_[0]),
            }
        )
        .sort_values(by="Coefficient", key=abs, ascending=False)
        .reset_index(drop=True)
    )

    return {
        "cv_results": pd.DataFrame(cv_rows),
        "test_results": pd.DataFrame(test_rows),
        "coefficients": coef_df,
        "fitted_models": fitted_models,
        "primary_baseline": primary_baseline,
    }


def save_baseline_artifacts(
    benchmark_results: Dict[str, object],
    models_dir: Path = Path("models"),
    reports_dir: Path = Path("reports"),
) -> None:
    """Saves primary baseline model and benchmark metrics CSV/JSON for Sprint 4 Issue 2 comparison."""
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        benchmark_results["primary_baseline"],
        models_dir / "baseline_logistic_regression.joblib",
    )

    benchmark_results["test_results"].to_csv(
        reports_dir / "baseline_test_metrics.csv", index=False
    )
    benchmark_results["cv_results"].to_csv(
        reports_dir / "baseline_cv_metrics.csv", index=False
    )

    with open(reports_dir / "baseline_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "cv_metrics": benchmark_results["cv_results"].to_dict(orient="records"),
                "test_metrics": benchmark_results["test_results"].to_dict(orient="records"),
            },
            f,
            indent=2,
        )
