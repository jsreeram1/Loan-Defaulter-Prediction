from pathlib import Path
from typing import Dict, Tuple
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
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
from sklearn.utils.class_weight import compute_sample_weight

TARGET_COL = "loan_default"


def load_processed_splits(
    processed_dir: Path = Path("data/processed"),
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    # Loads preprocessed and feature-selected train/test datasets
    train_path = processed_dir / "train_selected.csv"
    test_path = processed_dir / "test_selected.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Processed datasets not found in '{processed_dir.resolve()}'. "
            "Run feature engineering first."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL].astype(int)

    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL].astype(int)

    return X_train, X_test, y_train, y_test


def get_candidate_models(random_state: int = 42) -> Dict[str, object]:
    # Returns Baseline (Linear) + Two Distinct Advanced Ensemble Architectures (Bagging & Boosting)
    return {
        "Baseline_LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Advanced_RandomForest_Bagging": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "Advanced_GradientBoosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            random_state=random_state,
        ),
    }


def evaluate_model_on_test(
    model_name: str,
    model: object,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, object]:
    # Computes comprehensive imbalance-aware classification metrics on holdout test set
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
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


def run_model_experimentation(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    random_state: int = 42,
) -> Dict[str, object]:
    # Evaluates Baseline vs. Random Forest vs. Gradient Boosting via Stratified 5-Fold CV and Holdout Test
    models = get_candidate_models(random_state=random_state)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }

    cv_rows = []
    test_rows = []
    fitted_models = {}

    for name, clf in models.items():
        # Apply balanced sample weights for GradientBoosting (which lacks class_weight parameter)
        fit_params = {}
        if name == "Advanced_GradientBoosting":
            sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
            fit_params = {"sample_weight": sample_weights}

        cv_res = cross_validate(
            clf,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            params=fit_params,
            n_jobs=-1,
        )

        cv_rows.append(
            {
                "Model": name,
                "CV_Accuracy": round(cv_res["test_accuracy"].mean(), 4),
                "CV_Precision": round(cv_res["test_precision"].mean(), 4),
                "CV_Recall": round(cv_res["test_recall"].mean(), 4),
                "CV_F1": round(cv_res["test_f1"].mean(), 4),
                "CV_ROC_AUC": round(cv_res["test_roc_auc"].mean(), 4),
                "CV_PR_AUC": round(cv_res["test_pr_auc"].mean(), 4),
            }
        )

        clf.fit(X_train, y_train, **fit_params)
        fitted_models[name] = clf
        test_rows.append(evaluate_model_on_test(name, clf, X_test, y_test))

    cv_df = pd.DataFrame(cv_rows).sort_values(by="CV_ROC_AUC", ascending=False).reset_index(drop=True)
    test_df = pd.DataFrame(test_rows).sort_values(by="ROC_AUC", ascending=False).reset_index(drop=True)

    # Identify best model based on validation ROC-AUC
    best_model_name = cv_df.loc[0, "Model"]
    best_model = fitted_models[best_model_name]

    # Compute performance lift relative to Baseline Logistic Regression
    base_row = test_df[test_df["Model"] == "Baseline_LogisticRegression"].iloc[0]
    lift_rows = []
    for _, row in test_df.iterrows():
        if row["Model"] == "Baseline_LogisticRegression":
            continue
        lift_rows.append(
            {
                "Comparison": f"{row['Model']} vs. Baseline",
                "ROC_AUC_Delta": round(row["ROC_AUC"] - base_row["ROC_AUC"], 4),
                "PR_AUC_Delta": round(row["PR_AUC"] - base_row["PR_AUC"], 4),
                "F1_Delta": round(row["F1_Score"] - base_row["F1_Score"], 4),
                "Recall_Delta": round(row["Recall"] - base_row["Recall"], 4),
            }
        )

    # Feature importances from tree ensembles
    importance_df = pd.DataFrame(
        {
            "Feature": X_train.columns,
            "RF_Importance": fitted_models["Advanced_RandomForest_Bagging"].feature_importances_,
            "GB_Importance": fitted_models["Advanced_GradientBoosting"].feature_importances_,
        }
    ).sort_values(by="GB_Importance", ascending=False).reset_index(drop=True)

    return {
        "cv_results": cv_df,
        "test_results": test_df,
        "lift_analysis": pd.DataFrame(lift_rows),
        "feature_importances": importance_df,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "fitted_models": fitted_models,
    }


def save_experiment_artifacts(
    exp_results: Dict[str, object],
    models_dir: Path = Path("models"),
    reports_dir: Path = Path("reports"),
) -> None:
    # Saves best advanced model, all candidate models, and comparison metrics
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(exp_results["best_model"], models_dir / "best_advanced_model.joblib")
    for name, model in exp_results["fitted_models"].items():
        joblib.dump(model, models_dir / f"{name.lower()}.joblib")

    exp_results["cv_results"].to_csv(reports_dir / "model_comparison_cv.csv", index=False)
    exp_results["test_results"].to_csv(reports_dir / "model_comparison_test.csv", index=False)
    exp_results["lift_analysis"].to_csv(reports_dir / "model_lift_analysis.csv", index=False)

    with open(reports_dir / "sprint4_experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_model": exp_results["best_model_name"],
                "cv_results": exp_results["cv_results"].to_dict(orient="records"),
                "test_results": exp_results["test_results"].to_dict(orient="records"),
                "lift_analysis": exp_results["lift_analysis"].to_dict(orient="records"),
            },
            f,
            indent=2,
        )
