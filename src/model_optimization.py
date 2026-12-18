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
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.utils.class_weight import compute_sample_weight

TARGET_COL = "loan_default"


def load_processed_splits(
    processed_dir: Path = Path("data/processed"),
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load preprocessed and feature-selected train/test datasets from Sprint 3.

    Args:
        processed_dir: Directory containing `train_selected.csv` and `test_selected.csv`.

    Returns:
        Tuple of `(X_train, X_test, y_train, y_test)` with integer binary target series.

    Raises:
        FileNotFoundError: If processed train or test CSV files are missing.
    """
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


def get_tuning_configurations(random_state: int = 42) -> Dict[str, Dict[str, object]]:
    """Define hyperparameter search spaces targeting bias-variance and overfitting control.

    Design Rationale:
        - Tuned_LogisticRegression: Sweeps regularization strength `C` and L1/L2 penalties
          to prevent underfitting while maintaining calibrated linear boundaries.
        - Tuned_RandomForest: Constrains `max_depth` and `min_samples_leaf` to curb the
          training-set overfitting observed in Sprint 4 (`CV ROC-AUC 0.8028`).
        - Tuned_GradientBoosting: Tunes shallow tree depths (`max_depth=2, 3`), shrinkage
          (`learning_rate`), and `min_samples_leaf` to improve generalization on n=800 rows.

    Args:
        random_state: Seed for reproducible estimator initialization.

    Returns:
        Dictionary mapping model labels to their base estimator and `param_grid`.
    """
    return {
        "Tuned_LogisticRegression": {
            "estimator": LogisticRegression(
                solver="liblinear",
                class_weight="balanced",
                max_iter=1000,
                random_state=random_state,
            ),
            "param_grid": {
                "C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
                "penalty": ["l1", "l2"],
            },
        },
        "Tuned_RandomForest": {
            "estimator": RandomForestClassifier(
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            ),
            "param_grid": {
                "n_estimators":[100, 200, 300],
                "max_depth":[4, 6, 8, 10],
                "min_samples_leaf":[2, 4, 6, 8],
                "max_features": ["sqrt", 0.5],
            },
        },
        "Tuned_GradientBoosting": {
            "estimator": GradientBoostingClassifier(
                random_state=random_state,
            ),
            "param_grid": {
                "n_estimators":[100, 150, 200],
                "learning_rate": [0.02, 0.03, 0.05],
                "max_depth":[2, 3],
                "min_samples_leaf":[4, 6, 8],
                "subsample": [0.8],
            },
        },
    }


def find_optimal_f2_threshold(
    estimator: object,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
    fit_params: Dict[str, object],
) -> Tuple[float, float]:
    """Identify the classification probability threshold maximizing F2-Score via OOF predictions.

    Why F2-Score Threshold Tuning:
        Default 0.50 cutoffs are suboptimal for imbalanced credit risk (~20% default rate).
        Optimizing threshold on out-of-fold (OOF) validation probabilities avoids test leakage
        while balancing Recall (catching defaulters) and Precision.

    Args:
        estimator: Fitted best estimator from GridSearchCV.
        X_train: Training feature matrix.
        y_train: Training binary target series.
        cv: StratifiedKFold splitter object.
        fit_params: Optional fitting arguments (e.g., `sample_weight` for GradientBoosting).

    Returns:
        Tuple of `(best_threshold, best_oof_f2_score)`.
    """
    oof_probs = cross_val_predict(
        estimator,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        params=fit_params,
        n_jobs=-1,
    )[:, 1]

    thresholds = np.arange(0.25, 0.76, 0.02)
    best_thresh = 0.50
    best_f2 = -1.0

    for thresh in thresholds:
        preds = (oof_probs >= thresh).astype(int)
        score = fbeta_score(y_train, preds, beta=2, zero_division=0)
        if score > best_f2:
            best_f2 = score
            best_thresh = float(round(thresh, 2))

    return best_thresh, round(float(best_f2), 4)


def evaluate_with_threshold(
    model_name: str,
    model: object,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.50,
) -> Dict[str, object]:
    """Evaluate a tuned classifier on holdout test data at a specified decision threshold.

    Args:
        model_name: Model label for reporting.
        model: Fitted classifier supporting `.predict_proba()`.
        X_test: Holdout test feature matrix.
        y_test: True binary test labels.
        threshold: Probability cutoff above which an applicant is predicted as default (`1`).

    Returns:
        Dictionary of credit-risk metrics (`ROC_AUC`, `PR_AUC`, `Recall`, `F2_Score`, `Brier_Score`,
        etc.) and confusion matrix counts (`TP, FP, TN, FN`).
    """
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    return {
        "Model": model_name,
        "Threshold": threshold,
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


def run_hyperparameter_optimization(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    random_state: int = 42,
) -> Dict[str, object]:
    """Run Stratified 5-Fold GridSearchCV across all candidate architectures and diagnose fit quality.

    Computes both `return_train_score=True` and validation CV scores to quantify overfitting
    (`Overfit_Gap = Train_ROC_AUC - Val_ROC_AUC`), tunes decision thresholds via OOF F2-Score,
    and evaluates final tuned models on the holdout test set.

    Args:
        X_train: Training feature matrix.
        X_test: Holdout test feature matrix.
        y_train: Training binary target series.
        y_test: Holdout test target series.
        random_state: Random seed for StratifiedKFold and model training.

    Returns:
        Dictionary containing:
            - `cv_tuning_summary` (pd.DataFrame): Train vs. Validation ROC-AUC, PR-AUC, Overfit Gap,
              and best hyperparameters for every tuned model.
            - `test_default_thresh` (pd.DataFrame): Holdout test metrics at standard 0.50 cutoff.
            - `test_tuned_thresh` (pd.DataFrame): Holdout test metrics at OOF-optimized F2 cutoff.
            - `best_model_name` (str): Name of winning model selected by Validation ROC-AUC.
            - `best_model` (object): Fitted best estimator instance.
            - `best_threshold` (float): Optimal OOF F2 decision threshold for the winning model.
            - `best_params` (dict): Optimal hyperparameters for all models.
            - `fitted_models` (dict): Dictionary of all best fitted estimators.
    """
    configs = get_tuning_configurations(random_state=random_state)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
    }

    tuning_rows = []
    test_default_rows = []
    test_tuned_rows = []
    fitted_models = {}
    best_params_map = {}
    best_thresholds_map = {}

    for name, cfg in configs.items():
        fit_params = {}
        if name == "Tuned_GradientBoosting":
            sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
            fit_params = {"sample_weight": sample_weights}

        grid = GridSearchCV(
            estimator=cfg["estimator"],
            param_grid=cfg["param_grid"],
            scoring=scoring,
            refit="roc_auc",
            cv=cv,
            return_train_score=True,
            n_jobs=-1,
        )
        grid.fit(X_train, y_train, **fit_params)

        best_idx = grid.best_index_
        train_auc = grid.cv_results_["mean_train_roc_auc"][best_idx]

    val_auc = grid.cv_results_["mean_test_roc_auc"][best_idx]
    val_auc_std = grid.cv_results_["std_test_roc_auc"][best_idx]
    val_pr_auc = grid.cv_results_["mean_test_pr_auc"][best_idx]
    overfit_gap = train_auc - val_auc
    best_est = grid.best_estimator_
    fitted_models[name] = best_est
    best_params_map[name] = grid.best_params_
    opt_thresh, oof_f2 = find_optimal_f2_threshold(
    best_est, X_train, y_train, cv=cv, fit_params=fit_params
    )
    best_thresholds_map[name] = opt_thresh
    tuning_rows.append(
    {
    "Model": name,
    "Train_ROC_AUC": round(float(train_auc), 4),
    "Val_ROC_AUC": round(float(val_auc), 4),
    "Val_AUC_Std": round(float(val_auc_std), 4),
    "Overfit_Gap": round(float(overfit_gap), 4),
    "Val_PR_AUC": round(float(val_pr_auc), 4),
    "OOF_Best_Thresh": opt_thresh,
    "OOF_F2": oof_f2,
    "Best_Params": json.dumps(grid.best_params_),
    }
    )
    test_default_rows.append(
    evaluate_with_threshold(name, best_est, X_test, y_test, threshold=0.50)
    )
    test_tuned_rows.append(
    evaluate_with_threshold(name, best_est, X_test, y_test, threshold=opt_thresh)
    )

    cv_summary_df = (
    pd.DataFrame(tuning_rows)
    .sort_values(by="Val_ROC_AUC", ascending=False)
    .reset_index(drop=True)
    )
    test_default_df = (
    pd.DataFrame(test_default_rows)
    .sort_values(by="ROC_AUC", ascending=False)
    .reset_index(drop=True)
    )
    test_tuned_df = (
    pd.DataFrame(test_tuned_rows)
    .sort_values(by="ROC_AUC", ascending=False)
    .reset_index(drop=True)
    )
    winner_name = cv_summary_df.loc[0, "Model"]
    winner_model = fitted_models[winner_name]
    winner_thresh = best_thresholds_map[winner_name]
    return {
    "cv_tuning_summary": cv_summary_df,
    "test_default_thresh": test_default_df,
    "test_tuned_thresh": test_tuned_df,
    "best_model_name": winner_name,
    "best_model": winner_model,
    "best_threshold": winner_thresh,
    "best_params": best_params_map,
    "fitted_models": fitted_models,
    }
def save_optimization_artifacts(
opt_results: Dict[str, object],
models_dir: Path = Path("models"),
reports_dir: Path = Path("reports"),
) -> None:
    """Persist final tuned model binaries, optimal decision threshold, and CV tuning tables.
    Args:
    opt_results: Output dictionary returned by run_hyperparameter_optimization().
    models_dir: Directory where .joblib model binaries and metadata JSON are saved.
    reports_dir: Directory where CSV and JSON tuning reports are saved.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(opt_results["best_model"], models_dir / "final_optimized_model.joblib")
    for name, model in opt_results["fitted_models"].items():
        joblib.dump(model, models_dir / f"{name.lower()}.joblib")
        with open(models_dir / "final_model_metadata.json", "w", encoding="utf-8") as f:
            json.dump(
            {
            "final_model_name": opt_results["best_model_name"],
            "optimal_decision_threshold": opt_results["best_threshold"],
            "best_hyperparameters": opt_results["best_params"],
            },
            f,
            indent=2,
            )
    opt_results["cv_tuning_summary"].to_csv(reports_dir / "sprint5_cv_tuning_summary.csv", index=False)
    opt_results["test_default_thresh"].to_csv(reports_dir / "sprint5_test_default_thresh.csv", index=False)
    opt_results["test_tuned_thresh"].to_csv(reports_dir / "sprint5_test_tuned_thresh.csv", index=False)
    
    with open(reports_dir / "sprint5_optimization_report.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "winner_model": opt_results["best_model_name"],
                "optimal_threshold": opt_results["best_threshold"],
                "cv_tuning_summary": opt_results["cv_tuning_summary"].to_dict(orient="records"),
                "test_default_thresh": opt_results["test_default_thresh"].to_dict(orient="records"),
                "test_tuned_thresh": opt_results["test_tuned_thresh"].to_dict(orient="records"),
            },
            f,
            indent=2,
        )