from pathlib import Path
from typing import Dict, Tuple
import json
import random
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
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from src.feature_engineering import build_feature_engineering_pipeline, load_raw_data

TARGET_COL = "loan_default"


def set_global_seeds(seed: int = 42) -> None:
    """Set global Python and NumPy random seeds for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


def load_raw_train_test_splits(
    data_path: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load raw dataset and perform a stratified train/test split prior to CV preprocessing."""
    df = load_raw_data(data_path)
    df_clean = df.dropna(subset=[TARGET_COL]).copy()
    X = df_clean.drop(columns=[TARGET_COL])
    y = df_clean[TARGET_COL].astype(int)

    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def get_tuning_configurations(random_state: int = 42) -> Dict[str, Dict[str, object]]:
    """Build end-to-end preprocessing + classifier pipelines and hyperparameter grids."""
    base_prep = build_feature_engineering_pipeline(
        include_engineered=True,
        use_feature_selection=True,
        selection_threshold="0.75*mean",
        random_state=random_state,
    )

    lr_pipe = Pipeline(
        steps=base_prep.steps
        + [
            (
                "classifier",
                LogisticRegression(
                    solver="liblinear",
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=random_state,
                ),
            )
        ]
    )

    rf_pipe = Pipeline(
        steps=base_prep.steps
        + [
            (
                "classifier",
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            )
        ]
    )

    gb_pipe = Pipeline(
        steps=base_prep.steps
        + [
            (
                "classifier",
                GradientBoostingClassifier(
                    random_state=random_state,
                ),
            )
        ]
    )

    return {
        "Tuned_LogisticRegression": {
            "estimator": lr_pipe,
            "param_grid": {
                "classifier__C": list((0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0)),
                "classifier__penalty": list(("l1", "l2")),
            },
        },
        "Tuned_RandomForest": {
            "estimator": rf_pipe,
            "param_grid": {
                "classifier__n_estimators": list((100, 200, 300)),
                "classifier__max_depth": list((4, 6, 8, 10)),
                "classifier__min_samples_leaf": list((2, 4, 6, 8)),
                "classifier__max_features": list(("sqrt", 0.5)),
            },
        },
        "Tuned_GradientBoosting": {
            "estimator": gb_pipe,
            "param_grid": {
                "classifier__n_estimators": list((100, 150, 200)),
                "classifier__learning_rate": list((0.02, 0.03, 0.05)),
                "classifier__max_depth": list((2, 3)),
                "classifier__min_samples_leaf": list((4, 6, 8)),
                "classifier__subsample": list((0.8,)),
            },
        },
    }


def find_optimal_f2_threshold(
    estimator: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
    fit_params: Dict[str, object],
) -> Tuple[float, float]:
    """Identify the classification threshold maximizing F2-Score via fold-safe OOF predictions."""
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
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.50,
) -> Dict[str, object]:
    """Evaluate a fitted end-to-end pipeline on holdout test data at a given decision threshold."""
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
    """Run leak-free Stratified 5-Fold GridSearchCV across all candidate model pipelines."""
    set_global_seeds(random_state)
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
            fit_params = {"classifier__sample_weight": sample_weights}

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

    # Sanity check: verify all configured models were evaluated and recorded
    assert len(tuning_rows) == len(configs), (
        f"Expected {len(configs)} tuned models, but recorded {len(tuning_rows)}."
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
    """Persist final tuned end-to-end pipelines, metadata JSON, and CV tuning reports."""
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    # Save winning model and each individual tuned model pipeline
    joblib.dump(opt_results["best_model"], models_dir / "final_optimized_model.joblib")
    for name, model in opt_results["fitted_models"].items():
        joblib.dump(model, models_dir / f"{name.lower()}.joblib")
    # Write shared project metadata once outside the loop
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
