from pathlib import Path
import random
import numpy as np
from src.model_optimization import (
    load_raw_train_test_splits,
    run_hyperparameter_optimization,
    save_optimization_artifacts,
)


def main():
    random.seed(42)
    np.random.seed(42)

    candidate_paths = [
        Path("data/loan_default_data.csv"),
        Path("data/loan_default_data.xlsx"),
        Path("data/raw/loan_default_data.csv"),
        Path("data/raw/loan_default_data.xlsx"),
    ]
    data_path = next((p for p in candidate_paths if p.exists()), candidate_paths[0])

    # Load raw stratified splits so preprocessing & feature selection refit inside every CV fold
    X_train, X_test, y_train, y_test = load_raw_train_test_splits(
        data_path=data_path,
        test_size=0.2,
        random_state=42,
    )
    print(f"Loaded raw stratified splits -> Train: {X_train.shape}, Test: {X_test.shape}")

    print("\nRunning leak-free Stratified 5-Fold GridSearchCV across all 3 model pipelines...")
    opt_results = run_hyperparameter_optimization(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        random_state=42,
    )

    print("\n=== 1. Stratified 5-Fold CV Tuning & Overfitting Gap Analysis ===")
    display_cols = [c for c in opt_results["cv_tuning_summary"].columns if c != "Best_Params"]
    print(opt_results["cv_tuning_summary"][display_cols].to_string(index=False))

    print("\n=== 2. Best Hyperparameters Selected per Model ===")
    for model_name, params in opt_results["best_params"].items():
        print(f" - {model_name}: {params}")

    print("\n=== 3. Holdout Test Performance (Standard Threshold = 0.50) ===")
    print(opt_results["test_default_thresh"].to_string(index=False))

    print("\n=== 4. Holdout Test Performance (OOF-Optimized F2 Threshold) ===")
    print(opt_results["test_tuned_thresh"].to_string(index=False))

    print(
        f"\nFinal Selected Model: {opt_results['best_model_name']} "
        f"(Optimal Decision Threshold = {opt_results['best_threshold']})"
    )

    save_optimization_artifacts(opt_results)
    print("Saved final end-to-end pipelines to 'models/' and tuning reports to 'reports/'.")


if __name__ == "__main__":
    main()
