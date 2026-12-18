from pathlib import Path
from src.feature_engineering import (
    load_raw_data,
    run_feature_engineering_workflow,
    save_artifacts as save_fe_artifacts,
)
from src.model_optimization import (
    load_processed_splits,
    run_hyperparameter_optimization,
    save_optimization_artifacts,
)


def main():
    processed_dir = Path("data/processed")

    # 1. Ensure processed splits exist
    if not (processed_dir / "train_selected.csv").exists():
        candidate_paths = [
            Path("data/loan_default_data.csv"),
            Path("data/loan_default_data.xlsx"),
            Path("data/raw/loan_default_data.csv"),
            Path("data/raw/loan_default_data.xlsx"),
        ]
        data_path = next((p for p in candidate_paths if p.exists()), candidate_paths[0])
        df = load_raw_data(data_path)
        fe_results = run_feature_engineering_workflow(df=df, test_size=0.2, random_state=42)
        save_fe_artifacts(fe_results, data_out_dir=processed_dir)

    # 2. Load processed train/test splits
    X_train, X_test, y_train, y_test = load_processed_splits(processed_dir)
    print(f"Loaded processed splits -> Train: {X_train.shape}, Test: {X_test.shape}")

    # 3. Run Sprint 5 Stratified 5-Fold Hyperparameter Tuning & Overfitting Diagnosis
    print("\nRunning Stratified 5-Fold GridSearchCV across Logistic Regression, Random Forest, and Gradient Boosting...")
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

    # 4. Save final optimized model and reports
    save_optimization_artifacts(opt_results)
    print("Saved final optimized model to 'models/' and tuning reports to 'reports/'.")


if __name__ == "__main__":
    main()