from pathlib import Path
from src.feature_engineering import (
    load_raw_data,
    run_feature_engineering_workflow,
    save_artifacts as save_fe_artifacts,
)
from src.advanced_models import (
    load_processed_splits,
    run_model_experimentation,
    save_experiment_artifacts,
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

    # 2. Load processed datasets
    X_train, X_test, y_train, y_test = load_processed_splits(processed_dir)
    print(f"Loaded processed splits -> Train: {X_train.shape}, Test: {X_test.shape}")

    # 3. Run Sprint 4 Issue 2 Model Experimentation (Baseline vs. Bagging vs. Boosting)
    results = run_model_experimentation(X_train, X_test, y_train, y_test, random_state=42)

    print("\n=== 1. Stratified 5-Fold Cross-Validation Comparison (Train) ===")
    print(results["cv_results"].to_string(index=False))

    print("\n=== 2. Holdout Test Set Performance Comparison ===")
    print(results["test_results"].to_string(index=False))

    print("\n=== 3. Performance Lift vs. Baseline Logistic Regression ===")
    print(results["lift_analysis"].to_string(index=False))

    print("\n=== 4. Tree Ensemble Feature Importances ===")
    print(results["feature_importances"].round(4).to_string(index=False))

    print(f"\nWinning Model Selected (by CV ROC-AUC): {results['best_model_name']}")

    # 4. Save experiment models and comparison reports
    save_experiment_artifacts(results)
    print("Saved models to 'models/' and comparison reports to 'reports/'.")


if __name__ == "__main__":
    main()
