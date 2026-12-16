from pathlib import Path
from src.feature_engineering import (
    load_raw_data,
    run_feature_engineering_workflow,
    save_artifacts as save_fe_artifacts,
)
from src.models import (
    load_processed_splits,
    run_baseline_benchmark,
    save_baseline_artifacts,
)


def main():
    processed_dir = Path("data/processed")

    # 1. Generate processed datasets automatically if not already saved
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

    # 2. Load train/test splits
    X_train, X_test, y_train, y_test = load_processed_splits(processed_dir)
    print(f"Loaded processed splits -> Train: {X_train.shape}, Test: {X_test.shape}")

    # 3. Run Sprint 4 Baseline Model Benchmark
    results = run_baseline_benchmark(X_train, X_test, y_train, y_test, random_state=42)

    print("\n=== 1. Baseline 5-Fold Stratified Cross-Validation Results (Train) ===")
    print(results["cv_results"].to_string(index=False))

    print("\n=== 2. Baseline Holdout Evaluation Results (Test) ===")
    print(results["test_results"].to_string(index=False))

    print("\n=== 3. Logistic Regression (Balanced) Feature Coefficients ===")
    print(results["coefficients"].round(4).to_string(index=False))

    # 4. Save baseline model and benchmark tables
    save_baseline_artifacts(results)
    print("\nSaved baseline model to 'models/' and benchmark reports to 'reports/'.")


if __name__ == "__main__":
    main()
