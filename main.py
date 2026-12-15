from pathlib import Path
from src.feature_engineering import (
    load_raw_data,
    run_feature_engineering_workflow,
    save_artifacts,
)


def main():
    candidate_paths = [
        Path("data/loan_default_data.csv"),
        Path("data/loan_default_data.xlsx"),
        Path("data/raw/loan_default_data.csv"),
        Path("data/raw/loan_default_data.xlsx"),
    ]
    data_path = next((p for p in candidate_paths if p.exists()), candidate_paths[0])

    print(f"Loading raw dataset from: {data_path}")
    df = load_raw_data(data_path)
    print(f"Raw shape: {df.shape}")

    # Run end-to-end feature engineering, selection, and validation
    results = run_feature_engineering_workflow(df=df, test_size=0.2, random_state=42)

    print("\n=== 1. Feature Importance Ranking (All Engineered + Encoded Features) ===")
    print(results["rankings"].to_string(index=False))

    print("\n=== 2. Selected Features Retained by Pipeline ===")
    selected = results["selected_features"]
    print(f"Retained {len(selected)} / {len(results['rankings'])} features:")
    for i, col in enumerate(selected, 1):
        print(f" {i:2d}. {col}")

    print("\n=== 3. Baseline vs. Engineered Feature Validation (5-Fold Stratified CV) ===")
    print(results["validation"].to_string(index=False))

    print("\n=== 4. Processed Output Checks ===")
    print(f"X_train selected shape:  {results['X_train'].shape}")
    print(f"X_test selected shape:   {results['X_test'].shape}")
    print(f"Remaining nulls (Train): {results['X_train'].isna().sum().sum()}")
    print(f"Remaining nulls (Test):  {results['X_test'].isna().sum().sum()}")

    # Save processed datasets and fitted pipeline artifacts
    save_artifacts(results)
    print("\nSaved processed datasets to 'data/processed/' and fitted pipeline to 'models/'.")


if __name__ == "__main__":
    main()
