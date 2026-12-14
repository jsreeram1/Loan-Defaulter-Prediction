from pathlib import Path
from src.preprocessing import load_raw_data, prepare_train_test_data


def main():
    # 1. Locate dataset (supports data/ or data/raw/)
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

    # 2. Run stratified split, feature engineering, and preprocessing
    X_train_df, X_test_df, y_train, y_test, pipeline, feature_names = prepare_train_test_data(
        df=df,
        test_size=0.2,
        random_state=42,
    )

    # 3. Validation checks
    print("\n=== Sprint 3 Preprocessing Validation ===")
    print(f"X_train processed shape: {X_train_df.shape}")
    print(f"X_test processed shape:  {X_test_df.shape}")
    print(f"Train default rate:      {y_train.mean()*100:.2f}%")
    print(f"Test default rate:       {y_test.mean()*100:.2f}%")
    print(f"Remaining nulls (Train): {X_train_df.isna().sum().sum()}")
    print(f"Remaining nulls (Test):  {X_test_df.isna().sum().sum()}")

    print("\n=== Engineered & Encoded Feature Names ===")
    for i, name in enumerate(feature_names, 1):
        print(f"{i:2d}. {name}")

    # 4. Save processed outputs for Sprint 4 modeling
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    X_train_df.assign(loan_default=y_train.values).to_csv(output_dir / "train_processed.csv", index=False)
    X_test_df.assign(loan_default=y_test.values).to_csv(output_dir / "test_processed.csv", index=False)
    print(f"\nSaved processed train and test datasets to '{output_dir}/'.")


if __name__ == "__main__":
    main()
