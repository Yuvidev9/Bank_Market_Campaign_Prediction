from pathlib import Path
import pandas as pd

TRAIN_INPUT = Path("data/processed/train.csv")
TEST_INPUT = Path("data/processed/test.csv")

X_TRAIN_PATH = Path("data/processed/X_train.csv")
X_TEST_PATH = Path("data/processed/X_test.csv")
Y_TRAIN_PATH = Path("data/processed/y_train.csv")
Y_TEST_PATH = Path("data/processed/y_test.csv")

NUMERIC_FEATURES = [
    "age",
    "balance",
    "day",
    "campaign",
    "pdays",
    "previous",
    "previously_contacted",
]

CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
RAW_INPUT_COLUMNS = [c for c in FEATURE_COLUMNS if c != "previously_contacted"]
TARGET = "y"


def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic row-level domain features without data leakage."""
    df = data.copy()
    if "previously_contacted" not in df.columns:
        df["previously_contacted"] = (pd.to_numeric(df["pdays"], errors="coerce") != -1).astype(int)
    return df


def transform_split(input_path: Path):
    data = pd.read_csv(input_path)

    missing = sorted(set(RAW_INPUT_COLUMNS + [TARGET]) - set(data.columns))
    if missing:
        raise ValueError(f"Missing columns in {input_path}: {missing}")

    data = add_engineered_features(data)

    # Imputation, scaling, and one-hot encoding remain inside the sklearn
    # Pipeline to prevent cross-validation and train/test leakage.
    X = data[FEATURE_COLUMNS].copy()
    y = data[TARGET].copy()

    return X, y


def main():
    X_train, y_train = transform_split(TRAIN_INPUT)
    X_test, y_test = transform_split(TEST_INPUT)

    X_TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)

    X_train.to_csv(X_TRAIN_PATH, index=False)
    X_test.to_csv(X_TEST_PATH, index=False)
    y_train.to_frame(name=TARGET).to_csv(Y_TRAIN_PATH, index=False)
    y_test.to_frame(name=TARGET).to_csv(Y_TEST_PATH, index=False)

    print("Feature engineering and target separation completed.")
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"Saved split files under: {X_TRAIN_PATH.parent}")


if __name__ == "__main__":
    main()
