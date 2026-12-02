from pathlib import Path
import pandas as pd

RAW_DATA_PATH = Path("data/raw/bank_marketing.csv")
TRAIN_DATA_PATH = Path("data/processed/train.csv")
TEST_DATA_PATH = Path("data/processed/test.csv")

EXPECTED_RAW_FEATURES = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "balance",
    "housing",
    "loan",
    "contact",
    "day",
    "month",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
]
EXPECTED_TARGET = "y"
VALID_CLASSES = {"no", "yes"}


def test_raw_dataset_exists_and_valid():
    """Verify raw Bank Marketing dataset exists, has expected columns and no nulls."""
    assert RAW_DATA_PATH.exists(), f"Raw dataset not found at {RAW_DATA_PATH}"
    df = pd.read_csv(RAW_DATA_PATH, sep=";")

    assert len(df) == 45211, f"Expected 45211 rows in raw Bank Marketing data, got {len(df)}"
    for col in EXPECTED_RAW_FEATURES + [EXPECTED_TARGET]:
        assert col in df.columns, f"Missing column {col} in raw data"

    assert df[EXPECTED_RAW_FEATURES].isnull().sum().sum() == 0, "Null values found in features"
    assert set(df[EXPECTED_TARGET].unique()) == VALID_CLASSES


def test_preprocessed_splits_exist_and_consistent():
    """Verify train and test sets exist, have no duplicates, and match deduplicated total."""
    assert TRAIN_DATA_PATH.exists(), f"Train set not found at {TRAIN_DATA_PATH}"
    assert TEST_DATA_PATH.exists(), f"Test set not found at {TEST_DATA_PATH}"

    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    # 45211 raw rows - 16 duplicate rows (after removing post-call duration) = 45195 rows
    total_rows = len(train_df) + len(test_df)
    assert total_rows == 45195, f"Expected 45195 deduplicated rows across splits, got {total_rows}"

    assert "duration" not in train_df.columns
    assert "duration" not in test_df.columns

    for col in EXPECTED_RAW_FEATURES + [EXPECTED_TARGET]:
        assert col in train_df.columns
        assert col in test_df.columns

    assert set(train_df[EXPECTED_TARGET].unique()) == VALID_CLASSES
    assert set(test_df[EXPECTED_TARGET].unique()) == VALID_CLASSES
