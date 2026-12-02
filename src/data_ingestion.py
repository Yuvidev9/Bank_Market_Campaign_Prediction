from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/bank_marketing.csv")
OUTPUT_PATH = Path("data/ingested/bank_marketing.csv")

REQUIRED_COLUMNS = [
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
    "y",
]


def main():
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_PATH}. Put the Bank Marketing CSV at this location."
        )

    data = pd.read_csv(RAW_PATH, sep=";")

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Keep only pre-call model-relevant columns. The raw CSV includes
    # 'duration' (last contact duration in seconds), which is only known after
    # a call ends and would introduce target leakage if kept.
    data = data[REQUIRED_COLUMNS].copy()

    if data.empty:
        raise ValueError("The input dataset is empty.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_PATH, index=False)

    print(f"Data ingestion completed: {data.shape[0]} rows, {data.shape[1]} columns")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
