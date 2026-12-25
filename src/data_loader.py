"""Load and validate the credit-card fraud dataset."""
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"

def load_data(path=DEFAULT_DATA_PATH):
    """Load CSV data and perform basic schema checks."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download creditcard.csv from "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
            "and place it in data/raw/creditcard.csv"
        )

    df = pd.read_csv(path)
    required = {"Time", "Amount", "Class"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if "Class" not in df.columns:
        raise ValueError("The target column 'Class' is required.")
    if not set(df["Class"].dropna().unique()).issubset({0, 1}):
        raise ValueError("Class must contain only 0 (legitimate) and 1 (fraud).")
    if df["Class"].isna().any():
        raise ValueError("Target column 'Class' contains missing values.")
    return df
