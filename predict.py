"""Reusable prediction helper and simple command-line example."""
import joblib
import pandas as pd
from src.data_loader import PROJECT_ROOT

MODEL_PATH = PROJECT_ROOT / "models" / "fraud_detection_pipeline.joblib"

def predict_transactions(transactions: pd.DataFrame) -> pd.DataFrame:
    """Return fraud probabilities and labels for rows with the model's features."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run `python -m src.train` first.")

    artifact = joblib.load(MODEL_PATH)
    expected = artifact["feature_names"]
    missing = set(expected) - set(transactions.columns)
    if missing:
        raise ValueError(f"Input is missing model features: {sorted(missing)}")

    X = transactions[expected].copy()
    probabilities = artifact["pipeline"].predict_proba(X)[:, 1]
    threshold = artifact["threshold"]

    result = transactions.copy()
    result["fraud_probability"] = probabilities
    result["prediction"] = (probabilities >= threshold).astype(int)
    result["prediction_label"] = result["prediction"].map({
        0: "Likely legitimate", 1: "Potential fraud"
    })
    return result

if __name__ == "__main__":
    print("Import predict_transactions from src.predict to score a prepared DataFrame.")
    print("Input must contain Time, Amount and V1...V28, matching the training dataset.")
