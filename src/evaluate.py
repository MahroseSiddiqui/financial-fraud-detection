"""Evaluate the selected model once on the held-out test set."""
from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import (
    classification_report, confusion_matrix, average_precision_score,
    roc_auc_score, precision_score, recall_score, f1_score
)
from src.data_loader import PROJECT_ROOT

def main():
    model_path = PROJECT_ROOT / "models" / "fraud_detection_pipeline.joblib"
    test_path = PROJECT_ROOT / "data" / "processed" / "test_data.csv"
    metric_dir = PROJECT_ROOT / "reports" / "metrics"
    figure_dir = PROJECT_ROOT / "reports" / "figures"
    metric_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists() or not test_path.exists():
        raise FileNotFoundError("Run `python -m src.train` before evaluation.")

    artifact = joblib.load(model_path)
    pipeline = artifact["pipeline"]
    threshold = artifact["threshold"]
    model_name = artifact["model_name"]

    test = pd.read_csv(test_path)
    y_test = test.pop("Class").astype(int)
    X_test = test[artifact["feature_names"]]

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "model": model_name,
        "decision_threshold": float(threshold),
        "average_precision_pr_auc": float(average_precision_score(y_test, probabilities)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test, predictions, target_names=["legitimate", "fraud"],
            output_dict=True, zero_division=0
        ),
    }

    print("\nTEST SET RESULTS")
    print(json.dumps({k: v for k, v in metrics.items()
                      if k != "classification_report"}, indent=2))
    print("\nClassification report:")
    print(classification_report(y_test, predictions,
                                target_names=["legitimate", "fraud"],
                                zero_division=0))

    with open(metric_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    cm = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Legitimate", "Fraud"],
                yticklabels=["Legitimate", "Fraud"])
    plt.xlabel("Predicted label")
    plt.ylabel("Actual label")
    plt.title("Confusion Matrix — Held-out Test Set")
    plt.tight_layout()
    plt.savefig(figure_dir / "confusion_matrix.png", dpi=160)
    plt.close()
    print("\nMetrics saved in reports/metrics/test_metrics.json")

if __name__ == "__main__":
    main()
