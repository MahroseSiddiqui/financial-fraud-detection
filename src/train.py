"""Train candidate models, choose a threshold on validation data, save artifacts."""
from pathlib import Path
import json
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, fbeta_score
from src.data_loader import load_data, PROJECT_ROOT
from src.preprocessing import split_data, make_pipeline

MODEL_DIR = PROJECT_ROOT / "models"
METRIC_DIR = PROJECT_ROOT / "reports" / "metrics"

def best_f2_threshold(y_true, probabilities):
    """Choose a decision threshold using validation F2 (recall weighted)."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5, 0.0
    # precision and recall have one extra terminal value relative to thresholds.
    f2 = (5 * precision[:-1] * recall[:-1]) / (
        4 * precision[:-1] + recall[:-1] + 1e-12
    )
    index = int(np.nanargmax(f2))
    return float(thresholds[index]), float(f2[index])

def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    X_train, X_valid, X_test, y_train, y_valid, y_test = split_data(df)
    print(f"Train: {X_train.shape}, validation: {X_valid.shape}, test: {X_test.shape}")
    print("Fraud rate in full dataset:", round(float(df["Class"].mean()), 6))

    candidates = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=2000, solver="liblinear",
            random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=250, class_weight="balanced_subsample",
            min_samples_leaf=2, n_jobs=-1, random_state=42
        ),
    }

    results = {}
    fitted = {}
    for name, estimator in candidates.items():
        pipeline = make_pipeline(estimator, list(X_train.columns))
        print(f"\nTraining {name}...")
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_valid)[:, 1]
        ap = average_precision_score(y_valid, probabilities)
        threshold, f2 = best_f2_threshold(y_valid, probabilities)
        results[name] = {
            "validation_average_precision": float(ap),
            "validation_best_f2": float(f2),
            "validation_threshold": float(threshold),
        }
        fitted[name] = pipeline
        print(f"Validation average precision: {ap:.4f}")
        print(f"Validation F2: {f2:.4f}; threshold: {threshold:.6f}")

    # Select on validation average precision, never on the held-out test set.
    best_name = max(results, key=lambda key: results[key]["validation_average_precision"])
    best_pipeline = fitted[best_name]
    chosen_threshold = results[best_name]["validation_threshold"]

    artifact = {
        "pipeline": best_pipeline,
        "threshold": chosen_threshold,
        "model_name": best_name,
        "feature_names": list(X_train.columns),
    }
    joblib.dump(artifact, MODEL_DIR / "fraud_detection_pipeline.joblib")

    summary = {
        "selected_model": best_name,
        "selected_threshold": chosen_threshold,
        "validation_results": results,
        "note": "Threshold and model selected using validation data. Test data remains untouched for final evaluation.",
    }
    with open(METRIC_DIR / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save test partition for the separate evaluation step (kept out of Git).
    test = X_test.copy()
    test["Class"] = y_test
    test.to_csv(PROJECT_ROOT / "data" / "processed" / "test_data.csv", index=False)

    print(f"\nSelected model: {best_name}")
    print("Saved model to models/fraud_detection_pipeline.joblib")
    print("Next run: python -m src.evaluate")

if __name__ == "__main__":
    main()
