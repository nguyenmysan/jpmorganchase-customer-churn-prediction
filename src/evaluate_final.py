
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from src.preprocess import load_data, split_data, FEATURES

ARTIFACT_DIR = Path("artifacts")
REPORT_DIR = Path("reports")


def evaluate_model(model, X, y, model_name, threshold):
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    contacts = int(tp + fp)

    # Business assumptions selected during validation
    retention_rate = 0.20
    cost_per_contact = 10
    value_per_retained_customer = 200

    expected_retained = tp * retention_rate
    campaign_cost = contacts * cost_per_contact
    expected_benefit = (
        expected_retained * value_per_retained_customer
    )
    net_value = expected_benefit - campaign_cost

    results = {
        "model": model_name,
        "dataset": "Test",
        "threshold": threshold,
        "test_rows": len(y),
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "f1": f1_score(
            y, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y, probabilities),
        "average_precision": average_precision_score(
            y, probabilities
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "contacts": contacts,
        "expected_retained": expected_retained,
        "campaign_cost": campaign_cost,
        "expected_benefit": expected_benefit,
        "estimated_net_value": net_value,
    }

    print(f"\n{model_name} - Threshold {threshold:.2f}")

    for key, value in results.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    return results


def main():
    REPORT_DIR.mkdir(exist_ok=True)

    df = load_data()
    train, validation, test = split_data(df)

    train_ids = set(train["CustomerId"])
    val_ids = set(validation["CustomerId"])
    test_ids = set(test["CustomerId"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    print("CustomerId leakage check: PASS")
    print("Training rows:", len(train))
    print("Validation rows:", len(validation))
    print("Test rows:", len(test))
    print("Test churn rate:", round(test["Exited"].mean(), 4))

    X_test = test[FEATURES]
    y_test = test["Exited"]

    logistic_model = joblib.load(
        ARTIFACT_DIR / "logistic_regression_pipeline.joblib"
    )

    random_forest_model = joblib.load(
        ARTIFACT_DIR / "random_forest_pipeline.joblib"
    )

    results = [
        evaluate_model(
            logistic_model, X_test, y_test,
            "Logistic Regression", 0.50
        ),
        evaluate_model(
            random_forest_model, X_test, y_test,
            "Random Forest", 0.50
        ),
        evaluate_model(
            random_forest_model, X_test, y_test,
            "Random Forest", 0.30
        ),
    ]

    output_path = REPORT_DIR / "final_test_metrics.csv"

    pd.DataFrame(results).to_csv(
        output_path, index=False
    )

    print(f"\nResults saved to {output_path}")
    print("FINAL TEST EVALUATION: PASS")


if __name__ == "__main__":
    main()
