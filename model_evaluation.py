"""
model_evaluation.py
--------------------
Evaluates each trained model and computes:
  - Accuracy, Precision, Recall, F1-Score
  - Confusion Matrix
  - ROC AUC Score
  - Classification Report
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)


def evaluate_model(model, X_test, y_test):
    """Return a dict of evaluation metrics for a single model."""
    y_pred = model.predict(X_test)

    # Probability scores for ROC (use predict_proba if available)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = model.decision_function(X_test)

    return {
        "y_pred": y_pred,
        "y_prob": y_prob,
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall":    recall_score(y_test, y_pred, zero_division=0),
        "f1":        f1_score(y_test, y_pred, zero_division=0),
        "roc_auc":   roc_auc_score(y_test, y_prob),
        "conf_matrix": confusion_matrix(y_test, y_pred),
        "class_report": classification_report(
            y_test, y_pred, target_names=["Malignant", "Benign"]
        ),
    }


def evaluate_models(trained_models, X_test, y_test):
    """Evaluate all models and return results dict."""
    results = {}
    for name, model in trained_models.items():
        results[name] = evaluate_model(model, X_test, y_test)
    return results


def print_summary(results):
    """Pretty-print a comparison table."""
    header = f"{'Model':<22} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'ROC AUC':>9}"
    print(f"\n  {header}")
    print("  " + "-" * len(header))
    for name, m in results.items():
        print(
            f"  {name:<22} {m['accuracy']:>9.4f} {m['precision']:>10.4f} "
            f"{m['recall']:>8.4f} {m['f1']:>8.4f} {m['roc_auc']:>9.4f}"
        )
    print()

    # Detailed report for best model by F1
    best = max(results, key=lambda n: results[n]["f1"])
    print(f"  ── Detailed Report: {best} (best F1) ──")
    print(results[best]["class_report"])


if __name__ == "__main__":
    from data_preprocessing import load_and_preprocess
    from model_training import train_all_models
    X_train, X_test, y_train, y_test, _ = load_and_preprocess()
    models = train_all_models(X_train, y_train)
    results = evaluate_models(models, X_test, y_test)
    print_summary(results)