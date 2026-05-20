"""
visualization.py
----------------
Produces all required plots:
  1. Confusion Matrices      (one per model)
  2. ROC Curves              (all models on one chart)
  3. Feature Importances     (Random Forest)
  4. Model Comparison Bar    (Accuracy / F1 / AUC)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import roc_curve

# ---------- Style -------------------------------------------------------
PALETTE = {
    "Logistic Regression": "#4C72B0",
    "Decision Tree":       "#DD8452",
    "Random Forest":       "#55A868",
}
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
})


# -----------------------------------------------------------------------
# 1. Confusion Matrices
# -----------------------------------------------------------------------
def plot_confusion_matrices(trained_models, results, y_test, save_dir="outputs"):
    n = len(trained_models)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (name, metrics) in zip(axes, results.items()):
        cm = metrics["conf_matrix"]
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(f"{name}\nAccuracy: {metrics['accuracy']:.3f}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.set_ylabel("True Label", fontsize=10)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Malignant", "Benign"]); ax.set_yticklabels(["Malignant", "Benign"])
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        fontsize=14, fontweight="bold", color=color)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle("Confusion Matrices – All Models", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(save_dir, "confusion_matrices.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# -----------------------------------------------------------------------
# 2. ROC Curves
# -----------------------------------------------------------------------
def plot_roc_curves(trained_models, results, y_test, save_dir="outputs"):
    fig, ax = plt.subplots(figsize=(7, 6))

    for name, metrics in results.items():
        fpr, tpr, _ = roc_curve(y_test, metrics["y_prob"])
        ax.plot(fpr, tpr, lw=2.5, color=PALETTE[name],
                label=f"{name}  (AUC = {metrics['roc_auc']:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Classifier (AUC = 0.500)")
    ax.fill_between([0, 1], [0, 1], alpha=0.04, color="gray")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves – All Models", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim([-0.01, 1.01]); ax.set_ylim([-0.01, 1.01])

    plt.tight_layout()
    path = os.path.join(save_dir, "roc_curves.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# -----------------------------------------------------------------------
# 3. Feature Importances (Random Forest)
# -----------------------------------------------------------------------
def plot_feature_importances(trained_models, feature_names, top_n=15, save_dir="outputs"):
    rf = trained_models.get("Random Forest")
    if rf is None or not hasattr(rf, "feature_importances_"):
        return

    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    names = [feature_names[i] for i in indices]
    values = importances[indices]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(names[::-1], values[::-1], color="#55A868", edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, values[::-1]):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8.5)
    ax.set_xlabel("Importance Score", fontsize=11)
    ax.set_title(f"Top {top_n} Feature Importances – Random Forest",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(save_dir, "feature_importances.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# -----------------------------------------------------------------------
# 4. Model Comparison Bar Chart
# -----------------------------------------------------------------------
def plot_model_comparison(results, save_dir="outputs"):
    metrics_to_plot = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC AUC"]
    model_names = list(results.keys())

    x = np.arange(len(labels))
    width = 0.22
    offsets = np.linspace(-(len(model_names) - 1) / 2, (len(model_names) - 1) / 2, len(model_names)) * width

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, name in enumerate(model_names):
        vals = [results[name][m] for m in metrics_to_plot]
        bars = ax.bar(x + offsets[i], vals, width * 0.9,
                      label=name, color=PALETTE[name], edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=45)

    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.13)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Model Performance Comparison", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    plt.tight_layout()
    path = os.path.join(save_dir, "model_comparison.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# -----------------------------------------------------------------------
# Master function
# -----------------------------------------------------------------------
def plot_all(trained_models, results, X_test, y_test, feature_names, save_dir="outputs"):
    os.makedirs(save_dir, exist_ok=True)
    plot_confusion_matrices(trained_models, results, y_test, save_dir)
    plot_roc_curves(trained_models, results, y_test, save_dir)
    plot_feature_importances(trained_models, feature_names, save_dir=save_dir)
    plot_model_comparison(results, save_dir)


if __name__ == "__main__":
    from data_preprocessing import load_and_preprocess
    from model_training import train_all_models
    from model_evaluation import evaluate_models
    X_train, X_test, y_train, y_test, features = load_and_preprocess()
    models = train_all_models(X_train, y_train)
    results = evaluate_models(models, X_test, y_test)
    plot_all(models, results, X_test, y_test, features)