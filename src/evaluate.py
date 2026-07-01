"""
evaluate.py
-----------
Score the models and save diagnostic plots.

We report accuracy AND the metrics that actually matter for an imbalanced
problem: precision, recall, F1, and ROC-AUC. For churn, recall on the churn
class is usually the business priority — missing a churner is expensive.
"""
import matplotlib

matplotlib.use("Agg")  # no display needed; we save figures to disk
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

import config


def score(y_true, proba, threshold: float = 0.5) -> dict:
    """Compute the standard classification metrics at a given threshold."""
    preds = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, preds),
        "precision": precision_score(y_true, preds, zero_division=0),
        "recall": recall_score(y_true, preds, zero_division=0),
        "f1": f1_score(y_true, preds, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
    }


def plot_confusion(y_true, proba, name: str, threshold: float = 0.5):
    preds = (proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {name}")
    fig.tight_layout()
    out = config.FIGURES_DIR / f"confusion_{name}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_roc(results: dict, y_true):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_true, res["proba"])
        auc = roc_auc_score(y_true, res["proba"])
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend(loc="lower right")
    fig.tight_layout()
    out = config.FIGURES_DIR / "roc_curves.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def evaluate_all(results: dict, y_test) -> dict:
    """Score every model and write its confusion matrix + a shared ROC plot."""
    metrics = {}
    for name, res in results.items():
        metrics[name] = score(y_test, res["proba"])
        plot_confusion(y_test, res["proba"], name)
    plot_roc(results, y_test)
    return metrics
