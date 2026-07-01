"""
shap_analysis.py
-----------------
Explain individual predictions, not just the model as a whole.

feature_importance.py answers "which features does the model lean on overall?"
SHAP answers the question a stakeholder actually asks about one customer:
"why did the model flag *this* person, and by how much did each feature push
the prediction up or down?" That's what makes a churn score defensible instead
of a black box.

Only run this for the model you intend to ship — SHAP on every model in the
comparison is wasted compute nobody reads.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap

import config

CHURN_CLASS = 1


def explain(model, X_test):
    """
    Build a TreeExplainer and return SHAP values for the churn class only.

    TreeExplainer on a binary classifier returns one SHAP value per class
    (shape: rows x features x 2). We only ever care about the "pushes toward
    churn" class, so we slice it down to a plain rows x features Explanation.
    """
    explainer = shap.TreeExplainer(model)
    explanation = explainer(X_test)
    if explanation.values.ndim == 3:
        explanation = explanation[..., CHURN_CLASS]
    return explanation


def plot_summary(explanation, name: str, top_n: int = 15):
    """Global beeswarm plot: every feature's spread of impact across all customers."""
    shap.plots.beeswarm(explanation, max_display=top_n, show=False)
    fig = plt.gcf()
    fig.axes[0].set_title(f"SHAP Summary — {name}")
    out = config.FIGURES_DIR / f"shap_summary_{name}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_waterfall(explanation, index: int, label: str, name: str):
    """Per-customer waterfall: how each feature pushed this one prediction."""
    shap.plots.waterfall(explanation[index], show=False)
    fig = plt.gcf()
    fig.axes[0].set_title(f"SHAP Waterfall — {name} ({label})")
    out = config.FIGURES_DIR / f"shap_waterfall_{name}_{label}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def pick_examples(proba: np.ndarray) -> dict:
    """Find one clearly high-risk and one clearly low-risk test customer to contrast."""
    high_idx = int(np.argmax(proba))
    low_idx = int(np.argmin(proba))
    return {
        "highrisk": {"index": high_idx, "probability": float(proba[high_idx])},
        "lowrisk": {"index": low_idx, "probability": float(proba[low_idx])},
    }


def analyze(model, X_test, proba: np.ndarray, name: str = "RandomForest") -> dict:
    """
    Run the full SHAP explainability pass for one model: a global summary
    plot plus waterfall plots for a high-risk and a low-risk customer.
    """
    explanation = explain(model, X_test)
    summary_path = plot_summary(explanation, name)

    examples = pick_examples(proba)
    plots = {}
    for label, info in examples.items():
        plots[label] = plot_waterfall(explanation, info["index"], label, name)

    return {
        "summary_plot": summary_path,
        "examples": examples,
        "waterfall_plots": plots,
    }
