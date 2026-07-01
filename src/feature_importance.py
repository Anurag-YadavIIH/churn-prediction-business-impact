"""
feature_importance.py
---------------------
Which signals drive churn? This is what turns a model into an explanation a
stakeholder can act on. We use each tree model's built-in importance and save
a ranked bar chart for the top features.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config


def importance_table(model, feature_names) -> pd.DataFrame:
    """Return features ranked by the model's importance score."""
    imp = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    return imp


def plot_importance(model, feature_names, name: str, top_n: int = 15):
    imp = importance_table(model, feature_names).head(top_n)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp["feature"][::-1], imp["importance"][::-1], color="#2c7fb8")
    ax.set_title(f"Top {top_n} Features — {name}")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    out = config.FIGURES_DIR / f"importance_{name}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return imp, out


def analyze(results: dict, feature_names) -> dict:
    tables = {}
    for name, res in results.items():
        imp, _ = plot_importance(res["model"], feature_names, name)
        tables[name] = imp
    return tables
