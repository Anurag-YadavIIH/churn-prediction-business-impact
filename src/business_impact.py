"""
business_impact.py
------------------
The "advanced twist": translate predictions into dollars.

A churn model is only useful if it makes (or saves) money. The logic:

  - You run a retention campaign: every customer the model flags as high-risk
    gets an offer that costs `retention_offer_cost`.
  - Of the truly at-risk customers you reach, a fraction `retention_success_rate`
    are actually saved — keeping `CLV` of revenue you'd otherwise have lost.
  - Customers flagged by mistake (false positives) just burn the offer cost.
  - Customers the model misses (false negatives) churn and you lose their CLV.

Net campaign value vs. doing nothing:

    value = (customers actually saved x their CLV)
            - (offers sent x offer cost)

Because the threshold controls how many people you contact, we sweep it and
pick the threshold that MAXIMISES net value — which is rarely the default 0.5.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config


def customer_clv(X_test) -> np.ndarray:
    """
    Approximate each test customer's value at risk as
    MonthlyCharges * horizon. MonthlyCharges survives one-hot encoding unchanged.
    """
    horizon = config.BUSINESS["clv_horizon_months"]
    return X_test["MonthlyCharges"].to_numpy() * horizon


def campaign_value(y_true, proba, clv, threshold: float) -> dict:
    """Net value of a retention campaign run at a given probability threshold."""
    offer_cost = config.BUSINESS["retention_offer_cost"]
    success = config.BUSINESS["retention_success_rate"]

    y_true = np.asarray(y_true)
    flagged = proba >= threshold  # customers we send an offer to

    # Offers go to everyone flagged (true + false positives).
    n_offers = int(flagged.sum())
    offer_spend = n_offers * offer_cost

    # We can only actually save customers who (a) were going to churn AND
    # (b) we flagged AND (c) the offer works.
    truly_at_risk_and_flagged = flagged & (y_true == 1)
    revenue_saved = success * clv[truly_at_risk_and_flagged].sum()

    net_value = revenue_saved - offer_spend
    return {
        "threshold": threshold,
        "offers_sent": n_offers,
        "offer_spend": offer_spend,
        "revenue_saved": revenue_saved,
        "net_value": net_value,
    }


def baseline_do_nothing(y_true, clv) -> float:
    """Revenue lost if you run no campaign at all (every churner walks)."""
    y_true = np.asarray(y_true)
    return -clv[y_true == 1].sum()  # negative: pure loss


def optimize_threshold(y_true, proba, clv, steps: int = 101) -> pd.DataFrame:
    """Sweep thresholds 0..1 and tabulate the net value of each."""
    rows = [campaign_value(y_true, proba, clv, t)
            for t in np.linspace(0, 1, steps)]
    return pd.DataFrame(rows)


def plot_value_curve(sweep: pd.DataFrame, name: str, best_t: float):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(sweep["threshold"], sweep["net_value"], color="#238b45")
    ax.axvline(best_t, color="red", ls="--", alpha=0.7, label=f"Best @ {best_t:.2f}")
    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Net campaign value ($)")
    ax.set_title(f"Business Value vs. Threshold — {name}")
    ax.legend()
    fig.tight_layout()
    out = config.FIGURES_DIR / f"business_value_{name}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def expected_offer_value(proba: float, clv: float) -> dict:
    """
    Expected-value test for ONE customer of unknown true outcome: before we
    ever find out whether they'd actually have churned, is sending the offer
    worth it? campaign_value() backtests against known labels on a whole test
    set; this applies the same offer-cost-vs-CLV economics to a single live
    prediction, weighting the payoff by the model's churn probability.
    """
    offer_cost = config.BUSINESS["retention_offer_cost"]
    success = config.BUSINESS["retention_success_rate"]

    expected_revenue_saved = proba * success * clv
    expected_net_value = expected_revenue_saved - offer_cost
    return {
        "churn_probability": proba,
        "clv": clv,
        "expected_revenue_saved": expected_revenue_saved,
        "offer_cost": offer_cost,
        "expected_net_value": expected_net_value,
        "worth_it": expected_net_value > 0,
    }


def analyze(results: dict, y_test, X_test) -> dict:
    """Run the full business analysis for every model."""
    clv = customer_clv(X_test)
    do_nothing = baseline_do_nothing(y_test, clv)

    summary = {}
    for name, res in results.items():
        sweep = optimize_threshold(y_test, res["proba"], clv)
        best = sweep.loc[sweep["net_value"].idxmax()]
        plot_value_curve(sweep, name, best["threshold"])

        # Value at the naive 0.5 threshold, for comparison.
        at_default = campaign_value(y_test, res["proba"], clv, 0.5)

        summary[name] = {
            "best_threshold": float(best["threshold"]),
            "best_net_value": float(best["net_value"]),
            "offers_at_best": int(best["offers_sent"]),
            "net_value_at_0.5": float(at_default["net_value"]),
            "loss_if_no_campaign": float(do_nothing),
        }
    return summary
