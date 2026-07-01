"""
feature_engineering.py
----------------------
Create new features that give the models more signal than the raw columns.

The goal of feature engineering here is to encode *domain knowledge* about why
telecom customers leave — long contracts lock people in, new customers are
flighty, customers paying a lot for few services feel poor value, etc.
"""
import numpy as np
import pandas as pd

# The nine add-on services. Counting how many a customer has is a strong
# loyalty signal: more services = more switching friction = less churn.
SERVICE_COLS = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]

# Exposed as constants (not just inlined in add_features) so anything that
# needs to reproduce this exact bucketing -- e.g. the dashboard's inference
# path in persist.py -- can import it instead of redefining it and risking drift.
TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-1yr", "1-2yr", "2-4yr", "4-6yr"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with engineered features appended."""
    df = df.copy()

    # 1. tenure in years + a "new customer" flag (first 12 months are riskiest).
    df["tenure_years"] = df["tenure"] / 12.0
    df["is_new_customer"] = (df["tenure"] <= 12).astype(int)

    # 2. Tenure buckets — churn risk is very non-linear across the customer life.
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=TENURE_BINS,
        labels=TENURE_LABELS,
    ).astype(str)

    # 3. Count of paid add-on services held.
    has_service = pd.DataFrame(index=df.index)
    for col in SERVICE_COLS:
        has_service[col] = df[col].isin(["Yes"]).astype(int)
    df["num_services"] = has_service.sum(axis=1)

    # 4. Average spend per month of tenure — proxy for perceived value/stability.
    df["charges_per_tenure"] = df["TotalCharges"] / (df["tenure"] + 1)

    # 5. Ratio of monthly charge to services held — "am I paying a lot for little?"
    df["charge_per_service"] = df["MonthlyCharges"] / (df["num_services"] + 1)

    # 6. Month-to-month contract is the single biggest churn driver — flag it.
    df["is_month_to_month"] = (df["Contract"] == "Month-to-month").astype(int)

    # 7. Electronic check is empirically the highest-churn payment method.
    df["auto_payment"] = (~df["PaymentMethod"].str.contains("automatic", case=False)).astype(int)

    return df


if __name__ == "__main__":
    import config
    from data_loader import load_clean

    data = add_features(load_clean())
    new_cols = [
        "tenure_years", "is_new_customer", "tenure_group", "num_services",
        "charges_per_tenure", "charge_per_service", "is_month_to_month", "auto_payment",
    ]
    print("Engineered features preview:")
    print(data[new_cols].head())
