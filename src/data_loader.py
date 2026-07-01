"""
data_loader.py
--------------
Load the raw Telco CSV and handle the dataset's well-known data-quality issues.

Two quirks worth knowing about this dataset:
  1. `TotalCharges` is read as text because 11 rows contain a blank string
     (these are brand-new customers with tenure = 0).
  2. `SeniorCitizen` is already 0/1 instead of Yes/No like the other flags.
"""
import pandas as pd

import config


def load_raw() -> pd.DataFrame:
    """Read the raw CSV exactly as shipped."""
    return pd.read_csv(config.RAW_DATA)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy: fix TotalCharges, drop the ID, encode the target."""
    df = df.copy()

    # 1. TotalCharges -> numeric. Blank strings become NaN.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # The 11 NaNs are tenure==0 customers who haven't been billed yet.
    # A sensible fill is 0 (they've paid nothing so far).
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # 2. Standardise SeniorCitizen to match the other Yes/No flags' meaning.
    #    (We keep it numeric 0/1 — it is already model-ready.)

    # 3. Target -> binary 0/1 (1 == churned).
    df[config.TARGET] = (df[config.TARGET] == "Yes").astype(int)

    # 4. Drop the customer ID — it carries no predictive signal.
    if config.ID_COL in df.columns:
        df = df.drop(columns=[config.ID_COL])

    return df


def load_clean() -> pd.DataFrame:
    """Convenience: load + clean in one call."""
    return clean(load_raw())


if __name__ == "__main__":
    data = load_clean()
    print("Cleaned shape:", data.shape)
    print("Churn rate: {:.1%}".format(data[config.TARGET].mean()))
    print("Missing values remaining:", int(data.isna().sum().sum()))
