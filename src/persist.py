"""
persist.py
----------
Bridge between the training pipeline and the Streamlit dashboard: save what
app.py needs to score a customer WITHOUT retraining, and own the inference-time
feature path so the dashboard can never silently drift from the schema
run_pipeline.py trained on.

Two artifacts land in artifacts/:
  - model.joblib    the fitted RandomForestClassifier
  - metadata.joblib  feature_names (exact post-encoding column order) plus
                      categorical_options / numeric_ranges, pulled straight
                      from training data so the dashboard's widgets can never
                      offer a value the model never saw.

The subtle bug this module exists to prevent: pd.get_dummies on a SINGLE row
only creates a dummy column for whichever category that row happens to have,
and with drop_first=True a single-row frame can produce ZERO dummy columns for
a column entirely (the lone category present gets treated as "the first" and
dropped). Naively reindexing the result onto feature_names then silently
zeroes out a category that should have been 1 -- e.g. a "Two year" contract
gets encoded identically to "Month-to-month". prepare_features() avoids this
by giving every raw categorical column the FULL set of categories seen during
training (as an explicit pd.Categorical dtype) before encoding, so
get_dummies always emits the same dummy columns no matter how many rows -- or
which category -- are actually present.
"""
import joblib
import pandas as pd

import config
from feature_engineering import add_features, TENURE_LABELS
from preprocess import encode

ARTIFACTS_DIR = config.ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.joblib"

# The true string categoricals encode() one-hot encodes. SeniorCitizen is
# deliberately excluded: it's already numeric 0/1 (see data_loader.py) and
# encode() leaves numeric columns untouched -- forcing it to a categorical
# dtype here would make it get one-hot encoded too and break alignment.
CATEGORICAL_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def build_metadata(raw_df: pd.DataFrame, feature_names: list) -> dict:
    """
    Reference data for the dashboard: per-column category options (sidebar
    dropdowns) and numeric ranges (sliders), read straight from the cleaned
    training data -- never hardcoded in app.py.
    """
    categorical_options = {
        col: sorted(raw_df[col].dropna().unique().tolist()) for col in CATEGORICAL_COLS
    }
    numeric_ranges = {
        col: {
            "min": float(raw_df[col].min()),
            "max": float(raw_df[col].max()),
            "median": float(raw_df[col].median()),
        }
        for col in NUMERIC_COLS
    }
    return {
        "feature_names": feature_names,
        "categorical_options": categorical_options,
        "numeric_ranges": numeric_ranges,
    }


def save_artifacts(model, feature_names: list, raw_df: pd.DataFrame) -> None:
    """Persist everything app.py needs: the fitted model plus its metadata."""
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(build_metadata(raw_df, feature_names), METADATA_PATH)


def load_artifacts() -> dict:
    """Load everything app.py needs straight from disk -- no retraining."""
    return {
        "model": joblib.load(MODEL_PATH),
        "metadata": joblib.load(METADATA_PATH),
    }


def prepare_features(raw_row: dict, metadata: dict) -> pd.DataFrame:
    """
    Turn one raw customer (sidebar input) into model-ready columns using the
    exact same feature-engineering + encoding path training used.

    See the module docstring for why every categorical column is forced to an
    explicit pd.Categorical dtype before encoding: it's what keeps a single
    customer's columns aligned with the training-time feature set.
    """
    df = pd.DataFrame([raw_row])
    for col, categories in metadata["categorical_options"].items():
        df[col] = pd.Categorical(df[col], categories=categories)

    df = add_features(df)
    df["tenure_group"] = pd.Categorical(df["tenure_group"], categories=TENURE_LABELS)

    df[config.TARGET] = 0  # encode() expects the target column; value is unused here
    encoded = encode(df).drop(columns=[config.TARGET])
    return encoded.reindex(columns=metadata["feature_names"], fill_value=0)
