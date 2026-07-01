"""
preprocess.py
-------------
Turn the engineered DataFrame into model-ready arrays:

  - one-hot encode categorical columns
  - train/test split (stratified on the target so churn rate is preserved)
  - SMOTE oversampling applied ONLY to the training set

Important: SMOTE is fit on the training data after the split. Never resample
the test set — it must stay a realistic, untouched snapshot of reality.
"""
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split

import config


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode every non-numeric column (target excluded)."""
    feature_df = df.drop(columns=[config.TARGET])
    cat_cols = feature_df.select_dtypes(include=["object", "category"]).columns.tolist()
    encoded = pd.get_dummies(feature_df, columns=cat_cols, drop_first=True)
    encoded[config.TARGET] = df[config.TARGET].values
    return encoded


def split(df: pd.DataFrame):
    """Stratified train/test split. Returns X_train, X_test, y_train, y_test."""
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]
    return train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )


def apply_smote(X_train, y_train):
    """Oversample the minority (churn) class in the training set only."""
    smote = SMOTE(random_state=config.RANDOM_STATE)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    return X_res, y_res


def build_datasets(df: pd.DataFrame):
    """
    Full preprocessing pipeline.
    Returns a dict with both the raw-split and the SMOTE-balanced training set,
    plus the untouched test set used for all evaluation.
    """
    encoded = encode(df)
    X_train, X_test, y_train, y_test = split(encoded)
    X_train_bal, y_train_bal = apply_smote(X_train, y_train)
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_train_bal": X_train_bal,
        "y_train_bal": y_train_bal,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": list(X_train.columns),
    }


if __name__ == "__main__":
    from data_loader import load_clean
    from feature_engineering import add_features

    data = add_features(load_clean())
    ds = build_datasets(data)
    print("Features:", len(ds["feature_names"]))
    print("Train (raw):", ds["X_train"].shape, "churn rate {:.1%}".format(ds["y_train"].mean()))
    print("Train (SMOTE):", ds["X_train_bal"].shape, "churn rate {:.1%}".format(ds["y_train_bal"].mean()))
    print("Test:", ds["X_test"].shape, "churn rate {:.1%}".format(ds["y_test"].mean()))
