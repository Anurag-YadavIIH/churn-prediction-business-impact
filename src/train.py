"""
train.py
--------
Train the two tree-based models the project calls for:

  - RandomForestClassifier
  - XGBClassifier

Both are trained on the SMOTE-balanced training set. We return fitted models
plus their predicted probabilities on the (untouched) test set, which every
downstream step — evaluation, feature importance, business impact — consumes.
"""
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

import config


def train_random_forest(X_train, y_train) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=config.RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train) -> XGBClassifier:
    model = XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=config.RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    return model


def train_all(ds: dict) -> dict:
    """
    Train both models on the SMOTE-balanced data.
    Returns {name: {"model": ..., "proba": test-set churn probabilities}}.
    """
    results = {}
    for name, trainer in (("RandomForest", train_random_forest),
                          ("XGBoost", train_xgboost)):
        model = trainer(ds["X_train_bal"], ds["y_train_bal"])
        proba = model.predict_proba(ds["X_test"])[:, 1]
        results[name] = {"model": model, "proba": proba}
    return results
