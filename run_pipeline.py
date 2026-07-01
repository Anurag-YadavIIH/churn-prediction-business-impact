"""
run_pipeline.py
---------------
One command runs the whole project end to end:

    python run_pipeline.py

Steps: load -> clean -> engineer features -> encode -> split -> SMOTE ->
train RF + XGBoost -> evaluate -> feature importance -> SHAP explainability ->
business impact -> save dashboard artifacts.
All figures land in reports/figures/ and a summary prints to the console.
"""
import sys
from pathlib import Path

# Make the src/ modules importable when running from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config
from data_loader import load_clean
from feature_engineering import add_features
from preprocess import build_datasets
from train import train_all
from evaluate import evaluate_all
from feature_importance import analyze as importance_analyze
from shap_analysis import analyze as shap_analyze
from business_impact import analyze as business_analyze
from persist import save_artifacts, ARTIFACTS_DIR


def hr(title):
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


def main():
    hr("1. LOAD & CLEAN")
    raw_df = load_clean()
    print(f"Rows: {len(raw_df):,} | Churn rate: {raw_df[config.TARGET].mean():.1%}")

    hr("2. FEATURE ENGINEERING")
    df = add_features(raw_df)
    print(f"Columns after engineering: {df.shape[1]}")

    hr("3. PREPROCESS (encode, split, SMOTE)")
    ds = build_datasets(df)
    print(f"Features: {len(ds['feature_names'])}")
    print(f"Train raw: {ds['X_train'].shape[0]:,} rows "
          f"({ds['y_train'].mean():.1%} churn)")
    print(f"Train SMOTE: {ds['X_train_bal'].shape[0]:,} rows "
          f"({ds['y_train_bal'].mean():.1%} churn)")
    print(f"Test (untouched): {ds['X_test'].shape[0]:,} rows")

    hr("4. TRAIN MODELS")
    results = train_all(ds)
    print("Trained:", ", ".join(results.keys()))

    hr("5. EVALUATE")
    metrics = evaluate_all(results, ds["y_test"])
    header = f"{'Model':<14}{'Acc':>8}{'Prec':>8}{'Recall':>8}{'F1':>8}{'AUC':>8}"
    print(header)
    print("-" * len(header))
    for name, m in metrics.items():
        print(f"{name:<14}{m['accuracy']:>8.3f}{m['precision']:>8.3f}"
              f"{m['recall']:>8.3f}{m['f1']:>8.3f}{m['roc_auc']:>8.3f}")

    hr("6. FEATURE IMPORTANCE")
    tables = importance_analyze(results, ds["feature_names"])
    for name, table in tables.items():
        top5 = ", ".join(table["feature"].head(5))
        print(f"{name} top 5: {top5}")

    hr("7. SHAP EXPLAINABILITY  (RandomForest only - the model we'd ship)")
    shap_result = shap_analyze(
        results["RandomForest"]["model"],
        ds["X_test"],
        results["RandomForest"]["proba"],
        name="RandomForest",
    )
    high = shap_result["examples"]["highrisk"]
    low = shap_result["examples"]["lowrisk"]
    print(f"High-risk example: test row {high['index']}, churn probability {high['probability']:.1%}")
    print(f"Low-risk example:  test row {low['index']}, churn probability {low['probability']:.1%}")
    print(f"Summary + waterfall plots saved to {config.FIGURES_DIR}")

    hr("8. BUSINESS IMPACT  (the advanced twist)")
    biz = business_analyze(results, ds["y_test"], ds["X_test"])
    print(f"Assumptions: CLV horizon = {config.BUSINESS['clv_horizon_months']} mo, "
          f"offer cost = ${config.BUSINESS['retention_offer_cost']:.0f}, "
          f"save rate = {config.BUSINESS['retention_success_rate']:.0%}\n")
    for name, b in biz.items():
        print(f"[{name}]")
        print(f"  If you run no campaign, you lose ........ ${-b['loss_if_no_campaign']:>12,.0f}")
        print(f"  Net value at default 0.50 threshold .... ${b['net_value_at_0.5']:>12,.0f}")
        print(f"  Best threshold ......................... {b['best_threshold']:>13.2f}")
        print(f"  Offers sent at best threshold .......... {b['offers_at_best']:>13,}")
        print(f"  >> Net value at BEST threshold ........ ${b['best_net_value']:>12,.0f}\n")

    hr("9. SAVE DASHBOARD ARTIFACTS")
    save_artifacts(results["RandomForest"]["model"], ds["feature_names"], raw_df)
    print(f"Saved model + metadata to: {ARTIFACTS_DIR}")
    print("Launch the dashboard with: streamlit run app.py")

    hr("DONE")
    print(f"Figures saved to: {config.FIGURES_DIR}")
    print("Open the PNGs in reports/figures/ to see confusion matrices, ROC,")
    print("feature importance, and the business-value-vs-threshold curves.")


if __name__ == "__main__":
    main()
