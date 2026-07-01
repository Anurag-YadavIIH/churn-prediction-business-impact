# Customer Churn Prediction & Business Impact Analysis

A churn model trained on 7,043 telecom customers — but the headline result
isn't an accuracy score, it's a pricing decision. The model's default 0.50
classification threshold is a scikit-learn convention, not a business
optimum: sweeping every threshold and picking the one that **maximizes
campaign dollars instead of accuracy** finds **~15% more retention value for
free** ($45,551 vs. $39,469 on the held-out test set) from the exact same
trained model. That gap — between a model that scores well and a model that
makes money — is what this project is built to demonstrate.

---

## Results at a glance

**Model metrics** (held-out test set, 1,409 customers)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest** (shipped) | 78.1% | 58.1% | 63.1% | 60.5% | **0.831** |
| XGBoost | 77.2% | 57.1% | 57.2% | 57.1% | 0.825 |

**Business impact** (Random Forest, scaled to this test set)
- Run no retention campaign at all → **lose $326,579** as every churner walks.
- Campaign at the textbook 0.50 threshold → **$39,469** net value.
- Campaign at the *optimized* threshold (0.31) → **$45,551** net value — **~15% more, for free**, just by recalibrating the cutoff.

**Top churn drivers** (Random Forest feature importance): paying a lot relative
to services held (`charge_per_service`), electronic-check payment, total
spend to date, and short tenure are the strongest signals — see
[Key figures](#key-figures) below.

---

## Key figures

**ROC curve** — Random Forest separates churners from non-churners with
AUC 0.831, modestly ahead of XGBoost.
![ROC curves](reports/figures/roc_curves.png)

**Feature importance** — what the Random Forest leans on overall.
![Feature importance](reports/figures/importance_RandomForest.png)

**SHAP summary** — same question, with direction: red dots (high feature
value) clustering right means that feature *raises* churn risk.
![SHAP summary](reports/figures/shap_summary_RandomForest.png)

**Business value vs. threshold** — net campaign value at every possible
decision threshold; the red line marks the optimum (0.31), not 0.50.
![Business value vs threshold](reports/figures/business_value_RandomForest.png)

---

## Live dashboard

A Streamlit app scores one customer at a time: set their attributes in the
sidebar and see their churn probability, a Low/Medium/High risk verdict, a
SHAP waterfall explaining that specific prediction, and a recommendation —
backed by the same offer-cost/CLV math as the business-impact step — on
whether sending them a retention offer is worth it.

![Streamlit dashboard](reports/figures/dashboard_screenshot.png)

```powershell
streamlit run app.py
```

(Requires `artifacts/` to exist — run the pipeline once first. See below.)

---

## What this project demonstrates

Data cleaning & feature engineering · Random Forest & XGBoost ·
SMOTE for class imbalance · Threshold optimization for business ROI ·
SHAP explainability (global + per-customer) · Production-style model
persistence (`joblib`) · A Streamlit app serving live predictions from a
saved model · Translating model output into a dollars-and-cents business case.

---

## How to run it (under 5 minutes)

```powershell
# 1. create a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. install dependencies
pip install -r requirements.txt

# 3. run the full pipeline: clean -> features -> train -> evaluate ->
#    SHAP -> business impact -> save model artifacts
python run_pipeline.py

# 4. launch the dashboard (uses the artifacts/ saved in step 3)
streamlit run app.py
```

Step 3 prints a metrics table and business-savings summary to the console and
saves every chart above to `reports/figures/`. Step 4 never retrains — it
loads the saved model from `artifacts/`.

Want to explore interactively first? Open `notebooks/01_exploration.ipynb`.

---

## Below the fold: how it works

| Step | What happens | File |
|---|---|---|
| 1 | Load + clean the data (fixes the `TotalCharges` blank-string quirk) | `src/data_loader.py` |
| 2 | Engineer domain features (tenure groups, service counts, value ratios) | `src/feature_engineering.py` |
| 3 | Encode categoricals, stratified split, **SMOTE** on the train set only | `src/preprocess.py` |
| 4 | Train **Random Forest** and **XGBoost** | `src/train.py` |
| 5 | Evaluate (accuracy, precision, recall, F1, ROC-AUC) + plots | `src/evaluate.py` |
| 6 | Feature importance ranking + charts | `src/feature_importance.py` |
| 7 | **SHAP**: global summary + per-customer waterfall explanations | `src/shap_analysis.py` |
| 8 | **Business impact**: net campaign value + optimal threshold | `src/business_impact.py` |
| 9 | Save the model + metadata the dashboard needs | `src/persist.py` |

The dataset (`data/telco_churn.csv`, 7,043 customers) is **already included** —
it's the IBM Telco Customer Churn dataset, the same one hosted on Kaggle by
blastchar. No Kaggle login required.

### From accuracy to dollars

A model that's 80% accurate means nothing to a CFO. So the business module
asks a better question: *if we send a retention offer to everyone the model
flags, do we come out ahead?*

```
net value = (customers actually saved x their lifetime value)
            - (offers sent x cost per offer)
```

The decision threshold controls how many people you contact, so the code
**sweeps every threshold from 0 to 1 and picks the one that maximises net
value** — which is almost never the textbook 0.50. On this data, lowering the
threshold to ~0.31 nets noticeably more than the default.

You control the business assumptions in `config.py`:

```python
BUSINESS = {
    "clv_horizon_months": 12,        # months of revenue a saved customer is worth
    "retention_offer_cost": 60.0,    # cost of the offer you send
    "retention_success_rate": 0.30,  # fraction of reached churners you actually keep
}
```

Change those numbers to match a real scenario and re-run — the savings update.

### The dashboard's inference path

`app.py` never retrains. `src/persist.py` saves the fitted model plus the
exact post-encoding feature columns and category options from training. A raw
customer typed into the sidebar gets forced through the *same*
`add_features()` + one-hot-encoding path training used, with every
categorical column pinned to the training-time category list before encoding
— this is what keeps a single customer's columns aligned with what the model
was trained on (encoding a lone row naively, without that pinning, can
silently zero out a category that should be 1).

### Project structure

```
churn-prediction-business-impact/
├── README.md
├── requirements.txt
├── config.py                 <- paths + business assumptions (edit me)
├── run_pipeline.py           <- run everything: python run_pipeline.py
├── app.py                    <- Streamlit dashboard: streamlit run app.py
├── data/
│   └── telco_churn.csv        <- dataset (included)
├── notebooks/
│   └── 01_exploration.ipynb   <- guided EDA
├── src/
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   ├── feature_importance.py
│   ├── shap_analysis.py
│   ├── business_impact.py
│   └── persist.py
├── artifacts/                 <- saved model + metadata (gitignored, regenerate via run_pipeline.py)
└── reports/figures/           <- generated charts land here
```

### Ideas to extend it (great talking points in interviews)

- Add **LightGBM** and compare; add cross-validation instead of a single split.
- Hyperparameter tuning with `RandomizedSearchCV`.
- Build a **Customer Lifetime Value (CLTV)** regression model alongside churn.
- Segment customers (RFM-style) and report churn risk per segment.

### Notes

- This project does **not** require an OpenAI/Anthropic API key — it's classic
  supervised ML.
- Dataset source: IBM Telco Customer Churn / Kaggle (`blastchar/telco-customer-churn`).
