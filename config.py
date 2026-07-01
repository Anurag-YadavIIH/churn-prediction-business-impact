"""
Central configuration for the churn project.

Everything you might want to tweak lives here: file paths, the train/test split,
and — importantly — the BUSINESS ASSUMPTIONS that drive the savings estimate.
Change the numbers in BUSINESS to match your own scenario and re-run the pipeline.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DATA = DATA_DIR / "telco_churn.csv"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Make sure output folders exist
REPORTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

# ----------------------------------------------------------------------------
# Modeling
# ----------------------------------------------------------------------------
TARGET = "Churn"
ID_COL = "customerID"
TEST_SIZE = 0.20
RANDOM_STATE = 42

# ----------------------------------------------------------------------------
# Business assumptions for the savings model (the "advanced twist").
# These are illustrative defaults — replace with your company's real numbers.
# ----------------------------------------------------------------------------
BUSINESS = {
    # How many months of revenue you expect to keep from a saved customer.
    # Customer Lifetime Value here is approximated as MonthlyCharges * this horizon.
    "clv_horizon_months": 12,

    # Cost of the retention offer you send to a flagged customer
    # (e.g. a discount, a free month, a support call). Per customer.
    "retention_offer_cost": 60.0,

    # Of the truly at-risk customers you actually reach with an offer,
    # what fraction do you successfully retain? (0.0 - 1.0)
    "retention_success_rate": 0.30,
}

# ----------------------------------------------------------------------------
# Dashboard risk verdict (app.py). Probability cutoffs for the Low/Medium/High
# label shown next to a single customer's churn score. Purely a display
# category -- it doesn't affect the model or the business-impact math above.
# ----------------------------------------------------------------------------
RISK_THRESHOLDS = {
    "low": 0.30,   # below this -> LOW risk
    "high": 0.60,  # at/above this -> HIGH risk; in between -> MEDIUM
}
