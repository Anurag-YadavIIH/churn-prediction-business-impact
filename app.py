"""
app.py
------
Streamlit dashboard: score one customer's churn risk using the model and
metadata run_pipeline.py already trained and saved to artifacts/. This file
never retrains -- if artifacts/ is missing, run `python run_pipeline.py`
first.

    streamlit run app.py

Sidebar widgets collect a raw customer record (the same raw columns
data_loader.py reads from the CSV). persist.prepare_features() pushes that
record through the IDENTICAL feature-engineering + encoding path training
used, so the columns the model sees here always match what it was trained on.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import matplotlib.pyplot as plt
import shap
import streamlit as st

import config
from business_impact import customer_clv, expected_offer_value
from persist import ARTIFACTS_DIR, load_artifacts, prepare_features
from shap_analysis import explain

st.set_page_config(page_title="Churn Risk Dashboard", layout="wide")


@st.cache_resource
def get_artifacts():
    return load_artifacts()


if not ARTIFACTS_DIR.exists():
    st.error(
        "No artifacts found. Run `python run_pipeline.py` first -- it trains "
        "the model and saves everything this dashboard needs."
    )
    st.stop()

artifacts = get_artifacts()
model = artifacts["model"]
metadata = artifacts["metadata"]
cat = metadata["categorical_options"]
num = metadata["numeric_ranges"]

st.title("Customer Churn Risk Dashboard")
st.caption(
    "Random Forest model trained by run_pipeline.py, loaded from artifacts/ "
    "-- this app never retrains."
)

st.sidebar.header("Customer profile")


def pick(label: str, col: str):
    return st.sidebar.selectbox(label, cat[col])


raw = {}

st.sidebar.subheader("Demographics")
raw["gender"] = pick("Gender", "gender")
raw["SeniorCitizen"] = st.sidebar.selectbox(
    "Senior citizen", [0, 1], format_func=lambda v: "Yes" if v == 1 else "No"
)
raw["Partner"] = pick("Has partner", "Partner")
raw["Dependents"] = pick("Has dependents", "Dependents")

st.sidebar.subheader("Account")
raw["tenure"] = st.sidebar.slider(
    "Tenure (months)",
    int(num["tenure"]["min"]), int(num["tenure"]["max"]), int(num["tenure"]["median"]),
)
raw["Contract"] = pick("Contract", "Contract")
raw["PaperlessBilling"] = pick("Paperless billing", "PaperlessBilling")
raw["PaymentMethod"] = pick("Payment method", "PaymentMethod")
raw["MonthlyCharges"] = st.sidebar.slider(
    "Monthly charges ($)",
    num["MonthlyCharges"]["min"], num["MonthlyCharges"]["max"], num["MonthlyCharges"]["median"],
)
raw["TotalCharges"] = st.sidebar.slider(
    "Total charges to date ($)",
    num["TotalCharges"]["min"], num["TotalCharges"]["max"], num["TotalCharges"]["median"],
)

st.sidebar.subheader("Services")
raw["PhoneService"] = pick("Phone service", "PhoneService")
raw["MultipleLines"] = pick("Multiple lines", "MultipleLines")
raw["InternetService"] = pick("Internet service", "InternetService")
raw["OnlineSecurity"] = pick("Online security", "OnlineSecurity")
raw["OnlineBackup"] = pick("Online backup", "OnlineBackup")
raw["DeviceProtection"] = pick("Device protection", "DeviceProtection")
raw["TechSupport"] = pick("Tech support", "TechSupport")
raw["StreamingTV"] = pick("Streaming TV", "StreamingTV")
raw["StreamingMovies"] = pick("Streaming movies", "StreamingMovies")

# Same feature-engineering + encoding path as training -- see persist.py.
X = prepare_features(raw, metadata)
proba = float(model.predict_proba(X)[:, 1][0])

thresholds = config.RISK_THRESHOLDS
if proba < thresholds["low"]:
    risk_label, risk_color = "LOW", "green"
elif proba < thresholds["high"]:
    risk_label, risk_color = "MEDIUM", "orange"
else:
    risk_label, risk_color = "HIGH", "red"

clv = float(customer_clv(X)[0])
offer = expected_offer_value(proba, clv)

col1, col2 = st.columns(2)
with col1:
    st.metric("Churn probability", f"{proba:.1%}")
    st.markdown(f"#### Risk verdict: :{risk_color}[{risk_label}]")

with col2:
    st.metric("Customer lifetime value (12 mo)", f"${clv:,.0f}")
    verdict = "Send the retention offer" if offer["worth_it"] else "Don't send the offer"
    verdict_color = "green" if offer["worth_it"] else "red"
    st.markdown(f"#### Recommendation: :{verdict_color}[{verdict}]")

st.divider()
st.subheader("Business math behind that recommendation")
b1, b2, b3 = st.columns(3)
b1.metric("Expected revenue saved", f"${offer['expected_revenue_saved']:,.2f}")
b2.metric("Offer cost", f"${offer['offer_cost']:,.2f}")
b3.metric("Expected net value", f"${offer['expected_net_value']:,.2f}")
st.caption(
    f"Expected value = churn probability ({proba:.1%}) x retention success rate "
    f"({config.BUSINESS['retention_success_rate']:.0%}) x CLV (\\${clv:,.0f}) "
    f"- offer cost (\\${offer['offer_cost']:,.0f})."
)

st.divider()
st.subheader("Why this prediction? (SHAP)")
explanation = explain(model, X)
shap.plots.waterfall(explanation[0], show=False)
fig = plt.gcf()
st.pyplot(fig)
plt.close(fig)
st.caption(
    "Each bar shows how much one feature pushed this customer's prediction up "
    "(red, toward churn) or down (blue, toward staying), starting from the "
    "model's average prediction E[f(X)]."
)
