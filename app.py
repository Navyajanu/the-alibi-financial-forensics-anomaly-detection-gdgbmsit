from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "alibi_fraud_model.pkl"
TEST_PATH = BASE_DIR / "test.csv"

REQUIRED_COLUMNS = [
    "step", "type", "amount",
    "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest",
]
TX_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

st.set_page_config(page_title="The Alibi", page_icon="🔍", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_amount"] = np.log1p(df["amount"].clip(lower=0))
    df["errorBalanceOrig"] = df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
    df["errorBalanceDest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    df["hour"] = df["step"] % 24
    df["day"] = df["step"] // 24
    df["is_large_transaction"] = (df["amount"] > 200000).astype(int)
    return df


def predict(df: pd.DataFrame, bundle: dict):
    features = create_features(df).reindex(columns=bundle["features"])
    prob = bundle["model"].predict_proba(features)[:, 1]
    flag = (prob >= bundle["threshold"]).astype(int)
    return prob, flag


st.title("🔍 The Alibi: Financial Forensics & Anomaly Detection")
st.caption("Checks transactions for likely fraud using a trained XGBoost model.")

try:
    bundle = load_bundle()
except Exception as e:
    st.error("Could not load alibi_fraud_model.pkl (likely a library version mismatch).")
    st.exception(e)
    st.stop()

st.sidebar.header("Model info")
st.sidebar.write(f"Decision threshold: **{bundle['threshold']:.2f}**")
st.sidebar.write(f"Input features: **{len(bundle['features'])}**")

tab_single, tab_batch = st.tabs(["Single transaction", "Batch (CSV)"])

with tab_single:
    st.subheader("Check one transaction")
    c1, c2 = st.columns(2)
    with c1:
        step = st.number_input("Step (hour of simulation)", min_value=1, value=1, step=1)
        tx_type = st.selectbox("Transaction type", TX_TYPES, index=4)
        amount = st.number_input("Amount", min_value=0.0, value=100000.0, step=1000.0)
    with c2:
        old_org = st.number_input("Sender balance before", min_value=0.0, value=100000.0, step=1000.0)
        new_org = st.number_input("Sender balance after", min_value=0.0, value=0.0, step=1000.0)
        old_dest = st.number_input("Receiver balance before", min_value=0.0, value=0.0, step=1000.0)
        new_dest = st.number_input("Receiver balance after", min_value=0.0, value=0.0, step=1000.0)

    if st.button("Analyze transaction", type="primary"):
        row = pd.DataFrame([{
            "step": step, "type": tx_type, "amount": amount,
            "oldbalanceOrg": old_org, "newbalanceOrig": new_org,
            "oldbalanceDest": old_dest, "newbalanceDest": new_dest,
        }])
        prob, flag = predict(row, bundle)
        m1, m2 = st.columns(2)
        m1.metric("Fraud probability", f"{prob[0] * 100:.2f}%")
        m2.metric("Verdict", "FRAUD SUSPECTED" if flag[0] else "Looks normal")
        if flag[0]:
            st.error("This transaction is flagged as likely fraudulent.")
        else:
            st.success("This transaction does not look fraudulent.")

with tab_batch:
    st.subheader("Score many transactions")
    st.write("Required columns: " + ", ".join(f"`{c}`" for c in REQUIRED_COLUMNS))

    uploaded = st.file_uploader("Upload a CSV file", type="csv")
    use_sample = False
    if TEST_PATH.exists():
        use_sample = st.checkbox("Use the bundled test.csv instead")

    data = None
    if uploaded is not None:
        data = pd.read_csv(uploaded)
    elif use_sample:
        data = pd.read_csv(TEST_PATH)

    if data is not None:
        missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
        if missing:
            st.error("Missing required columns: " + ", ".join(missing))
        else:
            max_rows = st.number_input(
                "Rows to score", min_value=1, max_value=len(data),
                value=min(5000, len(data)), step=500,
            )
            if st.button("Run fraud check", type="primary"):
                subset = data.head(int(max_rows)).copy()
                with st.spinner("Scoring transactions..."):
                    prob, flag = predict(subset, bundle)
                subset["fraud_probability"] = prob
                subset["predicted_fraud"] = flag

                total = len(subset)
                flagged = int(flag.sum())
                k1, k2, k3 = st.columns(3)
                k1.metric("Transactions scored", f"{total:,}")
                k2.metric("Flagged as fraud", f"{flagged:,}")
                k3.metric("Fraud rate", f"{flagged / total * 100:.2f}%")

                st.write("Top 50 highest-risk transactions")
                st.dataframe(
                    subset.sort_values("fraud_probability", ascending=False).head(50),
                    use_container_width=True,
                )
                st.download_button(
                    "Download all results (CSV)",
                    subset.to_csv(index=False).encode("utf-8"),
                    file_name="alibi_predictions.csv",
                    mime="text/csv",
                )