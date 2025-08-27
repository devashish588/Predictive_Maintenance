import json
import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Predictive Maintenance (CMAPSS)", page_icon="🛠️", layout="wide")

# -------------------------
# Load models + metadata
# -------------------------
@st.cache_resource
def load_artifacts():
    clf = joblib.load("models/classifier.joblib")
    reg = joblib.load("models/regressor.joblib")
    meta = json.loads(Path("models/meta.json").read_text())
    return clf, reg, meta

def compute_features(df: pd.DataFrame, sensors, windows=(5,20)):
    df = df.copy()
    df = df.sort_values(["engine_id", "cycle"])
    for w in windows:
        grp = df.groupby("engine_id", group_keys=False)
        for c in sensors:
            df[f"{c}_mean_w{w}"] = grp[c].rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
            df[f"{c}_std_w{w}"]  = grp[c].rolling(w, min_periods=1).std().reset_index(level=0, drop=True).fillna(0.0)
            df[f"{c}_min_w{w}"]  = grp[c].rolling(w, min_periods=1).min().reset_index(level=0, drop=True)
            df[f"{c}_max_w{w}"]  = grp[c].rolling(w, min_periods=1).max().reset_index(level=0, drop=True)
    return df

# -------------------------
# Streamlit app
# -------------------------
def main():
    st.title(" Predictive Maintenance — CMAPSS (FD001)")
    st.write("Upload engine sensor data. The app will predict:")
    st.markdown("- **Failure risk within 30 cycles**")
    st.markdown("- **Remaining Useful Life (RUL)**")

    clf, reg, meta = load_artifacts()
    features_needed = meta["features"]
    sensors = meta["sensors"]
    horizon = meta["horizon"]

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded:
        df = pd.read_csv(uploaded)
        st.success(f"Loaded {df.shape[0]} rows from your file ")
    else:
        st.info("No file uploaded. Using demo sample data...")
        df = pd.read_csv("data/processed/sample_engine1_last30.csv")

    # Feature engineering
    feat_df = compute_features(df, sensors, windows=(5,20))
    last_rows = feat_df.sort_values(["engine_id", "cycle"]).groupby("engine_id").tail(1)
    X = last_rows[features_needed]

    # Predictions
    proba = clf.predict_proba(X)[:, 1]
    pred_rul = reg.predict(X)

    results = last_rows[["engine_id", "cycle"]].copy()
    results["failure_risk_within_30_cycles"] = proba
    results["predicted_RUL"] = pred_rul

    # Display results
    st.subheader(" Predictions")
    st.dataframe(results.sort_values("engine_id"), use_container_width=True)

    st.subheader(" Risk Summary")
    st.metric("Engines at High Risk (p ≥ 0.5)", int((proba >= 0.5).sum()))
    st.caption(f"Horizon: {horizon} cycles")

    st.download_button(
        " Download Predictions",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="predictions.csv",
        mime="text/csv"
    )

if __name__ == "__main__":
    main()
