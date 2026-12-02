import streamlit as st
import pandas as pd
import os

st.set_page_config(page_title="Training History", layout="wide")
st.title("📑 Model Training History")

history_path = "models/training_history.csv"

if os.path.exists(history_path):
    history_df = pd.read_csv(history_path)
    st.write("### 📈 Training Performance Over Time")
    st.dataframe(history_df, use_container_width=True)

    # FIXED: chart the real columns produced by Upload_and_Train.py
    chart_cols = [c for c in ["RF MAE", "XGB MAE", "RF R²", "XGB R²"] if c in history_df.columns]
    if chart_cols:
        st.subheader("📊 Metrics Overview")
        st.line_chart(history_df[chart_cols])
else:
    st.warning("⚠️ No training history found yet. Retrain a model first.")
