import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
from datetime import datetime

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# FIXED: app still works (Random Forest only) if xgboost is not installed
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

st.set_page_config(page_title="Upload & Train Model", layout="wide")
st.title("📤 Upload Data & Train Best Model")

os.makedirs("models", exist_ok=True)

uploaded_file = st.file_uploader("Upload your canteen demand dataset (.xlsx)", type=["xlsx"])

if uploaded_file:
    df = pd.read_excel(uploaded_file, engine='openpyxl')
    st.success("✅ File uploaded successfully!")
    st.dataframe(df.head(), use_container_width=True)

    # Model hyperparameters
    st.subheader("⚙️ Set Model Parameters")
    n_estimators = st.slider("Number of Estimators (Trees)", 50, 500, 100, step=50)
    max_depth = st.slider("Max Depth of Trees", 1, 50, 10)
    min_samples_leaf = st.slider("Min Samples per Leaf", 1, 20, 2)

    if st.button("🚀 Train and Compare Models"):
        with st.spinner("Training both models..."):

            df_encoded = pd.get_dummies(df, columns=["Weather", "Food_Item"], drop_first=True)
            X = df_encoded.drop(columns=["Date", "Demand"])
            y = df_encoded["Demand"]

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            # Train Random Forest
            rf_model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                random_state=42
            )
            rf_model.fit(X_train, y_train)
            rf_pred = rf_model.predict(X_test)
            rf_mae = mean_absolute_error(y_test, rf_pred)
            rf_r2 = r2_score(y_test, rf_pred)

            # Train XGBoost (if installed)
            if HAS_XGB:
                xgb_model = XGBRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=0.1,
                    objective="reg:squarederror",
                    random_state=42
                )
                xgb_model.fit(X_train, y_train)
                xgb_pred = xgb_model.predict(X_test)
                xgb_mae = mean_absolute_error(y_test, xgb_pred)
                xgb_r2 = r2_score(y_test, xgb_pred)
            else:
                xgb_model, xgb_mae, xgb_r2 = None, float("nan"), float("nan")

            # Compare and Save
            if HAS_XGB and xgb_r2 > rf_r2:
                best_model = xgb_model
                best_name = "XGBoost"
                best_r2 = xgb_r2
                best_mae = xgb_mae
            else:
                best_model = rf_model
                best_name = "Random Forest"
                best_r2 = rf_r2
                best_mae = rf_mae

            joblib.dump(best_model, "models/canteen_model.pkl")
            st.success(f"✅ {best_name} model saved as models/canteen_model.pkl")

            # Display metrics
            st.subheader("📊 Model Comparison")
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("🔵 Random Forest")
                st.metric("MAE", f"{rf_mae:.2f}")
                st.metric("R²", f"{rf_r2:.3f}")
            with col2:
                st.markdown("🟢 XGBoost")
                st.metric("MAE", f"{xgb_mae:.2f}")
                st.metric("R²", f"{xgb_r2:.3f}")

            st.success(f"🏆 Best Model: {best_name} with R² = {best_r2:.3f}")

            # Save training history
            history_path = "models/training_history.csv"
            new_record = pd.DataFrame([{
                "Date": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "Estimators": n_estimators,
                "Max Depth": max_depth,
                "Min Samples Leaf": min_samples_leaf,
                "RF MAE": round(rf_mae, 2),
                "RF R²": round(rf_r2, 3),
                "XGB MAE": round(xgb_mae, 2),
                "XGB R²": round(xgb_r2, 3),
                "Best Model": best_name
            }])

            if os.path.exists(history_path):
                history_df = pd.read_csv(history_path)
                history_df = pd.concat([history_df, new_record], ignore_index=True)
            else:
                history_df = new_record

            history_df.to_csv(history_path, index=False)
            st.success("📜 Training history updated.")
