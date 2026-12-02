import streamlit as st
import pandas as pd
import joblib
import os
from io import BytesIO

st.set_page_config(page_title="Predict Demand", layout="wide")
st.title("🍽️ Predict Food Demand")

# FIXED: path now matches where Upload_and_Train.py saves the model
model_path = "models/canteen_model.pkl"

if not os.path.exists(model_path):
    # fallback to legacy root model
    if os.path.exists("canteen_model.pkl"):
        model_path = "canteen_model.pkl"
    else:
        st.warning("⚠️ No trained model found. Please retrain a model first.")
        st.stop()

model = joblib.load(model_path)

weekday = st.selectbox("Day of the Week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
weekday_idx = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"].index(weekday)
attendance = st.slider("Expected Attendance", 50, 500, 220)
is_festival = st.checkbox("Is it a festival today?", value=False)
weather = st.radio("Weather Condition", ["Sunny", "Cloudy", "Rainy"])
is_weekend = 1 if weekday in ["Saturday", "Sunday"] else 0

if st.button("🔍 Predict Demand"):
    # FIXED: build input rows dynamically from the model's actual feature names,
    # so it works with any encoding (drop_first or not)
    feature_names = list(model.feature_names_in_)
    food_columns = [c for c in feature_names if c.startswith("Food_Item_")]
    predictions = {}

    for food in food_columns:
        row = {c: 0 for c in feature_names}
        row["Weekday"] = weekday_idx
        row["Is_Weekend"] = is_weekend
        row["Is_Festival"] = int(is_festival)
        row["Attendance"] = attendance
        for c in feature_names:
            if c.startswith("Weather_"):
                row[c] = 1 if c == f"Weather_{weather}" else 0
        row[food] = 1
        pred = model.predict(pd.DataFrame([row]))[0]
        predictions[food.replace("Food_Item_", "")] = round(pred)

    sorted_predictions = dict(sorted(predictions.items(), key=lambda x: x[1], reverse=True))

    pred_df = pd.DataFrame(list(sorted_predictions.items()), columns=["Food Item", "Predicted Servings"])

    st.subheader("📊 Predicted Demand Bar Chart")
    st.bar_chart(pred_df.set_index("Food Item"))

    st.subheader("📋 Predicted Demand Table")
    st.dataframe(pred_df, use_container_width=True)

    buffer = BytesIO()
    pred_df.to_csv(buffer, index=False)
    buffer.seek(0)

    st.download_button(
        label="📥 Download Predictions as CSV",
        data=buffer,
        file_name="predicted_demand.csv",
        mime="text/csv"
    )
