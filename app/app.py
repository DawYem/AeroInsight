import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

st.title("AeroInsight – AI Flight Disruption Detector")
st.write("Enter flight details to predict disruption risk")

# Load model
model_path = Path(__file__).resolve().parents[1] / "model" / "model.pkl"
try:
    with open(model_path, "rb") as f:
        model = pickle.load(f)
except Exception as exc:
    st.error("Could not load model/model.pkl. Check that scikit-learn is installed and version-compatible with the trained model.")
    st.exception(exc)
    st.stop()

# Inputs
month = st.number_input("Month", 1, 12, 1)
day_of_week = st.number_input("Day of Week (1-7)", 1, 7, 1)
dep_time = st.number_input("Departure Time (e.g. 1400)", 0, 2359, 1200)
distance = st.number_input("Distance", 0, 5000, 500)

# Simple input data
input_data = pd.DataFrame({
    "month": [month],
    "day_of_month": [1],
    "day_of_week": [day_of_week],
    "is_weekend": [1 if day_of_week in [6, 7] else 0],
    "dep_time": [dep_time],
    "taxi_out": [10],
    "taxi_in": [5],
    "air_time": [60],
    "distance": [distance]
})

if st.button("Predict"):
    prob = model.predict_proba(input_data)[0][1]
    st.write(f"Disruption Probability: {prob:.2f}")

    if prob > 0.4:
        st.error("High risk of disruption")
    else:
        st.success("Low risk of disruption")