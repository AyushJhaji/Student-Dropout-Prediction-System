import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Student Dropout Prediction", layout="wide")

st.title("🎓 Student Dropout Prediction System")

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    model = joblib.load("dropout_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_model()

# -----------------------------
# SAME 10 FEATURES
# -----------------------------
features = [
    "Age at enrollment",
    "Previous qualification",
    "Scholarship holder",
    "Tuition fees up to date",
    "Displaced",
    "Gender",
    "Curricular units 1st sem (approved)",
    "Curricular units 2nd sem (approved)",
    "Unemployment rate",
    "GDP"
]

st.header("Enter Student Details")

inputs = {}
for f in features:
    inputs[f] = st.number_input(f, value=0.0)

input_df = pd.DataFrame([inputs])

# -----------------------------
# SCALE (will now work)
# -----------------------------
input_scaled = scaler.transform(input_df)

# -----------------------------
# PREDICT
# -----------------------------
if st.button("Predict"):
    pred = model.predict(input_scaled)[0]

    mapping = {
        0: "Graduate",
        1: "Enrolled",
        2: "Dropout"
    }

    st.success(mapping[pred])