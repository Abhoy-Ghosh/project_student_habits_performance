import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ----------------------------
# Load model + preprocessing
# ----------------------------
model = joblib.load("model.pkl")

# scaler is optional
try:
    scaler = joblib.load("scaler.pkl")
except:
    scaler = None

# columns used during training
try:
    columns = joblib.load("columns.pkl")
except:
    columns = None


# ----------------------------
# UI
# ----------------------------
st.set_page_config(page_title="Student Score Predictor", page_icon="📚", layout="centered")

st.title("📚 Student Exam Score Predictor")
st.write("Enter student details and predict the expected exam score.")

st.divider()

# ----------------------------
# Inputs (EDIT these according to your dataset)
# ----------------------------
study_hours = st.number_input("📖 Study Hours per Day", min_value=0.0, max_value=24.0, value=3.0)
sleep_hours = st.number_input("😴 Sleep Hours per Day", min_value=0.0, max_value=24.0, value=7.0)
attendance = st.slider("🏫 Attendance (%)", 0, 100, 75)
social_media = st.number_input("📱 Social Media Hours", min_value=0.0, max_value=24.0, value=2.0)

# Example categorical (only if your dataset has it)
gender = st.selectbox("👤 Gender", ["Male", "Female"])

# ----------------------------
# Convert input to DataFrame
# ----------------------------
input_data = {
    "Study_Hours": study_hours,
    "Sleep_Hours": sleep_hours,
    "Attendance": attendance,
    "Social_Media_Hours": social_media,
    "Gender": gender
}

df = pd.DataFrame([input_data])

# ----------------------------
# One-hot encoding handling
# ----------------------------
if columns is not None:
    df = pd.get_dummies(df)

    # Ensure all training columns exist
    for col in columns:
        if col not in df.columns:
            df[col] = 0

    # Keep same order
    df = df[columns]

# ----------------------------
# Scaling (optional)
# ----------------------------
if scaler is not None:
    df_scaled = scaler.transform(df)
else:
    df_scaled = df.values


# ----------------------------
# Predict
# ----------------------------
if st.button("🎯 Predict Score"):
    prediction = model.predict(df_scaled)[0]
    st.success(f"✅ Predicted Exam Score: **{prediction:.2f}**")
