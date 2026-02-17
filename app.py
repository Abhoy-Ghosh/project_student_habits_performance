import streamlit as st
import pandas as pd
import joblib

# Load saved files
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")   # must be X_encoded.columns

st.set_page_config(page_title="Student Score Predictor", page_icon="📚")
st.title("📚 Student Exam Score Predictor")

st.write("Fill in the details and predict the expected exam score.")

# ----------------------------
# Inputs (YOU MUST MATCH your dataset column names)
# ----------------------------
# NOTE: Change these names based on your actual dataset columns in X

study_hours = st.number_input("Study Hours per Day", 0.0, 24.0, 3.0)
sleep_hours = st.number_input("Sleep Hours per Day", 0.0, 24.0, 7.0)
attendance = st.slider("Attendance (%)", 0, 100, 75)

# Example categorical
gender = st.selectbox("Gender", ["Male", "Female"])

# ----------------------------
# Build dataframe
# ----------------------------
input_df = pd.DataFrame([{
    "study_hours": study_hours,
    "sleep_hours": sleep_hours,
    "attendance": attendance,
    "gender": gender
}])

# ----------------------------
# One-hot encode exactly like notebook
# ----------------------------
input_encoded = pd.get_dummies(input_df, drop_first=True)

# Add missing columns
for col in columns:
    if col not in input_encoded.columns:
        input_encoded[col] = 0

# Keep correct order
input_encoded = input_encoded[columns]

# Scale
input_scaled = scaler.transform(input_encoded)

# Predict
if st.button("🎯 Predict Exam Score"):
    pred = model.predict(input_scaled)[0]
    st.success(f"✅ Predicted Exam Score: **{pred:.2f}**")
