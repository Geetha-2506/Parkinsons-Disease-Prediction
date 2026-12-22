import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

pipeline = joblib.load("results/parkinsons_pipeline.pkl")

st.title("🧠 Parkinson's Disease Prediction App")
st.write("Enter speech feature values to predict Parkinson’s Disease")

st.subheader("🔍 Speech Feature Inputs")

fo = st.number_input("MDVP:Fo(Hz)", value=120.0)
fhi = st.number_input("MDVP:Fhi(Hz)", value=150.0)

shimmer = st.number_input(
    "MDVP:Shimmer",
    value=0.03,
    step=0.001,
    format="%.3f"
)

apq5 = st.number_input(
    "Shimmer:APQ5",
    value=0.02,
    step=0.001,
    format="%.3f"
)

apq = st.number_input(
    "MDVP:APQ",
    value=0.02,
    step=0.001,
    format="%.3f"
)

hnr = st.number_input("HNR", value=21.0)

spread1 = st.number_input("spread1", value=-5.0)

spread2 = st.number_input(
    "spread2",
    value=0.20,
    step=0.01,
    format="%.2f"
)

d2 = st.number_input(
    "D2",
    value=2.30,
    step=0.01,
    format="%.2f"
)

ppe = st.number_input(
    "PPE",
    value=0.20,
    step=0.01,
    format="%.2f"
)

if st.button("Predict"):

    full_input = np.zeros((1, 22))

    selected_indices = [1, 2, 9, 11, 13, 16, 18, 19, 20, 21]
    values = [fo, fhi, shimmer, apq5, apq, hnr, spread1, spread2, d2, ppe]

    for i, v in zip(selected_indices, values):
        full_input[0, i] = v

    prediction = pipeline.predict(full_input)

    if prediction[0] == 1:
        st.error("🔴 Parkinson’s Disease Detected")
    else:
        st.success("🟢 Healthy Person")

st.markdown("---")
st.caption("⚠️ Research-based decision support system (not a medical diagnosis).")