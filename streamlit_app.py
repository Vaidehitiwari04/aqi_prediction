import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Load models and scaler
rf_model = joblib.load("saved_models/random_forest_model.pkl")
dt_model = joblib.load("saved_models/decision_tree_model.pkl")
ridge_model = joblib.load("saved_models/ridge_model.pkl")
svm_model = joblib.load("saved_models/svr_model.pkl")
lasso_model = joblib.load("saved_models/lasso_model.pkl")
scaler = joblib.load("saved_models/scaler.pkl")

# Streamlit App
st.set_page_config(page_title="Air Quality Prediction", layout="wide")

st.title("🌫️ Air Quality Index (AQI) Prediction App")
st.markdown("### Predict air quality using multiple ML models")

st.sidebar.header("Choose Model")
model_choice = st.sidebar.selectbox(
    "Select a Machine Learning Model",
    ("Random Forest", "Decision Tree", "Ridge Regression", "SVM", "Lasso")
)

st.sidebar.markdown("---")
st.sidebar.markdown("Developed by **Vaidehi Tiwari**")

# Input fields
st.markdown("### Enter Air Quality Parameters")
col1, col2, col3 = st.columns(3)

with col1:
    co = st.number_input("CO (Carbon Monoxide)", min_value=0.0, max_value=20.0, step=0.1)
    no = st.number_input("NO (Nitric Oxide)", min_value=0.0, max_value=500.0, step=0.1)
    no2 = st.number_input("NO2 (Nitrogen Dioxide)", min_value=0.0, max_value=500.0, step=0.1)
with col2:
    o3 = st.number_input("O3 (Ozone)", min_value=0.0, max_value=300.0, step=0.1)
    so2 = st.number_input("SO2 (Sulphur Dioxide)", min_value=0.0, max_value=300.0, step=0.1)
    pm2_5 = st.number_input("PM2.5 (Fine Particles)", min_value=0.0, max_value=500.0, step=0.1)
with col3:
    pm10 = st.number_input("PM10 (Particulate Matter)", min_value=0.0, max_value=500.0, step=0.1)
    temperature = st.number_input("Temperature (°C)", min_value=-10.0, max_value=50.0, step=0.1)
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, step=0.1)

# Create DataFrame for prediction
input_data = pd.DataFrame({
    'CO': [co],
    'NO': [no],
    'NO2': [no2],
    'O3': [o3],
    'SO2': [so2],
    'PM2.5': [pm2_5],
    'PM10': [pm10],
    'Temperature': [temperature],
    'Humidity': [humidity]
})

# Scale input
scaled_input = scaler.transform(input_data)

# Predict button
if st.button("Predict AQI"):
    if model_choice == "Random Forest":
        prediction = rf_model.predict(scaled_input)[0]
    elif model_choice == "Decision Tree":
        prediction = dt_model.predict(scaled_input)[0]
    elif model_choice == "Ridge Regression":
        prediction = ridge_model.predict(scaled_input)[0]
    else:
        prediction = svm_model.predict(scaled_input)[0]

    # AQI category
    if prediction <= 50:
        category = "Good 😊"
        color = "green"
    elif prediction <= 100:
        category = "Moderate 🙂"
        color = "yellow"
    elif prediction <= 150:
        category = "Unhealthy for Sensitive Groups 😐"
        color = "orange"
    elif prediction <= 200:
        category = "Unhealthy 😷"
        color = "red"
    elif prediction <= 300:
        category = "Very Unhealthy ☠️"
        color = "purple"
    else:
        category = "Hazardous 💀"
        color = "maroon"

    st.markdown(f"### Predicted AQI: **{prediction:.2f}**")
    st.markdown(f"<h4 style='color:{color}'>Air Quality Category: {category}</h4>", unsafe_allow_html=True)
