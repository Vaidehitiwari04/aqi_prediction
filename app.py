import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.svm import SVR
import matplotlib.pyplot as plt

# ---------------------------------
# PAGE CONFIG
# ---------------------------------
st.set_page_config(page_title="Air Quality Index Prediction", layout="wide")
st.title("🌍 Air Quality Index (AQI) Prediction")
st.markdown("### Using Random Forest, Decision Tree, Ridge, Lasso & SVR")

# ---------------------------------
# 1. Load Dataset
# ---------------------------------
@st.cache_data
def load_data():
    data = pd.read_csv("global_air_pollution_data.csv")
    return data

data = load_data()
st.subheader("📊 Dataset Preview")
st.dataframe(data.head())

# ---------------------------------
# 2. Preprocessing
# ---------------------------------
st.write("### 🧹 Data Preprocessing")

target_col = st.selectbox("🎯 Select the target column (AQI or equivalent)", data.columns)

# Drop missing target values
data = data.dropna(subset=[target_col])

# Identify categorical columns
categorical_cols = data.select_dtypes(include='object').columns.tolist()
st.write(f"Detected categorical columns: {categorical_cols}")

# Encode categorical features
encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    encoders[col] = le

# Split features and target
X = data.drop(columns=[target_col])
y = data[target_col]

feature_names = X.columns.tolist()

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------
# 3. Train Models
# ---------------------------------
@st.cache_resource
def train_models(X_train, X_train_scaled, y_train, X_test, X_test_scaled, y_test):
    models = {
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.001),
        "Support Vector Regressor": SVR(kernel='rbf', C=100, gamma=0.1, epsilon=.1)
    }

    results = {}
    for name, model in models.items():
        if name in ["Ridge Regression", "Lasso Regression", "Support Vector Regressor"]:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

        # R2 & MSE
        r2 = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)

        # Convert to 3 AQI categories for classification metrics
        def categorize(aqi):
            if aqi <= np.percentile(y, 33):
                return 0  # Good
            elif aqi <= np.percentile(y, 66):
                return 1  # Moderate
            else:
                return 2  # Poor

        y_true_cat = np.array([categorize(v) for v in y_test])
        y_pred_cat = np.array([categorize(v) for v in y_pred])

        acc = accuracy_score(y_true_cat, y_pred_cat)
        prec = precision_score(y_true_cat, y_pred_cat, average='weighted', zero_division=0)
        rec = recall_score(y_true_cat, y_pred_cat, average='weighted', zero_division=0)
        f1 = f1_score(y_true_cat, y_pred_cat, average='weighted', zero_division=0)

        results[name] = {
            "model": model,
            "r2": r2,
            "mse": mse,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1score": f1
        }

    return results

st.write("### 🧠 Training Models...")
models_results = train_models(X_train, X_train_scaled, y_train, X_test, X_test_scaled, y_test)

# Build performance table
performance = pd.DataFrame({
    "Model": [k for k in models_results.keys()],
    "Accuracy": [v["accuracy"] for v in models_results.values()],
    "Precision": [v["precision"] for v in models_results.values()],
    "Recall": [v["recall"] for v in models_results.values()],
    "F1-Score": [v["f1score"] for v in models_results.values()],    
    "R² Score": [v["r2"] for v in models_results.values()],
    "MSE": [v["mse"] for v in models_results.values()]

}).sort_values(by="R² Score", ascending=False)

st.success("✅ Model Training Complete!")
st.subheader("📈 Model Performance Metrics")
st.dataframe(performance)

# ---------------------------------
# 4. Prediction Section
# ---------------------------------
st.write("### 🧾 Predict AQI for Custom Input")

input_data = {}
for col in feature_names:
    if col in categorical_cols:
        le = encoders[col]
        val = st.selectbox(f"{col}", le.classes_)
        input_data[col] = le.transform([val])[0]
    else:
        val = st.number_input(f"{col}", float(X[col].min()), float(X[col].max()), float(X[col].mean()))
        input_data[col] = val

input_df = pd.DataFrame([input_data])[feature_names]
st.write("Processed Input Data:")
st.dataframe(input_df)

# Predict AQI from all models
st.subheader("🌤️ Predicted AQI by All Models")
predictions = {}
for name, res in models_results.items():
    model = res["model"]
    if name in ["Ridge Regression", "Lasso Regression", "Support Vector Regressor"]:
        pred = model.predict(scaler.transform(input_df))[0]
    else:
        pred = model.predict(input_df)[0]
    predictions[name] = pred
    st.write(f"**{name}** → Predicted AQI: `{pred:.2f}`")

# ---------------------------------
# 5. Visualization
# ---------------------------------
st.subheader("📊 Model Metrics Comparison Graphs")

fig, ax = plt.subplots(figsize=(10,6))
x = np.arange(len(performance["Model"]))
width = 0.15

ax.bar(x - 0.3, performance["Accuracy"], width, label='Accuracy')
ax.bar(x - 0.15, performance["Precision"], width, label='Precision')
ax.bar(x, performance["Recall"], width, label='Recall')
ax.bar(x + 0.15, performance["F1-Score"], width, label='F1 Score')
ax.bar(x + 0.3, performance["R² Score"], width, label='R²')

ax.set_xlabel("Models")
ax.set_ylabel("Score")
ax.set_title("Comparison of Model Performance Metrics")
ax.set_xticks(x)
ax.set_xticklabels(performance["Model"], rotation=30)
ax.legend()
st.pyplot(fig)
