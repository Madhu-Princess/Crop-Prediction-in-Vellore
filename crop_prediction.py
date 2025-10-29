import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# -------------------------------------------------------------------
# Data Loading & Preprocessing
# -------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/crops.csv")

    # Remove unnecessary columns
    df.drop(columns=["state", "district"], inplace=True, errors="ignore")

    # Clean and convert numeric fields
    df["production"] = pd.to_numeric(df["production"].astype(str).str.replace(",", ""), errors="coerce")
    df["area"] = pd.to_numeric(df["area"].astype(str).str.replace(",", ""), errors="coerce")

    # Extract valid 4-digit years
    df["year"] = df["year"].astype(str).str.extract(r"(\d{4})").astype(float)

    # Drop incomplete or invalid entries
    df.dropna(inplace=True)
    df = df[(df != "").all(axis=1)]
    return df


data = load_data()

# -------------------------------------------------------------------
# Feature Engineering
# -------------------------------------------------------------------
features = ["area", "crop", "season", "year"]
target = "production"

X = data[features]
y = data[target]

# Encode categorical variables
X_encoded = pd.get_dummies(X, columns=["crop", "season"], drop_first=True)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.3, random_state=42)

# -------------------------------------------------------------------
# Model Training
# -------------------------------------------------------------------
@st.cache_resource
def train_models(X_train, y_train):
    models = {
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=300, max_depth=10, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, random_state=42),
    }

    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained[name] = model
    return trained


models = train_models(X_train, y_train)

# -------------------------------------------------------------------
# Evaluation Function
# -------------------------------------------------------------------
def evaluate_model(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return r2, rmse, mae


# -------------------------------------------------------------------
# Streamlit UI
# -------------------------------------------------------------------
st.title("Crop Production Prediction Dashboard")
st.markdown("Predict agricultural production using advanced ensemble learning techniques.")

# --------------------
# Model Evaluation
# --------------------
st.header("Model Performance Summary")

avg_prod = y_test.mean()
results = []

for name, model in models.items():
    preds = model.predict(X_test)
    r2, rmse, mae = evaluate_model(y_test, preds)
    results.append((name, r2, rmse, mae))

results_df = pd.DataFrame(results, columns=["Model", "R² Score", "RMSE", "MAE"])
results_df["RMSE (% of Avg Prod)"] = (results_df["RMSE"] / avg_prod * 100).round(2)
results_df["MAE (% of Avg Prod)"] = (results_df["MAE"] / avg_prod * 100).round(2)

st.dataframe(results_df.style.format({"R² Score": "{:.4f}", "RMSE": "{:.2f}", "MAE": "{:.2f}"}))

# --------------------
# Prediction Section
# --------------------
st.header("Make a Prediction")

col1, col2 = st.columns(2)
with col1:
    year = st.text_input("Year (e.g., 2025):")
    area = st.text_input("Cultivated Area:")

with col2:
    crop = st.selectbox("Crop:", ["Select"] + sorted(data["crop"].unique()))
    season = st.selectbox("Season:", ["Select"] + sorted(data["season"].unique()))

if st.button("Predict"):
    if not (year and area and crop != "Select" and season != "Select"):
        st.error("Please fill all fields before predicting.")
    else:
        try:
            area = float(area)
            year = float(year)

            # Prepare input row
            input_data = {col: 0 for col in X_encoded.columns}
            input_data["area"] = area
            input_data["year"] = year

            if f"crop_{crop}" in input_data:
                input_data[f"crop_{crop}"] = 1
            if f"season_{season}" in input_data:
                input_data[f"season_{season}"] = 1

            user_df = pd.DataFrame([input_data])

            # Generate predictions
            preds = {name: model.predict(user_df)[0] for name, model in models.items()}

            st.success(f"Predicted production for **{crop}** ({season}, {int(year)}) with area {area:,.2f}:")
            st.table(pd.DataFrame(list(preds.items()), columns=["Model", "Predicted Production"]).set_index("Model"))

            # Bar chart
            fig, ax = plt.subplots()
            ax.bar(preds.keys(), preds.values(), color=["#2ca02c", "#ff7f0e", "#1f77b4"])
            ax.set_ylabel("Predicted Production")
            ax.set_title("Model Comparison for User Input")
            st.pyplot(fig)

        except ValueError:
            st.error("Please enter valid numeric values for Year and Area.")

# --------------------
# Visualization: Actual vs Predicted
# --------------------
st.header("Actual vs Predicted (Test Data)")
use_log = st.checkbox("Use logarithmic scale for visualization", value=False)

fig, ax = plt.subplots(figsize=(8, 6))
for name, model in models.items():
    preds = model.predict(X_test)
    ax.scatter(y_test, preds, alpha=0.6, label=name, s=50)

lim_min = min(y_test.min(), min([min(model.predict(X_test)) for model in models.values()]))
lim_max = max(y_test.max(), max([max(model.predict(X_test)) for model in models.values()]))

ax.plot([lim_min, lim_max], [lim_min, lim_max], 'k--', lw=2, label="Perfect Prediction")
ax.set_xlabel("Actual Production")
ax.set_ylabel("Predicted Production")
ax.legend()
if use_log:
    ax.set_xscale("log")
    ax.set_yscale("log")
st.pyplot(fig)

# --------------------
# Row-by-Row Comparison
# --------------------
st.header("Row-wise Error Comparison")

comparison = pd.DataFrame({"Actual": y_test.reset_index(drop=True)})
for name, model in models.items():
    comparison[f"{name}_Pred"] = model.predict(X_test)
    comparison[f"{name}_Error"] = (comparison["Actual"] - comparison[f"{name}_Pred"]).abs()

error_cols = [col for col in comparison.columns if col.endswith("_Error")]
comparison["Best_Model"] = comparison[error_cols].idxmin(axis=1).str.replace("_Error", "")
st.dataframe(comparison.head(50))
