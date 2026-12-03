from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "train.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "random_forest.joblib"

# ==========================================
# 2. LOAD & CLEAN DATASET
# ==========================================
print("Loading dataset...")
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found at: {DATA_PATH}. Please ensure train.csv is in your project folder.")

# Load dataset (supporting CSV with encoding fallback if needed)
try:
    df = pd.read_parquet(DATA_PATH)
except Exception:
    df = pd.read_csv(DATA_PATH, encoding='latin-1', on_bad_lines='skip')

df.columns = df.columns.str.strip()

print("Available columns in your dataset:", df.columns.tolist())

# Clean string columns safely
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].astype(str).str.strip()
    df[col] = df[col].replace({"NaN": np.nan, "nan": np.nan, "None": np.nan, "": np.nan})

# Standardize column names
column_mapping = {
    "Delivery_person_Age": "Driver_Age",
    "Delivery_person_Ratings": "Driver_Rating",
    "Weatherconditions": "Weather",
    "Weather_conditions": "Weather",
    "Road_traffic_density": "Traffic",
    "Type_of_vehicle": "Vehicle_Type",
    "multiple_deliveries": "Multiple_Deliveries",
    "Festival": "Festival",
    "City": "City",
    "Time_taken(min)": "Delivery_Time",
    "Time_taken (min)": "Delivery_Time",
    "Time_taken": "Delivery_Time"
}
df = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})

# Clean category values and typos
if "Weather" in df.columns:
    df["Weather"] = df["Weather"].str.replace("conditions ", "", regex=False).str.strip()
if "City" in df.columns:
    df["City"] = df["City"].replace({"Metropolitian": "Metropolitan"})
if "Delivery_Time" in df.columns and df["Delivery_Time"].dtype == "object":
    df["Delivery_Time"] = df["Delivery_Time"].str.replace("(min)", "", regex=False).str.strip()

# Convert numerical columns safely
num_cols = ["Driver_Age", "Driver_Rating", "Multiple_Deliveries", "Delivery_Time",
            "Restaurant_latitude", "Restaurant_longitude",
            "Delivery_location_latitude", "Delivery_location_longitude"]
for col in num_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Calculate Haversine distance from coordinates if present
lat_lon = [
    "Restaurant_latitude",
    "Restaurant_longitude",
    "Delivery_location_latitude",
    "Delivery_location_longitude",
]
if "Distance" not in df.columns and all(c in df.columns for c in lat_lon):
    lat1 = np.radians(df["Restaurant_latitude"])
    lon1 = np.radians(df["Restaurant_longitude"])
    lat2 = np.radians(df["Delivery_location_latitude"])
    lon2 = np.radians(df["Delivery_location_longitude"])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    df["Distance"] = 6371.0 * 2 * np.arcsin(np.sqrt(a))
    df = df[(df["Distance"] > 0) & (df["Distance"] <= 60)]

# Verify target and distance columns exist before dropping nulls
required_subset = [col for col in ["Delivery_Time", "Distance"] if col in df.columns]
if not required_subset:
    raise ValueError(f"Required columns 'Delivery_Time' and/or 'Distance' missing. Found columns: {df.columns.tolist()}")

df = df.dropna(subset=required_subset)
if "Delivery_Time" in df.columns:
    df = df[df["Delivery_Time"] > 0]

# Optional: Sample data if massive to keep training memory efficient
if len(df) > 50000:
    df = df.sample(n=50000, random_state=42)

print(f"Dataset cleaned successfully. Total valid rows for training: {len(df):,}")

# ==========================================
# 3. DEFINE FEATURES & TARGET
# ==========================================
target_col = "Delivery_Time"
numerical_features = [c for c in ["Driver_Age", "Driver_Rating", "Multiple_Deliveries", "Distance"] if c in df.columns]
categorical_features = [c for c in ["Weather", "Traffic", "Vehicle_Type", "Festival", "City"] if c in df.columns]

features = numerical_features + categorical_features
X = df[features]
y = df[target_col]

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# 4. BUILD PIPELINE & TRAIN MODEL
# ==========================================
print("Building machine learning pipeline...")

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Optimized lightweight model parameters to keep file size well under 100 MB
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=50,       # Reduced from 250 to keep file size small
        max_depth=12,          # Restricted tree depth to save memory
        random_state=42,
        n_jobs=-1
    ))
])

print("Training Random Forest Regressor...")
pipeline.fit(X_train, y_train)

# ==========================================
# 5. EVALUATE & SAVE MODEL BUNDLE
# ==========================================
y_pred = pipeline.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n--- Model Evaluation Metrics ---")
print(f"Mean Absolute Error (MAE): {mae:.2f} min")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f} min")
print(f"R² Score: {r2:.3f}")

model_bundle = {
    "pipeline": pipeline,
    "features": features,
    "metrics": {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }
}

# compress=0 avoids Windows joblib chunk errors
joblib.dump(model_bundle, MODEL_PATH, compress=0)
print(f"\nModel successfully saved to: {MODEL_PATH}")