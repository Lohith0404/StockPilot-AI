
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load corrected model-ready dataset
df = pd.read_csv("data/processed/stock_model_ready.csv")

df["Date"] = pd.to_datetime(df["Date"])
df["Target_Next_Date"] = pd.to_datetime(df["Target_Next_Date"])

df = df.sort_values(["Symbol", "Date"]).copy()

print("Dataset loaded:", len(df))

# Calculate previous stock values
df["Previous_Close"] = df.groupby("Symbol")["Close"].shift(1)
df["Previous_Volume"] = df.groupby("Symbol")["Volume"].shift(1)

# Create percentage-based features
df["Open_Return"] = (
    (df["Open"] - df["Previous_Close"]) / df["Previous_Close"]
) * 100

df["High_Return"] = (
    (df["High"] - df["Previous_Close"]) / df["Previous_Close"]
) * 100

df["Low_Return"] = (
    (df["Low"] - df["Previous_Close"]) / df["Previous_Close"]
) * 100

df["MA_5_Ratio"] = (
    (df["MA_5"] - df["Close"]) / df["Close"]
) * 100

df["MA_10_Ratio"] = (
    (df["MA_10"] - df["Close"]) / df["Close"]
) * 100

df["Volume_Change"] = (
    (df["Volume"] - df["Previous_Volume"]) /
    df["Previous_Volume"].replace(0, np.nan)
) * 100

df["Range_Percent"] = (
    (df["High"] - df["Low"]) / df["Close"]
) * 100

# Calculate target return
df["Target_Return"] = (
    (df["Target_Next_Close"] - df["Close"]) /
    df["Close"]
) * 100

# Select model features
features = [
    "Open_Return",
    "High_Return",
    "Low_Return",
    "MA_5_Ratio",
    "MA_10_Ratio",
    "Volume_Change",
    "Range_Percent",
    "Daily_Return",
    "Volatility_5"
]

# Remove invalid values
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=features + [
    "Target_Return",
    "Target_Next_Date"
]).copy()

# Chronological train/test split
dates = sorted(df["Date"].unique())
split_index = int(len(dates) * 0.80)
split_date = dates[split_index]

train_df = df[df["Target_Next_Date"] < split_date].copy()
test_df = df[df["Date"] >= split_date].copy()

print("\nTRAINING PERIOD")
print("----------------")
print("Training ends before:", split_date)
print("Training records:", len(train_df))
print("Testing records:", len(test_df))

# Sample large datasets for faster training
if len(train_df) > 300000:
    train_df = train_df.sample(
        n=300000, random_state=42
    )

if len(test_df) > 100000:
    test_df = test_df.sample(
        n=100000, random_state=42
    )

X_train = train_df[features]
y_train = train_df["Target_Return"]

X_test = test_df[features]
y_test = test_df["Target_Return"]

print("Training sample:", len(X_train))
print("Testing sample:", len(X_test))

# Baseline: predict zero return
baseline_predictions = np.zeros(len(y_test))

print("\nBASELINE PERFORMANCE")
print("---------------------")
print("MAE:", round(mean_absolute_error(y_test, baseline_predictions), 4))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, baseline_predictions)), 4))
print("R2:", round(r2_score(y_test, baseline_predictions), 4))

# Train Random Forest
print("\nTraining Random Forest Version 3...")

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=10,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nRANDOM FOREST VERSION 3 PERFORMANCE")
print("-----------------------------------")
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2:", round(r2, 4))

# Save model
joblib.dump(model, "models/random_forest_model_v3.pkl")

print("\nVersion 3 model saved successfully!")
print("Location: models/random_forest_model_v3.pkl")
