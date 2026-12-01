
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
df = pd.read_csv("data/processed/stock_model_ready.csv")

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values(["Symbol", "Date"]).copy()

print("Dataset loaded:", len(df))

# 2. Create previous-day values for each stock
grouped = df.groupby("Symbol")

df["Previous_Close"] = grouped["Close"].shift(1)
df["Previous_Volume"] = grouped["Volume"].shift(1)

# 3. Create normalized features
df["Open_Return"] = (
    (df["Open"] - df["Previous_Close"]) / df["Previous_Close"] * 100
)

df["High_Return"] = (
    (df["High"] - df["Previous_Close"]) / df["Previous_Close"] * 100
)

df["Low_Return"] = (
    (df["Low"] - df["Previous_Close"]) / df["Previous_Close"] * 100
)

df["MA_5_Ratio"] = (df["Close"] / df["MA_5"] - 1) * 100
df["MA_10_Ratio"] = (df["Close"] / df["MA_10"] - 1) * 100

df["Volume_Change"] = (
    (df["Volume"] - df["Previous_Volume"])
    / df["Previous_Volume"].replace(0, np.nan)
) * 100

df["Range_Percent"] = (
    (df["High"] - df["Low"]) / df["Close"]
) * 100

# 4. Target: next trading session percentage return
df["Target_Return"] = (
    (df["Target_Next_Close"] - df["Close"])
    / df["Close"]
) * 100

# 5. Identify the date of the target
df["Target_Date"] = grouped["Date"].shift(-1)

features = [
    "Open_Return",
    "High_Return",
    "Low_Return",
    "Daily_Return",
    "Price_Change",
    "MA_5_Ratio",
    "MA_10_Ratio",
    "Volatility_5",
    "Volume_Change",
    "Range_Percent"
]

# 6. Remove invalid feature rows
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=features + ["Target_Return", "Target_Date"])

# 7. Chronological split
dates = sorted(df["Date"].unique())
split_date = dates[int(len(dates) * 0.80)]

# Training labels must also be available before the test period
train_df = df[df["Target_Date"] < split_date].copy()
test_df = df[df["Date"] >= split_date].copy()

print("\nTRAINING PERIOD")
print("Training ends before:", split_date)
print("Training records:", len(train_df))
print("Testing records:", len(test_df))

# 8. Select manageable samples
if len(train_df) > 300000:
    train_df = train_df.sample(n=300000, random_state=42)

if len(test_df) > 100000:
    test_df = test_df.sample(n=100000, random_state=42)

X_train = train_df[features]
y_train = train_df["Target_Return"]

X_test = test_df[features]
y_test = test_df["Target_Return"]

print("Training sample:", len(X_train))
print("Testing sample:", len(X_test))

# 9. Baseline: predict zero return
baseline_predictions = np.zeros(len(y_test))

baseline_mae = mean_absolute_error(y_test, baseline_predictions)
baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_predictions)
)
baseline_r2 = r2_score(y_test, baseline_predictions)

# 10. Create Random Forest
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=10,
    random_state=42,
    n_jobs=-1
)

print("\nTraining improved Random Forest...")

model.fit(X_train, y_train)

# 11. Predictions
predictions = model.predict(X_test)

# 12. Model evaluation
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nBASELINE PERFORMANCE")
print("---------------------")
print("MAE:", round(baseline_mae, 4))
print("RMSE:", round(baseline_rmse, 4))
print("R2:", round(baseline_r2, 4))

print("\nIMPROVED RANDOM FOREST PERFORMANCE")
print("----------------------------------")
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2:", round(r2, 4))

# 13. Save model
Path("models").mkdir(exist_ok=True)

joblib.dump(
    {
        "model": model,
        "features": features
    },
    "models/random_forest_model_v2.pkl"
)

print("\nImproved model saved successfully!")
print("Location: models/random_forest_model_v2.pkl")
