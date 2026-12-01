
import pandas as pd
import numpy as np
import joblib

from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("data/processed/stock_model_ready.csv")

df["Date"] = pd.to_datetime(df["Date"])
df["Target_Next_Date"] = pd.to_datetime(df["Target_Next_Date"])

df = df.sort_values(["Symbol", "Date"]).copy()

# Previous stock values
df["Previous_Close"] = df.groupby("Symbol")["Close"].shift(1)
df["Previous_Volume"] = df.groupby("Symbol")["Volume"].shift(1)

# Create percentage-based features
df["Open_Return"] = (
    (df["Open"] - df["Previous_Close"]) /
    df["Previous_Close"]
) * 100

df["High_Return"] = (
    (df["High"] - df["Previous_Close"]) /
    df["Previous_Close"]
) * 100

df["Low_Return"] = (
    (df["Low"] - df["Previous_Close"]) /
    df["Previous_Close"]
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

# Target: next recorded observation's percentage return
df["Target_Return"] = (
    (df["Target_Next_Close"] - df["Close"]) /
    df["Close"]
) * 100

# Six selected features
features = [
    "Daily_Return",
    "Low_Return",
    "High_Return",
    "MA_10_Ratio",
    "Open_Return",
    "MA_5_Ratio"
]

# Clean invalid values
df = df.replace([np.inf, -np.inf], np.nan)

df = df.dropna(
    subset=features + [
        "Target_Return",
        "Target_Next_Date"
    ]
).copy()

# Chronological split
dates = sorted(df["Date"].unique())

split_index = int(len(dates) * 0.80)
split_date = dates[split_index]

train_df = df[
    df["Target_Next_Date"] < split_date
].copy()

test_df = df[
    df["Date"] >= split_date
].copy()

# Same samples as Version 4
if len(train_df) > 300000:
    train_df = train_df.sample(
        n=300000,
        random_state=42
    )

if len(test_df) > 100000:
    test_df = test_df.sample(
        n=100000,
        random_state=42
    )

X_train = train_df[features]
y_train = train_df["Target_Return"]

X_test = test_df[features]
y_test = test_df["Target_Return"]

print("TRAINING RECORDS:", len(X_train))
print("TESTING RECORDS:", len(X_test))
print("Split date:", split_date)

# Evaluation function
def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    print("\n", name)
    print("----------------------------")
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 4))


# Baseline predictions
baseline_predictions = np.zeros(len(y_test))

# Load Random Forest V4
rf_model = joblib.load(
    "models/random_forest_model_v4.pkl"
)

rf_predictions = rf_model.predict(X_test)

# Train XGBoost
print("\nTraining XGBoost Version 1...")

xgb_model = XGBRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1,
    tree_method="hist"
)

xgb_model.fit(X_train, y_train)

# Predictions
xgb_predictions = xgb_model.predict(X_test)

# Compare models
print("\nMODEL COMPARISON")

evaluate_model(
    "BASELINE",
    y_test,
    baseline_predictions
)

evaluate_model(
    "RANDOM FOREST V4",
    y_test,
    rf_predictions
)

evaluate_model(
    "XGBOOST V1",
    y_test,
    xgb_predictions
)

# Save XGBoost model
joblib.dump(
    xgb_model,
    "models/xgboost_model_v1.pkl"
)

print("\nXGBoost Version 1 saved successfully!")
print("Location: models/xgboost_model_v1.pkl")
