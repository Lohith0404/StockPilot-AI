
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("data/processed/stock_model_ready.csv")

df["Date"] = pd.to_datetime(df["Date"])
df["Target_Next_Date"] = pd.to_datetime(df["Target_Next_Date"])

df = df.sort_values(["Symbol", "Date"]).copy()

# Recreate Version 3 features
df["Previous_Close"] = df.groupby("Symbol")["Close"].shift(1)
df["Previous_Volume"] = df.groupby("Symbol")["Volume"].shift(1)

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

# Target return
df["Target_Return"] = (
    (df["Target_Next_Close"] - df["Close"]) /
    df["Close"]
) * 100

# V3 features
v3_features = [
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

# V4: six strongest features
v4_features = [
    "Daily_Return",
    "Low_Return",
    "High_Return",
    "MA_10_Ratio",
    "Open_Return",
    "MA_5_Ratio"
]

# Remove invalid values
df = df.replace([np.inf, -np.inf], np.nan)

df = df.dropna(
    subset=v3_features + [
        "Target_Return",
        "Target_Next_Date"
    ]
).copy()

# Same chronological split as V3
dates = sorted(df["Date"].unique())

split_index = int(len(dates) * 0.80)
split_date = dates[split_index]

train_df = df[
    df["Target_Next_Date"] < split_date
].copy()

test_df = df[
    df["Date"] >= split_date
].copy()

# Same deterministic samples as V3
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

print("TRAINING RECORDS:", len(train_df))
print("TESTING RECORDS:", len(test_df))
print("Split date:", split_date)

# Prepare target
y_train = train_df["Target_Return"]
y_test = test_df["Target_Return"]

# Baseline: predict zero return
baseline_predictions = np.zeros(len(y_test))

# Load V3 model for comparison
v3_model = joblib.load(
    "models/random_forest_model_v3.pkl"
)

X_test_v3 = test_df[v3_features]
v3_predictions = v3_model.predict(X_test_v3)

# Train V4 using six features
X_train_v4 = train_df[v4_features]
X_test_v4 = test_df[v4_features]

print("\nTraining Random Forest Version 4...")

v4_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=10,
    random_state=42,
    n_jobs=-1
)

v4_model.fit(X_train_v4, y_train)

v4_predictions = v4_model.predict(X_test_v4)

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


# Compare all models
print("\nMODEL COMPARISON")

evaluate_model(
    "BASELINE",
    y_test,
    baseline_predictions
)

evaluate_model(
    "RANDOM FOREST V3",
    y_test,
    v3_predictions
)

evaluate_model(
    "RANDOM FOREST V4",
    y_test,
    v4_predictions
)

# Save V4
joblib.dump(
    v4_model,
    "models/random_forest_model_v4.pkl"
)

print("\nVersion 4 model saved successfully!")
print("Location: models/random_forest_model_v4.pkl")
