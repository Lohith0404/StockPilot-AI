
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load the model-ready dataset
df = pd.read_csv("data/processed/stock_model_ready.csv")

df["Date"] = pd.to_datetime(df["Date"])

print("Dataset loaded:", len(df), "records")

# 2. Create the target: next session's percentage return
df["Target_Return"] = (
    (df["Target_Next_Close"] - df["Close"])
    / df["Close"]
) * 100

# 3. Select input features
features = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "Turnover",
    "Number_of_Trades",
    "Daily_Return",
    "Price_Change",
    "Price_Range",
    "MA_5",
    "MA_10",
    "Volatility_5"
]

X = df[features]
y = df["Target_Return"]

# 4. Split by date (older dates for training, newer dates for testing)
dates = sorted(df["Date"].unique())
split_position = int(len(dates) * 0.80)
split_date = dates[split_position]

train_mask = df["Date"] < split_date
test_mask = df["Date"] >= split_date

X_train = X[train_mask]
y_train = y[train_mask]

X_test = X[test_mask]
y_test = y[test_mask]

print("Training period ends before:", split_date)
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 5. Use manageable samples for the first experiment
if len(X_train) > 300000:
    train_sample = X_train.sample(n=300000, random_state=42)
    y_train_sample = y_train.loc[train_sample.index]
else:
    train_sample = X_train
    y_train_sample = y_train

if len(X_test) > 100000:
    test_sample = X_test.sample(n=100000, random_state=42)
    y_test_sample = y_test.loc[test_sample.index]
else:
    test_sample = X_test
    y_test_sample = y_test

print("Sample training records:", len(train_sample))
print("Sample testing records:", len(test_sample))

# 6. Create the Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

# 7. Train the model
print("\nTraining Random Forest model...")

model.fit(train_sample, y_train_sample)

print("Model training completed!")

# 8. Make predictions
predictions = model.predict(test_sample)

# 9. Evaluate the model
mae = mean_absolute_error(y_test_sample, predictions)
rmse = np.sqrt(mean_squared_error(y_test_sample, predictions))
r2 = r2_score(y_test_sample, predictions)

print("\nMODEL PERFORMANCE")
print("-------------------------")
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))

# 10. Save the trained model
Path("models").mkdir(exist_ok=True)

joblib.dump(
    {"model": model, "features": features},
    "models/random_forest_model.pkl"
)

print("\nModel saved successfully!")
print("Location: models/random_forest_model.pkl")
