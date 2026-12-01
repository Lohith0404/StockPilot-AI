import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, classification_report, confusion_matrix

warnings.filterwarnings("ignore", category=UserWarning)

DATA_PATH = "data/processed/stock_model_ready.csv"
MODEL_DIR = "models"
REPORT_DIR = "reports"
RANDOM_STATE = 42
MAX_TRAIN_ROWS = 300_000
MAX_TEST_ROWS = 100_000
FLAT_THRESHOLD = 0.10  # absolute next-observation return (%)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

print("Loading model-ready dataset...")
df = pd.read_csv(DATA_PATH, parse_dates=["Date", "Target_Next_Date"])
df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

# Features use information available at the end of the current trading day.
g = df.groupby("Symbol", sort=False)
prev_close = g["Close"].shift(1)
prev_volume = g["Volume"].shift(1)

df["Open_Return"] = (df["Open"] / prev_close - 1) * 100
df["High_Return"] = (df["High"] / prev_close - 1) * 100
df["Low_Return"] = (df["Low"] / prev_close - 1) * 100
df["MA_5_Ratio"] = (df["MA_5"] / df["Close"] - 1) * 100
df["MA_10_Ratio"] = (df["MA_10"] / df["Close"] - 1) * 100
df["Volume_Change"] = (df["Volume"] / prev_volume.replace(0, np.nan) - 1) * 100
df["Range_Percent"] = (df["High"] - df["Low"]) / df["Close"] * 100
df["Target_Return"] = (df["Target_Next_Close"] / df["Close"] - 1) * 100

FEATURES = [
    "Daily_Return", "Open_Return", "High_Return", "Low_Return",
    "MA_5_Ratio", "MA_10_Ratio", "Volume_Change",
    "Range_Percent", "Volatility_5"
]

df[FEATURES + ["Target_Return"]] = df[FEATURES + ["Target_Return"]].replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=FEATURES + ["Target_Return", "Target_Next_Date"]).copy()
df = df[(df["Target_Gap_Days"] >= 1) & (df["Target_Gap_Days"] <= 7)]

# Global chronological split; training labels must end before test begins.
dates = np.sort(df["Date"].dropna().unique())
if len(dates) < 10:
    raise ValueError("Not enough unique dates to create a reliable chronological split.")
split_date = pd.Timestamp(dates[int(len(dates) * 0.80)])
train = df[df["Target_Next_Date"] < split_date].copy()
test = df[df["Date"] >= split_date].copy()
if train.empty or test.empty:
    raise ValueError("Train or test set is empty. Check dataset dates and target dates.")

# Deterministic caps keep training practical on this large multi-stock dataset.
if len(train) > MAX_TRAIN_ROWS:
    train = train.sample(n=MAX_TRAIN_ROWS, random_state=RANDOM_STATE)
if len(test) > MAX_TEST_ROWS:
    test = test.sample(n=MAX_TEST_ROWS, random_state=RANDOM_STATE)

X_train = train[FEATURES].astype("float32")
y_train = train["Target_Return"].astype("float32")
X_test = test[FEATURES].astype("float32")
y_test = test["Target_Return"].astype("float32")

def direction(values):
    values = np.asarray(values)
    return np.where(values > FLAT_THRESHOLD, "UP", np.where(values < -FLAT_THRESHOLD, "DOWN", "FLAT"))

def evaluate(name, actual, predicted):
    actual_dir = direction(actual)
    pred_dir = direction(predicted)
    result = {
        "model": name,
        "MAE_return_pct": float(mean_absolute_error(actual, predicted)),
        "RMSE_return_pct": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
        "direction_accuracy": float(accuracy_score(actual_dir, pred_dir)),
        "flat_threshold_pct": FLAT_THRESHOLD,
    }
    print("\n" + name)
    print("MAE (% return points):", round(result["MAE_return_pct"], 5))
    print("RMSE (% return points):", round(result["RMSE_return_pct"], 5))
    print("R2:", round(result["R2"], 5))
    print("UP/DOWN/FLAT accuracy:", round(result["direction_accuracy"] * 100, 2), "%")
    print("Direction report:\n", classification_report(actual_dir, pred_dir, labels=["DOWN", "FLAT", "UP"], zero_division=0))
    print("Confusion matrix (DOWN, FLAT, UP):\n", confusion_matrix(actual_dir, pred_dir, labels=["DOWN", "FLAT", "UP"]))
    return result

print("\nTRAINING SET:", len(train))
print("TEST SET:", len(test))
print("TEST START DATE:", split_date.date())
print("Features:", FEATURES)

results = []
baseline_pred = np.zeros(len(y_test), dtype="float32")
results.append(evaluate("Zero-return baseline", y_test, baseline_pred))

print("\nTraining Random Forest...")
rf = RandomForestRegressor(
    n_estimators=250, max_depth=14, min_samples_leaf=20,
    max_features=0.8, random_state=RANDOM_STATE, n_jobs=-1
)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
results.append(evaluate("Random Forest", y_test, rf_pred))
joblib.dump({"model": rf, "features": FEATURES, "flat_threshold_pct": FLAT_THRESHOLD}, os.path.join(MODEL_DIR, "random_forest_adjusted.pkl"))

# XGBoost is optional; continue with Random Forest if it is not installed.
try:
    from xgboost import XGBRegressor
    print("\nTraining XGBoost...")
    xgb = XGBRegressor(
        n_estimators=400, max_depth=6, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=2,
        objective="reg:squarederror", random_state=RANDOM_STATE,
        n_jobs=-1, tree_method="hist"
    )
    xgb.fit(X_train, y_train)
    xgb_pred = xgb.predict(X_test)
    results.append(evaluate("XGBoost", y_test, xgb_pred))
    joblib.dump({"model": xgb, "features": FEATURES, "flat_threshold_pct": FLAT_THRESHOLD}, os.path.join(MODEL_DIR, "xgboost_adjusted.pkl"))
except ImportError:
    print("\nXGBoost is not installed; skipped. Random Forest results are still saved.")

results_df = pd.DataFrame(results).sort_values("MAE_return_pct")
results_df.to_csv(os.path.join(REPORT_DIR, "model_comparison_adjusted.csv"), index=False)
with open(os.path.join(REPORT_DIR, "training_summary_adjusted.json"), "w", encoding="utf-8") as f:
    json.dump({"split_date": str(split_date.date()), "train_rows": len(train), "test_rows": len(test), "features": FEATURES, "results": results}, f, indent=2)

print("\nMODEL COMPARISON (lower MAE/RMSE is better; higher R2/direction accuracy is better)")
print(results_df.to_string(index=False))
print("\nSaved models in:", MODEL_DIR)
print("Saved reports in:", REPORT_DIR)
