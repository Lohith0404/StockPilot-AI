import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score
)
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

DATA_PATH = "data/processed/stock_model_ready.csv"
MODEL_DIR = "models"
REPORT_DIR = "reports"
RANDOM_STATE = 42
MAX_TRAIN_ROWS = 300_000
MAX_TEST_ROWS = 100_000

# A next-observation return above +0.10% is UP;
# below -0.10% is DOWN; otherwise it is FLAT.
FLAT_THRESHOLD = 0.10
CLASSES = ["DOWN", "FLAT", "UP"]

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

print("Loading model-ready dataset...")
df = pd.read_csv(DATA_PATH, parse_dates=["Date", "Target_Next_Date"])
df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

# Features available at the end of the current observation.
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

FEATURES = [
    "Daily_Return", "Open_Return", "High_Return", "Low_Return",
    "MA_5_Ratio", "MA_10_Ratio", "Volume_Change",
    "Range_Percent", "Volatility_5"
]

# Create the class label from the future target, never use it as a feature.
target_return = (df["Target_Next_Close"] / df["Close"] - 1) * 100
df["Direction"] = np.select(
    [target_return < -FLAT_THRESHOLD, target_return > FLAT_THRESHOLD],
    ["DOWN", "UP"],
    default="FLAT"
)

df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=FEATURES + ["Direction", "Target_Next_Date"]).copy()
df = df[(df["Target_Gap_Days"] >= 1) & (df["Target_Gap_Days"] <= 7)].copy()

# Chronological split. Training labels must be fully known before test starts.
dates = np.sort(df["Date"].dropna().unique())
if len(dates) < 10:
    raise ValueError("Not enough unique dates for chronological splitting.")

split_date = pd.Timestamp(dates[int(len(dates) * 0.80)])
train = df[df["Target_Next_Date"] < split_date].copy()
test = df[df["Date"] >= split_date].copy()

if train.empty or test.empty:
    raise ValueError("Train or test set is empty.")

# Deterministic caps for manageable runtime.
if len(train) > MAX_TRAIN_ROWS:
    train = train.sample(n=MAX_TRAIN_ROWS, random_state=RANDOM_STATE)
if len(test) > MAX_TEST_ROWS:
    test = test.sample(n=MAX_TEST_ROWS, random_state=RANDOM_STATE)

X_train = train[FEATURES].astype("float32")
X_test = test[FEATURES].astype("float32")
y_train = train["Direction"].astype(str)
y_test = test["Direction"].astype(str)

print("\nTRAIN ROWS:", len(train))
print("TEST ROWS:", len(test))
print("TEST START DATE:", split_date.date())
print("\nTRAIN CLASS DISTRIBUTION:")
print(y_train.value_counts(normalize=True).mul(100).round(2).astype(str) + "%")
print("\nTEST CLASS DISTRIBUTION:")
print(y_test.value_counts(normalize=True).mul(100).round(2).astype(str) + "%")

def evaluate(name, actual, predicted):
    result = {
        "model": name,
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, labels=CLASSES, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(actual, predicted, labels=CLASSES, average="weighted", zero_division=0)),
    }
    print("\n" + name)
    print("Accuracy:", round(result["accuracy"] * 100, 2), "%")
    print("Balanced accuracy:", round(result["balanced_accuracy"] * 100, 2), "%")
    print("Macro F1:", round(result["macro_f1"], 4))
    print("Weighted F1:", round(result["weighted_f1"], 4))
    print("\nClassification report:")
    print(classification_report(actual, predicted, labels=CLASSES, zero_division=0))
    print("Confusion matrix (DOWN, FLAT, UP):")
    print(confusion_matrix(actual, predicted, labels=CLASSES))
    return result

results = []

# Majority-class baseline: always predict the most common training class.
majority_class = y_train.mode().iloc[0]
baseline_pred = np.full(len(y_test), majority_class, dtype=object)
results.append(evaluate("Majority-class baseline", y_test, baseline_pred))

print("\nTraining Random Forest classifier...")
rf = RandomForestClassifier(
    n_estimators=250,
    max_depth=14,
    min_samples_leaf=20,
    max_features=0.8,
    class_weight="balanced_subsample",
    random_state=RANDOM_STATE,
    n_jobs=-1
)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
results.append(evaluate("Random Forest classifier", y_test, rf_pred))
joblib.dump(
    {"model": rf, "features": FEATURES, "classes": CLASSES,
     "flat_threshold_pct": FLAT_THRESHOLD},
    os.path.join(MODEL_DIR, "random_forest_direction.pkl")
)

try:
    from xgboost import XGBClassifier
    print("\nTraining XGBoost classifier...")
    # Encode labels consistently: DOWN=0, FLAT=1, UP=2.
    label_map = {"DOWN": 0, "FLAT": 1, "UP": 2}
    y_train_encoded = y_train.map(label_map).astype("int32")
    y_test_encoded = y_test.map(label_map).astype("int32")
    weights = compute_sample_weight(class_weight="balanced", y=y_train_encoded)

    xgb = XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist"
    )
    xgb.fit(X_train, y_train_encoded, sample_weight=weights)
    xgb_pred_encoded = xgb.predict(X_test)
    reverse_map = {v: k for k, v in label_map.items()}
    xgb_pred = pd.Series(xgb_pred_encoded).map(reverse_map).to_numpy()
    results.append(evaluate("XGBoost classifier", y_test, xgb_pred))
    joblib.dump(
        {"model": xgb, "features": FEATURES, "classes": CLASSES,
         "label_map": label_map, "flat_threshold_pct": FLAT_THRESHOLD},
        os.path.join(MODEL_DIR, "xgboost_direction.pkl")
    )
except ImportError:
    print("\nXGBoost is not installed; skipped.")

comparison = pd.DataFrame(results).sort_values(
    ["macro_f1", "balanced_accuracy"], ascending=False
)
comparison.to_csv(
    os.path.join(REPORT_DIR, "direction_model_comparison.csv"), index=False
)

with open(os.path.join(REPORT_DIR, "direction_training_summary.json"),
          "w", encoding="utf-8") as f:
    json.dump({
        "split_date": str(split_date.date()),
        "train_rows": len(train),
        "test_rows": len(test),
        "features": FEATURES,
        "flat_threshold_pct": FLAT_THRESHOLD,
        "majority_baseline_class": majority_class,
        "results": results
    }, f, indent=2)

print("\nMODEL COMPARISON (macro F1 and balanced accuracy matter for imbalanced classes)")
print(comparison.to_string(index=False))
print("\nSaved models in:", MODEL_DIR)
print("Saved report:", os.path.join(REPORT_DIR, "direction_model_comparison.csv"))
