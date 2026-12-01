
import os
import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.utils.class_weight import compute_sample_weight

from xgboost import XGBClassifier


# ==================================================
# 1. CONFIGURATION
# ==================================================

INPUT_FILE = "data/processed/stock_model_ready_technical.csv"
SPLIT_DATE = pd.Timestamp("2025-10-15")

TRAIN_LIMIT = 300_000
TEST_LIMIT = 100_000
CHUNK_SIZE = 100_000

LABELS = ["DOWN", "FLAT", "UP"]

rng = np.random.default_rng(42)


# Original 25 features
FEATURES = [
    "Open", "High", "Low", "Close", "Volume",
    "Daily_Return", "Price_Change", "Price_Range",
    "MA_5", "MA_10", "Volatility_5",
    "RSI_14",
    "EMA_9_RATIO", "EMA_12_RATIO",
    "EMA_21_RATIO", "EMA_26_RATIO",
    "MACD_PCT", "MACD_SIGNAL_PCT", "MACD_HIST_PCT",
    "BB_PERCENT_B", "BB_WIDTH_PCT",
    "MOMENTUM_5", "MOMENTUM_10",
    "ATR_14_PCT", "VOLUME_RATIO_20"
]


# Experiment B: Remove five features
REMOVED_FEATURES = [
    "MACD_PCT",
    "MACD_SIGNAL_PCT",
    "EMA_26_RATIO",
    "EMA_21_RATIO",
    "MACD_HIST_PCT"
]

REDUCED_FEATURES = [
    feature for feature in FEATURES
    if feature not in REMOVED_FEATURES
]

if len(FEATURES) != 25 or len(REDUCED_FEATURES) != 20:
    raise ValueError("Feature count validation failed.")

REQUIRED = FEATURES + [
    "Date",
    "Target_Next_Date",
    "Target_Next_Close"
]

LABEL_TO_ID = {
    "DOWN": 0,
    "FLAT": 1,
    "UP": 2
}

ID_TO_LABEL = {
    0: "DOWN",
    1: "FLAT",
    2: "UP"
}


# ==================================================
# 2. SAMPLING FUNCTION
# ==================================================

def update_sample(current, new_data, limit):

    if new_data.empty:
        return current

    new_data = new_data.copy()
    new_data["_random"] = rng.random(len(new_data))

    combined = pd.concat(
        [current, new_data],
        ignore_index=True
    )

    sampled = combined.nsmallest(
        limit, "_random"
    )

    return sampled.reset_index(drop=True)


# ==================================================
# 3. READ DATASET IN CHUNKS
# ==================================================

print("\nSTAGE 8.4: EXPERIMENT B - 20 FEATURE REDUCTION")
print("=" * 60)

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(INPUT_FILE)

train_sample = pd.DataFrame()
test_sample = pd.DataFrame()

print("\nReading dataset in chunks...")

for chunk_no, chunk in enumerate(
    pd.read_csv(
        INPUT_FILE,
        usecols=REQUIRED,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ),
    start=1
):

    chunk["Date"] = pd.to_datetime(
        chunk["Date"], errors="coerce"
    )

    chunk["Target_Next_Date"] = pd.to_datetime(
        chunk["Target_Next_Date"], errors="coerce"
    )

    for col in FEATURES + ["Target_Next_Close"]:
        chunk[col] = pd.to_numeric(
            chunk[col], errors="coerce"
        )

    with np.errstate(divide="ignore", invalid="ignore"):

        chunk["Future_Return_Pct"] = (
            (chunk["Target_Next_Close"] / chunk["Close"]) - 1
        ) * 100

    chunk = chunk.replace(
        [np.inf, -np.inf],
        np.nan
    )

    chunk = chunk.dropna(
        subset=[
            "Date",
            "Target_Next_Date",
            "Close",
            "Target_Next_Close",
            "Future_Return_Pct"
        ]
    )

    chunk["Label"] = np.select(
        [
            chunk["Future_Return_Pct"] < -0.10,
            chunk["Future_Return_Pct"] > 0.10
        ],
        ["DOWN", "UP"],
        default="FLAT"
    )

    train_part = chunk[
        (chunk["Date"] < SPLIT_DATE) &
        (chunk["Target_Next_Date"] < SPLIT_DATE)
    ][FEATURES + ["Label"]]

    test_part = chunk[
        (chunk["Date"] >= SPLIT_DATE) &
        (chunk["Target_Next_Date"] >= SPLIT_DATE)
    ][FEATURES + ["Label"]]

    train_sample = update_sample(
        train_sample,
        train_part,
        TRAIN_LIMIT
    )

    test_sample = update_sample(
        test_sample,
        test_part,
        TEST_LIMIT
    )

    print(
        f"Chunk {chunk_no} completed | "
        f"Train: {len(train_sample)} | "
        f"Test: {len(test_sample)}"
    )


# ==================================================
# 4. PREPARE TRAINING AND TESTING DATA
# ==================================================

if train_sample.empty or test_sample.empty:
    raise ValueError("Training or testing sample is empty.")

train_sample = train_sample.drop(columns="_random")
test_sample = test_sample.drop(columns="_random")

X_train = train_sample[FEATURES]
X_test = test_sample[FEATURES]

X_train_reduced = train_sample[REDUCED_FEATURES]
X_test_reduced = test_sample[REDUCED_FEATURES]

y_train = train_sample["Label"]
y_test = test_sample["Label"]

print("\nDATASET SUMMARY")
print("-" * 45)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Original features:", len(FEATURES))
print("Reduced features:", len(REDUCED_FEATURES))

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())

if set(y_train.unique()) != set(LABELS):
    raise ValueError("Training sample is missing a class.")

if set(y_test.unique()) != set(LABELS):
    raise ValueError("Testing sample is missing a class.")


# ==================================================
# 5. LOAD EXISTING STAGE 7 MODELS
# ==================================================

print("\nLOADING STAGE 7 BASELINE MODELS...")
print("-" * 45)

rf_baseline_data = joblib.load(
    "models/random_forest_direction_technical.pkl"
)

xgb_baseline_data = joblib.load(
    "models/xgboost_direction_technical.pkl"
)

if rf_baseline_data["features"] != FEATURES:
    raise ValueError("Random Forest baseline feature list mismatch.")

if xgb_baseline_data["features"] != FEATURES:
    raise ValueError("XGBoost baseline feature list mismatch.")

rf_baseline = rf_baseline_data["model"]
xgb_baseline = xgb_baseline_data["model"]

print("Stage 7 baseline models loaded.")


# ==================================================
# 6. TRAIN REDUCED RANDOM FOREST
# ==================================================

print("\nTRAINING REDUCED RANDOM FOREST...")
print("-" * 45)

rf_reduced = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "classifier",
        RandomForestClassifier(
            n_estimators=300,
            max_depth=18,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42
        )
    )
])

rf_reduced.fit(
    X_train_reduced,
    y_train
)

print("Reduced Random Forest training completed.")


# ==================================================
# 7. TRAIN REDUCED XGBOOST
# ==================================================

print("\nTRAINING REDUCED XGBOOST...")
print("-" * 45)

y_train_xgb = y_train.map(LABEL_TO_ID)

xgb_reduced = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "classifier",
        XGBClassifier(
            n_estimators=350,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=42
        )
    )
])

weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train_xgb
)

xgb_reduced.fit(
    X_train_reduced,
    y_train_xgb,
    classifier__sample_weight=weights
)

print("Reduced XGBoost training completed.")


# ==================================================
# 8. EVALUATE ALL FOUR MODELS
# ==================================================

print("\nMODEL EVALUATION")
print("=" * 60)

models = [
    (
        "Random Forest - Baseline 25",
        rf_baseline,
        X_test,
        False
    ),
    (
        "Random Forest - Reduced 20",
        rf_reduced,
        X_test_reduced,
        False
    ),
    (
        "XGBoost - Baseline 25",
        xgb_baseline,
        X_test,
        True
    ),
    (
        "XGBoost - Reduced 20",
        xgb_reduced,
        X_test_reduced,
        True
    )
]

results = []
details = []

for name, model, test_features, is_xgb in models:

    print(f"\nEvaluating: {name}")

    predictions = model.predict(test_features)

    if is_xgb:
        predictions = pd.Series(predictions).map(
            ID_TO_LABEL
        ).to_numpy()

    actual = y_test

    accuracy = accuracy_score(actual, predictions)

    balanced = balanced_accuracy_score(
        actual, predictions
    )

    macro_f1 = f1_score(
        actual,
        predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        actual,
        predictions,
        average="weighted",
        zero_division=0
    )

    report = classification_report(
        actual,
        predictions,
        labels=LABELS,
        zero_division=0
    )

    matrix = confusion_matrix(
        actual,
        predictions,
        labels=LABELS
    )

    results.append({
        "Model": name,
        "Features": len(test_features.columns),
        "Accuracy": accuracy,
        "Balanced_Accuracy": balanced,
        "Macro_F1": macro_f1,
        "Weighted_F1": weighted_f1
    })

    details.append(
        f"\n{name}\n"
        f"{'=' * 45}\n"
        f"Accuracy: {accuracy:.4f}\n"
        f"Balanced Accuracy: {balanced:.4f}\n"
        f"Macro F1: {macro_f1:.4f}\n"
        f"Weighted F1: {weighted_f1:.4f}\n\n"
        f"Classification Report:\n{report}\n"
        f"Confusion Matrix (DOWN, FLAT, UP):\n{matrix}\n"
    )

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")


# ==================================================
# 9. SAVE EXPERIMENT B MODELS AND REPORTS
# ==================================================

os.makedirs("models/experiments", exist_ok=True)
os.makedirs("reports", exist_ok=True)

joblib.dump(
    {
        "model": rf_reduced,
        "features": REDUCED_FEATURES,
        "labels": LABELS
    },
    "models/experiments/random_forest_20_features.pkl"
)

joblib.dump(
    {
        "model": xgb_reduced,
        "features": REDUCED_FEATURES,
        "labels": LABELS,
        "label_to_id": LABEL_TO_ID
    },
    "models/experiments/xgboost_20_features.pkl"
)

results_df = pd.DataFrame(results)

results_df.to_csv(
    "reports/feature_reduction_20_comparison.csv",
    index=False
)

with open(
    "reports/feature_reduction_20_details.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "STAGE 8.4 - EXPERIMENT B: 20 FEATURE REDUCTION\n"
    )

    file.write("=" * 60 + "\n\n")

    file.write(
        f"Original features: {len(FEATURES)}\n"
    )

    file.write(
        f"Reduced features: {len(REDUCED_FEATURES)}\n\n"
    )

    file.write("Removed features:\n")

    for feature in REMOVED_FEATURES:
        file.write(feature + "\n")

    file.write("\nRetained features:\n")

    for feature in REDUCED_FEATURES:
        file.write(feature + "\n")

    file.write("\n" + results_df.to_string(index=False))

    for detail in details:
        file.write("\n" + detail + "\n")


print("\nFINAL COMPARISON")
print("=" * 75)
print(results_df.to_string(index=False))

print("\nEXPERIMENT B COMPLETED!")
print("Models saved in: models/experiments/")
print("Comparison saved in: reports/feature_reduction_20_comparison.csv")
print("Details saved in: reports/feature_reduction_20_details.txt")
