
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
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
# 1. SETTINGS
# ==================================================

INPUT_FILE = "data/processed/stock_model_ready_technical.csv"
SPLIT_DATE = pd.Timestamp("2025-10-15")

TRAIN_LIMIT = 300_000
TEST_LIMIT = 100_000
CHUNK_SIZE = 100_000

LABELS = ["DOWN", "FLAT", "UP"]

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

REQUIRED = FEATURES + [
    "Date",
    "Target_Next_Date",
    "Target_Next_Close"
]

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

rng = np.random.default_rng(42)


# ==================================================
# 2. RANDOM SAMPLING FUNCTION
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

    return (
        combined.nsmallest(limit, "_random")
        .reset_index(drop=True)
    )


# ==================================================
# 3. READ LARGE DATASET IN CHUNKS
# ==================================================

print("\nSTAGE 7: IMPROVED MODEL TRAINING")
print("=" * 50)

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

    # Calculate future percentage return
    with np.errstate(divide="ignore", invalid="ignore"):
        chunk["Future_Return_Pct"] = (
            (chunk["Target_Next_Close"] / chunk["Close"]) - 1
        ) * 100

    chunk.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    chunk.dropna(
        subset=[
            "Date",
            "Target_Next_Date",
            "Close",
            "Target_Next_Close",
            "Future_Return_Pct"
        ],
        inplace=True
    )

    # Create prediction labels
    chunk["Label"] = np.select(
        [
            chunk["Future_Return_Pct"] < -0.10,
            chunk["Future_Return_Pct"] > 0.10
        ],
        ["DOWN", "UP"],
        default="FLAT"
    )

    # Chronological training data
    train_part = chunk[
        (chunk["Date"] < SPLIT_DATE) &
        (chunk["Target_Next_Date"] < SPLIT_DATE)
    ][FEATURES + ["Label"]]

    # Chronological testing data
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
    raise ValueError(
        "Training or testing data is empty. Check dataset dates."
    )

train_sample.drop(
    columns="_random",
    inplace=True
)

test_sample.drop(
    columns="_random",
    inplace=True
)

X_train = train_sample[FEATURES]
X_test = test_sample[FEATURES]

y_train = train_sample["Label"]
y_test = test_sample["Label"]

print("\nDATASET SUMMARY")
print("-" * 40)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())

if set(y_train.unique()) != set(LABELS):
    raise ValueError(
        "Training sample must contain DOWN, FLAT and UP classes."
    )

if set(y_test.unique()) != set(LABELS):
    raise ValueError(
        "Testing sample must contain DOWN, FLAT and UP classes."
    )


# ==================================================
# 5. RANDOM FOREST MODEL
# ==================================================

print("\nTRAINING RANDOM FOREST...")
print("-" * 40)

rf_pipeline = Pipeline([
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

rf_pipeline.fit(X_train, y_train)

print("Random Forest training completed!")


# ==================================================
# 6. XGBOOST MODEL
# ==================================================

print("\nTRAINING XGBOOST...")
print("-" * 40)

label_to_id = {
    "DOWN": 0,
    "FLAT": 1,
    "UP": 2
}

y_train_xgb = y_train.map(label_to_id)
y_test_xgb = y_test.map(label_to_id)

xgb_pipeline = Pipeline([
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

xgb_pipeline.fit(
    X_train,
    y_train_xgb,
    classifier__sample_weight=weights
)

print("XGBoost training completed!")


# ==================================================
# 7. MODEL EVALUATION
# ==================================================

results = []
details = []

models = {
    "Random Forest": (rf_pipeline, False),
    "XGBoost": (xgb_pipeline, True)
}

for name, (model, is_xgb) in models.items():

    print("\nEVALUATING:", name)
    print("-" * 40)

    predictions = model.predict(X_test)

    if is_xgb:
        predictions = pd.Series(predictions).map({
            0: "DOWN",
            1: "FLAT",
            2: "UP"
        }).to_numpy()

        actual_labels = y_test_xgb.map({
            0: "DOWN",
            1: "FLAT",
            2: "UP"
        })

    else:
        actual_labels = y_test

    accuracy = accuracy_score(
        actual_labels,
        predictions
    )

    balanced = balanced_accuracy_score(
        actual_labels,
        predictions
    )

    macro_f1 = f1_score(
        actual_labels,
        predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        actual_labels,
        predictions,
        average="weighted",
        zero_division=0
    )

    report = classification_report(
        actual_labels,
        predictions,
        labels=LABELS,
        zero_division=0
    )

    matrix = confusion_matrix(
        actual_labels,
        predictions,
        labels=LABELS
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Balanced_Accuracy": balanced,
        "Macro_F1": macro_f1,
        "Weighted_F1": weighted_f1
    })

    details.append(
        f"\n{name}\n"
        f"Accuracy: {accuracy:.4f}\n"
        f"Balanced Accuracy: {balanced:.4f}\n"
        f"Macro F1: {macro_f1:.4f}\n"
        f"Weighted F1: {weighted_f1:.4f}\n"
        f"Classification Report:\n{report}\n"
        f"Confusion Matrix:\n{matrix}\n"
    )

    print(f"Accuracy: {accuracy:.2%}")
    print(f"Balanced Accuracy: {balanced:.2%}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    print("\nClassification Report:")
    print(report)

    print("Confusion Matrix:")
    print(matrix)


# ==================================================
# 8. SAVE NEW MODELS
# ==================================================

print("\nSAVING NEW MODELS...")

joblib.dump(
    {
        "model": rf_pipeline,
        "features": FEATURES,
        "labels": LABELS
    },
    "models/random_forest_direction_technical.pkl"
)

joblib.dump(
    {
        "model": xgb_pipeline,
        "features": FEATURES,
        "labels": LABELS,
        "label_to_id": label_to_id
    },
    "models/xgboost_direction_technical.pkl"
)


# ==================================================
# 9. SAVE REPORTS
# ==================================================

comparison = pd.DataFrame(results)

comparison.to_csv(
    "reports/technical_direction_model_comparison.csv",
    index=False
)

with open(
    "reports/technical_direction_model_details.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "\n".join(details)
    )


# ==================================================
# 10. FINAL RESULT
# ==================================================

print("\n" + "=" * 50)
print("STAGE 7 TRAINING COMPLETED SUCCESSFULLY")
print("=" * 50)

print("\nMODEL COMPARISON:")
print(comparison.to_string(index=False))

print("\nNEW MODEL FILES:")
print("models/random_forest_direction_technical.pkl")
print("models/xgboost_direction_technical.pkl")

print("\nREPORT FILES:")
print("reports/technical_direction_model_comparison.csv")
print("reports/technical_direction_model_details.txt")

print("\nSTAGE 7 COMPLETED!")
