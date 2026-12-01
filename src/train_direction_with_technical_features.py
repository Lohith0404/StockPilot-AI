"""
Stage 7: Train direction classifiers using basic + technical indicators.

Input:
  data/processed/stock_model_ready_technical.csv

Outputs (new files; existing models are NOT overwritten):
  models/random_forest_direction_technical.pkl
  models/xgboost_direction_technical.pkl
  reports/technical_direction_model_comparison.csv
  reports/technical_direction_model_details.txt
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "processed" / "stock_model_ready_technical.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

SPLIT_DATE = pd.Timestamp("2025-10-15")
MAX_TRAIN_ROWS = 300_000
MAX_TEST_ROWS = 100_000
RANDOM_STATE = 42
THRESHOLD = 0.10  # Return below -0.10%=DOWN; above +0.10%=UP; otherwise FLAT

FEATURES = [
    # Existing basic features
    "Daily_Return",
    "Open_Return",
    "High_Return",
    "Low_Return",
    "MA_5_Ratio",
    "MA_10_Ratio",
    "Volume_Change",
    "Range_Percent",
    "Volatility_5",
    # New technical features
    "RSI_14",
    "EMA_9_RATIO",
    "EMA_12_RATIO",
    "EMA_21_RATIO",
    "EMA_26_RATIO",
    "MACD_PCT",
    "MACD_SIGNAL_PCT",
    "MACD_HIST_PCT",
    "BB_PERCENT_B",
    "BB_WIDTH_PCT",
    "MOMENTUM_5",
    "MOMENTUM_10",
    "ATR_14_PCT",
    "VOLUME_RATIO_20",
]

LABELS = ["DOWN", "FLAT", "UP"]


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading technical-feature dataset...")
    df = pd.read_csv(DATA_FILE, low_memory=False)

    required = FEATURES + [
        "Date", "Target_Next_Date", "Close", "Target_Next_Close"
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Target_Next_Date"] = pd.to_datetime(
        df["Target_Next_Date"], errors="coerce"
    )
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df["Target_Next_Close"] = pd.to_numeric(
        df["Target_Next_Close"], errors="coerce"
    )

    # Label is based only on the next observed close.
    df["Future_Return_Pct"] = (
        (df["Target_Next_Close"] / df["Close"]) - 1
    ) * 100

    df["Target"] = np.select(
        [
            df["Future_Return_Pct"] < -THRESHOLD,
            df["Future_Return_Pct"] > THRESHOLD,
        ],
        ["DOWN", "UP"],
        default="FLAT",
    )

    # Chronological split. Training labels must also end before test begins.
    train = df[
        (df["Date"] < SPLIT_DATE)
        & (df["Target_Next_Date"] < SPLIT_DATE)
    ].copy()
    test = df[df["Date"] >= SPLIT_DATE].copy()

    # Keep only finite feature rows and valid labels.
    for part_name, part in [("train", train), ("test", test)]:
        part[FEATURES] = part[FEATURES].apply(
            pd.to_numeric, errors="coerce"
        )
        part.replace([np.inf, -np.inf], np.nan, inplace=True)
        part.dropna(subset=FEATURES + ["Target"], inplace=True)
        if part.empty:
            raise ValueError(f"No usable rows remain in {part_name} data.")

    # Deterministic sampling controls memory/runtime while retaining date split.
    if len(train) > MAX_TRAIN_ROWS:
        train = train.sample(
            n=MAX_TRAIN_ROWS, random_state=RANDOM_STATE
        )
    if len(test) > MAX_TEST_ROWS:
        test = test.sample(
            n=MAX_TEST_ROWS, random_state=RANDOM_STATE
        )

    X_train = train[FEATURES].astype("float32")
    X_test = test[FEATURES].astype("float32")
    y_train = train["Target"]
    y_test = test["Target"]

    print(f"Training rows: {len(train):,}")
    print(f"Testing rows:  {len(test):,}")
    print(f"Test period starts: {test['Date'].min().date()}")
    print("\nTraining class distribution:")
    print(y_train.value_counts(normalize=True).reindex(LABELS).round(4))
    print("\nTesting class distribution:")
    print(y_test.value_counts(normalize=True).reindex(LABELS).round(4))

    results = []
    details = []

    def evaluate(name, model, model_path):
        prediction = model.predict(X_test)
        acc = accuracy_score(y_test, prediction)
        bal_acc = balanced_accuracy_score(y_test, prediction)
        macro = f1_score(
            y_test, prediction, labels=LABELS,
            average="macro", zero_division=0
        )
        weighted = f1_score(
            y_test, prediction, labels=LABELS,
            average="weighted", zero_division=0
        )
        report = classification_report(
            y_test, prediction, labels=LABELS,
            zero_division=0, digits=4
        )
        matrix = confusion_matrix(y_test, prediction, labels=LABELS)

        dump(model, model_path)
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Balanced_Accuracy": bal_acc,
            "Macro_F1": macro,
            "Weighted_F1": weighted,
            "Train_Rows": len(train),
            "Test_Rows": len(test),
            "Features": len(FEATURES),
        })
        details.append(
            f"\n{'=' * 65}\n{name}\n"
            f"Accuracy: {acc:.5f}\n"
            f"Balanced accuracy: {bal_acc:.5f}\n"
            f"Macro F1: {macro:.5f}\n"
            f"Weighted F1: {weighted:.5f}\n\n"
            f"Classification report:\n{report}\n"
            f"Confusion matrix (DOWN, FLAT, UP):\n{matrix}\n"
            f"Saved model: {model_path}\n"
        )
        print(f"\n{name}")
        print(f"Accuracy: {acc:.4f} | Balanced accuracy: {bal_acc:.4f}")
        print(f"Macro F1: {macro:.4f} | Weighted F1: {weighted:.4f}")
        print(report)
        print("Confusion matrix (DOWN, FLAT, UP):")
        print(matrix)
        print(f"Saved: {model_path}")

    print("\nTraining Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=18,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    rf.fit(X_train, y_train)
    evaluate(
        "Random Forest + Technical Features",
        rf,
        MODEL_DIR / "random_forest_direction_technical.pkl",
    )

    print("\nTraining XGBoost...")
    try:
        from xgboost import XGBClassifier

        # XGBoost needs integer labels; balanced weights reduce majority bias.
        label_to_int = {label: i for i, label in enumerate(LABELS)}
        y_train_int = y_train.map(label_to_int)
        y_test_int = y_test.map(label_to_int)
        weights = compute_sample_weight("balanced", y_train_int)

        xgb = XGBClassifier(
            n_estimators=350,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softmax",
            num_class=3,
            eval_metric="mlogloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        xgb.fit(X_train, y_train_int, sample_weight=weights)

        # Evaluate using string labels to keep report ordering consistent.
        class XGBStringLabelAdapter:
            def __init__(self, fitted_model):
                self.fitted_model = fitted_model

            def predict(self, values):
                predicted = self.fitted_model.predict(values)
                return np.array([LABELS[int(v)] for v in predicted])

        evaluate(
            "XGBoost + Technical Features",
            XGBStringLabelAdapter(xgb),
            MODEL_DIR / "xgboost_direction_technical.pkl",
        )
    except ImportError:
        print("XGBoost is not installed; skipped XGBoost training.")
        print("Install it with: pip install xgboost")

    report_df = pd.DataFrame(results).sort_values(
        ["Macro_F1", "Balanced_Accuracy"], ascending=False
    )
    report_path = REPORT_DIR / "technical_direction_model_comparison.csv"
    report_df.to_csv(report_path, index=False)

    details_path = REPORT_DIR / "technical_direction_model_details.txt"
    details_path.write_text("\n".join(details), encoding="utf-8")

    print("\nMODEL COMPARISON (macro F1 and balanced accuracy are important)")
    print(report_df.to_string(index=False))
    print(f"\nSaved comparison: {report_path}")
    print(f"Saved detailed results: {details_path}")
    print("\nExisting model files were not overwritten.")


if __name__ == "__main__":
    main()
