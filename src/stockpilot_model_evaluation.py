
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from stockpilot_model_engine import (
    MODEL_REGISTRY,
    load_model,
    normalize_prediction,
)


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "stock_model_ready_technical.csv"
)

REPORT_DIR = ROOT / "reports"

SPLIT_DATE = "2025-10-15"
FLAT_THRESHOLD_PCT = 0.10

TEST_SAMPLE_LIMIT = 100_000
CHUNK_SIZE = 100_000

CLASS_NAMES = ["DOWN", "FLAT", "UP"]


def get_test_features():
    """Get the feature columns required by technical models."""

    features = set()

    for name, (path, _) in MODEL_REGISTRY.items():

        if "9 Features" in name:
            continue

        package = load_model(path)

        features.update(package["features"])

    return sorted(features)


def create_target(data):
    """Create DOWN, FLAT and UP labels from next observed close."""

    current = pd.to_numeric(
        data["Close"], errors="coerce"
    )

    future = pd.to_numeric(
        data["Target_Next_Close"], errors="coerce"
    )

    returns = (future / current - 1) * 100

    labels = np.where(
        returns < -FLAT_THRESHOLD_PCT,
        "DOWN",
        np.where(
            returns > FLAT_THRESHOLD_PCT,
            "UP",
            "FLAT",
        ),
    )

    return pd.Series(labels, index=data.index)


def load_common_test_sample():
    """
    Load one common chronological test sample.

    Random-key sampling keeps the sample reproducible
    and gives every eligible row an equal chance.
    """

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    features = get_test_features()

    required_columns = [
        "Date",
        "Target_Next_Date",
        "Close",
        "Target_Next_Close",
    ] + features

    rng = np.random.default_rng(42)

    sample = pd.DataFrame()

    rows_seen = 0

    for chunk in pd.read_csv(
        DATA_FILE,
        usecols=required_columns,
        chunksize=CHUNK_SIZE,
        low_memory=False,
    ):

        chunk["Date"] = pd.to_datetime(
            chunk["Date"], errors="coerce"
        )

        chunk["Target_Next_Date"] = pd.to_datetime(
            chunk["Target_Next_Date"], errors="coerce"
        )

        mask = (
            (chunk["Date"] >= SPLIT_DATE)
            & (chunk["Target_Next_Date"] >= SPLIT_DATE)
        )

        chunk = chunk.loc[mask].copy()

        if chunk.empty:
            continue

        chunk["Target"] = create_target(chunk)

        chunk = chunk.dropna(
            subset=[
                "Close",
                "Target_Next_Close",
                "Target",
            ]
        )

        if chunk.empty:
            continue

        for column in features:
            chunk[column] = pd.to_numeric(
                chunk[column], errors="coerce"
            )

        chunk = chunk.replace(
            [np.inf, -np.inf], np.nan
        )

        chunk = chunk.dropna(
            subset=features
        )

        if chunk.empty:
            continue

        rows_seen += len(chunk)

        chunk["_sample_key"] = rng.random(
            len(chunk)
        )

        sample = pd.concat(
            [sample, chunk],
            ignore_index=True,
        )

        if len(sample) > TEST_SAMPLE_LIMIT:
            sample = sample.nlargest(
                TEST_SAMPLE_LIMIT,
                "_sample_key",
            )

    if sample.empty:
        raise ValueError(
            "No eligible test rows were found. "
            "Check the dataset and split date."
        )

    sample = sample.drop(
        columns=["_sample_key"]
    ).reset_index(drop=True)

    print("Eligible test rows:", rows_seen)
    print("Selected common test rows:", len(sample))

    return sample


def evaluate_one_model(name, model_path, data):
    """Evaluate one saved classifier."""

    package = load_model(model_path)

    features = package["features"]

    X = data[features].copy()

    model = package["model"]

    raw_predictions = model.predict(X)

    predictions = [
        normalize_prediction(value, package)
        for value in raw_predictions
    ]

    actual = data["Target"].tolist()

    result = {
        "Model": name,
        "Features": len(features),
        "Test_Rows": len(actual),
        "Accuracy": accuracy_score(
            actual, predictions
        ),
        "Balanced_Accuracy": balanced_accuracy_score(
            actual, predictions
        ),
        "Macro_F1": f1_score(
            actual,
            predictions,
            average="macro",
            zero_division=0,
        ),
        "Weighted_F1": f1_score(
            actual,
            predictions,
            average="weighted",
            zero_division=0,
        ),
    }

    details = {
        "classification_report": classification_report(
            actual,
            predictions,
            labels=CLASS_NAMES,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            actual,
            predictions,
            labels=CLASS_NAMES,
        ),
    }

    return result, details


def evaluate_majority_baseline(data):
    """Evaluate a baseline that always predicts the most common class."""

    majority_class = data["Target"].mode()[0]

    predictions = [
        majority_class
    ] * len(data)

    actual = data["Target"].tolist()

    return {
        "Model": "Majority-class baseline",
        "Features": 0,
        "Test_Rows": len(actual),
        "Accuracy": accuracy_score(
            actual, predictions
        ),
        "Balanced_Accuracy": balanced_accuracy_score(
            actual, predictions
        ),
        "Macro_F1": f1_score(
            actual,
            predictions,
            average="macro",
            zero_division=0,
        ),
        "Weighted_F1": f1_score(
            actual,
            predictions,
            average="weighted",
            zero_division=0,
        ),
    }, majority_class


def run_evaluation():
    """Run the common evaluation for all technical models."""

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nLoading common test sample...")

    data = load_common_test_sample()

    print("\nTest class distribution:")

    print(
        data["Target"].value_counts(
            normalize=True
        ).mul(100).round(2)
    )

    results = []

    baseline, majority_class = (
        evaluate_majority_baseline(data)
    )

    results.append(baseline)

    details_text = []

    details_text.append(
        "STOCKPILOT AI — COMMON MODEL EVALUATION"
    )

    details_text.append(
        f"Split date: {SPLIT_DATE}"
    )

    details_text.append(
        f"Test rows: {len(data)}"
    )

    details_text.append(
        f"Majority class: {majority_class}"
    )

    details_text.append(
        "\nBaseline:\n"
        + str(baseline)
    )

    for name, (model_path, _) in MODEL_REGISTRY.items():

        if "9 Features" in name:
            details_text.append(
                f"\n{name}: SKIPPED — "
                "feature engineering needs verification."
            )
            continue

        print(f"\nEvaluating {name}...")

        try:
            result, details = evaluate_one_model(
                name,
                model_path,
                data,
            )

            results.append(result)

            details_text.append(
                f"\n\nMODEL: {name}"
            )

            details_text.append(
                str(result)
            )

            details_text.append(
                "\nClassification report:\n"
                + details["classification_report"]
            )

            details_text.append(
                "\nConfusion matrix "
                "(DOWN, FLAT, UP):\n"
                + str(details["confusion_matrix"])
            )

            print(
                "Macro F1:",
                round(result["Macro_F1"], 4),
            )

        except Exception as exc:

            details_text.append(
                f"\n{name}: ERROR — {exc}"
            )

            print("Model error:", exc)

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        by="Macro_F1",
        ascending=False,
    )

    csv_path = (
        REPORT_DIR
        / "stockpilot_common_model_comparison.csv"
    )

    txt_path = (
        REPORT_DIR
        / "stockpilot_common_model_details.txt"
    )

    comparison.to_csv(
        csv_path,
        index=False,
    )

    txt_path.write_text(
        "\n".join(details_text),
        encoding="utf-8",
    )

    print("\n========== MODEL COMPARISON ==========\n")

    print(
        comparison.to_string(index=False)
    )

    print("\nSaved reports:")

    print(csv_path)
    print(txt_path)

    return comparison


if __name__ == "__main__":
    run_evaluation()
