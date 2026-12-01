
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
EXPERIMENT_DIR = MODEL_DIR / "experiments"

MODEL_REGISTRY = {
    "Random Forest — 9 Features": (
        MODEL_DIR / "random_forest_direction.pkl",
        "random_forest",
    ),
    "Random Forest — 25 Features": (
        MODEL_DIR / "random_forest_direction_technical.pkl",
        "random_forest",
    ),
    "Random Forest — 20 Features": (
        EXPERIMENT_DIR / "random_forest_20_features.pkl",
        "random_forest",
    ),
    "XGBoost — 25 Features": (
        MODEL_DIR / "xgboost_direction_technical.pkl",
        "xgboost",
    ),
    "XGBoost — 20 Features": (
        EXPERIMENT_DIR / "xgboost_20_features.pkl",
        "xgboost",
    ),
}

CLASS_NAMES = ["DOWN", "FLAT", "UP"]


def load_model(model_path):
    """Load a model and its actual saved feature schema."""

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    package = joblib.load(model_path)

    if isinstance(package, dict):
        model = package.get("model")
        features = package.get("features")
        labels = package.get("labels", CLASS_NAMES)
        label_to_id = package.get("label_to_id", {})
    else:
        model = package
        features = getattr(model, "feature_names_in_", None)
        labels = CLASS_NAMES
        label_to_id = {}

    if model is None:
        raise ValueError("Model package has no estimator.")

    if features is None:
        raise ValueError("Model package has no feature list.")

    features = list(features)

    if not features:
        raise ValueError("Model feature list is empty.")

    return {
        "model": model,
        "features": features,
        "labels": list(labels),
        "label_to_id": label_to_id or {},
        "path": str(model_path),
        "feature_count": len(features),
    }


def normalize_prediction(raw_prediction, package):
    """Decode a model prediction into DOWN, FLAT or UP."""

    value = raw_prediction

    if isinstance(value, np.generic):
        value = value.item()

    labels = package["labels"]
    mapping = package["label_to_id"]

    # Decode saved XGBoost class mappings when available.
    if mapping:
        for label, class_id in mapping.items():
            if value == class_id or str(value) == str(class_id):
                return str(label).upper()

        for class_id, label in mapping.items():
            if str(value) == str(class_id):
                return str(label).upper()

    if isinstance(value, (int, float)):
        index = int(value)

        if 0 <= index < len(labels):
            return str(labels[index]).upper()

    value = str(value).upper()

    if value in CLASS_NAMES:
        return value

    for label in labels:
        if str(label).upper() == value:
            return str(label).upper()

    raise ValueError(f"Unknown prediction class: {raw_prediction}")


def inspect_model(name, model_path):
    """Check whether a model can be loaded."""

    try:
        package = load_model(model_path)

        return {
            "Model": name,
            "Status": "READY",
            "Features": package["feature_count"],
            "Classes": ", ".join(
                str(x) for x in package["labels"]
            ),
            "File": Path(model_path).name,
            "Error": "",
        }

    except Exception as exc:
        return {
            "Model": name,
            "Status": "ERROR",
            "Features": 0,
            "Classes": "",
            "File": Path(model_path).name,
            "Error": str(exc),
        }


def audit_all_models():
    """Audit every registered model."""

    rows = []

    for name, (path, _) in MODEL_REGISTRY.items():
        rows.append(inspect_model(name, path))

    return pd.DataFrame(rows)


def predict_stock(model_name, latest_row):
    """Predict direction from one historical feature row."""

    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}")

    model_path, _ = MODEL_REGISTRY[model_name]
    package = load_model(model_path)

    if isinstance(latest_row, pd.Series):
        latest_row = latest_row.to_frame().T

    if not isinstance(latest_row, pd.DataFrame):
        raise TypeError(
            "latest_row must be a pandas Series or DataFrame."
        )

    missing = [
        feature
        for feature in package["features"]
        if feature not in latest_row.columns
    ]

    if missing:
        raise ValueError(
            "Missing model features: " + ", ".join(missing)
        )

    X = latest_row[package["features"]].copy()

    for column in X.columns:
        X[column] = pd.to_numeric(
            X[column], errors="coerce"
        )

    if X.isna().any().any():
        missing_values = X.columns[
            X.isna().any()
        ].tolist()

        raise ValueError(
            "Prediction skipped because values are missing: "
            + ", ".join(missing_values)
        )

    model = package["model"]

    raw_prediction = model.predict(X)[0]

    direction = normalize_prediction(
        raw_prediction,
        package,
    )

    probabilities = {}

    if hasattr(model, "predict_proba"):
        raw_probabilities = model.predict_proba(X)[0]
        classes = getattr(
            model,
            "classes_",
            range(len(raw_probabilities)),
        )

        for class_id, probability in zip(
            classes, raw_probabilities
        ):
            class_name = normalize_prediction(
                class_id,
                package,
            )

            probabilities[class_name] = float(probability)

    confidence = (
        max(probabilities.values())
        if probabilities else None
    )

    return {
        "model": model_name,
        "prediction": direction,
        "confidence": confidence,
        "probabilities": probabilities,
        "feature_count": package["feature_count"],
        "features": package["features"],
        "prediction_time": datetime.now().isoformat(
            timespec="seconds"
        ),
        "interpretation": (
            "Historical model direction only. "
            "This is not a probability of profit."
        ),
    }


def save_model_audit():
    """Save an audit report without modifying model files."""

    report = audit_all_models()

    output_dir = ROOT / "reports"
    output_dir.mkdir(exist_ok=True)

    output_path = (
        output_dir / "stockpilot_model_registry_audit.csv"
    )

    report.to_csv(output_path, index=False)

    return output_path, report
