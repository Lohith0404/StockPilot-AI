
import os
import joblib
import pandas as pd

MODELS = {
    "Random Forest": "models/random_forest_direction_technical.pkl",
    "XGBoost": "models/xgboost_direction_technical.pkl"
}

os.makedirs("reports", exist_ok=True)

all_results = []

for model_name, model_path in MODELS.items():

    print("\nAnalyzing:", model_name)

    if not os.path.exists(model_path):
        print("Model file not found:", model_path)
        continue

    saved_data = joblib.load(model_path)

    # Extract the actual model and feature names
    pipeline = saved_data["model"]
    features = saved_data["features"]

    # Get the final estimator from the pipeline
    estimator = pipeline.steps[-1][1]

    if not hasattr(estimator, "feature_importances_"):
        print("Feature importance is not available.")
        print("Final estimator:", type(estimator))
        continue

    importances = estimator.feature_importances_

    if len(importances) != len(features):
        print("Feature count mismatch!")
        continue

    result = pd.DataFrame({
        "Feature": features,
        "Importance": importances
    })

    result = result.sort_values(
        by="Importance",
        ascending=False
    )

    result["Model"] = model_name

    all_results.append(result)

    print("\nTop 10 Important Features:")

    print(
        result[["Feature", "Importance"]]
        .head(10)
        .to_string(index=False)
    )

if all_results:

    final_result = pd.concat(
        all_results,
        ignore_index=True
    )

    output_path = "reports/technical_feature_importance.csv"

    final_result.to_csv(output_path, index=False)

    print("\nFeature importance analysis completed!")
    print("Report saved:", output_path)

else:
    print("\nNo feature importance results generated.")
