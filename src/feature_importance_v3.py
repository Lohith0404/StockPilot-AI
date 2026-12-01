
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# Load Version 3 model
model = joblib.load("models/random_forest_model_v3.pkl")

# Features used during Version 3 training
features = [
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

# Get feature importance
importance = model.feature_importances_

# Create a DataFrame
importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

# Sort from highest to lowest
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")
print("------------------")
print(importance_df.to_string(index=False))

# Create visualization
plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Random Forest V3 - Feature Importance")
plt.gca().invert_yaxis()

plt.tight_layout()
plt.savefig("reports/feature_importance_v3.png")
plt.show()

print("\nChart saved: reports/feature_importance_v3.png")
