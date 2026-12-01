
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load the model-ready dataset
df = pd.read_csv("data/processed/stock_model_ready.csv")

df["Date"] = pd.to_datetime(df["Date"])
df["Target_Next_Date"] = pd.to_datetime(df["Target_Next_Date"])

df = df.sort_values(["Symbol", "Date"]).copy()

# Recreate the features used in Version 3
df["Previous_Close"] = df.groupby("Symbol")["Close"].shift(1)
df["Previous_Volume"] = df.groupby("Symbol")["Volume"].shift(1)

df["Open_Return"] = (
    (df["Open"] - df["Previous_Close"]) / df["Previous_Close"]
) * 100

df["High_Return"] = (
    (df["High"] - df["Previous_Close"]) / df["Previous_Close"]
) * 100

df["Low_Return"] = (
    (df["Low"] - df["Previous_Close"]) / df["Previous_Close"]
) * 100

df["MA_5_Ratio"] = (
    (df["MA_5"] - df["Close"]) / df["Close"]
) * 100

df["MA_10_Ratio"] = (
    (df["MA_10"] - df["Close"]) / df["Close"]
) * 100

df["Volume_Change"] = (
    (df["Volume"] - df["Previous_Volume"]) /
    df["Previous_Volume"].replace(0, np.nan)
) * 100

df["Range_Percent"] = (
    (df["High"] - df["Low"]) / df["Close"]
) * 100

# Target return
df["Target_Return"] = (
    (df["Target_Next_Close"] - df["Close"]) /
    df["Close"]
) * 100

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

# Remove invalid values
df = df.replace([np.inf, -np.inf], np.nan)

df = df.dropna(
    subset=features + ["Target_Return", "Target_Next_Date"]
).copy()

# Use the same chronological split as Version 3
dates = sorted(df["Date"].unique())
split_index = int(len(dates) * 0.80)
split_date = dates[split_index]

train_df = df[df["Target_Next_Date"] < split_date].copy()
test_df = df[df["Date"] >= split_date].copy()

# Recreate the same random samples used in Version 3
if len(train_df) > 300000:
    train_df = train_df.sample(n=300000, random_state=42)

if len(test_df) > 100000:
    test_df = test_df.sample(n=100000, random_state=42)

X_train = train_df[features]
y_train = train_df["Target_Return"]

X_test = test_df[features]
y_test = test_df["Target_Return"]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Load the trained Version 3 model
model = joblib.load("models/random_forest_model_v3.pkl")

# Evaluate baseline and model on the same test records
baseline_predictions = np.zeros(len(y_test))
predictions = model.predict(X_test)

print("\nBASELINE PERFORMANCE")
print("--------------------")
print("MAE:", round(mean_absolute_error(y_test, baseline_predictions), 4))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, baseline_predictions)), 4))
print("R2:", round(r2_score(y_test, baseline_predictions), 4))

print("\nRANDOM FOREST V3 PERFORMANCE")
print("----------------------------")
print("MAE:", round(mean_absolute_error(y_test, predictions), 4))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, predictions)), 4))
print("R2:", round(r2_score(y_test, predictions), 4))

# Calculate permutation importance
print("\nCalculating permutation importance...")

result = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="neg_mean_absolute_error",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)

# Create importance table
importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": result.importances_mean,
    "Std_Deviation": result.importances_std
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nPERMUTATION IMPORTANCE")
print("----------------------")
print(importance_df.to_string(index=False))

# Save results
importance_df.to_csv(
    "reports/permutation_importance_v3.csv",
    index=False
)

# Plot results
plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"],
    xerr=importance_df["Std_Deviation"]
)

plt.xlabel("Decrease in model performance when shuffled (MAE)")
plt.ylabel("Features")
plt.title("Random Forest V3 - Permutation Importance")

plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig("reports/permutation_importance_v3.png")
plt.show()

print("\nAnalysis completed!")
print("Table: reports/permutation_importance_v3.csv")
print("Chart: reports/permutation_importance_v3.png")
