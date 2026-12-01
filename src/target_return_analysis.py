
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load model-ready dataset
df = pd.read_csv("data/processed/stock_model_ready.csv")

# Calculate target percentage return
df["Target_Return"] = (
    (df["Target_Next_Close"] - df["Close"]) /
    df["Close"]
) * 100

# Remove invalid values
df = df.replace([np.inf, -np.inf], np.nan)
returns = df["Target_Return"].dropna()

print("\nTARGET RETURN DISTRIBUTION")
print("--------------------------")

print("Total records:", len(returns))
print("Mean:", round(returns.mean(), 4))
print("Median:", round(returns.median(), 4))
print("Standard deviation:", round(returns.std(), 4))
print("Minimum:", round(returns.min(), 4))
print("Maximum:", round(returns.max(), 4))
print("Skewness:", round(returns.skew(), 4))
print("Kurtosis:", round(returns.kurtosis(), 4))

print("\nPERCENTILES")
print("-----------")

print(returns.quantile([
    0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99
]))

# Count extreme returns
print("\nEXTREME RETURN COUNTS")
print("---------------------")

print("Returns above +5%:", (returns > 5).sum())
print("Returns below -5%:", (returns < -5).sum())
print("Returns above +10%:", (returns > 10).sum())
print("Returns below -10%:", (returns < -10).sum())

# Histogram
plt.figure(figsize=(10, 6))
plt.hist(returns, bins=100)
plt.title("Distribution of Stock Target Returns")
plt.xlabel("Target Return (%)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("reports/target_return_distribution.png")
plt.show()

# Boxplot
plt.figure(figsize=(10, 4))
plt.boxplot(returns, vert=False)
plt.title("Target Return Outlier Analysis")
plt.xlabel("Target Return (%)")
plt.tight_layout()
plt.savefig("reports/target_return_boxplot.png")
plt.show()

print("\nAnalysis completed!")
print("Charts saved in reports folder.")
