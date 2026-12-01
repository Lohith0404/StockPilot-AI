import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned data
df = pd.read_csv("data/processed/equity_EQ_cleaned.csv")

# Closing price distribution (excluding extreme values)
plt.figure(figsize=(10, 5))

sns.histplot(
    df[df["Close"] <= df["Close"].quantile(0.95)]["Close"],
    bins=50,
    kde=True
)

plt.title("NSE Stock Closing Price Distribution (95% Range)")
plt.xlabel("Closing Price")
plt.ylabel("Number of Stocks")

plt.tight_layout()
plt.savefig("reports/closing_price_distribution.png")
plt.show()

# Chart 2: Top 10 stocks by trading volume
top_volume = df.nlargest(10, "Volume")

plt.figure(figsize=(10, 5))
sns.barplot(data=top_volume, x="Symbol", y="Volume")
plt.title("Top 10 NSE Stocks by Trading Volume")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("reports/top_10_volume.png")
plt.show()

# Chart 3: Top 10 stocks by turnover
top_turnover = df.nlargest(10, "Turnover")

plt.figure(figsize=(10, 5))
sns.barplot(data=top_turnover, x="Symbol", y="Turnover")
plt.title("Top 10 NSE Stocks by Turnover")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("reports/top_10_turnover.png")
plt.show()

print("VISUALIZATION COMPLETED!")
print("Charts saved inside reports folder.")