import pandas as pd

df = pd.read_csv("data/processed/equity_EQ_cleaned.csv")

stock_counts = df.groupby("Symbol").size().reset_index(name="Records")

print("Stocks with fewer than 30 records:")
print(stock_counts[stock_counts["Records"] < 30])

print("\nStocks with fewer than 100 records:")
print(stock_counts[stock_counts["Records"] < 100])

print("\nStocks with more than 1000 records:")
print(stock_counts[stock_counts["Records"] > 1000])

stock_counts.to_csv(
    "data/processed/stock_history_summary.csv",
    index=False
)