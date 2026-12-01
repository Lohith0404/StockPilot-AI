
import pandas as pd

df = pd.read_csv("data/processed/stock_model_ready.csv")

df["Daily_Return"] = pd.to_numeric(df["Daily_Return"], errors="coerce")

print("EXTREME RETURN ANALYSIS")
print("=" * 45)

print("Total records:", len(df))

print("\nReturn statistics:")
print(df["Daily_Return"].describe())

print("\nExtreme daily returns:")
print("Above +20%:", (df["Daily_Return"] > 20).sum())
print("Below -20%:", (df["Daily_Return"] < -20).sum())
print("Above +50%:", (df["Daily_Return"] > 50).sum())
print("Below -50%:", (df["Daily_Return"] < -50).sum())

extreme = df[
    (df["Daily_Return"] > 50) |
    (df["Daily_Return"] < -50)
].copy()

extreme = extreme.sort_values(
    "Daily_Return",
    key=lambda x: x.abs(),
    ascending=False
)

columns = [
    "Date", "Symbol", "Open", "High", "Low",
    "Close", "Daily_Return"
]

print("\nTop 30 extreme records:")
print(extreme[columns].head(30).to_string(index=False))

extreme[columns].to_csv(
    "data/processed/extreme_returns.csv",
    index=False
)

print("\nSaved: data/processed/extreme_returns.csv")
