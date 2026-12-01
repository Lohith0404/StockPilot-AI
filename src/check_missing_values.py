import pandas as pd

df = pd.read_csv("data/processed/equity_EQ_cleaned.csv")

print("Total records:", len(df))

print("\nMissing values:")
print(df.isnull().sum())

print("\nZero or negative closing prices:")
print(df[df["Close"] <= 0][["Date", "Symbol", "Close"]])

print("\nStock records:")
print(df.groupby("Symbol").size().describe())