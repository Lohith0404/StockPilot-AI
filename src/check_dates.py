import pandas as pd

df = pd.read_csv("data/processed/equity_EQ_cleaned.csv")

df["Date"] = pd.to_datetime(df["Date"])

print("Weekend records:")
print(df[df["Date"].dt.dayofweek >= 5][["Date", "Symbol"]])

print("\nDuplicate stock-date records:")
print(df[df.duplicated(["Date", "Symbol"], keep=False)])

print("\nDate range:")
print(df["Date"].min(), "to", df["Date"].max())