
import pandas as pd

df = pd.read_csv("data/processed/stock_model_ready.csv")

print("MODEL DATASET VERIFICATION")
print("--------------------------")

print("Total records:", len(df))
print("Unique stocks:", df["Symbol"].nunique())

print("\nMissing values:")
print(df.isnull().sum())

print("\nFeature columns:")
print(df.columns.tolist())

print("\nSample records:")
print(df.head())

print("\nDate range:")
print(df["Date"].min(), "to", df["Date"].max())
