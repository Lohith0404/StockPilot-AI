
import pandas as pd

df = pd.read_csv("data/processed/stock_model_ready.csv")

df["Date"] = pd.to_datetime(df["Date"])
df["Target_Next_Date"] = pd.to_datetime(df["Target_Next_Date"])

print("MODEL DATASET VERIFICATION")
print("=" * 40)

print("Total records:", len(df))
print("Unique stocks:", df["Symbol"].nunique())
print("Unique dates:", df["Date"].nunique())

print("\nMissing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\nTarget gap distribution:")
print((df["Target_Next_Date"] - df["Date"]).dt.days.value_counts().sort_index())

print("\nDate range:")
print("First date:", df["Date"].min())
print("Last date:", df["Date"].max())

print("\nDuplicate records:", df.duplicated(
    subset=["Date", "Symbol"]
).sum())
