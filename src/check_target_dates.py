import pandas as pd

df = pd.read_csv("data/processed/stock_model_ready.csv")

df["Date"] = pd.to_datetime(df["Date"])
df["Target_Next_Date"] = pd.to_datetime(df["Target_Next_Date"])

print("TARGET DATE VERIFICATION")
print("------------------------")

print("Total records:", len(df))
print("Missing target dates:", df["Target_Next_Date"].isna().sum())

print("\nSample records:")

print(df[[
    "Symbol",
    "Date",
    "Close",
    "Target_Next_Date",
    "Target_Next_Close"
]].head(10).to_string(index=False))

print("\nTarget date is after current date:",
      (df["Target_Next_Date"] > df["Date"]).all())