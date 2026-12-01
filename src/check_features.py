import pandas as pd

df = pd.read_csv("data/processed/stock_features.csv")

print("Total Records:", len(df))

print("\nMissing Values:")
print(df.isnull().sum())

print("\nAvailable Dates:")
print(df["Date"].unique())

print("\nTCS Feature Details:")
print(
    df[df["Symbol"] == "TCS"][
        ["Date", "Close", "MA_5", "MA_10",
         "Volatility_5", "Target_Next_Close"]
    ]
)