
import pandas as pd

# 1. Load corporate-action-adjusted data
df = pd.read_csv("data/processed/stock_adjusted.csv")

# 2. Rename NSE columns to model column names
df = df.rename(columns={
    "TradDt": "Date",
    "TckrSymb": "Symbol",
    "SctySrs": "Series",
    "OpnPric": "Open",
    "HghPric": "High",
    "LwPric": "Low",
    "ClsPric": "Close",
    "TtlTradgVol": "Volume",
    "TtlTrfVal": "Turnover",
    "TtlNbOfTxsExctd": "Number_of_Trades"
})

df["Date"] = pd.to_datetime(df["Date"])

# 3. Keep equity series only
df = df[df["Series"] == "EQ"].copy()

df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

print("Adjusted equity records:", len(df))

# 4. Identify long gaps
previous_gap = df.groupby("Symbol")["Date"].diff().dt.days

df["Segment_ID"] = (
    previous_gap.gt(7)
    .groupby(df["Symbol"])
    .cumsum()
)

groups = df.groupby(["Symbol", "Segment_ID"], sort=False)

# 5. Daily return
df["Daily_Return"] = groups["Close"].pct_change() * 100

# 6. Price features
df["Price_Change"] = df["Close"] - df["Open"]
df["Price_Range"] = df["High"] - df["Low"]

# 7. Moving averages
df["MA_5"] = groups["Close"].transform(
    lambda x: x.rolling(5).mean()
)

df["MA_10"] = groups["Close"].transform(
    lambda x: x.rolling(10).mean()
)

# 8. Volatility
df["Volatility_5"] = groups["Daily_Return"].transform(
    lambda x: x.rolling(5).std()
)

# 9. Next recorded observation target
stock_groups = df.groupby("Symbol", sort=False)

df["Target_Next_Close"] = stock_groups["Close"].shift(-1)
df["Target_Next_Date"] = stock_groups["Date"].shift(-1)

df["Target_Gap_Days"] = (
    df["Target_Next_Date"] - df["Date"]
).dt.days

# 10. Save features
df.to_csv("data/processed/stock_features.csv", index=False)

# 11. Prepare model-ready dataset
required = [
    "Daily_Return",
    "MA_5",
    "MA_10",
    "Volatility_5",
    "Target_Next_Close",
    "Target_Next_Date",
    "Target_Gap_Days"
]

model_df = df.dropna(subset=required).copy()

model_df = model_df[
    (model_df["Target_Gap_Days"] >= 1) &
    (model_df["Target_Gap_Days"] <= 7)
].copy()

model_df.to_csv(
    "data/processed/stock_model_ready.csv",
    index=False
)

# 12. Display results
print("\nFEATURE ENGINEERING COMPLETED")
print("=" * 40)
print("Feature records:", len(df))
print("Model-ready records:", len(model_df))
print("Unique stocks:", model_df["Symbol"].nunique())

print("\nTarget gap distribution:")
print(model_df["Target_Gap_Days"].value_counts().sort_index())

print("\nSaved:")
print("data/processed/stock_features.csv")
print("data/processed/stock_model_ready.csv")
