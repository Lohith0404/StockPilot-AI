
import pandas as pd

# Load model-ready dataset
df = pd.read_csv("data/processed/stock_model_ready.csv")

# Convert Date column
df["Date"] = pd.to_datetime(df["Date"])

# Select suspicious stocks
symbols = [
    "CCAVENUE",
    "OFSS",
    "SETFGOLD",
    "LICMFGOLD",
    "QGOLDHALF",
    "DANGEE",
    "DELPHIFX",
    "EXCEL",
    "PAISALO"
]

# Sort records by stock and date
df = df.sort_values(["Symbol", "Date"]).copy()

# Calculate previous recorded close separately for each stock
df["Previous_Close"] = df.groupby("Symbol")["Close"].shift(1)

# Calculate return again for investigation
df["Daily_Return"] = (
    (df["Close"] - df["Previous_Close"])
    / df["Previous_Close"]
) * 100

# Display suspicious records
for symbol in symbols:
    stock = df[df["Symbol"] == symbol].copy()

    if stock.empty:
        print(f"\nNo records found for {symbol}")
        continue

    extreme = stock[
        (stock["Daily_Return"] > 20)
        | (stock["Daily_Return"] < -20)
    ]

    print("\n" + "=" * 60)
    print("STOCK:", symbol)
    print("=" * 60)

    print(
        extreme[
            [
                "Date",
                "Open",
                "High",
                "Low",
                "Close",
                "Previous_Close",
                "Daily_Return"
            ]
        ].to_string(index=False)
    )
