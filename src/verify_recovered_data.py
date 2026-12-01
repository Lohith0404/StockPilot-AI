
import pandas as pd

file_path = "data/processed/stock_model_ready.csv"

df = pd.read_csv(
    file_path,
    usecols=["Date", "Symbol", "Target_Next_Date"],
    parse_dates=["Date", "Target_Next_Date"]
)

print("\nDATASET DATE VERIFICATION")
print("=" * 45)

print("Total records:", len(df))
print("Unique stocks:", df["Symbol"].nunique())
print("First date:", df["Date"].min().date())
print("Last date:", df["Date"].max().date())

# Check monthly record counts around the recovered period
print("\nJULY TO OCTOBER 2025 RECORDS")
print("-" * 45)

period = df[
    (df["Date"] >= "2025-07-01") &
    (df["Date"] <= "2025-10-31")
]

print(
    period.groupby(period["Date"].dt.to_period("M"))
    .size()
    .to_string()
)

# Check whether records exist immediately before and after the gap
print("\nKEY DATE CHECK")
print("-" * 45)

for date in ["2025-07-09", "2025-07-10", "2025-10-10", "2025-10-13"]:
    count = (df["Date"] == date).sum()
    print(date, ":", count, "records")

# Check two previously affected stocks
print("\nAFFECTED STOCK CHECK")
print("-" * 45)

for symbol in ["21STCENMGM", "AKI"]:
    stock = df[df["Symbol"] == symbol].sort_values("Date")
    print("\n", symbol)

    print(
        stock[
            (stock["Date"] >= "2025-07-01") &
            (stock["Date"] <= "2025-10-31")
        ].to_string(index=False)
    )

print("\nVERIFICATION COMPLETED")
