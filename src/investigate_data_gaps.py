
import pandas as pd

# Load the cleaned stock dataset
df = pd.read_csv(
    "data/processed/equity_EQ_cleaned.csv",
    parse_dates=["Date"]
)

# Find all dates present in the dataset
all_dates = sorted(df["Date"].dropna().unique())

print("\nDATASET DATE SUMMARY")
print("--------------------")
print("First date:", all_dates[0])
print("Last date:", all_dates[-1])
print("Unique dates:", len(all_dates))

# Find gaps between consecutive dates in the dataset
date_series = pd.Series(all_dates)
date_gaps = date_series.diff().dt.days

gap_report = pd.DataFrame({
    "Date": date_series,
    "Days_From_Previous_Date": date_gaps
})

# Show gaps greater than 5 calendar days
large_gaps = gap_report[
    gap_report["Days_From_Previous_Date"] > 5
]

print("\nLARGE DATE GAPS")
print("----------------")
print(large_gaps.to_string(index=False))

# Check selected suspicious symbols
symbols = [
    "BSLGOLDETF",
    "HDFCLOWVOL",
    "NESTLEIND",
    "TATASTEEL",
    "21STCENMGM",
    "AKI"
]

print("\nSUSPICIOUS STOCK RECORDS")
print("------------------------")

for symbol in symbols:
    stock = df[df["Symbol"] == symbol].sort_values("Date")

    print(f"\n{symbol}")
    print(stock[["Date", "Close"]].to_string(index=False))

# Save the date-gap report
large_gaps.to_csv(
    "reports/large_date_gaps.csv",
    index=False
)

print("\nInvestigation completed!")
print("Report saved: reports/large_date_gaps.csv")
