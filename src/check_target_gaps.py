
import pandas as pd

file_path = "data/processed/stock_model_ready.csv"

df = pd.read_csv(
    file_path,
    usecols=["Date", "Symbol", "Target_Next_Date"],
    parse_dates=["Date", "Target_Next_Date"]
)

df["Gap_Days"] = (
    df["Target_Next_Date"] - df["Date"]
).dt.days

print("\nTARGET DATE GAP ANALYSIS")
print("=" * 45)

print("Total records:", len(df))

print("\nGap distribution:")
print(df["Gap_Days"].value_counts().sort_index().head(15))

print("\nGap statistics:")
print(df["Gap_Days"].describe())

print("\nRecords with gaps greater than 7 days:")
large_gaps = df[df["Gap_Days"] > 7]

print("Count:", len(large_gaps))

print(
    large_gaps.sort_values(
        "Gap_Days", ascending=False
    ).head(20).to_string(index=False)
)

print("\nVERIFICATION COMPLETED")
