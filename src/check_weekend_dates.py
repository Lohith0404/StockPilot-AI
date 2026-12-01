import pandas as pd

df = pd.read_csv("data/processed/equity_EQ_cleaned.csv")

df["Date"] = pd.to_datetime(df["Date"])

# Find Saturday and Sunday records
weekend_data = df[df["Date"].dt.dayofweek >= 5].copy()

# Count records for each weekend date
summary = (
    weekend_data.groupby("Date")
    .size()
    .reset_index(name="Total_Records")
    .sort_values("Date")
)

print("Total weekend records:", len(weekend_data))
print("Unique weekend dates:", len(summary))

print("\nWeekend date summary:")
print(summary.to_string(index=False))

summary.to_csv(
    "data/processed/weekend_date_summary.csv",
    index=False
)