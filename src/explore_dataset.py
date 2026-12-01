import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/processed/equity_EQ_cleaned.csv")

# Basic information
print("\n--- DATASET INFORMATION ---")
print("Total Records:", len(df))
print("Total Companies:", df["Symbol"].nunique())
print("Columns:", df.columns.tolist())

# Check missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# Statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(df[["Open", "High", "Low", "Close", "Volume"]].describe())

# Top 10 stocks by trading volume
print("\n--- TOP 10 STOCKS BY VOLUME ---")
print(
    df.nlargest(10, "Volume")[["Symbol", "Close", "Volume"]]
)

# Top 10 stocks by turnover
print("\n--- TOP 10 STOCKS BY TURNOVER ---")
print(
    df.nlargest(10, "Turnover")[["Symbol", "Close", "Turnover"]]
)
# Check historical dates
print("\n--- TRADING DATES ---")

print(
    df["Date"]
    .drop_duplicates()
    .sort_values()
    .to_list()
)

# Records per date
print("\n--- RECORDS PER DATE ---")

print(
    df.groupby("Date")["Symbol"].count()
)

# Historical records for one stock
print("\n--- TCS HISTORICAL DATA ---")

tcs = df[df["Symbol"] == "TCS"]

print(
    tcs[["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]]
)
# Check all dates in the dataset
print("\n--- ALL TRADING DATES ---")

dates = sorted(df["Date"].dropna().unique())

for date in dates:
    print(date)

# Check weekend records
print("\n--- WEEKEND RECORDS ---")

df["Date"] = pd.to_datetime(df["Date"])

weekend_data = df[df["Date"].dt.dayofweek >= 5]

print(weekend_data[["Date", "Symbol", "Close"]].head(20))

print("Total weekend records:", len(weekend_data))