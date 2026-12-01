
from pathlib import Path
import pandas as pd

# Project folders
ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "processed" / "nse_raw_combined.csv"
OUTPUT_FOLDER = ROOT / "data" / "processed"

# Read raw NSE data
df = pd.read_csv(INPUT_FILE)

print("Original records:", len(df))

# Select required columns
columns = [
    "TradDt",
    "TckrSymb",
    "SctySrs",
    "ISIN",
    "OpnPric",
    "HghPric",
    "LwPric",
    "ClsPric",
    "TtlTradgVol",
    "TtlTrfVal",
    "TtlNbOfTxsExctd"
]

df = df[columns].copy()

# Rename columns
df.columns = [
    "Date",
    "Symbol",
    "Series",
    "ISIN",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "Turnover",
    "Number_of_Trades"
]

# Convert date
df["Date"] = pd.to_datetime(
    df["Date"], errors="coerce", format="%Y-%m-%d"
)
# Convert numeric columns
numeric_columns = [
    "Open", "High", "Low", "Close",
    "Volume", "Turnover", "Number_of_Trades"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Clean text columns
df["Symbol"] = df["Symbol"].astype("string").str.strip().str.upper()
df["Series"] = df["Series"].astype("string").str.strip().str.upper()

# Remove missing essential values
df = df.dropna(
    subset=["Date", "Symbol", "Open", "High", "Low", "Close"]
)

# Remove duplicate records
df = df.drop_duplicates(
    subset=["Date", "Symbol", "Series"]
)

# Sort records
df = df.sort_values(
    ["Symbol", "Date"]
).reset_index(drop=True)

# Save all cleaned stock series
all_file = OUTPUT_FOLDER / "equity_all_cleaned.csv"
df.to_csv(all_file, index=False)

# Select regular equity series
eq_df = df[df["Series"] == "EQ"].copy()

eq_file = OUTPUT_FOLDER / "equity_EQ_cleaned.csv"
eq_df.to_csv(eq_file, index=False)

# Display results
print("\nDATA CLEANING COMPLETED!")
print("All series records:", len(df))
print("Regular EQ records:", len(eq_df))
print("Unique symbols:", eq_df["Symbol"].nunique())
print("Date range:", df["Date"].min(), "to", df["Date"].max())

print("\nSaved files:")
print(all_file)
print(eq_file)
