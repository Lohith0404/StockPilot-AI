
import pandas as pd

# Load cleaned equity data
df = pd.read_csv("data/processed/equity_EQ_cleaned.csv")

df["Date"] = pd.to_datetime(df["Date"])

# Sort stocks by date
df = df.sort_values(["Symbol", "Date"])

# Count records for each stock
stock_counts = df.groupby("Symbol").size()

# Select stocks with at least 100 records
valid_symbols = stock_counts[stock_counts >= 100].index

# Create training dataset
train_df = df[df["Symbol"].isin(valid_symbols)].copy()

# Save the dataset
train_df.to_csv(
    "data/processed/equity_training_base.csv",
    index=False
)

print("TRAINING DATASET CREATED!")
print("Total records:", len(train_df))
print("Unique stocks:", train_df["Symbol"].nunique())
print("Date range:", train_df["Date"].min(), "to", train_df["Date"].max())
