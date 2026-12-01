import pandas as pd
import zipfile

zip_path = "data/raw/equity/cm10NOV2021bhav.csv.zip"

# Read ZIP file
with zipfile.ZipFile(zip_path, "r") as z:
    csv_file = z.namelist()[0]

    with z.open(csv_file) as f:
        df = pd.read_csv(f)

# Rename old NSE columns
df = df.rename(columns={
    "TIMESTAMP": "TradDt",
    "SYMBOL": "TckrSymb",
    "SERIES": "SctySrs",
    "OPEN": "OpnPric",
    "HIGH": "HghPric",
    "LOW": "LwPric",
    "CLOSE": "ClsPric",
    "TOTTRDQTY": "TtlTradgVol",
    "TOTTRDVAL": "TtlTrfVal",
    "TOTALTRADES": "TtlNbOfTxsExctd"
})

# Convert date to standard format
df["TradDt"] = pd.to_datetime(
    df["TradDt"],
    format="%d-%b-%Y"
).dt.strftime("%Y-%m-%d")

# Keep required columns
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

df = df[columns]

# Save standardized data
output = "data/processed/legacy_sample_standardized.csv"

df.to_csv(output, index=False)

print("OLD NSE FORMAT CONVERTED SUCCESSFULLY!")
print("Total records:", len(df))
print("Unique companies:", df["TckrSymb"].nunique())
print("Date:", df["TradDt"].iloc[0])
print("\nStandardized columns:")
print(df.columns.tolist())

print("\nFirst 5 records:")
print(df.head())