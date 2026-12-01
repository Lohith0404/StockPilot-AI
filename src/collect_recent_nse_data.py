
import zipfile
import pandas as pd

from pathlib import Path


# -----------------------------------
# 1. FOLDERS
# -----------------------------------

DATA_FOLDER = Path("data/raw/equity_recent")

OUTPUT_FILE = Path("data/processed/nse_recent_combined.csv")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)


# -----------------------------------
# 2. COLUMN MAPPING
# -----------------------------------

old_columns = {
    "SYMBOL": "TckrSymb",
    "SERIES": "SctySrs",
    "OPEN": "OpnPric",
    "HIGH": "HghPric",
    "LOW": "LwPric",
    "CLOSE": "ClsPric",
    "TOTTRDQTY": "TtlTradgVol",
    "TOTTRDVAL": "TtlTrfVal",
    "TIMESTAMP": "TradDt",
    "ISIN": "ISIN",
}

required_columns = [
    "TradDt",
    "TckrSymb",
    "SctySrs",
    "OpnPric",
    "HghPric",
    "LwPric",
    "ClsPric",
    "TtlTradgVol",
    "TtlTrfVal",
    "ISIN",
]


# -----------------------------------
# 3. READ RECENT NSE ZIP FILES
# -----------------------------------

all_data = []

zip_files = sorted(DATA_FOLDER.glob("*.zip"))

print("\nRECENT NSE DATA COLLECTION STARTED")
print("ZIP files found:", len(zip_files))


for file in zip_files:

    print("\nReading:", file.name)

    with zipfile.ZipFile(file, "r") as archive:

        for csv_file in archive.namelist():

            if not csv_file.lower().endswith(".csv"):
                continue

            with archive.open(csv_file) as f:

                df = pd.read_csv(f)

            # Old NSE format
            if "SYMBOL" in df.columns:

                df = df.rename(columns=old_columns)

                df["TradDt"] = pd.to_datetime(
                    df["TradDt"],
                    format="%d-%b-%Y",
                    errors="coerce"
                )

            # New NSE format
            else:

                df["TradDt"] = pd.to_datetime(
                    df["TradDt"],
                    errors="coerce"
                )

            missing = [
                col for col in required_columns
                if col not in df.columns
            ]

            if missing:

                print("Skipped:", file.name)
                print("Missing columns:", missing)
                continue

            df = df[required_columns].copy()

            df["TradDt"] = (
                pd.to_datetime(df["TradDt"], errors="coerce")
                .dt.strftime("%Y-%m-%d")
            )

            all_data.append(df)


# -----------------------------------
# 4. COMBINE AND SAVE
# -----------------------------------

if all_data:

    combined = pd.concat(
        all_data,
        ignore_index=True
    )

    combined = combined.dropna(
        subset=["TradDt", "TckrSymb", "ClsPric"]
    )

    combined = combined.drop_duplicates(
        subset=["TradDt", "TckrSymb", "SctySrs"]
    )

    combined.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nRECENT NSE COLLECTION COMPLETED")
    print("Total records:", len(combined))
    print("Unique stocks:", combined["TckrSymb"].nunique())
    print("Unique dates:", combined["TradDt"].nunique())
    print(
        "Date range:",
        combined["TradDt"].min(),
        "to",
        combined["TradDt"].max()
    )
    print("Saved to:", OUTPUT_FILE)

else:

    print("\nNo valid NSE records found.")


