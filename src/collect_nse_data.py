
import pandas as pd
import zipfile
from pathlib import Path

folder = Path("data/raw/equity")

required_columns = [
    "TradDt", "TckrSymb", "SctySrs", "ISIN",
    "OpnPric", "HghPric", "LwPric", "ClsPric",
    "TtlTradgVol", "TtlTrfVal", "TtlNbOfTxsExctd"
]

old_columns = {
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
}

all_data = []

for file in folder.glob("*.zip"):
    print("Reading:", file.name)

    with zipfile.ZipFile(file, "r") as z:
        for csv_file in z.namelist():
            if not csv_file.lower().endswith(".csv"):
                continue

            with z.open(csv_file) as f:
                df = pd.read_csv(f)

            # Convert old format column names
            if "SYMBOL" in df.columns:
                df = df.rename(columns=old_columns)

                df["TradDt"] = pd.to_datetime(
                    df["TradDt"],
                    format="%d-%b-%Y",
                    errors="coerce"
                ).dt.strftime("%Y-%m-%d")

            # Check required columns
            missing = [
                col for col in required_columns
                if col not in df.columns
            ]

            if missing:
                print("Skipped:", file.name, "Missing:", missing)
                continue

            all_data.append(df[required_columns])

if all_data:
    combined = pd.concat(all_data, ignore_index=True)

    output = Path("data/processed/nse_raw_combined.csv")
    output.parent.mkdir(parents=True, exist_ok=True)

    combined.to_csv(output, index=False)

    print("\nCOLLECTION COMPLETED!")
    print("Total records:", len(combined))
    print("Unique dates:", combined["TradDt"].nunique())
    print("Date range:", combined["TradDt"].min(), "to", combined["TradDt"].max())
    print("Saved to:", output)
else:
    print("No valid NSE files found.")
