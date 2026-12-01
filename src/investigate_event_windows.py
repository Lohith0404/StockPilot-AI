
import pandas as pd

# Load original NSE data
df = pd.read_csv("data/processed/nse_raw_combined.csv")

df["TradDt"] = pd.to_datetime(df["TradDt"])

# Suspicious stocks and event dates
events = {
    "CCAVENUE": "2026-10-19",
    "OFSS": "2024-01-18",
    "SETFGOLD": "2022-01-06",
    "LICMFGOLD": "2026-03-06",
    "QGOLDHALF": "2021-12-16",
    "DANGEE": "2022-09-06",
    "DELPHIFX": "2026-02-13",
    "EXCEL": "2022-09-28",
    "PAISALO": "2022-06-30"
}

for symbol, event_date in events.items():

    event_date = pd.Timestamp(event_date)

    stock = df[
        (df["TckrSymb"] == symbol)
        & (df["SctySrs"] == "EQ")
    ].copy()

    stock = stock.sort_values("TradDt")

    # Show records within 5 calendar days of the event
    window = stock[
        (stock["TradDt"] >= event_date - pd.Timedelta(days=5))
        & (stock["TradDt"] <= event_date + pd.Timedelta(days=5))
    ]

    print("\n" + "=" * 75)
    print("STOCK:", symbol, "| EVENT:", event_date.date())
    print("=" * 75)

    columns = [
        "TradDt",
        "TckrSymb",
        "ISIN",
        "OpnPric",
        "HghPric",
        "LwPric",
        "ClsPric",
        "TtlTradgVol"
    ]

    print(window[columns].to_string(index=False))
