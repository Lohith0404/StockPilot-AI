
import pandas as pd

df = pd.read_csv("data/processed/nse_raw_combined.csv")

df["TradDt"] = pd.to_datetime(df["TradDt"])

symbols = [
    "QGOLDHALF",
    "DANGEE",
    "DELPHIFX",
    "EXCEL",
    "PAISALO"
]

dates = [
    "2021-12-16",
    "2022-09-06",
    "2026-02-13",
    "2022-09-28",
    "2022-06-30",
    "2024-03-20"
]

for symbol, date in zip(
    symbols,
    dates[:5]
):
    print("\n" + "=" * 60)
    print("SYMBOL:", symbol, "| DATE:", date)

    stock = df[
        (df["TckrSymb"] == symbol) &
        (df["TradDt"].between(
            pd.Timestamp(date) - pd.Timedelta(days=5),
            pd.Timestamp(date) + pd.Timedelta(days=5)
        ))
    ].sort_values("TradDt")

    cols = [
        "TradDt", "TckrSymb", "SctySrs",
        "OpnPric", "HghPric", "LwPric",
        "ClsPric", "ISIN"
    ]

    print(stock[cols].to_string(index=False))

print("\nPAISALO SECOND EVENT")

stock = df[
    (df["TckrSymb"] == "PAISALO") &
    (df["TradDt"].between(
        pd.Timestamp("2024-03-15"),
        pd.Timestamp("2024-03-25")
    ))
].sort_values("TradDt")

print(stock[
    ["TradDt", "TckrSymb", "SctySrs",
     "OpnPric", "HghPric", "LwPric", "ClsPric", "ISIN"]
].to_string(index=False))
