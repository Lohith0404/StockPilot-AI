"""
Add technical indicators to the existing stock model-ready dataset.
This script DOES NOT overwrite the original CSV or any saved model.
Input : data/processed/stock_model_ready.csv
Output: data/processed/stock_model_ready_technical.csv
"""

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data" / "processed" / "stock_model_ready.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "stock_model_ready_technical.csv"

print("Loading model-ready data...")
df = pd.read_csv(INPUT_FILE, low_memory=False)

required = ["Symbol", "Date", "Close", "High", "Low", "Volume"]
missing = [col for col in required if col not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
for col in ["Close", "High", "Low", "Volume"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Keep each stock's indicator history separate, including after long trading gaps.
group_cols = ["Symbol"]
if "Segment_ID" in df.columns:
    group_cols.append("Segment_ID")

df = df.sort_values(group_cols + ["Date"]).reset_index(drop=True)
groups = df.groupby(group_cols, sort=False)

print("Calculating RSI, EMA, MACD, Bollinger Bands, ATR, momentum and volume indicators...")

# RSI (14)
change = groups["Close"].diff()
gain = change.clip(lower=0)
loss = -change.clip(upper=0)

avg_gain = gain.groupby([df[c] for c in group_cols], sort=False).transform(
    lambda s: s.rolling(14, min_periods=14).mean()
)
avg_loss = loss.groupby([df[c] for c in group_cols], sort=False).transform(
    lambda s: s.rolling(14, min_periods=14).mean()
)
rs = avg_gain / avg_loss.replace(0, np.nan)
df["RSI_14"] = 100 - (100 / (1 + rs))
df.loc[(avg_loss == 0) & (avg_gain > 0), "RSI_14"] = 100
df.loc[(avg_loss == 0) & (avg_gain == 0), "RSI_14"] = 50

# Exponential moving averages and MACD, normalized by price.
for span in [9, 12, 21, 26]:
    ema = groups["Close"].transform(
        lambda s: s.ewm(span=span, adjust=False, min_periods=span).mean()
    )
    df[f"EMA_{span}_RATIO"] = (ema / df["Close"] - 1) * 100

ema12 = groups["Close"].transform(
    lambda s: s.ewm(span=12, adjust=False, min_periods=12).mean()
)
ema26 = groups["Close"].transform(
    lambda s: s.ewm(span=26, adjust=False, min_periods=26).mean()
)
macd = ema12 - ema26
macd_signal = macd.groupby([df[c] for c in group_cols], sort=False).transform(
    lambda s: s.ewm(span=9, adjust=False, min_periods=9).mean()
)
df["MACD_PCT"] = (macd / df["Close"]) * 100
df["MACD_SIGNAL_PCT"] = (macd_signal / df["Close"]) * 100
df["MACD_HIST_PCT"] = ((macd - macd_signal) / df["Close"]) * 100

# Bollinger Bands (20 periods, 2 standard deviations)
rolling_mean = groups["Close"].transform(
    lambda s: s.rolling(20, min_periods=20).mean()
)
rolling_std = groups["Close"].transform(
    lambda s: s.rolling(20, min_periods=20).std()
)
upper = rolling_mean + 2 * rolling_std
lower_band = rolling_mean - 2 * rolling_std
band_width = (upper - lower_band).replace(0, np.nan)

df["BB_PERCENT_B"] = (df["Close"] - lower_band) / band_width
df["BB_WIDTH_PCT"] = (band_width / rolling_mean.replace(0, np.nan)) * 100

# Momentum (percentage change from 5 and 10 observations ago)
for period in [5, 10]:
    past_close = groups["Close"].shift(period)
    df[f"MOMENTUM_{period}"] = (df["Close"] / past_close - 1) * 100

# ATR (14), normalized by current close
previous_close = groups["Close"].shift(1)
tr = pd.concat(
    [
        df["High"] - df["Low"],
        (df["High"] - previous_close).abs(),
        (df["Low"] - previous_close).abs(),
    ],
    axis=1,
).max(axis=1)

atr14 = tr.groupby([df[c] for c in group_cols], sort=False).transform(
    lambda s: s.rolling(14, min_periods=14).mean()
)
df["ATR_14_PCT"] = (atr14 / df["Close"]) * 100

# Current volume compared with its 20-observation average
volume_avg20 = groups["Volume"].transform(
    lambda s: s.rolling(20, min_periods=20).mean()
)
df["VOLUME_RATIO_20"] = df["Volume"] / volume_avg20.replace(0, np.nan)

# Save a separate dataset, preserving the original model-ready CSV.
df.to_csv(OUTPUT_FILE, index=False)

new_features = [
    "RSI_14", "EMA_9_RATIO", "EMA_12_RATIO", "EMA_21_RATIO",
    "EMA_26_RATIO", "MACD_PCT", "MACD_SIGNAL_PCT", "MACD_HIST_PCT",
    "BB_PERCENT_B", "BB_WIDTH_PCT", "MOMENTUM_5", "MOMENTUM_10",
    "ATR_14_PCT", "VOLUME_RATIO_20",
]

print("\nTECHNICAL FEATURE GENERATION COMPLETE")
print(f"Rows: {len(df):,}")
print(f"Stocks: {df['Symbol'].nunique():,}")
print(f"New technical features: {len(new_features)}")
print(f"Output saved to: {OUTPUT_FILE}")
print("\nNew columns:")
for col in new_features:
    print(f"- {col}")
