import pandas as pd

df = pd.read_csv("data/processed/stock_model_ready.csv")

# Export first 100,000 records
df.head(100000).to_excel(
    "data/processed/stock_sample.xlsx",
    index=False
)

print("Excel file created successfully!")