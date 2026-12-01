import pandas as pd
import zipfile

file_path = "data/raw/equity/cm10NOV2021bhav.csv.zip"

with zipfile.ZipFile(file_path, "r") as z:
    print("Files inside ZIP:", z.namelist())

    csv_file = z.namelist()[0]

    with z.open(csv_file) as f:
        df = pd.read_csv(f)

print("\nTotal Records:", len(df))

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Records:")
print(df.head())