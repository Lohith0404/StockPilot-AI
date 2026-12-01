import pandas as pd
import zipfile
import glob
import os

files = sorted(glob.glob("data/raw/equity/*.zip"))

for file in files:
    print("\nFILE:", os.path.basename(file))

    with zipfile.ZipFile(file) as z:
        csv_files = [n for n in z.namelist() if n.endswith(".csv")]

        for name in csv_files:
            with z.open(name) as f:
                df = pd.read_csv(f)

            print("Trading dates:", df["TradDt"].unique())
            print("Business dates:", df["BizDt"].unique())
            print("Total rows:", len(df))