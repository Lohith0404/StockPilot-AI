
import requests
from pathlib import Path

url = "https://nsearchives.nseindia.com/content/historical/EQUITIES/2021/NOV/cm11NOV2021bhav.csv.zip"

folder = Path("data/raw/equity")
folder.mkdir(parents=True, exist_ok=True)

file_path = folder / "cm11NOV2021bhav.csv.zip"

headers = {
    "User-Agent": "Mozilla/5.0"
}

response = requests.get(url, headers=headers, timeout=30)

if response.status_code == 200 and response.content[:2] == b"PK":
    file_path.write_bytes(response.content)
    print("SUCCESS! Historical file downloaded.")
    print("Saved at:", file_path)
else:
    print("Download unsuccessful.")
    print("HTTP Status:", response.status_code)
