
import requests
import zipfile
import io
import time
from pathlib import Path

# Project folders
DATA_FOLDER = Path("data/raw/equity")
UNAVAILABLE_FILE = DATA_FOLDER / "all_unavailable_dates.txt"

# Recovery date range
START_DATE = "2025-07-10"
END_DATE = "2025-10-12"

# NSE archive URL
BASE_URL = "https://nsearchives.nseindia.com/content/cm/"

# Browser-like headers; homepage access is not required
session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/"
})

# Read unavailable dates
with open(UNAVAILABLE_FILE, "r") as file:
    unavailable_dates = set(
        line.strip() for line in file
        if line.strip().startswith("2025-")
    )

# Keep only dates in the requested range
dates_to_recover = sorted(
    date for date in unavailable_dates
    if START_DATE <= date <= END_DATE
)

successful = []
failed = []

print("NSE DATA RECOVERY STARTED")
print("Dates to check:", len(dates_to_recover))
print("-" * 45)

for date in dates_to_recover:
    date_part = date.replace("-", "")

    filename = (
        f"BhavCopy_NSE_CM_0_0_0_{date_part}_F_0000.csv.zip"
    )

    file_path = DATA_FOLDER / filename
    url = BASE_URL + filename

    # Do not download an existing file again
    if file_path.exists():
        try:
            with zipfile.ZipFile(file_path, "r") as z:
                if z.testzip() is None:
                    successful.append(date)
                    print(date, ": ALREADY EXISTS")
                    continue
        except zipfile.BadZipFile:
            pass

    downloaded = False

    for attempt in range(3):
        try:
            response = session.get(url, timeout=40)

            if response.status_code == 200:
                zip_data = io.BytesIO(response.content)

                with zipfile.ZipFile(zip_data, "r") as z:
                    if z.testzip() is not None:
                        raise ValueError("ZIP integrity check failed")

                    csv_files = [
                        name for name in z.namelist()
                        if name.lower().endswith(".csv")
                    ]

                    if not csv_files:
                        raise ValueError("No CSV file inside ZIP")

                    # Check the CSV header
                    with z.open(csv_files[0]) as csv_file:
                        header = csv_file.readline().decode(
                            "utf-8-sig", errors="replace"
                        ).strip()

                    required_columns = [
                        "TradDt", "TckrSymb", "SctySrs",
                        "OpnPric", "HghPric", "LwPric",
                        "ClsPric", "TtlTradgVol"
                    ]

                    if not all(
                        column in header.split(",")
                        for column in required_columns
                    ):
                        raise ValueError("Unexpected CSV format")

                # Save only after validation succeeds
                file_path.write_bytes(response.content)

                successful.append(date)
                print(date, ": DOWNLOADED")
                downloaded = True
                break

            else:
                print(
                    date, ": HTTP", response.status_code,
                    "- Attempt", attempt + 1
                )

        except Exception as error:
            print(
                date, ": ERROR -", error,
                "- Attempt", attempt + 1
            )

        time.sleep(2)

    if not downloaded:
        failed.append(date)

    time.sleep(1)

# Save recovery reports
(DATA_FOLDER / "recovery_success.txt").write_text(
    "\n".join(successful), encoding="utf-8"
)

(DATA_FOLDER / "recovery_failed.txt").write_text(
    "\n".join(failed), encoding="utf-8"
)

print("\nRECOVERY COMPLETED")
print("=" * 45)
print("Dates checked:", len(dates_to_recover))
print("Successful:", len(successful))
print("Failed:", len(failed))
print("Success report: data/raw/equity/recovery_success.txt")
print("Failure report: data/raw/equity/recovery_failed.txt")
