
import csv
import io
import time
import zipfile
import requests

from pathlib import Path
from datetime import date, timedelta


# -----------------------------------
# 1. DOWNLOAD DATE RANGE
# -----------------------------------

START_DATE = date(2021, 11, 10)
END_DATE = date(2026, 11, 10)

DATA_FOLDER = Path("data/raw/equity")

DATA_FOLDER.mkdir(parents=True, exist_ok=True)


# -----------------------------------
# 2. NSE DOWNLOAD SESSION
# -----------------------------------

session = requests.Session()

session.headers.update({
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/"
})

# Initialize NSE session and cookies
try:
    session.get("https://www.nseindia.com/", timeout=30)
except requests.RequestException:
    print("Warning: Could not initialize NSE homepage session.")


# -----------------------------------
# 3. CREATE FILE NAME AND URL
# -----------------------------------

def get_file_details(current_date):

    date_text = current_date.strftime("%Y%m%d")

    if current_date < date(2024, 7, 8):

        month = current_date.strftime("%b").upper()

        filename = (
            f"cm{current_date.strftime('%d')}"
            f"{month}{current_date.year}bhav.csv.zip"
        )

        urls = [
            (
                "https://nsearchives.nseindia.com/content/"
                f"historical/EQUITIES/{current_date.year}/"
                f"{month}/{filename}"
            ),
            (
                "https://archives.nseindia.com/content/"
                f"historical/EQUITIES/{current_date.year}/"
                f"{month}/{filename}"
            )
        ]

    else:

        filename = (
            f"BhavCopy_NSE_CM_0_0_0_{date_text}_F_0000.csv.zip"
        )

        urls = [
            (
                "https://nsearchives.nseindia.com/content/cm/"
                f"{filename}"
            )
        ]

    return filename, urls


# -----------------------------------
# 4. VALIDATE ZIP FILE
# -----------------------------------

def validate_zip(content):

    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:

            csv_files = [
                name for name in archive.namelist()
                if name.lower().endswith(".csv")
            ]

            if not csv_files:
                return False

            # Check ZIP integrity
            if archive.testzip() is not None:
                return False

            # Check that the CSV has a header
            with archive.open(csv_files[0]) as file:

                reader = csv.reader(
                    io.TextIOWrapper(file, encoding="utf-8-sig")
                )

                header = next(reader, None)

                if not header:
                    return False

                header = [column.strip() for column in header]

                # Old and new NSE formats
                if not (
                    "SYMBOL" in header
                    or "TckrSymb" in header
                ):
                    return False

        return True

    except Exception:
        return False


# -----------------------------------
# 5. DOWNLOAD ONE DATE
# -----------------------------------

def download_file(current_date):

    filename, urls = get_file_details(current_date)

    file_path = DATA_FOLDER / filename

    # Skip existing valid files
    if file_path.exists():

        try:
            if validate_zip(file_path.read_bytes()):
                return "EXISTING"
        except OSError:
            pass

        # Remove an invalid existing ZIP
        file_path.unlink()

    # Try URLs with retries
    for attempt in range(1, 4):

        for url in urls:

            try:
                response = session.get(
                    url,
                    timeout=40
                )

                if (
                    response.status_code == 200
                    and response.content[:2] == b"PK"
                    and validate_zip(response.content)
                ):

                    # Save only after ZIP validation
                    file_path.write_bytes(response.content)

                    return "DOWNLOADED"

            except requests.RequestException:
                pass

        # Wait before retrying
        if attempt < 3:
            time.sleep(3 * attempt)

    return "UNAVAILABLE"


# -----------------------------------
# 6. DOWNLOAD COMPLETE DATE RANGE
# -----------------------------------

downloaded = 0
existing = 0
unavailable = []

total_days = (END_DATE - START_DATE).days + 1

current_date = START_DATE
processed = 0

print("\nNSE HISTORICAL DATA DOWNLOAD STARTED")
print("Start date:", START_DATE)
print("End date:", END_DATE)
print("Total calendar days:", total_days)
print("------------------------------------")


while current_date <= END_DATE:

    processed += 1

    result = download_file(current_date)

    if result == "DOWNLOADED":

        downloaded += 1
        print("Downloaded:", current_date)

    elif result == "EXISTING":

        existing += 1

    else:

        unavailable.append(current_date)

        print("Unavailable:", current_date)

    # Progress every 30 calendar days
    if processed % 30 == 0:

        print(
            f"Progress: {processed}/{total_days} days | "
            f"Downloaded: {downloaded} | "
            f"Existing: {existing} | "
            f"Unavailable: {len(unavailable)}"
        )

    # Small delay between requests
    time.sleep(1.2)

    current_date += timedelta(days=1)


# -----------------------------------
# 7. SAVE UNAVAILABLE DATE REPORT
# -----------------------------------

missing_file = DATA_FOLDER / "all_unavailable_dates.txt"

with open(missing_file, "w", encoding="utf-8") as file:

    for missing_date in unavailable:
        file.write(str(missing_date) + "\n")


# -----------------------------------
# 8. SAVE COMPLETE DOWNLOAD REPORT
# -----------------------------------

report_file = DATA_FOLDER / "download_summary.txt"

with open(report_file, "w", encoding="utf-8") as file:

    file.write("NSE HISTORICAL DATA DOWNLOAD REPORT\n")
    file.write("-----------------------------------\n")
    file.write(f"Start date: {START_DATE}\n")
    file.write(f"End date: {END_DATE}\n")
    file.write(f"Total calendar days: {total_days}\n")
    file.write(f"New downloads: {downloaded}\n")
    file.write(f"Already existing: {existing}\n")
    file.write(f"Unavailable: {len(unavailable)}\n")


# -----------------------------------
# 9. FINAL SUMMARY
# -----------------------------------

print("\n====================================")
print("NSE DOWNLOAD COMPLETED")
print("====================================")

print("Total calendar days:", total_days)
print("New downloads:", downloaded)
print("Already existing:", existing)
print("Unavailable or failed:", len(unavailable))

print("\nUnavailable dates:")
print(missing_file)

print("\nDownload summary:")
print(report_file)

print("\nRaw data folder:")
print(DATA_FOLDER)
