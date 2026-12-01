
import os
from datetime import date, timedelta

folder = "data/raw/equity"

start_date = date(2025, 7, 1)
end_date = date(2025, 10, 20)

existing_files = set(os.listdir(folder))

current_date = start_date

print("ZIP FILE CHECK: JULY TO OCTOBER 2025")
print("--------------------------------------")

while current_date <= end_date:

    date_text = current_date.strftime("%Y%m%d")

    new_name = f"BhavCopy_NSE_CM_0_0_0_{date_text}_F_0000.csv.zip"
    old_name = f"cm{current_date.strftime('%d%b%Y').upper()}bhav.csv.zip"

    if new_name in existing_files:
        status = "FOUND - New format"
    elif old_name in existing_files:
        status = "FOUND - Old format"
    else:
        status = "NOT FOUND"

    print(current_date, ":", status)

    current_date += timedelta(days=1)
