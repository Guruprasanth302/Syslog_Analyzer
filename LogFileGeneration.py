"""Generate a monthly network log Excel file with multi-sheet AP signal metrics."""

from calendar import monthrange
from datetime import datetime, timedelta
import pandas as pd
from pathlib import Path
import random
import sys


STORE_IDS = ["0770", "2943"]
APS_PER_STORE = 5
ROWS_PER_DAY = 30_000
OUTPUT_XLSX = Path("network_log.xlsx")


def classify_signal(dbm: int) -> str:
    """Return signal status label for a given dBm value."""
    if -50 <= dbm <= -30:
        return "excellent"
    if -80 <= dbm < -50:
        return "fair"
    return "weak"


def month_day_dates(year: int, month: int) -> list[datetime]:
    """Return datetime objects representing each day in the specified month."""
    days_in_month = monthrange(year, month)[1]
    return [datetime(year, month, day) for day in range(1, days_in_month + 1)]


def generate_day_records(day: datetime) -> list[dict]:
    """Create synthetic AP records for a specific day with ascending times."""
    records = []
    formatted_date = day.strftime("%B %d")
    # Generate unique seconds within the day, then sort to keep times ascending.
    times_seconds = sorted(random.sample(range(86_400), ROWS_PER_DAY))

    for seconds_into_day in times_seconds:
        store_id = random.choice(STORE_IDS)
        ap_idx = random.randint(1, APS_PER_STORE)
        strength = random.randint(-90, -30)
        timestamp = (day + timedelta(seconds=seconds_into_day)).time().replace(microsecond=0)
        records.append(
            {
                "date": formatted_date,
                "time": timestamp.isoformat(),
                "store_id": store_id,
                "ap_number": f"AP-{ap_idx:02d}",
                "ip_address": f"192.168.{int(store_id) % 255}.{ap_idx + 10}",
                "signal_strength_dbm": strength,
                "signal_status": classify_signal(strength),
            }
        )

    return records


def write_excel(path: Path) -> bool:
    """Write a multi-sheet Excel file for every day in November (current year)."""
    try:
        now = datetime.now()
        target_year = now.year
        target_month = 11  # November
        days = month_day_dates(target_year, target_month)
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            for day in days:
                sheet_name = day.strftime("%b_%d")
                day_records = generate_day_records(day)
                pd.DataFrame(day_records).to_excel(writer, sheet_name=sheet_name, index=False)
                print(f"Wrote {ROWS_PER_DAY} rows for {sheet_name}")
        return True
    except Exception as exc:
        print(f"Failed to write Excel file: {exc}")
        return False


def main() -> None:
    if write_excel(OUTPUT_XLSX):
        print(f"Excel log written to {OUTPUT_XLSX.resolve()}")
    else:
        raise RuntimeError(
            "Failed to write Excel file. Ensure pandas is installed "
            "(`pip install pandas openpyxl`) and try again."
        )


if __name__ == "__main__":
    main()

