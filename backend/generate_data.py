"""Generate synthetic Indian Rupee expense dataset with realistic spikes."""

from __future__ import annotations

import datetime as dt
import os
import uuid
import numpy as np
import pandas as pd


DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "expenses.csv")


def generate_expenses_csv(output_path: str = DATA_PATH, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    today = dt.date.today()
    month_start = today.replace(day=1)

    merchants_by_cat = {
        "Food": [
            ("College Canteen", 35, 120),
            ("Chai Point", 30, 95),
            ("Zomato", 90, 220),
            ("Swiggy", 85, 210),
            ("Udupi Darshini", 45, 150),
            ("Third Wave Coffee", 110, 190),
        ],
        "Travel": [
            ("Rapido Bike", 25, 95),
            ("Namma Metro", 20, 60),
            ("Auto Rickshaw", 40, 140),
            ("BMTC Bus Pass", 35, 110),
            ("Uber Moto", 45, 165),
            ("IRCTC Express", 120, 250),
        ],
        "Essentials": [
            ("Blinkit Groceries", 140, 480),
            ("Zepto Daily", 110, 420),
            ("MedPlus Pharmacy", 120, 520),
            ("DMart Express", 220, 600),
            ("Jio Fiber Topup", 250, 599),
            ("Airtel Prepaid", 199, 499),
        ],
        "Leisure": [
            ("BookMyShow", 180, 420),
            ("Spotify Premium", 119, 199),
            ("PVR Popcorn", 160, 480),
            ("Steam Wallet", 200, 500),
            ("Crossword Books", 220, 490),
        ],
        "Other": [
            ("Campus Stationery", 45, 180),
            ("Printout & Xerox", 25, 90),
            ("Laundry Express", 120, 260),
        ],
    }

    rows: list[dict] = []
    # ~76 baseline rows across the last 60 days
    for i in range(76):
        days_ago = int(rng.integers(0, 60))
        tx_date = today - dt.timedelta(days=days_ago)
        category = str(
            rng.choice(
                ["Food", "Travel", "Essentials", "Leisure", "Other"],
                p=[0.36, 0.24, 0.18, 0.14, 0.08],
            )
        )
        choices = merchants_by_cat[category]
        merchant, low, high = choices[int(rng.integers(0, len(choices)))]
        amount = round(float(rng.uniform(low, high)), 2)
        rows.append(
            {
                "id": f"tx_{uuid.uuid4().hex[:10]}",
                "date": tx_date.isoformat(),
                "amount": amount,
                "merchant": merchant,
                "category": category,
            }
        )

    # Inject realistic outliers in the current month & recent weeks
    def clamp_current_month(day_offset: int) -> str:
        candidate = today - dt.timedelta(days=day_offset)
        if candidate < month_start:
            candidate = month_start
        return candidate.isoformat()

    spikes = [
        (clamp_current_month(2), 1450.0, "Zomato Party Order", "Food"),
        (clamp_current_month(5), 2200.0, "BookMyShow IMAX Group", "Leisure"),
        (clamp_current_month(8), 1890.0, "Uber Intercity Airport", "Travel"),
        (clamp_current_month(11), 2450.0, "DMart Monthly Bulk", "Essentials"),
        ((today - dt.timedelta(days=34)).isoformat(), 1620.0, "Swiggy Weekend Feast", "Food"),
        ((today - dt.timedelta(days=42)).isoformat(), 1950.0, "IRCTC Tatkal Booking", "Travel"),
    ]
    for date_str, amount, merchant, category in spikes:
        rows.append(
            {
                "id": f"tx_{uuid.uuid4().hex[:10]}",
                "date": date_str,
                "amount": amount,
                "merchant": merchant,
                "category": category,
            }
        )

    df = pd.DataFrame(rows).sort_values("date", ascending=False).reset_index(drop=True)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    generated = generate_expenses_csv()
    print(f"Generated {len(generated)} rows at {DATA_PATH}")
