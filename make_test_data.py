"""Generate a structured synthetic test CSV for SpendWise (5 years, ~2000 rows).
Spending has recurring bills, mild seasonality, slow inflation and modest noise,
like a real student budget. Run from the SpendWise folder:  python make_test_data.py
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
rows = []

for i, month in enumerate(pd.date_range("2020-01-01", "2024-12-01", freq="MS")):
    infl = 1 + 0.003 * i                      # slow upward trend
    m = month.month
    days = month.days_in_month

    def add(day, desc, cat, amt, typ="Expense"):
        d = month + pd.Timedelta(days=min(day, days) - 1)
        rows.append([d.strftime("%Y-%m-%d"), desc, cat, round(float(amt), 2), typ])

    add(1, "Monthly salary", "Salary", rng.normal(3500, 60), "Income")
    add(1, "Rent payment", "Rent", 1200 * infl)
    add(10, "Utility bills", "Utilities", (150 + 25 * (m in (6, 7, 8))) * infl + rng.normal(0, 12))
    for _ in range(rng.integers(12, 17)):     # food
        add(rng.integers(1, 29), "Food purchase", "Food & Drink", rng.uniform(10, 45) * infl)
    for _ in range(rng.integers(3, 6)):       # shopping, bigger in Nov/Dec
        scale = 1.6 if m in (11, 12) else 1.0
        add(rng.integers(1, 29), "Shopping", "Shopping", rng.uniform(30, 150) * scale * infl)
    for _ in range(rng.integers(2, 5)):
        add(rng.integers(1, 29), "Entertainment", "Entertainment", rng.uniform(15, 60) * infl)
    add(rng.integers(1, 29), "Gym / health", "Health & Fitness", rng.uniform(30, 80) * infl)
    if m in (6, 12):                          # holiday travel
        add(rng.integers(1, 29), "Travel", "Travel", rng.uniform(200, 450) * infl)

df = pd.DataFrame(rows, columns=["Date", "Transaction Description", "Category", "Amount", "Type"])
df = df.sort_values("Date").reset_index(drop=True)
df.to_csv("data/Test_Upload_Dataset.csv", index=False)
print(f"Created data/Test_Upload_Dataset.csv with {len(df)} rows")