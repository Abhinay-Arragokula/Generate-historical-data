[generate_historical_data.py](https://github.com/user-attachments/files/28873207/generate_historical_data.py)
# Generate-historical-dataimport pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

start_date = datetime(2022, 1, 1)
end_date = datetime(2025, 12, 31)
dates = pd.date_range(start_date, end_date, freq="D")

n = len(dates)
t = np.arange(n)

# Components:
# 1. Trend - gradual growth over time
trend = 50000 + t * 15

# 2. Yearly seasonality (festive season boost Nov-Dec, dip in Jun-Jul)
day_of_year = np.array([d.dayofyear for d in dates])
yearly_seasonality = 12000 * np.sin(2 * np.pi * (day_of_year - 80) / 365)

# 3. Weekly seasonality (weekends higher)
day_of_week = np.array([d.dayofweek for d in dates])
weekly_seasonality = np.where(day_of_week >= 5, 8000, 0)

# 4. Random noise
noise = np.random.normal(0, 4000, n)

# 5. Special events boost (Diwali/festive period - approx Oct-Nov)
festive_boost = np.zeros(n)
for i, d in enumerate(dates):
    if d.month in [10, 11] and d.day <= 25:
        festive_boost[i] = 18000 * np.exp(-(((d.day - 10) / 8) ** 2))

revenue = trend + yearly_seasonality + weekly_seasonality + festive_boost + noise
revenue = np.clip(revenue, 5000, None).round(2)

df = pd.DataFrame({
    "Date": dates,
    "Revenue": revenue
})

# Additional features that could be used for regression
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["DayOfWeek"] = df["Date"].dt.dayofweek
df["DayOfYear"] = df["Date"].dt.dayofyear
df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)
df["Quarter"] = df["Date"].dt.quarter

# Marketing spend (correlated with revenue, with some lag effect)
df["MarketingSpend"] = (revenue * 0.08 + np.random.normal(0, 500, n)).clip(500, None).round(2)

# Units sold (correlated with revenue)
df["UnitsSold"] = (revenue / np.random.uniform(180, 220, n)).round().astype(int)

df.to_csv("historical_sales.csv", index=False)
print(f"Generated {len(df)} days of data")
print(df.head())
print(df.tail())
print(f"\nDate range: {df['Date'].min()} to {df['Date'].max()}")
print(f"Revenue range: {df['Revenue'].min():.2f} to {df['Revenue'].max():.2f}")
