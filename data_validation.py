
import pandas as pd
import numpy as np
from pathlib import Path


ROOT = Path(__file__).resolve().parent

decision_matrix = pd.read_csv(
    ROOT / "data" / "decision_matrix.csv"
)

stock_prices = pd.read_csv(
    ROOT / "data" / "stock_prices.csv"
)

banks = decision_matrix["Bank"].tolist()
criteria = [f"C{i}" for i in range(1, 9)]


# ==========================================
# 1. DECISION MATRIX VALIDATION
# ==========================================

print("\nDECISION MATRIX VALIDATION")
print("=" * 60)

print("Number of banks:", len(decision_matrix))
print("Number of criteria:", len(criteria))

print("\nMissing values:")
print(decision_matrix.isnull().sum())

print("\nDuplicate banks:")
print(decision_matrix["Bank"].duplicated().sum())

print("\nDuplicate rows:")
print(decision_matrix.duplicated().sum())

print("\nInvalid numerical values:")

numeric_data = decision_matrix[criteria].apply(
    pd.to_numeric, errors="coerce"
)

print(
    (~np.isfinite(numeric_data)).sum()
)

print("\nCriteria statistics:")
print(numeric_data.describe().round(4))


# ==========================================
# 2. STOCK PRICE VALIDATION
# ==========================================

print("\nSTOCK PRICE VALIDATION")
print("=" * 60)

print("Number of records:", len(stock_prices))

stock_prices["Date"] = pd.to_datetime(
    stock_prices["Date"], errors="coerce"
)

print("\nInvalid dates:")
print(stock_prices["Date"].isna().sum())

print("\nDate range:")
print("Start:", stock_prices["Date"].min())
print("End:", stock_prices["Date"].max())

print("\nDuplicate dates:")
print(stock_prices["Date"].duplicated().sum())

print("\nMissing values:")
print(stock_prices.isnull().sum())

missing_banks = [
    bank for bank in banks
    if bank not in stock_prices.columns
]

print("\nMissing banks:", missing_banks)

if missing_banks:
    raise ValueError("Missing bank price columns.")

prices = stock_prices[banks].apply(
    pd.to_numeric, errors="coerce"
)

print("\nInvalid numerical prices:")
print((~np.isfinite(prices)).sum())

print("\nZero or negative prices:")
print((prices <= 0).sum())


# ==========================================
# 3. TRADING DATE VALIDATION
# ==========================================

print("\nTRADING DATE VALIDATION")
print("=" * 60)

stock_prices = stock_prices.sort_values("Date")

# Saudi Exchange trading days: Sunday to Thursday
# Friday = 4, Saturday = 5

weekend_records = stock_prices[
    stock_prices["Date"].dt.dayofweek.isin([4, 5])
]

print("\nFriday and Saturday records:")
print(len(weekend_records))

if not weekend_records.empty:
    print(
        weekend_records["Date"].to_string(index=False)
    )


# ==========================================
# 4. DAILY RETURN VALIDATION
# ==========================================

print("\nDAILY RETURN VALIDATION")
print("=" * 60)

prices = stock_prices.set_index("Date")[banks]
prices = prices.apply(pd.to_numeric, errors="coerce")

returns = prices.pct_change(fill_method=None)

returns = returns.loc["2025-01-01":"2025-12-31"]
returns = returns.dropna()

print("\nNumber of daily return observations:")
print(len(returns))

print("\nZero-return observations per bank:")
print((returns == 0).sum())

# Dates when all ten banks have zero returns
all_zero_returns = returns[
    (returns == 0).all(axis=1)
]

print("\nDates with zero returns for all banks:")
print(len(all_zero_returns))

for date in all_zero_returns.index:
    print(date.strftime("%Y-%m-%d"), date.day_name())

print("\nMinimum and maximum daily returns (%):")

return_summary = pd.DataFrame({
    "Minimum Return (%)": returns.min() * 100,
    "Maximum Return (%)": returns.max() * 100
})

print(return_summary.round(4))

print("\nLarge daily price movements (above 10%):")

large_movements = returns.abs() > 0.10

for bank in banks:
    flagged = returns.loc[large_movements[bank], bank]

    if not flagged.empty:
        print(f"\n{bank}:")
        print((flagged * 100).round(4))


# ==========================================
# 5. DATA CONSISTENCY
# ==========================================

print("\nDATA CONSISTENCY")
print("=" * 60)

print("All required banks available:", not missing_banks)

print("Expected criteria available:",
      all(c in decision_matrix.columns for c in criteria))

print("Number of alternatives:", len(banks))

print("\nDATA VALIDATION COMPLETED")
print("=" * 60)
