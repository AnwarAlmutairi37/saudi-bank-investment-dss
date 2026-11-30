
import yfinance as yf
import pandas as pd
from pathlib import Path


ROOT = Path(__file__).resolve().parent

BANKS = {
    "Al Rajhi": "1120.SR",
    "SNB": "1180.SR",
    "Riyad Bank": "1010.SR",
    "Alinma": "1150.SR",
    "SAB": "1060.SR",
    "BSF": "1050.SR",
    "ANB": "1080.SR",
    "Albilad": "1140.SR",
    "SAIB": "1030.SR",
    "AlJazira": "1020.SR"
}

START_DATE = "2024-12-25"
END_DATE = "2026-01-01"

all_prices = {}

print("\nDOWNLOADING HISTORICAL STOCK PRICES")
print("=" * 60)

for bank, ticker in BANKS.items():

    print(f"\nDownloading {bank} ({ticker})...")

    stock = yf.Ticker(ticker)

    history = stock.history(
        start=START_DATE,
        end=END_DATE,
        interval="1d",
        auto_adjust=False
    )

    if history.empty:
        raise ValueError(f"No data received for {bank}")

    prices = history["Adj Close"].copy()

    prices.index = (
        pd.to_datetime(prices.index)
        .tz_localize(None)
        .normalize()
    )

    all_prices[bank] = prices

    print(f"Records: {len(prices)}")
    print(f"Missing values: {prices.isna().sum()}")


# Combine all bank prices
stock_prices = pd.DataFrame(all_prices)

stock_prices.index.name = "Date"
stock_prices = stock_prices.sort_index()

print("\nDOWNLOADED DATA SUMMARY")
print("=" * 60)

print("Number of banks:", len(stock_prices.columns))
print("Number of records:", len(stock_prices))

print("\nMissing values:")
print(stock_prices.isna().sum())

print("\nDuplicate dates:")
print(stock_prices.index.duplicated().sum())

print("\nZero or negative prices:")
print((stock_prices <= 0).sum())

print("\nDate range:")
print(stock_prices.index.min())
print(stock_prices.index.max())


# Calculate historical returns without forward filling
returns = stock_prices.pct_change(fill_method=None)

returns = returns.loc["2025-01-01":"2025-12-31"]

complete_returns = returns.dropna()

all_zero_returns = complete_returns[
    (complete_returns == 0).all(axis=1)
]

print("\nComplete daily return observations:")
print(len(complete_returns))

print("\nDates with zero returns for all banks:")
print(len(all_zero_returns))
print(all_zero_returns.index)


# Save new data without overwriting the original file
output_path = ROOT / "data" / "stock_prices_new.csv"

stock_prices.to_csv(output_path)

print("\nDATA DOWNLOAD COMPLETED")
print("=" * 60)
print("File saved to:", output_path)
