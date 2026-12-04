
import numpy as np
import pandas as pd


def calculate_daily_returns(stock_prices):
    """Calculate daily stock returns for 2025."""

    prices = stock_prices.copy()

    prices["Date"] = pd.to_datetime(prices["Date"])
    prices = prices.sort_values("Date")
    prices = prices.set_index("Date")

    returns = prices.pct_change(fill_method=None)

    returns = returns.loc["2025-01-01":"2025-12-31"]
    returns = returns.dropna()

    return returns


def calculate_mean_variance(returns):
    """Calculate mean, variance and dominance relations."""

    # Convert decimal returns to percentage returns
    returns_pct = returns * 100

    mean_returns = returns_pct.mean()
    variances = returns_pct.var(ddof=1)

    banks = returns.columns.tolist()

    dominated_by = {bank: [] for bank in banks}
    dominates = {bank: [] for bank in banks}

    dominance_matrix = pd.DataFrame(
        0, index=banks, columns=banks
    )

    # Check all pairwise dominance relationships
    for a in banks:
        for b in banks:

            if a == b:
                continue

            higher_return = mean_returns[a] >= mean_returns[b]
            lower_risk = variances[a] <= variances[b]

            strict_improvement = (
                mean_returns[a] > mean_returns[b]
                or variances[a] < variances[b]
            )

            if higher_return and lower_risk and strict_improvement:

                dominance_matrix.loc[a, b] = 1

                dominates[a].append(b)
                dominated_by[b].append(a)

    # Identify efficient and dominated alternatives
    efficient_set = [
        bank for bank in banks
        if not dominated_by[bank]
    ]

    dominated_set = [
        bank for bank in banks
        if dominated_by[bank]
    ]

    summary = pd.DataFrame({
        "Bank": banks,
        "Mean Return (%)": mean_returns.values,
        "Variance (%^2)": variances.values,
        "Status": [
            "Efficient" if bank in efficient_set
            else "Dominated"
            for bank in banks
        ],
        "Dominated By": [
            ", ".join(dominated_by[bank])
            if dominated_by[bank] else "-"
            for bank in banks
        ]
    })

    return {
        "summary": summary,
        "mean_returns": mean_returns,
        "variances": variances,
        "dominance_matrix": dominance_matrix,
        "efficient_set": efficient_set,
        "dominated_set": dominated_set,
        "dominated_by": dominated_by,
        "dominates": dominates
    }
