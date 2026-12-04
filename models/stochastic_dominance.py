
import numpy as np
import pandas as pd


def calculate_stochastic_dominance(returns):
    """Calculate first and second-degree stochastic dominance."""

    if returns.empty:
        raise ValueError("Return data cannot be empty.")

    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Returns must be finite.")

    banks = returns.columns.tolist()

    # Convert returns to percentages
    returns_pct = returns * 100

    # Common evaluation points for all distributions
    x = np.sort(
        np.unique(returns_pct.to_numpy().flatten())
    )

    cdf = {}
    integrated_cdf = {}

    # Calculate empirical CDF for each bank
    for bank in banks:

        values = np.sort(returns_pct[bank].to_numpy())

        cdf[bank] = (
            np.searchsorted(values, x, side="right")
            / len(values)
        )

        # Calculate the exact cumulative area
        # under the empirical step-function CDF
        integrated_cdf[bank] = np.concatenate([
            [0.0],
            np.cumsum(cdf[bank][:-1] * np.diff(x))
        ])

    # Initialize dominance matrices
    fsd_matrix = pd.DataFrame(
        0, index=banks, columns=banks
    )

    ssd_matrix = pd.DataFrame(
        0, index=banks, columns=banks
    )

    tolerance = 1e-10

    # Compare every pair of banks
    for a in banks:
        for b in banks:

            if a == b:
                continue

            # First-Degree Stochastic Dominance
            fsd_difference = cdf[a] - cdf[b]

            if (
                np.all(fsd_difference <= tolerance)
                and np.any(fsd_difference < -tolerance)
            ):
                fsd_matrix.loc[a, b] = 1

            # Second-Degree Stochastic Dominance
            ssd_difference = (
                integrated_cdf[a] - integrated_cdf[b]
            )

            if (
                np.all(ssd_difference <= tolerance)
                and np.any(ssd_difference < -tolerance)
            ):
                ssd_matrix.loc[a, b] = 1

    # Identify dominated alternatives
    fsd_dominated_by = {
        bank: [
            other for other in banks
            if fsd_matrix.loc[other, bank] == 1
        ]
        for bank in banks
    }

    ssd_dominated_by = {
        bank: [
            other for other in banks
            if ssd_matrix.loc[other, bank] == 1
        ]
        for bank in banks
    }

    # Identify efficient sets
    fsd_efficient_set = [
        bank for bank in banks
        if not fsd_dominated_by[bank]
    ]

    ssd_efficient_set = [
        bank for bank in banks
        if not ssd_dominated_by[bank]
    ]

    # Create summary table
    summary = pd.DataFrame({
        "Bank": banks,

        "FSD Status": [
            "Efficient" if bank in fsd_efficient_set
            else "Dominated"
            for bank in banks
        ],

        "FSD Dominated By": [
            ", ".join(fsd_dominated_by[bank])
            if fsd_dominated_by[bank] else "-"
            for bank in banks
        ],

        "SSD Status": [
            "Efficient" if bank in ssd_efficient_set
            else "Dominated"
            for bank in banks
        ],

        "SSD Dominated By": [
            ", ".join(ssd_dominated_by[bank])
            if ssd_dominated_by[bank] else "-"
            for bank in banks
        ]
    })

    return {
        "summary": summary,
        "x": x,
        "cdf": cdf,
        "integrated_cdf": integrated_cdf,
        "fsd_matrix": fsd_matrix,
        "ssd_matrix": ssd_matrix,
        "fsd_efficient_set": fsd_efficient_set,
        "ssd_efficient_set": ssd_efficient_set,
        "fsd_dominated_by": fsd_dominated_by,
        "ssd_dominated_by": ssd_dominated_by
    }
