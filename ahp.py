
import numpy as np


CRITERIA = [
    "Net Profit Growth",
    "Return on Equity",
    "Forward Dividend Yield",
    "Annual Stock Return",
    "Stock Volatility",
    "NPL Ratio",
    "Cost-to-Income Ratio",
    "P/E Ratio"
]


# Saaty's Random Index
RI = {
    1: 0.00,
    2: 0.00,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
    10: 1.49
}


def build_pairwise_matrix(n, comparisons):
    """Construct a reciprocal pairwise comparison matrix."""

    if len(comparisons) != n * (n - 1) // 2:
        raise ValueError("Invalid number of comparisons.")

    matrix = np.ones((n, n))
    k = 0

    for i in range(n):
        for j in range(i + 1, n):
            value = float(comparisons[k])

            if not np.isfinite(value) or not 1 / 9 <= value <= 9:
                raise ValueError("Comparison must be between 1/9 and 9.")

            matrix[i, j] = value
            matrix[j, i] = 1 / value
            k += 1

    return matrix


def calculate_ahp(matrix):
    """Calculate AHP weights and consistency measures."""

    n = matrix.shape[0]

    # Initial weights using normalized row sums
    row_sums = matrix.sum(axis=1)
    initial_weights = row_sums / row_sums.sum()

    # Principal eigenvector
    eigenvalues, eigenvectors = np.linalg.eig(matrix)

    index = np.argmax(eigenvalues.real)
    lambda_max = float(eigenvalues[index].real)

    weights = np.abs(eigenvectors[:, index].real)
    weights = weights / weights.sum()

    # Consistency measures
    ci = max(0.0, (lambda_max - n) / (n - 1)) if n > 1 else 0.0

    ri = RI[n]

    cr = ci / ri if ri > 0 else None

    consistent = cr is None or cr < 0.10

    return {
        "matrix": matrix,
        "initial_weights": initial_weights,
        "weights": weights,
        "lambda_max": lambda_max,
        "CI": ci,
        "RI": ri,
        "CR": cr,
        "consistent": consistent
    }


def hierarchical_ahp(
    main_comparisons,
    financial_comparisons,
    investment_comparisons,
    risk_comparisons
):
    """Calculate the eight global criteria weights."""

    # Construct the four pairwise comparison matrices
    main_matrix = build_pairwise_matrix(3, main_comparisons)
    financial_matrix = build_pairwise_matrix(3, financial_comparisons)
    investment_matrix = build_pairwise_matrix(3, investment_comparisons)
    risk_matrix = build_pairwise_matrix(2, risk_comparisons)

    # Calculate local weights
    main = calculate_ahp(main_matrix)
    financial = calculate_ahp(financial_matrix)
    investment = calculate_ahp(investment_matrix)
    risk = calculate_ahp(risk_matrix)

    mw = main["weights"]
    fw = financial["weights"]
    iw = investment["weights"]
    rw = risk["weights"]

    # Calculate global weights in C1-C8 order
    global_weights = np.array([
        mw[0] * fw[0],  # C1: Profit Growth
        mw[0] * fw[1],  # C2: ROE
        mw[1] * iw[0],  # C3: Dividend Yield
        mw[1] * iw[1],  # C4: Stock Return
        mw[2] * rw[0],  # C5: Stock Volatility
        mw[2] * rw[1],  # C6: NPL Ratio
        mw[0] * fw[2],  # C7: CIR
        mw[1] * iw[2]   # C8: P/E Ratio
    ])

    groups = {
        "Main Criteria": main,
        "Financial Performance": financial,
        "Investment Attractiveness": investment,
        "Risk Reduction": risk
    }

    inconsistent_groups = [
        name for name, result in groups.items()
        if not result["consistent"]
    ]

    return {
        "criteria": CRITERIA,
        "global_weights": global_weights,
        "groups": groups,
        "consistent": len(inconsistent_groups) == 0,
        "inconsistent_groups": inconsistent_groups
    }
