
import numpy as np
import pandas as pd


CRITERIA_COLUMNS = [
    "C1", "C2", "C3", "C4",
    "C5", "C6", "C7", "C8"
]

# True = Maximize, False = Minimize
BENEFIT_CRITERIA = np.array([
    True, True, True, True,
    False, False, False, False
])


def calculate_topsis(decision_matrix, weights):
    """Rank banks using the classical TOPSIS method."""

    banks = decision_matrix["Bank"].tolist()

    X = decision_matrix[CRITERIA_COLUMNS].to_numpy(
        dtype=float
    )

    weights = np.asarray(weights, dtype=float)

    # Validate inputs
    if weights.shape != (8,):
        raise ValueError("Exactly 8 weights are required.")

    if not np.all(np.isfinite(weights)):
        raise ValueError("Weights must be finite.")

    if np.any(weights < 0):
        raise ValueError("Weights cannot be negative.")

    if not np.isclose(weights.sum(), 1):
        raise ValueError("Weights must sum to 1.")

    if not np.all(np.isfinite(X)):
        raise ValueError("Invalid decision matrix values.")

    # Step 1: Vector Normalization
    denominators = np.sqrt(np.sum(X ** 2, axis=0))

    R = np.divide(
        X,
        denominators,
        out=np.zeros_like(X),
        where=denominators != 0
    )

    # Step 2: Weighted Normalized Matrix
    V = R * weights

    # Step 3: Ideal and Negative-Ideal Solutions
    ideal = np.where(
        BENEFIT_CRITERIA,
        V.max(axis=0),
        V.min(axis=0)
    )

    negative_ideal = np.where(
        BENEFIT_CRITERIA,
        V.min(axis=0),
        V.max(axis=0)
    )

    # Step 4: Separation Distances
    S_positive = np.sqrt(
        np.sum((V - ideal) ** 2, axis=1)
    )

    S_negative = np.sqrt(
        np.sum((V - negative_ideal) ** 2, axis=1)
    )

    # Step 5: Relative Closeness
    total_distance = S_positive + S_negative

    scores = np.divide(
        S_negative,
        total_distance,
        out=np.full_like(S_negative, 0.5),
        where=total_distance != 0
    )

    # Create ranking table
    ranking = pd.DataFrame({
        "Bank": banks,
        "S+": S_positive,
        "S-": S_negative,
        "TOPSIS Score": scores
    })

    ranking["Rank"] = ranking["TOPSIS Score"].rank(
        ascending=False,
        method="min"
    ).astype(int)

    ranking = ranking.sort_values(
        "Rank"
    ).reset_index(drop=True)

    ranking = ranking[
        ["Rank", "Bank", "S+", "S-", "TOPSIS Score"]
    ]

    return {
        "decision_matrix": X,
        "normalized_matrix": R,
        "weighted_matrix": V,
        "ideal_solution": ideal,
        "negative_ideal_solution": negative_ideal,
        "positive_distances": S_positive,
        "negative_distances": S_negative,
        "scores": scores,
        "ranking": ranking
    }
