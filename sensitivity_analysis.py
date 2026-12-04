
import numpy as np
import pandas as pd

from models.ahp import hierarchical_ahp, CRITERIA
from models.topsis import calculate_topsis


def adjust_weights(weights, criterion_index, new_weight):
    """Change one weight and proportionally adjust the others."""

    weights = np.asarray(weights, dtype=float)

    if weights.shape != (8,):
        raise ValueError("Exactly 8 weights are required.")

    if not np.all(np.isfinite(weights)):
        raise ValueError("Weights must be finite.")

    if np.any(weights < 0):
        raise ValueError("Weights cannot be negative.")

    if not np.isclose(weights.sum(), 1):
        raise ValueError("Weights must sum to 1.")

    if not 0 <= criterion_index < 8:
        raise ValueError("Invalid criterion index.")

    if not 0 <= new_weight <= 1:
        raise ValueError("New weight must be between 0 and 1.")

    old_weight = weights[criterion_index]

    if old_weight == 1:
        raise ValueError(
            "Cannot proportionally adjust zero remaining weights."
        )

    adjusted_weights = weights.copy()

    # Proportionally adjust all other weights
    adjusted_weights *= (
        (1 - new_weight) / (1 - old_weight)
    )

    adjusted_weights[criterion_index] = new_weight

    return adjusted_weights


def one_at_a_time_analysis(
    decision_matrix,
    weights,
    criterion_index,
    new_weight
):
    """Compare TOPSIS rankings before and after a weight change."""

    original_result = calculate_topsis(
        decision_matrix,
        weights
    )

    new_weights = adjust_weights(
        weights,
        criterion_index,
        new_weight
    )

    modified_result = calculate_topsis(
        decision_matrix,
        new_weights
    )

    original = original_result["ranking"][
        ["Bank", "Rank", "TOPSIS Score"]
    ].rename(columns={
        "Rank": "Original Rank",
        "TOPSIS Score": "Original Score"
    })

    modified = modified_result["ranking"][
        ["Bank", "Rank", "TOPSIS Score"]
    ].rename(columns={
        "Rank": "New Rank",
        "TOPSIS Score": "New Score"
    })

    comparison = original.merge(
        modified,
        on="Bank"
    )

    comparison["Rank Change"] = (
        comparison["Original Rank"]
        - comparison["New Rank"]
    )

    comparison = comparison.sort_values(
        "New Rank"
    ).reset_index(drop=True)

    unchanged = int(
        (comparison["Rank Change"] == 0).sum()
    )

    original_top = original.loc[
        original["Original Rank"] == 1, "Bank"
    ].tolist()

    new_top = modified.loc[
        modified["New Rank"] == 1, "Bank"
    ].tolist()

    weights_table = pd.DataFrame({
        "Criterion": CRITERIA,
        "Original Weight": weights,
        "Modified Weight": new_weights
    })

    return {
        "comparison": comparison,
        "weights_table": weights_table,
        "original_weights": weights,
        "modified_weights": new_weights,
        "original_top": original_top,
        "new_top": new_top,
        "top_changed": set(original_top) != set(new_top),
        "unchanged_positions": unchanged,
        "stability_percentage": (
            unchanged / len(comparison) * 100
        )
    }


def scenario_analysis(decision_matrix):
    """Compare TOPSIS rankings across investor profiles."""

    profiles = {
        "Balanced Investor": [1, 1, 1],

        "Risk-Averse Investor": [
            1, 1/5, 1/5
        ],

        "Return-Oriented Investor": [
            1/5, 1, 5
        ],

        "Financial Performance-Oriented Investor": [
            5, 5, 1
        ]
    }

    scenario_results = {}

    comparison = decision_matrix[["Bank"]].copy()

    for profile, main_comparisons in profiles.items():

        ahp_result = hierarchical_ahp(
            main_comparisons=main_comparisons,
            financial_comparisons=[1, 1, 1],
            investment_comparisons=[1, 1, 1],
            risk_comparisons=[1]
        )

        weights = ahp_result["global_weights"]

        topsis_result = calculate_topsis(
            decision_matrix,
            weights
        )

        ranking = topsis_result["ranking"]

        scenario_results[profile] = {
            "ahp": ahp_result,
            "weights": weights,
            "ranking": ranking
        }

        profile_ranks = ranking[
            ["Bank", "Rank"]
        ].rename(columns={
            "Rank": profile
        })

        comparison = comparison.merge(
            profile_ranks,
            on="Bank"
        )

    return {
        "scenarios": scenario_results,
        "comparison": comparison
    }
