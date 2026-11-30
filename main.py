
from models.ahp import hierarchical_ahp


# Test case: Equal importance in all comparisons
result = hierarchical_ahp(
    main_comparisons=[1, 1, 1],
    financial_comparisons=[1, 1, 1],
    investment_comparisons=[1, 1, 1],
    risk_comparisons=[1]
)


print("\nHIERARCHICAL AHP RESULTS")
print("=" * 50)

# Display matrices and consistency results
for name, group in result["groups"].items():

    print(f"\n{name}")
    print("Pairwise Comparison Matrix:")
    print(group["matrix"])

    print("Local Weights:", group["weights"].round(6))
    print(f"Lambda Max: {group['lambda_max']:.6f}")
    print(f"CI: {group['CI']:.6f}")

    if group["CR"] is None:
        print("CR: N/A (Always consistent)")
    else:
        print(f"CR: {group['CR']:.4%}")

    print("Consistent:", group["consistent"])


# Display global criteria weights
print("\nGLOBAL CRITERIA WEIGHTS")
print("=" * 50)

for criterion, weight in zip(
    result["criteria"],
    result["global_weights"]
):
    print(f"{criterion:30s}: {weight:.4%}")

print(f"\nTotal Weight: {sum(result['global_weights']):.4%}")


# Display overall consistency status
if result["consistent"]:
    print("\nAll comparisons are consistent.")
else:
    print("\nWARNING: Inconsistent comparisons detected.")
    print("Groups to review:", result["inconsistent_groups"])
    print("Weights are still calculated.")


# ==========================================
# TOPSIS IMPLEMENTATION
# ==========================================

import pandas as pd
from pathlib import Path
from models.topsis import calculate_topsis


# Load the decision matrix
data_path = (
    Path(__file__).resolve().parent
    / "data"
    / "decision_matrix.csv"
)

decision_matrix = pd.read_csv(data_path)

# Get the weights calculated by AHP
weights = result["global_weights"]

# Apply TOPSIS
topsis_result = calculate_topsis(
    decision_matrix,
    weights
)

print("\nTOPSIS RESULTS")
print("=" * 60)

print("\nStep 1: Normalized Decision Matrix")
print(topsis_result["normalized_matrix"].round(4))

print("\nStep 2: Weighted Normalized Matrix")
print(topsis_result["weighted_matrix"].round(4))

print("\nStep 3: Ideal Solution")
print(topsis_result["ideal_solution"].round(4))

print("\nNegative-Ideal Solution")
print(topsis_result["negative_ideal_solution"].round(4))

print("\nStep 4 & 5: Separation Distances and Ranking")
print(
    topsis_result["ranking"].round(4).to_string(index=False)
)

if not result["consistent"]:
    print("\nWARNING: Provisional ranking.")
    print("AHP comparisons are inconsistent.")
    print("Reviewing the comparisons is recommended.")


# ==========================================
# MEAN-VARIANCE DOMINANCE
# ==========================================

from models.mean_variance import (
    calculate_daily_returns,
    calculate_mean_variance
)


# Load historical stock prices
stock_path = (
    Path(__file__).resolve().parent
    / "data"
    / "stock_prices.csv"
)

stock_prices = pd.read_csv(stock_path)

# Keep only the required columns
stock_prices = stock_prices[
    ["Date"] + decision_matrix["Bank"].tolist()
]

# Calculate daily returns
daily_returns = calculate_daily_returns(stock_prices)

# Apply Mean-Variance Dominance
mv_result = calculate_mean_variance(daily_returns)

print("\nMEAN-VARIANCE DOMINANCE RESULTS")
print("=" * 60)

print("\nNumber of Daily Return Observations:")
print(len(daily_returns))

print("\nMean and Variance Analysis:")
print(
    mv_result["summary"].round(6).to_string(index=False)
)

print("\nDominance Matrix:")
print(mv_result["dominance_matrix"])

print("\nEfficient Set:")
print(mv_result["efficient_set"])

print("\nDominated Set:")
print(mv_result["dominated_set"])


# ==========================================
# STOCHASTIC DOMINANCE (FSD & SSD)
# ==========================================

from models.stochastic_dominance import (
    calculate_stochastic_dominance
)


# Apply stochastic dominance
sd_result = calculate_stochastic_dominance(
    daily_returns
)

print("\nSTOCHASTIC DOMINANCE RESULTS")
print("=" * 60)

print("\nFirst-Degree Stochastic Dominance Matrix:")
print(sd_result["fsd_matrix"])

print("\nFSD Efficient Set:")
print(sd_result["fsd_efficient_set"])

print("\nSecond-Degree Stochastic Dominance Matrix:")
print(sd_result["ssd_matrix"])

print("\nSSD Efficient Set:")
print(sd_result["ssd_efficient_set"])

print("\nStochastic Dominance Summary:")
print(
    sd_result["summary"].to_string(index=False)
)

print("\nNumber of FSD Dominance Relations:")
print(sd_result["fsd_matrix"].to_numpy().sum())

print("\nNumber of SSD Dominance Relations:")
print(sd_result["ssd_matrix"].to_numpy().sum())


# ==========================================
# UTILITY THEORY
# ==========================================

from models.utility import calculate_utility


# Example investor inputs
investment_amount = 10000
risk_tolerance = 10000

# Apply Utility Theory
utility_result = calculate_utility(
    daily_returns,
    investment_amount,
    risk_tolerance
)

print("\nUTILITY THEORY RESULTS")
print("=" * 60)

print(f"\nInvestment Amount: {investment_amount} SAR")
print(f"Risk Tolerance: {risk_tolerance} SAR")

print("\nNumber of Historical Outcomes:")
print(utility_result["number_of_outcomes"])

print("\nExpected Utility Analysis:")
print(
    utility_result["summary"].round(6).to_string(index=False)
)

print("\nHighest Certainty Equivalent:")
print(
    utility_result["summary"].iloc[0]["Bank"]
)


# ==========================================
# SENSITIVITY ANALYSIS
# ==========================================

from models.sensitivity_analysis import (
    one_at_a_time_analysis,
    scenario_analysis
)


# Test 1: One-at-a-Time Analysis
# Increase Stock Volatility weight to 40%

sensitivity_result = one_at_a_time_analysis(
    decision_matrix=decision_matrix,
    weights=result["global_weights"],
    criterion_index=4,
    new_weight=0.40
)

print("\nSENSITIVITY ANALYSIS RESULTS")
print("=" * 60)

print("\nONE-AT-A-TIME ANALYSIS")

print("\nOriginal and Modified Weights:")
print(
    sensitivity_result["weights_table"]
    .round(6)
    .to_string(index=False)
)

print("\nRanking Comparison:")
print(
    sensitivity_result["comparison"]
    .round(4)
    .to_string(index=False)
)

print("\nOriginal Top Bank:")
print(sensitivity_result["original_top"])

print("\nNew Top Bank:")
print(sensitivity_result["new_top"])

print("\nTop Bank Changed:")
print(sensitivity_result["top_changed"])

print("\nRanking Stability:")
print(
    f"{sensitivity_result['stability_percentage']:.2f}%"
)

print("\nTotal Modified Weight:")
print(
    sensitivity_result["modified_weights"].sum()
)


# Test 2: Scenario Analysis

scenarios = scenario_analysis(decision_matrix)

print("\nSCENARIO ANALYSIS")
print("=" * 60)

for profile, profile_result in scenarios["scenarios"].items():

    print(f"\n{profile}")

    print("Criteria Weights:")
    print(profile_result["weights"].round(6))

    print("Ranking:")
    print(
        profile_result["ranking"]
        .round(4)
        .to_string(index=False)
    )

print("\nRanking Across All Scenarios:")
print(
    scenarios["comparison"].to_string(index=False)
)
