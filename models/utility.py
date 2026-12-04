
import numpy as np
import pandas as pd
from scipy.special import logsumexp


def exponential_utility(payoff, risk_tolerance):
    """Calculate exponential utility."""

    if risk_tolerance <= 0:
        raise ValueError("Risk tolerance must be positive.")

    return -np.expm1(-payoff / risk_tolerance)


def calculate_utility(
    returns,
    investment_amount,
    risk_tolerance
):
    """Evaluate investments using expected utility."""

    if not np.isfinite(investment_amount) or investment_amount <= 0:
        raise ValueError("Investment amount must be positive.")

    if not np.isfinite(risk_tolerance) or risk_tolerance <= 0:
        raise ValueError("Risk tolerance must be positive.")

    if returns.empty:
        raise ValueError("Return data cannot be empty.")

    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Returns must be finite.")

    # Convert decimal returns into monetary payoffs
    payoffs = returns * investment_amount

    # Calculate utility for each historical outcome
    utilities = exponential_utility(
        payoffs,
        risk_tolerance
    )

    # Assume equally probable historical outcomes
    n = len(returns)

    expected_values = payoffs.mean()
    expected_utilities = utilities.mean()

    # Calculate Certainty Equivalent
    # Stable implementation of the exponential formula
    certainty_equivalents = pd.Series(
        -risk_tolerance * (
            logsumexp(
                -payoffs.to_numpy() / risk_tolerance,
                axis=0
            ) - np.log(n)
        ),
        index=returns.columns
    )

    # Calculate Risk Premium
    risk_premiums = (
        expected_values - certainty_equivalents
    )

    # Compare investment with zero-return alternative
    decisions = []

    for ce in certainty_equivalents:

        if np.isclose(ce, 0, atol=1e-8):
            decisions.append("Indifferent")

        elif ce > 0:
            decisions.append("Investment preferred")

        else:
            decisions.append("No investment preferred")

    # Create results table
    summary = pd.DataFrame({
        "Bank": returns.columns,
        "Expected Value (SAR)": expected_values.values,
        "Expected Utility": expected_utilities.values,
        "Certainty Equivalent (SAR)": certainty_equivalents.values,
        "Risk Premium (SAR)": risk_premiums.values,
        "Decision": decisions
    })

    # Rank banks according to Certainty Equivalent
    summary["Rank"] = summary[
        "Certainty Equivalent (SAR)"
    ].rank(
        ascending=False,
        method="min"
    ).astype(int)

    summary = summary.sort_values(
        "Rank"
    ).reset_index(drop=True)

    return {
        "summary": summary,
        "payoffs": payoffs,
        "utilities": utilities,
        "expected_values": expected_values,
        "expected_utilities": expected_utilities,
        "certainty_equivalents": certainty_equivalents,
        "risk_premiums": risk_premiums,
        "investment_amount": investment_amount,
        "risk_tolerance": risk_tolerance,
        "number_of_outcomes": n
    }
