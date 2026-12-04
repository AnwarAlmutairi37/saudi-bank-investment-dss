
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from models.ahp import (
    build_pairwise_matrix,
    calculate_ahp,
    hierarchical_ahp
)

from models.topsis import calculate_topsis

from models.mean_variance import (
    calculate_daily_returns,
    calculate_mean_variance
)

from models.stochastic_dominance import (
    calculate_stochastic_dominance
)

from models.utility import (
    exponential_utility,
    calculate_utility
)

from models.sensitivity_analysis import (
    adjust_weights,
    one_at_a_time_analysis,
    scenario_analysis
)


# ==========================================
# TEST DATA
# ==========================================

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def decision_matrix():
    return pd.read_csv(
        ROOT / "data" / "decision_matrix.csv"
    )


@pytest.fixture
def daily_returns():
    prices = pd.read_csv(
        ROOT / "data" / "stock_prices.csv"
    )

    banks = pd.read_csv(
        ROOT / "data" / "decision_matrix.csv"
    )["Bank"].tolist()

    prices = prices[["Date"] + banks]

    return calculate_daily_returns(prices)


@pytest.fixture
def balanced_ahp():
    return hierarchical_ahp(
        [1, 1, 1],
        [1, 1, 1],
        [1, 1, 1],
        [1]
    )


# ==========================================
# 1. HIERARCHICAL AHP TESTS
# ==========================================

def test_pairwise_matrix():
    A = build_pairwise_matrix(3, [3, 6, 2])

    assert np.allclose(np.diag(A), 1)
    assert np.all(A > 0)
    assert np.allclose(A * A.T, 1)


def test_ahp_consistent_matrix():
    A = build_pairwise_matrix(3, [3, 6, 2])
    result = calculate_ahp(A)

    expected = np.array([6, 2, 1]) / 9

    assert np.allclose(result["weights"], expected)
    assert np.isclose(result["lambda_max"], 3)
    assert np.isclose(result["CR"], 0)
    assert result["consistent"]


def test_ahp_global_weights(balanced_ahp):
    weights = balanced_ahp["global_weights"]

    expected = np.array([
        1/9, 1/9, 1/9, 1/9,
        1/6, 1/6, 1/9, 1/9
    ])

    assert len(weights) == 8
    assert np.all(weights > 0)
    assert np.isclose(weights.sum(), 1)
    assert np.allclose(weights, expected)


def test_ahp_inconsistent():
    result = hierarchical_ahp(
        [7, 1, 1],
        [1, 1, 1],
        [1, 1, 1],
        [1]
    )

    assert not result["consistent"]
    assert "Main Criteria" in result["inconsistent_groups"]
    assert result["groups"]["Main Criteria"]["CR"] >= 0.10
    assert np.isclose(result["global_weights"].sum(), 1)


def test_ahp_two_criteria():
    A = build_pairwise_matrix(2, [5])
    result = calculate_ahp(A)

    assert np.allclose(
        result["weights"], [5/6, 1/6]
    )

    assert result["CR"] is None
    assert result["consistent"]


def test_ahp_invalid_comparison():
    with pytest.raises(ValueError):
        build_pairwise_matrix(3, [0, 1, 1])


# ==========================================
# 2. TOPSIS TESTS
# ==========================================

def test_topsis_normalization(
    decision_matrix, balanced_ahp
):
    result = calculate_topsis(
        decision_matrix,
        balanced_ahp["global_weights"]
    )

    R = result["normalized_matrix"]

    assert np.allclose(
        np.sum(R ** 2, axis=0), 1
    )


def test_topsis_ideal_solutions(
    decision_matrix, balanced_ahp
):
    result = calculate_topsis(
        decision_matrix,
        balanced_ahp["global_weights"]
    )

    V = result["weighted_matrix"]
    ideal = result["ideal_solution"]
    worst = result["negative_ideal_solution"]

    assert np.allclose(
        ideal[:4], V[:, :4].max(axis=0)
    )

    assert np.allclose(
        ideal[4:], V[:, 4:].min(axis=0)
    )

    assert np.allclose(
        worst[:4], V[:, :4].min(axis=0)
    )

    assert np.allclose(
        worst[4:], V[:, 4:].max(axis=0)
    )


def test_topsis_scores(
    decision_matrix, balanced_ahp
):
    result = calculate_topsis(
        decision_matrix,
        balanced_ahp["global_weights"]
    )

    scores = result["scores"]

    assert len(scores) == 10
    assert np.all(scores >= 0)
    assert np.all(scores <= 1)

    ranking = result["ranking"]

    assert ranking["TOPSIS Score"].is_monotonic_decreasing


def test_topsis_known_ranking(
    decision_matrix, balanced_ahp
):
    result = calculate_topsis(
        decision_matrix,
        balanced_ahp["global_weights"]
    )

    ranking = result["ranking"]

    expected = [
        "SNB", "BSF", "Al Rajhi", "ANB",
        "Riyad Bank", "SAIB", "SAB",
        "Alinma", "AlJazira", "Albilad"
    ]

    assert ranking["Bank"].tolist() == expected

    assert np.isclose(
        ranking.iloc[0]["TOPSIS Score"],
        0.8320,
        atol=0.0001
    )


def test_topsis_identical_alternatives(
    decision_matrix, balanced_ahp
):
    identical = decision_matrix.copy()

    identical.iloc[:, 1:] = (
        identical.iloc[0, 1:].to_numpy()
    )

    result = calculate_topsis(
        identical,
        balanced_ahp["global_weights"]
    )

    assert np.allclose(result["scores"], 0.5)
    assert (result["ranking"]["Rank"] == 1).all()


def test_topsis_invalid_weights(decision_matrix):
    with pytest.raises(ValueError):
        calculate_topsis(
            decision_matrix,
            np.ones(8)
        )


# ==========================================
# 3. MEAN-VARIANCE TESTS
# ==========================================

def test_mean_variance_known_example():
    returns = pd.DataFrame({
        "A": [0.02, 0.02, 0.02],
        "B": [-0.01, 0.01, 0.03]
    })

    result = calculate_mean_variance(returns)

    assert result["dominance_matrix"].loc["A", "B"] == 1
    assert result["dominance_matrix"].loc["B", "A"] == 0
    assert result["efficient_set"] == ["A"]


def test_mean_variance_actual_data(daily_returns):
    result = calculate_mean_variance(daily_returns)

    expected = {
        "Al Rajhi", "SNB", "SAB", "SAIB"
    }

    assert set(result["efficient_set"]) == expected

    assert len(result["dominated_set"]) == 6


def test_mean_variance_no_self_dominance(
    daily_returns
):
    result = calculate_mean_variance(daily_returns)

    matrix = result["dominance_matrix"].to_numpy()

    assert np.all(np.diag(matrix) == 0)
    assert np.all(matrix * matrix.T == 0)


# ==========================================
# 4. STOCHASTIC DOMINANCE TESTS
# ==========================================

def test_fsd_known_example():
    returns = pd.DataFrame({
        "A": [0.02, 0.03, 0.04],
        "B": [0.01, 0.02, 0.03]
    })

    result = calculate_stochastic_dominance(returns)

    assert result["fsd_matrix"].loc["A", "B"] == 1
    assert result["ssd_matrix"].loc["A", "B"] == 1


def test_ssd_known_example():
    returns = pd.DataFrame({
        "A": [0.02, 0.02],
        "B": [0.00, 0.04]
    })

    result = calculate_stochastic_dominance(returns)

    assert result["fsd_matrix"].loc["A", "B"] == 0
    assert result["ssd_matrix"].loc["A", "B"] == 1
    assert result["ssd_matrix"].loc["B", "A"] == 0


def test_stochastic_actual_data(daily_returns):
    result = calculate_stochastic_dominance(
        daily_returns
    )

    assert len(result["fsd_efficient_set"]) == 10

    expected_ssd = {
        "Al Rajhi", "SNB", "Alinma", "SAB", "SAIB"
    }

    assert set(result["ssd_efficient_set"]) == expected_ssd

    assert result["fsd_matrix"].to_numpy().sum() == 0
    assert result["ssd_matrix"].to_numpy().sum() == 11


def test_fsd_implies_ssd(daily_returns):
    result = calculate_stochastic_dominance(
        daily_returns
    )

    fsd = result["fsd_matrix"].to_numpy()
    ssd = result["ssd_matrix"].to_numpy()

    assert np.all(fsd <= ssd)


# ==========================================
# 5. UTILITY THEORY TESTS
# ==========================================

def test_utility_zero_payoff():
    assert np.isclose(
        exponential_utility(0, 1000), 0
    )


def test_utility_certain_payoff():
    returns = pd.DataFrame({
        "A": [0.02, 0.02, 0.02]
    })

    result = calculate_utility(
        returns, 10000, 1000
    )

    assert np.isclose(
        result["expected_values"]["A"], 200
    )

    assert np.isclose(
        result["certainty_equivalents"]["A"], 200
    )

    assert np.isclose(
        result["risk_premiums"]["A"], 0
    )


def test_utility_risk_aversion(daily_returns):
    result = calculate_utility(
        daily_returns, 10000, 1000
    )

    ev = result["expected_values"]
    ce = result["certainty_equivalents"]
    rp = result["risk_premiums"]

    assert np.all(ce <= ev + 1e-8)
    assert np.all(rp >= -1e-8)
    assert np.allclose(rp, ev - ce)


def test_utility_risk_tolerance(daily_returns):
    low = calculate_utility(
        daily_returns, 10000, 1000
    )

    high = calculate_utility(
        daily_returns, 10000, 10000
    )

    assert np.allclose(
        low["expected_values"],
        high["expected_values"]
    )

    assert np.all(
        high["certainty_equivalents"]
        >= low["certainty_equivalents"] - 1e-8
    )

    assert np.all(
        high["risk_premiums"]
        <= low["risk_premiums"] + 1e-8
    )


def test_utility_investment_decisions(daily_returns):
    low = calculate_utility(
        daily_returns, 10000, 1000
    )

    high = calculate_utility(
        daily_returns, 10000, 10000
    )

    assert (
        low["certainty_equivalents"] > 0
    ).sum() == 0

    assert (
        high["certainty_equivalents"] > 0
    ).sum() == 6


def test_utility_invalid_risk_tolerance(daily_returns):
    with pytest.raises(ValueError):
        calculate_utility(
            daily_returns, 10000, 0
        )


# ==========================================
# 6. SENSITIVITY ANALYSIS TESTS
# ==========================================

def test_adjust_weights(balanced_ahp):
    weights = balanced_ahp["global_weights"]

    adjusted = adjust_weights(weights, 4, 0.40)

    expected = [
        0.08, 0.08, 0.08, 0.08,
        0.40, 0.12, 0.08, 0.08
    ]

    assert np.isclose(adjusted.sum(), 1)
    assert np.all(adjusted >= 0)
    assert np.allclose(adjusted, expected)


def test_sensitivity_no_change(
    decision_matrix, balanced_ahp
):
    weights = balanced_ahp["global_weights"]

    result = one_at_a_time_analysis(
        decision_matrix,
        weights,
        4,
        weights[4]
    )

    assert np.isclose(
        result["stability_percentage"], 100
    )

    assert not result["top_changed"]


def test_sensitivity_weight_change(
    decision_matrix, balanced_ahp
):
    result = one_at_a_time_analysis(
        decision_matrix,
        balanced_ahp["global_weights"],
        4,
        0.40
    )

    assert result["original_top"] == ["SNB"]
    assert result["new_top"] == ["SNB"]
    assert not result["top_changed"]
    assert result["unchanged_positions"] == 7

    assert np.isclose(
        result["stability_percentage"], 70
    )


def test_scenario_analysis(decision_matrix):
    result = scenario_analysis(decision_matrix)

    expected = {
        "Balanced Investor": "SNB",
        "Risk-Averse Investor": "SNB",
        "Return-Oriented Investor": "SNB",
        "Financial Performance-Oriented Investor": "Al Rajhi"
    }

    for profile, bank in expected.items():
        scenario = result["scenarios"][profile]

        assert np.isclose(
            scenario["weights"].sum(), 1
        )

        assert scenario["ahp"]["consistent"]

        assert scenario["ranking"].iloc[0]["Bank"] == bank


# ==========================================
# 7. INTEGRATION TEST
# ==========================================

def test_inconsistent_ahp_topsis_integration(
    decision_matrix
):
    ahp = hierarchical_ahp(
        [7, 1, 1],
        [1, 1, 1],
        [1, 1, 1],
        [1]
    )

    assert not ahp["consistent"]

    topsis = calculate_topsis(
        decision_matrix,
        ahp["global_weights"]
    )

    assert len(topsis["ranking"]) == 10

    assert (
        topsis["ranking"].iloc[0]["Bank"]
        == "Al Rajhi"
    )
