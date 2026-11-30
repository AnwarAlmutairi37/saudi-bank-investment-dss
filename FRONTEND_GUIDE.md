
# Frontend Integration Guide

## 1. Project Objective

Develop an interactive Decision Support System (DSS)
that helps investors evaluate and rank ten Saudi-listed
banks based on their individual investment preferences.

The mathematical backend is already implemented.
The frontend should import and use the existing functions
without rewriting the mathematical calculations.

## 2. Installation and Setup

Create and activate a virtual environment.

    python -m venv .venv
    .venv\Scripts\activate.bat

Install the required libraries.

    python -m pip install -r requirements.txt
    python -m pip install streamlit

Create an app.py file in the main project folder.

Run the website using:

    python -m streamlit run app.py

## 3. Suggested Website Pages

1. Home
2. Bank Data
3. Investor Preferences
4. Investment Ranking
5. Risk and Dominance Analysis
6. Utility Analysis
7. Sensitivity Analysis
8. Methodology and Data Sources

## 4. Importing the Backend Functions

```python
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

from models.ahp import hierarchical_ahp, CRITERIA
from models.topsis import calculate_topsis

from models.mean_variance import (
    calculate_daily_returns,
    calculate_mean_variance
)

from models.stochastic_dominance import (
    calculate_stochastic_dominance
)

from models.utility import calculate_utility

from models.sensitivity_analysis import (
    one_at_a_time_analysis,
    scenario_analysis
)
```

## 5. Loading the Data

```python
ROOT = Path(__file__).resolve().parent

decision_matrix = pd.read_csv(
    ROOT / "data" / "decision_matrix.csv"
)

stock_prices = pd.read_csv(
    ROOT / "data" / "stock_prices.csv"
)

banks = decision_matrix["Bank"].tolist()

stock_prices = stock_prices[["Date"] + banks]

daily_returns = calculate_daily_returns(stock_prices)
```

Use stock_prices.csv as the current project dataset.

## 6. Decision Criteria

| ID | Criterion | Direction |
|---|---|---|
| C1 | Net Profit Growth | Max |
| C2 | Return on Equity | Max |
| C3 | Forward Dividend Yield | Max |
| C4 | Annual Stock Return | Max |
| C5 | Stock Volatility | Min |
| C6 | NPL Ratio | Min |
| C7 | Cost-to-Income Ratio | Min |
| C8 | P/E Ratio | Min |

The order of the eight criteria must not be changed.

## 7. Hierarchical AHP

### Hierarchy

Financial Performance:
- Net Profit Growth
- Return on Equity
- Cost-to-Income Ratio

Investment Attractiveness:
- Forward Dividend Yield
- Annual Stock Return
- P/E Ratio

Risk Reduction:
- Stock Volatility
- NPL Ratio

### Investor Questions

The investor should answer ten pairwise comparison
questions in the following exact order.

| Question | Criterion A | Criterion B |
|---|---|---|
| Q1 | Financial Performance | Investment Attractiveness |
| Q2 | Financial Performance | Risk Reduction |
| Q3 | Investment Attractiveness | Risk Reduction |
| Q4 | Profit Growth | ROE |
| Q5 | Profit Growth | CIR |
| Q6 | ROE | CIR |
| Q7 | Dividend Yield | Stock Return |
| Q8 | Dividend Yield | P/E Ratio |
| Q9 | Stock Return | P/E Ratio |
| Q10 | Low Stock Volatility | Low NPL Ratio |

### Slider Design

Use a slider ranging from -8 to +8.

- Negative values favor Criterion A.
- Zero means equal importance.
- Positive values favor Criterion B.

Convert the slider value into Saaty's comparison scale.

```python
def slider_to_comparison(value):
    if value < 0:
        return abs(value) + 1
    elif value > 0:
        return 1 / (value + 1)
    else:
        return 1
```

### Slider Explanation

Display a complete sentence under each slider.

Examples:

- Both criteria are equally important.
- Financial Performance is twice as important as Risk Reduction.
- Risk Reduction is 5 times as important as Financial Performance.

```python
def comparison_description(a, b, value):
    if value == 0:
        return "Both criteria are equally important."

    preferred = a if value < 0 else b
    other = b if value < 0 else a

    intensity = abs(value) + 1

    wording = (
        "twice" if intensity == 2
        else f"{intensity} times"
    )

    return (
        f"{preferred} is {wording} "
        f"as important as {other}."
    )
```

### Calling the AHP Function

Assume answers contains the ten converted comparison
values, not the raw slider values.

```python
ahp_result = hierarchical_ahp(
    main_comparisons=answers[0:3],
    financial_comparisons=answers[3:6],
    investment_comparisons=answers[6:9],
    risk_comparisons=answers[9:10]
)
```

### AHP Outputs

| Output Key | Description |
|---|---|
| criteria | Eight criterion names |
| global_weights | Eight final weights |
| groups | Four AHP group results |
| consistent | Overall consistency status |
| inconsistent_groups | Groups requiring review |

Each group contains:

- matrix
- initial_weights
- weights
- lambda_max
- CI
- RI
- CR
- consistent

### Consistency Handling

If CR is below 0.10, the comparison is acceptable.

If CR is 0.10 or higher, display a warning.

Do not prevent the calculation of weights or rankings.

For a 2x2 matrix, CR is None because the reciprocal
matrix is always consistent.

```python
if not ahp_result["consistent"]:
    st.warning(
        "Some comparisons are inconsistent. "
        "Results are still calculated, but "
        "reviewing your preferences is recommended."
    )

    st.write(ahp_result["inconsistent_groups"])
```

### Displaying Global Weights

```python
weights_table = pd.DataFrame({
    "Criterion": ahp_result["criteria"],
    "Weight (%)": ahp_result["global_weights"] * 100
})

st.dataframe(weights_table)
st.bar_chart(
    weights_table.set_index("Criterion")
)
```

## 8. TOPSIS Ranking

### Function Call

```python
topsis_result = calculate_topsis(
    decision_matrix,
    ahp_result["global_weights"]
)
```

### Outputs

| Output Key | Description |
|---|---|
| decision_matrix | Original numerical matrix |
| normalized_matrix | Normalized matrix |
| weighted_matrix | Weighted normalized matrix |
| ideal_solution | Positive ideal solution |
| negative_ideal_solution | Negative ideal solution |
| positive_distances | Distances from positive ideal |
| negative_distances | Distances from negative ideal |
| scores | TOPSIS scores |
| ranking | Final ranking table |

### Display Requirements

- Display the ranking of all ten banks.
- Display TOPSIS scores between zero and one.
- Highlight the highest-ranked bank.
- Display an interactive ranking chart.
- Provide optional mathematical details.
- Show a provisional ranking warning if AHP is inconsistent.

```python
ranking = topsis_result["ranking"]

st.dataframe(ranking)

st.bar_chart(
    ranking.set_index("Bank")["TOPSIS Score"]
)
```

TOPSIS scores represent relative suitability.
They are not probabilities or expected investment returns.

## 9. Mean-Variance Dominance

### Function Call

```python
mv_result = calculate_mean_variance(
    daily_returns
)
```

### Outputs

| Output Key | Description |
|---|---|
| summary | Mean-variance results table |
| mean_returns | Daily mean returns in percent |
| variances | Daily variances in percent squared |
| dominance_matrix | Pairwise dominance matrix |
| efficient_set | Non-dominated banks |
| dominated_set | Dominated banks |
| dominated_by | Banks dominating each alternative |
| dominates | Banks dominated by each alternative |

### Display Requirements

- Mean return and variance table.
- Risk-return scatter plot.
- Efficient and dominated banks.
- Optional dominance matrix.

```python
st.dataframe(mv_result["summary"])
st.write(mv_result["efficient_set"])
```

The scatter plot should use variance on the horizontal
axis and mean return on the vertical axis.

Do not remove dominated banks from the TOPSIS ranking.

## 10. Stochastic Dominance

### Function Call

```python
sd_result = calculate_stochastic_dominance(
    daily_returns
)
```

### Outputs

| Output Key | Description |
|---|---|
| summary | FSD and SSD results |
| x | Common return evaluation points |
| cdf | Empirical CDF for each bank |
| integrated_cdf | Integrated CDF for each bank |
| fsd_matrix | FSD dominance matrix |
| ssd_matrix | SSD dominance matrix |
| fsd_efficient_set | FSD non-dominated banks |
| ssd_efficient_set | SSD non-dominated banks |
| fsd_dominated_by | FSD dominance relationships |
| ssd_dominated_by | SSD dominance relationships |

### Display Requirements

- Allow the investor to select two different banks.
- Display both empirical CDF curves.
- Display both integrated CDF curves.
- Explain the dominance relationship.
- Display FSD and SSD efficient sets.

Example of checking a relationship:

```python
bank_a = "SNB"
bank_b = "BSF"

if sd_result["ssd_matrix"].loc[bank_a, bank_b] == 1:
    st.write(f"{bank_a} dominates {bank_b}")

elif sd_result["ssd_matrix"].loc[bank_b, bank_a] == 1:
    st.write(f"{bank_b} dominates {bank_a}")

else:
    st.write("Neither bank dominates the other.")
```

Use step-function charts for empirical CDF curves
and line charts for integrated CDF curves.

The x-axis represents daily returns in percent.

## 11. Utility Theory

### Investor Inputs

- Investment Amount (SAR)
- Risk Tolerance (SAR)

Both inputs must be strictly positive.

Risk tolerance can be entered directly or estimated
using the following hypothetical question:

What is the largest amount Y for which you would
accept an opportunity with:

- 50% probability of gaining Y SAR.
- 50% probability of losing Y/2 SAR.

Under exponential utility, the indifference amount Y
provides an approximate estimate of risk tolerance.

For exact calibration:

    R = Y / 0.96242365

The investor should be able to adjust Y interactively.

If the investor cannot identify a positive indifference
amount, do not automatically assign a risk tolerance.

### Function Call

```python
utility_result = calculate_utility(
    daily_returns,
    investment_amount,
    risk_tolerance
)
```

### Outputs

| Output Key | Description |
|---|---|
| summary | Utility results and ranking |
| payoffs | Historical monetary payoffs |
| utilities | Utility of historical outcomes |
| expected_values | Expected monetary values |
| expected_utilities | Expected utilities |
| certainty_equivalents | Certainty equivalents |
| risk_premiums | Risk premiums |
| investment_amount | Investor input |
| risk_tolerance | Investor input |
| number_of_outcomes | Historical observations |

### Display Requirements

- Investment amount input.
- Risk tolerance assessment.
- Exponential utility curve.
- Expected Value (EV).
- Expected Utility (EU).
- Certainty Equivalent (CE).
- Risk Premium (RP).
- Ranking according to CE.
- Investment versus no-investment comparison.

```python
st.dataframe(utility_result["summary"])
```

If all certainty equivalents are negative, explain
that no investment is preferred under the current
historical model assumptions.

Do not automatically recommend the highest-ranked
bank when its certainty equivalent is negative.

Important:

The current utility model evaluates daily historical
outcomes, not annual investment profits.

The exponential utility function represents
risk-averse preferences.

The no-investment alternative assumes zero payoff.

## 12. Sensitivity Analysis

### A. One-at-a-Time Analysis

Allow the investor to select one criterion and modify
its global weight between 0% and 100%.

The remaining weights are adjusted automatically.

```python
criterion_index = st.selectbox(
    "Select Criterion",
    options=list(range(8)),
    format_func=lambda i: CRITERIA[i]
)

new_weight = st.slider(
    "Modified Weight (%)",
    min_value=0.0,
    max_value=100.0,
    value=float(
        ahp_result["global_weights"][criterion_index]
        * 100
    ),
    key=f"weight_{criterion_index}"
)

sensitivity_result = one_at_a_time_analysis(
    decision_matrix,
    ahp_result["global_weights"],
    criterion_index,
    new_weight / 100
)
```

### Outputs

| Output Key | Description |
|---|---|
| comparison | Original and modified rankings |
| weights_table | Original and modified weights |
| original_weights | Original AHP weights |
| modified_weights | Adjusted weights |
| original_top | Original top-ranked banks |
| new_top | Modified top-ranked banks |
| top_changed | Whether the top-ranked set changed |
| unchanged_positions | Number of unchanged ranks |
| stability_percentage | Percentage of unchanged ranks |

### Display Requirements

- Original and modified weights.
- Original and modified ranking.
- Rank changes.
- Original and new top-ranked banks.
- Ranking stability percentage.
- Reset button.

Positive rank change means improvement.
Negative rank change means deterioration.

This analysis must not overwrite the original
AHP weights or TOPSIS ranking.

### B. Scenario Analysis

```python
scenarios = scenario_analysis(decision_matrix)

st.dataframe(scenarios["comparison"])
```

Four hypothetical profiles are available:

1. Balanced Investor
2. Risk-Averse Investor
3. Return-Oriented Investor
4. Financial Performance-Oriented Investor

Each scenario contains:

- ahp
- weights
- ranking

Display rankings across all four scenarios.

These profiles are hypothetical sensitivity scenarios,
not replacements for the investor's actual preferences.

## 13. Session State

Store the investor's original AHP and TOPSIS results
using Streamlit session state.

```python
st.session_state["ahp_result"] = ahp_result
st.session_state["topsis_result"] = topsis_result
```

This allows results to remain available when the
investor navigates between pages.

When investor preferences change, recalculate the
AHP and TOPSIS results and invalidate any outdated
sensitivity results.

Utility results should be recalculated when the
investment amount or risk tolerance changes.

## 14. Design Requirements

- Professional financial dashboard.
- Clear navigation sidebar.
- Consistent colors and typography.
- Interactive charts and tables.
- Simple explanations for non-technical investors.
- Optional mathematical calculation details.
- Responsive layout.
- Clear consistency warnings.
- Reset controls for investor inputs.

## 15. Important Implementation Rules

1. Do not rewrite the mathematical backend.
2. Preserve the C1-C8 criterion order.
3. Preserve the order of the ten AHP questions.
4. Convert slider values to reciprocal comparisons.
5. Always display weights and TOPSIS rankings.
6. Warn users when AHP comparisons are inconsistent.
7. Keep dominance analysis independent of TOPSIS.
8. Keep utility analysis independent of TOPSIS.
9. Do not overwrite original weights during sensitivity analysis.
10. Do not hard-code rankings or calculated results.
11. Do not replace missing data with invented values.
12. Use the existing backend functions dynamically.

## 16. Data Limitations

The current dataset is used for academic demonstration.

Historical stock prices were obtained from Yahoo Finance.

Eight dates showed zero returns across all ten banks.
Two daily returns exceeded 10%.

These observations were retained and require further
external verification.

The website should clearly disclose these limitations.

The results are based on historical data and selected
model assumptions, not guaranteed future performance.

## 17. Backend Verification

The mathematical backend passed all 30 automated tests.

Run the tests using:

    python -m pytest tests/test_models.py -v

Frontend integration and usability testing must be
performed separately.

## 18. Final Deliverable

An interactive Streamlit website integrating:

- Hierarchical AHP
- TOPSIS
- Mean-Variance Dominance
- First-Degree Stochastic Dominance
- Second-Degree Stochastic Dominance
- Utility Theory
- Sensitivity Analysis

The system should provide personalized bank rankings,
historical risk analysis, utility-based evaluation,
and interactive sensitivity analysis.
