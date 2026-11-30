
# Saudi Bank Investment Decision Support System

## 1. Project Overview

This project develops a Decision Support System (DSS)
to evaluate and rank ten Saudi-listed banks for stock
investment based on individual investor preferences,
financial performance, investment attractiveness,
and risk.

## 2. Decision Criteria

| ID | Criterion | Direction |
|---|---|---|
| C1 | Net Profit Growth | Max |
| C2 | Return on Equity (ROE) | Max |
| C3 | Forward Dividend Yield | Max |
| C4 | Annual Stock Return | Max |
| C5 | Stock Volatility | Min |
| C6 | NPL Ratio | Min |
| C7 | Cost-to-Income Ratio | Min |
| C8 | P/E Ratio | Min |

## 3. Mathematical Methods

- Hierarchical AHP: Calculates personalized criteria weights.
- TOPSIS: Ranks the ten banks.
- Mean-Variance Dominance: Evaluates return and risk.
- FSD: First-Degree Stochastic Dominance.
- SSD: Second-Degree Stochastic Dominance.
- Utility Theory: Calculates EV, EU, CE, and Risk Premium.
- Sensitivity Analysis: Evaluates ranking stability.

## 4. Project Structure

    Saudi_Bank_Investment_DSS/
    |
    |-- data/
    |   |-- decision_matrix.csv
    |   |-- stock_prices.csv
    |
    |-- models/
    |   |-- __init__.py
    |   |-- ahp.py
    |   |-- topsis.py
    |   |-- mean_variance.py
    |   |-- stochastic_dominance.py
    |   |-- utility.py
    |   |-- sensitivity_analysis.py
    |
    |-- tests/
    |   |-- test_models.py
    |
    |-- main.py
    |-- data_validation.py
    |-- download_stock_prices.py
    |-- requirements.txt
    |-- README.md

## 5. Installation

Create a virtual environment:

    python -m venv .venv

Activate the environment on Windows CMD:

    .venv\Scripts\activate.bat

Install the required libraries:

    python -m pip install -r requirements.txt

## 6. Running the Models

    python main.py

## 7. Automated Testing

    python -m pytest tests/test_models.py -v

Verification results:

- Total tests: 30
- Passed tests: 30
- Failed tests: 0
- Success rate: 100%

## 8. Data Validation

    python data_validation.py

The decision matrix contains 10 banks and 8 criteria.

The historical stock price dataset contains 256 records,
providing 251 daily return observations for 2025.

No missing values, duplicate dates, or non-positive
stock prices were detected.

## 9. Data Limitations

Historical stock prices were obtained from Yahoo Finance.

Eight dates showed zero returns across all ten banks.
Two daily returns exceeded 10%.

These observations require further external verification.
They were retained in the original dataset.

Historical returns are not forecasts of future performance.

Utility analysis uses daily historical return distributions,
not annual expected profits.

The system is an academic decision-support prototype
and does not provide guaranteed investment outcomes.

## 10. Frontend Integration

The mathematical models are implemented as independent
Python functions that can be imported into a Streamlit
application.

The frontend should collect investor preferences,
call the corresponding functions, and display their outputs.

Inconsistent AHP judgments should generate a warning
without preventing weight calculation or TOPSIS ranking.

Dominance analysis and utility analysis should be displayed
independently from the TOPSIS ranking.
