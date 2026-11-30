from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from models.ahp import CRITERIA, hierarchical_ahp
from models.mean_variance import calculate_daily_returns, calculate_mean_variance
from models.sensitivity_analysis import one_at_a_time_analysis, scenario_analysis
from models.stochastic_dominance import calculate_stochastic_dominance
from models.topsis import calculate_topsis
from models.utility import calculate_utility


ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Saudi Bank Investment DSS",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem;}
    [data-testid="stMetricValue"] {color: #087f5b;}
    .hero {padding: 1.6rem 1.8rem; border-radius: 18px;
           background: linear-gradient(120deg,#063b32,#087f5b); color:white;
           margin-bottom: 1.2rem;}
    .hero h1 {margin:0; font-size:2.2rem;}
    .hero p {margin:.45rem 0 0; opacity:.9;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    matrix = pd.read_csv(ROOT / "data" / "decision_matrix.csv")
    prices = pd.read_csv(ROOT / "data" / "stock_prices.csv")
    banks = matrix["Bank"].tolist()
    prices = prices[["Date"] + banks]
    returns = calculate_daily_returns(prices)
    return matrix, prices, returns


def slider_to_comparison(value):
    return abs(value) + 1 if value < 0 else (1 / (value + 1) if value > 0 else 1)


def comparison_description(a, b, value):
    if value == 0:
        return "Both criteria are equally important."
    preferred, other = (a, b) if value < 0 else (b, a)
    intensity = abs(value) + 1
    wording = "twice" if intensity == 2 else f"{intensity} times"
    return f"{preferred} is {wording} as important as {other}."


def show_table(df, percent_cols=None):
    display = df.copy()
    for col in percent_cols or []:
        if col in display:
            display[col] = display[col].map(lambda x: f"{x:.2f}%")
    st.dataframe(display, use_container_width=True, hide_index=True)


matrix, prices, returns = load_data()
banks = matrix["Bank"].tolist()

with st.sidebar:
    st.markdown("## 🏦 Saudi Bank DSS")
    page = st.radio(
        "Navigation",
        ["Home", "Bank Data", "Investor Preferences", "Investment Ranking",
         "Risk & Dominance", "Utility Analysis", "Sensitivity Analysis", "Methodology"],
    )
    st.divider()
    st.caption("Academic decision-support prototype")
    st.caption(f"{len(banks)} banks • {len(returns)} daily observations")


if page == "Home":
    st.markdown('<div class="hero"><h1>Saudi Bank Investment DSS</h1><p>Personalized analysis and ranking of Saudi-listed banks.</p></div>', unsafe_allow_html=True)
    st.write("Use the navigation panel to explore the data, set your preferences, and compare investment alternatives.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Banks evaluated", len(banks))
    c2.metric("Decision criteria", 8)
    c3.metric("Historical observations", len(returns))
    st.subheader("How the system works")
    st.info("Your preferences are converted into AHP weights, then TOPSIS ranks the banks. Additional pages provide independent risk, utility, and sensitivity analyses.")
    st.dataframe(matrix, use_container_width=True, hide_index=True)


if page == "Bank Data":
    st.title("Bank Data")
    st.subheader("Decision matrix")
    show_table(matrix)
    st.subheader("Historical stock prices")
    st.line_chart(prices.set_index("Date"), height=380)
    st.caption("Historical returns are not forecasts of future performance.")


if page == "Investor Preferences":
    st.title("Investor Preferences")
    st.write("Move each slider toward the criterion you consider more important. Negative values favor the first item; positive values favor the second item.")
    questions = [
        ("Financial Performance", "Investment Attractiveness"),
        ("Financial Performance", "Risk Reduction"),
        ("Investment Attractiveness", "Risk Reduction"),
        ("Profit Growth", "ROE"), ("Profit Growth", "CIR"), ("ROE", "CIR"),
        ("Dividend Yield", "Stock Return"), ("Dividend Yield", "P/E Ratio"),
        ("Stock Return", "P/E Ratio"), ("Low Stock Volatility", "Low NPL Ratio"),
    ]
    answers = []
    with st.form("preferences"):
        for i, (a, b) in enumerate(questions, 1):
            value = st.slider(f"Q{i}: {a}  ↔  {b}", -8, 8, 0, key=f"q{i}")
            st.caption(comparison_description(a, b, value))
            answers.append(slider_to_comparison(value))
        submitted = st.form_submit_button("Calculate my preferences", type="primary")
    if submitted:
        st.session_state["answers"] = answers
        st.session_state["ahp"] = hierarchical_ahp(answers[0:3], answers[3:6], answers[6:9], answers[9:10])
        st.success("Preferences calculated. Open Investment Ranking to view your personalized results.")


def get_ahp():
    if "ahp" not in st.session_state:
        st.session_state["ahp"] = hierarchical_ahp([1, 1, 1], [1, 1, 1], [1, 1, 1], [1])
        st.info("No preferences submitted yet, so equal importance is being used. You can change this from Investor Preferences.")
    return st.session_state["ahp"]


if page == "Investment Ranking":
    st.title("Investment Ranking")
    ahp = get_ahp()
    if not ahp["consistent"]:
        st.warning("Some comparisons are inconsistent. The ranking is still calculated, but reviewing your preferences is recommended.")
        st.write("Groups to review:", ", ".join(ahp["inconsistent_groups"]))
    weights = pd.DataFrame({"Criterion": CRITERIA, "Weight (%)": ahp["global_weights"] * 100})
    left, right = st.columns([1, 1.4])
    with left:
        st.subheader("Criteria weights")
        st.dataframe(weights.style.format({"Weight (%)": "{:.2f}%"}), use_container_width=True, hide_index=True)
    with right:
        st.bar_chart(weights.set_index("Criterion"), height=300)
    result = calculate_topsis(matrix, ahp["global_weights"])
    ranking = result["ranking"]
    winner = ranking.iloc[0]
    st.success(f"Top-ranked bank: {winner['Bank']}  •  TOPSIS score: {winner['TOPSIS Score']:.4f}")
    show_table(ranking)
    st.bar_chart(ranking.set_index("Bank")["TOPSIS Score"], height=320)
    with st.expander("Show TOPSIS mathematical details"):
        st.write("Positive ideal solution")
        st.dataframe(pd.DataFrame([result["ideal_solution"]], columns=CRITERIA), use_container_width=True)
        st.write("Negative ideal solution")
        st.dataframe(pd.DataFrame([result["negative_ideal_solution"]], columns=CRITERIA), use_container_width=True)


if page == "Risk & Dominance":
    st.title("Risk and Dominance Analysis")
    mv = calculate_mean_variance(returns)
    st.subheader("Mean-variance analysis")
    show_table(mv["summary"], ["Mean Return (%)"])
    chart = mv["summary"].set_index("Bank")[["Mean Return (%)", "Variance (%^2)"]]
    st.bar_chart(chart, height=300)
    st.success("Efficient set: " + ", ".join(mv["efficient_set"]))
    with st.expander("Show dominance matrix"):
        st.dataframe(mv["dominance_matrix"], use_container_width=True)
    st.subheader("Stochastic dominance")
    sd = calculate_stochastic_dominance(returns)
    a, b = st.columns(2)
    bank_a = a.selectbox("First bank", banks, index=0)
    bank_b = b.selectbox("Second bank", banks, index=1)
    if bank_a == bank_b:
        st.warning("Choose two different banks.")
    else:
        if sd["ssd_matrix"].loc[bank_a, bank_b] == 1:
            st.info(f"{bank_a} SSD-dominates {bank_b}.")
        elif sd["ssd_matrix"].loc[bank_b, bank_a] == 1:
            st.info(f"{bank_b} SSD-dominates {bank_a}.")
        else:
            st.info("Neither bank dominates the other under SSD.")
        cdf = pd.DataFrame({bank_a: sd["cdf"][bank_a], bank_b: sd["cdf"][bank_b]}, index=sd["x"])
        st.line_chart(cdf, height=280)
    st.write("FSD efficient set:", ", ".join(sd["fsd_efficient_set"]))
    st.write("SSD efficient set:", ", ".join(sd["ssd_efficient_set"]))


if page == "Utility Analysis":
    st.title("Utility Analysis")
    c1, c2 = st.columns(2)
    investment = c1.number_input("Investment amount (SAR)", min_value=1.0, value=10000.0, step=500.0)
    risk = c2.number_input("Risk tolerance (SAR)", min_value=1.0, value=10000.0, step=500.0)
    result = calculate_utility(returns, investment, risk)
    show_table(result["summary"])
    best = result["summary"].iloc[0]
    if best["Certainty Equivalent (SAR)"] > 0:
        st.success(f"Highest certainty equivalent: {best['Bank']} ({best['Certainty Equivalent (SAR)']:.2f} SAR)")
    else:
        st.warning("All certainty equivalents are negative under the current historical assumptions; no investment is preferred.")
    st.bar_chart(result["summary"].set_index("Bank")["Certainty Equivalent (SAR)"], height=320)


if page == "Sensitivity Analysis":
    st.title("Sensitivity Analysis")
    ahp = get_ahp()
    criterion_index = st.selectbox("Criterion to modify", range(8), format_func=lambda i: CRITERIA[i])
    new_weight = st.slider("Modified weight (%)", 0.0, 100.0, float(ahp["global_weights"][criterion_index] * 100), 0.5) / 100
    result = one_at_a_time_analysis(matrix, ahp["global_weights"], criterion_index, new_weight)
    st.metric("Ranking stability", f"{result['stability_percentage']:.1f}%")
    if result["top_changed"]:
        st.warning(f"Top bank changed: {', '.join(result['original_top'])} → {', '.join(result['new_top'])}")
    else:
        st.success("The top-ranked bank did not change.")
    show_table(result["comparison"])
    st.subheader("Predefined investor scenarios")
    scenarios = scenario_analysis(matrix)
    show_table(scenarios["comparison"])


if page == "Methodology":
    st.title("Methodology and Data Sources")
    st.markdown("""
    **AHP** converts pairwise investor judgments into criteria weights and checks consistency.

    **TOPSIS** ranks banks by their distance from the positive and negative ideal solutions.

    **Mean-variance dominance** compares average historical return and variance.

    **FSD/SSD** compare the full distributions of daily historical returns.

    **Utility analysis** evaluates historical monetary outcomes using exponential, risk-averse utility.

    The dataset contains Saudi-listed banks and historical prices for 2025. This is an academic decision-support prototype, not financial advice or a guarantee of future returns.
    """)
    st.download_button("Download decision matrix", matrix.to_csv(index=False), "decision_matrix.csv", "text/csv")
    st.download_button("Download stock prices", prices.to_csv(index=False), "stock_prices.csv", "text/csv")
