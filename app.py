import streamlit as st
import pandas as pd
import numpy as np

# ============================================================
# VESTORA — Saudi Bank Investment Decision Support System
# Streamlit front-end prototype based on the agreed UI design.
# Replace demo data / helper calculations with your backend
# functions where indicated.
# ============================================================

st.set_page_config(
    page_title="VESTORA | Saudi Bank Investment DSS",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------
# Theme / CSS
# ----------------------------
st.markdown(
    """
    <style>
    :root {
        --emerald:#123D32;
        --emerald-2:#1E5A48;
        --gold:#B9975B;
        --ivory:#F8F5EE;
        --ink:#17332B;
        --muted:#6E7D76;
        --line:#E4DED1;
        --soft:#EEF3EF;
    }

    .stApp { background: var(--ivory); color: var(--ink); }
    [data-testid="stSidebar"] { background: #102F28; }
    [data-testid="stSidebar"] * { color: #F8F5EE; }

    h1, h2, h3 {
        color: var(--emerald);
        letter-spacing: -0.02em;
    }

    .hero {
        padding: 2.6rem 2.7rem;
        border-radius: 22px;
        background: linear-gradient(135deg,#102F28,#1D5847);
        color: #fff;
        margin-bottom: 1.3rem;
        border: 1px solid rgba(185,151,91,.35);
    }
    .hero .eyebrow {
        color:#D8BE8A;
        font-size:.78rem;
        letter-spacing:.14em;
        font-weight:700;
    }
    .hero h1 { color:white; font-size:3rem; margin:.35rem 0 .55rem; }
    .hero p { color:#E7EEE9; max-width:760px; font-size:1.05rem; }

    .section-label {
        color: var(--gold);
        font-size:.76rem;
        font-weight:800;
        letter-spacing:.13em;
        margin-top:1.2rem;
    }

    .card {
        background:#fff;
        border:1px solid var(--line);
        border-radius:18px;
        padding:1.25rem 1.35rem;
        box-shadow:0 6px 20px rgba(17,47,40,.04);
        height:100%;
    }

    .note {
        padding:1rem 1.1rem;
        border-left:4px solid var(--gold);
        background:#FBF8F1;
        border-radius:8px;
        color:#4B5C55;
    }

    .result-card {
        padding:1.4rem;
        border-radius:18px;
        background:#123D32;
        color:white;
        border:1px solid #B9975B;
    }
    .result-card h2,.result-card h3 { color:white; margin:.2rem 0; }
    .result-card .gold { color:#D8BE8A; font-weight:700; }

    .small { color:var(--muted); font-size:.9rem; }
    div[data-testid="stMetric"] {
        background:#fff;
        border:1px solid var(--line);
        padding:1rem;
        border-radius:16px;
    }
    .stButton > button {
        background:#B9975B;
        color:#102F28;
        border:none;
        border-radius:10px;
        font-weight:700;
    }
    .stButton > button:hover {
        background:#C8AA73;
        color:#102F28;
        border:none;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------
# Project configuration
# ----------------------------
BANKS = [
    "Al Rajhi", "SNB", "Riyad", "SAB", "ANB",
    "BSF", "Alinma", "Bank AlJazira", "Bank Albilad", "SAIB"
]

CRITERIA = {
    "Net Profit Growth": {"direction": "MAX", "group": "Financial Performance",
                          "description": "Measures the growth in a bank's net profit. Higher growth generally indicates improving profitability."},
    "Return on Equity (ROE)": {"direction": "MAX", "group": "Financial Performance",
                               "description": "Measures how effectively a bank generates profit from shareholders' equity. Higher values indicate stronger profitability relative to equity."},
    "Cost-to-Income Ratio (CIR)": {"direction": "MIN", "group": "Financial Performance",
                                   "description": "Measures operating costs relative to operating income. Lower values generally indicate better operating efficiency."},
    "Dividend Yield": {"direction": "MAX", "group": "Investment Attractiveness",
                       "description": "Shows dividend income relative to the share price. A higher yield provides more dividend income relative to the stock price."},
    "Annual Stock Return": {"direction": "MAX", "group": "Investment Attractiveness",
                            "description": "Measures the stock's historical percentage return over the analysis period. Higher values indicate stronger historical price performance."},
    "P/E Ratio": {"direction": "MIN", "group": "Investment Attractiveness",
                   "description": "Compares the share price with earnings per share. In this model, a lower P/E is preferred as a valuation criterion."},
    "Stock Volatility": {"direction": "MIN", "group": "Risk Reduction",
                         "description": "Measures variation in stock returns. Lower volatility indicates more stable historical returns."},
    "NPL Ratio": {"direction": "MIN", "group": "Risk Reduction",
                  "description": "Measures non-performing loans relative to the loan portfolio. A lower ratio indicates lower credit-quality risk."},
}

# Demo values only, so the UI can run without the backend/data files.
# Replace with pd.read_csv("data/decision_matrix.csv") in the final repo.
rng = np.random.default_rng(447)
demo_matrix = pd.DataFrame({
    "Bank": BANKS,
    "Net Profit Growth": np.round(rng.uniform(3, 25, 10), 2),
    "Return on Equity (ROE)": np.round(rng.uniform(8, 24, 10), 2),
    "Cost-to-Income Ratio (CIR)": np.round(rng.uniform(25, 48, 10), 2),
    "Dividend Yield": np.round(rng.uniform(2, 6, 10), 2),
    "Annual Stock Return": np.round(rng.uniform(-5, 25, 10), 2),
    "P/E Ratio": np.round(rng.uniform(8, 18, 10), 2),
    "Stock Volatility": np.round(rng.uniform(0.8, 2.2, 10), 3),
    "NPL Ratio": np.round(rng.uniform(0.7, 2.5, 10), 2),
})

# ----------------------------
# Helpers
# ----------------------------
def page_header(kicker, title, subtitle):
    st.markdown(
        f"""
        <div class="section-label">{kicker}</div>
        <h1 style="margin-top:.25rem">{title}</h1>
        <p style="color:#6E7D76;max-width:900px">{subtitle}</p>
        """,
        unsafe_allow_html=True,
    )

def demo_topsis(weights):
    """UI fallback only. Replace with models.topsis backend."""
    X = demo_matrix[list(CRITERIA)].to_numpy(float)
    denom = np.sqrt((X ** 2).sum(axis=0))
    norm = X / np.where(denom == 0, 1, denom)
    w = np.array([weights[c] for c in CRITERIA])
    weighted = norm * w

    positive, negative = [], []
    for j, c in enumerate(CRITERIA):
        if CRITERIA[c]["direction"] == "MAX":
            positive.append(weighted[:, j].max())
            negative.append(weighted[:, j].min())
        else:
            positive.append(weighted[:, j].min())
            negative.append(weighted[:, j].max())

    positive, negative = np.array(positive), np.array(negative)
    s_plus = np.sqrt(((weighted - positive) ** 2).sum(axis=1))
    s_minus = np.sqrt(((weighted - negative) ** 2).sum(axis=1))
    score = s_minus / np.where((s_plus + s_minus) == 0, 1, s_plus + s_minus)

    out = pd.DataFrame({"Bank": BANKS, "TOPSIS Score": score, "S+": s_plus, "S-": s_minus})
    out = out.sort_values("TOPSIS Score", ascending=False).reset_index(drop=True)
    out.insert(0, "Rank", np.arange(1, len(out) + 1))
    return out

def default_global_weights():
    # Equal main groups; equal local weights inside each group.
    return {
        "Net Profit Growth": 1/9,
        "Return on Equity (ROE)": 1/9,
        "Cost-to-Income Ratio (CIR)": 1/9,
        "Dividend Yield": 1/9,
        "Annual Stock Return": 1/9,
        "P/E Ratio": 1/9,
        "Stock Volatility": 1/6,
        "NPL Ratio": 1/6,
    }

# ----------------------------
# Sidebar
# ----------------------------
st.sidebar.markdown("## VESTORA")
st.sidebar.caption("Saudi Bank Investment DSS")

pages = [
    "Home",
    "Bank Data",
    "Investor Preferences",
    "Investment Ranking",
    "Risk & Dominance",
    "Utility Analysis",
    "Sensitivity Analysis",
    "Methodology & Data Sources",
]
page = st.sidebar.radio("Navigation", pages)

st.sidebar.markdown("---")
st.sidebar.markdown("**10** Saudi Banks")
st.sidebar.markdown("**8** Decision Criteria")
st.sidebar.caption("Academic decision-support prototype")

# ============================================================
# HOME
# ============================================================
if page == "Home":
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">PERSONALIZED INVESTMENT INTELLIGENCE</div>
          <h1>Smarter Decisions.<br>Better Investments.</h1>
          <p>Discover the most suitable Saudi banking stocks through personalized,
          data-driven decision analysis.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    c1.metric("Saudi Banks", "10")
    c2.metric("Decision Criteria", "8")

    st.markdown('<div class="section-label">YOUR INVESTMENT JOURNEY</div>', unsafe_allow_html=True)
    st.header("How It Works")
    a, b, c, d = st.columns(4)
    for col, num, title, txt in [
        (a, "01", "Explore Data", "Understand the financial, investment and risk criteria."),
        (b, "02", "Set Preferences", "Tell the system which investment priorities matter most to you."),
        (c, "03", "View Ranking", "AHP and TOPSIS convert your preferences into a personalized ranking."),
        (d, "04", "Explore Risk", "Review dominance, utility and sensitivity analyses before interpreting the result."),
    ]:
        col.markdown(f'<div class="card"><b style="color:#B9975B">{num}</b><h3>{title}</h3><p>{txt}</p></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        '<div class="note">This system is an academic decision-support prototype based on historical data. '
        'Results do not guarantee future investment performance and are not professional financial advice.</div>',
        unsafe_allow_html=True,
    )

# ============================================================
# BANK DATA
# ============================================================
elif page == "Bank Data":
    page_header(
        "MARKET INTELLIGENCE",
        "Bank Data & Insights",
        "Explore and compare the financial performance, investment attractiveness, and risk indicators of Saudi-listed banks.",
    )

    st.subheader("Understanding the Criteria")
    with st.expander("View all eight evaluation criteria", expanded=True):
        for group in ["Financial Performance", "Investment Attractiveness", "Risk Reduction"]:
            st.markdown(f"### {group}")
            for name, meta in CRITERIA.items():
                if meta["group"] == group:
                    st.markdown(f"**{name} — {meta['direction']}**  \n{meta['description']}")
            st.markdown("---")
        st.caption("MAX = higher values are preferred. MIN = lower values are preferred. These directions represent the preferences adopted in the evaluation model.")

    st.subheader("Decision Matrix")
    st.dataframe(demo_matrix, use_container_width=True, hide_index=True)
    st.caption("Demo values are shown in this standalone file. Replace demo_matrix with data/decision_matrix.csv from the project.")

    st.subheader("Compare Banks by Criterion")
    criterion = st.selectbox("Select Criterion", list(CRITERIA))
    comparison = demo_matrix[["Bank", criterion]].sort_values(
        criterion, ascending=CRITERIA[criterion]["direction"] == "MIN"
    )
    st.dataframe(comparison, use_container_width=True, hide_index=True)
    st.caption("Individual criterion performance does not represent the overall TOPSIS ranking.")

    st.subheader("Data Sources")
    st.markdown(
        """
        <div class="card">
        <b>Financial & Investment Data</b><br>
        Financial performance, investment attractiveness and risk indicators for ten Saudi-listed banks.<br><br>
        <b>Historical Market Data</b><br>
        Historical stock-price data are used for return-based risk, dominance and utility analyses.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ============================================================
# INVESTOR PREFERENCES
# ============================================================
elif page == "Investor Preferences":
    page_header(
        "PERSONALIZED INVESTMENT ANALYSIS",
        "Investor Preferences",
        "Tell us what matters most to you. Hierarchical AHP converts your pairwise comparisons into personalized criteria weights.",
    )

    st.info("Move each slider toward the criterion you consider more important. 0 means equal importance. The farther you move, the stronger the preference.")

    questions = [
        ("Financial Performance", "Investment Attractiveness"),
        ("Financial Performance", "Risk Reduction"),
        ("Investment Attractiveness", "Risk Reduction"),
        ("Net Profit Growth", "Return on Equity (ROE)"),
        ("Net Profit Growth", "Cost-to-Income Ratio (CIR)"),
        ("Return on Equity (ROE)", "Cost-to-Income Ratio (CIR)"),
        ("Dividend Yield", "Annual Stock Return"),
        ("Dividend Yield", "P/E Ratio"),
        ("Annual Stock Return", "P/E Ratio"),
        ("Stock Volatility", "NPL Ratio"),
    ]

    prefs = []
    for i, (left, right) in enumerate(questions, 1):
        st.markdown(f"**Q{i}. {left} ↔ {right}**")
        val = st.slider(
            f"Preference Q{i}",
            -8, 8, 0,
            key=f"q{i}",
            label_visibility="collapsed",
        )
        if val == 0:
            meaning = "Equal importance"
        elif val < 0:
            strength = abs(val) + 1
            meaning = f"{left} is {strength}× as important as {right}"
        else:
            strength = val + 1
            meaning = f"{right} is {strength}× as important as {left}"
        st.caption(meaning)
        prefs.append(val)

    if st.button("Calculate My Preferences", type="primary"):
        # FRONTEND PROTOTYPE:
        # Replace this fallback with your hierarchical AHP backend.
        st.session_state["weights"] = default_global_weights()
        st.success("Preferences calculated. Connect this button to models/ahp.py to use the investor's actual AHP weights.")
        weights_df = pd.DataFrame({
            "Criterion": list(st.session_state["weights"]),
            "Global Weight": [f"{v:.2%}" for v in st.session_state["weights"].values()],
        })
        st.dataframe(weights_df, use_container_width=True, hide_index=True)
        st.info("Consistency should be reported here from the AHP backend. If comparisons are inconsistent, keep the calculated weights but display a warning.")

# ============================================================
# INVESTMENT RANKING
# ============================================================
elif page == "Investment Ranking":
    page_header(
        "PERSONALIZED INVESTMENT RESULTS",
        "Investment Ranking",
        "See how Saudi banking stocks rank according to your investment priorities using Hierarchical AHP and TOPSIS.",
    )

    weights = st.session_state.get("weights", default_global_weights())

    st.subheader("Criteria Weights")
    main_weights = pd.DataFrame({
        "Main Criterion": ["Financial Performance", "Investment Attractiveness", "Risk Reduction"],
        "Weight": ["33.33%", "33.33%", "33.33%"],
    })
    st.dataframe(main_weights, use_container_width=True, hide_index=True)

    global_df = pd.DataFrame({
        "Criterion": list(weights),
        "Global Weight": [f"{v:.2%}" for v in weights.values()],
    })
    st.dataframe(global_df, use_container_width=True, hide_index=True)

    st.markdown(
        '<div class="note"><b>What do your weights mean?</b><br>'
        'A higher global weight means that the criterion has a greater influence on the final bank ranking. '
        'Under equal comparisons, Risk Reduction has two sub-criteria while the other groups have three, '
        'so each risk criterion receives a larger individual global weight.</div>',
        unsafe_allow_html=True,
    )

    ranking = demo_topsis(weights)
    top = ranking.iloc[0]
    st.markdown("### Your Bank Ranking")
    st.markdown(
        f'<div class="result-card"><span class="gold">TOP-RANKED BANK</span>'
        f'<h2>#{int(top["Rank"])} {top["Bank"]}</h2>'
        f'<p>TOPSIS Score</p><h3>{top["TOPSIS Score"]:.4f}</h3>'
        f'<p>The highest relative suitability among the evaluated banks under the current criteria weights.</p></div>',
        unsafe_allow_html=True,
    )

    st.subheader("Complete Investment Ranking")
    st.dataframe(ranking[["Rank", "Bank", "TOPSIS Score"]].round(4), use_container_width=True, hide_index=True)

    with st.expander("Understanding Your Results"):
        st.write("A higher TOPSIS score means that a bank is closer to the ideal combination of the evaluation criteria under your selected preferences.")
        st.write("The TOPSIS score is not an expected return, probability of profit, or guarantee of future performance.")

    with st.expander("Mathematical Details"):
        st.dataframe(ranking.round(6), use_container_width=True, hide_index=True)
        st.caption("S+ is distance from the positive ideal solution; S− is distance from the negative ideal solution.")

# ============================================================
# RISK & DOMINANCE
# ============================================================
elif page == "Risk & Dominance":
    page_header(
        "INVESTMENT RISK INTELLIGENCE",
        "Risk & Dominance Analysis",
        "Evaluate historical investment returns, understand risk exposure, and identify non-dominated banking stocks.",
    )

    st.subheader("Mean-Variance Analysis")
    st.write("Mean return summarizes average historical daily performance, while variance measures how strongly daily returns fluctuate around their average.")

    # Demo table only
    mv = pd.DataFrame({
        "Bank": BANKS,
        "Mean Return (%)": np.round(rng.uniform(-0.02, 0.12, 10), 4),
        "Variance (%²)": np.round(rng.uniform(0.5, 2.5, 10), 4),
    })
    # Simple demo dominance labels
    mv["Status"] = ["Non-Dominated" if i in [0, 1, 4, 6] else "Dominated" for i in range(10)]
    st.dataframe(mv, use_container_width=True, hide_index=True)

    with st.expander("Understanding the Results", expanded=True):
        st.markdown("""
**Mean Return (%)** — Average daily percentage gain or loss during the historical analysis period.

**Variance (%²)** — Measures how much daily stock returns fluctuate around their average. Lower variance indicates more stable historical returns.

**Non-Dominated** — No other evaluated bank offers an equal or higher average return with equal or lower risk while being strictly better in at least one measure.

**Dominated** — At least one other bank offers a better mean-variance combination.

Being non-dominated does not mean a bank is risk-free or guarantees positive returns.
""")

    with st.expander("Mean-Variance Dominance Matrix"):
        st.markdown("""
**How to read the matrix:**  
**1** = the bank in the row dominates the bank in the column.  
**0** = the bank in the row does not dominate the bank in the column.

If all values in a bank's column are zero, no evaluated bank dominates it under that method.
""")
        st.caption("Connect this section to the mean-variance dominance matrix returned by your backend.")

    st.markdown("---")
    st.subheader("Stochastic Dominance")
    st.write("Stochastic dominance compares the entire historical return distributions rather than relying only on average return and variance.")

    b1, b2 = st.columns(2)
    bank1 = b1.selectbox("First Bank", BANKS, index=9)
    bank2 = b2.selectbox("Second Bank", BANKS, index=7)

    st.markdown("### First-Degree Stochastic Dominance (FSD)")
    st.write("FSD evaluates whether one bank offers a preferable historical return distribution for investors who prefer higher returns, regardless of their attitude toward risk.")
    st.info("CDF Graph — connect this area to the backend `x` and `cdf` outputs.")
    st.caption("If one bank's CDF lies entirely at or below the other's and is strictly lower somewhere, it first-degree dominates the other. If the curves cross, neither bank FSD-dominates the other.")

    st.markdown("### Second-Degree Stochastic Dominance (SSD)")
    st.write("SSD evaluates return distributions for risk-averse investors, considering both potential returns and downside risk.")
    st.info("Integrated CDF Graph — connect this area to the backend `integrated_cdf` output.")
    st.caption("If one bank's integrated CDF lies entirely at or below the other's and is strictly lower somewhere, it second-degree dominates the other.")

    with st.expander("FSD & SSD Dominance Matrices"):
        st.markdown("**1** = row bank dominates column bank. **0** = no dominance relationship from the row bank to the column bank.")
        st.caption("Connect this section to `fsd_matrix` and `ssd_matrix` from the backend.")

# ============================================================
# UTILITY
# ============================================================
elif page == "Utility Analysis":
    page_header(
        "PERSONALIZED RISK ASSESSMENT",
        "Utility Analysis",
        "Evaluate investment alternatives based on your investment amount and personal risk tolerance.",
    )

    investment_amount = st.number_input(
        "Investment Amount (SAR)",
        min_value=100.0,
        value=10000.0,
        step=500.0,
    )
    st.caption("The amount of money you are considering investing in a bank's stock.")

    st.subheader("Determine Your Risk Tolerance")
    st.write("Imagine a hypothetical investment opportunity with two equally likely outcomes.")
    y = st.slider("Largest potential gain you would still accept (SAR)", 100, 50000, 10000, 100)
    c1, c2, c3 = st.columns(3)
    c1.metric("50% Chance of Gain", f"+{y:,.0f} SAR")
    c2.metric("50% Chance of Loss", f"-{y/2:,.0f} SAR")
    c3.metric("Estimated Risk Tolerance", f"{y:,.0f} SAR")
    st.caption("Using the lecture approximation: R ≈ Ymax. Risk tolerance is a utility-model parameter; it is not the maximum amount you are willing to lose.")

    if st.button("Calculate Investment Utility", type="primary"):
        # Replace this demo with:
        # calculate_utility(daily_returns, investment_amount, y)
        demo_returns = rng.normal(0.0005, 0.012, (251, 10))
        payoff = demo_returns * investment_amount
        ev = payoff.mean(axis=0)
        R = float(y)
        # Numerically stable CE for exponential utility:
        m = (-payoff / R).max(axis=0)
        log_mean_exp = m + np.log(np.exp((-payoff / R) - m).mean(axis=0))
        ce = -R * log_mean_exp
        rp = ev - ce
        eu = 1 - np.exp(log_mean_exp)
        util = pd.DataFrame({
            "Bank": BANKS,
            "Expected Value (SAR)": ev,
            "Expected Utility": eu,
            "Certainty Equivalent (SAR)": ce,
            "Risk Premium (SAR)": rp,
        })
        util["Decision"] = np.where(
            np.isclose(util["Certainty Equivalent (SAR)"], 0, atol=1e-8),
            "Indifferent",
            np.where(util["Certainty Equivalent (SAR)"] > 0, "Investment Preferred", "No Investment Preferred"),
        )
        util["Rank"] = util["Certainty Equivalent (SAR)"].rank(ascending=False, method="min").astype(int)
        util = util.sort_values("Rank").reset_index(drop=True)

        top = util.iloc[0]
        st.markdown(
            f'<div class="result-card"><span class="gold">HIGHEST CERTAINTY EQUIVALENT</span>'
            f'<h2>{top["Bank"]}</h2><p>Certainty Equivalent</p>'
            f'<h3>{top["Certainty Equivalent (SAR)"]:.2f} SAR</h3>'
            f'<p>{top["Decision"]}</p></div>',
            unsafe_allow_html=True,
        )
        st.subheader("Complete Utility Results")
        st.dataframe(util.round(6), use_container_width=True, hide_index=True)

        with st.expander("Understanding the Results", expanded=True):
            st.markdown("""
**Expected Value (SAR)** — Average historical daily financial gain or loss for the selected investment amount.

**Expected Utility** — Average utility of the possible historical daily outcomes after accounting for risk aversion.

**Certainty Equivalent (SAR)** — The guaranteed daily financial outcome that provides the same utility as the uncertain investment.

**Risk Premium (SAR)** — The amount of expected daily gain the investor would give up to replace uncertainty with the certainty equivalent.

**Decision** — CE > 0: Investment Preferred; CE = 0: Indifferent; CE < 0: No Investment Preferred.

All monetary results are based on historical daily stock returns and the selected investment amount and estimated risk tolerance.
""")

# ============================================================
# SENSITIVITY
# ============================================================
elif page == "Sensitivity Analysis":
    page_header(
        "DECISION STABILITY",
        "Sensitivity Analysis",
        "Explore how changing the importance of a criterion affects bank rankings and the stability of your investment decision.",
    )

    weights = st.session_state.get("weights", default_global_weights())
    criterion = st.selectbox("Criterion to Modify", list(CRITERIA))
    original = float(weights[criterion])
    modified_pct = st.slider(
        "Modified Weight (%)",
        0.0, 100.0, float(original * 100), 0.1
    )
    st.metric("Original Weight", f"{original:.2%}")
    st.metric("Modified Weight", f"{modified_pct:.2f}%")
    st.caption("The remaining criteria weights are adjusted proportionally so that all weights continue to sum to 100%.")

    if st.button("Run Sensitivity Analysis", type="primary"):
        new_w = dict(weights)
        new_value = modified_pct / 100
        remaining_old = 1 - original
        remaining_new = 1 - new_value
        for c in new_w:
            if c == criterion:
                new_w[c] = new_value
            elif remaining_old > 0:
                new_w[c] = new_w[c] / remaining_old * remaining_new

        original_rank = demo_topsis(weights)
        new_rank = demo_topsis(new_w)
        comp = original_rank[["Bank", "Rank", "TOPSIS Score"]].merge(
            new_rank[["Bank", "Rank", "TOPSIS Score"]],
            on="Bank",
            suffixes=(" Original", " New"),
        )
        comp["Rank Change"] = comp["Rank Original"] - comp["Rank New"]
        comp = comp.sort_values("Rank New")
        st.dataframe(comp.round(4), use_container_width=True, hide_index=True)

        st.markdown("""
**Understanding the Results**

- **Original Rank / Score:** before changing the selected criterion weight.
- **New Rank / Score:** after the weight adjustment.
- **Rank Change:** positive = improved ranking, zero = unchanged, negative = lower ranking.
""")

    with st.expander("Explore Other Investor Scenarios"):
        st.write("Compare bank rankings under different predefined investment priorities.")
        scenarios = pd.DataFrame({
            "Bank": BANKS,
            "Balanced": np.arange(1, 11),
            "Risk-Focused": [2,1,3,4,5,6,7,8,9,10],
            "Return-Focused": [3,2,1,4,5,6,7,8,9,10],
            "Financial Performance-Focused": [1,3,2,4,5,6,7,8,9,10],
        })
        st.dataframe(scenarios, use_container_width=True, hide_index=True)
        st.caption("Rank 1 represents the highest-ranked bank under each scenario. Replace this demo table with the scenario results returned by your backend.")

# ============================================================
# METHODOLOGY
# ============================================================
else:
    page_header(
        "MODEL TRANSPARENCY",
        "Methodology & Data Sources",
        "Understand the analytical methods, assumptions, and data behind the investment decision-support system.",
    )

    c1, c2 = st.columns(2)
    c1.metric("Saudi Banks", "10")
    c2.metric("Decision Criteria", "8")

    st.subheader("Analytical Methods")
    methods = {
        "Hierarchical AHP": "Captures investor preferences through pairwise comparisons at the main-criteria and sub-criteria levels, then produces global criteria weights.",
        "TOPSIS": "Ranks banks according to their relative closeness to the positive ideal solution and distance from the negative ideal solution.",
        "Mean-Variance Dominance": "Compares alternatives using average historical return and variance.",
        "First-Degree Stochastic Dominance (FSD)": "Compares cumulative return distributions for investors who prefer higher returns.",
        "Second-Degree Stochastic Dominance (SSD)": "Uses integrated cumulative distributions to compare alternatives for risk-averse investors.",
        "Exponential Utility Theory": "Evaluates historical monetary outcomes for a risk-averse investor using investment amount and risk tolerance.",
        "Sensitivity Analysis": "Examines how changes in criteria weights affect TOPSIS rankings and decision stability.",
    }
    for name, text in methods.items():
        with st.expander(name):
            st.write(text)

    st.subheader("Data Sources")
    st.write("The final project should list the exact financial-data sources actually used to build the decision matrix and the exact source used for historical stock prices.")
    st.code("data/decision_matrix.csv\ndata/stock_prices.csv", language="text")

    st.subheader("Model Assumptions & Limitations")
    st.markdown("""
- The analysis is based on historical financial and market data.
- Historical daily return observations are treated as equally probable outcomes in the utility analysis.
- The utility model assumes risk-averse investors.
- Investment rankings depend on selected criteria and investor preferences.
- Non-dominated does not mean risk-free or guaranteed to outperform.
- Historical performance does not guarantee future investment returns.
""")

    st.markdown("---")
    st.caption("Developed as an academic decision-support system for ISE 447. Intended for educational and analytical purposes, not professional financial advice.")
