from pathlib import Path
import pandas as pd
import streamlit as st

from models.ahp import CRITERIA, hierarchical_ahp
from models.mean_variance import calculate_daily_returns, calculate_mean_variance
from models.sensitivity_analysis import one_at_a_time_analysis, scenario_analysis
from models.stochastic_dominance import calculate_stochastic_dominance
from models.topsis import calculate_topsis
from models.utility import calculate_utility

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="VESTORA | Saudi Bank Investment DSS", page_icon="📈", layout="wide")
try:
    st._config.set_option("theme.primaryColor", "#1f5a48")
except Exception:
    pass
st.markdown("""
<style>
.block-container{max-width:1200px;padding-top:2rem;padding-bottom:4rem}
[data-testid="stSidebar"]{background:#eef2ef;border-right:1px solid #e1e7e2}[data-testid="stMetricValue"]{color:#1d5a49}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2{font-size:1.35rem;margin-bottom:.1rem;color:#183b30}
[data-testid="stSidebar"] [role="radiogroup"]{gap:.28rem}
[data-testid="stSidebar"] [role="radio"]{border-radius:12px;padding:.7rem .8rem!important;transition:.2s;font-size:.94rem}
[data-testid="stSidebar"] [role="radio"]:hover{background:#e1e8e2}
[data-testid="stSidebar"] [role="radio"][aria-checked="true"]{background:#dce5de;color:#183b30;font-weight:700}
[data-testid="stSidebar"] [data-testid="stRadio"] label>div:first-child{display:none!important}
[data-testid="stSidebar"] [data-testid="stRadio"] input{display:none!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:.7rem .8rem!important;border-radius:12px!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked){background:#dce5de!important;color:#183b30!important;font-weight:700}
[data-testid="stSidebar"] .stButton{margin:0!important;padding:0!important}
[data-testid="stSidebar"] .stButton>button{min-height:44px;height:44px;border:0;background:transparent;color:#52615a;text-align:left;border-radius:12px;padding:.55rem .8rem;font-size:.94rem;box-shadow:none}
[data-testid="stSidebar"] .stButton>button:hover{background:#e1e8e2;color:#183b30;border:0}
.active-nav{background:#dce5de;color:#183b30;border-radius:12px;padding:.68rem .8rem;font-weight:700;margin:.15rem 0}
.hero{background:linear-gradient(135deg,#123d32,#2e6b58);color:white;border-radius:24px;padding:2.4rem 2.7rem;margin-bottom:1.4rem;box-shadow:0 12px 30px #163e3022}
.hero h1{font-size:2.5rem;margin:0}.hero p{font-size:1.05rem;opacity:.88;margin:.55rem 0 1.2rem}.eyebrow{letter-spacing:.12em;text-transform:uppercase;font-size:.75rem;color:#bd9b58;font-weight:700}
.card{background:#fff;border:1px solid #e5ebe6;border-radius:18px;padding:1.25rem 1.45rem;margin:.75rem 0;box-shadow:0 5px 18px #183b2b0a}.tool-card{min-height:122px;height:122px;display:flex;flex-direction:column;justify-content:center}.section{background:#f7f9f6;border:1px solid #e4ebe4;border-radius:20px;padding:1.3rem 1.5rem;margin:1rem 0}.pill{display:inline-block;background:#e7f1eb;color:#28604e;border-radius:8px;padding:.25rem .55rem;font-size:.78rem;font-weight:700}.muted{color:#69756e}.step{display:flex;gap:1rem;align-items:flex-start;padding:.8rem 0;border-bottom:1px solid #e7ece8}.num{background:#205846;color:white;border-radius:50%;min-width:2rem;height:2rem;text-align:center;padding-top:.35rem;font-weight:700}.gold{color:#9b7b38}

.top-result{background:linear-gradient(135deg,#123d32,#1f5948);color:white;border:1px solid #b9975b;border-radius:20px;padding:1.45rem 1.6rem;margin:1rem 0 1.25rem;box-shadow:0 10px 28px #163e3020}
.top-result h2,.top-result h3{color:white;margin:.25rem 0}.top-result .gold-label{color:#d5b678;text-transform:uppercase;letter-spacing:.12em;font-size:.74rem;font-weight:800}
.insight{background:#fbf8f1;border-left:4px solid #b9975b;border-radius:10px;padding:1rem 1.1rem;margin:.8rem 0}
.result-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:.8rem;margin:.8rem 0}
.result-mini{background:white;border:1px solid #e5ebe6;border-radius:14px;padding:1rem}
@media(max-width:800px){.result-grid{grid-template-columns:1fr}.hero{padding:1.7rem}.hero h1{font-size:2rem}}


.preference-question{padding:1.05rem 0 1.25rem;border-bottom:1px solid #e6ded0;margin-bottom:.35rem}
.preference-head{display:flex;justify-content:space-between;align-items:center;gap:1rem;font-weight:700;color:#183b30;font-size:1.02rem;margin:.25rem 0 .35rem}
.preference-vs{color:#9b7b38;font-size:.82rem;font-weight:700}
.preference-scale{display:flex;justify-content:space-between;color:#69756e;font-size:.86rem;margin-top:-.35rem}



/* AHP preference sliders: calm green, no red accent, no numeric labels */
div[data-testid="stSlider"] { --primary-color:#1f5a48; accent-color:#1f5a48; }
div[data-testid="stSlider"] [role="slider"] { background:#1f5a48!important; border:3px solid #1f5a48!important; box-shadow:0 0 0 4px #dcebe3!important; }
div[data-testid="stSlider"] [data-testid="stThumbValue"],
div[data-testid="stSlider"] [data-testid="stSliderThumbValue"],
div[data-testid="stSlider"] [data-testid*="ThumbValue"],
div[data-testid="stSlider"] [data-testid="stTickBar"],
div[data-testid="stSlider"] [data-testid="stTickBarMin"],
div[data-testid="stSlider"] [data-testid="stTickBarMax"] { display:none!important; visibility:hidden!important; opacity:0!important; height:0!important; }
div[data-testid="stSlider"] [data-baseweb="slider"] [role="progressbar"] { background:#1f5a48!important; }
div[data-testid="stSlider"] [data-baseweb="slider"] > div:first-child { background:#e7eee9!important; }
div[data-testid="stSlider"] [data-baseweb="slider"] div[style*="background"] { background:#1f5a48!important; }
div[data-testid="stSlider"] [data-baseweb="slider"] div[style*="background-color"] { background-color:#1f5a48!important; }
div[data-testid="stSlider"] [data-baseweb="slider"] span { background:#1f5a48!important; border-color:#1f5a48!important; }


/* Investor Preferences only */
.pref-slider-wrap div[data-testid="stSlider"] [data-testid="stThumbValue"],
.pref-slider-wrap div[data-testid="stSlider"] [data-testid="stTickBar"] {
    display:none !important; visibility:hidden!important; opacity:0!important;
}
.pref-slider-wrap div[data-testid="stSlider"] [role="slider"] {
    background:#1f5a48 !important;
    border-color:#1f5a48 !important;
    color:#1f5a48 !important;
}
.pref-slider-wrap div[data-testid="stSlider"] {
    accent-color:#1f5a48 !important;
}

</style>""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    decision = pd.read_csv(ROOT / "data" / "decision_matrix.csv")
    prices = pd.read_csv(ROOT / "data" / "stock_prices.csv")
    banks = decision["Bank"].tolist(); prices = prices[["Date"] + banks]
    return decision, prices, calculate_daily_returns(prices)

matrix, prices, returns = load_data(); banks = matrix["Bank"].tolist()
INFO = {
"C1":("Net Profit Growth","MAX","%","Measures how much net profit has increased or decreased compared with the previous year.","Higher growth may indicate expansion and stronger future earning potential."),
"C2":("Return on Equity (ROE)","MAX","%","Measures how efficiently the bank uses shareholders' money to generate profits.","Higher ROE means more profit for each riyal of equity."),
"C3":("Forward Dividend Yield","MAX","%","Measures expected annual dividend payments as a percentage of stock price.","Higher yield may provide more dividend income."),
"C4":("Annual Stock Return","MAX","%","Measures the percentage return generated by the stock over one year.","Higher return indicates stronger historical performance."),
"C5":("Stock Volatility","MIN","%","Measures how much stock returns fluctuate over time.","Lower volatility indicates more stable returns."),
"C6":("Non-Performing Loans Ratio (NPL)","MIN","%","Measures the proportion of loans classified as non-performing.","Lower NPL generally indicates better loan quality."),
"C7":("Cost-to-Income Ratio (CIR)","MIN","%","Measures operating expenses relative to operating income.","Lower ratio indicates better operational efficiency."),
"C8":("Price-to-Earnings Ratio (P/E)","MIN","ratio","Measures how much investors pay for each riyal of earnings.","Lower P/E may indicate a more affordable stock."),}

def table(df): st.dataframe(df, use_container_width=True, hide_index=True)

def require_key(result,key,section):
    """Show a clear app message if a backend output changes unexpectedly."""
    if key not in result:
        st.error(f"{section} could not be displayed because the backend did not return '{key}'.")
        st.stop()
    return result[key]
def comparison(position,a,b):
    """Map the non-negative public position (0..16) to Saaty's 1..9 ratio."""
    if position==8:
        return 1.0,"Both criteria are equally important."
    intensity=(9-position) if position<8 else (position-7)
    word="twice" if intensity==2 else f"{intensity} times"
    if position<8:
        return float(intensity),f"{a} is {word} as important as {b}."
    return 1.0/float(intensity),f"{b} is {word} as important as {a}."

def get_ahp():
    if "ahp" not in st.session_state:
        st.session_state.ahp=hierarchical_ahp([1,1,1],[1,1,1],[1,1,1],[1]); st.info("Equal importance is currently selected. Set preferences to create a personalized ranking.")
    return st.session_state.ahp

with st.sidebar:
    st.markdown("## ◈  VESTORA")
    st.caption("Saudi Bank Investment Decision Support")
    nav = {
        "Home":"Home", "Bank Data":"Bank Data",
        "Investor Preferences":"Investor Preferences", "Investment Ranking":"Investment Ranking",
        "Risk & Dominance":"Risk & Dominance", "Utility Analysis":"Utility Analysis",
        "Sensitivity Analysis":"Sensitivity Analysis", "Methodology":"Methodology",
    }
    if "nav_page" not in st.session_state:
        st.session_state.nav_page = "Home"
    for label, destination in nav.items():
        if destination == st.session_state.nav_page:
            st.markdown(f'<div class="active-nav">{label}</div>', unsafe_allow_html=True)
        elif st.button(label, key=f"nav_{destination}", use_container_width=True):
            st.session_state.nav_page = destination
            st.rerun()
    page = st.session_state.nav_page
    st.divider(); st.caption("ISE 447 academic project")

if page=="Home":
    st.markdown('<div class="hero"><div class="eyebrow">Personalized Investment Intelligence</div><h1>VESTORA</h1><p>Discover how Saudi banking stocks compare using your investment priorities, financial indicators, historical risk, utility, and decision-stability analysis.</p></div>',unsafe_allow_html=True)
    a,b,c=st.columns(3); a.metric("Saudi Banks",len(banks)); b.metric("Decision Criteria",8); c.metric("Analysis Year","2025")
    st.markdown("## How the system works")
    for n,title,text in [(1,"Set Your Preferences","Answer ten pairwise comparison questions."),(2,"Calculate Criteria Weights","Hierarchical AHP converts preferences into personalized weights."),(3,"Discover Your Bank Ranking","TOPSIS evaluates and ranks the ten banks."),(4,"Explore Risk and Utility","Review dominance and risk-adjusted investment measures."),(5,"Test Your Decision","Check how changing a weight affects the ranking.")]: st.markdown(f'<div class="step"><div class="num">{n}</div><div><b>{title}</b><br><span class="muted">{text}</span></div></div>',unsafe_allow_html=True)
    st.markdown("## Explore the analysis tools")
    for col,title,desc in zip(st.columns(4),["Personalized Ranking","Risk Analysis","Utility Analysis","Sensitivity Analysis"],["AHP + TOPSIS","Mean-Variance, FSD & SSD","EV, EU, CE & Risk Premium","What-if and Scenario Analysis"]):
        with col: st.markdown(f'<div class="card tool-card"><h3>{title}</h3><span class="muted">{desc}</span></div>',unsafe_allow_html=True)

if page=="Bank Data":
    st.markdown('<div class="hero"><div class="eyebrow">Financial Data</div><h1>Bank Data & Criteria</h1><p>Understand the eight indicators and compare all ten banks using the decision matrix.</p></div>',unsafe_allow_html=True); st.markdown("## Understanding the Criteria")
    groups=[("Financial Performance","How profitable and operationally efficient is the bank?",["C1","C2","C7"]),("Investment Attractiveness","How attractive is the stock in terms of returns, dividends, and valuation?",["C3","C4","C8"]),("Risk Reduction","How exposed is the investor to price fluctuations and lending risks?",["C5","C6"])]
    for group,sub,codes in groups:
        st.markdown(f'<div class="section"><h2>{group}</h2><p class="muted">{sub}</p></div>',unsafe_allow_html=True)
        for col,code in zip(st.columns(len(codes)),codes):
            name,direction,unit,definition,why=INFO[code]
            with col: st.markdown(f'<div class="card"><span class="pill">{code} · {direction}</span><h3>{name}</h3><small>{unit}</small><p>{definition}</p><b>Why it matters</b><p class="muted">{why}</p></div>',unsafe_allow_html=True)
    st.markdown("## Decision Matrix"); renamed=matrix.rename(columns={f"C{i}":f"C{i} · {INFO[f'C{i}'][0]} ({INFO[f'C{i}'][1]}, {INFO[f'C{i}'][2]})" for i in range(1,9)}); table(renamed)

if page=="Investor Preferences":
    st.markdown('<div class="hero"><div class="eyebrow">Personalized Investment Analysis</div><h1>Investor Preferences</h1><p>Tell us what matters most to you, and we will personalize your bank evaluation accordingly.</p></div>',unsafe_allow_html=True)
    st.markdown('<div class="card"><h3>ⓘ How to Answer</h3><p>Move the slider toward the criterion you consider more important. The farther you move it, the stronger your preference. There are no right or wrong answers.</p><div class="preference-scale"><span>Prefer left</span><span>Equal importance</span><span>Prefer right</span></div></div>',unsafe_allow_html=True)

    qs=[
        ("Financial Performance","Investment Attractiveness"),
        ("Financial Performance","Risk Reduction"),
        ("Investment Attractiveness","Risk Reduction"),
        ("Net Profit Growth","Return on Equity"),
        ("Net Profit Growth","Low Cost-to-Income Ratio"),
        ("Return on Equity","Low Cost-to-Income Ratio"),
        ("Forward Dividend Yield","Annual Stock Return"),
        ("Forward Dividend Yield","Low P/E Ratio"),
        ("Annual Stock Return","Low P/E Ratio"),
        ("Low Stock Volatility","Low NPL Ratio")
    ]
    groups=[
        ("SECTION 01","Main Criteria","What matters most to you when evaluating an investment?",qs[:3]),
        ("SECTION 02","Financial Performance","Which aspects of the bank's financial performance matter most to you?",qs[3:6]),
        ("SECTION 03","Investment Attractiveness","What makes a banking stock more attractive to you?",qs[6:9]),
        ("SECTION 04","Risk Reduction","Which type of risk are you more concerned about?",qs[9:])
    ]

    answers=[]
    qn=0
    for label,title,sub,items in groups:
        st.markdown(f'<div class="section"><div class="eyebrow">{label}</div><h2>{title}</h2><p class="muted">{sub}</p></div>',unsafe_allow_html=True)
        for left,right in items:
            qn+=1
            st.markdown(
                f'<div class="preference-question"><span class="muted">Question {qn} of 10</span>'
                f'<div class="preference-head"><span>{left}</span><span class="preference-vs">VS</span><span>{right}</span></div></div>',
                unsafe_allow_html=True
            )

            # Public slider uses only non-negative positions: 0..16, with 8 as Equal.
            st.markdown('<div class="pref-slider-wrap">',unsafe_allow_html=True)
            pos=st.slider(
                f"{left} versus {right}",
                min_value=0,
                max_value=16,
                value=8,
                step=1,
                key=f"pref_{qn}",
                label_visibility="collapsed"
            )
            st.markdown('</div>',unsafe_allow_html=True)

            st.markdown(
                '<div class="preference-scale"><span>Extremely important</span><span>Equal</span><span>Extremely important</span></div>',
                unsafe_allow_html=True
            )
            value,msg=comparison(pos,left,right)
            st.success(msg)
            answers.append(value)

    c1,c2=st.columns(2)
    if c1.button("↻  Reset All Preferences",use_container_width=True):
        for i in range(1,11):
            st.session_state.pop(f"pref_{i}",None)
        st.session_state.pop("ahp",None)
        st.rerun()

    if c2.button("Calculate My Preferences  →",type="primary",use_container_width=True):
        st.session_state.ahp=hierarchical_ahp(
            answers[:3],answers[3:6],answers[6:9],answers[9:]
        )
        st.success("Your personalized criteria weights have been calculated.")

if page=="Investment Ranking":
    st.markdown('<div class="hero"><div class="eyebrow">Personalized Investment Results</div><h1>Investment Ranking</h1><p>Discover how Saudi banking stocks rank according to your investment priorities using Hierarchical AHP and TOPSIS.</p></div>',unsafe_allow_html=True)
    ahp=get_ahp()
    global_weights=require_key(ahp,"global_weights","Investment Ranking")
    result=calculate_topsis(matrix,global_weights)
    ranking=result["ranking"]

    if not ahp["consistent"]:
        st.warning("Some pairwise comparisons are inconsistent. Results are still calculated, but reviewing your preferences is recommended.")
    else:
        st.success("Your pairwise comparisons are consistent.")

    st.markdown("## Your Criteria Weights")
    global_df=pd.DataFrame({
        "Criterion":[f"C{i+1} · {INFO[f'C{i+1}'][0]}" for i in range(8)],
        "Global Weight (%)":global_weights*100
    })
    table(global_df.style.format({"Global Weight (%)":"{:.2f}%"}))
    st.markdown('<div class="insight"><b>How to read your weights</b><br>A higher global weight means that the criterion has a greater influence on the final TOPSIS ranking. Main criteria organize the hierarchy; the eight sub-criteria are the indicators evaluated directly in the decision matrix.</div>',unsafe_allow_html=True)

    winner=ranking.iloc[0]
    st.markdown("## Your Bank Ranking")
    st.markdown(f'<div class="top-result"><div class="gold-label">Top-Ranked Bank</div><h2>#1 · {winner.Bank}</h2><p>TOPSIS Score</p><h3>{winner["TOPSIS Score"]:.4f}</h3><p>This bank has the highest relative suitability among the ten evaluated banks under your current criteria weights.</p></div>',unsafe_allow_html=True)

    display_cols=[c for c in ["Rank","Bank","TOPSIS Score"] if c in ranking.columns]
    st.markdown("### Complete Investment Ranking")
    table(ranking[display_cols].style.format({"TOPSIS Score":"{:.4f}"}))

    with st.expander("Understanding Your Results",expanded=True):
        st.write("A higher TOPSIS score means that a bank is closer to the ideal combination of the evaluation criteria under your selected preferences.")
        st.info("The TOPSIS score is a relative suitability score. It is not an expected return, a probability of profit, or a guarantee of future performance.")

    with st.expander("Mathematical Details"):
        table(ranking)
        st.caption("Detailed TOPSIS outputs are provided for academic transparency. S+ represents distance from the positive ideal solution and S− represents distance from the negative ideal solution when these columns are returned by the backend.")

if page=="Risk & Dominance":
    st.markdown('<div class="hero"><div class="eyebrow">Investment Risk Intelligence</div><h1>Risk & Dominance Analysis</h1><p>Evaluate historical investment returns, understand risk exposure, and identify non-dominated banking stocks.</p></div>',unsafe_allow_html=True)

    mv=calculate_mean_variance(returns)
    st.markdown("## 01 — Mean-Variance Analysis")
    st.write("This analysis compares banks using average historical daily return and the variability of those returns. Investors generally prefer higher return with lower risk.")
    mv_summary=mv["summary"].copy()
    if "Status" in mv_summary.columns:
        mv_summary["Status"]=mv_summary["Status"].replace({"Efficient":"Non-Dominated"})
    table(mv_summary)

    with st.expander("Understanding the Mean-Variance Results",expanded=True):
        st.markdown("""
**Mean Return (%)** — Represents the average daily percentage gain or loss of a bank's stock during the historical analysis period. A higher mean return indicates better average historical performance.

**Variance (%²)** — Measures how much daily stock returns fluctuate around their average. A lower variance indicates more stable historical returns and lower risk under this analysis.

**Non-Dominated** — No other evaluated bank offers an equal or higher average return with equal or lower risk while being strictly better in at least one of these measures.

**Dominated** — At least one other bank offers a better combination of average return and risk according to the mean-variance dominance rule.

**Dominated By** — Lists the banks that offer a better mean-variance combination.

Being non-dominated does not mean that a bank is risk-free or guarantees positive returns.
""")

    st.success("Non-Dominated Banks: "+", ".join(mv["efficient_set"]))

    with st.expander("Mean-Variance Dominance Matrix"):
        table(mv["dominance_matrix"])
        st.markdown("""
**How to read the matrix**

- **1** — The bank in the row dominates the bank in the column.
- **0** — The bank in the row does not dominate the bank in the column.
- If all values in a bank's column are zero, no other evaluated bank dominates it under this method.
""")

    st.divider()
    st.markdown("## 02 — Stochastic Dominance")
    st.write("Unlike mean-variance analysis, stochastic dominance compares the entire historical return distributions.")

    sd=calculate_stochastic_dominance(returns)
    a,b=st.columns(2)
    bank_a=a.selectbox("First Bank",banks,0)
    bank_b=b.selectbox("Second Bank",banks,1)

    if bank_a==bank_b:
        st.warning("Select two different banks to compare their return distributions.")
    else:
        fsd_ab=sd["fsd_matrix"].loc[bank_a,bank_b]==1
        fsd_ba=sd["fsd_matrix"].loc[bank_b,bank_a]==1
        ssd_ab=sd["ssd_matrix"].loc[bank_a,bank_b]==1
        ssd_ba=sd["ssd_matrix"].loc[bank_b,bank_a]==1

        st.markdown("### First-Degree Stochastic Dominance (FSD)")
        st.write("FSD compares historical return distributions for investors who prefer higher returns, regardless of their attitude toward risk.")
        cdf=pd.DataFrame({bank_a:sd["cdf"][bank_a],bank_b:sd["cdf"][bank_b]},index=sd["x"])
        cdf.index.name="Daily Return (%)"
        st.line_chart(cdf)
        st.caption("X-axis: Daily Return (%) · Y-axis: Cumulative Probability")
        if fsd_ab:
            st.success(f"{bank_a} first-degree dominates {bank_b}.")
        elif fsd_ba:
            st.success(f"{bank_b} first-degree dominates {bank_a}.")
        else:
            st.info("No FSD relationship. Neither bank first-degree dominates the other.")
        st.markdown('<div class="insight"><b>How to interpret the CDF</b><br>The CDF shows the historical probability of achieving a return equal to or below a given return level. If one bank’s curve lies entirely at or below the other bank’s curve and is strictly lower at some point, it first-degree dominates the other. If the curves cross, neither bank first-degree dominates the other.</div>',unsafe_allow_html=True)

        st.markdown("### Second-Degree Stochastic Dominance (SSD)")
        st.write("SSD compares historical return distributions for risk-averse investors, considering both potential returns and downside risk.")
        integ=pd.DataFrame({bank_a:sd["integrated_cdf"][bank_a],bank_b:sd["integrated_cdf"][bank_b]},index=sd["x"])
        integ.index.name="Daily Return (%)"
        st.line_chart(integ)
        st.caption("X-axis: Daily Return (%) · Y-axis: Integrated CDF")
        if ssd_ab:
            st.success(f"{bank_a} second-degree dominates {bank_b}.")
        elif ssd_ba:
            st.success(f"{bank_b} second-degree dominates {bank_a}.")
        else:
            st.info("No SSD relationship. Neither bank second-degree dominates the other.")
        st.markdown('<div class="insight"><b>How to interpret the Integrated CDF</b><br>The integrated CDF represents the accumulated area under the CDF curve. If one bank’s integrated curve lies entirely at or below the other bank’s curve and is strictly lower at some point, it second-degree dominates the other.</div>',unsafe_allow_html=True)

    with st.expander("FSD & SSD Dominance Matrices"):
        st.markdown("**1** = the row bank dominates the column bank. **0** = no dominance from the row bank to the column bank.")
        st.markdown("#### FSD Matrix")
        table(sd["fsd_matrix"])
        st.markdown("#### SSD Matrix")
        table(sd["ssd_matrix"])

if page=="Utility Analysis":
    st.markdown('<div class="hero"><div class="eyebrow">Personalized Risk Assessment</div><h1>Utility Analysis</h1><p>Evaluate investment alternatives based on your investment amount and personal risk tolerance using the risk-averse exponential utility model studied in the course.</p></div>',unsafe_allow_html=True)

    st.markdown("## 01 — Investment Amount")
    investment=st.number_input("Investment Amount (SAR)",min_value=1.0,value=10000.0,step=500.0)
    st.caption("The amount of money you are considering investing in a bank's stock. It is used to convert historical daily returns into monetary outcomes.")

    st.markdown("## 02 — Determine Your Risk Tolerance")
    st.markdown('<div class="card"><h3>Hypothetical Risk Assessment</h3><p>Imagine an opportunity with a <b>50% chance of gaining Y</b> and a <b>50% chance of losing Y/2</b>. Adjust Y to the largest potential gain for which you would still accept the opportunity.</p></div>',unsafe_allow_html=True)
    y=st.slider("Largest acceptable potential gain Y (SAR)",100,50000,10000,100)
    c1,c2,c3=st.columns(3)
    c1.metric("50% Chance of Gain",f"+{y:,.0f} SAR")
    c2.metric("50% Chance of Loss",f"-{y/2:,.0f} SAR")
    c3.metric("Estimated Risk Tolerance",f"{y:,.0f} SAR")
    st.caption("Lecture approximation: R ≈ Ymax. Risk tolerance is a utility-model parameter; it does not represent the maximum amount you are willing to lose.")

    if st.button("Calculate Investment Utility",type="primary",use_container_width=True):
        risk=float(y)
        result=calculate_utility(returns,investment,risk)
        summary=result["summary"].copy()
        top=summary.iloc[0]
        ce_col="Certainty Equivalent (SAR)"
        decision_col="Decision"

        st.markdown("## 03 — Utility Results")
        st.markdown(f'<div class="top-result"><div class="gold-label">Highest Certainty Equivalent</div><h2>{top["Bank"]}</h2><p>Certainty Equivalent</p><h3>{top[ce_col]:.2f} SAR</h3><p>{top[decision_col]}</p></div>',unsafe_allow_html=True)

        st.markdown("### Complete Utility Results")
        utility_formats={
            "Expected Value (SAR)":"{:.2f}",
            "Expected Utility":"{:.6f}",
            "Certainty Equivalent (SAR)":"{:.2f}",
            "Risk Premium (SAR)":"{:.2f}"
        }
        utility_formats={k:v for k,v in utility_formats.items() if k in summary.columns}
        table(summary.style.format(utility_formats))

        with st.expander("Understanding the Results",expanded=True):
            st.markdown("""
**Expected Value (EV)** — The average historical daily financial gain or loss for the selected investment amount before adjusting for risk.

**Expected Utility (EU)** — The average desirability of the historical daily outcomes after accounting for the investor's risk aversion.

**Certainty Equivalent (CE)** — The guaranteed daily financial outcome that gives the investor the same utility as the uncertain investment.

**Risk Premium (RP)** — The difference between Expected Value and Certainty Equivalent. It represents how much expected daily gain the investor would give up to eliminate uncertainty.

**Decision**
- **CE > 0 — Investment Preferred:** investing is preferred to receiving zero financial gain under the model.
- **CE = 0 — Indifferent:** investing and not investing are equally desirable.
- **CE < 0 — No Investment Preferred:** zero financial gain is preferred to accepting the uncertain investment outcome.

**Rank** — Banks are ranked from highest to lowest Certainty Equivalent.
""")
            st.info("All monetary results are based on historical daily stock returns and the selected investment amount and estimated risk tolerance. They do not represent guaranteed future gains.")

if page=="Sensitivity Analysis":
    st.markdown('<div class="hero"><div class="eyebrow">Decision Robustness</div><h1>Sensitivity Analysis</h1><p>Explore how changing the importance of one criterion affects bank rankings and the stability of your investment decision.</p></div>',unsafe_allow_html=True)

    ahp=get_ahp()
    global_weights=require_key(ahp,"global_weights","Sensitivity Analysis")
    st.markdown("## One-at-a-Time Sensitivity Analysis")
    idx=st.selectbox("Criterion to Modify",range(8),format_func=lambda i:f"C{i+1} · {INFO[f'C{i+1}'][0]}")
    original=float(global_weights[idx])
    c1,c2=st.columns(2)
    c1.metric("Original Weight",f"{original*100:.2f}%")
    weight=c2.slider("Modified Weight (%)",0.0,100.0,float(original*100),.5)/100
    st.caption("The remaining criteria weights are automatically adjusted proportionally so that the total remains 100%.")

    result=one_at_a_time_analysis(matrix,global_weights,idx,weight)
    table(result["comparison"])
    st.metric("Ranking Stability",f"{result['stability_percentage']:.1f}%")

    with st.expander("Understanding the Results",expanded=True):
        st.markdown("""
**Original Rank / Score** — The bank's position and TOPSIS score before changing the selected criterion weight.

**New Rank / Score** — The updated position and TOPSIS score after the weight adjustment.

**Rank Change** — Positive means the bank improved its position; zero means unchanged; negative means the ranking declined.

**Ranking Stability** — The percentage of banks that maintain their original ranking positions.
""")

    with st.expander("Explore Other Investor Scenarios"):
        st.write("Compare bank rankings under different predefined investment priorities.")
        scenarios=scenario_analysis(matrix)
        table(scenarios["comparison"])
        st.caption("Rank 1 represents the highest-ranked bank under each scenario.")
        st.markdown("""
**Balanced** — Gives equal importance to financial performance, investment attractiveness, and risk reduction.

**Risk-Focused** — Places greater emphasis on reducing stock volatility and credit risk.

**Return-Focused** — Places greater emphasis on dividend income, stock returns, and valuation.

**Financial Performance-Focused** — Places greater emphasis on profitability, return on equity, and operational efficiency.
""")
        st.info("The scenario labels describe predefined TOPSIS weighting priorities. They are separate from the risk-aversion parameter used in Utility Analysis.")

if page=="Methodology":
    st.markdown('<div class="hero"><div class="eyebrow">Analytical Framework</div><h1>Methodology & Data Sources</h1><p>Understand the analytical methods, assumptions, and data behind VESTORA.</p></div>',unsafe_allow_html=True)

    a,b=st.columns(2)
    a.metric("Saudi Banks",len(banks))
    b.metric("Decision Criteria",8)

    st.markdown("## Analytical Methods")
    methods=[
        ("01","Hierarchical Analytic Hierarchy Process (AHP)","Captures investor priorities through pairwise comparisons, checks consistency, and converts local preferences into global sub-criterion weights.","CR = CI / RI\n\nw_global = w_parent × w_local"),
        ("02","TOPSIS","Ranks banks according to their relative closeness to the positive ideal solution and distance from the negative ideal solution.","Cᵢ = S⁻ᵢ / (S⁺ᵢ + S⁻ᵢ)"),
        ("03","Mean-Variance Dominance","Compares historical average daily return and variance to identify dominated and non-dominated alternatives.","μ = E[r]\n\nσ² = Var(r)"),
        ("04","Stochastic Dominance (FSD & SSD)","Compares full historical return distributions. FSD applies to investors preferring higher returns; SSD provides a dominance criterion for risk-averse investors.","F_A(x) ≤ F_B(x)\n\n∫F_A(t)dt ≤ ∫F_B(t)dt"),
        ("05","Exponential Utility Analysis","Evaluates monetary outcomes for a risk-averse investor using investment amount and estimated risk tolerance.","R ≈ Y_max\n\nU(y) = 1 − e^(−y/R)\n\nEV = Σpᵢyᵢ\n\nEU = ΣpᵢU(yᵢ)\n\nCE = −R ln(1 − EU)\n\nRP = EV − CE"),
        ("06","Sensitivity Analysis","Tests ranking robustness by modifying one criterion weight at a time and comparing predefined weighting scenarios.","Modified weight + proportional renormalization of remaining weights")
    ]
    for no,title,desc,formula in methods:
        with st.expander(f"{no}   {title}"):
            st.write(desc)
            st.code(formula,language="text")

    st.markdown("## Data Sources")

    st.markdown('<div class="card"><h3>Decision Matrix</h3><p>Financial performance, investment attractiveness, and risk indicators for the ten Saudi-listed banks used in the multi-criteria evaluation.</p></div>',unsafe_allow_html=True)
    d1,d2=st.columns(2)
    with d1:
        with st.expander("View Decision Matrix"):
            table(matrix)
    with d2:
        st.download_button(
            "Download Decision Matrix CSV",
            data=matrix.to_csv(index=False).encode("utf-8"),
            file_name="decision_matrix.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.markdown('<div class="card"><h3>Historical Stock Prices</h3><p>Historical stock-price observations used to calculate daily returns for mean-variance, stochastic dominance, and utility analyses.</p></div>',unsafe_allow_html=True)
    p1,p2=st.columns(2)
    with p1:
        with st.expander("View Historical Stock Prices"):
            table(prices)
    with p2:
        st.download_button(
            "Download Stock Prices CSV",
            data=prices.to_csv(index=False).encode("utf-8"),
            file_name="stock_prices.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.markdown("## Model Assumptions & Limitations")
    st.markdown("""
<div class="card">
• The analysis is based on historical financial and market data.<br>
• Historical daily return observations are treated as equally probable outcomes in the utility analysis.<br>
• The exponential utility model assumes risk-averse investors.<br>
• Investment rankings depend on the selected criteria and investor preferences.<br>
• A non-dominated bank is not necessarily risk-free or the best investment for every investor.<br>
• Historical performance does not guarantee future investment returns.
</div>
""",unsafe_allow_html=True)
    st.caption("Developed as an academic decision-support system for ISE 447. Intended for educational and analytical purposes, not professional financial advice.")

