"""Streamlit dashboard.  Run:  streamlit run btcta/app.py"""
from __future__ import annotations
import pandas as pd
import streamlit as st
from btcta import cli, data, rules

st.set_page_config(page_title="Bitcoin TA Lab", layout="wide")
st.title("Bitcoin technical-analysis lab")
st.caption("Fixed moving-average rules, profitability tests, multiple-testing correction and walk-forward validation "
           "(after Masuku & Gopane, JCMS 2022). Research tool, not investment advice.")

# ---------------- sidebar ----------------
sb = st.sidebar
sb.header("Data")
src = sb.radio("Price source", ["Live (Yahoo Finance)", "Upload CSV", "Demo (synthetic)"])
prices = market = None
rf_live = None


@st.cache_data(ttl=3600, show_spinner="Fetching live prices…")
def fetch(symbol, start):
    return data.fetch_prices(symbol, start)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_rf(start):
    return data.fetch_rf(start)


if src == "Live (Yahoo Finance)":
    pair = sb.selectbox("Pair", data.PAIRS, index=1)
    start = str(sb.date_input("From", pd.Timestamp("2015-01-01")))
    use_mkt = sb.checkbox(f"Risk-adjust with {data.DEFAULT_MARKET} (MSCI World ETF) + T-bill rate", value=True)
    try:
        prices = fetch(pair, start)
        if use_mkt:
            market, rf_live = fetch(data.DEFAULT_MARKET, start), fetch_rf(start)
        sb.caption(f"Data to {prices.index[-1]:%Y-%m-%d}. Cached for 1 hour.")
    except data.FetchError as e:
        sb.error(f"{e}\n\nCheck your connection, or use Upload CSV.")
        prices = market = None
elif src == "Upload CSV":
    up = sb.file_uploader("BTC prices (Date + Close columns)", type="csv")
    mk = sb.file_uploader("Market index CSV (optional, for risk adjustment)", type="csv")
    if up is not None:
        try:
            prices = data.load_prices(up)
            market = data.load_prices(mk) if mk is not None else None
        except Exception as e:  # surface parse problems instead of a stack trace
            sb.error(f"Could not read file: {e}")
else:
    prices = data.synthetic_prices()
    sb.warning("Synthetic data: results are illustrative only.")

sb.header("Strategy")
cost = sb.slider("One-way cost (bps)", 0, 100, 10)
long_only = sb.checkbox("Long-only (ignore sell signals)")
rf = sb.number_input("Annual risk-free rate", 0.0, 0.2, float(round(rf_live, 4)) if rf_live is not None else 0.0, 0.005,
                    disabled=market is None, help="Auto-filled from the 13-week T-bill when using live data")
sb.header("Walk-forward")
wf_train = sb.number_input("Training window (days)", 100, 3000, 730, 30)
wf_test = sb.number_input("Test window (days)", 20, 365, 90, 10)
wf_k = sb.number_input("Rules chosen per fold", 1, 24, 1)
wf_exp = sb.checkbox("Expanding window")
sb.header("Multiple testing")
boot = sb.select_slider("Bootstrap reps (0 = skip)", [0, 200, 500, 1000, 2000], 500)


@st.cache_data(show_spinner="Running analysis…")
def run(prices, market, rf, cost, long_only, wf_train, wf_test, wf_k, wf_exp, boot):
    return cli.analyse(prices, market, rf, cost, long_only, wf_train, wf_test, wf_k, wf_exp, boot)


if prices is None:
    st.info("No data loaded yet: fix the issue shown in the sidebar, upload a CSV, or switch to the demo data.")
    st.stop()
if len(prices) < 260:
    st.error("Need at least ~260 daily prices (the longest rule uses a 200-day average).")
    st.stop()

res = run(prices, market, rf, cost, long_only, int(wf_train), int(wf_test), int(wf_k), wf_exp, boot)
sig, bt = res["signals"], res["bt"]
cons = sig.attrs.get("consensus", 0.0)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Last close", f"{prices.iloc[-1]:,.2f}", help=f"as of {prices.index[-1]:%Y-%m-%d}")
c2.metric("Rule consensus", f"{cons:+.2f}", "bullish" if cons > .25 else "bearish" if cons < -.25 else "mixed",
          delta_color="off", delta_arrow="off", help="+1 = all 24 rules say buy, −1 = all say sell")
c3.metric("Ensemble Sharpe", f"{bt.loc['ENSEMBLE', 'sharpe']:.2f}", f"B&H {bt.loc['buy&hold', 'sharpe']:.2f}", delta_color="off", delta_arrow="off")
mt = res["mt"]
c4.metric("Rules surviving correction", f"{mt['summary']['n_romano_wolf']} / 24" if mt else "–",
          f"{mt['summary']['n_raw']} unadjusted" if mt else None, delta_color="off", delta_arrow="off")

tabs = st.tabs(["Signals", "Rule tests", "Multiple testing", "Walk-forward", "Backtest", "Risk-adjusted"])

with tabs[0]:
    l, r = st.columns([1, 2])
    l.dataframe(sig, hide_index=True, height=620)
    r.subheader("Price with moving averages")
    rule = r.selectbox("Rule", [x.label for x in rules.paper_rules()], index=9)
    rr = next(x for x in rules.paper_rules() if x.label == rule)
    px = prices.iloc[-500:]
    chart = pd.DataFrame({"price": prices, f"MA{rr.short}": prices.rolling(rr.short).mean(),
                          f"MA{rr.long}": prices.rolling(rr.long).mean()}).loc[px.index]
    r.line_chart(chart)
    pos = res["pos"][rule]
    r.caption(f"Days held — buy: {(pos == 1).sum()}, sell: {(pos == -1).sum()}, neutral: {(pos == 0).sum()}")

with tabs[1]:
    st.markdown("**BBL** `t_buy/t_sell` vs the unconditional mean · **Kho** `kho_a1` buy−sell spread with Newey–West t · "
                "**Momentum** `b_buy/b_sell` regression coefficients.")
    st.dataframe(res["tests"], height=620)
    st.json(res["summary"], expanded=False)

with tabs[2]:
    if not mt:
        st.info("Set bootstrap reps above 0 in the sidebar.")
    else:
        s = mt["summary"]
        st.markdown(f"Of **{s['rules']}** rules, **{s['n_raw']}** are significant unadjusted at 5%; **{s['n_bonferroni']}** survive "
                    f"Bonferroni, **{s['n_holm']}** Holm, **{s['n_bh_fdr']}** Benjamini–Hochberg, **{s['n_romano_wolf']}** Romano–Wolf.")
        st.metric(f"Reality Check p-value (best rule {s['best_rule']})", f"{s['reality_check_p_best_rule']:.3f}",
                  help="Chance that the best of 24 rules looks this good by luck alone")
        st.dataframe(mt["table"], height=620)

with tabs[3]:
    wf = res["wf"]
    if not wf:
        st.info(f"Not enough data: need ≥ {int(wf_train + wf_test)} daily returns.")
    else:
        s = wf["summary"]
        a, b, c = st.columns(3)
        a.metric("In-sample Sharpe (chosen rules)", f"{s['mean_is_sharpe']:.2f}")
        b.metric("Out-of-sample Sharpe", f"{s['mean_oos_sharpe']:.2f}")
        c.metric("Folds profitable OOS", f"{s['share_folds_oos_positive']:.0%}")
        st.caption("A large gap between in-sample and out-of-sample Sharpe signals overfitted rule selection.")
        st.line_chart(wf["curves"], height=320)
        st.dataframe(wf["comparison"])
        st.dataframe(wf["folds"], hide_index=True)

with tabs[4]:
    st.line_chart(res["curves"], height=320)
    st.dataframe(bt.style.format("{:.3f}"), height=620)

with tabs[5]:
    if res["summary_risk"] is None:
        st.info("Upload a market index CSV (e.g. MSCI World) to remove the time-varying risk premium (paper §5.2.4).")
    else:
        st.dataframe(pd.DataFrame({"raw returns": res["summary"], "after risk premium": res["summary_risk"]}).drop("rules"))
        st.caption("Profits that shrink in the right column were compensation for risk.")
