import warnings
warnings.filterwarnings("ignore")

from datetime import datetime, timezone
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from scanner_engine import clean_ohlcv, add_indicators, analyze_symbol

st.set_page_config(page_title="Multi-Timeframe Liquidity Reversal Scanner", page_icon="🎯", layout="wide")

MARKETS = {
    "Stocks & ETFs": ["SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA", "AMZN", "TSLA"],
    "Futures & commodities": ["GC=F", "SI=F", "HG=F", "CL=F", "NG=F", "ES=F", "NQ=F"],
    "Forex": ["EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X"],
    "Crypto": ["BTC-USD", "ETH-USD", "SOL-USD"]
}

st.title("🎯 Multi-Timeframe Liquidity Reversal Scanner")
st.caption("Daily trend → 4H trend → 1H Bollinger overextension/rejection → ranked liquidity sweep → absorption proxy")

with st.sidebar:
    st.header("Markets")
    groups = st.multiselect("Market groups", list(MARKETS), default=["Futures & commodities", "Stocks & ETFs"])
    symbols = []
    for g in groups:
        symbols.extend(MARKETS[g])
    custom = st.text_input("Add Yahoo Finance tickers (comma-separated)", "")
    if custom.strip():
        symbols.extend([s.strip().upper() for s in custom.split(",") if s.strip()])
    symbols = list(dict.fromkeys(symbols))
    max_symbols = st.slider("Maximum symbols per scan", 1, 30, min(15, max(1, len(symbols))))
    symbols = symbols[:max_symbols]
    st.divider()
    st.subheader("Signal rules")
    bb_period = st.number_input("Bollinger period", min_value=10, max_value=50, value=20)
    bb_std = st.number_input("Bollinger standard deviations", min_value=1.0, max_value=3.5, value=2.0, step=0.1)
    wick_multiple = st.number_input("Rejection wick / body minimum", min_value=0.5, max_value=4.0, value=1.4, step=0.1)
    sweep_window = st.slider("Bars allowed after rejection for sweep", 2, 36, 16)
    absorption_window = st.slider("Bars allowed after sweep for absorption", 2, 24, 8)
    volume_ratio = st.number_input("Absorption minimum volume / 20-bar avg", min_value=1.0, max_value=5.0, value=1.2, step=0.1)
    refresh = st.button("🔄 Run full scan", type="primary", use_container_width=True)

st.info(
    "Research tool only. It does not place orders. Daily and 4H trends must align. "
    "The 1H Bollinger rejection must occur against that trend, followed by a ranked liquidity sweep "
    "and an OHLCV-based absorption proxy. A setup is not a prediction or a probability of profit."
)

@st.cache_data(ttl=300, show_spinner=False)
def fetch_yahoo(symbol, period, interval):
    try:
        raw = yf.download(symbol, period=period, interval=interval, auto_adjust=True,
                          progress=False, threads=False, group_by="column")
        return clean_ohlcv(raw)
    except Exception:
        return pd.DataFrame()

def fetch_and_analyze(symbol):
    d = fetch_yahoo(symbol, "2y", "1d")
    h = fetch_yahoo(symbol, "730d", "1h")
    if d.empty or h.empty:
        return None, "Yahoo Finance did not return enough data"
    try:
        result = analyze_symbol(symbol, d, h, sweep_window, absorption_window, volume_ratio)
        return result, None
    except Exception as e:
        return None, f"Analysis error: {e}"

if "results" not in st.session_state:
    st.session_state.results = []
if "scan_errors" not in st.session_state:
    st.session_state.scan_errors = []

if refresh or not st.session_state.results:
    if not symbols:
        st.warning("Choose a market group or enter at least one ticker.")
    else:
        progress = st.progress(0, text="Loading daily and hourly price history...")
        rows, errors = [], []
        for i, symbol in enumerate(symbols):
            result, error = fetch_and_analyze(symbol)
            if result:
                rows.append(result)
            else:
                errors.append(f"{symbol}: {error}")
            progress.progress((i+1)/len(symbols), text=f"Analyzing {symbol}...")
        progress.empty()
        st.session_state.results = rows
        st.session_state.scan_errors = errors

results = st.session_state.results
if results:
    table = pd.DataFrame([{
        "Symbol": r.get("symbol"),
        "Status": r.get("status"),
        "Daily": r.get("daily_bias", "—"),
        "4H": r.get("four_hour_bias", "—"),
        "Liquidity rank": r.get("liquidity_rank", "—"),
        "Liquidity level": r.get("liquidity_level", None),
        "Entry ref": r.get("entry_reference", None),
        "Stop ref": r.get("stop_reference", None),
        "2R target ref": r.get("target_2R", None),
        "Checklist score": r.get("score", 0)
    } for r in results])
    st.subheader("Scan results")
    confirmed = table[table["Status"].str.startswith("CONFIRMED", na=False)]
    st.metric("Confirmed watchlist setups", len(confirmed))
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.download_button("Download results CSV", table.to_csv(index=False).encode("utf-8"),
                       "liquidity_reversal_scan.csv", "text/csv")

    st.subheader("Inspect a symbol")
    names = [r["symbol"] for r in results]
    selected = st.selectbox("Symbol", names)
    result = next(r for r in results if r["symbol"] == selected)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Setup status", result["status"])
    c2.metric("Daily trend", result.get("daily_bias", "—"))
    c3.metric("4H trend", result.get("four_hour_bias", "—"))
    c4.metric("Liquidity rank", result.get("liquidity_rank", "—"))

    st.markdown("**Sequence checklist**")
    stages = [
        ("1. Daily trend", result.get("daily_bias", "Not confirmed")),
        ("2. 4H trend", result.get("four_hour_bias", "Not confirmed")),
        ("3. 1H Bollinger rejection", result.get("rejection", "Not found")),
        ("4. Liquidity sweep", result.get("sweep", "Not found")),
        ("5. Absorption", result.get("absorption", "Not found"))
    ]
    for label, value in stages:
        st.write(f"**{label}:** {value}")

    if result.get("liquidity_levels"):
        st.markdown("**Liquidity levels considered (priority order)**")
        levels_df = pd.DataFrame(result["liquidity_levels"])
        if not levels_df.empty:
            levels_df["Priority"] = levels_df["rank"].map({1: "1 — 4H swing", 2: "2 — Session", 3: "3 — Double top/bottom"})
            st.dataframe(levels_df[["Priority", "type", "level", "timestamp"]], use_container_width=True, hide_index=True)

    if result.get("entry_reference") is not None:
        a, b, c = st.columns(3)
        a.metric("Entry reference", f'{result["entry_reference"]:,.5f}')
        b.metric("Stop reference", f'{result["stop_reference"]:,.5f}')
        c.metric("2R target reference", f'{result["target_2R"]:,.5f}')
        st.caption("These are historical setup reference levels, not a live order recommendation. Recalculate using current executable prices and contract specifications.")

    # Fetch the selected ticker again from cache for a chart.
    chart_raw = fetch_yahoo(selected, "60d", "1h")
    if not chart_raw.empty:
        chart_data = add_indicators(chart_raw).tail(240)
        fig = make_subplots(rows=1, cols=1)
        fig.add_trace(go.Candlestick(
            x=chart_data.index, open=chart_data["Open"], high=chart_data["High"],
            low=chart_data["Low"], close=chart_data["Close"], name="1H price"
        ))
        fig.add_trace(go.Scatter(x=chart_data.index, y=chart_data["BB_Upper"], name="BB upper", line=dict(dash="dot")))
        fig.add_trace(go.Scatter(x=chart_data.index, y=chart_data["BB_Mid"], name="BB middle", line=dict(dash="dash")))
        fig.add_trace(go.Scatter(x=chart_data.index, y=chart_data["BB_Lower"], name="BB lower", line=dict(dash="dot")))
        for key, label in [("rejection_time", "BB rejection"), ("sweep_time", "Liquidity sweep"), ("absorption_time", "Absorption")]:
            if result.get(key):
                try:
                    ts = pd.Timestamp(result[key])
                    fig.add_vline(x=ts, line_dash="dash", annotation_text=label)
                except Exception:
                    pass
        if result.get("liquidity_level") is not None:
            fig.add_hline(y=result["liquidity_level"], line_dash="dot", annotation_text="Swept liquidity")
        fig.update_layout(height=650, xaxis_rangeslider_visible=False, title=f"{selected} — 1H Bollinger / setup sequence")
        st.plotly_chart(fig, use_container_width=True)

if st.session_state.scan_errors:
    with st.expander("Data / scan errors"):
        st.write("\n".join(st.session_state.scan_errors))

with st.expander("How the rules work and important limitations"):
    st.markdown("""
**Trend filter**
- Daily: close > EMA20 > EMA50 > EMA200 = bullish; inverse = bearish.
- 4H: same strict alignment is required in the same direction. If either is mixed or opposite, the scanner stops.

**1H Bollinger overextension and rejection**
- Uses a 20-period simple moving average and ±2 standard deviations by default.
- Bullish trend: a 1H low pierces the lower band, then the candle closes back above the lower band, with a large lower rejection wick and a close in the upper 40% of its range.
- Bearish trend: mirrored at the upper band.

**Liquidity priority**
1. Most recent confirmed 4H swing low/high (against the countertrend push).
2. Completed Asia, London, or New York session low/high, using New York clock sessions.
3. Double bottom/top, defined as two confirmed 1H pivots within an ATR-based tolerance.

The sweep must happen after the Bollinger rejection: price trades through the selected level and closes back on the trend side of it.

**Absorption proxy**
- Must occur after the sweep.
- Requires elevated volume versus the 20-bar average, a contained candle range, a wick rejecting the countertrend side, and a close in the trend direction.
- This is only an OHLCV proxy. Genuine order-flow absorption requires reliable bid/ask volume delta, footprint or tick-level data, which Yahoo Finance does not provide.

**Data limitations**
- Yahoo Finance hourly data can be delayed, incomplete, rate-limited or missing.
- 4H candles are approximated by resampling 1H candles and may not match exchange-native session boundaries.
- Session definitions are generic FX-style windows in New York time; adapt them for the specific instrument/exchange.
- Futures continuous symbols are not broker-grade contract data. Verify contract month, roll, tick size, point value and session calendar.
- No backtest or profitability claim is included. Paper test the exact rules and account for fees, slippage and market-specific sessions.
""")

st.caption("Educational decision-support software. No trade execution. A confirmed label means the coded checklist passed, not that a trade is safe or likely to win.")
