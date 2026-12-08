# Multi-Timeframe Liquidity Reversal Scanner

This is a local Streamlit scanner implementing the requested sequence:

1. Daily trend filter.
2. 4-hour trend confirmation in the same direction.
3. 1-hour Bollinger Band overextension against that trend.
4. Hard rejection candle that closes back inside the band.
5. Liquidity sweep, prioritized:
   - Rank 1: most recent confirmed 4H swing low/high.
   - Rank 2: completed Asia/London/New York session low/high.
   - Rank 3: double bottom/top.
6. Post-sweep absorption proxy in the direction of the daily/4H trend.

It scans stocks/ETFs, Yahoo Finance futures symbols, FX pairs and crypto examples. You can add tickers manually.

## Run on Mac

1. Install Python 3.10+.
2. Unzip this folder and open Terminal inside `swing_trading_ai`.
3. Run:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local address shown in Terminal (normally http://localhost:8501).

## Rule details

- Trend: strict EMA alignment: close > EMA20 > EMA50 > EMA200 for bullish; inverse for bearish. Daily and 4H must agree.
- Bollinger: 20-period SMA ± 2 standard deviations by default. The 1H candle must pierce the band against the trend, close back inside it, have a rejection wick at least 1.4 times the candle body, and close in the trend-side portion of its range.
- Liquidity: the scanner builds levels as they existed at the rejection time, then searches subsequent 1H candles for a sweep and close back through the level.
- Absorption: after the sweep, looks for volume at least 1.2 times the 20-bar average, a contained range, a rejection wick, and a directional close.

## Important limitations

- This is a **rule-based scanner**, not a trained AI model and not a proven profitable strategy.
- "Absorption" from OHLCV is only a proxy. True order-flow absorption requires bid/ask delta, footprint or tick-level data.
- Yahoo Finance data may be delayed, incomplete, rate-limited, or unavailable. It does not provide reliable order-flow data.
- The 4H timeframe is resampled from 1H bars; it may not match native exchange 4H candles or exchange session boundaries.
- Session windows are generic FX-style windows in New York time. They should be adapted to the instrument and exchange.
- Futures continuous symbols are not broker-grade contract data; handle contract rolls, tick size, point value and exchange calendars separately.
- It does not place orders. A "confirmed" setup means the programmed conditions passed, not that a trade is likely to win.
- Backtest and paper trade with realistic fees/slippage before considering live use.

## Files

- `app.py`: Streamlit dashboard.
- `scanner_engine.py`: isolated, testable signal rules.
- `requirements.txt`: Python dependencies.
