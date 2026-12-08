from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Any, List, Tuple
import numpy as np
import pandas as pd


REQUIRED = ["Open", "High", "Low", "Close", "Volume"]


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    x = df.copy()
    if isinstance(x.columns, pd.MultiIndex):
        x.columns = x.columns.get_level_values(0)
    x.columns = [str(c).title() for c in x.columns]
    if not all(c in x.columns for c in REQUIRED):
        return pd.DataFrame()
    x = x[REQUIRED].copy()
    x = x[~x.index.duplicated(keep="last")].sort_index()
    for c in REQUIRED:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    return x.dropna(subset=["Open", "High", "Low", "Close"])


def add_indicators(df: pd.DataFrame, bb_period: int = 20, bb_std: float = 2.0) -> pd.DataFrame:
    x = clean_ohlcv(df)
    if x.empty:
        return x
    x["EMA20"] = x["Close"].ewm(span=20, adjust=False).mean()
    x["EMA50"] = x["Close"].ewm(span=50, adjust=False).mean()
    x["EMA200"] = x["Close"].ewm(span=200, adjust=False).mean()
    mid = x["Close"].rolling(bb_period).mean()
    sd = x["Close"].rolling(bb_period).std(ddof=0)
    x["BB_Mid"] = mid
    x["BB_Upper"] = mid + bb_std * sd
    x["BB_Lower"] = mid - bb_std * sd
    x["BB_Width"] = (x["BB_Upper"] - x["BB_Lower"]) / mid.replace(0, np.nan)
    prev_close = x["Close"].shift(1)
    tr = pd.concat([
        x["High"] - x["Low"],
        (x["High"] - prev_close).abs(),
        (x["Low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    x["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()
    x["VolAvg20"] = x["Volume"].rolling(20).mean()
    x["VolumeRatio"] = x["Volume"] / x["VolAvg20"].replace(0, np.nan)
    return x


def timeframe_bias(df: pd.DataFrame) -> str:
    if len(df) < 205:
        return "Insufficient history"
    r = df.iloc[-1]
    if r["Close"] > r["EMA20"] > r["EMA50"] > r["EMA200"]:
        return "Bullish"
    if r["Close"] < r["EMA20"] < r["EMA50"] < r["EMA200"]:
        return "Bearish"
    return "Mixed"


def confirmed_pivots(df: pd.DataFrame, left: int = 3, right: int = 3) -> Tuple[List[Tuple[pd.Timestamp, float]], List[Tuple[pd.Timestamp, float]]]:
    highs, lows = [], []
    if len(df) < left + right + 3:
        return highs, lows
    h = df["High"].to_numpy(dtype=float)
    l = df["Low"].to_numpy(dtype=float)
    idx = df.index
    for i in range(left, len(df) - right):
        if h[i] >= np.max(h[i-left:i+right+1]) and np.sum(h[i] == h[i-left:i+right+1]) == 1:
            highs.append((idx[i], float(h[i])))
        if l[i] <= np.min(l[i-left:i+right+1]) and np.sum(l[i] == l[i-left:i+right+1]) == 1:
            lows.append((idx[i], float(l[i])))
    return highs, lows


def _ny_index(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    if x.index.tz is None:
        x.index = x.index.tz_localize("UTC")
    return x.tz_convert("America/New_York")


def previous_session_levels(hourly: pd.DataFrame, before_ts: pd.Timestamp, side: str, limit: int = 12) -> List[Dict[str, Any]]:
    """
    Uses completed FX-style sessions in New York time:
    Asia 19:00-03:00, London 03:00-08:00, New York 08:00-17:00.
    Session levels are only taken from sessions that ended before the rejection candle.
    """
    try:
        x = _ny_index(hourly)
        ts = before_ts
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        ts = ts.tz_convert("America/New_York")
    except Exception:
        return []

    records = []
    for stamp, row in x.iterrows():
        hour = stamp.hour
        if hour >= 19 or hour < 3:
            name = "Asia"
            end = stamp.normalize() + pd.Timedelta(days=1) + pd.Timedelta(hours=3)
            session_day = (stamp + pd.Timedelta(days=1)).date() if hour >= 19 else stamp.date()
        elif 3 <= hour < 8:
            name = "London"
            end = stamp.normalize() + pd.Timedelta(hours=8)
            session_day = stamp.date()
        elif 8 <= hour < 17:
            name = "New York"
            end = stamp.normalize() + pd.Timedelta(hours=17)
            session_day = stamp.date()
        else:
            continue
        records.append({
            "session": name, "session_day": session_day, "end": end,
            "high": float(row["High"]), "low": float(row["Low"])
        })
    if not records:
        return []
    r = pd.DataFrame(records)
    grouped = r.groupby(["session", "session_day", "end"], as_index=False).agg(
        high=("high", "max"), low=("low", "min")
    )
    grouped = grouped[grouped["end"] < ts].sort_values("end", ascending=False).head(limit)
    out = []
    for _, row in grouped.iterrows():
        level = row["low"] if side == "Bullish" else row["high"]
        out.append({
            "rank": 2, "type": f'{row["session"]} session {"low" if side == "Bullish" else "high"}',
            "level": float(level), "timestamp": str(row["end"])
        })
    return out


def double_peak_levels(df: pd.DataFrame, side: str, atr: float, tolerance_atr: float = 0.20) -> List[Dict[str, Any]]:
    highs, lows = confirmed_pivots(df, 2, 2)
    pivots = lows if side == "Bullish" else highs
    if len(pivots) < 2:
        return []
    tol = max(atr * tolerance_atr, abs(pivots[-1][1]) * 0.0005)
    candidates = []
    # Compare recent pivot pairs; require at least 4 bars of separation.
    index_pos = {t: i for i, t in enumerate(df.index)}
    for i in range(max(0, len(pivots)-12), len(pivots)):
        for j in range(i+1, len(pivots)):
            t1, p1 = pivots[i]
            t2, p2 = pivots[j]
            if abs(index_pos[t2] - index_pos[t1]) < 4 or abs(p2-p1) > tol:
                continue
            candidates.append((t2, (p1+p2)/2))
    if not candidates:
        return []
    t, level = candidates[-1]
    return [{
        "rank": 3, "type": "Double bottom" if side == "Bullish" else "Double top",
        "level": float(level), "timestamp": str(t)
    }]


def build_liquidity_levels(four: pd.DataFrame, hourly_before_rejection: pd.DataFrame, side: str, atr: float) -> List[Dict[str, Any]]:
    levels: List[Dict[str, Any]] = []
    ph, pl = confirmed_pivots(four, 3, 3)
    pivots = pl if side == "Bullish" else ph
    if pivots:
        t, p = pivots[-1]
        levels.append({
            "rank": 1,
            "type": "Previous 4H swing low" if side == "Bullish" else "Previous 4H swing high",
            "level": float(p), "timestamp": str(t)
        })
    levels.extend(previous_session_levels(hourly_before_rejection, hourly_before_rejection.index[-1], side))
    levels.extend(double_peak_levels(hourly_before_rejection, side, atr))
    return sorted(levels, key=lambda z: z["rank"])


def find_bb_rejection(one: pd.DataFrame, trend: str, lookback: int = 30,
                      wick_body_multiple: float = 1.4) -> Optional[Dict[str, Any]]:
    """
    Bull trend: downside extension pierces lower BB, then closes back above
    the lower band and above the pierced band's value. Bear trend is mirrored.
    A prominent rejection wick is required.
    """
    start = max(20, len(one) - lookback)
    for i in range(len(one)-1, start-1, -1):
        r = one.iloc[i]
        if not np.isfinite(r["BB_Lower"]) or not np.isfinite(r["BB_Upper"]):
            continue
        o, h, l, c = map(float, [r["Open"], r["High"], r["Low"], r["Close"]])
        body = max(abs(c-o), max((h-l)*0.05, 1e-9))
        rng = max(h-l, 1e-9)
        lower_wick = min(o, c) - l
        upper_wick = h - max(o, c)
        if trend == "Bullish":
            # Initial extension is the low below the lower band.
            if l < float(r["BB_Lower"]) and c > float(r["BB_Lower"]) and c > l:
                if lower_wick >= wick_body_multiple * body and (c-l)/rng >= 0.60:
                    return {"position": i, "timestamp": one.index[i], "side": trend,
                            "band": float(r["BB_Lower"]), "extreme": l,
                            "close": c, "description": "1H lower-band downside extension rejected; candle closed back above the pierced band"}
        elif trend == "Bearish":
            if h > float(r["BB_Upper"]) and c < float(r["BB_Upper"]) and c < h:
                if upper_wick >= wick_body_multiple * body and (h-c)/rng >= 0.60:
                    return {"position": i, "timestamp": one.index[i], "side": trend,
                            "band": float(r["BB_Upper"]), "extreme": h,
                            "close": c, "description": "1H upper-band upside extension rejected; candle closed back below the pierced band"}
    return None


def find_liquidity_sweep(one: pd.DataFrame, levels: List[Dict[str, Any]], rejection_pos: int,
                         side: str, max_bars: int = 16) -> Optional[Dict[str, Any]]:
    start = rejection_pos + 1
    end = min(len(one), start + max_bars)
    if start >= end:
        return None
    # Rank 1 is checked first, then session levels, then double tops/bottoms.
    for level in levels:
        p = float(level["level"])
        for i in range(start, end):
            r = one.iloc[i]
            if side == "Bullish" and float(r["Low"]) < p and float(r["Close"]) > p:
                return {"position": i, "timestamp": one.index[i], "level": p,
                        "level_type": level["type"], "rank": level["rank"],
                        "extreme": float(r["Low"]), "description": f'Bullish liquidity sweep of {level["type"]}'}
            if side == "Bearish" and float(r["High"]) > p and float(r["Close"]) < p:
                return {"position": i, "timestamp": one.index[i], "level": p,
                        "level_type": level["type"], "rank": level["rank"],
                        "extreme": float(r["High"]), "description": f'Bearish liquidity sweep of {level["type"]}'}
    return None


def find_absorption(one: pd.DataFrame, sweep_pos: int, side: str, max_bars: int = 8,
                    min_volume_ratio: float = 1.20) -> Optional[Dict[str, Any]]:
    """
    OHLCV absorption proxy, not true order-flow absorption:
    elevated relative volume + relatively contained range + rejection wick
    + close in the trend-side portion of the candle.
    """
    start = sweep_pos + 1
    end = min(len(one), start + max_bars)
    for i in range(start, end):
        r = one.iloc[i]
        atr = float(r["ATR"]) if np.isfinite(r["ATR"]) else np.nan
        vr = float(r["VolumeRatio"]) if np.isfinite(r["VolumeRatio"]) else np.nan
        if not np.isfinite(atr) or atr <= 0 or not np.isfinite(vr):
            continue
        o, h, l, c = map(float, [r["Open"], r["High"], r["Low"], r["Close"]])
        rng = max(h-l, 1e-9)
        body = max(abs(c-o), rng*0.05)
        lower_wick = min(o, c)-l
        upper_wick = h-max(o, c)
        contained = rng <= 1.5 * atr
        if side == "Bullish":
            directional_close = c > o and (c-l)/rng >= 0.68
            wick = lower_wick >= 0.65 * body
        else:
            directional_close = c < o and (h-c)/rng >= 0.68
            wick = upper_wick >= 0.65 * body
        if vr >= min_volume_ratio and contained and directional_close and wick:
            return {"position": i, "timestamp": one.index[i], "close": c,
                    "volume_ratio": vr, "atr": atr, "description":
                    f'{side} absorption proxy: {vr:.2f}x average volume, contained range and directional close'}
    return None


def analyze_symbol(symbol: str, daily_raw: pd.DataFrame, hourly_raw: pd.DataFrame,
                   max_sweep_bars: int = 16, max_absorption_bars: int = 8,
                   min_volume_ratio: float = 1.20) -> Dict[str, Any]:
    daily = add_indicators(daily_raw)
    hourly = add_indicators(hourly_raw)
    if len(daily) < 205:
        return {"symbol": symbol, "status": "Insufficient daily history", "score": 0}
    if len(hourly) < 240:
        return {"symbol": symbol, "status": "Insufficient 1H history", "score": 0}

    # Resample the hourly feed to 4H. This is approximate; vendor-native 4H bars are preferred.
    four_raw = hourly_raw.resample("4h", origin="start_day").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
    }).dropna(subset=["Open", "High", "Low", "Close"])
    four = add_indicators(four_raw)
    if len(four) < 205:
        return {"symbol": symbol, "status": "Insufficient 4H history", "score": 0}

    # Ignore a potentially still-forming final bar where possible.
    now = pd.Timestamp.now(tz="UTC")
    for frame_name, frame in [("daily", daily), ("four", four), ("hourly", hourly)]:
        if frame.index.tz is not None and len(frame):
            age = now - frame.index[-1].tz_convert("UTC")
            limit = {"daily": pd.Timedelta(hours=20), "four": pd.Timedelta(hours=4), "hourly": pd.Timedelta(hours=1)}[frame_name]
            if age < limit:
                if frame_name == "daily": daily = frame.iloc[:-1]
                elif frame_name == "four": four = frame.iloc[:-1]
                else: hourly = frame.iloc[:-1]

    d_bias = timeframe_bias(daily)
    h4_bias = timeframe_bias(four)
    if d_bias not in ("Bullish", "Bearish") or h4_bias != d_bias:
        return {
            "symbol": symbol, "status": "No setup — daily and 4H trends not aligned",
            "daily_bias": d_bias, "four_hour_bias": h4_bias, "score": 0
        }
    trend = d_bias
    rejection = find_bb_rejection(hourly, trend)
    if rejection is None:
        return {
            "symbol": symbol, "status": f"No setup — no 1H Bollinger rejection against {trend.lower()} trend",
            "daily_bias": d_bias, "four_hour_bias": h4_bias, "score": 0
        }

    # Liquidity levels are frozen as they existed at the rejection timestamp.
    rejection_pos = int(rejection["position"])
    history_before = hourly.iloc[:rejection_pos+1]
    four_before = four[four.index <= rejection["timestamp"]]
    if len(four_before) < 20:
        return {"symbol": symbol, "status": "No setup — insufficient 4H levels", "score": 0}
    atr = float(hourly.iloc[rejection_pos]["ATR"])
    levels = build_liquidity_levels(four_before, history_before, trend, atr)
    sweep = find_liquidity_sweep(hourly, levels, rejection_pos, trend, max_sweep_bars)
    if sweep is None:
        return {
            "symbol": symbol, "status": "Waiting — Bollinger rejection found, liquidity sweep not confirmed",
            "daily_bias": d_bias, "four_hour_bias": h4_bias,
            "rejection_time": str(rejection["timestamp"]), "rejection": rejection["description"],
            "liquidity_levels": levels, "score": 1
        }
    absorption = find_absorption(hourly, int(sweep["position"]), trend,
                                 max_absorption_bars, min_volume_ratio)
    if absorption is None:
        return {
            "symbol": symbol, "status": "Waiting — sweep found, absorption not confirmed",
            "daily_bias": d_bias, "four_hour_bias": h4_bias,
            "rejection_time": str(rejection["timestamp"]), "rejection": rejection["description"],
            "sweep_time": str(sweep["timestamp"]), "sweep": sweep["description"],
            "liquidity_levels": levels, "score": 2
        }

    entry = float(absorption["close"])
    stop = float(sweep["extreme"])
    risk = abs(entry-stop)
    if risk <= 0:
        return {"symbol": symbol, "status": "No setup — invalid risk distance", "score": 0}
    if trend == "Bullish":
        target = entry + 2.0*risk
    else:
        target = entry - 2.0*risk
    rank_points = {1: 3, 2: 2, 3: 1}.get(int(sweep["rank"]), 0)
    score = 5 + rank_points  # 6-8: checklist strength, not probability.
    return {
        "symbol": symbol, "status": f"CONFIRMED {trend.upper()} WATCHLIST SETUP",
        "daily_bias": d_bias, "four_hour_bias": h4_bias,
        "rejection_time": str(rejection["timestamp"]), "rejection": rejection["description"],
        "sweep_time": str(sweep["timestamp"]), "sweep": sweep["description"],
        "liquidity_rank": int(sweep["rank"]), "liquidity_type": sweep["level_type"],
        "liquidity_level": float(sweep["level"]),
        "absorption_time": str(absorption["timestamp"]), "absorption": absorption["description"],
        "entry_reference": entry, "stop_reference": stop, "target_2R": target,
        "risk_distance": risk, "score": score,
        "last_price": float(hourly.iloc[-1]["Close"]),
        "last_1h_bar": str(hourly.index[-1]),
        "levels_considered": levels
    }
