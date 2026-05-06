"""
analysis/indicators.py
──────────────────────
Pure NumPy/Pandas implementations of all technical indicators.
No TA-Lib dependency (avoids binary install headaches on cloud).
Each function takes a DataFrame and returns a value or Series.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional
from datetime import datetime

from config.settings import (
    RSI_PERIOD, MA_SHORT, MA_MEDIUM, MA_LONG,
    ATR_PERIOD, BB_PERIOD, BB_STD,
)
from core.models import IndicatorBundle, Trend
from core.logger import logger


# ── Individual indicator functions ─────────────────────────────────────────────

def calc_rsi(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """Wilder's RSI."""
    delta = close.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
    rs  = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calc_ema(close: pd.Series, period: int) -> pd.Series:
    """Exponential Moving Average."""
    return close.ewm(span=period, adjust=False).mean()


def calc_sma(close: pd.Series, period: int) -> pd.Series:
    """Simple Moving Average."""
    return close.rolling(window=period).mean()


def calc_atr(df: pd.DataFrame, period: int = ATR_PERIOD) -> pd.Series:
    """Average True Range."""
    hl  = df["high"] - df["low"]
    hpc = (df["high"] - df["close"].shift()).abs()
    lpc = (df["low"]  - df["close"].shift()).abs()
    tr  = pd.concat([hl, hpc, lpc], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, adjust=False).mean()


def calc_vwap(df: pd.DataFrame) -> pd.Series:
    """
    Intraday VWAP — resets each calendar day.
    Typical price = (H+L+C)/3
    """
    tp = (df["high"] + df["low"] + df["close"]) / 3
    df = df.copy()
    df["_tp"] = tp
    df["_tpv"] = tp * df["volume"]

    # Group by date to reset daily
    dates = df["timestamp"].dt.date
    vwap  = pd.Series(index=df.index, dtype=float)
    for date, grp in df.groupby(dates):
        cum_tpv = grp["_tpv"].cumsum()
        cum_vol = grp["volume"].cumsum()
        vwap.loc[grp.index] = cum_tpv / cum_vol.replace(0, np.nan)
    return vwap


def calc_bollinger_bands(
    close: pd.Series, period: int = BB_PERIOD, n_std: float = BB_STD
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Returns (upper, middle, lower) Bollinger Bands."""
    mid   = close.rolling(period).mean()
    std   = close.rolling(period).std()
    upper = mid + n_std * std
    lower = mid - n_std * std
    return upper, mid, lower


def detect_trend(close: pd.Series, window: int = 20) -> Trend:
    """
    Simple swing-high / swing-low trend detection.
    Uses last `window` bars to identify HH-HL (uptrend) or LL-LH (downtrend).
    """
    if len(close) < window:
        return Trend.SIDEWAYS

    segment = close.tail(window)
    first_half = segment.iloc[: window // 2]
    second_half = segment.iloc[window // 2 :]

    slope = (second_half.mean() - first_half.mean()) / first_half.mean()

    if slope > 0.003:
        return Trend.UPTREND
    elif slope < -0.003:
        return Trend.DOWNTREND
    return Trend.SIDEWAYS


def find_support_resistance(
    df: pd.DataFrame, window: int = 5, n_levels: int = 3
) -> Tuple[float, float]:
    """
    Identifies nearest support and resistance using pivot points.
    Returns (support, resistance) closest to current price.
    """
    highs = df["high"].rolling(window * 2 + 1, center=True).max()
    lows  = df["low"].rolling(window * 2 + 1, center=True).min()

    # Local maxima = resistance candidates
    res_candidates = df["high"][df["high"] == highs].dropna().values
    sup_candidates = df["low"][df["low"]  == lows ].dropna().values

    current = df["close"].iloc[-1]

    resistances = sorted([r for r in res_candidates if r > current])
    supports    = sorted([s for s in sup_candidates if s < current], reverse=True)

    resistance = resistances[0]  if resistances else current * 1.01
    support    = supports[0]     if supports    else current * 0.99

    return round(support, 0), round(resistance, 0)


def get_prev_day_levels(df: pd.DataFrame) -> Tuple[float, float]:
    """Return (previous_day_high, previous_day_low)."""
    df = df.copy()
    df["date"] = df["timestamp"].dt.date
    today = df["date"].max()
    prev_data = df[df["date"] < today]
    if prev_data.empty:
        last = df.tail(75)   # fallback: last ~75 bars
        return last["high"].max(), last["low"].min()
    prev_day = prev_data[prev_data["date"] == prev_data["date"].max()]
    return prev_day["high"].max(), prev_day["low"].min()


def _detect_candle_pattern(df: pd.DataFrame) -> str | None:
    """
    Very small, pragmatic candlestick pattern detector based on the last 2 candles.
    Returns a short label or None.
    """
    if len(df) < 2:
        return None

    a = df.iloc[-2]
    b = df.iloc[-1]

    a_body = abs(a["close"] - a["open"])
    b_body = abs(b["close"] - b["open"])
    a_dir = "up" if a["close"] > a["open"] else "down"
    b_dir = "up" if b["close"] > b["open"] else "down"

    # Doji-ish
    b_range = max(1e-9, (b["high"] - b["low"]))
    if b_body / b_range < 0.15:
        return "Doji"

    # Engulfing (body)
    a_low_body = min(a["open"], a["close"])
    a_high_body = max(a["open"], a["close"])
    b_low_body = min(b["open"], b["close"])
    b_high_body = max(b["open"], b["close"])

    if a_dir == "down" and b_dir == "up" and (b_low_body <= a_low_body) and (b_high_body >= a_high_body):
        return "Bullish Engulfing"
    if a_dir == "up" and b_dir == "down" and (b_low_body <= a_low_body) and (b_high_body >= a_high_body):
        return "Bearish Engulfing"

    # Pin bar (long wick)
    upper_wick = b["high"] - max(b["open"], b["close"])
    lower_wick = min(b["open"], b["close"]) - b["low"]
    if lower_wick / b_range > 0.55 and b_dir == "up":
        return "Bullish Pin Bar"
    if upper_wick / b_range > 0.55 and b_dir == "down":
        return "Bearish Pin Bar"

    return None


def _adl_slope(df: pd.DataFrame, window: int = 20) -> float | None:
    """
    Accumulation/Distribution Line (ADL) slope over last `window` bars.
    Proxy for "institutional flow" from price+volume only.
    """
    if len(df) < max(5, window):
        return None

    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    vol = df["volume"].astype(float)

    rng = (high - low).replace(0, np.nan)
    mfm = ((close - low) - (high - close)) / rng  # Money Flow Multiplier
    mfv = (mfm.fillna(0) * vol)                   # Money Flow Volume
    adl = mfv.cumsum()

    seg = adl.tail(window)
    x = np.arange(len(seg), dtype=float)
    # simple least-squares slope (no sklearn)
    x = x - x.mean()
    y = seg.values - seg.values.mean()
    denom = (x * x).sum()
    if denom <= 0:
        return None
    slope = float((x * y).sum() / denom)
    return slope


# ── Main bundle builder ────────────────────────────────────────────────────────

def compute_indicators(df: pd.DataFrame, instrument: str) -> IndicatorBundle:
    """
    Master function: ingests raw OHLCV DataFrame, returns a fully
    populated IndicatorBundle ready for the strategy engine.
    """
    logger.debug(f"Computing indicators for {instrument} ({len(df)} bars)")

    close  = df["close"]
    latest = close.iloc[-1]

    rsi      = calc_rsi(close)
    ma9      = calc_ema(close, MA_SHORT)
    ma21     = calc_ema(close, MA_MEDIUM)
    ma50     = calc_sma(close, MA_LONG)
    atr      = calc_atr(df)
    bb_upper, _, bb_lower = calc_bollinger_bands(close)
    vwap     = calc_vwap(df)
    trend    = detect_trend(close)
    sup, res = find_support_resistance(df)
    pdh, pdl = get_prev_day_levels(df)
    candle_pattern = _detect_candle_pattern(df)

    last_volume = float(df["volume"].iloc[-1]) if "volume" in df.columns else None
    vol_sma20 = float(df["volume"].rolling(20).mean().iloc[-1]) if "volume" in df.columns and len(df) >= 20 else None
    volume_ratio = (last_volume / vol_sma20) if (last_volume is not None and vol_sma20 not in (None, 0)) else None
    volume_spike = bool(volume_ratio and volume_ratio >= 1.8)

    adl_slope = _adl_slope(df, window=20)

    bundle = IndicatorBundle(
        instrument  = instrument,
        timestamp   = datetime.now(),
        ma9         = round(ma9.iloc[-1],  2),
        ma21        = round(ma21.iloc[-1], 2),
        ma50        = round(ma50.iloc[-1], 2) if not pd.isna(ma50.iloc[-1]) else None,
        rsi         = round(rsi.iloc[-1],  2),
        atr         = round(atr.iloc[-1],  2),
        bb_upper    = round(bb_upper.iloc[-1], 2),
        bb_lower    = round(bb_lower.iloc[-1], 2),
        vwap        = round(vwap.iloc[-1],     2),
        trend       = trend,
        support     = sup,
        resistance  = res,
        prev_day_high = round(pdh, 2),
        prev_day_low  = round(pdl, 2),
        last_volume=round(last_volume, 2) if last_volume is not None else None,
        vol_sma20=round(vol_sma20, 2) if vol_sma20 is not None else None,
        volume_ratio=round(volume_ratio, 2) if volume_ratio is not None else None,
        volume_spike=volume_spike if volume_ratio is not None else None,
        candle_pattern=candle_pattern,
        adl_slope=round(adl_slope, 2) if adl_slope is not None else None,
    )

    logger.info(
        f"{instrument} | RSI={bundle.rsi} | Trend={bundle.trend.value} "
        f"| VWAP={bundle.vwap} | ATR={bundle.atr}"
    )
    return bundle
