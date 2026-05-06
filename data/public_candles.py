"""
data/public_candles.py
──────────────────────
Public (no-login) fallback for price candles/snapshot when Kite access token
is not available.

Uses Yahoo Finance via yfinance (best-effort; may have delays).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

import pandas as pd

from core.models import MarketSnapshot
from core.logger import logger


_YF_SYMBOLS = {
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    # FINNIFTY isn't reliably available on Yahoo; leave unmapped by default.
}


def _fetch_yf(symbol: str, period: str, interval: str) -> pd.DataFrame:
    import yfinance as yf
    df = yf.download(
        tickers=symbol,
        period=period,
        interval=interval,
        progress=False,
        auto_adjust=False,
        threads=False,
    )
    if df is None or df.empty:
        return pd.DataFrame()

    # yfinance may return MultiIndex columns even for a single ticker.
    # Example: ('Close', '^NSEI') which would make df['Close'] a Series-like slice.
    try:
        if isinstance(df.columns, pd.MultiIndex):
            # If a single ticker, keep the OHLCV level.
            df.columns = df.columns.get_level_values(0)
    except Exception:
        pass

    # yfinance uses index as datetime
    df = df.reset_index()

    # Normalize columns
    rename = {
        "Datetime": "timestamp",
        "Date": "timestamp",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Volume": "volume",
    }
    df.rename(columns={k: v for k, v in rename.items() if k in df.columns}, inplace=True)

    # Remove any accidental duplicate columns (can happen after flattening/renaming).
    df = df.loc[:, ~df.columns.duplicated()].copy()

    # Keep required columns
    keep = [c for c in ["timestamp", "open", "high", "low", "close", "volume"] if c in df.columns]
    return df[keep].copy()


def get_public_candles(instrument: str, days: int) -> pd.DataFrame:
    sym = _YF_SYMBOLS.get(instrument)
    if not sym:
        return pd.DataFrame()

    # Yahoo limits intraday history; use a safe period.
    period = f"{max(5, min(60, days))}d"
    df = _fetch_yf(sym, period=period, interval="5m")
    if df.empty:
        # Fallback to 15m
        df = _fetch_yf(sym, period=period, interval="15m")
    return df


def get_public_snapshot(instrument: str) -> Optional[MarketSnapshot]:
    df = get_public_candles(instrument, days=5)
    if df.empty:
        return None
    last = df.iloc[-1]
    close_val = last.get("close")
    # Guard against duplicated columns returning a Series.
    if isinstance(close_val, pd.Series):
        close_val = close_val.iloc[0]
    ltp = float(close_val)
    o = float(last.get("open", ltp))
    h = float(last.get("high", ltp))
    l = float(last.get("low", ltp))
    v = float(last.get("volume", 0))
    ts = last.get("timestamp")
    if isinstance(ts, pd.Timestamp):
        ts = ts.to_pydatetime()
    if not isinstance(ts, datetime):
        ts = datetime.now()
    return MarketSnapshot(
        instrument=instrument,
        ltp=ltp,
        open=o,
        high=h,
        low=l,
        prev_close=o,
        volume=v,
        timestamp=ts,
    )

