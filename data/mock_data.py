"""
data/mock_data.py
─────────────────
Generates realistic mock data for NIFTY / BANKNIFTY when live API keys
are not configured.  Prices follow a random-walk with drift, OI data
is seeded to produce consistent-looking outputs.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Any

from core.models import OHLCV, MarketSnapshot, StrikeData, OptionsIntelligence
from core.logger import logger


# ── Seed prices (approx current levels) ───────────────────────────────────────
_BASE_PRICES = {
    "NIFTY":     24_000,
    "BANKNIFTY":  52_000,
    "FINNIFTY":   23_000,
}


def _random_walk(base: float, n: int, vol: float = 0.0008) -> np.ndarray:
    """Generate a price series via geometric random walk."""
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0002, vol, n)   # slight upward drift
    prices = base * np.cumprod(1 + returns)
    return prices


def get_historical_candles(instrument: str, days: int = 30) -> pd.DataFrame:
    """
    Return a DataFrame of 5-min OHLCV candles for the last `days` trading days.
    Columns: timestamp, open, high, low, close, volume
    """
    logger.debug(f"[Mock] Generating {days}d candles for {instrument}")
    base   = _BASE_PRICES.get(instrument, 20_000)
    n_bars = days * 75    # 75 five-min bars per trading day

    closes = _random_walk(base, n_bars)
    highs  = closes * (1 + np.abs(np.random.normal(0, 0.001, n_bars)))
    lows   = closes * (1 - np.abs(np.random.normal(0, 0.001, n_bars)))
    opens  = np.roll(closes, 1); opens[0] = base
    vols   = np.random.randint(50_000, 500_000, n_bars).astype(float)

    # Build timestamps: last `days` trading sessions, 9:15 → ~15:30 (75 bars)
    # Ensure charts look "current" and realistic.
    now = datetime.now().replace(second=0, microsecond=0)

    # Pick the most recent business day as the last session date.
    last_session_day = pd.Timestamp(now).normalize()
    if last_session_day.weekday() >= 5:
        # If weekend, roll back to Friday.
        last_session_day = last_session_day - pd.tseries.offsets.BDay(1)

    session_days = pd.bdate_range(end=last_session_day, periods=days, freq="C")
    intraday_times: list[pd.Timestamp] = []
    for d in session_days:
        session_start = pd.Timestamp(d.date()) + pd.Timedelta(hours=9, minutes=15)
        intraday_times.extend([session_start + pd.Timedelta(minutes=5 * i) for i in range(75)])

    times = pd.DatetimeIndex(intraday_times[:n_bars])

    df = pd.DataFrame({
        "timestamp": times,
        "open":      opens,
        "high":      highs,
        "low":       lows,
        "close":     closes,
        "volume":    vols,
    })
    return df.reset_index(drop=True)


def get_market_snapshot(instrument: str) -> MarketSnapshot:
    """Return the current simulated market quote."""
    base  = _BASE_PRICES.get(instrument, 20_000)
    noise = np.random.uniform(-0.005, 0.005)
    ltp   = round(base * (1 + noise), 2)
    logger.debug(f"[Mock] Snapshot {instrument} LTP={ltp}")
    return MarketSnapshot(
        instrument=instrument,
        ltp=ltp,
        open=round(base * (1 + np.random.uniform(-0.002, 0.002)), 2),
        high=round(ltp  * (1 + np.random.uniform(0.001, 0.006)), 2),
        low=round(ltp   * (1 - np.random.uniform(0.001, 0.006)), 2),
        prev_close=base,
        volume=int(np.random.uniform(80_000, 400_000)),
        timestamp=datetime.now(),
    )


def get_options_chain(instrument: str, ltp: float) -> Dict[str, Any]:
    """
    Return a mock options chain centred on the ATM strike.
    Shape mirrors the NSE options chain JSON format.
    """
    logger.debug(f"[Mock] Options chain {instrument} ATM≈{ltp:.0f}")

    step = 100 if instrument == "NIFTY" else 100
    atm  = round(ltp / step) * step
    strikes = [atm + step * i for i in range(-10, 11)]

    rng = np.random.default_rng(99)
    rows = []
    for k in strikes:
        # Create a realistic OI shape:
        # - Call OI wall slightly ABOVE ATM (resistance)
        # - Put OI wall slightly BELOW ATM (support)
        dist = (k - atm) / step  # strike distance in steps
        sigma = 3.0
        call_peak = 2.0
        put_peak = -2.0

        call_base = 2_200_000 * np.exp(-((dist - call_peak) ** 2) / (2 * sigma**2))
        put_base  = 2_200_000 * np.exp(-((dist - put_peak)  ** 2) / (2 * sigma**2))

        call_oi = int(max(120_000, rng.normal(call_base + 250_000, 180_000)))
        put_oi  = int(max(120_000, rng.normal(put_base  + 250_000, 180_000)))

        moneyness = (k - atm) / atm
        rows.append(StrikeData(
            strike=float(k),
            call_oi=call_oi,
            put_oi=put_oi,
            call_iv=round(max(10, 14 + moneyness * 30 + rng.normal(0, 1)), 2),
            put_iv=round(max(10, 14 - moneyness  * 20 + rng.normal(0, 1)), 2),
            call_ltp=round(max(1, (atm - k + 200) * 0.5 + rng.normal(0, 5)), 2),
            put_ltp=round(max(1,  (k - atm + 200) * 0.5 + rng.normal(0, 5)), 2),
            call_volume=int(rng.uniform(10_000, 500_000)),
            put_volume=int(rng.uniform(10_000, 500_000)),
        ))

    total_call_oi = sum(r.call_oi for r in rows)
    total_put_oi  = sum(r.put_oi  for r in rows)
    pcr = round(total_put_oi / total_call_oi, 3)

    call_wall = max(rows, key=lambda r: r.call_oi).strike
    put_wall  = max(rows, key=lambda r: r.put_oi ).strike

    # Max pain = strike where combined OI loss is minimised
    max_pain = atm   # simplified

    expiry = (datetime.now() + timedelta(days=7)).strftime("%d-%b-%Y")

    return OptionsIntelligence(
        instrument=instrument,
        expiry=expiry,
        atm_strike=float(atm),
        pcr=pcr,
        max_pain=max_pain,
        call_oi_wall=call_wall,
        put_oi_wall=put_wall,
        total_call_oi=total_call_oi,
        total_put_oi=total_put_oi,
        strikes=rows,
    )
