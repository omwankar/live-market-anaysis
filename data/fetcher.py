"""
data/fetcher.py
───────────────
Unified data-fetching interface.
• Uses Zerodha Kite API when credentials are configured.
• Falls back to mock data transparently in dev/demo mode.
• All callers import from here; no other module touches HTTP directly.
"""

import pandas as pd
from datetime import datetime, timedelta
from typing import Optional
import time

from config.settings import (
    USE_MOCK_DATA, USE_PUBLIC_CANDLES, KITE_API_KEY, KITE_ACCESS_TOKEN,
    CANDLE_INTERVAL, LOOKBACK_DAYS, DATA_REQUEST_TIMEOUT_SECS, DATA_CACHE_TTL_SECS,
    USE_NSE_BHAVCOPY_OI, NSE_BHAVCOPY_LOOKBACK_DAYS,
)
from core.models import MarketSnapshot, OptionsIntelligence
from core.logger import logger
import data.mock_data as mock
from data.nse_bhavcopy import load_options_oi_eod
from data.public_candles import get_public_candles, get_public_snapshot


# ── Optional Kite SDK ──────────────────────────────────────────────────────────
try:
    from kiteconnect import KiteConnect
    _kite_available = True
except ImportError:
    _kite_available = False
    logger.warning("kiteconnect not installed — using mock data only")


class DataFetcher:
    """
    Single entry-point for all market data.
    Instantiate once and share across modules.
    """

    def __init__(self):
        self._kite: Optional["KiteConnect"] = None
        self._use_mock = USE_MOCK_DATA
        self._use_public = False
        self._kite_user: str = ""
        self._last_error: str = ""
        self._cache: dict[tuple, tuple[float, object]] = {}

        # If user didn't explicitly enable MOCK, try Kite; if Kite missing token,
        # optionally fall back to public candles provider.
        if not self._use_mock and KITE_API_KEY and KITE_ACCESS_TOKEN and _kite_available:
            try:
                self._kite = KiteConnect(api_key=KITE_API_KEY)
                self._kite.set_access_token(KITE_ACCESS_TOKEN)
                # Best-effort request timeout (kiteconnect supports either a ctor kwarg
                # or an attribute, depending on version).
                try:
                    setattr(self._kite, "timeout", DATA_REQUEST_TIMEOUT_SECS)
                except Exception:
                    pass

                # Best-effort lightweight validation (may still fail later).
                try:
                    prof = self._kite.profile()
                    self._kite_user = str(prof.get("user_name") or prof.get("user_id") or "")
                except Exception as exc:
                    # If token is bad, fall back to mock with a clear status.
                    self._remember_error(f"Kite profile failed: {exc}")
                    self._use_mock = True
                    self._kite = None

                if not self._use_mock:
                    logger.info("Kite API connected ✓")
            except Exception as exc:
                self._remember_error(f"Kite connect failed: {exc}")
                logger.error(f"{self._last_error} — falling back to mock")
                self._use_mock = True
        elif not self._use_mock and USE_PUBLIC_CANDLES:
            self._use_public = True
            logger.info("DataFetcher running in PUBLIC candles mode (no Kite token)")
        else:
            if USE_MOCK_DATA:
                logger.info("DataFetcher running in MOCK mode (MOCK_DATA=true)")
            elif not _kite_available:
                logger.info("DataFetcher running in MOCK mode (kiteconnect not installed)")
            else:
                logger.info("DataFetcher running in MOCK mode (missing Kite credentials)")

    def _remember_error(self, msg: str) -> None:
        self._last_error = msg[:500]

    def status(self) -> dict:
        return {
            "mode": "mock" if self._use_mock else ("public" if self._use_public else "kite"),
            "kite_available": _kite_available,
            "kite_user": self._kite_user,
            "last_error": self._last_error,
            "cache_ttl_secs": DATA_CACHE_TTL_SECS,
            "timeout_secs": DATA_REQUEST_TIMEOUT_SECS,
            "nse_bhavcopy_oi": USE_NSE_BHAVCOPY_OI,
            "public_candles": USE_PUBLIC_CANDLES,
        }

    def _cache_get(self, key: tuple):
        item = self._cache.get(key)
        if not item:
            return None
        ts, val = item
        if (time.time() - ts) <= DATA_CACHE_TTL_SECS:
            return val
        self._cache.pop(key, None)
        return None

    def _cache_set(self, key: tuple, val: object):
        self._cache[key] = (time.time(), val)

    # ── Public API ─────────────────────────────────────────────────────────────

    def get_candles(self, instrument: str, days: int = LOOKBACK_DAYS) -> pd.DataFrame:
        """
        Return OHLCV DataFrame with columns:
        [timestamp, open, high, low, close, volume]
        """
        ck = ("candles", instrument, days)
        cached = self._cache_get(ck)
        if cached is not None:
            return cached  # type: ignore[return-value]

        if self._use_mock:
            df = mock.get_historical_candles(instrument, days)
            self._cache_set(ck, df)
            return df

        if self._use_public:
            df = get_public_candles(instrument, days=days)
            if df is None or df.empty:
                df = mock.get_historical_candles(instrument, days)
            self._cache_set(ck, df)
            return df

        df = self._kite_historical(instrument, days)
        self._cache_set(ck, df)
        return df

    def get_snapshot(self, instrument: str) -> MarketSnapshot:
        """Return current market quote."""
        ck = ("snapshot", instrument)
        cached = self._cache_get(ck)
        if cached is not None:
            return cached  # type: ignore[return-value]

        if self._use_mock:
            snap = mock.get_market_snapshot(instrument)
            self._cache_set(ck, snap)
            return snap

        if self._use_public:
            snap = get_public_snapshot(instrument) or mock.get_market_snapshot(instrument)
            self._cache_set(ck, snap)
            return snap

        snap = self._kite_quote(instrument)
        self._cache_set(ck, snap)
        return snap

    def get_options_chain(self, instrument: str, ltp: float, as_of: Optional[datetime] = None) -> OptionsIntelligence:
        """Return parsed options chain intelligence."""
        if self._use_mock:
            return mock.get_options_chain(instrument, ltp)
        # In PUBLIC candles mode, options OI can still come from NSE bhavcopy.
        return self._kite_options(instrument, ltp, as_of=as_of)

    # ── Kite implementations ───────────────────────────────────────────────────

    def _kite_historical(self, instrument: str, days: int) -> pd.DataFrame:
        """Fetch historical OHLCV from Kite."""
        from_dt = datetime.now() - timedelta(days=days + 5)
        to_dt   = datetime.now()

        # Kite instrument tokens (hardcoded for index instruments)
        tokens = {"NIFTY": 256265, "BANKNIFTY": 260105, "FINNIFTY": 257801}
        token  = tokens.get(instrument)
        if not token:
            logger.warning(f"Unknown instrument {instrument}, using mock")
            return mock.get_historical_candles(instrument, days)

        try:
            records = self._kite.historical_data(
                instrument_token=token,
                from_date=from_dt,
                to_date=to_dt,
                interval=CANDLE_INTERVAL,
            )
            df = pd.DataFrame(records)
            df.rename(columns={"date": "timestamp"}, inplace=True)
            logger.info(f"Kite: fetched {len(df)} candles for {instrument}")
            return df
        except Exception as exc:
            self._remember_error(f"Kite historical failed: {exc}")
            logger.error(self._last_error)
            return mock.get_historical_candles(instrument, days)

    def _kite_quote(self, instrument: str) -> MarketSnapshot:
        """Fetch live quote from Kite."""
        exchange_map = {"NIFTY": "NSE:NIFTY 50", "BANKNIFTY": "NSE:NIFTY BANK"}
        sym = exchange_map.get(instrument, f"NSE:{instrument}")
        try:
            q = self._kite.quote([sym])[sym]
            return MarketSnapshot(
                instrument=instrument,
                ltp=q["last_price"],
                open=q["ohlc"]["open"],
                high=q["ohlc"]["high"],
                low=q["ohlc"]["low"],
                prev_close=q["ohlc"]["close"],
                volume=q.get("volume", 0),
            )
        except Exception as exc:
            self._remember_error(f"Kite quote failed: {exc}")
            logger.error(self._last_error)
            return mock.get_market_snapshot(instrument)

    def _kite_options(self, instrument: str, ltp: float, as_of: Optional[datetime] = None) -> OptionsIntelligence:
        """
        Kite does not directly expose options chain OI via REST.
        In production, connect to NSE data feed or third-party options API.
        For now, prefer NSE F&O bhavcopy (EOD OI) when enabled; otherwise fall back to mock.
        """
        if USE_NSE_BHAVCOPY_OI:
            ref = as_of or datetime.now()
            # Try the last few days because bhavcopy may not exist for today yet.
            for back in range(0, max(1, NSE_BHAVCOPY_LOOKBACK_DAYS)):
                attempt = ref - timedelta(days=back)
                oi = load_options_oi_eod(instrument=instrument, ltp=ltp, as_of=attempt)
                if oi is not None:
                    return oi

            logger.warning("NSE bhavcopy OI unavailable — falling back to mock OI data")
        else:
            logger.warning("Live options chain not implemented — using mock OI data")

        return mock.get_options_chain(instrument, ltp)


# ── Singleton ──────────────────────────────────────────────────────────────────
_fetcher: Optional[DataFetcher] = None

def get_fetcher() -> DataFetcher:
    global _fetcher
    if _fetcher is None:
        _fetcher = DataFetcher()
    return _fetcher
