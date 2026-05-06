"""
config/settings.py
──────────────────
Central configuration for the F&O Trading Assistant.
All tunable parameters live here; no magic numbers in business logic.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── API credentials ────────────────────────────────────────────────────────────
ANTHROPIC_API_KEY   = os.getenv("ANTHROPIC_API_KEY", "")
KITE_API_KEY        = os.getenv("KITE_API_KEY", "")
KITE_API_SECRET     = os.getenv("KITE_API_SECRET", "")
KITE_ACCESS_TOKEN   = os.getenv("KITE_ACCESS_TOKEN", "")
TELEGRAM_BOT_TOKEN  = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID    = os.getenv("TELEGRAM_CHAT_ID", "")

# ── Feature flags ──────────────────────────────────────────────────────────────
USE_MOCK_DATA       = os.getenv("MOCK_DATA", "true").lower() == "true"
USE_PUBLIC_CANDLES  = os.getenv("USE_PUBLIC_CANDLES", "true").lower() == "true"
LLM_REQUIRED        = os.getenv("LLM_REQUIRED", "false").lower() == "true"
ANALYSIS_INTERVAL   = int(os.getenv("ANALYSIS_INTERVAL", "300"))
LOG_LEVEL           = os.getenv("LOG_LEVEL", "INFO")

# ── Instruments ────────────────────────────────────────────────────────────────
INSTRUMENTS = {
    "NIFTY":     {"symbol": "NIFTY 50",    "exchange": "NSE", "lot_size": 50},
    "BANKNIFTY": {"symbol": "NIFTY BANK",  "exchange": "NSE", "lot_size": 15},
    "FINNIFTY":  {"symbol": "NIFTY FIN SERVICE", "exchange": "NSE", "lot_size": 40},
}
DEFAULT_INSTRUMENTS = ["NIFTY", "BANKNIFTY"]

# ── Technical indicator params ─────────────────────────────────────────────────
RSI_PERIOD          = 14
MA_SHORT            = 9
MA_MEDIUM           = 21
MA_LONG             = 50
VWAP_PERIOD         = "D"       # Daily VWAP reset
BB_PERIOD           = 20
BB_STD              = 2.0
ATR_PERIOD          = 14

# ── Options chain params ───────────────────────────────────────────────────────
OI_STRIKES_RANGE    = 10        # ±10 strikes around ATM
PCR_BULLISH_THRESH  = 1.2       # PCR > 1.2 → bullish sentiment
PCR_BEARISH_THRESH  = 0.8       # PCR < 0.8 → bearish sentiment
OI_STRONG_LEVEL     = 1_500_000 # OI > this → strong support/resistance

# ── Risk management ────────────────────────────────────────────────────────────
MIN_RISK_REWARD     = 2.0       # Minimum R:R to publish a setup
ATR_SL_MULTIPLIER   = 1.5       # SL = entry ± 1.5×ATR
MAX_RISK_PCT        = 1.0       # Max 1% of capital per trade

# ── Strategy thresholds ────────────────────────────────────────────────────────
TREND_CONFIRMATION_BARS  = 3    # Bars of consecutive HH/HL or LL/LH
RSI_OVERBOUGHT           = 65
RSI_OVERSOLD             = 35
BREAKOUT_BUFFER_PCT      = 0.05 # 0.05% above/below for breakout confirmation

# ── LLM ───────────────────────────────────────────────────────────────────────
LLM_MODEL           = "claude-sonnet-4-20250514"
LLM_MAX_TOKENS      = 1024
LLM_TEMPERATURE     = 0.2       # Low temperature → factual, consistent

# ── Data fetch performance / stability ─────────────────────────────────────────
# Streamlit reruns frequently; these defaults aim to prevent network churn.
DATA_REQUEST_TIMEOUT_SECS = float(os.getenv("DATA_REQUEST_TIMEOUT_SECS", "8"))
DATA_CACHE_TTL_SECS       = int(os.getenv("DATA_CACHE_TTL_SECS", "15"))

# ── Real market data (options OI) ──────────────────────────────────────────────
# NSE intraday options-chain OI is not available via Kite REST; we can use NSE
# F&O bhavcopy for end-of-day OI snapshots.
USE_NSE_BHAVCOPY_OI = os.getenv("USE_NSE_BHAVCOPY_OI", "true").lower() == "true"
NSE_BHAVCOPY_LOOKBACK_DAYS = int(os.getenv("NSE_BHAVCOPY_LOOKBACK_DAYS", "7"))

# ── Historical data ────────────────────────────────────────────────────────────
CANDLE_INTERVAL     = "5minute"
LOOKBACK_DAYS       = 30        # Days of history for analysis
INTRADAY_CANDLES    = 78        # 5-min candles per day (9:15–15:30)
