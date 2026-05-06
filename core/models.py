"""
core/models.py
──────────────
Typed dataclasses representing every major data structure in the system.
Using dataclasses + type hints makes the codebase self-documenting and
eliminates silent dict-key bugs.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List
from enum import Enum
import math


# ── Enumerations ───────────────────────────────────────────────────────────────

class Bias(str, Enum):
    CALL    = "CALL"
    PUT     = "PUT"
    NEUTRAL = "NEUTRAL"

class Confidence(str, Enum):
    LOW    = "Low"
    MEDIUM = "Medium"
    HIGH   = "High"

class Trend(str, Enum):
    UPTREND   = "Uptrend"
    DOWNTREND = "Downtrend"
    SIDEWAYS  = "Sideways"


# ── Market Data ────────────────────────────────────────────────────────────────

@dataclass
class OHLCV:
    """Single candle / bar of price data."""
    timestamp: datetime
    open:  float
    high:  float
    low:   float
    close: float
    volume: float


@dataclass
class MarketSnapshot:
    """Latest real-time data for an instrument."""
    instrument:   str
    ltp:          float          # Last traded price
    open:         float
    high:         float
    low:          float
    prev_close:   float
    volume:       float
    timestamp:    datetime = field(default_factory=datetime.now)


# ── Indicators ─────────────────────────────────────────────────────────────────

@dataclass
class IndicatorBundle:
    """All computed technical indicators for one instrument."""
    instrument: str
    timestamp:  datetime

    # Moving averages
    ma9:  Optional[float] = None
    ma21: Optional[float] = None
    ma50: Optional[float] = None

    # Oscillators
    rsi:  Optional[float] = None

    # Volatility
    atr:  Optional[float] = None
    bb_upper: Optional[float] = None
    bb_lower: Optional[float] = None

    # VWAP
    vwap: Optional[float] = None

    # Trend
    trend: Trend = Trend.SIDEWAYS

    # Key levels
    support:    Optional[float] = None
    resistance: Optional[float] = None
    prev_day_high: Optional[float] = None
    prev_day_low:  Optional[float] = None

    # Volume / price-action extras
    last_volume: Optional[float] = None
    vol_sma20: Optional[float] = None
    volume_spike: Optional[bool] = None          # True if last vol >> average
    volume_ratio: Optional[float] = None         # last_volume / vol_sma20
    candle_pattern: Optional[str] = None         # e.g. "Bullish Engulfing"

    # Institutional-flow proxy (price-volume based)
    adl_slope: Optional[float] = None            # Accumulation/Distribution slope (recent)


# ── Options Chain ──────────────────────────────────────────────────────────────

@dataclass
class StrikeData:
    """OI + volume data for a single strike."""
    strike:    float
    call_oi:   float
    put_oi:    float
    call_iv:   float
    put_iv:    float
    call_ltp:  float
    put_ltp:   float
    call_volume: float = 0.0
    put_volume:  float = 0.0


@dataclass
class OptionsIntelligence:
    """Parsed options chain intelligence."""
    instrument:   str
    expiry:       str
    atm_strike:   float
    pcr:          float          # Put-Call Ratio (OI based)
    max_pain:     float
    call_oi_wall: float          # Strike with highest call OI (resistance)
    put_oi_wall:  float          # Strike with highest put OI (support)
    total_call_oi: float
    total_put_oi:  float
    strikes:       List[StrikeData] = field(default_factory=list)
    timestamp:     datetime = field(default_factory=datetime.now)


# ── Strategy / Setup ───────────────────────────────────────────────────────────

@dataclass
class TradeSetup:
    """
    The complete, publishable trade setup.
    This is the single output object of the entire pipeline.
    """
    instrument:  str
    bias:        Bias
    entry_low:   float
    entry_high:  float
    stop_loss:   float
    target:      float
    confidence:  Confidence
    risk_reward: float

    # Supporting data
    indicators:  Optional[IndicatorBundle]    = None
    options:     Optional[OptionsIntelligence] = None

    # Reasoning (filled by LLM layer)
    reasons:     List[str] = field(default_factory=list)
    llm_explanation: str   = ""

    # Metadata
    timestamp:   datetime  = field(default_factory=datetime.now)
    setup_id:    str       = ""

    @staticmethod
    def _fmt_px(v: float) -> int | float:
        if v is None:
            return 0
        if isinstance(v, (int,)):
            return v
        if isinstance(v, float) and math.isfinite(v):
            if abs(v - round(v)) < 1e-6:
                return int(round(v))
            return round(v, 2)
        return v  # type: ignore[return-value]

    def to_dict(self) -> dict:
        """Serialise to plain dict for storage / display."""
        entry_low = float(self.entry_low)
        entry_high = float(self.entry_high)
        if entry_low > entry_high:
            entry_low, entry_high = entry_high, entry_low

        reasons = self.reasons if isinstance(self.reasons, list) else []
        reasons = [str(r) for r in reasons if r is not None and str(r).strip()]

        return {
            "setup_id":     self.setup_id,
            "instrument":   self.instrument,
            "bias":         self.bias.value,
            "entry_zone":   f"{entry_low:.0f}–{entry_high:.0f}",
            "stop_loss":    self._fmt_px(self.stop_loss),
            "target":       self._fmt_px(self.target),
            "confidence":   self.confidence.value,
            "risk_reward":  f"1:{self.risk_reward:.1f}",
            "reasons":      reasons,
            "llm_explanation": self.llm_explanation,
            "timestamp":    self.timestamp.isoformat(),
            # Optional: extra analysis fields for UI/debugging
            "analysis": {
                "trend": getattr(self.indicators, "trend", None).value if self.indicators else None,
                "vwap": getattr(self.indicators, "vwap", None) if self.indicators else None,
                "support": getattr(self.indicators, "support", None) if self.indicators else None,
                "resistance": getattr(self.indicators, "resistance", None) if self.indicators else None,
                "volume_ratio": getattr(self.indicators, "volume_ratio", None) if self.indicators else None,
                "candle_pattern": getattr(self.indicators, "candle_pattern", None) if self.indicators else None,
                "adl_slope": getattr(self.indicators, "adl_slope", None) if self.indicators else None,
                "pcr": getattr(self.options, "pcr", None) if self.options else None,
                "call_oi_wall": getattr(self.options, "call_oi_wall", None) if self.options else None,
                "put_oi_wall": getattr(self.options, "put_oi_wall", None) if self.options else None,
            },
        }


# ── Backtest ───────────────────────────────────────────────────────────────────

@dataclass
class BacktestResult:
    """Result of a single backtested setup."""
    setup_id:    str
    instrument:  str
    bias:        Bias
    entry:       float
    stop_loss:   float
    target:      float
    outcome:     str       # "WIN" | "LOSS" | "OPEN"
    pnl:         float
    date:        datetime
