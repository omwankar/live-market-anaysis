"""
options/analyzer.py
────────────────────
Options chain intelligence module.
Reads OptionsIntelligence and derives actionable signals:
  • PCR interpretation (bullish / bearish / neutral)
  • OI wall detection (strong support / resistance strikes)
  • Call writing vs Put writing bias
  • Max pain analysis
"""

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

from core.models import OptionsIntelligence, Bias, StrikeData
from config.settings import (
    PCR_BULLISH_THRESH, PCR_BEARISH_THRESH, OI_STRONG_LEVEL
)
from core.logger import logger


@dataclass
class OptionsSignal:
    """Distilled signal from options data."""
    pcr:              float
    pcr_bias:         Bias          # PCR-driven bias
    call_oi_wall:     float         # Resistance from call writing
    put_oi_wall:      float         # Support from put writing
    max_pain:         float
    oi_bias:          Bias          # OI buildup driven bias
    oi_shift_bias:    Bias          # Change vs previous snapshot
    oi_shift_score:   int           # -2..+2
    call_writing:     bool          # True if call writing dominant
    put_writing:      bool          # True if put writing dominant
    strong_support:   float
    strong_resistance: float
    reasons:          List[str]


class OptionsAnalyzer:
    """Interprets raw options chain data into tradeable signals."""

    def __init__(self):
        self._prev: dict[str, OptionsIntelligence] = {}

    def analyze(self, opts: OptionsIntelligence, ltp: float) -> OptionsSignal:
        logger.debug(f"Analyzing options for {opts.instrument} | PCR={opts.pcr}")

        reasons: List[str] = []

        # ── PCR signal ─────────────────────────────────────────────────────────
        if opts.pcr >= PCR_BULLISH_THRESH:
            pcr_bias = Bias.CALL
            reasons.append(
                f"PCR={opts.pcr:.2f} (>{PCR_BULLISH_THRESH}) → put writers dominant → BULLISH"
            )
        elif opts.pcr <= PCR_BEARISH_THRESH:
            pcr_bias = Bias.PUT
            reasons.append(
                f"PCR={opts.pcr:.2f} (<{PCR_BEARISH_THRESH}) → call writers dominant → BEARISH"
            )
        else:
            pcr_bias = Bias.NEUTRAL
            reasons.append(
                f"PCR={opts.pcr:.2f} → neutral zone ({PCR_BEARISH_THRESH}–{PCR_BULLISH_THRESH})"
            )

        # ── OI walls ───────────────────────────────────────────────────────────
        call_wall = opts.call_oi_wall   # strike with highest call OI = resistance
        put_wall  = opts.put_oi_wall    # strike with highest put OI  = support
        reasons.append(
            f"Call OI Wall at {call_wall:.0f} (strong resistance — heavy call writing)"
        )
        reasons.append(
            f"Put OI Wall at {put_wall:.0f} (strong support — heavy put writing)"
        )

        # ── Writing detection ──────────────────────────────────────────────────
        # Compare OI accumulation above vs below ATM
        atm     = opts.atm_strike
        strikes = opts.strikes

        call_oi_above_atm = sum(s.call_oi for s in strikes if s.strike > atm)
        put_oi_below_atm  = sum(s.put_oi  for s in strikes if s.strike < atm)

        call_writing = call_oi_above_atm > opts.total_call_oi * 0.55
        put_writing  = put_oi_below_atm  > opts.total_put_oi  * 0.55

        if call_writing:
            reasons.append("Heavy call writing above ATM → market expects resistance above")
        if put_writing:
            reasons.append("Heavy put writing below ATM → market expects support below")

        # ── OI bias ───────────────────────────────────────────────────────────
        # If price is between put wall and call wall, note the range
        if ltp > put_wall and ltp < call_wall:
            oi_bias = Bias.NEUTRAL
            reasons.append(
                f"LTP {ltp:.0f} is within OI range [{put_wall:.0f}–{call_wall:.0f}]"
            )
        elif ltp >= call_wall:
            oi_bias = Bias.CALL
            reasons.append(f"LTP {ltp:.0f} has broken above call wall {call_wall:.0f} → bullish")
        else:
            oi_bias = Bias.PUT
            reasons.append(f"LTP {ltp:.0f} below put wall {put_wall:.0f} → bearish")

        # ── Strong S/R from OI ────────────────────────────────────────────────
        strong_support    = put_wall
        strong_resistance = call_wall

        # ── OI shift vs previous snapshot (in-session) ───────────────────────
        prev = self._prev.get(opts.instrument)
        oi_shift_bias = Bias.NEUTRAL
        oi_shift_score = 0
        if prev is not None and prev.strikes and opts.strikes:
            try:
                prev_pcr = float(prev.total_put_oi) / float(prev.total_call_oi) if prev.total_call_oi else None
                if prev_pcr is not None:
                    dpcr = opts.pcr - prev_pcr
                    if dpcr > 0.03:
                        oi_shift_bias = Bias.CALL
                        oi_shift_score += 1
                        reasons.append(f"OI shift: PCR up ({prev_pcr:.2f} → {opts.pcr:.2f}) → bullish tilt")
                    elif dpcr < -0.03:
                        oi_shift_bias = Bias.PUT
                        oi_shift_score -= 1
                        reasons.append(f"OI shift: PCR down ({prev_pcr:.2f} → {opts.pcr:.2f}) → bearish tilt")

                # Wall OI change at current walls (nearest strike match)
                def _oi_at(strikes: list[StrikeData], strike: float) -> tuple[float, float]:
                    s = min(strikes, key=lambda x: abs(x.strike - strike))
                    return float(s.call_oi), float(s.put_oi)

                prev_call_oi, prev_put_oi = _oi_at(prev.strikes, call_wall)[0], _oi_at(prev.strikes, put_wall)[1]
                cur_call_oi, cur_put_oi = _oi_at(opts.strikes, call_wall)[0], _oi_at(opts.strikes, put_wall)[1]

                # If call wall OI increases meaningfully: more resistance (bearish)
                if prev_call_oi > 0 and (cur_call_oi - prev_call_oi) / prev_call_oi > 0.08:
                    oi_shift_score -= 1
                    reasons.append("OI shift: Call-wall OI increased → stronger overhead resistance")
                # If put wall OI increases meaningfully: more support (bullish)
                if prev_put_oi > 0 and (cur_put_oi - prev_put_oi) / prev_put_oi > 0.08:
                    oi_shift_score += 1
                    reasons.append("OI shift: Put-wall OI increased → stronger support buildup")
            except Exception:
                pass

        # Update previous snapshot after analysis
        self._prev[opts.instrument] = opts

        # ── Max pain ──────────────────────────────────────────────────────────
        max_pain = self._calculate_max_pain(strikes)
        reasons.append(f"Max Pain strike: {max_pain:.0f}")

        signal = OptionsSignal(
            pcr=opts.pcr,
            pcr_bias=pcr_bias,
            call_oi_wall=call_wall,
            put_oi_wall=put_wall,
            max_pain=max_pain,
            oi_bias=oi_bias,
            oi_shift_bias=oi_shift_bias,
            oi_shift_score=oi_shift_score,
            call_writing=call_writing,
            put_writing=put_writing,
            strong_support=strong_support,
            strong_resistance=strong_resistance,
            reasons=reasons,
        )
        logger.info(
            f"{opts.instrument} | PCR_bias={pcr_bias.value} | OI_bias={oi_bias.value} "
            f"| CallWall={call_wall} | PutWall={put_wall}"
        )
        return signal

    # ── Max Pain calculation ───────────────────────────────────────────────────

    @staticmethod
    def _calculate_max_pain(strikes: List[StrikeData]) -> float:
        """
        Max Pain = strike where total OI loss for all writers is minimised.
        For each possible expiry price (= each strike), compute:
            loss = Σ call_oi * max(0, expiry - strike) + Σ put_oi * max(0, strike - expiry)
        """
        strike_values = [s.strike for s in strikes]
        min_loss  = float("inf")
        max_pain  = strike_values[len(strike_values) // 2]

        for expiry in strike_values:
            call_loss = sum(
                s.call_oi * max(0, expiry - s.strike) for s in strikes
            )
            put_loss  = sum(
                s.put_oi  * max(0, s.strike - expiry) for s in strikes
            )
            total_loss = call_loss + put_loss
            if total_loss < min_loss:
                min_loss = total_loss
                max_pain = expiry

        return max_pain
