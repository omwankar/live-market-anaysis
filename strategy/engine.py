"""
strategy/engine.py
──────────────────
Rule-based strategy engine.
Combines price-action indicators + options intelligence into a market bias
and a list of supporting reasons.

Decision logic is explicit, auditable, and documented inline.
No ML black box — every decision can be explained in plain English.
"""

from dataclasses import dataclass
from typing import List, Tuple

from core.models import Bias, Confidence, Trend, IndicatorBundle
from options.analyzer import OptionsSignal
from config.settings import (
    RSI_OVERBOUGHT, RSI_OVERSOLD, BREAKOUT_BUFFER_PCT
)
from core.logger import logger


@dataclass
class StrategySignal:
    """Output from the strategy engine before risk sizing."""
    bias:       Bias
    confidence: Confidence
    reasons:    List[str]
    score:      int        # 0–10 internal conviction score


class StrategyEngine:
    """
    Rule-based decision system.

    Each rule is a method that returns +1 (CALL), -1 (PUT), or 0 (NEUTRAL)
    along with a reason string.  Scores are summed → final bias.

    Rules:
      R1  — Trend direction
      R2  — Price vs VWAP
      R3  — Price vs key MAs (9, 21)
      R4  — RSI zone
      R5  — Previous day high/low breakout
      R6  — PCR signal from options
      R7  — OI wall position relative to LTP
      R8  — Bollinger band squeeze / expansion
      R9  — Volume confirmation + candlestick pattern
      R10 — Institutional-flow proxy (ADL slope)
    """

    def analyze(
        self,
        ltp: float,
        indicators: IndicatorBundle,
        opts_signal: OptionsSignal,
    ) -> StrategySignal:

        reasons: List[str] = []
        score = 0

        # ── R1: Trend ─────────────────────────────────────────────────────────
        if indicators.trend == Trend.UPTREND:
            score += 2
            reasons.append("✅ Price action shows Uptrend (higher highs / higher lows)")
        elif indicators.trend == Trend.DOWNTREND:
            score -= 2
            reasons.append("🔴 Price action shows Downtrend (lower highs / lower lows)")
        else:
            reasons.append("⚠️ Trend is sideways — range-bound conditions")

        # ── R2: Price vs VWAP ─────────────────────────────────────────────────
        if indicators.vwap:
            if ltp > indicators.vwap:
                score += 1
                reasons.append(
                    f"✅ LTP {ltp:.0f} > VWAP {indicators.vwap:.0f} → buyers in control"
                )
            else:
                score -= 1
                reasons.append(
                    f"🔴 LTP {ltp:.0f} < VWAP {indicators.vwap:.0f} → sellers in control"
                )

        # ── R3: Price vs EMA9 / EMA21 ─────────────────────────────────────────
        if indicators.ma9 and indicators.ma21:
            if ltp > indicators.ma9 > indicators.ma21:
                score += 2
                reasons.append(
                    f"✅ Price > EMA9({indicators.ma9:.0f}) > EMA21({indicators.ma21:.0f}) "
                    "— bullish MA stack"
                )
            elif ltp < indicators.ma9 < indicators.ma21:
                score -= 2
                reasons.append(
                    f"🔴 Price < EMA9({indicators.ma9:.0f}) < EMA21({indicators.ma21:.0f}) "
                    "— bearish MA stack"
                )
            else:
                reasons.append("⚠️ MA stack mixed — no clear directional confirmation")

        # ── R4: RSI ───────────────────────────────────────────────────────────
        if indicators.rsi:
            if indicators.rsi < RSI_OVERSOLD:
                score += 1
                reasons.append(
                    f"✅ RSI={indicators.rsi:.1f} in oversold zone (<{RSI_OVERSOLD}) "
                    "— potential bounce"
                )
            elif indicators.rsi > RSI_OVERBOUGHT:
                score -= 1
                reasons.append(
                    f"🔴 RSI={indicators.rsi:.1f} in overbought zone (>{RSI_OVERBOUGHT}) "
                    "— potential reversal"
                )
            else:
                reasons.append(f"ℹ️ RSI={indicators.rsi:.1f} — neutral momentum zone")

        # ── R5: Prev Day High/Low breakout ────────────────────────────────────
        if indicators.prev_day_high and indicators.prev_day_low:
            buf = BREAKOUT_BUFFER_PCT / 100
            if ltp > indicators.prev_day_high * (1 + buf):
                score += 2
                reasons.append(
                    f"✅ Breaking above Previous Day High {indicators.prev_day_high:.0f} "
                    "— strong bullish breakout signal"
                )
            elif ltp < indicators.prev_day_low * (1 - buf):
                score -= 2
                reasons.append(
                    f"🔴 Breaking below Previous Day Low {indicators.prev_day_low:.0f} "
                    "— bearish breakdown signal"
                )
            else:
                reasons.append(
                    f"ℹ️ Price within PDH {indicators.prev_day_high:.0f} / "
                    f"PDL {indicators.prev_day_low:.0f} range"
                )

        # ── R6: PCR signal ────────────────────────────────────────────────────
        if opts_signal.pcr_bias == Bias.CALL:
            score += 1
            reasons.append(f"✅ {opts_signal.reasons[0]}")
        elif opts_signal.pcr_bias == Bias.PUT:
            score -= 1
            reasons.append(f"🔴 {opts_signal.reasons[0]}")

        # ── R7: OI walls ──────────────────────────────────────────────────────
        reasons.append(f"📊 {opts_signal.reasons[1]}")  # call wall
        reasons.append(f"📊 {opts_signal.reasons[2]}")  # put wall

        if opts_signal.oi_bias == Bias.CALL:
            score += 1
        elif opts_signal.oi_bias == Bias.PUT:
            score -= 1

        # ── R8: Bollinger Bands ───────────────────────────────────────────────
        if indicators.bb_upper and indicators.bb_lower:
            bb_mid = (indicators.bb_upper + indicators.bb_lower) / 2
            if ltp > indicators.bb_upper:
                score -= 1
                reasons.append(
                    f"⚠️ Price above upper BB {indicators.bb_upper:.0f} — "
                    "extended; mean-reversion risk"
                )
            elif ltp < indicators.bb_lower:
                score += 1
                reasons.append(
                    f"⚠️ Price below lower BB {indicators.bb_lower:.0f} — "
                    "oversold; bounce potential"
                )

        # ── R9: Volume confirmation + candlestick pattern ─────────────────────
        if indicators.volume_ratio is not None:
            if indicators.volume_ratio >= 1.8:
                score += 1
                reasons.append(
                    f"✅ Volume spike (Vol/Avg≈{indicators.volume_ratio:.2f}) — move has participation"
                )
            elif indicators.volume_ratio <= 0.7:
                score -= 1
                reasons.append(
                    f"⚠️ Thin volume (Vol/Avg≈{indicators.volume_ratio:.2f}) — lower conviction"
                )

        if indicators.candle_pattern:
            pat = indicators.candle_pattern
            if "Bullish" in pat:
                score += 1
                reasons.append(f"✅ Candlestick pattern: {pat}")
            elif "Bearish" in pat:
                score -= 1
                reasons.append(f"🔴 Candlestick pattern: {pat}")
            else:
                reasons.append(f"ℹ️ Candlestick pattern: {pat}")

        # ── Options OI shift (delta) ──────────────────────────────────────────
        if getattr(opts_signal, "oi_shift_score", 0):
            score += int(opts_signal.oi_shift_score)

        # ── R10: Institutional-flow proxy (ADL slope) ─────────────────────────
        if indicators.adl_slope is not None:
            if indicators.adl_slope > 0:
                score += 1
                reasons.append("✅ Flow proxy: accumulation (ADL trending up)")
            elif indicators.adl_slope < 0:
                score -= 1
                reasons.append("🔴 Flow proxy: distribution (ADL trending down)")

        # ── Aggregate bias ────────────────────────────────────────────────────
        if score >= 4:
            bias       = Bias.CALL
            confidence = Confidence.HIGH
        elif score >= 2:
            bias       = Bias.CALL
            confidence = Confidence.MEDIUM
        elif score <= -4:
            bias       = Bias.PUT
            confidence = Confidence.HIGH
        elif score <= -2:
            bias       = Bias.PUT
            confidence = Confidence.MEDIUM
        else:
            bias       = Bias.NEUTRAL
            confidence = Confidence.LOW

        logger.info(
            f"Strategy | Score={score} | Bias={bias.value} | "
            f"Confidence={confidence.value}"
        )

        return StrategySignal(
            bias=bias,
            confidence=confidence,
            reasons=reasons,
            score=score,
        )
