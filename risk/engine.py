"""
risk/engine.py
──────────────
Risk management engine.
Given a bias and indicator bundle, computes:
  • Entry zone (range around optimal entry)
  • Stop loss  (ATR-based, respects S/R levels)
  • Target     (minimum 1:2 R:R enforced)
  • Risk level (Low / Medium / High based on ATR and confidence)

NEVER publishes a setup with R:R < MIN_RISK_REWARD.
"""

from core.models import Bias, Confidence, IndicatorBundle, TradeSetup
from options.analyzer import OptionsSignal
from strategy.engine import StrategySignal
from config.settings import (
    ATR_SL_MULTIPLIER, MIN_RISK_REWARD, INSTRUMENTS
)
from core.logger import logger
import uuid
from datetime import datetime


class RiskEngine:

    def build_setup(
        self,
        instrument: str,
        ltp: float,
        strategy: StrategySignal,
        indicators: IndicatorBundle,
        opts_signal: OptionsSignal,
        opts_data,            # OptionsIntelligence
    ) -> TradeSetup | None:
        """
        Construct a fully risk-managed TradeSetup.
        Returns None if R:R cannot be satisfied or bias is NEUTRAL.
        """
        if strategy.bias == Bias.NEUTRAL:
            logger.info(f"{instrument}: Bias NEUTRAL — no setup generated")
            return None

        atr = indicators.atr or (ltp * 0.005)    # fallback: 0.5% of price

        # ── Entry zone ────────────────────────────────────────────────────────
        # Centre entry on LTP; widen by ½ ATR for the zone
        half_zone    = atr * 0.5
        entry_low    = round(ltp - half_zone, 0)
        entry_high   = round(ltp + half_zone, 0)
        entry_mid    = ltp

        # ── Stop loss ─────────────────────────────────────────────────────────
        raw_sl_dist  = atr * ATR_SL_MULTIPLIER

        if strategy.bias == Bias.CALL:
            # SL below entry; also respect put OI wall as natural support
            sl_from_atr = entry_low - raw_sl_dist
            sl_from_oi  = opts_signal.strong_support - atr * 0.3
            sl_from_sup = (indicators.support or 0) - atr * 0.2
            stop_loss   = round(max(sl_from_atr, sl_from_oi, sl_from_sup), 0)
        else:
            # SL above entry; respect call OI wall as natural resistance
            sl_from_atr = entry_high + raw_sl_dist
            sl_from_oi  = opts_signal.strong_resistance + atr * 0.3
            sl_from_res = (indicators.resistance or float("inf")) + atr * 0.2
            stop_loss   = round(min(sl_from_atr, sl_from_oi, sl_from_res), 0)

        # ── Risk per point ────────────────────────────────────────────────────
        sl_dist = abs(entry_mid - stop_loss)
        if sl_dist == 0:
            logger.warning(f"{instrument}: SL distance is 0 — skipping")
            return None

        # ── Target (enforce minimum R:R) ──────────────────────────────────────
        min_target_dist = sl_dist * MIN_RISK_REWARD

        if strategy.bias == Bias.CALL:
            # Target at next S/R level, but at least MIN_RR away
            natural_target = indicators.resistance or (entry_mid + min_target_dist * 1.2)
            target = round(max(entry_mid + min_target_dist, natural_target), 0)
        else:
            natural_target = indicators.support or (entry_mid - min_target_dist * 1.2)
            target = round(min(entry_mid - min_target_dist, natural_target), 0)

        risk_reward = round(abs(target - entry_mid) / sl_dist, 2)

        if risk_reward < MIN_RISK_REWARD:
            logger.warning(
                f"{instrument}: R:R={risk_reward:.1f} < {MIN_RISK_REWARD} "
                "— setup rejected"
            )
            return None

        # ── Risk level ────────────────────────────────────────────────────────
        # Derived from ATR as % of price + confidence
        atr_pct = (atr / ltp) * 100
        if strategy.confidence == Confidence.HIGH and atr_pct < 0.5:
            confidence = Confidence.LOW      # High conviction, low volatility = safe
        elif strategy.confidence == Confidence.LOW or atr_pct > 1.0:
            confidence = Confidence.HIGH     # Low conviction OR high vol = risky setup
        else:
            confidence = strategy.confidence

        setup = TradeSetup(
            instrument   = instrument,
            bias         = strategy.bias,
            entry_low    = entry_low,
            entry_high   = entry_high,
            stop_loss    = stop_loss,
            target       = target,
            confidence   = confidence,
            risk_reward  = risk_reward,
            indicators   = indicators,
            options      = opts_data,
            reasons      = strategy.reasons + opts_signal.reasons,
            setup_id     = str(uuid.uuid4())[:8].upper(),
            timestamp    = datetime.now(),
        )

        logger.info(
            f"✅ Setup generated | {instrument} {strategy.bias.value} "
            f"| Entry={entry_low:.0f}–{entry_high:.0f} "
            f"| SL={stop_loss:.0f} | Target={target:.0f} "
            f"| R:R=1:{risk_reward}"
        )
        return setup
