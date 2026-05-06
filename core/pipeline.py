"""
core/pipeline.py
────────────────
Main analysis pipeline — the conductor of the entire system.

Flow:
  DataFetcher → Indicators → OptionsAnalyzer → StrategyEngine
              → RiskEngine → LLMExplainer → AlertManager → TradeSetup
"""

from typing import Optional, List

from data.fetcher import get_fetcher
from analysis.indicators import compute_indicators
from options.analyzer import OptionsAnalyzer
from strategy.engine import StrategyEngine
from risk.engine import RiskEngine
from llm.explainer import LLMExplainer
from alerts.notifier import AlertManager
from core.models import TradeSetup
from core.logger import logger


class TradingPipeline:
    """
    Orchestrates the full analysis pipeline for one or more instruments.
    Thread-safe; designed to be called on a schedule or on demand.
    """

    def __init__(self, enable_alerts: bool = True, enable_llm: bool = True):
        self._fetcher   = get_fetcher()
        self._opts_ai   = OptionsAnalyzer()
        self._strategy  = StrategyEngine()
        self._risk      = RiskEngine()
        self._llm       = LLMExplainer() if enable_llm else None
        self._alerts    = AlertManager() if enable_alerts else None

    # ── Public API ─────────────────────────────────────────────────────────────

    def run(self, instrument: str) -> Optional[TradeSetup]:
        """
        Execute the full pipeline for a single instrument.
        Returns a TradeSetup or None (neutral / R:R rejected).
        """
        logger.info(f"{'─'*50}")
        logger.info(f"Pipeline starting for {instrument}")
        logger.info(f"{'─'*50}")

        try:
            # 1. Fetch data ────────────────────────────────────────────────────
            snapshot = self._fetcher.get_snapshot(instrument)
            candles  = self._fetcher.get_candles(instrument)
            ltp      = snapshot.ltp
            logger.info(f"{instrument} | LTP={ltp:.2f}")

            # 2. Technical indicators ──────────────────────────────────────────
            indicators = compute_indicators(candles, instrument)

            # 3. Options intelligence ──────────────────────────────────────────
            opts_data   = self._fetcher.get_options_chain(instrument, ltp, as_of=snapshot.timestamp)
            opts_signal = self._opts_ai.analyze(opts_data, ltp)

            # 4. Strategy ─────────────────────────────────────────────────────
            strategy = self._strategy.analyze(ltp, indicators, opts_signal)

            # 5. Risk management ───────────────────────────────────────────────
            setup = self._risk.build_setup(
                instrument, ltp, strategy, indicators, opts_signal, opts_data
            )
            if setup is None:
                logger.info(f"{instrument}: No valid setup (neutral or R:R rejected)")
                return None

            # 6. LLM explanation ───────────────────────────────────────────────
            if self._llm:
                setup.llm_explanation = self._llm.explain(setup)

            # 7. Alerts ────────────────────────────────────────────────────────
            if self._alerts:
                self._alerts.alert(setup)

            return setup

        except Exception as exc:
            logger.exception(f"Pipeline error for {instrument}: {exc}")
            return None

    def run_all(self, instruments: List[str]) -> List[TradeSetup]:
        """Run pipeline for multiple instruments; return all valid setups."""
        setups = []
        for instr in instruments:
            setup = self.run(instr)
            if setup:
                setups.append(setup)
        return setups
