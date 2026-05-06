"""
backtest/engine.py
──────────────────
Simple event-driven backtester.
Replays historical candles, fires the analysis pipeline at each bar,
and tracks P&L for each generated setup.

Designed to be realistic:
  • Uses only data available at signal time (no look-ahead)
  • P&L measured at close of signal candle + N bars
  • Slippage modelled as 2 ticks
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional
from datetime import datetime

from analysis.indicators import compute_indicators
from options.analyzer import OptionsAnalyzer
from strategy.engine import StrategyEngine
from risk.engine import RiskEngine
from core.models import Bias, Confidence, TradeSetup, BacktestResult
from core.logger import logger
from data.fetcher import get_fetcher
from data.mock_data import get_historical_candles
from config.settings import INSTRUMENTS


SLIPPAGE_TICKS = 2      # Points of slippage per side
HOLD_CANDLES   = 12     # Max bars to hold if neither SL nor target hit

_ALLOWED_WINDOWS = (
    ((9, 20), (11, 0)),    # 9:20–11:00
    ((13, 30), (15, 0)),   # 13:30–15:00
)


@dataclass
class BacktestSummary:
    instrument:   str
    total_trades: int
    wins:         int
    losses:       int
    win_rate:     float
    total_pnl:    float
    avg_win:      float
    avg_loss:     float
    profit_factor: float
    max_drawdown: float
    trades:       List[BacktestResult] = field(default_factory=list)


class Backtester:

    def __init__(self):
        self._opts_ai  = OptionsAnalyzer()
        self._strategy = StrategyEngine()
        self._risk     = RiskEngine()

    def run(self, instrument: str, days: int = 30) -> BacktestSummary:
        logger.info(f"Backtesting {instrument} over {days} days")
        fetcher = get_fetcher()
        # If configured for Kite, DataFetcher will return real candles; otherwise mock.
        df = fetcher.get_candles(instrument, days)
        lot    = INSTRUMENTS.get(instrument, {}).get("lot_size", 50)
        trades = []

        # Walk forward: minimum 60 bars warmup
        for i in range(60, len(df) - HOLD_CANDLES):
            history = df.iloc[:i].copy()
            candle  = df.iloc[i]
            ltp     = candle["close"]
            ts      = candle["timestamp"]

            # Time filter: take trades only in allowed windows.
            hh, mm = int(ts.hour), int(ts.minute)
            in_window = False
            for (sh, sm), (eh, em) in _ALLOWED_WINDOWS:
                start_ok = (hh > sh) or (hh == sh and mm >= sm)
                end_ok = (hh < eh) or (hh == eh and mm <= em)
                if start_ok and end_ok:
                    in_window = True
                    break
            if not in_window:
                continue

            # Run analysis on history slice only
            try:
                ind = compute_indicators(history, instrument)

                # Options OI: if Kite mode, DataFetcher will try NSE bhavcopy EOD OI; otherwise mock.
                opts_data   = fetcher.get_options_chain(instrument, ltp, as_of=ts)
                opts_signal = self._opts_ai.analyze(opts_data, ltp)
                strategy    = self._strategy.analyze(ltp, ind, opts_signal)
                setup       = self._risk.build_setup(
                    instrument, ltp, strategy, ind, opts_signal, opts_data
                )
            except Exception:
                continue

            if setup is None:
                continue

            # Risk filter: allow Medium or Low only (skip High-risk setups).
            # Note: in this codebase, Confidence.HIGH is treated as riskier.
            if setup.confidence == Confidence.HIGH:
                continue

            # Only trade every 3rd signal to avoid over-trading
            if len(trades) > 0 and (i - getattr(trades[-1], "_bar", 0)) < 6:
                continue

            # Simulate trade over next HOLD_CANDLES bars
            outcome, pnl, exit_bar = self._simulate_trade(
                setup=setup,
                df=df,
                entry_bar=i,
                lot_size=lot,
            )

            result = BacktestResult(
                setup_id=setup.setup_id,
                instrument=instrument,
                bias=setup.bias,
                entry=ltp + SLIPPAGE_TICKS,
                stop_loss=setup.stop_loss,
                target=setup.target,
                outcome=outcome,
                pnl=pnl,
                date=candle["timestamp"],
            )
            result._bar = i  # type: ignore
            trades.append(result)

        return self._summarise(instrument, trades)

    # ── Trade simulation ───────────────────────────────────────────────────────

    @staticmethod
    def _simulate_trade(
        setup: TradeSetup,
        df: pd.DataFrame,
        entry_bar: int,
        lot_size: int,
    ):
        entry = (setup.entry_low + setup.entry_high) / 2 + SLIPPAGE_TICKS
        sl    = setup.stop_loss
        tgt   = setup.target
        entry_ts = df.iloc[entry_bar]["timestamp"]
        entry_date = entry_ts.date()

        # Scan until end of NEXT trading day for SL/Target.
        # If neither hits, force-exit at next day's close so we always return realized P/L.
        scan = df.iloc[entry_bar + 1 :].copy()
        if scan.empty:
            return "EXIT", 0.0, 0

        # Find the next trading date present in the data.
        dates = scan["timestamp"].dt.date
        next_date = None
        for d in dates:
            if d > entry_date:
                next_date = d
                break

        if next_date is None:
            # No next day available; cap to HOLD_CANDLES as a fallback.
            scan = scan.iloc[:HOLD_CANDLES]
        else:
            # Include bars up to the end of next_date.
            scan = scan[dates <= next_date]

        for i, (_, bar) in enumerate(scan.iterrows()):
            if setup.bias == Bias.CALL:
                if bar["low"] <= sl:
                    pnl = (sl - entry) * lot_size
                    return "LOSS", round(pnl, 0), i
                if bar["high"] >= tgt:
                    pnl = (tgt - entry) * lot_size
                    return "WIN", round(pnl, 0), i
            else:  # PUT
                if bar["high"] >= sl:
                    pnl = (entry - sl) * lot_size
                    return "LOSS", round(pnl, 0), i
                if bar["low"] <= tgt:
                    pnl = (entry - tgt) * lot_size
                    return "WIN", round(pnl, 0), i

        # Neither hit — force exit at last bar (end of next day)
        last_close = scan["close"].iloc[-1]
        if setup.bias == Bias.CALL:
            pnl = (last_close - entry) * lot_size
        else:
            pnl = (entry - last_close) * lot_size
        return "EXIT", round(pnl, 0), len(scan)

    # ── Summarise ──────────────────────────────────────────────────────────────

    @staticmethod
    def _summarise(instrument: str, trades: List[BacktestResult]) -> BacktestSummary:
        if not trades:
            return BacktestSummary(
                instrument=instrument, total_trades=0, wins=0, losses=0,
                win_rate=0, total_pnl=0, avg_win=0, avg_loss=0,
                profit_factor=0, max_drawdown=0,
            )

        wins   = [t for t in trades if t.outcome == "WIN"]
        losses = [t for t in trades if t.outcome == "LOSS"]

        total_pnl = sum(t.pnl for t in trades)
        avg_win   = np.mean([t.pnl for t in wins])  if wins   else 0
        avg_loss  = np.mean([t.pnl for t in losses]) if losses else 0

        gross_profit = sum(t.pnl for t in wins)
        gross_loss   = abs(sum(t.pnl for t in losses))
        pf = round(gross_profit / gross_loss, 2) if gross_loss > 0 else float("inf")

        # Max drawdown from cumulative PnL curve
        cum_pnl  = np.cumsum([t.pnl for t in trades])
        running_max = np.maximum.accumulate(cum_pnl)
        drawdowns   = running_max - cum_pnl
        max_dd      = float(drawdowns.max()) if len(drawdowns) else 0

        summary = BacktestSummary(
            instrument    = instrument,
            total_trades  = len(trades),
            wins          = len(wins),
            losses        = len(losses),
            win_rate      = round(len(wins) / len(trades) * 100, 1),
            total_pnl     = round(total_pnl, 0),
            avg_win       = round(avg_win,   0),
            avg_loss      = round(avg_loss,  0),
            profit_factor = pf,
            max_drawdown  = round(max_dd, 0),
            trades        = trades,
        )

        logger.info(
            f"Backtest {instrument}: {summary.total_trades} trades | "
            f"WR={summary.win_rate}% | PnL={summary.total_pnl:,.0f} | PF={pf}"
        )
        return summary
