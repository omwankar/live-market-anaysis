"""
alerts/notifier.py
──────────────────
Alert system for trade setup notifications.
Supports: Console log, Telegram bot.
Add email/Slack by subclassing BaseNotifier.
"""

import asyncio
from abc import ABC, abstractmethod
from typing import List

from core.models import TradeSetup
from config.settings import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, DATA_REQUEST_TIMEOUT_SECS
from core.logger import logger


class BaseNotifier(ABC):
    @abstractmethod
    def send(self, setup: TradeSetup) -> None:
        pass


class ConsoleNotifier(BaseNotifier):
    """Prints a formatted alert to stdout — always active."""

    def send(self, setup: TradeSetup) -> None:
        d = setup.to_dict()
        border = "═" * 55
        msg = f"""
{border}
🔔  TRADE ALERT  |  {d['instrument']}  |  {d['timestamp'][:16]}
{border}
  Bias       : {d['bias']}
  Entry Zone : {d['entry_zone']}
  Stop Loss  : {d['stop_loss']}
  Target     : {d['target']}
  R:R        : {d['risk_reward']}
  Confidence : {d['confidence']}
{border}
Key Reasons:
"""
        for r in d["reasons"][:5]:
            msg += f"  {r}\n"
        msg += border
        logger.info(msg)


class TelegramNotifier(BaseNotifier):
    """Sends alerts via Telegram bot."""

    def __init__(self):
        self._enabled = bool(TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)
        if not self._enabled:
            logger.info("Telegram alerts disabled (no token/chat ID)")

    def send(self, setup: TradeSetup) -> None:
        if not self._enabled:
            return
        try:
            import telegram
            bot = telegram.Bot(token=TELEGRAM_BOT_TOKEN)
            text = self._format(setup)
            asyncio.run(
                bot.send_message(
                    chat_id=TELEGRAM_CHAT_ID,
                    text=text,
                    parse_mode="HTML",
                    connect_timeout=DATA_REQUEST_TIMEOUT_SECS,
                    read_timeout=DATA_REQUEST_TIMEOUT_SECS,
                    write_timeout=DATA_REQUEST_TIMEOUT_SECS,
                    pool_timeout=DATA_REQUEST_TIMEOUT_SECS,
                )
            )
            logger.info(f"Telegram alert sent for {setup.instrument}")
        except Exception as exc:
            logger.error(f"Telegram send failed: {exc}")

    @staticmethod
    def _format(setup: TradeSetup) -> str:
        d = setup.to_dict()
        bias_emoji = "🟢" if d["bias"] == "CALL" else "🔴"
        conf_emoji = {"Low": "🟡", "Medium": "🟠", "High": "🟢"}.get(d["confidence"], "⚪")
        reasons    = "\n".join(f"  • {r}" for r in d["reasons"][:4])
        return (
            f"<b>🔔 {d['instrument']} TRADE ALERT</b>\n"
            f"{'─'*35}\n"
            f"{bias_emoji} <b>Bias:</b> {d['bias']}\n"
            f"📍 <b>Entry:</b> {d['entry_zone']}\n"
            f"🛑 <b>Stop Loss:</b> {d['stop_loss']}\n"
            f"🎯 <b>Target:</b> {d['target']}\n"
            f"📐 <b>R:R:</b> {d['risk_reward']}\n"
            f"{conf_emoji} <b>Confidence:</b> {d['confidence']}\n"
            f"{'─'*35}\n"
            f"<i>Key Signals:</i>\n{reasons}\n"
            f"{'─'*35}\n"
            f"⚠️ <i>Decision support only. Not financial advice.</i>"
        )


class AlertManager:
    """Aggregates all notifiers and dispatches alerts."""

    def __init__(self):
        self._notifiers: List[BaseNotifier] = [
            ConsoleNotifier(),
            TelegramNotifier(),
        ]

    def alert(self, setup: TradeSetup) -> None:
        for notifier in self._notifiers:
            try:
                notifier.send(setup)
            except Exception as exc:
                logger.error(f"Notifier {type(notifier).__name__} failed: {exc}")
