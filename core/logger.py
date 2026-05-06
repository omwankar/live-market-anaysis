"""
core/logger.py
──────────────
Centralised logging using loguru.
Every module imports `logger` from here — one config, consistent output.
"""

import sys
from loguru import logger
from config.settings import LOG_LEVEL

# Best-effort: avoid Windows cp1252 crashes on unicode log messages.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # py3.7+
except Exception:
    pass

# Remove default handler
logger.remove()

# Console handler — coloured, human-readable
logger.add(
    sys.stdout,
    level=LOG_LEVEL,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> - {message}",
    colorize=True,
)

# File handler — full detail, rotates daily
logger.add(
    "logs/trading_assistant.log",
    level="DEBUG",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
    rotation="1 day",
    retention="7 days",
    compression="zip",
    enqueue=True,   # Thread-safe async logging
)

__all__ = ["logger"]
