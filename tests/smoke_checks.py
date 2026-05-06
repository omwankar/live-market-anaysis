"""
tests/smoke_checks.py
─────────────────────
Basic smoke checks for:
- importing ui.dashboard without side effects/crashes
- running the pipeline in mock mode
- optionally exercising live Kite mode when env vars are present

Run:
  python tests/smoke_checks.py
"""

from __future__ import annotations

import os
import sys
import importlib


def _reset_imports(prefixes: tuple[str, ...]) -> None:
    for name in list(sys.modules.keys()):
        if name == "__main__":
            continue
        if name.startswith(prefixes):
            sys.modules.pop(name, None)


def _check_dashboard_import() -> None:
    _reset_imports(("ui.", "core.", "data.", "config.", "llm.", "alerts.", "analysis.", "options.", "risk.", "strategy.", "backtest."))
    import ui.dashboard  # noqa: F401


def _check_pipeline_mock() -> None:
    os.environ["MOCK_DATA"] = "true"
    os.environ.setdefault("LLM_REQUIRED", "false")

    _reset_imports(("config.settings", "data.fetcher", "core.pipeline", "llm.explainer"))
    import config.settings as settings
    importlib.reload(settings)

    from core.pipeline import TradingPipeline

    pipeline = TradingPipeline(enable_alerts=False, enable_llm=False)
    setups = pipeline.run_all(["NIFTY"])
    # In neutral markets, it can be empty; just ensure it executes.
    assert setups is not None


def _check_kite_live_optional() -> None:
    # Only run if env vars exist.
    if not (os.getenv("KITE_API_KEY") and os.getenv("KITE_ACCESS_TOKEN")):
        return

    os.environ["MOCK_DATA"] = "false"
    os.environ.setdefault("LLM_REQUIRED", "false")

    _reset_imports(("config.settings", "data.fetcher"))
    import config.settings as settings
    importlib.reload(settings)

    from data.fetcher import DataFetcher

    f = DataFetcher()
    s = f.status()
    if s.get("mode") != "kite":
        # Creds may still be invalid; don't fail the smoke check.
        return

    snap = f.get_snapshot("NIFTY")
    assert snap.ltp > 0


def main() -> None:
    # Ensure workspace root on path
    root = os.path.dirname(os.path.dirname(__file__))
    if root not in sys.path:
        sys.path.insert(0, root)

    _check_dashboard_import()
    _check_pipeline_mock()
    _check_kite_live_optional()
    print("SMOKE OK")


if __name__ == "__main__":
    main()

