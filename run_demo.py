"""
run_demo.py
───────────
Demo CLI runner — shows the full pipeline output without Streamlit.
Run: python run_demo.py

Outputs a complete trade setup for both NIFTY and BANKNIFTY.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import json
from datetime import datetime
from core.pipeline import TradingPipeline
from core.logger import logger
from config.settings import DEFAULT_INSTRUMENTS


def _ensure_utf8_console() -> None:
    """
    On Windows, default stdout encoding can be cp1252 which can't print
    box-drawing characters. Prefer UTF-8 to avoid demo crashes.
    """
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # py3.7+
    except Exception:
        pass
    try:
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


BANNER = (
    "============================================================\n"
    "  AI F&O Trading Assistant — Indian Markets (DEMO MODE)\n"
    "  NIFTY / BANKNIFTY Decision Support Tool\n"
    "  Not financial advice. For decision support only.\n"
    "============================================================"
)


def print_setup(setup):
    d = setup.to_dict()
    border = "─" * 60
    print(f"\n{border}")
    print(f"  TRADE SETUP  │  {d['instrument']}  │  {d['timestamp'][:16]}")
    print(border)
    print(f"  Market    : {d['instrument']}")
    print(f"  Bias      : {d['bias']}")
    print(f"  Entry Zone: {d['entry_zone']}")
    print(f"  Stop Loss : {d['stop_loss']}")
    print(f"  Target    : {d['target']}")
    print(f"  R:R       : {d['risk_reward']}")
    print(f"  Confidence: {d['confidence']}")
    print(f"\n  Reason:")
    for r in d["reasons"][:6]:
        clean = r.replace("✅","[+]").replace("🔴","[-]").replace("⚠️","[!]").replace("📊","[OI]").replace("ℹ️","[i]")
        print(f"    • {clean}")
    if d.get("llm_explanation"):
        print(f"\n  AI Explanation:")
        for line in d["llm_explanation"].split("\n")[:8]:
            print(f"    {line}")
    print(border)


def main():
    _ensure_utf8_console()
    print(BANNER)
    print(f"  Timestamp : {datetime.now().strftime('%d %b %Y %H:%M:%S')}")
    print(f"  Mode      : MOCK DATA (set .env keys for live feed)")
    print(f"  Instruments: {', '.join(DEFAULT_INSTRUMENTS)}")
    print()

    pipeline = TradingPipeline(enable_alerts=False, enable_llm=True)
    setups   = pipeline.run_all(list(DEFAULT_INSTRUMENTS))

    if not setups:
        print("  No valid setups generated (market neutral or R:R insufficient)")
    else:
        for s in setups:
            print_setup(s)

    print("\n  ✅ Demo complete. Run `streamlit run ui/dashboard.py` for the full UI.\n")


if __name__ == "__main__":
    main()
