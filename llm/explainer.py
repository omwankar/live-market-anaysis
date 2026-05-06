"""
llm/explainer.py
────────────────
LLM layer using Anthropic's Claude API.
Converts a structured TradeSetup into a natural-language explanation.

Design principles:
• Grounded — LLM is ONLY given the data we have; no hallucination path
• Concise  — system prompt instructs brevity and factual tone
• Safe     — explicitly instructed NOT to predict or promise outcomes
"""

import anthropic
from core.models import TradeSetup
from config.settings import (
    ANTHROPIC_API_KEY,
    LLM_MODEL,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    LLM_REQUIRED,
    DATA_REQUEST_TIMEOUT_SECS,
)
from core.logger import logger


_SYSTEM_PROMPT = """
You are a senior F&O trading analyst assistant for Indian markets (NIFTY/BANKNIFTY).
Your role is to explain a structured trade setup in clear, professional language.

Rules you MUST follow:
1. ONLY use the data provided — do not add external assumptions or predictions
2. Always mention that this is a decision-support tool, NOT a prediction engine
3. Explain EACH reason bullet with a one-line interpretation
4. Conclude with a brief risk note (e.g., market gaps, news risk)
5. Keep the total response under 250 words
6. Write in plain English suitable for an experienced retail F&O trader
7. Do NOT use phrases like "guaranteed", "will rise", "will fall"

Format:
- 2-sentence summary of the setup
- Bullet: key supporting signals (price action, OI, indicators)
- 1 sentence risk caveat
""".strip()


class LLMExplainer:

    def __init__(self):
        if not ANTHROPIC_API_KEY:
            if LLM_REQUIRED:
                raise RuntimeError(
                    "LLM_REQUIRED=true but ANTHROPIC_API_KEY is missing. "
                    "Set a valid ANTHROPIC_API_KEY (or set LLM_REQUIRED=false)."
                )
            logger.warning("ANTHROPIC_API_KEY not set — LLM explanations will be skipped")
            self._client = None
        else:
            # Add a conservative request timeout to reduce Streamlit rerun hangs.
            self._client = anthropic.Anthropic(
                api_key=ANTHROPIC_API_KEY,
                timeout=DATA_REQUEST_TIMEOUT_SECS,
            )

    def explain(self, setup: TradeSetup) -> str:
        """Generate a human-readable explanation for the trade setup."""
        if self._client is None:
            return self._fallback_explanation(setup)

        prompt = self._build_prompt(setup)
        try:
            response = self._client.messages.create(
                model=LLM_MODEL,
                max_tokens=LLM_MAX_TOKENS,
                temperature=LLM_TEMPERATURE,
                system=_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.content[0].text.strip()
            logger.debug(f"LLM explanation generated ({len(text)} chars)")
            return text
        except Exception as exc:
            logger.error(f"LLM call failed: {exc}")
            if LLM_REQUIRED:
                raise RuntimeError(
                    "LLM_REQUIRED=true but LLM call failed. "
                    "Check that your ANTHROPIC_API_KEY is valid and network access works."
                ) from exc
            return self._fallback_explanation(setup)

    # ── Private helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _build_prompt(setup: TradeSetup) -> str:
        ind = setup.indicators
        opt = setup.options

        indicator_block = ""
        if ind:
            indicator_block = f"""
Technical Indicators:
- Trend: {ind.trend.value}
- RSI: {ind.rsi}
- EMA9: {ind.ma9}, EMA21: {ind.ma21}, SMA50: {ind.ma50}
- VWAP: {ind.vwap}
- ATR: {ind.atr}
- Bollinger Bands: Upper={ind.bb_upper}, Lower={ind.bb_lower}
- Support: {ind.support}, Resistance: {ind.resistance}
- Prev Day High: {ind.prev_day_high}, Prev Day Low: {ind.prev_day_low}
""".strip()

        options_block = ""
        if opt:
            options_block = f"""
Options Data:
- PCR: {opt.pcr}
- ATM Strike: {opt.atm_strike}
- Call OI Wall (resistance): {opt.call_oi_wall}
- Put OI Wall (support): {opt.put_oi_wall}
- Max Pain: {opt.max_pain}
- Total Call OI: {opt.total_call_oi:,.0f}
- Total Put OI: {opt.total_put_oi:,.0f}
""".strip()

        reasons_block = "\n".join(f"- {r}" for r in setup.reasons[:10])

        return f"""
TRADE SETUP TO EXPLAIN:
═══════════════════════
Instrument : {setup.instrument}
Bias       : {setup.bias.value}
Entry Zone : {setup.entry_low:.0f} – {setup.entry_high:.0f}
Stop Loss  : {setup.stop_loss:.0f}
Target     : {setup.target:.0f}
R:R        : 1:{setup.risk_reward}
Confidence : {setup.confidence.value}

Signal Reasons:
{reasons_block}

{indicator_block}

{options_block}

Please explain this setup in a clear, professional tone following the system instructions.
""".strip()

    @staticmethod
    def _fallback_explanation(setup: TradeSetup) -> str:
        """Rule-based explanation when LLM is unavailable."""
        entry = f"{setup.entry_low:.0f}–{setup.entry_high:.0f}"
        top3  = "\n".join(f"  • {r}" for r in setup.reasons[:4])
        return (
            f"**{setup.instrument} — {setup.bias.value} Setup** "
            f"(Confidence: {setup.confidence.value})\n\n"
            f"Entry Zone: {entry} | SL: {setup.stop_loss:.0f} | "
            f"Target: {setup.target:.0f} | R:R 1:{setup.risk_reward}\n\n"
            f"Key signals:\n{top3}\n\n"
            f"⚠️ This is a decision-support tool. Always apply your own judgement "
            f"and trade within your risk parameters."
        )
