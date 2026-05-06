"""
ui/dashboard.py
───────────────
Streamlit dashboard for the AI F&O Trading Assistant.
Run with: streamlit run ui/dashboard.py

Pages:
  • Live Analysis    — real-time setup generation per instrument
  • Options Chain    — OI heatmap + PCR chart
  • Backtest         — historical performance metrics
  • Trade Log        — past setups (in-session memory)
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import platform
import asyncio
from datetime import datetime

# Windows + Proactor event loop can spam ConnectionResetError (WinError 10054)
# when the browser reconnects/disconnects. Using Selector policy avoids this.
if platform.system() == "Windows":
    try:
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())  # type: ignore[attr-defined]
    except Exception:
        pass

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from core.pipeline import TradingPipeline
from backtest.engine import Backtester
from data.fetcher import get_fetcher
from config.settings import DEFAULT_INSTRUMENTS, LLM_REQUIRED, DATA_CACHE_TTL_SECS

def _install_css():
    st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@700;800&display=swap');

  :root {
    --bg:       #0a0e1a;
    --surface:  #111827;
    --border:   #1f2937;
    --call:     #00d084;
    --put:      #ff4b6e;
    --neutral:  #f59e0b;
    --text:     #e2e8f0;
    --muted:    #6b7280;
    --accent:   #6366f1;
  }

  .stApp { background: var(--bg); color: var(--text); }

  .metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 0.8rem;
  }
  .metric-label { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; }
  .metric-value { font-family: 'JetBrains Mono', monospace; font-size: 1.5rem; font-weight: 700; }

  .setup-card {
    background: var(--surface);
    border-left: 4px solid var(--accent);
    border-radius: 8px;
    padding: 1.5rem;
    margin: 1rem 0;
  }
  .setup-card.call { border-left-color: var(--call); }
  .setup-card.put  { border-left-color: var(--put); }

  .bias-pill {
    display: inline-block;
    padding: 0.25rem 0.8rem;
    border-radius: 20px;
    font-weight: 700;
    font-size: 0.85rem;
    letter-spacing: 0.05em;
  }
  .bias-call { background: rgba(0,208,132,0.15); color: var(--call); border: 1px solid var(--call); }
  .bias-put  { background: rgba(255,75,110,0.15); color: var(--put);  border: 1px solid var(--put); }
  .bias-neu  { background: rgba(245,158,11,0.15); color: var(--neutral); border: 1px solid var(--neutral); }

  .reason-item { font-size: 0.88rem; margin: 0.4rem 0; padding-left: 0.5rem; border-left: 2px solid var(--border); }

  h1, h2, h3 { font-family: 'Syne', sans-serif; }
  .sidebar-title { font-family: 'Syne', sans-serif; font-size: 1.1rem; font-weight: 800; }

  .stButton > button {
    background: var(--accent);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 0.5rem 1.5rem;
  }
  .stButton > button:hover { background: #4f52d6; }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# Cached resources
# ════════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def _get_pipeline() -> TradingPipeline:
    # Resource cache prevents re-instantiation on every Streamlit rerun.
    return TradingPipeline(enable_alerts=False, enable_llm=True)

@st.cache_resource
def _get_fetcher():
    return get_fetcher()


# ════════════════════════════════════════════════════════════════════════════════
# Helper — render a single setup card (used in Live Analysis)
# ════════════════════════════════════════════════════════════════════════════════
def _render_setup_card(setup):
    d        = setup.to_dict()
    if d["bias"] == "CALL":
        bias_cls = "call"
    elif d["bias"] == "PUT":
        bias_cls = "put"
    else:
        bias_cls = "neu"

    conf_col = {"Low": "#f59e0b", "Medium": "#6366f1", "High": "#00d084"}.get(d["confidence"], "#e2e8f0")
    reasons_html = "".join(f'<div class="reason-item">{r}</div>' for r in d["reasons"][:8])
    analysis = d.get("analysis") or {}
    micro_items = []
    if analysis.get("trend"):
        micro_items.append(f"Trend: {analysis['trend']}")
    if analysis.get("volume_ratio") is not None:
        micro_items.append(f"Vol/Avg: {analysis['volume_ratio']:.2f}")
    if analysis.get("candle_pattern"):
        micro_items.append(f"Pattern: {analysis['candle_pattern']}")
    if analysis.get("pcr") is not None:
        micro_items.append(f"PCR: {analysis['pcr']:.2f}")
    micro_html = " · ".join(micro_items[:4])

    st.markdown(f"""
<div class="setup-card {bias_cls}">
  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:1.2rem">
    <div>
      <span style="font-family:'Syne',sans-serif; font-size:1.3rem; font-weight:800">{d['instrument']}</span>
      &nbsp;
      <span class="bias-pill bias-{bias_cls}">{d['bias']}</span>
    </div>
    <div style="text-align:right">
      <div style="font-size:0.75rem; color:var(--muted)">CONFIDENCE</div>
      <div style="font-weight:700; color:{conf_col}">{d['confidence']}</div>
    </div>
  </div>

  <div style="color:var(--muted); font-size:0.85rem; margin:-0.6rem 0 1.0rem 0">
    {micro_html}
  </div>

  <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:1.2rem; margin-bottom:1.2rem">
    <div class="metric-card">
      <div class="metric-label">Entry Zone</div>
      <div class="metric-value">{d['entry_zone']}</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Stop Loss</div>
      <div class="metric-value" style="color:var(--put)">{d['stop_loss']}</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Target</div>
      <div class="metric-value" style="color:var(--call)">{d['target']}</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Risk : Reward</div>
      <div class="metric-value">{d['risk_reward']}</div>
    </div>
  </div>

  <div style="margin-bottom:1rem">
    <div style="font-size:0.8rem; color:var(--muted); margin-bottom:0.4rem; text-transform:uppercase; letter-spacing:0.06em">Signal Reasons</div>
    {reasons_html}
  </div>

  <details>
    <summary style="cursor:pointer; color:var(--accent); font-size:0.9rem">🤖 AI Explanation</summary>
    <div style="margin-top:0.8rem; font-size:0.9rem; line-height:1.7; color:var(--text); background:rgba(0,0,0,0.3); padding:1rem; border-radius:8px">
      {d.get('llm_explanation') or '<em>AI explanation unavailable</em>'}
    </div>
  </details>
</div>
""", unsafe_allow_html=True)


@st.cache_data(ttl=DATA_CACHE_TTL_SECS, show_spinner=False)
def _get_candles_cached(instrument: str, days: int):
    fetcher = _get_fetcher()
    return fetcher.get_candles(instrument, days=days)

@st.cache_data(ttl=DATA_CACHE_TTL_SECS, show_spinner=False)
def _get_snapshot_cached(instrument: str):
    fetcher = _get_fetcher()
    return fetcher.get_snapshot(instrument)

@st.cache_data(ttl=DATA_CACHE_TTL_SECS, show_spinner=False)
def _get_options_chain_cached(instrument: str, ltp: float):
    fetcher = _get_fetcher()
    return fetcher.get_options_chain(instrument, ltp)


def _render_status_panel():
    fetcher = _get_fetcher()
    status = getattr(fetcher, "status", None)
    if callable(status):
        s = fetcher.status()
        mode = s.get("mode", "unknown")
        st.caption(f"Data mode: **{mode}**")
        if s.get("last_error"):
            st.caption(f"Last data error: `{s['last_error']}`")
        if s.get("kite_user"):
            st.caption(f"Kite user: `{s['kite_user']}`")
    else:
        st.caption("Data mode: **unknown**")

    if LLM_REQUIRED:
        st.caption("LLM: **required**")
    else:
        st.caption("LLM: optional")


def _app():
    # ── Page config ────────────────────────────────────────────────────────────
    st.set_page_config(
        page_title="AI F&O Trading Assistant",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    _install_css()

    # ── Session state ─────────────────────────────────────────────────────────
    if "trade_log" not in st.session_state:
        st.session_state.trade_log = []

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown('<div class="sidebar-title">📈 AI F&O Assistant</div>', unsafe_allow_html=True)
        st.caption("Indian Markets — NIFTY / BANKNIFTY")
        st.divider()

        _render_status_panel()
        st.divider()

        page = st.radio(
            "Navigation",
            ["🎯 Live Analysis", "📊 Options Chain", "🔁 Backtest", "📋 Trade Log"],
            label_visibility="collapsed",
        )

        st.divider()
        st.caption("Instruments")
        selected_instruments = st.multiselect(
            "Select",
            options=list(DEFAULT_INSTRUMENTS),
            default=DEFAULT_INSTRUMENTS,
            label_visibility="collapsed",
        )

        st.divider()
        st.caption("⚠️ Decision support only. Not financial advice.")

    pipeline = _get_pipeline()

    # ════════════════════════════════════════════════════════════════════════════
    # PAGE 1 — LIVE ANALYSIS
    # ════════════════════════════════════════════════════════════════════════════
    if page == "🎯 Live Analysis":
        st.title("Live Market Analysis")
        st.caption(f"Last updated: {datetime.now().strftime('%d %b %Y %H:%M:%S')}")

        col_run, _ = st.columns([1, 4])
        with col_run:
            run_btn = st.button("▶ Run Analysis", use_container_width=True)

        if run_btn:
            if not selected_instruments:
                st.warning("Select at least one instrument")
            else:
                with st.spinner("Analysing market data…"):
                    setups = pipeline.run_all(selected_instruments)
                    for s in setups:
                        st.session_state.trade_log.append(s.to_dict())

                if not setups:
                    st.info("No valid setups generated — market conditions neutral or insufficient R:R.")
                else:
                    for setup in setups:
                        _render_setup_card(setup)

        # ── Mini price charts ──────────────────────────────────────────────────
        st.divider()
        st.subheader("Price Charts")
        chart_cols = st.columns(len(selected_instruments) if selected_instruments else 1)
        for idx, instr in enumerate(selected_instruments):
            with chart_cols[idx]:
                df = _get_candles_cached(instr, days=3)
                df_daily = df.tail(78)  # last session
                fig = go.Figure(go.Candlestick(
                    x=df_daily["timestamp"],
                    open=df_daily["open"], high=df_daily["high"],
                    low=df_daily["low"],   close=df_daily["close"],
                    increasing_line_color="#00d084",
                    decreasing_line_color="#ff4b6e",
                    name=instr,
                ))
                fig.update_layout(
                    title=instr, height=280,
                    paper_bgcolor="#111827", plot_bgcolor="#111827",
                    font=dict(color="#e2e8f0"),
                    xaxis=dict(showgrid=False, rangeslider=dict(visible=False)),
                    yaxis=dict(showgrid=True, gridcolor="#1f2937"),
                    margin=dict(l=10, r=10, t=40, b=10),
                )
                st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 2 — OPTIONS CHAIN
# ════════════════════════════════════════════════════════════════════════════════
    elif page == "📊 Options Chain":
        st.title("Options Chain Intelligence")

        instr_sel = st.selectbox("Instrument", selected_instruments or ["NIFTY"])
        snap      = _get_snapshot_cached(instr_sel)
        opts      = _get_options_chain_cached(instr_sel, snap.ltp)

        # ── PCR + Summary ─────────────────────────────────────────────────────
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("LTP",          f"{snap.ltp:,.0f}")
        c2.metric("PCR (OI)",     f"{opts.pcr:.3f}",  delta="Bullish" if opts.pcr > 1.2 else "Bearish")
        c3.metric("ATM Strike",   f"{opts.atm_strike:,.0f}")
        c4.metric("Call OI Wall", f"{opts.call_oi_wall:,.0f}")
        c5.metric("Put OI Wall",  f"{opts.put_oi_wall:,.0f}")

        # ── OI Bar Chart ──────────────────────────────────────────────────────
        st.subheader("Open Interest by Strike")
        strikes_df = pd.DataFrame([{
            "Strike":   s.strike,
            "Call OI":  s.call_oi / 1e6,
            "Put OI":   s.put_oi  / 1e6,
        } for s in opts.strikes])

        fig_oi = go.Figure()
        fig_oi.add_bar(
            x=strikes_df["Strike"], y=strikes_df["Call OI"],
            name="Call OI", marker_color="#ff4b6e", opacity=0.8,
        )
        fig_oi.add_bar(
            x=strikes_df["Strike"], y=strikes_df["Put OI"],
            name="Put OI",  marker_color="#00d084", opacity=0.8,
        )
        fig_oi.add_vline(x=snap.ltp, line_dash="dash", line_color="#f59e0b",
                         annotation_text=f"LTP {snap.ltp:.0f}")
        fig_oi.update_layout(
            barmode="overlay", height=380,
            paper_bgcolor="#111827", plot_bgcolor="#111827",
            font=dict(color="#e2e8f0"),
            xaxis_title="Strike", yaxis_title="OI (Millions)",
            legend=dict(bgcolor="#1f2937"),
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig_oi, use_container_width=True)

        # ── IV Skew ───────────────────────────────────────────────────────────
        st.subheader("IV Skew")
        iv_df = pd.DataFrame([{
            "Strike":  s.strike,
            "Call IV": s.call_iv,
            "Put IV":  s.put_iv,
        } for s in opts.strikes])
        fig_iv = px.line(iv_df, x="Strike", y=["Call IV", "Put IV"],
                         color_discrete_sequence=["#ff4b6e", "#00d084"])
        fig_iv.update_layout(
            height=260,
            paper_bgcolor="#111827", plot_bgcolor="#111827",
            font=dict(color="#e2e8f0"),
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_iv, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 3 — BACKTEST
# ════════════════════════════════════════════════════════════════════════════════
    elif page == "🔁 Backtest":
        st.title("Strategy Backtester")
        st.caption("Walk-forward backtest on mock data — replace with real Kite data for production results")

        bcol1, bcol2 = st.columns([1, 1])
        with bcol1:
            bt_instr = st.selectbox("Instrument", selected_instruments or ["NIFTY"])
        with bcol2:
            bt_days  = st.slider("Lookback days", 10, 60, 20)

        if st.button("▶ Run Backtest"):
            with st.spinner(f"Backtesting {bt_instr} over {bt_days} days…"):
                bt = Backtester()
                st.session_state["backtest_summary"] = bt.run(bt_instr, bt_days)

        summary = st.session_state.get("backtest_summary")
        if summary:
            # ── Metrics ───────────────────────────────────────────────────────
            mc1, mc2, mc3, mc4, mc5 = st.columns(5)
            mc1.metric("Total Trades",   summary.total_trades)
            mc2.metric("Win Rate",        f"{summary.win_rate}%")
            mc3.metric("Total P&L (₹)",  f"{summary.total_pnl:,.0f}")
            mc4.metric("Profit Factor",   summary.profit_factor)
            mc5.metric("Max Drawdown",    f"₹{summary.max_drawdown:,.0f}")

            # ── Cumulative PnL ────────────────────────────────────────────────
            if summary.trades:
                pnl_series  = [t.pnl for t in summary.trades]
                cum_pnl     = [sum(pnl_series[:i+1]) for i in range(len(pnl_series))]
                dates        = [t.date for t in summary.trades]
                fig_pnl = go.Figure(go.Scatter(
                    x=dates, y=cum_pnl, mode="lines+markers",
                    line=dict(color="#6366f1", width=2),
                    marker=dict(
                        color=["#00d084" if p > 0 else "#ff4b6e" for p in pnl_series],
                        size=6,
                    ),
                    fill="tozeroy", fillcolor="rgba(99,102,241,0.1)",
                ))
                fig_pnl.update_layout(
                    title="Cumulative P&L", height=300,
                    paper_bgcolor="#111827", plot_bgcolor="#111827",
                    font=dict(color="#e2e8f0"),
                    xaxis=dict(showgrid=False),
                    yaxis=dict(showgrid=True, gridcolor="#1f2937"),
                    margin=dict(l=10, r=10, t=40, b=10),
                )
                st.plotly_chart(fig_pnl, use_container_width=True)

                # ── Trade table ───────────────────────────────────────────────
                trade_rows = [{
                    "Date":     t.date.strftime("%Y-%m-%d %H:%M"),
                    "Bias":     t.bias.value,
                    "Entry":    t.entry,
                    "SL":       t.stop_loss,
                    "Target":   t.target,
                    "Outcome":  t.outcome,
                    "P&L (₹)": t.pnl,
                } for t in summary.trades]
                trade_df = pd.DataFrame(trade_rows)
                st.dataframe(
                    trade_df.style.map(
                        lambda v: "color: #00d084" if v == "WIN" else ("color: #ff4b6e" if v == "LOSS" else ""),
                        subset=["Outcome"]
                    ),
                    use_container_width=True,
                    height=300,
                )


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 4 — TRADE LOG
# ════════════════════════════════════════════════════════════════════════════════
    elif page == "📋 Trade Log":
        st.title("Trade Log (Session)")

        if not st.session_state.trade_log:
            st.info("No setups generated this session. Run the Live Analysis first.")
        else:
            for d in reversed(st.session_state.trade_log):
                if d["bias"] == "CALL":
                    bias_cls = "call"
                elif d["bias"] == "PUT":
                    bias_cls = "put"
                else:
                    bias_cls = "neu"
                bias_label = f'<span class="bias-pill bias-{bias_cls}">{d["bias"]}</span>'
                reasons_html = "".join(
                    f'<div class="reason-item">{r}</div>' for r in d["reasons"][:5]
                )
                st.markdown(f"""
<div class="setup-card {bias_cls}">
  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:1rem">
    <strong style="font-size:1.1rem">{d['instrument']}</strong>
    {bias_label}
    <span style="color:var(--muted); font-size:0.8rem">{d['timestamp'][:16]}</span>
  </div>
  <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:1rem; margin-bottom:1rem">
    <div><div class="metric-label">Entry Zone</div><div class="metric-value" style="font-size:1.1rem">{d['entry_zone']}</div></div>
    <div><div class="metric-label">Stop Loss</div><div class="metric-value" style="font-size:1.1rem; color:var(--put)">{d['stop_loss']}</div></div>
    <div><div class="metric-label">Target</div><div class="metric-value" style="font-size:1.1rem; color:var(--call)">{d['target']}</div></div>
    <div><div class="metric-label">R:R</div><div class="metric-value" style="font-size:1.1rem">{d['risk_reward']}</div></div>
  </div>
  <div style="margin-bottom:0.8rem">{reasons_html}</div>
  <details><summary style="cursor:pointer; color:var(--accent)">AI Explanation</summary>
    <div style="margin-top:0.5rem; font-size:0.9rem; line-height:1.6">{d.get('llm_explanation','—')}</div>
  </details>
</div>
""", unsafe_allow_html=True)

            if st.button("🗑 Clear Log"):
                st.session_state.trade_log = []
                st.rerun()


def main():
    try:
        _app()
    except Exception as exc:
        st.error("Dashboard crashed during render. Details below.")
        st.exception(exc)


if __name__ == "__main__":
    main()
