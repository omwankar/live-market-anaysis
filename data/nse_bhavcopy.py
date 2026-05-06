"""
data/nse_bhavcopy.py
───────────────────
Fetch and parse NSE F&O bhavcopy (EOD) to derive options OI snapshots.

This provides REAL options OI, but it's end-of-day (not intraday).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, date
import io
import zipfile
from typing import Optional

import pandas as pd
import requests

from core.models import OptionsIntelligence, StrikeData
from core.logger import logger
from config.settings import DATA_REQUEST_TIMEOUT_SECS


_MONTH = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def _bhavcopy_url(d: date) -> str:
    yyyy = d.strftime("%Y")
    mmm = _MONTH[d.month - 1]
    ddmmmyyyy = d.strftime("%d") + mmm + d.strftime("%Y")
    # Example:
    # https://archives.nseindia.com/content/historical/DERIVATIVES/2026/MAR/fo27MAR2026bhav.csv.zip
    return f"https://archives.nseindia.com/content/historical/DERIVATIVES/{yyyy}/{mmm}/fo{ddmmmyyyy}bhav.csv.zip"

def _udiff_fo_url(d: date) -> str:
    # Example:
    # https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_20260505_F_0000.csv.zip
    ymd = d.strftime("%Y%m%d")
    return f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"


def _download_zip(url: str) -> bytes:
    headers = {
        # NSE sometimes blocks empty UA.
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123 Safari/537.36",
        "Accept": "*/*",
        "Connection": "keep-alive",
    }
    r = requests.get(url, timeout=DATA_REQUEST_TIMEOUT_SECS, headers=headers)
    r.raise_for_status()
    return r.content


def _read_bhavcopy_csv(zip_bytes: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        # Usually a single CSV.
        name = zf.namelist()[0]
        raw = zf.read(name)
    # NSE csv has header row with uppercase columns.
    return pd.read_csv(io.BytesIO(raw))


def _nearest_expiry(df: pd.DataFrame, as_of: date) -> Optional[str]:
    # EXPIRY_DT typically like "27-MAR-2026"
    expiries = pd.to_datetime(df["EXPIRY_DT"], errors="coerce").dropna().dt.date.unique()
    expiries = sorted([e for e in expiries if e >= as_of])
    if not expiries:
        return None
    return expiries[0].strftime("%d-%b-%Y").upper()


def load_options_oi_eod(instrument: str, ltp: float, as_of: datetime) -> Optional[OptionsIntelligence]:
    """
    Returns OptionsIntelligence derived from NSE F&O bhavcopy for the nearest expiry.
    This is EOD OI for that date. If not available, returns None.
    """
    sym_map = {"NIFTY": "NIFTY", "BANKNIFTY": "BANKNIFTY", "FINNIFTY": "FINNIFTY"}
    sym = sym_map.get(instrument, instrument)
    as_of_date = as_of.date()

    # Prefer UDiFF common bhavcopy final (current NSE format).
    df = None
    last_err = None
    for url in (_udiff_fo_url(as_of_date), _bhavcopy_url(as_of_date)):
        try:
            zip_bytes = _download_zip(url)
            df = _read_bhavcopy_csv(zip_bytes)
            break
        except Exception as exc:
            last_err = exc
            df = None

    if df is None:
        logger.debug(f"NSE bhavcopy not available for {as_of_date}: {last_err}")
        return None

    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    strikes: list[StrikeData] = []
    expiry: Optional[str] = None

    if "TckrSymb" in df.columns and "OptnTp" in df.columns:
        # UDiFF format
        df = df[df["TckrSymb"].astype(str).str.upper() == sym]
        df = df[df["OptnTp"].astype(str).str.upper().isin(["CE", "PE"])]
        if df.empty:
            return None

        df["XpryDt"] = pd.to_datetime(df["XpryDt"], errors="coerce")
        df = df[df["XpryDt"].notna()]
        expiries = sorted([d for d in df["XpryDt"].dt.date.unique() if d >= as_of_date])
        if not expiries:
            return None
        expiry_date = expiries[0]
        expiry = expiry_date.strftime("%d-%b-%Y").upper()
        df = df[df["XpryDt"].dt.date == expiry_date]

        step = 50 if instrument == "NIFTY" else 100
        atm = round(ltp / step) * step

        df["StrkPric"] = pd.to_numeric(df["StrkPric"], errors="coerce")
        df["OpnIntrst"] = pd.to_numeric(df.get("OpnIntrst"), errors="coerce").fillna(0)
        df["TtlTradgVol"] = pd.to_numeric(df.get("TtlTradgVol"), errors="coerce").fillna(0)
        df["SttlmPric"] = pd.to_numeric(df.get("SttlmPric"), errors="coerce").fillna(0)

        for k in range(-10, 11):
            sp = float(atm + step * k)
            sub = df[df["StrkPric"] == sp]
            if sub.empty:
                continue
            ce = sub[sub["OptnTp"].astype(str).str.upper() == "CE"]
            pe = sub[sub["OptnTp"].astype(str).str.upper() == "PE"]

            strikes.append(
                StrikeData(
                    strike=sp,
                    call_oi=float(ce["OpnIntrst"].sum()) if not ce.empty else 0.0,
                    put_oi=float(pe["OpnIntrst"].sum()) if not pe.empty else 0.0,
                    call_iv=0.0,
                    put_iv=0.0,
                    call_ltp=float(ce["SttlmPric"].mean()) if not ce.empty else 0.0,
                    put_ltp=float(pe["SttlmPric"].mean()) if not pe.empty else 0.0,
                    call_volume=float(ce["TtlTradgVol"].sum()) if not ce.empty else 0.0,
                    put_volume=float(pe["TtlTradgVol"].sum()) if not pe.empty else 0.0,
                )
            )
    else:
        # Legacy OPTIDX format (older archives)
        df.columns = [c.strip().upper() for c in df.columns]
        if "INSTRUMENT" not in df.columns:
            return None

        df = df[(df["INSTRUMENT"].astype(str).str.upper() == "OPTIDX") & (df["SYMBOL"].astype(str).str.upper() == sym)]
        if df.empty:
            return None

        expiry = _nearest_expiry(df, as_of_date)
        if not expiry:
            return None

        df["EXPIRY_DT"] = pd.to_datetime(df["EXPIRY_DT"], errors="coerce")
        exp_dt = pd.to_datetime(expiry, format="%d-%b-%Y", errors="coerce")
        df = df[df["EXPIRY_DT"].dt.date == exp_dt.date()]
        if df.empty:
            return None

        step = 50 if instrument == "NIFTY" else 100
        atm = round(ltp / step) * step

        df["STRIKE_PR"] = pd.to_numeric(df["STRIKE_PR"], errors="coerce")
        df["OPEN_INT"] = pd.to_numeric(df.get("OPEN_INT"), errors="coerce").fillna(0)
        df["CONTRACTS"] = pd.to_numeric(df.get("CONTRACTS"), errors="coerce").fillna(0)
        df["SETTLE_PR"] = pd.to_numeric(df.get("SETTLE_PR"), errors="coerce").fillna(0)

        for k in range(-10, 11):
            sp = float(atm + step * k)
            sub = df[df["STRIKE_PR"] == sp]
            if sub.empty:
                continue
            ce = sub[sub["OPTION_TYP"].astype(str).str.upper() == "CE"]
            pe = sub[sub["OPTION_TYP"].astype(str).str.upper() == "PE"]
            strikes.append(
                StrikeData(
                    strike=sp,
                    call_oi=float(ce["OPEN_INT"].sum()) if not ce.empty else 0.0,
                    put_oi=float(pe["OPEN_INT"].sum()) if not pe.empty else 0.0,
                    call_iv=0.0,
                    put_iv=0.0,
                    call_ltp=float(ce["SETTLE_PR"].mean()) if not ce.empty else 0.0,
                    put_ltp=float(pe["SETTLE_PR"].mean()) if not pe.empty else 0.0,
                    call_volume=float(ce["CONTRACTS"].sum()) if not ce.empty else 0.0,
                    put_volume=float(pe["CONTRACTS"].sum()) if not pe.empty else 0.0,
                )
            )

    if not strikes:
        return None

    total_call_oi = sum(s.call_oi for s in strikes)
    total_put_oi = sum(s.put_oi for s in strikes)
    pcr = round(total_put_oi / total_call_oi, 3) if total_call_oi else 0.0
    call_wall = max(strikes, key=lambda s: s.call_oi).strike
    put_wall = max(strikes, key=lambda s: s.put_oi).strike

    # Max pain is non-trivial; keep ATM as placeholder for now.
    max_pain = float(atm)

    return OptionsIntelligence(
        instrument=instrument,
        expiry=expiry or "",
        atm_strike=float(atm),
        pcr=pcr,
        max_pain=max_pain,
        call_oi_wall=float(call_wall),
        put_oi_wall=float(put_wall),
        total_call_oi=float(total_call_oi),
        total_put_oi=float(total_put_oi),
        strikes=strikes,
        timestamp=as_of,
    )

