# backend/app/analytics/sensors/options_snapshots.py
"""
Options Chain Point-in-Time Snapshot Logger
===========================================
Uses MIMIR's existing `options_data.py` (`YFinanceOptionsProvider`) to persist
one daily snapshot per liquid US ticker into `mimir_options_snapshots`:
  - ATM implied volatility (nearest liquid expiry targeting ~21-35 DTE)
  - Put / Call volume ratio
  - Put / Call open-interest ratio
  - Approximate 25-delta IV skew (OTM put IV - OTM call IV around +-5% moneyness)

Synthetic fallback data is intentionally NOT persisted so Ultimatrix never
trains on fake options prices.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from ...config import get_settings
from ...database import get_db_connection
from ..options_data import OptionContract, OptionsChain, YFinanceOptionsProvider
from .schema import ensure_sensor_schema

logger = logging.getLogger(__name__)
settings = get_settings()

# Default liquid universe for daily options snapshots (plus Polymarket equities & ETFs)
DEFAULT_OPTIONS_UNIVERSE: List[str] = [
    "SPY", "QQQ", "IWM", "TLT", "GLD", "USO",
    "NVDA", "TSLA", "META", "AAPL", "MSFT", "AMZN", "GOOGL", "PLTR", "AMD", "AVGO",
    "SMH", "XLK", "XLF", "XLE", "XLI", "XLV", "XLY", "XLP", "XLU", "XLB", "XLC",
]


def _pick_target_expiry(chain: OptionsChain, target_dte: int = 28) -> Optional[Any]:
    if not chain.expirations:
        return None
    today = datetime.now(timezone.utc).date()
    future = [e for e in chain.expirations if (e - today).days >= 7]
    pool = future if future else chain.expirations
    return min(pool, key=lambda e: abs((e - today).days - target_dte))


def _nearest_contract(contracts: List[OptionContract], target_strike: float, min_iv: float = 0.01) -> Optional[OptionContract]:
    valid = [c for c in contracts if c.implied_volatility and c.implied_volatility >= min_iv]
    if not valid:
        return None
    return min(valid, key=lambda c: abs(c.strike - target_strike))


def summarize_options_chain(chain: OptionsChain, target_dte: int = 28) -> Optional[Dict[str, Any]]:
    """
    Reduces an OptionsChain object to a compact daily snapshot dict.
    Pure function — safe for unit tests.
    """
    spot = float(chain.underlying_price or 0.0)
    if spot <= 0:
        return None
    exp = _pick_target_expiry(chain, target_dte=target_dte)
    if exp is None:
        return None

    calls = chain.calls.get(exp) or []
    puts = chain.puts.get(exp) or []
    if not calls and not puts:
        return None

    call_vol = sum(max(0, int(c.volume or 0)) for c in calls)
    put_vol = sum(max(0, int(p.volume or 0)) for p in puts)
    call_oi = sum(max(0, int(c.open_interest or 0)) for c in calls)
    put_oi = sum(max(0, int(p.open_interest or 0)) for p in puts)

    pc_vol_ratio = (put_vol / call_vol) if call_vol > 0 else None
    pc_oi_ratio = (put_oi / call_oi) if call_oi > 0 else None

    atm_call = _nearest_contract(calls, spot)
    atm_put = _nearest_contract(puts, spot)
    atm_ivs = [c.implied_volatility for c in (atm_call, atm_put) if c is not None and math.isfinite(c.implied_volatility)]
    atm_iv = (sum(atm_ivs) / len(atm_ivs)) if atm_ivs else None

    # Approximate 25d skew: OTM put (~95% strike) minus OTM call (~105% strike)
    otm_put = _nearest_contract(puts, spot * 0.95)
    otm_call = _nearest_contract(calls, spot * 1.05)
    iv_skew = None
    if otm_put is not None and otm_call is not None:
        iv_skew = otm_put.implied_volatility - otm_call.implied_volatility

    dte = None
    if calls:
        dte = int(calls[0].days_to_expiry)
    elif puts:
        dte = int(puts[0].days_to_expiry)

    return {
        "ticker": chain.ticker.upper(),
        "underlying_price": round(spot, 4),
        "expiry_date": exp,
        "days_to_expiry": dte,
        "atm_iv": round(atm_iv, 6) if atm_iv is not None else None,
        "put_call_vol_ratio": round(pc_vol_ratio, 4) if pc_vol_ratio is not None else None,
        "put_call_oi_ratio": round(pc_oi_ratio, 4) if pc_oi_ratio is not None else None,
        "iv_skew_25d_approx": round(iv_skew, 6) if iv_skew is not None else None,
        "total_volume": int(call_vol + put_vol),
        "total_oi": int(call_oi + put_oi),
        "source": "YFINANCE",
    }


def collect_options_snapshots(
    tickers: Optional[List[str]] = None,
    conn=None,
    provider: Optional[YFinanceOptionsProvider] = None,
) -> Dict[str, Any]:
    """
    Fetches targeted expiries (~28 DTE) via real yfinance options chains and
    stores one snapshot row per ticker. Skips tickers that fail or return empty.
    """
    universe = [t.strip().upper() for t in (tickers or DEFAULT_OPTIONS_UNIVERSE) if t]
    prov = provider or YFinanceOptionsProvider()
    as_of = datetime.now(timezone.utc)

    collected: List[Dict[str, Any]] = []
    errors: List[str] = []

    for tk in universe:
        try:
            chain = prov.fetch_targeted_chain(tk, target_days_list=[28])
            row = summarize_options_chain(chain, target_dte=28)
            if row and (row["atm_iv"] is not None or row["total_oi"] > 0):
                collected.append(row)
        except Exception as e:
            errors.append(f"{tk}:{type(e).__name__}")
            logger.debug(f"[OPT_SNAPSHOT] {tk} skipped: {e}")

    if not collected:
        return {"rows": 0, "errors": len(errors), "as_of": as_of.isoformat()}

    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True
    ensure_sensor_schema(conn)
    s = settings.mimir_schema
    cur = conn.cursor()
    try:
        for r in collected:
            cur.execute(f"""
                INSERT INTO {s}.mimir_options_snapshots
                    (as_of_ts, ticker, underlying_price, expiry_date, days_to_expiry,
                     atm_iv, put_call_vol_ratio, put_call_oi_ratio, iv_skew_25d_approx,
                     total_volume, total_oi, source)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, (
                as_of, r["ticker"], r["underlying_price"], r["expiry_date"], r["days_to_expiry"],
                r["atm_iv"], r["put_call_vol_ratio"], r["put_call_oi_ratio"], r["iv_skew_25d_approx"],
                r["total_volume"], r["total_oi"], r["source"],
            ))
        conn.commit()
        return {"rows": len(collected), "errors": len(errors), "as_of": as_of.isoformat()}
    except Exception as e:
        conn.rollback()
        logger.warning(f"[OPT_SNAPSHOT] persist error: {e}")
        return {"rows": 0, "error": str(e)}
    finally:
        cur.close()
        if close_conn:
            conn.close()


def get_latest_options_state(
    ticker: Optional[str] = None,
    as_of: Optional[datetime] = None,
    max_age_days: int = 7,
    conn=None,
) -> Dict[str, Dict[str, Any]]:
    """
    Point-in-time reader returning `{TICKER: snapshot_dict}` for rows with
    `as_of_ts <= as_of` and within `max_age_days`. Never calls yfinance.
    """
    cutoff = as_of or datetime.now(timezone.utc)
    floor_ts = cutoff - timedelta(days=max_age_days)
    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True
    s = settings.mimir_schema
    cur = conn.cursor()
    out: Dict[str, Dict[str, Any]] = {}
    try:
        if ticker:
            cur.execute(f"""
                SELECT DISTINCT ON (ticker)
                       ticker, as_of_ts, underlying_price, expiry_date, days_to_expiry,
                       atm_iv, put_call_vol_ratio, put_call_oi_ratio, iv_skew_25d_approx,
                       total_volume, total_oi
                FROM {s}.mimir_options_snapshots
                WHERE ticker = %s AND as_of_ts <= %s AND as_of_ts >= %s
                ORDER BY ticker, as_of_ts DESC
            """, (ticker.strip().upper(), cutoff, floor_ts))
        else:
            cur.execute(f"""
                SELECT DISTINCT ON (ticker)
                       ticker, as_of_ts, underlying_price, expiry_date, days_to_expiry,
                       atm_iv, put_call_vol_ratio, put_call_oi_ratio, iv_skew_25d_approx,
                       total_volume, total_oi
                FROM {s}.mimir_options_snapshots
                WHERE as_of_ts <= %s AND as_of_ts >= %s
                ORDER BY ticker, as_of_ts DESC
            """, (cutoff, floor_ts))
        for row in cur.fetchall():
            tk, ts, spot, exp, dte, iv, pc_v, pc_oi, skew, vol, oi = row
            out[tk] = {
                "ticker": tk,
                "as_of_ts": ts.isoformat() if ts else None,
                "underlying_price": spot,
                "expiry_date": exp.isoformat() if exp else None,
                "days_to_expiry": dte,
                "atm_iv": iv,
                "put_call_vol_ratio": pc_v,
                "put_call_oi_ratio": pc_oi,
                "iv_skew_25d_approx": skew,
                "total_volume": vol,
                "total_oi": oi,
            }
    except Exception as e:
        try:
            conn.rollback()
        except Exception:
            pass
        logger.debug(f"[OPT_SNAPSHOT] read note: {e}")
    finally:
        cur.close()
        if close_conn:
            conn.close()
    return out


def get_options_deltas(ticker: str, days: int = 3, as_of: Optional[datetime] = None, conn=None) -> Dict[str, Optional[float]]:
    """Returns 3-day change in ATM IV and P/C OI ratio strictly <= `as_of`."""
    cutoff = as_of or datetime.now(timezone.utc)
    past = cutoff - timedelta(days=days)
    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True
    s = settings.mimir_schema
    cur = conn.cursor()
    res: Dict[str, Optional[float]] = {"iv_change": None, "pc_oi_change": None}
    try:
        def _at(ts):
            cur.execute(f"""
                SELECT atm_iv, put_call_oi_ratio
                FROM {s}.mimir_options_snapshots
                WHERE ticker = %s AND as_of_ts <= %s AND as_of_ts >= %s
                ORDER BY as_of_ts DESC LIMIT 1
            """, (ticker.strip().upper(), ts, ts - timedelta(days=3)))
            return cur.fetchone()

        a, b = _at(cutoff), _at(past)
        if a and b:
            if a[0] is not None and b[0] is not None:
                res["iv_change"] = float(a[0]) - float(b[0])
            if a[1] is not None and b[1] is not None:
                res["pc_oi_change"] = float(a[1]) - float(b[1])
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
    finally:
        cur.close()
        if close_conn:
            conn.close()
    return res
