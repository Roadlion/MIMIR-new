# backend/app/analytics/sensors/polymarket_snapshots.py
"""
Polymarket Point-in-Time Snapshot Logger
========================================
Persists the data MIMIR already fetches live (FOMC distribution, US recession
odds, per-asset strike-ladder dislocations) into `mimir_polymarket_snapshots`
so backtests and Ultimatrix can learn from it with zero lookahead.

Readers in this module NEVER call Polymarket — they read stored snapshots only.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from ...config import get_settings
from ...database import get_db_connection
from .schema import ensure_sensor_schema

logger = logging.getLogger(__name__)
settings = get_settings()

MACRO_KEY = "_MACRO"

_READ_LOCK = threading.Lock()
_LATEST_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}
LATEST_CACHE_TTL_SEC = 120


def _f(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        x = float(v)
        return x if x == x else None  # NaN guard
    except (TypeError, ValueError):
        return None


def _build_rows(cross_payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flattens a `scan_cross_market_mt5_signals` payload into snapshot rows."""
    rows: List[Dict[str, Any]] = []
    macro = cross_payload.get("macro_pulse") or {}
    fomc = macro.get("fomc") or {}
    rec = macro.get("recession") or {}

    meeting = None
    try:
        if macro.get("fomc_meeting_date"):
            meeting = date.fromisoformat(str(macro["fomc_meeting_date"])[:10])
    except Exception:
        meeting = None

    rows.append({
        "row_type": "MACRO",
        "ticker": MACRO_KEY,
        "asset_class": "MACRO",
        "fomc_meeting_date": meeting,
        "fomc_expected_bps": _f(fomc.get("expected_bps")),
        "fomc_shock_24h_bps": _f(fomc.get("delta_24h_bps")),
        "fomc_hawkish_prob": _f(fomc.get("hawkish_prob")),
        "fomc_dovish_prob": _f(fomc.get("dovish_prob")),
        "recession_prob": _f(rec.get("yes_prob")),
        "recession_delta_24h": _f(rec.get("delta_24h")),
        "macro_regime": macro.get("macro_regime"),
        "bull_disloc": None,
        "n_markets": len(fomc.get("buckets") or []),
        "sample_volume": _f(fomc.get("total_volume")),
        "min_days_rem": None,
        "direction": None,
        "raw_json": {
            "summary": macro.get("summary"),
            "gold_bias": macro.get("gold_bias"),
            "spx_bias": macro.get("spx_bias"),
            "buckets": [
                {"bps": b.get("bps"), "p": b.get("norm_prob"), "d24": b.get("delta_24h")}
                for b in (fomc.get("buckets") or [])
            ],
            "recession_question": rec.get("question"),
        },
    })

    universe = cross_payload.get("universe") or {}
    for bucket in ("us_equities", "futures", "crypto"):
        for r in universe.get(bucket) or []:
            asset = str(r.get("asset") or "").upper()
            if not asset:
                continue
            strikes = r.get("strikes") or []
            days = [int(s.get("days_rem")) for s in strikes if s.get("days_rem") is not None]
            rows.append({
                "row_type": "ASSET",
                "ticker": asset,
                "asset_class": r.get("asset_class"),
                "fomc_meeting_date": None,
                "fomc_expected_bps": None,
                "fomc_shock_24h_bps": None,
                "fomc_hawkish_prob": None,
                "fomc_dovish_prob": None,
                "recession_prob": None,
                "recession_delta_24h": None,
                "macro_regime": None,
                "bull_disloc": _f(r.get("weighted_bull_disloc")),
                "n_markets": int(r.get("n_markets") or 0),
                "sample_volume": _f(r.get("total_poly_volume")),
                "min_days_rem": min(days) if days else None,
                "direction": r.get("direction"),
                "raw_json": {
                    "validation_tier": r.get("validation_tier"),
                    "rationale": r.get("rationale"),
                    "spot": r.get("spot"),
                },
            })
    return rows


def collect_polymarket_snapshot(conn=None, cross_payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Fetches (or reuses) one live cross-market scan and appends it to the
    snapshot store. Returns {"rows": n, "macro_regime": ...}.
    """
    if cross_payload is None:
        from ..polymarket_cross_market import scan_cross_market_mt5_signals
        cross_payload = scan_cross_market_mt5_signals(force_refresh=True)

    rows = _build_rows(cross_payload or {})
    macro_row = rows[0] if rows else {}
    # Skip persisting an empty macro shell (e.g., Polymarket unreachable)
    has_signal = any(
        (r["row_type"] == "MACRO" and (r["fomc_expected_bps"] is not None or r["recession_prob"] is not None))
        or (r["row_type"] == "ASSET" and (r["n_markets"] or 0) > 0)
        for r in rows
    )
    if not has_signal:
        return {"rows": 0, "skipped": "no_polymarket_data"}

    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True
    ensure_sensor_schema(conn)
    s = settings.mimir_schema
    cur = conn.cursor()
    try:
        as_of = datetime.now(timezone.utc)
        for r in rows:
            cur.execute(f"""
                INSERT INTO {s}.mimir_polymarket_snapshots
                    (as_of_ts, row_type, ticker, asset_class, fomc_meeting_date,
                     fomc_expected_bps, fomc_shock_24h_bps, fomc_hawkish_prob, fomc_dovish_prob,
                     recession_prob, recession_delta_24h, macro_regime, bull_disloc,
                     n_markets, sample_volume, min_days_rem, direction, raw_json)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
            """, (
                as_of, r["row_type"], r["ticker"], r["asset_class"], r["fomc_meeting_date"],
                r["fomc_expected_bps"], r["fomc_shock_24h_bps"], r["fomc_hawkish_prob"], r["fomc_dovish_prob"],
                r["recession_prob"], r["recession_delta_24h"], r["macro_regime"], r["bull_disloc"],
                r["n_markets"], r["sample_volume"], r["min_days_rem"], r["direction"],
                json.dumps(r["raw_json"], default=str),
            ))
        conn.commit()
        with _READ_LOCK:
            _LATEST_CACHE["ts"] = 0.0
        return {"rows": len(rows), "macro_regime": macro_row.get("macro_regime"), "as_of": as_of.isoformat()}
    except Exception as e:
        conn.rollback()
        logger.warning(f"[PM_SNAPSHOT] persist error: {e}")
        return {"rows": 0, "error": str(e)}
    finally:
        cur.close()
        if close_conn:
            conn.close()


def get_polymarket_state(as_of: Optional[datetime] = None, max_age_hours: float = 6.0, conn=None) -> Dict[str, Any]:
    """
    Returns the latest macro row + per-asset rows with as_of_ts <= `as_of`
    (defaults to now) and no older than `max_age_hours`. Point-in-time safe.
    Shape: {"macro": {...} | None, "assets": {TICKER: {...}}, "as_of": iso}
    """
    use_cache = as_of is None
    now_mono = time.time()
    if use_cache:
        with _READ_LOCK:
            if _LATEST_CACHE["data"] is not None and now_mono - _LATEST_CACHE["ts"] < LATEST_CACHE_TTL_SEC:
                return _LATEST_CACHE["data"]

    cutoff = as_of or datetime.now(timezone.utc)
    floor_ts = cutoff - timedelta(hours=max_age_hours)
    out: Dict[str, Any] = {"macro": None, "assets": {}, "as_of": cutoff.isoformat()}

    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True
    s = settings.mimir_schema
    cur = conn.cursor()
    try:
        cur.execute(f"""
            SELECT DISTINCT ON (ticker)
                   ticker, row_type, as_of_ts, fomc_expected_bps, fomc_shock_24h_bps,
                   fomc_hawkish_prob, fomc_dovish_prob, recession_prob, recession_delta_24h,
                   macro_regime, bull_disloc, n_markets, sample_volume, direction, asset_class
            FROM {s}.mimir_polymarket_snapshots
            WHERE as_of_ts <= %s AND as_of_ts >= %s
            ORDER BY ticker, as_of_ts DESC
        """, (cutoff, floor_ts))
        for row in cur.fetchall():
            (tk, rtype, ts, exp_bps, shock, hawk, dove, rec_p, rec_d,
             regime, disloc, n_mk, vol, direction, aclass) = row
            if rtype == "MACRO":
                out["macro"] = {
                    "as_of_ts": ts.isoformat() if ts else None,
                    "fomc_expected_bps": exp_bps,
                    "fomc_shock_24h_bps": shock,
                    "fomc_hawkish_prob": hawk,
                    "fomc_dovish_prob": dove,
                    "recession_prob": rec_p,
                    "recession_delta_24h": rec_d,
                    "macro_regime": regime,
                }
            else:
                out["assets"][tk] = {
                    "as_of_ts": ts.isoformat() if ts else None,
                    "bull_disloc": disloc,
                    "n_markets": n_mk,
                    "sample_volume": vol,
                    "direction": direction,
                    "asset_class": aclass,
                }
    except Exception as e:
        try:
            conn.rollback()
        except Exception:
            pass
        logger.debug(f"[PM_SNAPSHOT] state read note: {e}")
    finally:
        cur.close()
        if close_conn:
            conn.close()

    if use_cache:
        with _READ_LOCK:
            _LATEST_CACHE["data"] = out
            _LATEST_CACHE["ts"] = now_mono
    return out


def get_polymarket_odds_drift(ticker: str = MACRO_KEY, days: int = 3, as_of: Optional[datetime] = None, conn=None) -> Dict[str, Optional[float]]:
    """Change in key PM values between `as_of` and `as_of - days` (event build-up)."""
    cutoff = as_of or datetime.now(timezone.utc)
    past = cutoff - timedelta(days=days)
    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True
    s = settings.mimir_schema
    cur = conn.cursor()
    res: Dict[str, Optional[float]] = {"expected_bps_drift": None, "recession_drift": None, "disloc_drift": None}
    try:
        def _at(ts):
            cur.execute(f"""
                SELECT fomc_expected_bps, recession_prob, bull_disloc
                FROM {s}.mimir_polymarket_snapshots
                WHERE ticker = %s AND as_of_ts <= %s AND as_of_ts >= %s
                ORDER BY as_of_ts DESC LIMIT 1
            """, (ticker, ts, ts - timedelta(hours=18)))
            return cur.fetchone()

        now_row, past_row = _at(cutoff), _at(past)
        if now_row and past_row:
            def _d(a, b):
                return (float(a) - float(b)) if (a is not None and b is not None) else None
            res = {
                "expected_bps_drift": _d(now_row[0], past_row[0]),
                "recession_drift": _d(now_row[1], past_row[1]),
                "disloc_drift": _d(now_row[2], past_row[2]),
            }
    except Exception as e:
        try:
            conn.rollback()
        except Exception:
            pass
        logger.debug(f"[PM_SNAPSHOT] drift read note: {e}")
    finally:
        cur.close()
        if close_conn:
            conn.close()
    return res
