# backend/app/services/earnings_calendar.py
"""
MIMIR Earnings Calendar
========================
Fetches and maintains a local earnings calendar for all tracked tickers.
Uses yfinance as the primary source (free, no API key).

Table: yggdrasil.mimir_earnings_calendar
  ticker, earnings_date, earnings_time (BMO/AMC/TNS), estimated_eps,
  actual_eps, surprise_pct, confirmed, source, fetched_at

Public API:
  refresh_earnings_calendar(tickers)   → upserts upcoming dates
  get_upcoming_earnings(days_ahead=10) → list of {ticker, date, time}
  is_pre_earnings_window(ticker, min_days=3, max_days=10) → bool
  get_earnings_surprise(ticker)        → float | None (last surprise %)
"""

import logging
from datetime import datetime, timedelta, timezone, date
from typing import List, Dict, Optional

import yfinance as yf

from ..database import get_db_connection
from ..config import get_settings
from ..utils.ticker_validator import is_yfinance_compatible, filter_yfinance_tickers

logger = logging.getLogger(__name__)
settings = get_settings()
_SCHEMA = settings.mimir_schema


# ─────────────────────────────────────────────────────────────────────────────
# Table bootstrap
# ─────────────────────────────────────────────────────────────────────────────

def _ensure_table(conn):
    """Auto-create mimir_earnings_calendar if it doesn't exist."""
    try:
        cur = conn.cursor()
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {_SCHEMA}.mimir_earnings_calendar (
                id              SERIAL PRIMARY KEY,
                ticker          TEXT NOT NULL,
                company_name    TEXT,
                earnings_date   DATE NOT NULL,
                earnings_time   TEXT DEFAULT 'TNS',
                estimated_eps   FLOAT,
                actual_eps      FLOAT,
                surprise_pct    FLOAT,
                confirmed       BOOLEAN DEFAULT FALSE,
                source          TEXT DEFAULT 'yfinance',
                fetched_at      TIMESTAMPTZ DEFAULT NOW(),
                UNIQUE(ticker, earnings_date)
            )
        """)
        # Index for fast upcoming-earnings queries
        cur.execute(f"""
            CREATE INDEX IF NOT EXISTS idx_earnings_cal_date
            ON {_SCHEMA}.mimir_earnings_calendar(earnings_date)
        """)
        conn.commit()
        cur.close()
    except Exception as e:
        conn.rollback()
        logger.warning(f"[EARNINGS_CAL] Table ensure failed: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Data fetching
# ─────────────────────────────────────────────────────────────────────────────

def _is_equity_for_earnings(ticker: str) -> bool:
    """Reject crypto (-USD), futures (=F), forex (=X), and index (^) symbols that never have earnings."""
    t = (ticker or "").strip().upper()
    if not t or t.startswith("^") or "=" in t or "-" in t:
        return False
    return True


def _fetch_earnings_date_yf(ticker: str) -> Optional[Dict]:
    """
    Pulls the next earnings date for a ticker from yfinance.
    Returns None if unavailable or if ticker is not an equity.
    """
    if not _is_equity_for_earnings(ticker):
        return None
    yf_logger = logging.getLogger("yfinance")
    prev_level = yf_logger.level
    try:
        yf_logger.setLevel(logging.CRITICAL)
        info = yf.Ticker(ticker).calendar
        if info is None or (hasattr(info, "empty") and info.empty):
            return None

        # yfinance returns a DataFrame with columns like 'Earnings Date', 'EPS Estimate', etc.
        # Depending on yf version it can be a dict or a DataFrame.
        if hasattr(info, "to_dict"):
            info = info.to_dict()

        # Extract earnings date
        earnings_date_raw = None
        for key in ("Earnings Date", "Earnings Dates", "earnings_date"):
            if key in info:
                val = info[key]
                if hasattr(val, "__iter__") and not isinstance(val, str):
                    val = list(val)[0] if val else None
                earnings_date_raw = val
                break

        if earnings_date_raw is None:
            return None

        # Normalize to date
        if hasattr(earnings_date_raw, "date"):
            earnings_date = earnings_date_raw.date()
        elif isinstance(earnings_date_raw, str):
            earnings_date = datetime.strptime(earnings_date_raw[:10], "%Y-%m-%d").date()
        else:
            earnings_date = date.fromisoformat(str(earnings_date_raw)[:10])

        # Skip if already in the past (> 1 day ago)
        if earnings_date < (datetime.utcnow().date() - timedelta(days=1)):
            return None

        # Earnings time: BMO / AMC / TNS
        earnings_time = "TNS"
        for key in ("Earnings Timing", "Earnings Time"):
            if key in info and info[key]:
                raw_t = str(info[key]).upper()
                if "BEFORE" in raw_t or "BMO" in raw_t or "MORNING" in raw_t:
                    earnings_time = "BMO"
                elif "AFTER" in raw_t or "AMC" in raw_t or "CLOSE" in raw_t:
                    earnings_time = "AMC"
                break

        # EPS estimate
        eps_est = None
        for key in ("EPS Estimate", "Earnings Estimate", "epsEstimate"):
            if key in info and info[key] is not None:
                try:
                    eps_est = float(info[key])
                except (TypeError, ValueError):
                    pass
                break

        return {
            "ticker": ticker.upper(),
            "earnings_date": earnings_date,
            "earnings_time": earnings_time,
            "estimated_eps": eps_est,
            "source": "yfinance",
        }

    except Exception as e:
        logger.debug(f"[EARNINGS_CAL] yfinance fetch failed for {ticker}: {e}")
        return None
    finally:
        yf_logger.setLevel(prev_level)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def refresh_earnings_calendar(tickers: List[str], conn=None) -> int:
    """
    Fetches upcoming earnings dates for the given tickers and upserts
    them into mimir_earnings_calendar.

    Never holds a PostgreSQL transaction open across slow yfinance HTTP calls
    (prevents `idle_in_transaction_session_timeout` disconnects).
    Returns the number of rows upserted.
    """
    # Filter out ISIN-format, structured product, and non-equity tickers before hitting yfinance
    valid_tickers = [t for t in filter_yfinance_tickers(tickers) if _is_equity_for_earnings(t)]
    skipped = len(tickers) - len(valid_tickers)
    if skipped > 0:
        logger.debug(f"[EARNINGS_CAL] Skipped {skipped} non-equity tickers (ISINs/crypto/futures/indices).")

    def _safe_rollback(c):
        try:
            if c is not None and not getattr(c, "closed", 0):
                c.rollback()
        except Exception:
            pass

    def _safe_close_cur(cr):
        try:
            if cr is not None and not getattr(cr, "closed", False):
                cr.close()
        except Exception:
            pass

    # Phase 1: Ensure table & read recently_fetched, then release/commit BEFORE network I/O
    read_conn = conn if conn is not None else get_db_connection()
    close_read_conn = conn is None
    cur = None
    try:
        _ensure_table(read_conn)
        cur = read_conn.cursor()
        try:
            cur.execute(
                f"SELECT DISTINCT ticker FROM {_SCHEMA}.mimir_earnings_calendar "
                f"WHERE fetched_at >= NOW() - INTERVAL '12 hours'"
            )
            recently_fetched = {r[0].upper() for r in cur.fetchall() if r[0]}
            valid_tickers = [t for t in valid_tickers if t.upper() not in recently_fetched]
        except Exception:
            _safe_rollback(read_conn)
        try:
            if not getattr(read_conn, "closed", 0):
                read_conn.commit()
        except Exception:
            _safe_rollback(read_conn)
    finally:
        _safe_close_cur(cur)
        if close_read_conn:
            try:
                read_conn.close()
            except Exception:
                pass

    # Phase 2: Perform ALL slow yfinance HTTP calls with ZERO open DB transaction
    results = []
    for ticker in valid_tickers:
        try:
            result = _fetch_earnings_date_yf(ticker)
            if result:
                results.append(result)
        except Exception as e:
            logger.debug(f"[EARNINGS_CAL] Fetch failed for {ticker}: {e}")

    if not results:
        logger.info(f"[EARNINGS_CAL] Refreshed 0 earnings dates for {len(tickers)} tickers.")
        return 0

    # Phase 3: Open a fresh short transaction solely to upsert collected results
    write_conn = conn if conn is not None else get_db_connection()
    close_write_conn = conn is None
    upserted = 0
    cur = None
    try:
        cur = write_conn.cursor()
        for result in results:
            try:
                cur.execute(f"""
                    INSERT INTO {_SCHEMA}.mimir_earnings_calendar
                        (ticker, earnings_date, earnings_time, estimated_eps, confirmed, source, fetched_at)
                    VALUES (%s, %s, %s, %s, FALSE, %s, NOW())
                    ON CONFLICT (ticker, earnings_date) DO UPDATE
                        SET earnings_time  = EXCLUDED.earnings_time,
                            estimated_eps  = COALESCE(EXCLUDED.estimated_eps, {_SCHEMA}.mimir_earnings_calendar.estimated_eps),
                            source         = EXCLUDED.source,
                            fetched_at     = NOW()
                """, (
                    result["ticker"],
                    result["earnings_date"],
                    result["earnings_time"],
                    result["estimated_eps"],
                    result["source"],
                ))
                upserted += cur.rowcount
            except Exception as e:
                logger.warning(f"[EARNINGS_CAL] Upsert failed for {result.get('ticker')}: {e}")
                _safe_rollback(write_conn)
                if getattr(write_conn, "closed", 0):
                    break
                cur = write_conn.cursor()

        try:
            if not getattr(write_conn, "closed", 0):
                write_conn.commit()
        except Exception as e:
            logger.error(f"[EARNINGS_CAL] Final commit failed: {e}")
            _safe_rollback(write_conn)
    finally:
        _safe_close_cur(cur)
        if close_write_conn:
            try:
                write_conn.close()
            except Exception:
                pass

    logger.info(f"[EARNINGS_CAL] Refreshed {upserted} earnings dates for {len(tickers)} tickers.")
    return upserted


def get_upcoming_earnings(days_ahead: int = 14, conn=None) -> List[Dict]:
    """
    Returns a list of upcoming earnings events within the next N days.
    Each item: {ticker, earnings_date, earnings_time, days_until, estimated_eps}
    Sorted by earnings_date ASC.
    """
    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True

    _ensure_table(conn)
    cur = conn.cursor()
    today = datetime.utcnow().date()
    until = today + timedelta(days=days_ahead)

    try:
        cur.execute(f"""
            SELECT ticker, company_name, earnings_date, earnings_time,
                   estimated_eps, actual_eps, surprise_pct, confirmed, source
            FROM {_SCHEMA}.mimir_earnings_calendar
            WHERE earnings_date >= %s AND earnings_date <= %s
            ORDER BY earnings_date ASC
        """, (today, until))
        rows = cur.fetchall()
        result = []
        for row in rows:
            earnings_date = row[2]
            days_until = (earnings_date - today).days
            result.append({
                "ticker":        row[0],
                "company_name":  row[1],
                "earnings_date": earnings_date.isoformat(),
                "earnings_time": row[3],
                "days_until":    days_until,
                "estimated_eps": float(row[4]) if row[4] is not None else None,
                "actual_eps":    float(row[5]) if row[5] is not None else None,
                "surprise_pct":  float(row[6]) if row[6] is not None else None,
                "confirmed":     row[7],
                "source":        row[8],
            })
        return result
    except Exception as e:
        logger.error(f"[EARNINGS_CAL] get_upcoming_earnings error: {e}")
        return []
    finally:
        cur.close()
        if close_conn:
            conn.close()


def is_pre_earnings_window(ticker: str, min_days: int = 3, max_days: int = 10, conn=None) -> bool:
    """
    Returns True if this ticker has a confirmed upcoming earnings date
    between min_days and max_days from today.
    This is the gate used by scan_pre_earnings_catalysts to prevent false signals.
    """
    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True

    _ensure_table(conn)
    cur = conn.cursor()
    today = datetime.utcnow().date()
    earliest = today + timedelta(days=min_days)
    latest = today + timedelta(days=max_days)

    try:
        cur.execute(f"""
            SELECT 1 FROM {_SCHEMA}.mimir_earnings_calendar
            WHERE ticker = %s
              AND earnings_date >= %s
              AND earnings_date <= %s
            LIMIT 1
        """, (ticker.upper(), earliest, latest))
        return cur.fetchone() is not None
    except Exception as e:
        logger.error(f"[EARNINGS_CAL] is_pre_earnings_window error for {ticker}: {e}")
        return False
    finally:
        cur.close()
        if close_conn:
            conn.close()


def get_earnings_surprise(ticker: str, conn=None) -> Optional[float]:
    """
    Returns the most recent historical EPS surprise percentage for a ticker.
    Used by the learning loop to calibrate pre-earnings signal conviction.
    Positive = beat, negative = miss.
    """
    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True

    _ensure_table(conn)
    cur = conn.cursor()

    try:
        cur.execute(f"""
            SELECT surprise_pct FROM {_SCHEMA}.mimir_earnings_calendar
            WHERE ticker = %s
              AND actual_eps IS NOT NULL
              AND surprise_pct IS NOT NULL
            ORDER BY earnings_date DESC
            LIMIT 1
        """, (ticker.upper(),))
        row = cur.fetchone()
        return float(row[0]) if row else None
    except Exception as e:
        logger.error(f"[EARNINGS_CAL] get_earnings_surprise error for {ticker}: {e}")
        return None
    finally:
        cur.close()
        if close_conn:
            conn.close()


def record_actual_earnings(ticker: str, earnings_date: date, actual_eps: float, conn=None) -> bool:
    """
    Records actual EPS after earnings release and computes surprise %.
    Called from the performance evaluator after earnings date passes.
    """
    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True

    _ensure_table(conn)
    cur = conn.cursor()
    try:
        cur.execute(f"""
            UPDATE {_SCHEMA}.mimir_earnings_calendar
            SET actual_eps   = %s,
                surprise_pct = CASE
                    WHEN estimated_eps IS NOT NULL AND estimated_eps != 0
                    THEN ((%s - estimated_eps) / ABS(estimated_eps)) * 100.0
                    ELSE NULL
                END,
                confirmed = TRUE
            WHERE ticker = %s AND earnings_date = %s
        """, (actual_eps, actual_eps, ticker.upper(), earnings_date))
        conn.commit()
        return cur.rowcount > 0
    except Exception as e:
        conn.rollback()
        logger.error(f"[EARNINGS_CAL] record_actual_earnings error for {ticker}: {e}")
        return False
    finally:
        cur.close()
        if close_conn:
            conn.close()
