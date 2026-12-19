# backend/app/analytics/sensors/panels.py
"""
Strictly Causal (T x N) Sensor Feature Panels for Ultimatrix & BacktestEngine
=============================================================================
Loads stored snapshot history from Postgres and aligns it strictly causally
(forward-fill within a bounded window, never backward-fill / never t+1) onto
the price matrix `(dates x symbols)`. Missing/pre-snapshot history fills to 0.0.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ...config import get_settings
from ...database import get_db_connection

logger = logging.getLogger(__name__)
settings = get_settings()

SENSOR_FEATURE_NAMES: List[str] = [
    # Backfilled immediately from 295k+ article archive
    "narr_sent_slope_3d",
    "narr_article_accel",
    "narr_novelty_ratio",
    "upstream_narr_impulse",
    # Forward-accumulating (strictly causal from Day 1, 0.0 before first snapshot)
    "pm_fomc_shock_24h",
    "pm_recession_delta_24h",
    "pm_bull_disloc",
    "pm_news_expectation_gap",
    "social_vs_polymarket_gap",
    "opt_iv_change_3d",
    "opt_pc_ratio_z",
    "phys_supply_shock_score",
]


def _align_daily_pivot(
    rows: List[tuple],
    value_col: str,
    dates: pd.DatetimeIndex,
    syms: List[str],
    ffill_limit: int = 3,
    col_names: Optional[List[str]] = None,
) -> pd.DataFrame:
    zero_df = pd.DataFrame(0.0, index=dates, columns=syms)
    if not rows:
        return zero_df
    df = pd.DataFrame(rows, columns=col_names)
    df["d"] = pd.to_datetime(df["d"])
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    piv = df.pivot_table(index="d", columns="ticker", values=value_col, aggfunc="last")
    # Union dates -> ffill strictly forward -> reindex to target trading dates
    union_idx = piv.index.union(dates).sort_values()
    piv = piv.reindex(union_idx).ffill(limit=ffill_limit).reindex(dates)
    out = zero_df.copy()
    common = [c for c in syms if c in piv.columns]
    if common:
        out[common] = piv[common].fillna(0.0)
    return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def load_causal_sensor_panels(
    dates: pd.DatetimeIndex,
    syms: List[str],
    conn=None,
) -> Dict[str, pd.DataFrame]:
    """
    Returns `{feature_name: DataFrame(dates x syms)}` strictly causal (<= date t).
    Never throws; returns zero DataFrames for tables with no rows yet.
    """
    zero = pd.DataFrame(0.0, index=dates, columns=syms)
    panels: Dict[str, pd.DataFrame] = {k: zero.copy() for k in SENSOR_FEATURE_NAMES}
    if len(dates) == 0 or not syms:
        return panels

    start_d = pd.Timestamp(dates.min()).date()
    end_d = pd.Timestamp(dates.max()).date()
    s = settings.mimir_schema

    close_conn = False
    if conn is None:
        try:
            conn = get_db_connection()
            close_conn = True
        except Exception:
            return panels

    cur = conn.cursor()
    try:
        # 1. Narrative snapshots (backfilled + live)
        try:
            cur.execute(f"""
                SELECT as_of_date AS d, ticker,
                       narr_sent_slope_3d, narr_article_accel, narr_novelty_ratio,
                       upstream_narr_impulse, pm_news_expectation_gap, social_vs_polymarket_gap
                FROM {s}.mimir_narrative_snapshots
                WHERE tier = 'TICKER' AND as_of_date BETWEEN %s AND %s
                  AND ticker = ANY(%s)
            """, (start_d, end_d, syms))
            nrows = cur.fetchall()
            if nrows:
                cols = [
                    "d", "ticker", "narr_sent_slope_3d", "narr_article_accel",
                    "narr_novelty_ratio", "upstream_narr_impulse",
                    "pm_news_expectation_gap", "social_vs_polymarket_gap",
                ]
                for c in cols[2:]:
                    panels[c] = _align_daily_pivot(nrows, c, dates, syms, ffill_limit=3, col_names=cols)
        except Exception as e:
            conn.rollback()
            logger.debug(f"[SENSOR_PANELS] narrative load skipped: {e}")

        # 2. Polymarket snapshots (macro broadcast + asset disloc)
        try:
            cur.execute(f"""
                SELECT (as_of_ts AT TIME ZONE 'UTC')::date AS d, ticker, row_type,
                       fomc_shock_24h_bps, recession_delta_24h, bull_disloc
                FROM {s}.mimir_polymarket_snapshots
                WHERE (as_of_ts AT TIME ZONE 'UTC')::date BETWEEN %s AND %s
                ORDER BY as_of_ts ASC
            """, (start_d, end_d))
            prows = cur.fetchall()
            if prows:
                macro_rows = [(r[0], r[3], r[4]) for r in prows if r[2] == "MACRO"]
                if macro_rows:
                    mdf = pd.DataFrame(macro_rows, columns=["d", "fomc_shock", "rec_delta"])
                    mdf["d"] = pd.to_datetime(mdf["d"])
                    mdf = mdf.groupby("d", as_index=True).last()
                    union_idx = mdf.index.union(dates).sort_values()
                    mdf = mdf.reindex(union_idx).ffill(limit=3).reindex(dates).fillna(0.0)
                    f_arr = np.repeat(mdf["fomc_shock"].to_numpy(dtype=np.float64)[:, None], len(syms), axis=1)
                    r_arr = np.repeat(mdf["rec_delta"].to_numpy(dtype=np.float64)[:, None], len(syms), axis=1)
                    panels["pm_fomc_shock_24h"] = pd.DataFrame(f_arr, index=dates, columns=syms)
                    panels["pm_recession_delta_24h"] = pd.DataFrame(r_arr, index=dates, columns=syms)

                asset_rows = [(r[0], r[1], r[5]) for r in prows if r[2] == "ASSET"]
                if asset_rows:
                    panels["pm_bull_disloc"] = _align_daily_pivot(
                        asset_rows, "bull_disloc", dates, syms, ffill_limit=3,
                        col_names=["d", "ticker", "bull_disloc"],
                    )
        except Exception as e:
            conn.rollback()
            logger.debug(f"[SENSOR_PANELS] polymarket load skipped: {e}")

        # 3. Options snapshots (3d IV change + P/C ratio cross-sectional z-score)
        try:
            cur.execute(f"""
                SELECT (as_of_ts AT TIME ZONE 'UTC')::date AS d, ticker, atm_iv, put_call_vol_ratio
                FROM {s}.mimir_options_snapshots
                WHERE (as_of_ts AT TIME ZONE 'UTC')::date BETWEEN %s AND %s
                  AND ticker = ANY(%s)
                ORDER BY as_of_ts ASC
            """, (start_d, end_d, syms))
            orows = cur.fetchall()
            if orows:
                iv_p = _align_daily_pivot(orows, "atm_iv", dates, syms, ffill_limit=5, col_names=["d", "ticker", "atm_iv", "pc"])
                pc_p = _align_daily_pivot(orows, "pc", dates, syms, ffill_limit=5, col_names=["d", "ticker", "atm_iv", "pc"])
                panels["opt_iv_change_3d"] = iv_p.diff(3).replace([np.inf, -np.inf], 0.0).fillna(0.0)
                m = pc_p.mean(axis=1)
                sd = pc_p.std(axis=1).replace(0.0, np.nan)
                panels["opt_pc_ratio_z"] = pc_p.sub(m, axis=0).div(sd, axis=0).clip(-4.0, 4.0).fillna(0.0)
        except Exception as e:
            conn.rollback()
            logger.debug(f"[SENSOR_PANELS] options load skipped: {e}")

        # 4. Physical-world events (decayed 5-day supply-shock score per ticker)
        try:
            cur.execute(f"""
                SELECT (event_ts AT TIME ZONE 'UTC')::date AS d, severity, affected_tickers
                FROM {s}.mimir_physical_events
                WHERE (event_ts AT TIME ZONE 'UTC')::date BETWEEN %s AND %s
            """, (start_d, end_d))
            erows = cur.fetchall()
            if erows:
                phys_df = zero.copy()
                sym_set = set(syms)
                for d_val, sev, tks in erows:
                    dt = pd.Timestamp(d_val)
                    if dt not in phys_df.index:
                        continue
                    for tk in (tks or []):
                        tku = str(tk).upper()
                        if tku in sym_set:
                            phys_df.at[dt, tku] = max(float(phys_df.at[dt, tku]), float(sev or 0.0))
                panels["phys_supply_shock_score"] = phys_df.rolling(5, min_periods=1).max().fillna(0.0)
        except Exception as e:
            conn.rollback()
            logger.debug(f"[SENSOR_PANELS] physical load skipped: {e}")
    finally:
        cur.close()
        if close_conn:
            conn.close()

    return panels
