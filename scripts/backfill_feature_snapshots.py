"""
Backfill point-in-time `feature_snapshot` JSONB on historical War Rig BUY signals
in `mimir_trade_signals` where `feature_snapshot IS NULL`.

Preserves all existing live-logged snapshots untouched and marks reconstructed
rows with `"backfilled": true, "backfill_version": 1`.

Reconstructs strictly causally (`<= created_at::date` / `<= created_at`):
  - ou_zscore (using war_rig_engine's compute_ou_features)
  - rsi, vol_ratio, seller_exhausted
  - sector_etf, rs_vs_spy_5d (5d return of sector ETF minus 5d return of SPY)
  - news_event_type, news_source_tier, news_multiplier (latest article <= created_at, 7d lookback)
  - upside_pct, downside_pct, rr_ratio (from stored trigger/target/stop if present)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from psycopg2.extras import execute_batch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_settings
from backend.app.database import get_db_connection
from backend.app.analytics.user_strategies.indicators import compute_ou_features
from backend.app.analytics.ultimatrix.news_event_study import (
    classify_article,
    get_cached_news_multiplier,
)
from backend.app.services.sector_rotation_service import classify_ticker_sector_fast

settings = get_settings()
SCHEMA = settings.mimir_schema


def _compute_rsi(closes: np.ndarray, period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    deltas = np.diff(closes[-(period + 1) :])
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = float(np.mean(gains))
    avg_loss = float(np.mean(losses))
    if avg_loss <= 1e-12:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 1)


def _compute_5d_return_series(df: pd.DataFrame) -> pd.Series:
    return (df["close"] / df["close"].shift(5) - 1.0) * 100.0


def load_sector_etf_map(tickers: List[str]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for tk in tickers:
        try:
            info = classify_ticker_sector_fast(tk)
            if isinstance(info, dict):
                etf = str(info.get("sector_etf") or "SPY").upper()
            elif isinstance(info, (tuple, list)) and len(info) >= 2:
                etf = str(info[1] or "SPY").upper()
            else:
                etf = "SPY"
        except Exception:
            etf = "SPY"
        mapping[tk] = etf if etf else "SPY"
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill point-in-time feature_snapshot on War Rig BUY signals.")
    parser.add_argument("--dry-run", action="store_true", help="Compute and report without writing to DB.")
    parser.add_argument("--limit", type=int, default=0, help="Optional max rows to process (0 = all).")
    args = parser.parse_args()

    conn = get_db_connection()
    cur = conn.cursor()

    limit_sql = f"LIMIT {int(args.limit)}" if args.limit and args.limit > 0 else ""
    cur.execute(
        f"""
        SELECT id, ticker, trigger_price::float, target_price::float, stop_loss::float,
               COALESCE(rsi_value, 0)::float, COALESCE(sentiment_score, 0)::float,
               created_at, created_at::date
        FROM {SCHEMA}.mimir_trade_signals
        WHERE signal_type = 'BUY'
          AND feature_snapshot IS NULL
          AND (
              catalyst_type = 'WAR_RIG_CONVERGENCE'
              OR id IN (SELECT signal_id FROM {SCHEMA}.mimir_paper_trade_log WHERE signal_id IS NOT NULL)
          )
        ORDER BY 8 ASC
        {limit_sql}
        """
    )
    sig_rows = cur.fetchall()
    print(f"[BACKFILL] Found {len(sig_rows)} signals needing feature_snapshot.")
    if not sig_rows:
        cur.close()
        conn.close()
        return

    tickers = sorted({str(r[1]).strip().upper() for r in sig_rows if r[1]})
    sector_etf_map = load_sector_etf_map(tickers)
    etfs = sorted(set(sector_etf_map.values()) | {"SPY"})
    all_syms = sorted(set(tickers) | set(etfs))

    min_date = min(r[8] for r in sig_rows) - pd.Timedelta(days=120)
    max_date = max(r[8] for r in sig_rows) + pd.Timedelta(days=1)

    # 1. Load daily OHLCV once
    print(f"[BACKFILL] Loading daily OHLCV for {len(all_syms)} tickers ({min_date} -> {max_date})...")
    cur.execute(
        f"""
        SELECT ticker, date, open::float, high::float, low::float, close::float, volume::float
        FROM {SCHEMA}.v_mimir_daily_ohlcv
        WHERE ticker = ANY(%s) AND date >= %s AND date <= %s
        ORDER BY ticker, date ASC
        """,
        (all_syms, min_date, max_date),
    )
    px_rows = cur.fetchall()
    px_df_map: Dict[str, pd.DataFrame] = {}
    if px_rows:
        full_px = pd.DataFrame(px_rows, columns=["ticker", "date", "open", "high", "low", "close", "volume"])
        for tk, g in full_px.groupby("ticker"):
            g = g.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
            g["ret_5d"] = _compute_5d_return_series(g)
            # Precompute rolling OU z-score once per ticker (strictly causal: uses trailing lookback only)
            try:
                ou_df = compute_ou_features(g[["open", "high", "low", "close", "volume"]].copy(), lookback=40)
                g["ou_zscore"] = pd.to_numeric(ou_df["ou_zscore"], errors="coerce")
            except Exception:
                g["ou_zscore"] = np.nan
            px_df_map[str(tk).upper()] = g

    print(f"[BACKFILL] Loaded OHLCV for {len(px_df_map)}/{len(all_syms)} symbols.")

    # Precompute ETF 5d return lookup dicts
    etf_ret5_map: Dict[str, Tuple[List[Any], np.ndarray]] = {}
    for etf in etfs:
        gdf = px_df_map.get(etf)
        if gdf is not None and not gdf.empty:
            etf_ret5_map[etf] = (gdf["date"].tolist(), gdf["ret_5d"].to_numpy(dtype=float))

    def _lookup_ret5(sym: str, as_of) -> float:
        pair = etf_ret5_map.get(sym)
        if pair is None:
            return 0.0
        dates, vals = pair
        idx = int(np.searchsorted(dates, as_of, side="right")) - 1
        if idx < 0:
            return 0.0
        v = vals[idx]
        return float(v) if np.isfinite(v) else 0.0

    # Precompute ticker date lists for fast searchsorted
    tk_dates_map = {tk: df["date"].tolist() for tk, df in px_df_map.items()}

    # 2. Load sentiment/news impacts once (7 days prior to earliest signal)
    min_ts = min(r[7] for r in sig_rows) - pd.Timedelta(days=7)
    max_ts = max(r[7] for r in sig_rows)
    print(f"[BACKFILL] Loading news sentiment impacts ({str(min_ts)[:10]} -> {str(max_ts)[:10]})...")
    cur.execute(
        f"""
        SELECT UPPER(si.ticker), a.published_ts, a.title, si.reasoning,
               si.asset_sub_category, si.sentiment_score::float
        FROM {SCHEMA}.mimir_sentiment_impacts si
        JOIN {SCHEMA}.mimir_raw_articles a ON a.id = si.article_id
        WHERE UPPER(si.ticker) = ANY(%s)
          AND a.published_ts >= %s
          AND a.published_ts <= %s
        ORDER BY UPPER(si.ticker), a.published_ts ASC
        """,
        (tickers, min_ts, max_ts),
    )
    news_rows = cur.fetchall()
    news_by_tk: Dict[str, List[Tuple[Any, str, str, str, float]]] = {}
    for tk, pts, title, reason, subcat, sscore in news_rows:
        news_by_tk.setdefault(tk, []).append((pts, str(title or ""), str(reason or ""), str(subcat or "ALL"), float(sscore or 0.0)))
    news_ts_by_tk = {tk: [x[0] for x in lst] for tk, lst in news_by_tk.items()}
    print(f"[BACKFILL] Loaded {len(news_rows)} news rows across {len(news_by_tk)} tickers.")

    # Cache classify_article results to keep fast
    cls_cache: Dict[str, Tuple[str, str]] = {}

    updates: List[Tuple[str, int]] = []
    stats = {"with_px": 0, "with_ou": 0, "with_rs": 0, "with_news": 0}

    for sig_id, tk_raw, trig, tgt, sl, rsi_stored, sent_stored, created_at, created_date in sig_rows:
        tk = str(tk_raw or "").strip().upper()
        sec_etf = sector_etf_map.get(tk, "SPY")

        # Point-in-time sector RS vs SPY (5d)
        spy_r5 = _lookup_ret5("SPY", created_date)
        sec_r5 = _lookup_ret5(sec_etf, created_date)
        rs_vs_spy_5d = round(sec_r5 - spy_r5, 2)
        if sec_etf in etf_ret5_map and "SPY" in etf_ret5_map:
            stats["with_rs"] += 1

        # Point-in-time price/microstructure features
        ou_z = 0.0
        rsi_val = round(float(rsi_stored), 1) if rsi_stored and rsi_stored > 0 else 50.0
        vol_ratio = 1.0
        seller_exhausted = False

        gdf = px_df_map.get(tk)
        if gdf is not None and not gdf.empty:
            dates = tk_dates_map[tk]
            idx = int(np.searchsorted(dates, created_date, side="right")) - 1
            if idx >= 1:
                stats["with_px"] += 1
                oz = gdf["ou_zscore"].iloc[idx]
                if pd.notna(oz) and np.isfinite(oz):
                    ou_z = round(float(oz), 2)
                    stats["with_ou"] += 1
                if rsi_val == 50.0 and idx >= 15:
                    rsi_val = _compute_rsi(gdf["close"].iloc[: idx + 1].to_numpy(dtype=float))
                if idx >= 20:
                    avg_v = float(gdf["volume"].iloc[idx - 20 : idx].mean())
                    cur_v = float(gdf["volume"].iloc[idx])
                    if avg_v > 0:
                        vol_ratio = round(cur_v / avg_v, 2)
                if idx >= 22:
                    prev_avg = float(gdf["volume"].iloc[idx - 21 : idx - 1].mean())
                    prev_v = float(gdf["volume"].iloc[idx - 1])
                    prev_c = float(gdf["close"].iloc[idx - 1])
                    prev_o = float(gdf["open"].iloc[idx - 1])
                    prev_l = float(gdf["low"].iloc[idx - 1])
                    curr_l = float(gdf["low"].iloc[idx])
                    curr_c = float(gdf["close"].iloc[idx])
                    curr_o = float(gdf["open"].iloc[idx])
                    seller_exhausted = (
                        prev_avg > 0
                        and prev_v >= prev_avg * 1.5
                        and prev_c < prev_o
                        and curr_l >= prev_l
                        and curr_c > curr_o
                    )

        # Point-in-time news multiplier (latest article within 7d <= created_at)
        news_event_type = "GENERAL_CORPORATE"
        news_source_tier = "TIER2_FIN_PRESS"
        news_multiplier = 1.0
        nlist = news_by_tk.get(tk)
        if nlist:
            ts_list = news_ts_by_tk[tk]
            nidx = int(np.searchsorted(ts_list, created_at, side="right")) - 1
            if nidx >= 0:
                pts, title, reason, subcat, _ = nlist[nidx]
                age_days = (created_at - pts).total_seconds() / 86400.0
                if 0 <= age_days <= 7.0:
                    ckey = title[:160]
                    if ckey in cls_cache:
                        ev_type, src_tier = cls_cache[ckey]
                    else:
                        ev_type, src_tier = classify_article(title, reason)
                        cls_cache[ckey] = (ev_type, src_tier)
                    news_event_type = ev_type
                    news_source_tier = src_tier
                    news_multiplier = round(
                        float(
                            get_cached_news_multiplier(
                                sector_etf=sec_etf,
                                sub_category=subcat,
                                event_type=ev_type,
                                source_tier=src_tier,
                            )
                        ),
                        3,
                    )
                    stats["with_news"] += 1

        # Stored bounds -> upside/downside/RR
        upside_pct = 0.0
        downside_pct = 0.0
        rr_ratio = 2.5
        if trig and trig > 0:
            if tgt and tgt > trig:
                upside_pct = round(((tgt / trig) - 1.0) * 100.0, 1)
            if sl and 0 < sl < trig:
                downside_pct = round((1.0 - (sl / trig)) * 100.0, 1)
            if downside_pct > 0 and upside_pct > 0:
                rr_ratio = round(upside_pct / downside_pct, 2)

        snap = {
            "sector_etf": sec_etf,
            "rs_vs_spy_5d": rs_vs_spy_5d,
            "news_event_type": news_event_type,
            "news_source_tier": news_source_tier,
            "news_multiplier": news_multiplier,
            "sentiment_score": round(float(sent_stored or 0.0), 4),
            "rsi": rsi_val,
            "vol_ratio": vol_ratio,
            "seller_exhausted": bool(seller_exhausted),
            "ou_zscore": ou_z,
            "upside_pct": upside_pct,
            "downside_pct": downside_pct,
            "rr_ratio": rr_ratio,
            "backfilled": True,
            "backfill_version": 1,
        }
        updates.append((json.dumps(snap), int(sig_id)))

    print(f"[BACKFILL] Built {len(updates)} snapshots | stats={stats}")
    if args.dry_run:
        print("[BACKFILL] Dry run complete — no DB writes made.")
        print("  Sample:", updates[0][0] if updates else None)
    else:
        execute_batch(
            cur,
            f"""
            UPDATE {SCHEMA}.mimir_trade_signals
            SET feature_snapshot = %s::jsonb
            WHERE id = %s AND feature_snapshot IS NULL
            """,
            updates,
            page_size=500,
        )
        conn.commit()
        print(f"[BACKFILL] Committed {len(updates)} feature_snapshot rows to {SCHEMA}.mimir_trade_signals.")

    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
