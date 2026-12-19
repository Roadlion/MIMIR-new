# backend/app/analytics/ultimatrix/news_event_study.py
"""
Sector & Subsector News Event-Study Engine with Empirical-Bayes Shrinkage.

1. Classifies every article into a Catalyst Archetype (`event_type`) and
   Credibility/Timing Tier (`source_tier`).
2. Computes rolling sector-adjusted abnormal forward returns (stock_ret - sector_etf_ret)
   across PIT-aligned historical articles and applies Empirical-Bayes shrinkage
   from subsector -> parent SPDR sector -> global prior.
3. Exposes an mtime-cached lookup (`get_cached_news_multiplier`) for WarRigEngine
   and Ultimatrix Island 4 with zero DB query overhead in live scans.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ...config import get_settings
from ...database import get_db_connection
from ...services.sector_rotation_service import SECTOR_ETFS, SUB_CATEGORY_TO_ETF

logger = logging.getLogger(__name__)
settings = get_settings()

PROJECT_ROOT = Path(__file__).resolve().parents[4]
NEWS_CACHE_PATH = PROJECT_ROOT / "outputs" / "news_event_study_cache.json"

EVENT_TYPES = (
    "SEC_8K_MATERIAL",
    "EARNINGS_GUIDANCE",
    "CONTRACT_PARTNERSHIP",
    "REGULATORY_FDA",
    "M_AND_A",
    "CAPITAL_RETURN_BUYBACK",
    "MACRO_POLICY",
    "ANALYST_RATING",
    "PRICE_RECAP_OPINION",
    "GENERAL_CORPORATE",
)

SOURCE_TIERS = (
    "TIER1_WIRE_FILING",
    "TIER2_FIN_PRESS",
    "TIER3_OPINION_BLOG",
)

_RE_8K = re.compile(r"\b(8-k|item\s+[1-8]\.\d+|sec\s+filing|definitive\s+agreement|form\s+4)\b", re.I)
_RE_MA = re.compile(r"\b(merger|acquisition|acquire|acquired|buyout|takeover|spin-off|spinoff|all-cash\s+offer)\b", re.I)
_RE_FDA = re.compile(r"\b(fda|phase\s+[123]|clinical\s+trial|pdufa|ema\s+approval|antitrust|doj|ftc|patent\s+win|clearance)\b", re.I)
_RE_CONTRACT = re.compile(r"\b(contract|awarded|pentagon|dod|partnership|selected\s+by|supply\s+agreement|multi-year\s+deal|backlog|hyperscaler)\b", re.I)
_RE_EARNINGS = re.compile(r"\b(earnings|eps|guidance|outlook|raises\s+forecast|cuts\s+forecast|revenue\s+beat|quarterly\s+results|q[1-4]\s+20\d\d)\b", re.I)
_RE_BUYBACK = re.compile(r"\b(buyback|repurchase|dividend\s+hike|special\s+dividend|stock\s+split)\b", re.I)
_RE_MACRO = re.compile(r"\b(fomc|federal\s+reserve|rate\s+cut|rate\s+hike|cpi|ppi|nonfarm|payrolls|tariff|tariffs|sanction|opec)\b", re.I)
_RE_ANALYST = re.compile(r"\b(upgrade|downgrade|price\s+target|initiates\s+coverage|overweight|outperform|reiterates\s+buy)\b", re.I)
_RE_RECAP = re.compile(
    r"(why\s+[\w\.\-]+\s+(stock|shares)\s+(jumped|soared|surged|dropped|fell|tumbled|slumped|is\s+moving)|"
    r"\b\d+\s+stocks\s+to\s+buy\b|\bshould\s+you\s+buy\b|\bbest\s+stocks\s+to\s+buy\b|"
    r"\bis\s+[\w\s]+a\s+buy\s+now\b|\bwall\s+street\s+breakfast\b|\bmorning\s+brief\b)",
    re.I,
)

_TIER1_SOURCES = (
    "edgar", "sec", "pr newswire", "prnewswire", "business wire", "businesswire",
    "globenewswire", "reuters", "bloomberg", "wall street journal", "wsj",
    "financial times", "aboutamazon", "press release",
)
_TIER3_SOURCES = (
    "motley fool", "fool.com", "seeking alpha", "seekingalpha", "24/7 wall st",
    "investorplace", "zacks", "gurufocus", "benzinga", "reddit", "twitter", "fintwit",
    "stocktwits", "insider monkey", "tipranks",
)

_CACHE_LOCK = threading.Lock()
_CACHED_MTIME: float = -1.0
_CACHED_MATRIX: Dict[str, Any] = {}


def classify_article(
    title: str,
    summary: str = "",
    source_name: str = "",
    link: str = "",
) -> Tuple[str, str]:
    """Deterministically classifies (event_type, source_tier) with 0 LLM tokens."""
    t_str = f"{title or ''} {summary or ''}".strip()
    src = f"{source_name or ''} {link or ''}".lower()

    # 1. Source tier
    if any(k in src for k in _TIER1_SOURCES):
        source_tier = "TIER1_WIRE_FILING"
    elif any(k in src for k in _TIER3_SOURCES):
        source_tier = "TIER3_OPINION_BLOG"
    else:
        source_tier = "TIER2_FIN_PRESS"

    # 2. Catalyst archetype (priority order: hard filings/recap noise before generic keywords)
    if _RE_8K.search(t_str):
        event_type = "SEC_8K_MATERIAL"
    elif _RE_RECAP.search(t_str):
        event_type = "PRICE_RECAP_OPINION"
    elif _RE_MA.search(t_str):
        event_type = "M_AND_A"
    elif _RE_FDA.search(t_str):
        event_type = "REGULATORY_FDA"
    elif _RE_CONTRACT.search(t_str):
        event_type = "CONTRACT_PARTNERSHIP"
    elif _RE_EARNINGS.search(t_str):
        event_type = "EARNINGS_GUIDANCE"
    elif _RE_BUYBACK.search(t_str):
        event_type = "CAPITAL_RETURN_BUYBACK"
    elif _RE_ANALYST.search(t_str):
        event_type = "ANALYST_RATING"
    elif _RE_MACRO.search(t_str):
        event_type = "MACRO_POLICY"
    else:
        event_type = "GENERAL_CORPORATE"

    # Downgrade explicit price-recap fluff even if on Tier-2 outlets
    if event_type == "PRICE_RECAP_OPINION" and source_tier == "TIER2_FIN_PRESS":
        source_tier = "TIER3_OPINION_BLOG"

    return event_type, source_tier


def backfill_unclassified_articles(conn=None, batch_limit: int = 300000, chunk_size: int = 3000) -> int:
    """Chunked SQL-side regex backfill for mimir_raw_articles (avoids statement_timeout)."""
    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True

    schema = settings.mimir_schema
    cur = conn.cursor()
    total_updated = 0
    try:
        while total_updated < batch_limit:
            this_limit = min(chunk_size, batch_limit - total_updated)
            cur.execute("SET LOCAL statement_timeout = '120s'")
            cur.execute(f"""
                WITH target AS (
                    SELECT id,
                           COALESCE(title, '') || ' ' || COALESCE(summary, '') AS txt,
                           LOWER(COALESCE(source_name, '') || ' ' || COALESCE(link, '')) AS src
                    FROM {schema}.mimir_raw_articles
                    WHERE event_type IS NULL OR source_tier IS NULL
                    LIMIT %s
                )
                UPDATE {schema}.mimir_raw_articles a
                SET
                    event_type = COALESCE(a.event_type, CASE
                        WHEN t.txt ~* '\\y(8-k|item\\s+[1-8]\\.[0-9]+|sec\\s+filing|definitive\\s+agreement|form\\s+4)\\y' THEN 'SEC_8K_MATERIAL'
                        WHEN t.txt ~* '(why\\s+[a-z0-9\\.-]+\\s+(stock|shares)\\s+(jumped|soared|surged|dropped|fell|tumbled|slumped|is\\s+moving)|[0-9]+\\s+stocks\\s+to\\s+buy|should\\s+you\\s+buy|best\\s+stocks\\s+to\\s+buy)' THEN 'PRICE_RECAP_OPINION'
                        WHEN t.txt ~* '\\y(merger|acquisition|acquire|acquired|buyout|takeover|spin-off|spinoff)\\y' THEN 'M_AND_A'
                        WHEN t.txt ~* '\\y(fda|phase\\s+[123]|clinical\\s+trial|pdufa|antitrust|doj|ftc|patent\\s+win|clearance)\\y' THEN 'REGULATORY_FDA'
                        WHEN t.txt ~* '\\y(contract|awarded|pentagon|partnership|selected\\s+by|supply\\s+agreement|backlog|hyperscaler)\\y' THEN 'CONTRACT_PARTNERSHIP'
                        WHEN t.txt ~* '\\y(earnings|eps|guidance|outlook|raises\\s+forecast|cuts\\s+forecast|revenue\\s+beat|quarterly\\s+results)\\y' THEN 'EARNINGS_GUIDANCE'
                        WHEN t.txt ~* '\\y(buyback|repurchase|dividend\\s+hike|special\\s+dividend|stock\\s+split)\\y' THEN 'CAPITAL_RETURN_BUYBACK'
                        WHEN t.txt ~* '\\y(upgrade|downgrade|price\\s+target|initiates\\s+coverage|overweight|outperform)\\y' THEN 'ANALYST_RATING'
                        WHEN t.txt ~* '\\y(fomc|federal\\s+reserve|rate\\s+cut|rate\\s+hike|cpi|ppi|nonfarm|payrolls|tariff|tariffs|sanction|opec)\\y' THEN 'MACRO_POLICY'
                        ELSE 'GENERAL_CORPORATE'
                    END),
                    source_tier = COALESCE(a.source_tier, CASE
                        WHEN t.src ~ '(edgar|pr newswire|prnewswire|business wire|businesswire|globenewswire|reuters|bloomberg|wsj|wall street journal|financial times|aboutamazon)' THEN 'TIER1_WIRE_FILING'
                        WHEN t.src ~ '(motley fool|fool\\.com|seeking alpha|seekingalpha|24/7 wall|investorplace|zacks|gurufocus|benzinga|reddit|twitter|fintwit|stocktwits|tipranks)' THEN 'TIER3_OPINION_BLOG'
                        ELSE 'TIER2_FIN_PRESS'
                    END)
                FROM target t
                WHERE a.id = t.id
            """, (this_limit,))
            updated = max(0, cur.rowcount or 0)
            conn.commit()
            total_updated += updated
            if updated < this_limit:
                break
        return total_updated
    except Exception as e:
        conn.rollback()
        logger.warning(f"[NEWS_EVENT_STUDY] Backfill warning: {e}")
        return total_updated
    finally:
        cur.close()
        if close_conn:
            conn.close()


def empirical_bayes_shrink(
    sub_mean: float,
    sub_n: int,
    parent_mean: float,
    prior_k: int = 25,
) -> float:
    """Empirical Bayes shrinkage estimator toward parent sector/global mean."""
    if sub_n <= 0:
        return float(parent_mean)
    w = float(sub_n) / float(sub_n + max(1, prior_k))
    return w * float(sub_mean) + (1.0 - w) * float(parent_mean)


def _excess_ret_to_weight(mean_excess: float, hit_rate: float, tstat: float) -> float:
    """Maps directional abnormal return & t-stat into bounded [0.15, 1.85] signal multiplier."""
    # Baseline neutral = 1.0; +1% 3-day abnormal return with solid t-stat boosts up toward 1.6-1.85;
    # negative abnormal return (retail recap fade) compresses down toward 0.20-0.65.
    edge_term = float(np.clip(mean_excess * 35.0, -0.65, 0.65))
    conf_scale = float(np.clip(abs(tstat) / 2.0, 0.25, 1.25))
    hit_term = float(np.clip((hit_rate - 0.50) * 1.2, -0.20, 0.20))
    mult = 1.0 + (edge_term * conf_scale) + hit_term
    return round(float(np.clip(mult, 0.15, 1.85)), 4)


def compute_news_event_study(
    conn=None,
    lookback_days: int = 540,
    horizon_days: int = 3,
    prior_k: int = 25,
) -> Dict[str, Any]:
    """
    Computes Empirical-Bayes Sector & Subsector news abnormal return weights
    using strict backfill-safe PIT timestamps and sector-ETF benchmarks.
    """
    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True

    schema = settings.mimir_schema
    cur = conn.cursor()
    try:
        since_date = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).date()

        # 1. Load sector ETF + SPY daily closes for benchmark abnormal returns
        bench_tickers = tuple(list(SECTOR_ETFS.keys()) + ["SPY"])
        cur.execute(f"""
            SELECT ticker, date, close
            FROM {schema}.v_mimir_daily_ohlcv
            WHERE ticker IN %s AND date >= %s
            ORDER BY date ASC
        """, (bench_tickers, since_date - timedelta(days=10)))
        bench_rows = cur.fetchall()
        bench_df = pd.DataFrame(bench_rows, columns=["ticker", "date", "close"])
        bench_fwd: Dict[str, pd.Series] = {}
        if not bench_df.empty:
            bench_df["date"] = pd.to_datetime(bench_df["date"])
            bench_df["close"] = bench_df["close"].astype(float)
            piv_b = bench_df.pivot(index="date", columns="ticker", values="close").sort_index().ffill()
            fwd_b = piv_b.shift(-horizon_days) / piv_b - 1.0
            for col in fwd_b.columns:
                bench_fwd[col] = fwd_b[col]

        # 2. Load PIT-aligned US equity sentiment impacts
        cur.execute(f"""
            WITH pit_impacts AS (
                SELECT
                    si.ticker,
                    COALESCE(NULLIF(UPPER(si.asset_sub_category), ''), 'ALL') AS sub_category,
                    COALESCE(a.event_type, 'GENERAL_CORPORATE') AS event_type,
                    COALESCE(a.source_tier, 'TIER2_FIN_PRESS') AS source_tier,
                    si.sentiment_score::float AS sentiment_score,
                    CASE
                        WHEN si.is_spillover = TRUE AND si.activation_date IS NOT NULL THEN
                            GREATEST(a.published_ts, COALESCE(si.created_at, a.published_ts), si.activation_date)
                        WHEN si.created_at IS NOT NULL
                             AND si.created_at >= a.published_ts
                             AND (si.created_at - a.published_ts) <= INTERVAL '36 hours' THEN
                            si.created_at
                        ELSE
                            a.published_ts + INTERVAL '30 minutes'
                    END AS effective_ts
                FROM {schema}.mimir_sentiment_impacts si
                JOIN {schema}.mimir_raw_articles a ON si.article_id = a.id
                WHERE si.ticker IS NOT NULL
                  AND si.ticker !~ '(\\.|=|-USD$)'
                  AND ABS(si.sentiment_score) >= 0.25
                  AND a.published_ts >= %s
            ),
            daily_events AS (
                SELECT
                    ticker,
                    sub_category,
                    event_type,
                    source_tier,
                    CASE
                        WHEN EXTRACT(HOUR FROM (effective_ts AT TIME ZONE 'America/New_York')) * 60
                           + EXTRACT(MINUTE FROM (effective_ts AT TIME ZONE 'America/New_York')) >= 960
                        THEN ((effective_ts AT TIME ZONE 'America/New_York') + INTERVAL '1 day')::date
                        ELSE (effective_ts AT TIME ZONE 'America/New_York')::date
                    END AS trade_date,
                    AVG(sentiment_score) AS avg_sent
                FROM pit_impacts
                GROUP BY ticker, sub_category, event_type, source_tier, trade_date
            )
            SELECT de.ticker, de.sub_category, de.event_type, de.source_tier, de.trade_date, de.avg_sent
            FROM daily_events de
            WHERE de.trade_date >= %s
        """, (since_date - timedelta(days=5), since_date))
        ev_rows = cur.fetchall()
        if not ev_rows:
            return {"total_buckets": 0, "events_analyzed": 0, "buckets": []}

        ev_df = pd.DataFrame(
            ev_rows,
            columns=["ticker", "sub_category", "event_type", "source_tier", "trade_date", "avg_sent"],
        )
        ev_df["trade_date"] = pd.to_datetime(ev_df["trade_date"])

        # 3. Load stock closes only for tickers appearing in events
        ev_tickers = tuple(sorted(ev_df["ticker"].unique().tolist()))
        cur.execute(f"""
            SELECT ticker, date, close
            FROM {schema}.v_mimir_daily_ohlcv
            WHERE ticker IN %s AND date >= %s
            ORDER BY date ASC
        """, (ev_tickers, since_date - timedelta(days=10)))
        px_rows = cur.fetchall()
        if not px_rows:
            return {"total_buckets": 0, "events_analyzed": 0, "buckets": []}

        px_df = pd.DataFrame(px_rows, columns=["ticker", "date", "close"])
        px_df["date"] = pd.to_datetime(px_df["date"])
        px_df["close"] = px_df["close"].astype(float)
        piv_px = px_df.pivot(index="date", columns="ticker", values="close").sort_index().ffill()
        fwd_px = (piv_px.shift(-horizon_days) / piv_px - 1.0).stack().rename("stock_fwd_ret")
        fwd_px.index.names = ["trade_date", "ticker"]

        ev_df = ev_df.join(fwd_px, on=["trade_date", "ticker"]).dropna(subset=["stock_fwd_ret"])
        if ev_df.empty:
            return {"total_buckets": 0, "events_analyzed": 0, "buckets": []}

        # Map sub_category -> parent sector ETF (fallback to SPY, and if ETF missing use cross-sectional mean)
        market_mean_by_date = ev_df.groupby("trade_date")["stock_fwd_ret"].mean().to_dict()
        spy_series = bench_fwd.get("SPY")

        def _get_bench_ret(row) -> float:
            etf = SUB_CATEGORY_TO_ETF.get(row["sub_category"], "SPY")
            td = row["trade_date"]
            ser = bench_fwd.get(etf, spy_series)
            if ser is not None and td in ser.index and pd.notna(ser.loc[td]):
                return float(ser.loc[td])
            return float(market_mean_by_date.get(td, 0.0))

        ev_df["sector_etf"] = ev_df["sub_category"].map(lambda s: SUB_CATEGORY_TO_ETF.get(s, "SPY"))
        ev_df["bench_ret"] = ev_df.apply(_get_bench_ret, axis=1)
        ev_df["dir_sign"] = np.where(ev_df["avg_sent"] >= 0, 1.0, -1.0)
        ev_df["dir_excess"] = ev_df["dir_sign"] * (ev_df["stock_fwd_ret"] - ev_df["bench_ret"])
        ev_df["dir_excess"] = ev_df["dir_excess"].clip(-0.35, 0.35)
        ev_df["is_win"] = (ev_df["dir_excess"] > 0.0).astype(float)

        global_mean = float(ev_df["dir_excess"].mean())
        global_hit = float(ev_df["is_win"].mean())

        # Level 0: Global event_type prior
        event_priors: Dict[str, Tuple[float, float]] = {}
        for etype, grp in ev_df.groupby("event_type"):
            m = empirical_bayes_shrink(float(grp["dir_excess"].mean()), len(grp), global_mean, prior_k=prior_k)
            h = empirical_bayes_shrink(float(grp["is_win"].mean()), len(grp), global_hit, prior_k=prior_k)
            event_priors[etype] = (m, h)

        # Level 1: Sector ETF x Event Type x Source Tier (shrunk toward global event_type prior)
        sector_stats: Dict[Tuple[str, str, str], Tuple[float, float, int, float]] = {}
        upsert_rows = []
        cache_lookup: Dict[str, Dict[str, Any]] = {}

        for (sec_etf, etype, stier), grp in ev_df.groupby(["sector_etf", "event_type", "source_tier"]):
            n = len(grp)
            p_mean, p_hit = event_priors.get(etype, (global_mean, global_hit))
            raw_mean = float(grp["dir_excess"].mean())
            std = float(grp["dir_excess"].std()) if n > 1 else 0.03
            se = max(std / math.sqrt(max(1, n)), 1e-4)
            tstat = raw_mean / se
            shrunk_mean = empirical_bayes_shrink(raw_mean, n, p_mean, prior_k=prior_k)
            shrunk_hit = empirical_bayes_shrink(float(grp["is_win"].mean()), n, p_hit, prior_k=prior_k)
            weight = _excess_ret_to_weight(shrunk_mean, shrunk_hit, tstat)
            sector_stats[(sec_etf, etype, stier)] = (shrunk_mean, shrunk_hit, n, weight)

            key = f"{sec_etf}|ALL|{etype}|{stier}"
            rec = {
                "sector_etf": sec_etf,
                "sub_category": "ALL",
                "event_type": etype,
                "source_tier": stier,
                "horizon_days": horizon_days,
                "sample_count": int(n),
                "raw_mean_excess_ret": round(raw_mean, 6),
                "shrunk_weight": weight,
                "hit_rate": round(shrunk_hit, 4),
                "ic_tstat": round(tstat, 3),
            }
            upsert_rows.append(rec)
            cache_lookup[key] = rec

        # Level 2: Subsector x Event Type x Source Tier (shrunk toward parent Sector)
        for (sec_etf, sub_cat, etype, stier), grp in ev_df.groupby(["sector_etf", "sub_category", "event_type", "source_tier"]):
            if sub_cat == "ALL":
                continue
            n = len(grp)
            p_mean, p_hit, _, _ = sector_stats.get(
                (sec_etf, etype, stier),
                (event_priors.get(etype, (global_mean, global_hit))[0], event_priors.get(etype, (global_mean, global_hit))[1], 0, 1.0),
            )
            raw_mean = float(grp["dir_excess"].mean())
            std = float(grp["dir_excess"].std()) if n > 1 else 0.03
            se = max(std / math.sqrt(max(1, n)), 1e-4)
            tstat = raw_mean / se
            shrunk_mean = empirical_bayes_shrink(raw_mean, n, p_mean, prior_k=prior_k)
            shrunk_hit = empirical_bayes_shrink(float(grp["is_win"].mean()), n, p_hit, prior_k=prior_k)
            weight = _excess_ret_to_weight(shrunk_mean, shrunk_hit, tstat)

            key = f"{sec_etf}|{sub_cat}|{etype}|{stier}"
            rec = {
                "sector_etf": sec_etf,
                "sub_category": sub_cat,
                "event_type": etype,
                "source_tier": stier,
                "horizon_days": horizon_days,
                "sample_count": int(n),
                "raw_mean_excess_ret": round(raw_mean, 6),
                "shrunk_weight": weight,
                "hit_rate": round(shrunk_hit, 4),
                "ic_tstat": round(tstat, 3),
            }
            upsert_rows.append(rec)
            cache_lookup[key] = rec

        # Persist to DB
        for r in upsert_rows:
            cur.execute(f"""
                INSERT INTO {schema}.mimir_news_event_study
                    (sector_etf, sub_category, event_type, source_tier, horizon_days,
                     sample_count, raw_mean_excess_ret, shrunk_weight, hit_rate, ic_tstat, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT (sector_etf, sub_category, event_type, source_tier, horizon_days)
                DO UPDATE SET
                    sample_count = EXCLUDED.sample_count,
                    raw_mean_excess_ret = EXCLUDED.raw_mean_excess_ret,
                    shrunk_weight = EXCLUDED.shrunk_weight,
                    hit_rate = EXCLUDED.hit_rate,
                    ic_tstat = EXCLUDED.ic_tstat,
                    updated_at = NOW()
            """, (
                r["sector_etf"], r["sub_category"], r["event_type"], r["source_tier"], r["horizon_days"],
                r["sample_count"], r["raw_mean_excess_ret"], r["shrunk_weight"], r["hit_rate"], r["ic_tstat"],
            ))
        conn.commit()

        # Save fast file cache
        payload = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "events_analyzed": int(len(ev_df)),
            "total_buckets": len(upsert_rows),
            "lookup": cache_lookup,
        }
        NEWS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = NEWS_CACHE_PATH.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, NEWS_CACHE_PATH)

        return {
            "total_buckets": len(upsert_rows),
            "events_analyzed": int(len(ev_df)),
            "buckets": sorted(upsert_rows, key=lambda x: x["shrunk_weight"], reverse=True),
        }
    except Exception as e:
        conn.rollback()
        logger.error(f"[NEWS_EVENT_STUDY] Error computing event study: {e}")
        return {"total_buckets": 0, "events_analyzed": 0, "buckets": [], "error": str(e)}
    finally:
        cur.close()
        if close_conn:
            conn.close()


def _load_news_cache() -> Dict[str, Any]:
    global _CACHED_MTIME, _CACHED_MATRIX
    with _CACHE_LOCK:
        try:
            if not NEWS_CACHE_PATH.exists():
                return {}
            mtime = NEWS_CACHE_PATH.stat().st_mtime
            if mtime == _CACHED_MTIME and _CACHED_MATRIX:
                return _CACHED_MATRIX
            with open(NEWS_CACHE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            _CACHED_MATRIX = data.get("lookup", {})
            _CACHED_MTIME = mtime
            return _CACHED_MATRIX
        except Exception:
            return {}


def get_cached_news_multiplier(
    sector_etf: str = "SPY",
    sub_category: str = "ALL",
    event_type: str = "GENERAL_CORPORATE",
    source_tier: str = "TIER2_FIN_PRESS",
) -> float:
    """Zero-DB-latency lookup of Empirical-Bayes news impact multiplier."""
    lookup = _load_news_cache()
    sec = (sector_etf or "SPY").upper()
    sub = (sub_category or "ALL").upper()
    et = (event_type or "GENERAL_CORPORATE").upper()
    st = (source_tier or "TIER2_FIN_PRESS").upper()

    for key in (
        f"{sec}|{sub}|{et}|{st}",
        f"{sec}|ALL|{et}|{st}",
        f"SPY|ALL|{et}|{st}",
    ):
        rec = lookup.get(key)
        if rec and rec.get("shrunk_weight") is not None:
            return float(rec["shrunk_weight"])

    # Conservative deterministic baseline prior before event-study cache is populated
    if et == "PRICE_RECAP_OPINION" or st == "TIER3_OPINION_BLOG":
        return 0.65 if (et == "PRICE_RECAP_OPINION" and st == "TIER3_OPINION_BLOG") else 0.85
    if et in ("SEC_8K_MATERIAL", "CONTRACT_PARTNERSHIP", "EARNINGS_GUIDANCE", "M_AND_A", "REGULATORY_FDA"):
        return 1.15 if st == "TIER1_WIRE_FILING" else 1.05
    return 1.0
