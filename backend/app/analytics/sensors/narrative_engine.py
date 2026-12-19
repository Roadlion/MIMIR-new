# backend/app/analytics/sensors/narrative_engine.py
"""
Multi-Day Narrative & Anticipation Engine
=========================================
Upgrades MIMIR's existing single-ticker 4-phase clock (`narrative_tracker.py`)
into a two-tier, stateful multi-day story engine unified with:
  - `catalyst_engine.py` (all 5 CatalystType events + WAR_RIG_CONVERGENCE)
  - `mimir_asset_relationships` (upstream/downstream/peer spillover impulse)
  - `mimir_social_chatter` (retail sentiment)
  - `mimir_polymarket_snapshots` (real-money consensus prior)
  - `mimir_options_snapshots` (institutional hedging prior)
  - `mimir_physical_events` (optional USGS / chokepoint shocks)

Pure Python physics runs on every cycle and supports zero-LLM historical
backfill across MIMIR's 295k+ article archive. DeepSeek incremental arc memory
is opt-in (`refresh_story_arcs_llm`) and passes only previous arc + deltas.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from ...config import get_settings
from ...database import get_db_connection
from ...services.sector_rotation_service import STATIC_TICKER_SECTORS, SUB_CATEGORY_TO_ETF
from .options_snapshots import get_latest_options_state, get_options_deltas
from .physical_sensors import get_recent_physical_events
from .polymarket_snapshots import MACRO_KEY, get_polymarket_odds_drift, get_polymarket_state
from .schema import ensure_sensor_schema

logger = logging.getLogger(__name__)
settings = get_settings()

UNIFIED_CATALYST_TYPES = (
    "PRE_EARNINGS_BEAT",
    "SUPPLY_CHAIN_SPILLOVER",
    "MICRO_CATALYST",
    "THEMATIC_TREND",
    "MACRO_CATALYST",
    "WAR_RIG_CONVERGENCE",
)


# ---------------------------------------------------------------------------
# Pure Continuous Physics & Expectation-Gap Helpers (unit-testable)
# ---------------------------------------------------------------------------

def _clip(x: float, lo: float = -4.0, hi: float = 4.0) -> float:
    if not math.isfinite(x):
        return 0.0
    return max(lo, min(hi, x))


def compute_expectation_gap(
    sentiment_level: Optional[float],
    pm_bull_disloc: Optional[float],
    pm_fomc_shock_bps: Optional[float] = None,
) -> Optional[float]:
    """
    Compares narrative/social sentiment [-1, +1] against normalized real-money
    Polymarket movement [-1, +1].
    Positive gap = headlines/crowd more bullish than real money (potential hype).
    Negative gap = real money repricing bullish ahead of headlines (accumulation).
    Returns None when no Polymarket anchor exists.
    """
    if sentiment_level is None:
        return None
    pm_norm: Optional[float] = None
    if pm_bull_disloc is not None:
        pm_norm = _clip(float(pm_bull_disloc) * 5.0, -1.0, 1.0)
    elif pm_fomc_shock_bps is not None:
        # Dovish shock (negative bps) is generally bullish for equities/gold
        pm_norm = _clip(-float(pm_fomc_shock_bps) / 10.0, -1.0, 1.0)
    if pm_norm is None:
        return None
    return round(_clip(float(sentiment_level) - pm_norm, -2.0, 2.0), 4)


def classify_stage_label(
    age_hours: float,
    article_accel: float,
    sent_slope_3d: float,
    art_1d: int,
    art_7d: int,
) -> str:
    """Human-readable lifecycle label derived from continuous physics (UI only)."""
    if art_7d == 0:
        return "QUIET"
    if age_hours <= 24.0 and (art_1d >= 1) and sent_slope_3d >= -0.05:
        return "IGNITING"
    if article_accel >= 0.35 and abs(sent_slope_3d) >= 0.05:
        return "BUILDING"
    if age_hours >= 72.0 and article_accel < -0.15:
        return "FADING"
    if abs(sent_slope_3d) < 0.05 and art_7d >= 3:
        return "CONSENSUS"
    return "ACTIVE"


def _compute_ticker_sector_etf(ticker: str) -> str:
    info = STATIC_TICKER_SECTORS.get(ticker.upper())
    if not info:
        return "SPY"
    sub_cat = info[0] if isinstance(info, (tuple, list)) else info
    return SUB_CATEGORY_TO_ETF.get(str(sub_cat), "SPY")


def _title_novelty_ratio(titles: List[str]) -> float:
    """
    Lightweight lexical novelty: fraction of unique normalized 3-gram/keyword
    sets among recent titles vs total titles. High = fresh angles; low = echo chamber.
    """
    if not titles:
        return 0.0
    seen_sigs = set()
    novel = 0
    for t in titles:
        toks = sorted(set(re.findall(r"[a-z0-9]{4,}", (t or "").lower())))
        sig = tuple(toks[:6])
        if not sig:
            continue
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            novel += 1
    return round(novel / max(1, len(titles)), 3)


def compute_narrative_physics(
    articles_7d: List[Tuple[datetime, float, str]],
    social_sent: Optional[float],
    catalyst_events: List[Dict[str, Any]],
    as_of: datetime,
    pm_bull_disloc: Optional[float] = None,
    pm_fomc_shock_bps: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Computes continuous narrative physics for one ticker/thread strictly from
    events with `ts <= as_of`. Pure function — unit-testable.
    `articles_7d`: list of (published_ts, sentiment_score, title).
    """
    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=timezone.utc)

    valid = []
    for ts, sent, title in articles_7d:
        if ts is None:
            continue
        t_utc = ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts
        if t_utc <= as_of:
            valid.append((t_utc, float(sent or 0.0), title or ""))

    if not valid:
        cat_types = sorted({str(e.get("catalyst_type")) for e in catalyst_events if e.get("catalyst_type")})
        return {
            "stage_label": "QUIET",
            "narr_age_hours": 0.0,
            "narr_freshness": 0.0,
            "narr_article_accel": 0.0,
            "narr_sent_level": 0.0,
            "narr_sent_slope_3d": 0.0,
            "narr_novelty_ratio": 0.0,
            "narr_contradiction_score": 0.0,
            "article_count_1d": 0,
            "article_count_7d": 0,
            "catalyst_count_7d": len(catalyst_events),
            "catalyst_types": cat_types,
            "social_sent_level": social_sent,
            "pm_news_expectation_gap": compute_expectation_gap(0.0, pm_bull_disloc, pm_fomc_shock_bps),
            "social_vs_polymarket_gap": compute_expectation_gap(social_sent, pm_bull_disloc, pm_fomc_shock_bps),
        }

    valid.sort(key=lambda x: x[0])
    first_ts = valid[0][0]
    age_hours = max(0.0, (as_of - first_ts).total_seconds() / 3600.0)
    freshness = round(math.exp(-age_hours / 48.0), 4)

    c_1d = as_of - timedelta(days=1)
    c_3d = as_of - timedelta(days=3)
    c_6d = as_of - timedelta(days=6)

    recent_1d = [x for x in valid if x[0] >= c_1d]
    recent_3d = [x for x in valid if x[0] >= c_3d]
    prev_3d = [x for x in valid if c_6d <= x[0] < c_3d]

    art_1d = len(recent_1d)
    art_7d = len(valid)
    avg_daily_7d = art_7d / 7.0
    article_accel = round(_clip((art_1d - avg_daily_7d) / max(1.0, avg_daily_7d), -3.0, 4.0), 4)

    all_sents = [x[1] for x in valid]
    sent_level = sum(all_sents) / len(all_sents)
    sent_3d = (sum(x[1] for x in recent_3d) / len(recent_3d)) if recent_3d else sent_level
    sent_prev = (sum(x[1] for x in prev_3d) / len(prev_3d)) if prev_3d else 0.0
    sent_slope_3d = round(_clip(sent_3d - sent_prev, -2.0, 2.0), 4)

    # Contradiction = dispersion of article sentiment (std capped to [0, 1])
    if len(all_sents) >= 2:
        var = sum((s - sent_level) ** 2 for s in all_sents) / len(all_sents)
        contradiction = round(min(1.0, math.sqrt(var)), 4)
    else:
        contradiction = 0.0

    novelty = _title_novelty_ratio([x[2] for x in valid])
    cat_types = sorted({str(e.get("catalyst_type")) for e in catalyst_events if e.get("catalyst_type")})
    stage = classify_stage_label(age_hours, article_accel, sent_slope_3d, art_1d, art_7d)

    return {
        "stage_label": stage,
        "narr_age_hours": round(age_hours, 2),
        "narr_freshness": freshness,
        "narr_article_accel": article_accel,
        "narr_sent_level": round(sent_level, 4),
        "narr_sent_slope_3d": sent_slope_3d,
        "narr_novelty_ratio": novelty,
        "narr_contradiction_score": contradiction,
        "article_count_1d": art_1d,
        "article_count_7d": art_7d,
        "catalyst_count_7d": len(catalyst_events),
        "catalyst_types": cat_types,
        "social_sent_level": round(float(social_sent), 4) if social_sent is not None else None,
        "pm_news_expectation_gap": compute_expectation_gap(sent_level, pm_bull_disloc, pm_fomc_shock_bps),
        "social_vs_polymarket_gap": compute_expectation_gap(social_sent, pm_bull_disloc, pm_fomc_shock_bps),
    }


def _load_relationship_edges(conn) -> Tuple[Dict[str, List[Tuple[str, float, float, str]]], Dict[str, List[Tuple[str, float, float, str]]]]:
    """
    Returns (outgoing_by_source, incoming_by_target) where each entry is
    `(other_key, polarity, decay_factor, relationship_type)`.
    """
    s = settings.mimir_schema
    out_map: Dict[str, List[Tuple[str, float, float, str]]] = defaultdict(list)
    in_map: Dict[str, List[Tuple[str, float, float, str]]] = defaultdict(list)
    cur = conn.cursor()
    try:
        cur.execute(f"""
            SELECT source_key, target_key, COALESCE(polarity, 1.0), COALESCE(decay_factor, 0.7),
                   COALESCE(relationship_type, 'SUPPLIER')
            FROM {s}.mimir_asset_relationships
            WHERE is_active = TRUE AND source_type = 'ticker' AND target_type = 'ticker'
        """)
        for src, tgt, pol, dec, rtype in cur.fetchall():
            if not src or not tgt:
                continue
            sk, tk = src.strip().upper(), tgt.strip().upper()
            out_map[sk].append((tk, float(pol), float(dec), str(rtype)))
            in_map[tk].append((sk, float(pol), float(dec), str(rtype)))
    except Exception as e:
        try:
            conn.rollback()
        except Exception:
            pass
        logger.debug(f"[NARR_ENGINE] edge load note: {e}")
    finally:
        cur.close()
    return out_map, in_map


def compute_spillover_narrative_scores(
    ticker: str,
    ticker_sent_map: Dict[str, float],
    out_edges: Dict[str, List[Tuple[str, float, float, str]]],
    in_edges: Dict[str, List[Tuple[str, float, float, str]]],
) -> Tuple[float, float, float]:
    """
    Returns `(upstream_narr_impulse, downstream_narr_echo, peer_narr_divergence)`
    for one ticker given current sentiment/slope levels across tickers.
    """
    tk = ticker.upper()
    own = float(ticker_sent_map.get(tk, 0.0))

    up_vals, down_vals, comp_vals = [], [], []
    for src, pol, dec, rtype in in_edges.get(tk, []):
        if src in ticker_sent_map:
            if rtype == "COMPETITOR":
                comp_vals.append(ticker_sent_map[src])
            else:
                up_vals.append(ticker_sent_map[src] * pol * dec)

    for tgt, pol, dec, rtype in out_edges.get(tk, []):
        if tgt in ticker_sent_map:
            if rtype == "COMPETITOR":
                comp_vals.append(ticker_sent_map[tgt])
            else:
                down_vals.append(ticker_sent_map[tgt] * pol * dec)

    upstream = round(_clip(sum(up_vals) / len(up_vals), -2.0, 2.0), 4) if up_vals else 0.0
    downstream = round(_clip(sum(down_vals) / len(down_vals), -2.0, 2.0), 4) if down_vals else 0.0
    peer_div = round(_clip(own - (sum(comp_vals) / len(comp_vals)), -2.0, 2.0), 4) if comp_vals else 0.0
    return upstream, downstream, peer_div


# ---------------------------------------------------------------------------
# Live Narrative Engine Cycle (Unified with catalyst_engine + PM + Options)
# ---------------------------------------------------------------------------

def update_narrative_snapshots_live(conn=None, max_tickers: int = 80) -> Dict[str, Any]:
    """
    Computes and persists today's multi-day narrative physics for active tickers
    and sector threads into `mimir_narrative_snapshots`.
    Pure SQL + Python (no LLM cost, safe to run every 10-30 minutes).
    """
    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True
    ensure_sensor_schema(conn)
    s = settings.mimir_schema
    now = datetime.now(timezone.utc)
    today = now.date()
    win_start = now - timedelta(days=7)

    cur = conn.cursor()
    try:
        # 1. Recent articles with sentiment per ticker (strictly <= now)
        cur.execute(f"""
            SELECT si.ticker, a.published_ts, si.sentiment_score, a.title
            FROM {s}.mimir_raw_articles a
            JOIN {s}.mimir_sentiment_impacts si ON si.article_id = a.id
            WHERE a.published_ts >= %s AND a.published_ts <= %s
              AND si.ticker IS NOT NULL
            ORDER BY a.published_ts ASC
        """, (win_start, now))
        by_ticker: Dict[str, List[Tuple[datetime, float, str]]] = defaultdict(list)
        for tk, ts, sent, title in cur.fetchall():
            if tk:
                by_ticker[tk.strip().upper()].append((ts, float(sent or 0.0), title or ""))

        # 2. Social chatter sentiment (last 3 days)
        social_by_ticker: Dict[str, float] = {}
        try:
            cur.execute(f"""
                SELECT ticker, AVG(sentiment_score)
                FROM {s}.mimir_social_chatter
                WHERE bucket_ts >= %s AND bucket_ts <= %s AND ticker IS NOT NULL
                GROUP BY ticker
            """, (now - timedelta(days=3), now))
            for tk, sc in cur.fetchall():
                if tk and sc is not None:
                    social_by_ticker[tk.strip().upper()] = float(sc)
        except Exception:
            conn.rollback()

        # 3. Unified Catalyst Engine events (last 7 days from mimir_trade_signals)
        cats_by_ticker: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        try:
            cur.execute(f"""
                SELECT ticker, catalyst_type, headline, conviction_score, created_at
                FROM {s}.mimir_trade_signals
                WHERE created_at >= %s AND created_at <= %s
                  AND catalyst_type = ANY(%s)
                  AND ticker IS NOT NULL
                ORDER BY created_at DESC
                LIMIT 500
            """, (win_start, now, list(UNIFIED_CATALYST_TYPES)))
            for tk, ctype, hl, conv, ts in cur.fetchall():
                if tk:
                    cats_by_ticker[tk.strip().upper()].append({
                        "catalyst_type": ctype,
                        "headline": (hl or "")[:140],
                        "conviction": float(conv) if conv is not None else None,
                        "ts": ts.isoformat() if ts else None,
                    })
        except Exception:
            conn.rollback()

        # 4. Relationship edges & PM macro/asset priors (strictly from snapshots)
        out_edges, in_edges = _load_relationship_edges(conn)
        pm_state = get_polymarket_state(as_of=now, max_age_hours=24.0, conn=conn)
        pm_macro = pm_state.get("macro") or {}
        pm_assets = pm_state.get("assets") or {}
        fomc_shock = pm_macro.get("fomc_shock_24h_bps")

        # Select top active tickers by article count + any ticker with recent catalyst
        ranked_tickers = sorted(
            set(list(by_ticker.keys()) + list(cats_by_ticker.keys())),
            key=lambda t: (-len(by_ticker.get(t, [])), -len(cats_by_ticker.get(t, [])), t),
        )[:max_tickers]

        # Pre-compute raw sentiment levels for spillover calculation
        sent_map: Dict[str, float] = {}
        for tk, arts in by_ticker.items():
            if arts:
                sent_map[tk] = sum(x[1] for x in arts) / len(arts)

        # Compute physics & upsert ticker rows
        sector_agg: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        upserted = 0
        for tk in ranked_tickers:
            pm_a = pm_assets.get(tk) or {}
            phys = compute_narrative_physics(
                articles_7d=by_ticker.get(tk, []),
                social_sent=social_by_ticker.get(tk),
                catalyst_events=cats_by_ticker.get(tk, []),
                as_of=now,
                pm_bull_disloc=pm_a.get("bull_disloc"),
                pm_fomc_shock_bps=fomc_shock,
            )
            up_imp, dn_echo, peer_div = compute_spillover_narrative_scores(tk, sent_map, out_edges, in_edges)
            sec_etf = _compute_ticker_sector_etf(tk)
            sector_agg[sec_etf].append({"ticker": tk, **phys})

            cur.execute(f"""
                INSERT INTO {s}.mimir_narrative_snapshots
                    (as_of_ts, as_of_date, thread_key, ticker, tier, stage_label,
                     narr_age_hours, narr_freshness, narr_article_accel, narr_sent_level,
                     narr_sent_slope_3d, narr_novelty_ratio, narr_contradiction_score,
                     article_count_1d, article_count_7d, catalyst_count_7d, catalyst_types,
                     upstream_narr_impulse, downstream_narr_echo, peer_narr_divergence,
                     social_sent_level, pm_news_expectation_gap, social_vs_polymarket_gap,
                     source)
                VALUES (%s,%s,%s,%s,'TICKER',%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s,%s,%s,'LIVE')
                ON CONFLICT (thread_key, as_of_date) DO UPDATE SET
                    as_of_ts = EXCLUDED.as_of_ts,
                    stage_label = EXCLUDED.stage_label,
                    narr_age_hours = EXCLUDED.narr_age_hours,
                    narr_freshness = EXCLUDED.narr_freshness,
                    narr_article_accel = EXCLUDED.narr_article_accel,
                    narr_sent_level = EXCLUDED.narr_sent_level,
                    narr_sent_slope_3d = EXCLUDED.narr_sent_slope_3d,
                    narr_novelty_ratio = EXCLUDED.narr_novelty_ratio,
                    narr_contradiction_score = EXCLUDED.narr_contradiction_score,
                    article_count_1d = EXCLUDED.article_count_1d,
                    article_count_7d = EXCLUDED.article_count_7d,
                    catalyst_count_7d = EXCLUDED.catalyst_count_7d,
                    catalyst_types = EXCLUDED.catalyst_types,
                    upstream_narr_impulse = EXCLUDED.upstream_narr_impulse,
                    downstream_narr_echo = EXCLUDED.downstream_narr_echo,
                    peer_narr_divergence = EXCLUDED.peer_narr_divergence,
                    social_sent_level = EXCLUDED.social_sent_level,
                    pm_news_expectation_gap = EXCLUDED.pm_news_expectation_gap,
                    social_vs_polymarket_gap = EXCLUDED.social_vs_polymarket_gap,
                    source = 'LIVE'
            """, (
                now, today, f"TICKER:{tk}", tk, phys["stage_label"],
                phys["narr_age_hours"], phys["narr_freshness"], phys["narr_article_accel"],
                phys["narr_sent_level"], phys["narr_sent_slope_3d"], phys["narr_novelty_ratio"],
                phys["narr_contradiction_score"], phys["article_count_1d"], phys["article_count_7d"],
                phys["catalyst_count_7d"], json.dumps(phys["catalyst_types"]),
                up_imp, dn_echo, peer_div, phys["social_sent_level"],
                phys["pm_news_expectation_gap"], phys["social_vs_polymarket_gap"],
            ))
            upserted += 1

        # 5. Tier-1 Sector threads
        for sec_etf, items in sector_agg.items():
            if not items:
                continue
            n = len(items)
            avg_sent = sum(i["narr_sent_level"] for i in items) / n
            avg_slope = sum(i["narr_sent_slope_3d"] for i in items) / n
            avg_accel = sum(i["narr_article_accel"] for i in items) / n
            tot_1d = sum(i["article_count_1d"] for i in items)
            tot_7d = sum(i["article_count_7d"] for i in items)
            tot_cat = sum(i["catalyst_count_7d"] for i in items)
            stage = classify_stage_label(
                sum(i["narr_age_hours"] for i in items) / n, avg_accel, avg_slope, tot_1d, tot_7d
            )
            cur.execute(f"""
                INSERT INTO {s}.mimir_narrative_snapshots
                    (as_of_ts, as_of_date, thread_key, ticker, tier, stage_label,
                     narr_age_hours, narr_freshness, narr_article_accel, narr_sent_level,
                     narr_sent_slope_3d, narr_novelty_ratio, narr_contradiction_score,
                     article_count_1d, article_count_7d, catalyst_count_7d, catalyst_types,
                     pm_news_expectation_gap, source)
                VALUES (%s,%s,%s,%s,'SECTOR',%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,'LIVE')
                ON CONFLICT (thread_key, as_of_date) DO UPDATE SET
                    as_of_ts = EXCLUDED.as_of_ts,
                    stage_label = EXCLUDED.stage_label,
                    narr_article_accel = EXCLUDED.narr_article_accel,
                    narr_sent_level = EXCLUDED.narr_sent_level,
                    narr_sent_slope_3d = EXCLUDED.narr_sent_slope_3d,
                    article_count_1d = EXCLUDED.article_count_1d,
                    article_count_7d = EXCLUDED.article_count_7d,
                    catalyst_count_7d = EXCLUDED.catalyst_count_7d,
                    pm_news_expectation_gap = EXCLUDED.pm_news_expectation_gap,
                    source = 'LIVE'
            """, (
                now, today, f"SECTOR:{sec_etf}", sec_etf, stage,
                round(sum(i["narr_age_hours"] for i in items) / n, 2),
                round(sum(i["narr_freshness"] for i in items) / n, 4),
                round(avg_accel, 4), round(avg_sent, 4), round(avg_slope, 4),
                round(sum(i["narr_novelty_ratio"] for i in items) / n, 4),
                round(sum(i["narr_contradiction_score"] for i in items) / n, 4),
                tot_1d, tot_7d, tot_cat,
                json.dumps(sorted({c for i in items for c in i["catalyst_types"]})),
                compute_expectation_gap(avg_sent, None, fomc_shock),
            ))
            upserted += 1

        conn.commit()
        return {"rows": upserted, "tickers": len(ranked_tickers), "sectors": len(sector_agg)}
    except Exception as e:
        conn.rollback()
        logger.warning(f"[NARR_ENGINE] live update error: {e}")
        return {"rows": 0, "error": str(e)}
    finally:
        cur.close()
        if close_conn:
            conn.close()


# ---------------------------------------------------------------------------
# Zero-LLM Cold-Start Historical Backfill (295k+ article archive)
# ---------------------------------------------------------------------------

def backfill_narrative_snapshots(days: int = 365, max_tickers: int = 120, conn=None) -> Dict[str, Any]:
    """
    Pure SQL + pandas backfill populating daily causal narrative physics rows
    (`narr_article_accel`, `narr_sent_level`, `narr_sent_slope_3d`,
    `narr_novelty_ratio`, `upstream_narr_impulse`, `peer_narr_divergence`)
    across MIMIR's existing article archive. Zero LLM cost.

    Existing LIVE rows are preserved (`ON CONFLICT DO NOTHING`).
    """
    import numpy as np
    import pandas as pd

    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True
    ensure_sensor_schema(conn)
    s = settings.mimir_schema
    end_d = datetime.now(timezone.utc).date()
    start_d = end_d - timedelta(days=days)

    cur = conn.cursor()
    try:
        # 1. Pick most-covered liquid tickers in the window
        cur.execute(f"""
            SELECT si.ticker, COUNT(*) AS cnt
            FROM {s}.mimir_sentiment_impacts si
            JOIN {s}.mimir_raw_articles a ON a.id = si.article_id
            WHERE a.published_ts >= %s AND si.ticker IS NOT NULL
              AND si.ticker ~ '^[A-Z]{{1,5}}$'
            GROUP BY si.ticker
            ORDER BY cnt DESC
            LIMIT %s
        """, (start_d - timedelta(days=10), max_tickers))
        tickers = [r[0] for r in cur.fetchall() if r[0]]
        if not tickers:
            return {"rows": 0, "tickers": 0}

        # 2. Daily aggregated sentiment + count + unique-title count (proxy novelty)
        cur.execute(f"""
            SELECT si.ticker,
                   (a.published_ts AT TIME ZONE 'UTC')::date AS d,
                   COUNT(DISTINCT a.id) AS art_cnt,
                   AVG(si.sentiment_score) AS avg_sent,
                   STDDEV_POP(si.sentiment_score) AS sent_std,
                   COUNT(DISTINCT a.title_hash) AS uniq_titles
            FROM {s}.mimir_sentiment_impacts si
            JOIN {s}.mimir_raw_articles a ON a.id = si.article_id
            WHERE a.published_ts >= %s AND a.published_ts <= %s
              AND si.ticker = ANY(%s)
            GROUP BY si.ticker, d
        """, (start_d - timedelta(days=10), datetime.now(timezone.utc), tickers))
        rows = cur.fetchall()
        if not rows:
            return {"rows": 0, "tickers": len(tickers)}

        df = pd.DataFrame(rows, columns=["ticker", "date", "art_cnt", "avg_sent", "sent_std", "uniq_titles"])
        df["date"] = pd.to_datetime(df["date"])
        df["avg_sent"] = df["avg_sent"].astype(float).fillna(0.0)
        df["sent_std"] = df["sent_std"].astype(float).fillna(0.0)
        df["art_cnt"] = df["art_cnt"].astype(float)
        df["uniq_titles"] = df["uniq_titles"].astype(float)

        all_dates = pd.date_range(start=start_d - timedelta(days=10), end=end_d, freq="D")
        cnt_p = df.pivot_table(index="date", columns="ticker", values="art_cnt", aggfunc="sum").reindex(all_dates).fillna(0.0)
        sent_p = df.pivot_table(index="date", columns="ticker", values="avg_sent", aggfunc="mean").reindex(all_dates)
        std_p = df.pivot_table(index="date", columns="ticker", values="sent_std", aggfunc="mean").reindex(all_dates).fillna(0.0)
        uniq_p = df.pivot_table(index="date", columns="ticker", values="uniq_titles", aggfunc="sum").reindex(all_dates).fillna(0.0)

        # Strictly causal rolling physics (uses <= day t only)
        cnt_7d = cnt_p.rolling(7, min_periods=1).sum()
        avg_daily_7d = (cnt_7d / 7.0).clip(lower=1.0)
        accel_p = ((cnt_p - avg_daily_7d) / avg_daily_7d).clip(-3.0, 4.0)

        # Weighted 3d and prior-3d sentiment
        sent_fill = sent_p.fillna(0.0)
        sent_3d = sent_p.rolling(3, min_periods=1).mean().fillna(0.0)
        sent_prev_3d = sent_3d.shift(3).fillna(0.0)
        slope_3d = (sent_3d - sent_prev_3d).clip(-2.0, 2.0)

        novelty_7d = (uniq_p.rolling(7, min_periods=1).sum() / cnt_7d.replace(0.0, np.nan)).clip(0.0, 1.0).fillna(0.0)
        contra_7d = std_p.rolling(7, min_periods=1).mean().clip(0.0, 1.0).fillna(0.0)

        # Spillover edges across tickers
        out_edges, in_edges = _load_relationship_edges(conn)
        cols = list(sent_fill.columns)
        col_idx = {c: i for i, c in enumerate(cols)}
        sent_np = sent_3d.to_numpy(dtype=np.float64)
        up_np = np.zeros_like(sent_np)
        dn_np = np.zeros_like(sent_np)
        pd_np = np.zeros_like(sent_np)
        for j, tk in enumerate(cols):
            ins = [(col_idx[src], pol, dec, rt) for src, pol, dec, rt in in_edges.get(tk, []) if src in col_idx]
            outs = [(col_idx[tgt], pol, dec, rt) for tgt, pol, dec, rt in out_edges.get(tk, []) if tgt in col_idx]
            up_list = [(i, p * d) for i, p, d, rt in ins if rt != "COMPETITOR"]
            dn_list = [(i, p * d) for i, p, d, rt in outs if rt != "COMPETITOR"]
            comp_list = [i for i, _, _, rt in (ins + outs) if rt == "COMPETITOR"]
            if up_list:
                up_np[:, j] = sum(sent_np[:, i] * w for i, w in up_list) / len(up_list)
            if dn_list:
                dn_np[:, j] = sum(sent_np[:, i] * w for i, w in dn_list) / len(dn_list)
            if comp_list:
                peer_m = sum(sent_np[:, i] for i in comp_list) / len(comp_list)
                pd_np[:, j] = sent_np[:, j] - peer_m

        # Emit only days >= start_d where the ticker actually had activity in the 7d window
        records: List[Tuple[Any, ...]] = []
        start_ts = pd.Timestamp(start_d)
        for ti, dt in enumerate(all_dates):
            if dt < start_ts:
                continue
            d_val = dt.date()
            as_of_ts = datetime(d_val.year, d_val.month, d_val.day, 23, 59, tzinfo=timezone.utc)
            for j, tk in enumerate(cols):
                c7 = float(cnt_7d.iat[ti, j])
                if c7 < 1.0:
                    continue
                c1 = float(cnt_p.iat[ti, j])
                ac = float(accel_p.iat[ti, j])
                sl = float(sent_3d.iat[ti, j])
                sp = float(slope_3d.iat[ti, j])
                nv = float(novelty_7d.iat[ti, j])
                ct = float(contra_7d.iat[ti, j])
                age_h = 12.0 if c1 == c7 else (36.0 if c1 > 0 else 84.0)
                stage = classify_stage_label(age_h, ac, sp, int(c1), int(c7))
                records.append((
                    as_of_ts, d_val, f"TICKER:{tk}", tk, "TICKER", stage,
                    age_h, round(math.exp(-age_h / 48.0), 4), round(ac, 4),
                    round(sl, 4), round(sp, 4), round(nv, 4), round(ct, 4),
                    int(c1), int(c7),
                    round(float(np.clip(up_np[ti, j], -2.0, 2.0)), 4),
                    round(float(np.clip(dn_np[ti, j], -2.0, 2.0)), 4),
                    round(float(np.clip(pd_np[ti, j], -2.0, 2.0)), 4),
                ))

        if records:
            from psycopg2.extras import execute_values
            for i in range(0, len(records), 2000):
                chunk = records[i : i + 2000]
                execute_values(
                    cur,
                    f"""
                    INSERT INTO {s}.mimir_narrative_snapshots
                        (as_of_ts, as_of_date, thread_key, ticker, tier, stage_label,
                         narr_age_hours, narr_freshness, narr_article_accel,
                         narr_sent_level, narr_sent_slope_3d, narr_novelty_ratio,
                         narr_contradiction_score, article_count_1d, article_count_7d,
                         upstream_narr_impulse, downstream_narr_echo, peer_narr_divergence,
                         source)
                    VALUES %s
                    ON CONFLICT (thread_key, as_of_date) DO NOTHING
                    """,
                    chunk,
                    template="(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'BACKFILL')",
                )
            conn.commit()
        return {"rows": len(records), "tickers": len(cols), "start_date": start_d.isoformat(), "end_date": end_d.isoformat()}
    except Exception as e:
        conn.rollback()
        logger.warning(f"[NARR_ENGINE] backfill error: {e}")
        return {"rows": 0, "error": str(e)}
    finally:
        cur.close()
        if close_conn:
            conn.close()


# ---------------------------------------------------------------------------
# Incremental DeepSeek Arc Memory (Opt-in, Low Token Cost)
# ---------------------------------------------------------------------------

def refresh_story_arcs_llm(max_arcs: int = 6, conn=None) -> Dict[str, Any]:
    """
    Summarizes top accelerating story arcs by feeding DeepSeek ONLY:
      previous arc summary + new delta headlines + catalyst events + PM/Options deltas.
    """
    from ...sentiment.llm_client import send_chat_completion

    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True
    ensure_sensor_schema(conn)
    s = settings.mimir_schema
    today = datetime.now(timezone.utc).date()
    cur = conn.cursor()
    updated = 0
    try:
        cur.execute(f"""
            SELECT thread_key, ticker, stage_label, narr_sent_level, narr_sent_slope_3d,
                   narr_article_accel, article_count_1d, article_count_7d, catalyst_types,
                   pm_news_expectation_gap, arc_json
            FROM {s}.mimir_narrative_snapshots
            WHERE as_of_date = %s AND tier = 'TICKER' AND article_count_7d >= 3
            ORDER BY ABS(narr_article_accel) + ABS(narr_sent_slope_3d) DESC
            LIMIT %s
        """, (today, max_arcs))
        targets = cur.fetchall()

        pm_state = get_polymarket_state(max_age_hours=24.0, conn=conn)
        pm_macro = pm_state.get("macro") or {}

        for (tkey, tk, stage, sent, slope, accel, c1, c7, cat_types, pm_gap, prev_arc) in targets:
            cur.execute(f"""
                SELECT a.title, si.sentiment_score
                FROM {s}.mimir_raw_articles a
                JOIN {s}.mimir_sentiment_impacts si ON si.article_id = a.id
                WHERE si.ticker = %s AND a.published_ts >= NOW() - INTERVAL '48 hours'
                ORDER BY a.published_ts DESC LIMIT 10
            """, (tk,))
            headlines = [f"{r[0]} ({float(r[1] or 0):+.2f})" for r in cur.fetchall() if r[0]]
            if not headlines:
                continue

            opt = get_latest_options_state(ticker=tk, max_age_days=7, conn=conn).get(tk) or {}
            opt_d = get_options_deltas(ticker=tk, days=3, conn=conn)
            pm_a = (pm_state.get("assets") or {}).get(tk) or {}

            prompt = (
                f"Ticker: {tk} | Stage: {stage} | 7d Sent: {sent:+.2f} | 3d Slope: {slope:+.2f} | Accel: {accel:+.2f}\n"
                f"Catalysts: {cat_types or []}\n"
                f"Polymarket: asset_disloc={pm_a.get('bull_disloc')} | fomc_shock_24h={pm_macro.get('fomc_shock_24h_bps')} | pm_news_gap={pm_gap}\n"
                f"Options: atm_iv={opt.get('atm_iv')} (3d_chg={opt_d.get('iv_change')}) | pc_vol={opt.get('put_call_vol_ratio')}\n"
                f"Previous Arc Memory: {json.dumps(prev_arc) if prev_arc else 'None'}\n"
                f"New Headlines (48h):\n- " + "\n- ".join(headlines[:8]) + "\n\n"
                "Return strict JSON with keys: arc_headline (<=12 words), anticipated_catalyst (1 sentence), "
                "expected_window (e.g. '2-5 days'), priced_in_assessment ('UNDERPRICED'|'FAIR'|'OVERHYPED'|'UNKNOWN'), "
                "confidence (0.0-1.0)."
            )
            try:
                raw = send_chat_completion(
                    messages=[
                        {"role": "system", "content": "You are MIMIR's multi-day market narrative analyst. Output strict JSON only."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.2,
                    response_format={"type": "json_object"},
                    disable_thinking=True,
                    max_tokens=300,
                    timeout=30,
                )
                arc = json.loads(raw) if isinstance(raw, str) else raw
                if not isinstance(arc, dict):
                    continue
                arc["updated_at"] = datetime.now(timezone.utc).isoformat()
                cur.execute(f"""
                    UPDATE {s}.mimir_narrative_snapshots
                    SET arc_json = %s::jsonb
                    WHERE thread_key = %s AND as_of_date = %s
                """, (json.dumps(arc), tkey, today))
                updated += 1
            except Exception as llm_err:
                logger.debug(f"[NARR_ENGINE] LLM arc skipped for {tk}: {llm_err}")

        conn.commit()
        return {"updated_arcs": updated, "considered": len(targets)}
    except Exception as e:
        conn.rollback()
        logger.warning(f"[NARR_ENGINE] refresh_story_arcs_llm error: {e}")
        return {"updated_arcs": 0, "error": str(e)}
    finally:
        cur.close()
        if close_conn:
            conn.close()


def get_story_arcs_deck(tier: Optional[str] = None, limit: int = 40, conn=None) -> Dict[str, Any]:
    """API payload for `/articles` Story Arcs Deck with 3-way expectation triangle."""
    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True
    ensure_sensor_schema(conn)
    s = settings.mimir_schema
    cur = conn.cursor()
    try:
        where_tier = "AND tier = %s" if tier in ("TICKER", "SECTOR", "MACRO") else ""
        params: List[Any] = [tier] if where_tier else []
        params.append(limit)
        cur.execute(f"""
            SELECT DISTINCT ON (thread_key)
                   thread_key, ticker, tier, as_of_date, stage_label,
                   narr_age_hours, narr_freshness, narr_article_accel,
                   narr_sent_level, narr_sent_slope_3d, narr_novelty_ratio,
                   narr_contradiction_score, article_count_1d, article_count_7d,
                   catalyst_count_7d, catalyst_types,
                   upstream_narr_impulse, downstream_narr_echo, peer_narr_divergence,
                   social_sent_level, pm_news_expectation_gap, social_vs_polymarket_gap,
                   arc_json, source
            FROM {s}.mimir_narrative_snapshots
            WHERE as_of_date >= CURRENT_DATE - INTERVAL '7 days' {where_tier}
            ORDER BY thread_key, as_of_date DESC
        """, tuple(params[:-1]))
        rows = cur.fetchall()
        pm_state = get_polymarket_state(max_age_hours=24.0, conn=conn)
        pm_macro = pm_state.get("macro") or {}
        pm_assets = pm_state.get("assets") or {}
        opt_all = get_latest_options_state(max_age_days=7, conn=conn)
        phys_all = get_recent_physical_events(days=7, conn=conn)

        arcs = []
        for r in rows:
            (tkey, tk, tr, dt, stage, age_h, fresh, accel, sent, slope,
             nov, contra, c1, c7, ccat, ctypes, up_i, dn_e, p_div,
             soc, pm_gap, soc_pm_gap, arc_j, src) = r
            pm_a = pm_assets.get(tk) or {}
            opt_a = opt_all.get(tk) or {}
            arcs.append({
                "thread_key": tkey,
                "ticker": tk,
                "tier": tr,
                "as_of_date": dt.isoformat() if dt else None,
                "stage_label": stage,
                "narr_age_hours": age_h,
                "narr_freshness": fresh,
                "narr_article_accel": accel,
                "narr_sent_level": sent,
                "narr_sent_slope_3d": slope,
                "narr_novelty_ratio": nov,
                "narr_contradiction_score": contra,
                "article_count_1d": c1,
                "article_count_7d": c7,
                "catalyst_count_7d": ccat,
                "catalyst_types": ctypes or [],
                "upstream_narr_impulse": up_i,
                "downstream_narr_echo": dn_e,
                "peer_narr_divergence": p_div,
                "social_sent_level": soc,
                "pm_news_expectation_gap": pm_gap,
                "social_vs_polymarket_gap": soc_pm_gap,
                "expectation_triangle": {
                    "news_sentiment": sent,
                    "social_sentiment": soc,
                    "options_atm_iv": opt_a.get("atm_iv"),
                    "options_pc_vol": opt_a.get("put_call_vol_ratio"),
                    "options_iv_skew": opt_a.get("iv_skew_25d_approx"),
                    "polymarket_bull_disloc": pm_a.get("bull_disloc"),
                    "polymarket_fomc_shock_24h": pm_macro.get("fomc_shock_24h_bps"),
                },
                "arc": arc_j or {},
                "source": src,
            })

        arcs.sort(
            key=lambda a: (
                0 if a["source"] == "LIVE" else 1,
                -(abs(a["narr_article_accel"] or 0.0) + abs(a["narr_sent_slope_3d"] or 0.0)),
            )
        )
        return {
            "arcs": arcs[:limit],
            "count": len(arcs[:limit]),
            "macro_pulse": pm_macro,
            "physical_events": phys_all[:10],
        }
    except Exception as e:
        logger.debug(f"[NARR_ENGINE] deck read error: {e}")
        return {"arcs": [], "count": 0, "macro_pulse": {}, "physical_events": []}
    finally:
        cur.close()
        if close_conn:
            conn.close()
