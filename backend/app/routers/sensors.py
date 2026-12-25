# backend/app/routers/sensors.py
"""
FastAPI Router for MIMIR Sensor Array, Story Arcs Deck & BMAP Relationships Map.
Prefix: /api/v1/sensors
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Query

from ..analytics.sensors.narrative_engine import (
    UNIFIED_CATALYST_TYPES,
    backfill_narrative_snapshots,
    get_story_arcs_deck,
    refresh_story_arcs_llm,
    update_narrative_snapshots_live,
)
from ..analytics.sensors.options_snapshots import get_latest_options_state
from ..analytics.sensors.physical_sensors import collect_physical_events, get_recent_physical_events
from ..analytics.sensors.polymarket_snapshots import collect_polymarket_snapshot, get_polymarket_state
from ..analytics.sensors.schema import ensure_sensor_schema
from ..analytics.sensors.sensor_context import get_macro_risk_scalar, get_ticker_sensor_context
from ..config import get_settings
from ..database import get_db_connection

logger = logging.getLogger(__name__)
settings = get_settings()
router = APIRouter()


@router.get("/status")
def get_sensor_array_status() -> Dict[str, Any]:
    """Snapshot table row counts, freshness, and current Polymarket macro risk scalar."""
    conn = get_db_connection()
    ensure_sensor_schema(conn)
    s = settings.mimir_schema
    cur = conn.cursor()
    counts: Dict[str, Any] = {}
    try:
        for tbl, ts_col in (
            ("mimir_polymarket_snapshots", "as_of_ts"),
            ("mimir_options_snapshots", "as_of_ts"),
            ("mimir_narrative_snapshots", "as_of_ts"),
            ("mimir_physical_events", "event_ts"),
        ):
            cur.execute(f"SELECT COUNT(*), MAX({ts_col}) FROM {s}.{tbl}")
            cnt, mx = cur.fetchone()
            counts[tbl] = {"rows": int(cnt or 0), "latest": mx.isoformat() if mx else None}
    except Exception as e:
        conn.rollback()
        logger.debug(f"[SENSORS_API] status note: {e}")
    finally:
        cur.close()
        conn.close()

    return {
        "tables": counts,
        "macro_risk_scalar": get_macro_risk_scalar(),
    }


@router.get("/narratives")
def get_narratives_deck(
    tier: Optional[str] = Query(None, description="TICKER | SECTOR | MACRO"),
    limit: int = Query(40, ge=1, le=120),
) -> Dict[str, Any]:
    """Returns active multi-day Story Arcs with 3-way expectation triangle."""
    return get_story_arcs_deck(tier=tier, limit=limit)


@router.post("/narratives/refresh")
def refresh_narratives(
    llm: bool = Query(False, description="Also run incremental DeepSeek arc summarization"),
    max_arcs: int = Query(6, ge=1, le=15),
) -> Dict[str, Any]:
    phys = update_narrative_snapshots_live()
    arc_res = refresh_story_arcs_llm(max_arcs=max_arcs) if llm else {"skipped": True}
    return {"physics": phys, "llm_arcs": arc_res}


@router.post("/narratives/backfill")
def trigger_narrative_backfill(
    days: int = Query(365, ge=30, le=730),
    max_tickers: int = Query(120, ge=10, le=300),
) -> Dict[str, Any]:
    return backfill_narrative_snapshots(days=days, max_tickers=max_tickers)


@router.post("/collect")
def trigger_sensor_collection(
    polymarket: bool = Query(True),
    physical: bool = Query(True),
    narratives: bool = Query(True),
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if polymarket:
        out["polymarket"] = collect_polymarket_snapshot()
    if physical:
        out["physical"] = collect_physical_events()
    if narratives:
        out["narratives"] = update_narrative_snapshots_live()
    return out


@router.get("/relationships-tickers")
def list_connected_tickers(limit: int = Query(30, ge=5, le=100)) -> Dict[str, Any]:
    """Returns the most-connected tickers in `mimir_asset_relationships` for quick selection."""
    conn = get_db_connection()
    s = settings.mimir_schema
    cur = conn.cursor()
    tickers: List[Dict[str, Any]] = []
    try:
        cur.execute(f"""
            SELECT tk, COUNT(*) AS deg FROM (
                SELECT source_key AS tk FROM {s}.mimir_asset_relationships
                WHERE is_active = TRUE AND source_type = 'ticker' AND target_type = 'ticker'
                UNION ALL
                SELECT target_key AS tk FROM {s}.mimir_asset_relationships
                WHERE is_active = TRUE AND source_type = 'ticker' AND target_type = 'ticker'
            ) e
            GROUP BY tk
            ORDER BY deg DESC, tk ASC
            LIMIT %s
        """, (limit,))
        tickers = [{"ticker": r[0], "degree": int(r[1])} for r in cur.fetchall() if r[0]]
    except Exception as e:
        conn.rollback()
        logger.debug(f"[SENSORS_API] connected tickers note: {e}")
    finally:
        cur.close()
        conn.close()
    return {"tickers": tickers}


@router.get("/relationships/{ticker}")
def get_bmap_relationship_payload(ticker: str) -> Dict[str, Any]:
    """
    Bloomberg BMAP-style hub-and-spoke payload for `/relationships`.
    Combines:
      - center ticker price, 1D/5D change, narrative stage, sensor badge
      - upstream suppliers / equipment / infra
      - downstream customers / partners
      - peers / competitors
      - Polymarket macro + asset triggers
      - Options IV / P:C / skew snapshot
      - Recent news, unified catalysts & upcoming events
      - Physical-world shock nodes
    """
    tk = (ticker or "NVDA").strip().upper()
    conn = get_db_connection()
    ensure_sensor_schema(conn)
    s = settings.mimir_schema
    cur = conn.cursor()

    suppliers: List[Dict[str, Any]] = []
    customers: List[Dict[str, Any]] = []
    peers: List[Dict[str, Any]] = []
    news_items: List[Dict[str, Any]] = []
    events_items: List[Dict[str, Any]] = []
    catalysts: List[Dict[str, Any]] = []
    price_info: Dict[str, Any] = {"close": None, "chg_1d_pct": None, "chg_5d_pct": None}
    narr_info: Dict[str, Any] = {}

    try:
        # 1. Center price & 1D/5D change
        cur.execute(f"""
            SELECT date, close FROM {s}.v_mimir_daily_ohlcv
            WHERE ticker = %s ORDER BY date DESC LIMIT 6
        """, (tk,))
        px_rows = cur.fetchall()
        if px_rows:
            last_c = float(px_rows[0][1])
            price_info["close"] = round(last_c, 2)
            if len(px_rows) >= 2 and float(px_rows[1][1]) > 0:
                price_info["chg_1d_pct"] = round((last_c / float(px_rows[1][1]) - 1.0) * 100.0, 2)
            if len(px_rows) >= 6 and float(px_rows[5][1]) > 0:
                price_info["chg_5d_pct"] = round((last_c / float(px_rows[5][1]) - 1.0) * 100.0, 2)

        # 2. Relationships (both directions)
        cur.execute(f"""
            SELECT source_key, target_key, COALESCE(relationship_type, 'SUPPLIER'),
                   COALESCE(polarity, 1.0), COALESCE(decay_factor, 0.7),
                   COALESCE(lead_lag_hours, 24), COALESCE(revenue_exposure_pct, 0.0)
            FROM {s}.mimir_asset_relationships
            WHERE is_active = TRUE AND source_type = 'ticker' AND target_type = 'ticker'
              AND (UPPER(source_key) = %s OR UPPER(target_key) = %s)
        """, (tk, tk))
        rel_rows = cur.fetchall()

        related_tickers = set()
        seen_up, seen_dn, seen_peer = set(), set(), set()
        raw_edges = []
        for src, tgt, rtype, pol, dec, lag_h, rev_pct in rel_rows:
            sk, tgk = src.strip().upper(), tgt.strip().upper()
            other = tgk if sk == tk else sk
            related_tickers.add(other)
            raw_edges.append((sk, tgk, other, str(rtype), float(pol), float(dec), int(lag_h), float(rev_pct)))

        # Batch fetch 7d sentiment + 1d return for related tickers
        sent_by_tk: Dict[str, float] = {}
        chg_by_tk: Dict[str, float] = {}
        if related_tickers:
            rt_list = list(related_tickers)
            cur.execute(f"""
                SELECT si.ticker, AVG(si.sentiment_score)
                FROM {s}.mimir_sentiment_impacts si
                JOIN {s}.mimir_raw_articles a ON a.id = si.article_id
                WHERE si.ticker = ANY(%s) AND a.published_ts >= NOW() - INTERVAL '7 days'
                GROUP BY si.ticker
            """, (rt_list,))
            for rtk, sc in cur.fetchall():
                if rtk and sc is not None:
                    sent_by_tk[rtk.upper()] = round(float(sc), 3)

            cur.execute(f"""
                SELECT ticker, close, date FROM (
                    SELECT ticker, close, date,
                           ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY date DESC) AS rn
                    FROM {s}.v_mimir_daily_ohlcv
                    WHERE ticker = ANY(%s)
                ) sub WHERE rn <= 2
            """, (rt_list,))
            px_map: Dict[str, List[float]] = {}
            for rtk, c, _ in cur.fetchall():
                px_map.setdefault(rtk.upper(), []).append(float(c))
            for rtk, vals in px_map.items():
                if len(vals) >= 2 and vals[1] > 0:
                    chg_by_tk[rtk] = round((vals[0] / vals[1] - 1.0) * 100.0, 2)

        for sk, tgk, other, rtype, pol, dec, lag_h, rev_pct in raw_edges:
            node = {
                "ticker": other,
                "relationship_type": rtype,
                "polarity": pol,
                "decay_factor": round(dec, 2),
                "lead_lag_hours": lag_h,
                "revenue_exposure_pct": round(rev_pct, 1),
                "sentiment_7d": sent_by_tk.get(other),
                "chg_1d_pct": chg_by_tk.get(other),
            }
            if rtype == "COMPETITOR":
                if other not in seen_peer:
                    seen_peer.add(other)
                    peers.append(node)
            elif rtype == "CUSTOMER":
                if other not in seen_dn:
                    seen_dn.add(other)
                    customers.append(node)
            else:
                if sk == tk and other not in seen_up:
                    seen_up.add(other)
                    suppliers.append(node)
                elif other not in seen_dn:
                    seen_dn.add(other)
                    customers.append(node)

        # 3. Latest Narrative Snapshot
        cur.execute(f"""
            SELECT stage_label, narr_age_hours, narr_article_accel, narr_sent_level,
                   narr_sent_slope_3d, narr_novelty_ratio, upstream_narr_impulse,
                   peer_narr_divergence, pm_news_expectation_gap, social_vs_polymarket_gap,
                   arc_json, as_of_date, source
            FROM {s}.mimir_narrative_snapshots
            WHERE thread_key = %s
            ORDER BY as_of_date DESC LIMIT 1
        """, (f"TICKER:{tk}",))
        nr = cur.fetchone()
        if nr:
            narr_info = {
                "stage_label": nr[0],
                "narr_age_hours": nr[1],
                "narr_article_accel": nr[2],
                "narr_sent_level": nr[3],
                "narr_sent_slope_3d": nr[4],
                "narr_novelty_ratio": nr[5],
                "upstream_narr_impulse": nr[6],
                "peer_narr_divergence": nr[7],
                "pm_news_expectation_gap": nr[8],
                "social_vs_polymarket_gap": nr[9],
                "arc": nr[10] or {},
                "as_of_date": nr[11].isoformat() if nr[11] else None,
                "source": nr[12],
            }

        # 4. Recent news (top 6)
        cur.execute(f"""
            SELECT a.title, a.source_name, a.published_ts, si.sentiment_score
            FROM {s}.mimir_raw_articles a
            JOIN {s}.mimir_sentiment_impacts si ON si.article_id = a.id
            WHERE si.ticker = %s
            ORDER BY a.published_ts DESC LIMIT 6
        """, (tk,))
        for title, src_n, ts, sc in cur.fetchall():
            news_items.append({
                "title": title,
                "source": src_n,
                "ts": ts.isoformat() if ts else None,
                "sentiment": round(float(sc), 2) if sc is not None else 0.0,
            })

        # 5. Unified Catalyst Events (last 14d)
        cur.execute(f"""
            SELECT catalyst_type, headline, conviction_score, created_at
            FROM {s}.mimir_trade_signals
            WHERE ticker = %s AND catalyst_type = ANY(%s)
              AND created_at >= NOW() - INTERVAL '14 days'
            ORDER BY created_at DESC LIMIT 6
        """, (tk, list(UNIFIED_CATALYST_TYPES)))
        for ctype, hl, conv, ts in cur.fetchall():
            catalysts.append({
                "catalyst_type": ctype,
                "headline": (hl or "")[:120],
                "conviction": float(conv) if conv is not None else None,
                "ts": ts.isoformat() if ts else None,
            })

        # 6. Upcoming Earnings / Global Events
        cur.execute(f"""
            SELECT earnings_date, earnings_time, estimated_eps
            FROM {s}.mimir_earnings_calendar
            WHERE ticker = %s AND earnings_date >= CURRENT_DATE
            ORDER BY earnings_date ASC LIMIT 2
        """, (tk,))
        for ed, et, eps in cur.fetchall():
            events_items.append({
                "kind": "EARNINGS",
                "title": f"{tk} Earnings ({et or 'TBA'})",
                "date": ed.isoformat() if ed else None,
                "detail": f"Est EPS: {eps}" if eps is not None else None,
            })
        cur.execute(f"""
            SELECT event_title, event_time, event_category, importance
            FROM {s}.mimir_upcoming_events
            WHERE event_time >= NOW() - INTERVAL '1 day'
            ORDER BY event_time ASC LIMIT 4
        """)
        for etitle, etime, ecat, imp in cur.fetchall():
            events_items.append({
                "kind": ecat or "EVENT",
                "title": etitle,
                "date": etime.isoformat() if etime else None,
                "detail": imp,
            })
    except Exception as e:
        conn.rollback()
        logger.debug(f"[SENSORS_API] bmap note for {tk}: {e}")
    finally:
        cur.close()
        conn.close()

    sensor_ctx = get_ticker_sensor_context(tk)
    phys_events = get_recent_physical_events(ticker=tk, days=14)
    pm_state = get_polymarket_state(max_age_hours=24.0)
    opt_state = get_latest_options_state(ticker=tk, max_age_days=7).get(tk) or {}

    return {
        "ticker": tk,
        "price": price_info,
        "narrative": narr_info,
        "sensor_context": sensor_ctx,
        "spokes": {
            "suppliers": suppliers[:12],
            "customers": customers[:12],
            "peers": peers[:12],
            "polymarket": {
                "macro": pm_state.get("macro") or {},
                "asset": (pm_state.get("assets") or {}).get(tk) or {},
            },
            "options": opt_state,
            "news": news_items,
            "catalysts": catalysts,
            "events": events_items[:6],
            "physical": phys_events[:6],
        },
    }
