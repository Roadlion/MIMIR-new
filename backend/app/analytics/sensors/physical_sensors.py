# backend/app/analytics/sensors/physical_sensors.py
"""
Physical-World Supply-Chain Sensor Adapter (Optional, No 3D Globe)
==================================================================
Inspired by `bilawalsidhu/gods-eye-view`, distilled to the two high-signal
real-world feeds that actually matter to equities & commodities:

  1. USGS Earthquake GeoJSON feed (free, zero API key):
     Filters `M >= 6.0` events inside critical semiconductor, mining, energy,
     or maritime chokepoint bounding boxes -> maps to affected tickers/sectors.
  2. Maritime Chokepoint Pressure (derived from MIMIR's own news archive):
     Scores recent article spikes mentioning Suez, Panama, Hormuz, Malacca,
     Taiwan Strait, or Red Sea shipping disruptions.

All events land in `mimir_physical_events` keyed by `event_key` (idempotent).
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests

from ...config import get_settings
from ...database import get_db_connection
from .schema import ensure_sensor_schema

logger = logging.getLogger(__name__)
settings = get_settings()

USGS_FEED_URL = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/4.5_day.geojson"
MIN_QUAKE_MAGNITUDE = 6.0

# (region_key, (lat_min, lat_max, lon_min, lon_max), tickers, sectors)
CRITICAL_REGIONS: List[Tuple[str, Tuple[float, float, float, float], List[str], List[str]]] = [
    ("TAIWAN_SEMI_HUB", (21.5, 25.5, 119.5, 122.5), ["TSM", "NVDA", "AAPL", "AMD", "AVGO", "ASML"], ["SMH", "XLK"]),
    ("JAPAN_SEMI_AUTO", (31.0, 41.5, 129.0, 143.0), ["TM", "SONY", "ASML", "AMAT", "LRCX", "MU"], ["SMH", "XLY"]),
    ("KOREA_MEMORY_HUB", (34.0, 38.5, 125.5, 130.0), ["MU", "NVDA", "AAPL", "WDC", "STX"], ["SMH", "XLK"]),
    ("CHILE_PERU_COPPER", (-34.0, -5.0, -76.0, -67.0), ["FCX", "SCCO", "BHP", "RIO", "TSLA"], ["XLB", "XLI"]),
    ("US_GULF_ENERGY", (25.0, 31.0, -98.0, -86.0), ["XOM", "CVX", "SLB", "COP", "USO"], ["XLE"]),
    ("MALACCA_STRAIT", (-1.0, 6.0, 99.0, 105.0), ["TSM", "NVDA", "AAPL", "FDX", "UPS"], ["XLI", "XLE"]),
]

CHOKEPOINT_PATTERNS: List[Tuple[str, str, List[str], List[str]]] = [
    ("SUEZ_RED_SEA", r"\b(?:suez|red sea|houthi|bab el-mandeb)\b", ["ZIM", "MATX", "FDX", "UPS", "XOM", "CVX"], ["XLI", "XLE"]),
    ("HORMUZ_GULF", r"\b(?:strait of hormuz|persian gulf.*tanker|hormuz)\b", ["XOM", "CVX", "COP", "OXY", "SLB"], ["XLE"]),
    ("PANAMA_CANAL", r"\b(?:panama canal)\b", ["FDX", "UPS", "UNP", "NSC", "MATX"], ["XLI"]),
    ("TAIWAN_STRAIT", r"\b(?:taiwan strait|blockade.*taiwan|taiwan.*shipping)\b", ["TSM", "NVDA", "AAPL", "AMD", "ASML"], ["SMH", "XLK"]),
    ("MALACCA_STRAIT", r"\b(?:strait of malacca|malacca strait)\b", ["XOM", "CVX", "TSM", "FDX"], ["XLE", "XLI"]),
]


def match_critical_region(lat: float, lon: float) -> Optional[Tuple[str, List[str], List[str]]]:
    for region, (la0, la1, lo0, lo1), tickers, sectors in CRITICAL_REGIONS:
        if la0 <= lat <= la1 and lo0 <= lon <= lo1:
            return region, tickers, sectors
    return None


def parse_usgs_geojson(payload: Dict[str, Any], min_mag: float = MIN_QUAKE_MAGNITUDE) -> List[Dict[str, Any]]:
    """Pure parser converting USGS GeoJSON features into `mimir_physical_events` rows."""
    events: List[Dict[str, Any]] = []
    for feat in payload.get("features") or []:
        props = feat.get("properties") or {}
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates") or []
        if len(coords) < 2:
            continue
        mag = props.get("mag")
        if mag is None or float(mag) < min_mag:
            continue
        mag_f = float(mag)
        lon, lat = float(coords[0]), float(coords[1])
        match = match_critical_region(lat, lon)
        if not match:
            continue
        region, tickers, sectors = match
        fid = str(feat.get("id") or f"{lat:.2f}_{lon:.2f}_{props.get('time')}")
        ts_ms = props.get("time")
        event_ts = (
            datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
            if ts_ms
            else datetime.now(timezone.utc)
        )
        # Severity scaled cleanly: M6.0 -> 0.4, M7.0 -> 0.7, M8.0+ -> 1.0
        severity = round(min(1.0, max(0.25, 0.4 + (mag_f - 6.0) * 0.3)), 3)
        events.append({
            "event_key": f"USGS:{fid}",
            "sensor": "USGS_QUAKE",
            "event_ts": event_ts,
            "region": region,
            "title": str(props.get("title") or f"M{mag_f:.1f} earthquake near {region}"),
            "magnitude": mag_f,
            "severity": severity,
            "lat": lat,
            "lon": lon,
            "affected_tickers": tickers,
            "affected_sectors": sectors,
            "raw_json": {"url": props.get("url"), "tsunami": props.get("tsunami"), "place": props.get("place")},
        })
    return events


def scan_usgs_earthquakes(min_mag: float = MIN_QUAKE_MAGNITUDE, timeout: int = 10) -> List[Dict[str, Any]]:
    try:
        r = requests.get(USGS_FEED_URL, timeout=timeout, headers={"User-Agent": "MIMIR-Quant/1.0"})
        if r.status_code != 200:
            return []
        return parse_usgs_geojson(r.json(), min_mag=min_mag)
    except Exception as e:
        logger.debug(f"[PHYSICAL] USGS fetch skipped: {e}")
        return []


def scan_chokepoint_news_pressure(conn, lookback_hours: int = 48) -> List[Dict[str, Any]]:
    """
    Detects maritime chokepoint disruption surges from MIMIR's own article table.
    Emits an event when >= 3 distinct articles mention a chokepoint with negative
    sentiment or disruption keywords in the lookback window.
    """
    s = settings.mimir_schema
    cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
    events: List[Dict[str, Any]] = []
    cur = conn.cursor()
    try:
        cur.execute(f"""
            SELECT a.title, a.published_ts
            FROM {s}.mimir_raw_articles a
            WHERE a.published_ts >= %s
              AND a.title ~* '(suez|red sea|houthi|hormuz|panama canal|taiwan strait|malacca)'
            ORDER BY a.published_ts DESC
            LIMIT 200
        """, (cutoff,))
        rows = cur.fetchall()
    except Exception as e:
        try:
            conn.rollback()
        except Exception:
            pass
        logger.debug(f"[PHYSICAL] chokepoint query note: {e}")
        return []
    finally:
        cur.close()

    if not rows:
        return []

    day_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    disrupt_rx = re.compile(r"\b(?:attack|block|halt|delay|rerout|strike|closure|suspend|disrupt|drought|queue|surge|risk|threat|war|sanction)\b", re.IGNORECASE)
    for region, pattern, tickers, sectors in CHOKEPOINT_PATTERNS:
        rx = re.compile(pattern, re.IGNORECASE)
        hits = [(t, ts) for t, ts in rows if t and rx.search(t)]
        disrupt_hits = [h for h in hits if disrupt_rx.search(h[0])]
        if len(hits) >= 3 and len(disrupt_hits) >= 2:
            sev = round(min(1.0, 0.25 + 0.08 * len(disrupt_hits)), 3)
            latest_ts = max(h[1] for h in hits if h[1] is not None)
            if latest_ts.tzinfo is None:
                latest_ts = latest_ts.replace(tzinfo=timezone.utc)
            events.append({
                "event_key": f"CHOKE:{region}:{day_tag}",
                "sensor": "CHOKEPOINT_NEWS",
                "event_ts": latest_ts,
                "region": region,
                "title": f"{region.replace('_', ' ').title()} shipping pressure ({len(disrupt_hits)} disruption / {len(hits)} total articles in {lookback_hours}h)",
                "magnitude": float(len(disrupt_hits)),
                "severity": sev,
                "lat": None,
                "lon": None,
                "affected_tickers": tickers,
                "affected_sectors": sectors,
                "raw_json": {"sample_titles": [h[0] for h in disrupt_hits[:5]], "hits": len(hits)},
            })
    return events


def collect_physical_events(conn=None, fetch_usgs: bool = True) -> Dict[str, Any]:
    """Runs USGS + chokepoint scanners and upserts events idempotently."""
    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True
    ensure_sensor_schema(conn)

    events: List[Dict[str, Any]] = []
    if fetch_usgs:
        events.extend(scan_usgs_earthquakes())
    events.extend(scan_chokepoint_news_pressure(conn))

    if not events:
        if close_conn:
            conn.close()
        return {"events": 0}

    s = settings.mimir_schema
    cur = conn.cursor()
    inserted = 0
    try:
        for ev in events:
            cur.execute(f"""
                INSERT INTO {s}.mimir_physical_events
                    (event_key, sensor, event_ts, region, title, magnitude, severity,
                     lat, lon, affected_tickers, affected_sectors, raw_json)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb)
                ON CONFLICT (event_key) DO UPDATE
                    SET severity = GREATEST({s}.mimir_physical_events.severity, EXCLUDED.severity),
                        magnitude = GREATEST(COALESCE({s}.mimir_physical_events.magnitude, 0), COALESCE(EXCLUDED.magnitude, 0)),
                        title = EXCLUDED.title,
                        raw_json = EXCLUDED.raw_json
            """, (
                ev["event_key"], ev["sensor"], ev["event_ts"], ev["region"], ev["title"],
                ev["magnitude"], ev["severity"], ev["lat"], ev["lon"],
                json.dumps(ev["affected_tickers"]), json.dumps(ev["affected_sectors"]),
                json.dumps(ev["raw_json"], default=str),
            ))
            inserted += 1
        conn.commit()
        return {"events": inserted}
    except Exception as e:
        conn.rollback()
        logger.warning(f"[PHYSICAL] persist error: {e}")
        return {"events": 0, "error": str(e)}
    finally:
        cur.close()
        if close_conn:
            conn.close()


def get_recent_physical_events(
    ticker: Optional[str] = None,
    days: int = 7,
    as_of: Optional[datetime] = None,
    conn=None,
) -> List[Dict[str, Any]]:
    cutoff = as_of or datetime.now(timezone.utc)
    floor_ts = cutoff - timedelta(days=days)
    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True
    s = settings.mimir_schema
    cur = conn.cursor()
    out: List[Dict[str, Any]] = []
    try:
        cur.execute(f"""
            SELECT event_key, sensor, event_ts, region, title, magnitude, severity,
                   affected_tickers, affected_sectors
            FROM {s}.mimir_physical_events
            WHERE event_ts <= %s AND event_ts >= %s
            ORDER BY severity DESC, event_ts DESC
            LIMIT 50
        """, (cutoff, floor_ts))
        tk_u = ticker.strip().upper() if ticker else None
        for key, sensor, ts, region, title, mag, sev, tks, secs in cur.fetchall():
            tks_list = list(tks or [])
            if tk_u and tk_u not in [x.upper() for x in tks_list]:
                continue
            out.append({
                "event_key": key,
                "sensor": sensor,
                "event_ts": ts.isoformat() if ts else None,
                "region": region,
                "title": title,
                "magnitude": mag,
                "severity": sev,
                "affected_tickers": tks_list,
                "affected_sectors": list(secs or []),
            })
    except Exception as e:
        try:
            conn.rollback()
        except Exception:
            pass
        logger.debug(f"[PHYSICAL] read note: {e}")
    finally:
        cur.close()
        if close_conn:
            conn.close()
    return out
