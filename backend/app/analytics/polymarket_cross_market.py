# backend/app/analytics/polymarket_cross_market.py
"""
MIMIR Path B — Polymarket Cross-Market Alpha & MT5 Execution Bridge
===================================================================
Adapts live Polymarket Gamma + CLOB data into actionable signals and guarded
order execution on MetaTrader 5 (US Equities, Futures/Gold/S&P 500, and Crypto)
— without needing to deposit funds on Polymarket.

Components:
  1. Macro & FOMC Pulse (`scan_polymarket_macro_pulse`)
     - Extracts the upcoming FOMC meeting rate-decision probability distribution
       (+50, +25, 0, -25, -50 bps) and its 24h repricing shock (CLOB price history).
     - Tracks active US Recession probability and 24h delta.
     - Produces a structured macro regime & directional bias for Gold (XAUUSD)
       and S&P 500 (US500).

  2. Unified Cross-Market Scanner (`scan_cross_market_mt5_signals`)
     - US Equities (Validated Edge 4): Bearish Polymarket dislocation -> MT5 5D Short.
     - Futures (Gold GC -> XAUUSD, S&P 500 SPX -> US500): Strike-ladder Student-t
       dislocation combined with FOMC 24h macro repricing shock.
     - Crypto (BTC -> BTCUSD, ETH -> ETHUSD, SOL -> SOLUSD): Volume-weighted
       strike-ladder skew & tail dislocation with parabolic-regime awareness.

  3. Guarded MT5 Execution Bridge (`execute_polymarket_signal_on_mt5`)
     - Dry-run preview by default (`dry_run=True`).
     - Dedicated MT5 magic number (202620) & `PM_` comment attribution.
     - Enforces `LIVE_TRADING_ENABLED`, broker symbol resolution, risk-based lot
       sizing, duplicate-position & cooldown guards, and max concurrent position caps.
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np

from backend.app.analytics.polymarket_edge_engine import (
    CRYPTO_SPECS,
    PROJECT_ROOT,
    _already_touched,
    _get_http_session,
    discover_active_price_markets,
    fetch_clob_book_snapshot,
    fetch_underlying_stats,
    is_nyse_trading_day,
    prob_student_t_mc,
    remaining_nyse_trading_days,
    scan_edge4_equity_bearish,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Configuration
# ---------------------------------------------------------------------------

POLYMARKET_MT5_MAGIC = 202620
DEFAULT_EXEC_LOG_PATH = PROJECT_ROOT / "state" / "polymarket_mt5_exec_log.json"

FUTURES_SPECS: List[Tuple[str, str, str, List[str], str]] = [
    # (asset_key, yf_ticker, mt5_symbol, gamma_queries, match_regex)
    ("GC", "GC=F", "XAUUSD", ["Gold (GC)", "Gold hit", "Gold dip"], r"\bgold\b|\(gc\)"),
    ("SPX", "^GSPC", "US500", ["S&P 500 (SPX)", "SPX hit"], r"s&p\s*500|\bspx\b"),
]

CRYPTO_MT5_MAP: Dict[str, str] = {
    "BTC": "BTCUSD",
    "ETH": "ETHUSD",
    "SOL": "SOLUSD",
}

MACRO_CACHE_TTL_SEC = 300
CROSS_CACHE_TTL_SEC = 300

_CROSS_LOCK = threading.RLock()
_MACRO_CACHE: Tuple[float, Optional[Dict[str, Any]]] = (0.0, None)
_CROSS_CACHE: Tuple[float, Optional[Dict[str, Any]]] = (0.0, None)

# Thresholds
FOMC_SHOCK_BPS_THRESHOLD = 3.0        # >= 3.0 bps 24h repricing = active macro shock
FUTURES_DISLOC_THRESHOLD = 0.08       # 8% volume-weighted strike dislocation
CRYPTO_DISLOC_THRESHOLD = 0.10        # 10% volume-weighted strike dislocation
DEFAULT_RISK_USD = 25.0
DEFAULT_MAX_LOT_SIZE = 1.0
DEFAULT_MAX_CONCURRENT_POSITIONS = 3
DEFAULT_COOLDOWN_HOURS = 24.0


# ---------------------------------------------------------------------------
# Parsing Helpers (FOMC Rate Buckets & CLOB 24h Price Delta)
# ---------------------------------------------------------------------------

def parse_fomc_rate_bucket(question: str) -> Optional[int]:
    """
    Parses an FOMC rate-decision question into signed basis points:
      +50, +25, 0, -25, -50.
    Returns None if the question is not a single-meeting FOMC bps outcome.
    """
    q = (question or "").strip()
    ql = q.lower()
    if "fed" not in ql or "rate" not in ql:
        return None
    if "no change" in ql or "unchanged" in ql or "hold" in ql:
        return 0

    is_inc = any(k in ql for k in ("increase", "hike", "raise"))
    is_dec = any(k in ql for k in ("decrease", "cut", "lower"))
    if not (is_inc or is_dec):
        return None

    m = re.search(r"(\d+)\+?\s*(?:bps|basis points)", ql)
    if not m:
        return None
    bps = int(m.group(1))
    if bps not in (25, 50, 75, 100):
        return None
    return bps if is_inc else -bps


def _extract_yes_price_from_market(m: Dict[str, Any]) -> Optional[float]:
    """Reads YES mid/last price from Gamma `outcomePrices`."""
    raw = m.get("outcomePrices")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return None
    if isinstance(raw, list) and len(raw) >= 1:
        try:
            val = float(raw[0])
            if 0.0 <= val <= 1.0:
                return val
        except (TypeError, ValueError):
            return None
    return None


def _extract_yes_token(m: Dict[str, Any]) -> Optional[str]:
    tids = m.get("clobTokenIds")
    if isinstance(tids, str):
        try:
            tids = json.loads(tids)
        except Exception:
            return None
    if isinstance(tids, list) and tids:
        return str(tids[0])
    return None


def fetch_clob_24h_price_delta(yes_token_id: str) -> Optional[float]:
    """
    Fetches 24h probability change (latest - earliest over 1d) from Polymarket CLOB
    `/prices-history`. Returns None on timeout/error (non-fatal).
    """
    if not yes_token_id:
        return None
    try:
        r = _get_http_session().get(
            "https://clob.polymarket.com/prices-history",
            params={"market": yes_token_id, "interval": "1d", "fidelity": 60},
            timeout=(4, 7),
        )
        if r.status_code != 200:
            return None
        hist = r.json().get("history") or []
        if len(hist) < 2:
            return 0.0
        p_start = float(hist[0]["p"])
        p_end = float(hist[-1]["p"])
        return round(p_end - p_start, 4)
    except Exception as exc:
        logger.debug(f"[POLY_CROSS] 24h history fetch failed for {yes_token_id}: {exc}")
        return None


def compute_fomc_distribution(buckets: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Aggregates FOMC bps buckets into normalized probabilities, expected rate change
    in bps, and 24h repricing delta in bps.
    """
    if not buckets:
        return {
            "expected_bps": 0.0,
            "delta_24h_bps": 0.0,
            "hawkish_prob": 0.0,
            "hold_prob": 0.0,
            "dovish_prob": 0.0,
            "total_volume": 0.0,
            "buckets": [],
        }

    # Deduplicate by bps keeping highest-volume contract per meeting
    by_bps: Dict[int, Dict[str, Any]] = {}
    for b in buckets:
        bps = int(b["bps"])
        if bps not in by_bps or b["volume"] > by_bps[bps]["volume"]:
            by_bps[bps] = dict(b)

    deduped = sorted(by_bps.values(), key=lambda x: x["bps"])
    prob_sum = sum(max(0.0, float(x["yes_prob"])) for x in deduped)
    norm = prob_sum if prob_sum > 0.05 else 1.0

    exp_bps = 0.0
    delta_bps = 0.0
    hawkish_p = 0.0
    hold_p = 0.0
    dovish_p = 0.0
    total_vol = 0.0

    for x in deduped:
        p = max(0.0, float(x["yes_prob"])) / norm
        d24 = float(x.get("delta_24h") or 0.0) / norm
        bps = int(x["bps"])
        x["norm_prob"] = round(p, 4)
        exp_bps += bps * p
        delta_bps += bps * d24
        if bps > 0:
            hawkish_p += p
        elif bps < 0:
            dovish_p += p
        else:
            hold_p += p
        total_vol += float(x.get("volume") or 0.0)

    return {
        "expected_bps": round(exp_bps, 2),
        "delta_24h_bps": round(delta_bps, 2),
        "hawkish_prob": round(hawkish_p, 4),
        "hold_prob": round(hold_p, 4),
        "dovish_prob": round(dovish_p, 4),
        "total_volume": round(total_vol, 2),
        "buckets": deduped,
    }


def classify_macro_regime(
    expected_bps: float,
    delta_24h_bps: float,
    recession_prob: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Translates FOMC expected bps + 24h shock + recession probability into
    a transparent macro regime & directional bias for Gold (XAUUSD) and S&P 500 (US500).
    """
    if delta_24h_bps >= FOMC_SHOCK_BPS_THRESHOLD:
        regime = "HAWKISH_SHOCK"
        gold_bias = "BEARISH"
        spx_bias = "BEARISH"
        summary = f"Hawkish 24h FOMC repricing (+{delta_24h_bps:.1f} bps) pressures Gold & Equities."
    elif delta_24h_bps <= -FOMC_SHOCK_BPS_THRESHOLD:
        regime = "DOVISH_SHOCK"
        gold_bias = "BULLISH"
        spx_bias = "BULLISH"
        summary = f"Dovish 24h FOMC repricing ({delta_24h_bps:.1f} bps) supports Gold & Equities."
    elif expected_bps >= 12.5:
        regime = "HAWKISH_PRICED"
        gold_bias = "CAUTION_BEARISH"
        spx_bias = "CAUTION_BEARISH"
        summary = f"Market prices Fed hike ({expected_bps:+.1f} bps expected); tight financial conditions."
    elif expected_bps <= -12.5:
        regime = "DOVISH_PRICED"
        gold_bias = "BULLISH_TAILWIND"
        spx_bias = "BULLISH_TAILWIND"
        summary = f"Market prices Fed cut ({expected_bps:+.1f} bps expected); easing tailwind."
    else:
        regime = "NEUTRAL"
        gold_bias = "NEUTRAL"
        spx_bias = "NEUTRAL"
        summary = f"FOMC pricing stable ({expected_bps:+.1f} bps expected, 24h delta {delta_24h_bps:+.1f} bps)."

    if recession_prob is not None and recession_prob >= 0.45:
        if spx_bias == "NEUTRAL":
            spx_bias = "CAUTION_BEARISH"
        if gold_bias == "NEUTRAL":
            gold_bias = "BULLISH_TAILWIND"
        summary += f" Elevated US recession odds ({recession_prob * 100:.1f}%)."

    return {
        "regime": regime,
        "gold_bias": gold_bias,
        "spx_bias": spx_bias,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# 1. Live Macro & FOMC Pulse Scanner
# ---------------------------------------------------------------------------

def scan_polymarket_macro_pulse(force_refresh: bool = False) -> Dict[str, Any]:
    """
    Queries Polymarket Gamma + CLOB history for the nearest upcoming FOMC meeting
    and active US recession markets to produce a live Macro Pulse for Futures & Gold.
    """
    global _MACRO_CACHE
    now = time.time()
    with _CROSS_LOCK:
        if not force_refresh and _MACRO_CACHE[1] is not None and (now - _MACRO_CACHE[0] < MACRO_CACHE_TTL_SEC):
            return _MACRO_CACHE[1]

    today_utc = datetime.now(timezone.utc).date()
    sess = _get_http_session()

    # 1) Discover nearest upcoming FOMC meeting contracts
    fomc_by_end: Dict[str, List[Dict[str, Any]]] = {}
    for q in ("FOMC", "Fed interest rates"):
        try:
            r = sess.get(
                "https://gamma-api.polymarket.com/public-search",
                params={"q": q, "limit_per_type": 15},
                timeout=(6, 10),
            )
            if r.status_code != 200:
                continue
            for ev in r.json().get("events", []):
                ev_title = str(ev.get("title") or "")
                for m in ev.get("markets", []):
                    if m.get("closed") or not m.get("active", True):
                        continue
                    vol = float(m.get("volumeNum") or m.get("volume") or 0.0)
                    if vol < 5_000.0:
                        continue
                    question = str(m.get("question") or "")
                    bps = parse_fomc_rate_bucket(question)
                    if bps is None:
                        continue
                    end_raw = m.get("endDate") or m.get("endDateIso")
                    if not end_raw:
                        continue
                    try:
                        end_d = date.fromisoformat(str(end_raw)[:10])
                    except Exception:
                        continue
                    if end_d <= today_utc:
                        continue
                    yes_p = _extract_yes_price_from_market(m)
                    if yes_p is None:
                        continue
                    gamma_d24 = m.get("oneDayPriceChange")
                    try:
                        gamma_d24 = float(gamma_d24) if gamma_d24 is not None else None
                    except (TypeError, ValueError):
                        gamma_d24 = None
                    fomc_by_end.setdefault(end_d.isoformat(), []).append({
                        "market_id": str(m.get("id") or ""),
                        "event_title": ev_title,
                        "question": question,
                        "bps": bps,
                        "end_date": end_d.isoformat(),
                        "volume": round(vol, 2),
                        "yes_prob": round(yes_p, 4),
                        "yes_token": _extract_yes_token(m) or "",
                        "gamma_delta_24h": gamma_d24,
                    })
        except Exception as exc:
            logger.debug(f"[POLY_CROSS] FOMC search failed ({q}): {exc}")

    # Pick nearest upcoming FOMC meeting that has >= 2 distinct bps buckets
    selected_meeting_date: Optional[str] = None
    selected_buckets: List[Dict[str, Any]] = []
    for end_iso in sorted(fomc_by_end.keys()):
        b_list = fomc_by_end[end_iso]
        distinct_bps = {b["bps"] for b in b_list}
        if len(distinct_bps) >= 2:
            selected_meeting_date = end_iso
            selected_buckets = b_list
            break
    if not selected_buckets and fomc_by_end:
        selected_meeting_date = sorted(fomc_by_end.keys())[0]
        selected_buckets = fomc_by_end[selected_meeting_date]

    # 2) Discover active US recession markets
    recession_markets: List[Dict[str, Any]] = []
    try:
        r = sess.get(
            "https://gamma-api.polymarket.com/public-search",
            params={"q": "US recession", "limit_per_type": 10},
            timeout=(6, 10),
        )
        if r.status_code == 200:
            seen_ids = set()
            for ev in r.json().get("events", []):
                for m in ev.get("markets", []):
                    mid = str(m.get("id") or "")
                    if not mid or mid in seen_ids or m.get("closed") or not m.get("active", True):
                        continue
                    question = str(m.get("question") or "")
                    if not re.search(r"\bus\b.*recession|recession.*\bus\b", question, re.IGNORECASE):
                        continue
                    vol = float(m.get("volumeNum") or m.get("volume") or 0.0)
                    if vol < 5_000.0:
                        continue
                    yes_p = _extract_yes_price_from_market(m)
                    if yes_p is None:
                        continue
                    end_raw = str(m.get("endDate") or m.get("endDateIso") or "")[:10]
                    gamma_d24 = m.get("oneDayPriceChange")
                    try:
                        gamma_d24 = float(gamma_d24) if gamma_d24 is not None else None
                    except (TypeError, ValueError):
                        gamma_d24 = None
                    seen_ids.add(mid)
                    recession_markets.append({
                        "market_id": mid,
                        "question": question,
                        "end_date": end_raw,
                        "volume": round(vol, 2),
                        "yes_prob": round(yes_p, 4),
                        "yes_token": _extract_yes_token(m) or "",
                        "gamma_delta_24h": gamma_d24,
                    })
    except Exception as exc:
        logger.debug(f"[POLY_CROSS] Recession search failed: {exc}")

    recession_markets.sort(key=lambda x: x["volume"], reverse=True)
    # Pick highest-volume active recession contract that isn't trivially resolved (0.02..0.98), else highest volume
    primary_recession = next(
        (m for m in recession_markets if 0.02 <= m["yes_prob"] <= 0.98),
        recession_markets[0] if recession_markets else None,
    )

    # 3) Use Gamma's native oneDayPriceChange; fall back to CLOB 24h history only when missing
    tokens_to_fetch = [
        b["yes_token"]
        for b in selected_buckets
        if b.get("yes_token") and b.get("gamma_delta_24h") is None
    ]
    if primary_recession and primary_recession.get("yes_token") and primary_recession.get("gamma_delta_24h") is None:
        tokens_to_fetch.append(primary_recession["yes_token"])
    delta_map: Dict[str, float] = {}
    if tokens_to_fetch:
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(fetch_clob_24h_price_delta, tk): tk for tk in set(tokens_to_fetch)}
            for fut in as_completed(futs):
                tk = futs[fut]
                val = fut.result()
                if val is not None:
                    delta_map[tk] = val

    for b in selected_buckets:
        gd = b.pop("gamma_delta_24h", None)
        b["delta_24h"] = round(gd, 4) if gd is not None else delta_map.get(b.get("yes_token", ""), 0.0)

    fomc_dist = compute_fomc_distribution(selected_buckets)

    rec_prob: Optional[float] = None
    rec_delta: Optional[float] = None
    if primary_recession:
        rec_prob = primary_recession["yes_prob"]
        gd_rec = primary_recession.pop("gamma_delta_24h", None)
        rec_delta = round(gd_rec, 4) if gd_rec is not None else delta_map.get(primary_recession.get("yes_token", ""), 0.0)
        primary_recession["delta_24h"] = rec_delta
    for m in recession_markets:
        m.pop("gamma_delta_24h", None)

    classification = classify_macro_regime(
        expected_bps=fomc_dist["expected_bps"],
        delta_24h_bps=fomc_dist["delta_24h_bps"],
        recession_prob=rec_prob,
    )

    payload = {
        "scanned_at": datetime.now(timezone.utc).isoformat(),
        "fomc_meeting_date": selected_meeting_date,
        "fomc": fomc_dist,
        "recession": primary_recession,
        "recession_all": recession_markets[:5],
        "macro_regime": classification["regime"],
        "gold_bias": classification["gold_bias"],
        "spx_bias": classification["spx_bias"],
        "summary": classification["summary"],
    }
    with _CROSS_LOCK:
        _MACRO_CACHE = (now, payload)
    return payload


# ---------------------------------------------------------------------------
# 2. Strike-Ladder Dislocation Scanner (Futures + Crypto + Equities)
# ---------------------------------------------------------------------------

def _evaluate_ladder_universe(
    specs: List[Tuple[str, str, List[str], str]],
    mt5_symbol_map: Dict[str, str],
    asset_class: str,
    use_nyse_days: bool,
    min_volume: float,
    max_days: int,
    disloc_threshold: float,
    macro_pulse: Optional[Dict[str, Any]] = None,
    force_refresh: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Evaluates Polymarket strike ladders for Futures or Crypto against Student-t MC
    and constructs cross-market MT5 trade plans.
    Returns (asset_summaries, actionable_signals).
    """
    today_utc = datetime.now(timezone.utc).date()
    ny_today = datetime.now(ZoneInfo("America/New_York")).date()

    markets = discover_active_price_markets(
        specs,
        min_volume=min_volume,
        max_days=max_days,
        min_age_days=2,
    )

    u_stats: Dict[str, Dict[str, Any]] = {}
    for _, yf_tk, _, _ in specs:
        st = fetch_underlying_stats(yf_tk, force_refresh=force_refresh)
        if st:
            u_stats[yf_tk] = st

    eval_mkts = markets[:60]
    books: Dict[str, Dict[str, float]] = {}
    if eval_mkts:
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(fetch_clob_book_snapshot, m["yes_token"]): m["market_id"] for m in eval_mkts}
            for fut in as_completed(futs):
                b = fut.result()
                if b:
                    books[futs[fut]] = b

    by_asset: Dict[str, List[Dict[str, Any]]] = {}
    for m in eval_mkts:
        st = u_stats.get(m["yf_ticker"])
        bk = books.get(m["market_id"])
        if not st or not bk:
            continue
        if _already_touched(st["recent_df"], m["start_date"], m["strike"], m["ctype"]):
            continue
        p_mid = bk["yes_mid"]
        if p_mid <= 0.015 or p_mid >= 0.985:
            continue

        if use_nyse_days:
            d_rem = remaining_nyse_trading_days(ny_today, m["end_date"], include_start=True)
        else:
            d_rem = (m["end_date"] - today_utc).days
        if d_rem <= 0:
            continue

        p_t = prob_student_t_mc(st["spot"], m["strike"], st["sigma_60d"], st["nu"], d_rem, m["ctype"], n_paths=2500)
        if not np.isfinite(p_t):
            continue

        bull_sign = 1.0 if m["ctype"] in ("ABOVE", "TOUCH_UP") else -1.0
        bull_disloc = (p_mid - p_t) * bull_sign
        by_asset.setdefault(m["asset"], []).append({
            "market_id": m["market_id"],
            "question": m["question"],
            "ctype": m["ctype"],
            "strike": m["strike"],
            "end_date": m["end_date"].isoformat(),
            "days_rem": d_rem,
            "volume": m["volume"],
            "yes_mid": p_mid,
            "spread": bk["spread"],
            "p_student_t": round(p_t, 4),
            "bull_disloc": round(bull_disloc, 4),
        })

    summaries: List[Dict[str, Any]] = []
    signals: List[Dict[str, Any]] = []

    macro_regime = (macro_pulse or {}).get("macro_regime", "NEUTRAL")

    for asset_key, yf_tk, _, _ in specs:
        st = u_stats.get(yf_tk)
        strike_list = by_asset.get(asset_key, [])
        mt5_sym = mt5_symbol_map.get(asset_key, asset_key)
        if not st:
            continue

        spot = float(st["spot"])
        atr = float(st["atr_14"])
        vol_exp = float(st.get("vol_expansion_ratio") or 1.0)
        ret_7d = float(st.get("ret_7d_pct") or 0.0)
        parabolic_warning = (vol_exp >= 1.4) or (abs(ret_7d) >= 12.0)

        if strike_list:
            weights = np.array([math.sqrt(max(1.0, x["volume"])) for x in strike_list], dtype=float)
            dislocs = np.array([x["bull_disloc"] for x in strike_list], dtype=float)
            weighted_disloc = float(np.sum(weights * dislocs) / np.sum(weights))
            total_vol = round(sum(x["volume"] for x in strike_list), 2)
        else:
            weighted_disloc = 0.0
            total_vol = 0.0

        # Macro alignment for Futures (Gold / SPX)
        macro_bias = "NEUTRAL"
        if asset_class == "FUTURES" and macro_pulse:
            macro_bias = macro_pulse.get("gold_bias", "NEUTRAL") if asset_key == "GC" else macro_pulse.get("spx_bias", "NEUTRAL")

        # Determine directional signal & validation tier
        direction = "WATCH"
        validation_tier = "CROWD_SKEW_WATCH"
        rationale = "Polymarket strike pricing within normal band vs Student-t model."

        if asset_class == "FUTURES":
            if macro_regime == "HAWKISH_SHOCK" and weighted_disloc <= -0.02:
                direction = "SELL"
                validation_tier = "MACRO_SHOCK_SIGNAL"
                rationale = f"FOMC hawkish 24h shock + bearish Polymarket ladder ({weighted_disloc * 100:+.1f}%)."
            elif macro_regime == "DOVISH_SHOCK" and weighted_disloc >= 0.02:
                direction = "BUY"
                validation_tier = "MACRO_SHOCK_SIGNAL"
                rationale = f"FOMC dovish 24h shock + bullish Polymarket ladder ({weighted_disloc * 100:+.1f}%)."
            elif strike_list and weighted_disloc <= -disloc_threshold:
                direction = "SELL"
                validation_tier = "CROWD_SKEW_WATCH"
                rationale = f"Polymarket {asset_key} ladder skewed bearish ({weighted_disloc * 100:+.1f}% vs Student-t)."
            elif strike_list and weighted_disloc >= disloc_threshold:
                direction = "BUY"
                validation_tier = "CROWD_SKEW_WATCH"
                rationale = f"Polymarket {asset_key} ladder skewed bullish ({weighted_disloc * 100:+.1f}% vs Student-t)."
        else:
            # Crypto: surface strong directional skews clearly tagged as experimental crowd-skew signals
            if strike_list and weighted_disloc <= -disloc_threshold:
                direction = "SELL"
                validation_tier = "CROWD_SKEW_WATCH"
                rationale = f"Heavy Polymarket downside-target demand on {asset_key} ({weighted_disloc * 100:+.1f}% skew)."
            elif strike_list and weighted_disloc >= disloc_threshold:
                direction = "BUY"
                validation_tier = "CROWD_SKEW_WATCH"
                rationale = f"Heavy Polymarket upside-target demand on {asset_key} ({weighted_disloc * 100:+.1f}% skew)."

        # ATR-bounded SL/TP percentages for MT5 execution
        sl_pct = round(max(1.0, min(6.5, (1.5 * atr / max(1e-6, spot)) * 100.0)), 2)
        tp_pct = round(max(1.8, min(12.0, (2.2 * atr / max(1e-6, spot)) * 100.0)), 2)

        if direction == "BUY":
            sl_price = round(spot * (1.0 - sl_pct / 100.0), 2)
            tp_price = round(spot * (1.0 + tp_pct / 100.0), 2)
        else:
            sl_price = round(spot * (1.0 + sl_pct / 100.0), 2)
            tp_price = round(spot * (1.0 - tp_pct / 100.0), 2)

        row = {
            "signal_id": f"{asset_class}_{asset_key}_{today_utc.isoformat()}",
            "asset": asset_key,
            "asset_class": asset_class,
            "mt5_symbol": mt5_sym,
            "yf_ticker": yf_tk,
            "spot": round(spot, 2),
            "sigma_60d_pct": round(st["sigma_60d"] * 100.0, 2),
            "nu": st["nu"],
            "n_markets": len(strike_list),
            "total_poly_volume": total_vol,
            "weighted_bull_disloc": round(weighted_disloc, 4),
            "weighted_bull_disloc_pct": round(weighted_disloc * 100.0, 2),
            "macro_bias": macro_bias,
            "parabolic_warning": parabolic_warning,
            "direction": direction,
            "validation_tier": validation_tier,
            "sl_pct": sl_pct,
            "tp_pct": tp_pct,
            "stop_loss": sl_price,
            "target_price": tp_price,
            "hold_days": 3 if asset_class == "CRYPTO" else 5,
            "rationale": rationale,
            "strikes": sorted(strike_list, key=lambda x: abs(x["bull_disloc"]), reverse=True)[:8],
        }
        summaries.append(row)
        if direction in ("BUY", "SELL"):
            signals.append(row)

    return summaries, signals


def scan_cross_market_mt5_signals(
    force_refresh: bool = False,
    preview_closed_equities: bool = False,
) -> Dict[str, Any]:
    """
    Unified Path B scanner combining:
      1. Live Polymarket Macro & FOMC Pulse
      2. Validated US Equity Edge 4 Shorts (MT5 `*.US`)
      3. Futures (Gold `XAUUSD`, S&P 500 `US500`) strike-ladder + FOMC alignment
      4. Crypto (`BTCUSD`, `ETHUSD`, `SOLUSD`) strike-ladder skew
    """
    global _CROSS_CACHE
    now = time.time()
    use_default = not preview_closed_equities
    with _CROSS_LOCK:
        if use_default and not force_refresh and _CROSS_CACHE[1] is not None and (now - _CROSS_CACHE[0] < CROSS_CACHE_TTL_SEC):
            return _CROSS_CACHE[1]

    # Run Macro Pulse, Edge 4 Equities, Futures, and Crypto scans in parallel
    macro_pulse = scan_polymarket_macro_pulse(force_refresh=force_refresh)

    fut_specs_4 = [(a, yf_tk, qs, rx) for a, yf_tk, _, qs, rx in FUTURES_SPECS]
    fut_mt5_map = {a: sym for a, _, sym, _, _ in FUTURES_SPECS}

    with ThreadPoolExecutor(max_workers=3) as ex:
        f_eq = ex.submit(
            scan_edge4_equity_bearish,
            force_refresh=force_refresh,
            allow_closed_market_preview=preview_closed_equities,
        )
        f_fut = ex.submit(
            _evaluate_ladder_universe,
            fut_specs_4,
            fut_mt5_map,
            "FUTURES",
            True,
            5_000.0,
            45,
            FUTURES_DISLOC_THRESHOLD,
            macro_pulse,
            force_refresh,
        )
        f_cry = ex.submit(
            _evaluate_ladder_universe,
            CRYPTO_SPECS,
            CRYPTO_MT5_MAP,
            "CRYPTO",
            False,
            25_000.0,
            30,
            CRYPTO_DISLOC_THRESHOLD,
            macro_pulse,
            force_refresh,
        )
        e4_data = f_eq.result()
        fut_rows, fut_signals = f_fut.result()
        cry_rows, cry_signals = f_cry.result()

    # Convert Edge 4 equity summary + short signals into the unified Path B format
    eq_rows: List[Dict[str, Any]] = []
    eq_signals: List[Dict[str, Any]] = []
    nyse_active = bool(e4_data.get("nyse_active_day", False))

    for ticker, info in (e4_data.get("assets") or {}).items():
        spot = float(info.get("spot") or 0.0)
        is_short = bool(info.get("standalone_short_signal"))
        matching_sig = next((s for s in (e4_data.get("short_signals") or []) if s.get("ticker") == ticker), None)
        if matching_sig and spot > 0:
            sl_p = float(matching_sig["stop_loss"])
            tp_p = float(matching_sig["target_price"])
            sl_pct = round(abs(sl_p - spot) / spot * 100.0, 2)
            tp_pct = round(abs(spot - tp_p) / spot * 100.0, 2)
        else:
            sl_pct = 4.0
            tp_pct = 6.0
            sl_p = round(spot * (1.0 + sl_pct / 100.0), 2)
            tp_p = round(spot * (1.0 - tp_pct / 100.0), 2)

        row = {
            "signal_id": f"US_EQUITY_{ticker}_{e4_data.get('ny_date', '')}",
            "asset": ticker,
            "asset_class": "US_EQUITY",
            "mt5_symbol": info.get("mt5_symbol_hint") or f"{ticker}.US",
            "yf_ticker": ticker,
            "spot": spot,
            "sigma_60d_pct": info.get("sigma_60d_pct", 0.0),
            "nu": info.get("nu", 4.0),
            "n_markets": info.get("n_markets", 0),
            "total_poly_volume": info.get("total_poly_volume", 0.0),
            "weighted_bull_disloc": info.get("bull_disloc", 0.0),
            "weighted_bull_disloc_pct": info.get("bull_disloc_pct", 0.0),
            "macro_bias": macro_pulse.get("spx_bias", "NEUTRAL"),
            "parabolic_warning": bool(info.get("in_earnings_window")),
            "direction": "SELL" if is_short else "WATCH",
            "validation_tier": "VALIDATED_EDGE4" if is_short else "EDGE4_MONITOR",
            "sl_pct": sl_pct,
            "tp_pct": tp_pct,
            "stop_loss": sl_p,
            "target_price": tp_p,
            "hold_days": 5,
            "rationale": (
                f"Validated Edge 4 Short ({info.get('bull_disloc_pct', 0):+.1f}% disloc; +2.52% 5d alpha vs QQQ)."
                if is_short
                else ("War Rig BUY Veto active." if info.get("war_rig_buy_veto") else "No Edge 4 bearish dislocation.")
            ),
            "strikes": (info.get("strikes") or [])[:6],
        }
        eq_rows.append(row)
        if is_short:
            eq_signals.append(row)

    actionable_signals = eq_signals + fut_signals + cry_signals
    # Sort: validated first, then macro shock, then largest absolute dislocation
    tier_rank = {"VALIDATED_EDGE4": 0, "MACRO_SHOCK_SIGNAL": 1, "CROWD_SKEW_WATCH": 2}
    actionable_signals.sort(
        key=lambda x: (tier_rank.get(x["validation_tier"], 9), -abs(x["weighted_bull_disloc_pct"]))
    )

    payload = {
        "scanned_at": datetime.now(timezone.utc).isoformat(),
        "nyse_active_day": nyse_active,
        "macro_pulse": macro_pulse,
        "actionable_count": len(actionable_signals),
        "actionable_signals": actionable_signals,
        "universe": {
            "us_equities": eq_rows,
            "futures": fut_rows,
            "crypto": cry_rows,
        },
        "mt5_magic": POLYMARKET_MT5_MAGIC,
    }
    if use_default:
        with _CROSS_LOCK:
            _CROSS_CACHE = (now, payload)
    return payload


# ---------------------------------------------------------------------------
# 3. Guarded MT5 Cross-Market Execution Bridge
# ---------------------------------------------------------------------------

class PolymarketMT5ExecutionLog:
    """Persists Polymarket -> MT5 execution records for cooldown & maturity tracking."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else DEFAULT_EXEC_LOG_PATH

    def load(self) -> Dict[str, Any]:
        if not self.path.exists():
            return {"updated_at": None, "executions": []}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("executions"), list):
                return data
        except Exception:
            pass
        return {"updated_at": None, "executions": []}

    def save(self, data: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def is_in_cooldown(self, mt5_symbol: str, cooldown_hours: float = DEFAULT_COOLDOWN_HOURS) -> Tuple[bool, Optional[str]]:
        if cooldown_hours <= 0:
            return False, None
        data = self.load()
        now_utc = datetime.now(timezone.utc)
        sym_up = mt5_symbol.strip().upper()
        for rec in reversed(data.get("executions", [])):
            if rec.get("dry_run"):
                continue
            if not rec.get("success"):
                continue
            if str(rec.get("mt5_symbol") or "").strip().upper() != sym_up:
                continue
            ts_raw = rec.get("executed_at")
            if not ts_raw:
                continue
            try:
                dt = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
                age_h = (now_utc - dt).total_seconds() / 3600.0
                if age_h < cooldown_hours:
                    return True, f"{sym_up} executed {age_h:.1f}h ago (cooldown {cooldown_hours:.0f}h)"
            except Exception:
                continue
        return False, None

    def append(self, record: Dict[str, Any]) -> None:
        data = self.load()
        data.setdefault("executions", []).append(record)
        # Keep last 200 records
        data["executions"] = data["executions"][-200:]
        self.save(data)


def _compute_safe_lot_size(
    broker_symbol: str,
    sl_pct: float,
    risk_usd: float,
    explicit_lot: Optional[float],
    max_lot_size: float,
    mt5_module: Any,
) -> Tuple[float, Dict[str, Any]]:
    """
    Computes a broker-valid lot size capped by `max_lot_size`.
    Uses MT5 tick_value & tick_size when available; falls back safely to min_lot.
    """
    info = None
    tick = None
    if mt5_module is not None:
        try:
            info = mt5_module.symbol_info(broker_symbol)
            tick = mt5_module.symbol_info_tick(broker_symbol)
        except Exception:
            info = None

    vol_min = float(getattr(info, "volume_min", 0.01) or 0.01)
    vol_max = float(getattr(info, "volume_max", max_lot_size) or max_lot_size)
    vol_step = float(getattr(info, "volume_step", 0.01) or 0.01)
    effective_max = min(vol_max, max_lot_size)

    price = 0.0
    if tick is not None:
        price = float(getattr(tick, "bid", 0.0) or getattr(tick, "ask", 0.0) or 0.0)

    if explicit_lot is not None and explicit_lot > 0:
        raw_lot = float(explicit_lot)
        method = "explicit_lot"
    else:
        raw_lot = vol_min
        method = "min_lot_fallback"
        if info is not None and price > 0 and sl_pct > 0:
            tick_size = float(getattr(info, "trade_tick_size", 0.0) or 0.0)
            tick_val = float(getattr(info, "trade_tick_value", 0.0) or 0.0)
            sl_dist = price * (sl_pct / 100.0)
            if tick_size > 0 and tick_val > 0 and sl_dist > 0:
                loss_per_lot = (sl_dist / tick_size) * tick_val
                if loss_per_lot > 0:
                    raw_lot = risk_usd / loss_per_lot
                    method = "risk_usd_sized"

    steps = max(1, round(raw_lot / vol_step))
    lot = max(vol_min, min(effective_max, round(steps * vol_step, 4)))
    est_risk = None
    if info is not None and price > 0 and sl_pct > 0:
        tick_size = float(getattr(info, "trade_tick_size", 0.0) or 0.0)
        tick_val = float(getattr(info, "trade_tick_value", 0.0) or 0.0)
        if tick_size > 0 and tick_val > 0:
            est_risk = round(((price * sl_pct / 100.0) / tick_size) * tick_val * lot, 2)

    return round(lot, 2), {
        "sizing_method": method,
        "vol_min": vol_min,
        "vol_step": vol_step,
        "vol_max_capped": effective_max,
        "reference_price": round(price, 4) if price > 0 else None,
        "estimated_risk_usd": est_risk,
    }


def execute_polymarket_signal_on_mt5(
    mt5_symbol: str,
    action: str,
    sl_pct: float = 4.0,
    tp_pct: float = 6.0,
    risk_usd: float = DEFAULT_RISK_USD,
    lot_size: Optional[float] = None,
    dry_run: bool = True,
    source_edge: str = "CROSS_MARKET",
    hold_days: int = 5,
    max_lot_size: float = DEFAULT_MAX_LOT_SIZE,
    max_concurrent_positions: int = DEFAULT_MAX_CONCURRENT_POSITIONS,
    cooldown_hours: float = DEFAULT_COOLDOWN_HOURS,
    allow_duplicate: bool = False,
    log_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes (or previews via `dry_run=True`) a Polymarket Path B cross-market signal
    on MetaTrader 5 using MIMIR's direct `mt5_executor` with strict risk guards.
    """
    import backend.app.integration.mt5_executor as mt5_exec

    act = (action or "").strip().upper()
    if act in ("OPEN_LONG", "BUY"):
        mt5_action = "OPEN_LONG"
        side = "BUY"
    elif act in ("OPEN_SHORT", "SELL"):
        mt5_action = "OPEN_SHORT"
        side = "SELL"
    else:
        return {"success": False, "dry_run": dry_run, "message": f"Invalid action '{action}'. Use BUY or SELL."}

    if not (0.3 <= sl_pct <= 15.0) or not (0.5 <= tp_pct <= 30.0):
        return {
            "success": False,
            "dry_run": dry_run,
            "message": f"SL ({sl_pct}%) or TP ({tp_pct}%) outside safety bounds (SL 0.3–15%, TP 0.5–30%).",
        }

    exec_log = PolymarketMT5ExecutionLog(path=log_path)
    guard_blocks: List[str] = []

    # Check live trading switch before real dispatch
    if not dry_run and not mt5_exec.LIVE_TRADING_ENABLED:
        guard_blocks.append("MT5 LIVE_TRADING_ENABLED is OFF. Enable live trading in Live Trader or run with dry_run=true.")

    # Check MT5 connectivity & resolve symbol
    mt5_connected = bool(mt5_exec.initialize_mt5())
    broker_symbol = mt5_exec.resolve_broker_symbol(mt5_symbol) if mt5_connected else None
    if not mt5_connected:
        guard_blocks.append("MT5 terminal is not connected/running.")
    elif not broker_symbol:
        guard_blocks.append(f"Broker symbol '{mt5_symbol}' not found in MT5 Market Watch.")

    # Check open Polymarket positions (duplicate & max concurrent cap)
    open_pm_positions: List[Dict[str, Any]] = []
    if mt5_connected:
        all_pos = mt5_exec.get_mt5_positions(magic=POLYMARKET_MT5_MAGIC) or []
        open_pm_positions = [p for p in all_pos if int(p.get("magic") or 0) == POLYMARKET_MT5_MAGIC]
        if len(open_pm_positions) >= max_concurrent_positions:
            guard_blocks.append(
                f"Max concurrent Polymarket MT5 positions reached ({len(open_pm_positions)}/{max_concurrent_positions})."
            )
        if broker_symbol and not allow_duplicate:
            if any(str(p.get("symbol") or "").upper() == broker_symbol.upper() for p in open_pm_positions):
                guard_blocks.append(f"Duplicate position guard: already holding an open Polymarket position on {broker_symbol}.")

    # Check cooldown
    if not allow_duplicate:
        in_cd, cd_reason = exec_log.is_in_cooldown(broker_symbol or mt5_symbol, cooldown_hours=cooldown_hours)
        if in_cd and cd_reason:
            guard_blocks.append(f"Cooldown guard: {cd_reason}")

    # Compute lot size
    lot, sizing_meta = _compute_safe_lot_size(
        broker_symbol=broker_symbol or mt5_symbol,
        sl_pct=sl_pct,
        risk_usd=risk_usd,
        explicit_lot=lot_size,
        max_lot_size=max_lot_size,
        mt5_module=mt5_exec.mt5 if mt5_connected else None,
    )

    edge_tag = re.sub(r"[^A-Z0-9]", "", source_edge.upper())[:8] or "CROSS"
    asset_tag = re.sub(r"[^A-Z0-9]", "", mt5_symbol.upper())[:10]
    comment = f"PM_{edge_tag}_{asset_tag}"[:31]

    preview = {
        "mt5_symbol_requested": mt5_symbol,
        "broker_symbol": broker_symbol,
        "action": side,
        "lot_size": lot,
        "sl_pct": sl_pct,
        "tp_pct": tp_pct,
        "magic": POLYMARKET_MT5_MAGIC,
        "comment": comment,
        "hold_days": hold_days,
        "exit_target_date": (datetime.now(timezone.utc).date() + timedelta(days=hold_days)).isoformat(),
        "sizing": sizing_meta,
        "open_polymarket_positions": len(open_pm_positions),
        "live_trading_enabled": bool(mt5_exec.LIVE_TRADING_ENABLED),
        "guard_blocks": guard_blocks,
    }

    if dry_run:
        return {
            "success": len(guard_blocks) == 0,
            "dry_run": True,
            "ready_to_execute": len(guard_blocks) == 0,
            "message": (
                f"DRY RUN OK: Would {side} {lot} {broker_symbol or mt5_symbol} (SL {sl_pct}%, TP {tp_pct}%)."
                if not guard_blocks
                else f"DRY RUN BLOCKED: {'; '.join(guard_blocks)}"
            ),
            "preview": preview,
        }

    if guard_blocks:
        return {
            "success": False,
            "dry_run": False,
            "message": f"Execution blocked by safety guard: {'; '.join(guard_blocks)}",
            "preview": preview,
        }

    # Live order dispatch through MIMIR's direct MT5 executor
    res = mt5_exec.send_mt5_order(
        ticker=broker_symbol or mt5_symbol,
        action=mt5_action,
        volume=lot,
        sl_pct=sl_pct,
        tp_pct=tp_pct,
        magic=POLYMARKET_MT5_MAGIC,
        comment=comment,
    )

    record = {
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "dry_run": False,
        "success": bool(res.get("success")),
        "source_edge": source_edge,
        "mt5_symbol": res.get("symbol") or broker_symbol or mt5_symbol,
        "action": side,
        "volume": res.get("volume", lot),
        "price": res.get("price"),
        "ticket": res.get("ticket"),
        "sl_pct": sl_pct,
        "tp_pct": tp_pct,
        "hold_days": hold_days,
        "exit_target_date": preview["exit_target_date"],
        "comment": comment,
        "message": res.get("message"),
    }
    exec_log.append(record)

    return {
        "success": bool(res.get("success")),
        "dry_run": False,
        "message": res.get("message", "Order dispatched."),
        "order_result": res,
        "preview": preview,
    }


def get_polymarket_mt5_positions_and_log(log_path: Optional[Path] = None) -> Dict[str, Any]:
    """Returns live open MT5 positions originated by Polymarket Path B plus execution log."""
    import backend.app.integration.mt5_executor as mt5_exec

    connected = bool(mt5_exec.initialize_mt5())
    positions: List[Dict[str, Any]] = []
    if connected:
        raw = mt5_exec.get_mt5_positions(magic=POLYMARKET_MT5_MAGIC) or []
        positions = [p for p in raw if int(p.get("magic") or 0) == POLYMARKET_MT5_MAGIC]

    log_data = PolymarketMT5ExecutionLog(path=log_path).load()
    return {
        "mt5_connected": connected,
        "live_trading_enabled": bool(mt5_exec.LIVE_TRADING_ENABLED),
        "magic": POLYMARKET_MT5_MAGIC,
        "open_count": len(positions),
        "open_positions": positions,
        "recent_executions": list(reversed(log_data.get("executions", [])[-25:])),
    }
