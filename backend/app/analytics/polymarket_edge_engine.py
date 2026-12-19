# backend/app/analytics/polymarket_edge_engine.py
"""
MIMIR Polymarket Quantitative Edge Engine (Edge 3 & Edge 4)
===========================================================
Implements the two stress-tested Polymarket quantitative edges:

1. EDGE 3 — Crypto Polymarket "Buy NO" Overpricing Fade
   - Scans active BTC, ETH, SOL price-target markets on Polymarket CLOB.
   - Compares live Polymarket orderbook pricing against a fat-tailed,
     variance-matched Student-t Monte Carlo probability model (fitted strictly
     on rolling past returns).
   - Filters out Day 1–2 launch initialization noise, already-touched barriers,
     and wide bid-ask spreads; flags parabolic breakout volatility regimes
     (the 2024Q4 risk regime) and caps risk by (asset, expiry_month) cohort.

2. EDGE 4 — US Equity Bearish Polymarket Signal & War Rig BUY Veto Gate
   - Scans active NVDA, TSLA, META, AAPL, MSFT, AMZN, PLTR price-target markets.
   - Strictly active on NYSE trading days ONLY (blocks weekends & US holidays).
   - Aggregates strike dislocations into an asset-level bullishness score:
       * bull_disloc <= -0.08  -> War Rig BUY Veto Gate (blocks long entries)
       * bull_disloc <= -0.10  -> Standalone 5-trading-day Short Signal (MT5 / IBKR)
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import urllib3.util.connection as urllib3_cn
import yfinance as yf
from scipy import stats

logger = logging.getLogger(__name__)

# Force IPv4 on Windows to prevent 60s+ IPv6 DNS/TLS stalls against Cloudflare/Polymarket
try:
    urllib3_cn.allowed_gai_family = lambda: socket.AF_INET
except Exception:
    pass

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------

CRYPTO_SPECS = [
    ("BTC", "BTC-USD", ["Bitcoin reach", "Bitcoin dip", "Bitcoin above"], r"\b(?:bitcoin|btc)\b"),
    ("ETH", "ETH-USD", ["Ethereum reach", "Ethereum dip", "Ethereum above"], r"\b(?:ethereum|eth)\b"),
    ("SOL", "SOL-USD", ["Solana reach", "Solana dip", "Solana above"], r"\b(?:solana|sol)\b"),
]

EQUITY_SPECS = [
    ("NVDA", "NVDA", ["NVDA", "NVIDIA hit"], r"\b(?:nvidia|nvda)\b"),
    ("TSLA", "TSLA", ["TSLA", "Tesla hit"], r"\b(?:tesla|tsla)\b"),
    ("META", "META", ["META hit", "Meta close"], r"\bmeta\b"),
    ("AAPL", "AAPL", ["AAPL", "Apple hit"], r"\b(?:apple|aapl)\b"),
    ("MSFT", "MSFT", ["MSFT", "Microsoft hit"], r"\b(?:microsoft|msft)\b"),
    ("AMZN", "AMZN", ["AMZN", "Amazon hit"], r"\b(?:amazon|amzn)\b"),
    ("PLTR", "PLTR", ["PLTR", "Palantir hit"], r"\b(?:palantir|pltr)\b"),
]

SUPPORTED_EQUITY_TICKERS = {spec[0] for spec in EQUITY_SPECS}

# Validated stress-test thresholds
EDGE3_MAX_DAYS = 21
EDGE3_MIN_VOLUME = 25_000.0
EDGE3_MIN_AGE_DAYS = 2
EDGE3_MIN_MID_DIFF = 0.10        # P_poly_mid - P_student_t >= +10%
EDGE3_MIN_EXEC_EDGE = 0.06       # (1 - P_student_t) - no_ask >= +6c/$1 after real ask spread
EDGE3_MAX_SPREAD = 0.06          # Max 6c bid-ask spread on Polymarket book
EDGE3_COHORT_RISK_PCT = 5.0      # Max 5% portfolio risk per (asset, expiry_month) cohort

EDGE4_MAX_DAYS = 30
EDGE4_MIN_VOLUME = 5_000.0
EDGE4_MIN_AGE_DAYS = 2
EDGE4_VETO_THRESHOLD = -0.08     # Blocks War Rig BUY alerts
EDGE4_SHORT_THRESHOLD = -0.10    # Triggers standalone 5-day short signal
EDGE4_COOLDOWN_DAYS = 7          # ~5 trading days cooldown per ticker

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LEDGER_PATH = PROJECT_ROOT / "state" / "polymarket_paper_trades.json"

# Thread-local HTTP session pool
_TLS = threading.local()

# In-memory TTL caches so War Rig / API calls stay fast
_CACHE_LOCK = threading.RLock()
_YF_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_EDGE3_CACHE: Tuple[float, Optional[Dict[str, Any]]] = (0.0, None)
_EDGE4_CACHE: Tuple[float, Optional[Dict[str, Any]]] = (0.0, None)

YF_CACHE_TTL_SEC = 900      # 15 minutes
SCAN_CACHE_TTL_SEC = 300    # 5 minutes


def _get_http_session() -> requests.Session:
    if not hasattr(_TLS, "sess"):
        s = requests.Session()
        s.headers.update({"User-Agent": "MIMIR-Quant/1.0"})
        _TLS.sess = s
    return _TLS.sess


# ---------------------------------------------------------------------------
# NYSE Calendar & US Market Holiday Utilities (Zero External Dependency)
# ---------------------------------------------------------------------------

def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> date:
    """Returns the n-th occurrence (1-indexed) of weekday (0=Mon..6=Sun) in month."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday_of_month(year: int, month: int, weekday: int) -> date:
    """Returns the last occurrence of weekday (0=Mon..6=Sun) in month."""
    nxt = date(year + (month // 12), (month % 12) + 1, 1) - timedelta(days=1)
    offset = (nxt.weekday() - weekday) % 7
    return nxt - timedelta(days=offset)


def _easter_sunday(year: int) -> date:
    """Anonymous Gregorian algorithm for Easter Sunday (used for Good Friday)."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _observed_date(d: date) -> date:
    """NYSE observed rule: Saturday -> Friday, Sunday -> Monday."""
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def get_nyse_holidays(year: int) -> set:
    """Standard full-day NYSE market holidays for a given calendar year."""
    holidays = {
        _observed_date(date(year, 1, 1)),                  # New Year's Day
        _nth_weekday_of_month(year, 1, 0, 3),              # MLK Jr. Day (3rd Mon Jan)
        _nth_weekday_of_month(year, 2, 0, 3),              # Presidents' Day (3rd Mon Feb)
        _easter_sunday(year) - timedelta(days=2),          # Good Friday
        _last_weekday_of_month(year, 5, 0),                # Memorial Day (Last Mon May)
        _observed_date(date(year, 6, 19)),                 # Juneteenth
        _observed_date(date(year, 7, 4)),                  # Independence Day
        _nth_weekday_of_month(year, 9, 0, 1),              # Labor Day (1st Mon Sep)
        _nth_weekday_of_month(year, 11, 3, 4),             # Thanksgiving (4th Thu Nov)
        _observed_date(date(year, 12, 25)),                # Christmas Day
    }
    return holidays


def is_nyse_trading_day(d: Optional[date] = None) -> bool:
    """Returns True iff date d (defaults to current US Eastern date) is an active NYSE trading day."""
    if d is None:
        d = datetime.now(ZoneInfo("America/New_York")).date()
    if d.weekday() >= 5:
        return False
    return d not in get_nyse_holidays(d.year)


def remaining_nyse_trading_days(start_d: date, end_d: date, include_start: bool = True) -> int:
    """Counts active NYSE trading days between start_d and end_d (excluding weekends & US holidays)."""
    if end_d < start_d:
        return 0
    cur = start_d if include_start else (start_d + timedelta(days=1))
    cnt = 0
    hol_cache: Dict[int, set] = {}
    while cur <= end_d:
        if cur.weekday() < 5:
            if cur.year not in hol_cache:
                hol_cache[cur.year] = get_nyse_holidays(cur.year)
            if cur not in hol_cache[cur.year]:
                cnt += 1
        cur += timedelta(days=1)
    return cnt


# ---------------------------------------------------------------------------
# Question Parser & Probability Math (Normal + Variance-Matched Student-t MC)
# ---------------------------------------------------------------------------

def parse_price_target(question: str) -> Tuple[Optional[str], Optional[float]]:
    """
    Parses exact contract type and strike price K from a Polymarket question.
    Returns (contract_type, strike) where contract_type in {'TOUCH_UP', 'TOUCH_DOWN', 'ABOVE', 'BELOW'}.
    """
    q = (question or "").strip()
    ql = q.lower()

    reject_terms = (
        "between", "all-time high", "ath", "worth more", "market cap",
        "earnings", "eps", "revenue", "split", "dividend", "merger",
        "etf", "board", "ceo", "release", "launch", "opens up or down",
    )
    if any(bad in ql for bad in reject_terms):
        return None, None

    money_matches = re.findall(r"\$([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+(?:\.[0-9]+)?)\s*([kKmM])?", q)
    if len(money_matches) != 1:
        return None, None
    num_str, suffix = money_matches[0]
    strike = float(num_str.replace(",", ""))
    if suffix.lower() == "k":
        strike *= 1_000.0
    elif suffix.lower() == "m":
        return None, None
    if strike <= 0:
        return None, None

    if any(p in ql for p in ("dip to", "drop to", "fall to", "(low)", "low of")):
        return "TOUCH_DOWN", strike
    if any(p in ql for p in ("reach ", "(high)", "hit $", "touch $", "high of")):
        return "TOUCH_UP", strike
    if any(p in ql for p in ("above ", "greater than", "more than", "over $", "at least $", "finish above", "close above")):
        return "ABOVE", strike
    if any(p in ql for p in ("below ", "less than", "under $", "finish below", "close below")):
        return "BELOW", strike

    return None, None


def prob_normal(S: float, K: float, sigma_daily: float, d_rem: int, ctype: str) -> float:
    """Closed-form Normal / Brownian motion benchmark probability (mu = 0)."""
    if d_rem <= 0 or sigma_daily <= 0 or S <= 0 or K <= 0:
        return float("nan")
    s_tot = sigma_daily * math.sqrt(d_rem)
    drift_adj = -0.5 * (sigma_daily ** 2) * d_rem

    if ctype == "ABOVE":
        return float(stats.norm.cdf((math.log(S / K) + drift_adj) / s_tot))
    if ctype == "BELOW":
        return float(1.0 - stats.norm.cdf((math.log(S / K) + drift_adj) / s_tot))
    if ctype == "TOUCH_UP":
        if S >= K:
            return 1.0
        nu = -0.5 * (sigma_daily ** 2)
        b = math.log(K / S)
        z1 = (-b + nu * d_rem) / s_tot
        z2 = (-b - nu * d_rem) / s_tot
        ratio = (K / S) ** (2.0 * nu / (sigma_daily ** 2))
        return float(np.clip(stats.norm.cdf(z1) + ratio * stats.norm.cdf(z2), 0.0, 1.0))
    if ctype == "TOUCH_DOWN":
        if S <= K:
            return 1.0
        nu = -0.5 * (sigma_daily ** 2)
        b = math.log(K / S)
        z1 = (b - nu * d_rem) / s_tot
        z2 = (b + nu * d_rem) / s_tot
        ratio = (K / S) ** (2.0 * nu / (sigma_daily ** 2))
        return float(np.clip(stats.norm.cdf(z1) + ratio * stats.norm.cdf(z2), 0.0, 1.0))
    return float("nan")


def prob_student_t_mc(
    S: float,
    K: float,
    sigma_daily: float,
    df_nu: float,
    d_rem: int,
    ctype: str,
    n_paths: int = 2500,
    seed: int = 42,
) -> float:
    """
    Fat-tailed, variance-matched Student-t Monte Carlo path simulation over exact remaining
    active trading days (d_rem), using Broadie-Glasserman-Kou continuous barrier adjustment
    for TOUCH_UP / TOUCH_DOWN contracts. Deterministic given seed for stable outputs.
    """
    if d_rem <= 0 or sigma_daily <= 0 or S <= 0 or K <= 0:
        return float("nan")
    if ctype == "TOUCH_UP" and S >= K:
        return 1.0
    if ctype == "TOUCH_DOWN" and S <= K:
        return 1.0

    rng = np.random.default_rng(seed)
    nu = float(np.clip(df_nu, 2.6, 30.0))
    scale = sigma_daily * math.sqrt((nu - 2.0) / nu)
    steps = int(min(d_rem, 60))
    step_mult = math.sqrt(d_rem / steps)

    shocks = rng.standard_t(nu, size=(n_paths, steps)) * (scale * step_mult)
    drift = -0.5 * ((sigma_daily * step_mult) ** 2)
    log_paths = np.cumsum(shocks + drift, axis=1)
    target_log = math.log(K / S)

    if ctype == "ABOVE":
        return float((log_paths[:, -1] >= target_log).mean())
    if ctype == "BELOW":
        return float((log_paths[:, -1] <= target_log).mean())
    if ctype == "TOUCH_UP":
        bgk_adj = 0.5826 * sigma_daily * step_mult
        return float((np.max(log_paths, axis=1) >= (target_log - bgk_adj)).mean())
    if ctype == "TOUCH_DOWN":
        bgk_adj = 0.5826 * sigma_daily * step_mult
        return float((np.min(log_paths, axis=1) <= (target_log + bgk_adj)).mean())
    return float("nan")


# ---------------------------------------------------------------------------
# Live Market Data & Polymarket Order Book Fetchers
# ---------------------------------------------------------------------------

def fetch_underlying_stats(yf_ticker: str, force_refresh: bool = False) -> Optional[Dict[str, Any]]:
    """
    Fetches live spot price, 60d realized vol, 14d realized vol (for breakout detection),
    7d return, fitted 180d Student-t df (nu), 14d ATR, and upcoming earnings date (for equities).
    Cached for 15 minutes.
    """
    now = time.time()
    with _CACHE_LOCK:
        if not force_refresh and yf_ticker in _YF_CACHE:
            ts, cached = _YF_CACHE[yf_ticker]
            if now - ts < YF_CACHE_TTL_SEC:
                return cached

    try:
        tk_obj = yf.Ticker(yf_ticker)
        hist = tk_obj.history(period="1y", auto_adjust=False)
        if hist is None or len(hist) < 70:
            return None

        idx = pd.to_datetime(hist.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        hist.index = idx.normalize()
        hist = hist[~hist.index.duplicated(keep="last")].sort_index()

        closes = hist["Close"].dropna()
        spot = float(closes.iloc[-1])
        log_rets = np.log(closes / closes.shift(1)).dropna()

        sigma_60d = float(log_rets.iloc[-60:].std(ddof=1))
        sigma_14d = float(log_rets.iloc[-14:].std(ddof=1))
        ret_7d = float((closes.iloc[-1] / closes.iloc[-8]) - 1.0) if len(closes) >= 8 else 0.0

        # Fit fat-tailed Student-t df strictly on past 180 returns
        tail_sample = log_rets.iloc[-180:].values
        try:
            df_fit, _, _ = stats.t.fit(tail_sample)
            nu = float(np.clip(df_fit, 2.6, 25.0))
        except Exception:
            nu = 4.0

        # 14d ATR for Edge 4 execution bounds
        high = hist["High"]
        low = hist["Low"]
        prev_c = hist["Close"].shift(1)
        tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
        atr_14 = float(tr.rolling(14).mean().iloc[-1]) if len(tr) >= 14 else spot * 0.03
        if not np.isfinite(atr_14) or atr_14 <= 0:
            atr_14 = spot * 0.03

        # Next earnings date for US equities only (skip crypto, futures =F, and indices ^)
        next_earnings_date: Optional[date] = None
        if not yf_ticker.endswith("-USD") and "=" not in yf_ticker and not yf_ticker.startswith("^"):
            try:
                cal = tk_obj.calendar
                if cal is not None:
                    if hasattr(cal, "to_dict"):
                        cal = cal.to_dict()
                    for k in ("Earnings Date", "Earnings Dates", "earnings_date"):
                        if k in cal and cal[k]:
                            val = cal[k]
                            if hasattr(val, "__iter__") and not isinstance(val, str):
                                val = list(val)[0] if val else None
                            if val is not None:
                                next_earnings_date = val.date() if hasattr(val, "date") else date.fromisoformat(str(val)[:10])
                            break
            except Exception:
                pass

        result = {
            "ticker": yf_ticker,
            "spot": spot,
            "sigma_60d": sigma_60d,
            "sigma_14d": sigma_14d,
            "vol_expansion_ratio": round(sigma_14d / max(1e-6, sigma_60d), 2),
            "ret_7d_pct": round(ret_7d * 100.0, 2),
            "nu": round(nu, 2),
            "atr_14": round(atr_14, 4),
            "next_earnings_date": next_earnings_date.isoformat() if next_earnings_date else None,
            "recent_df": hist.tail(45)[["High", "Low", "Close"]],
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        }
        with _CACHE_LOCK:
            _YF_CACHE[yf_ticker] = (now, result)
        return result
    except Exception as e:
        logger.warning(f"[POLYMARKET_EDGE] Failed fetching underlying {yf_ticker}: {e}")
        return None


def fetch_clob_book_snapshot(yes_token_id: str) -> Optional[Dict[str, float]]:
    """
    Fetches live CLOB orderbook snapshot (<1s latency) for YES token and computes exact
    executable NO ask price (= 1 - best YES bid) and bid-ask spread.
    """
    try:
        r = _get_http_session().get(
            "https://clob.polymarket.com/book",
            params={"token_id": yes_token_id},
            timeout=(5, 8),
        )
        if r.status_code != 200:
            return None
        bk = r.json()
        bids = bk.get("bids") or []
        asks = bk.get("asks") or []
        best_bid = max((float(b["price"]) for b in bids), default=None)
        best_ask = min((float(a["price"]) for a in asks), default=None)
        if best_bid is None or best_ask is None or best_bid <= 0 or best_ask >= 1.0:
            return None
        spread = max(0.0, best_ask - best_bid)
        yes_mid = 0.5 * (best_bid + best_ask)
        # Buying NO on Polymarket CLOB is equivalent to selling YES at best_bid -> cost = 1 - best_bid
        no_ask = 1.0 - best_bid
        no_bid = 1.0 - best_ask
        return {
            "yes_bid": round(best_bid, 4),
            "yes_ask": round(best_ask, 4),
            "yes_mid": round(yes_mid, 4),
            "no_bid": round(no_bid, 4),
            "no_ask": round(no_ask, 4),
            "spread": round(spread, 4),
        }
    except Exception as e:
        logger.debug(f"[POLYMARKET_EDGE] Book fetch failed for {yes_token_id}: {e}")
        return None


def discover_active_price_markets(
    specs: List[Tuple[str, str, List[str], str]],
    min_volume: float,
    max_days: int,
    min_age_days: int = 2,
) -> List[Dict[str, Any]]:
    """Discovers active, open, liquid Polymarket price-target markets past Day 1–2 launch noise."""
    today_utc = datetime.now(timezone.utc).date()
    raw_by_id: Dict[str, Dict[str, Any]] = {}

    tasks = []
    for asset_key, yf_tk, queries, name_rx in specs:
        for q in queries:
            tasks.append((asset_key, yf_tk, q, name_rx))

    def _search(item):
        asset_key, yf_tk, q, name_rx = item
        try:
            r = _get_http_session().get(
                "https://gamma-api.polymarket.com/public-search",
                params={"q": q, "limit_per_type": 50},
                timeout=(6, 12),
            )
            if r.status_code != 200:
                return item, []
            return item, r.json().get("events", [])
        except Exception as e:
            logger.debug(f"[POLYMARKET_EDGE] Gamma search failed ({q}): {e}")
            return item, []

    with ThreadPoolExecutor(max_workers=6) as ex:
        for (asset_key, yf_tk, q, name_rx), events in ex.map(_search, tasks):
            rx = re.compile(name_rx, re.IGNORECASE)
            for ev in events:
                for m in ev.get("markets", []):
                    mid = str(m.get("id") or "")
                    if not mid or mid in raw_by_id:
                        continue
                    if m.get("closed") or not m.get("active", True):
                        continue
                    vol = float(m.get("volumeNum") or m.get("volume") or 0.0)
                    if vol < min_volume:
                        continue
                    question = str(m.get("question") or "")
                    if not rx.search(question):
                        continue
                    ctype, strike = parse_price_target(question)
                    if ctype is None or strike is None:
                        continue

                    end_raw = m.get("endDate") or m.get("endDateIso")
                    start_raw = m.get("startDate") or m.get("createdAt")
                    if not end_raw:
                        continue
                    try:
                        end_d = date.fromisoformat(str(end_raw)[:10])
                        start_d = date.fromisoformat(str(start_raw)[:10]) if start_raw else (today_utc - timedelta(days=10))
                    except Exception:
                        continue

                    cal_days_rem = (end_d - today_utc).days
                    age_days = (today_utc - start_d).days
                    if cal_days_rem <= 0 or cal_days_rem > max_days:
                        continue
                    if age_days < min_age_days:
                        continue

                    tids = m.get("clobTokenIds")
                    if isinstance(tids, str):
                        try:
                            tids = json.loads(tids)
                        except Exception:
                            continue
                    if not isinstance(tids, list) or not tids:
                        continue

                    raw_by_id[mid] = {
                        "market_id": mid,
                        "asset": asset_key,
                        "yf_ticker": yf_tk,
                        "ctype": ctype,
                        "strike": strike,
                        "start_date": start_d,
                        "end_date": end_d,
                        "age_days": age_days,
                        "volume": round(vol, 2),
                        "yes_token": str(tids[0]),
                        "no_token": str(tids[1]) if len(tids) > 1 else "",
                        "slug": m.get("slug") or "",
                        "question": question,
                    }

    return sorted(raw_by_id.values(), key=lambda x: x["volume"], reverse=True)


def _already_touched(recent_df: pd.DataFrame, start_d: date, strike: float, ctype: str) -> bool:
    if ctype not in ("TOUCH_UP", "TOUCH_DOWN") or recent_df is None or recent_df.empty:
        return False
    sub = recent_df[recent_df.index >= pd.Timestamp(start_d)]
    if sub.empty:
        return False
    if ctype == "TOUCH_UP":
        return bool((sub["High"] >= strike).any())
    if ctype == "TOUCH_DOWN":
        return bool((sub["Low"] <= strike).any())
    return False


# ---------------------------------------------------------------------------
# EDGE 3: Crypto Polymarket "Buy NO" Overpricing Fade Scanner
# ---------------------------------------------------------------------------

def scan_edge3_crypto_buy_no(
    max_days: int = EDGE3_MAX_DAYS,
    min_mid_diff: float = EDGE3_MIN_MID_DIFF,
    min_exec_edge: float = EDGE3_MIN_EXEC_EDGE,
    max_spread: float = EDGE3_MAX_SPREAD,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """
    Live scanner for Edge 3: Crypto (BTC/ETH/SOL) overpriced Polymarket targets -> BUY NO.
    Uses live CLOB orderbook (no_ask & spread) and Student-t Monte Carlo probabilities.
    """
    global _EDGE3_CACHE
    now = time.time()
    use_default = (
        max_days == EDGE3_MAX_DAYS
        and min_mid_diff == EDGE3_MIN_MID_DIFF
        and min_exec_edge == EDGE3_MIN_EXEC_EDGE
        and max_spread == EDGE3_MAX_SPREAD
    )
    with _CACHE_LOCK:
        if use_default and not force_refresh and _EDGE3_CACHE[1] is not None and (now - _EDGE3_CACHE[0] < SCAN_CACHE_TTL_SEC):
            return _EDGE3_CACHE[1]

    today_utc = datetime.now(timezone.utc).date()
    markets = discover_active_price_markets(
        CRYPTO_SPECS,
        min_volume=EDGE3_MIN_VOLUME,
        max_days=max_days,
        min_age_days=EDGE3_MIN_AGE_DAYS,
    )

    # Fetch underlying crypto stats
    u_stats: Dict[str, Dict[str, Any]] = {}
    for _, yf_tk, _, _ in CRYPTO_SPECS:
        st = fetch_underlying_stats(yf_tk, force_refresh=force_refresh)
        if st:
            u_stats[yf_tk] = st

    # Fetch live CLOB orderbooks in parallel (cap to top 60 by volume)
    eval_mkts = markets[:60]
    books: Dict[str, Dict[str, float]] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_clob_book_snapshot, m["yes_token"]): m["market_id"] for m in eval_mkts}
        for fut in as_completed(futs):
            b = fut.result()
            if b:
                books[futs[fut]] = b

    evaluated: List[Dict[str, Any]] = []
    actionable: List[Dict[str, Any]] = []

    for m in eval_mkts:
        st = u_stats.get(m["yf_ticker"])
        bk = books.get(m["market_id"])
        if not st or not bk:
            continue
        if _already_touched(st["recent_df"], m["start_date"], m["strike"], m["ctype"]):
            continue

        p_mid = bk["yes_mid"]
        if p_mid <= 0.03 or p_mid >= 0.97:
            continue

        d_rem = (m["end_date"] - today_utc).days
        if d_rem <= 0:
            continue

        S = st["spot"]
        K = m["strike"]
        sig = st["sigma_60d"]
        nu = st["nu"]
        p_norm = prob_normal(S, K, sig, d_rem, m["ctype"])
        p_t = prob_student_t_mc(S, K, sig, nu, d_rem, m["ctype"], n_paths=2500)
        if not np.isfinite(p_t):
            continue

        diff_mid = p_mid - p_t
        fair_no = 1.0 - p_t
        no_ask = bk["no_ask"]
        exec_edge_no = fair_no - no_ask
        expected_roi_pct = (exec_edge_no / max(0.01, no_ask)) * 100.0

        # Parabolic breakout regime warning (2024Q4 risk guard)
        parabolic_warning = False
        warning_reason = None
        if st["vol_expansion_ratio"] >= 1.50:
            parabolic_warning = True
            warning_reason = f"Vol expansion {st['vol_expansion_ratio']:.2f}x (14d vs 60d)"
        elif m["ctype"] in ("TOUCH_UP", "ABOVE") and st["ret_7d_pct"] >= 15.0:
            parabolic_warning = True
            warning_reason = f"Parabolic 7d rally (+{st['ret_7d_pct']:.1f}%)"
        elif m["ctype"] in ("TOUCH_DOWN", "BELOW") and st["ret_7d_pct"] <= -15.0:
            parabolic_warning = True
            warning_reason = f"Crash velocity 7d ({st['ret_7d_pct']:.1f}%)"

        cohort_key = f"{m['asset']}_{m['end_date'].strftime('%Y-%m')}"
        rec = {
            "edge": "EDGE_3_CRYPTO_BUY_NO",
            "market_id": m["market_id"],
            "asset": m["asset"],
            "yf_ticker": m["yf_ticker"],
            "question": m["question"],
            "slug": m["slug"],
            "ctype": m["ctype"],
            "strike": K,
            "spot": round(S, 2),
            "dist_pct": round(((K / S) - 1.0) * 100.0, 2),
            "end_date": m["end_date"].isoformat(),
            "d_rem": d_rem,
            "age_days": m["age_days"],
            "volume": m["volume"],
            "cohort": cohort_key,
            "yes_mid": p_mid,
            "yes_bid": bk["yes_bid"],
            "yes_ask": bk["yes_ask"],
            "no_ask": no_ask,
            "spread": bk["spread"],
            "p_normal": round(p_norm, 4),
            "p_student_t": round(p_t, 4),
            "nu": nu,
            "sigma_60d_pct": round(sig * 100.0, 2),
            "diff_mid": round(diff_mid, 4),
            "exec_edge_no": round(exec_edge_no, 4),
            "expected_roi_pct": round(expected_roi_pct, 2),
            "parabolic_warning": parabolic_warning,
            "warning_reason": warning_reason,
            "recommended_action": "PASS",
        }

        if diff_mid >= min_mid_diff and exec_edge_no >= min_exec_edge and bk["spread"] <= max_spread:
            rec["recommended_action"] = "BUY_NO_REDUCED_SIZE" if parabolic_warning else "BUY_NO"
            actionable.append(rec)

        evaluated.append(rec)

    # Group actionable signals by cohort and attach cohort-capped position sizing
    cohort_counts: Dict[str, int] = {}
    for sig in actionable:
        cohort_counts[sig["cohort"]] = cohort_counts.get(sig["cohort"], 0) + 1
    for sig in actionable:
        n_in_coh = cohort_counts[sig["cohort"]]
        cap = EDGE3_COHORT_RISK_PCT * (0.5 if sig["parabolic_warning"] else 1.0)
        sig["cohort_risk_cap_pct"] = round(cap, 2)
        sig["per_trade_risk_pct"] = round(cap / n_in_coh, 2)

    actionable.sort(key=lambda x: x["exec_edge_no"], reverse=True)
    evaluated.sort(key=lambda x: x["diff_mid"], reverse=True)

    payload = {
        "edge": "EDGE_3_CRYPTO_BUY_NO",
        "scanned_at": datetime.now(timezone.utc).isoformat(),
        "active_markets_found": len(markets),
        "markets_evaluated": len(evaluated),
        "actionable_count": len(actionable),
        "cohorts_active": len(cohort_counts),
        "thresholds": {
            "max_days": max_days,
            "min_mid_diff": min_mid_diff,
            "min_exec_edge": min_exec_edge,
            "max_spread": max_spread,
            "cohort_risk_cap_pct": EDGE3_COHORT_RISK_PCT,
        },
        "actionable_signals": actionable,
        "top_watchlist": evaluated[:15],
    }
    if use_default:
        with _CACHE_LOCK:
            _EDGE3_CACHE = (now, payload)
    return payload


# ---------------------------------------------------------------------------
# EDGE 4: US Equity Bearish Polymarket Signal & War Rig BUY Veto Gate
# ---------------------------------------------------------------------------

def scan_edge4_equity_bearish(
    max_days: int = EDGE4_MAX_DAYS,
    veto_threshold: float = EDGE4_VETO_THRESHOLD,
    short_threshold: float = EDGE4_SHORT_THRESHOLD,
    force_refresh: bool = False,
    allow_closed_market_preview: bool = False,
) -> Dict[str, Any]:
    """
    Live scanner for Edge 4: US Equity Bearish Polymarket Signal & War Rig Veto.
    Strictly enforces NYSE active trading calendar (blocks weekends & US holidays).
    If allow_closed_market_preview=True, still returns raw readings flagged as inactive.
    """
    global _EDGE4_CACHE
    now = time.time()
    ny_today = datetime.now(ZoneInfo("America/New_York")).date()
    nyse_active = is_nyse_trading_day(ny_today)

    use_default = (
        max_days == EDGE4_MAX_DAYS
        and veto_threshold == EDGE4_VETO_THRESHOLD
        and short_threshold == EDGE4_SHORT_THRESHOLD
        and not allow_closed_market_preview
    )
    with _CACHE_LOCK:
        if use_default and not force_refresh and _EDGE4_CACHE[1] is not None and (now - _EDGE4_CACHE[0] < SCAN_CACHE_TTL_SEC):
            return _EDGE4_CACHE[1]

    if not nyse_active and not allow_closed_market_preview:
        payload = {
            "edge": "EDGE_4_EQUITY_BEARISH_VETO_AND_SHORT",
            "scanned_at": datetime.now(timezone.utc).isoformat(),
            "ny_date": ny_today.isoformat(),
            "nyse_active_day": False,
            "status": "MARKET_CLOSED_WEEKEND_OR_HOLIDAY",
            "note": "Equity Polymarket signals are disabled on weekends and US market holidays (validated noise filter).",
            "vetoed_tickers": [],
            "short_signals": [],
            "assets": {},
        }
        if use_default:
            with _CACHE_LOCK:
                _EDGE4_CACHE = (now, payload)
        return payload

    markets = discover_active_price_markets(
        EQUITY_SPECS,
        min_volume=EDGE4_MIN_VOLUME,
        max_days=max_days,
        min_age_days=EDGE4_MIN_AGE_DAYS,
    )

    u_stats: Dict[str, Dict[str, Any]] = {}
    for _, yf_tk, _, _ in EQUITY_SPECS:
        st = fetch_underlying_stats(yf_tk, force_refresh=force_refresh)
        if st:
            u_stats[yf_tk] = st

    eval_mkts = markets[:80]
    books: Dict[str, Dict[str, float]] = {}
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
        if p_mid <= 0.02 or p_mid >= 0.98:
            continue

        d_rem = remaining_nyse_trading_days(ny_today, m["end_date"], include_start=True)
        if d_rem <= 0:
            continue

        p_t = prob_student_t_mc(st["spot"], m["strike"], st["sigma_60d"], st["nu"], d_rem, m["ctype"], n_paths=2500)
        if not np.isfinite(p_t):
            continue

        bull_sign = 1.0 if m["ctype"] in ("ABOVE", "TOUCH_UP") else -1.0
        bull_disloc = (p_mid - p_t) * bull_sign

        # Check if upcoming earnings falls inside [ny_today, end_date]
        in_earnings = False
        if st.get("next_earnings_date"):
            try:
                ed = date.fromisoformat(st["next_earnings_date"])
                in_earnings = ny_today <= ed <= m["end_date"]
            except Exception:
                pass

        by_asset.setdefault(m["asset"], []).append({
            "market_id": m["market_id"],
            "question": m["question"],
            "ctype": m["ctype"],
            "strike": m["strike"],
            "end_date": m["end_date"].isoformat(),
            "nyse_days_rem": d_rem,
            "volume": m["volume"],
            "yes_mid": p_mid,
            "spread": bk["spread"],
            "p_student_t": round(p_t, 4),
            "bull_disloc": round(bull_disloc, 4),
            "in_earnings": in_earnings,
        })

    assets_summary: Dict[str, Dict[str, Any]] = {}
    vetoed_tickers: List[str] = []
    short_signals: List[Dict[str, Any]] = []

    for asset, strike_list in sorted(by_asset.items()):
        st = u_stats[asset]
        mean_disloc = float(np.mean([x["bull_disloc"] for x in strike_list]))
        in_earn = any(x["in_earnings"] for x in strike_list)
        total_vol = round(sum(x["volume"] for x in strike_list), 2)

        is_veto = nyse_active and (mean_disloc <= veto_threshold)
        is_short = nyse_active and (mean_disloc <= short_threshold)

        spot = st["spot"]
        atr = st["atr_14"]
        sl_dist = max(0.03 * spot, min(0.065 * spot, 1.5 * atr))
        tp_dist = max(0.045 * spot, 2.0 * atr)

        summary = {
            "ticker": asset,
            "mt5_symbol_hint": f"{asset}.US",
            "spot": round(spot, 2),
            "sigma_60d_pct": round(st["sigma_60d"] * 100.0, 2),
            "nu": st["nu"],
            "n_markets": len(strike_list),
            "total_poly_volume": total_vol,
            "bull_disloc": round(mean_disloc, 4),
            "bull_disloc_pct": round(mean_disloc * 100.0, 2),
            "in_earnings_window": in_earn,
            "next_earnings_date": st.get("next_earnings_date"),
            "war_rig_buy_veto": is_veto,
            "standalone_short_signal": is_short,
            "strikes": sorted(strike_list, key=lambda x: x["bull_disloc"]),
        }
        assets_summary[asset] = summary

        if is_veto:
            vetoed_tickers.append(asset)
        if is_short:
            short_signals.append({
                "edge": "EDGE_4_EQUITY_BEARISH_SHORT",
                "ticker": asset,
                "mt5_symbol_hint": f"{asset}.US",
                "signal_type": "SHORT",
                "holding_period": "5 Trading Days (Exit at T+5 Close)",
                "entry_reference_price": round(spot, 2),
                "stop_loss": round(spot + sl_dist, 2),
                "target_price": round(spot - tp_dist, 2),
                "bull_disloc_pct": round(mean_disloc * 100.0, 2),
                "n_markets": len(strike_list),
                "total_poly_volume": total_vol,
                "in_earnings_window": in_earn,
                "ny_date": ny_today.isoformat(),
                "note": "Validated +2.52% 5d alpha vs QQQ (p=0.017). Check MT5 CFD swap/spread or hedge vs QQQ.",
            })

    short_signals.sort(key=lambda x: x["bull_disloc_pct"])

    payload = {
        "edge": "EDGE_4_EQUITY_BEARISH_VETO_AND_SHORT",
        "scanned_at": datetime.now(timezone.utc).isoformat(),
        "ny_date": ny_today.isoformat(),
        "nyse_active_day": nyse_active,
        "status": "ACTIVE" if nyse_active else "PREVIEW_MARKET_CLOSED",
        "thresholds": {
            "veto_threshold": veto_threshold,
            "short_threshold": short_threshold,
            "cooldown_days": EDGE4_COOLDOWN_DAYS,
        },
        "vetoed_tickers": vetoed_tickers,
        "short_signals": short_signals,
        "assets": assets_summary,
    }
    if use_default:
        with _CACHE_LOCK:
            _EDGE4_CACHE = (now, payload)
    return payload


def is_buy_blocked_by_polymarket(
    ticker: str,
    as_of_date: Optional[date] = None,
) -> Tuple[bool, str]:
    """
    War Rig BUY Veto Gate (Edge 4).
    - Skips automatically during historical backtests (as_of_date is not None).
    - Fails open (returns False) if ticker is not tracked, market is closed (weekend/holiday),
      or Polymarket API is unreachable — never disrupts War Rig availability.
    """
    if as_of_date is not None:
        return False, "Historical backtest mode (live Polymarket veto bypassed)"

    tk = (ticker or "").strip().upper()
    if tk not in SUPPORTED_EQUITY_TICKERS:
        return False, f"{tk} not in Polymarket equity universe"

    if not is_nyse_trading_day():
        return False, "NYSE closed (weekend/holiday) — Polymarket equity veto inactive"

    try:
        scan = scan_edge4_equity_bearish()
        asset_info = scan.get("assets", {}).get(tk)
        if not asset_info:
            return False, f"No active liquid Polymarket price targets for {tk}"

        if asset_info.get("war_rig_buy_veto"):
            disloc_pct = asset_info.get("bull_disloc_pct", 0.0)
            n_m = asset_info.get("n_markets", 0)
            return True, (
                f"Polymarket Bearish Veto: {tk} bull_disloc={disloc_pct:+.2f}% "
                f"(<= {EDGE4_VETO_THRESHOLD*100:.0f}% across {n_m} active contracts)"
            )
        return False, f"Polymarket clear ({tk} bull_disloc={asset_info.get('bull_disloc_pct', 0.0):+.2f}%)"
    except Exception as e:
        logger.warning(f"[POLYMARKET_VETO] Fail-open for {tk}: {e}")
        return False, f"Polymarket check unavailable (fail-open): {e}"


# ---------------------------------------------------------------------------
# Lightweight Persistent Paper-Trade Ledger (Edge 3 & Edge 4 Forward Tracking)
# ---------------------------------------------------------------------------

class PolymarketPaperLedger:
    """
    Persists forward paper trades for Edge 3 (Crypto Buy-NO) and Edge 4 (Equity 5d Short)
    with duplicate/cooldown guards so performance can be audited cleanly before live capital.
    """

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else DEFAULT_LEDGER_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> Dict[str, Any]:
        if not self.path.exists():
            return {"edge3_trades": [], "edge4_trades": [], "updated_at": None}
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {"edge3_trades": [], "edge4_trades": [], "updated_at": None}

    def save(self, data: Dict[str, Any]) -> None:
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def record_edge3_signals(self, signals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        data = self.load()
        existing_ids = {t["market_id"] for t in data["edge3_trades"]}
        added = []
        now_iso = datetime.now(timezone.utc).isoformat()

        for sig in signals:
            if sig["market_id"] in existing_ids:
                continue
            entry = {
                "recorded_at": now_iso,
                "status": "OPEN",
                "market_id": sig["market_id"],
                "asset": sig["asset"],
                "cohort": sig["cohort"],
                "question": sig["question"],
                "ctype": sig["ctype"],
                "strike": sig["strike"],
                "entry_spot": sig["spot"],
                "end_date": sig["end_date"],
                "action": sig["recommended_action"],
                "entry_no_ask": sig["no_ask"],
                "entry_yes_mid": sig["yes_mid"],
                "entry_p_student_t": sig["p_student_t"],
                "exec_edge_no": sig["exec_edge_no"],
                "per_trade_risk_pct": sig.get("per_trade_risk_pct", 2.5),
                "parabolic_warning": sig["parabolic_warning"],
                "outcome_yes": None,
                "realized_roi_pct": None,
            }
            data["edge3_trades"].append(entry)
            existing_ids.add(sig["market_id"])
            added.append(entry)

        if added:
            self.save(data)
        return added

    def record_edge4_signals(self, signals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        data = self.load()
        today_ny = datetime.now(ZoneInfo("America/New_York")).date()
        added = []
        now_iso = datetime.now(timezone.utc).isoformat()

        # Check 7-calendar-day (~5 trading days) cooldown per ticker
        last_by_ticker: Dict[str, date] = {}
        for t in data["edge4_trades"]:
            try:
                td = date.fromisoformat(t["entry_ny_date"])
                tk = t["ticker"]
                if tk not in last_by_ticker or td > last_by_ticker[tk]:
                    last_by_ticker[tk] = td
            except Exception:
                pass

        for sig in signals:
            tk = sig["ticker"]
            if tk in last_by_ticker and (today_ny - last_by_ticker[tk]).days < EDGE4_COOLDOWN_DAYS:
                continue
            entry = {
                "recorded_at": now_iso,
                "status": "OPEN",
                "ticker": tk,
                "mt5_symbol_hint": sig["mt5_symbol_hint"],
                "entry_ny_date": sig["ny_date"],
                "signal_type": "SHORT",
                "entry_price": sig["entry_reference_price"],
                "stop_loss": sig["stop_loss"],
                "target_price": sig["target_price"],
                "bull_disloc_pct": sig["bull_disloc_pct"],
                "in_earnings_window": sig["in_earnings_window"],
                "exit_price": None,
                "realized_ret_pct": None,
            }
            data["edge4_trades"].append(entry)
            last_by_ticker[tk] = today_ny
            added.append(entry)

        if added:
            self.save(data)
        return added
