# backend/app/services/mt5_live_engine.py
"""
MIMIR MT5 Live Execution Engine Service.
Runs autonomous real-time trading loops in background threads, polling MT5 market
data, evaluating strategy signals (such as gold_math_scalper or gold_news_sentiment),
and automatically executing market orders with asymmetric dynamic SL/TP.
"""

from __future__ import annotations

import collections
import json
import logging
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None

from backend.app.integration.mt5_executor import (
    initialize_mt5,
    get_mt5_account_info,
    get_mt5_positions,
    send_mt5_order,
    close_mt5_positions,
    modify_mt5_position,
    resolve_broker_symbol,
    LIVE_TRADING_ENABLED,
    DEFAULT_LOT_SIZE,
    DEFAULT_MAGIC_NUMBER,
)
import backend.app.integration.mt5_executor as mt5_exec
from bong_strats.indicators import OUCalibrator, compute_multi_horizon_comparator
from bong_strats.strategies.mean_reversion.ou_mean_reversion import OUMeanReversionStrategy
from backend.app.services.sector_rotation_service import (
    get_defensive_rotation_signal,
    classify_ticker_sector_fast,
    DEFENSIVE_LEADER_TICKERS,
)

logger = logging.getLogger("mimir.mt5_live_engine")


def generate_trade_uid(prefix: str = "MM") -> str:
    """Generate a short, unique per-trade ID fitting within MT5's 31-char comment limit."""
    import uuid
    stamp = datetime.now().strftime("%m%d_%H%M")
    short_hex = uuid.uuid4().hex[:4].upper()
    return f"{prefix}_{stamp}_{short_hex}"[:31]


# Global engine state
_engine_lock = threading.Lock()
_order_dispatch_lock = threading.Lock()
_engine_running = False
_engine_generation = 0
_engine_thread: Optional[threading.Thread] = None
_ORDER_LOCK_FILE = Path(__file__).resolve().parent.parent / "data" / ".mt5_order_dispatch.lock"

# Active canonical strategy magic numbers & comment prefixes
# (Inferior strategies retired to archive/strategies/; their magics remain in _LEGACY_BOT_MAGICS for PnL accounting)
STRATEGY_MAGIC_MAP = {
    "war_rig": 202409,
    "ou_mean_reversion": 202613,
}
STRATEGY_PREFIX_MAP = {
    "war_rig": "WR",
    "ou_mean_reversion": "OU",
}

# Legacy / archived magics retained ONLY for realized-PnL & profit-cap accounting of historical/existing deals
_LEGACY_BOT_MAGICS = {202608, 202609, 202610, 202611, 202612, 202614, 202615, 202616, 202617, 202618, 202619}

# Strict asset-class filters (ZERO FOREX across all modes; Two-Book Split: HIGH_VOL vs US_STOCKS)
_FX_CURRENCY_TAGS = (
    "EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "NZD",
    "THB", "MXN", "ZAR", "SGD", "HKD", "CNH", "SEK", "NOK", "TRY", "PLN", "USD",
)
_CRYPTO_TAGS = ("BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "LTC", "BNB", "AVAX")
_COMMODITY_TAGS = (
    "XAU", "XAG", "XPT", "XPD", "GOLD", "SILVER",
    "XTI", "XBR", "XNG", "WTI", "BRENT", "NGAS", "COPPER", "NICKEL", "LEAD",
)
_INDEX_FUTURE_TAGS = (
    "USTEC", "NAS100", "USTECH100", "US500", "SPX500", "US30",
    "DE40", "GER40", "UK100", "JPN225", "HK50", "EUSTX50",
)
_HIGH_VOL_PROXY_ETFS = {
    "IBIT", "BITO", "FBTC", "MSTR", "COIN",
    "USO", "UNG", "SLV", "GLD",
    "TQQQ", "SQQQ", "SOXL", "SOXS",
}

# Book 1: High-Volatility Active Trading Universe (Commodities/Metals + High-Vol Proxies + Native Crypto/Futures)
# Broker-unsupported symbols (e.g. trade_mode==0 on MetaQuotes-Demo) auto-skip and unlock seamlessly on multi-asset brokers.
HIGH_VOL_BASKET = [
    # Direct Metals & Commodities (24/5)
    "XAUUSD", "XAGUSD", "XPTUSD",
    # High-Vol Crypto / Commodity / Leveraged Index Proxies (live tradable on MT5 Nasdaq feed)
    "IBIT", "MSTR", "COIN", "USO", "UNG", "TQQQ", "SOXL",
    # Native 24/7 Crypto & Index Futures (auto-unlocked when broker supports trade_mode=4)
    "BTCUSD", "ETHUSD", "SOLUSD", "USTEC", "US500",
]

# Book 2: Company Assets Universe (Fundamental + Cash Flow + News Sentiment + Portfolio Optimization)
US_STOCK_BASKET = [
    "SPY", "QQQ", "NVDA", "AAPL", "MSFT", "AMZN", "META", "TSLA", "GOOGL", "AMD", "AVGO", "JPM", "LLY", "XOM",
    # Defensive core so rotation into staples/utilities/healthcare is immediately tradable
    "PG", "COST", "WMT", "KO", "UNH", "JNJ", "NEE", "XLP", "XLV", "XLU",
]


def _clean_symbol_tag(sym: str) -> str:
    return str(sym or "").strip().upper().replace(".US", "").replace("#", "").replace("/", "")


def _is_gold_symbol(sym: str) -> bool:
    s = _clean_symbol_tag(sym)
    return s.startswith("XAU") or s == "GOLD"


def _is_commodity_symbol(sym: str) -> bool:
    s = _clean_symbol_tag(sym)
    if not s:
        return False
    return any(s == tag or s.startswith(tag) for tag in _COMMODITY_TAGS)


def _is_crypto_symbol(sym: str) -> bool:
    s = _clean_symbol_tag(sym)
    if not s:
        return False
    return any(s == c or s.startswith(c + "USD") or s.endswith("USDT") for c in _CRYPTO_TAGS)


def _is_index_future_symbol(sym: str) -> bool:
    s = _clean_symbol_tag(sym)
    if not s:
        return False
    return any(s == idx or s.startswith(idx) for idx in _INDEX_FUTURE_TAGS)


def _is_high_vol_proxy_symbol(sym: str) -> bool:
    return _clean_symbol_tag(sym) in _HIGH_VOL_PROXY_ETFS


def _is_high_vol_trading_symbol(sym: str) -> bool:
    """Book 1 (Active High-Volatility Trading): Commodities, Metals, Crypto, Index Futures, High-Vol ETFs."""
    return (
        _is_commodity_symbol(sym)
        or _is_crypto_symbol(sym)
        or _is_index_future_symbol(sym)
        or _is_high_vol_proxy_symbol(sym)
    )


def _is_forex_symbol(sym: str) -> bool:
    """Strict 6-char FX currency pair detector — ALWAYS blocked across every market mode."""
    s = _clean_symbol_tag(sym)
    if not s or _is_commodity_symbol(s) or _is_crypto_symbol(s):
        return False
    if len(s) == 6 and s[:3] in _FX_CURRENCY_TAGS and s[3:] in _FX_CURRENCY_TAGS:
        return True
    if len(s) >= 6 and s[:3] in _FX_CURRENCY_TAGS and s[3:6] in _FX_CURRENCY_TAGS:
        return True
    return False


def _is_forex_or_crypto_symbol(sym: str) -> bool:
    return _is_forex_symbol(sym) or _is_crypto_symbol(sym)


def _is_symbol_allowed_for_mode(symbol: str, market_mode: str) -> bool:
    """
    Two-Book strict asset-class gate (ALWAYS ZERO FOREX):
      - HIGH_VOL  : Commodities/Metals + Crypto + Index Futures + High-Vol ETF proxies (Book 1)
      - GOLD      : Gold (XAU*) only
      - US_STOCKS : Company Equities & Equity ETFs (Book 2; no Forex, no Crypto, no Metals/Futures)
      - BOTH      : Gold/Metals + US Stocks (backward-compatible; no Forex, no Crypto)
    """
    s = str(symbol or "").strip().upper()
    if not s or _is_forex_symbol(s):
        return False
    mode = str(market_mode or "BOTH").strip().upper()
    if mode == "HIGH_VOL":
        return _is_high_vol_trading_symbol(s)
    if _is_crypto_symbol(s):
        return False
    is_gold = _is_gold_symbol(s)
    if mode == "GOLD":
        return is_gold
    if mode == "US_STOCKS":
        return not (_is_commodity_symbol(s) or _is_index_future_symbol(s))
    # BOTH = Gold/Commodities + US Stocks (never Forex/Crypto)
    return True


# Active live configuration (clean 5-strategy math lineup, audit-hardened risk controls)
_live_config = {
    "strategy_id": "war_rig",
    "symbol": "XAUUSD",
    "timeframe": "H1",
    "lot_size": 0.01,
    "poll_interval": 3.0,
    "is_active": False,
    "live_trading_enabled": False,
    "max_open_positions": 1,
    "sl_atr_mult": 1.8,
    "tp_atr_mult": 3.2,
    "breakeven_trigger_atr": 1.10,
    "profit_lock_ratio": 0.50,
    "profit_lock_trigger_atr": 1.50,
    "profit_lock_min_usd": 8.00,
    "enable_fresh_bar_window": True,
    "fresh_bar_window_sec": 180.0,
    "cooldown_minutes": 45.0,
    "enable_mean_exit": True,
    "zscore_exit": 0.15,
    "min_hold_minutes_mean_exit": 15.0,
    "min_profit_atr_mean_exit": 0.75,
    "enable_time_exit": True,
    "max_holding_minutes": 180.0,
    "strategy_slots": {
        "war_rig": {
            "enabled": True,
            "market_mode": "US_STOCKS",
            "timeframe": "D1",
            "symbols": list(US_STOCK_BASKET),
            "use_top_movers": True,
            "top_movers_limit": 10,
            "lot_size": 0.01,
            "max_open_positions": 1,
            "max_strategy_positions": 5,
            "min_conviction": 0.78,
            "sl_atr_mult": 1.35,
            "tp_atr_mult": 2.5,
        },
        "ou_mean_reversion": {
            "enabled": True,
            "market_mode": "HIGH_VOL",
            "timeframe": "M30",
            "stock_timeframe": "H1",
            "symbols": list(HIGH_VOL_BASKET),
            "use_top_movers": False,
            "top_movers_limit": 10,
            "lot_size": 0.01,
            "max_open_positions": 1,
            "max_strategy_positions": 4,
            "long_zscore_entry": 1.65,
            "short_zscore_entry": 1.65,
            "zscore_exit": 0.15,
            "sl_atr_mult": 1.8,
            "tp_atr_mult": 3.2,
            "news_veto_thresh": 0.30,
        },
    },
    "max_total_lots_per_symbol": 0.05,
    "max_total_open_positions": 8,
    "max_daily_floating_loss_usd": 0.0,
    # Two-Book Risk & Quality Controls: Fundamental Gate (Book 2) + Vol-Targeted & Dynamic Sizing (Book 1 & 2)
    "enable_fundamental_gate": True,
    "enable_vol_targeted_sizing": True,
    "enable_dynamic_sizing": True,
    "risk_per_trade_usd": 15.0,
    "max_lot_per_trade": 0.05,
    # Systematic Regime-Routing (H1/H4/D1 + News + Sector Rotation + News-Session) & Profit-Cap Guard
    "enable_regime_routing": True,
    "enable_news_regime": True,
    "enable_news_session_filter": True,
    "enable_sector_rotation_filter": True,
    "enable_profit_cap_guard": True,
    "profit_cap_ratio": 0.50,
    "profit_cap_days": 30,
    "starter_risk_usd": 80.0,
    "profit_cap_halt_minutes": 60.0,
}

_CONFIG_FILE = Path(__file__).resolve().parent.parent / "data" / "mt5_live_config.json"


def _load_persisted_config() -> None:
    """Load saved engine configuration from disk, merging ONLY active canonical strategy slots."""
    if not _CONFIG_FILE.exists():
        return
    try:
        saved = json.loads(_CONFIG_FILE.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            return
        for k, v in saved.items():
            if k in ("is_active", "live_trading_enabled"):
                continue  # Always start safe/disarmed on cold boot
            if k == "strategy_slots" and isinstance(v, dict):
                slots = _live_config.get("strategy_slots", {})
                for sid, scfg in v.items():
                    if sid in slots and isinstance(scfg, dict):
                        slots[sid].update(scfg)
            elif k in _live_config:
                if k == "strategy_id" and v not in STRATEGY_MAGIC_MAP:
                    continue
                _live_config[k] = v
        if "lot_size" in _live_config:
            mt5_exec.DEFAULT_LOT_SIZE = float(_live_config["lot_size"])
    except Exception as exc:
        logger.warning(f"[MT5_LIVE] Failed to load persisted config: {exc}")


def _save_persisted_config() -> None:
    """Persist current engine configuration locally so settings survive restarts."""
    try:
        _CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: v for k, v in _live_config.items() if k != "is_active"}
        _CONFIG_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.warning(f"[MT5_LIVE] Failed to save persisted config: {exc}")


_load_persisted_config()

# Live execution log buffer (recent 100 log lines)
_execution_logs = collections.deque(maxlen=100)

# Local price bar cache (e.g. 150 bars for indicator computation)
_bar_cache = collections.deque(maxlen=150)
_last_signal_time: Optional[str] = None
_last_signal_info: Dict[str, Any] = {}
_last_signals_by_strategy: Dict[str, Dict[str, Any]] = {}
_last_regime_state: Dict[str, Any] = {}
_last_profit_cap_state: Dict[str, Any] = {}
_last_sector_rotation_state: Dict[str, Any] = {}
_profit_cap_halt_until: float = 0.0
_recent_loss_cooldowns: Dict[tuple, float] = {}
_war_rig_eval_cache: Dict[str, tuple[float, Optional[Dict[str, Any]]]] = {}


def log_live_event(message: str, level: str = "INFO"):
    timestamp = datetime.now().strftime("%H:%M:%S")
    entry = {"time": timestamp, "level": level, "message": message}
    _execution_logs.append(entry)
    if level == "ERROR":
        logger.error(f"[MT5_LIVE] {message}")
    elif level == "WARNING":
        logger.warning(f"[MT5_LIVE] {message}")
    else:
        logger.info(f"[MT5_LIVE] {message}")


def get_engine_status() -> Dict[str, Any]:
    """Returns the full real-time operational state for the UI."""
    with _engine_lock:
        is_running = _engine_running
        cfg = dict(_live_config)
    cfg["live_trading_enabled"] = mt5_exec.LIVE_TRADING_ENABLED

    account_info = get_mt5_account_info()
    positions = get_mt5_positions()

    return {
        "engine_running": is_running,
        "live_trading_enabled": mt5_exec.LIVE_TRADING_ENABLED,
        "config": cfg,
        "account": account_info,
        "positions": positions,
        "logs": list(_execution_logs),
        "last_signal": _last_signal_info,
        "last_signals_by_strategy": dict(_last_signals_by_strategy),
        "regime_state": dict(_last_regime_state),
        "sector_rotation": dict(_last_sector_rotation_state),
        "profit_cap": dict(_last_profit_cap_state),
        "bar_cache_count": len(_bar_cache),
    }


def update_live_config(new_config: Dict[str, Any]) -> Dict[str, Any]:
    with _engine_lock:
        for k, v in new_config.items():
            if k == "strategy_slots" and isinstance(v, dict):
                existing_slots = _live_config.get("strategy_slots", {})
                for sid, slot_cfg in v.items():
                    if sid in existing_slots and isinstance(slot_cfg, dict):
                        existing_slots[sid].update(slot_cfg)
                    elif isinstance(slot_cfg, dict):
                        existing_slots[sid] = slot_cfg
                _live_config["strategy_slots"] = existing_slots
            elif k in _live_config:
                _live_config[k] = v

        # Keep primary strategy slot in sync if legacy single-strategy fields are updated
        if "strategy_slots" not in new_config and any(
            k in new_config for k in ("strategy_id", "timeframe", "lot_size", "max_open_positions")
        ):
            sid = _live_config.get("strategy_id", "gold_math_scalper")
            slots = _live_config.get("strategy_slots", {})
            if sid in slots:
                slots[sid]["timeframe"] = _live_config.get("timeframe", slots[sid].get("timeframe", "M1"))
                slots[sid]["lot_size"] = float(_live_config.get("lot_size", slots[sid].get("lot_size", 0.01)))
                slots[sid]["max_open_positions"] = int(_live_config.get("max_open_positions", slots[sid].get("max_open_positions", 1)))

        # Synchronize live trading authorization
        if "live_trading_enabled" in new_config:
            mt5_exec.LIVE_TRADING_ENABLED = bool(new_config["live_trading_enabled"])
            _live_config["live_trading_enabled"] = mt5_exec.LIVE_TRADING_ENABLED
        # Synchronize global lot size
        if "lot_size" in new_config:
            mt5_exec.DEFAULT_LOT_SIZE = float(new_config["lot_size"])
        _save_persisted_config()
        log_live_event(f"Configuration updated: {new_config}")
        return dict(_live_config)


def _get_mt5_timeframe_constant(tf_str: str):
    if not mt5:
        return 1
    tf_map = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
        "D1": mt5.TIMEFRAME_D1,
    }
    return tf_map.get(tf_str.upper(), mt5.TIMEFRAME_M1)


def _get_timeframe_seconds(tf_str: str) -> int:
    tf_sec_map = {
        "M1": 60,
        "M5": 300,
        "M15": 900,
        "M30": 1800,
        "H1": 3600,
        "H4": 14400,
        "D1": 86400,
    }
    return tf_sec_map.get(str(tf_str).upper(), 1800)


_recent_deals_cache: tuple[float, Any] = (0.0, None)


def _check_post_loss_cooldown(
    resolved_symbol: str,
    strat_magic: int,
    action: str,
    tf_str: str,
    df: pd.DataFrame,
) -> Optional[str]:
    """
    Checks MT5 deal history to see if `strat_magic` recently closed a losing position
    on `resolved_symbol` in the same direction (`OPEN_LONG` -> closed `SELL` exit deal;
    `OPEN_SHORT` -> closed `BUY` exit deal).
    Enforces a 10-minute cooldown (600 seconds) using the MT5 broker clock
    to prevent 1-second revenge re-entries after a real loss.
    """
    global _recent_deals_cache
    if mt5 is None:
        return None
    try:
        tick = mt5.symbol_info_tick(resolved_symbol)
        if tick is not None and getattr(tick, "time", 0) > 0:
            broker_now = int(tick.time)
        elif "time" in df.columns and len(df) > 0:
            broker_now = int(df["time"].iloc[-1])
        else:
            broker_now = int(time.time())

        cooldown_mins = float(_live_config.get("cooldown_minutes", 45.0))
        cooldown_sec = max(300, int(cooldown_mins * 60.0))

        # Immediate in-memory loss cooldown check (eliminates MT5 deal-cache lag / 5-second revenge entries)
        mem_key = (int(strat_magic), resolved_symbol.strip().upper(), str(action))
        mem_ts = _recent_loss_cooldowns.get(mem_key, 0.0)
        now_mono = time.monotonic()
        if mem_ts > 0.0 and (now_mono - mem_ts) < cooldown_sec:
            rem_mins = (cooldown_sec - (now_mono - mem_ts)) / 60.0
            return f"In-memory post-loss cooldown active on {resolved_symbol} ({rem_mins:.1f}m remaining)"

        if _recent_deals_cache[1] is not None and (now_mono - _recent_deals_cache[0]) < 10.0:
            deals = _recent_deals_cache[1]
        else:
            deals = mt5.history_deals_get(
                datetime.now() - timedelta(days=2),
                datetime.now() + timedelta(days=1),
            )
            _recent_deals_cache = (now_mono, deals)
        if not deals:
            return None

        # In MT5, closing a LONG position is a SELL deal (type=1, entry=1);
        # closing a SHORT position is a BUY deal (type=0, entry=1).
        # Trigger cooldown strictly on a losing deal on the same symbol (never after an 85% profit-lock win).
        expected_close_deal_type = 1 if action == "OPEN_LONG" else 0
        target_sym_upper = resolved_symbol.strip().upper()
        for d in reversed(deals):
            if int(getattr(d, "magic", 0)) != int(strat_magic):
                continue
            if getattr(d, "entry", 0) not in (1, 2):  # DEAL_ENTRY_OUT / INOUT
                continue
            d_sym = str(getattr(d, "symbol", "") or "").strip().upper()
            if d_sym and d_sym != target_sym_upper:
                continue
            if int(getattr(d, "type", -1)) != expected_close_deal_type:
                continue
            net_p = float(getattr(d, "profit", 0.0)) + float(getattr(d, "commission", 0.0)) + float(getattr(d, "swap", 0.0))
            if net_p < -0.01:
                elapsed = max(0, broker_now - int(getattr(d, "time", 0)))
                if elapsed < cooldown_sec:
                    rem_mins = (cooldown_sec - elapsed) / 60.0
                    return (
                        f"Post-loss 10m cooldown active on {resolved_symbol} ({elapsed // 60}m since ${net_p:.2f} loss, "
                        f"{rem_mins:.1f}m remaining)"
                    )
            break
    except Exception:
        pass
    return None


# In-memory TTL cache for PostgreSQL & Direct Live DeepSeek sentiment events
# Structure: { clean_symbol: {"ts": float, "online": bool, "source": str, "events": List[tuple[float, float, float, str]]} }
_db_sentiment_cache: Dict[str, Dict[str, Any]] = {}
_DB_ONLINE_TTL_SEC = 60.0
_DB_OFFLINE_TTL_SEC = 60.0
_LIVE_DEEPSEEK_CACHE_FILE = Path(__file__).resolve().parent.parent / "data" / "live_deepseek_sentiment_cache.json"
_live_deepseek_refresh_locks: Dict[str, bool] = {}


def _load_local_deepseek_cache(clean_sym: str, lookback_hours: int = 72) -> Dict[str, Any]:
    """Loads locally cached DeepSeek RSS sentiment events from disk when PostgreSQL is offline."""
    if not _LIVE_DEEPSEEK_CACHE_FILE.exists():
        return {"ts": 0.0, "events": []}
    try:
        raw = json.loads(_LIVE_DEEPSEEK_CACHE_FILE.read_text(encoding="utf-8"))
        sym_data = raw.get(clean_sym) or {}
        fetched_ts = float(sym_data.get("fetched_ts", 0.0))
        cutoff = time.time() - (lookback_hours * 3600.0)
        events: List[tuple[float, float, float, str]] = []
        for item in sym_data.get("events", []):
            if isinstance(item, (list, tuple)) and len(item) >= 4:
                ep = float(item[0])
                if ep >= cutoff:
                    events.append((ep, float(item[1]), float(item[2]), str(item[3])))
        events.sort(key=lambda x: x[0])
        return {"ts": fetched_ts, "events": events}
    except Exception:
        return {"ts": 0.0, "events": []}


def _refresh_live_deepseek_rss_cache(clean_sym: str) -> List[tuple[float, float, float, str]]:
    """
    Scrapes live Gold/Macro headlines via RSS and scores them directly with DeepSeek
    (or the configured LLM fallback chain) when the remote PostgreSQL server is unreachable.
    Persists scored events to `backend/app/data/live_deepseek_sentiment_cache.json`.
    """
    if _live_deepseek_refresh_locks.get(clean_sym):
        return _load_local_deepseek_cache(clean_sym).get("events", [])
    _live_deepseek_refresh_locks[clean_sym] = True
    try:
        import email.utils
        import feedparser
        import requests
        from backend.app.sentiment.llm_client import send_chat_completion

        if "XAU" in clean_sym or "GOLD" in clean_sym:
            rss_urls = [
                "https://news.google.com/rss/search?q=gold+price+OR+XAUUSD+OR+bullion+OR+Federal+Reserve+rates+when:2d&hl=en-US&gl=US&ceid=US:en",
                "https://www.investing.com/rss/news_285.rss",
                "http://feeds.marketwatch.com/marketwatch/marketpulse",
            ]
            asset_label = "Gold (XAU/USD)"
        elif "BTC" in clean_sym:
            rss_urls = [
                "https://news.google.com/rss/search?q=Bitcoin+OR+BTCUSD+OR+crypto+ETF+when:2d&hl=en-US&gl=US&ceid=US:en",
            ]
            asset_label = "Bitcoin (BTC/USD)"
        else:
            rss_urls = [
                f"https://news.google.com/rss/search?q={clean_sym}+stock+OR+market+when:2d&hl=en-US&gl=US&ceid=US:en",
            ]
            asset_label = clean_sym

        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0"}
        now_ts = time.time()
        headlines: List[tuple[float, str]] = []
        seen_titles = set()

        for feed_idx, url in enumerate(rss_urls):
            try:
                resp = requests.get(url, headers=headers, timeout=6)
                if resp.status_code != 200:
                    continue
                feed = feedparser.parse(resp.text)
                for entry in getattr(feed, "entries", [])[:8]:
                    title = str(entry.get("title") or "").strip()
                    if not title or title.lower() in seen_titles:
                        continue
                    seen_titles.add(title.lower())
                    pub_raw = entry.get("published") or entry.get("updated") or ""
                    pub_epoch = now_ts - (feed_idx * 1800.0)
                    if pub_raw:
                        try:
                            dt = email.utils.parsedate_to_datetime(pub_raw)
                            pub_epoch = min(float(dt.timestamp()), now_ts)
                        except Exception:
                            pass
                    # Keep (priority_feed_bonus, pub_epoch, title) so asset-specific feed (feed_idx=0) leads
                    headlines.append((pub_epoch if feed_idx > 0 else (pub_epoch + 60.0), title))
            except Exception:
                continue

        if not headlines:
            return _load_local_deepseek_cache(clean_sym).get("events", [])

        top_headlines = headlines[:10]

        numbered = "\n".join(f"[{idx}] {t}" for idx, (_, t) in enumerate(top_headlines))
        messages = [
            {
                "role": "system",
                "content": (
                    f"You are an institutional macro & commodities quantitative analyst scoring real-time news headlines for {asset_label}. "
                    "Return ONLY valid JSON with key 'scores' containing a list of objects: "
                    "[{\"idx\": 0, \"sentiment_score\": float (-1.0 bearish to +1.0 bullish for this asset), \"confidence\": float (0.0 to 1.0)}]. "
                    "For Gold (XAU/USD): rate cuts, dovish Fed, inflation, central bank buying, safe-haven war/tariff/geopolitical risk, or weaker USD are BULLISH (+0.3 to +0.95); "
                    "hawkish Fed, higher real yields, strong USD, or geopolitical de-escalation/selloffs are BEARISH (-0.3 to -0.95)."
                ),
            },
            {
                "role": "user",
                "content": f"Score these {len(top_headlines)} recent headlines for {asset_label}:\n{numbered}",
            },
        ]

        raw_json_str = send_chat_completion(
            messages=messages,
            temperature=0.1,
            response_format={"type": "json_object"},
            timeout=25,
        )
        cleaned = raw_json_str.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`").removeprefix("json").strip()
        parsed = json.loads(cleaned)
        score_items = parsed.get("scores", []) if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])

        score_map: Dict[int, tuple[float, float]] = {}
        for item in score_items:
            if isinstance(item, dict) and "idx" in item:
                try:
                    idx_val = int(item["idx"])
                    s_val = float(np.clip(float(item.get("sentiment_score", 0.0)), -1.0, 1.0))
                    c_val = float(np.clip(float(item.get("confidence", 0.70)), 0.1, 1.0))
                    score_map[idx_val] = (s_val, c_val)
                except Exception:
                    continue

        scored_events: List[tuple[float, float, float, str]] = []
        for idx, (pub_ep, title) in enumerate(top_headlines):
            if idx in score_map:
                s_val, c_val = score_map[idx]
                if abs(s_val) >= 0.05:
                    scored_events.append((pub_ep, s_val, c_val, title))

        if scored_events:
            scored_events.sort(key=lambda x: x[0])
            try:
                _LIVE_DEEPSEEK_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
                all_cache = {}
                if _LIVE_DEEPSEEK_CACHE_FILE.exists():
                    try:
                        all_cache = json.loads(_LIVE_DEEPSEEK_CACHE_FILE.read_text(encoding="utf-8"))
                    except Exception:
                        all_cache = {}
                all_cache[clean_sym] = {
                    "fetched_ts": now_ts,
                    "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "events": [[e[0], e[1], e[2], e[3]] for e in scored_events],
                }
                _LIVE_DEEPSEEK_CACHE_FILE.write_text(json.dumps(all_cache, indent=2), encoding="utf-8")
                _db_sentiment_cache[clean_sym] = {
                    "ts": now_ts,
                    "online": True,
                    "source": "DEEPSEEK_LIVE_RSS",
                    "events": scored_events,
                }
                latest_ev = scored_events[-1]
                log_live_event(
                    f"[DEEPSEEK LIVE RSS] Scored {len(scored_events)} headlines for {clean_sym} "
                    f"(latest={latest_ev[1]:+.2f}, conf={latest_ev[2]:.2f}: '{latest_ev[3][:60]}')"
                )
            except Exception:
                pass
        return scored_events
    except Exception as exc:
        logger.warning(f"[DEEPSEEK LIVE RSS] Fallback refresh failed for {clean_sym}: {exc}")
        return _load_local_deepseek_cache(clean_sym).get("events", [])
    finally:
        _live_deepseek_refresh_locks[clean_sym] = False


def _get_db_sentiment_events(symbol: str, lookback_hours: int = 72) -> Dict[str, Any]:
    """
    Queries PostgreSQL (mimir_sentiment_impacts + mimir_social_chatter) for real
    DeepSeek-scored news and social sentiment events for the given symbol.
    Uses a 60s TTL cache when online and a 30s fast-fail backoff when PostgreSQL is offline.
    """
    clean_sym = symbol.upper().strip().replace(".US", "").replace("#", "")
    now_ts = time.time()
    cached = _db_sentiment_cache.get(clean_sym)
    if cached is not None:
        ttl = _DB_ONLINE_TTL_SEC if cached.get("online") else _DB_OFFLINE_TTL_SEC
        if (now_ts - cached.get("ts", 0.0)) < ttl:
            return cached

    try:
        import backend.app.database as db_mod
        from backend.app.config import get_settings
        cfg_settings = get_settings()
        schema = cfg_settings.mimir_schema
    except Exception:
        res = {"ts": now_ts, "online": False, "events": []}
        _db_sentiment_cache[clean_sym] = res
        return res

    events: List[tuple[float, float, float, str]] = []
    conn = None
    try:
        conn = db_mod.get_db_connection()
        cur = conn.cursor()

        if "XAU" in clean_sym or "GOLD" in clean_sym:
            where_news = "si.ticker IN ('XAUUSD', 'GC=F', 'GLD', 'GOLD', 'GDX', 'GDXJ', 'AU') OR si.asset_name ILIKE '%%gold%%'"
            news_params: tuple = (lookback_hours,)
            where_soc = "ticker IN ('XAUUSD', 'GC=F', 'GLD', 'GOLD', 'GDX', 'AU') OR asset_name ILIKE '%%gold%%'"
            soc_params: tuple = (lookback_hours,)
        elif "BTC" in clean_sym:
            where_news = "si.ticker IN ('BTCUSD', 'BTC-USD', 'BTC', 'IBIT') OR si.asset_name ILIKE '%%bitcoin%%'"
            news_params = (lookback_hours,)
            where_soc = "ticker IN ('BTCUSD', 'BTC-USD', 'BTC', 'IBIT') OR asset_name ILIKE '%%bitcoin%%'"
            soc_params = (lookback_hours,)
        else:
            where_news = "si.ticker = %s OR si.asset_name ILIKE %s"
            news_params = (lookback_hours, clean_sym, f"%{clean_sym}%")
            where_soc = "ticker = %s OR asset_name ILIKE %s"
            soc_params = (lookback_hours, clean_sym, f"%{clean_sym}%")

        sql_news = f"""
            SELECT
                EXTRACT(EPOCH FROM a.published_ts) AS pub_epoch,
                si.sentiment_score,
                COALESCE(si.confidence, 0.70) AS confidence,
                COALESCE(a.title, '') AS title
            FROM {schema}.mimir_sentiment_impacts si
            JOIN {schema}.mimir_raw_articles a ON si.article_id = a.id
            WHERE a.published_ts >= NOW() - (%s * INTERVAL '1 hour')
              AND ({where_news})
            ORDER BY a.published_ts ASC
        """
        cur.execute(sql_news, news_params)
        for row in cur.fetchall():
            if row[0] is not None and row[1] is not None:
                events.append((float(row[0]), float(row[1]), float(row[2] or 0.7), str(row[3] or "")))

        try:
            sql_soc = f"""
                SELECT
                    EXTRACT(EPOCH FROM bucket_ts) AS pub_epoch,
                    sentiment_score,
                    COALESCE(confidence, 0.50) * 0.60 AS confidence,
                    COALESCE(summary_text, platform, '') AS title
                FROM {schema}.mimir_social_chatter
                WHERE bucket_ts >= NOW() - (%s * INTERVAL '1 hour')
                  AND ({where_soc})
                ORDER BY bucket_ts ASC
            """
            cur.execute(sql_soc, soc_params)
            for row in cur.fetchall():
                if row[0] is not None and row[1] is not None:
                    events.append((float(row[0]), float(row[1]), float(row[2] or 0.3), str(row[3] or "")))
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass

        cur.close()
        events.sort(key=lambda x: x[0])
        if not events:
            local_cached = _load_local_deepseek_cache(clean_sym, lookback_hours=lookback_hours)
            events = local_cached.get("events", [])
            if (now_ts - float(local_cached.get("ts", 0.0))) > 900.0 and not _live_deepseek_refresh_locks.get(clean_sym):
                threading.Thread(target=_refresh_live_deepseek_rss_cache, args=(clean_sym,), daemon=True).start()
            src_tag = "DEEPSEEK_LIVE_RSS" if events else "DB_EMPTY"
        else:
            src_tag = "DB_DEEPSEEK"

        was_offline = cached is not None and not cached.get("online", False)
        res = {"ts": now_ts, "online": True, "source": src_tag, "events": events}
        _db_sentiment_cache[clean_sym] = res
        if was_offline:
            log_live_event(f"[DB SENTIMENT ONLINE] Connected to PostgreSQL for {clean_sym} ({len(events)} recent sentiment impacts loaded).")
        return res
    except Exception:
        # Reset connection pool if stale after DB server restart
        try:
            import backend.app.database as db_mod
            db_mod._pool = None
        except Exception:
            pass
        # Fallback to Direct Live DeepSeek RSS Cache when PostgreSQL (e.g. Tailscale DB) is offline
        local_cached = _load_local_deepseek_cache(clean_sym, lookback_hours=lookback_hours)
        local_events = local_cached.get("events", [])
        if (now_ts - float(local_cached.get("ts", 0.0))) > 900.0 and not _live_deepseek_refresh_locks.get(clean_sym):
            threading.Thread(target=_refresh_live_deepseek_rss_cache, args=(clean_sym,), daemon=True).start()
        res = {
            "ts": now_ts,
            "online": bool(local_events),
            "source": "DEEPSEEK_LIVE_RSS" if local_events else "TA_PROXY_DB_OFFLINE",
            "events": local_events,
        }
        _db_sentiment_cache[clean_sym] = res
        return res
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _enrich_df_with_db_sentiment(df: pd.DataFrame, symbol: str) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """
    If PostgreSQL (or the Direct Live DeepSeek RSS Cache) has recent DeepSeek news/social
    sentiment events for `symbol`, aligns time-decayed, confidence-weighted sentiment
    (70% weight) with price-action impulse (30% weight) into `df['sentiment_score']`.
    If no DeepSeek events exist, leaves `df` unchanged so GoldNewsSentimentStrategy
    automatically uses its technical proxy.
    """
    db_state = _get_db_sentiment_events(symbol)
    events = db_state.get("events") or []
    is_online = bool(db_state.get("online"))
    src_name = str(db_state.get("source") or ("DB_DEEPSEEK" if is_online else "TA_PROXY_DB_OFFLINE"))

    if not is_online or not events or len(df) < 10:
        return df, {
            "source": "DB_EMPTY_TA_FALLBACK" if is_online else "TA_PROXY_DB_OFFLINE",
            "db_online": is_online,
            "article_count": 0,
            "db_score": 0.0,
            "avg_confidence": 0.0,
            "max_confidence": 0.0,
            "latest_headline": "",
            "latest_time": "",
        }

    close = pd.to_numeric(df["close"], errors="coerce")
    high = pd.to_numeric(df["high"], errors="coerce").fillna(close) if "high" in df.columns else close
    low = pd.to_numeric(df["low"], errors="coerce").fillna(close) if "low" in df.columns else close
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=1).mean().bfill().replace(0.0, np.nan).fillna(1e-4)
    ta_spread = (close.ewm(span=12, adjust=False).mean() - close.ewm(span=48, adjust=False).mean()) / atr
    ta_sent = np.tanh(ta_spread.values)

    # Align bar timestamps to true UTC epoch to eliminate MT5 broker server timezone offset
    now_utc = time.time()
    if "time" in df.columns:
        bar_times = pd.to_numeric(df["time"], errors="coerce").fillna(0.0).values
        latest_bar_t = float(bar_times[-1]) if len(bar_times) > 0 else now_utc
        utc_bar_epochs = now_utc - np.maximum(0.0, latest_bar_t - bar_times)
    else:
        utc_bar_epochs = np.linspace(now_utc - len(df) * 900.0, now_utc, len(df))

    # 12-hour half-life for news article decay, 48-hour lookback window per bar
    half_life_sec = 12.0 * 3600.0
    decay_k = np.log(2.0) / half_life_sec
    max_age_sec = 48.0 * 3600.0

    ev_times = np.array([e[0] for e in events], dtype=float)
    ev_scores = np.array([e[1] for e in events], dtype=float)
    ev_confs = np.array([max(0.1, e[2]) for e in events], dtype=float)

    n_bars = len(df)
    blended_sent = np.zeros(n_bars, dtype=float)
    latest_db_score = 0.0

    for i in range(n_bars):
        t_bar = float(utc_bar_epochs[i])
        ages = t_bar - ev_times
        mask = (ages >= -300.0) & (ages <= max_age_sec)
        if np.any(mask):
            valid_ages = np.maximum(0.0, ages[mask])
            weights = ev_confs[mask] * np.exp(-decay_k * valid_ages)
            w_sum = float(np.sum(weights))
            db_s = float(np.sum(weights * ev_scores[mask]) / w_sum) if w_sum > 1e-9 else 0.0
            blended_sent[i] = float(np.clip(0.70 * db_s + 0.30 * float(ta_sent[i]), -1.0, 1.0))
            if i == n_bars - 1:
                latest_db_score = db_s
        else:
            blended_sent[i] = float(ta_sent[i])

    df_enriched = df.copy()
    df_enriched["sentiment_score"] = blended_sent
    latest_headline = events[-1][3][:80] if events else ""
    latest_time = datetime.fromtimestamp(float(events[-1][0])).strftime("%Y-%m-%d %H:%M:%S") if events else ""
    avg_conf = float(np.mean(ev_confs)) if len(ev_confs) > 0 else 0.0
    max_conf = float(np.max(ev_confs)) if len(ev_confs) > 0 else 0.0
    return df_enriched, {
        "source": src_name,
        "db_online": True,
        "article_count": len(events),
        "db_score": round(latest_db_score, 3),
        "avg_confidence": round(avg_conf, 3),
        "max_confidence": round(max_conf, 3),
        "latest_headline": latest_headline,
        "latest_time": latest_time,
    }


_htf_cache: Dict[str, tuple[float, Optional[pd.DataFrame]]] = {}
_realized_pnl_cache: Dict[str, tuple[float, float]] = {}
_BOT_MAGICS = set(STRATEGY_MAGIC_MAP.values()) | _LEGACY_BOT_MAGICS | {DEFAULT_MAGIC_NUMBER}


def _fetch_mt5_tf_df_cached(resolved_symbol: str, tf_str: str, bars: int, cache_ttl: float = 60.0) -> Optional[pd.DataFrame]:
    """Fetches MT5 OHLCV bars for a higher timeframe (`H1`, `H4`, `D1`) with a TTL cache."""
    if mt5 is None or not resolved_symbol:
        return None
    key = f"{resolved_symbol}:{tf_str.upper()}:{bars}"
    now = time.monotonic()
    cached = _htf_cache.get(key)
    if cached and (now - cached[0]) < cache_ttl:
        return cached[1]

    df_tf: Optional[pd.DataFrame] = None
    try:
        rates = mt5.copy_rates_from_pos(resolved_symbol, _get_mt5_timeframe_constant(tf_str), 0, bars)
        if rates is not None and len(rates) >= 12:
            df_tf = pd.DataFrame(rates)
            df_tf["datetime"] = pd.to_datetime(df_tf["time"], unit="s", utc=True)
            df_tf.set_index("datetime", inplace=True)
    except Exception:
        df_tf = None

    _htf_cache[key] = (now, df_tf)
    return df_tf


def _ema_trend_bias(df_tf: Optional[pd.DataFrame]) -> str:
    """Returns 'BULL', 'BEAR', or 'NEUTRAL' based on EMA(20) vs EMA(50) slope & separation."""
    if df_tf is None or len(df_tf) < 30:
        return "NEUTRAL"
    close = pd.to_numeric(df_tf["close"], errors="coerce").dropna()
    if len(close) < 30:
        return "NEUTRAL"
    ema_fast = close.ewm(span=20, adjust=False).mean()
    ema_slow = close.ewm(span=50, adjust=False).mean()
    diff_pct = (float(ema_fast.iloc[-1]) - float(ema_slow.iloc[-1])) / max(float(close.iloc[-1]), 1e-6)
    slope = float(ema_fast.iloc[-1]) - float(ema_fast.iloc[-4])
    if diff_pct > 0.0015 and slope > 0:
        return "BULL"
    if diff_pct < -0.0015 and slope < 0:
        return "BEAR"
    return "NEUTRAL"


_vix_regime_cache: tuple[float, Dict[str, Any]] = (0.0, {})
_position_telemetry: Dict[int, Dict[str, Any]] = {}


def _evaluate_vix_regime(cache_ttl: float = 120.0) -> Dict[str, Any]:
    """
    Evaluates America's market volatility condition using MT5 `VIXY`/`VIXM`/`UVIX`
    intraday bars and CBOE `^VIX` (when reachable), cached for 120s.
    Classifies US equity volatility into:
      - RISK_ON_CALM: VIX < 20 and not surging (favorable for Long US Stocks)
      - NEUTRAL: Normal volatility (20 <= VIX <= 24)
      - FEAR_SURGE: VIX > 24 or intraday VIX/VIXY surging >= +4.5% (blocks blind Stock Longs, favors Shorts & Gold Safe-Haven)
      - VIX_CAPITULATION_PEAK: High VIX/VIXY printing an exhaustion rejection bar (prime for Stock Reversion bounce)
    """
    global _vix_regime_cache
    now_mono = time.monotonic()
    if _vix_regime_cache[1] and (now_mono - _vix_regime_cache[0]) < cache_ttl:
        return _vix_regime_cache[1]

    vix_level = 18.0
    vix_change_pct = 0.0
    vix_source = "DEFAULT"
    vix_rejection_peak = False
    vix_above_ema = False

    # 1. Check MT5 VIX ETF (VIXY / UVIX / VIXM) for zero-latency live broker candles
    if mt5 is not None:
        for v_cand in ("VIXY", "VIXM", "UVIX"):
            v_sym = resolve_broker_symbol(v_cand)
            if v_sym:
                try:
                    v_rates = mt5.copy_rates_from_pos(v_sym, mt5.TIMEFRAME_H1, 0, 35)
                    if v_rates is not None and len(v_rates) >= 20:
                        v_df = pd.DataFrame(v_rates)
                        v_close = pd.to_numeric(v_df["close"], errors="coerce")
                        v_open = pd.to_numeric(v_df["open"], errors="coerce")
                        v_high = pd.to_numeric(v_df["high"], errors="coerce")
                        cur_v = float(v_close.iloc[-1])
                        prev_day_v = float(v_close.iloc[-min(len(v_close), 8)])
                        ema20_v = float(v_close.ewm(span=20, adjust=False).mean().iloc[-1])
                        std20_v = float(v_close.rolling(20, min_periods=5).std().iloc[-1] or 0.01)
                        vix_change_pct = ((cur_v - prev_day_v) / max(prev_day_v, 1e-6)) * 100.0
                        vix_above_ema = cur_v > (ema20_v * 1.015)
                        # Capitulation peak: VIXY spiked above upper 1.8-sigma band and current/last bar is rejecting downward
                        upper_v = ema20_v + 1.8 * std20_v
                        if (float(v_high.iloc[-1]) >= upper_v or float(v_high.iloc[-2]) >= upper_v) and cur_v < float(v_open.iloc[-1]):
                            vix_rejection_peak = True
                        vix_source = f"MT5:{v_sym}"
                        break
                except Exception:
                    continue

    # 2. Enrich with CBOE ^VIX level via yfinance if available
    try:
        import yfinance as yf
        v_hist = yf.Ticker("^VIX").history(period="5d", interval="1d")
        if not v_hist.empty and len(v_hist) >= 2:
            vix_level = float(v_hist["Close"].iloc[-1])
            prev_vix = float(v_hist["Close"].iloc[-2])
            yf_chg = ((vix_level - prev_vix) / max(prev_vix, 1e-6)) * 100.0
            if vix_source == "DEFAULT":
                vix_change_pct = yf_chg
                vix_source = "CBOE:^VIX"
            else:
                vix_source = f"{vix_source}+^VIX"
    except Exception:
        pass

    if vix_rejection_peak or (vix_level >= 27.0 and vix_change_pct <= -1.5):
        vix_regime = "VIX_CAPITULATION_PEAK"
        equity_bias = "REVERSAL_BOUNCE"
    elif vix_level >= 24.0 or vix_change_pct >= 4.5 or (vix_above_ema and vix_change_pct >= 2.0):
        vix_regime = "FEAR_SURGE"
        equity_bias = "BEAR"
    elif vix_level < 20.0 and not vix_above_ema and vix_change_pct <= 1.5:
        vix_regime = "RISK_ON_CALM"
        equity_bias = "BULL"
    else:
        vix_regime = "NEUTRAL"
        equity_bias = "NEUTRAL"

    res = {
        "vix_level": round(vix_level, 2),
        "vix_change_pct": round(vix_change_pct, 2),
        "vix_regime": vix_regime,
        "equity_bias": equity_bias,
        "vix_source": vix_source,
    }
    _vix_regime_cache = (now_mono, res)
    return res


def _evaluate_post_entry_flow(
    df: pd.DataFrame,
    open_epoch: int,
    is_buy: bool,
    ticket: int,
    profit_usd: float,
    fav_move: float,
    atr_val: float,
) -> Dict[str, Any]:
    """
    Post-Entry Movement & Directional Volume Analyzer:
    1. Tracks whether the position ever started losing money (`ever_dipped`: floating loss <= -$2.00
       or adverse excursion <= -0.25 * ATR).
    2. Measures post-entry directional volume (`fav_vol_ratio`): compares average volume on candles
       moving in our trade's direction vs. opposing/baseline volume since entry.
    3. Returns:
       - `mode = "RUNNER"` when entry timing is clean (`not ever_dipped`) and volume is expanding in our direction (`fav_vol_ratio >= 1.05`).
       - `mode = "RECOVERY_LOCK_85"` when the position dipped into loss first (`ever_dipped`) or directional volume is weak (`< 0.95`),
         so the next time it has profit we immediately lock 85%!
    """
    t_state = _position_telemetry.setdefault(
        int(ticket),
        {
            "min_profit_usd": profit_usd,
            "max_profit_usd": profit_usd,
            "min_fav_move": fav_move,
            "max_fav_move": fav_move,
            "ever_dipped": False,
        },
    )
    t_state["min_profit_usd"] = min(float(t_state["min_profit_usd"]), profit_usd)
    t_state["max_profit_usd"] = max(float(t_state["max_profit_usd"]), profit_usd)
    t_state["min_fav_move"] = min(float(t_state["min_fav_move"]), fav_move)
    t_state["max_fav_move"] = max(float(t_state["max_fav_move"]), fav_move)

    if profit_usd <= -2.00 or fav_move <= (-0.25 * atr_val):
        t_state["ever_dipped"] = True

    ever_dipped = bool(t_state["ever_dipped"])

    # Compute directional volume support on recent bars since entry
    fav_vol_ratio = 1.0
    try:
        vol_col = "volume" if "volume" in df.columns else ("tick_volume" if "tick_volume" in df.columns else None)
        if vol_col and len(df) >= 3:
            vols = pd.to_numeric(df[vol_col], errors="coerce").fillna(0.0)
            closes = pd.to_numeric(df["close"], errors="coerce").fillna(0.0)
            opens = pd.to_numeric(df["open"], errors="coerce").fillna(closes)

            if "time" in df.columns and open_epoch and open_epoch > 0:
                post_mask = pd.to_numeric(df["time"], errors="coerce").fillna(0) >= int(open_epoch)
                sub_idx = df.index[post_mask]
                if len(sub_idx) < 1:
                    sub_idx = df.index[-min(3, len(df)):]
            else:
                sub_idx = df.index[-min(3, len(df)):]

            pre_count = max(1, len(df) - len(sub_idx))
            base_vol = float(vols.iloc[max(0, pre_count - 20):pre_count].mean()) if pre_count > 0 else float(vols.mean())
            if base_vol <= 0:
                base_vol = max(float(vols.mean()), 1.0)

            fav_vols = []
            opp_vols = []
            for idx_k in sub_idx:
                c_k = float(closes.loc[idx_k])
                o_k = float(opens.loc[idx_k])
                v_k = float(vols.loc[idx_k])
                if (is_buy and c_k >= o_k) or ((not is_buy) and c_k <= o_k):
                    fav_vols.append(v_k)
                else:
                    opp_vols.append(v_k)

            avg_fav = float(np.mean(fav_vols)) if fav_vols else (0.75 * base_vol)
            avg_ref = float(np.mean(opp_vols)) if opp_vols else max(base_vol, 1e-6)
            fav_vol_ratio = avg_fav / max(avg_ref, base_vol * 0.85, 1e-6)
    except Exception:
        fav_vol_ratio = 1.0

    if not ever_dipped and fav_vol_ratio >= 1.05:
        mode = "RUNNER"
    else:
        mode = "RECOVERY_LOCK_85"

    return {
        "mode": mode,
        "ever_dipped": ever_dipped,
        "min_profit_usd": round(float(t_state["min_profit_usd"]), 2),
        "max_profit_usd": round(float(t_state["max_profit_usd"]), 2),
        "fav_vol_ratio": round(float(fav_vol_ratio), 2),
    }


def _evaluate_news_regime(symbol_raw: str) -> Dict[str, Any]:
    """Summarizes recent DB DeepSeek news sentiment into directional bias and shock state."""
    db_state = _get_db_sentiment_events(symbol_raw)
    events = db_state.get("events") or []
    is_online = bool(db_state.get("online"))
    if not is_online or not events:
        return {
            "online": is_online,
            "news_score": 0.0,
            "news_bias": "NEUTRAL",
            "recent_6h_count": 0,
            "recent_12h_count": 0,
            "news_shock": False,
        }

    now_utc = time.time()
    half_life_sec = 8.0 * 3600.0
    decay_k = np.log(2.0) / half_life_sec
    w_sum = 0.0
    weighted_score = 0.0
    recent_6h = 0
    recent_12h = 0

    for ev_t, ev_s, ev_c, _ in events:
        age = max(0.0, now_utc - float(ev_t))
        if age <= 6.0 * 3600.0:
            recent_6h += 1
        if age <= 12.0 * 3600.0:
            recent_12h += 1
        if age <= 24.0 * 3600.0:
            w = max(0.1, float(ev_c)) * float(np.exp(-decay_k * age))
            w_sum += w
            weighted_score += w * float(ev_s)

    score = float(weighted_score / w_sum) if w_sum > 1e-9 else 0.0
    news_bias = "BULL" if score >= 0.35 else ("BEAR" if score <= -0.35 else "NEUTRAL")
    news_shock = recent_6h >= 3 and abs(score) >= 0.65
    return {
        "online": True,
        "news_score": round(score, 3),
        "news_bias": news_bias,
        "recent_6h_count": recent_6h,
        "recent_12h_count": recent_12h,
        "news_shock": news_shock,
    }


def _compute_composite_regime(
    resolved_symbol: str,
    symbol_raw: str,
    h1_df: Optional[pd.DataFrame],
    cfg: Dict[str, Any],
    poll_status: str,
    vol_regime_1h_1d: str,
    horizon_score: int,
    bear_cascade: bool,
    bull_cascade: bool,
    vol_pct_1y: float = 0.5,
    ker: float = 0.35,
    market_state: str = "CALM_RANGE",
) -> Dict[str, Any]:
    """Combines V2 Yang-Zhang 1Y Vol Percentile + KER + H1/H4/D1 trend + DB news + VIX into a unified regime."""
    h4_df = _fetch_mt5_tf_df_cached(resolved_symbol, "H4", 60, cache_ttl=60.0)
    d1_df = _fetch_mt5_tf_df_cached(resolved_symbol, "D1", 60, cache_ttl=120.0)

    h1_bias = "BEAR" if (bear_cascade or horizon_score <= -2) else ("BULL" if (bull_cascade or horizon_score >= 2) else _ema_trend_bias(h1_df))
    h4_bias = _ema_trend_bias(h4_df)
    d1_bias = _ema_trend_bias(d1_df)

    score_map = {"BULL": 1, "NEUTRAL": 0, "BEAR": -1}
    htf_score = score_map[h1_bias] + score_map[h4_bias] + score_map[d1_bias]
    htf_bias = "BULL" if htf_score >= 2 else ("BEAR" if htf_score <= -2 else "NEUTRAL")

    news_info = _evaluate_news_regime(symbol_raw) if cfg.get("enable_news_regime", True) else {
        "online": False, "news_score": 0.0, "news_bias": "NEUTRAL", "recent_6h_count": 0, "news_shock": False
    }
    vix_info = _evaluate_vix_regime()
    is_us_equity = not (_is_commodity_symbol(symbol_raw) or _is_crypto_symbol(symbol_raw) or _is_forex_symbol(symbol_raw))

    # V2 KER-aware split: separate clean 1-way shock/cascade from violent 2-way chop
    if news_info["news_shock"] or (vol_regime_1h_1d == "EXTREME" and ker >= 0.25):
        regime_mode = "NEWS_SHOCK"
    elif (vol_regime_1h_1d == "EXTREME" and ker < 0.25) or (market_state == "HIGH_VOL_CHOP" and vol_pct_1y >= 0.85):
        regime_mode = "HIGH_VOL_CHOP"
    elif is_us_equity and vix_info["vix_regime"] == "FEAR_SURGE" and htf_bias != "BULL":
        regime_mode = "BEAR"
    elif htf_bias == "BULL" or (htf_bias == "NEUTRAL" and news_info["news_bias"] == "BULL" and abs(news_info["news_score"]) >= 0.50):
        regime_mode = "BULL"
    elif htf_bias == "BEAR" or (htf_bias == "NEUTRAL" and news_info["news_bias"] == "BEAR" and abs(news_info["news_score"]) >= 0.50):
        regime_mode = "BEAR"
    else:
        regime_mode = "NEUTRAL"

    return {
        "regime_mode": regime_mode,
        "market_state": market_state,
        "htf_bias": htf_bias,
        "h1_bias": h1_bias,
        "h4_bias": h4_bias,
        "d1_bias": d1_bias,
        "vol_regime_1h_1d": vol_regime_1h_1d,
        "vol_pct_1y": round(float(vol_pct_1y) * 100.0, 1),
        "ker": round(float(ker), 3),
        "poll_status": poll_status,
        "news_score": news_info["news_score"],
        "news_bias": news_info["news_bias"],
        "news_shock": news_info["news_shock"],
        "recent_6h_articles": news_info["recent_6h_count"],
        "recent_12h_articles": news_info.get("recent_12h_count", news_info["recent_6h_count"]),
        "vix_level": vix_info["vix_level"],
        "vix_change_pct": vix_info["vix_change_pct"],
        "vix_regime": vix_info["vix_regime"],
        "vix_equity_bias": vix_info["equity_bias"],
        "vix_source": vix_info["vix_source"],
        "is_us_equity": is_us_equity,
        "updated_at": datetime.now().strftime("%H:%M:%S"),
    }


def _check_regime_routing_gate(strategy_id: str, action: str, regime_state: Dict[str, Any], cfg: Dict[str, Any]) -> Optional[str]:
    """Routes mean-reversion vs directional entries based on V2 YZ/1Y-Pct/KER + HTF + News + VIX composite regime."""
    if not cfg.get("enable_regime_routing", True) or not regime_state:
        return None
    mode = regime_state.get("regime_mode", "NEUTRAL")
    is_mean_reversion = strategy_id in (
        "ou_mean_reversion",
        "rsi_trend_news",
        "volume_exhaustion_reversal",
        "climax_m5_snapback",
        # Legacy aliases retained for backward-compatible unit tests
        "gold_math_scalper",
        "gold_bb_scalper",
        "mean_reversion",
        "rsi_mean_reversion",
        "bollinger_squeeze",
    )
    is_trend_following = strategy_id in (
        "war_rig",
        "news_sentiment_momentum",
        # Legacy aliases
        "gold_news_sentiment",
        "stock_news_sentiment",
        "ema_trend_cross",
    )
    news_score = float(regime_state.get("news_score") or 0.0)
    vix_regime = str(regime_state.get("vix_regime") or "NEUTRAL")
    vix_lvl = float(regime_state.get("vix_level") or 18.0)
    vix_chg = float(regime_state.get("vix_change_pct") or 0.0)
    is_us_equity = bool(regime_state.get("is_us_equity", False))
    vol_pct_1y = float(regime_state.get("vol_pct_1y") or 50.0)
    ker = float(regime_state.get("ker") or 0.35)

    # VIX Guard for US Equities/Indices: block trend-following LONGs when VIX is surging in fear
    if is_us_equity and is_trend_following and action == "OPEN_LONG" and vix_regime == "FEAR_SURGE" and news_score < 0.60:
        return f"US Equity Trend LONG blocked by VIX FEAR_SURGE (VIX={vix_lvl:.1f}, chg={vix_chg:+.1f}%, news={news_score:+.2f})"

    is_volume_climax = strategy_id in ("volume_exhaustion_reversal", "climax_m5_snapback")
    is_m5_snapback = strategy_id == "climax_m5_snapback"
    news_shock_flag = bool(regime_state.get("news_shock", False))
    h4_bias = str(regime_state.get("h4_bias") or "NEUTRAL").upper()
    d1_bias = str(regime_state.get("d1_bias") or "NEUTRAL").upper()

    # M5 Top-of-Hour Snapback holds max 30m fading an H1 climax; only block on real DB breaking news shocks
    if is_m5_snapback:
        if news_shock_flag:
            return f"M5 Snapback paused on real DB NEWS_SHOCK (news={news_score:+.2f})"
        return None

    # V2 High-Vol Chop Guard: violent 2-way whipsaw blocks breakout chasing and pauses fragile scalps
    if mode == "HIGH_VOL_CHOP":
        if is_trend_following:
            return f"Trend/Breakout blocked in HIGH_VOL_CHOP whipsaw (1Y Vol={vol_pct_1y:.0f}%, KER={ker:.2f} < 0.25)"
        if is_mean_reversion and vix_regime != "VIX_CAPITULATION_PEAK":
            if not (is_volume_climax and (not news_shock_flag) and vol_pct_1y < 95.0):
                return f"Mean-reversion paused in extreme HIGH_VOL_CHOP (1Y Vol={vol_pct_1y:.0f}%, KER={ker:.2f})"

    if mode == "NEWS_SHOCK" and is_mean_reversion and vix_regime != "VIX_CAPITULATION_PEAK":
        # Volume climax fades are allowed on isolated non-news vol spikes (low KER), but ALWAYS blocked on real news shocks or high-KER breakouts
        if not (is_volume_climax and (not news_shock_flag) and ker < 0.40):
            return f"Mean-reversion paused in NEWS_SHOCK/EXTREME vol ({regime_state.get('vol_regime_1h_1d')}, 1Y={vol_pct_1y:.0f}%, KER={ker:.2f}, news={news_score:+.2f})"
    if mode == "BULL" and action == "OPEN_SHORT":
        # Allow H1 volume climax fades unless higher timeframes (H4+D1) confirm a strong efficient bull trend
        if not (is_volume_climax and not (h4_bias == "BULL" and d1_bias == "BULL" and ker >= 0.45)):
            return f"Counter-trend SHORT blocked in BULL regime (H1={regime_state.get('h1_bias')}, H4={h4_bias}, D1={d1_bias}, news={news_score:+.2f})"
    if mode == "BEAR" and action == "OPEN_LONG" and not (is_mean_reversion and vix_regime == "VIX_CAPITULATION_PEAK"):
        if not (is_volume_climax and not (h4_bias == "BEAR" and d1_bias == "BEAR" and ker >= 0.45)):
            return f"Counter-trend LONG blocked in BEAR regime (H1={regime_state.get('h1_bias')}, H4={h4_bias}, D1={d1_bias}, news={news_score:+.2f})"
    return None


def _check_news_session_gate(
    strategy_id: str,
    symbol_raw: str,
    action: str,
    regime_state: Dict[str, Any],
    cfg: Dict[str, Any],
    now_utc: Optional[datetime] = None,
) -> Optional[str]:
    """
    News-Aware Directional Session Filter:
    - Gold (XAUUSD):
        * London (07-12 UTC) & NY Open (13-17 UTC): peak liquidity -> normal entries allowed.
        * Asia (00-06 UTC) & NY Late (18-23 UTC): thin liquidity -> ONLY allow entries when fresh
          news (last 6h, |news_score| >= 0.30) clearly indicates the SAME direction as the trade.
          Blocks blind technical scalps & news-opposing trades in thin sessions.
    - US Stocks:
        * Regular US cash window: 14:15 - 19:30 UTC (10:15 AM - 3:30 PM ET) for intraday/reversion
          strategies (prevents opening-bell whipsaw & late-session overnight gap traps),
          and up to 19:45 UTC (3:45 PM ET) for D1 swing strategies (`war_rig`, `news_sentiment_momentum`).
    """
    if not cfg.get("enable_news_session_filter", True):
        return None

    from datetime import timezone as _tz
    dt_utc = now_utc or datetime.now(_tz.utc)
    hour_utc = dt_utc.hour
    hm_utc = hour_utc * 60 + dt_utc.minute

    if _is_crypto_symbol(symbol_raw):
        # 24/7 Native Crypto (BTCUSD, ETHUSD, SOLUSD) — no stock-hours or weekend block
        return None

    if _is_index_future_symbol(symbol_raw):
        # Global Index Futures (USTEC, US500, DE40): active London + NY liquidity (07:00 - 20:59 UTC Mon-Fri)
        if dt_utc.weekday() >= 5 or hour_utc < 7 or hour_utc > 20:
            return f"Index Future session guard: {dt_utc.strftime('%H:%M UTC')} outside 07:00-20:59 UTC Mon-Fri"
        return None

    if _is_commodity_symbol(symbol_raw):
        # Peak Metals/Commodities liquidity: London + NY Open (07:00 - 17:59 UTC)
        if 7 <= hour_utc <= 17:
            return None
        # NY Late transition (18:00 - 20:59 UTC): allow calm/normal-vol entries freely
        vol_reg = str(regime_state.get("vol_regime_1h_1d") or "NORMAL").upper()
        if 18 <= hour_utc <= 20 and vol_reg in ("NORMAL", "SQUEEZE"):
            return None
        # H1 Volume Climax + OU reversals and M5 Top-of-Hour Snapbacks on commodities are triggered by genuine climax spikes
        if strategy_id in ("volume_exhaustion_reversal", "climax_m5_snapback") and dt_utc.weekday() < 5:
            return None
        session_name = "Asia(00-06 UTC)" if hour_utc < 7 else "NY_Late(18-23 UTC)"
        news_score = float(regime_state.get("news_score") or 0.0)
        recent_12h = int(regime_state.get("recent_12h_articles") or regime_state.get("recent_6h_articles") or 0)
        if recent_12h < 1 or abs(news_score) < 0.25:
            return (
                f"Off-peak Commodity {session_name} paused: no directional news catalyst in 12h "
                f"(12h_news={recent_12h}, score={news_score:+.2f})"
            )
        if action == "OPEN_LONG" and news_score < 0.25:
            return (
                f"Off-peak Commodity {session_name} LONG blocked: news indicates BEARISH/NEUTRAL "
                f"(score={news_score:+.2f}, 12h_news={recent_12h})"
            )
        if action == "OPEN_SHORT" and news_score > -0.25:
            return (
                f"Off-peak Commodity {session_name} SHORT blocked: news indicates BULLISH/NEUTRAL "
                f"(score={news_score:+.2f}, 12h_news={recent_12h})"
            )
        return None

    # US Stocks: avoid opening emotion (before 14:15 UTC) and late-day overnight trap (after 19:30/19:45 UTC)
    is_swing = strategy_id in ("war_rig", "news_sentiment_momentum")
    close_cutoff = (19 * 60 + 45) if is_swing else (19 * 60 + 30)
    open_start = 14 * 60 + 15
    if dt_utc.weekday() >= 5 or hm_utc < open_start or hm_utc > close_cutoff:
        return (
            f"US Stock session guard: {dt_utc.strftime('%H:%M UTC')} outside safe cash window "
            f"(14:15-{close_cutoff // 60:02d}:{close_cutoff % 60:02d} UTC)"
        )
    return None


def _check_sector_rotation_gate(
    strategy_id: str,
    symbol_raw: str,
    action: str,
    sector_rotation: Dict[str, Any],
    regime_state: Dict[str, Any],
    cfg: Dict[str, Any],
    war_rig_conviction: float = 0.0,
) -> Optional[str]:
    """
    Institutional Sector Rotation Gate (Growth/Tech vs Defensive Rotation):
    - When institutions rotate OUT of Tech/Growth into Defensives (`ROTATION_TO_DEFENSIVE`),
      blocks new LONGs on outflowing Tech/Growth stocks (unless extreme stock-specific catalyst
      news >= 0.65 or War Rig >= 0.85) and blocks counter-trend SHORTs on Defensive leaders.
    - When `ROTATION_TO_GROWTH`, blocks counter-trend SHORTs on leading Tech/Growth stocks.
    - Also enforces per-sector phase hygiene (blocks blind LONGs in DISTRIBUTION/OUTFLOW,
      blocks blind SHORTs in STEALTH_ACCUMULATION/MARKUP).
    """
    if not cfg.get("enable_sector_rotation_filter", True) or _is_high_vol_trading_symbol(symbol_raw):
        return None
    if not sector_rotation:
        return None

    ticker_sec = classify_ticker_sector_fast(symbol_raw)
    if not ticker_sec:
        return None

    rot_regime = str(sector_rotation.get("rotation_regime", "BALANCED")).upper()
    avoid_long_sectors = set(sector_rotation.get("avoid_long_sectors") or [])
    news_score = float(regime_state.get("news_score") or 0.0)
    defensive_sectors = {"CONSUMER_DEFENSIVE", "UTILITIES", "HEALTHCARE"}
    growth_sectors = {"TECHNOLOGY", "CONSUMER_CYCLICAL", "COMMUNICATION_SERVICES"}

    # Check specific sector ETF phase from the rotation snapshot
    etf_map = {
        "TECHNOLOGY": "XLK", "ENERGY": "XLE", "FINANCIAL_SERVICES": "XLF",
        "HEALTHCARE": "XLV", "INDUSTRIALS": "XLI", "UTILITIES": "XLU",
        "CONSUMER_DEFENSIVE": "XLP", "CONSUMER_CYCLICAL": "XLY",
        "COMMUNICATION_SERVICES": "XLC", "BASIC_MATERIALS": "XLB", "REAL_ESTATE": "XLRE",
    }
    sec_etf = etf_map.get(ticker_sec)
    sec_meta = (sector_rotation.get("sectors_by_etf") or {}).get(sec_etf, {}) if sec_etf else {}
    sec_phase = str(sec_meta.get("phase") or "CONSOLIDATION").upper()
    sec_rs = float(sec_meta.get("rs_5d") or 0.0)

    if rot_regime == "ROTATION_TO_DEFENSIVE":
        if action == "OPEN_LONG" and ticker_sec in avoid_long_sectors:
            if news_score < 0.65 and war_rig_conviction < 0.85:
                return (
                    f"Sector Rotation Guard: {symbol_raw} ({ticker_sec}, {sec_rs:+.1f}% RS) LONG blocked "
                    f"during ROTATION_TO_DEFENSIVE (capital flowing to Staples/Utilities/Healthcare)"
                )
        if action == "OPEN_SHORT" and ticker_sec in defensive_sectors and sec_rs >= 0.0:
            return (
                f"Sector Rotation Guard: {symbol_raw} ({ticker_sec}, {sec_rs:+.1f}% RS) SHORT blocked "
                f"during ROTATION_TO_DEFENSIVE inflow"
            )
    elif rot_regime == "ROTATION_TO_GROWTH":
        if action == "OPEN_SHORT" and ticker_sec in growth_sectors and sec_rs >= 0.0:
            return (
                f"Sector Rotation Guard: {symbol_raw} ({ticker_sec}, {sec_rs:+.1f}% RS) SHORT blocked "
                f"during ROTATION_TO_GROWTH risk-on leadership"
            )

    # Individual sector lifecycle phase protection
    if action == "OPEN_LONG" and sec_phase in ("DISTRIBUTION", "OUTFLOW") and sec_rs <= -1.0:
        if news_score < 0.60 and war_rig_conviction < 0.80:
            return f"Sector Headwind: {symbol_raw} parent sector {ticker_sec} in {sec_phase} ({sec_rs:+.1f}% RS)"
    if action == "OPEN_SHORT" and sec_phase in ("STEALTH_ACCUMULATION", "MARKUP") and sec_rs >= 1.0:
        if news_score > -0.60:
            return f"Sector Tailwind: {symbol_raw} SHORT blocked while {ticker_sec} is in {sec_phase} ({sec_rs:+.1f}% RS)"
    return None


def _check_fundamental_quality_gate(
    strategy_id: str,
    symbol_raw: str,
    action: str,
    cfg: Dict[str, Any],
    fund_quality_override: Optional[Dict[str, Any]] = None,
) -> tuple[Optional[str], Optional[Dict[str, Any]]]:
    """
    Book 2 (Company Assets) Financial-Sheet & Cash-Flow Fundamental Quality Gate.
    Ensures equity swing strategies (`war_rig`, `news_sentiment_momentum`) do not buy
    cash-burning/distressed companies or short undervalued fortress-balance-sheet compounders.
    Bypassed automatically for Book 1 high-vol commodities/crypto/futures/ETFs.
    """
    if not cfg.get("enable_fundamental_gate", True):
        return None, None
    if _is_high_vol_trading_symbol(symbol_raw):
        return None, None
    if strategy_id not in ("war_rig", "news_sentiment_momentum"):
        return None, None

    try:
        if fund_quality_override is not None:
            fq = fund_quality_override
        else:
            from backend.app.analytics.financial_skills import evaluate_fundamental_quality
            fq = evaluate_fundamental_quality(symbol_raw)
    except Exception:
        return None, None

    if not fq or not fq.get("data_available") or fq.get("is_etf"):
        return None, fq

    if action == "OPEN_LONG" and not fq.get("long_allowed", True):
        return (
            f"Fundamental Quality Gate blocked LONG on {symbol_raw}: {fq.get('summary')}",
            fq,
        )
    if action == "OPEN_SHORT" and not fq.get("short_allowed", True):
        return (
            f"Fundamental Quality Gate blocked SHORT on {symbol_raw}: {fq.get('summary')}",
            fq,
        )
    return None, fq


def _compute_dynamic_risk_multiplier(
    strategy_id: str,
    action: str,
    regime_state: Optional[Dict[str, Any]] = None,
    conviction: float = 0.0,
    cfg: Optional[Dict[str, Any]] = None,
) -> tuple[float, str]:
    """
    Strategy-aware Dynamic Sizing Multiplier for `ou_mean_reversion` (Book 1) and `war_rig` (Book 2).
    Uses already-computed V2 composite regime (YZ 1Y vol percentile, KER, VIX, DeepSeek news sentiment)
    and War Rig conviction to scale dollar risk smoothly without extra I/O or ML overhead.
    """
    if cfg is not None and not cfg.get("enable_dynamic_sizing", True):
        return 1.0, "disabled"
    if strategy_id not in ("ou_mean_reversion", "war_rig") or not regime_state:
        return 1.0, "static"

    vol_pct_1y = float(regime_state.get("vol_pct_1y") or 50.0)
    ker = float(regime_state.get("ker") or 0.35)
    regime_mode = str(regime_state.get("regime_mode") or "NEUTRAL").upper()
    vix_regime = str(regime_state.get("vix_regime") or "NEUTRAL").upper()
    news_score = float(regime_state.get("news_score") or 0.0)
    news_shock = bool(regime_state.get("news_shock", False))
    aligned_news = news_score if action == "OPEN_LONG" else -news_score

    mult = 1.0
    tags: List[str] = []

    if strategy_id == "ou_mean_reversion":
        # Mean-reversion thrives in calm/choppy ranges and bleeds in vol shocks or strong trends
        if vol_pct_1y >= 90.0 or regime_mode in ("NEWS_SHOCK", "HIGH_VOL_CHOP"):
            mult *= 0.40
            tags.append(f"vol_ext({vol_pct_1y:.0f}%)")
        elif vol_pct_1y >= 75.0:
            mult *= 0.65
            tags.append(f"vol_hi({vol_pct_1y:.0f}%)")
        elif 20.0 <= vol_pct_1y <= 65.0 and ker < 0.25:
            mult *= 1.15
            tags.append("calm_range")

        if ker >= 0.45:
            mult *= 0.60
            tags.append(f"trend_ker({ker:.2f})")
        elif ker >= 0.35:
            mult *= 0.80
            tags.append(f"drift_ker({ker:.2f})")

        if news_shock:
            mult *= 0.50
            tags.append("news_shock")
        elif aligned_news <= -0.15:
            mult *= 0.65
            tags.append(f"news_opp({news_score:+.2f})")
        elif aligned_news >= 0.25:
            mult *= 1.10
            tags.append(f"news_align({news_score:+.2f})")

        mult = float(np.clip(mult, 0.25, 1.25))

    elif strategy_id == "war_rig":
        # Directional D1 swing scales with conviction, clean trend, calm VIX, and aligned sentiment
        if conviction >= 0.90:
            mult *= 1.25
            tags.append(f"conv_hi({conviction:.2f})")
        elif conviction >= 0.84:
            mult *= 1.10
            tags.append(f"conv_good({conviction:.2f})")
        elif 0.0 < conviction < 0.81:
            mult *= 0.80
            tags.append(f"conv_base({conviction:.2f})")

        if ker >= 0.40:
            mult *= 1.10
            tags.append(f"trend_ker({ker:.2f})")
        elif ker < 0.20:
            mult *= 0.80
            tags.append(f"chop_ker({ker:.2f})")

        if vix_regime in ("FEAR_SURGE", "ELEVATED") or vol_pct_1y >= 80.0:
            mult *= 0.65
            tags.append(f"vix_vol({vix_regime}/{vol_pct_1y:.0f}%)")
        elif vol_pct_1y >= 70.0:
            mult *= 0.85
            tags.append(f"vol_elev({vol_pct_1y:.0f}%)")

        if aligned_news >= 0.30:
            mult *= 1.10
            tags.append(f"news_align({news_score:+.2f})")
        elif aligned_news <= -0.15:
            mult *= 0.70
            tags.append(f"news_opp({news_score:+.2f})")

        mult = float(np.clip(mult, 0.35, 1.35))

    return round(mult, 2), (",".join(tags) if tags else "neutral")


def _compute_vol_targeted_lot_size(
    resolved_symbol: str,
    current_price: float,
    sl_pct: float,
    base_lot: float,
    cfg: Dict[str, Any],
    slot: Optional[Dict[str, Any]] = None,
    sym_info_override: Optional[Dict[str, Any]] = None,
    risk_multiplier: float = 1.0,
    allow_skip_below_min: bool = False,
) -> float:
    """
    Volatility-Targeted Dynamic Position Sizing across Books 1 & 2.
    Normalizes dollar risk per trade at the Stop Loss distance using broker contract/tick specs,
    and scales `risk_per_trade_usd` by `risk_multiplier` (strategy-aware regime + sentiment scalar).
    Falls back safely to `base_lot` when disabled or when broker metadata is unavailable.
    When `allow_skip_below_min=True` and `risk_multiplier < 1.0`, returns 0.0 if scaled risk
    falls below half of the broker's minimum lot risk (preventing silent over-risking at `vol_min`).
    """
    if not cfg.get("enable_vol_targeted_sizing", True):
        return float(base_lot)
    if current_price <= 0.0 or sl_pct <= 0.0:
        return float(base_lot)

    base_risk_usd = float((slot or {}).get("risk_per_trade_usd", cfg.get("risk_per_trade_usd", 15.0)))
    risk_usd = base_risk_usd * max(0.0, float(risk_multiplier))
    max_lot = float((slot or {}).get("max_lot_per_trade", cfg.get("max_lot_per_trade", 0.05)))
    if risk_usd <= 0.0:
        return 0.0 if (allow_skip_below_min and risk_multiplier <= 0.0) else float(base_lot)

    if sym_info_override is not None:
        tick_size = float(sym_info_override.get("trade_tick_size") or 0.0)
        tick_value = float(sym_info_override.get("trade_tick_value") or 0.0)
        contract_size = float(sym_info_override.get("trade_contract_size") or 0.0)
        vol_min = float(sym_info_override.get("volume_min") or 0.01)
        vol_max = float(sym_info_override.get("volume_max") or max_lot)
        vol_step = float(sym_info_override.get("volume_step") or 0.01)
    elif mt5 is not None:
        s_info = mt5.symbol_info(resolved_symbol)
        if s_info is None:
            return float(base_lot)
        tick_size = float(getattr(s_info, "trade_tick_size", 0.0) or 0.0)
        tick_value = float(getattr(s_info, "trade_tick_value", 0.0) or 0.0)
        contract_size = float(getattr(s_info, "trade_contract_size", 0.0) or 0.0)
        vol_min = float(getattr(s_info, "volume_min", 0.01) or 0.01)
        vol_max = float(getattr(s_info, "volume_max", max_lot) or max_lot)
        vol_step = float(getattr(s_info, "volume_step", 0.01) or 0.01)
    else:
        return float(base_lot)

    sl_price_dist = current_price * (sl_pct / 100.0)
    if tick_size > 0.0 and tick_value > 0.0:
        loss_per_lot = (sl_price_dist / tick_size) * tick_value
    elif contract_size > 0.0:
        loss_per_lot = sl_price_dist * contract_size
    else:
        return float(base_lot)

    if loss_per_lot <= 1e-9 or not np.isfinite(loss_per_lot):
        return float(base_lot)

    raw_lots = risk_usd / loss_per_lot
    if allow_skip_below_min and float(risk_multiplier) < 1.0 and raw_lots < (0.5 * vol_min):
        return 0.0
    step = max(vol_step, 1e-6)
    floored = np.floor((raw_lots + 1e-12) / step) * step
    if vol_min >= 1.0 and contract_size <= 1.0:
        # Share-denominated stock/ETF feed (1.0 lot = 1 share): cap by share count & notional safety budget
        max_shares = float((slot or {}).get("max_shares_per_trade", cfg.get("max_shares_per_trade", 50.0)))
        max_notional = float((slot or {}).get("max_notional_per_trade_usd", cfg.get("max_notional_per_trade_usd", 2500.0)))
        notional_cap = np.floor(max_notional / max(current_price, 1e-6))
        upper_cap = max(vol_min, min(max_shares, notional_cap, vol_max if vol_max > 0 else max_shares))
    else:
        upper_cap = max(vol_min, min(max_lot, vol_max) if vol_max > 0 else max_lot)
    sized = float(np.clip(floored, vol_min, upper_cap))
    return round(sized, 4)


def _evaluate_war_rig_live_signal(symbol_raw: str, min_conviction: float = 0.75, cache_ttl: float = 300.0) -> Optional[Dict[str, Any]]:
    """
    Evaluates a US Stock through the War Rig 3-Cylinder Convergence Engine for live MT5 trading.
    Checks fresh PENDING/APPROVED DB signals first, then runs live `WarRigEngine.evaluate_war_rig_candidate`.
    Cached per ticker for 5 minutes so the 3s live tick loop stays lightweight.
    """
    clean_sym = str(symbol_raw or "").strip().upper().replace(".US", "").replace("#", "")
    if not clean_sym or _is_gold_symbol(clean_sym) or _is_forex_or_crypto_symbol(clean_sym):
        return None

    now_mono = time.monotonic()
    cached = _war_rig_eval_cache.get(clean_sym)
    if cached is not None and (now_mono - cached[0]) < cache_ttl:
        return cached[1]

    result: Optional[Dict[str, Any]] = None
    try:
        from backend.app.database import get_db_connection
        from backend.app.config import get_settings
        from backend.app.analytics.war_rig_engine import WarRigEngine

        cfg_settings = get_settings()
        conn = get_db_connection()
        try:
            cur = conn.cursor()
            cur.execute(
                f"""
                SELECT id, trigger_price, target_price, stop_loss, conviction_score, reason
                FROM {cfg_settings.mimir_schema}.mimir_trade_signals
                WHERE ticker = %s
                  AND catalyst_type = 'WAR_RIG_CONVERGENCE'
                  AND signal_type = 'BUY'
                  AND status IN ('PENDING', 'APPROVED')
                  AND conviction_score >= %s
                  AND created_at >= NOW() - INTERVAL '24 hours'
                ORDER BY conviction_score DESC, created_at DESC
                LIMIT 1
                """,
                (clean_sym, float(min_conviction)),
            )
            row = cur.fetchone()
            cur.close()
            if row:
                sig_id, trig_p, tgt_p, sl_p, conv_s, rsn = row
                result = {
                    "source": "DB_WAR_RIG_SIGNAL",
                    "signal_id": sig_id,
                    "ticker": clean_sym,
                    "signal": 1,
                    "conviction_score": float(conv_s or min_conviction),
                    "trigger_price": float(trig_p or 0.0),
                    "target_price": float(tgt_p or 0.0),
                    "stop_loss": float(sl_p or 0.0),
                    "reason": str(rsn or "WAR_RIG_CONVERGENCE"),
                }
            else:
                engine = WarRigEngine(conn=conn)
                sig_dict = engine.evaluate_war_rig_candidate(clean_sym, conn=conn)
                if sig_dict and float(sig_dict.get("conviction_score", 0.0)) >= float(min_conviction):
                    result = {
                        "source": "LIVE_WAR_RIG_SCAN",
                        "signal_id": None,
                        "ticker": clean_sym,
                        "signal": 1,
                        "conviction_score": float(sig_dict["conviction_score"]),
                        "trigger_price": float(sig_dict["trigger_price"]),
                        "target_price": float(sig_dict["target_price"]),
                        "stop_loss": float(sig_dict["stop_loss"]),
                        "reason": str(sig_dict.get("reason", "WAR_RIG_CONVERGENCE")),
                    }
        finally:
            conn.close()
    except Exception as exc:
        logger.debug(f"[WAR_RIG_LIVE] Evaluation skipped for {clean_sym}: {exc}")
        result = None

    _war_rig_eval_cache[clean_sym] = (now_mono, result)
    return result


_top_movers_cache: tuple[float, List[str]] = (0.0, [])


def _get_cached_top_movers(limit: int = 10, ttl_sec: float = 300.0) -> List[str]:
    """Fetches top Pepperstone-matched MT5 movers with a 5-minute TTL cache."""
    global _top_movers_cache
    now_mono = time.monotonic()
    if _top_movers_cache[1] and (now_mono - _top_movers_cache[0]) < ttl_sec:
        return _top_movers_cache[1][:limit]
    try:
        from backend.app.analytics.pepperstone_scanner import scan_and_rank_multi_asset_movers
        res = scan_and_rank_multi_asset_movers(
            timeframe="M15",
            bars=96,
            max_positions=max(10, limit),
        )
        ranked = res.get("top_movers") or []
        syms: List[str] = []
        for item in ranked:
            sym = item.get("paper_mt5_symbol") or item.get("mt5_symbol") or item.get("clean_ticker") or item.get("symbol")
            if sym and str(sym) not in syms:
                syms.append(str(sym))
        if syms:
            _top_movers_cache = (now_mono, syms)
            return syms[:limit]
    except Exception:
        pass
    return _top_movers_cache[1][:limit]


def _get_realized_bot_pnl(days: int = 30, cache_ttl: float = 60.0) -> float:
    """Sums closed bot deal net PnL (profit + commission + swap) over the last `days` days."""
    if mt5 is None:
        return 0.0
    cache_key = f"days:{days}"
    now_mono = time.monotonic()
    cached = _realized_pnl_cache.get(cache_key)
    if cached and (now_mono - cached[0]) < cache_ttl:
        return cached[1]

    realized = 0.0
    try:
        dt_to = datetime.now() + timedelta(days=1)
        dt_from = datetime.now() - timedelta(days=max(1, int(days)))
        deals = mt5.history_deals_get(dt_from, dt_to)
        if deals:
            for d in deals:
                if int(getattr(d, "magic", 0) or 0) not in _BOT_MAGICS:
                    continue
                if int(getattr(d, "entry", -1)) in (1, 2):  # DEAL_ENTRY_OUT / INOUT
                    realized += (
                        float(getattr(d, "profit", 0.0))
                        + float(getattr(d, "commission", 0.0))
                        + float(getattr(d, "swap", 0.0))
                    )
    except Exception:
        pass

    _realized_pnl_cache[cache_key] = (now_mono, round(realized, 2))
    return round(realized, 2)


def _evaluate_profit_cap_guard(open_positions: List[Dict[str, Any]], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Enforces that bot floating loss never exceeds `profit_cap_ratio` (default 50%) of 30-day realized gains."""
    enabled = bool(cfg.get("enable_profit_cap_guard", True))
    days = max(1, int(cfg.get("profit_cap_days", 30)))
    ratio = max(0.05, min(1.0, float(cfg.get("profit_cap_ratio", 0.50))))
    starter_risk = max(0.0, float(cfg.get("starter_risk_usd", 80.0)))

    realized_pnl = _get_realized_bot_pnl(days=days)
    loss_budget = max(starter_risk, realized_pnl * ratio) if realized_pnl > 0 else starter_risk

    bot_positions = [p for p in open_positions if int(p.get("magic") or 0) in _BOT_MAGICS]
    bot_floating = sum(float(p.get("profit", 0.0)) for p in bot_positions)
    cap_breached = enabled and loss_budget > 0 and bot_floating <= -loss_budget
    near_cap = enabled and loss_budget > 0 and bot_floating <= -(loss_budget * 0.85)

    return {
        "enabled": enabled,
        "lookback_days": days,
        "cap_ratio": ratio,
        "realized_pnl_usd": round(realized_pnl, 2),
        "starter_risk_usd": round(starter_risk, 2),
        "loss_budget_usd": round(loss_budget, 2),
        "bot_floating_pnl_usd": round(bot_floating, 2),
        "cap_breached": cap_breached,
        "near_cap": near_cap,
    }


def _is_within_fresh_bar_window(
    df: pd.DataFrame,
    tf_str: str,
    strategy_id: str,
    cfg: Dict[str, Any],
    broker_now_epoch: Optional[int] = None,
) -> tuple[bool, float]:
    """
    Ensures intraday closed-candle strategies (`ou_mean_reversion`, `rsi_trend_news`,
    `volume_exhaustion_reversal`, `climax_m5_snapback`) only enter right after a candle
    closes (default first 180s of the new bar, or 90s for M5) — preventing mid-candle
    fakeouts (:14, :55) and stale late chases (:37).
    D1 swing strategies (`war_rig`, `news_sentiment_momentum`) bypass this window.
    """
    if not cfg.get("enable_fresh_bar_window", True):
        return True, 0.0
    tf_up = str(tf_str or "H1").upper()
    if tf_up in ("D1", "W1", "MN1") or strategy_id in ("war_rig", "news_sentiment_momentum"):
        return True, 0.0
    if df is None or df.empty or "time" not in df.columns:
        return True, 0.0

    cur_bar_open = int(df["time"].iloc[-1])
    now_ep = int(broker_now_epoch) if (broker_now_epoch and broker_now_epoch > 0) else int(time.time())
    bar_age = float(now_ep - cur_bar_open)
    if bar_age < -30.0:
        return True, 0.0
    max_age = 90.0 if tf_up == "M5" else float(cfg.get("fresh_bar_window_sec", 180.0))
    return (bar_age <= max_age), max(0.0, bar_age)


def _compute_swing_anchored_sl_pct(
    df: pd.DataFrame,
    action: str,
    current_price: float,
    atr_val: float,
    sl_mult: float = 1.8,
    max_sl_mult: float = 2.3,
    swing_bars: int = 3,
    buffer_atr: float = 0.35,
) -> float:
    """
    Anchors Stop Loss beyond the recent closed 3-bar swing low/high (+ buffer_atr * ATR),
    bounded cleanly between [sl_mult * ATR, max_sl_mult * ATR], so routine liquidity
    stop-hunt wicks do not clip valid reversals right before the move launches.
    """
    base_dist = atr_val * sl_mult
    max_dist = atr_val * max(sl_mult, max_sl_mult)
    if current_price <= 0.0 or atr_val <= 0.0:
        return 1.0
    if df is None or len(df) < swing_bars + 2:
        return (base_dist / current_price) * 100.0

    closed_win = df.iloc[-(swing_bars + 1):-1]
    if action == "OPEN_LONG" and "low" in closed_win.columns:
        swing_ext = float(closed_win["low"].min())
        ext_dist = max(0.0, current_price - swing_ext) + (buffer_atr * atr_val)
    elif action == "OPEN_SHORT" and "high" in closed_win.columns:
        swing_ext = float(closed_win["high"].max())
        ext_dist = max(0.0, swing_ext - current_price) + (buffer_atr * atr_val)
    else:
        ext_dist = base_dist

    sl_dist = float(np.clip(max(base_dist, ext_dist), base_dist, max_dist))
    return (sl_dist / current_price) * 100.0


def _dispatch_mt5_order_locked(
    resolved_symbol: str,
    action: str,
    volume: float,
    sl_pct: float,
    tp_pct: float,
    magic: int,
    comment: str,
    max_positions: int,
    run_gen: int,
) -> Dict[str, Any]:
    """
    Thread-safe AND cross-process-safe order dispatch with live MT5 position re-check.
    Prevents duplicate simultaneous orders even if two threads or two processes collide.
    """
    import contextlib

    @contextlib.contextmanager
    def _file_lock():
        _ORDER_LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
        fh = open(_ORDER_LOCK_FILE, "a+b")
        locked = False
        try:
            try:
                import msvcrt
                fh.seek(0)
                if fh.tell() == 0:
                    fh.write(b"0")
                    fh.flush()
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                locked = True
            except Exception:
                pass
            yield
        finally:
            if locked:
                try:
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                except Exception:
                    pass
            try:
                fh.close()
            except Exception:
                pass

    with _order_dispatch_lock:
        if (not _engine_running) or (_engine_generation != run_gen):
            return {"success": False, "message": "Superseded worker generation aborted before order dispatch", "duplicate_blocked": True}
        with _file_lock():
            if (not _engine_running) or (_engine_generation != run_gen):
                return {"success": False, "message": "Superseded worker generation aborted inside lock", "duplicate_blocked": True}
            fresh_positions = get_mt5_positions()
            want_buy = action == "OPEN_LONG"
            same_dir_open = [
                p for p in fresh_positions
                if str(p.get("symbol") or "") == resolved_symbol
                and int(p.get("magic") or 0) == int(magic)
                and ((p.get("type") in ("BUY", 0)) if want_buy else (p.get("type") in ("SELL", 1)))
            ]
            if len(same_dir_open) >= max_positions:
                return {
                    "success": False,
                    "message": f"Duplicate guard: {len(same_dir_open)} {action} position(s) already open for magic={magic} on {resolved_symbol}",
                    "duplicate_blocked": True,
                }
            return send_mt5_order(
                ticker=resolved_symbol,
                action=action,
                volume=volume,
                sl_pct=sl_pct,
                tp_pct=tp_pct,
                magic=magic,
                comment=comment,
            )


def _live_trading_worker_loop(run_gen: int = 0):
    """Main background loop executing the Two-Book math lineup with Sector Rotation, Fundamental, & Fresh-Bar filters."""
    global _engine_running, _last_signal_time, _last_signal_info, _last_regime_state
    global _last_profit_cap_state, _last_sector_rotation_state, _profit_cap_halt_until

    log_live_event(f"MT5 Real-Time Engine starting worker loop (Two-Book Clean Math Lineup, gen={run_gen})...")
    if not initialize_mt5():
        log_live_event("Failed to connect to MT5 terminal during engine startup", "ERROR")
        _engine_running = False
        return

    # Instantiate active streamlined strategies (War Rig runs via WarRigEngine; OU covers Book 1 High-Vol)
    ou_strat = OUMeanReversionStrategy(mode="static")
    sentiment_strat = None
    rsi_trend_news = None
    vol_exhaustion = None
    climax_snapback = None
    last_sim_sig_bar_time: Dict[str, Any] = {}
    last_live_order_bar_time: Dict[str, Any] = {}

    mt5_offline_logged = False
    while _engine_running and _engine_generation == run_gen:
        try:
            with _engine_lock:
                cfg = dict(_live_config)

            poll_interval = float(cfg.get("poll_interval", 3.0))

            if not initialize_mt5():
                if not mt5_offline_logged:
                    log_live_event("MT5 terminal is offline/closed. Standing by until MT5 is reopened...", "WARNING")
                    mt5_offline_logged = True
                time.sleep(max(poll_interval, 5.0))
                continue
            mt5_offline_logged = False

            default_symbol_raw = cfg.get("symbol", "XAUUSD")
            slots_cfg = cfg.get("strategy_slots") or {}
            active_slots: List[tuple[str, Dict[str, Any]]] = [
                (sid, dict(scfg))
                for sid, scfg in slots_cfg.items()
                if sid in STRATEGY_MAGIC_MAP and isinstance(scfg, dict) and scfg.get("enabled")
            ]
            if not active_slots:
                active_slots = [(
                    "ou_mean_reversion",
                    {
                        "enabled": True,
                        "market_mode": "BOTH",
                        "timeframe": cfg.get("timeframe", "H1"),
                        "symbols": [default_symbol_raw],
                        "lot_size": float(cfg.get("lot_size", 0.01)),
                        "max_open_positions": int(cfg.get("max_open_positions", 1)),
                    },
                )]

            # Fetch open positions & Sector Rotation snapshot once per cycle
            open_positions = get_mt5_positions()
            rates_cache: Dict[str, pd.DataFrame] = {}
            mh_cache: Dict[str, pd.DataFrame] = {}
            regime_cache: Dict[str, Dict[str, Any]] = {}

            try:
                sector_rotation = get_defensive_rotation_signal(cache_ttl=180.0)
                _last_sector_rotation_state = sector_rotation
            except Exception:
                sector_rotation = {}

            # 30-Day Profit-Cap Guard with post-breach halt (prevents liquidation -> instant re-entry death spiral)
            profit_cap_state = _evaluate_profit_cap_guard(open_positions, cfg)
            now_mono = time.monotonic()
            halt_remaining = max(0.0, _profit_cap_halt_until - now_mono)
            profit_cap_state["halt_remaining_mins"] = round(halt_remaining / 60.0, 1)
            _last_profit_cap_state = profit_cap_state

            if profit_cap_state["cap_breached"] and mt5_exec.LIVE_TRADING_ENABLED:
                halt_mins = float(cfg.get("profit_cap_halt_minutes", 60.0))
                _profit_cap_halt_until = now_mono + (halt_mins * 60.0)
                log_live_event(
                    f"[PROFIT CAP GUARD] Floating loss (${profit_cap_state['bot_floating_pnl_usd']:.2f}) "
                    f"exceeded budget (-${profit_cap_state['loss_budget_usd']:.2f}). Force-closing bot positions "
                    f"and halting new entries for {halt_mins:.0f}m.",
                    "ERROR",
                )
                bot_pos_pairs = {
                    (str(p.get("symbol") or ""), int(p.get("magic") or 0))
                    for p in open_positions
                    if int(p.get("magic") or 0) in _BOT_MAGICS and p.get("symbol")
                }
                for sym_close, m_id in bot_pos_pairs:
                    close_mt5_positions(ticker=sym_close, magic=m_id)
                _realized_pnl_cache.clear()
                time.sleep(max(poll_interval, 5.0))
                continue

            max_total_lots = float(cfg.get("max_total_lots_per_symbol", 0.05))
            max_total_pos = int(cfg.get("max_total_open_positions", 8))
            max_floating_loss = float(cfg.get("max_daily_floating_loss_usd", 0.0))

            for strategy_id, slot in active_slots:
                base_tf_str = str(slot.get("timeframe", cfg.get("timeframe", "H1"))).upper()
                stock_tf_override = str(slot.get("stock_timeframe", "") or "").upper()
                lot_size = float(slot.get("lot_size", cfg.get("lot_size", 0.01)))
                max_positions = int(slot.get("max_open_positions", cfg.get("max_open_positions", 1)))
                strat_magic = STRATEGY_MAGIC_MAP.get(strategy_id, DEFAULT_MAGIC_NUMBER)
                strat_prefix = STRATEGY_PREFIX_MAP.get(strategy_id, "MM")

                # Build Two-Book STRICT asset-class symbol list (HIGH_VOL, GOLD, US_STOCKS, or BOTH — NEVER FOREX)
                m_mode = str(slot.get("market_mode", "US_STOCKS" if strategy_id in ("war_rig", "news_sentiment_momentum") else "HIGH_VOL")).strip().upper()
                if strategy_id == "war_rig":
                    m_mode = "US_STOCKS"

                raw_slot_syms = slot.get("symbols")
                if m_mode == "HIGH_VOL":
                    slot_symbols = (
                        [str(s).strip().upper() for s in raw_slot_syms if str(s).strip()]
                        if (isinstance(raw_slot_syms, list) and raw_slot_syms)
                        else list(HIGH_VOL_BASKET)
                    )
                    use_tm = False
                elif m_mode == "GOLD":
                    slot_symbols = ["XAUUSD"]
                    use_tm = False
                elif m_mode == "US_STOCKS":
                    slot_symbols = list(US_STOCK_BASKET)
                    use_tm = bool(slot.get("use_top_movers", True))
                elif m_mode == "BOTH":
                    slot_symbols = ["XAUUSD"] + list(US_STOCK_BASKET)
                    use_tm = bool(slot.get("use_top_movers", True))
                elif isinstance(raw_slot_syms, list) and raw_slot_syms:
                    slot_symbols = [str(s).strip().upper() for s in raw_slot_syms if str(s).strip()]
                    use_tm = bool(slot.get("use_top_movers", False))
                else:
                    slot_symbols = [default_symbol_raw]
                    use_tm = False

                # Dynamically inject Defensive / Growth rotation leaders when US Stocks are enabled
                if m_mode in ("US_STOCKS", "BOTH") and sector_rotation:
                    for rot_sym in sector_rotation.get("preferred_tickers") or []:
                        if rot_sym not in slot_symbols and _is_symbol_allowed_for_mode(rot_sym, m_mode):
                            slot_symbols.append(rot_sym)

                # Filter top movers STRICTLY through `_is_symbol_allowed_for_mode` (Zero Forex leak!)
                if use_tm and m_mode in ("US_STOCKS", "BOTH"):
                    tm_limit = max(1, int(slot.get("top_movers_limit", 10)))
                    for tm_sym in _get_cached_top_movers(limit=tm_limit):
                        if tm_sym not in slot_symbols and _is_symbol_allowed_for_mode(tm_sym, m_mode):
                            slot_symbols.append(tm_sym)

                # Final zero-Forex & book-separation enforcement pass
                slot_symbols = [s for s in slot_symbols if _is_symbol_allowed_for_mode(s, m_mode)]

                for symbol_raw in slot_symbols:
                    resolved_symbol = resolve_broker_symbol(symbol_raw)
                    if not resolved_symbol:
                        continue
                    # Double-check resolved broker symbol is strictly allowed for this book (NEVER Forex!)
                    if _is_forex_symbol(resolved_symbol) or not _is_symbol_allowed_for_mode(resolved_symbol, m_mode):
                        continue
                    # Fast-skip broker-disabled symbols & prevent native BTCUSD from silently aliasing a Nasdaq equity ETF
                    if mt5 is not None:
                        _pre_info = mt5.symbol_info(resolved_symbol)
                        if _pre_info is not None:
                            if int(getattr(_pre_info, "trade_mode", 4)) == 0:
                                continue
                            _sym_path = str(getattr(_pre_info, "path", "") or "")
                            if _is_crypto_symbol(symbol_raw) and symbol_raw.endswith("USD") and _sym_path.lower().startswith("nasdaq"):
                                continue

                    # Allow multi-asset slots to use `timeframe` on commodities/crypto and `stock_timeframe` on equities/ETFs
                    if stock_tf_override and not (_is_commodity_symbol(symbol_raw) or _is_crypto_symbol(symbol_raw) or _is_index_future_symbol(symbol_raw)):
                        tf_str = stock_tf_override
                    else:
                        tf_str = base_tf_str

                    slot_sym_key = f"{strategy_id}:{resolved_symbol}"
                    cache_key = f"{resolved_symbol}:{tf_str}"
                    h1_df: Optional[pd.DataFrame] = _fetch_mt5_tf_df_cached(resolved_symbol, "H1", 90, cache_ttl=60.0)

                    need_bars = max(
                        120,
                        int(slot.get("trend_ema_period", 200)) + 30 if strategy_id == "rsi_trend_news" else 120,
                    )
                    if cache_key not in rates_cache or len(rates_cache[cache_key]) < need_bars:
                        tf_const = _get_mt5_timeframe_constant(tf_str)
                        rates = mt5.copy_rates_from_pos(resolved_symbol, tf_const, 0, need_bars)
                        if rates is None or len(rates) < 30:
                            continue
                        df_tf = pd.DataFrame(rates)
                        df_tf["datetime"] = pd.to_datetime(df_tf["time"], unit="s", utc=True)
                        df_tf.set_index("datetime", inplace=True)
                        rates_cache[cache_key] = df_tf

                    df = rates_cache[cache_key]

                    if cache_key not in mh_cache:
                        baseline_1y = None
                        try:
                            from backend.app.analytics.mt5_risk_analyzer import get_1y_yz_vol_baseline
                            baseline_1y = get_1y_yz_vol_baseline(
                                symbol_raw, timeframe=tf_str, resolved_sym=resolved_symbol, cache_ttl=900.0
                            ) or None
                        except Exception:
                            baseline_1y = None
                        mh_cache[cache_key] = compute_multi_horizon_comparator(
                            df, h1_df=h1_df, vol_baseline=baseline_1y
                        )
                    mh_df = mh_cache[cache_key]
                    poll_status = str(mh_df["poll_status"].iloc[-1]) if not mh_df.empty else "NEUTRAL_RANGE"
                    vol_regime_1h_1d = str(mh_df["vol_regime_1h_1d"].iloc[-1]) if not mh_df.empty else "NORMAL"
                    vol_pct_1y = float(mh_df["vol_pct_1y"].iloc[-1]) if (not mh_df.empty and "vol_pct_1y" in mh_df.columns) else 0.5
                    ker_val = float(mh_df["ker"].iloc[-1]) if (not mh_df.empty and "ker" in mh_df.columns) else 0.35
                    market_state = str(mh_df["market_state"].iloc[-1]) if (not mh_df.empty and "market_state" in mh_df.columns) else "CALM_RANGE"
                    horizon_score = int(mh_df["horizon_score"].iloc[-1]) if not mh_df.empty else 0
                    bear_cascade_active = bool(mh_df["bear_cascade"].iloc[-1]) if not mh_df.empty else False
                    bull_cascade_active = bool(mh_df["bull_cascade"].iloc[-1]) if not mh_df.empty else False

                    if cache_key not in regime_cache:
                        regime_cache[cache_key] = _compute_composite_regime(
                            resolved_symbol=resolved_symbol,
                            symbol_raw=symbol_raw,
                            h1_df=h1_df,
                            cfg=cfg,
                            poll_status=poll_status,
                            vol_regime_1h_1d=vol_regime_1h_1d,
                            horizon_score=horizon_score,
                            bear_cascade=bear_cascade_active,
                            bull_cascade=bull_cascade_active,
                            vol_pct_1y=vol_pct_1y,
                            ker=ker_val,
                            market_state=market_state,
                        )
                    composite_regime = regime_cache[cache_key]
                    _last_regime_state = composite_regime

                    strat_positions = [
                        p for p in open_positions
                        if int(p.get("magic") or 0) == strat_magic and str(p.get("symbol") or "") == resolved_symbol
                    ]
                    current_longs = [p for p in strat_positions if p.get("type") in ("BUY", 0)]
                    current_shorts = [p for p in strat_positions if p.get("type") in ("SELL", 1)]

                    current_price = float(df["close"].iloc[-1])
                    atr_series = df["high"].iloc[-14:] - df["low"].iloc[-14:]
                    atr_val = float(atr_series.mean()) if len(df) >= 14 else (current_price * 0.005)
                    if atr_val <= 0 or np.isnan(atr_val):
                        atr_val = max(0.0005, current_price * 0.005)

                    # -------------------------------------------------------------
                    # 1. Active Position Surveillance (Audit-Fixed Exits)
                    # -------------------------------------------------------------
                    # (A) OU Mean-Reversion Equilibrium & Holding-Time Exit (shared by `ou_mean_reversion` & `volume_exhaustion_reversal`)
                    #     FIXED: Requires >= 15m hold AND >= 0.60-0.75 ATR profit before early mean-exit
                    #     (eliminates <1m micro-profit strangling), and wider holding window.
                    if strat_positions and strategy_id in ("ou_mean_reversion", "volume_exhaustion_reversal"):
                        enable_mean_exit = bool(cfg.get("enable_mean_exit", True))
                        default_z_exit = 0.20 if strategy_id == "volume_exhaustion_reversal" else float(cfg.get("zscore_exit", 0.15))
                        zscore_exit_thresh = float(slot.get("ou_zscore_exit", slot.get("zscore_exit", default_z_exit)))
                        min_hold_mean = float(cfg.get("min_hold_minutes_mean_exit", 15.0))
                        min_atr_mean = 0.60 if strategy_id == "volume_exhaustion_reversal" else float(cfg.get("min_profit_atr_mean_exit", 0.75))
                        enable_time_exit = bool(cfg.get("enable_time_exit", True))
                        max_holding_mins = float(
                            slot.get("max_holding_minutes", 360.0 if strategy_id == "volume_exhaustion_reversal" else cfg.get("max_holding_minutes", 180.0))
                        )

                        log_close = np.log(df["close"].where(df["close"] > 0, np.nan)).values
                        calibrator = OUCalibrator()
                        ou_lb = int(slot.get("ou_lookback", 48 if strategy_id == "volume_exhaustion_reversal" else 40))
                        lookback = min(ou_lb, len(log_close) - 1)
                        win = log_close[-lookback:]
                        th, mu, sg = calibrator.calibrate(win)
                        if strategy_id == "volume_exhaustion_reversal":
                            wm, ws = float(np.mean(win)), float(np.std(win))
                            mu = float(np.clip(mu, wm - 1.5 * ws, wm + 1.5 * ws))
                        cur_zscore = calibrator.zscore(log_close[-1], mu, sg, th, sample_std=np.std(win))

                        for pos in list(strat_positions):
                            is_buy = pos.get("type") in ("BUY", 0)
                            entry_p = float(pos.get("price_open", current_price))
                            ticket = pos.get("ticket")
                            profit = float(pos.get("profit", 0.0))
                            open_epoch = pos.get("open_time_epoch")
                            elapsed_mins = (time.time() - open_epoch) / 60.0 if (open_epoch and open_epoch > 0) else 0.0
                            fav_move = (current_price - entry_p) if is_buy else (entry_p - current_price)

                            hit_mean_reversion = (
                                enable_mean_exit
                                and elapsed_mins >= min_hold_mean
                                and fav_move >= (min_atr_mean * atr_val)
                                and (
                                    (is_buy and (not bull_cascade_active) and cur_zscore >= -zscore_exit_thresh)
                                    or ((not is_buy) and (not bear_cascade_active) and cur_zscore <= zscore_exit_thresh)
                                )
                            )
                            hit_time_limit = (
                                enable_time_exit
                                and elapsed_mins >= max_holding_mins
                                and fav_move <= (0.35 * atr_val)
                            )

                            if hit_mean_reversion or hit_time_limit:
                                exit_type = "CLOSE_LONG" if is_buy else "CLOSE_SHORT"
                                exit_msg = (
                                    f"OU Equilibrium reached after {elapsed_mins:.0f}m (Z={cur_zscore:+.2f}, Profit=+${profit:.2f})"
                                    if hit_mean_reversion
                                    else f"OU Max Hold expired ({elapsed_mins:.0f}m >= {max_holding_mins:.0f}m, Profit=${profit:+.2f})"
                                )
                                log_live_event(f"[EXIT TRIGGERED] {exit_type} #{ticket} on {resolved_symbol} - {exit_msg}")
                                if mt5_exec.LIVE_TRADING_ENABLED:
                                    c_res = close_mt5_positions(ticker=resolved_symbol, magic=strat_magic, position_type="BUY" if is_buy else "SELL")
                                    if c_res.get("success"):
                                        if profit < -0.01:
                                            _recent_loss_cooldowns[(int(strat_magic), resolved_symbol.upper(), "OPEN_LONG" if is_buy else "OPEN_SHORT")] = time.monotonic()
                                        open_positions = [p for p in open_positions if p.get("ticket") != ticket]
                                        strat_positions = [p for p in strat_positions if p.get("ticket") != ticket]
                                        current_longs = [p for p in strat_positions if p.get("type") in ("BUY", 0)]
                                        current_shorts = [p for p in strat_positions if p.get("type") in ("SELL", 1)]

                    # (A2) Strict 30-Minute Time-Stop Exit for `climax_m5_snapback` (Triple-Barrier Snapback)
                    if strat_positions and strategy_id == "climax_m5_snapback":
                        cs_max_hold_mins = float(slot.get("max_holding_minutes", 30.0))
                        for pos in list(strat_positions):
                            is_buy = pos.get("type") in ("BUY", 0)
                            ticket = pos.get("ticket")
                            profit = float(pos.get("profit", 0.0))
                            open_epoch = pos.get("open_time_epoch")
                            elapsed_mins = (time.time() - open_epoch) / 60.0 if (open_epoch and open_epoch > 0) else 0.0
                            if elapsed_mins >= cs_max_hold_mins:
                                exit_type = "CLOSE_LONG" if is_buy else "CLOSE_SHORT"
                                log_live_event(
                                    f"[EXIT TRIGGERED] {exit_type} #{ticket} on {resolved_symbol} - "
                                    f"M5 Snapback 30m Time Stop ({elapsed_mins:.1f}m >= {cs_max_hold_mins:.0f}m, Profit=${profit:+.2f})"
                                )
                                if mt5_exec.LIVE_TRADING_ENABLED:
                                    c_res = close_mt5_positions(ticker=resolved_symbol, magic=strat_magic, position_type="BUY" if is_buy else "SELL")
                                    if c_res.get("success"):
                                        if profit < -0.01:
                                            _recent_loss_cooldowns[(int(strat_magic), resolved_symbol.upper(), "OPEN_LONG" if is_buy else "OPEN_SHORT")] = time.monotonic()
                                        open_positions = [p for p in open_positions if p.get("ticket") != ticket]
                                        strat_positions = [p for p in strat_positions if p.get("ticket") != ticket]
                                        current_longs = [p for p in strat_positions if p.get("type") in ("BUY", 0)]
                                        current_shorts = [p for p in strat_positions if p.get("type") in ("SELL", 1)]

                    # (B) High-Confidence Full-Regime Flip Exit for `news_sentiment_momentum`
                    if strat_positions and strategy_id == "news_sentiment_momentum" and len(df) >= 25:
                        sentiment_strat.long_sentiment_threshold = float(slot.get("long_sentiment_threshold", 0.35))
                        sentiment_strat.short_sentiment_threshold = float(slot.get("short_sentiment_threshold", 0.35))
                        min_hold_flip_mins = float(slot.get("min_hold_before_flip_mins", 60.0))
                        df_closed_sent, _ = _enrich_df_with_db_sentiment(df.iloc[:-1], symbol_raw)
                        sent_eval = sentiment_strat.evaluate_live_sentiment(df_closed_sent)
                        cur_acc = float(sent_eval.get("accum_sent", 0.0))
                        sent_d = float(sent_eval.get("sent_delta", 0.0))
                        for pos in list(strat_positions):
                            is_buy = pos.get("type") in ("BUY", 0)
                            ticket = pos.get("ticket")
                            profit = float(pos.get("profit", 0.0))
                            open_epoch = pos.get("open_time_epoch")
                            elapsed_mins = (time.time() - open_epoch) / 60.0 if (open_epoch and open_epoch > 0) else 0.0
                            full_opposite_flip = (
                                (is_buy and cur_acc <= -sentiment_strat.short_sentiment_threshold and sent_d < -0.02)
                                or (not is_buy and cur_acc >= sentiment_strat.long_sentiment_threshold and sent_d > 0.02)
                            )
                            if profit < 0.0 and elapsed_mins >= min_hold_flip_mins and full_opposite_flip:
                                exit_type = "CLOSE_LONG" if is_buy else "CLOSE_SHORT"
                                log_live_event(
                                    f"[EXIT TRIGGERED] {exit_type} #{ticket} on {resolved_symbol} - "
                                    f"Full Macro Sentiment Flip after {elapsed_mins:.0f}m (Sent={cur_acc:+.3f}, Profit=${profit:+.2f})"
                                )
                                if mt5_exec.LIVE_TRADING_ENABLED:
                                    c_res = close_mt5_positions(ticker=resolved_symbol, magic=strat_magic, position_type="BUY" if is_buy else "SELL")
                                    if c_res.get("success"):
                                        _recent_loss_cooldowns[(int(strat_magic), resolved_symbol.upper(), "OPEN_LONG" if is_buy else "OPEN_SHORT")] = time.monotonic()
                                        open_positions = [p for p in open_positions if p.get("ticket") != ticket]
                                        strat_positions = [p for p in strat_positions if p.get("ticket") != ticket]
                                        current_longs = [p for p in strat_positions if p.get("type") in ("BUY", 0)]
                                        current_shorts = [p for p in strat_positions if p.get("type") in ("SELL", 1)]

                    # (C) Two-Stage Breathing-Room Trailing Stop (Breakeven Shield @ 1.1x ATR -> 50% Lock @ 1.5x ATR)
                    #     FIXED: Eliminates early +$5 winner strangling while still protecting capital once >= 1.1x ATR in profit.
                    #     `climax_m5_snapback` uses its own 25% H1-retrace TP + 30m time stop and bypasses this trail.
                    if strat_positions and mt5_exec.LIVE_TRADING_ENABLED and strategy_id != "climax_m5_snapback":
                        lock_ratio = float(slot.get("profit_lock_ratio", cfg.get("profit_lock_ratio", 0.50)))
                        base_trigger_atr = float(slot.get("profit_lock_trigger_atr", cfg.get("profit_lock_trigger_atr", 1.50)))
                        base_min_profit_usd = float(slot.get("profit_lock_min_usd", cfg.get("profit_lock_min_usd", 8.00)))
                        be_trigger_atr = float(slot.get("breakeven_trigger_atr", cfg.get("breakeven_trigger_atr", 1.10)))
                        sym_info = mt5.symbol_info(resolved_symbol) if mt5 else None
                        tick_now = mt5.symbol_info_tick(resolved_symbol) if mt5 else None
                        pt_val = float(sym_info.point) if (sym_info is not None and getattr(sym_info, "point", 0)) else 1e-5
                        min_step = max(0.05 * atr_val, 2.0 * pt_val)

                        for pos in list(strat_positions):
                            is_buy = pos.get("type") in ("BUY", 0)
                            entry_p = float(pos.get("price_open", current_price))
                            cur_sl = float(pos.get("sl", 0.0) or 0.0)
                            profit_usd = float(pos.get("profit", 0.0) or 0.0)
                            open_epoch = int(pos.get("open_time_epoch") or 0)
                            ticket = pos.get("ticket")
                            if not ticket:
                                continue

                            fav_move = (current_price - entry_p) if is_buy else (entry_p - current_price)
                            flow_state = _evaluate_post_entry_flow(
                                df=df, open_epoch=open_epoch, is_buy=is_buy,
                                ticket=int(ticket), profit_usd=profit_usd, fav_move=fav_move, atr_val=atr_val,
                            )
                            lock_mode = flow_state["mode"]

                            if strategy_id == "war_rig":
                                eff_trigger_atr = max(1.60, base_trigger_atr)
                                eff_min_usd = max(8.00, base_min_profit_usd)
                            elif lock_mode == "RUNNER":
                                eff_trigger_atr = max(1.65, base_trigger_atr)
                                eff_min_usd = max(8.00, base_min_profit_usd)
                            else:
                                eff_trigger_atr = max(1.35, base_trigger_atr)
                                eff_min_usd = max(6.00, base_min_profit_usd)

                            target_sl = None
                            stage_tag = f"{lock_mode}-{int(lock_ratio*100)}% LOCK"
                            if profit_usd >= eff_min_usd and fav_move >= (eff_trigger_atr * atr_val):
                                lock_dist = lock_ratio * fav_move
                                raw_target_sl = (entry_p + lock_dist) if is_buy else (entry_p - lock_dist)
                            elif profit_usd >= 4.00 and fav_move >= (be_trigger_atr * atr_val):
                                stage_tag = "BREAKEVEN SHIELD"
                                raw_target_sl = (entry_p + 0.15 * atr_val) if is_buy else (entry_p - 0.15 * atr_val)
                            else:
                                raw_target_sl = None

                            if raw_target_sl is not None:
                                if sym_info is not None and tick_now is not None:
                                    spread_pts = max(0.0, float(tick_now.ask) - float(tick_now.bid))
                                    stops_pts = float((sym_info.trade_stops_level or 0) * pt_val)
                                    min_broker_dist = max(stops_pts, spread_pts * 1.2, 2.0 * pt_val)
                                    if is_buy:
                                        max_valid_sl = float(tick_now.bid) - min_broker_dist
                                        if max_valid_sl > entry_p:
                                            target_sl = min(raw_target_sl, max_valid_sl)
                                    else:
                                        min_valid_sl = float(tick_now.ask) + min_broker_dist
                                        if min_valid_sl < entry_p:
                                            target_sl = max(raw_target_sl, min_valid_sl)
                                else:
                                    target_sl = raw_target_sl

                            if target_sl is not None:
                                improved = (
                                    (is_buy and (cur_sl <= 0 or target_sl > cur_sl + min_step))
                                    or (not is_buy and (cur_sl <= 0 or target_sl < cur_sl - min_step))
                                )
                                if improved:
                                    m_res = modify_mt5_position(ticket=int(ticket), symbol=resolved_symbol, sl_price=target_sl)
                                    if m_res.get("success") and not m_res.get("skipped"):
                                        log_live_event(
                                            f"[{stage_tag}] #{ticket} ({strategy_id} on {resolved_symbol}) "
                                            f"SL {cur_sl:.2f} -> {m_res.get('sl'):.2f} (Profit=${profit_usd:+.2f})"
                                        )

                    # -------------------------------------------------------------
                    # 2. Evaluate Strategy Signal (Clean 5-Strategy Lineup)
                    # -------------------------------------------------------------
                    action = None
                    reason = ""
                    war_rig_sig_data: Optional[Dict[str, Any]] = None
                    ve_eval_data: Optional[Dict[str, Any]] = None
                    cs_eval_data: Optional[Dict[str, Any]] = None
                    news_score_live = float(composite_regime.get("news_score") or 0.0)
                    ticker_sec = classify_ticker_sector_fast(symbol_raw)
                    sec_etf_map = {
                        "TECHNOLOGY": "XLK", "ENERGY": "XLE", "FINANCIAL_SERVICES": "XLF",
                        "HEALTHCARE": "XLV", "INDUSTRIALS": "XLI", "UTILITIES": "XLU",
                        "CONSUMER_DEFENSIVE": "XLP", "CONSUMER_CYCLICAL": "XLY",
                        "COMMUNICATION_SERVICES": "XLC", "BASIC_MATERIALS": "XLB", "REAL_ESTATE": "XLRE",
                    }
                    sec_phase_live = "NEUTRAL"
                    if ticker_sec and sector_rotation:
                        etf_k = sec_etf_map.get(ticker_sec)
                        sec_phase_live = str(((sector_rotation.get("sectors_by_etf") or {}).get(etf_k) or {}).get("phase") or "NEUTRAL")

                    if bear_cascade_active or horizon_score <= -2:
                        trend_regime = "BEAR"
                    elif bull_cascade_active or horizon_score >= 2:
                        trend_regime = "BULL"
                    else:
                        trend_regime = "NEUTRAL"

                    if strategy_id == "war_rig":
                        min_conv = float(slot.get("min_conviction", 0.75))
                        war_rig_sig_data = _evaluate_war_rig_live_signal(symbol_raw, min_conviction=min_conv)
                        sig = int(war_rig_sig_data.get("signal", 0)) if war_rig_sig_data else 0
                        conv_val = float(war_rig_sig_data.get("conviction_score", 0.0)) if war_rig_sig_data else 0.0

                        sig_info = {
                            "time": datetime.now().strftime("%H:%M:%S"),
                            "strategy": "War Rig Convergence [WR]",
                            "symbol": resolved_symbol,
                            "timeframe": tf_str,
                            "price": current_price,
                            "signal": sig,
                            "regime": f"WAR_RIG_{sec_phase_live}_{sector_rotation.get('rotation_regime', 'BALANCED')}",
                            "atr": round(atr_val, 4),
                            "conviction": round(conv_val * 100.0, 1),
                            "sector_phase": sec_phase_live,
                            "vol_regime_1h_1d": vol_regime_1h_1d,
                            "poll_status_1h_4h_1d": poll_status,
                        }
                        _last_signals_by_strategy[slot_sym_key] = sig_info
                        _last_signals_by_strategy[strategy_id] = sig_info
                        if sig != 0:
                            _last_signal_info = sig_info

                        if sig == 1 and len(current_longs) < max_positions:
                            action = "OPEN_LONG"
                            reason = f"War Rig Live Convergence ({conv_val*100:.0f}% Conv, Sector={sec_phase_live}, {war_rig_sig_data.get('reason', '')})"

                    elif strategy_id == "news_sentiment_momentum":
                        sentiment_strat.require_safety_confirm = bool(slot.get("require_safety_confirm", True))
                        sentiment_strat.long_sentiment_threshold = float(slot.get("long_sentiment_threshold", 0.35))
                        sentiment_strat.short_sentiment_threshold = float(slot.get("short_sentiment_threshold", 0.35))
                        sentiment_strat.min_confidence = float(slot.get("min_confidence", 0.70))
                        sentiment_strat.profit_lock_ratio = float(slot.get("profit_lock_ratio", 0.70))

                        df_closed_base = df.iloc[:-1] if len(df) > 30 else df
                        df_closed, db_sent_meta = _enrich_df_with_db_sentiment(df_closed_base, symbol_raw)
                        sent_eval = sentiment_strat.evaluate_live_sentiment(df_closed, h1_df=h1_df)
                        sig = int(sent_eval.get("signal", 0))
                        acc_sent = float(sent_eval.get("accum_sent", 0.0))
                        sent_delta = float(sent_eval.get("sent_delta", 0.0))
                        sent_src = db_sent_meta.get("source", sent_eval.get("source", "TA_PROXY"))
                        db_cnt = int(db_sent_meta.get("article_count", 0))
                        db_raw = float(db_sent_meta.get("db_score", 0.0))
                        max_conf = float(db_sent_meta.get("max_confidence", 0.0))

                        vix_reg = str(composite_regime.get("vix_regime", "NEUTRAL"))
                        vix_lvl = float(composite_regime.get("vix_level", 18.0))
                        is_us_eq = not _is_gold_symbol(symbol_raw)
                        if is_us_eq and vix_reg == "FEAR_SURGE" and sig == 1 and db_raw < 0.65:
                            sig = 0

                        high_conf_ok = (max_conf >= sentiment_strat.min_confidence) if db_cnt > 0 else (abs(acc_sent) >= max(0.45, sentiment_strat.long_sentiment_threshold))
                        if not high_conf_ok:
                            sig = 0

                        last_closed_close = float(df_closed["close"].iloc[-1])
                        if sig == 1 and (bear_cascade_active or current_price < (last_closed_close - 0.15 * atr_val)):
                            sig = 0
                        elif sig == -1 and (bull_cascade_active or current_price > (last_closed_close + 0.15 * atr_val)):
                            sig = 0

                        sig_info = {
                            "time": datetime.now().strftime("%H:%M:%S"),
                            "strategy": "News Sentiment Momentum [NS]",
                            "symbol": resolved_symbol,
                            "timeframe": tf_str,
                            "price": current_price,
                            "signal": sig,
                            "regime": f"SENT_{trend_regime}_{sent_src}_VIX:{vix_reg}",
                            "atr": round(atr_val, 4),
                            "accum_sentiment": acc_sent,
                            "sentiment_delta": sent_delta,
                            "sentiment_source": sent_src,
                            "db_article_count": db_cnt,
                            "db_raw_score": db_raw,
                            "max_confidence": max_conf,
                            "sector_phase": sec_phase_live,
                            "vol_regime_1h_1d": vol_regime_1h_1d,
                            "poll_status_1h_4h_1d": poll_status,
                        }
                        _last_signals_by_strategy[slot_sym_key] = sig_info
                        _last_signals_by_strategy[strategy_id] = sig_info
                        _last_signal_info = sig_info

                        if sig == 1 and len(current_longs) < max_positions:
                            action = "OPEN_LONG"
                            reason = f"News Sentiment Momentum LONG [{sent_src}:{db_cnt}art/raw={db_raw:+.2f}/conf={max_conf:.2f}] (Acc={acc_sent:+.2f}, {trend_regime}, Sector={sec_phase_live})"
                        elif sig == -1 and len(current_shorts) < max_positions:
                            action = "OPEN_SHORT"
                            reason = f"News Sentiment Momentum SHORT [{sent_src}:{db_cnt}art/raw={db_raw:+.2f}/conf={max_conf:.2f}] (Acc={acc_sent:+.2f}, {trend_regime}, Sector={sec_phase_live})"

                    elif strategy_id == "ou_mean_reversion":
                        ou_strat.long_zscore_entry = float(slot.get("long_zscore_entry", 1.75))
                        ou_strat.short_zscore_entry = float(slot.get("short_zscore_entry", 1.75))
                        ou_strat.zscore_exit = float(slot.get("zscore_exit", cfg.get("zscore_exit", 0.15)))
                        ou_strat.news_veto_thresh = float(slot.get("news_veto_thresh", 0.30))

                        # Strictly evaluate CLOSED candles only (prevents mid-candle :14 / :55 fakeouts)
                        df_closed_ou = df.iloc[:-1].copy() if len(df) > 55 else df.copy()
                        ou_eval = ou_strat.evaluate_live_entry(
                            df_closed_ou, h1_df=h1_df, news_score=news_score_live, closed_bars_only=True
                        )
                        sig = int(ou_eval.get("signal", 0))
                        ou_z_val = float(ou_eval.get("ou_z", 0.0))

                        # Guard against immediate adverse slippage after bar close
                        last_closed_ou_c = float(df_closed_ou["close"].iloc[-1])
                        if sig == 1 and (bear_cascade_active or current_price < (last_closed_ou_c - 0.15 * atr_val)):
                            sig = 0
                        elif sig == -1 and (bull_cascade_active or current_price > (last_closed_ou_c + 0.15 * atr_val)):
                            sig = 0

                        sig_info = {
                            "time": datetime.now().strftime("%H:%M:%S"),
                            "strategy": "OU Mean Reversion [OU]",
                            "symbol": resolved_symbol,
                            "timeframe": tf_str,
                            "price": current_price,
                            "signal": sig,
                            "regime": f"OU_{trend_regime}_{vol_regime_1h_1d}_NEWS:{news_score_live:+.2f}",
                            "atr": round(atr_val, 4),
                            "ou_z": ou_z_val,
                            "news_score": news_score_live,
                            "sector_phase": sec_phase_live,
                            "vol_regime_1h_1d": vol_regime_1h_1d,
                            "poll_status_1h_4h_1d": poll_status,
                        }
                        _last_signals_by_strategy[slot_sym_key] = sig_info
                        _last_signals_by_strategy[strategy_id] = sig_info
                        _last_signal_info = sig_info

                        if sig == 1 and len(current_longs) < max_positions:
                            action = "OPEN_LONG"
                            reason = f"OU Trend+News Oversold Reversion (Z={ou_z_val:+.2f}, News={news_score_live:+.2f}, {trend_regime}, Sector={sec_phase_live})"
                        elif sig == -1 and len(current_shorts) < max_positions:
                            action = "OPEN_SHORT"
                            reason = f"OU Trend+News Overbought Reversion (Z={ou_z_val:+.2f}, News={news_score_live:+.2f}, {trend_regime}, Sector={sec_phase_live})"

                    elif strategy_id == "rsi_trend_news":
                        rsi_trend_news.rsi_period = int(slot.get("rsi_period", 14))
                        rsi_trend_news.oversold_thresh = float(slot.get("oversold_thresh", 34.0))
                        rsi_trend_news.overbought_thresh = float(slot.get("overbought_thresh", 66.0))
                        rsi_trend_news.trend_ema_period = int(slot.get("trend_ema_period", 200))
                        rsi_trend_news.news_veto_thresh = float(slot.get("news_veto_thresh", 0.25))
                        rsi_trend_news.require_reversal_confirm = bool(slot.get("require_reversal_confirm", True))

                        df_closed = df.iloc[:-1].copy() if len(df) > 50 else df.copy()
                        rt_eval = rsi_trend_news.evaluate_live_entry(
                            df_closed, h1_df=h1_df, news_score=news_score_live, sector_phase=sec_phase_live
                        )
                        sig = int(rt_eval.get("signal", 0))
                        rsi_now = float(rt_eval.get("rsi", 50.0))
                        ema200_val = float(rt_eval.get("ema200", current_price))

                        last_closed_c = float(df_closed["close"].iloc[-1])
                        if sig == 1 and (bear_cascade_active or current_price < (last_closed_c - 0.15 * atr_val)):
                            sig = 0
                        elif sig == -1 and (bull_cascade_active or current_price > (last_closed_c + 0.15 * atr_val)):
                            sig = 0

                        # Exit RSI Trend+News only after >= 0.75 ATR profit when RSI reaches 60 (long) or 40 (short)
                        if strat_positions and mt5_exec.LIVE_TRADING_ENABLED:
                            for pos in list(strat_positions):
                                is_buy = pos.get("type") in ("BUY", 0)
                                entry_p = float(pos.get("price_open", current_price))
                                fav_m = (current_price - entry_p) if is_buy else (entry_p - current_price)
                                ticket = pos.get("ticket")
                                profit = float(pos.get("profit", 0.0))
                                if fav_m >= (0.75 * atr_val) and profit > 0 and ((is_buy and rsi_now >= 60.0) or ((not is_buy) and rsi_now <= 40.0)):
                                    c_res = close_mt5_positions(ticker=resolved_symbol, magic=strat_magic, position_type="BUY" if is_buy else "SELL")
                                    if c_res.get("success"):
                                        log_live_event(f"[EXIT TRIGGERED] RSI Trend+News Target on {resolved_symbol} (RSI={rsi_now:.1f}, Profit=+${profit:.2f})")
                                        open_positions = [p for p in open_positions if p.get("ticket") != ticket]
                                        strat_positions = [p for p in strat_positions if p.get("ticket") != ticket]
                                        current_longs = [p for p in strat_positions if p.get("type") in ("BUY", 0)]
                                        current_shorts = [p for p in strat_positions if p.get("type") in ("SELL", 1)]

                        sig_info = {
                            "time": datetime.now().strftime("%H:%M:%S"),
                            "strategy": "RSI Trend & News [RT]",
                            "symbol": resolved_symbol,
                            "timeframe": tf_str,
                            "price": current_price,
                            "signal": sig,
                            "regime": f"RT_{trend_regime}_NEWS:{news_score_live:+.2f}_{sec_phase_live}",
                            "atr": round(atr_val, 4),
                            "rsi": rsi_now,
                            "ema200": ema200_val,
                            "news_score": news_score_live,
                            "sector_phase": sec_phase_live,
                            "vol_regime_1h_1d": vol_regime_1h_1d,
                            "poll_status_1h_4h_1d": poll_status,
                        }
                        _last_signals_by_strategy[slot_sym_key] = sig_info
                        _last_signals_by_strategy[strategy_id] = sig_info
                        _last_signal_info = sig_info

                        if sig == 1 and len(current_longs) < max_positions:
                            action = "OPEN_LONG"
                            reason = f"RSI Trend+News Oversold Reversal (RSI={rsi_now:.1f}, >EMA200 {ema200_val:.2f}, News={news_score_live:+.2f}, Sector={sec_phase_live})"
                        elif sig == -1 and len(current_shorts) < max_positions:
                            action = "OPEN_SHORT"
                            reason = f"RSI Trend+News Overbought Rejection (RSI={rsi_now:.1f}, <EMA200 {ema200_val:.2f}, News={news_score_live:+.2f}, Sector={sec_phase_live})"

                    elif strategy_id == "volume_exhaustion_reversal":
                        vol_exhaustion.volume_lookback = int(slot.get("volume_lookback", 24))
                        vol_exhaustion.volume_multiple = float(slot.get("volume_multiple", 1.70))
                        vol_exhaustion.candle_atr_mult = float(slot.get("candle_atr_mult", 1.45))
                        vol_exhaustion.wick_rejection_ratio = float(slot.get("wick_rejection_ratio", 0.35))
                        vol_exhaustion.ou_lookback = int(slot.get("ou_lookback", 48))
                        vol_exhaustion.ou_zscore_entry = float(slot.get("ou_zscore_entry", 1.75))
                        vol_exhaustion.ou_min_remaining_z = float(slot.get("ou_min_remaining_z", 0.15))
                        vol_exhaustion.ou_zscore_exit = float(slot.get("ou_zscore_exit", 0.15))
                        vol_exhaustion.min_ou_theta = float(slot.get("min_ou_theta", 0.010))
                        vol_exhaustion.news_veto_thresh = float(slot.get("news_veto_thresh", 0.40))

                        df_closed = df.iloc[:-1].copy() if len(df) > 35 else df.copy()
                        if "volume" not in df_closed.columns and "tick_volume" in df_closed.columns:
                            df_closed["volume"] = df_closed["tick_volume"]
                        ve_eval_data = vol_exhaustion.evaluate_live_entry(
                            df_closed, h1_df=h1_df, news_score=news_score_live
                        )
                        sig = int(ve_eval_data.get("signal", 0))
                        surge_v = float(ve_eval_data.get("surge_mult", 0.0))
                        candle_atr_r = float(ve_eval_data.get("candle_atr_ratio", 0.0))
                        wick_r = float(ve_eval_data.get("wick_ratio", 0.0))
                        ve_ou_z = float(ve_eval_data.get("ou_z", 0.0))
                        ve_ext_z = float(ve_eval_data.get("ou_extreme_z", 0.0))
                        ve_hl = float(ve_eval_data.get("ou_half_life", 0.0))
                        ve_setup = str(ve_eval_data.get("setup_type", "NONE"))

                        sig_info = {
                            "time": datetime.now().strftime("%H:%M:%S"),
                            "strategy": "Volume Exhaustion + OU [VE]",
                            "symbol": resolved_symbol,
                            "timeframe": tf_str,
                            "price": current_price,
                            "signal": sig,
                            "regime": f"VOLEX_OU_{trend_regime}_{ve_setup}_NEWS:{news_score_live:+.2f}",
                            "atr": round(atr_val, 4),
                            "surge_mult": round(surge_v, 2),
                            "candle_atr_ratio": round(candle_atr_r, 2),
                            "wick_ratio": round(wick_r, 3),
                            "ou_z": round(ve_ou_z, 3),
                            "ou_extreme_z": round(ve_ext_z, 3),
                            "ou_half_life": round(ve_hl, 2),
                            "ou_mu_price": ve_eval_data.get("ou_mu_price", 0.0),
                            "setup_type": ve_setup,
                            "news_score": news_score_live,
                            "sector_phase": sec_phase_live,
                            "vol_regime_1h_1d": vol_regime_1h_1d,
                            "poll_status_1h_4h_1d": poll_status,
                        }
                        _last_signals_by_strategy[slot_sym_key] = sig_info
                        _last_signals_by_strategy[strategy_id] = sig_info
                        _last_signal_info = sig_info

                        if sig == 1 and len(current_longs) < max_positions:
                            action = "OPEN_LONG"
                            reason = (
                                f"OU Vol-Climax LONG [{ve_setup}] (Vol={surge_v:.1f}x, Bar={candle_atr_r:.1f}xATR, "
                                f"Wick={wick_r*100:.0f}%, Z={ve_ou_z:+.2f}/Ext={ve_ext_z:+.2f}, HL={ve_hl:.1f}h)"
                            )
                        elif sig == -1 and len(current_shorts) < max_positions:
                            action = "OPEN_SHORT"
                            reason = (
                                f"OU Vol-Climax SHORT [{ve_setup}] (Vol={surge_v:.1f}x, Bar={candle_atr_r:.1f}xATR, "
                                f"Wick={wick_r*100:.0f}%, Z={ve_ou_z:+.2f}/Ext={ve_ext_z:+.2f}, HL={ve_hl:.1f}h)"
                            )

                    elif strategy_id == "climax_m5_snapback":
                        climax_snapback.h1_range_atr_mult = float(slot.get("h1_range_atr_mult", 1.40))
                        climax_snapback.h1_volume_mult = float(slot.get("h1_volume_mult", 1.30))
                        climax_snapback.ou_zscore_entry = float(slot.get("ou_zscore_entry", 1.80))
                        climax_snapback.rsi_overbought = float(slot.get("rsi_overbought", 70.0))
                        climax_snapback.rsi_oversold = float(slot.get("rsi_oversold", 30.0))
                        climax_snapback.tp_retrace_frac = float(slot.get("tp_retrace_frac", 0.25))
                        climax_snapback.sl_m5_atr_buffer = float(slot.get("sl_m5_atr_buffer", 1.0))
                        climax_snapback.max_holding_m5_bars = max(2, int(round(float(slot.get("max_holding_minutes", 30.0)) / 5.0)))
                        climax_snapback.news_veto_thresh = float(slot.get("news_veto_thresh", 0.50))

                        df_closed = df.iloc[:-1].copy() if len(df) > 25 else df.copy()
                        if "volume" not in df_closed.columns and "tick_volume" in df_closed.columns:
                            df_closed["volume"] = df_closed["tick_volume"]
                        cs_eval_data = climax_snapback.evaluate_live_entry(
                            df_closed, h1_df=h1_df, news_score=news_score_live
                        )
                        sig = int(cs_eval_data.get("signal", 0))
                        cs_setup = str(cs_eval_data.get("setup_type", "NONE"))
                        cs_h1_rng = float(cs_eval_data.get("h1_range_atr_ratio", 0.0))
                        cs_h1_vol = float(cs_eval_data.get("h1_vol_ratio", 0.0))
                        cs_h1_rsi = float(cs_eval_data.get("h1_rsi", 50.0))
                        cs_h1_z = float(cs_eval_data.get("h1_ou_z", 0.0))

                        sig_info = {
                            "time": datetime.now().strftime("%H:%M:%S"),
                            "strategy": "Climax M5 Snapback [CS]",
                            "symbol": resolved_symbol,
                            "timeframe": tf_str,
                            "price": current_price,
                            "signal": sig,
                            "regime": f"CS_{cs_setup}_H1RSI:{cs_h1_rsi:.0f}_Z:{cs_h1_z:+.2f}",
                            "atr": round(atr_val, 4),
                            "h1_range_atr_ratio": cs_h1_rng,
                            "h1_vol_ratio": cs_h1_vol,
                            "h1_rsi": cs_h1_rsi,
                            "h1_ou_z": cs_h1_z,
                            "setup_type": cs_setup,
                            "news_score": news_score_live,
                            "vol_regime_1h_1d": vol_regime_1h_1d,
                            "poll_status_1h_4h_1d": poll_status,
                        }
                        _last_signals_by_strategy[slot_sym_key] = sig_info
                        _last_signals_by_strategy[strategy_id] = sig_info
                        _last_signal_info = sig_info

                        if sig == 1 and len(current_longs) < max_positions:
                            action = "OPEN_LONG"
                            reason = (
                                f"H1-Climax M5 Top-of-Hour LONG [{cs_setup}] "
                                f"(H1={cs_h1_rng:.1f}xATR, Vol={cs_h1_vol:.1f}x, RSI={cs_h1_rsi:.1f}, Z={cs_h1_z:+.2f}, 30m cap)"
                            )
                        elif sig == -1 and len(current_shorts) < max_positions:
                            action = "OPEN_SHORT"
                            reason = (
                                f"H1-Climax M5 Top-of-Hour SHORT [{cs_setup}] "
                                f"(H1={cs_h1_rng:.1f}xATR, Vol={cs_h1_vol:.1f}x, RSI={cs_h1_rsi:.1f}, Z={cs_h1_z:+.2f}, 30m cap)"
                            )

                    # -------------------------------------------------------------
                    # 3. Pre-Execution Institutional Gates & Order Dispatch
                    # -------------------------------------------------------------
                    if action:
                        cur_bar_time = int(df["time"].iloc[-1]) if "time" in df.columns else None

                        # 0. Profit-Cap Post-Breach Halt Guard
                        if time.monotonic() < _profit_cap_halt_until:
                            continue

                        # 1. MT5 Market-Open & Trade-Mode Guard
                        if mt5 is not None:
                            s_info = mt5.symbol_info(resolved_symbol)
                            s_tick = mt5.symbol_info_tick(resolved_symbol)
                            t_mode = int(getattr(s_info, "trade_mode", 4)) if s_info is not None else 4
                            if t_mode == 0 or t_mode == 3 or (t_mode == 1 and action == "OPEN_SHORT") or (t_mode == 2 and action == "OPEN_LONG"):
                                continue
                            ref_tick = mt5.symbol_info_tick("XAUUSD") or mt5.symbol_info_tick("EURUSD")
                            broker_clock = int(getattr(ref_tick, "time", 0) or 0)
                            sym_tick_time = int(getattr(s_tick, "time", 0) or 0)
                            if broker_clock > 0 and sym_tick_time > 0 and (broker_clock - sym_tick_time) > 900:
                                continue

                        # 2. Strict 1-Order-Per-Candle Deduplication + Fresh-Bar Entry Window
                        if cur_bar_time is not None and last_live_order_bar_time.get(slot_sym_key) == cur_bar_time:
                            continue
                        _tick_win = mt5.symbol_info_tick(resolved_symbol) if mt5 else None
                        _broker_ep = int(getattr(_tick_win, "time", 0) or 0) if _tick_win else None
                        fresh_ok, bar_age_sec = _is_within_fresh_bar_window(
                            df=df, tf_str=tf_str, strategy_id=strategy_id, cfg=cfg, broker_now_epoch=_broker_ep
                        )
                        if not fresh_ok:
                            if last_sim_sig_bar_time.get(f"{slot_sym_key}_stale") != cur_bar_time:
                                log_live_event(
                                    f"[FRESH-BAR GATE] Skipped stale {strategy_id} ({resolved_symbol}) {action}: "
                                    f"bar age {bar_age_sec:.0f}s past {tf_str} open window",
                                    "WARNING",
                                )
                                last_sim_sig_bar_time[f"{slot_sym_key}_stale"] = cur_bar_time
                            continue
                        if strat_positions and "time" in df.columns and len(df) >= 2:
                            tf_sec = _get_timeframe_seconds(tf_str)
                            for existing_p in strat_positions:
                                p_epoch = int(existing_p.get("open_time_epoch") or 0)
                                tick_now = mt5.symbol_info_tick(resolved_symbol) if mt5 else None
                                b_now = int(tick_now.time) if (tick_now and getattr(tick_now, "time", 0) > 0) else 0
                                if b_now > 0 and p_epoch > 0 and (b_now - p_epoch) < min(120, tf_sec):
                                    action = None
                                    break
                        if not action:
                            continue

                        # 3. Post-Loss Cooldown Guard (45m + in-memory)
                        cd_reason = _check_post_loss_cooldown(resolved_symbol, strat_magic, action, tf_str, df)
                        if cd_reason:
                            if last_sim_sig_bar_time.get(f"{slot_sym_key}_cd") != cur_bar_time:
                                log_live_event(f"[COOLDOWN GUARD] Blocked {strategy_id} ({resolved_symbol}) {action}: {cd_reason}", "WARNING")
                                last_sim_sig_bar_time[f"{slot_sym_key}_cd"] = cur_bar_time
                            continue

                        # 4. V2 Composite Regime Routing Gate (YZ + KER + HTF + News + VIX)
                        regime_block = _check_regime_routing_gate(strategy_id, action, composite_regime, cfg)
                        if regime_block:
                            if last_sim_sig_bar_time.get(f"{slot_sym_key}_reg") != cur_bar_time:
                                log_live_event(f"[REGIME GATE] Blocked {strategy_id} ({resolved_symbol}) {action}: {regime_block}", "WARNING")
                                last_sim_sig_bar_time[f"{slot_sym_key}_reg"] = cur_bar_time
                            continue

                        # 5. News-Aware Directional Session Gate
                        sess_block = _check_news_session_gate(strategy_id, symbol_raw, action, composite_regime, cfg)
                        if sess_block:
                            if last_sim_sig_bar_time.get(f"{slot_sym_key}_sess") != cur_bar_time:
                                log_live_event(f"[NEWS-SESSION GATE] Blocked {strategy_id} ({resolved_symbol}) {action}: {sess_block}", "WARNING")
                                last_sim_sig_bar_time[f"{slot_sym_key}_sess"] = cur_bar_time
                            continue

                        # 6. Sector Rotation (Growth vs Defensive) Gate
                        wr_conv = float(war_rig_sig_data.get("conviction_score", 0.0)) if war_rig_sig_data else 0.0
                        rot_block = _check_sector_rotation_gate(
                            strategy_id, symbol_raw, action, sector_rotation, composite_regime, cfg, war_rig_conviction=wr_conv
                        )
                        if rot_block:
                            if last_sim_sig_bar_time.get(f"{slot_sym_key}_rot") != cur_bar_time:
                                log_live_event(f"[SECTOR ROTATION GATE] Blocked {strategy_id} ({resolved_symbol}) {action}: {rot_block}", "WARNING")
                                last_sim_sig_bar_time[f"{slot_sym_key}_rot"] = cur_bar_time
                            continue

                        # 6b. Book 2 Financial-Sheet & Cash-Flow Fundamental Quality Gate (Company Assets only)
                        fund_block, fund_q = _check_fundamental_quality_gate(strategy_id, symbol_raw, action, cfg)
                        if fund_block:
                            if last_sim_sig_bar_time.get(f"{slot_sym_key}_fund") != cur_bar_time:
                                log_live_event(f"[FUNDAMENTAL GATE] Blocked {strategy_id} ({resolved_symbol}) {action}: {fund_block}", "WARNING")
                                last_sim_sig_bar_time[f"{slot_sym_key}_fund"] = cur_bar_time
                            continue
                        if fund_q and not fund_q.get("is_etf"):
                            reason = f"{reason} | Fund={fund_q.get('grade')}({fund_q.get('quality_score'):.0f})"

                        # 7. Asymmetric ATR Stop Loss & Take Profit Brackets + Volatility-Targeted Lot Sizing
                        trade_uid = generate_trade_uid(strat_prefix)
                        if strategy_id == "war_rig" and war_rig_sig_data and war_rig_sig_data.get("stop_loss") and war_rig_sig_data.get("target_price"):
                            wr_sl = float(war_rig_sig_data["stop_loss"])
                            wr_tp = float(war_rig_sig_data["target_price"])
                            sl_pct = max(3.5, min(7.5, abs(current_price - wr_sl) / max(current_price, 1e-6) * 100.0))
                            tp_pct = max(sl_pct * 2.5, min(25.0, abs(wr_tp - current_price) / max(current_price, 1e-6) * 100.0))
                        elif strategy_id == "news_sentiment_momentum":
                            sl_mult = float(slot.get("sl_atr_mult", 2.2))
                            tp_mult = float(slot.get("tp_atr_mult", 4.0))
                            sl_pct = (atr_val * sl_mult / current_price) * 100.0
                            tp_pct = (atr_val * tp_mult / current_price) * 100.0
                        elif strategy_id == "climax_m5_snapback" and cs_eval_data and cs_eval_data.get("sl_pct", 0.0) > 0.0 and cs_eval_data.get("tp_pct", 0.0) > 0.0:
                            sl_pct = max(0.08, float(cs_eval_data["sl_pct"]))
                            tp_pct = max(0.08, float(cs_eval_data["tp_pct"]))
                        elif strategy_id == "volume_exhaustion_reversal" and ve_eval_data and ve_eval_data.get("climax_extreme", 0.0) > 0.0:
                            sl_mult = float(slot.get("sl_atr_mult", 1.6))
                            max_sl_mult = float(slot.get("max_stop_atr_mult", 2.6))
                            tp_mult = float(slot.get("tp_atr_mult", 3.0))
                            climax_ext = float(ve_eval_data["climax_extreme"])
                            ext_dist = abs(current_price - climax_ext) + (0.35 * atr_val)
                            sl_dist = float(np.clip(max(atr_val * sl_mult, ext_dist), atr_val * sl_mult, atr_val * max_sl_mult))
                            sl_pct = (sl_dist / current_price) * 100.0
                            tp_pct = (atr_val * tp_mult / current_price) * 100.0
                        else:
                            # Swing-anchored SL (3-bar closed swing + 0.35x ATR, bounded 1.8x-2.3x ATR) & 3.2x ATR TP
                            sl_mult = float(slot.get("sl_atr_mult", cfg.get("sl_atr_mult", 1.8)))
                            max_sl_mult = float(slot.get("max_stop_atr_mult", max(2.3, sl_mult + 0.5)))
                            tp_mult = float(slot.get("tp_atr_mult", cfg.get("tp_atr_mult", 3.2)))
                            sl_pct = _compute_swing_anchored_sl_pct(
                                df=df,
                                action=action,
                                current_price=current_price,
                                atr_val=atr_val,
                                sl_mult=sl_mult,
                                max_sl_mult=max_sl_mult,
                            )
                            tp_pct = (atr_val * tp_mult / current_price) * 100.0

                        dyn_mult, dyn_note = _compute_dynamic_risk_multiplier(
                            strategy_id=strategy_id,
                            action=action,
                            regime_state=composite_regime,
                            conviction=wr_conv,
                            cfg=cfg,
                        )
                        effective_lot_size = _compute_vol_targeted_lot_size(
                            resolved_symbol=resolved_symbol,
                            current_price=current_price,
                            sl_pct=sl_pct,
                            base_lot=lot_size,
                            cfg=cfg,
                            slot=slot,
                            risk_multiplier=dyn_mult,
                            allow_skip_below_min=True,
                        )
                        if effective_lot_size <= 0.0:
                            if last_sim_sig_bar_time.get(f"{slot_sym_key}_dynskip") != cur_bar_time:
                                log_live_event(
                                    f"[DYNAMIC SIZING] Skipped {strategy_id} ({resolved_symbol}) {action}: "
                                    f"risk scaled to {dyn_mult:.2f}x ({dyn_note}) below min-lot floor",
                                    "WARNING",
                                )
                                last_sim_sig_bar_time[f"{slot_sym_key}_dynskip"] = cur_bar_time
                            continue
                        if strategy_id in ("ou_mean_reversion", "war_rig") and dyn_mult != 1.0:
                            reason = f"{reason} | DynSize={dyn_mult:.2f}x({dyn_note})"

                        # 8. Global & Per-Strategy Account Risk Guard
                        sym_positions = [p for p in open_positions if str(p.get("symbol") or "") == resolved_symbol]
                        all_strat_open = [p for p in open_positions if int(p.get("magic") or 0) == strat_magic]
                        max_strat_positions = int(slot.get("max_strategy_positions", 4))
                        total_lots_open_sym = sum(float(p.get("volume", 0.0)) for p in sym_positions)
                        total_floating_pnl = sum(float(p.get("profit", 0.0)) for p in open_positions)

                        # Scale per-symbol lot cap cleanly for share-denominated symbols (vol_min>=1.0) vs fractional CFDs (0.01)
                        _sym_inf_cap = mt5.symbol_info(resolved_symbol) if mt5 is not None else None
                        _sym_vmin = float(getattr(_sym_inf_cap, "volume_min", 0.01) or 0.01) if _sym_inf_cap is not None else 0.01
                        _sym_csize = float(getattr(_sym_inf_cap, "trade_contract_size", 100.0) or 100.0) if _sym_inf_cap is not None else 100.0
                        if _sym_vmin >= 1.0 and _sym_csize <= 1.0:
                            eff_max_sym_lots = float(cfg.get("max_shares_per_symbol", 100.0))
                        else:
                            eff_max_sym_lots = max(max_total_lots, _sym_vmin * 5.0)

                        risk_block_reason = None
                        if len(all_strat_open) >= max_strat_positions:
                            risk_block_reason = f"Strategy max concurrent positions reached for {strategy_id} ({len(all_strat_open)} >= {max_strat_positions})"
                        elif len(open_positions) >= max_total_pos:
                            risk_block_reason = f"Global max open positions reached ({len(open_positions)} >= {max_total_pos})"
                        elif (total_lots_open_sym + effective_lot_size) > eff_max_sym_lots + 1e-9:
                            risk_block_reason = f"Symbol max lots exceeded on {resolved_symbol} ({total_lots_open_sym + effective_lot_size:.2f} > {eff_max_sym_lots:.2f})"
                        elif max_floating_loss > 0 and total_floating_pnl <= -max_floating_loss:
                            risk_block_reason = f"Global floating loss guard triggered (${total_floating_pnl:.2f} <= -${max_floating_loss:.2f})"
                        elif profit_cap_state.get("near_cap"):
                            risk_block_reason = f"Profit-Cap Guard near limit (${profit_cap_state['bot_floating_pnl_usd']:.2f} vs -${profit_cap_state['loss_budget_usd']:.2f})"

                        if risk_block_reason:
                            log_live_event(f"[GLOBAL RISK GUARD] Blocked {strategy_id} ({resolved_symbol}) {action}: {risk_block_reason}", "WARNING")
                            continue

                        if mt5_exec.LIVE_TRADING_ENABLED:
                            log_live_event(f"[SIGNAL DETECTED] [{strategy_id}] {action} on {resolved_symbol} [ID={trade_uid}, magic={strat_magic}, lots={effective_lot_size:.2f}] - {reason}")
                            order_res = _dispatch_mt5_order_locked(
                                resolved_symbol=resolved_symbol,
                                action=action,
                                volume=effective_lot_size,
                                sl_pct=sl_pct,
                                tp_pct=tp_pct,
                                magic=strat_magic,
                                comment=trade_uid,
                                max_positions=max_positions,
                                run_gen=run_gen,
                            )
                            if order_res.get("success"):
                                last_live_order_bar_time[slot_sym_key] = cur_bar_time
                                log_live_event(
                                    f"SUCCESS: Order filled! Ticket #{order_res.get('ticket')} | "
                                    f"Strat={strategy_id} | Symbol={resolved_symbol} | TradeID={trade_uid} | Magic={strat_magic} | {action} {effective_lot_size} lots"
                                )
                                open_positions = get_mt5_positions()
                            elif order_res.get("duplicate_blocked"):
                                last_live_order_bar_time[slot_sym_key] = cur_bar_time
                                log_live_event(f"[DUPLICATE GUARD] {order_res.get('message')}", "WARNING")
                            else:
                                log_live_event(f"ORDER FAILED [{strategy_id} on {resolved_symbol}]: {order_res.get('message')}", "ERROR")
                        else:
                            if last_sim_sig_bar_time.get(slot_sym_key) != cur_bar_time:
                                log_live_event(f"[SIGNAL DETECTED] [{strategy_id}] {action} on {resolved_symbol} [ID={trade_uid}] - {reason}")
                                log_live_event(f"[SIMULATION MODE] Signal received for {strategy_id} ({resolved_symbol}) but LIVE_TRADING_ENABLED is False.")
                                last_sim_sig_bar_time[slot_sym_key] = cur_bar_time

        except Exception as e:
            log_live_event(f"Exception in live loop: {e}", "ERROR")

        time.sleep(poll_interval)

    log_live_event(f"MT5 Real-Time Engine worker loop exited cleanly (gen={run_gen}).")


def start_live_engine() -> Dict[str, Any]:
    global _engine_running, _engine_generation, _engine_thread
    prev_thread = None
    with _engine_lock:
        if _engine_running:
            return {"success": False, "message": "Engine is already running."}
        if _engine_thread is not None and _engine_thread.is_alive():
            prev_thread = _engine_thread
    if prev_thread is not None:
        prev_thread.join(timeout=2.0)
    with _engine_lock:
        if _engine_running:
            return {"success": False, "message": "Engine is already running."}
        _engine_generation += 1
        my_gen = _engine_generation
        _engine_running = True
        _live_config["is_active"] = True
        _engine_thread = threading.Thread(target=_live_trading_worker_loop, args=(my_gen,), daemon=True)
        _engine_thread.start()
        log_live_event(f"MT5 Live Engine started by user (gen={my_gen}).")
        return {"success": True, "message": "MT5 Real-Time Trading Engine started."}


def stop_live_engine() -> Dict[str, Any]:
    global _engine_running, _engine_generation
    with _engine_lock:
        if not _engine_running:
            return {"success": False, "message": "Engine is not running."}
        _engine_running = False
        _engine_generation += 1  # Immediately invalidates any in-flight worker loop
        _live_config["is_active"] = False
        log_live_event("MT5 Live Engine stop requested by user.")
        return {"success": True, "message": "MT5 Real-Time Trading Engine stopping..."}
