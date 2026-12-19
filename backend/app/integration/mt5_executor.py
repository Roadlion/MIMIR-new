# backend/app/integration/mt5_executor.py
"""
Direct MetaTrader 5 Real Order Execution Bridge for MIMIR.
Sends real BUY/SELL market orders, stop-losses, take-profits, and position closures
directly to the connected MT5 broker terminal via the MetaTrader5 Python API.
"""

import sys
import time
import threading
from typing import Dict, Any, List, Optional
from datetime import datetime

try:
    import MetaTrader5 as mt5
    HAS_MT5 = True
except ImportError:
    mt5 = None
    HAS_MT5 = False

import os
from pathlib import Path
from dotenv import load_dotenv

env_path = Path(__file__).resolve().parents[3] / ".env"
load_dotenv(env_path)

from backend.app.services.process_manager import is_mt5_terminal_running
try:
    from backend.app.analytics.mt5_bridge import _mt5_lock as _exec_lock
except Exception:
    _exec_lock = threading.RLock()

DEFAULT_MAGIC_NUMBER = 202608
DEFAULT_LOT_SIZE = 0.01
LIVE_TRADING_ENABLED = os.environ.get("MIMIR_LIVE_TRADING_ENABLED", "1").lower() in ("1", "true", "yes")

_mt5_initialized = False
_last_init_fail_ts = 0.0
_offline_logged = False

# High-frequency IPC caches to prevent 2.5s UI polling & 3s engine ticks from stalling on Windows Named Pipe IPC
_resolved_symbol_cache: Dict[str, tuple[float, Optional[str]]] = {}
_account_info_cache: tuple[float, Optional[Dict[str, Any]]] = (0.0, None)
_positions_cache: Dict[str, tuple[float, List[Dict[str, Any]]]] = {}


def invalidate_mt5_state_cache() -> None:
    """Invalidates cached account and position snapshots after order execution or modification."""
    global _account_info_cache
    _account_info_cache = (0.0, None)
    _positions_cache.clear()


def initialize_mt5() -> bool:
    """Initializes connection to MT5 terminal if already running (never auto-launches closed terminal)."""
    global _mt5_initialized, _last_init_fail_ts, _offline_logged
    if not HAS_MT5:
        print("[MT5 EXECUTOR ERROR] MetaTrader5 Python library is not installed.")
        return False

    # Fast check without hitting MT5 IPC if terminal64.exe is not running
    if not is_mt5_terminal_running():
        if _mt5_initialized:
            with _exec_lock:
                try:
                    mt5.shutdown()
                except Exception:
                    pass
                _mt5_initialized = False
                _resolved_symbol_cache.clear()
                invalidate_mt5_state_cache()
        if not _offline_logged:
            print("[MT5 EXECUTOR] MetaTrader 5 terminal is closed. Standing by without relaunching.")
            _offline_logged = True
        return False

    with _exec_lock:
        # Check if MT5 terminal connection is already active
        terminal_info = mt5.terminal_info()
        if terminal_info is not None:
            _mt5_initialized = True
            _offline_logged = False
            return True

        # Clear any stale IPC handle if terminal was closed
        if _mt5_initialized:
            try:
                mt5.shutdown()
            except Exception:
                pass
            _mt5_initialized = False
            _resolved_symbol_cache.clear()
            invalidate_mt5_state_cache()

        # Cooldown after a failed init attempt to avoid hammering IPC
        now = time.monotonic()
        if now - _last_init_fail_ts < 5.0:
            return False

        if not mt5.initialize():
            fallback_login = int(os.environ.get("MT5_PAPER_LOGIN", "113181976"))
            fallback_server = os.environ.get("MT5_PAPER_SERVER", "MetaQuotes-Demo")
            if not mt5.initialize(login=fallback_login, server=fallback_server, timeout=5000):
                _last_init_fail_ts = time.monotonic()
                print(f"[MT5 EXECUTOR ERROR] MT5 initialization failed: {mt5.last_error()}")
                return False

        _mt5_initialized = True
        _offline_logged = False
        print("[MT5 EXECUTOR SUCCESS] Connected to MetaTrader 5 Terminal.")
        return True


def resolve_broker_symbol(symbol: str) -> Optional[str]:
    """
    Resolves standard ticker symbol (e.g. AAPL) to broker-specific symbol format
    (e.g., AAPL.US, #AAPL, AAPL) in the MT5 Market Watch window.
    Caches resolved symbols for 300s to avoid up to 13 IPC round-trips per call.
    """
    if not initialize_mt5():
        return None

    clean_symbol = symbol.strip().upper()
    now = time.monotonic()
    cached = _resolved_symbol_cache.get(clean_symbol)
    if cached is not None:
        ts, resolved_val = cached
        ttl = 300.0 if resolved_val is not None else 15.0
        if (now - ts) < ttl:
            return resolved_val

    candidates = [
        clean_symbol,
        f"{clean_symbol}.US",
        f"#{clean_symbol}",
        clean_symbol.replace(".", ""),
        f"{clean_symbol.replace('.', '')}.US",
    ]
    if clean_symbol == "BTCUSD":
        candidates.extend(["BTCUSD", "BTC", "BTC/USD"])
    elif clean_symbol == "ETHUSD":
        candidates.extend(["ETHUSD", "ETH", "ETH/USD"])
    elif clean_symbol == "SOLUSD":
        candidates.extend(["SOLUSD", "SOL", "SOL/USD"])
    elif clean_symbol in ("US500", "SPX", "SPX500"):
        candidates.extend(["US500", "US500.cash", "SPX500", "S&P500", "SP500"])
    elif "XAU" in clean_symbol or "GOLD" in clean_symbol:
        candidates.extend(["XAUUSD", "XAUUSD.a", "XAUUSDm", "XAUUSD+", "XAUUSD_SB", "GOLD", "GOLD.a", "GOLDm"])

    with _exec_lock:
        for cand in candidates:
            symbol_info = mt5.symbol_info(cand)
            if symbol_info is not None:
                if not symbol_info.visible:
                    mt5.symbol_select(cand, True)
                _resolved_symbol_cache[clean_symbol] = (now, cand)
                return cand

    _resolved_symbol_cache[clean_symbol] = (now, None)
    return None


def get_filling_mode(symbol: str) -> int:
    """
    Determines the correct order filling mode supported by the broker for the given symbol
    (ORDER_FILLING_IOC, ORDER_FILLING_FOK, or ORDER_FILLING_RETURN).
    """
    if not HAS_MT5:
        return 0

    info = mt5.symbol_info(symbol)
    if info is None:
        return mt5.ORDER_FILLING_IOC

    filling_flags = info.filling_mode

    # 1: FOK (Fill or Kill), 2: IOC (Immediate or Cancel), 4: RETURN (Return)
    if filling_flags & 2:  # SYMBOL_FILLING_IOC
        return mt5.ORDER_FILLING_IOC
    elif filling_flags & 1:  # SYMBOL_FILLING_FOK
        return mt5.ORDER_FILLING_FOK
    else:
        return mt5.ORDER_FILLING_RETURN


def get_mt5_account_info(cache_ttl: float = 2.0) -> Dict[str, Any]:
    """Retrieves account details (balance, equity, margin, leverage, profit) from MT5 with a 2.0s TTL cache."""
    global _account_info_cache
    if not initialize_mt5():
        return {"status": "OFFLINE", "error": "MT5 Terminal not connected."}

    now = time.monotonic()
    cached_ts, cached_val = _account_info_cache
    if cached_val is not None and (now - cached_ts) < cache_ttl:
        return dict(cached_val)

    with _exec_lock:
        info = mt5.account_info()
        if info is None:
            return {"status": "ERROR", "error": f"Failed to get account info: {mt5.last_error()}"}

        info_dict = info._asdict()
        res = {
            "status": "ONLINE",
            "login": info_dict.get("login"),
            "server": info_dict.get("server"),
            "currency": info_dict.get("currency"),
            "balance": info_dict.get("balance"),
            "equity": info_dict.get("equity"),
            "margin": info_dict.get("margin"),
            "free_margin": info_dict.get("margin_free"),
            "margin_level": info_dict.get("margin_level"),
            "profit": info_dict.get("profit"),
            "leverage": info_dict.get("leverage"),
            "name": info_dict.get("name"),
        }
        _account_info_cache = (time.monotonic(), res)
        return dict(res)


def get_mt5_positions(symbol: Optional[str] = None, cache_ttl: float = 1.5) -> List[Dict[str, Any]]:
    """Retrieves list of active open positions directly from MT5 terminal with a 1.5s TTL cache."""
    if not initialize_mt5():
        return []

    cache_key = (symbol or "__ALL__").strip().upper()
    now = time.monotonic()
    cached = _positions_cache.get(cache_key)
    if cached is not None and (now - cached[0]) < cache_ttl:
        return [dict(p) for p in cached[1]]

    with _exec_lock:
        if symbol:
            b_symbol = resolve_broker_symbol(symbol)
            positions = mt5.positions_get(symbol=b_symbol) if b_symbol else []
        else:
            positions = mt5.positions_get()

        if positions is None:
            _positions_cache[cache_key] = (time.monotonic(), [])
            return []

        results = []
        for pos in positions:
            p_dict = pos._asdict()
            magic = int(p_dict.get("magic") or 0)
            comment = str(p_dict.get("comment") or "").strip()
            c_low = comment.lower()
            if magic == 202409 or comment.startswith("WR_"):
                strat_id, strat_label, serial_prefix = "war_rig", "War Rig Convergence [WR]", "WR"
            elif magic in (202610, 202618) or comment.startswith(("NS_", "GS_", "SS_")) or "news_se" in c_low:
                strat_id, strat_label, serial_prefix = "news_sentiment_momentum", "News Sentiment Momentum [NS]", "NS"
            elif magic == 202613 or comment.startswith("OU_") or "mean_reversion" in c_low:
                strat_id, strat_label, serial_prefix = "ou_mean_reversion", "OU Mean Reversion [OU]", "OU"
            elif magic == 202620 or comment.startswith("PM_") or "polymarket" in c_low:
                strat_id, strat_label, serial_prefix = "polymarket_cross_market", "Polymarket Cross-Market [PM]", "PM"
            elif magic == 202615 or comment.startswith(("RT_", "RM_")) or "rsi_" in c_low:
                strat_id, strat_label, serial_prefix = "rsi_trend_news", "RSI Trend & News [RT]", "RT"
            elif magic == 202614 or comment.startswith("VE_") or "volume_exhaust" in c_low:
                strat_id, strat_label, serial_prefix = "volume_exhaustion_reversal", "Volume Exhaustion [VE]", "VE"
            elif magic == 202619 or comment.startswith("CS_") or "climax_m5" in c_low:
                strat_id, strat_label, serial_prefix = "climax_m5_snapback", "Climax M5 Snapback [CS]", "CS"
            elif magic == 202609 or comment.startswith("GM_") or "gold_math_sc" in c_low:
                strat_id, strat_label, serial_prefix = "legacy_gold_math", "Legacy OU Scalper [GM]", "GM"
            elif magic == 202612 or comment.startswith("GB_") or "gold_bb_sc" in c_low:
                strat_id, strat_label, serial_prefix = "legacy_bb_scalper", "Legacy BB Scalper [GB]", "GB"
            elif magic == 202611 or comment.startswith("OF_"):
                strat_id, strat_label, serial_prefix = "legacy_order_flow", "Legacy Order Flow [OF]", "OF"
            elif magic == 202616 or comment.startswith("ET_") or "ema_trend" in c_low:
                strat_id, strat_label, serial_prefix = "legacy_ema_cross", "Legacy EMA Cross [ET]", "ET"
            elif magic == 202617 or comment.startswith("BS_") or "bollinger_squeeze" in c_low:
                strat_id, strat_label, serial_prefix = "legacy_bb_squeeze", "Legacy BB Exhaustion [BS]", "BS"
            elif "manual" in c_low or comment.startswith("MN_"):
                strat_id, strat_label, serial_prefix = "manual", "Manual UI Trade [MN]", "MN"
            elif magic == 202608 or comment.startswith("SA_"):
                strat_id, strat_label, serial_prefix = "stat_arb", "Stat-Arb APU [SA]", "SA"
            else:
                strat_id, strat_label, serial_prefix = f"magic_{magic}", f"Other ({magic})", f"M{magic}"

            results.append({
                "ticket": p_dict.get("ticket"),
                "symbol": p_dict.get("symbol"),
                "type": "BUY" if p_dict.get("type") == 0 else "SELL",
                "volume": p_dict.get("volume"),
                "price_open": p_dict.get("price_open"),
                "price_current": p_dict.get("price_current"),
                "open_price": p_dict.get("price_open"),
                "current_price": p_dict.get("price_current"),
                "sl": p_dict.get("sl"),
                "tp": p_dict.get("tp"),
                "profit": p_dict.get("profit"),
                "swap": p_dict.get("swap"),
                "magic": magic,
                "comment": comment,
                "strategy_id": strat_id,
                "strategy_label": strat_label,
                "serial_prefix": serial_prefix,
                "serial_code": comment if comment else f"{serial_prefix}_{magic}",
                "time": datetime.fromtimestamp(p_dict.get("time")).strftime('%Y-%m-%d %H:%M:%S') if p_dict.get("time") else None,
                "open_time_epoch": p_dict.get("time", 0),
            })
        _positions_cache[cache_key] = (time.monotonic(), results)
        return [dict(p) for p in results]


def send_mt5_order(
    ticker: str,
    action: str,  # 'OPEN_LONG', 'OPEN_SHORT', 'CLOSE_LONG', 'CLOSE_SHORT', 'BUY', 'SELL'
    volume: float = DEFAULT_LOT_SIZE,
    sl_pct: float = 0.0,
    tp_pct: float = 0.0,
    magic: int = DEFAULT_MAGIC_NUMBER,
    comment: str = "MIMIR AI Strategy",
) -> Dict[str, Any]:
    """
    Sends a direct market order to MT5 terminal. Handles position opening and position closing.
    """
    if not LIVE_TRADING_ENABLED:
        return {"success": False, "message": "Direct MT5 live trading is currently disabled."}

    if not initialize_mt5():
        return {"success": False, "message": "MT5 Terminal initialization failed."}

    broker_symbol = resolve_broker_symbol(ticker)
    if not broker_symbol:
        return {"success": False, "message": f"Broker symbol could not be resolved for ticker {ticker}."}

    symbol_info = mt5.symbol_info(broker_symbol)
    if symbol_info is None:
        return {"success": False, "message": f"Failed to get symbol info for {broker_symbol}."}

    action_clean = action.upper().strip()

    # Handle Position Closures
    if action_clean in ["CLOSE_LONG", "CLOSE_BUY"]:
        return close_mt5_positions(ticker=ticker, magic=magic, position_type="BUY")
    elif action_clean in ["CLOSE_SHORT", "CLOSE_SELL"]:
        return close_mt5_positions(ticker=ticker, magic=magic, position_type="SELL")
    elif action_clean in ["CLOSE", "CLOSE_ALL"]:
        return close_mt5_positions(ticker=ticker, magic=magic, position_type=None)

    # Handle Position Openings
    is_buy = action_clean in ["OPEN_LONG", "BUY"]
    is_sell = action_clean in ["OPEN_SHORT", "SELL"]

    if not is_buy and not is_sell:
        return {"success": False, "message": f"Invalid order action '{action}'."}

    # Normalize Lot Size within broker limits
    min_volume = symbol_info.volume_min
    max_volume = symbol_info.volume_max
    step_volume = symbol_info.volume_step
    vol = max(min_volume, min(max_volume, round(volume / step_volume) * step_volume))
    vol = round(vol, 2)

    tick = mt5.symbol_info_tick(broker_symbol)
    if tick is None:
        return {"success": False, "message": f"Failed to fetch market tick for {broker_symbol}."}

    order_type = mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL
    price = tick.ask if is_buy else tick.bid

    # Calculate Stop Loss and Take Profit prices if specified
    sl_price = 0.0
    tp_price = 0.0
    if is_buy:
        if sl_pct > 0:
            sl_price = round(price * (1.0 - sl_pct / 100.0), symbol_info.digits)
        if tp_pct > 0:
            tp_price = round(price * (1.0 + tp_pct / 100.0), symbol_info.digits)
    else:  # SELL
        if sl_pct > 0:
            sl_price = round(price * (1.0 + sl_pct / 100.0), symbol_info.digits)
        if tp_pct > 0:
            tp_price = round(price * (1.0 - tp_pct / 100.0), symbol_info.digits)

    filling_mode = get_filling_mode(broker_symbol)

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": broker_symbol,
        "volume": float(vol),
        "type": order_type,
        "price": float(price),
        "sl": float(sl_price),
        "tp": float(tp_price),
        "deviation": 20,
        "magic": int(magic),
        "comment": comment[:31],
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": filling_mode,
    }

    with _exec_lock:
        result = mt5.order_send(request)
        if result is None:
            return {"success": False, "message": f"Order send failed completely: {mt5.last_error()}"}

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            return {
                "success": False,
                "retcode": result.retcode,
                "comment": result.comment,
                "message": f"MT5 Order Execution Rejected ({result.retcode}): {result.comment}",
            }

        invalidate_mt5_state_cache()
        print(
            f"[MT5 EXECUTOR SUCCESS] Direct Order Placed! Ticket #{result.order} | "
            f"{'BUY' if is_buy else 'SELL'} {vol} {broker_symbol} @ {result.price:.2f}"
        )

        return {
            "success": True,
            "ticket": result.order,
            "deal": result.deal,
            "volume": result.volume,
            "price": result.price,
            "bid": result.bid,
            "ask": result.ask,
            "comment": result.comment,
            "symbol": broker_symbol,
            "action": "BUY" if is_buy else "SELL",
            "message": f"Direct MT5 Order executed successfully! Ticket #{result.order}",
        }


def close_mt5_positions(
    ticker: str,
    magic: Optional[int] = None,
    position_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Closes open MT5 positions for a specific ticker, optionally filtered by magic and position_type ('BUY' or 'SELL')."""
    if not initialize_mt5():
        return {"success": False, "message": "MT5 Terminal initialization failed."}

    broker_symbol = resolve_broker_symbol(ticker)
    if not broker_symbol:
        return {"success": False, "message": f"Broker symbol could not be resolved for {ticker}."}

    positions = mt5.positions_get(symbol=broker_symbol)
    if not positions:
        return {"success": True, "closed_count": 0, "message": f"No open MT5 positions found for {broker_symbol}."}

    closed_count = 0
    errors = []

    target_type = None
    if position_type:
        p_clean = position_type.upper().strip()
        if p_clean in ["BUY", "LONG"]:
            target_type = 0  # mt5.POSITION_TYPE_BUY
        elif p_clean in ["SELL", "SHORT"]:
            target_type = 1  # mt5.POSITION_TYPE_SELL

    for pos in positions:
        p_dict = pos._asdict()
        ticket = p_dict["ticket"]
        pos_type = p_dict["type"]
        pos_magic = p_dict.get("magic")
        vol = p_dict["volume"]

        # Filter by magic number ONLY if explicitly specified
        if magic is not None and int(pos_magic or 0) != int(magic):
            continue

        # Filter by position type if specified (BUY=0, SELL=1)
        if target_type is not None and pos_type != target_type:
            continue

        # 0 is BUY (Close with SELL), 1 is SELL (Close with BUY)
        close_type = mt5.ORDER_TYPE_SELL if pos_type == 0 else mt5.ORDER_TYPE_BUY
        tick = mt5.symbol_info_tick(broker_symbol)
        if not tick:
            errors.append(f"Failed to get tick price for {broker_symbol}")
            continue

        price = tick.bid if pos_type == 0 else tick.ask
        filling_mode = get_filling_mode(broker_symbol)
        close_magic = int(magic) if magic is not None else int(pos_magic or DEFAULT_MAGIC_NUMBER)

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "position": ticket,
            "symbol": broker_symbol,
            "volume": float(vol),
            "type": close_type,
            "price": float(price),
            "deviation": 20,
            "magic": close_magic,
            "comment": f"MIMIR Close {'BUY' if pos_type == 0 else 'SELL'}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": filling_mode,
        }

        with _exec_lock:
            res = mt5.order_send(request)
        if res and res.retcode == mt5.TRADE_RETCODE_DONE:
            closed_count += 1
            invalidate_mt5_state_cache()
            print(f"[MT5 EXECUTOR SUCCESS] Closed {'BUY' if pos_type == 0 else 'SELL'} Position Ticket #{ticket} ({broker_symbol})")
        else:
            err_msg = res.comment if res else str(mt5.last_error())
            errors.append(f"Ticket #{ticket} ({broker_symbol}) close failed: {err_msg}")

    return {
        "success": closed_count > 0 or len(errors) == 0,
        "closed_count": closed_count,
        "errors": errors,
        "message": f"Closed {closed_count} {position_type or 'ALL'} MT5 position(s) for {broker_symbol}.",
    }


def close_all_mt5_positions(
    magic: Optional[int] = None,
    pnl_filter: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Closes open MT5 positions across ALL symbols (and all magic numbers unless `magic` is specified).
    `pnl_filter`:
      - None / 'ALL': close every open position
      - 'PROFIT': close only profitable positions (profit + swap > 0)
      - 'LOSS': close only losing positions (profit + swap < 0)
    """
    if not initialize_mt5():
        return {"success": False, "closed_count": 0, "total_open": 0, "errors": [], "message": "MT5 Terminal initialization failed."}

    with _exec_lock:
        positions = mt5.positions_get()

    if not positions:
        return {
            "success": True,
            "closed_count": 0,
            "total_open": 0,
            "matched_count": 0,
            "errors": [],
            "message": "No open MT5 positions to close.",
        }

    flt = str(pnl_filter or "ALL").strip().upper()
    if flt not in ("ALL", "PROFIT", "LOSS"):
        return {
            "success": False,
            "closed_count": 0,
            "total_open": len(positions),
            "matched_count": 0,
            "errors": [f"Invalid pnl_filter '{pnl_filter}'. Use ALL, PROFIT, or LOSS."],
            "message": f"Invalid pnl_filter '{pnl_filter}'.",
        }

    closed_count = 0
    matched_count = 0
    errors: List[str] = []
    closed_tickets: List[int] = []

    for pos in positions:
        p_dict = pos._asdict()
        ticket = int(p_dict["ticket"])
        sym = str(p_dict["symbol"])
        pos_type = int(p_dict["type"])
        pos_magic = int(p_dict.get("magic") or 0)
        vol = float(p_dict["volume"])
        net_floating = float(p_dict.get("profit") or 0.0) + float(p_dict.get("swap") or 0.0)

        if magic is not None and pos_magic != int(magic):
            continue
        if flt == "PROFIT" and net_floating <= 0.0:
            continue
        if flt == "LOSS" and net_floating >= 0.0:
            continue

        matched_count += 1
        close_type = mt5.ORDER_TYPE_SELL if pos_type == 0 else mt5.ORDER_TYPE_BUY
        tick = mt5.symbol_info_tick(sym)
        if not tick:
            errors.append(f"#{ticket} ({sym}): failed to get tick price")
            continue

        price = tick.bid if pos_type == 0 else tick.ask
        filling_mode = get_filling_mode(sym)

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "position": ticket,
            "symbol": sym,
            "volume": vol,
            "type": close_type,
            "price": float(price),
            "deviation": 30,
            "magic": pos_magic if pos_magic > 0 else DEFAULT_MAGIC_NUMBER,
            "comment": f"MIMIR Close{flt.title()} {'BUY' if pos_type == 0 else 'SELL'}"[:31],
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": filling_mode,
        }

        with _exec_lock:
            res = mt5.order_send(request)
        if res and res.retcode == mt5.TRADE_RETCODE_DONE:
            closed_count += 1
            closed_tickets.append(ticket)
            invalidate_mt5_state_cache()
            print(f"[MT5 EXECUTOR SUCCESS] Close-{flt} closed {'BUY' if pos_type == 0 else 'SELL'} #{ticket} ({sym}, PnL=${net_floating:+.2f})")
        else:
            err_msg = res.comment if res else str(mt5.last_error())
            errors.append(f"#{ticket} ({sym}): {err_msg}")

    label = {"ALL": "open", "PROFIT": "profitable", "LOSS": "losing"}[flt]
    if matched_count == 0:
        msg = f"No {label} MT5 positions found ({len(positions)} total open)."
    else:
        msg = f"Closed {closed_count}/{matched_count} {label} MT5 position(s)."
        if errors:
            msg += f" {len(errors)} could not close (e.g. market closed): {'; '.join(errors[:5])}"
    return {
        "success": closed_count > 0 or len(errors) == 0,
        "closed_count": closed_count,
        "matched_count": matched_count,
        "total_open": len(positions),
        "pnl_filter": flt,
        "closed_tickets": closed_tickets,
        "errors": errors,
        "message": msg,
    }


def modify_mt5_position(
    ticket: int,
    symbol: str,
    sl_price: Optional[float] = None,
    tp_price: Optional[float] = None,
) -> Dict[str, Any]:
    """Modify SL/TP of an open MT5 position using TRADE_ACTION_SLTP."""
    if not initialize_mt5():
        return {"success": False, "message": "MT5 Terminal initialization failed."}

    broker_symbol = resolve_broker_symbol(symbol)
    if not broker_symbol:
        return {"success": False, "message": f"Broker symbol could not be resolved for {symbol}."}

    positions = mt5.positions_get(ticket=int(ticket))
    if not positions:
        return {"success": False, "message": f"Position #{ticket} not found."}

    pos = positions[0]
    symbol_info = mt5.symbol_info(broker_symbol)
    if symbol_info is None:
        return {"success": False, "message": f"Failed to fetch symbol_info for {broker_symbol}."}

    digits = symbol_info.digits
    new_sl = round(float(sl_price), digits) if sl_price is not None else float(pos.sl)
    new_tp = round(float(tp_price), digits) if tp_price is not None else float(pos.tp)

    tol = 0.5 * (10.0 ** (-digits))
    if abs(new_sl - float(pos.sl)) <= tol and abs(new_tp - float(pos.tp)) <= tol:
        return {"success": True, "skipped": True, "message": "SL/TP unchanged."}

    # Respect broker minimum stop distance
    tick = mt5.symbol_info_tick(broker_symbol)
    if tick is not None and symbol_info.trade_stops_level > 0:
        min_dist = symbol_info.trade_stops_level * symbol_info.point
        is_buy = pos.type == 0
        ref_price = tick.bid if is_buy else tick.ask
        if new_sl > 0:
            if is_buy and (ref_price - new_sl) < min_dist:
                return {"success": False, "message": f"New SL {new_sl} too close to bid {tick.bid}."}
            if not is_buy and (new_sl - ref_price) < min_dist:
                return {"success": False, "message": f"New SL {new_sl} too close to ask {tick.ask}."}

    request = {
        "action": mt5.TRADE_ACTION_SLTP,
        "position": int(ticket),
        "symbol": broker_symbol,
        "sl": new_sl,
        "tp": new_tp,
    }
    with _exec_lock:
        res = mt5.order_send(request)
    if res and res.retcode == mt5.TRADE_RETCODE_DONE:
        invalidate_mt5_state_cache()
        return {
            "success": True,
            "ticket": int(ticket),
            "sl": new_sl,
            "tp": new_tp,
            "message": f"Modified #{ticket} SL={new_sl}, TP={new_tp}",
        }

    err_msg = res.comment if res else str(mt5.last_error())
    return {"success": False, "message": f"Modify #{ticket} failed: {err_msg}"}
