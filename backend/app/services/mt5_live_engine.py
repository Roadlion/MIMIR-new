# backend/app/services/mt5_live_engine.py
"""
MIMIR MT5 Live Execution Engine Service.
Runs autonomous real-time trading loops in background threads, polling MT5 market
data, evaluating strategy signals (such as gold_math_scalper or gold_news_sentiment),
and automatically executing market orders with asymmetric dynamic SL/TP.
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from datetime import datetime, timedelta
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
    resolve_broker_symbol,
    LIVE_TRADING_ENABLED,
    DEFAULT_LOT_SIZE,
    DEFAULT_MAGIC_NUMBER,
)
import backend.app.integration.mt5_executor as mt5_exec
from bong_strats.indicators import OUCalibrator
from bong_strats.strategies.gold.gold_math_scalper import GoldMathScalperStrategy
from bong_strats.strategies.gold.gold_news_sentiment import GoldNewsSentimentStrategy
from bong_strats.strategies.momentum.order_flow_scalper import (
    OrderFlowScalperStrategy,
    ORDER_FLOW_MAGIC,
    generate_trade_uid,
)

logger = logging.getLogger("mimir.mt5_live_engine")

# Global engine state
_engine_lock = threading.Lock()
_engine_running = False
_engine_thread: Optional[threading.Thread] = None

# Strategy magic numbers & comment prefixes for order isolation
STRATEGY_MAGIC_MAP = {
    "gold_math_scalper": 202609,
    "gold_news_sentiment": 202610,
    "order_flow_scalper": ORDER_FLOW_MAGIC,
}
STRATEGY_PREFIX_MAP = {
    "gold_math_scalper": "GM",
    "gold_news_sentiment": "GS",
    "order_flow_scalper": "OF",
}

# Active live configuration
_live_config = {
    "strategy_id": "gold_math_scalper",
    "symbol": "XAUUSD",
    "timeframe": "M1",
    "lot_size": 0.01,
    "poll_interval": 3.0,
    "is_active": False,
    "live_trading_enabled": False,
    "max_open_positions": 1,
    "sl_atr_mult": 1.5,
    "tp_atr_mult": 3.0,
    "enable_mean_exit": True,
    "zscore_exit": 0.20,
    "enable_time_exit": True,
    "max_holding_minutes": 60.0,
    # Multi-strategy concurrent slots & global account risk caps
    "strategy_slots": {
        "gold_math_scalper": {"enabled": True, "timeframe": "M1", "lot_size": 0.01, "max_open_positions": 1},
        "gold_news_sentiment": {"enabled": False, "timeframe": "M15", "lot_size": 0.01, "max_open_positions": 1},
        "order_flow_scalper": {"enabled": False, "timeframe": "M1", "lot_size": 0.01, "max_open_positions": 1},
    },
    "max_total_lots_per_symbol": 0.05,
    "max_total_open_positions": 3,
    "max_daily_floating_loss_usd": 0.0,
}

# Live execution log buffer (recent 100 log lines)
_execution_logs = collections.deque(maxlen=100)

# Local price bar cache (e.g. 150 bars for indicator computation)
_bar_cache = collections.deque(maxlen=150)
_last_signal_time: Optional[str] = None
_last_signal_info: Dict[str, Any] = {}
_last_signals_by_strategy: Dict[str, Dict[str, Any]] = {}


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
    positions = get_mt5_positions(symbol=cfg.get("symbol"))

    return {
        "engine_running": is_running,
        "live_trading_enabled": mt5_exec.LIVE_TRADING_ENABLED,
        "config": cfg,
        "account": account_info,
        "positions": positions,
        "logs": list(_execution_logs),
        "last_signal": _last_signal_info,
        "last_signals_by_strategy": dict(_last_signals_by_strategy),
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


def _live_trading_worker_loop():
    """Main background loop executing trading logic tick-by-tick."""
    global _engine_running, _last_signal_time, _last_signal_info

    log_live_event("MT5 Real-Time Engine starting worker loop...")
    if not initialize_mt5():
        log_live_event("Failed to connect to MT5 terminal during engine startup", "ERROR")
        _engine_running = False
        return

    # Instantiate strategies
    scalper = GoldMathScalperStrategy(mode="static")
    sentiment = GoldNewsSentimentStrategy(mode="static")
    order_flow = OrderFlowScalperStrategy()
    last_sim_sig_bar_time: Dict[str, Any] = {}

    while _engine_running:
        try:
            with _engine_lock:
                cfg = dict(_live_config)

            symbol_raw = cfg.get("symbol", "XAUUSD")
            resolved_symbol = resolve_broker_symbol(symbol_raw)
            poll_interval = float(cfg.get("poll_interval", 3.0))

            # Build active strategy slots (supports multiple simultaneous strategies)
            slots_cfg = cfg.get("strategy_slots") or {}
            active_slots: List[tuple[str, Dict[str, Any]]] = [
                (sid, dict(scfg))
                for sid, scfg in slots_cfg.items()
                if isinstance(scfg, dict) and scfg.get("enabled")
            ]
            if not active_slots:
                fallback_sid = cfg.get("strategy_id", "gold_math_scalper")
                active_slots = [(
                    fallback_sid,
                    {
                        "enabled": True,
                        "timeframe": cfg.get("timeframe", "M1"),
                        "lot_size": float(cfg.get("lot_size", 0.01)),
                        "max_open_positions": int(cfg.get("max_open_positions", 1)),
                    },
                )]

            # Fetch all open positions on this symbol once per cycle
            open_positions = get_mt5_positions(symbol=resolved_symbol)
            rates_cache: Dict[str, pd.DataFrame] = {}

            max_total_lots = float(cfg.get("max_total_lots_per_symbol", 0.05))
            max_total_pos = int(cfg.get("max_total_open_positions", 3))
            max_floating_loss = float(cfg.get("max_daily_floating_loss_usd", 0.0))

            for strategy_id, slot in active_slots:
                tf_str = str(slot.get("timeframe", cfg.get("timeframe", "M1"))).upper()
                lot_size = float(slot.get("lot_size", cfg.get("lot_size", 0.01)))
                max_positions = int(slot.get("max_open_positions", cfg.get("max_open_positions", 1)))
                strat_magic = STRATEGY_MAGIC_MAP.get(strategy_id, DEFAULT_MAGIC_NUMBER)
                strat_prefix = STRATEGY_PREFIX_MAP.get(strategy_id, "MM")

                # Cache OHLCV bars per timeframe within this cycle
                if tf_str not in rates_cache:
                    tf_const = _get_mt5_timeframe_constant(tf_str)
                    rates = mt5.copy_rates_from_pos(resolved_symbol, tf_const, 0, 100)
                    if rates is None or len(rates) < 30:
                        log_live_event(f"Insufficient rates returned for {resolved_symbol} ({tf_str})", "WARNING")
                        continue
                    df_tf = pd.DataFrame(rates)
                    df_tf['datetime'] = pd.to_datetime(df_tf['time'], unit='s', utc=True)
                    df_tf.set_index('datetime', inplace=True)
                    rates_cache[tf_str] = df_tf

                df = rates_cache[tf_str]

                # Isolate open positions strictly by this strategy's magic number
                strat_positions = [p for p in open_positions if int(p.get("magic") or 0) == strat_magic]
                current_longs = [p for p in strat_positions if p.get("type") in ("BUY", 0)]
                current_shorts = [p for p in strat_positions if p.get("type") in ("SELL", 1)]

                # Compute strategy signals
                current_price = float(df['close'].iloc[-1])
                atr_series = df['high'].iloc[-14:] - df['low'].iloc[-14:]
                atr_val = float(atr_series.mean()) if len(df) >= 14 else 5.0
                if atr_val <= 0 or np.isnan(atr_val):
                    atr_val = 5.0

                # -------------------------------------------------------------
                # Active Position Surveillance: Mean-Reversion Target & Time Exits
                # -------------------------------------------------------------
                if strat_positions and strategy_id == "gold_math_scalper":
                    enable_mean_exit = cfg.get("enable_mean_exit", True)
                    zscore_exit_thresh = float(cfg.get("zscore_exit", 0.20))
                    enable_time_exit = cfg.get("enable_time_exit", True)
                    max_holding_mins = float(cfg.get("max_holding_minutes", 60.0))

                    log_close = np.log(df['close'].where(df['close'] > 0, np.nan)).values
                    calibrator = OUCalibrator()
                    lookback = min(40, len(log_close) - 1)
                    win = log_close[-lookback:]
                    th, mu, sg = calibrator.calibrate(win)
                    cur_zscore = calibrator.zscore(log_close[-1], mu, sg, th, sample_std=np.std(win))

                    for pos in list(strat_positions):
                        is_buy = pos.get("type") in ("BUY", 0)
                        entry_p = float(pos.get("price_open", current_price))
                        ticket = pos.get("ticket")
                        profit = float(pos.get("profit", 0.0))

                        open_epoch = pos.get("open_time_epoch")
                        elapsed_mins = (time.time() - open_epoch) / 60.0 if (open_epoch and open_epoch > 0) else 0.0

                        hit_mean_reversion = False
                        if enable_mean_exit:
                            if is_buy and cur_zscore >= -zscore_exit_thresh and current_price > entry_p:
                                hit_mean_reversion = True
                            elif not is_buy and cur_zscore <= zscore_exit_thresh and current_price < entry_p:
                                hit_mean_reversion = True

                        hit_time_limit = False
                        if enable_time_exit and elapsed_mins >= max_holding_mins:
                            hit_time_limit = True

                        if hit_mean_reversion or hit_time_limit:
                            exit_type = "CLOSE_LONG" if is_buy else "CLOSE_SHORT"
                            if hit_mean_reversion:
                                exit_msg = f"Mean-Reversion Fair Equilibrium reached (Z={cur_zscore:+.2f}, Profit=+${profit:.2f})"
                            else:
                                exit_msg = f"Max Holding Time expired ({elapsed_mins:.1f}m >= {max_holding_mins:.0f}m limit, Profit=${profit:+.2f})"

                            log_live_event(f"[EXIT TRIGGERED] {exit_type} #{ticket} (magic={strat_magic}) - {exit_msg}")
                            if mt5_exec.LIVE_TRADING_ENABLED:
                                c_res = close_mt5_positions(
                                    ticker=resolved_symbol,
                                    magic=strat_magic,
                                    position_type="BUY" if is_buy else "SELL",
                                )
                                if c_res.get("success"):
                                    log_live_event(f"SUCCESS: Closed position #{ticket} - {exit_msg}")
                                    open_positions = [p for p in open_positions if p.get("ticket") != ticket]
                                    strat_positions = [p for p in strat_positions if p.get("ticket") != ticket]
                                    current_longs = [p for p in strat_positions if p.get("type") in ("BUY", 0)]
                                    current_shorts = [p for p in strat_positions if p.get("type") in ("SELL", 1)]
                                else:
                                    log_live_event(f"FAILED to close position #{ticket}: {c_res.get('message')}", "ERROR")

                action = None
                reason = ""
                trend_regime = "NEUTRAL"

                # Compute macro trend regime (EMA50 vs EMA200)
                if len(df) >= 30:
                    close_s = df['close']
                    ema_50 = float(close_s.ewm(span=min(50, len(df)), adjust=False).mean().iloc[-1])
                    ema_200 = float(close_s.ewm(span=min(150, len(df)), adjust=False).mean().iloc[-1])
                    if current_price < ema_50 and ema_50 <= ema_200 * 1.002:
                        trend_regime = "BEAR"
                    elif current_price > ema_50 and ema_50 >= ema_200 * 0.998:
                        trend_regime = "BULL"

                if strategy_id == "gold_math_scalper":
                    result = scalper.generate_signals(df)
                    if isinstance(result, pd.Series):
                        sig = int(result.iloc[-1]) if not result.empty else 0
                    elif isinstance(result, pd.DataFrame):
                        sig = int(result['signal'].iloc[-1]) if 'signal' in result.columns and not result.empty else 0
                    elif isinstance(result, dict):
                        raw_sig = result.get("signal", pd.Series(0, index=df.index))
                        sig = int(raw_sig.iloc[-1]) if not raw_sig.empty else 0
                    else:
                        sig = 0

                    sig_info = {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "strategy": "Gold Math Scalper",
                        "timeframe": tf_str,
                        "price": current_price,
                        "signal": sig,
                        "regime": f"OU_{trend_regime}",
                        "atr": round(atr_val, 2),
                    }
                    _last_signals_by_strategy[strategy_id] = sig_info
                    _last_signal_info = sig_info

                    if sig == 1 and len(current_longs) < max_positions:
                        action = "OPEN_LONG"
                        reason = f"OU Mean-Reversion Oversold Dip ({trend_regime} Defense Active, Price: {current_price})"
                    elif sig == -1 and len(current_shorts) < max_positions:
                        action = "OPEN_SHORT"
                        reason = f"OU Mean-Reversion Overbought Peak ({trend_regime} Defense Active, Price: {current_price})"

                elif strategy_id == "gold_news_sentiment":
                    result = sentiment.generate_signals(df)
                    if isinstance(result, pd.Series):
                        sig = int(result.iloc[-1]) if not result.empty else 0
                    elif isinstance(result, pd.DataFrame):
                        sig = int(result['signal'].iloc[-1]) if 'signal' in result.columns and not result.empty else 0
                    elif isinstance(result, dict):
                        raw_sig = result.get("signal", pd.Series(0, index=df.index))
                        sig = int(raw_sig.iloc[-1]) if not raw_sig.empty else 0
                    else:
                        sig = 0

                    sig_info = {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "strategy": "Gold News Sentiment",
                        "timeframe": tf_str,
                        "price": current_price,
                        "signal": sig,
                        "regime": f"SENT_{trend_regime}",
                        "atr": round(atr_val, 2),
                    }
                    _last_signals_by_strategy[strategy_id] = sig_info
                    _last_signal_info = sig_info

                    if sig == 1 and len(current_longs) < max_positions:
                        action = "OPEN_LONG"
                        reason = f"Bullish Macro / Sentiment Surge (Price: {current_price})"
                    elif sig == -1 and len(current_shorts) < max_positions:
                        action = "OPEN_SHORT"
                        reason = f"Bearish Macro / Sentiment Breakdown (Price: {current_price})"

                elif strategy_id == "order_flow_scalper":
                    result = order_flow.generate_signals(df)
                    sig = int(result["signal"].iloc[-1]) if "signal" in result.columns and not result.empty else 0
                    bvc_imb = float(result["imbalance"].iloc[-1]) if "imbalance" in result.columns and not result.empty else 0.0
                    vol_rat = float(result["vol_ratio"].iloc[-1]) if "vol_ratio" in result.columns and not result.empty else 1.0

                    tick_eval = {"passed": True, "mode": "IDLE", "imbalance": 0.0, "spread_ratio": 1.0, "reason": ""}
                    if sig != 0 and mt5 is not None:
                        try:
                            ticks = mt5.copy_ticks_from(
                                resolved_symbol,
                                datetime.now() - timedelta(seconds=90),
                                500,
                                mt5.COPY_TICKS_ALL,
                            )
                            tick_eval = order_flow.evaluate_live_ticks(ticks, sig)
                        except Exception as tick_err:
                            tick_eval = {"passed": True, "mode": "TICK_ERR_FALLBACK", "imbalance": 0.0, "spread_ratio": 1.0, "reason": str(tick_err)}

                    sig_info = {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "strategy": "Order-Flow Momentum Sweep",
                        "timeframe": tf_str,
                        "price": current_price,
                        "signal": sig if tick_eval["passed"] else 0,
                        "regime": f"OF_{tick_eval['mode']}",
                        "atr": round(atr_val, 2),
                        "bvc_imbalance": round(bvc_imb, 3),
                        "vol_ratio": round(vol_rat, 2),
                        "tick_imbalance": tick_eval["imbalance"],
                    }
                    _last_signals_by_strategy[strategy_id] = sig_info
                    _last_signal_info = sig_info

                    if sig != 0 and not tick_eval["passed"]:
                        log_live_event(f"[ORDER-FLOW VETO] Signal {sig} skipped: {tick_eval['reason']}")
                    elif sig == 1 and len(current_longs) < max_positions:
                        action = "OPEN_LONG"
                        reason = f"Order-Flow Buy Sweep (BVC={bvc_imb:+.2f}, Vol={vol_rat:.1f}x, {tick_eval['reason']})"
                    elif sig == -1 and len(current_shorts) < max_positions:
                        action = "OPEN_SHORT"
                        reason = f"Order-Flow Sell Sweep (BVC={bvc_imb:+.2f}, Vol={vol_rat:.1f}x, {tick_eval['reason']})"

                # Execution logic if action is triggered
                if action:
                    # Global Account Risk Guard across all strategies
                    total_lots_open = sum(float(p.get("volume", 0.0)) for p in open_positions)
                    total_floating_pnl = sum(float(p.get("profit", 0.0)) for p in open_positions)

                    risk_block_reason = None
                    if len(open_positions) >= max_total_pos:
                        risk_block_reason = f"Global max open positions reached ({len(open_positions)} >= {max_total_pos})"
                    elif (total_lots_open + lot_size) > max_total_lots + 1e-9:
                        risk_block_reason = f"Global max symbol lots exceeded ({total_lots_open + lot_size:.2f} > {max_total_lots:.2f})"
                    elif max_floating_loss > 0 and total_floating_pnl <= -max_floating_loss:
                        risk_block_reason = f"Global floating loss guard triggered (${total_floating_pnl:.2f} <= -${max_floating_loss:.2f})"

                    if risk_block_reason:
                        log_live_event(f"[GLOBAL RISK GUARD] Blocked {strategy_id} {action}: {risk_block_reason}", "WARNING")
                        continue

                    trade_uid = generate_trade_uid(strat_prefix)

                    if trend_regime == "BEAR":
                        if action == "OPEN_SHORT":
                            sl_pct = (atr_val * 1.2 / current_price) * 100.0
                            tp_pct = (atr_val * 3.5 / current_price) * 100.0
                        else:
                            sl_pct = (atr_val * 1.2 / current_price) * 100.0
                            tp_pct = (atr_val * 1.8 / current_price) * 100.0
                    elif trend_regime == "BULL":
                        if action == "OPEN_LONG":
                            sl_pct = (atr_val * 1.2 / current_price) * 100.0
                            tp_pct = (atr_val * 3.5 / current_price) * 100.0
                        else:
                            sl_pct = (atr_val * 1.2 / current_price) * 100.0
                            tp_pct = (atr_val * 1.8 / current_price) * 100.0
                    else:
                        sl_pct = (atr_val * 1.5 / current_price) * 100.0
                        tp_pct = (atr_val * 2.5 / current_price) * 100.0

                    cur_bar_time = df['time'].iloc[-1] if 'time' in df.columns else None

                    if mt5_exec.LIVE_TRADING_ENABLED:
                        log_live_event(f"[SIGNAL DETECTED] [{strategy_id}] {action} on {resolved_symbol} [ID={trade_uid}, magic={strat_magic}] - {reason}")
                        order_res = send_mt5_order(
                            ticker=resolved_symbol,
                            action=action,
                            volume=lot_size,
                            sl_pct=sl_pct,
                            tp_pct=tp_pct,
                            magic=strat_magic,
                            comment=trade_uid,
                        )
                        if order_res.get("success"):
                            log_live_event(
                                f"SUCCESS: Order filled! Ticket #{order_res.get('ticket')} | "
                                f"Strat={strategy_id} | TradeID={trade_uid} | Magic={strat_magic} | {action} {lot_size} lots"
                            )
                            open_positions = get_mt5_positions(symbol=resolved_symbol)
                        else:
                            log_live_event(f"ORDER FAILED [{strategy_id}]: {order_res.get('message')}", "ERROR")
                    else:
                        if last_sim_sig_bar_time.get(strategy_id) != cur_bar_time:
                            log_live_event(f"[SIGNAL DETECTED] [{strategy_id}] {action} on {resolved_symbol} [ID={trade_uid}] - {reason}")
                            log_live_event(f"[SIMULATION MODE] Signal received for {strategy_id} but LIVE_TRADING_ENABLED is False. No order placed.")
                            last_sim_sig_bar_time[strategy_id] = cur_bar_time

        except Exception as e:
            log_live_event(f"Exception in live loop: {e}", "ERROR")

        time.sleep(poll_interval)

    log_live_event("MT5 Real-Time Engine worker loop exited cleanly.")


def start_live_engine() -> Dict[str, Any]:
    global _engine_running, _engine_thread
    with _engine_lock:
        if _engine_running:
            return {"success": False, "message": "Engine is already running."}
        _engine_running = True
        _live_config["is_active"] = True
        _engine_thread = threading.Thread(target=_live_trading_worker_loop, daemon=True)
        _engine_thread.start()
        log_live_event("MT5 Live Engine started by user.")
        return {"success": True, "message": "MT5 Real-Time Trading Engine started."}


def stop_live_engine() -> Dict[str, Any]:
    global _engine_running
    with _engine_lock:
        if not _engine_running:
            return {"success": False, "message": "Engine is not running."}
        _engine_running = False
        _live_config["is_active"] = False
        log_live_event("MT5 Live Engine stop requested by user.")
        return {"success": True, "message": "MT5 Real-Time Trading Engine stopping..."}
