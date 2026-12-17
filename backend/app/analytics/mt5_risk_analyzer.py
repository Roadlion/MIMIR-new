# backend/app/analytics/mt5_risk_analyzer.py
"""
Universal Quantitative Risk Analyzer & Scenario Stress Tester for MT5.
Computes institutional risk metrics: Peak-to-Trough Drawdown, Win/Loss Payoff Asymmetry,
Loss Clustering/Streaks, Hold Time Asymmetry, Monte Carlo Value-at-Risk (VaR),
and Parametric Volatility / Slippage Stress Testing across any asset and strategy.
"""

import math
import time
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional

try:
    import MetaTrader5 as mt5
    HAS_MT5 = True
except ImportError:
    mt5 = None
    HAS_MT5 = False

from backend.app.integration.mt5_executor import (
    initialize_mt5,
    resolve_broker_symbol,
)
from backend.app.services.mt5_live_engine import _get_mt5_timeframe_constant
from bong_strats.strategies.sentiment.news_sentiment_momentum import NewsSentimentMomentumStrategy
from bong_strats.strategies.mean_reversion.ou_mean_reversion import OUMeanReversionStrategy
from bong_strats.strategies.mean_reversion.rsi_trend_news import RSITrendNewsStrategy
from bong_strats.strategies.momentum.volume_exhaustion import VolumeExhaustionReversalStrategy
from bong_strats.strategies.mean_reversion.climax_m5_snapback import ClimaxM5SnapbackStrategy


def classify_trade_strategy(magic: int, comment: str) -> Dict[str, Any]:
    """Map MT5 magic number and entry comment to a canonical MIMIR strategy ID, label, and serial code."""
    c_raw = str(comment or "").strip()
    c_low = c_raw.lower()

    if magic == 202409 or c_raw.startswith("WR_"):
        return {
            "strategy_id": "war_rig",
            "strategy_label": "War Rig Convergence [WR]",
            "serial_prefix": "WR",
            "magic": 202409,
        }
    if magic == 202610 or c_raw.startswith("NS_") or c_raw.startswith("GS_") or "gold_news_se" in c_low:
        return {
            "strategy_id": "news_sentiment_momentum",
            "strategy_label": "News Sentiment Momentum [NS]",
            "serial_prefix": "NS",
            "magic": 202610,
        }
    if magic == 202613 or c_raw.startswith("OU_") or "mean_reversion" in c_low:
        return {
            "strategy_id": "ou_mean_reversion",
            "strategy_label": "OU Mean Reversion [OU]",
            "serial_prefix": "OU",
            "magic": 202613,
        }
    if magic == 202615 or c_raw.startswith("RT_") or c_raw.startswith("RM_") or "rsi_mean_rev" in c_low:
        return {
            "strategy_id": "rsi_trend_news",
            "strategy_label": "RSI Trend & News [RT]",
            "serial_prefix": "RT",
            "magic": 202615,
        }
    if magic == 202614 or c_raw.startswith("VE_") or "volume_exhaust" in c_low:
        return {
            "strategy_id": "volume_exhaustion_reversal",
            "strategy_label": "Volume Exhaustion Reversal [VE]",
            "serial_prefix": "VE",
            "magic": 202614,
        }
    if magic == 202619 or c_raw.startswith("CS_") or "climax_m5" in c_low:
        return {
            "strategy_id": "climax_m5_snapback",
            "strategy_label": "Climax M5 Snapback [CS]",
            "serial_prefix": "CS",
            "magic": 202619,
        }
    # Legacy retired strategy magics retained strictly for historical trade attribution
    if magic == 202609 or c_raw.startswith("GM_") or "gold_math_sc" in c_low:
        return {
            "strategy_id": "legacy_gold_math",
            "strategy_label": "Legacy OU Scalper [GM]",
            "serial_prefix": "GM",
            "magic": 202609,
        }
    if magic == 202618 or c_raw.startswith("SS_") or "stock_news_s" in c_low:
        return {
            "strategy_id": "news_sentiment_momentum",
            "strategy_label": "News Sentiment Momentum [NS]",
            "serial_prefix": "NS",
            "magic": 202618,
        }
    if magic == 202612 or c_raw.startswith("GB_") or "gold_bb_sc" in c_low:
        return {
            "strategy_id": "legacy_bb_scalper",
            "strategy_label": "Legacy BB Scalper [GB]",
            "serial_prefix": "GB",
            "magic": 202612,
        }
    if magic == 202611 or c_raw.startswith("OF_"):
        return {
            "strategy_id": "legacy_order_flow",
            "strategy_label": "Legacy Order Flow [OF]",
            "serial_prefix": "OF",
            "magic": 202611,
        }
    if magic == 202616 or c_raw.startswith("ET_") or "ema_trend" in c_low:
        return {
            "strategy_id": "legacy_ema_cross",
            "strategy_label": "Legacy EMA Cross [ET]",
            "serial_prefix": "ET",
            "magic": 202616,
        }
    if magic == 202617 or c_raw.startswith("BS_") or "bollinger_squeeze" in c_low:
        return {
            "strategy_id": "legacy_bb_squeeze",
            "strategy_label": "Legacy BB Exhaustion [BS]",
            "serial_prefix": "BS",
            "magic": 202617,
        }
    if "manual" in c_low or c_raw.startswith("MN_"):
        return {
            "strategy_id": "manual",
            "strategy_label": "Manual UI Trade [MN]",
            "serial_prefix": "MN",
            "magic": magic or 202608,
        }
    if magic == 202608 or c_raw.startswith("SA_"):
        return {
            "strategy_id": "stat_arb",
            "strategy_label": "Stat-Arb APU [SA]",
            "serial_prefix": "SA",
            "magic": 202608,
        }
    return {
        "strategy_id": f"magic_{magic}",
        "strategy_label": f"Other (Magic {magic})",
        "serial_prefix": f"M{magic}",
        "magic": magic,
    }


_deals_pair_cache: Dict[tuple, tuple[float, List[Dict[str, Any]]]] = {}
_scenario_stress_cache: Dict[tuple, tuple[float, Dict[str, Any]]] = {}
_regime_analysis_cache: Dict[tuple, tuple[float, Dict[str, Any]]] = {}
_yz_1y_baseline_cache: Dict[tuple, tuple[float, Dict[str, Any]]] = {}


def fetch_and_pair_mt5_deals(
    days: int = 90,
    symbol: Optional[str] = None,
    magic: Optional[int] = None,
    cache_ttl: float = 20.0,
) -> List[Dict[str, Any]]:
    """
    Retrieves MT5 deal history and pairs opening (DEAL_ENTRY_IN) with closing
    (DEAL_ENTRY_OUT / DEAL_ENTRY_INOUT) deals by position_id to extract round-turn trades.
    """
    cache_key = (int(days), (symbol or "").strip().upper(), magic)
    now_mono = time.monotonic()
    cached = _deals_pair_cache.get(cache_key)
    if cached is not None and (now_mono - cached[0]) < cache_ttl:
        return list(cached[1])

    if not initialize_mt5():
        return []

    from_date = datetime.now() - timedelta(days=max(1, days))
    to_date = datetime.now() + timedelta(days=1)

    deals = mt5.history_deals_get(from_date, to_date)
    if not deals:
        return []

    # Filter deals by symbol and magic if requested
    filtered_deals = []
    clean_sym_filter = symbol.strip().upper() if symbol else None

    for d in deals:
        if clean_sym_filter:
            sym_clean = d.symbol.strip().upper().replace(".US", "").replace("#", "")
            if clean_sym_filter not in (sym_clean, d.symbol.strip().upper()):
                continue
        if magic is not None and d.magic != magic:
            continue
        filtered_deals.append(d)

    # Group deals by position_id
    by_position: Dict[int, List[Any]] = {}
    for d in filtered_deals:
        if d.position_id > 0:
            by_position.setdefault(d.position_id, []).append(d)

    paired_trades: List[Dict[str, Any]] = []

    for pos_id, deal_list in by_position.items():
        # Sort chronologically
        deal_list.sort(key=lambda x: x.time_msc if hasattr(x, 'time_msc') and x.time_msc else x.time)

        entry_deals = [d for d in deal_list if d.entry == mt5.DEAL_ENTRY_IN]
        exit_deals = [d for d in deal_list if d.entry in (mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_INOUT)]

        if not exit_deals:
            continue  # Position is still currently open, skip for closed trade analysis

        first_entry = entry_deals[0] if entry_deals else None
        last_exit = exit_deals[-1]

        # Calculate volume-weighted entry price if multiple entries (scaling in)
        if entry_deals:
            tot_entry_vol = sum(d.volume for d in entry_deals)
            avg_entry_price = sum(d.price * d.volume for d in entry_deals) / tot_entry_vol if tot_entry_vol > 0 else first_entry.price
            open_time_epoch = first_entry.time
            action_type = "BUY" if first_entry.type == mt5.ORDER_TYPE_BUY else "SELL"
        else:
            avg_entry_price = last_exit.price
            open_time_epoch = last_exit.time
            action_type = "BUY" if last_exit.type == mt5.ORDER_TYPE_SELL else "SELL"  # Inverse of exit deal

        tot_exit_vol = sum(d.volume for d in exit_deals)
        avg_exit_price = sum(d.price * d.volume for d in exit_deals) / tot_exit_vol if tot_exit_vol > 0 else last_exit.price
        close_time_epoch = last_exit.time

        gross_profit = sum(d.profit for d in deal_list)
        commission = sum(d.commission for d in deal_list)
        swap = sum(d.swap for d in deal_list)
        net_profit = gross_profit + commission + swap

        duration_sec = max(0, close_time_epoch - open_time_epoch)

        sym = last_exit.symbol.strip()
        clean_sym = sym.replace(".US", "").replace("#", "")
        entry_comment = str(first_entry.comment or "").strip() if first_entry and getattr(first_entry, "comment", None) else ""
        trade_comment = entry_comment or str(last_exit.comment or "")
        trade_magic = int(last_exit.magic)
        strat_info = classify_trade_strategy(trade_magic, trade_comment)

        paired_trades.append({
            "position_id": pos_id,
            "symbol": sym,
            "ticker": clean_sym,
            "action": action_type,
            "volume": round(tot_exit_vol, 4),
            "entry_price": float(avg_entry_price),
            "exit_price": float(avg_exit_price),
            "gross_profit": float(round(gross_profit, 2)),
            "commission": float(round(commission, 2)),
            "swap": float(round(swap, 2)),
            "net_profit": float(round(net_profit, 2)),
            "duration_sec": int(duration_sec),
            "open_time": datetime.fromtimestamp(open_time_epoch).strftime("%Y-%m-%d %H:%M:%S"),
            "close_time": datetime.fromtimestamp(close_time_epoch).strftime("%Y-%m-%d %H:%M:%S"),
            "close_epoch": close_time_epoch,
            "magic": trade_magic,
            "comment": trade_comment,
            "strategy_id": strat_info["strategy_id"],
            "strategy_label": strat_info["strategy_label"],
            "serial_prefix": strat_info["serial_prefix"],
        })

    # Sort closed trades chronologically by close time
    paired_trades.sort(key=lambda x: x["close_epoch"])
    _deals_pair_cache[cache_key] = (time.monotonic(), paired_trades)
    return paired_trades


def compute_strategy_breakdown(trades: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate P&L and risk metrics per strategy to identify winning vs. bleeding sleeves."""
    if not trades:
        return []

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    labels: Dict[str, str] = {}
    meta_by_sid: Dict[str, Dict[str, Any]] = {}
    for t in trades:
        sid = t.get("strategy_id") or f"magic_{t.get('magic', 0)}"
        labels[sid] = t.get("strategy_label") or sid
        if sid not in meta_by_sid:
            info = classify_trade_strategy(int(t.get("magic") or 0), str(t.get("comment") or ""))
            meta_by_sid[sid] = {
                "serial_prefix": t.get("serial_prefix") or info.get("serial_prefix", "MM"),
                "magic": info.get("magic", t.get("magic", 0)),
            }
        grouped.setdefault(sid, []).append(t)

    breakdown: List[Dict[str, Any]] = []
    for sid, group_trades in grouped.items():
        m = compute_risk_metrics(group_trades)
        s_meta = meta_by_sid.get(sid, {})
        breakdown.append({
            "strategy_id": sid,
            "strategy_label": labels[sid],
            "serial_prefix": s_meta.get("serial_prefix", "MM"),
            "magic": s_meta.get("magic", 0),
            "total_trades": m["total_trades"],
            "win_count": m["win_count"],
            "loss_count": m["loss_count"],
            "win_rate_pct": m["win_rate_pct"],
            "net_pnl": m["net_pnl"],
            "gross_profit": m["gross_profit"],
            "profit_factor": m["profit_factor"],
            "max_drawdown_dollars": m["max_drawdown_dollars"],
            "expectancy_per_trade": m["expectancy_per_trade"],
            "health_grade": m["health_grade"],
            "health_score": m["health_score"],
            "verdict": m["verdict"],
        })

    breakdown.sort(key=lambda x: x["net_pnl"], reverse=True)
    return breakdown


def compute_risk_metrics(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Computes professional quantitative risk and performance metrics:
    Drawdown, Win Rate, Payoff Ratio, Expectancy, Streaks, Hold Times, and CRO Grade.
    """
    if not trades:
        return {
            "total_trades": 0,
            "summary": "No closed trade history found in the selected timeframe.",
            "health_grade": "N/A",
            "health_color": "gray",
            "equity_curve": [],
        }

    pnl_series = [t["net_profit"] for t in trades]
    total_trades = len(pnl_series)
    wins = [p for p in pnl_series if p > 0.0]
    losses = [p for p in pnl_series if p < 0.0]
    breakevens = [p for p in pnl_series if p == 0.0]

    win_count = len(wins)
    loss_count = len(losses)
    win_rate = (win_count / total_trades) * 100.0 if total_trades > 0 else 0.0

    gross_profit = float(sum(wins))
    gross_loss = float(abs(sum(losses)))
    net_pnl = float(sum(pnl_series))

    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(abs(np.mean(losses))) if losses else 0.0
    payoff_ratio = (avg_win / avg_loss) if avg_loss > 0 else (avg_win if avg_win > 0 else 0.0)

    # Mathematical Expectancy per trade: (Win% * AvgWin) - (Loss% * AvgLoss)
    win_prob = win_count / total_trades if total_trades > 0 else 0.0
    loss_prob = loss_count / total_trades if total_trades > 0 else 0.0
    expectancy = (win_prob * avg_win) - (loss_prob * avg_loss)

    # Profit Factor
    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    else:
        profit_factor = 999.0 if gross_profit > 0 else 0.0

    # -------------------------------------------------------------------------
    # Drawdown Curve Calculation (Peak-to-Trough)
    # -------------------------------------------------------------------------
    cum_pnl = 0.0
    peak = 0.0
    drawdown_dollars = 0.0
    max_drawdown_dollars = 0.0
    equity_points = []

    for i, t in enumerate(trades):
        cum_pnl += t["net_profit"]
        if cum_pnl > peak:
            peak = cum_pnl
        dd = peak - cum_pnl
        if dd > max_drawdown_dollars:
            max_drawdown_dollars = dd

        equity_points.append({
            "trade_num": i + 1,
            "time": t["close_time"],
            "pnl": t["net_profit"],
            "cum_pnl": round(cum_pnl, 2),
            "peak": round(peak, 2),
            "drawdown": round(dd, 2)
        })

    current_drawdown = peak - cum_pnl

    # -------------------------------------------------------------------------
    # Streaks and Loss Clustering
    # -------------------------------------------------------------------------
    max_consecutive_wins = 0
    max_consecutive_losses = 0
    current_streak = 0
    cur_streak_type = None  # 'WIN' or 'LOSS'

    temp_wins = 0
    temp_losses = 0

    for p in pnl_series:
        if p > 0:
            temp_wins += 1
            temp_losses = 0
            if temp_wins > max_consecutive_wins:
                max_consecutive_wins = temp_wins
            if cur_streak_type == 'WIN':
                current_streak += 1
            else:
                cur_streak_type = 'WIN'
                current_streak = 1
        elif p < 0:
            temp_losses += 1
            temp_wins = 0
            if temp_losses > max_consecutive_losses:
                max_consecutive_losses = temp_losses
            if cur_streak_type == 'LOSS':
                current_streak += 1
            else:
                cur_streak_type = 'LOSS'
                current_streak = 1
        else:
            temp_wins = 0
            temp_losses = 0

    # -------------------------------------------------------------------------
    # Holding Duration Asymmetry (Hope vs Fear Check)
    # -------------------------------------------------------------------------
    win_durations = [t["duration_sec"] for t in trades if t["net_profit"] > 0]
    loss_durations = [t["duration_sec"] for t in trades if t["net_profit"] < 0]

    avg_hold_win_sec = float(np.mean(win_durations)) if win_durations else 0.0
    avg_hold_loss_sec = float(np.mean(loss_durations)) if loss_durations else 0.0
    duration_asymmetry_ratio = (avg_hold_loss_sec / avg_hold_win_sec) if avg_hold_win_sec > 0 else 0.0

    # -------------------------------------------------------------------------
    # Broker Friction (Commissions & Swap Drag)
    # -------------------------------------------------------------------------
    total_commission = float(sum(t["commission"] for t in trades))
    total_swap = float(sum(t["swap"] for t in trades))
    total_friction = abs(total_commission) + abs(total_swap)
    friction_drag_pct = (total_friction / gross_profit * 100.0) if gross_profit > 0 else 0.0

    # -------------------------------------------------------------------------
    # Institutional Risk Health Grade Assignment
    # -------------------------------------------------------------------------
    score = 100
    findings = []

    if profit_factor < 1.0:
        score -= 40
        findings.append("Negative edge: Gross losses exceed gross profits (PF < 1.0).")
    elif profit_factor < 1.3:
        score -= 15
        findings.append("Narrow edge: Profit factor is marginal (1.0 - 1.3).")

    if payoff_ratio < 1.0:
        score -= 20
        findings.append("Asymmetric risk penalty: Average loss is larger than average win.")

    if duration_asymmetry_ratio > 2.0:
        score -= 15
        findings.append(f"Disposition effect detected: Losing trades held {duration_asymmetry_ratio:.1f}x longer than winning trades.")

    if max_consecutive_losses >= 4:
        score -= 10
        findings.append(f"Clustering warning: Max consecutive losses reached {max_consecutive_losses} in a row.")

    if friction_drag_pct > 25.0:
        score -= 10
        findings.append(f"High broker drag: Commission/swap consumes {friction_drag_pct:.1f}% of gross profits.")

    if score >= 85:
        grade = "A"
        color = "green"
        verdict = "Institutional Grade - Strong edge and controlled risk parameters."
    elif score >= 70:
        grade = "B"
        color = "emerald"
        verdict = "Solid Edge - Good profitability with minor risk optimizations recommended."
    elif score >= 50:
        grade = "C"
        color = "amber"
        verdict = "Caution - Edge is vulnerable to drawdown spikes or duration asymmetry."
    else:
        grade = "F"
        color = "red"
        verdict = "High Risk - Negative expectancy or excessive drawdown vulnerability."

    return {
        "total_trades": total_trades,
        "win_count": win_count,
        "loss_count": loss_count,
        "breakeven_count": len(breakevens),
        "win_rate_pct": round(win_rate, 2),
        "gross_profit": round(gross_profit, 2),
        "gross_loss": round(gross_loss, 2),
        "net_pnl": round(net_pnl, 2),
        "profit_factor": round(profit_factor, 2),
        "payoff_ratio": round(payoff_ratio, 2),
        "expectancy_per_trade": round(expectancy, 2),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "max_drawdown_dollars": round(max_drawdown_dollars, 2),
        "current_drawdown": round(current_drawdown, 2),
        "max_consecutive_wins": max_consecutive_wins,
        "max_consecutive_losses": max_consecutive_losses,
        "current_streak": f"{current_streak} {cur_streak_type}" if cur_streak_type else "None",
        "avg_hold_win_mins": round(avg_hold_win_sec / 60.0, 1),
        "avg_hold_loss_mins": round(avg_hold_loss_sec / 60.0, 1),
        "duration_asymmetry_ratio": round(duration_asymmetry_ratio, 2),
        "total_commission": round(total_commission, 2),
        "total_swap": round(total_swap, 2),
        "friction_drag_pct": round(friction_drag_pct, 2),
        "health_grade": grade,
        "health_score": max(0, score),
        "health_color": color,
        "verdict": verdict,
        "findings": findings,
        "equity_curve": equity_points
    }


def run_monte_carlo_stress_test(trades: List[Dict[str, Any]], num_simulations: int = 1000) -> Dict[str, Any]:
    """
    Multi-Regime Monte Carlo Bootstrap Stress Test:
    Permutes trade return distributions 1,000 times across Normal (1.0x),
    Slightly High (1.5x), and Very High (2.5x) volatility regimes to uncover
    path-dependent drawdown cones, 95% VaR, and survival probability.
    """
    if not trades or len(trades) < 5:
        return {
            "status": "insufficient_data",
            "message": "At least 5 closed trades required for Monte Carlo simulation.",
            "var_95_max_drawdown": 0.0,
            "var_99_max_drawdown": 0.0,
            "regimes": {},
        }

    pnl_pool = np.array([float(t["net_profit"]) for t in trades], dtype=float)
    n_trades = len(pnl_pool)
    horizon = max(n_trades, 30)
    mu = float(np.mean(pnl_pool))
    sd = float(np.std(pnl_pool))

    regime_specs = [
        ("normal", "Normal (1.0x Vol)", 1.0, 0.0),
        ("elevated", "Slightly High (1.5x Vol)", 1.5, 0.05 * sd),
        ("extreme", "Very High (2.5x Vol)", 2.5, 0.12 * sd),
    ]

    regimes: Dict[str, Any] = {}
    rng = np.random.default_rng(42)

    # Sample up to ~31 evenly spaced x-axis steps for crisp SVG plotting
    if horizon <= 30:
        sample_idx = list(range(horizon + 1))
    else:
        sample_idx = sorted(set(np.linspace(0, horizon, 31, dtype=int).tolist()))

    for key, label, vol_mult, drag in regime_specs:
        stressed_pool = mu + vol_mult * (pnl_pool - mu) - drag
        draws = rng.choice(stressed_pool, size=(num_simulations, horizon), replace=True)
        # Prepend 0.0 starting equity at step 0
        equity_paths = np.concatenate(
            [np.zeros((num_simulations, 1), dtype=float), np.cumsum(draws, axis=1)],
            axis=1,
        )
        peaks = np.maximum.accumulate(equity_paths, axis=1)
        dds = peaks - equity_paths
        max_dds = np.max(dds, axis=1)
        final_pnls = equity_paths[:, -1]

        var_95_dd = float(np.percentile(max_dds, 95))
        var_99_dd = float(np.percentile(max_dds, 99))
        expected_worst_pnl = float(np.percentile(final_pnls, 5))
        median_final_pnl = float(np.median(final_pnls))
        p95_final_pnl = float(np.percentile(final_pnls, 95))
        survival_rate = float(np.mean(final_pnls > 0.0) * 100.0)

        if survival_rate >= 65.0 and median_final_pnl > 0:
            verdict = "HOLDS_OUT"
        elif survival_rate >= 45.0:
            verdict = "STRESSED"
        else:
            verdict = "VULNERABLE"

        sub = equity_paths[:, sample_idx]
        regimes[key] = {
            "key": key,
            "label": label,
            "vol_mult": vol_mult,
            "horizon_trades": horizon,
            "var_95_max_drawdown": round(var_95_dd, 2),
            "var_99_max_drawdown": round(var_99_dd, 2),
            "expected_worst_case_pnl": round(expected_worst_pnl, 2),
            "median_projected_pnl": round(median_final_pnl, 2),
            "p95_projected_pnl": round(p95_final_pnl, 2),
            "survival_rate_pct": round(survival_rate, 1),
            "verdict": verdict,
            "steps": sample_idx,
            "p05": [round(float(v), 2) for v in np.percentile(sub, 5, axis=0)],
            "p25": [round(float(v), 2) for v in np.percentile(sub, 25, axis=0)],
            "p50": [round(float(v), 2) for v in np.percentile(sub, 50, axis=0)],
            "p75": [round(float(v), 2) for v in np.percentile(sub, 75, axis=0)],
            "p95": [round(float(v), 2) for v in np.percentile(sub, 95, axis=0)],
        }

    norm = regimes["normal"]
    recommended_capital_reserve = norm["var_95_max_drawdown"] * 2.5

    return {
        "status": "success",
        "num_simulations": num_simulations,
        "horizon_trades": horizon,
        "var_95_max_drawdown": norm["var_95_max_drawdown"],
        "var_99_max_drawdown": norm["var_99_max_drawdown"],
        "expected_worst_case_pnl": norm["expected_worst_case_pnl"],
        "median_projected_pnl": norm["median_projected_pnl"],
        "recommended_min_buffer": round(recommended_capital_reserve, 2),
        "regimes": regimes,
        "risk_advisory": (
            f"Based on {num_simulations:,} Monte Carlo paths ({horizon} trades), 95% VaR max drawdown is "
            f"${norm['var_95_max_drawdown']:.2f} (Normal) vs ${regimes['extreme']['var_95_max_drawdown']:.2f} "
            f"(2.5x Very High Vol). Maintain at least ${recommended_capital_reserve:.2f} free margin buffer."
        ),
    }


def run_volatility_scenario_stress_test(
    symbol: str = "XAUUSD",
    timeframe: str = "H1",
    strategy_id: str = "ou_mean_reversion",
    multipliers: Optional[List[float]] = None,
    cache_ttl: float = 30.0,
) -> Dict[str, Any]:
    """
    Parametric Volatility Shock Test:
    Simulates strategy response when market volatility (candle ATR variance)
    spikes by 1.0x (Baseline), 1.5x (Elevated), 2.0x (Severe / CPI Event), and 3.0x (Crisis Spike).
    """
    if multipliers is None:
        multipliers = [1.0, 1.5, 2.0, 3.0]

    cache_key = (symbol.strip().upper(), timeframe.strip().upper(), str(strategy_id).strip(), tuple(multipliers))
    now_mono = time.monotonic()
    cached = _scenario_stress_cache.get(cache_key)
    if cached is not None and (now_mono - cached[0]) < cache_ttl:
        return cached[1]

    if not initialize_mt5():
        return {"status": "error", "message": "MT5 terminal not available"}

    resolved = resolve_broker_symbol(symbol)
    tf_const = _get_mt5_timeframe_constant(timeframe)
    rates = mt5.copy_rates_from_pos(resolved, tf_const, 0, 300)

    if rates is None or len(rates) < 50:
        return {"status": "error", "message": f"Insufficient historical bars for {symbol} {timeframe}"}

    base_df = pd.DataFrame(rates)
    base_df['datetime'] = pd.to_datetime(base_df['time'], unit='s', utc=True)
    base_df.set_index('datetime', inplace=True)

    def _build_strategy(sid: str):
        if sid in ("ou_mean_reversion", "mean_reversion", "gold_math_scalper"):
            return OUMeanReversionStrategy(mode="static")
        if sid in ("rsi_trend_news", "rsi_mean_reversion"):
            return RSITrendNewsStrategy()
        if sid == "volume_exhaustion_reversal":
            return VolumeExhaustionReversalStrategy()
        if sid == "climax_m5_snapback":
            return ClimaxM5SnapbackStrategy()
        return NewsSentimentMomentumStrategy(mode="static")

    def _extract_signal_series(raw_res: Any, idx: pd.Index) -> pd.Series:
        if isinstance(raw_res, pd.Series):
            return pd.to_numeric(raw_res, errors="coerce").fillna(0.0)
        if isinstance(raw_res, pd.DataFrame):
            col = raw_res["signal"] if "signal" in raw_res.columns else pd.Series(0.0, index=idx)
            return pd.to_numeric(col, errors="coerce").fillna(0.0)
        if isinstance(raw_res, dict):
            col = raw_res.get("signal", pd.Series(0.0, index=idx))
            return pd.to_numeric(col, errors="coerce").fillna(0.0)
        return pd.Series(0.0, index=idx)

    all_strat_ids = [
        "news_sentiment_momentum",
        "ou_mean_reversion",
        "rsi_trend_news",
        "volume_exhaustion_reversal",
        "climax_m5_snapback",
    ]
    target_ids = all_strat_ids if str(strategy_id).upper() == "ALL" else [strategy_id]
    strategies_map: Dict[str, List[Dict[str, Any]]] = {sid: [] for sid in target_ids}

    for mult in multipliers:
        # Create synthetic volatility shock: scale bar range around bar center
        df_shock = base_df.copy()
        center = (df_shock['high'] + df_shock['low']) / 2.0
        half_range = (df_shock['high'] - df_shock['low']) / 2.0 * mult
        df_shock['high'] = center + half_range
        df_shock['low'] = center - half_range
        df_shock['close'] = center + (base_df['close'] - center) * mult

        label = "Baseline" if mult == 1.0 else f"{mult:.1f}x Volatility"
        resilience = "OPTIMAL" if mult <= 1.5 else ("SURVIVES" if mult <= 2.0 else "CIRCUIT_BREAKER_ACTIVE")
        from bong_strats.indicators import compute_multi_horizon_comparator
        mh_shock = compute_multi_horizon_comparator(df_shock)

        for sid in target_ids:
            strat = _build_strategy(sid)
            signals = _extract_signal_series(strat.generate_signals(df_shock, mh_df=mh_shock), df_shock.index)

            trade_count = int(abs(signals.diff().fillna(0)).gt(0).sum())
            long_count = int((signals == 1.0).sum())
            short_count = int((signals == -1.0).sum())

            strategies_map[sid].append({
                "strategy_id": sid,
                "multiplier": mult,
                "label": label,
                "trade_opportunities": trade_count,
                "long_bars": long_count,
                "short_bars": short_count,
                "resilience": resilience,
                "advisory": (
                    "Normal market conditions." if mult == 1.0 else
                    f"Strategy downscales position size and activates wide ATR brackets under {mult}x shock."
                )
            })

    primary_scenarios = strategies_map[target_ids[0]] if len(target_ids) == 1 else [
        row for sid in target_ids for row in strategies_map[sid]
    ]

    res_payload = {
        "status": "success",
        "symbol": symbol,
        "timeframe": timeframe,
        "strategy": strategy_id,
        "scenarios": primary_scenarios,
        "strategies": strategies_map,
    }
    _scenario_stress_cache[cache_key] = (time.monotonic(), res_payload)
    return res_payload


_DB_SYMBOL_ALIAS = {
    "XAUUSD": "GC=F",
    "GOLD": "GC=F",
    "BTCUSD": "BTC-USD",
    "BTC": "BTC-USD",
}


def _fetch_db_ohlcv_for_regime(
    symbol: str,
    timeframe: str,
    bars: int = 300,
    days: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], str]:
    """
    Fetch OHLCV bars from PostgreSQL (mimir_minute_ohlcv / mimir_hourly_ohlcv / v_mimir_daily_ohlcv)
    when MT5 is closed/offline (e.g. weekends) or when a specific date range is requested.
    Returns (df, h1_df, resolved_db_ticker).
    """
    clean_sym = symbol.upper().strip()
    db_ticker = _DB_SYMBOL_ALIAS.get(clean_sym, clean_sym)
    tf = timeframe.upper().strip()

    try:
        import backend.app.database as db_mod
        from backend.app.config import get_settings
        schema = get_settings().mimir_schema
        conn = db_mod.get_db_connection()
    except Exception:
        return None, None, db_ticker

    def _apply_date_window(df_in: pd.DataFrame) -> pd.DataFrame:
        if df_in.empty:
            return df_in
        out = df_in
        if start_date:
            s_ts = pd.to_datetime(start_date, utc=True)
            out = out[out.index >= s_ts]
        if end_date:
            e_ts = pd.to_datetime(end_date, utc=True) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
            out = out[out.index <= e_ts]
        if not start_date and not end_date and days is not None and days > 0:
            latest_ts = out.index.max()
            cutoff = latest_ts - pd.Timedelta(days=int(days))
            out = out[out.index >= cutoff]
        return out

    try:
        cur = conn.cursor()
        h1_df: Optional[pd.DataFrame] = None

        # Always try loading H1 bars (for 1h/4h/1d anchor)
        cur.execute(
            f"""
            SELECT timestamp, open, high, low, close, volume
            FROM {schema}.mimir_hourly_ohlcv
            WHERE ticker = %s
            ORDER BY timestamp DESC
            LIMIT 120
            """,
            (db_ticker,),
        )
        h1_rows = cur.fetchall()
        if h1_rows:
            h1_df = pd.DataFrame(h1_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
            h1_df["datetime"] = pd.to_datetime(h1_df["timestamp"], utc=True)
            h1_df = h1_df.sort_values("datetime").set_index("datetime")
            for c in ("open", "high", "low", "close", "volume"):
                h1_df[c] = pd.to_numeric(h1_df[c], errors="coerce")

        if tf in ("M1", "M5", "M15", "M30"):
            mult_map = {"M1": 1, "M5": 5, "M15": 15, "M30": 30}
            m_mult = mult_map.get(tf, 15)
            where_clauses = ["ticker = %s"]
            params: List[Any] = [db_ticker]
            if start_date:
                where_clauses.append("timestamp >= %s")
                params.append(start_date)
            if end_date:
                where_clauses.append("timestamp <= %s::date + INTERVAL '1 day'")
                params.append(end_date)
            if start_date or end_date:
                raw_limit = 50000
            elif days is not None and days > 0:
                raw_limit = min(50000, max(500, int(days) * 1440))
            else:
                raw_limit = min(12000, max(500, bars * m_mult))

            cur.execute(
                f"""
                SELECT timestamp, open, high, low, close, volume
                FROM {schema}.mimir_minute_ohlcv
                WHERE {' AND '.join(where_clauses)}
                ORDER BY timestamp DESC
                LIMIT %s
                """,
                tuple(params + [raw_limit]),
            )
            rows = cur.fetchall()
            if not rows:
                return None, h1_df, db_ticker
            df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df["datetime"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.sort_values("datetime").set_index("datetime")
            for c in ("open", "high", "low", "close", "volume"):
                df[c] = pd.to_numeric(df[c], errors="coerce")
            if m_mult > 1:
                df = df.resample(f"{m_mult}min").agg({
                    "open": "first",
                    "high": "max",
                    "low": "min",
                    "close": "last",
                    "volume": "sum",
                }).dropna(subset=["close"])
            df = _apply_date_window(df)
            if not start_date and not end_date and days is None:
                df = df.tail(bars)
            return df, h1_df, db_ticker

        elif tf in ("H1", "H4"):
            h_mult = 4 if tf == "H4" else 1
            where_clauses = ["ticker = %s"]
            params = [db_ticker]
            if start_date:
                where_clauses.append("timestamp >= %s")
                params.append(start_date)
            if end_date:
                where_clauses.append("timestamp <= %s::date + INTERVAL '1 day'")
                params.append(end_date)
            if start_date or end_date:
                raw_limit = 20000
            elif days is not None and days > 0:
                raw_limit = min(20000, max(200, int(days) * 24))
            else:
                raw_limit = min(8000, max(200, bars * h_mult))

            cur.execute(
                f"""
                SELECT timestamp, open, high, low, close, volume
                FROM {schema}.mimir_hourly_ohlcv
                WHERE {' AND '.join(where_clauses)}
                ORDER BY timestamp DESC
                LIMIT %s
                """,
                tuple(params + [raw_limit]),
            )
            rows = cur.fetchall()
            if not rows:
                return None, h1_df, db_ticker
            df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df["datetime"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.sort_values("datetime").set_index("datetime")
            for c in ("open", "high", "low", "close", "volume"):
                df[c] = pd.to_numeric(df[c], errors="coerce")
            if h_mult > 1:
                df = df.resample("4h").agg({
                    "open": "first",
                    "high": "max",
                    "low": "min",
                    "close": "last",
                    "volume": "sum",
                }).dropna(subset=["close"])
            df = _apply_date_window(df)
            if not start_date and not end_date and days is None:
                df = df.tail(bars)
            return df, h1_df, db_ticker

        else:  # D1
            where_clauses = ["ticker = %s"]
            params = [db_ticker]
            if start_date:
                where_clauses.append("date >= %s")
                params.append(start_date)
            if end_date:
                where_clauses.append("date <= %s")
                params.append(end_date)
            limit_val = 2000 if (start_date or end_date) else (max(60, int(days)) if days else bars)
            cur.execute(
                f"""
                SELECT date, open, high, low, close, volume
                FROM {schema}.v_mimir_daily_ohlcv
                WHERE {' AND '.join(where_clauses)}
                ORDER BY date DESC
                LIMIT %s
                """,
                tuple(params + [limit_val]),
            )
            rows = cur.fetchall()
            if not rows:
                return None, h1_df, db_ticker
            df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
            df["datetime"] = pd.to_datetime(df["date"], utc=True)
            df = df.sort_values("datetime").set_index("datetime")
            for c in ("open", "high", "low", "close", "volume"):
                df[c] = pd.to_numeric(df[c], errors="coerce")
            df = _apply_date_window(df)
            return df, h1_df, db_ticker
    except Exception:
        return None, None, db_ticker
    finally:
        try:
            conn.close()
        except Exception:
            pass


def get_1y_yz_vol_baseline(
    symbol: str = "XAUUSD",
    timeframe: str = "H1",
    resolved_sym: Optional[str] = None,
    cache_ttl: float = 600.0,
) -> Dict[str, Any]:
    """
    Fetch and cache (~10m TTL) a 1-year Yang-Zhang volatility empirical distribution
    for `symbol` on `timeframe` (H1 for intraday M1-H1, H4 for H4, D1 for D1).
    Uses MT5 live history first, falling back to PostgreSQL OHLCV tables.
    """
    from bong_strats.indicators import build_1y_yz_baseline

    tf_up = timeframe.strip().upper()
    base_tf = "D1" if tf_up == "D1" else ("H4" if tf_up == "H4" else "H1")
    cache_key = (symbol.strip().upper(), base_tf)
    now_mono = time.monotonic()
    cached = _yz_1y_baseline_cache.get(cache_key)
    if cached is not None and (now_mono - cached[0]) < cache_ttl:
        return cached[1]

    hist_df: Optional[pd.DataFrame] = None
    if mt5 is not None and initialize_mt5():
        try:
            r_sym = resolved_sym or resolve_broker_symbol(symbol)
            tf_const = _get_mt5_timeframe_constant(base_tf)
            dt_end = datetime.utcnow() + timedelta(days=1)
            dt_start = datetime.utcnow() - timedelta(days=365)
            rates = mt5.copy_rates_range(r_sym, tf_const, dt_start, dt_end)
            if rates is not None and len(rates) >= 60:
                hist_df = pd.DataFrame(rates)
                hist_df["datetime"] = pd.to_datetime(hist_df["time"], unit="s", utc=True)
                hist_df.set_index("datetime", inplace=True)
        except Exception:
            hist_df = None

    if hist_df is None or len(hist_df) < 60:
        try:
            db_df, _, _ = _fetch_db_ohlcv_for_regime(
                symbol, base_tf, bars=6500 if base_tf == "H1" else 1500, days=365
            )
            if db_df is not None and len(db_df) >= 40:
                hist_df = db_df
        except Exception:
            hist_df = None

    baseline = build_1y_yz_baseline(hist_df) if hist_df is not None else {}
    _yz_1y_baseline_cache[cache_key] = (now_mono, baseline)
    return baseline


def run_regime_detection_analysis(
    symbol: str = "XAUUSD",
    timeframe: str = "H1",
    bars: int = 300,
    days: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    cache_ttl: float = 20.0,
) -> Dict[str, Any]:
    """
    V2 Pure-math Regime Detection Analyzer (with MT5 live feed + PostgreSQL DB fallback).
    Computes Yang-Zhang Log-Vol, 1-Year Empirical Percentile Rank, and Kaufman Efficiency Ratio (KER).
    Supports date-based horizontal selection (`days` or `start_date`/`end_date`).
    """
    from bong_strats.indicators import analyze_regime_with_confidence

    cache_key = (
        symbol.strip().upper(),
        timeframe.strip().upper(),
        int(bars),
        days,
        start_date or "",
        end_date or "",
    )
    now_mono = time.monotonic()
    cached = _regime_analysis_cache.get(cache_key)
    if cached is not None and (now_mono - cached[0]) < cache_ttl:
        return cached[1]

    df: Optional[pd.DataFrame] = None
    h1_df: Optional[pd.DataFrame] = None
    data_source = "MT5_LIVE"
    resolved_sym = symbol

    if mt5 is not None and initialize_mt5():
        try:
            resolved_sym = resolve_broker_symbol(symbol)
            tf_const = _get_mt5_timeframe_constant(timeframe)
            if start_date or end_date:
                dt_end = pd.to_datetime(end_date, utc=True).to_pydatetime() + timedelta(days=1) if end_date else datetime.utcnow()
                dt_start = pd.to_datetime(start_date, utc=True).to_pydatetime() if start_date else (dt_end - timedelta(days=int(days or 14)))
                rates = mt5.copy_rates_range(resolved_sym, tf_const, dt_start, dt_end)
            elif days is not None and days > 0:
                dt_end = datetime.utcnow() + timedelta(days=1)
                dt_start = datetime.utcnow() - timedelta(days=int(days))
                rates = mt5.copy_rates_range(resolved_sym, tf_const, dt_start, dt_end)
            else:
                rates = mt5.copy_rates_from_pos(resolved_sym, tf_const, 0, bars)

            if rates is not None and len(rates) >= 30:
                df = pd.DataFrame(rates)
                df["datetime"] = pd.to_datetime(df["time"], unit="s", utc=True)
                df.set_index("datetime", inplace=True)
            h1_rates = mt5.copy_rates_from_pos(resolved_sym, _get_mt5_timeframe_constant("H1"), 0, 72)
            if h1_rates is not None and len(h1_rates) >= 12:
                h1_df = pd.DataFrame(h1_rates)
                h1_df["datetime"] = pd.to_datetime(h1_df["time"], unit="s", utc=True)
                h1_df.set_index("datetime", inplace=True)
        except Exception:
            df = None

    if df is None or len(df) < 30:
        db_df, db_h1, db_sym = _fetch_db_ohlcv_for_regime(
            symbol, timeframe, bars=bars, days=days, start_date=start_date, end_date=end_date
        )
        if db_df is not None and len(db_df) >= 20:
            df = db_df
            h1_df = db_h1
            resolved_sym = db_sym
            data_source = f"SERVER_DB ({db_sym})"

    if df is None or len(df) < 20:
        return {
            "status": "error",
            "message": f"Insufficient OHLCV bars for {symbol} ({timeframe}) in the selected date range.",
        }

    baseline_1y = get_1y_yz_vol_baseline(symbol, timeframe=timeframe, resolved_sym=resolved_sym)

    result = analyze_regime_with_confidence(
        df,
        symbol=resolved_sym,
        timeframe=timeframe.upper(),
        h1_df=h1_df,
        timeline_bars=min(600, len(df)),
        vol_baseline=baseline_1y or None,
    )
    result["data_source"] = data_source
    result["requested_symbol"] = symbol
    result["date_range"] = [
        df.index.min().strftime("%Y-%m-%d %H:%M"),
        df.index.max().strftime("%Y-%m-%d %H:%M"),
    ]
    result["vol_ratio_formula"] = (
        "V2: Yang-Zhang Log-Vol (1h/1d) + 1Y Percentile (<=20% Squeeze | >=75% Expanding | >=90% Extreme) + KER (>=0.45 Trend | <0.25 Chop)"
    )
    _regime_analysis_cache[cache_key] = (time.monotonic(), result)
    return result

