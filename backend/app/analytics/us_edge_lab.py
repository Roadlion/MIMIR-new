# backend/app/analytics/us_edge_lab.py
"""
MIMIR US Market Strategy Edge Lab
=================================
Statistical backtesting & edge-verification engine for two US equity hypotheses:
  1. Opening Gap Directional (Pre-Market / Overnight Gap Continuation vs. Fade)
  2. Leader -> Follower / Supply-Chain Lead-Lag (with Laggard Catch-up filter)

Designed for both CLI research (scripts/research_us_edge_strategies.py) and
interactive web analysis (/edge-lab).
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "outputs" / "us_edge_research"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OHLCV_CACHE_FILE = CACHE_DIR / "us_ohlcv_cache.pkl"
LATEST_REPORT_FILE = CACHE_DIR / "latest_report.json"

# Liquid US universe (high volume, tight penny spreads)
GAP_UNIVERSE: List[str] = [
    "NVDA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "TSLA", "AMD", "AVGO", "TSM",
    "NFLX", "JPM", "BAC", "GS", "XOM", "CVX", "UNH", "LLY", "COST", "WMT",
    "PLTR", "COIN", "MU", "MRVL", "SMCI", "VRT", "ANET", "ORCL", "CRM", "NOW",
    "PANW", "CRWD", "UBER", "ABNB", "BA", "CAT", "QCOM", "ASML", "LRCX", "INTC",
]

# Curated US Leader -> Follower Supply-Chain & Bellwether Clusters
SUPPLY_CHAIN_CLUSTERS: Dict[str, Dict[str, Any]] = {
    "ai_semis": {
        "name": "AI & Semiconductors",
        "leader": "NVDA",
        "followers": ["TSM", "AVGO", "AMD", "MU", "MRVL", "SMCI", "VRT", "ANET", "ASML", "LRCX"],
    },
    "apple_chain": {
        "name": "Apple Supply Chain",
        "leader": "AAPL",
        "followers": ["QCOM", "SWKS", "QRVO", "CRUS", "AVGO", "TSM"],
    },
    "cloud_power": {
        "name": "Cloud & AI Power",
        "leader": "MSFT",
        "followers": ["ORCL", "SNOW", "NET", "VST", "CEG", "VRT"],
    },
    "big_banks": {
        "name": "US Banking Bellwether",
        "leader": "JPM",
        "followers": ["BAC", "WFC", "GS", "C", "MS"],
    },
    "energy_oil": {
        "name": "Energy & Oilfield Services",
        "leader": "XOM",
        "followers": ["CVX", "SLB", "HAL", "OXY", "COP"],
    },
    "retail_consumer": {
        "name": "US Retail Bellwether",
        "leader": "WMT",
        "followers": ["COST", "TGT", "HD", "LOW"],
    },
}


def get_all_tickers() -> List[str]:
    tickers = set(GAP_UNIVERSE)
    tickers.add("SPY")
    for c in SUPPLY_CHAIN_CLUSTERS.values():
        tickers.add(c["leader"])
        tickers.update(c["followers"])
    return sorted(tickers)


def load_us_ohlcv(
    tickers: Optional[List[str]] = None,
    start_date: str = "2020-01-01",
    end_date: Optional[str] = None,
    force_refresh: bool = False,
) -> Dict[str, pd.DataFrame]:
    """
    Loads daily OHLCV DataFrames (columns: Open, High, Low, Close, Volume)
    indexed by timezone-naive Timestamp date. Uses a local pickle cache
    to avoid redundant Yahoo Finance downloads.
    """
    import yfinance as yf

    if tickers is None:
        tickers = get_all_tickers()
    if end_date is None:
        end_date = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")

    cache: Dict[str, pd.DataFrame] = {}
    if OHLCV_CACHE_FILE.exists() and not force_refresh:
        try:
            cache = pd.read_pickle(OHLCV_CACHE_FILE)
        except Exception:
            cache = {}

    missing = [t for t in tickers if t not in cache or cache[t] is None or cache[t].empty]
    if missing:
        raw = yf.download(
            missing,
            start="2019-06-01",
            end=end_date,
            interval="1d",
            auto_adjust=True,
            progress=False,
            group_by="ticker",
            threads=True,
        )
        for t in missing:
            try:
                if len(missing) == 1:
                    df = raw.copy()
                else:
                    if t not in raw.columns.get_level_values(0):
                        continue
                    df = raw[t].copy()
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
                if len(cols) < 5:
                    continue
                df = df[cols].dropna()
                df.index = pd.to_datetime(df.index).tz_localize(None)
                df = df[~df.index.duplicated(keep="last")].sort_index()
                if len(df) >= 30:
                    cache[t] = df
            except Exception:
                continue
        try:
            pd.to_pickle(cache, OHLCV_CACHE_FILE)
        except Exception:
            pass

    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    # Include 40 calendar days prior to start_date for rolling indicator warmup
    warmup_ts = start_ts - pd.Timedelta(days=45)

    result: Dict[str, pd.DataFrame] = {}
    for t in tickers:
        df = cache.get(t)
        if df is not None and not df.empty:
            sliced = df[(df.index >= warmup_ts) & (df.index <= end_ts)].copy()
            if len(sliced) >= 25:
                result[t] = sliced
    return result


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except Exception:
        return default


def _compute_edge_verdict(
    n_trades: int,
    avg_ret: float,
    t_stat: float,
    p_value: float,
    sharpe: float,
    profit_factor: float,
) -> Dict[str, Any]:
    if n_trades < 30:
        return {
            "label": "INSUFFICIENT SAMPLE",
            "color": "amber",
            "summary": f"Only {n_trades} trades — need >= 30 trades for reliable statistical inference.",
        }
    if avg_ret > 0 and p_value < 0.01 and t_stat >= 2.58 and sharpe >= 0.8 and profit_factor >= 1.15:
        return {
            "label": "STRONG STATISTICAL EDGE",
            "color": "emerald",
            "summary": f"Highly significant positive expectancy (t={t_stat:.2f}, p={p_value:.4f}, Sharpe={sharpe:.2f}, PF={profit_factor:.2f}).",
        }
    if avg_ret > 0 and p_value < 0.05 and t_stat >= 1.96 and sharpe >= 0.4:
        return {
            "label": "MODERATE EDGE",
            "color": "cyan",
            "summary": f"Statistically significant at 95% confidence (t={t_stat:.2f}, p={p_value:.4f}, Sharpe={sharpe:.2f}). Test out-of-sample.",
        }
    if avg_ret > 0:
        return {
            "label": "WEAK / NOISE",
            "color": "amber",
            "summary": f"Slightly positive mean return ({avg_ret*100:+.3f}%/trade) but NOT statistically significant (p={p_value:.3f}).",
        }
    return {
        "label": "NO EDGE (NEGATIVE)",
        "color": "rose",
        "summary": f"Negative expectancy ({avg_ret*100:+.3f}%/trade, PF={profit_factor:.2f}) after transaction costs.",
    }


def _compute_window_metrics(
    trades_sub: pd.DataFrame,
    daily_ret_sub: pd.Series,
    spy_sub: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """Computes full trade + portfolio + WorldQuant BRAIN Fitness metrics for a sub-window."""
    n_trades = int(len(trades_sub))
    if n_trades == 0 or len(daily_ret_sub) == 0:
        return {
            "n_trades": 0, "win_rate": 0.0, "avg_return_pct": 0.0,
            "profit_factor": 0.0, "t_stat": 0.0, "p_value": 1.0,
            "sharpe": 0.0, "fitness": 0.0, "annualized_return_pct": 0.0,
            "total_return_pct": 0.0, "benchmark_return_pct": 0.0, "max_drawdown_pct": 0.0,
        }

    rets = trades_sub["net_ret"].astype(float).values
    wins = rets[rets > 0]
    losses = rets[rets < 0]
    win_rate = float(len(wins) / n_trades)
    avg_ret = float(np.mean(rets))
    std_ret = float(np.std(rets, ddof=1)) if n_trades > 1 else 0.0
    gp = float(np.sum(wins)) if len(wins) else 0.0
    gl = float(abs(np.sum(losses))) if len(losses) else 0.0
    pf = (gp / gl) if gl > 1e-12 else (99.0 if gp > 0 else 0.0)
    if n_trades >= 2 and std_ret > 1e-12:
        t_v, p_v = stats.ttest_1samp(rets, 0.0)
        t_stat, p_val = _safe_float(t_v), _safe_float(p_v, 1.0)
    else:
        t_stat, p_val = 0.0, 1.0

    eq = (1.0 + daily_ret_sub).cumprod()
    dd = (eq / eq.cummax()) - 1.0
    tot_ret = float(eq.iloc[-1] - 1.0)
    n_days = max(len(daily_ret_sub), 1)
    ann_ret = float((1.0 + tot_ret) ** (252.0 / n_days) - 1.0) if (1.0 + tot_ret) > 0 else -1.0
    d_std = float(daily_ret_sub.std(ddof=1)) if n_days > 1 else 0.0
    sharpe = float((daily_ret_sub.mean() / d_std) * math.sqrt(252.0)) if d_std > 1e-12 else 0.0
    max_dd = float(dd.min())

    # WorldQuant BRAIN-style Fitness = Sharpe * sqrt(|AnnReturn| / max(active_turnover, 0.125))
    active_days_ratio = max(float((daily_ret_sub != 0).mean()), 0.125)
    fitness = sharpe * math.sqrt(abs(ann_ret) / active_days_ratio)

    bench_ret = 0.0
    if spy_sub is not None and len(spy_sub) >= 2 and float(spy_sub.iloc[0]) > 0:
        bench_ret = float((spy_sub.iloc[-1] / spy_sub.iloc[0]) - 1.0)

    return {
        "n_trades": n_trades,
        "win_rate": round(win_rate * 100.0, 2),
        "avg_return_pct": round(avg_ret * 100.0, 3),
        "profit_factor": round(_safe_float(pf), 2),
        "t_stat": round(t_stat, 2),
        "p_value": round(p_val, 4),
        "sharpe": round(_safe_float(sharpe), 2),
        "fitness": round(_safe_float(fitness), 2),
        "annualized_return_pct": round(_safe_float(ann_ret * 100.0), 2),
        "total_return_pct": round(_safe_float(tot_ret * 100.0), 2),
        "benchmark_return_pct": round(_safe_float(bench_ret * 100.0), 2),
        "max_drawdown_pct": round(_safe_float(max_dd * 100.0), 2),
    }


def _summarize_trades_and_equity(
    trades_df: pd.DataFrame,
    spy_df: Optional[pd.DataFrame],
    start_date: str,
    end_date: str,
    max_daily_positions: int = 10,
    oos_split_date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Aggregates trade-level statistics, t-test / p-value, histogram bins,
    and daily portfolio equity curve vs. SPY benchmark.
    """
    if trades_df.empty:
        return {
            "metrics": {
                "n_trades": 0,
                "win_rate": 0.0,
                "avg_return_pct": 0.0,
                "median_return_pct": 0.0,
                "std_return_pct": 0.0,
                "profit_factor": 0.0,
                "t_stat": 0.0,
                "p_value": 1.0,
                "sharpe": 0.0,
                "annualized_return_pct": 0.0,
                "total_return_pct": 0.0,
                "benchmark_return_pct": 0.0,
                "max_drawdown_pct": 0.0,
                "avg_win_pct": 0.0,
                "avg_loss_pct": 0.0,
                "payoff_ratio": 0.0,
            },
            "verdict": _compute_edge_verdict(0, 0.0, 0.0, 1.0, 0.0, 0.0),
            "walk_forward": None,
            "equity_curve": [],
            "histogram": [],
            "recent_trades": [],
        }

    rets = trades_df["net_ret"].astype(float).values
    n_trades = int(len(rets))
    wins = rets[rets > 0]
    losses = rets[rets < 0]

    win_rate = float(len(wins) / n_trades) if n_trades else 0.0
    avg_ret = float(np.mean(rets))
    med_ret = float(np.median(rets))
    std_ret = float(np.std(rets, ddof=1)) if n_trades > 1 else 0.0
    avg_win = float(np.mean(wins)) if len(wins) else 0.0
    avg_loss = float(np.mean(losses)) if len(losses) else 0.0
    payoff_ratio = abs(avg_win / avg_loss) if avg_loss < 0 else 0.0

    gross_profit = float(np.sum(wins)) if len(wins) else 0.0
    gross_loss = float(abs(np.sum(losses))) if len(losses) else 0.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 1e-12 else (99.0 if gross_profit > 0 else 0.0)

    if n_trades >= 2 and std_ret > 1e-12:
        t_stat_val, p_val = stats.ttest_1samp(rets, 0.0)
        t_stat = _safe_float(t_stat_val)
        p_value = _safe_float(p_val, 1.0)
    else:
        t_stat, p_value = 0.0, 1.0

    # Build daily portfolio return series (equal-weight across active signals per exit date,
    # capped by max_daily_positions so single days don't over-lever)
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    if spy_df is not None and not spy_df.empty:
        spy_slice = spy_df[(spy_df.index >= start_ts) & (spy_df.index <= end_ts)].copy()
        cal_dates = spy_slice.index
    else:
        cal_dates = pd.bdate_range(start=start_ts, end=end_ts)
        spy_slice = pd.DataFrame(index=cal_dates)

    # Group trade returns by exit_date, allocating 1 / max(count, max_daily_positions) weight per trade
    daily_grouped = trades_df.groupby("exit_date")["net_ret"].agg(["sum", "count"])
    daily_port_ret = pd.Series(0.0, index=cal_dates)
    for dt, row in daily_grouped.iterrows():
        dt_ts = pd.Timestamp(dt)
        if dt_ts in daily_port_ret.index:
            denom = max(float(row["count"]), float(max_daily_positions))
            daily_port_ret.loc[dt_ts] = float(row["sum"]) / denom

    eq_series = (1.0 + daily_port_ret).cumprod()
    running_max = eq_series.cummax()
    dd_series = (eq_series / running_max) - 1.0

    total_ret = float(eq_series.iloc[-1] - 1.0) if len(eq_series) else 0.0
    n_days = max(len(daily_port_ret), 1)
    ann_ret = float((1.0 + total_ret) ** (252.0 / n_days) - 1.0) if (1.0 + total_ret) > 0 else -1.0
    daily_std = float(daily_port_ret.std(ddof=1)) if n_days > 1 else 0.0
    sharpe = float((daily_port_ret.mean() / daily_std) * math.sqrt(252.0)) if daily_std > 1e-12 else 0.0
    max_dd = float(dd_series.min()) if len(dd_series) else 0.0

    # Benchmark curve (SPY)
    if spy_df is not None and not spy_df.empty and "Close" in spy_slice.columns and len(spy_slice) > 0:
        spy_eq = spy_slice["Close"] / float(spy_slice["Close"].iloc[0])
        bench_ret = float(spy_eq.iloc[-1] - 1.0)
    else:
        spy_eq = pd.Series(1.0, index=cal_dates)
        bench_ret = 0.0

    # Downsample equity curve to <= 300 points for crisp UI rendering
    step = max(1, len(cal_dates) // 300)
    sampled_idx = list(range(0, len(cal_dates), step))
    if (len(cal_dates) - 1) not in sampled_idx and len(cal_dates) > 0:
        sampled_idx.append(len(cal_dates) - 1)

    # Determine IS / OOS split date (default: 75% IS / 25% OOS forward walk)
    if len(cal_dates) >= 40:
        if oos_split_date:
            split_ts = pd.Timestamp(oos_split_date)
            if split_ts <= cal_dates[10] or split_ts >= cal_dates[-10]:
                split_ts = cal_dates[int(len(cal_dates) * 0.75)]
        else:
            split_ts = cal_dates[int(len(cal_dates) * 0.75)]
    else:
        split_ts = pd.Timestamp(end_date)
    split_date_str = split_ts.strftime("%Y-%m-%d")

    equity_curve = []
    for i in sampled_idx:
        dt = cal_dates[i]
        equity_curve.append({
            "date": dt.strftime("%Y-%m-%d"),
            "strategy": round(_safe_float((eq_series.iloc[i] - 1.0) * 100.0), 2),
            "benchmark": round(_safe_float((spy_eq.iloc[i] - 1.0) * 100.0), 2),
            "drawdown": round(_safe_float(dd_series.iloc[i] * 100.0), 2),
            "segment": "OOS" if dt >= split_ts else "IS",
        })

    # WorldQuant BRAIN-style IS vs. OOS Forward-Test Breakdown
    spy_close_series = spy_slice["Close"] if (spy_df is not None and "Close" in spy_slice.columns) else None
    is_trades = trades_df[pd.to_datetime(trades_df["entry_date"]) < split_ts]
    oos_trades = trades_df[pd.to_datetime(trades_df["entry_date"]) >= split_ts]
    is_daily = daily_port_ret[daily_port_ret.index < split_ts]
    oos_daily = daily_port_ret[daily_port_ret.index >= split_ts]
    is_spy = spy_close_series[spy_close_series.index < split_ts] if spy_close_series is not None else None
    oos_spy = spy_close_series[spy_close_series.index >= split_ts] if spy_close_series is not None else None

    is_metrics = _compute_window_metrics(is_trades, is_daily, is_spy)
    oos_metrics = _compute_window_metrics(oos_trades, oos_daily, oos_spy)

    # Yearly Walk-Forward Breakdown
    yearly_breakdown = []
    years = sorted(set(cal_dates.year))
    for yr in years:
        yr_daily = daily_port_ret[daily_port_ret.index.year == yr]
        yr_trades = trades_df[pd.to_datetime(trades_df["entry_date"]).dt.year == yr]
        yr_spy = spy_close_series[spy_close_series.index.year == yr] if spy_close_series is not None else None
        ym = _compute_window_metrics(yr_trades, yr_daily, yr_spy)
        ym["year"] = int(yr)
        ym["segment"] = "OOS" if pd.Timestamp(f"{yr}-01-01") >= split_ts else ("MIXED" if pd.Timestamp(f"{yr}-12-31") >= split_ts else "IS")
        yearly_breakdown.append(ym)

    pos_years = sum(1 for y in yearly_breakdown if y["total_return_pct"] > 0)
    yr_consistency_pct = round((pos_years / max(len(yearly_breakdown), 1)) * 100.0, 1)
    oos_retention = round(oos_metrics["sharpe"] / is_metrics["sharpe"], 2) if is_metrics["sharpe"] > 0.1 else (1.0 if oos_metrics["sharpe"] > 0 else 0.0)

    # WorldQuant BRAIN-Style Submission Gate Checks
    brain_checks = [
        {
            "name": "In-Sample Sharpe",
            "rule": ">= 0.80",
            "value": f"{is_metrics['sharpe']:+.2f}",
            "passed": is_metrics["sharpe"] >= 0.80,
        },
        {
            "name": "OOS Forward Sharpe",
            "rule": ">= 0.50",
            "value": f"{oos_metrics['sharpe']:+.2f}",
            "passed": oos_metrics["sharpe"] >= 0.50,
        },
        {
            "name": "OOS Retention Ratio",
            "rule": "OOS/IS >= 0.50",
            "value": f"{oos_retention:.2f}x",
            "passed": oos_metrics["sharpe"] > 0 and oos_retention >= 0.50,
        },
        {
            "name": "Yearly Consistency",
            "rule": ">= 60% yrs +",
            "value": f"{pos_years}/{len(yearly_breakdown)} ({yr_consistency_pct:.0f}%)",
            "passed": yr_consistency_pct >= 60.0,
        },
        {
            "name": "OOS Max Drawdown",
            "rule": ">= -25.0%",
            "value": f"{oos_metrics['max_drawdown_pct']:.1f}%",
            "passed": oos_metrics["max_drawdown_pct"] >= -25.0,
        },
        {
            "name": "Sample Adequacy",
            "rule": "IS>=30 & OOS>=15",
            "value": f"{is_metrics['n_trades']} / {oos_metrics['n_trades']}",
            "passed": is_metrics["n_trades"] >= 30 and oos_metrics["n_trades"] >= 15,
        },
    ]
    passed_cnt = sum(1 for c in brain_checks if c["passed"])
    walk_forward = {
        "oos_split_date": split_date_str,
        "is_metrics": is_metrics,
        "oos_metrics": oos_metrics,
        "oos_retention_ratio": oos_retention,
        "yearly_breakdown": yearly_breakdown,
        "brain_checks": brain_checks,
        "checks_passed": passed_cnt,
        "checks_total": len(brain_checks),
        "submission_ready": passed_cnt >= 5,
    }

    # Return distribution histogram (clipped to [-10%, +10%] for readability)
    clipped = np.clip(rets * 100.0, -10.0, 10.0)
    counts, edges = np.histogram(clipped, bins=20, range=(-10.0, 10.0))
    histogram = []
    for c, lo, hi in zip(counts, edges[:-1], edges[1:]):
        histogram.append({
            "bin": f"{lo:+.1f}% to {hi:+.1f}%",
            "mid": round(float((lo + hi) / 2.0), 2),
            "count": int(c),
        })

    # Most recent 60 trades
    recent_df = trades_df.sort_values("entry_date", ascending=False).head(60)
    recent_trades = []
    for _, r in recent_df.iterrows():
        recent_trades.append({
            "entry_date": pd.Timestamp(r["entry_date"]).strftime("%Y-%m-%d"),
            "exit_date": pd.Timestamp(r["exit_date"]).strftime("%Y-%m-%d"),
            "ticker": str(r["ticker"]),
            "side": str(r["side"]),
            "signal_info": str(r.get("signal_info", "")),
            "entry_price": round(_safe_float(r["entry_price"]), 2),
            "exit_price": round(_safe_float(r["exit_price"]), 2),
            "net_ret_pct": round(_safe_float(r["net_ret"] * 100.0), 2),
        })

    verdict = _compute_edge_verdict(n_trades, avg_ret, t_stat, p_value, sharpe, profit_factor)

    return {
        "metrics": {
            "n_trades": n_trades,
            "win_rate": round(win_rate * 100.0, 2),
            "avg_return_pct": round(avg_ret * 100.0, 3),
            "median_return_pct": round(med_ret * 100.0, 3),
            "std_return_pct": round(std_ret * 100.0, 3),
            "profit_factor": round(_safe_float(profit_factor), 2),
            "t_stat": round(t_stat, 2),
            "p_value": round(p_value, 4),
            "sharpe": round(_safe_float(sharpe), 2),
            "annualized_return_pct": round(_safe_float(ann_ret * 100.0), 2),
            "total_return_pct": round(_safe_float(total_ret * 100.0), 2),
            "benchmark_return_pct": round(_safe_float(bench_ret * 100.0), 2),
            "max_drawdown_pct": round(_safe_float(max_dd * 100.0), 2),
            "avg_win_pct": round(avg_win * 100.0, 2),
            "avg_loss_pct": round(avg_loss * 100.0, 2),
            "payoff_ratio": round(payoff_ratio, 2),
        },
        "verdict": verdict,
        "walk_forward": walk_forward,
        "equity_curve": equity_curve,
        "histogram": histogram,
        "recent_trades": recent_trades,
    }


def run_opening_gap_backtest(
    start_date: str = "2021-01-01",
    end_date: Optional[str] = None,
    mode: str = "continuation",       # "continuation" or "fade"
    direction: str = "both",          # "both", "long_only", "short_only"
    min_gap_pct: float = 1.5,
    max_gap_pct: float = 15.0,
    hold_days: int = 0,               # 0 = intraday Open->Close; 1, 3, 5 = Open_t -> Close_{t+hold_days}
    rvol_min: float = 0.0,            # prior-day relative volume filter (0 = disabled)
    slippage_bps: float = 5.0,        # round-trip cost in bps
    oos_split_date: Optional[str] = None,
    tickers: Optional[List[str]] = None,
    data_map: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict[str, Any]:
    """
    Tests Strategy 1: US Pre-Market / Opening Gap Directional (Continuation vs. Fade).
    Entry is strictly at Day t Open (after overnight gap is known).
    Exit is Day t Close (hold_days=0) or Day t+hold_days Close.
    """
    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")
    use_tickers = tickers or GAP_UNIVERSE
    if data_map is None:
        data_map = load_us_ohlcv(list(set(use_tickers + ["SPY"])), start_date=start_date, end_date=end_date)

    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    cost = slippage_bps / 10000.0

    trades: List[Dict[str, Any]] = []
    # Also collect all gaps >= 0.5% for the Gap-Bucket Diagnostic Chart
    bucket_records: List[Dict[str, Any]] = []

    for t in use_tickers:
        df = data_map.get(t)
        if df is None or len(df) < 25:
            continue
        df = df.copy()
        df["prev_close"] = df["Close"].shift(1)
        df["gap_pct"] = (df["Open"] / df["prev_close"] - 1.0) * 100.0
        df["prev_rvol"] = df["Volume"].shift(1) / df["Volume"].rolling(20).mean().shift(2)

        idx = df.index
        opens = df["Open"].values
        closes = df["Close"].values
        gaps = df["gap_pct"].values
        rvols = df["prev_rvol"].values

        n = len(df)
        for i in range(21, n - hold_days):
            dt = idx[i]
            if dt < start_ts or dt > end_ts:
                continue
            g = gaps[i]
            if math.isnan(g) or opens[i] <= 0:
                continue
            rv = rvols[i] if not math.isnan(rvols[i]) else 1.0

            exit_idx = i + hold_days
            raw_long_ret = (closes[exit_idx] / opens[i]) - 1.0

            # Diagnostic bucket record (always measure raw Open->Exit return by gap direction)
            if abs(g) >= 0.5 and abs(g) <= 20.0:
                bucket_records.append({
                    "gap_pct": float(g),
                    "raw_long_ret": float(raw_long_ret),
                })

            if abs(g) < min_gap_pct or abs(g) > max_gap_pct:
                continue
            if rvol_min > 0 and rv < rvol_min:
                continue

            # Determine trade side
            if mode == "continuation":
                side = "LONG" if g > 0 else "SHORT"
            else:
                side = "SHORT" if g > 0 else "LONG"

            if direction == "long_only" and side != "LONG":
                continue
            if direction == "short_only" and side != "SHORT":
                continue

            gross_ret = raw_long_ret if side == "LONG" else -raw_long_ret
            net_ret = gross_ret - cost

            trades.append({
                "entry_date": dt,
                "exit_date": idx[exit_idx],
                "ticker": t,
                "side": side,
                "signal_info": f"Gap {g:+.2f}% | PrevRVOL {rv:.1f}x",
                "entry_price": float(opens[i]),
                "exit_price": float(closes[exit_idx]),
                "net_ret": float(net_ret),
                "gap_pct": float(g),
            })

    trades_df = pd.DataFrame(trades)
    summary = _summarize_trades_and_equity(
        trades_df, data_map.get("SPY"), start_date, end_date,
        max_daily_positions=10, oos_split_date=oos_split_date,
    )

    # Gap bucket diagnostic breakdown (shows continuation vs fade across gap sizes)
    bucket_defs = [
        ("Gap <= -5%", -100.0, -5.0),
        ("-5% to -3%", -5.0, -3.0),
        ("-3% to -1.5%", -3.0, -1.5),
        ("-1.5% to -0.5%", -1.5, -0.5),
        ("+0.5% to +1.5%", 0.5, 1.5),
        ("+1.5% to +3%", 1.5, 3.0),
        ("+3% to +5%", 3.0, 5.0),
        ("Gap >= +5%", 5.0, 100.0),
    ]
    bdf = pd.DataFrame(bucket_records)
    gap_buckets = []
    for label, lo, hi in bucket_defs:
        if bdf.empty:
            sub = bdf
        else:
            sub = bdf[(bdf["gap_pct"] >= lo) & (bdf["gap_pct"] < hi)]
        cnt = int(len(sub))
        if cnt >= 5:
            vals = sub["raw_long_ret"].values
            avg_r = float(np.mean(vals) * 100.0)
            win_up = float(np.mean(vals > 0) * 100.0)
            t_s, p_v = stats.ttest_1samp(vals, 0.0)
        else:
            avg_r, win_up, t_s, p_v = 0.0, 0.0, 0.0, 1.0
        gap_buckets.append({
            "bucket": label,
            "count": cnt,
            "avg_open_to_exit_pct": round(_safe_float(avg_r), 3),
            "pct_positive": round(_safe_float(win_up), 1),
            "t_stat": round(_safe_float(t_s), 2),
            "p_value": round(_safe_float(p_v, 1.0), 4),
        })

    return {
        "strategy": "opening_gap",
        "params": {
            "start_date": start_date,
            "end_date": end_date,
            "mode": mode,
            "direction": direction,
            "min_gap_pct": min_gap_pct,
            "max_gap_pct": max_gap_pct,
            "hold_days": hold_days,
            "rvol_min": rvol_min,
            "slippage_bps": slippage_bps,
        },
        **summary,
        "gap_buckets": gap_buckets,
    }


def run_leader_follower_backtest(
    start_date: str = "2021-01-01",
    end_date: Optional[str] = None,
    cluster: str = "all",                  # "all" or key from SUPPLY_CHAIN_CLUSTERS
    leader_move_pct: float = 2.5,          # min |leader daily return| on day t
    laggard_only: bool = True,             # only trade if follower lagged leader on day t
    laggard_ratio_max: float = 0.5,        # follower_ret / leader_ret < 0.5
    hold_days: int = 3,                    # entry t+1 Open, exit t+hold_days Close
    direction: str = "both",               # "both", "long_only", "short_only"
    min_dependency_score: int = 0,         # qualitative dependency filter (0-100)
    exclude_rivals: bool = False,          # skip negative-polarity competitors
    slippage_bps: float = 5.0,
    oos_split_date: Optional[str] = None,
    data_map: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict[str, Any]:
    """
    Tests Strategy 2: US Leader -> Follower / Supply-Chain Lead-Lag.
    Strictly anti-lookahead:
      - Observe Leader Close-to-Close return on Day t
      - Optionally check that Follower lagged on Day t
      - Enter Follower at Day t+1 Open, exit at Day t+hold_days Close
    Also computes Same-Day Correlation vs. Lag-1 Predictive Correlation per pair.
    """
    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")

    if cluster == "all" or cluster not in SUPPLY_CHAIN_CLUSTERS:
        selected_clusters = SUPPLY_CHAIN_CLUSTERS
    else:
        selected_clusters = {cluster: SUPPLY_CHAIN_CLUSTERS[cluster]}

    needed = {"SPY"}
    for c in selected_clusters.values():
        needed.add(c["leader"])
        needed.update(c["followers"])

    if data_map is None:
        data_map = load_us_ohlcv(sorted(needed), start_date=start_date, end_date=end_date)

    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    cost = slippage_bps / 10000.0
    hold_days = max(1, int(hold_days))

    trades: List[Dict[str, Any]] = []
    pair_stats: List[Dict[str, Any]] = []
    from .us_edge_fundamentals import get_pair_dependency

    for c_key, c_info in selected_clusters.items():
        leader = c_info["leader"]
        ldf = data_map.get(leader)
        if ldf is None or len(ldf) < 30:
            continue
        l_ret = ldf["Close"].pct_change()

        for follower in c_info["followers"]:
            dep = get_pair_dependency(leader, follower)
            if dep["dependency_score"] < min_dependency_score:
                continue
            if exclude_rivals and dep["polarity"] < 0:
                continue

            fdf = data_map.get(follower)
            if fdf is None or len(fdf) < 30:
                continue

            # Align leader and follower dates
            common_idx = ldf.index.intersection(fdf.index)
            if len(common_idx) < 40:
                continue

            lr = l_ret.reindex(common_idx)
            f_close = fdf["Close"].reindex(common_idx)
            f_open = fdf["Open"].reindex(common_idx)
            fr = f_close.pct_change()
            # Strictly tradable forward return: Day t+1 Open -> Day t+hold_days Close
            f_fwd = (f_close.shift(-hold_days) / f_open.shift(-1)) - 1.0

            # Compute same-day correlation vs lag-1 predictive correlation inside [start, end]
            mask_window = (common_idx >= start_ts) & (common_idx <= end_ts)
            valid_same = pd.concat([lr[mask_window], fr[mask_window]], axis=1).dropna()
            valid_lag = pd.concat([lr[mask_window], f_fwd[mask_window]], axis=1).dropna()
            same_day_corr = float(valid_same.iloc[:, 0].corr(valid_same.iloc[:, 1])) if len(valid_same) > 20 else 0.0
            lag_corr = float(valid_lag.iloc[:, 0].corr(valid_lag.iloc[:, 1])) if len(valid_lag) > 20 else 0.0

            pair_trades: List[float] = []
            n = len(common_idx)
            for i in range(1, n - hold_days):
                dt = common_idx[i]
                if dt < start_ts or dt > end_ts:
                    continue
                l_move = lr.iloc[i]
                f_move = fr.iloc[i]
                if pd.isna(l_move) or pd.isna(f_move):
                    continue

                l_move_pct = float(l_move * 100.0)
                if abs(l_move_pct) < leader_move_pct:
                    continue

                if laggard_only:
                    # Follower must not have already moved >= laggard_ratio_max of leader's move in same direction
                    ratio = float(f_move / l_move) if abs(l_move) > 1e-9 else 1.0
                    if ratio >= laggard_ratio_max:
                        continue

                side = "LONG" if l_move > 0 else "SHORT"
                if direction == "long_only" and side != "LONG":
                    continue
                if direction == "short_only" and side != "SHORT":
                    continue

                entry_dt = common_idx[i + 1]
                exit_dt = common_idx[i + hold_days]
                ep = float(f_open.iloc[i + 1])
                xp = float(f_close.iloc[i + hold_days])
                if ep <= 0 or math.isnan(ep) or math.isnan(xp):
                    continue

                raw_ret = (xp / ep) - 1.0
                gross_ret = raw_ret if side == "LONG" else -raw_ret
                net_ret = gross_ret - cost

                pair_trades.append(net_ret)
                trades.append({
                    "entry_date": entry_dt,
                    "exit_date": exit_dt,
                    "ticker": follower,
                    "side": side,
                    "signal_info": f"{leader} {l_move_pct:+.1f}% -> {follower} ({f_move*100:+.1f}%)",
                    "entry_price": ep,
                    "exit_price": xp,
                    "net_ret": float(net_ret),
                    "leader": leader,
                    "cluster": c_info["name"],
                })

            pt_arr = np.array(pair_trades, dtype=float)
            n_pt = int(len(pt_arr))
            if n_pt >= 2 and np.std(pt_arr, ddof=1) > 1e-12:
                t_s, p_v = stats.ttest_1samp(pt_arr, 0.0)
            else:
                t_s, p_v = 0.0, 1.0

            wins_pt = pt_arr[pt_arr > 0]
            losses_pt = pt_arr[pt_arr < 0]
            pf_pt = float(np.sum(wins_pt) / abs(np.sum(losses_pt))) if len(losses_pt) and abs(np.sum(losses_pt)) > 1e-12 else (99.0 if len(wins_pt) else 0.0)

            pair_stats.append({
                "cluster": c_info["name"],
                "leader": leader,
                "follower": follower,
                "relationship_type": dep["relationship_type"],
                "dependency_score": dep["dependency_score"],
                "revenue_exposure_pct": dep["revenue_exposure_pct"],
                "polarity": dep["polarity"],
                "rationale": dep["rationale"],
                "n_trades": n_pt,
                "same_day_corr": round(_safe_float(same_day_corr), 3),
                "lag_corr": round(_safe_float(lag_corr), 3),
                "win_rate": round(float(np.mean(pt_arr > 0) * 100.0), 1) if n_pt else 0.0,
                "avg_ret_pct": round(float(np.mean(pt_arr) * 100.0), 3) if n_pt else 0.0,
                "profit_factor": round(_safe_float(pf_pt), 2),
                "t_stat": round(_safe_float(t_s), 2),
                "p_value": round(_safe_float(p_v, 1.0), 4),
            })

    pair_stats.sort(key=lambda x: x["t_stat"], reverse=True)
    trades_df = pd.DataFrame(trades)
    summary = _summarize_trades_and_equity(
        trades_df, data_map.get("SPY"), start_date, end_date,
        max_daily_positions=10, oos_split_date=oos_split_date,
    )

    return {
        "strategy": "leader_follower",
        "params": {
            "start_date": start_date,
            "end_date": end_date,
            "cluster": cluster,
            "leader_move_pct": leader_move_pct,
            "laggard_only": laggard_only,
            "laggard_ratio_max": laggard_ratio_max,
            "hold_days": hold_days,
            "direction": direction,
            "min_dependency_score": min_dependency_score,
            "exclude_rivals": exclude_rivals,
            "slippage_bps": slippage_bps,
        },
        **summary,
        "pair_stats": pair_stats,
    }


def save_latest_report(report: Dict[str, Any]) -> Path:
    with open(LATEST_REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return LATEST_REPORT_FILE


def load_latest_report() -> Optional[Dict[str, Any]]:
    if not LATEST_REPORT_FILE.exists():
        return None
    try:
        with open(LATEST_REPORT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None
