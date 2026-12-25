# scripts/research_us_edge_strategies.py
"""
US Market Edge Research Script
==============================
Tests two core hypotheses on historical US equity data (2021-present):
  1. Strategy 1: Opening Gap Directional (Continuation vs. Fade, Intraday & Multi-Day)
  2. Strategy 2: Leader -> Follower Supply-Chain Lead-Lag (All vs. Laggard-Only)

Outputs a concise statistical table (Trades, Win Rate, Avg Net Ret, PF, Sharpe,
Max DD, t-stat, p-value, Edge Verdict) and saves the full results JSON to
outputs/us_edge_research/latest_report.json for the MIMIR /edge-lab dashboard.
"""

import sys
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.analytics.us_edge_lab import (
    load_us_ohlcv,
    run_opening_gap_backtest,
    run_leader_follower_backtest,
    save_latest_report,
)


def print_row(label: str, res: dict):
    m = res["metrics"]
    v = res["verdict"]["label"]
    print(
        f"{label:<36} | {m['n_trades']:>5} | {m['win_rate']:>5.1f}% | "
        f"{m['avg_return_pct']:>+7.3f}% | {m['profit_factor']:>5.2f} | "
        f"{m['sharpe']:>+5.2f} | {m['max_drawdown_pct']:>+6.1f}% | "
        f"{m['t_stat']:>+5.2f} | {m['p_value']:>6.4f} | {v}"
    )


def main():
    start_date = "2021-01-01"
    end_date = datetime.now().strftime("%Y-%m-%d")

    print("=" * 125)
    print(f"  MIMIR US STRATEGY EDGE RESEARCH  ({start_date} -> {end_date} | Slippage: 5 bps round-trip)")
    print("=" * 125)
    print("Loading / caching US OHLCV data via yfinance...")
    data_map = load_us_ohlcv(start_date=start_date, end_date=end_date)
    print(f"Loaded {len(data_map)} US tickers.\n")

    header = (
        f"{'Variant':<36} | {'N':>5} | {'Win%':>6} | {'AvgRet':>8} | "
        f"{'PF':>5} | {'Shrp':>5} | {'MaxDD':>7} | {'t-st':>5} | {'p-val':>6} | Verdict"
    )

    # ------------------------------------------------------------------
    # STRATEGY 1: OPENING GAP DIRECTIONAL
    # ------------------------------------------------------------------
    print("--- STRATEGY 1: US OPENING GAP DIRECTIONAL (40 Liquid US Stocks) ---")
    print(header)
    print("-" * 125)

    s1_configs = [
        ("Gap Cont | >=1.5% | 0D (O->C)", dict(mode="continuation", min_gap_pct=1.5, hold_days=0)),
        ("Gap Fade | >=1.5% | 0D (O->C)", dict(mode="fade", min_gap_pct=1.5, hold_days=0)),
        ("Gap Cont | >=3.0% | 0D (O->C)", dict(mode="continuation", min_gap_pct=3.0, hold_days=0)),
        ("Gap Fade | >=3.0% | 0D (O->C)", dict(mode="fade", min_gap_pct=3.0, hold_days=0)),
        ("Gap Cont | >=2.0% | 3D Hold", dict(mode="continuation", min_gap_pct=2.0, hold_days=3)),
        ("Gap Fade | >=2.0% | 3D Hold", dict(mode="fade", min_gap_pct=2.0, hold_days=3)),
        ("Gap Cont | >=2.0% | 5D Hold", dict(mode="continuation", min_gap_pct=2.0, hold_days=5)),
        ("Gap Cont | >=2.0% | LongOnly 5D", dict(mode="continuation", direction="long_only", min_gap_pct=2.0, hold_days=5)),
        ("Gap Fade | >=2.0% | LongOnly 3D", dict(mode="fade", direction="long_only", min_gap_pct=2.0, hold_days=3)),
    ]

    s1_results = {}
    for label, kw in s1_configs:
        res = run_opening_gap_backtest(start_date=start_date, end_date=end_date, data_map=data_map, **kw)
        s1_results[label] = res
        print_row(label, res)

    # Print Gap Bucket Diagnostics (0D Open->Close)
    base_gap = s1_results["Gap Cont | >=1.5% | 0D (O->C)"]
    print("\n  [Gap Size Bucket Diagnostics: Raw Intraday Open -> Close Return]")
    for b in base_gap["gap_buckets"]:
        print(
            f"    {b['bucket']:<16} | N={b['count']:>5} | Avg O->C={b['avg_open_to_exit_pct']:>+6.3f}% | "
            f"%Pos={b['pct_positive']:>5.1f}% | t={b['t_stat']:>+5.2f} (p={b['p_value']:.4f})"
        )

    # ------------------------------------------------------------------
    # STRATEGY 2: LEADER -> FOLLOWER SUPPLY-CHAIN LEAD-LAG
    # ------------------------------------------------------------------
    print("\n--- STRATEGY 2: US LEADER -> FOLLOWER / SUPPLY-CHAIN LEAD-LAG ---")
    print(header)
    print("-" * 125)

    s2_configs = [
        ("L->F All | >=2.5% | LagOnly | 1D", dict(leader_move_pct=2.5, laggard_only=True, hold_days=1)),
        ("L->F All | >=2.5% | LagOnly | 3D", dict(leader_move_pct=2.5, laggard_only=True, hold_days=3)),
        ("L->F All | >=2.5% | LagOnly | 5D", dict(leader_move_pct=2.5, laggard_only=True, hold_days=5)),
        ("L->F All | >=2.5% | NoFilter | 3D", dict(leader_move_pct=2.5, laggard_only=False, hold_days=3)),
        ("L->F LongOnly | >=2.5% | Lag | 5D", dict(leader_move_pct=2.5, laggard_only=True, hold_days=5, direction="long_only")),
        ("L->F AI/Semis | >=3.0% | Lag | 3D", dict(cluster="ai_semis", leader_move_pct=3.0, laggard_only=True, hold_days=3)),
        ("L->F Banks | >=2.0% | Lag | 3D", dict(cluster="big_banks", leader_move_pct=2.0, laggard_only=True, hold_days=3)),
        ("L->F Energy | >=2.0% | Lag | 3D", dict(cluster="energy_oil", leader_move_pct=2.0, laggard_only=True, hold_days=3)),
    ]

    s2_results = {}
    for label, kw in s2_configs:
        res = run_leader_follower_backtest(start_date=start_date, end_date=end_date, data_map=data_map, **kw)
        s2_results[label] = res
        print_row(label, res)

    base_lf = s2_results["L->F All | >=2.5% | LagOnly | 3D"]
    print("\n  [Top 10 Leader -> Follower Pairs by t-stat (3D Hold, Laggard-Only)]")
    for p in base_lf["pair_stats"][:10]:
        print(
            f"    {p['leader']:<5} -> {p['follower']:<5} ({p['cluster']:<26}) | N={p['n_trades']:>3} | "
            f"SameDay r={p['same_day_corr']:>+5.2f} | Lag r={p['lag_corr']:>+5.2f} | "
            f"Win={p['win_rate']:>5.1f}% | Avg={p['avg_ret_pct']:>+6.3f}% | t={p['t_stat']:>+5.2f} (p={p['p_value']:.4f})"
        )

    # Pick best default runs to save for the UI
    best_s1 = max(s1_results.values(), key=lambda x: x["metrics"]["t_stat"])
    best_s2 = max(s2_results.values(), key=lambda x: x["metrics"]["t_stat"])
    saved = save_latest_report({
        "generated_at": datetime.now().isoformat(),
        "opening_gap": best_s1,
        "leader_follower": best_s2,
    })
    print(f"\nSaved latest research report to: {saved}")


if __name__ == "__main__":
    main()
