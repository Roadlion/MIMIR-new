# scripts/pepperstone_paper_top_mover.py
r"""
Pepperstone -> MT5 Paper Account Multi-Asset Top Mover & War Rig Trader
=======================================================================
Scans what Pepperstone can trade from your local MT5 Pepperstone databases,
matches every asset against your active MT5 Paper Account (MetaQuotes-Demo),
ranks multi-asset opportunities (Commodities, Forex, Indices, Crypto, ETFs,
US Stocks) using Top Mover Momentum + War Rig News Catalysts, and allocates
a small virtual budget ($100 - $500, max 3-5 positions).

Usage examples:
  1. Scan & display matched Pepperstone assets + top movers + $300 basket:
     .\.venv\Scripts\python.exe scripts\pepperstone_paper_top_mover.py --scan

  2. Dry-run execute the top 4 movers within a $300 budget:
     .\.venv\Scripts\python.exe scripts\pepperstone_paper_top_mover.py --budget 300 --max-positions 4 --dry-run

  3. Live paper execute on MT5 (or run continuous loop every 60s):
     .\.venv\Scripts\python.exe scripts\pepperstone_paper_top_mover.py --budget 300 --max-positions 4 --execute
     .\.venv\Scripts\python.exe scripts\pepperstone_paper_top_mover.py --budget 300 --max-positions 4 --loop 60
"""

import argparse
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from backend.app.analytics.pepperstone_scanner import (
    match_pepperstone_to_paper_mt5,
    scan_and_rank_multi_asset_movers,
    execute_small_budget_basket,
)


def print_scan_report(scan: dict) -> None:
    if not scan.get("connected"):
        print(f"[ERROR] {scan.get('error')}")
        return

    acc = scan.get("paper_account", {})
    print("\n" + "=" * 105)
    print("PEPPERSTONE -> MT5 PAPER ACCOUNT MULTI-ASSET SCANNER & SMALL-BUDGET ALLOCATOR")
    print("=" * 105)
    print(
        f"Paper Account : {acc.get('name')} (Login: {acc.get('login')} | Server: {acc.get('server')})\n"
        f"MT5 Balance   : ${acc.get('balance', 0):,.2f} | Leverage: 1:{acc.get('leverage', 100)} | "
        f"Algo Trading: {'ENABLED (READY)' if acc.get('trade_allowed') else 'DISABLED IN TERMINAL (Press Ctrl+E in MT5)'}\n"
        f"Virtual Budget: ${scan.get('virtual_budget_usd'):.2f} Cap | Max Positions: {scan.get('max_positions')} "
        f"(~${scan.get('per_trade_budget_usd'):.2f}/slot) | Timeframe: {scan.get('timeframe')}\n"
        f"Universe      : {scan.get('total_scanned')} Matched Pepperstone Assets Scanned "
        f"({scan.get('affordable_count')} fit inside your ${scan.get('virtual_budget_usd'):.0f} budget)"
    )
    print("-" * 105)
    print(
        f"{'Rank':<4} | {'Pepperstone':<10} | {'Paper MT5':<9} | {'Category':<14} | {'Dir':<4} | "
        f"{'Score':<5} | {'Price':>9} | {'Move(ATR)':>9} | {'VolSurge':>8} | {'RSI':>5} | "
        f"{'Lots':>5} | {'Margin$':>7} | {'Catalyst / Signal'}"
    )
    print("-" * 105)

    for idx, c in enumerate(scan.get("top_movers", [])[:18], 1):
        budget_flag = "" if c["fits_budget"] else " [OVER BUDGET]"
        print(
            f"{idx:<4} | {c['pepperstone_symbol']:<10} | {c['paper_mt5_symbol']:<9} | {c['category'][:14]:<14} | "
            f"{c['direction']:<4} | {c['total_score']:>5.1f} | {c['price']:>9.2f} | "
            f"{c['move_in_atrs']:>+8.2f}x | {c['rel_volume']:>7.2f}x | {c['rsi_14']:>5.1f} | "
            f"{c['recommended_lots']:>5.2f} | ${c['est_margin_usd']:>6.2f} | {c['catalyst_note']}{budget_flag}"
        )

    basket = scan.get("allocated_basket", [])
    print("\n" + "=" * 105)
    print(
        f"RECOMMENDED SMALL-BUDGET PORTFOLIO BASKET ({len(basket)}/{scan.get('max_positions')} slots | "
        f"Used Margin: ${scan.get('allocated_margin_usd'):.2f} / ${scan.get('virtual_budget_usd'):.2f} | "
        f"Remaining: ${scan.get('remaining_budget_usd'):.2f})"
    )
    print("=" * 105)
    if not basket:
        print("  No candidates met the minimum score & budget criteria.")
    else:
        for i, b in enumerate(basket, 1):
            print(
                f"  [{i}] {b['direction']} {b['recommended_lots']} lots {b['paper_mt5_symbol']} "
                f"(Pepperstone: {b['pepperstone_symbol']} | {b['category']}) @ ${b['price']:.2f} | "
                f"SL: ${b['sl_price']:.2f} (-${b['est_risk_usd']:.2f} risk) | "
                f"TP: ${b['tp_price']:.2f} (+${b['est_reward_usd']:.2f} target) | "
                f"Margin: ${b['est_margin_usd']:.2f} | Score: {b['total_score']:.1f}"
            )
    print("=" * 105 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Pepperstone -> MT5 Paper Account Multi-Asset Top Mover Trader")
    parser.add_argument("--scan", action="store_true", help="Scan and display matched Pepperstone top movers and basket")
    parser.add_argument("--match-full", action="store_true", help="Include all 2,000+ Pepperstone cached history symbols in match summary")
    parser.add_argument("--budget", type=float, default=300.0, help="Virtual budget cap in USD (default: 300.0, range $100-$500)")
    parser.add_argument("--max-positions", type=int, default=4, help="Maximum concurrent positions (default: 4)")
    parser.add_argument("--timeframe", type=str, default="M15", help="Timeframe: M1, M5, M15, M30, H1, H4, D1 (default: M15)")
    parser.add_argument("--min-score", type=float, default=30.0, help="Minimum composite score (0-100) to enter a trade (default: 30.0)")
    parser.add_argument("--categories", type=str, default="", help="Optional comma-separated filter: Commodities,Forex,Indices,Cryptocurrencies,ETFs,Stocks")
    parser.add_argument("--allow-short", action="store_true", help="Allow SHORT signals on bearish breakdown movers")
    parser.add_argument("--execute", action="store_true", help="Execute the allocated basket on the MT5 Paper Account")
    parser.add_argument("--dry-run", action="store_true", help="Simulate order placement without sending deals to MT5")
    parser.add_argument("--loop", type=int, default=0, help="Run continuously every N seconds (0 = run once)")
    args = parser.parse_args()

    if args.match_full:
        m = match_pepperstone_to_paper_mt5(include_full_history=True)
        print(f"\n[FULL CATALOG MATCH] Discovered {m.get('total_pepperstone_discovered')} Pepperstone symbols -> "
              f"Matched {m.get('matched_count')} on {m.get('paper_account', {}).get('server')}!")
        print(f"Breakdown by Category: {m.get('by_category')}")

    cat_list = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else None

    def _run_once():
        scan = scan_and_rank_multi_asset_movers(
            timeframe=args.timeframe,
            virtual_budget_usd=args.budget,
            max_positions=args.max_positions,
            categories=cat_list,
            allow_short=args.allow_short,
        )
        print_scan_report(scan)

        if args.execute or args.dry_run:
            res = execute_small_budget_basket(
                virtual_budget_usd=args.budget,
                max_positions=args.max_positions,
                timeframe=args.timeframe,
                min_score=args.min_score,
                categories=cat_list,
                allow_short=args.allow_short,
                dry_run=args.dry_run,
            )
            print("--- EXECUTION SUMMARY ---")
            for ex in res.get("executions", []):
                print(
                    f"  -> [{ex['status']}] {ex['action']} {ex['lots']} lots {ex['paper_mt5_symbol']} "
                    f"(Pepperstone: {ex['pepperstone_symbol']}) @ {ex['price']} | "
                    f"SL: {ex['sl_price']} | TP: {ex['tp_price']} | Margin: ${ex['est_margin_usd']:.2f}"
                )
            for sk in res.get("skipped", []):
                print(f"  -> [SKIPPED] {sk['symbol']}: {sk['reason']}")
            print(f"Remaining Virtual Budget: ${res.get('remaining_budget_after_usd', 0):.2f}\n")

    if args.loop > 0:
        print(f"[LOOP] Starting continuous Pepperstone -> MT5 Paper Top-Mover loop every {args.loop}s (Ctrl+C to stop)...")
        try:
            while True:
                _run_once()
                time.sleep(args.loop)
        except KeyboardInterrupt:
            print("\n[STOPPED] Loop terminated by user.")
    else:
        _run_once()


if __name__ == "__main__":
    main()
