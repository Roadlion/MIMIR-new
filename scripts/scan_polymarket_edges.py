# scripts/scan_polymarket_edges.py
"""
Live CLI Scanner for MIMIR Polymarket Edges (Edge 3 & Edge 4).

Usage:
    python scripts/scan_polymarket_edges.py
    python scripts/scan_polymarket_edges.py --record-paper
    python scripts/scan_polymarket_edges.py --preview-closed
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.analytics.polymarket_edge_engine import (
    scan_edge3_crypto_buy_no,
    scan_edge4_equity_bearish,
    PolymarketPaperLedger,
)


def main():
    parser = argparse.ArgumentParser(description="MIMIR Live Polymarket Edge 3 & Edge 4 Scanner")
    parser.add_argument("--record-paper", action="store_true", help="Record actionable signals into state/polymarket_paper_trades.json")
    parser.add_argument("--preview-closed", action="store_true", help="Preview Edge 4 readings even if NYSE is closed")
    args = parser.parse_args()

    print("=" * 94)
    print("MIMIR POLYMARKET LIVE EDGE SCANNER — EDGE 3 (CRYPTO BUY-NO) & EDGE 4 (EQUITY BEARISH VETO/SHORT)")
    print("=" * 94)

    # ── EDGE 3: Crypto Buy-NO Fade ──────────────────────────────────────────
    print("\n[EDGE 3] Scanning active BTC / ETH / SOL Polymarket CLOB orderbooks vs Student-t...")
    e3 = scan_edge3_crypto_buy_no(force_refresh=True)
    print(f"  Active markets found: {e3['active_markets_found']} | Evaluated: {e3['markets_evaluated']} | Actionable BUY NO: {e3['actionable_count']} ({e3['cohorts_active']} cohorts)")

    if e3["actionable_signals"]:
        print("\n  ACTIONABLE EDGE 3 SIGNALS (Execute on Polymarket CLOB — BUY NO):")
        print(f"  {'Asset':5s} | {'Type':10s} | {'End':10s} | {'dRem':>4s} | {'YES Mid':>7s} | {'NO Ask':>6s} | {'Stu-t':>6s} | {'ExecEdge':>8s} | {'Risk%':>5s} | {'Warn':4s} | Question")
        print("  " + "-" * 110)
        for s in e3["actionable_signals"]:
            warn = "WARN" if s["parabolic_warning"] else "OK"
            print(
                f"  {s['asset']:5s} | {s['ctype']:10s} | {s['end_date']:10s} | {s['d_rem']:4d} | "
                f"{s['yes_mid']*100:6.1f}% | {s['no_ask']*100:5.1f}c | {s['p_student_t']*100:5.1f}% | "
                f"{s['exec_edge_no']*100:+7.1f}c | {s['per_trade_risk_pct']:4.1f}% | {warn:4s} | {s['question'][:46]}"
            )
    else:
        print("  No actionable Edge 3 signals right now (showing top 5 closest crypto dislocations):")
        for s in e3["top_watchlist"][:5]:
            print(
                f"    {s['asset']:4s} {s['ctype']:10s} end={s['end_date']} (d={s['d_rem']:2d}) | "
                f"YES={s['yes_mid']*100:4.1f}% vs Stu-t={s['p_student_t']*100:4.1f}% (diff={s['diff_mid']*100:+5.1f}%, exec={s['exec_edge_no']*100:+5.1f}c, spr={s['spread']*100:3.1f}c) | {s['question'][:44]}"
            )

    # ── EDGE 4: US Equity Bearish Signal & War Rig BUY Veto ─────────────────
    print("\n[EDGE 4] Scanning active US Equity Polymarket markets vs Student-t (NYSE calendar aware)...")
    e4 = scan_edge4_equity_bearish(force_refresh=True, allow_closed_market_preview=args.preview_closed)
    print(f"  NY Date: {e4['ny_date']} | NYSE Active: {e4['nyse_active_day']} | Status: {e4['status']}")

    if e4.get("assets"):
        print(f"\n  {'Ticker':6s} | {'Spot':>8s} | {'Mkts':>4s} | {'Poly Vol':>10s} | {'BullDisloc':>10s} | {'Earn?':>5s} | {'WarRig Veto':>11s} | {'5d Short?'}")
        print("  " + "-" * 84)
        for tk, info in sorted(e4["assets"].items(), key=lambda kv: kv[1]["bull_disloc"]):
            veto_s = "BLOCK BUY" if info["war_rig_buy_veto"] else "CLEAR"
            short_s = f"SHORT ({info['mt5_symbol_hint']})" if info["standalone_short_signal"] else "-"
            earn_s = "YES" if info["in_earnings_window"] else "no"
            print(
                f"  {tk:6s} | ${info['spot']:7.2f} | {info['n_markets']:4d} | ${info['total_poly_volume']:9,.0f} | "
                f"{info['bull_disloc_pct']:+9.2f}% | {earn_s:>5s} | {veto_s:>11s} | {short_s}"
            )
    else:
        print(f"  {e4.get('note', 'No active liquid equity price-target markets found.')}")

    if e4.get("short_signals"):
        print("\n  ACTIONABLE EDGE 4 SHORT SIGNALS (MT5 CFD / IBKR — 5 Trading Day Hold):")
        for s in e4["short_signals"]:
            print(
                f"    SHORT {s['ticker']} ({s['mt5_symbol_hint']}) | Ref=${s['entry_reference_price']:.2f} | "
                f"SL=${s['stop_loss']:.2f} | TP=${s['target_price']:.2f} | Disloc={s['bull_disloc_pct']:+.2f}% | Earn={s['in_earnings_window']}"
            )

    if args.record_paper:
        ledger = PolymarketPaperLedger()
        a3 = ledger.record_edge3_signals(e3.get("actionable_signals", []))
        a4 = ledger.record_edge4_signals(e4.get("short_signals", []))
        print(f"\n[PAPER LEDGER] Recorded {len(a3)} new Edge 3 trades and {len(a4)} new Edge 4 trades -> {ledger.path}")


if __name__ == "__main__":
    main()
