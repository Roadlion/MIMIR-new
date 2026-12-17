# backend/app/routers/polymarket.py
"""
FastAPI Router for MIMIR Polymarket Quantitative Edges (Edge 3 & Edge 4).
Endpoints:
  GET  /api/v1/polymarket/edge3         -> Live Crypto Buy-NO fade signals
  GET  /api/v1/polymarket/edge4         -> Live US Equity Bearish shorts & War Rig vetos
  GET  /api/v1/polymarket/veto/{ticker} -> Single-ticker War Rig BUY veto status
  GET  /api/v1/polymarket/paper         -> Forward paper-trade ledger
  POST /api/v1/polymarket/paper/record  -> Scan & log current actionable Edge 3/4 paper trades
"""

from fastapi import APIRouter, Query
from typing import Dict, Any

from ..analytics.polymarket_edge_engine import (
    EDGE3_MAX_DAYS,
    EDGE3_MIN_MID_DIFF,
    EDGE3_MIN_EXEC_EDGE,
    EDGE3_MAX_SPREAD,
    EDGE4_MAX_DAYS,
    EDGE4_VETO_THRESHOLD,
    EDGE4_SHORT_THRESHOLD,
    scan_edge3_crypto_buy_no,
    scan_edge4_equity_bearish,
    is_buy_blocked_by_polymarket,
    PolymarketPaperLedger,
)

router = APIRouter()


@router.get("/edge3")
def get_edge3_crypto_signals(
    max_days: int = Query(EDGE3_MAX_DAYS, ge=1, le=60),
    min_mid_diff: float = Query(EDGE3_MIN_MID_DIFF, ge=0.02, le=0.50),
    min_exec_edge: float = Query(EDGE3_MIN_EXEC_EDGE, ge=0.01, le=0.50),
    max_spread: float = Query(EDGE3_MAX_SPREAD, ge=0.01, le=0.20),
    force_refresh: bool = Query(False),
) -> Dict[str, Any]:
    """Live Edge 3 scan: Crypto (BTC/ETH/SOL) Polymarket overpriced targets -> BUY NO."""
    return scan_edge3_crypto_buy_no(
        max_days=max_days,
        min_mid_diff=min_mid_diff,
        min_exec_edge=min_exec_edge,
        max_spread=max_spread,
        force_refresh=force_refresh,
    )


@router.get("/edge4")
def get_edge4_equity_signals(
    max_days: int = Query(EDGE4_MAX_DAYS, ge=1, le=60),
    veto_threshold: float = Query(EDGE4_VETO_THRESHOLD, ge=-0.50, le=-0.01),
    short_threshold: float = Query(EDGE4_SHORT_THRESHOLD, ge=-0.50, le=-0.01),
    force_refresh: bool = Query(False),
    preview_closed: bool = Query(False),
) -> Dict[str, Any]:
    """Live Edge 4 scan: US Equity Bearish Polymarket signals & War Rig BUY vetos (NYSE active days only)."""
    return scan_edge4_equity_bearish(
        max_days=max_days,
        veto_threshold=veto_threshold,
        short_threshold=short_threshold,
        force_refresh=force_refresh,
        allow_closed_market_preview=preview_closed,
    )


@router.get("/veto/{ticker}")
def check_war_rig_polymarket_veto(ticker: str) -> Dict[str, Any]:
    """Checks whether War Rig BUY execution is currently vetoed by Polymarket for a US stock."""
    blocked, reason = is_buy_blocked_by_polymarket(ticker.upper())
    return {
        "ticker": ticker.upper(),
        "blocked": blocked,
        "reason": reason,
    }


@router.get("/paper")
def get_paper_ledger() -> Dict[str, Any]:
    """Returns persisted forward paper-trading ledger for Edge 3 & Edge 4."""
    return PolymarketPaperLedger().load()


@router.post("/paper/record")
def record_live_paper_signals(force_refresh: bool = Query(True)) -> Dict[str, Any]:
    """Scans live Edge 3 & Edge 4 signals and logs any new actionable paper trades (with cooldown/dedup)."""
    e3 = scan_edge3_crypto_buy_no(force_refresh=force_refresh)
    e4 = scan_edge4_equity_bearish(force_refresh=force_refresh)
    ledger = PolymarketPaperLedger()
    added_e3 = ledger.record_edge3_signals(e3.get("actionable_signals", []))
    added_e4 = ledger.record_edge4_signals(e4.get("short_signals", []))
    return {
        "edge3_added": len(added_e3),
        "edge4_added": len(added_e4),
        "edge3_new_trades": added_e3,
        "edge4_new_trades": added_e4,
        "nyse_active_day": e4.get("nyse_active_day", False),
    }
