# backend/app/routers/polymarket.py
"""
FastAPI Router for MIMIR Polymarket Quantitative Edges (Edge 3 & Edge 4).
Endpoints:
  GET  /api/v1/polymarket/edge3         -> Live Crypto Buy-NO fade signals
  GET  /api/v1/polymarket/edge4         -> Live US Equity Bearish shorts & War Rig vetos
  GET  /api/v1/polymarket/veto/{ticker} -> Single-ticker War Rig BUY veto status
  GET  /api/v1/polymarket/paper         -> Forward paper-trade ledger
  POST /api/v1/polymarket/paper/record  -> Scan & log current actionable Edge 3/4 paper trades
  GET  /api/v1/polymarket/macro         -> Path B: Live FOMC & Recession Macro Pulse
  GET  /api/v1/polymarket/cross-market  -> Path B: Unified Equities + Futures + Crypto MT5 signals
  POST /api/v1/polymarket/mt5/execute   -> Path B: Guarded MT5 dry-run preview or live execution
  GET  /api/v1/polymarket/mt5/positions -> Path B: Open Polymarket-originated MT5 positions & log
"""

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional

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
from ..analytics.polymarket_cross_market import (
    DEFAULT_COOLDOWN_HOURS,
    DEFAULT_MAX_CONCURRENT_POSITIONS,
    DEFAULT_MAX_LOT_SIZE,
    DEFAULT_RISK_USD,
    execute_polymarket_signal_on_mt5,
    get_polymarket_mt5_positions_and_log,
    scan_cross_market_mt5_signals,
    scan_polymarket_macro_pulse,
)

router = APIRouter()


class PolymarketMT5ExecuteRequest(BaseModel):
    mt5_symbol: str
    action: str  # BUY or SELL
    sl_pct: float = Field(4.0, ge=0.3, le=15.0)
    tp_pct: float = Field(6.0, ge=0.5, le=30.0)
    risk_usd: float = Field(DEFAULT_RISK_USD, ge=1.0, le=5000.0)
    lot_size: Optional[float] = Field(None, gt=0.0, le=10.0)
    dry_run: bool = True
    source_edge: str = "CROSS_MARKET"
    hold_days: int = Field(5, ge=1, le=30)
    max_lot_size: float = Field(DEFAULT_MAX_LOT_SIZE, gt=0.0, le=10.0)
    max_concurrent_positions: int = Field(DEFAULT_MAX_CONCURRENT_POSITIONS, ge=1, le=10)
    cooldown_hours: float = Field(DEFAULT_COOLDOWN_HOURS, ge=0.0, le=336.0)
    allow_duplicate: bool = False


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


@router.get("/macro")
def get_polymarket_macro_pulse(
    force_refresh: bool = Query(False),
) -> Dict[str, Any]:
    """Path B: Live Polymarket FOMC expected bps, 24h shock, and US recession probability."""
    return scan_polymarket_macro_pulse(force_refresh=force_refresh)


@router.get("/cross-market")
def get_polymarket_cross_market_signals(
    force_refresh: bool = Query(False),
    preview_closed_equities: bool = Query(False),
) -> Dict[str, Any]:
    """Path B: Unified Polymarket -> MT5 cross-market signals (US Equities, Futures Gold/SPX, Crypto)."""
    return scan_cross_market_mt5_signals(
        force_refresh=force_refresh,
        preview_closed_equities=preview_closed_equities,
    )


@router.post("/mt5/execute")
def execute_polymarket_mt5_trade(req: PolymarketMT5ExecuteRequest) -> Dict[str, Any]:
    """Path B: Previews (`dry_run=true`) or executes (`dry_run=false`) a Polymarket signal on MT5."""
    return execute_polymarket_signal_on_mt5(
        mt5_symbol=req.mt5_symbol,
        action=req.action,
        sl_pct=req.sl_pct,
        tp_pct=req.tp_pct,
        risk_usd=req.risk_usd,
        lot_size=req.lot_size,
        dry_run=req.dry_run,
        source_edge=req.source_edge,
        hold_days=req.hold_days,
        max_lot_size=req.max_lot_size,
        max_concurrent_positions=req.max_concurrent_positions,
        cooldown_hours=req.cooldown_hours,
        allow_duplicate=req.allow_duplicate,
    )


@router.get("/mt5/positions")
def get_polymarket_mt5_positions() -> Dict[str, Any]:
    """Path B: Returns open MT5 positions opened by Polymarket signals (magic 202620) & execution history."""
    return get_polymarket_mt5_positions_and_log()
