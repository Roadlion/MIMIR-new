# backend/app/routers/mt5_trading.py
"""
API Router for Direct MetaTrader 5 Live Trading Operations.
Provides endpoints for account status, active positions, manual order execution,
and live trading configuration.
"""

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from typing import Optional, List, Dict, Any

from backend.app.integration.mt5_executor import (
    get_mt5_account_info,
    get_mt5_positions,
    send_mt5_order,
    close_mt5_positions,
    close_all_mt5_positions,
    DEFAULT_LOT_SIZE,
    DEFAULT_MAGIC_NUMBER,
    LIVE_TRADING_ENABLED,
)
import backend.app.integration.mt5_executor as mt5_exec
from backend.app.services.mt5_live_engine import (
    get_engine_status,
    start_live_engine,
    stop_live_engine,
    update_live_config,
)
from backend.app.analytics.mt5_risk_analyzer import (
    fetch_and_pair_mt5_deals,
    compute_risk_metrics,
    compute_strategy_breakdown,
    run_monte_carlo_stress_test,
    run_volatility_scenario_stress_test,
    run_regime_detection_analysis,
)
from backend.app.analytics.pepperstone_scanner import (
    match_pepperstone_to_paper_mt5,
    scan_and_rank_multi_asset_movers,
    execute_small_budget_basket,
)

router = APIRouter(prefix="/api/mt5", tags=["MT5 Direct Live Trading"])


class MT5LiveConfigModel(BaseModel):
    strategy_id: Optional[str] = None
    symbol: Optional[str] = None
    timeframe: Optional[str] = None
    lot_size: Optional[float] = None
    poll_interval: Optional[float] = None
    max_open_positions: Optional[int] = None
    live_trading_enabled: Optional[bool] = None
    profit_lock_ratio: Optional[float] = None
    profit_lock_trigger_atr: Optional[float] = None
    profit_lock_min_usd: Optional[float] = None
    cooldown_minutes: Optional[float] = None
    enable_mean_exit: Optional[bool] = None
    zscore_exit: Optional[float] = None
    enable_time_exit: Optional[bool] = None
    max_holding_minutes: Optional[float] = None
    strategy_slots: Optional[Dict[str, Dict[str, Any]]] = None
    max_total_lots_per_symbol: Optional[float] = None
    max_total_open_positions: Optional[int] = None
    max_daily_floating_loss_usd: Optional[float] = None
    enable_regime_routing: Optional[bool] = None
    enable_news_regime: Optional[bool] = None
    enable_news_session_filter: Optional[bool] = None
    enable_sector_rotation_filter: Optional[bool] = None
    enable_profit_cap_guard: Optional[bool] = None
    profit_cap_ratio: Optional[float] = None
    profit_cap_days: Optional[int] = None
    starter_risk_usd: Optional[float] = None
    profit_cap_halt_minutes: Optional[float] = None
    min_hold_minutes_mean_exit: Optional[float] = None
    min_profit_atr_mean_exit: Optional[float] = None


@router.get("/engine/status")
def get_live_engine_status():
    """Returns the comprehensive real-time trading engine state."""
    return get_engine_status()


@router.post("/engine/start")
def start_engine():
    """Starts the autonomous tick-by-tick real-time trading loop."""
    return start_live_engine()


@router.post("/engine/stop")
def stop_engine():
    """Stops the autonomous real-time trading loop."""
    return stop_live_engine()


@router.post("/engine/config")
def update_engine_configuration(cfg: MT5LiveConfigModel):
    """Updates live strategy parameters, symbol, timeframe, or lot size."""
    data = cfg.dict(exclude_unset=True)
    if "live_trading_enabled" in data:
        mt5_exec.LIVE_TRADING_ENABLED = bool(data["live_trading_enabled"])
    updated = update_live_config(data)
    return {
        "success": True,
        "config": updated,
        "live_trading_enabled": mt5_exec.LIVE_TRADING_ENABLED,
    }


class MT5OrderRequest(BaseModel):
    ticker: str
    action: str  # OPEN_LONG, OPEN_SHORT, CLOSE_LONG, CLOSE_SHORT, BUY, SELL
    volume: float = DEFAULT_LOT_SIZE
    sl_pct: float = 0.0
    tp_pct: float = 0.0
    comment: str = "MIMIR Direct API Order"


class MT5ConfigUpdate(BaseModel):
    live_trading_enabled: Optional[bool] = None
    default_lot_size: Optional[float] = None


@router.get("/status")
def get_status():
    """Returns connection status, account summary, and live trading settings."""
    account_info = get_mt5_account_info()
    return {
        "live_trading_enabled": mt5_exec.LIVE_TRADING_ENABLED,
        "default_lot_size": mt5_exec.DEFAULT_LOT_SIZE,
        "magic_number": mt5_exec.DEFAULT_MAGIC_NUMBER,
        "account_info": account_info,
    }


@router.post("/config")
def update_config(config: MT5ConfigUpdate):
    """Updates live trading settings (enable/disable, default lot size)."""
    if config.live_trading_enabled is not None:
        mt5_exec.LIVE_TRADING_ENABLED = config.live_trading_enabled
    if config.default_lot_size is not None and config.default_lot_size > 0:
        mt5_exec.DEFAULT_LOT_SIZE = config.default_lot_size
    return {
        "message": "MT5 configuration updated successfully.",
        "live_trading_enabled": mt5_exec.LIVE_TRADING_ENABLED,
        "default_lot_size": mt5_exec.DEFAULT_LOT_SIZE,
    }


@router.get("/positions")
def list_positions(symbol: Optional[str] = None):
    """Lists open MT5 positions directly from broker terminal."""
    positions = get_mt5_positions(symbol=symbol)
    return {
        "count": len(positions),
        "positions": positions,
    }


@router.post("/order")
def execute_order(order: MT5OrderRequest):
    """Places a direct market order or position closure on MT5."""
    result = send_mt5_order(
        ticker=order.ticker,
        action=order.action,
        volume=order.volume,
        sl_pct=order.sl_pct,
        tp_pct=order.tp_pct,
        comment=order.comment,
    )
    if not result.get("success"):
        raise HTTPException(status_code=400, detail=result.get("message"))
    return result


@router.post("/close-all")
def close_every_open_position(pnl_filter: Optional[str] = Query(default=None)):
    """Closes open MT5 positions across ALL symbols and strategies. Optional pnl_filter: PROFIT, LOSS, or ALL."""
    result = close_all_mt5_positions(magic=None, pnl_filter=pnl_filter)
    if not result.get("success") and result.get("closed_count", 0) == 0:
        raise HTTPException(status_code=400, detail=result.get("message"))
    return result


@router.post("/close-profitable")
def close_all_profitable_positions():
    """Closes every currently profitable open MT5 position across all symbols."""
    result = close_all_mt5_positions(magic=None, pnl_filter="PROFIT")
    if not result.get("success") and result.get("closed_count", 0) == 0:
        raise HTTPException(status_code=400, detail=result.get("message"))
    return result


@router.post("/close-losing")
def close_all_losing_positions():
    """Closes every currently losing open MT5 position across all symbols."""
    result = close_all_mt5_positions(magic=None, pnl_filter="LOSS")
    if not result.get("success") and result.get("closed_count", 0) == 0:
        raise HTTPException(status_code=400, detail=result.get("message"))
    return result


@router.post("/close/{ticker}")
def close_ticker_positions(ticker: str):
    """Closes all open MT5 positions for a specific ticker (across all strategies/magics)."""
    result = close_mt5_positions(ticker=ticker, magic=None)
    if not result.get("success"):
        raise HTTPException(status_code=400, detail=result.get("message"))
    return result


@router.get("/risk/analysis")
def get_risk_analysis(
    days: int = Query(default=90, ge=1, le=3650),
    symbol: Optional[str] = Query(default=None),
    magic: Optional[int] = Query(default=None),
    strategy_id: Optional[str] = Query(default=None),
):
    """
    Computes institutional risk metrics, per-strategy attribution, & Monte Carlo
    simulations from MT5 trade deals.
    """
    all_trades = fetch_and_pair_mt5_deals(days=days, symbol=symbol, magic=magic)
    by_strategy = compute_strategy_breakdown(all_trades)

    if strategy_id and strategy_id.upper() != "ALL":
        trades = [t for t in all_trades if t.get("strategy_id") == strategy_id]
    else:
        trades = all_trades

    metrics = compute_risk_metrics(trades)
    monte_carlo = run_monte_carlo_stress_test(trades)
    return {
        "success": True,
        "query": {
            "days": days,
            "symbol": symbol or "ALL",
            "magic": magic or "ALL",
            "strategy_id": strategy_id or "ALL",
        },
        "metrics": metrics,
        "monte_carlo": monte_carlo,
        "by_strategy": by_strategy,
    }


@router.get("/risk/scenarios")
def get_scenario_stress_test(
    symbol: str = Query(default="XAUUSD"),
    timeframe: str = Query(default="H1"),
    strategy_id: str = Query(default="ou_mean_reversion")
):
    """
    Simulates strategy resilience under parametric volatility shocks (1.0x, 1.5x, 2.0x, 3.0x).
    """
    result = run_volatility_scenario_stress_test(
        symbol=symbol,
        timeframe=timeframe,
        strategy_id=strategy_id
    )
    return {
        "success": True,
        "data": result
    }


@router.get("/regime/analyze")
def get_regime_analysis(
    symbol: str = Query(default="XAUUSD"),
    timeframe: str = Query(default="H1"),
    bars: int = Query(default=300, ge=40, le=2000),
    days: Optional[int] = Query(default=None, ge=1, le=730),
    start_date: Optional[str] = Query(default=None),
    end_date: Optional[str] = Query(default=None),
):
    """
    Pure-math Regime Detection Analyzer with past distribution & current bar 95% CI.
    Uses MT5 live feed when available, falling back to PostgreSQL server DB.
    """
    result = run_regime_detection_analysis(
        symbol=symbol,
        timeframe=timeframe,
        bars=bars,
        days=days,
        start_date=start_date,
        end_date=end_date,
    )
    return {
        "success": result.get("status") == "OK",
        "data": result,
    }


class SmallBudgetBasketRequest(BaseModel):
    virtual_budget_usd: float = 300.0
    max_positions: int = 4
    timeframe: str = "M15"
    min_score: float = 35.0
    categories: Optional[List[str]] = None
    allow_short: bool = False
    dry_run: bool = False


@router.get("/pepperstone/match")
def api_match_pepperstone_universe(
    include_full_history: bool = Query(default=False, description="Include all 2,000+ cached Pepperstone history folders")
):
    """
    Scans the local Pepperstone MT5 symbol databases and matches them against the
    currently connected MT5 Paper Account symbols, returning margin and contract specs.
    """
    return match_pepperstone_to_paper_mt5(include_full_history=include_full_history)


@router.get("/pepperstone/scan-movers")
def api_scan_pepperstone_top_movers(
    timeframe: str = Query(default="M15"),
    bars: int = Query(default=96, ge=25, le=1000),
    virtual_budget_usd: float = Query(default=300.0, ge=20.0, le=100000.0),
    max_positions: int = Query(default=4, ge=1, le=20),
    categories: Optional[str] = Query(default=None, description="Comma-separated categories e.g. Commodities,Forex,Indices,Stocks,ETFs,Cryptocurrencies"),
    allow_short: bool = Query(default=False),
):
    """
    Ranks matched Pepperstone -> MT5 Paper assets by Top Mover / Momentum Breakout
    and War Rig / News Sentiment catalysts within a small virtual budget ($100-$500).
    """
    cat_list = [c.strip() for c in categories.split(",") if c.strip()] if categories else None
    return scan_and_rank_multi_asset_movers(
        timeframe=timeframe,
        bars=bars,
        virtual_budget_usd=virtual_budget_usd,
        max_positions=max_positions,
        categories=cat_list,
        allow_short=allow_short,
    )


@router.post("/pepperstone/trade-basket")
def api_execute_pepperstone_basket(req: SmallBudgetBasketRequest):
    """
    Executes the top-ranked multi-asset basket on the MT5 Paper Account while enforcing
    the virtual budget cap ($100-$500) and maximum concurrent position limits.
    """
    return execute_small_budget_basket(
        virtual_budget_usd=req.virtual_budget_usd,
        max_positions=req.max_positions,
        timeframe=req.timeframe,
        min_score=req.min_score,
        categories=req.categories,
        allow_short=req.allow_short,
        dry_run=req.dry_run,
    )


