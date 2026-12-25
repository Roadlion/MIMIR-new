# backend/app/routers/edge_lab.py
"""
REST API Router for MIMIR US Strategy Edge Lab (/edge-lab).
Provides live statistical backtesting and cached research report loading
for Opening Gap Directional and Leader -> Follower Supply-Chain strategies.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..analytics.us_edge_lab import (
    GAP_UNIVERSE,
    SUPPLY_CHAIN_CLUSTERS,
    load_latest_report,
    run_leader_follower_backtest,
    run_opening_gap_backtest,
)
from ..analytics.us_edge_fundamentals import analyze_pair_fundamentals
from ..analytics.us_forward_tracker import (
    delete_forward_test,
    list_and_evaluate_forward_tests,
    register_forward_test,
)

router = APIRouter(prefix="/api/v1/edge-lab", tags=["edge-lab"])


class OpeningGapRequest(BaseModel):
    start_date: str = Field("2021-01-01", description="YYYY-MM-DD")
    end_date: Optional[str] = Field(None, description="YYYY-MM-DD (defaults to today)")
    mode: str = Field("continuation", description="continuation or fade")
    direction: str = Field("both", description="both, long_only, or short_only")
    min_gap_pct: float = Field(1.5, ge=0.2, le=20.0)
    max_gap_pct: float = Field(15.0, ge=1.0, le=50.0)
    hold_days: int = Field(0, ge=0, le=20)
    rvol_min: float = Field(0.0, ge=0.0, le=10.0)
    slippage_bps: float = Field(5.0, ge=0.0, le=100.0)
    oos_split_date: Optional[str] = Field(None, description="YYYY-MM-DD IS/OOS split")
    tickers: Optional[List[str]] = None


class LeaderFollowerRequest(BaseModel):
    start_date: str = Field("2021-01-01", description="YYYY-MM-DD")
    end_date: Optional[str] = Field(None, description="YYYY-MM-DD (defaults to today)")
    cluster: str = Field("all", description="all or cluster key")
    leader_move_pct: float = Field(2.5, ge=0.5, le=20.0)
    laggard_only: bool = Field(True)
    laggard_ratio_max: float = Field(0.5, ge=-1.0, le=2.0)
    hold_days: int = Field(3, ge=1, le=20)
    direction: str = Field("both", description="both, long_only, or short_only")
    min_dependency_score: int = Field(0, ge=0, le=100)
    exclude_rivals: bool = Field(False)
    slippage_bps: float = Field(5.0, ge=0.0, le=100.0)
    oos_split_date: Optional[str] = Field(None, description="YYYY-MM-DD IS/OOS split")


class RegisterForwardTestRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    strategy: str = Field(..., description="opening_gap or leader_follower")
    params: Dict[str, Any]
    forward_start_date: Optional[str] = Field(None, description="YYYY-MM-DD (defaults to today)")
    is_snapshot: Optional[Dict[str, Any]] = None


@router.get("/meta")
def get_edge_lab_meta() -> Dict[str, Any]:
    return {
        "gap_universe": GAP_UNIVERSE,
        "clusters": {
            k: {"name": v["name"], "leader": v["leader"], "followers": v["followers"]}
            for k, v in SUPPLY_CHAIN_CLUSTERS.items()
        },
        "default_start_date": "2021-01-01",
        "default_end_date": datetime.now().strftime("%Y-%m-%d"),
    }


@router.get("/latest")
def get_latest_research_report() -> Dict[str, Any]:
    report = load_latest_report()
    if report is None:
        return {"has_report": False}
    return {"has_report": True, **report}


@router.post("/run/opening-gap")
def api_run_opening_gap(req: OpeningGapRequest) -> Dict[str, Any]:
    try:
        return run_opening_gap_backtest(
            start_date=req.start_date,
            end_date=req.end_date,
            mode=req.mode,
            direction=req.direction,
            min_gap_pct=req.min_gap_pct,
            max_gap_pct=req.max_gap_pct,
            hold_days=req.hold_days,
            rvol_min=req.rvol_min,
            slippage_bps=req.slippage_bps,
            oos_split_date=req.oos_split_date,
            tickers=req.tickers,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Opening Gap backtest failed: {exc}")


@router.post("/run/leader-follower")
def api_run_leader_follower(req: LeaderFollowerRequest) -> Dict[str, Any]:
    try:
        return run_leader_follower_backtest(
            start_date=req.start_date,
            end_date=req.end_date,
            cluster=req.cluster,
            leader_move_pct=req.leader_move_pct,
            laggard_only=req.laggard_only,
            laggard_ratio_max=req.laggard_ratio_max,
            hold_days=req.hold_days,
            direction=req.direction,
            min_dependency_score=req.min_dependency_score,
            exclude_rivals=req.exclude_rivals,
            slippage_bps=req.slippage_bps,
            oos_split_date=req.oos_split_date,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Leader-Follower backtest failed: {exc}")


@router.get("/forward-tests")
def api_list_forward_tests(refresh: bool = False) -> Dict[str, Any]:
    try:
        items = list_and_evaluate_forward_tests(force_refresh=refresh)
        return {"items": items, "count": len(items)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Forward-test evaluation failed: {exc}")


@router.post("/forward-tests")
def api_register_forward_test(req: RegisterForwardTestRequest) -> Dict[str, Any]:
    try:
        entry = register_forward_test(
            name=req.name,
            strategy=req.strategy,
            params=req.params,
            forward_start_date=req.forward_start_date,
            is_snapshot=req.is_snapshot,
        )
        return {"created": True, "item": entry}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to register forward test: {exc}")


@router.delete("/forward-tests/{test_id}")
def api_delete_forward_test(test_id: str) -> Dict[str, Any]:
    ok = delete_forward_test(test_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Forward test not found")
    return {"deleted": True, "id": test_id}


@router.get("/pair-fundamentals/{leader}/{follower}")
def api_pair_fundamentals(leader: str, follower: str) -> Dict[str, Any]:
    """
    Returns qualitative supply-chain dependency profile + side-by-side
    financial statement analysis (TTM metrics, Health Grade, quarterly
    revenue & operating margin trends) for a Leader -> Follower pair.
    """
    try:
        return analyze_pair_fundamentals(leader, follower)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Fundamental analysis failed: {exc}")
