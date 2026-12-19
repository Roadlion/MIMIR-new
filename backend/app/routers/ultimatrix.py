# backend/app/routers/ultimatrix.py
"""
FastAPI Router for the Toggleable Ultimatrix Alpha Factory, Sector News Event-Study,
and Runtime Exit Calibration Controls.
"""

from typing import Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..config import get_settings
from ..database import get_db_connection
from ..analytics.ultimatrix.news_event_study import backfill_unclassified_articles, compute_news_event_study
from ..analytics.ultimatrix.meta_calibrator import promote_candidate_by_id
from ..analytics.ultimatrix.runtime_config import reset_ultimatrix_runtime_params
from ..analytics.ultimatrix.schema import ensure_ultimatrix_schema
from ..services.ultimatrix_controller import get_ultimatrix_status, toggle_ultimatrix

router = APIRouter(prefix="/api/v1/ultimatrix", tags=["ultimatrix"])
settings = get_settings()


class ToggleUltimatrixRequest(BaseModel):
    enabled: bool
    mode: Literal["OVERNIGHT_LOOP", "SINGLE_RUN"] = "OVERNIGHT_LOOP"
    generations: int = Field(48, ge=6, le=100)


class PromoteCandidateRequest(BaseModel):
    target: Literal["SIMULATE", "APPLY_RUNTIME_PARAMS", "SHADOW_PAPER"] = "APPLY_RUNTIME_PARAMS"


@router.get("/status")
def api_ultimatrix_status():
    try:
        return get_ultimatrix_status()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/toggle")
def api_ultimatrix_toggle(req: ToggleUltimatrixRequest):
    try:
        return toggle_ultimatrix(enabled=req.enabled, mode=req.mode, generations=req.generations)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/candidates")
def api_ultimatrix_candidates(limit: int = 30):
    ensure_ultimatrix_schema()
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute(f"""
            SELECT id, name, candidate_type, formula_expr, gp_tree_str, co_evolved_params,
                   warzone_fitness, min_fold_score, mean_fold_score,
                   crucible_score, double_fric_exc, bag_min_exc, jitter_min_exc,
                   holdout_return, holdout_excess_ret, holdout_mdd, holdout_win_rate,
                   backtest_history_id, status, is_live_ready, created_at, promoted_at
            FROM {settings.mimir_schema}.mimir_ultimatrix_candidates
            ORDER BY created_at DESC, crucible_score DESC NULLS LAST
            LIMIT %s
        """, (max(1, min(100, limit)),))
        rows = cur.fetchall()
        out = []
        for r in rows:
            out.append({
                "id": r[0],
                "name": r[1],
                "candidate_type": r[2],
                "formula_expr": r[3],
                "gp_tree_str": r[4],
                "co_evolved_params": r[5],
                "warzone_fitness": r[6],
                "min_fold_score": r[7],
                "mean_fold_score": r[8],
                "crucible_score": r[9],
                "double_fric_exc": r[10],
                "bag_min_exc": r[11],
                "jitter_min_exc": r[12],
                "holdout_return": r[13],
                "holdout_excess_ret": r[14],
                "holdout_mdd": r[15],
                "holdout_win_rate": r[16],
                "backtest_history_id": r[17],
                "status": r[18],
                "is_live_ready": bool(r[19]),
                "created_at": r[20].strftime("%Y-%m-%d %H:%M") if r[20] else None,
                "promoted_at": r[21].strftime("%Y-%m-%d %H:%M") if r[21] else None,
            })
        return {"candidates": out}
    finally:
        cur.close()
        conn.close()


@router.get("/news-matrix")
def api_ultimatrix_news_matrix(limit: int = 50):
    ensure_ultimatrix_schema()
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute(f"""
            SELECT sector_etf, sub_category, event_type, source_tier, horizon_days,
                   sample_count, raw_mean_excess_ret, shrunk_weight, hit_rate, ic_tstat, updated_at
            FROM {settings.mimir_schema}.mimir_news_event_study
            ORDER BY sample_count DESC, shrunk_weight DESC
            LIMIT %s
        """, (max(1, min(200, limit)),))
        rows = cur.fetchall()
        return {
            "matrix": [
                {
                    "sector_etf": r[0],
                    "sub_category": r[1],
                    "event_type": r[2],
                    "source_tier": r[3],
                    "horizon_days": r[4],
                    "sample_count": r[5],
                    "raw_mean_excess_ret": r[6],
                    "shrunk_weight": r[7],
                    "hit_rate": r[8],
                    "ic_tstat": r[9],
                    "updated_at": r[10].strftime("%Y-%m-%d %H:%M") if r[10] else None,
                }
                for r in rows
            ]
        }
    finally:
        cur.close()
        conn.close()


@router.post("/news-matrix/refresh")
def api_ultimatrix_news_refresh():
    try:
        ensure_ultimatrix_schema()
        backfilled = backfill_unclassified_articles(batch_limit=300000)
        res = compute_news_event_study()
        return {"ok": True, "backfilled": backfilled, "total_buckets": res.get("total_buckets", 0), "events_analyzed": res.get("events_analyzed", 0)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/promote/{candidate_id}")
def api_ultimatrix_promote(candidate_id: int, req: PromoteCandidateRequest):
    res = promote_candidate_by_id(candidate_id, target=req.target)
    if not res.get("success"):
        raise HTTPException(status_code=400, detail=res.get("message", "Promotion failed"))
    return res


@router.post("/reset-defaults")
def api_ultimatrix_reset_defaults():
    return {"ok": True, "runtime_params": reset_ultimatrix_runtime_params()}
