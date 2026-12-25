# backend/app/analytics/us_forward_tracker.py
"""
MIMIR Live Forward-Test Registry (WorldQuant BRAIN-Style OOS Tracker)
=====================================================================
Freezes strategy parameters at a specific timestamp/date and tracks true
out-of-sample (forward) performance on market data strictly AFTER the
freeze date. Persisted to outputs/us_edge_research/forward_tests.json.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .us_edge_lab import (
    CACHE_DIR,
    load_us_ohlcv,
    run_leader_follower_backtest,
    run_opening_gap_backtest,
)

FORWARD_TESTS_FILE = CACHE_DIR / "forward_tests.json"


def _load_registry() -> List[Dict[str, Any]]:
    if not FORWARD_TESTS_FILE.exists():
        return []
    try:
        with open(FORWARD_TESTS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_registry(items: List[Dict[str, Any]]) -> None:
    with open(FORWARD_TESTS_FILE, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)


def register_forward_test(
    name: str,
    strategy: str,
    params: Dict[str, Any],
    forward_start_date: Optional[str] = None,
    is_snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Freezes a strategy configuration into the Forward-Test Registry.
    Default forward_start_date is today (or user-specified OOS date for
    strict walk-forward tracking).
    """
    items = _load_registry()
    now_iso = datetime.now().isoformat()
    fwd_start = forward_start_date or datetime.now().strftime("%Y-%m-%d")

    entry = {
        "id": str(uuid.uuid4())[:8],
        "name": name.strip() or f"{strategy}_{fwd_start}",
        "strategy": strategy,
        "params": params,
        "frozen_at": now_iso,
        "forward_start_date": fwd_start,
        "is_snapshot": is_snapshot or {},
    }
    items.insert(0, entry)
    _save_registry(items)
    return entry


def delete_forward_test(test_id: str) -> bool:
    items = _load_registry()
    new_items = [x for x in items if x.get("id") != test_id]
    if len(new_items) == len(items):
        return False
    _save_registry(new_items)
    return True


def evaluate_forward_test(entry: Dict[str, Any], data_map: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Evaluates a single frozen strategy strictly from forward_start_date -> today.
    """
    fwd_start = entry.get("forward_start_date") or datetime.now().strftime("%Y-%m-%d")
    today = datetime.now().strftime("%Y-%m-%d")
    strategy = entry.get("strategy", "opening_gap")
    params = dict(entry.get("params") or {})

    # Override date window strictly to the forward period
    params["start_date"] = fwd_start
    params["end_date"] = today
    params.pop("oos_split_date", None)

    if strategy == "opening_gap":
        res = run_opening_gap_backtest(data_map=data_map, **params)
    else:
        res = run_leader_follower_backtest(data_map=data_map, **params)

    m = res["metrics"]
    is_sh = float((entry.get("is_snapshot") or {}).get("sharpe", 0.0) or 0.0)
    fwd_sh = float(m.get("sharpe", 0.0))
    n_tr = int(m.get("n_trades", 0))

    if n_tr == 0:
        status, status_color = "PENDING SIGNALS", "amber"
    elif fwd_sh >= 0.8 and m["total_return_pct"] >= m["benchmark_return_pct"]:
        status, status_color = "OUTPERFORMING", "emerald"
    elif fwd_sh >= 0.3 and m["avg_return_pct"] > 0:
        status, status_color = "ON TRACK", "cyan"
    elif is_sh > 0.5 and fwd_sh < 0:
        status, status_color = "DECAYING (OVERFIT)", "rose"
    else:
        status, status_color = "MONITORING", "amber"

    return {
        **entry,
        "evaluated_at": datetime.now().isoformat(),
        "status": status,
        "status_color": status_color,
        "forward_metrics": m,
        "forward_equity_curve": res.get("equity_curve", []),
        "forward_recent_trades": res.get("recent_trades", [])[:25],
    }


def list_and_evaluate_forward_tests(force_refresh: bool = False) -> List[Dict[str, Any]]:
    items = _load_registry()
    if not items:
        return []

    earliest = min((x.get("forward_start_date") or datetime.now().strftime("%Y-%m-%d")) for x in items)
    data_map = load_us_ohlcv(start_date=earliest, force_refresh=force_refresh)

    evaluated = []
    for entry in items:
        try:
            evaluated.append(evaluate_forward_test(entry, data_map=data_map))
        except Exception as exc:
            evaluated.append({
                **entry,
                "status": "ERROR",
                "status_color": "rose",
                "error": str(exc),
                "forward_metrics": {},
                "forward_equity_curve": [],
                "forward_recent_trades": [],
            })
    return evaluated
