# backend/app/analytics/ultimatrix/runtime_config.py
"""
File-backed mtime-cached runtime parameter store for Ultimatrix-calibrated
War Rig, Paper Trader, Risk Manager, and Nitrous thresholds.

Zero DB cursor overhead in hot execution paths and safe fallback to baseline
defaults when no calibrated file exists yet.
"""

import copy
import json
import os
import threading
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[4]
RUNTIME_PARAMS_PATH = PROJECT_ROOT / "outputs" / "ultimatrix_runtime_params.json"

DEFAULT_RUNTIME_PARAMS: Dict[str, Any] = {
    "war_rig_conviction_threshold": 78.0,
    "minimum_rr_ratio": 2.50,
    "sl_atr_mult": 1.35,
    "sl_min_pct": 0.030,
    "sl_max_pct": 0.055,
    "tp_atr_mult": 2.50,
    "tp_min_pct": 0.080,
    "tp_max_pct": 0.160,
    "chandelier_t1_min_pct": 4.0,
    "chandelier_t1_atr_mult": 1.2,
    "chandelier_t2_min_pct": 5.2,
    "chandelier_t2_atr_mult": 1.5,
    "chandelier_t2_lock_atr": 0.65,
    "chandelier_t2_lock_gain_frac": 0.45,
    "chandelier_t3_min_pct": 7.5,
    "chandelier_t3_atr_mult": 2.2,
    "chandelier_t3_floor_atr": 1.0,
    "chandelier_t3_trail_atr": 1.25,
    "default_hold_days": 10,
    "max_daily_drawdown_pct": 1.5,
    "max_single_trade_risk_pct": 0.5,
    "nitrous_low_iv_rank": 35.0,
    "nitrous_high_iv_rank": 85.0,
    "meta_weights": {},
    "active_alpha_formula": None,
}

_CACHE_LOCK = threading.Lock()
_CACHED_MTIME: float = -1.0
_CACHED_PARAMS: Dict[str, Any] = copy.deepcopy(DEFAULT_RUNTIME_PARAMS)


def _merge_with_defaults(raw: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(DEFAULT_RUNTIME_PARAMS)
    if isinstance(raw, dict):
        for k, v in raw.items():
            if v is not None:
                merged[k] = v
    return merged


def get_ultimatrix_runtime_params(path: Path = RUNTIME_PARAMS_PATH) -> Dict[str, Any]:
    """Reads calibrated runtime parameters with mtime-based in-memory caching."""
    global _CACHED_MTIME, _CACHED_PARAMS
    with _CACHE_LOCK:
        try:
            if not path.exists():
                if _CACHED_MTIME != 0.0:
                    _CACHED_PARAMS = copy.deepcopy(DEFAULT_RUNTIME_PARAMS)
                    _CACHED_MTIME = 0.0
                return copy.deepcopy(_CACHED_PARAMS)

            mtime = path.stat().st_mtime
            if path == RUNTIME_PARAMS_PATH and mtime == _CACHED_MTIME:
                return copy.deepcopy(_CACHED_PARAMS)

            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            merged = _merge_with_defaults(raw)
            if path == RUNTIME_PARAMS_PATH:
                _CACHED_MTIME = mtime
                _CACHED_PARAMS = merged
            return copy.deepcopy(merged)
        except Exception:
            return copy.deepcopy(DEFAULT_RUNTIME_PARAMS)


def update_ultimatrix_runtime_params(
    updates: Dict[str, Any],
    path: Path = RUNTIME_PARAMS_PATH,
) -> Dict[str, Any]:
    """Atomically merges updates into the runtime parameters JSON file."""
    global _CACHED_MTIME, _CACHED_PARAMS
    with _CACHE_LOCK:
        current = copy.deepcopy(DEFAULT_RUNTIME_PARAMS)
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    current = _merge_with_defaults(json.load(f))
            except Exception:
                current = copy.deepcopy(DEFAULT_RUNTIME_PARAMS)

        for k, v in (updates or {}).items():
            if v is not None or k in ("active_alpha_formula", "meta_weights"):
                current[k] = v

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(current, f, indent=2)
        os.replace(tmp_path, path)

        if path == RUNTIME_PARAMS_PATH:
            _CACHED_MTIME = path.stat().st_mtime
            _CACHED_PARAMS = copy.deepcopy(current)
        return copy.deepcopy(current)


def reset_ultimatrix_runtime_params(path: Path = RUNTIME_PARAMS_PATH) -> Dict[str, Any]:
    """Restores all runtime parameters back to safe baseline defaults."""
    global _CACHED_MTIME, _CACHED_PARAMS
    with _CACHE_LOCK:
        defaults = copy.deepcopy(DEFAULT_RUNTIME_PARAMS)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(defaults, f, indent=2)
        os.replace(tmp_path, path)
        if path == RUNTIME_PARAMS_PATH:
            _CACHED_MTIME = path.stat().st_mtime
            _CACHED_PARAMS = copy.deepcopy(defaults)
        return defaults
