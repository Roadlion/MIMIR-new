# backend/app/analytics/sensors/sensor_context.py
"""
Lightweight Point-in-Time Sensor Context Reader
===============================================
Consumed by hot paths (War Rig, Risk Sentinel, Discord formatter).
Reads stored snapshots ONLY — never calls external HTTP APIs, never throws,
and returns safe neutral defaults when snapshot tables are empty.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from ..ultimatrix.runtime_config import get_ultimatrix_runtime_params
from .options_snapshots import get_latest_options_state
from .physical_sensors import get_recent_physical_events
from .polymarket_snapshots import get_polymarket_state

logger = logging.getLogger(__name__)


def get_macro_risk_scalar(as_of: Optional[datetime] = None, conn=None) -> Dict[str, Any]:
    """
    Computes a soft risk-sizing scalar from the latest Polymarket macro snapshot.
    Advisory by default unless `pm_macro_risk_scaling_enabled` is enabled in
    `ultimatrix_runtime_params.json`.
    """
    rt = get_ultimatrix_runtime_params()
    enabled = bool(rt.get("pm_macro_risk_scaling_enabled", False))
    shock_thresh = float(rt.get("pm_fomc_shock_bps_threshold", 3.0))
    recession_jump_thresh = float(rt.get("pm_recession_jump_threshold", 0.05))
    shock_scalar = float(rt.get("pm_macro_shock_size_scalar", 0.75))

    state = get_polymarket_state(as_of=as_of, max_age_hours=24.0, conn=conn)
    macro = state.get("macro")
    if not macro:
        return {
            "scalar": 1.0,
            "applied": False,
            "regime": "NO_SNAPSHOT",
            "reason": "No recent Polymarket macro snapshot.",
            "fomc_shock_24h_bps": None,
            "recession_delta_24h": None,
        }

    shock = float(macro.get("fomc_shock_24h_bps") or 0.0)
    rec_d = float(macro.get("recession_delta_24h") or 0.0)
    rec_p = macro.get("recession_prob")
    regime = macro.get("macro_regime") or "NEUTRAL"

    triggered = (abs(shock) >= shock_thresh) or (rec_d >= recession_jump_thresh)
    scalar = shock_scalar if (triggered and enabled) else 1.0
    reason = (
        f"Polymarket macro shock ({regime}: FOMC {shock:+.1f} bps/24h, rec delta {rec_d*100:+.1f}pp)"
        if triggered
        else f"Polymarket macro calm ({regime}: FOMC {shock:+.1f} bps/24h)"
    )
    return {
        "scalar": round(max(0.25, min(1.0, scalar)), 3),
        "applied": bool(triggered and enabled),
        "triggered": triggered,
        "regime": regime,
        "reason": reason,
        "fomc_expected_bps": macro.get("fomc_expected_bps"),
        "fomc_shock_24h_bps": shock,
        "recession_prob": rec_p,
        "recession_delta_24h": rec_d,
    }


def get_ticker_sensor_context(
    ticker: str,
    as_of: Optional[datetime] = None,
    conn=None,
) -> Dict[str, Any]:
    """
    Aggregates latest Polymarket macro + asset disloc, options IV/P:C/skew,
    and active physical-world shock score for one ticker, plus a compact
    one-line badge for War Rig / Discord.
    """
    tk = (ticker or "").strip().upper()
    pm_state = get_polymarket_state(as_of=as_of, max_age_hours=24.0, conn=conn)
    macro = pm_state.get("macro") or {}
    pm_asset = (pm_state.get("assets") or {}).get(tk) or {}
    opt = get_latest_options_state(ticker=tk, as_of=as_of, max_age_days=7, conn=conn).get(tk) or {}
    phys = get_recent_physical_events(ticker=tk, days=5, as_of=as_of, conn=conn)
    phys_score = max((float(e.get("severity") or 0.0) for e in phys), default=0.0)

    parts = []
    if macro.get("fomc_shock_24h_bps") is not None:
        shock = float(macro["fomc_shock_24h_bps"])
        tone = "hawkish" if shock > 0.5 else ("dovish" if shock < -0.5 else "steady")
        parts.append(f"FOMC 24h: {shock:+.1f} bps {tone}")
    if pm_asset.get("bull_disloc") is not None:
        parts.append(f"PM Disloc: {float(pm_asset['bull_disloc']):+.2f}")
    if opt.get("put_call_vol_ratio") is not None:
        parts.append(f"P/C: {float(opt['put_call_vol_ratio']):.2f}")
    if opt.get("atm_iv") is not None:
        parts.append(f"IV: {float(opt['atm_iv']) * 100:.0f}%")
    if phys_score >= 0.3:
        parts.append(f"PhysShock: {phys_score:.2f} ({phys[0]['region']})")

    return {
        "ticker": tk,
        "pm_macro_regime": macro.get("macro_regime"),
        "pm_fomc_expected_bps": macro.get("fomc_expected_bps"),
        "pm_fomc_shock_24h_bps": macro.get("fomc_shock_24h_bps"),
        "pm_recession_prob": macro.get("recession_prob"),
        "pm_recession_delta_24h": macro.get("recession_delta_24h"),
        "pm_bull_disloc": pm_asset.get("bull_disloc"),
        "opt_atm_iv": opt.get("atm_iv"),
        "opt_pc_vol_ratio": opt.get("put_call_vol_ratio"),
        "opt_pc_oi_ratio": opt.get("put_call_oi_ratio"),
        "opt_iv_skew": opt.get("iv_skew_25d_approx"),
        "phys_supply_shock_score": round(phys_score, 3),
        "phys_events_count": len(phys),
        "badge": " | ".join(parts) if parts else "",
    }
