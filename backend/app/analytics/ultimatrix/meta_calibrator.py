# backend/app/analytics/ultimatrix/meta_calibrator.py
"""
Closed-Loop War Rig & Paper-Trader Meta-Calibrator.

Replays MIMIR's historical evaluated signals (`mimir_trade_signals`) + OHLCV
forward 15-day bars across 4 chronological walk-forward folds + 20% untouched
holdout + ±20% parameter jitter to co-evolve:
  1. Unified ATR SL / TP / Chandelier Ratchet multipliers & default hold days
  2. Feature meta-weights separating true +8–15% runners from -5% stop-outs
"""

from __future__ import annotations

import json
import logging
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ...config import get_settings
from ...database import get_db_connection
from .runtime_config import DEFAULT_RUNTIME_PARAMS, update_ultimatrix_runtime_params

logger = logging.getLogger(__name__)
settings = get_settings()

EXIT_PARAM_GRID: Dict[str, List[float]] = {
    "sl_atr_mult": [1.20, 1.35, 1.55, 1.80, 2.10],
    "tp_atr_mult": [2.20, 2.50, 2.90, 3.40, 4.00],
    "chandelier_t1_min_pct": [3.5, 4.0, 4.8],
    "chandelier_t2_min_pct": [5.0, 5.5, 6.5],
    "chandelier_t3_trail_atr": [1.00, 1.25, 1.50],
    "default_hold_days": [7, 10, 14],
    "war_rig_conviction_threshold": [76.0, 78.0, 81.0, 84.0],
}


def _simulate_signal_set(
    episodes: List[Dict[str, Any]],
    params: Dict[str, Any],
    meta_weights: Dict[str, float],
    slip_rt: float = 0.0020,
) -> Dict[str, float]:
    """Simulates daily OHLC path exits (ATR SL, ATR TP, Chandelier Trail, Hold Days)."""
    sl_m = float(params["sl_atr_mult"])
    tp_m = float(params["tp_atr_mult"])
    t1_min = float(params["chandelier_t1_min_pct"])
    t2_min = float(params["chandelier_t2_min_pct"])
    t3_trail_m = float(params["chandelier_t3_trail_atr"])
    hold_days = int(params["default_hold_days"])
    conv_thresh = float(params["war_rig_conviction_threshold"])

    pnls: List[float] = []
    for ep in episodes:
        raw_conv = ep["conviction"]
        snap = ep["snapshot"]
        meta_delta = 0.0
        for fk, w in meta_weights.items():
            val = snap.get(fk)
            if isinstance(val, (int, float)):
                meta_delta += float(w) * float(val)
        meta_delta = max(-10.0, min(10.0, meta_delta))
        if (raw_conv + meta_delta) < conv_thresh:
            continue

        entry = ep["entry"]
        atr_pct = max(0.012, ep["atr_pct"])
        sl_pct = max(0.025, min(0.075, sl_m * atr_pct))
        tp_pct = max(sl_pct * 2.0, min(0.180, tp_m * atr_pct))

        sl_px = entry * (1.0 - sl_pct)
        tp_px = entry * (1.0 + tp_pct)
        peak_px = entry
        exit_pnl = None

        bars = ep["bars"][:hold_days]
        for hi, lo, cl in bars:
            if hi > peak_px:
                peak_px = hi
            if lo <= sl_px:
                exit_pnl = (sl_px - entry) / entry - slip_rt
                break
            if hi >= tp_px:
                exit_pnl = (tp_px - entry) / entry - slip_rt
                break

            peak_gain_pct = ((peak_px - entry) / entry) * 100.0
            if peak_gain_pct >= max(7.5, 2.2 * atr_pct * 100.0):
                ratchet = max(entry + atr_pct * entry, peak_px - t3_trail_m * atr_pct * entry)
                sl_px = max(sl_px, ratchet)
            elif peak_gain_pct >= max(t2_min, 1.5 * atr_pct * 100.0):
                ratchet = max(entry + 0.65 * atr_pct * entry, entry + 0.45 * (peak_px - entry))
                sl_px = max(sl_px, ratchet)
            elif peak_gain_pct >= max(t1_min, 1.2 * atr_pct * 100.0):
                sl_px = max(sl_px, entry * 1.005)

        if exit_pnl is None:
            last_c = bars[-1][2] if bars else entry
            exit_pnl = (last_c - entry) / entry - slip_rt
        pnls.append(float(exit_pnl))

    if len(pnls) < 5:
        return {"trades": len(pnls), "mean_pnl": -0.02, "win_rate": 0.0, "sharpe": -2.0, "tot_ret": -0.1}

    arr = np.array(pnls, dtype=np.float64)
    mean_p = float(arr.mean())
    std_p = float(arr.std())
    sharpe = (mean_p / std_p) * np.sqrt(52.0) if std_p > 1e-9 else 0.0
    return {
        "trades": len(pnls),
        "mean_pnl": mean_p,
        "win_rate": float((arr > 0).mean()),
        "sharpe": sharpe,
        "tot_ret": float(np.sum(arr)),
    }


def run_meta_calibration(
    conn=None,
    generations: int = 24,
    pop_size: int = 40,
    seed: Optional[int] = None,
    persist_to_db: bool = True,
) -> Dict[str, Any]:
    """
    Runs closed-loop evolutionary optimization on MIMIR's historical evaluated signals.
    """
    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True

    schema = settings.mimir_schema
    cur = conn.cursor()
    rng = random.Random(seed or int(time.time()) % 100000)

    try:
        cur.execute(f"""
            SELECT ticker, trigger_price::float, COALESCE(conviction_score, 0.80)::float,
                   COALESCE(sentiment_score, 0.0)::float, created_at::date,
                   feature_snapshot, COALESCE(evaluation_pnl_pct, 0.0)::float
            FROM {schema}.mimir_trade_signals
            WHERE signal_type = 'BUY'
              AND trigger_price > 5.0
              AND evaluation_status IN ('SUCCESSFUL', 'FAILED')
              AND (catalyst_type = 'WAR_RIG_CONVERGENCE' OR catalyst_type IS NULL)
              AND created_at::date <= CURRENT_DATE - 21
            ORDER BY created_at DESC
            LIMIT 10000
        """)
        sig_rows = cur.fetchall()
        if len(sig_rows) < 40:
            return {"success": False, "message": "Insufficient historical signal episodes (<40)."}

        sig_rows = list(reversed(sig_rows))
        tickers = tuple(sorted({r[0].strip().upper() for r in sig_rows if r[0]}))
        min_d = sig_rows[0][4]
        cur.execute(f"""
            SELECT ticker, date, high::float, low::float, close::float
            FROM {schema}.v_mimir_daily_ohlcv
            WHERE ticker IN %s AND date >= %s
            ORDER BY ticker, date ASC
        """, (tickers, min_d))
        px_rows = cur.fetchall()

        px_by_ticker: Dict[str, Tuple[List[Any], np.ndarray]] = {}
        tmp_map: Dict[str, List[Tuple[Any, float, float, float]]] = {}
        for t, d, h, l, c in px_rows:
            tmp_map.setdefault(t.strip().upper(), []).append((d, h, l, c))
        for t, lst in tmp_map.items():
            dates = [x[0] for x in lst]
            arr = np.array([[x[1], x[2], x[3]] for x in lst], dtype=np.float64)
            px_by_ticker[t] = (dates, arr)

        episodes: List[Dict[str, Any]] = []
        for t, trig, conv, sent, dt, snap_raw, _ in sig_rows:
            tu = t.strip().upper()
            if tu not in px_by_ticker:
                continue
            dates, arr = px_by_ticker[tu]
            # Find first trading day >= dt
            idx = None
            for i, d in enumerate(dates):
                if d >= dt:
                    idx = i
                    break
            if idx is None or idx + 15 >= len(dates):
                continue
            # Estimate trailing 14d ATR% strictly prior to idx
            hist_s = max(1, idx - 14)
            prev_c = arr[hist_s - 1 : idx, 2]
            hi = arr[hist_s : idx + 1, 0]
            lo = arr[hist_s : idx + 1, 1]
            if len(hi) >= 3 and len(prev_c) == len(hi):
                tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev_c), np.abs(lo - prev_c)))
                atr_pct = float(np.mean(tr) / max(1.0, trig))
            else:
                atr_pct = 0.03

            snap = snap_raw if isinstance(snap_raw, dict) else {}
            snap.setdefault("sentiment_score", float(sent))
            episodes.append({
                "ticker": tu,
                "entry": float(trig),
                "conviction": float(conv) * 100.0 if conv <= 1.0 else float(conv),
                "atr_pct": atr_pct,
                "snapshot": snap,
                "bars": [(float(arr[k, 0]), float(arr[k, 1]), float(arr[k, 2])) for k in range(idx + 1, min(len(dates), idx + 16))],
            })

        if len(episodes) < 40:
            return {"success": False, "message": "Insufficient OHLCV-matched signal episodes (<40)."}

        split_ho = max(25, int(len(episodes) * 0.80))
        train_eps = episodes[:split_ho]
        holdout_eps = episodes[split_ho:]
        fold_len = max(8, len(train_eps) // 4)
        folds = [train_eps[i * fold_len : (len(train_eps) if i == 3 else (i + 1) * fold_len)] for i in range(4)]

        meta_keys = ["sentiment_score", "rs_vs_spy_5d", "ou_zscore", "news_multiplier"]

        def _rand_ind():
            p = {k: rng.choice(v) for k, v in EXIT_PARAM_GRID.items()}
            mw = {k: round(rng.uniform(-1.5, 1.5), 2) for k in meta_keys}
            return p, mw

        def _score_ind(p, mw):
            f_scores = []
            for f_eps in folds:
                m = _simulate_signal_set(f_eps, p, mw, slip_rt=0.0020)
                f_scores.append(m["sharpe"] + 4.0 * m["mean_pnl"] - (1.0 if m["trades"] < 5 else 0.0))
            return 0.60 * float(np.min(f_scores)) + 0.40 * float(np.mean(f_scores)), f_scores

        pop = [_rand_ind() for _ in range(pop_size)]
        baseline_p = {k: DEFAULT_RUNTIME_PARAMS[k] for k in EXIT_PARAM_GRID}
        pop[0] = (baseline_p, {k: 0.0 for k in meta_keys})

        best_ind = (-1e9, baseline_p, {k: 0.0 for k in meta_keys}, [0.0])
        for _ in range(generations):
            scored = []
            for p, mw in pop:
                sc, fs = _score_ind(p, mw)
                scored.append((sc, p, mw, fs))
            scored.sort(key=lambda x: x[0], reverse=True)
            if scored[0][0] > best_ind[0]:
                best_ind = scored[0]

            nxt = [(dict(scored[i][1]), dict(scored[i][2])) for i in range(min(4, len(scored)))]
            while len(nxt) < pop_size:
                a = max(rng.sample(scored, 4), key=lambda x: x[0])
                b = max(rng.sample(scored, 4), key=lambda x: x[0])
                cp = {k: (a[1][k] if rng.random() < 0.5 else b[1][k]) for k in EXIT_PARAM_GRID}
                cmw = {k: (a[2][k] if rng.random() < 0.5 else b[2][k]) for k in meta_keys}
                for k in EXIT_PARAM_GRID:
                    if rng.random() < 0.25:
                        cp[k] = rng.choice(EXIT_PARAM_GRID[k])
                for k in meta_keys:
                    if rng.random() < 0.30:
                        cmw[k] = round(float(np.clip(cmw[k] + rng.uniform(-0.5, 0.5), -2.0, 2.0)), 2)
                nxt.append((cp, cmw))
            pop = nxt

        best_sc, best_p, best_mw, best_fs = best_ind
        ho_res = _simulate_signal_set(holdout_eps, best_p, best_mw, slip_rt=0.0020)
        dbl_res = _simulate_signal_set(train_eps, best_p, best_mw, slip_rt=0.0040)

        p_lo = dict(best_p)
        p_lo["sl_atr_mult"] *= 0.80
        p_lo["tp_atr_mult"] *= 0.80
        p_hi = dict(best_p)
        p_hi["sl_atr_mult"] *= 1.20
        p_hi["tp_atr_mult"] *= 1.20
        j_lo = _simulate_signal_set(train_eps, p_lo, best_mw, slip_rt=0.0020)
        j_hi = _simulate_signal_set(train_eps, p_hi, best_mw, slip_rt=0.0020)
        jit_min = min(j_lo["mean_pnl"], j_hi["mean_pnl"])

        payload_params = dict(best_p)
        payload_params["meta_weights"] = best_mw

        if persist_to_db:
            name = f"WR-CAL-{time.strftime('%m%d-%H%M')}"
            cur.execute(f"""
                INSERT INTO {schema}.mimir_ultimatrix_candidates (
                    name, candidate_type, formula_expr, gp_tree_str, co_evolved_params,
                    warzone_fitness, min_fold_score, mean_fold_score,
                    crucible_score, double_fric_exc, bag_min_exc, jitter_min_exc,
                    holdout_return, holdout_excess_ret, holdout_mdd, holdout_win_rate,
                    status, is_live_ready
                ) VALUES (
                    %s, 'WAR_RIG_CALIBRATION', %s, %s, %s::jsonb,
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'SHADOW', FALSE
                )
            """, (
                name,
                f"SL={best_p['sl_atr_mult']}x ATR | TP={best_p['tp_atr_mult']}x ATR | Trail={best_p['chandelier_t3_trail_atr']}x | Hold={int(best_p['default_hold_days'])}d | Conv>={best_p['war_rig_conviction_threshold']}",
                json.dumps(best_mw),
                json.dumps(payload_params),
                float(best_sc),
                float(np.min(best_fs)),
                float(np.mean(best_fs)),
                float(dbl_res["sharpe"]),
                float(dbl_res["mean_pnl"]),
                float(ho_res["mean_pnl"]),
                float(jit_min),
                float(ho_res["tot_ret"]),
                float(ho_res["mean_pnl"]),
                0.0,
                float(ho_res["win_rate"]),
            ))
            conn.commit()

        return {
            "success": True,
            "episodes_used": len(episodes),
            "best_score": round(float(best_sc), 4),
            "params": payload_params,
            "holdout": ho_res,
            "double_friction": dbl_res,
            "jitter_min_pnl": round(float(jit_min), 5),
        }
    except Exception as e:
        conn.rollback()
        logger.error(f"[META_CALIBRATOR] Calibration error: {e}")
        return {"success": False, "error": str(e)}
    finally:
        cur.close()
        if close_conn:
            conn.close()


def _load_daily_episodes(cur, schema: str, sig_rows: List[Tuple[Any, ...]]) -> List[Dict[str, Any]]:
    """Convert (ticker, trigger_price, conv, sent, date, snap_raw) rows into daily OHLC replay episodes."""
    if not sig_rows:
        return []
    tickers = tuple(sorted({r[0].strip().upper() for r in sig_rows if r[0]}))
    min_d = min(r[4] for r in sig_rows)
    cur.execute(f"""
        SELECT ticker, date, high::float, low::float, close::float
        FROM {schema}.v_mimir_daily_ohlcv
        WHERE ticker IN %s AND date >= %s
        ORDER BY ticker, date ASC
    """, (tickers, min_d))
    px_rows = cur.fetchall()

    tmp_map: Dict[str, List[Tuple[Any, float, float, float]]] = {}
    for t, d, h, l, c in px_rows:
        tmp_map.setdefault(t.strip().upper(), []).append((d, h, l, c))
    px_by_ticker: Dict[str, Tuple[List[Any], np.ndarray]] = {
        t: ([x[0] for x in lst], np.array([[x[1], x[2], x[3]] for x in lst], dtype=np.float64))
        for t, lst in tmp_map.items()
    }

    episodes: List[Dict[str, Any]] = []
    for t, trig, conv, sent, dt, snap_raw in sig_rows:
        tu = t.strip().upper()
        if tu not in px_by_ticker:
            continue
        dates, arr = px_by_ticker[tu]
        idx = next((i for i, d in enumerate(dates) if d >= dt), None)
        if idx is None or idx + 15 >= len(dates):
            continue
        hist_s = max(1, idx - 14)
        prev_c = arr[hist_s - 1 : idx, 2]
        hi = arr[hist_s : idx + 1, 0]
        lo = arr[hist_s : idx + 1, 1]
        if len(hi) >= 3 and len(prev_c) == len(hi):
            tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev_c), np.abs(lo - prev_c)))
            atr_pct = float(np.mean(tr) / max(1.0, trig))
        else:
            atr_pct = 0.03
        snap = dict(snap_raw) if isinstance(snap_raw, dict) else {}
        snap.setdefault("sentiment_score", float(sent))
        episodes.append({
            "ticker": tu,
            "entry": float(trig),
            "conviction": float(conv) * 100.0 if conv <= 1.0 else float(conv),
            "atr_pct": atr_pct,
            "snapshot": snap,
            "bars": [(float(arr[k, 0]), float(arr[k, 1]), float(arr[k, 2])) for k in range(idx + 1, min(len(dates), idx + 16))],
        })
    return episodes


def evaluate_war_rig_promotion_gate(
    candidate_params: Dict[str, Any],
    conn=None,
    slip_rt: float = 0.0020,
    min_holdout_trades: int = 10,
    min_paper_trades: int = 20,
) -> Dict[str, Any]:
    """
    Strictly verifies that a WAR_RIG_CALIBRATION candidate beats DEFAULT_RUNTIME_PARAMS
    (with empty meta_weights) on BOTH:
      1. The untouched 20% chronological holdout of evaluated War Rig signals
      2. Executed War Rig BUY entries in mimir_paper_trade_log
    """
    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True

    schema = settings.mimir_schema
    cur = conn.cursor()
    try:
        merged_cand = dict(DEFAULT_RUNTIME_PARAMS)
        for k in DEFAULT_RUNTIME_PARAMS:
            if k in candidate_params and candidate_params[k] is not None:
                merged_cand[k] = candidate_params[k]
        cand_mw = candidate_params.get("meta_weights") if isinstance(candidate_params.get("meta_weights"), dict) else {}

        # 1. Untouched chronological holdout
        cur.execute(f"""
            SELECT ticker, trigger_price::float, COALESCE(conviction_score, 0.80)::float,
                   COALESCE(sentiment_score, 0.0)::float, created_at::date, feature_snapshot
            FROM {schema}.mimir_trade_signals
            WHERE signal_type = 'BUY'
              AND trigger_price > 5.0
              AND evaluation_status IN ('SUCCESSFUL', 'FAILED')
              AND (catalyst_type = 'WAR_RIG_CONVERGENCE' OR catalyst_type IS NULL)
              AND created_at::date <= CURRENT_DATE - 21
            ORDER BY created_at DESC
            LIMIT 10000
        """)
        sig_rows = list(reversed(cur.fetchall()))
        sig_eps = _load_daily_episodes(cur, schema, sig_rows)
        split_ho = max(25, int(len(sig_eps) * 0.80))
        holdout_eps = sig_eps[split_ho:]

        ho_base = _simulate_signal_set(holdout_eps, DEFAULT_RUNTIME_PARAMS, {}, slip_rt=slip_rt)
        ho_cand = _simulate_signal_set(holdout_eps, merged_cand, cand_mw, slip_rt=slip_rt)
        ho_passed = (
            ho_cand["trades"] >= min_holdout_trades
            and ho_cand["sharpe"] > ho_base["sharpe"]
            and ho_cand["mean_pnl"] > ho_base["mean_pnl"]
        )

        # 2. Executed War Rig paper trade log
        cur.execute(f"""
            SELECT p.ticker, p.entry_price::float,
                   COALESCE(s.conviction_score, 0.80)::float,
                   COALESCE(s.sentiment_score, 0.0)::float,
                   p.entry_time::date, s.feature_snapshot
            FROM {schema}.mimir_paper_trade_log p
            LEFT JOIN {schema}.mimir_trade_signals s ON s.id = p.signal_id
            WHERE p.strategy_name = 'war_rig'
              AND p.action = 'BUY'
              AND p.entry_price > 0
            ORDER BY p.entry_time ASC
        """)
        paper_rows = cur.fetchall()
        paper_eps = _load_daily_episodes(cur, schema, paper_rows)

        pt_base = _simulate_signal_set(paper_eps, DEFAULT_RUNTIME_PARAMS, {}, slip_rt=slip_rt)
        pt_cand = _simulate_signal_set(paper_eps, merged_cand, cand_mw, slip_rt=slip_rt)
        pt_passed = (
            pt_cand["trades"] >= min_paper_trades
            and pt_cand["sharpe"] > pt_base["sharpe"]
            and pt_cand["mean_pnl"] > pt_base["mean_pnl"]
        )

        return {
            "passed": bool(ho_passed and pt_passed),
            "holdout_passed": bool(ho_passed),
            "paper_log_passed": bool(pt_passed),
            "holdout": {"baseline": ho_base, "candidate": ho_cand, "episodes": len(holdout_eps)},
            "paper_log": {"baseline": pt_base, "candidate": pt_cand, "episodes": len(paper_eps)},
        }
    finally:
        cur.close()
        if close_conn:
            conn.close()


def promote_candidate_by_id(
    candidate_id: int,
    target: str = "APPLY_RUNTIME_PARAMS",
    conn=None,
    force: bool = False,
) -> Dict[str, Any]:
    """Promotes a SHADOW candidate safely (enforcing dual baseline gates for WAR_RIG_CALIBRATION)."""
    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True

    schema = settings.mimir_schema
    cur = conn.cursor()
    try:
        cur.execute(f"""
            SELECT id, name, candidate_type, formula_expr, co_evolved_params
            FROM {schema}.mimir_ultimatrix_candidates
            WHERE id = %s
        """, (candidate_id,))
        row = cur.fetchone()
        if not row:
            return {"success": False, "message": f"Candidate #{candidate_id} not found."}

        cid, name, ctype, formula_expr, co_params = row
        params_dict = co_params if isinstance(co_params, dict) else {}

        if target == "APPLY_RUNTIME_PARAMS":
            gate_result = None
            if ctype == "WAR_RIG_CALIBRATION" and not force:
                gate_result = evaluate_war_rig_promotion_gate(params_dict, conn=conn)
                if not gate_result["passed"]:
                    return {
                        "success": False,
                        "status": "PROMOTION_GATE_FAILED",
                        "candidate_id": cid,
                        "name": name,
                        "gate": gate_result,
                        "message": (
                            f"Blocked promotion of {name}: failed baseline comparison "
                            f"(holdout_passed={gate_result['holdout_passed']}, "
                            f"paper_log_passed={gate_result['paper_log_passed']})."
                        ),
                    }

            updates: Dict[str, Any] = {}
            for k in DEFAULT_RUNTIME_PARAMS:
                if k in params_dict and params_dict[k] is not None:
                    updates[k] = params_dict[k]
            if ctype == "ALPHA_FORMULA":
                updates["active_alpha_formula"] = formula_expr
            applied = update_ultimatrix_runtime_params(updates)
            cur.execute(f"""
                UPDATE {schema}.mimir_ultimatrix_candidates
                SET status = 'PAPER_ACTIVE', promoted_at = NOW()
                WHERE id = %s
            """, (cid,))
            conn.commit()
            return {
                "success": True,
                "candidate_id": cid,
                "name": name,
                "status": "PAPER_ACTIVE",
                "runtime_params": applied,
                "gate": gate_result,
            }

        # Default: mark as SHADOW_PAPER (keeps is_live_ready = False)
        cur.execute(f"""
            UPDATE {schema}.mimir_ultimatrix_candidates
            SET status = 'PAPER_ACTIVE', is_live_ready = FALSE, promoted_at = NOW()
            WHERE id = %s
        """, (cid,))
        conn.commit()
        return {"success": True, "candidate_id": cid, "name": name, "status": "PAPER_ACTIVE", "formula_expr": formula_expr}
    except Exception as e:
        conn.rollback()
        return {"success": False, "message": str(e)}
    finally:
        cur.close()
        if close_conn:
            conn.close()
