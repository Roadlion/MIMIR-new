# backend/app/analytics/ultimatrix/engine.py
"""
MIMIR Ultimatrix Multi-Island Co-Evolutionary GP Alpha Factory.

Ports & upgrades KMITL-BART/research/ultimatrix.py + gp_v3.py for MIMIR's
US equity universe, native catalyst/behavioral sensors, and FormulaParser output.
"""

from __future__ import annotations

import copy
import json
import logging
import random
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ...config import get_settings
from ...database import get_db_connection
from .feature_zoo import ISLAND_FEATURE_POOLS, ast_to_formula_parser, build_ultimatrix_dataset

logger = logging.getLogger(__name__)
settings = get_settings()

# Realistic US equity MT5 co-evolved execution parameter grid
PARAM_GRID: Dict[str, List[Any]] = {
    "max_pos": [8, 12, 15, 20],
    "max_per_sector": [2, 3, 4, 6],
    "keep_rank": [16, 24, 32],
    "min_hold": [3, 5, 8, 10],
    "sl_atr_mult": [1.25, 1.50, 1.80, 2.20],
    "tp_atr_mult": [2.20, 2.60, 3.20, 4.00],
    "trail_arm_atr": [1.20, 1.50, 2.00],
    "trail_drop_atr": [1.00, 1.25, 1.60],
}

DEFAULT_EXEC_PARAMS: Dict[str, Any] = {
    "max_pos": 12,
    "max_per_sector": 3,
    "keep_rank": 24,
    "min_hold": 5,
    "sl_atr_mult": 1.35,
    "tp_atr_mult": 2.50,
    "trail_arm_atr": 1.50,
    "trail_drop_atr": 1.25,
}


def _cs_zscore_np(arr: np.ndarray) -> np.ndarray:
    m = arr.mean(axis=1, keepdims=True)
    s = arr.std(axis=1, keepdims=True)
    s = np.where(s > 1e-12, s, 1.0)
    return np.clip((arr - m) / s, -4.0, 4.0)


def _cs_rank_np(arr: np.ndarray) -> np.ndarray:
    order = np.argsort(arr, axis=1)
    ranks = np.empty_like(order, dtype=np.float64)
    T, N = arr.shape
    rows = np.arange(T)[:, None]
    ranks[rows, order] = np.arange(N, dtype=np.float64)
    return (ranks / float(max(1, N - 1))) * 2.0 - 1.0


def _fast_decay(arr: np.ndarray, w: int) -> np.ndarray:
    T, _ = arr.shape
    out = np.empty_like(arr)
    weights = np.arange(1, w + 1, dtype=np.float64)
    for t in range(T):
        s = max(0, t - w + 1)
        seg = arr[s : t + 1]
        wt = weights[-len(seg):]
        out[t] = (seg * wt[:, None]).sum(axis=0) / wt.sum()
    return out


def _rank_rows(mat: np.ndarray) -> np.ndarray:
    order = np.argsort(mat, axis=1)
    ranks = np.empty_like(order, dtype=np.float64)
    T, N = mat.shape
    row_idx = np.arange(T)[:, None]
    ranks[row_idx, order] = np.arange(N, dtype=np.float64)
    return ranks / float(max(1, N - 1))


def _fast_rank_ic(sig: np.ndarray, fwd_ret: np.ndarray) -> Tuple[float, float]:
    r_s = _rank_rows(sig) - 0.5
    r_y = _rank_rows(fwd_ret) - 0.5
    num = np.sum(r_s * r_y, axis=1)
    den = np.sqrt(np.sum(r_s * r_s, axis=1) * np.sum(r_y * r_y, axis=1))
    valid = den > 1e-12
    if valid.sum() < 8:
        return 0.0, 0.0
    ics = num[valid] / den[valid]
    ic_mean = float(np.mean(ics))
    ic_std = float(np.std(ics))
    icir = (ic_mean / ic_std) * np.sqrt(252.0 / 5.0) if ic_std > 1e-12 else 0.0
    return ic_mean, icir


class Node:
    def __init__(self, op: str, children: Optional[List["Node"]] = None):
        self.op = op
        self.children = children or []

    def size(self) -> int:
        return 1 + sum(c.size() for c in self.children)

    def depth(self) -> int:
        if not self.children:
            return 1
        return 1 + max(c.depth() for c in self.children)

    def to_dict(self) -> Dict[str, Any]:
        return {"op": self.op, "children": [c.to_dict() for c in self.children]}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Node":
        return cls(d["op"], [cls.from_dict(c) for c in d.get("children", [])])

    def __str__(self) -> str:
        if not self.children:
            return self.op
        return f"{self.op}({', '.join(str(c) for c in self.children)})"


class UltimatrixEvaluator:
    """
    4-Fold Walk-Forward Warzone + Ultimate Crucible calibrated for US equities on MT5.
    """

    def __init__(self, ds: Dict[str, Any], daily_dd_limit: float = 0.015):
        self.ds = ds
        self.T, self.N = ds["close"].shape
        self.open_p = ds["open"]
        self.high_p = ds["high"]
        self.low_p = ds["low"]
        self.close_p = ds["close"]
        self.tradable = ds["tradable"]
        self.atr_pct = ds["atr_pct"]
        self.sector_ids = ds["sector_ids"]
        self.fwd5_ret = ds["fwd5_ret"]
        self.bm_ret = ds["bm_ret"]
        self.mkt_bull20 = ds["mkt_bull20"]
        self.daily_dd_limit = float(daily_dd_limit)

        self.holdout_days = min(75, max(20, self.T // 5))
        self.warmup_days = min(65, max(12, self.T // 6))
        self.train_end = max(self.warmup_days + 40, self.T - self.holdout_days)

        usable = max(24, self.train_end - self.warmup_days)
        n_folds = 4
        flen = max(6, usable // n_folds)
        self.folds: List[Tuple[int, int]] = []
        for f in range(n_folds):
            s = self.warmup_days + f * flen
            e = self.train_end if f == n_folds - 1 else min(self.train_end, s + flen)
            if e - s >= 5:
                self.folds.append((s, e))
        if not self.folds:
            self.folds = [(self.warmup_days, self.train_end)]

    def eval_warzone_slice(
        self,
        sig: np.ndarray,
        params: Dict[str, Any],
        start: int,
        end: int,
        col_mask: Optional[np.ndarray] = None,
        one_way_slip_bps: float = 0.0010,  # 10 bps = ~1.35x realistic US equity MT5 friction
        adverse_entry: bool = True,
    ) -> Dict[str, float]:
        s_prev = sig[start - 1 : end - 1]
        trad_prev = self.tradable[start - 1 : end - 1]
        atr_prev = self.atr_pct[start - 1 : end - 1]
        o_cur = self.open_p[start:end]
        h_cur = self.high_p[start:end]
        l_cur = self.low_p[start:end]
        c_cur = self.close_p[start:end]
        fwd_cur = self.fwd5_ret[start - 1 : end - 1]
        bm_cur = self.bm_ret[start:end]
        bull_prev = self.mkt_bull20[start - 1 : end - 1]
        sec_ids = self.sector_ids

        if col_mask is not None:
            s_prev = s_prev[:, col_mask]
            trad_prev = trad_prev[:, col_mask]
            atr_prev = atr_prev[:, col_mask]
            o_cur = o_cur[:, col_mask]
            h_cur = h_cur[:, col_mask]
            l_cur = l_cur[:, col_mask]
            c_cur = c_cur[:, col_mask]
            fwd_cur = fwd_cur[:, col_mask]
            sec_ids = sec_ids[col_mask]

        L, M = s_prev.shape
        if L < 2 or M < 2:
            return {
                "tot_ret": 0.0, "bm_ret": 0.0, "exc_ret": -0.1, "ir_exc": -2.0,
                "mdd": 0.5, "bm_mdd": 0.1, "calmar_exc": -1.0, "avg_exp": 0.0,
                "rt_count": 0, "win_rate": 0.0, "exp_payoff": 0.0, "ic_mean": 0.0,
                "icir": 0.0, "dd_breaches": 0,
            }

        masked_sig = np.where(trad_prev, s_prev, -1e9)
        order_desc = np.argsort(-masked_sig, axis=1)
        rank_pos = np.empty_like(order_desc)
        rows_idx = np.arange(L)[:, None]
        rank_pos[rows_idx, order_desc] = np.arange(M)

        max_pos = min(int(params["max_pos"]), M)
        max_per_sec = int(params["max_per_sector"])
        keep_rank = int(params["keep_rank"])
        min_hold = int(params["min_hold"])
        sl_atr_m = float(params["sl_atr_mult"])
        tp_atr_m = float(params["tp_atr_mult"])
        trail_arm_m = float(params["trail_arm_atr"])
        trail_drop_m = float(params["trail_drop_atr"])

        cash = 1.0
        holdings: Dict[int, List[float]] = {}
        nav_hist = np.empty(L, dtype=np.float64)
        exp_hist = np.empty(L, dtype=np.float64)
        rt_count = 0
        rt_wins = 0
        rt_pnl_sum = 0.0
        dd_breaches = 0
        prev_nav = 1.0

        for t in range(L):
            sold_today = set()
            for j in list(holdings.keys()):
                shares, buy_unit, entry_p, peak_p, days_h, entry_atr = holdings[j]
                days_h += 1
                hi, lo, cl, op = h_cur[t, j], l_cur[t, j], c_cur[t, j], o_cur[t, j]
                if cl <= 0 or op <= 0:
                    holdings[j][4] = days_h
                    continue
                if hi > peak_p:
                    peak_p = hi

                sl_pct = max(0.025, min(0.080, sl_atr_m * entry_atr))
                tp_pct = max(0.055, min(0.200, tp_atr_m * entry_atr))
                arm_pct = max(0.025, trail_arm_m * entry_atr)
                drop_pct = max(0.015, trail_drop_m * entry_atr)

                exit_px = None
                if days_h >= min_hold and rank_pos[t, j] >= keep_rank:
                    exit_px = op
                elif (lo - entry_p) / entry_p <= -sl_pct:
                    exit_px = min(op, entry_p * (1.0 - sl_pct))
                elif (hi - entry_p) / entry_p >= tp_pct:
                    exit_px = max(op, entry_p * (1.0 + tp_pct))
                elif (peak_p - entry_p) / entry_p >= arm_pct:
                    trail_lvl = peak_p * (1.0 - drop_pct)
                    if lo <= trail_lvl:
                        exit_px = min(op, trail_lvl)

                if exit_px is not None:
                    sell_unit = max(exit_px, 0.01) * (1.0 - one_way_slip_bps)
                    proceeds = shares * sell_unit
                    pnl = proceeds - shares * buy_unit
                    cash += proceeds
                    rt_count += 1
                    rt_pnl_sum += pnl
                    if pnl > 0:
                        rt_wins += 1
                    del holdings[j]
                    sold_today.add(j)
                else:
                    holdings[j][3] = peak_p
                    holdings[j][4] = days_h

            target_exp = 0.92 if bull_prev[t] else 0.72
            eq_open = cash + sum(h[0] * o_cur[t, j] for j, h in holdings.items())

            if len(holdings) < max_pos and cash > 0.02 * eq_open:
                sec_counts: Dict[int, int] = {}
                for j in holdings:
                    sec = int(sec_ids[j])
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1

                desired = list(holdings.keys())
                for j in order_desc[t]:
                    if len(desired) >= max_pos:
                        break
                    if j in holdings or j in sold_today or not trad_prev[t, j]:
                        continue
                    sec = int(sec_ids[j])
                    if sec_counts.get(sec, 0) >= max_per_sec:
                        continue
                    desired.append(int(j))
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1

                new_picks = [j for j in desired if j not in holdings]
                if new_picks:
                    raw_iv = {j: 1.0 / max(float(atr_prev[t, j]), 0.010) for j in desired}
                    med_iv = float(np.median(list(raw_iv.values())))
                    capped_iv = {j: min(max(v, 0.70 * med_iv), 1.30 * med_iv) for j, v in raw_iv.items()}
                    tot_iv = sum(capped_iv.values()) or 1.0

                    for j in new_picks:
                        w = capped_iv[j] / tot_iv
                        spend = min(eq_open * target_exp * w, cash * 0.995)
                        if spend < 0.01 * eq_open:
                            continue
                        op, hi = o_cur[t, j], h_cur[t, j]
                        if op <= 0:
                            continue
                        entry_px = min(hi, op * 1.0015) if adverse_entry else op
                        buy_unit = entry_px * (1.0 + one_way_slip_bps)
                        shares = spend / buy_unit
                        cash -= spend
                        e_atr = max(0.010, float(atr_prev[t, j]))
                        holdings[j] = [shares, buy_unit, entry_px, max(entry_px, hi), 0.0, e_atr]

            mkt_val = sum(h[0] * c_cur[t, j] for j, h in holdings.items())
            nav = cash + mkt_val
            nav_hist[t] = nav
            exp_hist[t] = mkt_val / nav if nav > 0 else 0.0
            if prev_nav > 0 and (nav / prev_nav - 1.0) <= -self.daily_dd_limit:
                dd_breaches += 1
            prev_nav = nav

        port_r = np.empty(L, dtype=np.float64)
        port_r[0] = nav_hist[0] - 1.0
        if L > 1:
            port_r[1:] = nav_hist[1:] / nav_hist[:-1] - 1.0

        tot_ret = float(nav_hist[-1] - 1.0)
        bm_tot = float(np.prod(1.0 + bm_cur) - 1.0)
        exc_ret = tot_ret - bm_tot
        exc_daily = port_r - bm_cur
        exc_std = float(np.std(exc_daily))
        ir_exc = (float(np.mean(exc_daily)) / exc_std) * np.sqrt(252.0) if exc_std > 1e-12 else -5.0

        peak = np.maximum.accumulate(nav_hist)
        mdd = float(abs(np.min(nav_hist / peak - 1.0)))
        bm_nav = np.cumprod(1.0 + bm_cur)
        bm_peak = np.maximum.accumulate(bm_nav)
        bm_mdd = float(abs(np.min(bm_nav / bm_peak - 1.0)))

        calmar_exc = exc_ret / max(mdd, 0.02)
        ic_mean, icir = _fast_rank_ic(s_prev, fwd_cur)
        avg_exp = float(np.mean(exp_hist))
        exp_payoff = (rt_pnl_sum / float(rt_count)) if rt_count > 0 else 0.0

        return {
            "tot_ret": tot_ret,
            "bm_ret": bm_tot,
            "exc_ret": exc_ret,
            "ir_exc": ir_exc,
            "mdd": mdd,
            "bm_mdd": bm_mdd,
            "calmar_exc": calmar_exc,
            "avg_exp": avg_exp,
            "rt_count": rt_count,
            "win_rate": (rt_wins / float(rt_count)) if rt_count > 0 else 0.0,
            "exp_payoff": exp_payoff,
            "ic_mean": ic_mean,
            "icir": icir,
            "dd_breaches": dd_breaches,
        }

    def score_candidate(self, sig: np.ndarray, params: Dict[str, Any], tree_nodes: int) -> Tuple[float, Dict[str, Any]]:
        if not np.all(np.isfinite(sig)):
            return -999.0, {}

        fold_scores = []
        fold_details = []
        for s, e in self.folds:
            m = self.eval_warzone_slice(sig, params, s, e, one_way_slip_bps=0.0010, adverse_entry=True)
            penalty = 0.0
            if m["avg_exp"] < 0.40:
                penalty += 4.0 * (0.40 - m["avg_exp"]) * 10.0
            if m["rt_count"] < 2:
                penalty += 1.0 * (2 - m["rt_count"])
            if m["mdd"] > 1.5 * max(m["bm_mdd"], 0.03):
                penalty += 4.0 * (m["mdd"] - 1.5 * max(m["bm_mdd"], 0.03)) * 10.0
            penalty += 0.35 * float(m["dd_breaches"])

            fs = 0.45 * m["ir_exc"] + 0.35 * m["calmar_exc"] + 0.20 * m["icir"] - penalty
            fold_scores.append(fs)
            fold_details.append(m)

        parsimony_pen = 0.025 * float(tree_nodes)
        fitness = 0.40 * float(np.mean(fold_scores)) + 0.60 * float(np.min(fold_scores)) - parsimony_pen
        summary = {
            "fitness": fitness,
            "mean_fold": float(np.mean(fold_scores)),
            "min_fold": float(np.min(fold_scores)),
            "avg_exp": float(np.mean([d["avg_exp"] for d in fold_details])),
            "avg_rt": float(np.mean([d["rt_count"] for d in fold_details])),
            "avg_win": float(np.mean([d["win_rate"] for d in fold_details])),
            "avg_exc": float(np.mean([d["exc_ret"] for d in fold_details])),
            "avg_icir": float(np.mean([d["icir"] for d in fold_details])),
            "max_mdd": float(np.max([d["mdd"] for d in fold_details])),
        }
        return fitness, summary

    def crucible_stress_score(self, sig: np.ndarray, params: Dict[str, Any], rng: random.Random) -> Dict[str, float]:
        """2x friction torture, 6x 35% ticker dropout bagging, and +-20% SL/TP/trail parameter jitter."""
        double_fric = self.eval_warzone_slice(
            sig, params, self.warmup_days, self.train_end, one_way_slip_bps=0.0020, adverse_entry=True
        )

        drop_keep = max(4, int(round(self.N * 0.65)))
        bag_excs = []
        for _ in range(6):
            mask = np.zeros(self.N, dtype=bool)
            mask[rng.sample(range(self.N), min(drop_keep, self.N))] = True
            mb = self.eval_warzone_slice(
                sig, params, self.warmup_days, self.train_end, col_mask=mask, one_way_slip_bps=0.0010, adverse_entry=True
            )
            bag_excs.append(mb["exc_ret"])

        p_lo = dict(params)
        p_lo["sl_atr_mult"] = params["sl_atr_mult"] * 0.80
        p_lo["tp_atr_mult"] = params["tp_atr_mult"] * 0.80
        p_lo["trail_drop_atr"] = params["trail_drop_atr"] * 0.80
        jit_lo = self.eval_warzone_slice(sig, p_lo, self.warmup_days, self.train_end, one_way_slip_bps=0.0010, adverse_entry=True)

        p_hi = dict(params)
        p_hi["sl_atr_mult"] = params["sl_atr_mult"] * 1.20
        p_hi["tp_atr_mult"] = params["tp_atr_mult"] * 1.20
        p_hi["trail_drop_atr"] = params["trail_drop_atr"] * 1.20
        jit_hi = self.eval_warzone_slice(sig, p_hi, self.warmup_days, self.train_end, one_way_slip_bps=0.0010, adverse_entry=True)

        jit_min = min(jit_lo["exc_ret"], jit_hi["exc_ret"])
        bag_min = float(np.min(bag_excs))
        return {
            "double_fric_exc": double_fric["exc_ret"],
            "double_fric_mdd": double_fric["mdd"],
            "bag_min_exc": bag_min,
            "bag_mean_exc": float(np.mean(bag_excs)),
            "jitter_min_exc": jit_min,
            "crucible_score": (
                double_fric["exc_ret"] + 0.5 * bag_min + 0.5 * jit_min - 0.5 * double_fric["mdd"]
            ),
        }


class MultiIslandGP:
    UNARY_OPS = ["neg", "cs_rank", "decay_3", "decay_5", "decay_10", "decay_20", "decay_30", "group_demean", "group_zscore"]
    BINARY_OPS = ["add", "sub", "mul", "max2", "min2", "blend_70_30", "blend_80_20", "if_bull"]

    def __init__(self, ds: Dict[str, Any], ev: UltimatrixEvaluator, seed: int = 2026, mut_rate: float = 0.38):
        self.ds = ds
        self.ev = ev
        self.rng = random.Random(seed)
        self.mut_rate = mut_rate
        self.features = ds["features"]
        self.all_feats = sorted(self.features.keys())
        self.mkt_bull20 = ds["mkt_bull20"][:, None]

        self.sector_groups = []
        for sec in set(ds["sectors"].values()):
            cols = [i for i, sym in enumerate(ds["symbols"]) if ds["sectors"].get(sym) == sec]
            if cols:
                self.sector_groups.append(cols)

        self._sig_cache: Dict[str, np.ndarray] = {}
        self._eval_cache: Dict[Tuple[str, Tuple], Tuple[float, Dict[str, Any], np.ndarray]] = {}
        self._seen_by_pos: Dict[int, List[np.ndarray]] = {}

    def _group_demean_np(self, arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        for cols in self.sector_groups:
            out[:, cols] = arr[:, cols] - arr[:, cols].mean(axis=1, keepdims=True)
        return out

    def _group_zscore_np(self, arr: np.ndarray) -> np.ndarray:
        out = np.zeros_like(arr)
        for cols in self.sector_groups:
            sub = arr[:, cols]
            if len(cols) >= 2:
                m = sub.mean(axis=1, keepdims=True)
                s = sub.std(axis=1, keepdims=True)
                s = np.where(s > 1e-12, s, 1.0)
                out[:, cols] = np.clip((sub - m) / s, -4.0, 4.0)
        return out

    def eval_tree(self, node: Node) -> np.ndarray:
        if not node.children:
            return self.features[node.op]
        op = node.op
        if op == "neg":
            return -self.eval_tree(node.children[0])
        if op == "cs_rank":
            return _cs_rank_np(self.eval_tree(node.children[0]))
        if op.startswith("decay_"):
            return _fast_decay(self.eval_tree(node.children[0]), int(op.split("_")[1]))
        if op == "group_demean":
            return self._group_demean_np(self.eval_tree(node.children[0]))
        if op == "group_zscore":
            return self._group_zscore_np(self.eval_tree(node.children[0]))

        a = self.eval_tree(node.children[0])
        b = self.eval_tree(node.children[1])
        if op == "add":
            return _cs_zscore_np(a + b)
        if op == "sub":
            return _cs_zscore_np(a - b)
        if op == "mul":
            return _cs_zscore_np(a * b)
        if op == "max2":
            return np.maximum(a, b)
        if op == "min2":
            return np.minimum(a, b)
        if op == "blend_70_30":
            return _cs_zscore_np(0.70 * a + 0.30 * b)
        if op == "blend_80_20":
            return _cs_zscore_np(0.80 * a + 0.20 * b)
        if op == "if_bull":
            return np.where(self.mkt_bull20, a, b)
        raise ValueError(f"Unknown op: {op}")

    def get_signal(self, tree: Node) -> np.ndarray:
        k = str(tree)
        if k not in self._sig_cache:
            self._sig_cache[k] = _cs_zscore_np(self.eval_tree(tree))
        return self._sig_cache[k]

    def random_params(self) -> Dict[str, Any]:
        return {k: self.rng.choice(v) for k, v in PARAM_GRID.items()}

    def mutate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        p = dict(params)
        for k, choices in PARAM_GRID.items():
            if self.rng.random() < 0.30:
                p[k] = self.rng.choice(choices)
        return p

    def crossover_params(self, p1: Dict[str, Any], p2: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (p1[k] if self.rng.random() < 0.5 else p2[k]) for k in PARAM_GRID}

    def random_tree(self, feat_pool: List[str], max_depth: int = 3) -> Node:
        if max_depth <= 1 or (max_depth < 3 and self.rng.random() < 0.35):
            return Node(self.rng.choice(feat_pool))
        if self.rng.random() < 0.40:
            return Node(self.rng.choice(self.UNARY_OPS), [self.random_tree(feat_pool, max_depth - 1)])
        return Node(
            self.rng.choice(self.BINARY_OPS),
            [self.random_tree(feat_pool, max_depth - 1), self.random_tree(feat_pool, max_depth - 1)],
        )

    def _is_clone(self, sig: np.ndarray, max_pos: int) -> bool:
        flat = sig[self.ev.warmup_days : self.ev.train_end].ravel()
        c = flat - flat.mean()
        n = float(np.linalg.norm(c))
        if n <= 1e-12:
            return True
        unit = c / n
        bucket = self._seen_by_pos.setdefault(max_pos, [])
        for prev in bucket[-120:]:
            if abs(float(np.dot(unit, prev))) > 0.94:
                return True
        bucket.append(unit)
        return False

    def evaluate(self, tree: Node, params: Dict[str, Any], check_clone: bool = True) -> Tuple[float, Dict[str, Any], np.ndarray]:
        p_key = tuple((k, params[k]) for k in sorted(params.keys()))
        key = (str(tree), p_key)
        if key in self._eval_cache:
            return self._eval_cache[key]

        sig = self.get_signal(tree)
        if check_clone and self._is_clone(sig, int(params["max_pos"])):
            res = (-50.0, {"fitness": -50.0, "clone": True}, sig)
            self._eval_cache[key] = res
            return res

        fit, summary = self.ev.score_candidate(sig, params, tree.size())
        res = (fit, summary, sig)
        self._eval_cache[key] = res
        return res

    def _get_all_nodes(self, node: Node, parent: Optional[Node] = None, idx: int = 0):
        out = [(node, parent, idx)]
        for i, ch in enumerate(node.children):
            out.extend(self._get_all_nodes(ch, node, i))
        return out

    def crossover_tree(self, t1: Node, t2: Node) -> Node:
        c1 = copy.deepcopy(t1)
        c2 = copy.deepcopy(t2)
        n1_list = self._get_all_nodes(c1)
        n2_list = self._get_all_nodes(c2)
        _, p1, idx1 = self.rng.choice(n1_list)
        sub2, _, _ = self.rng.choice(n2_list)
        if p1 is None:
            child = copy.deepcopy(sub2)
        else:
            p1.children[idx1] = copy.deepcopy(sub2)
            child = c1
        return child if child.depth() <= 4 else copy.deepcopy(t1)

    def mutate_tree(self, tree: Node, feat_pool: List[str]) -> Node:
        c = copy.deepcopy(tree)
        nodes = self._get_all_nodes(c)
        target, parent, idx = self.rng.choice(nodes)
        if not target.children:
            target.op = self.rng.choice(feat_pool)
        elif len(target.children) == 1 and self.rng.random() < 0.6:
            target.op = self.rng.choice(self.UNARY_OPS)
        elif len(target.children) == 2 and self.rng.random() < 0.6:
            target.op = self.rng.choice(self.BINARY_OPS)
        else:
            new_sub = self.random_tree(feat_pool, max_depth=2)
            if parent is None:
                c = new_sub
            else:
                parent.children[idx] = new_sub
        return c if c.depth() <= 4 else copy.deepcopy(tree)


def _valid_pool(pool: List[str], available: List[str]) -> List[str]:
    filtered = [f for f in pool if f in available]
    return filtered if filtered else available


def run_ultimatrix_alpha_factory(
    ds: Optional[Dict[str, Any]] = None,
    generations: int = 36,
    pop_per_island: int = 45,
    seed: Optional[int] = None,
    seed_trees: Optional[List[Tuple[Node, Dict[str, Any]]]] = None,
    persist_to_db: bool = True,
    on_generation: Optional[Callable[[int, int, float, int], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """
    Executes the 6-Island Co-Evolutionary Ultimatrix GP Warzone + Crucible.
    Returns ranked Crucible survivors compiled to FormulaParser syntax.
    """
    t0 = time.time()
    if ds is None:
        ds = build_ultimatrix_dataset()
    if seed is None:
        seed = int(time.time()) % 100000

    ev = UltimatrixEvaluator(ds)
    gp = MultiIslandGP(ds, ev, seed=seed, mut_rate=0.38)

    avail = gp.all_feats
    island_pools = [
        _valid_pool(ISLAND_FEATURE_POOLS[0], avail),  # 0: Momentum & Trend
        _valid_pool(ISLAND_FEATURE_POOLS[1], avail),  # 1: Quant Risk & OU
        _valid_pool(ISLAND_FEATURE_POOLS[2], avail),  # 2: Candlestick & Bong Strats
        avail,                                        # 3: Regime-Adaptive Hybrids
        _valid_pool(ISLAND_FEATURE_POOLS[4], avail),  # 4: MIMIR Catalyst/News/Behavioral Fusion
        avail,                                        # 5: Full-Zoo Free-for-All
    ]

    founding: List[Tuple[Node, Dict[str, Any]]] = []
    if seed_trees:
        founding.extend(seed_trees)
    # Canonical founding seeds built only from available features
    def _has(*names):
        return all(n in gp.features for n in names)

    if _has("atr_inv", "sec_mom_20", "rm60"):
        founding.append((
            Node("max2", [Node("atr_inv"), Node("max2", [Node("sec_mom_20"), Node("cs_rank", [Node("rm60")])])]),
            dict(DEFAULT_EXEC_PARAMS),
        ))
    if _has("clenow_20", "cmf_20", "calibrated_news_alpha"):
        founding.append((
            Node("blend_70_30", [Node("clenow_20"), Node("blend_80_20", [Node("cmf_20"), Node("calibrated_news_alpha")])]),
            dict(DEFAULT_EXEC_PARAMS),
        ))
    if _has("mimir_ver_10d", "ou_sec_60", "mimir_wyckoff"):
        founding.append((
            Node("blend_80_20", [Node("ou_sec_60"), Node("max2", [Node("mimir_ver_10d"), Node("mimir_wyckoff")])]),
            dict(DEFAULT_EXEC_PARAMS),
        ))

    islands = []
    for isl in range(6):
        pop: List[Tuple[Node, Dict[str, Any]]] = []
        pool = island_pools[isl]
        for t, p in founding[:4]:
            if isl in (3, 4, 5):
                pop.append((copy.deepcopy(t), dict(p)))
        while len(pop) < pop_per_island:
            pop.append((gp.random_tree(pool, max_depth=gp.rng.choice([2, 3, 4])), gp.random_params()))
        islands.append(pop)

    best_pool: Dict[Tuple[str, Tuple], Any] = {}
    global_best_fit = -999.0
    stopped_early = False

    for gen in range(generations):
        if should_stop and should_stop():
            stopped_early = True
            break

        island_scored = []
        for isl in range(6):
            scored = []
            for tree, params in islands[isl]:
                fit, summary, sig = gp.evaluate(tree, params, check_clone=(gen > 0))
                scored.append((fit, tree, params, summary, sig))
                if fit > -15.0:
                    p_key = tuple((k, params[k]) for k in sorted(params.keys()))
                    best_pool[(str(tree), p_key)] = (fit, copy.deepcopy(tree), dict(params), summary, sig)
            scored.sort(key=lambda x: x[0], reverse=True)
            island_scored.append(scored)
            if scored and scored[0][0] > global_best_fit:
                global_best_fit = float(scored[0][0])

        if on_generation:
            on_generation(gen + 1, generations, global_best_fit, len(best_pool))

        if should_stop and should_stop():
            stopped_early = True
            break

        new_islands = []
        for isl in range(6):
            scored = island_scored[isl]
            pool = island_pools[isl]
            nxt = [(copy.deepcopy(scored[i][1]), dict(scored[i][2])) for i in range(min(4, len(scored)))]
            while len(nxt) < pop_per_island:
                p1 = max(gp.rng.sample(scored, min(4, len(scored))), key=lambda x: x[0])
                if gp.rng.random() < 0.72:
                    p2 = max(gp.rng.sample(scored, min(4, len(scored))), key=lambda x: x[0])
                    c_tree = gp.crossover_tree(p1[1], p2[1])
                    c_params = gp.crossover_params(p1[2], p2[2])
                else:
                    c_tree = gp.mutate_tree(p1[1], pool)
                    c_params = gp.mutate_params(p1[2])
                if gp.rng.random() < gp.mut_rate:
                    c_tree = gp.mutate_tree(c_tree, pool)
                if gp.rng.random() < gp.mut_rate:
                    c_params = gp.mutate_params(c_params)
                nxt.append((c_tree, c_params))
            new_islands.append(nxt)

        if (gen + 1) % 12 == 0 and len(island_scored) == 6:
            elites = [island_scored[k][0] for k in range(6) if island_scored[k]]
            for isl in range(6):
                pool = island_pools[isl]
                cut = int(pop_per_island * 0.65)
                kept = new_islands[isl][:cut]
                while len(kept) < pop_per_island:
                    if len(elites) >= 2 and gp.rng.random() < 0.6:
                        e1, e2 = gp.rng.sample(elites, 2)
                        kept.append((gp.crossover_tree(e1[1], e2[1]), gp.crossover_params(e1[2], e2[2])))
                    else:
                        kept.append((gp.random_tree(pool, max_depth=gp.rng.choice([2, 3, 4])), gp.random_params()))
                new_islands[isl] = kept
        elif (gen + 1) % 6 == 0:
            for isl in range(6):
                src = (isl - 1) % 6
                new_islands[isl][-min(4, len(island_scored[src])):] = [
                    (copy.deepcopy(island_scored[src][i][1]), dict(island_scored[src][i][2]))
                    for i in range(min(4, len(island_scored[src])))
                ]
        islands = new_islands

    # Evaluate top diverse survivors through the Ultimate Crucible + Holdout
    candidates = sorted(best_pool.values(), key=lambda x: x[0], reverse=True)
    shortlist: List[Dict[str, Any]] = []
    seen_u: List[np.ndarray] = []

    for fit, tree, params, summary, sig in candidates:
        flat = sig[ev.warmup_days : ev.train_end].ravel()
        c = flat - flat.mean()
        u = c / (float(np.linalg.norm(c)) + 1e-12)
        if all(abs(float(np.dot(u, v))) < 0.75 for v in seen_u):
            seen_u.append(u)
            cruc = ev.crucible_stress_score(sig, params, gp.rng)
            hold = ev.eval_warzone_slice(sig, params, ev.train_end, ev.T, one_way_slip_bps=0.0010, adverse_entry=True)
            formula_expr = ast_to_formula_parser(tree)
            shortlist.append({
                "gp_tree_str": str(tree),
                "formula_expr": formula_expr,
                "ast": tree.to_dict(),
                "params": params,
                "fitness": float(fit),
                "summary": summary,
                "crucible": cruc,
                "holdout": hold,
                "ultimate_rank": float(fit + 2.0 * cruc["crucible_score"]),
            })
            if len(shortlist) >= 12:
                break

    shortlist.sort(key=lambda x: x["ultimate_rank"], reverse=True)
    top_survivors = shortlist[:5]

    if persist_to_db and top_survivors:
        _persist_alpha_survivors(top_survivors)

    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "stopped_early": stopped_early,
        "evaluated_unique": len(gp._eval_cache),
        "best_fitness": round(global_best_fit, 4),
        "survivors": top_survivors,
    }


def _persist_alpha_survivors(survivors: List[Dict[str, Any]]) -> None:
    """Stores Crucible survivors into mimir_ultimatrix_candidates & mimir_backtest_history."""
    conn = get_db_connection()
    cur = conn.cursor()
    schema = settings.mimir_schema
    try:
        from ..backtester import BacktestEngine
        end_d = time.strftime("%Y-%m-%d")
        start_d = (np.datetime64(end_d) - np.timedelta64(365, "D")).astype(str)
        bt_eng = None
        try:
            bt_eng = BacktestEngine(start_date=start_d, end_date=end_d, universe="core", markets=["us"])
            bt_eng.load_data()
        except Exception as bt_err:
            logger.warning(f"[ULTIMATRIX] BacktestEngine preview load skipped: {bt_err}")

        for idx, cand in enumerate(survivors, 1):
            bt_hist_id = None
            if bt_eng is not None:
                try:
                    res = bt_eng.run(
                        formula=cand["formula_expr"],
                        holding_period=int(cand["params"].get("min_hold", 5)),
                        slippage_bps=10.0,
                        style="long_short",
                        portfolio_size=int(cand["params"].get("max_pos", 12)),
                    )
                    m = res["metrics"]
                    cur.execute(f"""
                        INSERT INTO {schema}.mimir_backtest_history (
                            formula, universe, style, start_date, end_date, holding_period,
                            slippage_bps, portfolio_size, markets,
                            sharpe, annualized_return, max_drawdown, turnover, fitness, win_rate, ic
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        RETURNING id
                    """, (
                        cand["formula_expr"], "core", "long_short", start_d, end_d,
                        int(cand["params"].get("min_hold", 5)), 10.0, int(cand["params"].get("max_pos", 12)),
                        ["us"], float(m["sharpe"]), float(m["annualized_return"]), float(m["max_drawdown"]),
                        float(m["turnover"]), float(m["fitness"]), float(m["win_rate"]), float(m["ic"]),
                    ))
                    row = cur.fetchone()
                    bt_hist_id = row[0] if row else None
                except Exception as run_err:
                    logger.warning(f"[ULTIMATRIX] Backtest history log skipped for cand {idx}: {run_err}")

            name = f"ULT-{time.strftime('%m%d-%H%M')}-{idx}"
            cr = cand["crucible"]
            ho = cand["holdout"]
            sm = cand["summary"]
            cur.execute(f"""
                INSERT INTO {schema}.mimir_ultimatrix_candidates (
                    name, candidate_type, formula_expr, gp_tree_str, ast_json, co_evolved_params,
                    warzone_fitness, min_fold_score, mean_fold_score,
                    crucible_score, double_fric_exc, bag_min_exc, jitter_min_exc,
                    holdout_return, holdout_excess_ret, holdout_mdd, holdout_win_rate,
                    backtest_history_id, status, is_live_ready
                ) VALUES (
                    %s, 'ALPHA_FORMULA', %s, %s, %s::jsonb, %s::jsonb,
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'SHADOW', FALSE
                )
            """, (
                name, cand["formula_expr"], cand["gp_tree_str"],
                json.dumps(cand["ast"]), json.dumps(cand["params"]),
                cand["fitness"], sm.get("min_fold", 0.0), sm.get("mean_fold", 0.0),
                cr["crucible_score"], cr["double_fric_exc"], cr["bag_min_exc"], cr["jitter_min_exc"],
                ho["tot_ret"], ho["exc_ret"], ho["mdd"], ho["win_rate"], bt_hist_id,
            ))
        conn.commit()
    except Exception as e:
        conn.rollback()
        logger.error(f"[ULTIMATRIX] Failed persisting survivors: {e}")
    finally:
        cur.close()
        conn.close()
