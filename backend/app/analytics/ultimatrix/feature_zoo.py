# backend/app/analytics/ultimatrix/feature_zoo.py
"""
Strictly Causal Ultimatrix Feature Zoo & FormulaParser Compiler.

Computes pre-normalized (T x N) feature matrices once per dataset using ONLY
data up to and including bar `t` (never t+1). Shared between:
  1. Offline Multi-Island GP (`ultimatrix.engine`)
  2. Live/UI BacktestEngine (`backtester.py` + `expression_parser.py`)
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ...config import get_settings
from ...database import get_db_connection
from ...routers.prices import DEFAULT_TICKERS
from ...services.sector_rotation_service import STATIC_TICKER_SECTORS, SUB_CATEGORY_TO_ETF
from .news_event_study import _load_news_cache

logger = logging.getLogger(__name__)
settings = get_settings()

ISLAND_FEATURE_POOLS: Dict[int, List[str]] = {
    0: [  # Momentum & Trend Quality
        "rm5", "rm10", "rm20", "rm60", "mom_accel",
        "sortino_20", "sortino_60", "clenow_20", "clenow_60",
        "er_10", "er_20", "idio_mom_20", "sec_mom_20",
        "donch_20", "donch_60", "high_52w_prox", "vw_mom_20",
        "macd_hist_atr", "ema_cross_9_21", "ema_cross_20_50",
    ],
    1: [  # Quant Risk, OU & Money Flow
        "ou_sec_60", "ou_mkt_60", "ou_hl_sec",
        "gk_vol_20_inv", "gk_vol_60_inv", "ulcer_20_inv",
        "martin_20", "martin_60", "cmf_20", "atr_inv",
        "downside_vol_20", "amihud", "crsi_rev",
    ],
    2: [  # Candlestick, Microstructure & Bong Strats
        "mimir_ver_10d", "mimir_bb_rsi", "mimir_wyckoff",
        "hammer_5d", "upper_wick_pen", "engulf_5d", "nr7_bo",
        "pivot_dist", "bb_width_inv", "dist_20d_low",
        "willr_14_mom", "willr_14_rev", "overnight_gap", "intraday_rev",
    ],
    4: [  # MIMIR Full-Sensor Catalyst, News-Study & Behavioral Fusion
        "sentiment", "calibrated_news_alpha", "news_noise_penalty",
        "spillover_alpha", "pre_earnings_impulse",
        "sent_velocity", "sent_acceleration", "price_sent_gap",
        "pro_retail_div", "vol_sent_mismatch", "panic_score",
        "cmf_20", "ou_sec_60", "mimir_wyckoff", "clenow_20",
        # Multi-Day Narrative physics (backfilled from 295k+ articles)
        "narr_sent_slope_3d", "narr_article_accel",
        "narr_novelty_ratio", "upstream_narr_impulse",
        # Forward-accumulating market-implied & physical sensors
        "pm_fomc_shock_24h", "pm_recession_delta_24h", "pm_bull_disloc",
        "pm_news_expectation_gap", "social_vs_polymarket_gap",
        "opt_iv_change_3d", "opt_pc_ratio_z", "phys_supply_shock_score",
    ],
}


def _cs_zscore_df(df: pd.DataFrame) -> pd.DataFrame:
    m = df.mean(axis=1)
    s = df.std(axis=1).replace(0.0, np.nan)
    return df.sub(m, axis=0).div(s, axis=0).clip(-4.0, 4.0).fillna(0.0)


def _decay_np(arr: np.ndarray, w: int) -> np.ndarray:
    T, N = arr.shape
    out = np.zeros_like(arr, dtype=np.float64)
    wt = np.arange(1, w + 1, dtype=np.float64)
    for t in range(T):
        s = max(0, t - w + 1)
        seg = arr[s : t + 1]
        ws = wt[-len(seg):]
        out[t] = (seg * ws[:, None]).sum(axis=0) / ws.sum()
    return out


def _wilder_rsi(close: pd.DataFrame, period: int) -> pd.DataFrame:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def _rolling_clenow(log_close_arr: np.ndarray, window: int) -> np.ndarray:
    T, N = log_close_arr.shape
    out = np.zeros((T, N), dtype=np.float64)
    if T < window:
        return out
    x = np.arange(window, dtype=np.float64)
    xm = x - x.mean()
    sxx = float(np.dot(xm, xm))
    for t in range(window - 1, T):
        y = log_close_arr[t - window + 1 : t + 1]
        ym = y - y.mean(axis=0, keepdims=True)
        sxy = (xm[:, None] * ym).sum(axis=0)
        syy = (ym * ym).sum(axis=0)
        slope = sxy / sxx
        r2 = np.where(syy > 1e-12, (sxy * sxy) / (sxx * np.where(syy > 1e-12, syy, 1.0)), 0.0)
        out[t] = np.nan_to_num(slope * r2 * 252.0, nan=0.0)
    return out


def _compute_ou_sscore(resid_df: pd.DataFrame, window: int = 60) -> Tuple[pd.DataFrame, pd.DataFrame]:
    arr = resid_df.to_numpy(dtype=np.float64)
    T, N = arr.shape
    sscore = np.zeros((T, N), dtype=np.float64)
    hl_score = np.zeros((T, N), dtype=np.float64)
    if T <= window:
        return (
            pd.DataFrame(sscore, index=resid_df.index, columns=resid_df.columns),
            pd.DataFrame(hl_score, index=resid_df.index, columns=resid_df.columns),
        )

    for t in range(window, T):
        seg = arr[t - window : t + 1]
        x = seg[:-1]
        y = seg[1:]
        valid = np.isfinite(x) & np.isfinite(y)
        cnt = valid.sum(axis=0)
        for j in range(N):
            if cnt[j] < max(20, window // 2):
                continue
            xj = x[valid[:, j], j]
            yj = y[valid[:, j], j]
            xm = xj.mean()
            ym = yj.mean()
            dx = xj - xm
            var_x = float(np.dot(dx, dx))
            if var_x <= 1e-12:
                continue
            b = float(np.dot(dx, yj - ym)) / var_x
            if not (0.05 < b < 0.975):
                continue
            a = ym - b * xm
            eps = yj - (a + b * xj)
            sigma_eps = float(np.std(eps, ddof=1)) if len(eps) > 2 else 0.0
            if sigma_eps <= 1e-12:
                continue
            mu_eq = a / (1.0 - b)
            sigma_eq = sigma_eps / np.sqrt(1.0 - b * b)
            kappa = -np.log(b)
            half_life = np.log(2.0) / kappa
            if 2.0 <= half_life <= 25.0:
                sscore[t, j] = np.clip(-(arr[t, j] - mu_eq) / sigma_eq, -4.0, 4.0)
                hl_score[t, j] = 1.0 - (half_life - 2.0) / 23.0

    return (
        pd.DataFrame(sscore, index=resid_df.index, columns=resid_df.columns),
        pd.DataFrame(hl_score, index=resid_df.index, columns=resid_df.columns),
    )


def resolve_ticker_sectors(tickers: List[str]) -> Dict[str, str]:
    """Maps tickers to canonical sector ETFs/categories cleanly with zero network calls."""
    sectors: Dict[str, str] = {}
    for t in tickers:
        tu = t.strip().upper()
        info = STATIC_TICKER_SECTORS.get(tu)
        if info:
            sectors[tu] = info[0]
        else:
            sectors[tu] = "GENERAL"
    return sectors


def inject_ultimatrix_features_into_dfs(
    dfs: Dict[str, pd.DataFrame],
    active_mask: Optional[pd.DataFrame] = None,
    sectors: Optional[Dict[str, str]] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Computes and injects all Ultimatrix causal features into BacktestEngine.dfs
    in-place so FormulaParser can evaluate any evolved Ultimatrix AST natively.
    """
    if "close" not in dfs or dfs["close"].empty:
        return dfs

    close_df = dfs["close"].clip(lower=1e-6)
    open_df = dfs.get("open", close_df).clip(lower=1e-6)
    high_df = dfs.get("high", close_df).clip(lower=1e-6)
    low_df = dfs.get("low", close_df).clip(lower=1e-6)
    vol_df = dfs.get("volume", pd.DataFrame(1.0, index=close_df.index, columns=close_df.columns)).fillna(0.0)

    dates = close_df.index
    syms = list(close_df.columns)
    if sectors is None:
        sectors = resolve_ticker_sectors(syms)

    ret1 = close_df.pct_change(fill_method=None).fillna(0.0)
    log_c = np.log(close_df)
    log_r = log_c.diff().fillna(0.0)

    # Benchmark series (SPY or equal-weight universe)
    if "SPY" in close_df.columns:
        bm_ret = ret1["SPY"].fillna(0.0)
        bm_close = close_df["SPY"]
    else:
        bm_ret = ret1.mean(axis=1).fillna(0.0)
        bm_close = (1.0 + bm_ret).cumprod() * 100.0

    mkt_bull20 = (bm_close > bm_close.rolling(20, min_periods=5).mean()).astype(float)
    mkt_bull_df = pd.DataFrame(
        np.repeat(mkt_bull20.to_numpy()[:, None], len(syms), axis=1),
        index=dates,
        columns=syms,
    )

    tr = np.maximum(
        high_df - low_df,
        np.maximum((high_df - close_df.shift(1)).abs(), (low_df - close_df.shift(1)).abs()),
    )
    atr14 = tr.rolling(14, min_periods=5).mean().replace(0.0, np.nan)
    atr_pct14 = (atr14 / close_df).clip(lower=0.005).fillna(0.03)
    atr_inv = _cs_zscore_df(-atr_pct14)

    std10 = log_r.rolling(10, min_periods=5).std().clip(lower=0.006)
    std20 = log_r.rolling(20, min_periods=10).std().clip(lower=0.006)
    std60 = log_r.rolling(60, min_periods=20).std().clip(lower=0.006)

    roc5 = close_df.pct_change(5, fill_method=None).fillna(0.0)
    roc10 = close_df.pct_change(10, fill_method=None).fillna(0.0)
    roc20 = close_df.pct_change(20, fill_method=None).fillna(0.0)
    roc60 = close_df.pct_change(60, fill_method=None).fillna(0.0)

    rm5 = _cs_zscore_df(roc5 / std10)
    rm10 = _cs_zscore_df(roc10 / std10)
    rm20 = _cs_zscore_df(roc20 / std20)
    rm60 = _cs_zscore_df(roc60 / std60)
    mom_accel = _cs_zscore_df((roc10 / std10) - (roc60 / std60))

    neg_r = ret1.clip(upper=0.0)
    dstd20 = np.sqrt((neg_r ** 2).rolling(20, min_periods=10).mean()).clip(lower=0.005)
    dstd60 = np.sqrt((neg_r ** 2).rolling(60, min_periods=20).mean()).clip(lower=0.005)
    sortino_20 = _cs_zscore_df(roc20 / dstd20)
    sortino_60 = _cs_zscore_df(roc60 / dstd60)
    downside_vol_20 = _cs_zscore_df(-dstd20)

    clenow_20 = _cs_zscore_df(pd.DataFrame(_rolling_clenow(log_c.to_numpy(), 20), index=dates, columns=syms))
    clenow_60 = _cs_zscore_df(pd.DataFrame(_rolling_clenow(log_c.to_numpy(), 60), index=dates, columns=syms))

    abs_diff = close_df.diff().abs()
    er_10 = _cs_zscore_df((close_df - close_df.shift(10)) / abs_diff.rolling(10, min_periods=5).sum().replace(0.0, np.nan))
    er_20 = _cs_zscore_df((close_df - close_df.shift(20)) / abs_diff.rolling(20, min_periods=10).sum().replace(0.0, np.nan))

    bm_var = bm_ret.rolling(60, min_periods=20).var().replace(0.0, np.nan)
    cov_m = ret1.rolling(60, min_periods=20).cov(bm_ret)
    beta60 = cov_m.div(bm_var, axis=0).clip(0.0, 2.5).fillna(1.0)
    idio_r = (ret1 - beta60.mul(bm_ret, axis=0)).fillna(0.0)
    idio_std20 = idio_r.rolling(20, min_periods=10).std().clip(lower=0.005)
    idio_mom_20 = _cs_zscore_df(idio_r.rolling(20, min_periods=10).sum() / idio_std20)

    sec_mom_20_df = pd.DataFrame(0.0, index=dates, columns=syms)
    sec_ret1_df = pd.DataFrame(0.0, index=dates, columns=syms)
    for sec in set(sectors.values()):
        cols = [c for c in syms if sectors.get(c) == sec]
        if cols:
            m20 = roc20[cols].mean(axis=1)
            r1m = ret1[cols].mean(axis=1)
            for c in cols:
                sec_mom_20_df[c] = m20
                sec_ret1_df[c] = r1m
    sec_mom_20 = _cs_zscore_df(sec_mom_20_df)

    # Ornstein-Uhlenbeck against sector & market
    cum_sec_resid = (ret1 - sec_ret1_df).cumsum()
    cum_mkt_resid = idio_r.cumsum()
    ou_sec_60, ou_hl_sec = _compute_ou_sscore(cum_sec_resid, window=60)
    ou_mkt_60, _ = _compute_ou_sscore(cum_mkt_resid, window=60)
    ou_sec_60 = _cs_zscore_df(ou_sec_60)
    ou_mkt_60 = _cs_zscore_df(ou_mkt_60)
    ou_hl_sec = _cs_zscore_df(ou_hl_sec)

    # Donchian, 52W high, VW momentum, MACD/ATR
    donch_20 = _cs_zscore_df(
        (close_df - low_df.rolling(20, min_periods=10).min())
        / (high_df.rolling(20, min_periods=10).max() - low_df.rolling(20, min_periods=10).min()).replace(0.0, np.nan)
    )
    donch_60 = _cs_zscore_df(
        (close_df - low_df.rolling(60, min_periods=20).min())
        / (high_df.rolling(60, min_periods=20).max() - low_df.rolling(60, min_periods=20).min()).replace(0.0, np.nan)
    )
    high_52w_prox = _cs_zscore_df(close_df / high_df.rolling(252, min_periods=20).max().replace(0.0, np.nan))
    vw_mom_20 = _cs_zscore_df(
        (ret1 * vol_df).rolling(20, min_periods=10).sum() / vol_df.rolling(20, min_periods=10).sum().replace(0.0, np.nan)
    )
    ema12 = close_df.ewm(span=12, adjust=False).mean()
    ema26 = close_df.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    macd_hist_atr = _cs_zscore_df((macd - macd_sig) / atr14)

    # Garman-Klass, Ulcer, Martin, CMF, Amihud, Connors RSI
    ln_hl = np.log(high_df / low_df)
    ln_co = np.log(close_df / open_df)
    gk_var = (0.5 * (ln_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (ln_co ** 2)).clip(lower=0.0)
    gk_vol_20_inv = _cs_zscore_df(-np.sqrt(gk_var.rolling(20, min_periods=10).mean()))
    gk_vol_60_inv = _cs_zscore_df(-np.sqrt(gk_var.rolling(60, min_periods=20).mean()))

    dd20 = ((close_df - close_df.rolling(20, min_periods=10).max()) / close_df.rolling(20, min_periods=10).max()) * 100.0
    dd60 = ((close_df - close_df.rolling(60, min_periods=20).max()) / close_df.rolling(60, min_periods=20).max()) * 100.0
    ulcer_20 = np.sqrt((dd20 ** 2).rolling(20, min_periods=10).mean()).clip(lower=0.1)
    ulcer_60 = np.sqrt((dd60 ** 2).rolling(60, min_periods=20).mean()).clip(lower=0.1)
    ulcer_20_inv = _cs_zscore_df(-ulcer_20)
    martin_20 = _cs_zscore_df((roc20 * 100.0) / ulcer_20)
    martin_60 = _cs_zscore_df((roc60 * 100.0) / ulcer_60)

    hl_r = (high_df - low_df).replace(0.0, np.nan)
    mf_mult = ((2.0 * close_df - high_df - low_df) / hl_r).clip(-1.0, 1.0).fillna(0.0)
    cmf_20 = _cs_zscore_df(
        (mf_mult * vol_df).rolling(20, min_periods=10).sum() / vol_df.rolling(20, min_periods=10).sum().replace(0.0, np.nan)
    )
    dollar_vol = (close_df * vol_df).replace(0.0, np.nan)
    amihud = _cs_zscore_df(-(ret1.abs() / dollar_vol).rolling(20, min_periods=10).mean())

    rsi3 = _wilder_rsi(close_df, 3)
    rsi14 = _wilder_rsi(close_df, 14)
    crsi_rev = _cs_zscore_df(50.0 - rsi3)

    # Williams %R & Candlestick Patterns
    hh14 = high_df.rolling(14, min_periods=7).max()
    ll14 = low_df.rolling(14, min_periods=7).min()
    willr_14 = ((hh14 - close_df) / (hh14 - ll14).replace(0.0, np.nan)) * -100.0
    willr_14_mom = _cs_zscore_df(willr_14)
    willr_14_rev = _cs_zscore_df(-willr_14)

    body = (close_df - open_df).abs()
    lower_wick = np.minimum(open_df, close_df) - low_df
    upper_wick = high_df - np.maximum(open_df, close_df)
    hammer_5d = _cs_zscore_df(pd.DataFrame(_decay_np(((lower_wick / hl_r) * (1.0 - (body / hl_r).clip(0.0, 1.0))).fillna(0.0).to_numpy(), 5), index=dates, columns=syms))
    upper_wick_pen = _cs_zscore_df(pd.DataFrame(_decay_np(-(upper_wick / hl_r).fillna(0.0).to_numpy(), 5), index=dates, columns=syms))
    engulf_raw = ((close_df.shift(1) < open_df.shift(1)) & (close_df > open_df) & (close_df > open_df.shift(1)) & (open_df <= close_df.shift(1))).astype(float).to_numpy()
    engulf_5d = _cs_zscore_df(pd.DataFrame(_decay_np(engulf_raw, 5), index=dates, columns=syms))

    rng = high_df - low_df
    is_nr7_prev = (rng.shift(1) <= rng.shift(1).rolling(7, min_periods=5).min()).astype(float)
    nr7_bo = _cs_zscore_df(pd.DataFrame(_decay_np((is_nr7_prev * (close_df > high_df.shift(1)).astype(float)).fillna(0.0).to_numpy(), 5), index=dates, columns=syms))

    ema9 = close_df.ewm(span=9, adjust=False).mean()
    ema21 = close_df.ewm(span=21, adjust=False).mean()
    ema20 = close_df.ewm(span=20, adjust=False).mean()
    ema50 = close_df.ewm(span=50, adjust=False).mean()
    ema_cross_9_21 = _cs_zscore_df((ema9 - ema21) / atr14)
    ema_cross_20_50 = _cs_zscore_df((ema20 - ema50) / atr14)

    pivot = (high_df.shift(1) + low_df.shift(1) + close_df.shift(1)) / 3.0
    pivot_dist = _cs_zscore_df((close_df - pivot) / atr14)
    sma20 = close_df.rolling(20, min_periods=10).mean()
    std20_px = close_df.rolling(20, min_periods=10).std().replace(0.0, np.nan)
    bb_width_inv = _cs_zscore_df(-(4.0 * std20_px) / sma20.replace(0.0, np.nan))
    dist_20d_low = _cs_zscore_df((close_df - low_df.rolling(20, min_periods=10).min()) / atr14)
    overnight_gap = _cs_zscore_df((open_df / close_df.shift(1).replace(0.0, np.nan)) - 1.0)
    intraday_rev = _cs_zscore_df(-((close_df - open_df) / open_df))

    # MIMIR native OHLCV features
    o_arr = open_df.to_numpy(dtype=np.float64)
    l_arr = low_df.to_numpy(dtype=np.float64)
    c_arr = close_df.to_numpy(dtype=np.float64)
    v_arr = vol_df.to_numpy(dtype=np.float64)
    T, N = c_arr.shape
    ver = np.zeros((T, N), dtype=np.float64)
    for t in range(22, T):
        avg_v = v_arr[t - 21 : t - 1].mean(axis=0)
        surge = (avg_v > 0) & (v_arr[t - 1] >= avg_v * 1.40) & (c_arr[t - 1] < o_arr[t - 1])
        conf = surge & (l_arr[t] >= l_arr[t - 1]) & (c_arr[t] > o_arr[t])
        ver[t] = conf.astype(np.float64)
    mimir_ver_10d = _cs_zscore_df(pd.DataFrame(_decay_np(ver, 10), index=dates, columns=syms))

    bb_z = ((sma20 - close_df) / (2.0 * std20_px)).fillna(0.0)
    vol_calm = (std20 <= 1.35 * std60).astype(float).replace(0.0, 0.25)
    mimir_bb_rsi = _cs_zscore_df(vol_calm * (0.6 * bb_z + 0.4 * ((50.0 - rsi14) / 25.0)))

    clv = mf_mult
    adv20 = vol_df.rolling(20, min_periods=10).mean().replace(0.0, 1.0)
    rel_v = (vol_df / adv20).clip(0.0, 5.0)
    mimir_wyckoff = _cs_zscore_df((clv * rel_v).rolling(10, min_periods=4).mean().fillna(0.0))

    # MIMIR Behavioral / Catalyst / Sensor features (safe fallback to 0 if not pre-loaded)
    zero_df = pd.DataFrame(0.0, index=dates, columns=syms)
    sent_df = dfs.get("sentiment", zero_df)
    dfs.setdefault("calibrated_news_alpha", _cs_zscore_df(sent_df))
    dfs.setdefault("news_noise_penalty", zero_df)
    dfs.setdefault("spillover_alpha", _cs_zscore_df(dfs.get("sentiment_spillover", sent_df)))
    dfs.setdefault("pre_earnings_impulse", zero_df)
    for _sf in (
        "narr_sent_slope_3d", "narr_article_accel", "narr_novelty_ratio", "upstream_narr_impulse",
        "pm_fomc_shock_24h", "pm_recession_delta_24h", "pm_bull_disloc",
        "pm_news_expectation_gap", "social_vs_polymarket_gap",
        "opt_iv_change_3d", "opt_pc_ratio_z", "phys_supply_shock_score",
    ):
        dfs.setdefault(_sf, zero_df)

    new_feats = {
        "rm5": rm5, "rm10": rm10, "rm20": rm20, "rm60": rm60, "mom_accel": mom_accel,
        "sortino_20": sortino_20, "sortino_60": sortino_60,
        "clenow_20": clenow_20, "clenow_60": clenow_60,
        "er_10": er_10, "er_20": er_20,
        "idio_mom_20": idio_mom_20, "sec_mom_20": sec_mom_20,
        "donch_20": donch_20, "donch_60": donch_60, "high_52w_prox": high_52w_prox,
        "vw_mom_20": vw_mom_20, "macd_hist_atr": macd_hist_atr,
        "ou_sec_60": ou_sec_60, "ou_mkt_60": ou_mkt_60, "ou_hl_sec": ou_hl_sec,
        "gk_vol_20_inv": gk_vol_20_inv, "gk_vol_60_inv": gk_vol_60_inv,
        "ulcer_20_inv": ulcer_20_inv, "martin_20": martin_20, "martin_60": martin_60,
        "cmf_20": cmf_20, "atr_inv": atr_inv, "downside_vol_20": downside_vol_20,
        "amihud": amihud, "crsi_rev": crsi_rev,
        "mimir_ver_10d": mimir_ver_10d, "mimir_bb_rsi": mimir_bb_rsi, "mimir_wyckoff": mimir_wyckoff,
        "hammer_5d": hammer_5d, "upper_wick_pen": upper_wick_pen, "engulf_5d": engulf_5d,
        "nr7_bo": nr7_bo, "ema_cross_9_21": ema_cross_9_21, "ema_cross_20_50": ema_cross_20_50,
        "pivot_dist": pivot_dist, "bb_width_inv": bb_width_inv, "dist_20d_low": dist_20d_low,
        "willr_14_mom": willr_14_mom, "willr_14_rev": willr_14_rev,
        "overnight_gap": overnight_gap, "intraday_rev": intraday_rev,
        "mkt_bull20": mkt_bull_df,
        "atr_pct_raw": atr_pct14,
        "bm_ret_series": bm_ret,
    }

    for k, df_v in new_feats.items():
        if isinstance(df_v, pd.DataFrame):
            cleaned = df_v.replace([np.inf, -np.inf], np.nan).fillna(0.0)
            if active_mask is not None:
                cleaned = cleaned.where(active_mask, 0.0)
            dfs[k] = cleaned
        else:
            dfs[k] = df_v

    return dfs


def build_ultimatrix_dataset(
    lookback_days: int = 460,
    max_tickers: int = 110,
    conn=None,
) -> Dict[str, Any]:
    """
    Loads liquid US equity OHLCV + PIT news/sentiment/spillover/earnings from PostgreSQL
    and builds the numpy matrix dataset consumed by MultiIslandGP & UltimatrixEvaluator.
    """
    from ..backtester import BacktestEngine

    end_d = datetime.now(timezone.utc).date()
    start_d = end_d - timedelta(days=lookback_days)

    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True

    schema = settings.mimir_schema
    cur = conn.cursor()
    try:
        # Select liquid US universe: DEFAULT_TICKERS + top dollar-volume stocks
        cur.execute(f"""
            SELECT ticker
            FROM (
                SELECT ticker, AVG(close * volume) AS adv, COUNT(*) AS bars
                FROM {schema}.v_mimir_daily_ohlcv
                WHERE date >= %s AND ticker !~ '(\\.|=|-USD$)' AND close >= 5.0
                GROUP BY ticker
                HAVING COUNT(*) >= 180
                ORDER BY adv DESC NULLS LAST
                LIMIT %s
            ) sub
        """, (start_d, max_tickers))
        db_tickers = [r[0].strip().upper() for r in cur.fetchall() if r[0]]
    finally:
        cur.close()
        if close_conn:
            conn.close()

    # Load via BacktestEngine so PIT SQL & active_mask stay 100% unified
    eng = BacktestEngine(
        start_date=start_d.strftime("%Y-%m-%d"),
        end_date=end_d.strftime("%Y-%m-%d"),
        universe="core",
        markets=["us"],
    )
    eng.load_data()

    # If BacktestEngine core had fewer tickers or we have extra liquid ones, merge cleanly
    if db_tickers and len(eng.dfs.get("close", pd.DataFrame()).columns) < 25:
        eng = BacktestEngine(
            start_date=start_d.strftime("%Y-%m-%d"),
            end_date=end_d.strftime("%Y-%m-%d"),
            universe="all",
            markets=["us"],
        )
        eng.load_data()

    close_df = eng.dfs["close"]
    # Keep top max_tickers by coverage & liquidity
    cov = close_df.notna().sum(axis=0)
    keep_cols = [c for c in cov[cov >= min(120, int(len(close_df) * 0.6))].index]
    if db_tickers:
        prioritized = [t for t in db_tickers if t in keep_cols]
        others = [t for t in keep_cols if t not in prioritized]
        keep_cols = (prioritized + others)[:max_tickers]
    else:
        keep_cols = keep_cols[:max_tickers]
    if "SPY" in close_df.columns and "SPY" not in keep_cols:
        keep_cols.append("SPY")

    for k, v in list(eng.dfs.items()):
        if isinstance(v, pd.DataFrame):
            eng.dfs[k] = v[keep_cols]
    eng.active_mask = eng.active_mask[keep_cols]

    sectors = resolve_ticker_sectors(keep_cols)

    # Inject calibrated_news_alpha & news_noise_penalty from news_event_study cache
    news_cache = _load_news_cache()
    sent_df = eng.dfs["sentiment"].copy()
    cal_df = sent_df.copy()
    noise_df = pd.DataFrame(0.0, index=sent_df.index, columns=sent_df.columns)
    for col in cal_df.columns:
        sec_info = STATIC_TICKER_SECTORS.get(col)
        sec_etf = SUB_CATEGORY_TO_ETF.get(sec_info[0], "SPY") if sec_info else "SPY"
        # Average general & tier-3 multipliers for cross-sectional scaling
        rec_t1 = news_cache.get(f"{sec_etf}|ALL|EARNINGS_GUIDANCE|TIER1_WIRE_FILING", {})
        rec_t3 = news_cache.get(f"{sec_etf}|ALL|PRICE_RECAP_OPINION|TIER3_OPINION_BLOG", {})
        boost = float(rec_t1.get("shrunk_weight", 1.15))
        damp = float(rec_t3.get("shrunk_weight", 0.65))
        cal_df[col] = np.where(sent_df[col] > 0.35, sent_df[col] * boost, sent_df[col] * damp)
        noise_df[col] = np.where(eng.dfs.get("pro_retail_div", noise_df)[col] < -0.25, 1.0, 0.0)

    eng.dfs["calibrated_news_alpha"] = _cs_zscore_df(cal_df)
    eng.dfs["news_noise_penalty"] = _cs_zscore_df(-noise_df)
    eng.dfs["spillover_alpha"] = _cs_zscore_df(eng.dfs.get("sentiment_spillover", sent_df))
    eng.dfs["pre_earnings_impulse"] = _cs_zscore_df(eng.dfs.get("price_sent_gap", sent_df))

    # Load strictly causal snapshot-backed sensor panels (narrative, PM, options, physical)
    try:
        from ..sensors.panels import load_causal_sensor_panels
        sensor_panels = load_causal_sensor_panels(eng.dfs["close"].index, keep_cols)
        for sf_name, sf_df in sensor_panels.items():
            eng.dfs[sf_name] = sf_df.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    except Exception as sp_err:
        logger.debug(f"[ULTIMATRIX_ZOO] Sensor panel load skipped: {sp_err}")

    inject_ultimatrix_features_into_dfs(eng.dfs, eng.active_mask, sectors=sectors)

    dates = eng.dfs["close"].index
    syms = list(eng.dfs["close"].columns)
    close_arr = eng.dfs["close"].ffill().bfill().to_numpy(dtype=np.float64)
    open_arr = eng.dfs["open"].ffill().bfill().to_numpy(dtype=np.float64)
    high_arr = eng.dfs["high"].ffill().bfill().to_numpy(dtype=np.float64)
    low_arr = eng.dfs["low"].ffill().bfill().to_numpy(dtype=np.float64)
    vol_arr = eng.dfs["volume"].fillna(0.0).to_numpy(dtype=np.float64)
    tradable = eng.active_mask.to_numpy(dtype=bool) & (close_arr >= 5.0)
    atr_pct = eng.dfs["atr_pct_raw"].to_numpy(dtype=np.float64)
    bm_ret = eng.dfs["bm_ret_series"].to_numpy(dtype=np.float64)
    mkt_bull20 = (eng.dfs["mkt_bull20"].iloc[:, 0].to_numpy(dtype=np.float64) > 0.5)

    # 5-day forward return for Rank ICIR
    fwd5 = (eng.dfs["close"].shift(-5) / eng.dfs["close"] - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)

    # Sector integer IDs
    uniq_secs = sorted(set(sectors.values()))
    sec_to_id = {s: idx for idx, s in enumerate(uniq_secs)}
    sector_ids = np.array([sec_to_id[sectors.get(s, "GENERAL")] for s in syms], dtype=np.int32)

    all_feature_names = sorted(set(
        sum(ISLAND_FEATURE_POOLS.values(), []) + [
            "sent_velocity", "sent_acceleration", "price_sent_gap",
            "pro_retail_div", "vol_sent_mismatch", "panic_score",
        ]
    ))
    features_np: Dict[str, np.ndarray] = {}
    for fname in all_feature_names:
        if fname in eng.dfs and isinstance(eng.dfs[fname], pd.DataFrame):
            arr = eng.dfs[fname].replace([np.inf, -np.inf], 0.0).fillna(0.0).to_numpy(dtype=np.float64)
            features_np[fname] = np.clip(arr, -4.0, 4.0)

    return {
        "dates": dates,
        "symbols": syms,
        "sectors": sectors,
        "sector_ids": sector_ids,
        "open": open_arr,
        "high": high_arr,
        "low": low_arr,
        "close": close_arr,
        "volume": vol_arr,
        "tradable": tradable,
        "atr_pct": atr_pct,
        "bm_ret": bm_ret,
        "mkt_bull20": mkt_bull20,
        "fwd5_ret": fwd5,
        "features": features_np,
    }


def ast_to_formula_parser(node: Any) -> str:
    """
    Compiles an Ultimatrix AST Node into valid MIMIR FormulaParser syntax
    (`backend/app/analytics/expression_parser.py`).
    """
    op = getattr(node, "op", None)
    children = getattr(node, "children", []) or []
    if not children:
        return str(op)

    if op == "neg":
        return f"(-1 * ({ast_to_formula_parser(children[0])}))"
    if op == "cs_rank":
        return f"(rank({ast_to_formula_parser(children[0])}) * 2 - 1)"
    if op in ("decay_3", "decay_5", "decay_10", "decay_20", "decay_30"):
        w = int(op.split("_")[1])
        return f"ts_decay_linear({ast_to_formula_parser(children[0])}, {w})"
    if op == "group_demean":
        return f"neutralize({ast_to_formula_parser(children[0])})"
    if op == "group_zscore":
        return f"clamp(zscore({ast_to_formula_parser(children[0])}), -4, 4)"

    a = ast_to_formula_parser(children[0])
    b = ast_to_formula_parser(children[1])
    if op == "add":
        return f"clamp(zscore(({a}) + ({b})), -4, 4)"
    if op == "sub":
        return f"clamp(zscore(({a}) - ({b})), -4, 4)"
    if op == "mul":
        return f"clamp(zscore(({a}) * ({b})), -4, 4)"
    if op == "max2":
        return f"max({a}, {b})"
    if op == "min2":
        return f"min({a}, {b})"
    if op == "blend_70_30":
        return f"clamp(zscore(0.7 * ({a}) + 0.3 * ({b})), -4, 4)"
    if op == "blend_80_20":
        return f"clamp(zscore(0.8 * ({a}) + 0.2 * ({b})), -4, 4)"
    if op == "if_bull":
        return f"if_else(mkt_bull20 > 0, {a}, {b})"

    raise ValueError(f"Unsupported AST operator for FormulaParser compilation: {op}")
