import numpy as np
import pandas as pd

from bong_strats.indicators import (
    analyze_regime_with_confidence,
    build_1y_yz_baseline,
    compute_kaufman_efficiency_ratio,
    compute_multi_horizon_comparator,
    compute_yang_zhang_volatility,
)
from backend.app.services.mt5_live_engine import _check_regime_routing_gate


def _make_ohlcv(close_arr: np.ndarray, spread_pct: float = 0.002, gap_arr=None, freq: str = "1h") -> pd.DataFrame:
    n = len(close_arr)
    idx = pd.date_range("2025-01-01", periods=n, freq=freq, tz="UTC")
    close = np.asarray(close_arr, dtype=float)
    prev_c = np.concatenate([[close[0]], close[:-1]])
    if gap_arr is None:
        open_p = prev_c
    else:
        open_p = prev_c * (1.0 + np.asarray(gap_arr, dtype=float))
    high = np.maximum(open_p, close) * (1.0 + spread_pct)
    low = np.minimum(open_p, close) * (1.0 - spread_pct)
    vol = np.full(n, 1000.0)
    return pd.DataFrame(
        {"open": open_p, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )


def test_yang_zhang_scale_invariance_and_gap_sensitivity():
    rng = np.random.default_rng(42)
    rets = rng.normal(0.0, 0.003, 200)
    base_close = 100.0 * np.exp(np.cumsum(rets))

    df_100 = _make_ohlcv(base_close, spread_pct=0.002)
    df_10k = _make_ohlcv(base_close * 100.0, spread_pct=0.002)

    yz_100 = compute_yang_zhang_volatility(df_100, window=14)
    yz_10k = compute_yang_zhang_volatility(df_10k, window=14)

    assert np.all(np.isfinite(yz_100.values))
    assert np.allclose(yz_100.values, yz_10k.values, rtol=1e-6, atol=1e-9)

    # Adding overnight gaps must increase Yang-Zhang volatility
    gaps = np.where(np.arange(200) % 5 == 0, 0.015, 0.0)
    df_gappy = _make_ohlcv(base_close, spread_pct=0.002, gap_arr=gaps)
    yz_gappy = compute_yang_zhang_volatility(df_gappy, window=14)
    assert float(yz_gappy.iloc[-1]) > float(yz_100.iloc[-1]) * 1.5


def test_kaufman_efficiency_ratio_separates_trend_from_chop():
    n = 60
    # Pure straight-line rally -> KER should be close to 1.0
    trend = pd.Series(np.linspace(100.0, 160.0, n))
    ker_trend = compute_kaufman_efficiency_ratio(trend, window=10)
    assert float(ker_trend.iloc[-1]) > 0.95

    # Pure alternating whipsaw (+5 / -5) -> KER should be ~0.0
    chop = pd.Series(100.0 + np.where(np.arange(n) % 2 == 0, 5.0, -5.0))
    ker_chop = compute_kaufman_efficiency_ratio(chop, window=10)
    assert float(ker_chop.iloc[-1]) < 0.15


def test_v2_1y_percentile_and_trend_vs_chop_classification():
    rng = np.random.default_rng(7)
    # Build 1-year H1 baseline (~2000 bars of calm normal vol)
    hist_rets = rng.normal(0.0, 0.002, 2000)
    hist_close = 2500.0 * np.exp(np.cumsum(hist_rets))
    hist_df = _make_ohlcv(hist_close, spread_pct=0.0015)
    baseline = build_1y_yz_baseline(hist_df)
    assert baseline["bars"] > 1500

    # Case 1: High-vol clean 1-way crash -> EXTREME + TREND_CASCADE
    calm_prefix = 2500.0 + rng.normal(0.0, 1.0, 100)
    crash_tail = 2500.0 - np.linspace(0.0, 260.0, 20)
    df_cascade = _make_ohlcv(np.concatenate([calm_prefix, crash_tail]), spread_pct=0.008)
    # Give calm prefix narrow spread, shock tail wide spread
    df_cascade.iloc[:100, df_cascade.columns.get_loc("high")] = df_cascade["close"].iloc[:100] * 1.001
    df_cascade.iloc[:100, df_cascade.columns.get_loc("low")] = df_cascade["close"].iloc[:100] * 0.999

    res_cascade = analyze_regime_with_confidence(df_cascade, symbol="XAUUSD", timeframe="H1", vol_baseline=baseline)
    cur_c = res_cascade["current_bar"]
    assert res_cascade["status"] == "OK"
    assert res_cascade["model_version"] == "V2_YANG_ZHANG_1Y_PCT_KER"
    assert cur_c["vol_pct_1y"] >= 90.0
    assert cur_c["vol_regime"] == "EXTREME"
    assert cur_c["ker"] >= 0.45
    assert cur_c["market_state"] == "TREND_CASCADE"

    # Case 2: High-vol violent 2-way whipsaw -> EXTREME + HIGH_VOL_CHOP
    whipsaw_tail = 2500.0 + np.where(np.arange(20) % 2 == 0, 45.0, -45.0)
    df_chop = _make_ohlcv(np.concatenate([calm_prefix, whipsaw_tail]), spread_pct=0.012)
    df_chop.iloc[:100, df_chop.columns.get_loc("high")] = df_chop["close"].iloc[:100] * 1.001
    df_chop.iloc[:100, df_chop.columns.get_loc("low")] = df_chop["close"].iloc[:100] * 0.999

    res_chop = analyze_regime_with_confidence(df_chop, symbol="XAUUSD", timeframe="H1", vol_baseline=baseline)
    cur_ch = res_chop["current_bar"]
    assert cur_ch["vol_pct_1y"] >= 90.0
    assert cur_ch["vol_regime"] == "EXTREME"
    assert cur_ch["ker"] < 0.25
    assert cur_ch["market_state"] == "HIGH_VOL_CHOP"
    assert "HIGH_VOL_CHOP" in cur_ch["routing_hint"]


def test_live_routing_gate_blocks_trend_chasing_in_high_vol_chop():
    cfg = {"enable_regime_routing": True}
    chop_state = {
        "regime_mode": "HIGH_VOL_CHOP",
        "vol_regime_1h_1d": "EXTREME",
        "vol_pct_1y": 95.0,
        "ker": 0.14,
        "news_score": 0.1,
        "vix_regime": "NEUTRAL",
        "is_us_equity": False,
    }
    # Trend-following bot must be blocked in HIGH_VOL_CHOP
    reason_trend = _check_regime_routing_gate("gold_news_sentiment", "OPEN_LONG", chop_state, cfg)
    assert reason_trend is not None and "HIGH_VOL_CHOP" in reason_trend

    # Mean-reversion bot is also paused in extreme chop
    reason_mr = _check_regime_routing_gate("gold_math_scalper", "OPEN_LONG", chop_state, cfg)
    assert reason_mr is not None and "HIGH_VOL_CHOP" in reason_mr

    # In clean NEWS_SHOCK, trend-following is allowed while mean-reversion is paused
    shock_state = dict(chop_state, regime_mode="NEWS_SHOCK", ker=0.72)
    assert _check_regime_routing_gate("gold_news_sentiment", "OPEN_LONG", shock_state, cfg) is None
    assert _check_regime_routing_gate("gold_math_scalper", "OPEN_LONG", shock_state, cfg) is not None


def test_backwards_compatible_columns_present():
    rng = np.random.default_rng(99)
    close = 2000.0 + np.cumsum(rng.normal(0.0, 3.0, 120))
    df = _make_ohlcv(close)
    mh = compute_multi_horizon_comparator(df)

    expected_cols = {
        "vol_regime_1h_1d",
        "vol_ratio_1h_4h",
        "vol_ratio_4h_1d",
        "vol_ratio_1h_1d",
        "atr_ratio_1h_1d",
        "yz_vol_1h",
        "yz_vol_1d",
        "yz_vol_ann_pct",
        "vol_pct_1y",
        "ker",
        "ker_state",
        "market_state",
        "horizon_score",
        "poll_status",
        "allow_long",
        "allow_short",
        "bear_cascade",
        "bull_cascade",
    }
    assert expected_cols.issubset(set(mh.columns))
