from datetime import datetime, timezone
import numpy as np
import pandas as pd

from bong_strats.strategies.mean_reversion.ou_mean_reversion import OUMeanReversionStrategy
from backend.app.analytics.user_strategies.registry import reload_registries, USER_STRATEGY_REGISTRY
from backend.app.analytics.financial_skills import evaluate_fundamental_quality
from backend.app.services.mt5_live_engine import (
    STRATEGY_MAGIC_MAP,
    _live_config,
    _is_symbol_allowed_for_mode,
    _check_news_session_gate,
    _check_regime_routing_gate,
    _check_sector_rotation_gate,
    _check_fundamental_quality_gate,
    _compute_vol_targeted_lot_size,
    _is_within_fresh_bar_window,
    _compute_swing_anchored_sl_pct,
    _dispatch_mt5_order_locked,
)
from backend.app.services.sector_rotation_service import classify_ticker_sector_fast


def _make_ohlcv(prices, vol=1000.0):
    n = len(prices)
    idx = pd.date_range("2026-10-01", periods=n, freq="h", tz="UTC")
    close = np.array(prices, dtype=float)
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    high = np.maximum(open_p, close) * 1.002
    low = np.minimum(open_p, close) * 0.998
    return pd.DataFrame(
        {"open": open_p, "high": high, "low": low, "close": close, "volume": np.full(n, vol)},
        index=idx,
    )


def test_streamlined_strategy_lineup_and_archived_exclusion():
    expected = {
        "war_rig",
        "ou_mean_reversion",
    }
    assert set(STRATEGY_MAGIC_MAP.keys()) == expected
    assert set(_live_config["strategy_slots"].keys()) == expected
    assert _live_config["strategy_slots"]["war_rig"]["enabled"] is True
    assert _live_config["strategy_slots"]["war_rig"]["market_mode"] == "US_STOCKS"
    assert _live_config["strategy_slots"]["war_rig"]["min_conviction"] >= 0.78
    assert _live_config["max_total_open_positions"] == 8
    assert _live_config["starter_risk_usd"] >= 50.0
    assert _live_config["cooldown_minutes"] >= 30.0
    assert _live_config["max_holding_minutes"] >= 120.0

    # Ensure retired & archived inferior strategies are excluded from live registry
    reload_registries(force=True)
    for retired in (
        "gold_bb_scalper",
        "gold_math_scalper",
        "gold_news_sentiment",
        "bollinger_squeeze",
        "bollinger_bands",
        "ema_trend_cross",
        "order_flow_scalper",
        "bong_scalper",
        "dual_hedge",
        "news_sentiment_momentum",
        "rsi_trend_news",
        "volume_exhaustion_reversal",
        "climax_m5_snapback",
    ):
        assert retired not in USER_STRATEGY_REGISTRY


def test_zero_forex_strict_asset_class_filter():
    # Forex & Crypto MUST be rejected across ALL modes
    for fx_or_crypto in ("EURUSD", "USDJPY", "USDCHF", "USDCAD", "USDTHB", "GBPUSD", "AUDUSD", "BTC", "ETH", "BTCUSD"):
        assert _is_symbol_allowed_for_mode(fx_or_crypto, "GOLD") is False
        assert _is_symbol_allowed_for_mode(fx_or_crypto, "US_STOCKS") is False
        assert _is_symbol_allowed_for_mode(fx_or_crypto, "BOTH") is False

    # Gold allowed ONLY in GOLD and BOTH
    assert _is_symbol_allowed_for_mode("XAUUSD", "GOLD") is True
    assert _is_symbol_allowed_for_mode("XAUUSD", "BOTH") is True
    assert _is_symbol_allowed_for_mode("XAUUSD", "US_STOCKS") is False

    # US Stocks allowed ONLY in US_STOCKS and BOTH
    for stk in ("AAPL", "NVDA", "SPY", "PG", "COST", "LLY", "XLP"):
        assert _is_symbol_allowed_for_mode(stk, "US_STOCKS") is True
        assert _is_symbol_allowed_for_mode(stk, "BOTH") is True
        assert _is_symbol_allowed_for_mode(stk, "GOLD") is False


def test_news_aware_directional_session_filter():
    cfg = {"enable_news_session_filter": True}
    # 1. Peak Gold London hour (10:00 UTC): allowed even without news
    london_dt = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    assert _check_news_session_gate("ou_mean_reversion", "XAUUSD", "OPEN_LONG", {"news_score": 0.0, "recent_6h_articles": 0}, cfg, now_utc=london_dt) is None

    # 2. Off-peak Gold Asia hour (03:00 UTC) with NO news -> BLOCKED
    asia_dt = datetime(2026, 12, 1, 3, 0, tzinfo=timezone.utc)
    assert _check_news_session_gate("ou_mean_reversion", "XAUUSD", "OPEN_LONG", {"news_score": 0.05, "recent_6h_articles": 0}, cfg, now_utc=asia_dt) is not None

    # 3. Off-peak Gold Asia hour (03:00 UTC) with BULLISH news -> ALLOWS LONG, BLOCKS SHORT
    bull_news = {"news_score": 0.55, "recent_6h_articles": 2}
    assert _check_news_session_gate("news_sentiment_momentum", "XAUUSD", "OPEN_LONG", bull_news, cfg, now_utc=asia_dt) is None
    assert _check_news_session_gate("news_sentiment_momentum", "XAUUSD", "OPEN_SHORT", bull_news, cfg, now_utc=asia_dt) is not None

    # 4. Off-peak Gold NY Late (21:00 UTC) with BEARISH news -> ALLOWS SHORT, BLOCKS LONG
    ny_late_dt = datetime(2026, 12, 1, 21, 0, tzinfo=timezone.utc)
    bear_news = {"news_score": -0.50, "recent_6h_articles": 3}
    assert _check_news_session_gate("ou_mean_reversion", "XAUUSD", "OPEN_SHORT", bear_news, cfg, now_utc=ny_late_dt) is None
    assert _check_news_session_gate("ou_mean_reversion", "XAUUSD", "OPEN_LONG", bear_news, cfg, now_utc=ny_late_dt) is not None

    # 4b. NY late transition (19:00 UTC): ALLOWED under NORMAL/SQUEEZE vol, BLOCKED under HIGH_VOL without news
    ny_trans_dt = datetime(2026, 12, 1, 19, 0, tzinfo=timezone.utc)
    assert _check_news_session_gate("ou_mean_reversion", "XAUUSD", "OPEN_LONG", {"vol_regime_1h_1d": "NORMAL", "news_score": 0.0, "recent_12h_articles": 0}, cfg, now_utc=ny_trans_dt) is None
    assert _check_news_session_gate("ou_mean_reversion", "XAUUSD", "OPEN_LONG", {"vol_regime_1h_1d": "HIGH_VOL", "news_score": 0.0, "recent_12h_articles": 0}, cfg, now_utc=ny_trans_dt) is not None

    # 4c. Thin Asia (03:00 UTC) with 12h news carry (6h=0, 12h=2, score=0.30) -> ALLOWS LONG, BLOCKS SHORT
    carry_news = {"news_score": 0.30, "recent_6h_articles": 0, "recent_12h_articles": 2}
    assert _check_news_session_gate("ou_mean_reversion", "XAUUSD", "OPEN_LONG", carry_news, cfg, now_utc=asia_dt) is None
    assert _check_news_session_gate("ou_mean_reversion", "XAUUSD", "OPEN_SHORT", carry_news, cfg, now_utc=asia_dt) is not None

    # 5. US Stocks: safe cash window 15:30 UTC ALLOWED, late session 20:15 UTC BLOCKED
    us_mid = datetime(2026, 12, 1, 15, 30, tzinfo=timezone.utc)
    us_late = datetime(2026, 12, 1, 20, 15, tzinfo=timezone.utc)
    assert _check_news_session_gate("rsi_trend_news", "NVDA", "OPEN_LONG", {}, cfg, now_utc=us_mid) is None
    assert _check_news_session_gate("rsi_trend_news", "NVDA", "OPEN_LONG", {}, cfg, now_utc=us_late) is not None


def test_defensive_sector_rotation_gate():
    cfg = {"enable_sector_rotation_filter": True}
    assert classify_ticker_sector_fast("NVDA") == "TECHNOLOGY"
    assert classify_ticker_sector_fast("PG") == "CONSUMER_DEFENSIVE"
    assert classify_ticker_sector_fast("LLY") == "HEALTHCARE"

    defensive_rot = {
        "rotation_regime": "ROTATION_TO_DEFENSIVE",
        "avoid_long_sectors": ["TECHNOLOGY", "CONSUMER_CYCLICAL", "COMMUNICATION_SERVICES"],
        "sectors_by_etf": {
            "XLK": {"phase": "DISTRIBUTION", "rs_5d": -2.1},
            "XLP": {"phase": "STEALTH_ACCUMULATION", "rs_5d": 1.8},
            "XLV": {"phase": "MARKUP", "rs_5d": 1.5},
        },
    }
    neutral_news = {"news_score": 0.10}

    # Tech LONG blocked during Defensive Rotation; Defensive LONG allowed; Defensive SHORT blocked
    assert _check_sector_rotation_gate("rsi_trend_news", "NVDA", "OPEN_LONG", defensive_rot, neutral_news, cfg) is not None
    assert _check_sector_rotation_gate("rsi_trend_news", "PG", "OPEN_LONG", defensive_rot, neutral_news, cfg) is None
    assert _check_sector_rotation_gate("rsi_trend_news", "PG", "OPEN_SHORT", defensive_rot, neutral_news, cfg) is not None
    # Gold unaffected by equity sector rotation
    assert _check_sector_rotation_gate("ou_mean_reversion", "XAUUSD", "OPEN_LONG", defensive_rot, neutral_news, cfg) is None


def test_ou_mean_reversion_news_veto():
    # Build steady uptrend then sharp 2-bar dip + bullish bounce candle
    base = list(np.linspace(100.0, 125.0, 210))
    dip_and_turn = [122.0, 118.5, 115.0, 112.0, 110.5, 111.8]
    df = _make_ohlcv(base + dip_and_turn)

    # OU Mean Reversion wider SL & news veto
    ou = OUMeanReversionStrategy()
    assert ou.long_stop_atr_mult >= 1.80
    assert ou.min_hold_bars_for_mean_exit >= 2
    sigs_ou_bear = ou.generate_signals(df, news_score=-0.55)
    assert int(sigs_ou_bear.iloc[-1]) <= 0


def test_calm_range_gold_fade_and_cascade_protection():
    # Oscillating flat range around 3650 (low KER, calm range) followed by a quick dip below EMA200 and bullish bounce
    t = np.arange(220)
    osc = 3650.0 + 3.0 * np.sin(t * 0.55)
    # 2-bar oversold dip below range + clean bullish reversal bounce candle
    prices = list(osc) + [3646.0, 3641.0, 3643.5]
    df = _make_ohlcv(prices)

    ou = OUMeanReversionStrategy(long_zscore_entry=1.65, short_zscore_entry=1.65)

    # In neutral news + CALM_RANGE, OU (live entry) should allow LONG fade even though close < EMA200
    ou_sig_neutral = ou.generate_signals(df, live_entry_only=True, news_score=0.0)
    assert int(ou_sig_neutral.iloc[-1]) == 1

    # Opposing bearish news MUST still veto the CALM_RANGE LONG fade
    assert int(ou.generate_signals(df, live_entry_only=True, news_score=-0.50).iloc[-1]) <= 0

    # Verify intraday (M30/H1) timeframe config in _live_config
    assert _live_config["strategy_slots"]["ou_mean_reversion"]["timeframe"] in ("M30", "H1")
    assert _live_config["strategy_slots"]["ou_mean_reversion"]["stock_timeframe"] == "H1"


def test_two_book_split_fundamental_gate_and_vol_targeted_sizing():
    # 1. Two-Book default slot split: Book 2 (Company Assets: war_rig) vs Book 1 (High-Vol: ou_mean_reversion)
    assert _live_config["strategy_slots"]["war_rig"]["market_mode"] == "US_STOCKS"
    assert _live_config["strategy_slots"]["ou_mean_reversion"]["market_mode"] == "HIGH_VOL"

    # 2. HIGH_VOL mode allows Commodities, Metals, Crypto, Futures & Proxies — NEVER Forex or slow company stocks
    for hv in ("XAUUSD", "XAGUSD", "XPTUSD", "BTCUSD", "ETHUSD", "SOLUSD", "USTEC", "US500", "IBIT", "MSTR", "USO", "UNG", "TQQQ"):
        assert _is_symbol_allowed_for_mode(hv, "HIGH_VOL") is True
    for non_hv in ("EURUSD", "USDJPY", "GBPUSD", "PG", "KO", "JNJ", "AAPL", "MSFT"):
        assert _is_symbol_allowed_for_mode(non_hv, "HIGH_VOL") is False

    # 24/7 Crypto passes session gate even on weekends; Forex remains blocked everywhere
    sunday_dt = datetime(2026, 12, 6, 3, 0, tzinfo=timezone.utc)
    assert _check_news_session_gate("ou_mean_reversion", "BTCUSD", "OPEN_LONG", {}, {"enable_news_session_filter": True}, now_utc=sunday_dt) is None

    # 3. Book 2 Financial-Sheet & Cash-Flow Fundamental Quality Gate
    cash_burner = evaluate_fundamental_quality(
        "ZOMBIE",
        fund_override={
            "free_cash_flow": -500_000_000,
            "fcf_yield": -0.08,
            "operating_margin": -0.15,
            "roe": -0.22,
            "debt_to_equity": 420.0,
            "eps_growth": -0.30,
            "pe_ratio": -12.0,
        },
    )
    assert cash_burner["grade"] == "D"
    assert cash_burner["long_allowed"] is False

    fortress = evaluate_fundamental_quality(
        "QUALITY",
        fund_override={
            "free_cash_flow": 50_000_000_000,
            "fcf_yield": 0.055,
            "operating_margin": 0.32,
            "roe": 0.28,
            "debt_to_equity": 45.0,
            "eps_growth": 0.22,
            "dcf_intrinsic_value": 240.0,
            "current_price": 180.0,
            "pe_ratio": 19.0,
        },
    )
    assert fortress["grade"] == "A"
    assert fortress["long_allowed"] is True
    assert fortress["short_allowed"] is False  # Blocks shorting undervalued Grade A compounder

    cfg_fg = {"enable_fundamental_gate": True}
    blk_long, _ = _check_fundamental_quality_gate("war_rig", "ZOMBIE", "OPEN_LONG", cfg_fg, fund_quality_override=cash_burner)
    assert blk_long is not None
    ok_long, _ = _check_fundamental_quality_gate("war_rig", "QUALITY", "OPEN_LONG", cfg_fg, fund_quality_override=fortress)
    assert ok_long is None
    blk_short, _ = _check_fundamental_quality_gate("news_sentiment_momentum", "QUALITY", "OPEN_SHORT", cfg_fg, fund_quality_override=fortress)
    assert blk_short is not None
    # High-vol assets bypass corporate fundamental gate automatically
    hv_pass, _ = _check_fundamental_quality_gate("news_sentiment_momentum", "XAGUSD", "OPEN_LONG", cfg_fg, fund_quality_override=cash_burner)
    assert hv_pass is None
    # Broad index ETFs bypass single-company balance-sheet checks
    assert evaluate_fundamental_quality("SPY")["is_etf"] is True

    # 4. Volatility-Targeted Position Sizing
    cfg_vol = {"enable_vol_targeted_sizing": True, "risk_per_trade_usd": 15.0, "max_lot_per_trade": 0.05}
    # High contract-value Silver (5000 oz, $50 price, 2% SL = $1 move = $5000/lot -> floored safely to min 0.01)
    silver_lot = _compute_vol_targeted_lot_size(
        "XAGUSD", 50.0, 2.0, 0.01, cfg_vol,
        sym_info_override={"trade_contract_size": 5000.0, "volume_min": 0.01, "volume_max": 10.0, "volume_step": 0.01},
    )
    assert silver_lot == 0.01

    # Smaller contract-value ETF proxy (100 shares, $50 price, 1% SL = $0.50 -> $50/lot; $15 risk -> 0.30 capped at max_lot 0.05)
    etf_lot = _compute_vol_targeted_lot_size(
        "IBIT", 50.0, 1.0, 0.01, cfg_vol,
        sym_info_override={"trade_contract_size": 100.0, "volume_min": 0.01, "volume_max": 10.0, "volume_step": 0.01},
    )
    assert etf_lot == 0.05

    # Exact mid-range CFD sizing ($15 risk / ($0.50 * 1000 = $500/lot) = 0.03 lots)
    mid_lot = _compute_vol_targeted_lot_size(
        "USO", 50.0, 1.0, 0.01, cfg_vol,
        sym_info_override={"trade_contract_size": 1000.0, "volume_min": 0.01, "volume_max": 10.0, "volume_step": 0.01},
    )
    assert mid_lot == 0.03

    # Share-denominated Nasdaq proxy (1.0 lot = 1 share, $50 price, 3% SL = $1.50/sh -> $15 risk = 10 shares)
    share_lot = _compute_vol_targeted_lot_size(
        "MSTR", 50.0, 3.0, 1.0, cfg_vol,
        sym_info_override={"trade_contract_size": 1.0, "volume_min": 1.0, "volume_max": 1000.0, "volume_step": 1.0},
    )
    assert share_lot == 10.0


def test_book2_portfolio_optimizer_methods_and_quality_exclusion():
    from backend.app.analytics.portfolio_optimizer import optimize_equity_portfolio

    rng = np.random.default_rng(123)
    dates = pd.date_range("2025-11-01", periods=180, freq="B")
    # Build 4 assets with distinct volatilities: LOW_VOL, MED_VOL, HIGH_VOL, and ZOMBIE (cash-burner)
    p_low = 100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.007, len(dates))))
    p_med = 150.0 * np.exp(np.cumsum(rng.normal(0.0006, 0.014, len(dates))))
    p_hi = 200.0 * np.exp(np.cumsum(rng.normal(0.0008, 0.028, len(dates))))
    p_zomb = 50.0 * np.exp(np.cumsum(rng.normal(-0.0005, 0.032, len(dates))))
    prices = pd.DataFrame({"LOW_VOL": p_low, "MED_VOL": p_med, "HIGH_VOL": p_hi, "ZOMBIE": p_zomb}, index=dates)

    funds = {
        "LOW_VOL": {"grade": "A", "quality_score": 88.0, "long_allowed": True, "valuation_status": "FAIR"},
        "MED_VOL": {"grade": "A", "quality_score": 82.0, "long_allowed": True, "valuation_status": "UNDERVALUED"},
        "HIGH_VOL": {"grade": "B", "quality_score": 66.0, "long_allowed": True, "valuation_status": "FAIR"},
        "ZOMBIE": {"grade": "D", "quality_score": 25.0, "long_allowed": False, "flags": ["NEGATIVE_FCF", "NEG_OP_MARGIN"]},
    }
    sents = {"LOW_VOL": 0.2, "MED_VOL": 0.4, "HIGH_VOL": -0.1, "ZOMBIE": -0.5}

    # 1. Fundamental-Tilted Risk Parity must exclude ZOMBIE, sum to 100%, and give LOW_VOL higher weight than HIGH_VOL
    res_rp = optimize_equity_portfolio(
        tickers=["LOW_VOL", "MED_VOL", "HIGH_VOL", "ZOMBIE"],
        method="fundamental_tilted_rp",
        total_budget_usd=10000.0,
        current_holdings_usd={"LOW_VOL": 5000.0, "MED_VOL": 2000.0},
        max_weight=0.55,
        price_df_override=prices,
        fundamentals_override=funds,
        sentiment_override=sents,
    )
    assert len(res_rp["excluded_low_quality"]) == 1
    assert res_rp["excluded_low_quality"][0]["ticker"] == "ZOMBIE"
    alloc_map = {a["ticker"]: a for a in res_rp["allocations"]}
    assert set(alloc_map.keys()) == {"LOW_VOL", "MED_VOL", "HIGH_VOL"}
    assert abs(sum(a["target_weight_pct"] for a in res_rp["allocations"]) - 100.0) < 0.1
    assert alloc_map["LOW_VOL"]["target_weight_pct"] > alloc_map["HIGH_VOL"]["target_weight_pct"]
    assert res_rp["portfolio_metrics"]["diversification_ratio"] > 1.0

    # 2. Pure Equal Risk Contribution (risk_parity) must closely equalize risk contributions
    res_erc = optimize_equity_portfolio(
        tickers=["LOW_VOL", "MED_VOL", "HIGH_VOL"],
        method="risk_parity",
        total_budget_usd=10000.0,
        max_weight=0.70,
        price_df_override=prices,
        fundamentals_override=funds,
        sentiment_override=sents,
    )
    rcs = [a["risk_contribution_pct"] for a in res_erc["allocations"]]
    assert max(rcs) - min(rcs) < 5.0

    # 3. Max Sharpe & Min Variance must both solve cleanly and sum to 100%
    for m in ("max_sharpe", "min_variance"):
        r_m = optimize_equity_portfolio(
            tickers=["LOW_VOL", "MED_VOL", "HIGH_VOL"],
            method=m,
            total_budget_usd=10000.0,
            max_weight=0.60,
            price_df_override=prices,
            fundamentals_override=funds,
            sentiment_override=sents,
        )
        assert abs(sum(a["target_weight_pct"] for a in r_m["allocations"]) - 100.0) < 0.1


def test_fresh_bar_window_swing_sl_breathing_trail_and_zombie_guard():
    # 1. Breathing-room trailing stop defaults (no more +$5 winner strangling)
    assert _live_config["profit_lock_ratio"] == 0.50
    assert _live_config["profit_lock_trigger_atr"] == 1.50
    assert _live_config["breakeven_trigger_atr"] == 1.10
    assert _live_config["profit_lock_min_usd"] >= 8.0

    # 2. Fresh-Bar Entry Window prevents mid-candle (:14) and late chase (:37) entries
    bar_open = 1796398200  # e.g. 13:30:00 UTC
    df_bar = pd.DataFrame({"time": [bar_open - 1800, bar_open], "close": [3650.0, 3654.0]})
    cfg_fb = {"enable_fresh_bar_window": True, "fresh_bar_window_sec": 180.0}

    # 60s after M30 open (:31) -> ALLOWED
    ok_fresh, age_fresh = _is_within_fresh_bar_window(df_bar, "M30", "ou_mean_reversion", cfg_fb, broker_now_epoch=bar_open + 60)
    assert ok_fresh is True and age_fresh == 60.0

    # 420s after M30 open (:37 late chase like RT_1204_1837) -> BLOCKED
    ok_late, age_late = _is_within_fresh_bar_window(df_bar, "M30", "rsi_trend_news", cfg_fb, broker_now_epoch=bar_open + 420)
    assert ok_late is False and age_late == 420.0

    # 840s after M30 open (:14 mid-candle like OU_1204_2014) -> BLOCKED
    ok_mid, _ = _is_within_fresh_bar_window(df_bar, "M30", "ou_mean_reversion", cfg_fb, broker_now_epoch=bar_open + 840)
    assert ok_mid is False

    # M5 Snapback uses tighter 90s window
    assert _is_within_fresh_bar_window(df_bar, "M5", "climax_m5_snapback", cfg_fb, broker_now_epoch=bar_open + 45)[0] is True
    assert _is_within_fresh_bar_window(df_bar, "M5", "climax_m5_snapback", cfg_fb, broker_now_epoch=bar_open + 120)[0] is False

    # D1 swing strategies bypass the intraday fresh-bar window
    assert _is_within_fresh_bar_window(df_bar, "D1", "war_rig", cfg_fb, broker_now_epoch=bar_open + 7200)[0] is True

    # 3. Swing-Anchored SL Floor pushes SL past recent 3-bar swing low + 0.35*ATR (bounded at 2.3x ATR)
    df_sw = pd.DataFrame({
        "high": [3660.0, 3658.0, 3655.0, 3656.0, 3657.0],
        "low": [3648.0, 3636.0, 3638.0, 3642.0, 3650.0],
        "close": [3655.0, 3640.0, 3645.0, 3652.0, 3654.0],
    })
    # Base 1.8x ATR (=18.0) vs swing low 3636.0 (dist=18.0 + 3.5 = 21.5 -> within 2.3x ATR = 23.0)
    sl_pct = _compute_swing_anchored_sl_pct(df_sw, "OPEN_LONG", current_price=3654.0, atr_val=10.0, sl_mult=1.8, max_sl_mult=2.3)
    sl_dist = 3654.0 * (sl_pct / 100.0)
    assert 21.0 <= sl_dist <= 22.0  # Anchored beyond 3636.0 swing low!

    # 4. Superseded worker generation is strictly blocked from dispatching duplicate orders
    res_dup = _dispatch_mt5_order_locked(
        resolved_symbol="XAUUSD", action="OPEN_LONG", volume=0.01, sl_pct=0.5, tp_pct=1.0,
        magic=202613, comment="TEST", max_positions=1, run_gen=-999,
    )
    assert res_dup["success"] is False and res_dup.get("duplicate_blocked") is True


def test_dynamic_risk_multiplier_ou_and_war_rig():
    from backend.app.services.mt5_live_engine import (
        _compute_dynamic_risk_multiplier,
        _compute_vol_targeted_lot_size,
    )

    cfg = {"enable_dynamic_sizing": True, "enable_vol_targeted_sizing": True, "risk_per_trade_usd": 15.0, "max_lot_per_trade": 0.05}

    # 1. OU Mean Reversion: calm range + aligned news scales UP; high vol + trend + opposing news scales DOWN
    ou_calm = {"vol_pct_1y": 40.0, "ker": 0.18, "regime_mode": "NEUTRAL", "vix_regime": "NEUTRAL", "news_score": 0.35, "news_shock": False}
    m_ou_calm, _ = _compute_dynamic_risk_multiplier("ou_mean_reversion", "OPEN_LONG", ou_calm, cfg=cfg)
    assert 1.15 <= m_ou_calm <= 1.25

    ou_stress = {"vol_pct_1y": 82.0, "ker": 0.52, "regime_mode": "BEAR", "vix_regime": "ELEVATED", "news_score": -0.22, "news_shock": False}
    m_ou_stress, _ = _compute_dynamic_risk_multiplier("ou_mean_reversion", "OPEN_LONG", ou_stress, cfg=cfg)
    assert m_ou_stress <= 0.35

    # 2. War Rig: high conviction + clean trend + aligned news scales UP; borderline conviction + fear VIX + chop scales DOWN
    wr_bull = {"vol_pct_1y": 45.0, "ker": 0.48, "regime_mode": "BULL", "vix_regime": "CALM", "news_score": 0.45, "news_shock": False}
    m_wr_bull, _ = _compute_dynamic_risk_multiplier("war_rig", "OPEN_LONG", wr_bull, conviction=0.92, cfg=cfg)
    assert m_wr_bull >= 1.30

    wr_stress = {"vol_pct_1y": 84.0, "ker": 0.15, "regime_mode": "HIGH_VOL_CHOP", "vix_regime": "FEAR_SURGE", "news_score": -0.20, "news_shock": False}
    m_wr_stress, _ = _compute_dynamic_risk_multiplier("war_rig", "OPEN_LONG", wr_stress, conviction=0.79, cfg=cfg)
    assert m_wr_stress <= 0.45

    # 3. Other strategies and disabled toggle stay at 1.0
    assert _compute_dynamic_risk_multiplier("stat_arb_kalman", "OPEN_LONG", ou_stress, cfg=cfg)[0] == 1.0
    assert _compute_dynamic_risk_multiplier("ou_mean_reversion", "OPEN_LONG", ou_stress, cfg={"enable_dynamic_sizing": False})[0] == 1.0

    # 4. Lot sizing scales shares cleanly and skips CFD trade when scaled risk falls below half of vol_min
    share_up = _compute_vol_targeted_lot_size(
        "MSTR", 50.0, 3.0, 1.0, cfg,
        sym_info_override={"trade_contract_size": 1.0, "volume_min": 1.0, "volume_max": 1000.0, "volume_step": 1.0},
        risk_multiplier=1.30,
        allow_skip_below_min=True,
    )
    assert share_up == 13.0  # $15 * 1.30 = $19.50 / $1.50 = 13 shares

    share_down = _compute_vol_targeted_lot_size(
        "MSTR", 50.0, 3.0, 1.0, cfg,
        sym_info_override={"trade_contract_size": 1.0, "volume_min": 1.0, "volume_max": 1000.0, "volume_step": 1.0},
        risk_multiplier=0.40,
        allow_skip_below_min=True,
    )
    assert share_down == 4.0  # $15 * 0.40 = $6.00 / $1.50 = 4 shares

    cfd_skip = _compute_vol_targeted_lot_size(
        "XAGUSD", 50.0, 2.0, 0.01, cfg,
        sym_info_override={"trade_contract_size": 5000.0, "volume_min": 0.01, "volume_max": 10.0, "volume_step": 0.01},
        risk_multiplier=0.40,
        allow_skip_below_min=True,
    )
    assert cfd_skip == 0.0  # $6 risk / $5000 per lot = 0.0012 < 0.005 (half of 0.01 min lot) -> skipped safely

