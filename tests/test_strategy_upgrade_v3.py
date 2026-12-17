from datetime import datetime, timezone
import numpy as np
import pandas as pd

from bong_strats.strategies.sentiment.news_sentiment_momentum import NewsSentimentMomentumStrategy
from bong_strats.strategies.mean_reversion.ou_mean_reversion import OUMeanReversionStrategy
from bong_strats.strategies.mean_reversion.rsi_trend_news import RSITrendNewsStrategy
from bong_strats.strategies.momentum.volume_exhaustion import VolumeExhaustionReversalStrategy
from bong_strats.strategies.mean_reversion.climax_m5_snapback import ClimaxM5SnapbackStrategy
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


def test_clean_5_strategy_lineup_and_config():
    expected = {
        "war_rig",
        "news_sentiment_momentum",
        "ou_mean_reversion",
        "rsi_trend_news",
        "volume_exhaustion_reversal",
        "climax_m5_snapback",
    }
    assert set(STRATEGY_MAGIC_MAP.keys()) == expected
    assert set(_live_config["strategy_slots"].keys()) == expected
    assert _live_config["strategy_slots"]["war_rig"]["enabled"] is True
    assert _live_config["strategy_slots"]["war_rig"]["market_mode"] == "US_STOCKS"
    assert _live_config["max_total_open_positions"] == 8
    assert _live_config["starter_risk_usd"] >= 50.0
    assert _live_config["cooldown_minutes"] >= 30.0
    assert _live_config["max_holding_minutes"] >= 120.0

    # Ensure retired redundant strategies are gone from live registry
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


def test_rsi_trend_news_and_ou_news_veto():
    # Build steady uptrend then sharp 2-bar dip + bullish bounce candle
    base = list(np.linspace(100.0, 125.0, 210))
    dip_and_turn = [122.0, 118.5, 115.0, 112.0, 110.5, 111.8]
    df = _make_ohlcv(base + dip_and_turn)

    rt = RSITrendNewsStrategy()
    # Bearish news vetoes LONG even on oversold bounce
    sigs_bear_news = rt.generate_signals(df, news_score=-0.50, sector_phase="CONSOLIDATION")
    assert int(sigs_bear_news.iloc[-1]) <= 0
    # Distributing sector vetoes LONG
    sigs_dist_sec = rt.generate_signals(df, news_score=0.20, sector_phase="DISTRIBUTION")
    assert int(sigs_dist_sec.iloc[-1]) <= 0

    # OU Mean Reversion wider SL & news veto
    ou = OUMeanReversionStrategy()
    assert ou.long_stop_atr_mult >= 1.80
    assert ou.min_hold_bars_for_mean_exit >= 2
    sigs_ou_bear = ou.generate_signals(df, news_score=-0.55)
    assert int(sigs_ou_bear.iloc[-1]) <= 0

    # News Sentiment Momentum runs cleanly
    ns = NewsSentimentMomentumStrategy()
    df_sent = df.copy()
    df_sent["sentiment_score"] = 0.65
    res_ns = ns.evaluate_live_sentiment(df_sent)
    assert res_ns["source"] == "DB_DEEPSEEK"
    assert res_ns["accum_sent"] > 0.35

    # Volume Exhaustion runs cleanly
    ve = VolumeExhaustionReversalStrategy()
    sigs_ve = ve.generate_signals(df)
    assert len(sigs_ve) == len(df)


def test_calm_range_gold_fade_and_cascade_protection():
    # Oscillating flat range around 3650 (low KER, calm range) followed by a quick dip below EMA200 and bullish bounce
    t = np.arange(220)
    osc = 3650.0 + 3.0 * np.sin(t * 0.55)
    # 2-bar oversold dip below range + clean bullish reversal bounce candle
    prices = list(osc) + [3646.0, 3641.0, 3643.5]
    df = _make_ohlcv(prices)

    ou = OUMeanReversionStrategy(long_zscore_entry=1.65, short_zscore_entry=1.65)
    rt = RSITrendNewsStrategy()

    # In neutral news + CALM_RANGE, OU (live entry) and RSI should allow LONG fade even though close < EMA200
    ou_sig_neutral = ou.generate_signals(df, live_entry_only=True, news_score=0.0)
    rt_sig_neutral = rt.generate_signals(df, news_score=0.0, sector_phase="CONSOLIDATION")
    assert int(ou_sig_neutral.iloc[-1]) == 1
    assert int(rt_sig_neutral.iloc[-1]) == 1

    # Opposing bearish news MUST still veto the CALM_RANGE LONG fade
    assert int(ou.generate_signals(df, live_entry_only=True, news_score=-0.50).iloc[-1]) <= 0
    assert int(rt.generate_signals(df, news_score=-0.50, sector_phase="CONSOLIDATION").iloc[-1]) <= 0

    # Verify intraday (M30/H1) timeframe config in _live_config
    assert _live_config["strategy_slots"]["ou_mean_reversion"]["timeframe"] in ("M30", "H1")
    assert _live_config["strategy_slots"]["ou_mean_reversion"]["stock_timeframe"] == "H1"
    assert _live_config["strategy_slots"]["rsi_trend_news"]["timeframe"] in ("M30", "H1")
    assert _live_config["strategy_slots"]["rsi_trend_news"]["stock_timeframe"] == "H1"


def test_gold_news_sentiment_disabled_and_volume_ou_climax_enabled():
    # Gold news sentiment trading must be paused (US_STOCKS only)
    ns_slot = _live_config["strategy_slots"]["news_sentiment_momentum"]
    assert ns_slot["market_mode"] == "US_STOCKS"
    assert "XAUUSD" not in ns_slot["symbols"]

    # Volume Exhaustion + OU Climax must be routed to HIGH_VOL Book 1 on H1
    ve_slot = _live_config["strategy_slots"]["volume_exhaustion_reversal"]
    assert ve_slot["market_mode"] == "HIGH_VOL"
    assert ve_slot["timeframe"] == "H1"
    assert "XAUUSD" in ve_slot["symbols"]
    assert "XAGUSD" in ve_slot["symbols"]

    # Build calm mean-reverting Gold H1 history (oscillating around 3650)
    t = np.arange(80)
    base_c = 3650.0 + 4.0 * np.sin(t * 0.55)
    df = _make_ohlcv(base_c, vol=1000.0)
    df["open"] = np.roll(base_c, 1)
    df.iloc[0, df.columns.get_loc("open")] = base_c[0]
    df["high"] = np.maximum(df["open"], df["close"]) + 2.5
    df["low"] = np.minimum(df["open"], df["close"]) - 2.5

    # Case 1: 1-bar giant upside volume climax pin-bar with >=35% upper rejection wick -> SHORT (-1)
    df_wick_short = df.copy()
    last_idx = df_wick_short.index[-1]
    prev_c = float(df_wick_short["close"].iloc[-2])
    df_wick_short.loc[last_idx, "open"] = prev_c + 12.0
    df_wick_short.loc[last_idx, "high"] = prev_c + 30.0
    df_wick_short.loc[last_idx, "low"] = prev_c + 6.0
    df_wick_short.loc[last_idx, "close"] = prev_c + 10.0
    df_wick_short.loc[last_idx, "volume"] = 2500.0

    ve = VolumeExhaustionReversalStrategy()
    res_short = ve.evaluate_live_entry(df_wick_short, news_score=0.0)
    assert res_short["signal"] == -1
    assert res_short["setup_type"] == "WICK_CLIMAX_SHORT"
    assert res_short["surge_mult"] >= 2.0
    assert res_short["ou_extreme_z"] >= 1.75

    # Strong bullish news veto must block the SHORT fade
    res_short_veto = ve.evaluate_live_entry(df_wick_short, news_score=0.60)
    assert res_short_veto["signal"] == 0

    # Case 2: 2-bar downside volume flush + exhaustion reversal (non-cascade) -> LONG (+1)
    df_2bar_long = df.copy()
    i_climax = df_2bar_long.index[-2]
    i_confirm = df_2bar_long.index[-1]
    # Climax red bar from slightly above mean to -2.2 sigma below mean
    df_2bar_long.loc[i_climax, "open"] = 3652.0
    df_2bar_long.loc[i_climax, "high"] = 3653.0
    df_2bar_long.loc[i_climax, "low"] = 3641.0
    df_2bar_long.loc[i_climax, "close"] = 3642.5
    df_2bar_long.loc[i_climax, "volume"] = 2600.0
    # Confirmation bar fails to make a lower low and closes bullish while still below OU mean
    df_2bar_long.loc[i_confirm, "open"] = 3642.5
    df_2bar_long.loc[i_confirm, "low"] = 3642.0
    df_2bar_long.loc[i_confirm, "high"] = 3648.5
    df_2bar_long.loc[i_confirm, "close"] = 3647.5
    df_2bar_long.loc[i_confirm, "volume"] = 1300.0

    res_long = ve.evaluate_live_entry(df_2bar_long, news_score=0.0)
    assert res_long["signal"] == 1
    assert res_long["setup_type"] == "2BAR_EXHAUSTION_LONG"
    assert res_long["ou_extreme_z"] <= -1.75

    # Case 3: Normal volume bar (no volume surge) must NOT fire
    df_low_vol = df_wick_short.copy()
    df_low_vol.loc[last_idx, "volume"] = 900.0
    assert ve.evaluate_live_entry(df_low_vol, news_score=0.0)["signal"] == 0

    # Case 4: Extreme multi-horizon bear cascade must be blocked even on volume exhaustion
    df_crash = df_2bar_long.copy()
    df_crash.loc[i_climax, ["open", "high", "low", "close", "volume"]] = [3645.0, 3646.0, 3618.0, 3622.0, 2600.0]
    df_crash.loc[i_confirm, ["open", "low", "high", "close", "volume"]] = [3622.0, 3621.0, 3632.0, 3629.0, 1300.0]
    assert ve.evaluate_live_entry(df_crash, news_score=0.0)["signal"] == 0


def test_two_book_split_fundamental_gate_and_vol_targeted_sizing():
    # 1. Two-Book default slot split: Book 2 (Company Assets) vs Book 1 (High-Vol)
    assert _live_config["strategy_slots"]["war_rig"]["market_mode"] == "US_STOCKS"
    assert _live_config["strategy_slots"]["news_sentiment_momentum"]["market_mode"] == "US_STOCKS"
    assert _live_config["strategy_slots"]["ou_mean_reversion"]["market_mode"] == "HIGH_VOL"
    assert _live_config["strategy_slots"]["rsi_trend_news"]["market_mode"] == "HIGH_VOL"
    assert _live_config["strategy_slots"]["volume_exhaustion_reversal"]["market_mode"] == "HIGH_VOL"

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


def test_climax_m5_snapback_strategy_and_gates():
    reload_registries(force=True)
    assert "climax_m5_snapback" in USER_STRATEGY_REGISTRY
    cs_slot = _live_config["strategy_slots"]["climax_m5_snapback"]
    assert cs_slot["market_mode"] == "HIGH_VOL"
    assert cs_slot["timeframe"] == "M5"
    assert STRATEGY_MAGIC_MAP["climax_m5_snapback"] == 202619

    # Build 60 hours of calm H1 Gold bars + 1 giant green H1 climax bar at 04:00 UTC
    h1_idx = pd.date_range("2026-10-07 00:00", periods=60, freq="1h", tz="UTC")
    base = 3650.0 + 3.0 * np.sin(np.arange(60) * 0.4)
    h1_df = pd.DataFrame({
        "open": np.roll(base, 1),
        "close": base,
        "volume": np.full(60, 4000.0),
    }, index=h1_idx)
    h1_df.iloc[0, 0] = base[0]
    h1_df["high"] = np.maximum(h1_df["open"], h1_df["close"]) + 2.5
    h1_df["low"] = np.minimum(h1_df["open"], h1_df["close"]) - 2.5

    # Last completed H1 bar (index -1) is a giant +32 green volume climax
    climax_ts = h1_idx[-1]
    h1_df.loc[climax_ts, ["open", "high", "low", "close", "volume"]] = [3650.0, 3684.0, 3649.0, 3682.0, 12000.0]

    # Build 25 closed M5 bars ending with the HH:00 rejection bar of the NEXT hour
    next_hr = climax_ts + pd.Timedelta(hours=1)
    m5_idx = pd.date_range(end=next_hr, periods=25, freq="5min", tz="UTC")
    m5_df = pd.DataFrame({
        "open": np.full(25, 3678.0),
        "high": np.full(25, 3683.0),
        "low": np.full(25, 3676.0),
        "close": np.full(25, 3681.0),
        "volume": np.full(25, 900.0),
    }, index=m5_idx)
    # The HH:00 M5 bar pokes up then rejects RED -> triggers SHORT (-1)
    m5_df.loc[next_hr, ["open", "high", "low", "close", "volume"]] = [3682.0, 3684.5, 3678.0, 3679.0, 1100.0]

    strat = ClimaxM5SnapbackStrategy()
    res_s = strat.evaluate_live_entry(m5_df, h1_df=h1_df, news_score=0.0)
    assert res_s["signal"] == -1
    assert res_s["setup_type"] == "H1_CLIMAX_M5_REJECT_SHORT"
    assert res_s["sl_price"] > 3684.0  # Anchored beyond H1 climax high
    assert res_s["tp_price"] < 3679.0  # 25% H1 retracement below entry
    assert res_s["sl_pct"] > 0 and res_s["tp_pct"] > 0

    # If the HH:00 M5 bar closes GREEN (continuation, no rejection), must NOT fire
    m5_cont = m5_df.copy()
    m5_cont.loc[next_hr, ["open", "close"]] = [3682.0, 3685.0]
    assert strat.evaluate_live_entry(m5_cont, h1_df=h1_df, news_score=0.0)["signal"] == 0

    # If the last closed M5 bar is :05 (not :00), must NOT fire
    m5_late = m5_df.copy()
    m5_late.index = m5_late.index + pd.Timedelta(minutes=5)
    assert strat.evaluate_live_entry(m5_late, h1_df=h1_df, news_score=0.0)["signal"] == 0

    # Strong bullish news veto (>= 0.50) blocks SHORT fade
    assert strat.evaluate_live_entry(m5_df, h1_df=h1_df, news_score=0.65)["signal"] == 0

    # Symmetric LONG case: giant red H1 flush + HH:00 GREEN M5 rejection -> LONG (+1)
    h1_long = h1_df.copy()
    h1_long.loc[climax_ts, ["open", "high", "low", "close", "volume"]] = [3650.0, 3651.0, 3616.0, 3618.0, 12000.0]
    m5_long = m5_df.copy()
    m5_long.loc[next_hr, ["open", "high", "low", "close", "volume"]] = [3618.0, 3622.0, 3615.5, 3621.0, 1100.0]
    res_l = strat.evaluate_live_entry(m5_long, h1_df=h1_long, news_score=0.0)
    assert res_l["signal"] == 1
    assert res_l["setup_type"] == "H1_CLIMAX_M5_REJECT_LONG"
    assert res_l["sl_price"] < 3616.0
    assert res_l["tp_price"] > 3621.0

    # Regime gate allows M5 snapback on normal BULL/BEAR but blocks on real DB news_shock
    cfg_r = {"enable_regime_routing": True}
    assert _check_regime_routing_gate("climax_m5_snapback", "OPEN_SHORT", {"regime_mode": "BULL", "news_shock": False}, cfg_r) is None
    assert _check_regime_routing_gate("climax_m5_snapback", "OPEN_SHORT", {"regime_mode": "NEWS_SHOCK", "news_shock": True, "news_score": 0.8}, cfg_r) is not None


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
