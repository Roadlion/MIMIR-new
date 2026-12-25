import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

root_dir = Path(__file__).resolve().parents[1]
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))


def test_war_rig_scan_ranks_by_conviction_and_uses_single_funnel():
    from backend.app.analytics import war_rig_engine

    mock_cur = MagicMock()
    mock_cur.fetchall.return_value = []
    # 1st fetchone: dup check AAPL (None), 2nd fetchone: dup check NVDA (None), 3rd fetchone: INSERT RETURNING id for top winner (101,)
    mock_cur.fetchone.side_effect = [None, None, (101,)]
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cur

    def fake_eval(ticker, conn=None):
        if ticker == "AAPL":
            return {
                "ticker": "AAPL", "signal_type": "BUY", "catalyst_type": "WAR_RIG_CONVERGENCE",
                "trigger_price": 200.0, "target_price": 225.0, "stop_loss": 190.0,
                "conviction_score": 0.79, "raw_conviction_pct": 79.0, "risk_reward_ratio": 2.5,
                "holding_period": "5-14d", "headline": "AAPL", "reason": "r1",
                "investment_thesis": "t1", "cylinder_2_score": 30.0, "cylinder_details": {},
                "feature_snapshot": {"rsi": 55.0}, "ultimatrix_meta_score": 0.0,
            }
        if ticker == "NVDA":
            return {
                "ticker": "NVDA", "signal_type": "BUY", "catalyst_type": "WAR_RIG_CONVERGENCE",
                "trigger_price": 130.0, "target_price": 150.0, "stop_loss": 122.0,
                "conviction_score": 0.95, "raw_conviction_pct": 95.0, "risk_reward_ratio": 2.5,
                "holding_period": "5-14d", "headline": "NVDA", "reason": "r2",
                "investment_thesis": "t2", "cylinder_2_score": 45.0, "cylinder_details": {},
                "feature_snapshot": {"rsi": 58.0}, "ultimatrix_meta_score": 1.5,
            }
        return None

    with patch("backend.app.routers.prices.DEFAULT_TICKERS", ["AAPL", "NVDA"]), \
         patch.object(war_rig_engine.WarRigEngine, "evaluate_war_rig_candidate", side_effect=lambda t, conn=None: fake_eval(t)), \
         patch.object(war_rig_engine, "_discord_alert"), \
         patch("backend.app.services.copilot_allocator.dispatch_copilot_signals"), \
         patch("backend.app.analytics.paper_trader.auto_execute_pending_alerts", return_value={"executed_count": 1, "executed_details": [{"ticker": "NVDA", "success": True}], "message": "ok"}) as mock_auto:

        sigs = war_rig_engine.run_war_rig_scan(conn=mock_conn, top_n=1)
        assert len(sigs) == 1
        assert sigs[0]["ticker"] == "NVDA"
        assert sigs[0]["raw_conviction_pct"] == 95.0
        mock_auto.assert_called_once()


def test_paper_trader_short_entry_unified_sl_tp_and_tiered_spread():
    from backend.app.analytics import paper_trader, mt5_bridge

    mock_cur = MagicMock()
    mock_cur.fetchone.return_value = {"adv": 50_000_000.0, "avg_vol": 1_000_000.0}
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cur

    cfg = {
        "is_enabled": True, "us_stocks_only": True, "ignore_market_hours": True,
        "position_size_type": "RISK_PARITY", "risk_per_trade_pct": 1.0,
        "max_position_equity_pct": 25.0, "max_adv_pct": 5.0, "max_open_positions": 15,
        "max_positions_per_sector": 3, "max_sector_exposure_pct": 30.0, "mt5_magic": 202409,
        "macro_gate_mode": "STRICT",
    }
    captured = {}

    def fake_order(**kwargs):
        captured.update(kwargs)
        return {"success": True, "ticket": 301, "price": 100.0, "volume": 20.0, "message": "ok"}

    # SHORT entry must map to MT5 SELL order without calling close_position,
    # and compute risk parity using exact 5.0% SL parity ($105 stop on $100 entry)
    with patch.object(paper_trader, "get_ultimatrix_runtime_params", return_value={"max_single_trade_risk_pct": 1.0}), \
         patch.object(paper_trader, "get_paper_config", return_value=cfg), \
         patch.object(paper_trader, "get_terminal_and_account_status", return_value={"connected": True, "trade_allowed": True, "equity": 100000.0}), \
         patch.object(paper_trader, "get_open_positions", return_value=[]), \
         patch("backend.app.services.sector_rotation_service.get_ticker_sector_tailwinds", return_value={"sector_name": "Technology"}), \
         patch.object(paper_trader, "_get_mt5_live_price", return_value=100.0), \
         patch.object(paper_trader, "send_market_order", side_effect=fake_order), \
         patch.object(paper_trader, "close_position") as mock_close:
        res = paper_trader.execute_single_paper_trade(
            signal_id=77, ticker="TSLA", signal_type="SHORT", trigger_price=100.0,
            target_price=88.0, stop_loss=105.0, conviction_score=0.80,
            catalyst_type="ULTIMATRIX_ALPHA", conn=mock_conn,
        )
        assert res["success"] is True
        mock_close.assert_not_called()
        assert captured["action"] == "SELL"
        assert captured["sl_price"] == 105.0
        assert captured["sl_pct"] == 5.0
        # At 0.80 conviction -> conviction_factor = 1.0 -> $1,000 risk / 0.05 SL = $20,000 target_usd
        assert abs(captured["target_usd"] - 20000.0) < 50.0

    # Tiered spread gate allows 10 bps ($0.02 on $15 stock = 0.133% <= 0.15%) for $5-$25 tier,
    # but rejects 0.08% (> 0.05%) on $150 mega-cap
    fake_mt5 = MagicMock()
    fake_mt5.terminal_info.return_value = MagicMock(trade_allowed=True)
    fake_mt5.symbol_info.return_value = MagicMock(
        volume_min=1.0, volume_max=10000.0, volume_step=1.0,
        trade_contract_size=1.0, digits=2, point=0.01, trade_stops_level=0,
    )
    fake_mt5.ORDER_TYPE_BUY = 0

    with patch.object(mt5_bridge, "mt5", fake_mt5), \
         patch.object(mt5_bridge, "ensure_mt5_connected", return_value=True), \
         patch.object(mt5_bridge, "resolve_mt5_symbol", side_effect=lambda t: t), \
         patch("backend.app.services.risk_manager.is_circuit_breaker_active", return_value=(False, "ok")):
        fake_mt5.symbol_info_tick.return_value = MagicMock(ask=150.06, bid=149.94)  # 0.08% on $150 -> reject
        r_mega = mt5_bridge.send_market_order("AAPL", "BUY", target_usd=1000.0)
        assert r_mega["success"] is False
        assert "tiered threshold" in r_mega["message"]

        fake_mt5.symbol_info_tick.return_value = MagicMock(ask=15.01, bid=14.99)  # 0.133% on $15 -> allowed (<0.15%)
        fake_mt5.order_send.return_value = MagicMock(retcode=10009, order=1, deal=1, price=15.01, volume=66.0)
        fake_mt5.TRADE_RETCODE_DONE = 10009
        r_mid = mt5_bridge.send_market_order("SOFI", "BUY", target_usd=1000.0)
        assert r_mid["success"] is True


def test_empirical_bayes_news_study_and_recap_noise():
    from backend.app.analytics.ultimatrix.news_event_study import classify_article, empirical_bayes_shrink

    ev_noise, tier_noise = classify_article(
        "Why NVDA Stock Surged Today — 3 Stocks to Buy Now",
        "Retail investors piled in.",
        source_name="Motley Fool",
    )
    assert ev_noise == "PRICE_RECAP_OPINION"
    assert tier_noise == "TIER3_OPINION_BLOG"

    ev_hard, tier_hard = classify_article(
        "Form 8-K Item 1.01 Entry into Definitive Agreement with Hyperscaler",
        "Multi-year $2B supply agreement.",
        source_name="EDGAR",
    )
    assert ev_hard == "SEC_8K_MATERIAL"
    assert tier_hard == "TIER1_WIRE_FILING"

    # n=0 shrinks completely to parent; n=250 converges 91% toward subsector
    assert abs(empirical_bayes_shrink(0.05, 0, 0.01, prior_k=25) - 0.01) < 1e-9
    w_large = empirical_bayes_shrink(0.05, 250, 0.01, prior_k=25)
    assert w_large > 0.045


def test_ultimatrix_gp_crucible_and_formula_parser_backtest_roundtrip():
    from backend.app.analytics.ultimatrix.engine import run_ultimatrix_alpha_factory
    from backend.app.analytics.ultimatrix.feature_zoo import inject_ultimatrix_features_into_dfs
    from backend.app.analytics.backtester import BacktestEngine

    rng = np.random.default_rng(42)
    T, N = 160, 12
    dates = pd.bdate_range("2026-01-01", periods=T)
    syms = [f"T{i}" for i in range(N - 1)] + ["SPY"]
    rets = rng.normal(0.0005, 0.015, size=(T, N))
    close_df = pd.DataFrame(100.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=syms)
    open_df = close_df * (1.0 + rng.normal(0.0, 0.003, size=(T, N)))
    high_df = np.maximum(open_df, close_df) * 1.01
    low_df = np.minimum(open_df, close_df) * 0.99
    vol_df = pd.DataFrame(rng.uniform(1e6, 5e6, size=(T, N)), index=dates, columns=syms)
    sent_df = pd.DataFrame(rng.normal(0.0, 0.3, size=(T, N)), index=dates, columns=syms)

    dfs = {
        "open": open_df, "high": high_df, "low": low_df, "close": close_df, "volume": vol_df,
        "vwap": (high_df + low_df + close_df) / 3.0,
        "returns": close_df.pct_change().fillna(0.0),
        "sentiment": sent_df,
        "social_chatter": sent_df * 0.5,
        "sentiment_spillover": sent_df,
        "sent_velocity": sent_df.diff().fillna(0.0),
        "sent_acceleration": sent_df.diff().diff().fillna(0.0),
        "price_sent_gap": sent_df * 0.1,
        "pro_retail_div": sent_df * 0.5,
        "vol_sent_mismatch": sent_df * 0.1,
        "panic_score": pd.DataFrame(0.0, index=dates, columns=syms),
    }
    active_mask = pd.DataFrame(True, index=dates, columns=syms)
    inject_ultimatrix_features_into_dfs(dfs, active_mask)

    features_np = {
        k: dfs[k].to_numpy(dtype=np.float64)
        for k in ("rm5", "rm20", "clenow_20", "cmf_20", "ou_sec_60", "atr_inv", "mimir_ver_10d", "mimir_wyckoff", "calibrated_news_alpha")
    }
    ds = {
        "dates": dates, "symbols": syms,
        "sectors": {s: ("TECH" if i % 2 == 0 else "FIN") for i, s in enumerate(syms)},
        "sector_ids": np.array([i % 2 for i in range(N)], dtype=np.int32),
        "open": open_df.to_numpy(), "high": high_df.to_numpy(), "low": low_df.to_numpy(), "close": close_df.to_numpy(),
        "volume": vol_df.to_numpy(),
        "tradable": np.ones((T, N), dtype=bool),
        "atr_pct": dfs["atr_pct_raw"].to_numpy(),
        "bm_ret": dfs["bm_ret_series"].to_numpy(),
        "mkt_bull20": dfs["mkt_bull20"].iloc[:, 0].to_numpy() > 0.5,
        "fwd5_ret": (close_df.shift(-5) / close_df - 1.0).fillna(0.0).to_numpy(),
        "features": features_np,
    }

    res = run_ultimatrix_alpha_factory(ds=ds, generations=4, pop_per_island=10, seed=7, persist_to_db=False)
    assert len(res["survivors"]) >= 1
    top_formula = res["survivors"][0]["formula_expr"]

    # Evaluate compiled FormulaParser expression inside BacktestEngine.run()
    bt = BacktestEngine("2026-01-01", "2026-08-31")
    bt.dfs = dfs
    bt.active_mask = active_mask
    bt_out = bt.run(formula=top_formula, holding_period=5, slippage_bps=10.0, style="long_short", portfolio_size=4)
    assert "metrics" in bt_out
    assert np.isfinite(bt_out["metrics"]["sharpe"])


def test_ultimatrix_controller_toggle_on_and_off_cleanly():
    from backend.app.services import ultimatrix_controller

    # Ensure clean start
    st0 = ultimatrix_controller.stop_ultimatrix()
    assert st0["running"] is False

    # Toggle ON (SINGLE_RUN sprint) -> spawns real isolated daemon PID
    st_on = ultimatrix_controller.toggle_ultimatrix(enabled=True, mode="SINGLE_RUN", generations=6)
    assert st_on["running"] is True
    assert st_on["pid"] is not None
    assert st_on["is_enabled"] is True

    # Brief pause to verify daemon stays alive, then Toggle OFF -> clean termination < 2s
    time.sleep(0.6)
    st_off = ultimatrix_controller.toggle_ultimatrix(enabled=False)
    assert st_off["running"] is False
    assert st_off["is_enabled"] is False
    assert st_off["pid"] is None
