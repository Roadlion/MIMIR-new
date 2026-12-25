import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from datetime import datetime, timezone, timedelta

root_dir = Path(__file__).resolve().parents[1]
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import psycopg2
from psycopg2 import extensions as pg_extensions


def test_database_pool_no_zero_damaged_pages_and_proxy_rollback():
    from backend.app import database

    mock_pool = MagicMock()
    mock_conn = MagicMock()
    mock_conn.closed = False
    mock_conn.get_transaction_status.return_value = pg_extensions.TRANSACTION_STATUS_INTRANS

    proxy = database._PoolProxy(mock_conn, mock_pool)
    proxy.close()

    mock_conn.rollback.assert_called_once()
    mock_pool.putconn.assert_called_once_with(mock_conn)

    # Second close is idempotent
    proxy.close()
    assert mock_pool.putconn.call_count == 1

    # Verify _get_pool and _get_dict_pool do not pass zero_damaged_pages=on
    with patch.object(database, "_pool", None), \
         patch.object(database, "_dict_pool", None), \
         patch.object(database, "ThreadedConnectionPool") as mock_tcp:
        database._get_pool()
        database._get_dict_pool()
        assert mock_tcp.call_count == 2
        for call in mock_tcp.call_args_list:
            opts = call.kwargs.get("options", "")
            assert "zero_damaged_pages" not in opts
            assert "statement_timeout=30000" in opts


def test_db_integrity_no_zero_damaged_pages():
    from backend.app.services import db_integrity

    with patch.object(db_integrity.psycopg2, "connect") as mock_connect:
        mock_conn = MagicMock()
        mock_connect.return_value = mock_conn
        db_integrity._get_raw_connection()
        opts = mock_connect.call_args.kwargs.get("options", "")
        assert "zero_damaged_pages" not in opts

        db_integrity.sync_database_buffers(timeout_seconds=2)
        opts_sync = mock_connect.call_args.kwargs.get("options", "")
        assert "zero_damaged_pages" not in opts_sync


def test_mt5_bridge_send_market_order_sets_tp_price_and_tp_pct():
    from backend.app.analytics import mt5_bridge

    mock_mt5 = MagicMock()
    mock_mt5.ORDER_TYPE_BUY = 0
    mock_mt5.ORDER_TYPE_SELL = 1
    mock_mt5.TRADE_ACTION_DEAL = 1
    mock_mt5.ORDER_TIME_GTC = 0
    mock_mt5.TRADE_RETCODE_DONE = 10009

    sym_info = SimpleNamespace(
        digits=2,
        trade_stops_level=1,
        point=0.01,
        volume_min=0.01,
        volume_max=100.0,
        volume_step=0.01,
        trade_contract_size=1.0,
    )
    tick = SimpleNamespace(ask=100.0, bid=99.98)
    order_res = SimpleNamespace(retcode=10009, order=12345, deal=67890, volume=1.0, price=100.0)

    mock_mt5.symbol_info.return_value = sym_info
    mock_mt5.symbol_info_tick.return_value = tick
    mock_mt5.order_check.return_value = SimpleNamespace(retcode=0)
    mock_mt5.order_send.return_value = order_res

    with patch.object(mt5_bridge, "mt5", mock_mt5), \
         patch.object(mt5_bridge, "ensure_mt5_connected", return_value=(True, "ok")), \
         patch.object(mt5_bridge, "resolve_mt5_symbol", return_value="AAPL.NAS"), \
         patch.object(mt5_bridge, "get_supported_filling_modes", return_value=[1]), \
         patch.object(mt5_bridge, "calculate_mt5_volume", return_value=1.0):

        # Explicit tp_price
        res1 = mt5_bridge.send_market_order("AAPL", "BUY", target_usd=1000.0, sl_price=95.0, tp_price=115.0)
        assert res1["success"] is True
        sent_req1 = mock_mt5.order_send.call_args.args[0]
        assert sent_req1["sl"] == 95.0
        assert sent_req1["tp"] == 115.0
        assert res1["tp"] == 115.0

        # Percentage tp_pct on SELL
        res2 = mt5_bridge.send_market_order("AAPL", "SELL", target_usd=1000.0, sl_pct=4.0, tp_pct=10.0)
        assert res2["success"] is True
        sent_req2 = mock_mt5.order_send.call_args.args[0]
        assert sent_req2["sl"] == round(99.98 * 1.04, 2)
        assert sent_req2["tp"] == round(99.98 * 0.90, 2)
        assert res2["tp"] == sent_req2["tp"]


def test_paper_trader_init_preserves_config_and_risk_parity_sizing():
    from backend.app.analytics import paper_trader

    mock_conn = MagicMock()
    mock_cur = MagicMock()
    mock_cur.fetchone.side_effect = [
        (1,),       # SELECT COUNT(*) in init (config exists -> no insert/update)
        (1000000.0,)  # ADV subquery result
    ]
    mock_conn.cursor.return_value = mock_cur

    with patch.object(paper_trader, "_db_initialized", False), \
         patch.object(paper_trader, "get_db_connection", return_value=mock_conn):
        paper_trader.init_paper_trading_db(force=True)
        executed_sqls = [c.args[0] for c in mock_cur.execute.call_args_list]
        assert not any("UPDATE" in sql and "mimir_paper_trading_config" in sql for sql in executed_sqls)

    # Test RISK_PARITY uses get_terminal_and_account_status and valid ADV subquery
    mock_cur2 = MagicMock()
    mock_cur2.fetchone.return_value = {"adv": 50000000.0}
    mock_conn2 = MagicMock()
    mock_conn2.cursor.return_value = mock_cur2

    cfg = {
        "is_enabled": True,
        "us_stocks_only": True,
        "ignore_market_hours": True,
        "position_size_type": "RISK_PARITY",
        "initial_capital": 100000.0,
        "risk_per_trade_pct": 1.0,
        "max_position_equity_pct": 10.0,
        "max_adv_pct": 1.0,
        "max_open_positions": 15,
        "max_positions_per_sector": 2,
        "max_sector_exposure_pct": 25.0,
        "mt5_magic": 202409,
    }
    captured_order = {}

    def fake_send_market_order(**kwargs):
        captured_order.update(kwargs)
        return {"success": True, "ticket": 999, "price": 100.0, "volume": 10.0, "message": "ok"}

    from backend.app.analytics.ultimatrix.runtime_config import DEFAULT_RUNTIME_PARAMS
    with patch.object(paper_trader, "get_ultimatrix_runtime_params", return_value=dict(DEFAULT_RUNTIME_PARAMS)), \
         patch.object(paper_trader, "get_paper_config", return_value=cfg), \
         patch.object(paper_trader, "get_terminal_and_account_status", return_value={"connected": True, "trade_allowed": True, "equity": 200000.0}), \
         patch.object(paper_trader, "_get_mt5_live_price", return_value=100.0), \
         patch.object(paper_trader, "get_open_positions", return_value=[]), \
         patch("backend.app.services.sector_rotation_service.get_ticker_sector_tailwinds", return_value={"sector_name": "Technology"}), \
         patch("backend.app.services.macro_tracker.is_market_regime_bullish", return_value=(True, "BULL")), \
         patch.object(paper_trader, "send_market_order", side_effect=fake_send_market_order):
        res = paper_trader.execute_single_paper_trade(
            signal_id=1,
            ticker="NVDA",
            signal_type="BUY",
            trigger_price=100.0,
            target_price=115.0,
            stop_loss=95.0,
            conviction_score=0.90,
            catalyst_type="WAR_RIG_CONVERGENCE",
            conn=mock_conn2,
        )
        assert res["success"] is True
        # With equity 200k (>100k initial_capital), max_position_equity_pct=10% allows >$10k allocation
        assert captured_order["target_usd"] > 10000.0
        adv_sql = [c.args[0] for c in mock_cur2.execute.call_args_list if "adv" in c.args[0].lower()][0]
        assert "FROM (" in adv_sql


def test_paper_trader_exit_logging_and_short_pnl_pct():
    from backend.app.analytics import paper_trader

    mock_cur = MagicMock()
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cur

    cfg = {
        "is_enabled": True,
        "us_stocks_only": True,
        "ignore_market_hours": True,
        "position_size_type": "FIXED_USD",
        "position_size_value": 1000.0,
        "mt5_magic": 202409,
    }
    open_pos = [{"ticker": "NVDA", "avg_entry_price": 95.0, "volume": 10.0, "price_current": 110.0}]

    from backend.app.analytics.ultimatrix.runtime_config import DEFAULT_RUNTIME_PARAMS
    with patch.object(paper_trader, "get_ultimatrix_runtime_params", return_value=dict(DEFAULT_RUNTIME_PARAMS)), \
         patch.object(paper_trader, "get_paper_config", return_value=cfg), \
         patch.object(paper_trader, "get_terminal_and_account_status", return_value={"connected": True, "trade_allowed": True, "equity": 100000.0}), \
         patch.object(paper_trader, "get_open_positions", return_value=open_pos), \
         patch.object(paper_trader, "close_position", return_value={"success": True, "ticket": 55, "close_price": 110.0, "volume": 10.0, "profit": 150.0, "message": "closed"}), \
         patch("backend.app.services.discord_notifier.send_trade_closed_alert") as mock_discord:
        res = paper_trader.execute_single_paper_trade(
            signal_id=42,
            ticker="NVDA",
            signal_type="SELL",
            trigger_price=110.0,
            catalyst_type="STOP_LOSS",
            conn=mock_conn,
        )
        assert res["success"] is True
        insert_log_calls = [c for c in mock_cur.execute.call_args_list if "INSERT INTO" in c.args[0] and "mimir_paper_trade_log" in c.args[0]]
        assert len(insert_log_calls) == 1
        params = insert_log_calls[0].args[1]
        # params: (signal_id, ticker, signal_type, logged_entry_price, exec_price, ...)
        assert params[3] == 95.0
        assert params[4] == 110.0
        assert mock_discord.call_args.kwargs["entry_price"] == 95.0
        assert mock_discord.call_args.kwargs["exit_price"] == 110.0

    # Test edit_paper_order_history short realized_pnl_pct sign
    mock_cur_edit = MagicMock()
    mock_conn_edit = MagicMock()
    mock_conn_edit.cursor.return_value = mock_cur_edit
    with patch.object(paper_trader, "get_db_connection_dict", return_value=mock_conn_edit):
        res_edit = paper_trader.edit_paper_order_history(
            log_id=10, ticker="AAPL", action="SELL", entry_price=100.0, exit_price=90.0, quantity=5.0
        )
        assert res_edit["success"] is True
        update_params = mock_cur_edit.execute.call_args.args[1]
        # realized_pnl = 50.0, realized_pnl_pct = +10.0
        assert update_params[6] == 50.0
        assert update_params[7] == 10.0


def test_paper_trader_behavioral_exit_tightening():
    from backend.app.analytics import paper_trader

    mock_cur = MagicMock()
    mock_cur.fetchone.side_effect = [
        {"peak_price": 105.0},
        {"optimal_hold_days": 10},
    ]
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cur

    now_gmt7 = datetime.now(timezone(timedelta(hours=7))) - timedelta(days=1)
    pos = {
        "ticker": "AAPL",
        "open_time": now_gmt7.strftime("%Y-%m-%d %H:%M:%S"),
        "avg_entry_price": 100.0,
        "current_price": 103.5,  # +3.5% gain (below 4.5% Tier 1, > 2.0% behavioral threshold)
        "sl": 95.0,
        "ticket": 777,
        "action": "BUY",
        "quantity": 10.0,
        "unrealized_pnl": 35.0,
    }
    cfg = {"auto_exit_on_hold_days": True, "ignore_market_hours": True, "mt5_magic": 202409}

    from backend.app.analytics.ultimatrix.runtime_config import DEFAULT_RUNTIME_PARAMS
    with patch.object(paper_trader, "get_ultimatrix_runtime_params", return_value=dict(DEFAULT_RUNTIME_PARAMS)), \
         patch.object(paper_trader, "get_paper_config", return_value=cfg), \
         patch.object(paper_trader, "get_open_positions", return_value=[pos]), \
         patch.object(paper_trader, "get_db_connection_dict", return_value=mock_conn), \
         patch.object(paper_trader, "get_ticker_atr_data", return_value={"atr": 2.0, "atr_pct": 2.0, "sl_pct": 5.0, "tp_pct": 8.0}), \
         patch.object(paper_trader, "check_herd_arrival", return_value=True), \
         patch.object(paper_trader, "modify_position_sltp", return_value={"success": True}) as mock_mod, \
         patch("backend.app.services.discord_notifier.send_ratchet_alert"):
        res = paper_trader.process_paper_position_exits()
        assert res["closed_count"] == 0
        # Should tighten SL to max(100.5, 103.5 - 2.0) = 101.5
        mock_mod.assert_called_once_with(ticket=777, sl=101.5)


def test_risk_manager_circuit_breaker_calls_send_macro_shock_alert():
    from backend.app.services import risk_manager

    mock_cur = MagicMock()
    mock_cur.fetchone.return_value = None  # No active breaker yet today
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cur

    with patch.object(risk_manager, "get_db_connection", return_value=mock_conn), \
         patch.object(risk_manager, "get_daily_portfolio_pnl", return_value={
             "account_equity": 100000.0,
             "realized_today": -2000.0,
             "floating_pnl": 0.0,
             "total_daily_pnl": -2000.0,
             "daily_pnl_pct": -2.0,
             "is_loss": True,
         }), \
         patch("backend.app.services.discord_notifier.send_macro_shock_alert") as mock_shock:
        active, reason = risk_manager.is_circuit_breaker_active(conn=mock_conn)
        assert active is True
        assert "-2.00%" in reason
        mock_shock.assert_called_once()
        assert mock_shock.call_args.kwargs["shock_type"] == "CIRCUIT_BREAKER_TRIPPED"
        assert mock_shock.call_args.kwargs["severity"] == "CRITICAL"


def test_paper_trader_tier2_ratchet_and_blackout_bypass():
    from zoneinfo import ZoneInfo
    from backend.app.analytics import paper_trader

    # 1. During 09:40 ET opening blackout (Thu 2026-11-19 09:40 ET):
    # entries are blocked, but exit/ratchet monitoring is allowed.
    # At 09:55 ET (after shortened 09:30-09:50 blackout), entries are allowed too.
    open_blackout_et = datetime(2026, 11, 19, 9, 40, tzinfo=ZoneInfo("America/New_York"))
    post_blackout_et = datetime(2026, 11, 19, 9, 55, tzinfo=ZoneInfo("America/New_York"))
    with patch("backend.app.analytics.paper_trader.datetime") as mock_dt:
        mock_dt.now.return_value = open_blackout_et
        assert paper_trader.is_execution_allowed(ignore_market_hours=False, for_exits=False) is False
        assert paper_trader.is_execution_allowed(ignore_market_hours=False, for_exits=True) is True
        mock_dt.now.return_value = post_blackout_et
        assert paper_trader.is_execution_allowed(ignore_market_hours=False, for_exits=False) is True

    # 2. AMZN-like scenario: entry=257.02, peak/current=271.21 (+5.52%), ATR=9.61 (3.54%).
    # Tier 2 (max(5.2, 1.5*3.54)=5.31%) should lock 45% of peak gain (~263.41),
    # NOT stay stuck at Tier 1 breakeven (258.31). Also hold-maturity market close
    # remains deferred during the opening blackout.
    mock_cur = MagicMock()
    mock_cur.fetchone.side_effect = [
        {"peak_price": None},
        {"optimal_hold_days": 5},
    ]
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cur

    old_open_gmt7 = datetime.now(timezone(timedelta(hours=7))) - timedelta(days=6)
    pos = {
        "ticker": "AMZN",
        "open_time": old_open_gmt7.strftime("%Y-%m-%d %H:%M:%S"),
        "avg_entry_price": 257.02,
        "current_price": 271.21,
        "sl": 246.55,
        "ticket": 11424231412,
        "action": "BUY",
        "quantity": 36.0,
        "unrealized_pnl": 510.84,
    }
    cfg = {"auto_exit_on_hold_days": True, "ignore_market_hours": False, "mt5_magic": 202409}

    def fake_is_allowed(ignore_market_hours=False, for_exits=False):
        return bool(for_exits)

    from backend.app.analytics.ultimatrix.runtime_config import DEFAULT_RUNTIME_PARAMS
    with patch.object(paper_trader, "get_ultimatrix_runtime_params", return_value=dict(DEFAULT_RUNTIME_PARAMS)), \
         patch.object(paper_trader, "get_paper_config", return_value=cfg), \
         patch.object(paper_trader, "is_execution_allowed", side_effect=fake_is_allowed), \
         patch.object(paper_trader, "get_open_positions", return_value=[pos]), \
         patch.object(paper_trader, "get_db_connection_dict", return_value=mock_conn), \
         patch.object(paper_trader, "get_ticker_atr_data", return_value={"atr": 9.61, "atr_pct": 3.54, "sl_pct": 6.5, "tp_pct": 10.62}), \
         patch.object(paper_trader, "check_herd_arrival", return_value=False), \
         patch("backend.app.analytics.narrative_tracker.is_narrative_fading", return_value=False), \
         patch.object(paper_trader, "modify_position_sltp", return_value={"success": True}) as mock_mod, \
         patch.object(paper_trader, "close_position") as mock_close, \
         patch("backend.app.services.discord_notifier.send_ratchet_alert"):
        res = paper_trader.process_paper_position_exits()
        assert res["closed_count"] == 0
        mock_close.assert_not_called()
        expected_sl = round(max(257.02 + 0.65 * 9.61, 257.02 + 0.45 * (271.21 - 257.02)), 2)
        mock_mod.assert_called_once_with(ticket=11424231412, sl=expected_sl)


def test_war_rig_execution_bounds_tightened_tp():
    import pandas as pd
    from backend.app.analytics.war_rig_engine import calculate_war_rig_execution_bounds

    # 20-day synthetic series around $200 with $4 daily range (~2% ATR)
    df = pd.DataFrame({
        "high": [202.0] * 20,
        "low": [198.0] * 20,
        "close": [200.0] * 20,
    })
    from backend.app.analytics.ultimatrix.runtime_config import DEFAULT_RUNTIME_PARAMS
    with patch("backend.app.analytics.war_rig_engine.get_ultimatrix_runtime_params", return_value=dict(DEFAULT_RUNTIME_PARAMS)):
        trig, tp, sl, rr = calculate_war_rig_execution_bounds(df)
    assert trig == 200.0
    assert rr >= 2.50
    upside_pct = (tp - trig) / trig * 100.0
    assert 7.5 <= upside_pct <= 10.0  # No longer forced to 12.0%+ floor


def test_warrant_filter_adv_tick_fallback_drift_ttl_and_risk_dict_cursor():
    from backend.app.analytics import paper_trader
    from backend.app.services import risk_manager

    # 1. Warrant/unit/rights suffix rejection
    assert paper_trader.is_us_stock("AMZN") is True
    assert paper_trader.is_us_stock("BRK.B") is True
    assert paper_trader.is_us_stock("KOYNW") is False
    assert paper_trader.is_us_stock("TESTR") is False
    assert paper_trader.is_us_stock("TESTU") is False

    # 2. risk_manager handles RealDictCursor without KeyError: 0
    mock_dict_cur = MagicMock()
    mock_dict_cur.fetchone.side_effect = [{"cnt": 5}, {"cnt": 0}]
    mock_dict_conn = MagicMock()
    mock_dict_conn.cursor.return_value = mock_dict_cur
    ok, msg = risk_manager.check_trade_pacing_and_rate_limits("AMZN", conn=mock_dict_conn)
    assert ok is False
    assert "daily trade limit" in msg.lower()

    # 3. DB tick-volume ADV (<50k avg_vol) falls back to real ADV instead of crushing sizing to $500
    mock_cur = MagicMock()
    mock_cur.fetchone.return_value = {"adv": 50000.0, "avg_vol": 1500.0}
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cur
    cfg = {
        "is_enabled": True,
        "us_stocks_only": True,
        "ignore_market_hours": True,
        "position_size_type": "RISK_PARITY",
        "initial_capital": 200.0,  # stale low config should not break equity fallback
        "risk_per_trade_pct": 1.0,
        "max_position_equity_pct": 10.0,
        "max_adv_pct": 1.0,
        "max_open_positions": 15,
        "max_positions_per_sector": 2,
        "max_sector_exposure_pct": 25.0,
        "mt5_magic": 202409,
    }
    captured = {}

    def fake_order(**kwargs):
        captured.update(kwargs)
        return {"success": True, "ticket": 101, "price": 50.0, "volume": 100.0, "message": "ok"}

    from backend.app.analytics.ultimatrix.runtime_config import DEFAULT_RUNTIME_PARAMS
    with patch.object(paper_trader, "get_ultimatrix_runtime_params", return_value=dict(DEFAULT_RUNTIME_PARAMS)), \
         patch.object(paper_trader, "get_paper_config", return_value=cfg), \
         patch.object(paper_trader, "get_terminal_and_account_status", return_value={"connected": True, "trade_allowed": True, "equity": 100000.0}), \
         patch.object(paper_trader, "get_open_positions", return_value=[]), \
         patch("backend.app.services.sector_rotation_service.get_ticker_sector_tailwinds", return_value={"sector_name": "Technology"}), \
         patch("backend.app.services.macro_tracker.is_market_regime_bullish", return_value=(True, "BULL")), \
         patch.object(paper_trader, "_get_mt5_live_price", return_value=50.5), \
         patch.object(paper_trader, "_fetch_real_adv_usd", return_value=50_000_000.0), \
         patch.object(paper_trader, "send_market_order", side_effect=fake_order):
        res = paper_trader.execute_single_paper_trade(
            signal_id=11, ticker="DOC", signal_type="BUY", trigger_price=50.0,
            target_price=56.0, stop_loss=47.5, conviction_score=0.95,
            catalyst_type="WAR_RIG_CONVERGENCE", conn=mock_conn,
        )
        assert res["success"] is True
        assert captured["target_usd"] >= 9000.0

    # 4. Stale drift guard rejects & expires >4% runaway setup
    from backend.app.analytics.ultimatrix.runtime_config import DEFAULT_RUNTIME_PARAMS
    with patch.object(paper_trader, "get_ultimatrix_runtime_params", return_value=dict(DEFAULT_RUNTIME_PARAMS)), \
         patch.object(paper_trader, "get_paper_config", return_value=cfg), \
         patch.object(paper_trader, "get_terminal_and_account_status", return_value={"connected": True, "trade_allowed": True, "equity": 100000.0}), \
         patch.object(paper_trader, "get_open_positions", return_value=[]), \
         patch("backend.app.services.sector_rotation_service.get_ticker_sector_tailwinds", return_value={"sector_name": "Technology"}), \
         patch("backend.app.services.macro_tracker.is_market_regime_bullish", return_value=(True, "BULL")), \
         patch.object(paper_trader, "_get_mt5_live_price", return_value=53.0):
        res_drift = paper_trader.execute_single_paper_trade(
            signal_id=12, ticker="DOC", signal_type="BUY", trigger_price=50.0,
            target_price=56.0, stop_loss=47.5, conviction_score=0.95,
            catalyst_type="WAR_RIG_CONVERGENCE", conn=mock_conn,
        )
        assert res_drift["success"] is False
        assert res_drift["status"] == "STALE_DRIFT_REJECTED"

    # 5. sync_closed_mt5_deals_to_db inserts missing SELL row for broker-closed SL/TP
    mock_sync_cur = MagicMock()
    mock_sync_cur.fetchall.return_value = [
        {
            "ticker": "AMZN",
            "entry_price": 257.02,
            "quantity": 36.0,
            "entry_time": datetime.now(timezone.utc),
            "mt5_ticket": 11424231412,
            "user_id": 1,
            "strategy_name": "war_rig",
        }
    ]
    mock_sync_conn = MagicMock()
    mock_sync_conn.cursor.return_value = mock_sync_cur
    deals = [{
        "deal_id": 11253998083,
        "position_id": 11424231412,
        "ticker": "AMZN",
        "quantity": 36.0,
        "exit_price": 258.31,
        "realized_pnl": 46.44,
        "net_pnl": 46.44,
        "exit_reason": "[sl 258.31]",
        "exit_time": "2026-11-20 02:51:34",
        "notes": "MT5 Deal #11253998083",
    }]
    with patch.object(paper_trader, "get_closed_deals", return_value=deals):
        cnt = paper_trader.sync_closed_mt5_deals_to_db(magic=202409, open_positions=[], conn=mock_sync_conn)
        assert cnt == 1
        insert_call = mock_sync_cur.execute.call_args_list[-1]
        assert "INSERT INTO" in insert_call.args[0]
        assert insert_call.args[1][7] == "RATCHET_STOP"
        assert insert_call.args[1][8] == 46.44
