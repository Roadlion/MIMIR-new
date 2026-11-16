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

    with patch.object(paper_trader, "get_paper_config", return_value=cfg), \
         patch.object(paper_trader, "get_terminal_and_account_status", return_value={"connected": True, "trade_allowed": True, "equity": 200000.0}), \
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

    with patch.object(paper_trader, "get_paper_config", return_value=cfg), \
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

    with patch.object(paper_trader, "get_paper_config", return_value=cfg), \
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
