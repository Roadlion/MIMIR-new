import inspect
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
from datetime import date, datetime, timedelta, timezone

import psycopg2
from fastapi.testclient import TestClient

root_dir = Path(__file__).resolve().parents[1]
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from backend.app.main import app

client = TestClient(app)


def test_trade_alerts_sector_rotation_and_bulk_dismiss():
    from backend.app.routers import trade_alerts

    expected = {"sectors": [{"ticker": "XLK", "phase": "MARKUP"}], "spy": {"last_close": 500.0}}
    with patch("backend.app.services.sector_rotation_service.get_sector_rotation_matrix", return_value=expected):
        res = trade_alerts.get_sector_rotation()
        assert res == expected

    mock_cur = MagicMock()
    mock_cur.rowcount = 3
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cur

    with patch.object(trade_alerts, "get_db_connection_dict", return_value=mock_conn):
        out = trade_alerts.bulk_dismiss_low_conviction_alerts(trade_alerts.BulkDismissPayload(min_win_rate=55.0))
        assert out["dismissed"] == 3
        sql = mock_cur.execute.call_args.args[0]
        assert "LEFT JOIN" in sql
        assert "p.win_rate IS NULL" in sql


def test_prices_candles_3650_earnings_tls_and_valuation_alias():
    from backend.app.routers import prices

    # 1. Verify /api/v1/prices/candles accepts days=3650 without 422
    mock_cur = MagicMock()
    mock_cur.fetchone.side_effect = [
        {"exists": True},
        {"last_scraped": datetime.now(timezone.utc)},
    ]
    mock_cur.fetchall.side_effect = [[], []]
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cur

    with patch.object(prices, "get_db_connection", return_value=mock_conn):
        resp = client.get("/api/v1/prices/candles?ticker=AAPL&interval=1d&days=3650")
        assert resp.status_code != 422

    # 2. Verify get_earnings_history uses _get_tls_session (no NameError)
    with patch.object(prices, "_get_tls_session", return_value=MagicMock()) as mock_tls, \
         patch.object(prices.yf, "Ticker") as mock_yf:
        mock_t = MagicMock()
        mock_t.earnings_dates = None
        mock_t.quarterly_earnings = None
        mock_yf.return_value = mock_t
        res = prices.get_earnings_history("AAPL")
        mock_tls.assert_called_once()
        assert res["ticker"] == "AAPL"

    # 3. Verify both /api/v1/valuation/{ticker} and /api/v1/prices/valuation/{ticker} work
    with patch.object(prices.financial_skills, "run_dcf_valuation", return_value={"dcf_intrinsic_value": 250.0}), \
         patch.object(prices.financial_skills, "run_comps_analysis", return_value={"relative_valuation": "CHEAP"}), \
         patch.object(prices.financial_skills, "run_lbo_analysis", return_value={"projected_5yr_irr_pct": 18.0}), \
         patch.object(prices.financial_skills, "review_earnings", return_value={"status": "ok"}):
        r1 = client.get("/api/v1/valuation/AAPL")
        r2 = client.get("/api/v1/prices/valuation/AAPL")
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r2.json()["dcf"]["dcf_intrinsic_value"] == 250.0


def test_casino_router_date_import_pending_nitrous_and_payoff_pop():
    from backend.app.routers import casino

    assert hasattr(casino, "date")

    # Approve and reject support pending_nitrous
    exp_str = (date.today() + timedelta(days=30)).isoformat()
    mock_cur = MagicMock()
    mock_cur.fetchone.side_effect = [
        {
            "id": 99,
            "ticker": "NVDA",
            "status": "pending_nitrous",
            "legs": [{"contract_type": "call", "direction": "long", "strike": 120.0, "expiration": exp_str, "quantity": 1, "premium": 3.5}],
        },
        (99,),  # reject RETURNING id
    ]
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cur

    with patch.object(casino, "_check_tables"), \
         patch.object(casino, "get_db_connection_dict", return_value=mock_conn), \
         patch.object(casino, "get_db_connection", return_value=mock_conn):
        resp_app = client.post("/api/v1/casino/strategy/approve/99", json={"quantity": 2})
        assert resp_app.status_code == 200

        resp_rej = client.post("/api/v1/casino/strategy/reject/99")
        assert resp_rej.status_code == 200
        assert "pending_nitrous" in mock_cur.execute.call_args.args[0]

    # /payoff returns probability_of_profit
    with patch.object(casino, "_check_tables"):
        resp_payoff = client.post("/api/v1/casino/payoff", json={
            "underlying_ticker": "AAPL",
            "underlying_price": 100.0,
            "legs": [
                {"contract_type": "call", "direction": "long", "strike": 100.0, "expiration": exp_str, "quantity": 1, "premium": 3.0},
                {"contract_type": "call", "direction": "short", "strike": 110.0, "expiration": exp_str, "quantity": 1, "premium": 1.0},
            ],
        })
        assert resp_payoff.status_code == 200
        body = resp_payoff.json()
        assert "probability_of_profit" in body
        assert body["probability_of_profit"] is not None


def test_research_single_history_and_user_id_forwarded():
    from backend.app.routers import research

    mock_cur = MagicMock()
    mock_cur.fetchone.side_effect = [
        {"message_count": 0},  # usage check
        {"id": 555},           # user msg RETURNING id
    ]
    mock_cur.fetchall.return_value = [
        {"role": "user", "content": "Check my AAPL position"},
        {"role": "assistant", "content": "Checking..."},
        {"role": "user", "content": "What is my AAPL cost?"},
    ]
    mock_db = MagicMock()
    mock_db.cursor.return_value = mock_cur

    captured_messages = []
    captured_tool_args = []

    def fake_llm(messages, **kwargs):
        captured_messages.append(list(messages))
        if len(captured_messages) == 1:
            return {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {"name": "query_portfolio", "arguments": json.dumps({"ticker": "AAPL"})},
                    }
                ],
            }
        return {"role": "assistant", "content": "Your AAPL cost is $150."}

    def fake_tool(name, args):
        captured_tool_args.append((name, dict(args)))
        return "[]"

    with patch.object(research, "send_chat_completion", side_effect=fake_llm), \
         patch.object(research, "execute_oracle_tool", side_effect=fake_tool):
        res = research.send_message(
            session_id="sess-1",
            msg=research.ChatMessageCreate(content="What is my AAPL cost?"),
            db=mock_db,
            current_user={"id": 42, "role": "user", "daily_token_quota": 100},
        )
        assert res["role"] == "assistant"
        # First call had 1 system + 3 history messages = 4 (NOT 1 + 6 = 7!)
        # Wait: captured_messages[0] is mutated in-place after fake_llm returns, so count user/assistant msgs matching "Check my AAPL position"
        init_msgs = captured_messages[0]
        check_count = sum(1 for m in init_msgs if m.get("content") == "Check my AAPL position")
        assert check_count == 1
        assert captured_tool_args[0][1]["_user_id"] == 42


def test_voice_recap_partial_sell_cost_basis():
    from backend.app.routers import voice

    rows = [
        {"ticker": "NVDA", "buy_price": 100.0, "quantity": 10.0, "transaction_type": "BUY", "order_date": datetime(2026, 1, 1)},
        {"ticker": "NVDA", "buy_price": 150.0, "quantity": 5.0, "transaction_type": "SELL", "order_date": datetime(2026, 1, 5)},
    ]
    mock_cur = MagicMock()
    mock_cur.fetchall.side_effect = [rows, []]
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cur

    captured_prompts = []

    def fake_llm(messages, **kwargs):
        captured_prompts.append(messages[1]["content"])
        return json.dumps({"voice_script": "Ok", "market_summary": "Ok", "portfolio_digest": []})

    with patch.object(voice, "get_db_connection_dict", return_value=mock_conn), \
         patch.object(voice, "send_chat_completion", side_effect=fake_llm):
        voice._build_voice_recap_payload()
        assert len(captured_prompts) == 1
        # After buying 10 @ $100 and selling 5, remaining 5 shares must have avg_cost = 100.0 (NOT 200.0!)
        assert '"avg_cost": 100.0' in captured_prompts[0]


def test_earnings_routes_are_sync_def():
    from backend.app.routers import earnings

    for fn in (
        earnings.upcoming_earnings,
        earnings.ticker_earnings_info,
        earnings.refresh_calendar,
        earnings.fading_positions,
        earnings.active_surges,
    ):
        assert not inspect.iscoroutinefunction(fn)


def test_auth_router_rejects_arbitrary_credentials_on_db_error_and_agent_tools_user_id():
    from backend.app.routers import auth_router
    from backend.app.sentiment import agent_tools

    with patch.object(auth_router, "get_db_connection_dict", side_effect=psycopg2.OperationalError("connection refused")):
        resp = client.post("/api/v1/auth/login", json={"username": "attacker", "password": "wrong"})
        assert resp.status_code == 401

    mock_cur = MagicMock()
    mock_cur.fetchall.return_value = []
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cur

    with patch.object(agent_tools, "get_db_connection", return_value=mock_conn):
        agent_tools.query_portfolio(ticker="AAPL", user_id=7)
        sql, params = mock_cur.execute.call_args.args
        assert "user_id = %s" in sql
        assert 7 in params


def test_backtest_save_history_false_skips_db_insert():
    from backend.app.routers import backtest

    fake_result = {
        "metrics": {"sharpe": 1.5, "annualized_return": 20.0, "max_drawdown": -5.0, "turnover": 0.2, "win_rate": 60.0, "ic": 0.05, "fitness": 1.8},
        "chart": [],
        "trades": [],
    }
    mock_engine = MagicMock()
    mock_engine.run.return_value = fake_result

    with patch.object(backtest, "BacktestEngine", return_value=mock_engine), \
         patch.object(backtest, "get_db_connection") as mock_db:
        resp = client.post("/api/v1/backtest/run", json={
            "formula": "sentiment",
            "save_history": False,
        })
        assert resp.status_code == 200
        mock_db.assert_not_called()


def test_frontend_templates_and_js_fixes():
    templates = root_dir / "frontend" / "templates"
    js_dir = root_dir / "frontend" / "static" / "js"

    finance = (templates / "finance.html").read_text(encoding="utf-8")
    assert 'document.getElementById("bullish-text").textContent =' not in finance
    assert 'pred-bull-case' in finance
    assert 'pred-bear-case' in finance
    assert 'pred-dcf-value' in finance

    alerts = (templates / "alerts.html").read_text(encoding="utf-8")
    assert 'id="copilotMaxSectorPct"' in alerts
    assert alerts.count('id="cfgMaxSectorPct"') == 1
    assert "/api/v1/alerts/war-rig/scan" in alerts

    portfolio = (templates / "portfolio.html").read_text(encoding="utf-8")
    assert '<th class="px-5 py-3">Strategy</th>' in portfolio
    assert "${tx.strategy_name || tx.source || 'MANUAL'}" in portfolio

    articles = (templates / "articles.html").read_text(encoding="utf-8")
    assert "asset.name || asset.asset_name" in articles

    alphas = (templates / "alphas.html").read_text(encoding="utf-8")
    assert "save_history: false" in alphas

    backtest_html = (templates / "backtest.html").read_text(encoding="utf-8")
    assert "setBacktestMode('formula')" in backtest_html

    watchlist = (templates / "watchlist.html").read_text(encoding="utf-8")
    assert "const WATCHLIST_STARRED_KEY = 'mimir_watchlist_starred';" in watchlist

    casino_js = (js_dir / "casino.js").read_text(encoding="utf-8")
    assert "popEl.innerText = '64.5%'" not in casino_js
    assert "ivVal.innerText = '42.0 (Normal)'" not in casino_js
    assert "perf.win_rate || 0.65" not in casino_js
    assert "greeks.delta ?? 0" in casino_js
