# tests/test_portfolio_advice_speed.py
import json
import unittest
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import pandas as pd
from fastapi.testclient import TestClient

from backend.app.analytics.options_data import OptionsDataService, YFinanceOptionsProvider
from backend.app.main import app
from backend.app.routers import portfolio
from backend.app.sentiment import llm_client


class TestPortfolioAdviceSpeed(unittest.TestCase):
    def test_targeted_options_chain_skips_unused_expirations(self):
        today = date.today()
        exp_dates = [today + timedelta(days=d) for d in (7, 14, 21, 28, 45, 90)]
        exp_strs = [d.strftime("%Y-%m-%d") for d in exp_dates]

        mock_ticker = MagicMock()
        mock_ticker.options = exp_strs
        empty_df = pd.DataFrame(
            [{"strike": 100.0, "bid": 2.0, "ask": 2.2, "lastPrice": 2.1, "volume": 50, "openInterest": 200, "impliedVolatility": 0.3, "inTheMoney": False, "contractSymbol": "TEST"}]
        )
        chain_obj = MagicMock()
        chain_obj.calls = empty_df
        chain_obj.puts = empty_df
        mock_ticker.option_chain.return_value = chain_obj

        provider = YFinanceOptionsProvider()
        svc = OptionsDataService([provider])

        with patch("backend.app.analytics.options_data.yf.Ticker", return_value=mock_ticker):
            chain = svc.fetch_targeted_chain("AAPL", target_days_list=[21, 28], underlying_price=225.0)

        self.assertEqual(chain.underlying_price, 225.0)
        self.assertLessEqual(len(chain.expirations), 2)
        self.assertEqual(mock_ticker.option_chain.call_count, len(chain.expirations))
        mock_ticker.history.assert_not_called()

    def test_stream_chat_completion_thinking_disabled_and_400_fallback(self):
        sse_lines = [
            'data: {"choices":[{"delta":{"content":"<div>"}}]}',
            'data: {"choices":[{"delta":{"content":"ok</div>"}}],"usage":{"prompt_tokens":10,"completion_tokens":5}}',
            "data: [DONE]",
        ]

        bad_resp = MagicMock()
        bad_resp.status_code = 400
        bad_resp.text = "unsupported parameter: thinking"

        good_resp = MagicMock()
        good_resp.status_code = 200
        good_resp.iter_lines.return_value = iter(sse_lines)

        with patch.object(llm_client.settings, "deepseek_api_key", "test-key"), \
             patch("backend.app.sentiment.llm_client.requests.post", side_effect=[bad_resp, good_resp]) as mock_post, \
             patch("backend.app.sentiment.llm_client.log_api_cost") as mock_cost:
            chunks = list(
                llm_client.stream_chat_completion(
                    messages=[{"role": "user", "content": "hi"}],
                    disable_thinking=True,
                )
            )

        self.assertEqual("".join(chunks), "<div>ok</div>")
        self.assertEqual(mock_post.call_count, 2)
        first_payload = mock_post.call_args_list[0].kwargs["json"]
        second_payload = mock_post.call_args_list[1].kwargs["json"]
        self.assertEqual(first_payload.get("thinking"), {"type": "disabled"})
        self.assertNotIn("thinking", second_payload)
        mock_cost.assert_called_once()

    def test_stream_portfolio_advice_cache_hit_and_invalidation(self):
        client = TestClient(app)
        portfolio.invalidate_portfolio_advice_cache(9999)

        fake_holdings = [{"ticker": "NVDA", "quantity": 10.0, "avg_price": 100.0, "realized_pl": 0.0}]
        fake_ctx = {
            "empty": False,
            "holdings_hash": "hash_v1",
            "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
        }

        with patch("backend.app.routers.portfolio._compute_portfolio_holdings_and_hash", return_value=(fake_holdings, "hash_v1")), \
             patch("backend.app.routers.portfolio._build_portfolio_advice_context", return_value=fake_ctx) as mock_build, \
             patch("backend.app.routers.portfolio.stream_chat_completion", side_effect=lambda *a, **kw: iter(["<script>x</script>", "<div>Advice OK</div>"])) as mock_stream:
            app.dependency_overrides[portfolio.get_optional_current_user] = lambda: {"id": 9999}
            try:
                # 1. Force generation streams chunks, sanitizes HTML, and populates cache
                events = []
                with client.stream("GET", "/api/v1/portfolio/advice/stream?force=true") as resp:
                    self.assertEqual(resp.status_code, 200)
                    for line in resp.iter_lines():
                        if line.startswith("data: "):
                            events.append(json.loads(line[6:]))

                types = [e["type"] for e in events]
                self.assertIn("chunk", types)
                done_ev = next(e for e in events if e["type"] == "done")
                self.assertEqual(done_ev["advice"], "<div>Advice OK</div>")
                self.assertFalse(done_ev["cached"])
                self.assertEqual(mock_build.call_count, 1)
                self.assertEqual(mock_stream.call_count, 1)

                # 2. Subsequent non-forced call hits cache immediately without LLM or context build
                events2 = []
                with client.stream("GET", "/api/v1/portfolio/advice/stream?force=false") as resp2:
                    self.assertEqual(resp2.status_code, 200)
                    for line in resp2.iter_lines():
                        if line.startswith("data: "):
                            events2.append(json.loads(line[6:]))

                done_ev2 = next(e for e in events2 if e["type"] == "done")
                self.assertTrue(done_ev2["cached"])
                self.assertEqual(done_ev2["advice"], "<div>Advice OK</div>")
                self.assertEqual(mock_build.call_count, 1)
                self.assertEqual(mock_stream.call_count, 1)

                # 3. Cache invalidation forces regeneration on next non-forced call
                portfolio.invalidate_portfolio_advice_cache(9999)
                events3 = []
                with client.stream("GET", "/api/v1/portfolio/advice/stream?force=false") as resp3:
                    self.assertEqual(resp3.status_code, 200)
                    for line in resp3.iter_lines():
                        if line.startswith("data: "):
                            events3.append(json.loads(line[6:]))

                done_ev3 = next(e for e in events3 if e["type"] == "done")
                self.assertFalse(done_ev3["cached"])
                self.assertEqual(mock_build.call_count, 2)
                self.assertEqual(mock_stream.call_count, 2)
            finally:
                app.dependency_overrides.clear()
                portfolio.invalidate_portfolio_advice_cache(9999)

    def test_fetch_portfolio_price_trends_uses_db_first(self):
        today = date.today()
        ohlcv_rows = [
            {
                "ticker": "NVDA",
                "date": today - timedelta(days=40 - i),
                "open": 120.0 + i * 0.2,
                "high": 122.0 + i * 0.2,
                "low": 119.0 + i * 0.2,
                "close": 121.0 + i * 0.2,
                "volume": 1000000 + i * 1000,
            }
            for i in range(41)
        ]
        fund_rows = [
            {
                "ticker": "NVDA",
                "pe_ratio": 32.5,
                "debt_to_equity": 15.0,
                "price_to_book": 20.0,
                "operating_margin": 0.62,
                "eps_growth": 0.45,
                "ev_ebitda": 28.0,
                "roe": 0.85,
            }
        ]

        mock_cur = MagicMock()
        mock_cur.fetchall.side_effect = [ohlcv_rows, fund_rows]
        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cur

        with patch("backend.app.routers.portfolio.fetch_current_prices", return_value={"NVDA": 130.0}), \
             patch("backend.app.routers.portfolio.get_db_connection_dict", return_value=mock_conn), \
             patch("backend.app.routers.portfolio.yf.Ticker") as mock_yf:
            trends = portfolio.fetch_portfolio_price_trends(["NVDA"])

        mock_yf.assert_not_called()
        self.assertIn("NVDA", trends)
        self.assertEqual(trends["NVDA"]["current_price"], 130.0)
        self.assertEqual(trends["NVDA"]["fundamental_analysis"]["pe_ratio"], 32.5)
        self.assertGreaterEqual(trends["NVDA"]["technical_analysis"]["execution_bounds"]["risk_reward_ratio"], 2.49)


if __name__ == "__main__":
    unittest.main()
