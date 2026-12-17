# tests/test_discord_bot.py
import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from backend.app.routers import portfolio
from backend.app.services import copilot_allocator, discord_bot
from backend.app.services.discord_formatter import chunk_discord_message, format_for_discord


class TestDiscordFormatter(unittest.TestCase):
    def test_narrow_table_wrapped_in_monospace_block(self):
        md = (
            "Here is your snapshot:\n\n"
            "| Metric | Value |\n"
            "|:---|---:|\n"
            "| P/E | 22.4 |\n"
            "| EV/EBITDA | 14.1 |\n"
        )
        formatted = format_for_discord(md)
        self.assertIn("```text", formatted)
        self.assertIn("P/E       | 22.4", formatted)
        self.assertIn("EV/EBITDA | 14.1", formatted)

    def test_wide_table_converted_to_mobile_cards(self):
        md = (
            "| Ticker | Sector | Entry Price | Target Price | Stop Loss | Rationale |\n"
            "|---|---|---|---|---|---|\n"
            "| NVDA | Technology | $130.00 | $165.00 | $122.00 | AI server demand accelerating sharply |\n"
        )
        formatted = format_for_discord(md)
        self.assertNotIn("```text", formatted)
        self.assertIn("• **NVDA**", formatted)
        self.assertIn("**Sector:** Technology", formatted)
        self.assertIn("**Target Price:** $165.00", formatted)

    def test_chunk_discord_message_preserves_code_fences_and_caps_length(self):
        big_code_rows = "\n".join(f"ROW_{i:03d} | ${100 + i}.00 | +{i % 15}.5%" for i in range(180))
        md = f"## Analysis\n\n```text\n{big_code_rows}\n```\n\nClosing summary paragraph."
        chunks = chunk_discord_message(md, max_len=1900)
        self.assertGreater(len(chunks), 2)
        for ch in chunks:
            self.assertLessEqual(len(ch), 1900)
            # Every chunk must have balanced ``` fences
            self.assertEqual(ch.count("```") % 2, 0)
        self.assertIn("ROW_000", chunks[0])
        self.assertIn("ROW_179", "".join(chunks))
        self.assertIn("Closing summary paragraph.", chunks[-1])


class TestDiscordTradeParsingAndExecution(unittest.TestCase):
    def test_parse_trade_shorthand_variants(self):
        self.assertEqual(
            discord_bot.parse_trade_shorthand("buy 5 NVDA @ 135.50"),
            {"kind": "trade", "action": "BUY", "ticker": "NVDA", "quantity": 5.0, "price": 135.5},
        )
        self.assertEqual(
            discord_bot.parse_trade_shorthand("sell NVDA 2.5 142"),
            {"kind": "trade", "action": "SELL", "ticker": "NVDA", "quantity": 2.5, "price": 142.0},
        )
        self.assertEqual(
            discord_bot.parse_trade_shorthand("buy 10 $AAPL"),
            {"kind": "trade", "action": "BUY", "ticker": "AAPL", "quantity": 10.0, "price": None},
        )
        self.assertEqual(
            discord_bot.parse_trade_shorthand("cash 5000"),
            {"kind": "drypowder", "mode": "set", "amount": 5000.0},
        )
        self.assertEqual(
            discord_bot.parse_trade_shorthand("drypowder +1250"),
            {"kind": "drypowder", "mode": "add", "amount": 1250.0},
        )
        self.assertEqual(
            discord_bot.parse_trade_shorthand("dp -500"),
            {"kind": "drypowder", "mode": "withdraw", "amount": 500.0},
        )
        self.assertEqual(discord_bot.parse_trade_shorthand("undo"), {"kind": "undo"})
        self.assertEqual(discord_bot.parse_trade_shorthand("portfolio mu"), {"kind": "portfolio", "ticker": "MU"})
        self.assertIsNone(discord_bot.parse_trade_shorthand("hey what do you think about nvda?"))

    def test_record_manual_transaction_sets_manual_and_invalidates_cache(self):
        mock_cur = MagicMock()
        mock_cur.fetchone.return_value = {
            "id": 77,
            "ticker": "NVDA",
            "order_date": "2026-11-20T16:00:00+07:00",
            "buy_price": 135.5,
            "quantity": 5.0,
            "transaction_type": "BUY",
            "created_at": "2026-11-20T16:00:00+07:00",
            "brokerage_fee": 0.0,
            "regulatory_fee": 0.0,
            "other_fee": 0.0,
        }
        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cur

        with patch.object(portfolio, "get_db_connection_dict", return_value=mock_conn), \
             patch.object(portfolio, "invalidate_portfolio_advice_cache") as mock_inv:
            res = portfolio.record_manual_transaction(
                user_id=1,
                ticker="nvda",
                buy_price=135.5,
                quantity=5.0,
                transaction_type="BUY",
            )

        self.assertEqual(res["id"], 77)
        sql, _ = mock_cur.execute.call_args.args
        self.assertIn("'MANUAL'", sql)
        mock_inv.assert_called_once_with(1)

    def test_record_manual_transaction_rejects_oversell(self):
        mock_cur = MagicMock()
        mock_cur.fetchall.return_value = [{"transaction_type": "BUY", "quantity": 3.0}]
        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cur

        with patch.object(portfolio, "get_db_connection_dict", return_value=mock_conn):
            with self.assertRaises(ValueError) as ctx:
                portfolio.record_manual_transaction(
                    user_id=1,
                    ticker="NVDA",
                    buy_price=140.0,
                    quantity=5.0,
                    transaction_type="SELL",
                )
        self.assertIn("only own 3.0 shares", str(ctx.exception))

    def test_execute_discord_trade_auto_fetches_live_price(self):
        with patch.object(discord_bot, "fetch_current_prices", return_value={"NVDA": 138.25}) as mock_px, \
             patch.object(discord_bot, "record_manual_transaction", return_value={"id": 88, "quantity": 4.0, "buy_price": 138.25}) as mock_rec, \
             patch.object(discord_bot, "get_portfolio", return_value={"holdings": {"NVDA": {"quantity": 4.0, "avg_buy_price": 138.25, "current_value": 553.0, "profit_loss": 0.0, "profit_loss_pct": 0.0}}}):
            res = discord_bot.execute_discord_trade(user_id=1, action="BUY", ticker="NVDA", quantity=4.0, price=None)

        mock_px.assert_called_once_with(["NVDA"])
        mock_rec.assert_called_once()
        self.assertEqual(res["price"], 138.25)
        self.assertEqual(res["price_source"], "live")

    def test_set_user_dry_powder_updates_cash_and_total_budget(self):
        mock_cur = MagicMock()
        mock_cur.fetchone.return_value = (2000.0,)
        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cur

        with patch.object(copilot_allocator, "get_user_portfolio_state", return_value={"invested_value": 10000.0}):
            res = copilot_allocator.set_user_dry_powder(user_id=1, amount=500.0, mode="add", conn=mock_conn)

        self.assertEqual(res["previous_dry_powder"], 2000.0)
        self.assertEqual(res["dry_powder"], 2500.0)
        self.assertEqual(res["total_budget"], 12500.0)
        with self.assertRaises(ValueError):
            copilot_allocator.set_user_dry_powder(user_id=1, amount=3000.0, mode="withdraw", conn=mock_conn)


class TestDiscordBotAuthAndOracleThreads(unittest.TestCase):
    def test_resolve_mimir_user_by_discord_id(self):
        mock_cur = MagicMock()
        mock_cur.fetchone.side_effect = [None, {"id": 1, "username": "admin", "discord_id": "123456"}]
        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cur

        with patch.object(discord_bot, "get_db_connection_dict", return_value=mock_conn):
            self.assertIsNone(discord_bot.resolve_mimir_user_by_discord_id("999999"))
            user = discord_bot.resolve_mimir_user_by_discord_id("123456")
            self.assertEqual(user["id"], 1)

    def test_get_or_create_thread_session_reuses_and_creates(self):
        mock_cur = MagicMock()
        mock_cur.fetchone.side_effect = [{"session_id": "existing-sess"}, None]
        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cur

        with patch.object(discord_bot, "ensure_discord_threads_table"), \
             patch.object(discord_bot, "get_db_connection_dict", return_value=mock_conn):
            s1 = discord_bot.get_or_create_thread_session("th-1", 1, "Topic 1")
            self.assertEqual(s1, "existing-sess")

            s2 = discord_bot.get_or_create_thread_session("th-2", 1, "Topic 2")
            self.assertNotEqual(s2, "existing-sess")
            self.assertGreaterEqual(mock_cur.execute.call_count, 4)

    def test_send_oracle_reply_chunks_sends_all_parts(self):
        long_reply = "\n\n".join(f"Paragraph {i}: " + ("A" * 180) for i in range(25))
        fake_channel = MagicMock()
        fake_channel.send = AsyncMock()
        fake_reply_msg = MagicMock()
        fake_reply_msg.reply = AsyncMock()

        asyncio.run(
            discord_bot._send_oracle_reply_chunks(
                fake_channel,
                long_reply,
                title_hint="Test_Report",
                reply_to=fake_reply_msg,
            )
        )
        self.assertEqual(fake_reply_msg.reply.await_count, 1)
        self.assertGreaterEqual(fake_channel.send.await_count, 2)


if __name__ == "__main__":
    unittest.main()
