# tests/test_oracle_isolation.py
import json
import unittest
from unittest.mock import MagicMock, patch

from backend.app.analytics import financial_skills
from backend.app.routers import research
from backend.app.sentiment import agent_tools


class TestOracleUserIsolation(unittest.TestCase):
    def test_query_portfolio_filters_user_and_manual_source(self):
        mock_cur = MagicMock()
        mock_cur.fetchall.return_value = []
        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cur

        with patch.object(agent_tools, "get_db_connection", return_value=mock_conn):
            agent_tools.query_portfolio(ticker="NVDA", user_id=42)

        sql, params = mock_cur.execute.call_args.args
        self.assertIn("user_id = %s", sql)
        self.assertIn("source IS NULL OR source = 'MANUAL' OR source = ''", sql)
        self.assertNotIn("mimir_paper_portfolio", sql)
        self.assertEqual(params[0], 42)
        self.assertIn("NVDA", params)

    def test_reconcile_portfolio_audit_filters_user_and_manual_source(self):
        mock_cur = MagicMock()
        mock_cur.fetchall.return_value = []
        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cur

        with patch.object(financial_skills, "get_db_connection_dict", return_value=mock_conn):
            res = json.loads(agent_tools.execute_oracle_tool("reconcile_portfolio_audit", {"_user_id": 99}))

        self.assertEqual(res["status"], "CLEAN")
        sql, params = mock_cur.execute.call_args.args
        self.assertIn("user_id = %s", sql)
        self.assertIn("source IS NULL OR source = 'MANUAL' OR source = ''", sql)
        self.assertEqual(params, (99,))

    def test_edit_message_and_regenerate_forwards_user_id_and_checks_ownership(self):
        mock_cur = MagicMock()
        mock_cur.fetchone.side_effect = [
            {"user_id": 42},
            {"id": 10, "created_at": "2026-11-20T00:00:00Z"},
        ]
        mock_cur.fetchall.return_value = [
            {"role": "user", "content": "Check my real portfolio"}
        ]
        mock_db = MagicMock()
        mock_db.cursor.return_value = mock_cur

        captured_tool_args = []

        def fake_llm(messages, **kwargs):
            if len(captured_tool_args) == 0:
                return {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_audit",
                            "function": {"name": "reconcile_portfolio_audit", "arguments": "{}"},
                        }
                    ],
                }
            return {"role": "assistant", "content": "Audit clean."}

        def fake_tool(name, args):
            captured_tool_args.append((name, dict(args)))
            return '{"status":"CLEAN"}'

        with patch.object(research, "send_chat_completion", side_effect=fake_llm), \
             patch.object(research, "execute_oracle_tool", side_effect=fake_tool):
            res = research.edit_message_and_regenerate(
                session_id="sess-42",
                message_id="10",
                payload=research.MessageEditRequest(content="Check my real portfolio"),
                db=mock_db,
                current_user={"id": 42},
            )

        self.assertEqual(res["content"], "Audit clean.")
        self.assertEqual(captured_tool_args[0][0], "reconcile_portfolio_audit")
        self.assertEqual(captured_tool_args[0][1]["_user_id"], 42)


if __name__ == "__main__":
    unittest.main()
