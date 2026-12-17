import sys
import unittest
from datetime import datetime, date, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

root_dir = Path(__file__).resolve().parents[1]
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))


class TestStartupFixes(unittest.TestCase):
    def test_ssl_setup_creates_combined_bundle_and_sets_env(self):
        from backend.app.utils import ssl_setup

        if sys.platform != "win32":
            self.assertIsNone(ssl_setup.ensure_windows_ssl_bundle())
            return

        bundle = ssl_setup.ensure_windows_ssl_bundle()
        self.assertIsNotNone(bundle)
        self.assertTrue(Path(bundle).exists())
        self.assertGreater(Path(bundle).stat().st_size, 10000)

    def test_earnings_calendar_filters_non_equities(self):
        from backend.app.services.earnings_calendar import _is_equity_for_earnings, _fetch_earnings_date_yf

        self.assertTrue(_is_equity_for_earnings("AAPL"))
        self.assertTrue(_is_equity_for_earnings("NVDA"))
        self.assertFalse(_is_equity_for_earnings("KAITO-USD"))
        self.assertFalse(_is_equity_for_earnings("GC=F"))
        self.assertFalse(_is_equity_for_earnings("EURUSD=X"))
        self.assertFalse(_is_equity_for_earnings("^VIX"))
        self.assertIsNone(_fetch_earnings_date_yf("KAITO-USD"))

    def test_performance_evaluator_skips_unclosed_weekend_and_marks_stale_unresolvable(self):
        from backend.app.analytics import performance_evaluator

        mock_cur = MagicMock()
        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cur

        now = datetime(2026, 11, 23, 6, 0, tzinfo=timezone.utc)  # Mon 01:00 ET (before close)
        recent_sunday_signal = (1, "XLP", "BUY", 75.0, 80.0, 72.0, "PENDING", datetime(2026, 11, 12, 12, 0, tzinfo=timezone.utc))
        stale_signal = (2, "CWAN", "BUY", 20.0, 25.0, 18.0, "PENDING", datetime(2026, 7, 1, 12, 0, tzinfo=timezone.utc))

        # 1st execute: fetch signals; then per-signal hold_days / ohlcv / db_price / update
        mock_cur.fetchall.side_effect = [
            [recent_sunday_signal, stale_signal],
            [],  # ohlcv for stale_signal
        ]
        mock_cur.fetchone.side_effect = [
            None,  # hold_days for recent_sunday_signal (10 -> 2026-11-22 Sun -> shifts to Mon 23, skipped!)
            None,  # hold_days for stale_signal
            None,  # fetch_eval_price_db for stale_signal
        ]

        class FixedDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return now.astimezone(tz) if tz else now.replace(tzinfo=None)

        with patch.object(performance_evaluator, "datetime", FixedDatetime), \
             patch.object(performance_evaluator, "fetch_eval_price_online", return_value=None) as mock_online:
            res = performance_evaluator.evaluate_past_signals(conn=mock_conn)

        self.assertEqual(res, 0)
        # Only stale_signal should have queried yfinance; recent Sunday signal was skipped before US Mon close
        mock_online.assert_called_once()
        sql_calls = [str(c.args[0]) for c in mock_cur.execute.call_args_list]
        self.assertTrue(any("UNRESOLVABLE" in s for s in sql_calls))

    def test_signal_fusion_live_feedback_ignores_unresolvable(self):
        from backend.app.analytics import signal_fusion

        mock_cur = MagicMock()
        mock_cur.fetchall.return_value = [("SUCCESSFUL",), ("FAILED",)]
        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cur

        score = signal_fusion.get_ticker_live_feedback("NVDA", conn=mock_conn)
        self.assertEqual(score, 50.0)
        executed_sql = mock_cur.execute.call_args.args[0]
        self.assertIn("IN ('SUCCESSFUL', 'FAILED')", executed_sql)

    def test_stat_arb_apu_ensures_dynamic_pair_tickers_in_niche_assets(self):
        from backend.app.analytics import stat_arb_apu

        mock_cur = MagicMock()
        mock_cur.fetchone.return_value = None
        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cur

        dyn_pair = {"ticker1": "NVDA", "ticker2": "AMPH", "cluster": "DYNAMIC_PAIR", "pair_name": "NVDA/AMPH"}
        opp = {
            "ticker1": "NVDA", "ticker2": "AMPH", "pair_name": "NVDA/AMPH", "cluster": "DYNAMIC_PAIR",
            "signal": "LONG_SPREAD", "z_score": -2.1, "status": "OPEN", "mean_spread": 0.0,
            "current_spread": -0.5, "conviction": "MODERATE", "hedge_ratio": 1.0,
            "half_life_bars": 12, "adf_t_stat": -3.5, "correlation": 0.85,
            "sentiment_t1": 0.2, "sentiment_t2": -0.1, "sentiment_delta": 0.3, "rationale": "test",
        }

        with patch.object(stat_arb_apu, "APU_PAIRS", []), \
             patch.object(stat_arb_apu, "get_db_connection", return_value=mock_conn), \
             patch.object(stat_arb_apu, "fetch_sentiment_scores", return_value={}), \
             patch.object(stat_arb_apu, "fetch_active_war_rig_signals", return_value={}), \
             patch.object(stat_arb_apu.StatArbAPU, "discover_dynamic_pairs", return_value=[dyn_pair]), \
             patch.object(stat_arb_apu.StatArbAPU, "evaluate_pair", return_value=opp):
            res = stat_arb_apu.StatArbAPU.run_master_scan()

        self.assertEqual(len(res), 1)
        sqls = [str(c.args[0]) for c in mock_cur.execute.call_args_list]
        self.assertTrue(any("mimir_niche_assets" in s for s in sqls))
        self.assertTrue(any("INSERT INTO" in s and "mimir_pair_signals" in s for s in sqls))


if __name__ == "__main__":
    unittest.main()
