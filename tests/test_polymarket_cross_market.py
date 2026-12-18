# tests/test_polymarket_cross_market.py
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from backend.app.analytics.polymarket_edge_engine import parse_price_target
from backend.app.analytics.polymarket_cross_market import (
    POLYMARKET_MT5_MAGIC,
    PolymarketMT5ExecutionLog,
    classify_macro_regime,
    compute_fomc_distribution,
    execute_polymarket_signal_on_mt5,
    parse_fomc_rate_bucket,
)


class TestPolymarketCrossMarket(unittest.TestCase):
    def test_parse_price_target_handles_spx_and_gold_low_high_formats(self):
        self.assertEqual(
            parse_price_target("Will S&P 500 (SPX) hit $6,200 (LOW) in December?"),
            ("TOUCH_DOWN", 6200.0),
        )
        self.assertEqual(
            parse_price_target("Will Gold (GC) hit (HIGH) $5,000 by end of December?"),
            ("TOUCH_UP", 5000.0),
        )
        self.assertEqual(
            parse_price_target("Will Gold (GC) dip to (LOW) $3,000 by end of December?"),
            ("TOUCH_DOWN", 3000.0),
        )

    def test_parse_fomc_rate_bucket(self):
        self.assertEqual(
            parse_fomc_rate_bucket("Will the Fed increase interest rates by 25 bps after the January 2027 meeting?"),
            25,
        )
        self.assertEqual(
            parse_fomc_rate_bucket("Will there be no change in Fed interest rates after the January 2027 meeting?"),
            0,
        )
        self.assertEqual(
            parse_fomc_rate_bucket("Will the Fed decrease interest rates by 50+ bps after the January 2027 meeting?"),
            -50,
        )
        self.assertIsNone(parse_fomc_rate_bucket("Will Bitcoin reach $100,000?"))

    def test_fomc_distribution_and_macro_regime(self):
        buckets = [
            {"bps": 25, "yes_prob": 0.80, "delta_24h": 0.20, "volume": 5_000_000},
            {"bps": 0, "yes_prob": 0.18, "delta_24h": -0.18, "volume": 4_000_000},
            {"bps": -25, "yes_prob": 0.02, "delta_24h": -0.02, "volume": 2_000_000},
        ]
        dist = compute_fomc_distribution(buckets)
        self.assertAlmostEqual(dist["expected_bps"], 19.5, places=1)
        self.assertAlmostEqual(dist["delta_24h_bps"], 5.5, places=1)
        self.assertAlmostEqual(dist["hawkish_prob"], 0.80, places=2)

        regime = classify_macro_regime(dist["expected_bps"], dist["delta_24h_bps"], recession_prob=0.10)
        self.assertEqual(regime["regime"], "HAWKISH_SHOCK")
        self.assertEqual(regime["gold_bias"], "BEARISH")
        self.assertEqual(regime["spx_bias"], "BEARISH")

    def test_mt5_bridge_dry_run_and_live_guards(self):
        fake_info = SimpleNamespace(
            volume_min=0.01,
            volume_max=10.0,
            volume_step=0.01,
            trade_tick_size=0.01,
            trade_tick_value=0.01,
        )
        fake_tick = SimpleNamespace(bid=140.0, ask=140.1)
        fake_mt5 = SimpleNamespace(
            symbol_info=lambda sym: fake_info,
            symbol_info_tick=lambda sym: fake_tick,
        )

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "pm_mt5_log.json"
            with patch("backend.app.integration.mt5_executor.initialize_mt5", return_value=True), \
                 patch("backend.app.integration.mt5_executor.resolve_broker_symbol", return_value="NVDA.US"), \
                 patch("backend.app.integration.mt5_executor.get_mt5_positions", return_value=[]), \
                 patch("backend.app.integration.mt5_executor.LIVE_TRADING_ENABLED", False), \
                 patch("backend.app.integration.mt5_executor.mt5", fake_mt5):
                # Dry-run succeeds even when LIVE_TRADING_ENABLED is False
                res_dry = execute_polymarket_signal_on_mt5(
                    mt5_symbol="NVDA.US",
                    action="SELL",
                    sl_pct=4.0,
                    tp_pct=6.0,
                    risk_usd=25.0,
                    dry_run=True,
                    source_edge="EDGE4",
                    log_path=log_path,
                )
                self.assertTrue(res_dry["success"])
                self.assertTrue(res_dry["ready_to_execute"])
                self.assertEqual(res_dry["preview"]["broker_symbol"], "NVDA.US")
                self.assertEqual(res_dry["preview"]["magic"], POLYMARKET_MT5_MAGIC)
                self.assertTrue(res_dry["preview"]["comment"].startswith("PM_"))

                # Live mode must block when LIVE_TRADING_ENABLED is False
                res_blocked = execute_polymarket_signal_on_mt5(
                    mt5_symbol="NVDA.US",
                    action="SELL",
                    sl_pct=4.0,
                    tp_pct=6.0,
                    dry_run=False,
                    source_edge="EDGE4",
                    log_path=log_path,
                )
                self.assertFalse(res_blocked["success"])
                self.assertIn("LIVE_TRADING_ENABLED", res_blocked["message"])

            # Live execution with LIVE_TRADING_ENABLED=True dispatches order and activates cooldown
            with patch("backend.app.integration.mt5_executor.initialize_mt5", return_value=True), \
                 patch("backend.app.integration.mt5_executor.resolve_broker_symbol", return_value="NVDA.US"), \
                 patch("backend.app.integration.mt5_executor.get_mt5_positions", return_value=[]), \
                 patch("backend.app.integration.mt5_executor.LIVE_TRADING_ENABLED", True), \
                 patch("backend.app.integration.mt5_executor.mt5", fake_mt5), \
                 patch(
                     "backend.app.integration.mt5_executor.send_mt5_order",
                     return_value={"success": True, "ticket": 999001, "symbol": "NVDA.US", "volume": 0.1, "price": 140.0, "message": "OK"},
                 ) as mock_send:
                res_live = execute_polymarket_signal_on_mt5(
                    mt5_symbol="NVDA.US",
                    action="SELL",
                    sl_pct=4.0,
                    tp_pct=6.0,
                    lot_size=0.1,
                    dry_run=False,
                    source_edge="EDGE4",
                    log_path=log_path,
                )
                self.assertTrue(res_live["success"])
                mock_send.assert_called_once()
                kwargs = mock_send.call_args.kwargs
                self.assertEqual(kwargs["magic"], POLYMARKET_MT5_MAGIC)
                self.assertEqual(kwargs["action"], "OPEN_SHORT")
                self.assertTrue(kwargs["comment"].startswith("PM_"))

                # Immediate second execution should be blocked by cooldown guard
                res_cd = execute_polymarket_signal_on_mt5(
                    mt5_symbol="NVDA.US",
                    action="SELL",
                    sl_pct=4.0,
                    tp_pct=6.0,
                    lot_size=0.1,
                    dry_run=False,
                    source_edge="EDGE4",
                    log_path=log_path,
                )
                self.assertFalse(res_cd["success"])
                self.assertIn("Cooldown guard", res_cd["message"])


if __name__ == "__main__":
    unittest.main()
