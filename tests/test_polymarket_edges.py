# tests/test_polymarket_edges.py
import tempfile
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from backend.app.analytics.polymarket_edge_engine import (
    PolymarketPaperLedger,
    get_nyse_holidays,
    is_buy_blocked_by_polymarket,
    is_nyse_trading_day,
    parse_price_target,
    prob_normal,
    prob_student_t_mc,
    remaining_nyse_trading_days,
    scan_edge3_crypto_buy_no,
    scan_edge4_equity_bearish,
)


def test_nyse_weekend_and_holiday_calendar():
    # Weekends
    assert is_nyse_trading_day(date(2026, 12, 12)) is False  # Saturday
    assert is_nyse_trading_day(date(2026, 12, 13)) is False  # Sunday
    assert is_nyse_trading_day(date(2026, 12, 10)) is True   # Thursday

    # Major 2026 NYSE holidays
    hols = get_nyse_holidays(2026)
    assert date(2026, 1, 1) in hols     # New Year's Day
    assert date(2026, 1, 19) in hols    # MLK Day
    assert date(2026, 4, 3) in hols     # Good Friday 2026
    assert date(2026, 7, 3) in hols     # July 4th (Saturday -> observed Fri July 3)
    assert date(2026, 11, 26) in hols   # Thanksgiving 2026
    assert date(2026, 12, 25) in hols   # Christmas 2026

    assert is_nyse_trading_day(date(2026, 12, 25)) is False
    # Remaining NYSE days across Christmas week (Dec 24 Thu -> Dec 28 Mon = 2 trading days: Dec 24 & Dec 28)
    assert remaining_nyse_trading_days(date(2026, 12, 24), date(2026, 12, 28), include_start=True) == 2


def test_parse_price_target():
    assert parse_price_target("Will Bitcoin reach $100,000 by December 31?") == ("TOUCH_UP", 100000.0)
    assert parse_price_target("Will Bitcoin dip to $60,000 in December?") == ("TOUCH_DOWN", 60000.0)
    assert parse_price_target("Will NVIDIA (NVDA) close above $190 end of February?") == ("ABOVE", 190.0)
    assert parse_price_target("Will Tesla (TSLA) finish below $350?") == ("BELOW", 350.0)
    # Ambiguous / range / non-price rejected
    assert parse_price_target("Will Ethereum be between $3000 and $3100?") == (None, None)
    assert parse_price_target("Will Apple beat Q4 earnings EPS?") == (None, None)


def test_student_t_heavier_tails_and_one_touch_gt_above():
    # For a far-OTM 3.5-sigma target, Student-t(3.5) must assign higher tail probability than Normal
    S, K, sig, d_rem = 100.0, 125.0, 0.02, 10
    p_n = prob_normal(S, K, sig, d_rem, "ABOVE")
    p_t = prob_student_t_mc(S, K, sig, 3.5, d_rem, "ABOVE", n_paths=10000, seed=7)
    assert p_t > p_n

    # Touch probability must exceed finish-above probability for same strike/horizon
    p_above = prob_student_t_mc(100.0, 108.0, 0.025, 4.0, 10, "ABOVE", n_paths=5000, seed=7)
    p_touch = prob_student_t_mc(100.0, 108.0, 0.025, 4.0, 10, "TOUCH_UP", n_paths=5000, seed=7)
    assert p_touch > p_above * 1.4

    # Already past barrier -> 1.0 immediately
    assert prob_student_t_mc(105.0, 100.0, 0.02, 4.0, 10, "TOUCH_UP") == 1.0
    assert prob_student_t_mc(95.0, 100.0, 0.02, 4.0, 10, "TOUCH_DOWN") == 1.0


def test_edge4_blocks_on_weekend_and_vetoes_on_bearish_active_day():
    # Historical backtest mode must always bypass live Polymarket veto
    blocked, _ = is_buy_blocked_by_polymarket("NVDA", as_of_date=date(2026, 6, 1))
    assert blocked is False

    # Unsupported ticker -> fail-open (not blocked)
    blocked, _ = is_buy_blocked_by_polymarket("XOM")
    assert blocked is False

    # Weekend -> Edge 4 returns closed status and never vetoes
    with patch("backend.app.analytics.polymarket_edge_engine.is_nyse_trading_day", return_value=False):
        res = scan_edge4_equity_bearish(force_refresh=True)
        assert res["nyse_active_day"] is False
        assert res["status"] == "MARKET_CLOSED_WEEKEND_OR_HOLIDAY"
        assert res["vetoed_tickers"] == []
        blocked, _ = is_buy_blocked_by_polymarket("NVDA")
        assert blocked is False

    # Active NYSE day with bearish dislocation <= -8% -> War Rig BUY is VETOED
    fake_scan = {
        "nyse_active_day": True,
        "assets": {
            "NVDA": {"war_rig_buy_veto": True, "bull_disloc_pct": -11.4, "n_markets": 3},
            "AAPL": {"war_rig_buy_veto": False, "bull_disloc_pct": +2.1, "n_markets": 2},
        },
    }
    with patch("backend.app.analytics.polymarket_edge_engine.is_nyse_trading_day", return_value=True), \
         patch("backend.app.analytics.polymarket_edge_engine.scan_edge4_equity_bearish", return_value=fake_scan):
        b_nvda, reason = is_buy_blocked_by_polymarket("NVDA")
        b_aapl, _ = is_buy_blocked_by_polymarket("AAPL")
        assert b_nvda is True
        assert "-11.40%" in reason
        assert b_aapl is False


def test_edge3_cohort_risk_cap_and_parabolic_warning():
    today_utc = date.today()
    fake_markets = [
        {
            "market_id": "m1", "asset": "BTC", "yf_ticker": "BTC-USD", "ctype": "TOUCH_UP",
            "strike": 130000.0, "start_date": date(2026, 12, 1), "end_date": date(2026, 12, 20),
            "age_days": 9, "volume": 200000.0, "yes_token": "tok1", "slug": "btc-130k",
            "question": "Will Bitcoin reach $130,000 in December?",
        },
        {
            "market_id": "m2", "asset": "BTC", "yf_ticker": "BTC-USD", "ctype": "TOUCH_UP",
            "strike": 140000.0, "start_date": date(2026, 12, 1), "end_date": date(2026, 12, 20),
            "age_days": 9, "volume": 150000.0, "yes_token": "tok2", "slug": "btc-140k",
            "question": "Will Bitcoin reach $140,000 in December?",
        },
    ]
    recent_df = pd.DataFrame(
        {"High": [96000.0], "Low": [94000.0], "Close": [95000.0]},
        index=pd.to_datetime(["2026-12-09"]),
    )
    fake_stats = {
        "ticker": "BTC-USD", "spot": 95000.0, "sigma_60d": 0.022, "sigma_14d": 0.036,
        "vol_expansion_ratio": 1.64, "ret_7d_pct": 16.5, "nu": 3.6, "atr_14": 2500.0,
        "next_earnings_date": None, "recent_df": recent_df,
    }
    fake_book = {"yes_bid": 0.34, "yes_ask": 0.36, "yes_mid": 0.35, "no_bid": 0.64, "no_ask": 0.66, "spread": 0.02}

    with patch("backend.app.analytics.polymarket_edge_engine.discover_active_price_markets", return_value=fake_markets), \
         patch("backend.app.analytics.polymarket_edge_engine.fetch_underlying_stats", return_value=fake_stats), \
         patch("backend.app.analytics.polymarket_edge_engine.fetch_clob_book_snapshot", return_value=fake_book):
        res = scan_edge3_crypto_buy_no(force_refresh=True)
        assert res["actionable_count"] == 2
        assert res["cohorts_active"] == 1
        # Parabolic breakout warning cuts 5% cohort cap in half (2.5%), split across 2 strikes -> 1.25% each
        for sig in res["actionable_signals"]:
            assert sig["parabolic_warning"] is True
            assert sig["recommended_action"] == "BUY_NO_REDUCED_SIZE"
            assert sig["cohort_risk_cap_pct"] == 2.5
            assert sig["per_trade_risk_pct"] == 1.25


def test_paper_ledger_dedup_and_cooldown(tmp_path):
    ledger = PolymarketPaperLedger(path=tmp_path / "ledger.json")
    e3_sig = [{
        "market_id": "m100", "asset": "BTC", "cohort": "BTC_2026-12", "question": "BTC 120k?",
        "ctype": "TOUCH_UP", "strike": 120000.0, "spot": 95000.0, "end_date": "2026-12-31",
        "recommended_action": "BUY_NO", "no_ask": 0.70, "yes_mid": 0.29, "p_student_t": 0.12,
        "exec_edge_no": 0.18, "per_trade_risk_pct": 2.5, "parabolic_warning": False,
    }]
    assert len(ledger.record_edge3_signals(e3_sig)) == 1
    assert len(ledger.record_edge3_signals(e3_sig)) == 0  # Deduplicated by market_id

    e4_sig = [{
        "ticker": "NVDA", "mt5_symbol_hint": "NVDA.US", "ny_date": date.today().isoformat(),
        "entry_reference_price": 180.0, "stop_loss": 190.0, "target_price": 165.0,
        "bull_disloc_pct": -12.5, "in_earnings_window": False,
    }]
    assert len(ledger.record_edge4_signals(e4_sig)) == 1
    assert len(ledger.record_edge4_signals(e4_sig)) == 0  # Blocked by 7-day cooldown


if __name__ == "__main__":
    test_nyse_weekend_and_holiday_calendar()
    test_parse_price_target()
    test_student_t_heavier_tails_and_one_touch_gt_above()
    test_edge4_blocks_on_weekend_and_vetoes_on_bearish_active_day()
    test_edge3_cohort_risk_cap_and_parabolic_warning()
    with tempfile.TemporaryDirectory() as td:
        test_paper_ledger_dedup_and_cooldown(Path(td))
    print("ALL 6 POLYMARKET EDGE UNIT TESTS PASSED!")
