import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

root_dir = Path(__file__).resolve().parents[1]
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))


def test_war_rig_calculate_ihmr_handles_dict_chain_and_post_earnings_bar():
    from backend.app.analytics.war_rig_engine import calculate_ihmr, WAR_RIG_CONVICTION_THRESHOLD
    from backend.app.analytics.options_data import OptionsChain, OptionContract

    assert WAR_RIG_CONVICTION_THRESHOLD == 78.0

    eval_d = date(2026, 11, 1)
    ed = date(2026, 8, 1)
    exp = date(2026, 11, 20)

    mock_cur = MagicMock()
    mock_cur.fetchall.side_effect = [
        [(ed,)],
        [
            (date(2026, 7, 29), 99.0),
            (date(2026, 7, 30), 100.0),
            (date(2026, 7, 31), 100.0),
            (date(2026, 8, 1), 100.0),
            (date(2026, 8, 2), 108.0),  # +8% post-earnings move on ed+1
        ],
    ]

    chain = OptionsChain(
        ticker="AAPL",
        underlying_price=100.0,
        expirations=[exp],
        calls={
            exp: [
                OptionContract(
                    strike=100.0, bid=2.9, ask=3.1, mid=3.0, last=3.0,
                    volume=500, open_interest=1000, implied_volatility=0.30,
                    in_the_money=False, days_to_expiry=19, contract_symbol="AAPL_C100",
                )
            ]
        },
        puts={
            exp: [
                OptionContract(
                    strike=100.0, bid=2.9, ask=3.1, mid=3.0, last=3.0,
                    volume=500, open_interest=1000, implied_volatility=0.30,
                    in_the_money=False, days_to_expiry=19, contract_symbol="AAPL_P100",
                )
            ]
        },
        fetched_at=datetime.now(timezone.utc),
    )

    mock_svc = MagicMock()
    mock_svc.fetch_chain.return_value = chain

    with patch("backend.app.analytics.options_data.get_options_service", return_value=mock_svc):
        ihmr, implied_pct, hist_pct, status, rec = calculate_ihmr(mock_cur, "AAPL", eval_d, 100.0)
        assert hist_pct == 8.0
        assert implied_pct == 6.0  # (3.0 + 3.0) / 100 * 100
        assert ihmr == 0.75


def test_war_rig_nitrous_parses_earnings_and_revalues_credit_and_protective_put():
    from backend.app.analytics.war_rig_nitrous import (
        NitrousBridgeInput,
        execute_paper_options_order,
        revalue_open_options_positions,
    )

    sig = {
        "ticker": "NVDA",
        "trigger_price": 120.0,
        "target_price": 140.0,
        "stop_loss": 112.0,
        "conviction_score": 0.85,
        "cylinder_details": {
            "c2": {
                "pre_earnings": {"earnings_date": "2026-12-10", "days_until": 9}
            }
        },
    }
    inp = NitrousBridgeInput.from_signal_dict(sig)
    assert inp.earnings_date == date(2026, 12, 10)
    assert inp.days_until_earnings == 9

    # execute_paper_options_order accepts mode / expiration / net_debit_or_credit
    mock_cur = MagicMock()
    mock_cur.fetchone.return_value = (101,)
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cur

    res = execute_paper_options_order(
        {
            "ticker": "NVDA",
            "mode": "MODE_B_IV_CRUSH_HARVEST",
            "expiration": "2026-12-18",
            "dte": 25,
            "legs": [],
            "net_debit_or_credit": 1.50,
            "max_profit": 150.0,
            "max_loss": 350.0,
            "breakeven": 113.5,
        },
        underlying_price=120.0,
        conn=mock_conn,
    )
    assert res["success"] is True
    assert res["strategy"] == "MODE_B_IV_CRUSH_HARVEST"
    assert res["net_premium"] == 1.50

    # revalue_open_options_positions: protective put should NOT stop out on -6% drop,
    # and bull put credit spread gains when underlying rises
    exp_future = (datetime.now(timezone.utc) + timedelta(days=20)).date()
    mock_cur2 = MagicMock()
    mock_cur2.fetchall.return_value = [
        (
            1, "OPT_PUT", "SPY", "PROTECTIVE_PUT_HEDGE",
            100.0, 2.0, 1, exp_future,
            json.dumps([{"action": "BUY", "contract_type": "put", "strike": 98.0, "premium": 2.0}]),
            1000.0, 200.0, 96.0,
        ),
        (
            2, "OPT_PCS", "AAPL", "BULL_PUT_CREDIT_SPREAD",
            100.0, 1.50, 1, exp_future,
            json.dumps([
                {"direction": "short", "contract_type": "put", "strike": 95.0, "premium": 2.0},
                {"direction": "long", "contract_type": "put", "strike": 90.0, "premium": 0.5},
            ]),
            150.0, 350.0, 93.5,
        ),
    ]
    mock_cur2.fetchone.side_effect = [
        (92.0,),   # SPY dropped -8% -> protective put intrinsic = 6.0 > 2.0 paid!
        (108.0,),  # AAPL rallied +8% -> credit spread close cost shrinks -> profit!
    ]
    mock_conn2 = MagicMock()
    mock_conn2.cursor.return_value = mock_cur2

    summary = revalue_open_options_positions(conn=mock_conn2)
    assert summary["monitored"] == 2
    assert summary["closed_sl"] == 0
    assert summary["closed_tp"] >= 1


def test_casino_recommender_risk_grade_put_spreads_and_unlimited_profit():
    from backend.app.analytics import casino_recommender
    from backend.app.analytics.options_data import OptionsChain, OptionContract

    today = date.today()
    exp = today + timedelta(days=35)
    calls = {
        exp: [
            OptionContract(strike=100.0, bid=4.0, ask=4.2, mid=4.1, last=4.1, volume=200, open_interest=1000, implied_volatility=0.30, in_the_money=False, days_to_expiry=35, contract_symbol="C100"),
            OptionContract(strike=105.0, bid=2.0, ask=2.2, mid=2.1, last=2.1, volume=200, open_interest=1000, implied_volatility=0.30, in_the_money=False, days_to_expiry=35, contract_symbol="C105"),
        ]
    }
    puts = {
        exp: [
            OptionContract(strike=95.0, bid=1.8, ask=2.0, mid=1.9, last=1.9, volume=200, open_interest=1000, implied_volatility=0.30, in_the_money=False, days_to_expiry=35, contract_symbol="P95"),
            OptionContract(strike=100.0, bid=3.8, ask=4.0, mid=3.9, last=3.9, volume=200, open_interest=1000, implied_volatility=0.30, in_the_money=False, days_to_expiry=35, contract_symbol="P100"),
        ]
    }
    chain = OptionsChain(ticker="TEST", underlying_price=100.0, expirations=[exp], calls=calls, puts=puts, fetched_at=datetime.now(timezone.utc))

    signals = casino_recommender.SignalBundle(
        ticker="TEST", sentiment_score=0.6, sentiment_1d=0.5, sentiment_5d=0.4,
        prob_buy=0.80, prob_sell=0.10, rsi=55.0, macd_signal=None, bollinger_pct_b=None,
        iv_rank_value=75.0, historical_vol=0.25, current_iv=0.30, current_price=100.0,
        support=95.0, resistance=105.0, win_rate=60.0, avg_pnl=2.0,
    )

    high_iv_strats = casino_recommender.select_strategies(signals, chain, top_k=5)
    bull_put = next(s for s in high_iv_strats if "Bull Put" in s.name)
    assert bull_put.max_profit > 0
    assert bull_put.max_loss < 0

    # Test low IV (includes Long Call with max_profit = None) doesn't crash rank_strategies
    signals_low = casino_recommender.SignalBundle(
        ticker="TEST", sentiment_score=0.6, sentiment_1d=0.5, sentiment_5d=0.4,
        prob_buy=0.80, prob_sell=0.10, rsi=55.0, macd_signal=None, bollinger_pct_b=None,
        iv_rank_value=20.0, historical_vol=0.25, current_iv=0.30, current_price=100.0,
        support=95.0, resistance=105.0, win_rate=60.0, avg_pnl=2.0,
    )
    low_iv_strats = casino_recommender.select_strategies(signals_low, chain, top_k=5)
    ranked = casino_recommender.rank_strategies(low_iv_strats, signals_low)
    assert len(ranked) >= 2
    assert all(np.isfinite(r.expected_value) for r in ranked)
    assert all(r.risk_grade in ("LOW", "MEDIUM", "HIGH", "EXTREME") for r in ranked)

    # Risk grade differentiates negative max_loss magnitudes
    assert casino_recommender._compute_risk_grade(SimpleNamespace(max_loss=-150.0)) == "LOW"
    assert casino_recommender._compute_risk_grade(SimpleNamespace(max_loss=-500.0)) == "MEDIUM"
    assert casino_recommender._compute_risk_grade(SimpleNamespace(max_loss=-1500.0)) == "HIGH"
    assert casino_recommender._compute_risk_grade(SimpleNamespace(max_loss=None)) == "EXTREME"


def test_kalman_warm_start_prevents_burn_in_spike_and_stat_arb_slice():
    from backend.app.analytics.user_strategies.indicators import KalmanPairEstimator, OUCalibrator, compute_ou_features

    rng = np.random.default_rng(42)
    x = np.cumsum(rng.normal(0.0, 0.01, 100)) + 5.0
    y = 1.2 * x + 0.5 + rng.normal(0.0, 0.005, 100)

    kalman = KalmanPairEstimator(delta=1e-4, R=1e-3)
    alpha, beta, spread, std, z = kalman.fit_series(y, x)
    # No massive t=0 spike (previously ~6.5)
    assert abs(spread[0]) < 0.25
    assert np.all(np.isfinite(z))

    # Pure independent random walks with slow-drift Kalman (delta=1e-6) should NOT produce half_life < 1.0
    kalman_slow = KalmanPairEstimator(delta=1e-6, R=1e-3)
    rw1 = np.cumsum(rng.normal(0.0, 0.02, 100)) + 5.0
    rw2 = np.cumsum(rng.normal(0.0, 0.02, 100)) + 5.0
    _, _, rw_spread, _, _ = kalman_slow.fit_series(rw1, rw2)
    hl = OUCalibrator.half_life(rw_spread[10:])
    assert np.isnan(hl) or hl > 2.0

    # compute_ou_features accepts Series + window kwarg
    s = pd.Series(np.exp(y))
    ou_df = compute_ou_features(s, window=30)
    assert "ou_zscore" in ou_df.columns


def test_quick_strategy_indicators_bong_strats_dedup_and_backtester():
    from backend.app.analytics.user_strategies.quick_strategy import IndicatorHelper
    from backend.app.analytics.user_strategies.static_strategies import DualHedgeStrategy as BackendDualHedge
    from bong_strats.static_strategies import DualHedgeStrategy as BongDualHedge
    import bong_strats.strategy_runner as bong_runner
    from bong_strats.strategies.mean_reversion.ou_mean_reversion import OUMeanReversionStrategy
    from backend.app.analytics import strategy_backtester

    assert BackendDualHedge is BongDualHedge
    assert hasattr(bong_runner, "run_user_strategies")

    dates = pd.date_range("2025-01-01", periods=80, freq="1D")
    df = pd.DataFrame({
        "open": np.linspace(100, 110, 80),
        "high": np.linspace(101, 112, 80),
        "low": np.linspace(99, 108, 80),
        "close": np.linspace(100, 111, 80),
        "volume": np.full(80, 1_000_000.0),
    }, index=dates)

    ind = IndicatorHelper(df)
    atr_s = ind.atr(14)
    ou_s = ind.ou_zscore(lookback=30)
    assert len(atr_s) == 80
    assert len(ou_s) == 80

    ou_strat = OUMeanReversionStrategy()
    assert ou_strat.tick(100.0, {"ou_zscore": -2.5, "rsi_14": 30.0, "atr_14": 1.0}) == ["OPEN_LONG"]
    assert ou_strat.tick(104.0, {"ou_zscore": 0.2, "rsi_14": 55.0, "atr_14": 1.0}) == ["CLOSE_LONG"]

    # Verify strategy_backtester CAGR & 4h periods_per_year
    bars = 504  # 1 full year of 4h equity bars (252 * 2)
    ts = pd.date_range("2024-01-01", periods=bars, freq="4h")
    # Constant +0.1% per bar -> total return ~65.4%, 1 year -> ann_return ~65.4%;
    # Test over 2 years (1008 bars) to verify CAGR != cumulative return
    ts_2y = pd.date_range("2023-01-01", periods=bars * 2, freq="4h")
    df_bt = pd.DataFrame({
        "timestamp": ts_2y,
        "open": 100.0 * (1.0005 ** np.arange(bars * 2)),
        "high": 100.5 * (1.0005 ** np.arange(bars * 2)),
        "low": 99.5 * (1.0005 ** np.arange(bars * 2)),
        "close": 100.0 * (1.0005 ** np.arange(bars * 2)),
        "volume": np.full(bars * 2, 100000.0),
    })

    class AlwaysLongStrat:
        name = "always_long"
        def generate_signals(self, data):
            return pd.Series(1.0, index=data.index)

    with patch.object(strategy_backtester, "load_candles", return_value=df_bt), \
         patch.object(strategy_backtester, "reload_registries", return_value={"always_long": AlwaysLongStrat}):
        bt_res = strategy_backtester.run_strategy_simulation("always_long", "AAPL", timeframe="4h")
        cum_pct = bt_res["chart"][-1]["strategy"]
        ann_ret = bt_res["metrics"]["annualized_return"]
        # Over 2 years, annualized return must be strictly less than cumulative return
        assert ann_ret < cum_pct
        assert ann_ret > 15.0


def test_war_rig_rejects_sub_5_and_unconfirmed_zero_sentiment_earnings():
    from backend.app.analytics.war_rig_engine import WarRigEngine

    # 1. Sub-$5 penny stock rejected even with clean 30-day bars
    dates = pd.date_range("2026-10-01", periods=30, freq="1D")
    penny_df = pd.DataFrame({
        "open": np.full(30, 1.50),
        "high": np.full(30, 1.60),
        "low": np.full(30, 1.40),
        "close": np.full(30, 1.50),
        "volume": np.full(30, 2_000_000.0),
    }, index=dates)

    eng = WarRigEngine(conn=MagicMock())
    with patch("backend.app.analytics.war_rig_engine.get_ticker_historical_prices", return_value=penny_df):
        assert eng.evaluate_war_rig_candidate("SRXH") is None

    # 2. Zero-sentiment Pre-Earnings without EPS growth cannot activate Turbo A standalone
    mock_cur = MagicMock()
    mock_cur.fetchall.return_value = []
    mock_cur.fetchone.side_effect = [
        (date(2026, 11, 25), "BMO", "TestCo"),  # upcoming earnings 5d out
        (0.0, 0.5, 0),                          # 0 articles, 0.0 avg_sent
        (None, 0.05, "FAIRLY_VALUED"),          # no EPS growth confirmation
        None,                                   # no spillover
    ]
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cur

    price_df = pd.DataFrame({
        "open": np.full(30, 50.0),
        "high": np.full(30, 51.0),
        "low": np.full(30, 49.0),
        "close": np.full(30, 50.0),
        "volume": np.full(30, 500_000.0),
    }, index=dates)

    with patch("backend.app.analytics.war_rig_engine.calculate_ihmr", return_value=(0.5, 4.0, 8.0, "UNDERPRICED_CATALYST", "NITROUS")):
        c2_score, c2_details = eng.evaluate_cylinder_2_catalysts("TEST", as_of_date=date(2026, 11, 20), df_prices=price_df, conn=mock_conn)
        assert c2_details["turbo_a_active"] is False
        assert c2_details["turbo_a_score"] <= 8.0
        assert c2_score == 0.0
