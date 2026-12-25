# tests/test_sensor_array_and_narratives.py
"""
Unit tests for MIMIR Sensor Array, Polymarket/Options snapshots,
Multi-Day Narrative Engine, Causal Panels, and Physical Sensors.
"""

from datetime import date, datetime, timedelta, timezone

import pandas as pd

from backend.app.analytics.options_data import OptionContract, OptionsChain
from backend.app.analytics.sensors.narrative_engine import (
    classify_stage_label,
    compute_expectation_gap,
    compute_narrative_physics,
    compute_spillover_narrative_scores,
)
from backend.app.analytics.sensors.options_snapshots import summarize_options_chain
from backend.app.analytics.sensors.panels import _align_daily_pivot
from backend.app.analytics.sensors.physical_sensors import (
    match_critical_region,
    parse_usgs_geojson,
)
from backend.app.analytics.sensors.polymarket_snapshots import _build_rows


def test_polymarket_snapshot_build_rows():
    payload = {
        "macro_pulse": {
            "fomc_meeting_date": "2026-12-18",
            "fomc": {"expected_bps": -12.5, "delta_24h_bps": -3.5, "hawkish_prob": 0.05, "dovish_prob": 0.55, "total_volume": 250000, "buckets": [{"bps": -25, "norm_prob": 0.5, "delta_24h": 0.1}]},
            "recession": {"yes_prob": 0.28, "delta_24h": 0.04, "question": "US recession in 2026?"},
            "macro_regime": "DOVISH_SHOCK",
            "gold_bias": "BULLISH",
            "spx_bias": "BULLISH",
            "summary": "Dovish repricing",
        },
        "universe": {
            "us_equities": [{"asset": "NVDA", "asset_class": "US_EQUITY", "weighted_bull_disloc": -0.09, "n_markets": 4, "total_poly_volume": 50000, "direction": "WATCH", "strikes": [{"days_rem": 12}]}],
            "futures": [{"asset": "GC", "asset_class": "FUTURES", "weighted_bull_disloc": 0.06, "n_markets": 3, "total_poly_volume": 90000, "direction": "BUY", "strikes": [{"days_rem": 20}]}],
            "crypto": [],
        },
    }
    rows = _build_rows(payload)
    assert len(rows) == 3
    assert rows[0]["row_type"] == "MACRO"
    assert rows[0]["ticker"] == "_MACRO"
    assert rows[0]["fomc_shock_24h_bps"] == -3.5
    assert rows[1]["ticker"] == "NVDA"
    assert rows[1]["min_days_rem"] == 12
    assert rows[2]["ticker"] == "GC"


def test_summarize_options_chain():
    exp = date.today() + timedelta(days=28)
    calls = [
        OptionContract(strike=100, bid=4, ask=5, mid=4.5, last=4.5, volume=200, open_interest=1000, implied_volatility=0.30, in_the_money=False, days_to_expiry=28, contract_symbol="C100"),
        OptionContract(strike=105, bid=2, ask=2.5, mid=2.25, last=2.2, volume=100, open_interest=500, implied_volatility=0.28, in_the_money=False, days_to_expiry=28, contract_symbol="C105"),
    ]
    puts = [
        OptionContract(strike=95, bid=2, ask=2.6, mid=2.3, last=2.3, volume=250, open_interest=1200, implied_volatility=0.35, in_the_money=False, days_to_expiry=28, contract_symbol="P95"),
        OptionContract(strike=100, bid=4.2, ask=5.0, mid=4.6, last=4.6, volume=200, open_interest=900, implied_volatility=0.32, in_the_money=False, days_to_expiry=28, contract_symbol="P100"),
    ]
    chain = OptionsChain(ticker="NVDA", underlying_price=100.0, expirations=[exp], calls={exp: calls}, puts={exp: puts}, fetched_at=datetime.now(timezone.utc))
    row = summarize_options_chain(chain, target_dte=28)
    assert row is not None
    assert row["ticker"] == "NVDA"
    assert abs(row["atm_iv"] - 0.31) < 1e-6
    assert abs(row["iv_skew_25d_approx"] - 0.07) < 1e-6
    assert abs(row["put_call_vol_ratio"] - 1.5) < 1e-4


def test_expectation_gap_and_stage():
    assert compute_expectation_gap(0.6, pm_bull_disloc=-0.10) == 1.1
    assert compute_expectation_gap(0.2, pm_bull_disloc=None, pm_fomc_shock_bps=-5.0) == -0.3
    assert compute_expectation_gap(0.5, pm_bull_disloc=None, pm_fomc_shock_bps=None) is None
    assert classify_stage_label(10.0, 1.0, 0.2, 3, 3) == "IGNITING"
    assert classify_stage_label(40.0, 0.8, 0.15, 3, 8) == "BUILDING"
    assert classify_stage_label(96.0, -0.5, -0.1, 0, 6) == "FADING"


def test_narrative_physics_strict_causality():
    as_of = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    articles = [
        (as_of - timedelta(days=5), 0.1, "Chip demand steady"),
        (as_of - timedelta(days=1, hours=2), 0.5, "New AI server orders surge"),
        (as_of - timedelta(hours=3), 0.7, "Guidance raised for next quarter"),
        # Future article MUST be ignored
        (as_of + timedelta(hours=5), -0.9, "FUTURE LEAK SHOULD BE IGNORED"),
    ]
    res = compute_narrative_physics(
        articles_7d=articles,
        social_sent=0.6,
        catalyst_events=[{"catalyst_type": "PRE_EARNINGS_BEAT"}],
        as_of=as_of,
        pm_bull_disloc=-0.08,
    )
    assert res["article_count_7d"] == 3
    assert res["narr_sent_level"] > 0.3
    assert res["catalyst_count_7d"] == 1
    assert "PRE_EARNINGS_BEAT" in res["catalyst_types"]
    assert res["pm_news_expectation_gap"] is not None
    assert res["social_vs_polymarket_gap"] is not None


def test_spillover_narrative_scores():
    out_edges = {"TSM": [("NVDA", 1.0, 0.8, "SUPPLIER")], "NVDA": [("AMD", -1.0, 0.7, "COMPETITOR")]}
    in_edges = {"NVDA": [("TSM", 1.0, 0.8, "SUPPLIER")], "AMD": [("NVDA", -1.0, 0.7, "COMPETITOR")]}
    smap = {"TSM": 0.5, "NVDA": 0.6, "AMD": -0.2}
    up, dn, pdiv = compute_spillover_narrative_scores("NVDA", smap, out_edges, in_edges)
    assert abs(up - 0.4) < 1e-4
    assert dn == 0.0
    assert abs(pdiv - 0.8) < 1e-4


def test_align_daily_pivot_no_backward_leak():
    dates = pd.date_range("2026-12-01", "2026-12-06", freq="D")
    rows = [(date(2026, 12, 4), "NVDA", 0.75)]
    df = _align_daily_pivot(rows, "val", dates, ["NVDA", "AAPL"], ffill_limit=2, col_names=["d", "ticker", "val"])
    # Days before snapshot MUST remain 0.0 (no bfill leak)
    assert df.loc["2026-12-01", "NVDA"] == 0.0
    assert df.loc["2026-12-03", "NVDA"] == 0.0
    # Snapshot day and bounded forward-fill work
    assert df.loc["2026-12-04", "NVDA"] == 0.75
    assert df.loc["2026-12-06", "NVDA"] == 0.75
    assert df.loc["2026-12-04", "AAPL"] == 0.0


def test_usgs_parser_filters_critical_regions():
    assert match_critical_region(24.0, 121.0) is not None
    assert match_critical_region(0.0, 0.0) is None
    geojson = {
        "features": [
            {"id": "tw1", "properties": {"mag": 6.5, "title": "M 6.5 Taiwan", "time": 1765000000000}, "geometry": {"coordinates": [121.2, 23.8, 10]}},
            {"id": "low1", "properties": {"mag": 4.8, "title": "M 4.8 Taiwan"}, "geometry": {"coordinates": [121.2, 23.8, 10]}},
            {"id": "mid_ocean", "properties": {"mag": 7.1, "title": "M 7.1 Ocean"}, "geometry": {"coordinates": [0.0, 0.0, 10]}},
        ]
    }
    evs = parse_usgs_geojson(geojson, min_mag=6.0)
    assert len(evs) == 1
    assert evs[0]["region"] == "TAIWAN_SEMI_HUB"
    assert "TSM" in evs[0]["affected_tickers"]
