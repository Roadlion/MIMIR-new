# backend/app/analytics/sensors/schema.py
"""
Idempotent, non-destructive DDL for the MIMIR Sensor Array snapshot store.
All tables are append-only and keyed by `as_of_ts` so every downstream consumer
(Ultimatrix, BacktestEngine, War Rig) can enforce strict point-in-time reads.
"""

import logging

from ...config import get_settings
from ...database import get_db_connection

logger = logging.getLogger(__name__)
settings = get_settings()

_SENSOR_SCHEMA_ENSURED = False


def ensure_sensor_schema(conn=None, force: bool = False) -> bool:
    global _SENSOR_SCHEMA_ENSURED
    if _SENSOR_SCHEMA_ENSURED and not force:
        return True

    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True

    s = settings.mimir_schema
    cur = conn.cursor()
    try:
        cur.execute("SET LOCAL lock_timeout = '5s'")

        # 1. Polymarket snapshots (macro rows have ticker = '_MACRO')
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {s}.mimir_polymarket_snapshots (
                id BIGSERIAL PRIMARY KEY,
                as_of_ts TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                row_type VARCHAR(16) NOT NULL,              -- 'MACRO' | 'ASSET'
                ticker VARCHAR(16) NOT NULL,                -- '_MACRO' or asset key (NVDA, GC, BTC...)
                asset_class VARCHAR(16),
                fomc_meeting_date DATE,
                fomc_expected_bps DOUBLE PRECISION,
                fomc_shock_24h_bps DOUBLE PRECISION,
                fomc_hawkish_prob DOUBLE PRECISION,
                fomc_dovish_prob DOUBLE PRECISION,
                recession_prob DOUBLE PRECISION,
                recession_delta_24h DOUBLE PRECISION,
                macro_regime VARCHAR(24),
                bull_disloc DOUBLE PRECISION,
                n_markets INTEGER,
                sample_volume DOUBLE PRECISION,
                min_days_rem INTEGER,
                direction VARCHAR(8),
                raw_json JSONB
            );
        """)
        cur.execute(f"""
            CREATE INDEX IF NOT EXISTS idx_pm_snap_ticker_ts
            ON {s}.mimir_polymarket_snapshots (ticker, as_of_ts DESC);
        """)

        # 2. Options snapshots (one row per ticker per collection run)
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {s}.mimir_options_snapshots (
                id BIGSERIAL PRIMARY KEY,
                as_of_ts TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                ticker VARCHAR(16) NOT NULL,
                underlying_price DOUBLE PRECISION,
                expiry_date DATE,
                days_to_expiry INTEGER,
                atm_iv DOUBLE PRECISION,
                put_call_vol_ratio DOUBLE PRECISION,
                put_call_oi_ratio DOUBLE PRECISION,
                iv_skew_25d_approx DOUBLE PRECISION,
                total_volume BIGINT,
                total_oi BIGINT,
                source VARCHAR(16) NOT NULL DEFAULT 'YFINANCE'
            );
        """)
        cur.execute(f"""
            CREATE INDEX IF NOT EXISTS idx_opt_snap_ticker_ts
            ON {s}.mimir_options_snapshots (ticker, as_of_ts DESC);
        """)

        # 3. Narrative snapshots (daily physics per ticker + thread-level arcs)
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {s}.mimir_narrative_snapshots (
                id BIGSERIAL PRIMARY KEY,
                as_of_ts TIMESTAMPTZ NOT NULL,
                as_of_date DATE NOT NULL,
                thread_key VARCHAR(80) NOT NULL,            -- 'TICKER:NVDA' | 'SECTOR:XLK' | 'MACRO:FED'
                ticker VARCHAR(16),
                tier VARCHAR(12) NOT NULL DEFAULT 'TICKER', -- 'TICKER' | 'SECTOR' | 'MACRO'
                stage_label VARCHAR(16),
                narr_age_hours DOUBLE PRECISION,
                narr_freshness DOUBLE PRECISION,
                narr_article_accel DOUBLE PRECISION,
                narr_sent_level DOUBLE PRECISION,
                narr_sent_slope_3d DOUBLE PRECISION,
                narr_novelty_ratio DOUBLE PRECISION,
                narr_contradiction_score DOUBLE PRECISION,
                article_count_1d INTEGER,
                article_count_7d INTEGER,
                catalyst_count_7d INTEGER,
                catalyst_types JSONB,
                upstream_narr_impulse DOUBLE PRECISION,
                downstream_narr_echo DOUBLE PRECISION,
                peer_narr_divergence DOUBLE PRECISION,
                social_sent_level DOUBLE PRECISION,
                pm_news_expectation_gap DOUBLE PRECISION,
                social_vs_polymarket_gap DOUBLE PRECISION,
                arc_json JSONB,
                source VARCHAR(16) NOT NULL DEFAULT 'LIVE',  -- 'LIVE' | 'BACKFILL'
                outcome_3d_ret DOUBLE PRECISION,
                outcome_5d_ret DOUBLE PRECISION,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                UNIQUE (thread_key, as_of_date)
            );
        """)
        cur.execute(f"""
            CREATE INDEX IF NOT EXISTS idx_narr_snap_ticker_date
            ON {s}.mimir_narrative_snapshots (ticker, as_of_date DESC);
        """)
        cur.execute(f"""
            CREATE INDEX IF NOT EXISTS idx_narr_snap_tier_date
            ON {s}.mimir_narrative_snapshots (tier, as_of_date DESC);
        """)

        # 4. Physical-world events (USGS quakes, chokepoint pressure)
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {s}.mimir_physical_events (
                id BIGSERIAL PRIMARY KEY,
                event_key VARCHAR(96) NOT NULL UNIQUE,
                sensor VARCHAR(24) NOT NULL,                -- 'USGS_QUAKE' | 'CHOKEPOINT_NEWS' | 'AIS'
                event_ts TIMESTAMPTZ NOT NULL,
                detected_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                region VARCHAR(64),
                title TEXT,
                magnitude DOUBLE PRECISION,
                severity DOUBLE PRECISION,                  -- 0..1 normalized shock score
                lat DOUBLE PRECISION,
                lon DOUBLE PRECISION,
                affected_tickers JSONB,
                affected_sectors JSONB,
                raw_json JSONB
            );
        """)
        cur.execute(f"""
            CREATE INDEX IF NOT EXISTS idx_phys_events_ts
            ON {s}.mimir_physical_events (event_ts DESC);
        """)

        conn.commit()
        _SENSOR_SCHEMA_ENSURED = True
        return True
    except Exception as e:
        conn.rollback()
        logger.warning(f"[SENSOR_SCHEMA] ensure warning: {e}")
        return False
    finally:
        cur.close()
        if close_conn:
            conn.close()
