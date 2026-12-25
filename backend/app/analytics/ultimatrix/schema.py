# backend/app/analytics/ultimatrix/schema.py
"""
Idempotent PostgreSQL schema migration for Ultimatrix Alpha Factory,
News Event-Study matrix, Feature Snapshots, and Daemon State.
"""

import logging
from ...config import get_settings
from ...database import get_db_connection

logger = logging.getLogger(__name__)
settings = get_settings()

_SCHEMA_ENSURED = False


def ensure_ultimatrix_schema(conn=None, force: bool = False) -> bool:
    """Applies non-destructive IF NOT EXISTS DDL for Ultimatrix tables & columns."""
    global _SCHEMA_ENSURED
    if _SCHEMA_ENSURED and not force:
        return True

    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True

    schema = settings.mimir_schema
    cur = conn.cursor()
    try:
        def _has_col(table_name: str, col_name: str) -> bool:
            cur.execute("""
                SELECT 1 FROM information_schema.columns
                WHERE table_schema = %s AND table_name = %s AND column_name = %s
                LIMIT 1
            """, (schema, table_name, col_name))
            return cur.fetchone() is not None

        if not (_has_col("mimir_raw_articles", "event_type") and _has_col("mimir_raw_articles", "source_tier")):
            cur.execute(f"""
                ALTER TABLE {schema}.mimir_raw_articles
                ADD COLUMN IF NOT EXISTS event_type VARCHAR(40),
                ADD COLUMN IF NOT EXISTS source_tier VARCHAR(24);
            """)

        if not (_has_col("mimir_trade_signals", "feature_snapshot") and _has_col("mimir_trade_signals", "ultimatrix_meta_score")):
            cur.execute(f"""
                ALTER TABLE {schema}.mimir_trade_signals
                ADD COLUMN IF NOT EXISTS feature_snapshot JSONB,
                ADD COLUMN IF NOT EXISTS ultimatrix_meta_score DOUBLE PRECISION;
            """)

        if not _has_col("mimir_paper_trading_config", "max_daily_drawdown_pct"):
            cur.execute(f"""
                ALTER TABLE {schema}.mimir_paper_trading_config
                ADD COLUMN IF NOT EXISTS max_daily_drawdown_pct DOUBLE PRECISION DEFAULT 1.5;
            """)

        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {schema}.mimir_news_event_study (
                id SERIAL PRIMARY KEY,
                sector_etf VARCHAR(16) NOT NULL,
                sub_category VARCHAR(64) NOT NULL DEFAULT 'ALL',
                event_type VARCHAR(40) NOT NULL,
                source_tier VARCHAR(24) NOT NULL DEFAULT 'ALL',
                horizon_days INTEGER NOT NULL DEFAULT 3,
                sample_count INTEGER NOT NULL DEFAULT 0,
                raw_mean_excess_ret DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                shrunk_weight DOUBLE PRECISION NOT NULL DEFAULT 1.0,
                hit_rate DOUBLE PRECISION NOT NULL DEFAULT 0.5,
                ic_tstat DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                UNIQUE(sector_etf, sub_category, event_type, source_tier, horizon_days)
            );
        """)

        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {schema}.mimir_ultimatrix_candidates (
                id SERIAL PRIMARY KEY,
                name VARCHAR(80) NOT NULL,
                candidate_type VARCHAR(32) NOT NULL DEFAULT 'ALPHA_FORMULA',
                formula_expr TEXT NOT NULL,
                gp_tree_str TEXT,
                ast_json JSONB,
                co_evolved_params JSONB,
                warzone_fitness DOUBLE PRECISION,
                min_fold_score DOUBLE PRECISION,
                mean_fold_score DOUBLE PRECISION,
                crucible_score DOUBLE PRECISION,
                double_fric_exc DOUBLE PRECISION,
                bag_min_exc DOUBLE PRECISION,
                jitter_min_exc DOUBLE PRECISION,
                holdout_return DOUBLE PRECISION,
                holdout_excess_ret DOUBLE PRECISION,
                holdout_mdd DOUBLE PRECISION,
                holdout_win_rate DOUBLE PRECISION,
                backtest_history_id INTEGER,
                status VARCHAR(24) NOT NULL DEFAULT 'SHADOW',
                is_live_ready BOOLEAN NOT NULL DEFAULT FALSE,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                promoted_at TIMESTAMPTZ
            );
        """)

        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {schema}.mimir_ultimatrix_state (
                id INTEGER PRIMARY KEY DEFAULT 1,
                is_enabled BOOLEAN NOT NULL DEFAULT FALSE,
                run_mode VARCHAR(24) NOT NULL DEFAULT 'OVERNIGHT_LOOP',
                status VARCHAR(32) NOT NULL DEFAULT 'SLEEPING',
                worker_pid INTEGER,
                current_cycle INTEGER NOT NULL DEFAULT 0,
                current_phase VARCHAR(64) DEFAULT 'IDLE',
                current_gen INTEGER NOT NULL DEFAULT 0,
                total_gens INTEGER NOT NULL DEFAULT 50,
                best_fitness DOUBLE PRECISION,
                survivors_found INTEGER NOT NULL DEFAULT 0,
                checkpoint_json JSONB,
                last_summary JSONB,
                started_at TIMESTAMPTZ,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
        """)

        cur.execute(f"""
            INSERT INTO {schema}.mimir_ultimatrix_state (id, is_enabled, run_mode, status)
            VALUES (1, FALSE, 'OVERNIGHT_LOOP', 'SLEEPING')
            ON CONFLICT (id) DO NOTHING;
        """)

        conn.commit()
        _SCHEMA_ENSURED = True
        return True
    except Exception as e:
        conn.rollback()
        logger.warning(f"[ULTIMATRIX_SCHEMA] Schema ensure warning: {e}")
        return False
    finally:
        cur.close()
        if close_conn:
            conn.close()
