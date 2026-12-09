"""
One-time cleanup script to reclaim storage from legacy minute-by-minute OHLCV tables:
1. Truncates mimir_minute_ohlcv.
2. Removes sub-hour M1-polluted rows (minute NOT IN (0, 30) or second != 0) from mimir_hourly_ohlcv.
3. Runs VACUUM FULL on both tables to return disk space to the OS.
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import psycopg2
import psycopg2.extensions
from backend.app.database import get_db_connection
from backend.app.config import get_settings


def main():
    settings = get_settings()
    schema = settings.mimir_schema

    conn = get_db_connection()
    conn.set_isolation_level(psycopg2.extensions.ISOLATION_LEVEL_AUTOCOMMIT)
    cur = conn.cursor()
    cur.execute("SET statement_timeout = 0;")

    try:
        # 1. Inspect before cleanup
        for tbl in ("mimir_minute_ohlcv", "mimir_hourly_ohlcv"):
            cur.execute(
                f"""
                SELECT
                    COUNT(*),
                    pg_size_pretty(pg_total_relation_size('{schema}.{tbl}'))
                FROM {schema}.{tbl}
                """
            )
            cnt, sz = cur.fetchone()
            print(f"[BEFORE] {schema}.{tbl}: {cnt:,} rows | total size = {sz}")

        # 2. Truncate mimir_minute_ohlcv
        print(f"[CLEANUP] Truncating {schema}.mimir_minute_ohlcv...")
        cur.execute(f"TRUNCATE TABLE {schema}.mimir_minute_ohlcv;")

        # 3. Delete M1-polluted rows from mimir_hourly_ohlcv (preserve :00 and :30 hourly/daily bars)
        print(f"[CLEANUP] Pruning sub-hour M1 rows from {schema}.mimir_hourly_ohlcv...")
        cur.execute(
            f"""
            DELETE FROM {schema}.mimir_hourly_ohlcv
            WHERE EXTRACT(MINUTE FROM timestamp) NOT IN (0, 30)
               OR EXTRACT(SECOND FROM timestamp) != 0
            """
        )
        print(f"[CLEANUP] Deleted {cur.rowcount:,} sub-hour rows from {schema}.mimir_hourly_ohlcv.")

        # 4. VACUUM FULL to reclaim OS disk space
        print(f"[VACUUM] Running VACUUM FULL on {schema}.mimir_minute_ohlcv and {schema}.mimir_hourly_ohlcv...")
        cur.execute(f"VACUUM FULL {schema}.mimir_minute_ohlcv;")
        cur.execute(f"VACUUM FULL {schema}.mimir_hourly_ohlcv;")

        # 5. Inspect after cleanup
        for tbl in ("mimir_minute_ohlcv", "mimir_hourly_ohlcv"):
            cur.execute(
                f"""
                SELECT
                    COUNT(*),
                    pg_size_pretty(pg_total_relation_size('{schema}.{tbl}'))
                FROM {schema}.{tbl}
                """
            )
            cnt, sz = cur.fetchone()
            print(f"[AFTER]  {schema}.{tbl}: {cnt:,} rows | total size = {sz}")

        print("[DONE] Database cleanup and storage reclamation complete.")
    finally:
        cur.close()
        conn.close()


if __name__ == "__main__":
    main()
