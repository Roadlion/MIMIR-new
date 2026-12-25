# scripts/run_ultimatrix_daemon.py
"""
Isolated Overnight Ultimatrix Alpha Factory Subprocess Daemon.
Runs at Windows IDLE_PRIORITY_CLASS so gaming & live MT5 execution never stutter,
and terminates cleanly within <1.5s when toggled OFF.
"""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import psutil
from backend.app.config import get_settings
from backend.app.database import get_db_connection
from backend.app.services.process_manager import record_pid, remove_pid
from backend.app.analytics.ultimatrix.schema import ensure_ultimatrix_schema
from backend.app.analytics.ultimatrix.news_event_study import (
    backfill_unclassified_articles,
    compute_news_event_study,
)
from backend.app.analytics.ultimatrix.engine import Node, DEFAULT_EXEC_PARAMS, run_ultimatrix_alpha_factory
from backend.app.analytics.ultimatrix.meta_calibrator import run_meta_calibration

settings = get_settings()
_STOP_REQUESTED = False


def _handle_signal(_signum, _frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


signal.signal(signal.SIGTERM, _handle_signal)
signal.signal(signal.SIGINT, _handle_signal)


def _set_idle_priority() -> None:
    try:
        proc = psutil.Process(os.getpid())
        if sys.platform == "win32":
            proc.nice(psutil.IDLE_PRIORITY_CLASS)
        else:
            proc.nice(19)
    except Exception:
        pass


def _update_state(**fields) -> None:
    conn = None
    cur = None
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        schema = settings.mimir_schema
        sets = []
        vals = []
        for k, v in fields.items():
            if k in ("checkpoint_json", "last_summary") and v is not None:
                sets.append(f"{k} = %s::jsonb")
                vals.append(json.dumps(v))
            else:
                sets.append(f"{k} = %s")
                vals.append(v)
        sets.append("updated_at = NOW()")
        sql = f"UPDATE {schema}.mimir_ultimatrix_state SET {', '.join(sets)} WHERE id = 1"
        cur.execute(sql, tuple(vals))
        conn.commit()
    except Exception:
        if conn:
            try:
                conn.rollback()
            except Exception:
                pass
    finally:
        if cur:
            cur.close()
        if conn:
            conn.close()


def _should_stop() -> bool:
    if _STOP_REQUESTED:
        return True
    conn = None
    cur = None
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(f"SELECT is_enabled FROM {settings.mimir_schema}.mimir_ultimatrix_state WHERE id = 1")
        row = cur.fetchone()
        if row is not None and not bool(row[0]):
            return True
    except Exception:
        pass
    finally:
        if cur:
            cur.close()
        if conn:
            conn.close()
    return False


def _load_seed_trees() -> list:
    seeds = []
    conn = None
    cur = None
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(f"""
            SELECT ast_json, co_evolved_params
            FROM {settings.mimir_schema}.mimir_ultimatrix_candidates
            WHERE candidate_type = 'ALPHA_FORMULA' AND ast_json IS NOT NULL
            ORDER BY crucible_score DESC NULLS LAST
            LIMIT 4
        """)
        for ast_raw, params_raw in cur.fetchall():
            if isinstance(ast_raw, dict):
                seeds.append((Node.from_dict(ast_raw), params_raw if isinstance(params_raw, dict) else dict(DEFAULT_EXEC_PARAMS)))
    except Exception:
        pass
    finally:
        if cur:
            cur.close()
        if conn:
            conn.close()
    return seeds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="OVERNIGHT_LOOP", choices=["OVERNIGHT_LOOP", "SINGLE_RUN"])
    parser.add_argument("--generations", type=int, default=48)
    parser.add_argument("--pop", type=int, default=45)
    args = parser.parse_args()

    _set_idle_priority()
    ensure_ultimatrix_schema()
    record_pid("ultimatrix", os.getpid())

    cycle = 0
    try:
        _update_state(
            is_enabled=True,
            run_mode=args.mode,
            status="RUNNING",
            worker_pid=os.getpid(),
            current_phase="BOOTSTRAPPING",
            current_gen=0,
            total_gens=args.generations,
            started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

        while not _should_stop():
            cycle += 1
            # Phase A: News Event-Study Refresh
            _update_state(current_cycle=cycle, current_phase="NEWS_EVENT_STUDY", current_gen=0)
            backfilled = backfill_unclassified_articles(batch_limit=100000)
            ev_res = compute_news_event_study()
            if _should_stop():
                break

            # Phase B: 6-Island Ultimatrix GP Alpha Factory
            _update_state(current_phase="GP_WARZONE", current_gen=0, total_gens=args.generations)

            def _on_gen(gen_idx: int, total_g: int, best_fit: float, pool_sz: int):
                _update_state(
                    current_phase="GP_WARZONE",
                    current_gen=gen_idx,
                    total_gens=total_g,
                    best_fitness=round(float(best_fit), 4),
                    checkpoint_json={"cycle": cycle, "gen": gen_idx, "unique_pool": pool_sz},
                )

            seed_trees = _load_seed_trees()
            gp_res = run_ultimatrix_alpha_factory(
                generations=args.generations,
                pop_per_island=args.pop,
                seed_trees=seed_trees,
                persist_to_db=True,
                on_generation=_on_gen,
                should_stop=_should_stop,
            )
            if _should_stop():
                break

            # Phase C: Closed-Loop War Rig Meta-Calibration
            _update_state(current_phase="META_CALIBRATION")
            meta_res = run_meta_calibration(generations=20, pop_size=36, persist_to_db=True)

            summary = {
                "cycle": cycle,
                "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "articles_backfilled": backfilled,
                "news_buckets": ev_res.get("total_buckets", 0),
                "gp_elapsed_sec": gp_res.get("elapsed_sec", 0),
                "gp_best_fitness": gp_res.get("best_fitness"),
                "gp_survivors": len(gp_res.get("survivors", [])),
                "meta_success": bool(meta_res.get("success")),
                "meta_episodes": meta_res.get("episodes_used", 0),
            }
            _update_state(
                current_phase="COOLDOWN",
                survivors_found=len(gp_res.get("survivors", [])),
                last_summary=summary,
            )

            if args.mode == "SINGLE_RUN":
                break

            for _ in range(30):
                if _should_stop():
                    break
                time.sleep(1)

    finally:
        remove_pid("ultimatrix")
        _update_state(
            is_enabled=False,
            status="SLEEPING",
            worker_pid=None,
            current_phase="IDLE",
        )


if __name__ == "__main__":
    main()
