# backend/app/services/ultimatrix_controller.py
"""
Gaming-Safe Subprocess Lifecycle Controller for the Ultimatrix Overnight Daemon.

- Toggle ON: Spawns `scripts/run_ultimatrix_daemon.py` in a separate process at
  IDLE priority with capped BLAS threads (0% impact on UI/MT5).
- Toggle OFF: Terminates the subprocess tree within ~1.2s -> 0.0% CPU & 0 MB RAM
  for gaming.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import psutil

from ..config import get_settings
from ..database import get_db_connection
from ..analytics.ultimatrix.runtime_config import get_ultimatrix_runtime_params
from ..analytics.ultimatrix.schema import ensure_ultimatrix_schema
from .process_manager import kill_process_tree, load_pids, record_pid, remove_pid

logger = logging.getLogger(__name__)
settings = get_settings()

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DAEMON_SCRIPT = PROJECT_ROOT / "scripts" / "run_ultimatrix_daemon.py"


def _is_ultimatrix_pid_alive(pid: Optional[int]) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        if not psutil.pid_exists(pid):
            return False
        p = psutil.Process(pid)
        if not p.is_running() or p.status() == psutil.STATUS_ZOMBIE:
            return False
        cmdline = " ".join(p.cmdline() or []).lower()
        return "run_ultimatrix_daemon" in cmdline
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def get_ultimatrix_status() -> Dict[str, Any]:
    """Returns live daemon telemetry, process CPU/RAM, and active runtime parameters."""
    ensure_ultimatrix_schema()
    conn = get_db_connection()
    cur = conn.cursor()
    schema = settings.mimir_schema
    row_dict: Dict[str, Any] = {
        "is_enabled": False,
        "run_mode": "OVERNIGHT_LOOP",
        "status": "SLEEPING",
        "worker_pid": None,
        "current_cycle": 0,
        "current_phase": "IDLE",
        "current_gen": 0,
        "total_gens": 48,
        "best_fitness": None,
        "survivors_found": 0,
        "last_summary": None,
        "started_at": None,
        "updated_at": None,
    }
    try:
        cur.execute(f"""
            SELECT is_enabled, run_mode, status, worker_pid, current_cycle,
                   current_phase, current_gen, total_gens, best_fitness,
                   survivors_found, last_summary, started_at, updated_at
            FROM {schema}.mimir_ultimatrix_state
            WHERE id = 1
        """)
        r = cur.fetchone()
        if r:
            row_dict.update({
                "is_enabled": bool(r[0]),
                "run_mode": r[1] or "OVERNIGHT_LOOP",
                "status": r[2] or "SLEEPING",
                "worker_pid": r[3],
                "current_cycle": int(r[4] or 0),
                "current_phase": r[5] or "IDLE",
                "current_gen": int(r[6] or 0),
                "total_gens": int(r[7] or 48),
                "best_fitness": float(r[8]) if r[8] is not None else None,
                "survivors_found": int(r[9] or 0),
                "last_summary": r[10],
                "started_at": r[11].isoformat() if r[11] else None,
                "updated_at": r[12].isoformat() if r[12] else None,
            })
    finally:
        cur.close()
        conn.close()

    pid = row_dict.get("worker_pid") or load_pids().get("ultimatrix")
    running = _is_ultimatrix_pid_alive(pid)
    cpu_pct = 0.0
    ram_mb = 0.0
    if running and pid:
        try:
            proc = psutil.Process(pid)
            cpu_pct = round(proc.cpu_percent(interval=0.05), 1)
            ram_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
        except Exception:
            pass
    elif row_dict["is_enabled"] or row_dict["status"] == "RUNNING":
        # Clean up stale crashed state
        _set_db_sleeping()
        remove_pid("ultimatrix")
        row_dict["is_enabled"] = False
        row_dict["status"] = "SLEEPING"
        row_dict["current_phase"] = "IDLE"
        row_dict["worker_pid"] = None

    return {
        **row_dict,
        "running": running,
        "pid": pid if running else None,
        "cpu_pct": cpu_pct,
        "ram_mb": ram_mb,
        "active_runtime_params": get_ultimatrix_runtime_params(),
    }


def _set_db_sleeping() -> None:
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute(f"""
            UPDATE {settings.mimir_schema}.mimir_ultimatrix_state
            SET is_enabled = FALSE, status = 'SLEEPING', worker_pid = NULL,
                current_phase = 'IDLE', updated_at = NOW()
            WHERE id = 1
        """)
        conn.commit()
    except Exception:
        conn.rollback()
    finally:
        cur.close()
        conn.close()


def start_ultimatrix(mode: str = "OVERNIGHT_LOOP", generations: int = 48) -> Dict[str, Any]:
    """Spawns the isolated overnight Ultimatrix subprocess at IDLE priority."""
    ensure_ultimatrix_schema()
    st = get_ultimatrix_status()
    if st["running"]:
        return st

    clean_mode = "SINGLE_RUN" if str(mode).upper() == "SINGLE_RUN" else "OVERNIGHT_LOOP"
    gens = max(6, min(100, int(generations)))

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["MIMIR_GAMER_MODE"] = "1"

    kwargs: Dict[str, Any] = {
        "cwd": str(PROJECT_ROOT),
        "env": env,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.IDLE_PRIORITY_CLASS

    venv_py = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    py_exe = str(venv_py) if venv_py.exists() else sys.executable

    proc = subprocess.Popen(
        [
            py_exe,
            str(DAEMON_SCRIPT),
            "--mode",
            clean_mode,
            "--generations",
            str(gens),
        ],
        **kwargs,
    )
    record_pid("ultimatrix", proc.pid)

    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute(f"""
            UPDATE {settings.mimir_schema}.mimir_ultimatrix_state
            SET is_enabled = TRUE,
                run_mode = %s,
                status = 'RUNNING',
                worker_pid = %s,
                current_phase = 'BOOTSTRAPPING',
                current_gen = 0,
                total_gens = %s,
                started_at = NOW(),
                updated_at = NOW()
            WHERE id = 1
        """, (clean_mode, proc.pid, gens))
        conn.commit()
    finally:
        cur.close()
        conn.close()

    return get_ultimatrix_status()


def stop_ultimatrix() -> Dict[str, Any]:
    """Immediately kills the Ultimatrix subprocess tree so gaming gets 100% CPU/RAM."""
    ensure_ultimatrix_schema()
    st = get_ultimatrix_status()
    pid = st.get("pid") or st.get("worker_pid") or load_pids().get("ultimatrix")

    _set_db_sleeping()
    if pid and _is_ultimatrix_pid_alive(pid):
        kill_process_tree(int(pid), timeout=1.2)
        # Brief wait for Windows handle release
        deadline = time.time() + 1.5
        while time.time() < deadline and _is_ultimatrix_pid_alive(int(pid)):
            time.sleep(0.05)

    remove_pid("ultimatrix")
    return get_ultimatrix_status()


def toggle_ultimatrix(enabled: bool, mode: str = "OVERNIGHT_LOOP", generations: int = 48) -> Dict[str, Any]:
    if enabled:
        return start_ultimatrix(mode=mode, generations=generations)
    return stop_ultimatrix()
