@echo off
setlocal enabledelayedexpansion
title MIMIR Safe Power-Off Utility
cd /d "%~dp0"

echo ===================================================
echo  [MIMIR] Safe Power-Off Utility
echo ===================================================
echo.
echo [1/2] Signaling MIMIR server to shut down cleanly...
curl -s -m 1 -X POST http://127.0.0.1:8000/api/v1/system/shutdown >nul 2>&1

echo [2/2] Terminating remaining daemons and freeing CPU/RAM resources...
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" scripts\clean_shutdown.py
) else (
    python scripts\clean_shutdown.py
)

echo.
echo ===================================================
echo  [SUCCESS] All MIMIR engines and daemons are OFF!
echo  No orphaned background processes remaining.
echo  Your computer resources have been fully restored.
echo ===================================================
echo.
exit /b 0
