# backend/app/routers/system.py
"""
MIMIR System Management Router
Provides safe shutdown, status monitoring, and resource lifecycle controls.
"""
from fastapi import APIRouter, HTTPException, BackgroundTasks, Depends
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import logging
from ..auth import get_admin_user
from ..services.discord_routing import (
    DISCORD_FEATURES,
    get_all_discord_routing,
    list_available_discord_channels,
    resolve_feature_target,
    save_discord_routing,
)
from ..services.discord_notifier import _send_via_discord_target
from ..services.process_manager import (
    stop_all_processes,
    get_system_status,
    schedule_server_exit
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/system", tags=["system"])


@router.get("/status")
def system_status():
    """Returns current active status of MIMIR engines and daemons."""
    return get_system_status()


@router.post("/shutdown")
def system_shutdown(background_tasks: BackgroundTasks):
    """
    Safely shuts down MIMIR:
    1. Signals background workers to cancel in-flight tasks
    2. Gracefully disconnects MetaTrader 5 terminal
    3. Terminates live price daemons, scrapers, and Cloudflare tunnels
    4. Schedules server process termination after delivering this response
    """
    logger.info("[SYSTEM] Shutdown requested via Web UI.")
    try:
        # Stop background daemons, worker subprocesses, MT5, and tunnels
        report = stop_all_processes(skip_current=True)

        # Schedule the web server process itself to terminate 1.2s after returning response
        schedule_server_exit(delay=1.2)

        return {
            "status": "shutting_down",
            "message": "All MIMIR engines and background daemons have been safely powered down.",
            "report": report
        }
    except Exception as e:
        logger.error(f"[SYSTEM] Error during shutdown: {e}")
        # Even if error occurs, schedule exit so ports aren't blocked
        schedule_server_exit(delay=1.5)
        return {
            "status": "shutting_down_with_warnings",
            "message": f"Shutdown initiated with notice: {str(e)}"
        }


# ── Discord Feature → Channel Routing Admin Endpoints ────────────────────────

class DiscordRoutingItem(BaseModel):
    feature_key: str
    channel_id: str = ""
    webhook_url: str = ""
    enabled: bool = True


class DiscordRoutingUpdateRequest(BaseModel):
    features: List[DiscordRoutingItem]


class DiscordRoutingTestRequest(BaseModel):
    feature_key: str
    channel_id: Optional[str] = None
    webhook_url: Optional[str] = None


_FEATURE_LABELS = {f["key"]: f["label"] for f in DISCORD_FEATURES}


@router.get("/discord/routing")
def get_discord_routing_config(admin_user: dict = Depends(get_admin_user)):
    """Returns per-feature Discord channel/webhook routing and discoverable bot channels."""
    discovery = list_available_discord_channels()
    return {
        **discovery,
        "features": get_all_discord_routing(),
    }


@router.post("/discord/routing")
def update_discord_routing_config(
    req: DiscordRoutingUpdateRequest,
    admin_user: dict = Depends(get_admin_user),
):
    """Saves per-feature Discord channel/webhook routing rules to PostgreSQL (live reload)."""
    try:
        updated = save_discord_routing([item.model_dump() for item in req.features])
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"[SYSTEM] Failed to save Discord routing: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to save Discord routing: {e}")

    discovery = list_available_discord_channels()
    return {
        "ok": True,
        **discovery,
        "features": updated,
    }


@router.post("/discord/test")
def test_discord_routing_target(
    req: DiscordRoutingTestRequest,
    admin_user: dict = Depends(get_admin_user),
):
    """Sends a test Discord embed to the selected or saved target for a MIMIR feature."""
    key = (req.feature_key or "").strip().lower()
    if key not in _FEATURE_LABELS:
        raise HTTPException(status_code=400, detail=f"Unknown Discord feature key: {req.feature_key}")

    explicit_ch = (req.channel_id or "").strip()
    explicit_wh = (req.webhook_url or "").strip()
    if explicit_ch or explicit_wh:
        target: Dict[str, Any] = {
            "enabled": True,
            "channel_id": explicit_ch,
            "webhook_url": explicit_wh,
            "source": "preview",
        }
    else:
        target = resolve_feature_target(key)
        if not target.get("enabled", True):
            raise HTTPException(
                status_code=400,
                detail=f"Feature '{_FEATURE_LABELS[key]}' is currently disabled. Enable it or pass a channel/webhook to test.",
            )

    if not target.get("webhook_url") and not target.get("channel_id"):
        raise HTTPException(
            status_code=400,
            detail=f"No channel ID or webhook URL configured for '{_FEATURE_LABELS[key]}'.",
        )

    payload = {
        "content": "",
        "username": "MIMIR Routing Check",
        "embeds": [
            {
                "title": f"✅ MIMIR Routing Test — {_FEATURE_LABELS[key]}",
                "description": (
                    f"Routing verified for feature **`{key}`**.\n"
                    f"Tested by `{admin_user.get('username', 'admin')}`."
                ),
                "color": 0x00A6B2,
                "footer": {"text": "MIMIR Discord Feature Routing"},
            }
        ],
    }

    ok = _send_via_discord_target(target, payload, label=f"test:{key}")
    if not ok:
        raise HTTPException(
            status_code=400,
            detail=(
                "Discord rejected or could not deliver the test message. "
                "Verify the Webhook URL or ensure DISCORD_BOT_TOKEN is set and the bot has Send Messages permission in that channel."
            ),
        )

    return {
        "ok": True,
        "message": f"Test message delivered for {_FEATURE_LABELS[key]}.",
    }
