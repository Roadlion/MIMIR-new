# backend/app/services/discord_routing.py
"""
MIMIR Discord Feature-to-Channel Routing Service
================================================
Persists and resolves per-feature Discord channel & webhook routing in PostgreSQL
(`yggdrasil.mimir_discord_routing`), with immediate cache invalidation and clean
fallbacks to .env defaults.
"""

import logging
import threading
import time
from typing import Any, Dict, List, Optional

import requests

from ..config import get_settings
from ..database import get_db_connection, get_db_connection_dict

logger = logging.getLogger(__name__)
settings = get_settings()
_SCHEMA = settings.mimir_schema

_ROUTING_LOCK = threading.Lock()
_ROUTING_CACHE: Dict[str, Any] = {"data": None, "ts": 0.0}
_ROUTING_TTL_SEC = 60.0
_TABLE_READY = False

DISCORD_FEATURES: List[Dict[str, Any]] = [
    {
        "key": "bot_trades",
        "label": "Trade Logging & Portfolio Bot",
        "category": "Inbound Bot",
        "supports_channel": True,
        "supports_webhook": False,
        "description": "Channel where shorthand buy/sell/cash/undo/portfolio messages are processed.",
    },
    {
        "key": "bot_oracle",
        "label": "MIMIR Oracle Chat Threads",
        "category": "Inbound Bot",
        "supports_channel": True,
        "supports_webhook": False,
        "description": "Channel where messages automatically open multi-turn Oracle research threads.",
    },
    {
        "key": "trades",
        "label": "War Rig & Trade Signals",
        "category": "Outbound Alerts",
        "supports_channel": True,
        "supports_webhook": True,
        "description": "War Rig convergence, Catalyst Engine, and Sentiment Fusion BUY/SELL signals.",
    },
    {
        "key": "stat_arb",
        "label": "Stat-Arb APU Pair Alerts",
        "category": "Outbound Alerts",
        "supports_channel": True,
        "supports_webhook": True,
        "description": "Cointegration & statistical arbitrage pair entry signals (defaults to Trade Signals).",
    },
    {
        "key": "ratchets",
        "label": "MT5 / Paper Ratchets & Exits",
        "category": "Outbound Alerts",
        "supports_channel": True,
        "supports_webhook": True,
        "description": "Trailing profit-lock ratchet updates and trade exit notifications (defaults to Trade Signals).",
    },
    {
        "key": "macro",
        "label": "Macro SitReps, Briefings & Shocks",
        "category": "Outbound Alerts",
        "supports_channel": True,
        "supports_webhook": True,
        "description": "12h Situation Reports, Pre/Post-Market briefings, and VIX/Yield macro shocks.",
    },
    {
        "key": "breaking",
        "label": "Breaking Global Intel",
        "category": "Outbound Alerts",
        "supports_channel": True,
        "supports_webhook": True,
        "description": "High-urgency breaking geopolitical and market-moving news alerts.",
    },
    {
        "key": "general",
        "label": "General / Fallback Channel",
        "category": "Outbound Alerts",
        "supports_channel": True,
        "supports_webhook": True,
        "description": "Default destination when an outbound alert feature has no specific channel or webhook.",
    },
]

_VALID_FEATURE_KEYS = {f["key"] for f in DISCORD_FEATURES}


def _ensure_routing_table():
    global _TABLE_READY
    if _TABLE_READY:
        return
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {_SCHEMA}.mimir_discord_routing (
                feature_key TEXT PRIMARY KEY,
                channel_id TEXT DEFAULT '',
                webhook_url TEXT DEFAULT '',
                enabled BOOLEAN NOT NULL DEFAULT TRUE,
                updated_at TIMESTAMPTZ DEFAULT NOW()
            )
        """)
        conn.commit()
        _TABLE_READY = True
    except Exception as e:
        conn.rollback()
        logger.warning(f"[DISCORD_ROUTING] Table init warning: {e}")
    finally:
        cur.close()
        conn.close()


def invalidate_discord_routing_cache():
    with _ROUTING_LOCK:
        _ROUTING_CACHE["data"] = None
        _ROUTING_CACHE["ts"] = 0.0


def _load_db_routing() -> Dict[str, Dict[str, Any]]:
    now_ts = time.time()
    with _ROUTING_LOCK:
        if _ROUTING_CACHE["data"] is not None and (now_ts - _ROUTING_CACHE["ts"] < _ROUTING_TTL_SEC):
            return _ROUTING_CACHE["data"]

    rows_map: Dict[str, Dict[str, Any]] = {}
    try:
        _ensure_routing_table()
        conn = get_db_connection_dict()
        cur = conn.cursor()
        cur.execute(f"""
            SELECT feature_key, channel_id, webhook_url, enabled, updated_at
            FROM {_SCHEMA}.mimir_discord_routing
        """)
        for r in cur.fetchall():
            rows_map[str(r["feature_key"])] = {
                "channel_id": (r.get("channel_id") or "").strip(),
                "webhook_url": (r.get("webhook_url") or "").strip(),
                "enabled": bool(r.get("enabled", True)),
                "updated_at": r["updated_at"].isoformat() if r.get("updated_at") else None,
            }
        cur.close()
        conn.close()
        with _ROUTING_LOCK:
            _ROUTING_CACHE["data"] = rows_map
            _ROUTING_CACHE["ts"] = time.time()
    except Exception as e:
        logger.warning(f"[DISCORD_ROUTING] DB load warning: {e}")
    return rows_map


def _env_defaults_for_feature(feature_key: str) -> Dict[str, str]:
    if feature_key == "bot_trades":
        return {"channel_id": (getattr(settings, "discord_trades_channel_id", "") or "").strip(), "webhook_url": ""}
    if feature_key == "bot_oracle":
        return {"channel_id": (getattr(settings, "discord_oracle_channel_id", "") or "").strip(), "webhook_url": ""}
    if feature_key == "trades":
        return {"channel_id": "", "webhook_url": (getattr(settings, "discord_webhook_trades", "") or "").strip()}
    if feature_key == "macro":
        return {"channel_id": "", "webhook_url": (getattr(settings, "discord_webhook_macro", "") or "").strip()}
    if feature_key == "breaking":
        return {"channel_id": "", "webhook_url": (getattr(settings, "discord_webhook_breaking", "") or "").strip()}
    if feature_key == "general":
        return {"channel_id": "", "webhook_url": (getattr(settings, "discord_webhook_url", "") or "").strip()}
    return {"channel_id": "", "webhook_url": ""}


def resolve_feature_target(feature_key: str) -> Dict[str, Any]:
    """
    Resolve effective routing for `feature_key`.
    Returns: {"enabled": bool, "channel_id": str, "webhook_url": str, "source": str}
    """
    key = (feature_key or "general").strip().lower()
    if key == "trade":
        key = "trades"
    elif key in ("sitrep", "macro_shock", "briefing"):
        key = "macro"
    elif key == "intel":
        key = "breaking"

    db_map = _load_db_routing()
    own = db_map.get(key)
    if own is not None and not own.get("enabled", True):
        return {"enabled": False, "channel_id": "", "webhook_url": "", "source": "disabled"}

    def _pick(k: str) -> Optional[Dict[str, str]]:
        row = db_map.get(k)
        if row and (row.get("webhook_url") or row.get("channel_id")):
            return {
                "channel_id": row.get("channel_id", ""),
                "webhook_url": row.get("webhook_url", ""),
                "source": f"db:{k}",
            }
        env_d = _env_defaults_for_feature(k)
        if env_d["webhook_url"] or env_d["channel_id"]:
            return {
                "channel_id": env_d["channel_id"],
                "webhook_url": env_d["webhook_url"],
                "source": f"env:{k}",
            }
        return None

    # Check direct feature config first
    direct = _pick(key)
    if direct:
        return {"enabled": True, **direct}

    # Inbound bot channels do not fall back to general outbound channel
    if key in ("bot_trades", "bot_oracle"):
        return {"enabled": True, "channel_id": "", "webhook_url": "", "source": "unset"}

    # Sub-alert features inherit from trades first
    if key in ("stat_arb", "ratchets"):
        parent = _pick("trades")
        if parent:
            return {"enabled": True, **parent}

    # Outbound alerts fall back to general
    if key != "general":
        gen = _pick("general")
        if gen:
            return {"enabled": True, **gen}

    return {"enabled": True, "channel_id": "", "webhook_url": "", "source": "unset"}


def get_bot_channel_ids() -> Dict[str, str]:
    """Return active inbound channel IDs for #mimir-trades and #mimir-oracle."""
    t_cfg = resolve_feature_target("bot_trades")
    o_cfg = resolve_feature_target("bot_oracle")
    return {
        "trades": t_cfg["channel_id"] if t_cfg.get("enabled") else "",
        "oracle": o_cfg["channel_id"] if o_cfg.get("enabled") else "",
    }


def get_all_discord_routing() -> List[Dict[str, Any]]:
    """Return full feature configuration list for the Web UI."""
    db_map = _load_db_routing()
    out: List[Dict[str, Any]] = []
    for meta in DISCORD_FEATURES:
        key = meta["key"]
        db_row = db_map.get(key, {})
        env_def = _env_defaults_for_feature(key)
        resolved = resolve_feature_target(key)
        out.append({
            **meta,
            "channel_id": db_row.get("channel_id") if key in db_map else env_def["channel_id"],
            "webhook_url": db_row.get("webhook_url") if key in db_map else env_def["webhook_url"],
            "enabled": db_row.get("enabled", True),
            "effective_channel_id": resolved["channel_id"],
            "effective_webhook_url": resolved["webhook_url"],
            "effective_source": resolved["source"],
            "env_default_channel_id": env_def["channel_id"],
            "env_default_webhook_url": env_def["webhook_url"],
        })
    return out


def save_discord_routing(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Persist per-feature Discord routing rules and clear cache."""
    _ensure_routing_table()
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        for item in items:
            key = str(item.get("feature_key") or item.get("key") or "").strip().lower()
            if key not in _VALID_FEATURE_KEYS:
                raise ValueError(f"Unknown Discord feature key: {key}")
            channel_id = str(item.get("channel_id") or "").strip()
            webhook_url = str(item.get("webhook_url") or "").strip()
            enabled = bool(item.get("enabled", True))
            cur.execute(f"""
                INSERT INTO {_SCHEMA}.mimir_discord_routing (feature_key, channel_id, webhook_url, enabled, updated_at)
                VALUES (%s, %s, %s, %s, NOW())
                ON CONFLICT (feature_key) DO UPDATE
                SET channel_id = EXCLUDED.channel_id,
                    webhook_url = EXCLUDED.webhook_url,
                    enabled = EXCLUDED.enabled,
                    updated_at = NOW()
            """, (key, channel_id, webhook_url, enabled))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()

    invalidate_discord_routing_cache()
    return get_all_discord_routing()


def list_available_discord_channels() -> Dict[str, Any]:
    """
    List text channels visible to the configured MIMIR Discord bot.
    Uses the live Gateway cache if connected, otherwise falls back to Discord REST API.
    """
    token = (getattr(settings, "discord_bot_token", "") or "").strip()
    channels: List[Dict[str, str]] = []
    bot_connected = False
    bot_username = None

    try:
        from . import discord_bot
        bot = getattr(discord_bot, "_bot_instance", None)
        if bot is not None and not bot.is_closed() and bot.is_ready():
            bot_connected = True
            bot_username = str(bot.user) if bot.user else None
            for guild in bot.guilds:
                for ch in getattr(guild, "text_channels", []):
                    channels.append({
                        "id": str(ch.id),
                        "name": ch.name,
                        "guild_id": str(guild.id),
                        "guild_name": guild.name,
                    })
            channels.sort(key=lambda c: (c["guild_name"].lower(), c["name"].lower()))
            return {
                "bot_configured": bool(token),
                "bot_connected": bot_connected,
                "bot_username": bot_username,
                "channels": channels,
            }
    except Exception:
        pass

    if not token:
        return {
            "bot_configured": False,
            "bot_connected": False,
            "bot_username": None,
            "channels": [],
        }

    # REST fallback if Gateway client is offline/starting
    headers = {"Authorization": f"Bot {token}"}
    try:
        me_resp = requests.get("https://discord.com/api/v10/users/@me", headers=headers, timeout=4, verify=False)
        if me_resp.status_code == 200:
            me = me_resp.json()
            bot_username = me.get("username")
        guilds_resp = requests.get("https://discord.com/api/v10/users/@me/guilds", headers=headers, timeout=4, verify=False)
        if guilds_resp.status_code == 200:
            guilds = guilds_resp.json() or []
            target_guild = (getattr(settings, "discord_guild_id", "") or "").strip()
            for g in guilds:
                gid = str(g.get("id", ""))
                if target_guild and gid != target_guild:
                    continue
                ch_resp = requests.get(f"https://discord.com/api/v10/guilds/{gid}/channels", headers=headers, timeout=4, verify=False)
                if ch_resp.status_code == 200:
                    for ch in ch_resp.json() or []:
                        if ch.get("type") in (0, 5):  # Guild text or announcement channel
                            channels.append({
                                "id": str(ch["id"]),
                                "name": ch.get("name", ""),
                                "guild_id": gid,
                                "guild_name": g.get("name", "Server"),
                            })
    except Exception as e:
        logger.warning(f"[DISCORD_ROUTING] Channel discovery warning: {e}")

    channels.sort(key=lambda c: (c["guild_name"].lower(), c["name"].lower()))
    return {
        "bot_configured": True,
        "bot_connected": bot_connected,
        "bot_username": bot_username,
        "channels": channels,
    }
