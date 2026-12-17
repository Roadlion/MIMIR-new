# tests/test_discord_routing.py
import asyncio
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from backend.app.auth import get_admin_user
from backend.app.routers import system as system_router
from backend.app.services import discord_bot, discord_notifier, discord_routing


class _FakeCursor:
    def __init__(self, store):
        self.store = store
        self._rows = []

    def execute(self, sql, params=None):
        sql_up = " ".join(sql.split()).upper()
        if sql_up.startswith("CREATE TABLE"):
            return
        if "SELECT FEATURE_KEY" in sql_up:
            self._rows = [
                {
                    "feature_key": k,
                    "channel_id": v["channel_id"],
                    "webhook_url": v["webhook_url"],
                    "enabled": v["enabled"],
                    "updated_at": None,
                }
                for k, v in self.store.items()
            ]
        elif "INSERT INTO" in sql_up and params is not None:
            key, channel_id, webhook_url, enabled = params
            self.store[key] = {
                "channel_id": channel_id,
                "webhook_url": webhook_url,
                "enabled": bool(enabled),
            }

    def fetchall(self):
        return list(self._rows)

    def close(self):
        pass


class _FakeConn:
    def __init__(self, store):
        self.store = store
        self.committed = False

    def cursor(self):
        return _FakeCursor(self.store)

    def commit(self):
        self.committed = True

    def rollback(self):
        pass

    def close(self):
        pass


def _make_settings(**overrides):
    defaults = {
        "discord_bot_token": "bot-token-123",
        "discord_guild_id": "guild-1",
        "discord_trades_channel_id": "111000",
        "discord_oracle_channel_id": "222000",
        "discord_webhook_trades": "https://discord.com/api/webhooks/env_trades",
        "discord_webhook_macro": "https://discord.com/api/webhooks/env_macro",
        "discord_webhook_breaking": "",
        "discord_webhook_url": "https://discord.com/api/webhooks/env_general",
        "discord_mention_role_id": "",
        "mimir_schema": "yggdrasil",
    }
    defaults.update(overrides)
    return types.SimpleNamespace(**defaults)


class TestDiscordRoutingService(unittest.TestCase):
    def setUp(self):
        self.store = {}
        discord_routing.invalidate_discord_routing_cache()
        discord_routing._TABLE_READY = False

    def tearDown(self):
        discord_routing.invalidate_discord_routing_cache()
        discord_routing._TABLE_READY = False

    def test_env_defaults_and_inheritance(self):
        fake_settings = _make_settings()
        with (
            patch.object(discord_routing, "settings", fake_settings),
            patch.object(discord_routing, "get_db_connection", side_effect=lambda: _FakeConn(self.store)),
            patch.object(discord_routing, "get_db_connection_dict", side_effect=lambda: _FakeConn(self.store)),
        ):
            bot_ids = discord_routing.get_bot_channel_ids()
            self.assertEqual(bot_ids, {"trades": "111000", "oracle": "222000"})

            # stat_arb & ratchets inherit from trades when unset
            stat_arb = discord_routing.resolve_feature_target("stat_arb")
            self.assertEqual(stat_arb["webhook_url"], "https://discord.com/api/webhooks/env_trades")
            self.assertEqual(stat_arb["source"], "env:trades")

            ratchets = discord_routing.resolve_feature_target("ratchets")
            self.assertEqual(ratchets["webhook_url"], "https://discord.com/api/webhooks/env_trades")

            # breaking falls back to general when breaking is unset
            breaking = discord_routing.resolve_feature_target("breaking")
            self.assertEqual(breaking["webhook_url"], "https://discord.com/api/webhooks/env_general")
            self.assertEqual(breaking["source"], "env:general")

    def test_save_overrides_env_invalidates_cache_and_can_disable(self):
        fake_settings = _make_settings()
        with (
            patch.object(discord_routing, "settings", fake_settings),
            patch.object(discord_routing, "get_db_connection", side_effect=lambda: _FakeConn(self.store)),
            patch.object(discord_routing, "get_db_connection_dict", side_effect=lambda: _FakeConn(self.store)),
        ):
            # Populate cache first
            self.assertEqual(discord_routing.get_bot_channel_ids()["trades"], "111000")

            discord_routing.save_discord_routing([
                {"feature_key": "bot_trades", "channel_id": "999888", "webhook_url": "", "enabled": True},
                {"feature_key": "stat_arb", "channel_id": "777666", "webhook_url": "", "enabled": True},
                {"feature_key": "macro", "channel_id": "", "webhook_url": "", "enabled": False},
            ])

            # Cache should reflect saved values immediately
            bot_ids = discord_routing.get_bot_channel_ids()
            self.assertEqual(bot_ids["trades"], "999888")

            # stat_arb overrides trades independently
            stat_arb = discord_routing.resolve_feature_target("stat_arb")
            self.assertTrue(stat_arb["enabled"])
            self.assertEqual(stat_arb["channel_id"], "777666")
            self.assertEqual(stat_arb["webhook_url"], "")
            self.assertEqual(stat_arb["source"], "db:stat_arb")

            # Disabled feature suppresses .env fallback
            macro = discord_routing.resolve_feature_target("macro")
            self.assertFalse(macro["enabled"])
            self.assertEqual(macro["webhook_url"], "")
            self.assertEqual(macro["source"], "disabled")

    def test_bot_channels_never_fallback_to_general(self):
        fake_settings = _make_settings(discord_trades_channel_id="", discord_oracle_channel_id="")
        with (
            patch.object(discord_routing, "settings", fake_settings),
            patch.object(discord_routing, "get_db_connection", side_effect=lambda: _FakeConn(self.store)),
            patch.object(discord_routing, "get_db_connection_dict", side_effect=lambda: _FakeConn(self.store)),
        ):
            t_cfg = discord_routing.resolve_feature_target("bot_trades")
            self.assertEqual(t_cfg["source"], "unset")
            self.assertEqual(t_cfg["channel_id"], "")
            self.assertEqual(t_cfg["webhook_url"], "")

    def test_unknown_feature_key_raises(self):
        with (
            patch.object(discord_routing, "get_db_connection", side_effect=lambda: _FakeConn(self.store)),
            patch.object(discord_routing, "get_db_connection_dict", side_effect=lambda: _FakeConn(self.store)),
        ):
            with self.assertRaises(ValueError):
                discord_routing.save_discord_routing([{"feature_key": "invalid_key", "channel_id": "123"}])


class TestDiscordNotifierDispatch(unittest.TestCase):
    def test_dispatch_webhook_vs_bot_rest_and_disabled(self):
        fake_settings = _make_settings(discord_bot_token="secret-bot-tok")
        mock_resp = MagicMock(status_code=204)

        with (
            patch.object(discord_notifier, "settings", fake_settings),
            patch("backend.app.services.discord_notifier.requests.post", return_value=mock_resp) as mock_post,
        ):
            # 1. Webhook URL route
            with patch.object(
                discord_notifier,
                "resolve_feature_target",
                return_value={"enabled": True, "channel_id": "555", "webhook_url": "https://discord.com/api/webhooks/abc", "source": "db:trades"},
            ):
                ok = discord_notifier._dispatch_discord_payload(
                    "trades",
                    {"content": "hi", "embeds": [{"title": "T"}], "username": "MIMIR Oracle"},
                )
                self.assertTrue(ok)
                self.assertEqual(mock_post.call_args.args[0], "https://discord.com/api/webhooks/abc")
                self.assertEqual(mock_post.call_args.kwargs["json"]["username"], "MIMIR Oracle")

            mock_post.reset_mock()

            # 2. Bot REST channel route (no webhook URL -> strips webhook-only 'username')
            with patch.object(
                discord_notifier,
                "resolve_feature_target",
                return_value={"enabled": True, "channel_id": "444555666", "webhook_url": "", "source": "db:stat_arb"},
            ):
                ok = discord_notifier._dispatch_discord_payload(
                    "stat_arb",
                    {"content": "pair", "embeds": [{"title": "S"}], "username": "MIMIR Stat-Arb APU"},
                )
                self.assertTrue(ok)
                url = mock_post.call_args.args[0]
                self.assertEqual(url, "https://discord.com/api/v10/channels/444555666/messages")
                self.assertEqual(mock_post.call_args.kwargs["headers"]["Authorization"], "Bot secret-bot-tok")
                self.assertNotIn("username", mock_post.call_args.kwargs["json"])

            mock_post.reset_mock()

            # 3. Disabled route suppresses send
            with patch.object(
                discord_notifier,
                "resolve_feature_target",
                return_value={"enabled": False, "channel_id": "", "webhook_url": "", "source": "disabled"},
            ):
                ok = discord_notifier._dispatch_discord_payload("macro", {"content": "x", "embeds": []})
                self.assertFalse(ok)
                mock_post.assert_not_called()

    def test_get_webhook_url_respects_disabled(self):
        with patch.object(
            discord_notifier,
            "resolve_feature_target",
            return_value={"enabled": False, "channel_id": "", "webhook_url": "https://ignored", "source": "disabled"},
        ):
            self.assertEqual(discord_notifier.get_webhook_url("macro"), "")


class TestDiscordBotDynamicChannels(unittest.TestCase):
    def test_on_message_uses_dynamic_bot_channel_ids(self):
        async def _run():
            bot = discord_bot.MimirDiscordBot.__new__(discord_bot.MimirDiscordBot)
            bot._dispatch_shorthand = AsyncMock()
            bot._run_and_reply_oracle = AsyncMock()

            msg = MagicMock()
            msg.author.bot = False
            msg.channel.id = 987654321
            msg.content = "buy AAPL 2 @ 200"

            with patch.object(
                discord_bot,
                "get_bot_channel_ids",
                return_value={"trades": "987654321", "oracle": "123123123"},
            ):
                await bot.on_message(msg)

            bot._dispatch_shorthand.assert_awaited_once()
            self.assertEqual(bot._dispatch_shorthand.call_args.args[0], msg)
            self.assertEqual(bot._dispatch_shorthand.call_args.args[1]["ticker"], "AAPL")
            bot._run_and_reply_oracle.assert_not_awaited()

        asyncio.run(_run())


class TestSystemDiscordRoutingAPI(unittest.TestCase):
    def _build_client(self, is_admin=True):
        app = FastAPI()
        app.include_router(system_router.router, prefix="/api/v1")

        if is_admin:
            app.dependency_overrides[get_admin_user] = lambda: {"id": 1, "username": "admin", "role": "admin"}
        else:
            def _deny():
                raise HTTPException(status_code=403, detail="Admin access required")
            app.dependency_overrides[get_admin_user] = _deny

        return TestClient(app)

    def test_non_admin_forbidden(self):
        client = self._build_client(is_admin=False)
        res = client.get("/api/v1/system/discord/routing")
        self.assertEqual(res.status_code, 403)

    def test_get_save_and_test_endpoints(self):
        client = self._build_client(is_admin=True)
        store = {}
        discord_routing.invalidate_discord_routing_cache()
        discord_routing._TABLE_READY = False
        fake_settings = _make_settings()
        mock_resp = MagicMock(status_code=200)

        with (
            patch.object(discord_routing, "settings", fake_settings),
            patch.object(discord_notifier, "settings", fake_settings),
            patch.object(discord_routing, "get_db_connection", side_effect=lambda: _FakeConn(store)),
            patch.object(discord_routing, "get_db_connection_dict", side_effect=lambda: _FakeConn(store)),
            patch("backend.app.services.discord_routing.requests.get", return_value=MagicMock(status_code=404)),
            patch("backend.app.services.discord_notifier.requests.post", return_value=mock_resp) as mock_post,
        ):
            # GET
            res_get = client.get("/api/v1/system/discord/routing")
            self.assertEqual(res_get.status_code, 200)
            body = res_get.json()
            self.assertEqual(len(body["features"]), len(discord_routing.DISCORD_FEATURES))

            # POST save
            res_save = client.post(
                "/api/v1/system/discord/routing",
                json={
                    "features": [
                        {"feature_key": "bot_trades", "channel_id": "555111", "webhook_url": "", "enabled": True},
                        {"feature_key": "macro", "channel_id": "555222", "webhook_url": "", "enabled": True},
                    ]
                },
            )
            self.assertEqual(res_save.status_code, 200)
            macro_row = next(r for r in res_save.json()["features"] if r["key"] == "macro")
            self.assertEqual(macro_row["channel_id"], "555222")
            self.assertEqual(macro_row["effective_channel_id"], "555222")

            # POST test with explicit channel_id
            res_test = client.post(
                "/api/v1/system/discord/test",
                json={"feature_key": "macro", "channel_id": "555222", "webhook_url": ""},
            )
            self.assertEqual(res_test.status_code, 200)
            self.assertTrue(res_test.json()["ok"])
            self.assertEqual(
                mock_post.call_args.args[0],
                "https://discord.com/api/v10/channels/555222/messages",
            )


if __name__ == "__main__":
    unittest.main()
