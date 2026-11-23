# backend/app/services/discord_bot.py
"""
MIMIR Two-Way Discord Gateway Bot
=================================
Provides mobile-friendly Discord access to:
1. #mimir-trades: /buy, /sell, /drypowder, /portfolio, /undo + quick shorthand text
   logging directly to mimir_portfolio (source='MANUAL') and mimir_users.dry_powder.
2. #mimir-oracle (and DMs): /oracle and Discord Threads mapped 1-to-1 to
   mimir_chat_sessions for multi-turn DeepSeek Oracle conversations with
   mobile-safe markdown formatting and zero-truncation chunking.
"""

import asyncio
import io
import logging
import re
import uuid
from typing import Any, Dict, List, Optional

import discord
from discord import app_commands

from ..config import get_settings
from ..database import get_db_connection, get_db_connection_dict
from ..routers.portfolio import (
    delete_manual_transaction,
    fetch_current_prices,
    get_portfolio,
    record_manual_transaction,
)
from ..routers.research import run_oracle_turn
from ..services.copilot_allocator import get_user_portfolio_state, set_user_dry_powder
from ..services.discord_formatter import chunk_discord_message, format_for_discord
from ..services.discord_routing import get_bot_channel_ids
from ..utils.document_export import markdown_to_docx

logger = logging.getLogger(__name__)
settings = get_settings()
_SCHEMA = settings.mimir_schema

_THREADS_TABLE_READY = False
_bot_instance: Optional["MimirDiscordBot"] = None
_bot_task: Optional[asyncio.Task] = None

_TICKER_RE = re.compile(r"^\$?([A-Za-z][A-Za-z0-9.\-]{0,9})$")
_NUM_RE = re.compile(r"^@?\$?([0-9]+(?:\.[0-9]+)?)$")


def ensure_discord_threads_table():
    global _THREADS_TABLE_READY
    if _THREADS_TABLE_READY:
        return
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {_SCHEMA}.mimir_discord_threads (
                thread_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                user_id INTEGER NOT NULL,
                created_at TIMESTAMPTZ DEFAULT NOW()
            )
        """)
        conn.commit()
        _THREADS_TABLE_READY = True
    except Exception as e:
        conn.rollback()
        logger.warning(f"[DISCORD_BOT] Failed ensuring mimir_discord_threads: {e}")
    finally:
        cur.close()
        conn.close()


def resolve_mimir_user_by_discord_id(discord_user_id: Any) -> Optional[Dict[str, Any]]:
    """Map a Discord user ID string to an authorized MIMIR user record."""
    did = str(discord_user_id or "").strip()
    if not did:
        return None
    conn = get_db_connection_dict()
    cur = conn.cursor()
    try:
        cur.execute(f"""
            SELECT id, username, role, daily_token_quota, dry_powder, total_budget, discord_id
            FROM {_SCHEMA}.mimir_users
            WHERE discord_id = %s
            LIMIT 1
        """, (did,))
        row = cur.fetchone()
        return dict(row) if row else None
    finally:
        cur.close()
        conn.close()


def parse_trade_shorthand(text: str) -> Optional[Dict[str, Any]]:
    """
    Parse phone-friendly shorthand commands in #mimir-trades or DMs:
      - 'buy 5 NVDA @ 135.50' / 'buy NVDA 5 135.50' / 'buy 5 NVDA'
      - 'sell 5 NVDA @ 142' / 'sell NVDA 5'
      - 'cash 5000' / 'drypowder +1000' / 'dp -500' / 'drypowder add 500'
      - 'undo'
      - 'portfolio' / 'portfolio NVDA'
    Returns None if the message does not start with a recognized trade keyword.
    """
    raw = (text or "").strip()
    if not raw:
        return None

    tokens = raw.replace("@", " @ ").split()
    cmd = tokens[0].lower()

    if cmd in ("undo", "/undo"):
        return {"kind": "undo"}

    if cmd in ("portfolio", "port", "holdings", "/portfolio"):
        tkr = None
        if len(tokens) >= 2:
            m = _TICKER_RE.match(tokens[1])
            if m:
                tkr = m.group(1).upper()
        return {"kind": "portfolio", "ticker": tkr}

    if cmd in ("cash", "drypowder", "dp", "/drypowder"):
        if len(tokens) < 2:
            return {"kind": "error", "message": "Usage: `cash 5000`, `cash +1000`, or `cash -500`"}
        arg1 = tokens[1].lower()
        if arg1 in ("add", "deposit", "+") and len(tokens) >= 3:
            m = _NUM_RE.match(tokens[2])
            if not m:
                return {"kind": "error", "message": "Invalid amount. Example: `cash +1000`"}
            return {"kind": "drypowder", "mode": "add", "amount": float(m.group(1))}
        if arg1 in ("withdraw", "sub", "remove", "-") and len(tokens) >= 3:
            m = _NUM_RE.match(tokens[2])
            if not m:
                return {"kind": "error", "message": "Invalid amount. Example: `cash -500`"}
            return {"kind": "drypowder", "mode": "withdraw", "amount": float(m.group(1))}
        if arg1.startswith("+"):
            m = _NUM_RE.match(arg1[1:])
            if m:
                return {"kind": "drypowder", "mode": "add", "amount": float(m.group(1))}
        if arg1.startswith("-"):
            m = _NUM_RE.match(arg1[1:])
            if m:
                return {"kind": "drypowder", "mode": "withdraw", "amount": float(m.group(1))}
        m = _NUM_RE.match(arg1)
        if not m:
            return {"kind": "error", "message": "Invalid amount. Example: `cash 5000`"}
        return {"kind": "drypowder", "mode": "set", "amount": float(m.group(1))}

    if cmd in ("buy", "sell", "/buy", "/sell"):
        action = "BUY" if "buy" in cmd else "SELL"
        rest = [t for t in tokens[1:] if t != "@"]
        if len(rest) < 2:
            return {"kind": "error", "message": f"Usage: `{action.lower()} 5 NVDA @ 135.50` or `{action.lower()} NVDA 5`"}

        ticker: Optional[str] = None
        nums: List[float] = []
        for tok in rest:
            nm = _NUM_RE.match(tok)
            if nm:
                nums.append(float(nm.group(1)))
                continue
            tm = _TICKER_RE.match(tok)
            if tm and ticker is None:
                ticker = tm.group(1).upper()
                continue
            return {"kind": "error", "message": f"Unrecognized token `{tok}`. Example: `{action.lower()} 5 NVDA @ 135.50`"}

        if not ticker or not nums:
            return {"kind": "error", "message": f"Usage: `{action.lower()} 5 NVDA @ 135.50`"}

        qty = nums[0]
        price = nums[1] if len(nums) >= 2 else None
        return {"kind": "trade", "action": action, "ticker": ticker, "quantity": qty, "price": price}

    return None


def execute_discord_trade(
    user_id: int,
    action: str,
    ticker: str,
    quantity: float,
    price: Optional[float] = None,
) -> Dict[str, Any]:
    """Logs a MANUAL BUY/SELL transaction and returns the inserted row + updated position."""
    clean_ticker = ticker.strip().lstrip("$").upper()
    resolved_price = float(price) if price is not None else 0.0
    price_source = "user"

    if resolved_price <= 0:
        live_map = fetch_current_prices([clean_ticker])
        resolved_price = float(live_map.get(clean_ticker) or 0.0)
        price_source = "live"
        if resolved_price <= 0:
            raise ValueError(
                f"Could not resolve live price for `{clean_ticker}`. Please include a price (e.g. `/{action.lower()} {clean_ticker} {quantity} 100.00`)."
            )

    tx_row = record_manual_transaction(
        user_id=user_id,
        ticker=clean_ticker,
        buy_price=resolved_price,
        quantity=quantity,
        transaction_type=action.upper(),
    )

    holding_after = None
    try:
        summary = get_portfolio(current_user={"id": user_id})
        holding_after = (summary.get("holdings") or {}).get(clean_ticker)
    except Exception as e:
        logger.warning(f"[DISCORD_BOT] Portfolio summary fetch after trade failed: {e}")

    return {
        "transaction": tx_row,
        "ticker": clean_ticker,
        "action": action.upper(),
        "quantity": float(tx_row.get("quantity", quantity)),
        "price": float(tx_row.get("buy_price", resolved_price)),
        "price_source": price_source,
        "holding_after": holding_after,
    }


def get_or_create_thread_session(
    thread_id: str,
    user_id: int,
    initial_title: Optional[str] = None,
) -> str:
    """Resolve an existing Oracle chat session for a Discord thread/DM or create one."""
    ensure_discord_threads_table()
    conn = get_db_connection_dict()
    cur = conn.cursor()
    try:
        cur.execute(
            f"SELECT session_id FROM {_SCHEMA}.mimir_discord_threads WHERE thread_id = %s",
            (str(thread_id),),
        )
        row = cur.fetchone()
        if row and row.get("session_id"):
            return str(row["session_id"])

        session_id = str(uuid.uuid4())
        title = (initial_title or f"Discord-{session_id[:6].upper()}")[:80]
        cur.execute(
            f"INSERT INTO {_SCHEMA}.mimir_chat_sessions (id, title, user_id) VALUES (%s, %s, %s)",
            (session_id, title, user_id),
        )
        cur.execute(
            f"""
            INSERT INTO {_SCHEMA}.mimir_discord_threads (thread_id, session_id, user_id)
            VALUES (%s, %s, %s)
            ON CONFLICT (thread_id) DO NOTHING
            """,
            (str(thread_id), session_id, user_id),
        )
        conn.commit()
        return session_id
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


def lookup_mapped_thread(thread_id: str) -> Optional[Dict[str, Any]]:
    ensure_discord_threads_table()
    conn = get_db_connection_dict()
    cur = conn.cursor()
    try:
        cur.execute(
            f"SELECT thread_id, session_id, user_id FROM {_SCHEMA}.mimir_discord_threads WHERE thread_id = %s",
            (str(thread_id),),
        )
        row = cur.fetchone()
        return dict(row) if row else None
    finally:
        cur.close()
        conn.close()


def run_discord_oracle_query(
    session_id: str,
    user_id: int,
    prompt: str,
    user_role: str = "user",
    daily_token_quota: int = 100,
) -> Dict[str, Any]:
    """Run one synchronous Oracle turn on a fresh DB connection (executed in a worker thread)."""
    db = get_db_connection_dict()
    try:
        return run_oracle_turn(
            session_id=session_id,
            user_id=user_id,
            content=prompt,
            db=db,
            user_role=user_role,
            daily_token_quota=daily_token_quota,
        )
    finally:
        db.close()


def _build_trade_embed(trade_res: Dict[str, Any], user: Dict[str, Any]) -> discord.Embed:
    action = trade_res["action"]
    ticker = trade_res["ticker"]
    qty = trade_res["quantity"]
    price = trade_res["price"]
    total = round(qty * price, 2)
    is_buy = action == "BUY"
    color = 0x00C896 if is_buy else 0xFF4C5B
    emoji = "🟢" if is_buy else "🔴"

    embed = discord.Embed(
        title=f"{emoji} {action} Logged — ${ticker}",
        color=color,
    )
    price_note = " *(live price)*" if trade_res.get("price_source") == "live" else ""
    embed.add_field(name="Shares", value=f"`{qty:g}`", inline=True)
    embed.add_field(name="Price", value=f"`${price:,.2f}`{price_note}", inline=True)
    embed.add_field(name="Total", value=f"`${total:,.2f}`", inline=True)

    h = trade_res.get("holding_after")
    if h and float(h.get("quantity", 0)) > 0.0001:
        pl = float(h.get("profit_loss", 0.0))
        pl_pct = float(h.get("profit_loss_pct", 0.0))
        embed.add_field(
            name="Updated Position",
            value=(
                f"`{float(h['quantity']):g}` sh @ avg `${float(h['avg_buy_price']):,.2f}` "
                f"| Val `${float(h['current_value']):,.2f}` | P&L `{pl:+,.2f} ({pl_pct:+.1f}%)`"
            ),
            inline=False,
        )
    elif not is_buy:
        embed.add_field(name="Updated Position", value=f"`{ticker}` closed (0 shares remaining)", inline=False)

    tx_id = (trade_res.get("transaction") or {}).get("id")
    embed.set_footer(text=f"MIMIR Portfolio (MANUAL) • User: {user['username']} • Tx #{tx_id}")
    return embed


def _build_portfolio_embed(user: Dict[str, Any], ticker_filter: Optional[str] = None) -> discord.Embed:
    summary = get_portfolio(current_user={"id": user["id"]})
    holdings = summary.get("holdings") or {}
    active = [
        h for t, h in sorted(holdings.items())
        if float(h.get("quantity", 0)) > 0.0001 and (not ticker_filter or t == ticker_filter.upper())
    ]

    dp_val = 0.0
    try:
        cp_state = get_user_portfolio_state(user["id"])
        dp_val = float(cp_state.get("dry_powder", 0.0))
    except Exception:
        dp_val = float(user.get("dry_powder") or 0.0)

    total_val = float(summary.get("total_value", 0.0))
    total_pl = float(summary.get("total_profit_loss", 0.0))
    total_pl_pct = float(summary.get("total_profit_loss_pct", 0.0))

    embed = discord.Embed(
        title=f"📊 MIMIR Portfolio — {user['username']}" + (f" (${ticker_filter.upper()})" if ticker_filter else ""),
        color=0x00E5F2,
    )
    embed.add_field(name="Holdings Value", value=f"`${total_val:,.2f}`", inline=True)
    embed.add_field(name="Unrealized P&L", value=f"`{total_pl:+,.2f} ({total_pl_pct:+.2f}%)`", inline=True)
    embed.add_field(name="Dry Powder", value=f"`${dp_val:,.2f}`", inline=True)

    if not active:
        embed.description = "No active holdings matching filter." if ticker_filter else "Portfolio currently has no open positions."
    else:
        lines = []
        for h in active[:15]:
            pl = float(h.get("profit_loss", 0.0))
            pl_pct = float(h.get("profit_loss_pct", 0.0))
            lines.append(
                f"**{h['ticker']}** `{float(h['quantity']):g}` sh @ `${float(h['avg_buy_price']):,.2f}` "
                f"→ `${float(h['current_price']):,.2f}` (`{pl:+,.2f}` / `{pl_pct:+.1f}%`)"
            )
        if len(active) > 15:
            lines.append(f"*...and {len(active) - 15} more positions*")
        embed.description = "\n".join(lines)[:4000]

    return embed


def _build_drypowder_embed(dp_res: Dict[str, Any], user: Dict[str, Any]) -> discord.Embed:
    embed = discord.Embed(title="💰 Dry Powder Updated", color=0xFFD700)
    embed.add_field(name="Previous Cash", value=f"`${dp_res['previous_dry_powder']:,.2f}`", inline=True)
    embed.add_field(name="New Dry Powder", value=f"**`${dp_res['dry_powder']:,.2f}`**", inline=True)
    embed.add_field(name="Total Equity", value=f"`${dp_res['total_budget']:,.2f}`", inline=True)
    embed.set_footer(text=f"MIMIR Co-Pilot • User: {user['username']}")
    return embed


class UndoTradeView(discord.ui.View):
    def __init__(self, user_id: int, discord_user_id: int, tx_id: int):
        super().__init__(timeout=900)
        self.user_id = user_id
        self.discord_user_id = str(discord_user_id)
        self.tx_id = tx_id

    @discord.ui.button(label="Undo Trade", style=discord.ButtonStyle.danger, emoji="↩️")
    async def undo_button(self, interaction: discord.Interaction, button: discord.ui.Button):
        if str(interaction.user.id) != self.discord_user_id:
            await interaction.response.send_message("Only the trade owner can undo this entry.", ephemeral=True)
            return

        deleted = await asyncio.to_thread(delete_manual_transaction, self.user_id, self.tx_id)
        button.disabled = True
        if deleted:
            button.label = "Reverted"
            await interaction.response.edit_message(
                content=f"↩️ Reverted **{deleted['transaction_type']}** `{float(deleted['quantity']):g}` **{deleted['ticker']}** @ `${float(deleted['buy_price']):,.2f}` (Tx #{deleted['id']}).",
                view=self,
            )
        else:
            button.label = "Already Removed"
            await interaction.response.edit_message(
                content=f"Transaction #{self.tx_id} was already deleted.",
                view=self,
            )


async def _send_oracle_reply_chunks(
    target_channel: discord.abc.Messageable,
    raw_markdown: str,
    title_hint: str = "MIMIR_Oracle_Report",
    reply_to: Optional[discord.Message] = None,
):
    formatted = format_for_discord(raw_markdown)
    chunks = chunk_discord_message(formatted, max_len=1900)

    attach_file = None
    if len(formatted) > 6000:
        try:
            docx_buf = await asyncio.to_thread(markdown_to_docx, raw_markdown, title_hint)
            safe_name = re.sub(r"[^A-Za-z0-9_\-]+", "_", title_hint)[:32] or "MIMIR_Oracle"
            attach_file = discord.File(io.BytesIO(docx_buf.getvalue()), filename=f"{safe_name}.docx")
        except Exception as e:
            logger.warning(f"[DISCORD_BOT] Failed building docx attachment: {e}")

    for idx, chunk in enumerate(chunks):
        is_last = idx == len(chunks) - 1
        kwargs: Dict[str, Any] = {}
        if is_last and attach_file is not None:
            kwargs["file"] = attach_file
        if idx == 0 and reply_to is not None:
            await reply_to.reply(chunk, mention_author=False, **kwargs)
        else:
            await target_channel.send(chunk, **kwargs)


class MimirDiscordBot(discord.Client):
    def __init__(self):
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(intents=intents)
        self.tree = app_commands.CommandTree(self)
        self._register_commands()

    def _register_commands(self):
        @self.tree.command(name="buy", description="Log a real portfolio BUY transaction")
        @app_commands.describe(ticker="Stock ticker (e.g. NVDA)", qty="Number of shares", price="Execution price (optional: uses live price)")
        async def cmd_buy(interaction: discord.Interaction, ticker: str, qty: float, price: Optional[float] = None):
            await self._handle_slash_trade(interaction, "BUY", ticker, qty, price)

        @self.tree.command(name="sell", description="Log a real portfolio SELL transaction")
        @app_commands.describe(ticker="Stock ticker (e.g. NVDA)", qty="Number of shares", price="Execution price (optional: uses live price)")
        async def cmd_sell(interaction: discord.Interaction, ticker: str, qty: float, price: Optional[float] = None):
            await self._handle_slash_trade(interaction, "SELL", ticker, qty, price)

        @self.tree.command(name="drypowder", description="Update your available cash (dry powder)")
        @app_commands.describe(amount="Dollar amount", mode="set (exact balance), add (deposit), or withdraw")
        @app_commands.choices(mode=[
            app_commands.Choice(name="Set exact balance", value="set"),
            app_commands.Choice(name="Add / deposit cash", value="add"),
            app_commands.Choice(name="Withdraw cash", value="withdraw"),
        ])
        async def cmd_drypowder(interaction: discord.Interaction, amount: float, mode: str = "set"):
            user = await asyncio.to_thread(resolve_mimir_user_by_discord_id, interaction.user.id)
            if not user:
                await interaction.response.send_message(
                    f"Discord ID `{interaction.user.id}` is not linked to a MIMIR account. Add it in Portfolio → Co-Pilot Settings.",
                    ephemeral=True,
                )
                return
            await interaction.response.defer(thinking=True)
            try:
                res = await asyncio.to_thread(set_user_dry_powder, user["id"], amount, mode)
                embed = _build_drypowder_embed(res, user)
                await interaction.followup.send(embed=embed)
            except Exception as e:
                await interaction.followup.send(f"❌ Failed updating dry powder: {e}")

        @self.tree.command(name="portfolio", description="View your current MIMIR portfolio holdings and dry powder")
        @app_commands.describe(ticker="Optional ticker filter")
        async def cmd_portfolio(interaction: discord.Interaction, ticker: Optional[str] = None):
            user = await asyncio.to_thread(resolve_mimir_user_by_discord_id, interaction.user.id)
            if not user:
                await interaction.response.send_message(
                    f"Discord ID `{interaction.user.id}` is not linked to a MIMIR account.",
                    ephemeral=True,
                )
                return
            await interaction.response.defer(thinking=True)
            try:
                embed = await asyncio.to_thread(_build_portfolio_embed, user, ticker)
                await interaction.followup.send(embed=embed)
            except Exception as e:
                await interaction.followup.send(f"❌ Error loading portfolio: {e}")

        @self.tree.command(name="undo", description="Revert your most recent manual trade entry")
        async def cmd_undo(interaction: discord.Interaction):
            user = await asyncio.to_thread(resolve_mimir_user_by_discord_id, interaction.user.id)
            if not user:
                await interaction.response.send_message(
                    f"Discord ID `{interaction.user.id}` is not linked to a MIMIR account.",
                    ephemeral=True,
                )
                return
            await interaction.response.defer(thinking=True)
            deleted = await asyncio.to_thread(delete_manual_transaction, user["id"], None)
            if not deleted:
                await interaction.followup.send("No manual transactions found to undo.")
            else:
                await interaction.followup.send(
                    f"↩️ Reverted **{deleted['transaction_type']}** `{float(deleted['quantity']):g}` **{deleted['ticker']}** @ `${float(deleted['buy_price']):,.2f}` (Tx #{deleted['id']})."
                )

        @self.tree.command(name="oracle", description="Start a conversation thread with the MIMIR Oracle")
        @app_commands.describe(ask="Your question for the MIMIR Oracle")
        async def cmd_oracle(interaction: discord.Interaction, ask: str):
            user = await asyncio.to_thread(resolve_mimir_user_by_discord_id, interaction.user.id)
            if not user:
                await interaction.response.send_message(
                    f"Discord ID `{interaction.user.id}` is not linked to a MIMIR account.",
                    ephemeral=True,
                )
                return

            await interaction.response.defer(thinking=True)
            try:
                target_channel = interaction.channel
                thread_key = str(interaction.channel_id)
                use_thread = False

                if isinstance(interaction.channel, discord.TextChannel):
                    try:
                        seed_msg = await interaction.followup.send(
                            f"🧠 **Opening Oracle Thread for {user['username']}:** *{ask[:120]}*",
                            wait=True,
                        )
                        thread = await seed_msg.create_thread(name=f"Oracle: {ask[:75]}")
                        target_channel = thread
                        thread_key = str(thread.id)
                        use_thread = True
                    except Exception as te:
                        logger.warning(f"[DISCORD_BOT] Thread creation fallback: {te}")

                session_id = await asyncio.to_thread(
                    get_or_create_thread_session, thread_key, user["id"], ask[:60]
                )
                res = await asyncio.to_thread(
                    run_discord_oracle_query,
                    session_id,
                    user["id"],
                    ask,
                    user.get("role", "user"),
                    int(user.get("daily_token_quota") or 100),
                )
                if res.get("new_title") and isinstance(target_channel, discord.Thread):
                    try:
                        await target_channel.edit(name=res["new_title"][:90])
                    except Exception:
                        pass

                if use_thread:
                    await _send_oracle_reply_chunks(target_channel, res["content"], title_hint=res.get("new_title") or ask[:40])
                else:
                    formatted = format_for_discord(res["content"])
                    chunks = chunk_discord_message(formatted, max_len=1900)
                    await interaction.followup.send(chunks[0])
                    for chunk in chunks[1:]:
                        await interaction.channel.send(chunk)
            except Exception as e:
                await interaction.followup.send(f"❌ Oracle error: {e}")

    async def _handle_slash_trade(
        self,
        interaction: discord.Interaction,
        action: str,
        ticker: str,
        qty: float,
        price: Optional[float],
    ):
        user = await asyncio.to_thread(resolve_mimir_user_by_discord_id, interaction.user.id)
        if not user:
            await interaction.response.send_message(
                f"Discord ID `{interaction.user.id}` is not linked to a MIMIR account. Add it in Portfolio → Co-Pilot Settings.",
                ephemeral=True,
            )
            return

        await interaction.response.defer(thinking=True)
        try:
            trade_res = await asyncio.to_thread(execute_discord_trade, user["id"], action, ticker, qty, price)
            embed = await asyncio.to_thread(_build_trade_embed, trade_res, user)
            tx_id = (trade_res.get("transaction") or {}).get("id")
            view = UndoTradeView(user["id"], interaction.user.id, tx_id) if tx_id else None
            await interaction.followup.send(embed=embed, view=view)
        except Exception as e:
            await interaction.followup.send(f"❌ Trade failed: {e}")

    async def setup_hook(self):
        ensure_discord_threads_table()
        guild_id = (settings.discord_guild_id or "").strip()
        if guild_id.isdigit():
            guild = discord.Object(id=int(guild_id))
            self.tree.copy_global_to(guild=guild)
            await self.tree.sync(guild=guild)
            logger.info(f"[DISCORD_BOT] Slash commands synced to guild {guild_id}.")
        else:
            await self.tree.sync()
            logger.info("[DISCORD_BOT] Slash commands synced globally.")

    async def on_ready(self):
        logger.info(f"[DISCORD_BOT] Connected to Discord Gateway as {self.user} (id={self.user.id})")

    async def on_message(self, message: discord.Message):
        if message.author.bot:
            return

        bot_channels = get_bot_channel_ids()
        trades_cid = (bot_channels.get("trades") or "").strip()
        oracle_cid = (bot_channels.get("oracle") or "").strip()
        channel_id_str = str(message.channel.id)
        is_dm = isinstance(message.channel, discord.DMChannel)
        is_thread = isinstance(message.channel, discord.Thread)

        # 1. Reply inside an existing mapped Oracle Thread
        if is_thread:
            mapped = await asyncio.to_thread(lookup_mapped_thread, channel_id_str)
            if mapped:
                user = await asyncio.to_thread(resolve_mimir_user_by_discord_id, message.author.id)
                if not user or user["id"] != mapped["user_id"]:
                    await message.reply("Your Discord account is not authorized for this Oracle thread.", mention_author=False)
                    return
                await self._run_and_reply_oracle(message, message.channel, mapped["session_id"], user, message.content)
                return

        # 2. #mimir-trades channel -> parse shorthand trade/cash/portfolio commands
        if trades_cid and channel_id_str == trades_cid:
            parsed = parse_trade_shorthand(message.content)
            if not parsed:
                return
            await self._dispatch_shorthand(message, parsed)
            return

        # 3. #mimir-oracle channel -> auto-open a thread and start a new Oracle session
        if oracle_cid and channel_id_str == oracle_cid:
            user = await asyncio.to_thread(resolve_mimir_user_by_discord_id, message.author.id)
            if not user:
                await message.reply(
                    f"Discord ID `{message.author.id}` is not linked to a MIMIR account.",
                    mention_author=False,
                )
                return
            prompt = message.content.strip()
            if not prompt:
                return
            target_ch = message.channel
            thread_key = channel_id_str
            try:
                thread = await message.create_thread(name=f"Oracle: {prompt[:75]}")
                target_ch = thread
                thread_key = str(thread.id)
            except Exception as te:
                logger.warning(f"[DISCORD_BOT] Could not create thread in #mimir-oracle: {te}")

            session_id = await asyncio.to_thread(get_or_create_thread_session, thread_key, user["id"], prompt[:60])
            await self._run_and_reply_oracle(message if target_ch == message.channel else None, target_ch, session_id, user, prompt)
            return

        # 4. Direct Message (DM) -> shorthand trade if matched, else persistent DM Oracle chat
        if is_dm:
            parsed = parse_trade_shorthand(message.content)
            if parsed:
                await self._dispatch_shorthand(message, parsed)
                return
            user = await asyncio.to_thread(resolve_mimir_user_by_discord_id, message.author.id)
            if not user:
                await message.reply(f"Discord ID `{message.author.id}` is not linked to a MIMIR account.")
                return
            dm_key = f"dm:{message.channel.id}"
            session_id = await asyncio.to_thread(get_or_create_thread_session, dm_key, user["id"], f"DM-{user['username']}")
            await self._run_and_reply_oracle(message, message.channel, session_id, user, message.content)

    async def _dispatch_shorthand(self, message: discord.Message, parsed: Dict[str, Any]):
        user = await asyncio.to_thread(resolve_mimir_user_by_discord_id, message.author.id)
        if not user:
            await message.reply(
                f"Discord ID `{message.author.id}` is not linked to a MIMIR account. Add it in Portfolio → Co-Pilot Settings.",
                mention_author=False,
            )
            return

        kind = parsed["kind"]
        if kind == "error":
            await message.reply(parsed["message"], mention_author=False)
            return
        if kind == "undo":
            deleted = await asyncio.to_thread(delete_manual_transaction, user["id"], None)
            if not deleted:
                await message.reply("No manual transactions found to undo.", mention_author=False)
            else:
                await message.reply(
                    f"↩️ Reverted **{deleted['transaction_type']}** `{float(deleted['quantity']):g}` **{deleted['ticker']}** @ `${float(deleted['buy_price']):,.2f}` (Tx #{deleted['id']}).",
                    mention_author=False,
                )
            return
        if kind == "portfolio":
            embed = await asyncio.to_thread(_build_portfolio_embed, user, parsed.get("ticker"))
            await message.reply(embed=embed, mention_author=False)
            return
        if kind == "drypowder":
            try:
                res = await asyncio.to_thread(set_user_dry_powder, user["id"], parsed["amount"], parsed["mode"])
                embed = _build_drypowder_embed(res, user)
                await message.reply(embed=embed, mention_author=False)
            except Exception as e:
                await message.reply(f"❌ Failed updating dry powder: {e}", mention_author=False)
            return
        if kind == "trade":
            try:
                trade_res = await asyncio.to_thread(
                    execute_discord_trade,
                    user["id"],
                    parsed["action"],
                    parsed["ticker"],
                    parsed["quantity"],
                    parsed.get("price"),
                )
                embed = await asyncio.to_thread(_build_trade_embed, trade_res, user)
                tx_id = (trade_res.get("transaction") or {}).get("id")
                view = UndoTradeView(user["id"], message.author.id, tx_id) if tx_id else None
                await message.reply(embed=embed, view=view, mention_author=False)
            except Exception as e:
                await message.reply(f"❌ Trade failed: {e}", mention_author=False)

    async def _run_and_reply_oracle(
        self,
        reply_to: Optional[discord.Message],
        target_channel: discord.abc.Messageable,
        session_id: str,
        user: Dict[str, Any],
        prompt: str,
    ):
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            return
        try:
            async with target_channel.typing():
                res = await asyncio.to_thread(
                    run_discord_oracle_query,
                    session_id,
                    user["id"],
                    clean_prompt,
                    user.get("role", "user"),
                    int(user.get("daily_token_quota") or 100),
                )
            if res.get("new_title") and isinstance(target_channel, discord.Thread):
                try:
                    await target_channel.edit(name=res["new_title"][:90])
                except Exception:
                    pass
            await _send_oracle_reply_chunks(
                target_channel,
                res["content"],
                title_hint=res.get("new_title") or clean_prompt[:40],
                reply_to=reply_to,
            )
        except Exception as e:
            err_txt = f"❌ Oracle error: {e}"
            if reply_to is not None:
                await reply_to.reply(err_txt, mention_author=False)
            else:
                await target_channel.send(err_txt)


async def _run_bot_forever(token: str):
    global _bot_instance
    _bot_instance = MimirDiscordBot()
    try:
        await _bot_instance.start(token)
    except asyncio.CancelledError:
        pass
    except Exception as e:
        logger.error(f"[DISCORD_BOT] Gateway loop exited with error: {e}")
    finally:
        if _bot_instance and not _bot_instance.is_closed():
            await _bot_instance.close()


def start_discord_bot():
    """Launch the Discord Gateway Bot on FastAPI's event loop if DISCORD_BOT_TOKEN is configured."""
    global _bot_task
    token = (getattr(settings, "discord_bot_token", "") or "").strip()
    if not token:
        logger.info("[DISCORD_BOT] DISCORD_BOT_TOKEN not set; two-way Discord bot disabled.")
        return

    if _bot_task is not None and not _bot_task.done():
        return

    try:
        loop = asyncio.get_running_loop()
        _bot_task = loop.create_task(_run_bot_forever(token))
        logger.info("[DISCORD_BOT] Scheduled two-way Discord Gateway bot startup.")
    except RuntimeError as e:
        logger.warning(f"[DISCORD_BOT] No running event loop at startup: {e}")


async def stop_discord_bot():
    """Gracefully close the Discord Gateway connection on server shutdown."""
    global _bot_instance, _bot_task
    if _bot_instance and not _bot_instance.is_closed():
        try:
            await _bot_instance.close()
        except Exception:
            pass
    if _bot_task and not _bot_task.done():
        _bot_task.cancel()
        try:
            await _bot_task
        except asyncio.CancelledError:
            pass
    _bot_instance = None
    _bot_task = None
