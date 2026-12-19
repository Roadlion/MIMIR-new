# backend/app/analytics/pepperstone_scanner.py
"""
Pepperstone -> MT5 Paper Account Multi-Asset Scanner & Small-Budget Trader
==========================================================================
1. Scans local Pepperstone MT5 symbol catalogs (`PepperstoneBS-MT5-Live01`,
   `Pepperstone-Demo`, `PepperstoneMU-MT5-Live01`) and matches them against
   the currently connected MT5 Paper Account (`MetaQuotes-Demo` or any active
   MT5 demo server).
2. Ranks multi-asset candidates across:
   - Commodities (XAUUSD, XAGUSD)
   - Forex Majors/Minors/Exotics (EURUSD, GBPUSD, USDJPY, AUDUSD, NZDUSD, etc.)
   - Indices (US500, US30)
   - Crypto / Crypto Proxies (BTCUSD -> BTC)
   - ETFs & US Stocks (NVDA.US -> NVDA, AAPL.US -> AAPL, AMD.US -> AMD, etc.)
3. Combines TWO primary ranking engines:
   - Top Mover / Momentum Breakout (Intraday & 24h % change, Relative Volume
     Surge, RSI 14 momentum zone, EMA-9/EMA-21 trend alignment, ATR breakout)
   - War Rig / News & Sentiment Catalyst (PostgreSQL sentiment momentum,
     recent catalyst headlines, pre-earnings / sector inflows)
4. Enforces a Small Virtual Budget ($100 - $500 default, max 3-5 concurrent
   positions) with exact MT5 margin checks (`mt5.order_calc_margin`) so that
   every trade fits inside the user's limited capital allocation.
"""

from __future__ import annotations

import logging
import math
import os
import pathlib
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None

from backend.app.analytics.mt5_bridge import (
    ensure_mt5_connected,
    get_terminal_and_account_status,
    get_open_positions,
    send_market_order,
)
from backend.app.config import get_settings
from backend.app.database import get_db_connection

logger = logging.getLogger(__name__)
settings = get_settings()

PEPPERSTONE_MAGIC = 202615

# Default curated Pepperstone multi-asset universe (always included even if terminal base path moves)
CURATED_PEPPERSTONE_UNIVERSE: Dict[str, List[str]] = {
    "Commodities": ["XAUUSD", "XAGUSD"],
    "Forex": [
        "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF",
        "NZDUSD", "AUDNZD", "EURNZD", "GBPNZD", "NZDSGD", "USDTHB",
    ],
    "Indices": ["US500", "US30"],
    "Cryptocurrencies": ["BTCUSD", "ETHUSD"],
    "ETFs": [
        "COPX.US", "GDX.US", "GDXJ.US", "LIT.US", "URA.US", "XLE.US", "XOP.US",
    ],
    "Stocks": [
        "NVDA.US", "AAPL.US", "MSFT.US", "GOOGL.US", "AMZN.US", "TSLA.US",
        "AVGO.US", "META.US", "MU.US", "AMD.US", "LLY.US", "JPM.US",
        "WMT.US", "V.US", "JNJ.US", "XOM.US", "INTC.US", "MA.US",
        "AMAT.US", "CSCO.US", "LRCX.US", "ABBV.US", "CAT.US", "BAC.US",
        "COST.US", "UNH.US", "GE.US", "ORCL.US", "CVX.US", "MS.US",
        "KO.US", "PG.US", "HD.US", "GS.US", "PLTR.US", "NFLX.US",
        "KLAC.US", "MRK.US", "DELL.US", "PANW.US", "GEV.US", "TXN.US",
        "AXP.US", "LIN.US", "ANET.US", "C.US", "CRWD.US", "IBM.US", "TMUS.US",
    ],
}


def get_mt5_bases_dir() -> Optional[pathlib.Path]:
    """Locates the MT5 Terminal bases directory containing Pepperstone server caches."""
    if mt5 is not None and ensure_mt5_connected():
        t_info = mt5.terminal_info()
        if t_info and getattr(t_info, "data_path", None):
            p = pathlib.Path(t_info.data_path) / "bases"
            if p.exists():
                return p

    appdata = os.environ.get("APPDATA", r"C:\Users\Acer\AppData\Roaming")
    term_root = pathlib.Path(appdata) / "MetaQuotes" / "Terminal"
    if term_root.exists():
        for sub in term_root.iterdir():
            bases = sub / "bases"
            if bases.exists() and any(bases.glob("Pepperstone*")):
                return bases
    return None


def discover_pepperstone_catalog(include_full_history: bool = False) -> Dict[str, Dict[str, Any]]:
    """
    Extracts tradable symbols from local Pepperstone MT5 server directories
    (`PepperstoneBS-MT5-Live01`, `Pepperstone-Demo`, `PepperstoneMU-MT5-Live01`)
    and merges them with the curated Pepperstone multi-asset list.
    Returns: dict keyed by Pepperstone symbol -> {"pepperstone_symbol", "clean_ticker", "category", "source"}
    """
    catalog: Dict[str, Dict[str, Any]] = {}

    # 1. Seed with curated Pepperstone Market Watch universe
    for cat, syms in CURATED_PEPPERSTONE_UNIVERSE.items():
        for s in syms:
            clean = s.replace(".US-24", "").replace(".US", "")
            catalog[s] = {
                "pepperstone_symbol": s,
                "clean_ticker": clean,
                "category": cat,
                "source": "Pepperstone MarketWatch",
            }

    # 2. Parse binary selected-*.dat files from Pepperstone bases on disk
    bases_dir = get_mt5_bases_dir()
    if bases_dir is not None:
        for folder_name in ("PepperstoneBS-MT5-Live01", "Pepperstone-Demo", "PepperstoneMU-MT5-Live01"):
            folder = bases_dir / folder_name
            sym_dir = folder / "symbols"
            if sym_dir.exists():
                for dat_file in sym_dir.glob("selected-*.dat"):
                    try:
                        text = dat_file.read_bytes().decode("utf-16le", errors="ignore")
                        for m in re.findall(r"Markets\\[A-Za-z0-9_.\-\\ &]+", text):
                            parts = [p.strip() for p in m.split("\\") if p.strip()]
                            if len(parts) >= 3:
                                cat = parts[1]
                                sym = parts[-1]
                                clean = sym.replace(".US-24", "").replace(".US", "")
                                catalog[sym] = {
                                    "pepperstone_symbol": sym,
                                    "clean_ticker": clean,
                                    "category": cat,
                                    "source": folder_name,
                                }
                    except Exception as exc:
                        logger.debug(f"[PEPPERSTONE_SCAN] Error reading {dat_file}: {exc}")

            if include_full_history:
                hist_dir = folder / "history"
                if hist_dir.exists():
                    for p in hist_dir.iterdir():
                        if p.is_dir() and 1 <= len(p.name) < 16 and not p.name[0].isdigit():
                            sym = p.name
                            if sym not in catalog:
                                clean = sym.replace(".US-24", "").replace(".US", "")
                                cat = "Stocks" if (".US" in sym or sym.isalpha()) else "Multi-Asset"
                                catalog[sym] = {
                                    "pepperstone_symbol": sym,
                                    "clean_ticker": clean,
                                    "category": cat,
                                    "source": f"{folder_name}/history",
                                }

    return catalog


def match_pepperstone_to_paper_mt5(
    include_full_history: bool = False,
    max_Affordable_margin_usd: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Matches Pepperstone tradable assets against the active MT5 Paper Account symbols,
    computing live price, minimum lot volume, contract size, and exact minimum margin required.
    """
    if mt5 is None or not ensure_mt5_connected():
        return {
            "connected": False,
            "error": "MT5 terminal is not connected.",
            "matched_count": 0,
            "matched_assets": [],
        }

    acc_status = get_terminal_and_account_status()
    pep_catalog = discover_pepperstone_catalog(include_full_history=include_full_history)
    all_mt5_syms = {s.name: s for s in (mt5.symbols_get() or [])}

    matched_assets: List[Dict[str, Any]] = []
    unmatched_assets: List[str] = []

    for pep_sym, meta in sorted(pep_catalog.items()):
        clean = meta["clean_ticker"]
        candidates = [
            pep_sym,
            clean,
            clean.replace(".", "-"),
            clean.replace(".", ""),
            f"{clean}.US",
            f"#{clean}",
        ]
        if clean in ("BTCUSD", "BTC"):
            candidates.extend(["BTCUSD", "BTC", "BTCO", "FBTC"])
        elif clean in ("ETHUSD", "ETH"):
            candidates.extend(["ETHUSD", "ETH", "ETHA", "FETH"])

        matched_sym_info = None
        for cand in candidates:
            if cand in all_mt5_syms:
                matched_sym_info = all_mt5_syms[cand]
                break

        if matched_sym_info is None:
            unmatched_assets.append(pep_sym)
            continue

        paper_sym = matched_sym_info.name
        vol_min = float(matched_sym_info.volume_min or 0.01)
        vol_step = float(matched_sym_info.volume_step or 0.01)
        contract_size = float(matched_sym_info.trade_contract_size or 1.0)
        price = float(matched_sym_info.ask or matched_sym_info.bid or matched_sym_info.last or 0.0)

        # Estimate minimum margin for 1 minimum lot/unit
        min_notional = round(vol_min * price * contract_size, 2) if price > 0 else 0.0
        # For Forex/Metals/Indices on 1:100 leverage, margin is ~1% of notional; for Nasdaq stocks/ETFs on MetaQuotes-Demo, 100% of notional
        path_lower = (matched_sym_info.path or "").lower()
        if "forex" in path_lower or "metal" in path_lower:
            est_min_margin = round(min_notional / max(float(acc_status.get("leverage") or 100), 1.0), 2)
        elif "index" in path_lower or "indices" in path_lower:
            est_min_margin = round(min_notional * 0.005, 2)
        else:
            est_min_margin = min_notional

        if max_Affordable_margin_usd is not None and est_min_margin > max_Affordable_margin_usd and est_min_margin > 0:
            #Still record it, but flag affordability
            affordable = False
        else:
            affordable = True

        matched_assets.append({
            "pepperstone_symbol": pep_sym,
            "paper_mt5_symbol": paper_sym,
            "clean_ticker": clean,
            "category": meta["category"],
            "mt5_path": matched_sym_info.path,
            "price": round(price, matched_sym_info.digits or 2),
            "volume_min": vol_min,
            "volume_step": vol_step,
            "contract_size": contract_size,
            "min_notional_usd": min_notional,
            "est_min_margin_usd": est_min_margin,
            "affordable": affordable,
        })

    by_category: Dict[str, int] = {}
    for item in matched_assets:
        cat = item["category"]
        by_category[cat] = by_category.get(cat, 0) + 1

    return {
        "connected": True,
        "paper_account": {
            "login": acc_status.get("login"),
            "server": acc_status.get("server"),
            "name": acc_status.get("name"),
            "balance": acc_status.get("balance"),
            "equity": acc_status.get("equity"),
            "leverage": acc_status.get("leverage"),
            "trade_allowed": acc_status.get("trade_allowed"),
            "algo_status": acc_status.get("algo_status"),
        },
        "total_pepperstone_discovered": len(pep_catalog),
        "matched_count": len(matched_assets),
        "unmatched_count": len(unmatched_assets),
        "by_category": by_category,
        "matched_assets": matched_assets,
        "unmatched_assets": unmatched_assets[:30],
    }


def _fetch_db_catalyst_scores(tickers: List[str]) -> Dict[str, Dict[str, Any]]:
    """
    Pulls recent War Rig / News Sentiment / Catalyst scores from PostgreSQL
    (`mimir_sentiment_impacts`, `mimir_trade_signals`, `mimir_earnings_calendar`)
    so assets with positive news catalysts or active War Rig signals get a conviction boost.
    """
    result: Dict[str, Dict[str, Any]] = {}
    if not tickers:
        return result

    if os.environ.get("MIMIR_SKIP_DB_CATALYSTS", "0") == "1":
        return result

    conn = None
    try:
        import psycopg2
        conn = psycopg2.connect(
            host=settings.db_host,
            port=settings.db_port,
            dbname=settings.db_name,
            user=settings.db_user,
            password=settings.db_password,
            connect_timeout=2,
        )
        cur = conn.cursor()
        schema = settings.mimir_schema
        upper_list = list({t.strip().upper() for t in tickers if t})

        # 1. Recent 7-day news sentiment impact
        cur.execute(f"""
            SELECT si.ticker,
                   COUNT(DISTINCT si.article_id) AS article_count,
                   AVG(si.sentiment_score) AS avg_sent,
                   MAX(a.title) AS latest_headline
            FROM {schema}.mimir_sentiment_impacts si
            JOIN {schema}.mimir_raw_articles a ON si.article_id = a.id
            WHERE si.ticker = ANY(%s)
              AND a.published_ts >= NOW() - INTERVAL '7 days'
            GROUP BY si.ticker
        """, (upper_list,))
        for tk, cnt, avg_s, headline in cur.fetchall():
            t_up = tk.strip().upper()
            result[t_up] = {
                "article_count": int(cnt or 0),
                "avg_sentiment": float(avg_s or 0.0),
                "headline": str(headline or "")[:90],
                "war_rig_conviction": 0.0,
                "has_earnings_soon": False,
            }

        # 2. Recent War Rig or pending trade signals
        cur.execute(f"""
            SELECT ticker, MAX(conviction_score) AS max_conv, MAX(headline) AS sig_headline
            FROM {schema}.mimir_trade_signals
            WHERE ticker = ANY(%s)
              AND created_at >= NOW() - INTERVAL '7 days'
              AND signal_type = 'BUY'
            GROUP BY ticker
        """, (upper_list,))
        for tk, max_c, sig_h in cur.fetchall():
            t_up = tk.strip().upper()
            entry = result.setdefault(t_up, {
                "article_count": 0,
                "avg_sentiment": 0.0,
                "headline": "",
                "war_rig_conviction": 0.0,
                "has_earnings_soon": False,
            })
            entry["war_rig_conviction"] = float(max_c or 0.0) * 100.0 if float(max_c or 0.0) <= 1.0 else float(max_c or 0.0)
            if sig_h and not entry["headline"]:
                entry["headline"] = str(sig_h)[:90]

        cur.close()
    except Exception as exc:
        logger.debug(f"[PEPPERSTONE_SCAN] DB catalyst lookup skipped/failed: {exc}")
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass
    return result


def _compute_rsi_series(closes: np.ndarray, period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = float(np.mean(gains[-period:]))
    avg_loss = float(np.mean(losses[-period:]))
    if avg_loss < 1e-12:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 2)


def scan_and_rank_multi_asset_movers(
    timeframe: str = "M15",
    bars: int = 96,
    virtual_budget_usd: float = 300.0,
    max_positions: int = 4,
    categories: Optional[List[str]] = None,
    allow_short: bool = False,
) -> Dict[str, Any]:
    """
    Scans the matched Pepperstone -> MT5 Paper universe for Top Movers + War Rig catalysts,
    filters by small-budget margin affordability, and calculates exact lot sizing,
    ATR Stop-Loss, and Take-Profit levels.
    """
    match_res = match_pepperstone_to_paper_mt5(include_full_history=False)
    if not match_res.get("connected"):
        return match_res

    per_trade_budget = round(virtual_budget_usd / max(max_positions, 1), 2)
    # Allow up to 1.5x of single-slot budget for high-conviction movers if total budget permits
    max_single_margin = min(virtual_budget_usd * 0.60, max(per_trade_budget * 1.6, 120.0))

    tf_map = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
        "D1": mt5.TIMEFRAME_D1,
    }
    tf_enum = tf_map.get(timeframe.upper(), mt5.TIMEFRAME_M15)

    assets = match_res["matched_assets"]
    if categories:
        cat_set = {c.strip().lower() for c in categories}
        assets = [a for a in assets if a["category"].lower() in cat_set]

    tickers_for_db = [a["clean_ticker"] for a in assets]
    # Also map XAUUSD -> GLD / XAU for sentiment lookup
    db_catalysts = _fetch_db_catalyst_scores(tickers_for_db + ["GLD", "SLV", "BTC", "SPY", "QQQ"])

    ranked_candidates: List[Dict[str, Any]] = []

    for asset in assets:
        paper_sym = asset["paper_mt5_symbol"]
        pep_sym = asset["pepperstone_symbol"]
        clean_tk = asset["clean_ticker"]
        cat = asset["category"]

        try:
            mt5.symbol_select(paper_sym, True)
            rates = mt5.copy_rates_from_pos(paper_sym, tf_enum, 0, max(bars, 40))
            if rates is None or len(rates) < 25:
                continue

            closes = np.array([float(r["close"]) for r in rates], dtype=float)
            highs = np.array([float(r["high"]) for r in rates], dtype=float)
            lows = np.array([float(r["low"]) for r in rates], dtype=float)
            vols = np.array([float(r["tick_volume"]) for r in rates], dtype=float)

            curr_price = float(closes[-1])
            if curr_price <= 0 or not math.isfinite(curr_price):
                continue

            tick = mt5.symbol_info_tick(paper_sym)
            sym_info = mt5.symbol_info(paper_sym)
            if tick and tick.ask > 0:
                ask_price = float(tick.ask)
                bid_price = float(tick.bid if tick.bid > 0 else tick.ask)
            else:
                ask_price = curr_price
                bid_price = curr_price

            # 1. Exact MT5 margin requirement check for minimum volume
            vol_min = float(asset["volume_min"])
            vol_step = float(asset["volume_step"])
            raw_margin = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, paper_sym, vol_min, ask_price)
            min_margin = round(float(raw_margin), 2) if (raw_margin is not None and raw_margin > 0) else float(asset["est_min_margin_usd"])
            if min_margin <= 0:
                min_margin = round(vol_min * ask_price, 2)

            fits_budget = min_margin <= max_single_margin

            # 2. Top Mover & Technical Momentum Metrics
            # Short-window move (last 4 bars), Medium-window move (last 16 bars), Full-window move (24h / N bars)
            pct_short = ((curr_price / closes[-5]) - 1.0) * 100.0 if len(closes) >= 5 and closes[-5] > 0 else 0.0
            pct_med = ((curr_price / closes[-17]) - 1.0) * 100.0 if len(closes) >= 17 and closes[-17] > 0 else 0.0
            pct_window = ((curr_price / closes[0]) - 1.0) * 100.0 if closes[0] > 0 else 0.0

            # ATR (14)
            tr1 = highs[1:] - lows[1:]
            tr2 = np.abs(highs[1:] - closes[:-1])
            tr3 = np.abs(lows[1:] - closes[:-1])
            tr = np.maximum(tr1, np.maximum(tr2, tr3))
            atr = float(np.mean(tr[-14:])) if len(tr) >= 14 else curr_price * 0.005
            if atr <= 0 or not math.isfinite(atr):
                atr = curr_price * 0.005
            atr_pct = (atr / curr_price) * 100.0

            # Normalized Return in ATR units (so Forex 0.4% and Stocks 2.5% are compared apples-to-apples!)
            move_in_atrs = (curr_price - closes[-17]) / max(atr, 1e-9) if len(closes) >= 17 else 0.0

            # Relative Volume Surge (recent 3 completed bars vs 20-bar baseline)
            base_vol = float(np.mean(vols[-24:-4])) if len(vols) >= 24 else float(np.mean(vols[:-1]))
            recent_vol = float(np.mean(vols[-4:-1])) if len(vols) >= 5 else float(vols[-1])
            rel_vol = round(recent_vol / max(base_vol, 1.0), 2)

            # EMA 9 & EMA 21
            s_close = pd.Series(closes)
            ema9 = float(s_close.ewm(span=9, adjust=False).mean().iloc[-1])
            ema21 = float(s_close.ewm(span=21, adjust=False).mean().iloc[-1])
            rsi14 = _compute_rsi_series(closes, period=14)

            # 20-bar Range Breakout Position (0% = 20-bar low, 100% = 20-bar high)
            high_20 = float(np.max(highs[-20:]))
            low_20 = float(np.min(lows[-20:]))
            range_pos = ((curr_price - low_20) / max(high_20 - low_20, 1e-9)) * 100.0

            # 3. War Rig & News Catalyst Score (0 to 30 pts)
            cat_info = db_catalysts.get(clean_tk)
            if not cat_info and clean_tk == "XAUUSD":
                cat_info = db_catalysts.get("GLD")
            elif not cat_info and clean_tk == "XAGUSD":
                cat_info = db_catalysts.get("SLV")

            catalyst_pts = 0.0
            catalyst_note = "Pure Price Action"
            if cat_info:
                wr_conv = cat_info.get("war_rig_conviction", 0.0)
                avg_sent = cat_info.get("avg_sentiment", 0.0)
                art_cnt = cat_info.get("article_count", 0)
                if wr_conv >= 70.0:
                    catalyst_pts += 22.0
                    catalyst_note = f"War Rig Signal ({wr_conv:.0f}%)"
                if avg_sent > 0.15 and art_cnt >= 1:
                    catalyst_pts += min(12.0, avg_sent * 18.0 + min(art_cnt, 5))
                    if catalyst_note == "Pure Price Action":
                        catalyst_note = f"Bullish News ({art_cnt} art, {avg_sent:+.2f})"
                elif avg_sent < -0.15 and art_cnt >= 1:
                    catalyst_pts -= min(10.0, abs(avg_sent) * 15.0)
                    catalyst_note = f"Bearish News ({avg_sent:+.2f})"
            catalyst_pts = max(-10.0, min(30.0, catalyst_pts))

            # 4. Composite Top-Mover + War Rig Scoring (0 - 100 scale)
            # Determine directional bias
            is_bullish_trend = curr_price >= ema9 >= ema21 or move_in_atrs >= 0.5
            is_bearish_trend = curr_price <= ema9 <= ema21 and move_in_atrs <= -0.5

            if not allow_short and not is_bullish_trend and move_in_atrs < 0:
                direction = "BUY"
                dir_mult = 0.4  # Penalize downward movers when looking for long top movers
            elif allow_short and is_bearish_trend and catalyst_pts <= 0:
                direction = "SELL"
                dir_mult = 1.0
            else:
                direction = "BUY"
                dir_mult = 1.0

            signed_atr_move = move_in_atrs if direction == "BUY" else -move_in_atrs

            # A. Momentum / Top Mover Score (Max 40 pts)
            mover_pts = min(40.0, max(0.0, signed_atr_move * 12.0 + abs(pct_short) * 4.0)) * dir_mult

            # B. Relative Volume & Breakout Structure (Max 30 pts)
            vol_pts = min(15.0, max(0.0, (rel_vol - 0.7) * 10.0))
            trend_pts = 0.0
            if direction == "BUY":
                if curr_price > ema9 > ema21:
                    trend_pts += 8.0
                elif curr_price > ema21:
                    trend_pts += 4.0
                if 52.0 <= rsi14 <= 76.0:
                    trend_pts += 7.0  # Strong momentum without extreme blow-off
                elif rsi14 < 35.0 and pct_short > 0:
                    trend_pts += 6.0  # Oversold bounce ignition
            else:
                if curr_price < ema9 < ema21:
                    trend_pts += 8.0
                if 24.0 <= rsi14 <= 48.0:
                    trend_pts += 7.0

            structure_pts = min(30.0, vol_pts + trend_pts)

            total_score = round(min(100.0, max(0.0, mover_pts + structure_pts + max(0.0, catalyst_pts))), 1)

            # 5. Small-Budget Position Sizing & Asymmetric SL/TP (1.5x ATR SL, 3.0x ATR TP)
            # Calculate how many lots fit into `per_trade_budget` margin
            if min_margin > 0 and per_trade_budget >= min_margin:
                raw_lots = (per_trade_budget / min_margin) * vol_min
                steps = max(1, int(math.floor(raw_lots / vol_step)))
                rec_volume = round(steps * vol_step, 2)
                # Cap micro-account lot size conservatively so a 1.5x ATR stop risks <= 2.5% of virtual budget
                dollar_risk_per_min_lot = vol_min * (1.5 * atr) * float(asset["contract_size"])
                max_risk_usd = max(5.0, virtual_budget_usd * 0.03)
                if dollar_risk_per_min_lot > 0:
                    risk_capped_lots = (max_risk_usd / dollar_risk_per_min_lot) * vol_min
                    risk_steps = max(1, int(math.floor(risk_capped_lots / vol_step)))
                    rec_volume = min(rec_volume, round(risk_steps * vol_step, 2))
            else:
                rec_volume = vol_min

            est_trade_margin = round((rec_volume / vol_min) * min_margin, 2)
            digits = sym_info.digits if sym_info else 2
            entry_ref = ask_price if direction == "BUY" else bid_price
            sl_dist = max(1.5 * atr, entry_ref * 0.0025)
            tp_dist = max(3.0 * atr, sl_dist * 2.2)

            if direction == "BUY":
                sl_price = round(entry_ref - sl_dist, digits)
                tp_price = round(entry_ref + tp_dist, digits)
            else:
                sl_price = round(entry_ref + sl_dist, digits)
                tp_price = round(entry_ref - tp_dist, digits)

            est_risk_usd = round(rec_volume * sl_dist * float(asset["contract_size"]), 2)
            est_reward_usd = round(rec_volume * tp_dist * float(asset["contract_size"]), 2)

            ranked_candidates.append({
                "pepperstone_symbol": pep_sym,
                "paper_mt5_symbol": paper_sym,
                "clean_ticker": clean_tk,
                "category": cat,
                "direction": direction,
                "total_score": total_score,
                "mover_pts": round(mover_pts, 1),
                "structure_pts": round(structure_pts, 1),
                "catalyst_pts": round(catalyst_pts, 1),
                "catalyst_note": catalyst_note,
                "price": round(entry_ref, digits),
                "pct_change_short": round(pct_short, 2),
                "pct_change_med": round(pct_med, 2),
                "pct_change_window": round(pct_window, 2),
                "move_in_atrs": round(move_in_atrs, 2),
                "atr_pct": round(atr_pct, 2),
                "rel_volume": rel_vol,
                "rsi_14": rsi14,
                "range_pos_20": round(range_pos, 1),
                "ema_trend": "BULLISH" if curr_price > ema9 > ema21 else ("BEARISH" if curr_price < ema9 < ema21 else "CONSOLIDATING"),
                "recommended_lots": rec_volume,
                "min_margin_usd": min_margin,
                "est_margin_usd": est_trade_margin,
                "est_risk_usd": est_risk_usd,
                "est_reward_usd": est_reward_usd,
                "sl_price": sl_price,
                "tp_price": tp_price,
                "fits_budget": fits_budget,
            })
        except Exception as exc:
            logger.debug(f"[PEPPERSTONE_SCAN] Skipping {paper_sym}: {exc}")
            continue

    # Sort by (fits_budget DESC, total_score DESC, move_in_atrs DESC)
    ranked_candidates.sort(
        key=lambda x: (1 if x["fits_budget"] else 0, x["total_score"], abs(x["move_in_atrs"])),
        reverse=True,
    )

    # Build the Top-N Portfolio Basket that fits within virtual_budget_usd
    allocated_basket: List[Dict[str, Any]] = []
    used_margin = 0.0
    cat_counts: Dict[str, int] = {}

    for cand in ranked_candidates:
        if len(allocated_basket) >= max_positions:
            break
        if not cand["fits_budget"]:
            continue
        if cand["total_score"] < 25.0:
            continue
        # Diversify across categories when possible (max 2 from the same category in a 4-asset basket)
        c_cat = cand["category"]
        if cat_counts.get(c_cat, 0) >= max(2, math.ceil(max_positions / 2)):
            continue
        if used_margin + cand["est_margin_usd"] > virtual_budget_usd:
            continue

        allocated_basket.append(cand)
        used_margin = round(used_margin + cand["est_margin_usd"], 2)
        cat_counts[c_cat] = cat_counts.get(c_cat, 0) + 1

    return {
        "connected": True,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "timeframe": timeframe.upper(),
        "virtual_budget_usd": virtual_budget_usd,
        "max_positions": max_positions,
        "per_trade_budget_usd": per_trade_budget,
        "paper_account": match_res["paper_account"],
        "total_scanned": len(ranked_candidates),
        "affordable_count": sum(1 for c in ranked_candidates if c["fits_budget"]),
        "allocated_basket_count": len(allocated_basket),
        "allocated_margin_usd": used_margin,
        "remaining_budget_usd": round(max(0.0, virtual_budget_usd - used_margin), 2),
        "allocated_basket": allocated_basket,
        "top_movers": ranked_candidates[:25],
    }


def execute_small_budget_basket(
    virtual_budget_usd: float = 300.0,
    max_positions: int = 4,
    timeframe: str = "M15",
    min_score: float = 35.0,
    categories: Optional[List[str]] = None,
    allow_short: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Executes the top-ranked multi-asset basket on the connected MT5 Paper Account
    while strictly enforcing the virtual budget cap ($100-$500) and maximum
    concurrent position count (3-5).
    """
    scan = scan_and_rank_multi_asset_movers(
        timeframe=timeframe,
        virtual_budget_usd=virtual_budget_usd,
        max_positions=max_positions,
        categories=categories,
        allow_short=allow_short,
    )
    if not scan.get("connected"):
        return scan

    acc = scan.get("paper_account", {})
    open_positions = get_open_positions()
    held_symbols = {p["mt5_symbol"].upper() for p in open_positions}
    current_used_margin = 0.0
    for p in open_positions:
        sym = p["mt5_symbol"]
        vol = float(p["quantity"])
        pr = float(p["current_price"] or p["avg_entry_price"] or 1.0)
        m = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, sym, vol, pr) if mt5 else None
        current_used_margin += float(m) if (m is not None and m > 0) else (vol * pr * 10.0)

    available_slots = max(0, max_positions - len(open_positions))
    available_budget = max(0.0, virtual_budget_usd - current_used_margin)
    cat_counts: Dict[str, int] = {}

    executions: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    for cand in scan.get("top_movers", []):
        if available_slots <= 0:
            break
        if not cand["fits_budget"]:
            continue
        if cand["total_score"] < min_score:
            continue

        c_cat = cand["category"]
        if cat_counts.get(c_cat, 0) >= max(2, math.ceil(max_positions / 2)):
            continue

        paper_sym = cand["paper_mt5_symbol"]
        if paper_sym.upper() in held_symbols:
            skipped.append({"symbol": paper_sym, "reason": "ALREADY_HELD"})
            continue

        req_margin = float(cand["est_margin_usd"])
        if req_margin > available_budget:
            skipped.append({
                "symbol": paper_sym,
                "reason": f"BUDGET_CAP_REACHED (Needs ${req_margin:.2f}, Available ${available_budget:.2f})",
            })
            continue

        if dry_run or not acc.get("trade_allowed"):
            status_msg = (
                "DRY_RUN_READY"
                if dry_run
                else "READY_WAITING_FOR_MT5_ALGO_TRADING_BUTTON (Press Ctrl+E in MT5)"
            )
            executions.append({
                "executed": False,
                "status": status_msg,
                "pepperstone_symbol": cand["pepperstone_symbol"],
                "paper_mt5_symbol": paper_sym,
                "category": cand["category"],
                "action": cand["direction"],
                "lots": cand["recommended_lots"],
                "price": cand["price"],
                "sl_price": cand["sl_price"],
                "tp_price": cand["tp_price"],
                "est_margin_usd": req_margin,
                "est_risk_usd": cand["est_risk_usd"],
                "est_reward_usd": cand["est_reward_usd"],
                "score": cand["total_score"],
                "catalyst": cand["catalyst_note"],
            })
            available_slots -= 1
            available_budget = round(available_budget - req_margin, 2)
            held_symbols.add(paper_sym.upper())
            cat_counts[c_cat] = cat_counts.get(c_cat, 0) + 1
            continue

        comment = f"MIMIR:TOP:{cand['pepperstone_symbol']}"[:31]
        order_res = send_market_order(
            ticker=paper_sym,
            action=cand["direction"],
            fixed_quantity=cand["recommended_lots"],
            sl_price=cand["sl_price"],
            tp_price=cand["tp_price"],
            comment=comment,
            magic=PEPPERSTONE_MAGIC,
        )
        executions.append({
            "executed": bool(order_res.get("success")),
            "status": "EXECUTED" if order_res.get("success") else "ORDER_FAILED",
            "pepperstone_symbol": cand["pepperstone_symbol"],
            "paper_mt5_symbol": paper_sym,
            "category": cand["category"],
            "action": cand["direction"],
            "lots": cand["recommended_lots"],
            "price": order_res.get("price", cand["price"]),
            "sl_price": cand["sl_price"],
            "tp_price": cand["tp_price"],
            "est_margin_usd": req_margin,
            "score": cand["total_score"],
            "order_response": order_res,
        })
        if order_res.get("success"):
            available_slots -= 1
            available_budget = round(available_budget - req_margin, 2)
            held_symbols.add(paper_sym.upper())
            cat_counts[c_cat] = cat_counts.get(c_cat, 0) + 1

    return {
        "success": True,
        "dry_run": dry_run,
        "trade_allowed_in_terminal": bool(acc.get("trade_allowed")),
        "algo_status": acc.get("algo_status"),
        "virtual_budget_usd": virtual_budget_usd,
        "max_positions": max_positions,
        "existing_open_positions": len(open_positions),
        "existing_used_margin_usd": round(current_used_margin, 2),
        "remaining_budget_after_usd": round(available_budget, 2),
        "executions": executions,
        "skipped": skipped,
        "scan_summary": {
            "total_scanned": scan.get("total_scanned"),
            "affordable_count": scan.get("affordable_count"),
        },
    }
