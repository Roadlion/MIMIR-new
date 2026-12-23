# backend/app/analytics/paper_trader.py
import sys
import logging
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Any, Union
from collections import defaultdict
from pathlib import Path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.database import get_db_connection, get_db_connection_dict
from backend.app.config import get_settings
from backend.app.analytics.mt5_bridge import (
    ensure_mt5_connected,
    get_terminal_and_account_status,
    resolve_mt5_symbol,
    send_market_order,
    close_position,
    close_all_positions,
    modify_position_sltp,
    get_open_positions,
    get_closed_deals,
    MIMIR_MAGIC,
    STAT_ARB_MAGIC
)
from backend.app.analytics.ultimatrix.runtime_config import (
    get_ultimatrix_runtime_params,
    update_ultimatrix_runtime_params,
)

settings = get_settings()

# Institutional Liquidity Gate: Blacklist of chronic spread-widening and microcap stop-out symbols
TOXIC_ILLIQUID_BLACKLIST = {
    "KTB", "APPF", "INN", "SKWD", "BNED", "EDF", "SVM", "BFLY",
    "FRSH", "POET", "ACMR", "DX", "LUNR", "WRD", "SKYQ", "CION", "DRH"
}

def is_us_stock(ticker: str) -> bool:
    """
    Returns True if ticker represents a major US stock listed on NYSE, NASDAQ, or AMEX.
    Filters out OTC stocks (5-letter tickers ending in F or Y), crypto (-USD), forex (=X), commodities (=F),
    foreign exchange tickers with dots, and toxic illiquid symbols.
    """
    if not ticker:
        return False
    t = ticker.strip().upper()
    
    # 0. Exclude toxic illiquid equities with chronic wide spreads & stop-outs
    if t in TOXIC_ILLIQUID_BLACKLIST:
        return False
    
    # Exclude Crypto (-USD), Forex (=X), Commodities (=F)
    if "-USD" in t or "=X" in t or "=F" in t:
        return False

    # Exclude foreign exchange extensions with dots
    if "." in t and t != "BRK.B":
        return False
        
    # Standard US equities consist of 1 to 5 alphabetical characters
    if t.replace(".", "").isalpha() and 1 <= len(t) <= 6:
        # Exclude 5-letter OTC foreign ('F'/'Y') and SPAC warrants/rights/units ('W'/'R'/'U')
        if len(t) == 5 and t[-1] in ('F', 'Y', 'W', 'R', 'U'):
            return False
        return True
    return False

# Execution blackout periods (all times ET) — trimmed to opening/closing auction noise windows
EXECUTION_BLACKOUT = {
    'market_open': ('09:30', '09:50'),    # Opening auction / spread settle (entries only)
    'market_close': ('15:50', '16:00'),   # Closing auction MOC volatility (entries only)
}

REGIME_EXIT_RULES = {
    'ACCUMULATING': {'stop_loss': -4.0, 'take_profit': 10.0, 'trailing_stop': None},
    'ALIGNED': {'stop_loss': -2.5, 'take_profit': 6.0, 'trailing_stop': -2.0},
    'EXHAUSTED': {'stop_loss': -1.5, 'take_profit': 3.0, 'trailing_stop': -1.0},
    'PANIC_OVERSOLD': {'stop_loss': -5.0, 'take_profit': 12.0, 'trailing_stop': None},
    'NEUTRAL': {'stop_loss': -3.0, 'take_profit': 6.0, 'trailing_stop': None},
}

TIER_HOLD_LIMITS = {
    'tier_2': {'min_hold': 2, 'max_hold': 7, 'optimal_hold': 5},
    'tier_3': {'min_hold': 5, 'max_hold': 15, 'optimal_hold': 10},
    'direct': {'min_hold': 1, 'max_hold': 10, 'optimal_hold': 5},
}

def is_execution_allowed(ignore_market_hours: bool = False, for_exits: bool = False) -> bool:
    """
    Checks if current time is within US regular market hours (Mon-Fri 09:30-16:00 ET)
    and outside retail execution blackout windows (09:30-10:15 & 15:45-16:00 ET).
    When for_exits=True, allows protective stop ratchets throughout regular market hours
    (09:30-16:00 ET) without waiting for entry blackout windows to pass.
    If ignore_market_hours is True, allows execution anytime for testing.
    """
    if ignore_market_hours:
        return True
    try:
        from zoneinfo import ZoneInfo
        now_et = datetime.now(ZoneInfo('America/New_York'))
        
        # 1. Weekend check (Saturday = 5, Sunday = 6)
        if now_et.weekday() >= 5:
            print(f"[PAPER_TRADER] Execution paused: Weekend ({now_et.strftime('%A')}). Market is closed.")
            return False

        current_time = now_et.strftime('%H:%M')
        
        # 2. Regular session hours check (09:30 to 16:00 ET)
        if current_time < '09:30' or current_time > '16:00':
            print(f"[PAPER_TRADER] Execution paused: Outside regular market hours ({current_time} ET).")
            return False

        if for_exits:
            return True

        # 3. Monday Morning Strategy delay (entries only, aligned to 10:00 ET)
        if now_et.weekday() == 0 and current_time < '10:00':
            print("[PAPER_TRADER] Execution paused: Monday Morning Strategy delay until 10:00 AM ET.")
            return False
            
        # 4. Blackout windows within regular session (entries & market hold-expiration closes)
        for name, (start, end) in EXECUTION_BLACKOUT.items():
            if start <= current_time <= end:
                print(f"[PAPER_TRADER] Execution paused during blackout window ({name}: {start}-{end} ET).")
                return False
                
        return True
    except Exception as e:
        print(f"[PAPER_TRADER] Warning during execution time check: {e}")
        return False

def _get_mt5_live_price(ticker: str, is_buy: bool = True) -> Optional[float]:
    """Best-effort live MT5 quote for drift checks; returns None if unavailable."""
    try:
        import MetaTrader5 as mt5
        if not ensure_mt5_connected():
            return None
        b_sym = resolve_mt5_symbol(ticker)
        if not b_sym:
            return None
        tick = mt5.symbol_info_tick(b_sym)
        if not tick:
            return None
        px = float(tick.ask if is_buy else tick.bid)
        return px if px > 0 else None
    except Exception:
        return None


def _fetch_real_adv_usd(ticker: str) -> Optional[float]:
    """Fetches true 20-day average daily dollar volume from yfinance when DB stores tick volume."""
    try:
        import yfinance as yf
        hist = yf.Ticker(ticker.strip().upper()).history(period="1mo", interval="1d")
        if hist is not None and not hist.empty and "Close" in hist and "Volume" in hist:
            dv = (hist["Close"] * hist["Volume"]).tail(20)
            mean_dv = float(dv.mean())
            if mean_dv > 0:
                return mean_dv
    except Exception:
        pass
    return None


def check_herd_arrival(ticker: str, conn=None) -> bool:
    """When social volume spikes > 3x AND unanimity > 0.85, retail herd has arrived."""
    try:
        from .sentiment_momentum import compute_unanimity, compute_attention_decay
        unanimity = compute_unanimity(ticker, lookback_days=5, conn=conn)
        attention = compute_attention_decay(ticker, conn=conn)
        return unanimity >= 0.85 and attention >= 0.80
    except Exception:
        return False


def get_ticker_atr_data(ticker: str, current_price: float, cur=None) -> dict[str, float]:
    """
    Computes 14-day Average True Range (ATR) in dollar value and percentage,
    with bounds for dynamic Stop Loss and Take Profit.
    """
    if not ticker or current_price <= 0:
        return {"atr": round(current_price * 0.035, 4), "atr_pct": 3.5, "sl_pct": 4.5, "tp_pct": 8.0}

    close_cur = False
    conn = None
    if cur is None:
        conn = get_db_connection()
        cur = conn.cursor()
        close_cur = True

    try:
        cur.execute(f"""
            SELECT high, low, close
            FROM {settings.mimir_schema}.v_mimir_daily_ohlcv
            WHERE ticker = %s
            ORDER BY date DESC
            LIMIT 15
        """, (ticker.strip().upper(),))
        rows = cur.fetchall()
        if len(rows) >= 5:
            trs = []
            for i in range(len(rows) - 1):
                r_curr = rows[i]
                r_next = rows[i+1]
                h = float(r_curr["high"] if isinstance(r_curr, dict) else r_curr[0])
                l = float(r_curr["low"] if isinstance(r_curr, dict) else r_curr[1])
                prev_c = float(r_next["close"] if isinstance(r_next, dict) else r_next[2])
                tr = max(h - l, abs(h - prev_c), abs(l - prev_c))
                trs.append(tr)
            if trs:
                atr_dollar = sum(trs) / len(trs)
                atr_pct = (atr_dollar / current_price) * 100.0
                # Volatility-Normalized Dynamic Stops (2.0x ATR SL clamped [3.0%, 6.5%], 3.0x ATR TP clamped [6.0%, 12.5%])
                sl_pct = max(3.0, min(6.5, 2.0 * atr_pct))
                tp_pct = max(6.0, min(12.5, 3.0 * atr_pct))
                tp_pct = max(tp_pct, round(sl_pct * 1.67, 2))
                return {
                    "atr": round(atr_dollar, 4),
                    "atr_pct": round(atr_pct, 2),
                    "sl_pct": round(sl_pct, 2),
                    "tp_pct": round(tp_pct, 2)
                }
    except Exception as e:
        logger.warning(f"[PAPER_TRADER] ATR calculation error for {ticker}: {e}")
    finally:
        if close_cur:
            cur.close()
            conn.close()

    def_atr = round(current_price * 0.035, 4)
    return {"atr": def_atr, "atr_pct": 3.5, "sl_pct": 5.0, "tp_pct": 10.0}


def get_ticker_atr_bounds(ticker: str, current_price: float, cur=None) -> tuple[float, float]:
    """
    Computes ATR-based dynamic Stop Loss % and Take Profit % based on 14-day price history.
    SL is set to 2.5x ATR (clamped between 3.5% and 8.0%).
    TP is set to 4.0x ATR (clamped between 6.0% and 16.0%, ensuring >= 1.67 Risk/Reward).
    """
    atr_data = get_ticker_atr_data(ticker, current_price, cur=cur)
    return atr_data["sl_pct"], atr_data["tp_pct"]



_db_initialized = False

def init_paper_trading_db(force: bool = False):
    """Initializes paper trading configuration, paper portfolio, and log tables in PostgreSQL."""
    global _db_initialized
    if _db_initialized and not force:
        return

    conn = get_db_connection()
    cur = conn.cursor()
    try:
        schema = settings.mimir_schema
        
        # 1. Config Table
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {schema}.mimir_paper_trading_config (
                id SERIAL PRIMARY KEY,
                is_enabled BOOLEAN DEFAULT TRUE,
                execution_mode VARCHAR(20) DEFAULT 'AUTO',
                min_win_rate FLOAT DEFAULT 55.0,
                min_sentiment_score FLOAT DEFAULT 0.0,
                position_size_type VARCHAR(20) DEFAULT 'FIXED_USD',
                position_size_value FLOAT DEFAULT 500.0,
                initial_capital FLOAT DEFAULT 100000.0,
                stop_loss_pct FLOAT DEFAULT 4.5,
                take_profit_pct FLOAT DEFAULT 8.0,
                auto_exit_on_hold_days BOOLEAN DEFAULT TRUE,
                us_stocks_only BOOLEAN DEFAULT TRUE,
                mt5_magic INTEGER DEFAULT 202409,
                mt5_enabled BOOLEAN DEFAULT TRUE,
                updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Add columns if missing in existing table
        cur.execute(f"""
            ALTER TABLE {schema}.mimir_paper_trading_config
            ADD COLUMN IF NOT EXISTS us_stocks_only BOOLEAN DEFAULT TRUE,
            ADD COLUMN IF NOT EXISTS mt5_magic INTEGER DEFAULT 202409,
            ADD COLUMN IF NOT EXISTS mt5_enabled BOOLEAN DEFAULT TRUE,
            ADD COLUMN IF NOT EXISTS ignore_market_hours BOOLEAN DEFAULT FALSE,
            ADD COLUMN IF NOT EXISTS max_open_positions INTEGER DEFAULT 15,
            ADD COLUMN IF NOT EXISTS max_positions_per_sector INTEGER DEFAULT 2,
            ADD COLUMN IF NOT EXISTS max_sector_exposure_pct FLOAT DEFAULT 25.0,
            ADD COLUMN IF NOT EXISTS min_conviction_score FLOAT DEFAULT 0.75,
            ADD COLUMN IF NOT EXISTS risk_per_trade_pct FLOAT DEFAULT 1.5,
            ADD COLUMN IF NOT EXISTS max_position_equity_pct FLOAT DEFAULT 20.0,
            ADD COLUMN IF NOT EXISTS max_adv_pct FLOAT DEFAULT 1.0,
            ADD COLUMN IF NOT EXISTS active_strategies JSONB DEFAULT '["war_rig"]'::jsonb,
            ADD COLUMN IF NOT EXISTS risk_appetite VARCHAR(20) DEFAULT 'BALANCED',
            ADD COLUMN IF NOT EXISTS macro_gate_mode VARCHAR(20) DEFAULT 'STRICT',
            ADD COLUMN IF NOT EXISTS throttle_level INTEGER DEFAULT 5,
            ADD COLUMN IF NOT EXISTS max_daily_drawdown_pct FLOAT DEFAULT 1.5;
        """)

        # Seed default row if empty (do not overwrite user-configured settings on restart)
        cur.execute(f"SELECT COUNT(*) FROM {schema}.mimir_paper_trading_config")
        if cur.fetchone()[0] == 0:
            cur.execute(f"""
                INSERT INTO {schema}.mimir_paper_trading_config 
                (is_enabled, execution_mode, min_win_rate, min_sentiment_score, position_size_type, position_size_value, initial_capital, stop_loss_pct, take_profit_pct, auto_exit_on_hold_days, us_stocks_only, mt5_magic, mt5_enabled, ignore_market_hours, max_open_positions, max_positions_per_sector, max_sector_exposure_pct, min_conviction_score)
                VALUES (TRUE, 'AUTO', 55.0, 0.0, 'FIXED_USD', 1000.0, 100000.0, 4.5, 8.0, TRUE, TRUE, 202409, TRUE, FALSE, 15, 2, 25.0, 0.75)
            """)

        # 2. Paper Trade Log Table (with MT5 references)
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {schema}.mimir_paper_trade_log (
                id SERIAL PRIMARY KEY,
                signal_id INTEGER,
                ticker VARCHAR(50) NOT NULL,
                action VARCHAR(10) NOT NULL,
                entry_price FLOAT NOT NULL,
                exit_price FLOAT,
                quantity FLOAT NOT NULL,
                entry_time TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                exit_time TIMESTAMP WITH TIME ZONE,
                exit_reason VARCHAR(50),
                realized_pnl FLOAT,
                realized_pnl_pct FLOAT,
                notes TEXT,
                mt5_ticket BIGINT,
                mt5_deal_id BIGINT
            )
        """)

        cur.execute(f"""
            ALTER TABLE {schema}.mimir_paper_trade_log
            ADD COLUMN IF NOT EXISTS mt5_ticket BIGINT,
            ADD COLUMN IF NOT EXISTS mt5_deal_id BIGINT;
        """)

        # 3. Dedicated Paper Portfolio Table
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {schema}.mimir_paper_portfolio (
                id SERIAL PRIMARY KEY,
                ticker VARCHAR(50) NOT NULL,
                order_date TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                buy_price FLOAT NOT NULL,
                quantity FLOAT NOT NULL,
                transaction_type VARCHAR(10) DEFAULT 'BUY',
                mt5_ticket BIGINT,
                created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
            );
        """)

        cur.execute(f"""
            ALTER TABLE {schema}.mimir_paper_portfolio
            ADD COLUMN IF NOT EXISTS mt5_ticket BIGINT,
            ADD COLUMN IF NOT EXISTS peak_price FLOAT,
            ADD COLUMN IF NOT EXISTS peak_updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP;
        """)

        conn.commit()
        _db_initialized = True
    except Exception as e:
        conn.rollback()
        print(f"[PAPER_TRADER] Database initialization error: {e}")
    finally:
        cur.close()
        conn.close()


def get_paper_config() -> Dict[str, Any]:
    """Retrieves the current paper trading configuration."""
    init_paper_trading_db()
    conn = get_db_connection_dict()
    cur = conn.cursor()
    try:
        cur.execute(f"""
            SELECT is_enabled, execution_mode, min_win_rate, min_sentiment_score, 
                   position_size_type, position_size_value, initial_capital, 
                   stop_loss_pct, take_profit_pct, auto_exit_on_hold_days, us_stocks_only, 
                   mt5_magic, mt5_enabled, ignore_market_hours,
                   COALESCE(max_open_positions, 15) as max_open_positions,
                   COALESCE(max_positions_per_sector, 2) as max_positions_per_sector,
                   COALESCE(max_sector_exposure_pct, 20.0) as max_sector_exposure_pct,
                   COALESCE(min_conviction_score, 0.85) as min_conviction_score,
                   COALESCE(risk_per_trade_pct, 1.0) as risk_per_trade_pct,
                   COALESCE(max_position_equity_pct, 10.0) as max_position_equity_pct,
                   COALESCE(max_adv_pct, 1.0) as max_adv_pct,
                   COALESCE(active_strategies, '["war_rig"]'::jsonb) as active_strategies,
                   COALESCE(risk_appetite, 'BALANCED') as risk_appetite,
                   COALESCE(macro_gate_mode, 'STRICT') as macro_gate_mode,
                   COALESCE(throttle_level, 5) as throttle_level,
                   COALESCE(max_daily_drawdown_pct, 1.5) as max_daily_drawdown_pct,
                   updated_at
            FROM {settings.mimir_schema}.mimir_paper_trading_config
            ORDER BY id ASC LIMIT 1
        """)
        row = cur.fetchone()
        if row:
            res = dict(row)
            if res.get("us_stocks_only") is None:
                res["us_stocks_only"] = True
            if res.get("mt5_magic") is None:
                res["mt5_magic"] = MIMIR_MAGIC
            if res.get("mt5_enabled") is None:
                res["mt5_enabled"] = True
            if res.get("ignore_market_hours") is None:
                res["ignore_market_hours"] = False
            if res.get("max_open_positions") is None:
                res["max_open_positions"] = 15
            if res.get("max_positions_per_sector") is None:
                res["max_positions_per_sector"] = 2
            if res.get("max_sector_exposure_pct") is None:
                res["max_sector_exposure_pct"] = 20.0
            if res.get("min_conviction_score") is None:
                res["min_conviction_score"] = 0.85
            if res.get("risk_per_trade_pct") is None:
                res["risk_per_trade_pct"] = 1.0
            if res.get("max_position_equity_pct") is None:
                res["max_position_equity_pct"] = 10.0
            if not res.get("risk_appetite"):
                res["risk_appetite"] = "BALANCED"
            if not res.get("macro_gate_mode"):
                res["macro_gate_mode"] = "STRICT"
            if res.get("throttle_level") is None:
                res["throttle_level"] = 5
            if res.get("max_daily_drawdown_pct") is None:
                res["max_daily_drawdown_pct"] = 1.5
            return res
        return {
            "is_enabled": True,
            "execution_mode": "AUTO",
            "min_win_rate": 55.0,
            "min_sentiment_score": 0.0,
            "position_size_type": "RISK_PARITY",
            "position_size_value": 1000.0,
            "initial_capital": 100000.0,
            "stop_loss_pct": 5.0,
            "take_profit_pct": 10.0,
            "auto_exit_on_hold_days": True,
            "us_stocks_only": True,
            "mt5_magic": MIMIR_MAGIC,
            "mt5_enabled": True,
            "ignore_market_hours": False,
            "max_open_positions": 15,
            "max_positions_per_sector": 2,
            "max_sector_exposure_pct": 20.0,
            "min_conviction_score": 0.85,
            "risk_per_trade_pct": 1.0,
            "max_position_equity_pct": 10.0,
            "risk_appetite": "BALANCED",
            "macro_gate_mode": "STRICT",
            "throttle_level": 5,
            "max_daily_drawdown_pct": 1.5
        }
    finally:
        cur.close()
        conn.close()


def _sanitize_risk_updates(updates: Dict[str, Any]) -> Dict[str, Any]:
    """Clamps risk parameters within safe institutional bounds."""
    clean = dict(updates)
    if clean.get("risk_per_trade_pct") is not None:
        clean["risk_per_trade_pct"] = max(0.25, min(3.0, float(clean["risk_per_trade_pct"])))
    if clean.get("min_conviction_score") is not None:
        clean["min_conviction_score"] = max(0.50, min(0.98, float(clean["min_conviction_score"])))
    if clean.get("max_open_positions") is not None:
        clean["max_open_positions"] = max(1, min(30, int(clean["max_open_positions"])))
    if clean.get("max_positions_per_sector") is not None:
        clean["max_positions_per_sector"] = max(1, min(10, int(clean["max_positions_per_sector"])))
    if clean.get("max_sector_exposure_pct") is not None:
        clean["max_sector_exposure_pct"] = max(5.0, min(50.0, float(clean["max_sector_exposure_pct"])))
    if clean.get("max_position_equity_pct") is not None:
        clean["max_position_equity_pct"] = max(2.0, min(25.0, float(clean["max_position_equity_pct"])))
    if clean.get("risk_appetite") is not None:
        ra = str(clean["risk_appetite"]).strip().upper()
        clean["risk_appetite"] = ra if ra in {"CONSERVATIVE", "BALANCED", "AGGRESSIVE", "CUSTOM"} else "BALANCED"
    if clean.get("macro_gate_mode") is not None:
        mg = str(clean["macro_gate_mode"]).strip().upper()
        clean["macro_gate_mode"] = mg if mg in {"STRICT", "CAUTIOUS", "BYPASS"} else "STRICT"
    if clean.get("throttle_level") is not None:
        clean["throttle_level"] = max(1, min(11, int(clean["throttle_level"])))
    if clean.get("max_daily_drawdown_pct") is not None:
        clean["max_daily_drawdown_pct"] = max(0.75, min(5.0, float(clean["max_daily_drawdown_pct"])))
    return clean


def update_paper_config(updates: Dict[str, Any]) -> Dict[str, Any]:
    """Updates paper trading configuration parameters."""
    init_paper_trading_db()
    updates = _sanitize_risk_updates(updates)
    conn = get_db_connection_dict()
    cur = conn.cursor()
    try:
        schema = settings.mimir_schema
        cur.execute(f"""
            UPDATE {schema}.mimir_paper_trading_config
            SET is_enabled = COALESCE(%s, is_enabled),
                execution_mode = COALESCE(%s, execution_mode),
                min_win_rate = COALESCE(%s, min_win_rate),
                min_sentiment_score = COALESCE(%s, min_sentiment_score),
                position_size_type = COALESCE(%s, position_size_type),
                position_size_value = COALESCE(%s, position_size_value),
                initial_capital = COALESCE(%s, initial_capital),
                stop_loss_pct = COALESCE(%s, stop_loss_pct),
                take_profit_pct = COALESCE(%s, take_profit_pct),
                auto_exit_on_hold_days = COALESCE(%s, auto_exit_on_hold_days),
                us_stocks_only = COALESCE(%s, us_stocks_only),
                mt5_magic = COALESCE(%s, mt5_magic),
                mt5_enabled = COALESCE(%s, mt5_enabled),
                ignore_market_hours = COALESCE(%s, ignore_market_hours),
                max_open_positions = COALESCE(%s, max_open_positions),
                max_positions_per_sector = COALESCE(%s, max_positions_per_sector),
                max_sector_exposure_pct = COALESCE(%s, max_sector_exposure_pct),
                min_conviction_score = COALESCE(%s, min_conviction_score),
                risk_per_trade_pct = COALESCE(%s, risk_per_trade_pct),
                max_position_equity_pct = COALESCE(%s, max_position_equity_pct),
                max_adv_pct = COALESCE(%s, max_adv_pct),
                risk_appetite = COALESCE(%s, risk_appetite),
                macro_gate_mode = COALESCE(%s, macro_gate_mode),
                throttle_level = COALESCE(%s, throttle_level),
                max_daily_drawdown_pct = COALESCE(%s, max_daily_drawdown_pct),
                updated_at = NOW()
            WHERE id = (SELECT id FROM {schema}.mimir_paper_trading_config ORDER BY id ASC LIMIT 1)
        """, (
            updates.get("is_enabled"),
            updates.get("execution_mode"),
            updates.get("min_win_rate"),
            updates.get("min_sentiment_score"),
            updates.get("position_size_type"),
            updates.get("position_size_value"),
            updates.get("initial_capital"),
            updates.get("stop_loss_pct"),
            updates.get("take_profit_pct"),
            updates.get("auto_exit_on_hold_days"),
            updates.get("us_stocks_only"),
            updates.get("mt5_magic"),
            updates.get("mt5_enabled"),
            updates.get("ignore_market_hours"),
            updates.get("max_open_positions"),
            updates.get("max_positions_per_sector"),
            updates.get("max_sector_exposure_pct"),
            updates.get("min_conviction_score"),
            updates.get("risk_per_trade_pct"),
            updates.get("max_position_equity_pct"),
            updates.get("max_adv_pct"),
            updates.get("risk_appetite"),
            updates.get("macro_gate_mode"),
            updates.get("throttle_level"),
            updates.get("max_daily_drawdown_pct")
        ))
        conn.commit()
        if updates.get("max_daily_drawdown_pct") is not None:
            try:
                update_ultimatrix_runtime_params({"max_daily_drawdown_pct": float(updates["max_daily_drawdown_pct"])})
            except Exception:
                pass
        return get_paper_config()
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        cur.close()
        conn.close()


def get_active_portfolio_composition(
    open_positions: Optional[List[Dict[str, Any]]] = None,
    config: Optional[Dict[str, Any]] = None,
    conn = None
) -> Dict[str, Any]:
    """
    Analyzes active MT5 positions and calculates portfolio-wide concentration metrics
    including total capacity, position counts per sector, dollar exposures, and NAV weights.
    """
    if config is None:
        config = get_paper_config()

    if open_positions is None:
        open_positions = get_open_positions(magic_only=int(config.get("mt5_magic", MIMIR_MAGIC)))

    max_open_pos = int(config.get("max_open_positions", 15))
    max_per_sector = int(config.get("max_positions_per_sector", 2))
    max_sector_pct = float(config.get("max_sector_exposure_pct", 25.0))

    account_status = get_terminal_and_account_status()
    total_equity = float(account_status.get("equity") or config.get("initial_capital", 100000.0))
    if total_equity <= 0:
        total_equity = 100000.0

    from backend.app.services.sector_rotation_service import get_ticker_sector_tailwinds

    sector_counts = defaultdict(int)
    sector_exposure_usd = defaultdict(float)
    sector_tickers = defaultdict(list)
    total_open_value = 0.0

    for p in open_positions:
        t = p.get("ticker", "").upper().strip()
        if not t:
            continue
        val = float(p.get("current_value") or (float(p.get("price_current", 0.0)) * float(p.get("volume", 0.0))))
        total_open_value += val

        sec_info = get_ticker_sector_tailwinds(t, conn=conn)
        sec_name = sec_info.get("sector_name", "Uncategorized")
        
        sector_counts[sec_name] += 1
        sector_exposure_usd[sec_name] += val
        sector_tickers[sec_name].append(t)

    sector_exposure_pct = {}
    sector_details = []

    for sec_name, count in sector_counts.items():
        exp_usd = sector_exposure_usd[sec_name]
        pct = (exp_usd / total_equity) * 100.0 if total_equity > 0 else 0.0
        sector_exposure_pct[sec_name] = round(pct, 2)
        
        is_capped = (count >= max_per_sector) or (pct >= max_sector_pct)
        sector_details.append({
            "sector": sec_name,
            "count": count,
            "max_count": max_per_sector,
            "exposure_usd": round(exp_usd, 2),
            "exposure_pct": round(pct, 1),
            "is_capped": is_capped,
            "status": "CAPPED" if is_capped else ("HIGH" if count >= max_per_sector - 1 else "BALANCED"),
            "tickers": sector_tickers[sec_name]
        })

    sector_details.sort(key=lambda x: x["count"], reverse=True)

    return {
        "total_open_positions": len(open_positions),
        "max_open_positions": max_open_pos,
        "total_open_value_usd": round(total_open_value, 2),
        "total_equity": round(total_equity, 2),
        "portfolio_utilization_pct": round((total_open_value / total_equity) * 100.0, 1) if total_equity > 0 else 0.0,
        "max_positions_per_sector": max_per_sector,
        "max_sector_exposure_pct": max_sector_pct,
        "sector_counts": dict(sector_counts),
        "sector_exposure_usd": dict(sector_exposure_usd),
        "sector_exposure_pct": sector_exposure_pct,
        "sector_details": sector_details
    }


def execute_single_paper_trade(
    signal_id: Optional[int],
    ticker: str,
    signal_type: str,
    trigger_price: float,
    target_price: Optional[float] = None,
    stop_loss: Optional[float] = None,
    conviction_score: Optional[float] = None,
    catalyst_type: Optional[str] = None,
    reason: Optional[str] = None,
    fixed_quantity: Optional[float] = None,
    force: bool = False,
    conn = None
) -> Dict[str, Any]:
    """
    Directly executes an automated MT5 paper trade for a trade signal.
    - Honors MT5 risk bounds (stop_loss and target_price).
    - Checks regular market hours (unless force=True or config.ignore_market_hours=True).
    - Records execution to mimir_paper_trade_log and mimir_paper_portfolio on success.
    - Updates mimir_trade_signals status to 'APPROVED'.
    """
    config = get_paper_config()
    if not config.get("is_enabled"):
        return {"success": False, "status": "DISABLED", "message": "Paper trading is disabled in settings."}

    ticker = ticker.strip().upper()
    signal_type = signal_type.strip().upper()
    us_only = config.get("us_stocks_only", True)
    if us_only and not is_us_stock(ticker):
        return {"success": False, "status": "NON_US", "message": f"{ticker} is not an eligible US stock."}

    # Strict Alpha Architecture: Only authorized catalysts and protective exits are permitted to execute
    ALLOWED_CATALYSTS = {
        "WAR_RIG_CONVERGENCE",
        "STAT_ARB_PAIR",
        "ULTIMATRIX_ALPHA",
        "TRAILING_STOP",
        "STOP_LOSS",
        "PROFIT_RATCHET",
        "TIME_DECAY_EXIT"
    }
    is_exit = signal_type in ("SELL", "CLOSE", "EXIT")
    is_short_entry = (signal_type == "SHORT")
    is_long_entry = (signal_type == "BUY")
    is_entry = is_long_entry or is_short_entry
    if not force and not is_exit and catalyst_type not in ALLOWED_CATALYSTS:
        return {
            "success": False,
            "status": "NON_WAR_RIG_REJECTED",
            "message": f"Execution rejected: Catalyst '{catalyst_type}' is not authorized for MT5 execution (only War Rig convergence, Stat-Arb APU pairs, or protective exits permitted)."
        }

    # Market hours check
    ignore_hours = config.get("ignore_market_hours", False)
    if not force and not is_execution_allowed(ignore_market_hours=ignore_hours):
        print(f"[PAPER_TRADER] Signal #{signal_id} for {ticker} queued: market currently closed. Remaining PENDING for market open.")
        return {
            "success": False,
            "status": "QUEUED_MARKET_CLOSED",
            "message": f"Outside regular market hours. Alert #{signal_id} ({ticker}) queued for execution at 09:30 ET."
        }

    # MT5 Terminal status
    mt5_status = get_terminal_and_account_status()
    if not mt5_status.get("connected"):
        return {
            "success": False,
            "status": "MT5_ERROR",
            "message": f"MT5 Terminal is not connected: {mt5_status.get('error')}"
        }
    if not mt5_status.get("trade_allowed"):
        return {
            "success": False,
            "status": "MT5_ERROR",
            "message": "MT5 AutoTrading is disabled. Click 'Algo Trading' in MT5 (Ctrl+E)."
        }

    # Open positions check
    magic = STAT_ARB_MAGIC if catalyst_type == "STAT_ARB_PAIR" else int(config.get("mt5_magic", MIMIR_MAGIC))
    open_positions = get_open_positions(magic_only=magic)
    open_tickers = {p["ticker"].upper() for p in open_positions}
    max_open_pos = int(config.get("max_open_positions", 15))
    max_positions_per_sector = int(config.get("max_positions_per_sector", 2))
    max_sector_exposure_pct = float(config.get("max_sector_exposure_pct", 25.0))

    if is_entry and ticker in open_tickers:
        return {"success": False, "status": "ALREADY_HELD", "message": f"Position in {ticker} is already active in MT5."}
    if is_entry and len(open_tickers) >= max_open_pos and not force:
        return {"success": False, "status": "MAX_POSITIONS_REACHED", "message": f"Portfolio concurrency limit ({max_open_pos} positions) reached."}
    if is_exit and ticker not in open_tickers:
        return {"success": False, "status": "NOT_HELD", "message": f"Cannot exit {ticker}: not currently held in MT5."}

    # Institutional Portfolio Composition & Sector Concentration Gate
    if is_entry and not force:
        composition = get_active_portfolio_composition(open_positions=open_positions, config=config, conn=conn)
        from backend.app.services.sector_rotation_service import get_ticker_sector_tailwinds
        sec_info = get_ticker_sector_tailwinds(ticker, conn=conn)
        incoming_sector = sec_info.get("sector_name", "Uncategorized")

        current_sector_count = composition.get("sector_counts", {}).get(incoming_sector, 0)
        current_sector_pct = composition.get("sector_exposure_pct", {}).get(incoming_sector, 0.0)

        if current_sector_count >= max_positions_per_sector:
            print(f"[PAPER_TRADER RISK GATE] Rejected {ticker}: Sector cap reached ({current_sector_count}/{max_positions_per_sector} in {incoming_sector}).")
            return {
                "success": False,
                "status": "SECTOR_HEAT_LIMIT",
                "sector": incoming_sector,
                "sector_count": current_sector_count,
                "max_sector_count": max_positions_per_sector,
                "message": f"Sector heat limit reached: already holding {current_sector_count}/{max_positions_per_sector} positions in {incoming_sector}."
            }

        if current_sector_pct >= max_sector_exposure_pct:
            print(f"[PAPER_TRADER RISK GATE] Rejected {ticker}: Sector exposure cap reached ({current_sector_pct:.1f}%/{max_sector_exposure_pct:.1f}% in {incoming_sector}).")
            return {
                "success": False,
                "status": "SECTOR_EXPOSURE_CAPPED",
                "sector": incoming_sector,
                "sector_exposure_pct": current_sector_pct,
                "max_sector_exposure_pct": max_sector_exposure_pct,
                "message": f"Sector exposure cap reached: {current_sector_pct:.1f}% already allocated to {incoming_sector} (max {max_sector_exposure_pct:.1f}%)."
            }

    close_conn = False
    if conn is None:
        conn = get_db_connection_dict()
        close_conn = True

    try:
        cur = conn.cursor()

        # Macro Regime check for BUY signals (unless forced or bypassed by user risk config)
        macro_size_mult = 1.0
        macro_gate_mode = str(config.get("macro_gate_mode") or "STRICT").strip().upper()
        if signal_type == "BUY" and not force and macro_gate_mode != "BYPASS":
            try:
                from backend.app.services.macro_tracker import is_market_regime_bullish
                market_bullish, macro_reason = is_market_regime_bullish(conn=conn, ticker=ticker)
                if not market_bullish:
                    if macro_gate_mode == "CAUTIOUS" and float(conviction_score or 0.0) >= 0.90:
                        macro_size_mult = 0.5
                        logger.info(f"[PAPER_TRADER] CAUTIOUS macro mode: permitting high-conviction {ticker} ({conviction_score:.2f}) at 50% size.")
                    else:
                        return {"success": False, "status": "MACRO_BLOCKED", "message": f"Suppressed by macro gate: {macro_reason}"}
                elif "DEFENSIVE_EXEMPTION" in macro_reason:
                    logger.info(f"[PAPER_TRADER] {macro_reason}")
            except Exception as m_err:
                logger.warning(f"[PAPER_TRADER] Macro check warning: {m_err}")

        # Trigger-price drift & invalidation guard: avoid chasing stale or breached setups
        if not force and not is_exit and trigger_price > 0:
            live_px = _get_mt5_live_price(ticker, is_buy=is_long_entry)
            if live_px is not None:
                drift_reject_reason = None
                if is_long_entry:
                    if live_px > trigger_price * 1.04:
                        drift_reject_reason = f"Live price ${live_px:.2f} drifted >4.0% above signal trigger ${trigger_price:.2f}"
                    elif stop_loss and live_px <= stop_loss:
                        drift_reject_reason = f"Live price ${live_px:.2f} already breached signal stop ${stop_loss:.2f}"
                elif is_short_entry:
                    if live_px < trigger_price * 0.96:
                        drift_reject_reason = f"Live price ${live_px:.2f} drifted >4.0% below signal trigger ${trigger_price:.2f}"
                    elif stop_loss and live_px >= stop_loss:
                        drift_reject_reason = f"Live price ${live_px:.2f} already breached signal stop ${stop_loss:.2f}"

                if drift_reject_reason:
                    if signal_id:
                        cur.execute(f"""
                            UPDATE {settings.mimir_schema}.mimir_trade_signals
                            SET status = 'EXPIRED'
                            WHERE id = %s AND status = 'PENDING'
                        """, (signal_id,))
                        conn.commit()
                    return {"success": False, "status": "STALE_DRIFT_REJECTED", "message": drift_reject_reason}

        # Unified SL / TP calculation (guaranteed exact parity between risk-parity sizing & MT5 order price)
        if stop_loss and trigger_price > 0:
            raw_sl_pct = abs(trigger_price - stop_loss) / trigger_price * 100.0
            trade_sl_pct = max(2.5, min(10.0, raw_sl_pct))
            if abs(trade_sl_pct - raw_sl_pct) > 0.01:
                stop_loss = round(
                    trigger_price * (1.0 + trade_sl_pct / 100.0) if is_short_entry else trigger_price * (1.0 - trade_sl_pct / 100.0),
                    2,
                )
        else:
            trade_sl_pct, _ = get_ticker_atr_bounds(ticker, trigger_price, cur=cur)

        if target_price and trigger_price > 0:
            raw_tp_pct = abs(target_price - trigger_price) / trigger_price * 100.0
            trade_tp_pct = max(5.0, min(25.0, raw_tp_pct))
            if abs(trade_tp_pct - raw_tp_pct) > 0.01:
                target_price = round(
                    trigger_price * (1.0 - trade_tp_pct / 100.0) if is_short_entry else trigger_price * (1.0 + trade_tp_pct / 100.0),
                    2,
                )
        else:
            _, trade_tp_pct = get_ticker_atr_bounds(ticker, trigger_price, cur=cur)

        min_req_tp_pct = round(trade_sl_pct * 1.67, 2)
        if trade_tp_pct < min_req_tp_pct:
            trade_tp_pct = min_req_tp_pct
            if target_price and trigger_price > 0:
                target_price = round(
                    trigger_price * (1.0 - trade_tp_pct / 100.0) if is_short_entry else trigger_price * (1.0 + trade_tp_pct / 100.0),
                    2,
                )

        # Position Sizing (Fixed USD vs Volatility-Parity / Fixed Risk Budget)
        size_type = config.get("position_size_type", "RISK_PARITY")
        conviction = float(conviction_score or 0.5)
        cat_type = str(catalyst_type or "")

        if fixed_quantity is not None and fixed_quantity > 0:
            trade_alloc = 500.0
        elif size_type == "FIXED_USD":
            base_alloc = float(config.get("position_size_value", 500.0))
            if conviction >= 0.80 or cat_type in ["PRE_EARNINGS_BEAT", "SUPPLY_CHAIN_SPILLOVER", "WAR_RIG_CONVERGENCE"]:
                multiplier = 3.0
            elif conviction >= 0.65:
                multiplier = 1.5
            else:
                multiplier = 1.0
            trade_alloc = base_alloc * multiplier
        else:
            # P1 Track 3: Volatility-Parity / Fixed Risk Budget Sizing
            # 1. Total Account Equity (guard against stale low initial_capital config)
            account_equity = float(config.get("initial_capital", 100000.0) or 100000.0)
            if account_equity < 1000.0:
                account_equity = 100000.0
            try:
                acc_sum = get_terminal_and_account_status()
                if acc_sum.get("connected") and float(acc_sum.get("equity", 0) or 0) > 1000.0:
                    account_equity = float(acc_sum["equity"])
            except Exception:
                pass

            # 2. Risk Budget: Base 1.0% equity risk, scaled by conviction (0.8% to 1.2%)
            base_risk_pct = float(config.get("risk_per_trade_pct", 1.0)) / 100.0
            conviction_factor = 0.8 + 0.4 * ((max(0.60, min(1.0, conviction)) - 0.60) / 0.40)
            trade_risk_pct = base_risk_pct * conviction_factor
            dollar_risk_budget = account_equity * trade_risk_pct

            # 3. Size = Dollar Risk Budget / SL Fraction (Equates dollar loss across all ATR tiers)
            sl_fraction = trade_sl_pct / 100.0
            trade_alloc = dollar_risk_budget / sl_fraction if sl_fraction > 0 else dollar_risk_budget / 0.05

            # 4. Single Position Concentration Cap (default 10% equity)
            max_equity_pct = float(config.get("max_position_equity_pct", 10.0)) / 100.0
            trade_alloc = min(trade_alloc, account_equity * max_equity_pct)

            # 4b. Hard Single-Trade Tail-Risk Cap (prevents one stop-loss like -$684 from wiping out a month of winners)
            try:
                _rt_cap = get_ultimatrix_runtime_params()
                max_trade_risk_pct = float(_rt_cap.get("max_single_trade_risk_pct", 0.5)) / 100.0
                if max_trade_risk_pct > 0 and sl_fraction > 0:
                    max_alloc_by_risk = (account_equity * max_trade_risk_pct) / sl_fraction
                    trade_alloc = min(trade_alloc, max_alloc_by_risk)
            except Exception:
                pass

            # 5. ADV Liquidity Cap (default 1.0% of 20-day Average Daily Dollar Volume)
            # Note: v_mimir_daily_ohlcv may hold MT5 tick volume (<50k/day); fall back to yfinance real share volume if detected.
            max_adv_frac = float(config.get("max_adv_pct", 1.0)) / 100.0
            try:
                cur.execute(f"""
                    SELECT AVG(sub.close * sub.volume) AS adv, AVG(sub.volume) AS avg_vol
                    FROM (
                        SELECT close, volume
                        FROM {settings.mimir_schema}.v_mimir_daily_ohlcv
                        WHERE ticker = %s
                        ORDER BY date DESC
                        LIMIT 20
                    ) sub
                """, (ticker.strip().upper(),))
                adv_row = cur.fetchone()
                if adv_row:
                    if isinstance(adv_row, dict):
                        adv_val = float(adv_row.get("adv") or 0.0)
                        avg_vol_val = adv_row.get("avg_vol")
                    else:
                        adv_val = float(adv_row[0] or 0.0)
                        avg_vol_val = adv_row[1] if len(adv_row) > 1 else None

                    if avg_vol_val is not None and float(avg_vol_val) < 50000.0:
                        real_adv = _fetch_real_adv_usd(ticker)
                        adv_val = real_adv if (real_adv and real_adv > 0) else 0.0

                    if adv_val > 0:
                        max_adv_usd = adv_val * max_adv_frac
                        trade_alloc = min(trade_alloc, max(max_adv_usd, 500.0))
            except Exception:
                try:
                    conn.rollback()
                except Exception:
                    pass

            if macro_size_mult != 1.0:
                trade_alloc = trade_alloc * macro_size_mult
            trade_alloc = max(200.0, round(trade_alloc, 2))

        magic = int(config.get("mt5_magic", MIMIR_MAGIC))

        # Look up original entry price before closing if this is an exit
        orig_entry_price = 0.0
        if is_exit:
            matched_pos = next((p for p in open_positions if p.get("ticker", "").upper() == ticker), None)
            if matched_pos:
                orig_entry_price = float(matched_pos.get("avg_entry_price", 0.0) or 0.0)

        # Order placement
        if is_exit:
            order_res = close_position(ticker=ticker)
        else:
            order_comment = f"MIMIR:{signal_id}" if signal_id else f"MIMIR:{ticker}"
            mt5_action = "SELL" if is_short_entry else signal_type
            order_res = send_market_order(
                ticker=ticker,
                action=mt5_action,
                target_usd=trade_alloc,
                fixed_quantity=fixed_quantity,
                sl_pct=trade_sl_pct,
                tp_pct=trade_tp_pct,
                sl_price=stop_loss,
                tp_price=target_price,
                comment=order_comment,
                magic=magic
            )

        if order_res.get("success"):
            mt5_ticket = order_res.get("ticket") or order_res.get("order_id")
            exec_price = float(order_res.get("close_price") or order_res.get("price", trigger_price))
            exec_vol = float(order_res.get("volume", 1.0))
            gmt_plus_7 = timezone(timedelta(hours=7))
            now_local = datetime.now(gmt_plus_7)
            schema = settings.mimir_schema
            exit_reason = (catalyst_type or 'ALERT_EXIT') if is_exit else 'ALERT_EXECUTION'
            realized_pnl = float(order_res.get("profit", 0.0)) if is_exit else None
            logged_entry_price = orig_entry_price if (is_exit and orig_entry_price > 0) else exec_price
            logged_pnl_pct = (
                round(((exec_price - logged_entry_price) / logged_entry_price) * 100.0, 4)
                if (is_exit and logged_entry_price > 0 and exec_price > 0)
                else None
            )

            # Insert into paper trade log
            cur.execute(f"""
                INSERT INTO {schema}.mimir_paper_trade_log
                (signal_id, ticker, action, entry_price, exit_price, quantity, entry_time, exit_time, exit_reason, realized_pnl, realized_pnl_pct, notes, mt5_ticket)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, (signal_id, ticker, signal_type, logged_entry_price, exec_price if is_exit else None, exec_vol, now_local, now_local if is_exit else None, exit_reason, realized_pnl, logged_pnl_pct, reason, mt5_ticket))

            # Insert into paper portfolio
            cur.execute(f"""
                INSERT INTO {schema}.mimir_paper_portfolio
                (ticker, order_date, buy_price, quantity, transaction_type, mt5_ticket)
                VALUES (%s, %s, %s, %s, %s, %s)
            """, (ticker, now_local, exec_price, exec_vol, signal_type, mt5_ticket))

            # Update signal status to APPROVED / AUTO_TRADED
            if signal_id:
                cur.execute(f"""
                    UPDATE {schema}.mimir_trade_signals
                    SET status = 'APPROVED', acted_at = %s
                    WHERE id = %s
                """, (now_local, signal_id))

            conn.commit()

            if is_exit:
                try:
                    from backend.app.services.discord_notifier import send_trade_closed_alert
                    send_trade_closed_alert(
                        ticker=ticker,
                        ticket=mt5_ticket,
                        exit_reason=exit_reason,
                        entry_price=logged_entry_price,
                        exit_price=exec_price,
                        volume=exec_vol,
                        realized_pnl=realized_pnl,
                        notes=reason
                    )
                except Exception as ce_err:
                    logger.warning(f"[PAPER_TRADER] Discord exit dispatch error: {ce_err}")

            return {
                "success": True,
                "status": "EXECUTED",
                "mt5_ticket": mt5_ticket,
                "exec_price": exec_price,
                "volume": exec_vol,
                "message": order_res.get("message")
            }
        else:
            retcode = order_res.get("retcode")
            if retcode == 10018:
                return {
                    "success": False,
                    "status": "QUEUED_MARKET_CLOSED",
                    "retcode": 10018,
                    "message": "Market is closed for symbol. Kept in PENDING for market open execution."
                }
            return {
                "success": False,
                "status": "REJECTED",
                "retcode": retcode,
                "message": order_res.get("message")
            }
    except Exception as e:
        if conn:
            conn.rollback()
        logger.error(f"[PAPER_TRADER ERROR] execute_single_paper_trade for {ticker}: {e}")
        return {"success": False, "status": "ERROR", "message": str(e)}
    finally:
        try:
            cur.close()
        except Exception:
            pass
        if close_conn and conn:
            try:
                conn.close()
            except Exception:
                pass


def auto_execute_pending_alerts() -> Dict[str, Any]:
    """
    Scans pending trade signals in mimir_trade_signals, validates rules,
    and executes actual paper trades directly inside MetaTrader 5 (MT5).
    """
    config = get_paper_config()
    if not config.get("is_enabled"):
        return {"executed_count": 0, "message": "Paper trading is currently disabled in settings."}

    ignore_hours = config.get("ignore_market_hours", False)
    if not is_execution_allowed(ignore_market_hours=ignore_hours):
        return {
            "executed_count": 0,
            "message": "Paper trading execution paused: outside US regular market hours (09:30-16:00 ET) or during blackout window."
        }

    # Circuit Breaker Sentinel: Halt all new executions if 1.5% daily drawdown breached
    from backend.app.services.risk_manager import is_circuit_breaker_active, check_trade_pacing_and_rate_limits
    cb_active, cb_reason = is_circuit_breaker_active()
    if cb_active:
        logger.warning(f"[PAPER_TRADER] Execution halted by Circuit Breaker: {cb_reason}")
        return {
            "executed_count": 0,
            "message": f"Execution halted by Circuit Breaker: {cb_reason}"
        }

    # Verify MT5 Terminal connection and AlgoTrading status
    mt5_status = get_terminal_and_account_status()
    if not mt5_status.get("connected"):
        return {
            "executed_count": 0,
            "message": f"MT5 Execution Error: {mt5_status.get('error', 'MT5 Terminal is not connected.')}"
        }

    if not mt5_status.get("trade_allowed"):
        return {
            "executed_count": 0,
            "message": (
                "MT5 AutoTrading is currently DISABLED in MetaTrader 5. "
                "Please click the 'Algo Trading' button in MT5 (or press Ctrl+E) to enable automated execution."
            )
        }

    us_only = config.get("us_stocks_only", True)
    min_win_rate = float(config.get("min_win_rate", 55.0))
    min_sentiment = float(config.get("min_sentiment_score", 0.0))
    min_conviction = float(config.get("min_conviction_score", 0.75))
    max_open_pos = int(config.get("max_open_positions", 15))
    magic = int(config.get("mt5_magic", MIMIR_MAGIC))

    # Get active open positions in MT5 for MIMIR War Rig to prevent duplicate positions and enforce concurrency
    open_positions = get_open_positions(magic_only=magic)
    open_tickers = {p["ticker"].upper() for p in open_positions}

    conn = get_db_connection_dict()
    cur = conn.cursor()
    executed_count = 0
    executed_details = []

    try:
        schema = settings.mimir_schema
        # Auto-expire stale PENDING signals (>24h) before scanning so old setups never execute days late
        cur.execute(f"""
            UPDATE {schema}.mimir_trade_signals
            SET status = 'EXPIRED'
            WHERE status = 'PENDING' AND created_at < NOW() - INTERVAL '24 hours'
        """)
        conn.commit()

        # Institutional Priority Queue: Rank fresh pending alerts by conviction score DESC, upside potential DESC, then FIFO
        cur.execute(f"""
            SELECT s.id, s.ticker, s.signal_type, s.trigger_price, s.rsi_value, s.sentiment_score,
                   s.support_level, s.resistance_level, s.reason, s.created_at,
                   COALESCE(s.conviction_score, 0.5) as conviction_score, s.catalyst_type,
                   s.target_price, s.stop_loss,
                   COALESCE(p.win_rate, 50.0) as win_rate
            FROM {schema}.mimir_trade_signals s
            LEFT JOIN {schema}.mimir_ticker_parameters p ON s.ticker = p.ticker
            WHERE s.status = 'PENDING'
              AND s.created_at >= NOW() - INTERVAL '24 hours'
            ORDER BY 
                COALESCE(s.conviction_score, 0.5) DESC,
                CASE 
                    WHEN s.trigger_price > 0 AND s.target_price IS NOT NULL 
                    THEN ((s.target_price - s.trigger_price) / s.trigger_price) 
                    ELSE 0 
                END DESC,
                s.created_at ASC
        """)
        pending_alerts = cur.fetchall()

        gmt_plus_7 = timezone(timedelta(hours=7))
        now_local = datetime.now(gmt_plus_7)

        for alert in pending_alerts:
            alert_id = alert["id"]
            ticker = alert["ticker"].upper()
            signal_type = alert["signal_type"].upper()
            trigger_price = float(alert["trigger_price"])
            cat_type = alert.get("catalyst_type") or ""

            # Strict Alpha Architecture: Only authorized catalysts and protective exits are eligible
            ALLOWED_CYCLE_CATALYSTS = {
                "WAR_RIG_CONVERGENCE",
                "STAT_ARB_PAIR",
                "ULTIMATRIX_ALPHA",
                "TRAILING_STOP",
                "STOP_LOSS",
                "PROFIT_RATCHET",
                "TIME_DECAY_EXIT"
            }
            is_exit_signal = signal_type in ("SELL", "CLOSE", "EXIT")
            is_entry_signal = signal_type in ("BUY", "SHORT")
            if not is_exit_signal and cat_type not in ALLOWED_CYCLE_CATALYSTS:
                continue

            # Filter rules: US equities only
            if us_only and not is_us_stock(ticker):
                continue

            # Conviction threshold check
            conviction = float(alert.get("conviction_score") or 0.5)
            if not is_exit_signal and conviction < min_conviction:
                continue

            # Prevent duplicate position stacking for BUY/SHORT
            if is_entry_signal and ticker in open_tickers:
                continue

            # Check open positions limit
            if is_entry_signal and len(open_tickers) >= max_open_pos:
                print(f"[PAPER_TRADER] Portfolio concurrency limit reached ({len(open_tickers)}/{max_open_pos} positions). Ending execution sweep.")
                break

            # Rate Pacing Gate: Enforce fund-wide daily trade limit (5/day) and ticker debounce (1/ticker/24h)
            if not is_exit_signal:
                pacing_ok, pacing_reason = check_trade_pacing_and_rate_limits(ticker, conn=conn)
                if not pacing_ok:
                    logger.info(f"[PAPER_TRADER] Pacing filter blocked {ticker}: {pacing_reason}")
                    continue

            # Execute trade via execute_single_paper_trade
            res = execute_single_paper_trade(
                signal_id=alert_id,
                ticker=ticker,
                signal_type=signal_type,
                trigger_price=trigger_price,
                target_price=float(alert["target_price"]) if alert.get("target_price") else None,
                stop_loss=float(alert["stop_loss"]) if alert.get("stop_loss") else None,
                conviction_score=conviction,
                catalyst_type=cat_type,
                reason=alert.get("reason"),
                conn=conn
            )

            if res.get("success"):
                executed_count += 1
                open_tickers.add(ticker)
                executed_details.append(res)
            else:
                executed_details.append({
                    "alert_id": alert_id,
                    "ticker": ticker,
                    "status": res.get("status"),
                    "message": res.get("message")
                })

        conn.commit()
        return {
            "executed_count": executed_count,
            "executed_details": executed_details,
            "message": f"Successfully processed {len(pending_alerts)} alerts ({executed_count} executed in MT5)."
        }
    except Exception as e:
        conn.rollback()
        logger.error(f"[PAPER_TRADER ERROR] Auto execution error: {e}")
        return {"executed_count": 0, "error": str(e)}
    finally:
        cur.close()
        conn.close()


def sync_closed_mt5_deals_to_db(
    magic: Optional[int] = None,
    open_positions: Optional[List[Dict[str, Any]]] = None,
    conn=None,
    days: int = 14
) -> int:
    """
    Reconciles broker-side MT5 exits (Stop Loss, Take Profit, Ratchet SL, Manual Close)
    into mimir_paper_trade_log so DB audit history matches MT5 deals.
    """
    if magic is None:
        magic = int(get_paper_config().get("mt5_magic", MIMIR_MAGIC))
    if open_positions is None:
        open_positions = get_open_positions(magic_only=magic)
    open_tickets = {int(p["ticket"]) for p in open_positions if p.get("ticket")}

    closed_deals = get_closed_deals(days=days, magic_only=magic)
    if not closed_deals:
        return 0
    deals_by_pos = {int(d["position_id"]): d for d in closed_deals if d.get("position_id")}

    close_conn = False
    if conn is None:
        conn = get_db_connection_dict()
        close_conn = True

    synced = 0
    cur = conn.cursor()
    try:
        schema = settings.mimir_schema
        cur.execute(f"""
            SELECT b.ticker, b.entry_price, b.quantity, b.entry_time, b.mt5_ticket, b.user_id, b.strategy_name, b.signal_id
            FROM {schema}.mimir_paper_trade_log b
            WHERE b.mt5_ticket IS NOT NULL
              AND b.action IN ('BUY', 'LONG')
              AND NOT EXISTS (
                  SELECT 1 FROM {schema}.mimir_paper_trade_log s
                  WHERE s.mt5_ticket = b.mt5_ticket AND s.action IN ('SELL', 'CLOSE', 'EXIT')
              )
        """)
        unlogged_buys = cur.fetchall()
        gmt_plus_7 = timezone(timedelta(hours=7))

        for row in unlogged_buys:
            ticket = int(row["mt5_ticket"] if isinstance(row, dict) else row[4])
            if ticket in open_tickets or ticket not in deals_by_pos:
                continue

            deal = deals_by_pos[ticket]
            ticker = (row["ticker"] if isinstance(row, dict) else row[0]).upper()
            entry_price = float(row["entry_price"] if isinstance(row, dict) else row[1])
            qty = float(deal.get("quantity") or (row["quantity"] if isinstance(row, dict) else row[2]))
            entry_time = row["entry_time"] if isinstance(row, dict) else row[3]
            user_id = (row["user_id"] if isinstance(row, dict) else row[5]) or 1
            strategy_name = (row["strategy_name"] if isinstance(row, dict) else row[6]) or "war_rig"
            linked_signal_id = row.get("signal_id") if isinstance(row, dict) else (row[7] if len(row) > 7 else None)

            exit_price = float(deal.get("exit_price", 0.0))
            realized_pnl = float(deal.get("net_pnl", deal.get("realized_pnl", 0.0)))
            realized_pnl_pct = ((exit_price - entry_price) / entry_price * 100.0) if entry_price > 0 and exit_price > 0 else None

            raw_reason = str(deal.get("exit_reason") or "").lower()
            if "[tp" in raw_reason:
                exit_reason = "TAKE_PROFIT"
            elif "[sl" in raw_reason:
                exit_reason = "RATCHET_STOP" if realized_pnl > 0 else "STOP_LOSS"
            else:
                exit_reason = "MT5_EXIT"

            exit_dt = datetime.now(gmt_plus_7)
            if deal.get("exit_time"):
                try:
                    exit_dt = datetime.strptime(deal["exit_time"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=gmt_plus_7)
                except Exception:
                    pass

            cur.execute(f"""
                INSERT INTO {schema}.mimir_paper_trade_log
                (signal_id, ticker, action, entry_price, exit_price, quantity, entry_time, exit_time,
                 exit_reason, realized_pnl, realized_pnl_pct, notes, user_id, mt5_ticket, mt5_deal_id, strategy_name)
                VALUES (%s, %s, 'SELL', %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, (
                linked_signal_id, ticker, entry_price, exit_price, qty, entry_time, exit_dt,
                exit_reason, realized_pnl, realized_pnl_pct,
                deal.get("notes") or f"Synced MT5 {exit_reason}",
                user_id, ticket, deal.get("deal_id"), strategy_name
            ))
            synced += 1

        if synced > 0:
            conn.commit()
        return synced
    except Exception as e:
        try:
            conn.rollback()
        except Exception:
            pass
        logger.warning(f"[PAPER_TRADER] MT5 deal sync warning: {e}")
        return 0
    finally:
        cur.close()
        if close_conn:
            conn.close()


def process_paper_position_exits() -> Dict[str, Any]:
    """
    Monitors open MT5 positions for hold days expiration.
    (Stop Loss and Take Profit are managed natively inside MT5 on the broker side).
    """
    config = get_paper_config()
    auto_exit_hold = config.get("auto_exit_on_hold_days", True)
    if not auto_exit_hold:
        return {"closed_count": 0, "message": "Auto-exit on hold days is disabled."}

    # Allow protective stop ratchets and peak tracking throughout regular market hours (09:30-16:00 ET)
    ignore_hours = config.get("ignore_market_hours", False)
    if not is_execution_allowed(ignore_market_hours=ignore_hours, for_exits=True):
        return {
            "closed_count": 0,
            "message": "Paper position exits paused: outside US regular market hours (09:30-16:00 ET)."
        }

    magic = int(config.get("mt5_magic", MIMIR_MAGIC))
    positions = get_open_positions(magic_only=magic)
    try:
        sync_closed_mt5_deals_to_db(magic=magic, open_positions=positions)
    except Exception:
        pass
    if not positions:
        return {"closed_count": 0, "message": "No open MT5 positions to evaluate."}

    conn = get_db_connection_dict()
    cur = conn.cursor()
    closed_count = 0
    closed_details = []

    try:
        schema = settings.mimir_schema
        gmt_plus_7 = timezone(timedelta(hours=7))
        now_local = datetime.now(gmt_plus_7)

        for pos in positions:
            ticker = pos["ticker"].upper()
            open_time_str = pos.get("open_time")
            if not open_time_str:
                continue

            open_dt = datetime.strptime(open_time_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=gmt_plus_7)

            # P0 Track 1: Volatility-Adaptive Chandelier Ratchet Engine
            entry_price = float(pos.get("avg_entry_price", 0.0))
            curr_price = float(pos.get("current_price", 0.0))
            curr_sl = float(pos.get("sl", 0.0))
            pos_ticket = pos.get("ticket")
            is_buy = (pos.get("action") == "BUY")

            if entry_price > 0 and pos_ticket and curr_price > 0:
                gain_pct = ((curr_price - entry_price) / entry_price) * 100.0 if is_buy else ((entry_price - curr_price) / entry_price) * 100.0

                # 1. Fetch dynamic ATR data for asset
                atr_info = get_ticker_atr_data(ticker, curr_price, cur=cur)
                atr_dollar = atr_info["atr"]
                atr_pct = atr_info["atr_pct"]

                # 2. Track & update peak price (or trough for sell) in paper portfolio
                stored_peak = None
                try:
                    cur.execute(f"""
                        SELECT peak_price
                        FROM {schema}.mimir_paper_portfolio
                        WHERE mt5_ticket = %s
                        ORDER BY id DESC LIMIT 1
                    """, (pos_ticket,))
                    p_row = cur.fetchone()
                    if p_row and p_row["peak_price"] is not None:
                        stored_peak = float(p_row["peak_price"])
                except Exception:
                    pass

                if is_buy:
                    peak_price = max(stored_peak or entry_price, curr_price)
                    if stored_peak is None or curr_price > stored_peak:
                        try:
                            cur.execute(f"""
                                UPDATE {schema}.mimir_paper_portfolio
                                SET peak_price = %s, peak_updated_at = NOW()
                                WHERE mt5_ticket = %s
                            """, (peak_price, pos_ticket))
                            conn.commit()
                        except Exception:
                            pass
                else:
                    peak_price = min(stored_peak or entry_price, curr_price)
                    if stored_peak is None or curr_price < stored_peak:
                        try:
                            cur.execute(f"""
                                UPDATE {schema}.mimir_paper_portfolio
                                SET peak_price = %s, peak_updated_at = NOW()
                                WHERE mt5_ticket = %s
                            """, (peak_price, pos_ticket))
                            conn.commit()
                        except Exception:
                            pass

                # 3. Dynamic Volatility-Adaptive Triggers (calibrated via Ultimatrix runtime_config)
                rt = get_ultimatrix_runtime_params()
                peak_gain_pct = ((peak_price - entry_price) / entry_price) * 100.0 if is_buy else ((entry_price - peak_price) / entry_price) * 100.0
                effective_gain_pct = max(gain_pct, peak_gain_pct)

                t1_trigger = max(float(rt.get("chandelier_t1_min_pct", 4.0)), float(rt.get("chandelier_t1_atr_mult", 1.2)) * atr_pct)
                t2_trigger = max(float(rt.get("chandelier_t2_min_pct", 5.2)), float(rt.get("chandelier_t2_atr_mult", 1.5)) * atr_pct)
                t3_trigger = max(float(rt.get("chandelier_t3_min_pct", 7.5)), float(rt.get("chandelier_t3_atr_mult", 2.2)) * atr_pct)
                t2_lock_atr = float(rt.get("chandelier_t2_lock_atr", 0.65))
                t2_lock_gain = float(rt.get("chandelier_t2_lock_gain_frac", 0.45))
                t3_floor_atr = float(rt.get("chandelier_t3_floor_atr", 1.0))
                t3_trail_atr = float(rt.get("chandelier_t3_trail_atr", 1.25))

                target_sl = None
                tier_label = ""
                locked_pct = 0.0

                if effective_gain_pct >= t3_trigger:
                    # Tier 3: Chandelier trailing stop
                    if is_buy:
                        ch_sl = round(max(entry_price + (t3_floor_atr * atr_dollar), peak_price - (t3_trail_atr * atr_dollar)), 2)
                        target_sl = max(curr_sl, ch_sl)
                        locked_pct = round(((target_sl - entry_price) / entry_price) * 100.0, 2)
                    else:
                        ch_sl = round(min(entry_price - (t3_floor_atr * atr_dollar), peak_price + (t3_trail_atr * atr_dollar)), 2)
                        target_sl = min(curr_sl, ch_sl) if curr_sl > 0 else ch_sl
                        locked_pct = round(((entry_price - target_sl) / entry_price) * 100.0, 2)
                    tier_label = f"Tier 3 Chandelier (Peak ${peak_price:.2f} - {t3_trail_atr:.2f} ATR)"

                elif effective_gain_pct >= t2_trigger:
                    # Tier 2: Mid-profit lock
                    if is_buy:
                        t2_sl = round(max(entry_price + (t2_lock_atr * atr_dollar), entry_price + t2_lock_gain * (peak_price - entry_price)), 2)
                        target_sl = max(curr_sl, t2_sl)
                        locked_pct = round(((target_sl - entry_price) / entry_price) * 100.0, 2)
                    else:
                        t2_sl = round(min(entry_price - (t2_lock_atr * atr_dollar), entry_price - t2_lock_gain * (entry_price - peak_price)), 2)
                        target_sl = min(curr_sl, t2_sl) if curr_sl > 0 else t2_sl
                        locked_pct = round(((entry_price - target_sl) / entry_price) * 100.0, 2)
                    tier_label = f"Tier 2 Profit Lock (+{locked_pct:.1f}% / Peak ${peak_price:.2f})"

                elif effective_gain_pct >= t1_trigger:
                    # Tier 1: Breakeven lock +0.5%
                    t1_sl = round(entry_price * 1.005, 2) if is_buy else round(entry_price * 0.995, 2)
                    target_sl = max(curr_sl, t1_sl) if is_buy else (min(curr_sl, t1_sl) if curr_sl > 0 else t1_sl)
                    tier_label = f"Tier 1 Breakeven Lock (+{t1_trigger:.1f}% trigger)"
                    locked_pct = 0.5

                # Behavioral Exit Tightening: Retail herd arrival or fading narrative
                if is_buy and gain_pct > 2.0:
                    behavioral_flag = False
                    behavior_reason = ""
                    try:
                        if check_herd_arrival(ticker, conn=conn):
                            behavioral_flag = True
                            behavior_reason = "Retail Herd Arrival"
                    except Exception:
                        pass
                    if not behavioral_flag:
                        try:
                            from .narrative_tracker import is_narrative_fading
                            if is_narrative_fading(ticker, conn=conn):
                                behavioral_flag = True
                                behavior_reason = "Fading Narrative"
                        except Exception:
                            pass
                    if behavioral_flag:
                        tight_sl = round(max(entry_price * 1.005, curr_price - (1.0 * atr_dollar)), 2)
                        if target_sl is None or tight_sl > target_sl:
                            target_sl = tight_sl
                            locked_pct = round(((target_sl - entry_price) / entry_price) * 100.0, 2)
                            tier_label = f"Behavioral Tightening ({behavior_reason})"

                if target_sl is not None:
                    # Defensive quote validation: never place stop on the wrong side of current quote
                    if is_buy and target_sl >= curr_price:
                        target_sl = round(curr_price * 0.995, 2)
                    elif not is_buy and target_sl <= curr_price:
                        target_sl = round(curr_price * 1.005, 2)

                    should_ratchet = (curr_sl < target_sl) if is_buy else (curr_sl > target_sl or curr_sl == 0.0)
                    if should_ratchet:
                        mod_res = modify_position_sltp(ticket=pos_ticket, sl=target_sl)
                        if mod_res.get("success"):
                            print(f"[PAPER_TRADER] Volatility Ratchet ({tier_label}): Ratcheted SL for {ticker} (#{pos_ticket}) to ${target_sl} (Locked +{locked_pct}% profit at {gain_pct:+.1f}% gain, ATR: ${atr_dollar:.2f}).")
                            try:
                                from backend.app.services.discord_notifier import send_ratchet_alert
                                send_ratchet_alert(
                                    ticker=ticker,
                                    ticket=pos_ticket,
                                    tier_label=tier_label,
                                    locked_pct=locked_pct,
                                    old_sl=curr_sl,
                                    new_sl=target_sl,
                                    entry_price=entry_price,
                                    current_price=curr_price,
                                    gain_pct=gain_pct
                                )
                            except Exception as r_err:
                                logger.warning(f"[PAPER_TRADER] Failed to dispatch Discord ratchet alert: {r_err}")

            cur.execute(f"SELECT optimal_hold_days FROM {schema}.mimir_ticker_parameters WHERE ticker = %s", (ticker,))
            row = cur.fetchone()
            rt_hold = int(get_ultimatrix_runtime_params().get("default_hold_days", 10))
            hold_days = int(row["optimal_hold_days"]) if row and row["optimal_hold_days"] else rt_hold

            if open_dt + timedelta(days=hold_days) <= now_local:
                # Hold-expiration market closes still respect retail blackout windows to avoid wide opening/closing spreads
                if not is_execution_allowed(ignore_market_hours=ignore_hours, for_exits=False):
                    continue
                # Sanity check: verify live quote is reasonable before market close deal
                # Avoid closing into an erratic zero or >25% anomalous opening spread print
                curr_price = float(pos.get("current_price", 0.0))
                entry_price = float(pos.get("avg_entry_price", 0.0))
                if curr_price <= 0:
                    print(f"[PAPER_TRADER] Skipping auto-exit for {ticker}: Invalid quote (${curr_price}).")
                    continue
                if entry_price > 0 and (curr_price / entry_price) < 0.70:
                    print(f"[PAPER_TRADER] Warning: abnormal spread dip detected for {ticker} (entry {entry_price}, current {curr_price}). Deferring close.")
                    continue

                # Hold days expired: close position in MT5
                res = close_position(ticket=pos["ticket"])
                if res.get("success"):
                    closed_count += 1
                    closed_details.append({
                        "ticker": ticker,
                        "ticket": pos["ticket"],
                        "exit_reason": "HOLD_EXPIRATION"
                    })
                    # Log exit in DB with realized_pnl_pct and linked signal_id
                    _ent_p = float(pos.get("avg_entry_price") or 0.0)
                    _ext_p = float(pos.get("current_price") or 0.0)
                    _pnl_pct = round(((_ext_p - _ent_p) / _ent_p) * 100.0, 4) if _ent_p > 0 and _ext_p > 0 else None
                    _linked_sig_id = None
                    try:
                        cur.execute(
                            f"SELECT signal_id FROM {schema}.mimir_paper_trade_log "
                            f"WHERE mt5_ticket = %s AND action IN ('BUY','LONG') AND signal_id IS NOT NULL "
                            f"ORDER BY id ASC LIMIT 1",
                            (pos["ticket"],),
                        )
                        _sr = cur.fetchone()
                        if _sr:
                            _linked_sig_id = _sr["signal_id"] if isinstance(_sr, dict) else _sr[0]
                    except Exception:
                        _linked_sig_id = None
                    cur.execute(f"""
                        INSERT INTO {schema}.mimir_paper_trade_log
                        (signal_id, ticker, action, entry_price, exit_price, quantity, entry_time, exit_time, exit_reason, realized_pnl, realized_pnl_pct, notes, mt5_ticket)
                        VALUES (%s, %s, 'SELL', %s, %s, %s, %s, %s, 'HOLD_EXPIRATION', %s, %s, 'Auto-closed on hold maturity', %s)
                    """, (_linked_sig_id, ticker, _ent_p, _ext_p, pos["quantity"], open_dt, now_local, pos["unrealized_pnl"], _pnl_pct, pos["ticket"]))

                    try:
                        from backend.app.services.discord_notifier import send_trade_closed_alert
                        send_trade_closed_alert(
                            ticker=ticker,
                            ticket=pos["ticket"],
                            exit_reason="HOLD_EXPIRATION",
                            entry_price=float(pos.get("avg_entry_price", 0.0)),
                            exit_price=float(pos.get("current_price", 0.0)),
                            volume=float(pos.get("quantity", 1.0)),
                            realized_pnl=float(pos.get("unrealized_pnl") or 0.0),
                            notes=f"Auto-closed on hold maturity ({hold_days} days held)"
                        )
                    except Exception as c_err:
                        logger.warning(f"[PAPER_TRADER] Failed to dispatch Discord hold-close alert: {c_err}")

        conn.commit()
        return {
            "closed_count": closed_count,
            "closed_details": closed_details,
            "message": f"Processed MT5 positions. Closed {closed_count} positions on hold maturity."
        }
    except Exception as e:
        conn.rollback()
        return {"closed_count": 0, "error": str(e)}
    finally:
        cur.close()
        conn.close()


def get_paper_trading_summary() -> Dict[str, Any]:
    """
    Returns live paper trading performance statistics, active open positions,
    and deal history retrieved DIRECTLY from MetaTrader 5 (MT5).
    """
    config = get_paper_config()
    mt5_status = get_terminal_and_account_status()
    magic = int(config.get("mt5_magic", MIMIR_MAGIC))
    open_positions = get_open_positions(magic_only=magic)
    try:
        sync_closed_mt5_deals_to_db(magic=magic, open_positions=open_positions)
    except Exception:
        pass
    closed_deals = get_closed_deals(days=90)

    # Enrich open positions with sector classification
    from backend.app.services.sector_rotation_service import get_ticker_sector_tailwinds
    for p in open_positions:
        sec_info = get_ticker_sector_tailwinds(p.get("ticker", ""))
        p["sector"] = sec_info.get("sector_name", "Uncategorized")

    portfolio_composition = get_active_portfolio_composition(open_positions=open_positions, config=config)

    # Compute open metrics
    total_open_value = sum(p["current_value"] for p in open_positions)
    total_unrealized_pnl = sum(p["unrealized_pnl"] for p in open_positions)

    # Compute closed deals metrics
    total_realized_pnl = sum(d["realized_pnl"] for d in closed_deals)
    total_closed_trades = len(closed_deals)
    win_count = sum(1 for d in closed_deals if d["realized_pnl"] > 0)
    win_rate_pct = (win_count / total_closed_trades * 100.0) if total_closed_trades > 0 else 0.0

    current_equity = mt5_status.get("equity", 0.0)
    cash_balance = mt5_status.get("balance", 0.0)
    margin_free = mt5_status.get("margin_free", 0.0)
    margin_used = mt5_status.get("margin", 0.0)

    initial_capital = float(config.get("initial_capital", 100000.0))
    total_pnl = current_equity - initial_capital
    total_pnl_pct = (total_pnl / initial_capital * 100.0) if initial_capital > 0 else 0.0

    # Format active positions dictionary for backward compatibility
    active_positions_dict = {}
    for p in open_positions:
        active_positions_dict[p["ticker"]] = p

    # Retrieve audit trade logs from database as supplementary log records
    conn = get_db_connection_dict()
    cur = conn.cursor()
    db_logs = []
    try:
        schema = settings.mimir_schema
        cur.execute(f"""
            SELECT id, signal_id, ticker, action, entry_price, exit_price, quantity,
                   entry_time, exit_time, exit_reason, realized_pnl, realized_pnl_pct, notes, mt5_ticket
            FROM {schema}.mimir_paper_trade_log
            ORDER BY id DESC
            LIMIT 50
        """)
        db_logs = [dict(r) for r in cur.fetchall()]
    except Exception as e:
        print(f"[PAPER_TRADER] Warning loading DB logs: {e}")
    finally:
        cur.close()
        conn.close()

    # Prioritize MT5 closed deals for logs, fallback to DB logs if deals empty
    display_logs = closed_deals if closed_deals else db_logs

    return {
        "config": config,
        "mt5_status": mt5_status,
        "initial_capital": initial_capital,
        "current_equity": current_equity,
        "cash_balance": cash_balance,
        "margin_free": margin_free,
        "margin_used": margin_used,
        "total_open_value": total_open_value,
        "total_pnl": total_pnl,
        "total_pnl_pct": total_pnl_pct,
        "total_realized_pnl": total_realized_pnl,
        "total_unrealized_pnl": total_unrealized_pnl,
        "total_trades_logged": len(display_logs),
        "total_closed_trades": total_closed_trades,
        "win_rate_pct": win_rate_pct,
        "active_positions": active_positions_dict,
        "active_positions_list": open_positions,
        "portfolio_composition": portfolio_composition,
        "trade_logs": display_logs,
        "is_mt5_live": mt5_status.get("connected", False)
    }


def close_paper_position(ticker_or_ticket: Union[str, int]) -> Dict[str, Any]:
    """
    Manually closes an active paper position directly in MT5 by ticket or ticker.
    """
    ticket_val = None
    ticker_val = None

    if isinstance(ticker_or_ticket, int) or (isinstance(ticker_or_ticket, str) and ticker_or_ticket.isdigit()):
        ticket_val = int(ticker_or_ticket)
    else:
        ticker_val = str(ticker_or_ticket).strip().upper()

    res = close_position(ticket=ticket_val, ticker=ticker_val)
    if not res.get("success"):
        return res

    # Record close in local DB log
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        schema = settings.mimir_schema
        gmt_plus_7 = timezone(timedelta(hours=7))
        now_local = datetime.now(gmt_plus_7)

        cur.execute(f"""
            INSERT INTO {schema}.mimir_paper_trade_log
            (ticker, action, entry_price, exit_price, quantity, entry_time, exit_time, exit_reason, realized_pnl, notes, mt5_ticket)
            VALUES (%s, 'SELL', %s, %s, %s, %s, %s, 'MANUAL_CLOSE', %s, %s, %s)
        """, (
            res.get("symbol", ticker_val or ""),
            0.0,
            res.get("close_price", 0.0),
            res.get("volume", 0.0),
            now_local,
            now_local,
            res.get("profit", 0.0),
            f"Manually closed in MT5 position #{res.get('ticket')}",
            res.get("ticket")
        ))
        conn.commit()
        cur.close()
        conn.close()
    except Exception as e:
        print(f"[PAPER_TRADER] Warning logging manual close: {e}")

    return res


def reset_paper_account() -> Dict[str, Any]:
    """
    Closes all open paper positions in MT5 and truncates local paper logs.
    """
    # 1. Close all MT5 positions
    close_res = close_all_positions()

    # 2. Reset database tables
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        schema = settings.mimir_schema
        cur.execute(f"TRUNCATE TABLE {schema}.mimir_paper_portfolio RESTART IDENTITY")
        cur.execute(f"TRUNCATE TABLE {schema}.mimir_paper_trade_log RESTART IDENTITY")
        
        cur.execute(f"""
            UPDATE {schema}.mimir_paper_trading_config
            SET initial_capital = 100000.0,
                position_size_value = 500.0,
                us_stocks_only = TRUE,
                updated_at = NOW()
        """)
        conn.commit()
        return {
            "success": True,
            "message": f"Reset complete: Closed {close_res.get('closed_count', 0)} MT5 positions and cleared audit logs."
        }
    except Exception as e:
        conn.rollback()
        return {"success": False, "error": str(e)}
    finally:
        cur.close()
        conn.close()


def edit_paper_position(ticker_or_ticket: Union[str, int], new_quantity: float = None, new_buy_price: float = None, sl: float = None, tp: float = None) -> Dict[str, Any]:
    """
    Modifies Stop Loss (sl) and Take Profit (tp) for an open MT5 position.
    """
    ticket_val = None
    if isinstance(ticker_or_ticket, int) or (isinstance(ticker_or_ticket, str) and ticker_or_ticket.isdigit()):
        ticket_val = int(ticker_or_ticket)
    else:
        # Find ticket from open positions by ticker
        positions = get_open_positions()
        t_clean = str(ticker_or_ticket).strip().upper()
        for p in positions:
            if p["ticker"].upper() == t_clean:
                ticket_val = p["ticket"]
                break

    if not ticket_val:
        return {"success": False, "message": f"Active position for '{ticker_or_ticket}' not found in MT5."}

    # In MT5, modifying an open position means updating SL and TP
    res = modify_position_sltp(ticket=ticket_val, sl=sl, tp=tp)
    return res


def edit_paper_signal(signal_id: int, trigger_price: Optional[float] = None, signal_type: Optional[str] = None) -> Dict[str, Any]:
    """Edits a pending trade signal's trigger price and/or signal type before execution."""
    if not signal_id:
        return {"success": False, "message": "Signal ID is required."}

    conn = get_db_connection_dict()
    cur = conn.cursor()
    try:
        schema = settings.mimir_schema
        cur.execute(f"SELECT id, ticker, signal_type, trigger_price, status FROM {schema}.mimir_trade_signals WHERE id = %s", (signal_id,))
        row = cur.fetchone()
        if not row:
            return {"success": False, "message": f"Signal #{signal_id} not found."}
        if row["status"] != "PENDING":
            return {"success": False, "message": f"Signal #{signal_id} cannot be edited because status is '{row['status']}'."}

        updates = []
        params = []

        if trigger_price is not None:
            if trigger_price <= 0:
                return {"success": False, "message": "Trigger price must be greater than zero."}
            updates.append("trigger_price = %s")
            params.append(trigger_price)

        if signal_type is not None:
            st = signal_type.strip().upper()
            if st not in ("BUY", "SELL"):
                return {"success": False, "message": "Signal type must be 'BUY' or 'SELL'."}
            updates.append("signal_type = %s")
            params.append(st)

        if not updates:
            return {"success": False, "message": "No update fields provided."}

        params.append(signal_id)
        update_sql = f"UPDATE {schema}.mimir_trade_signals SET {', '.join(updates)} WHERE id = %s"
        cur.execute(update_sql, tuple(params))
        conn.commit()

        return {"success": True, "message": f"Signal #{signal_id} updated successfully.", "signal_id": signal_id}
    except Exception as e:
        conn.rollback()
        return {"success": False, "message": f"Error editing trade signal: {str(e)}"}
    finally:
        cur.close()
        conn.close()


def edit_paper_order_history(log_id: int, ticker: str, action: str, entry_price: float, exit_price: Optional[float] = None, quantity: float = 1.0, exit_reason: Optional[str] = None, notes: Optional[str] = None) -> Dict[str, Any]:
    """Edits an audit paper trade order history entry in PostgreSQL."""
    if not log_id:
        return {"success": False, "message": "Order Log ID is required."}
    conn = get_db_connection_dict()
    cur = conn.cursor()
    try:
        schema = settings.mimir_schema
        realized_pnl = None
        realized_pnl_pct = None
        if exit_price is not None and exit_price > 0 and entry_price > 0:
            is_long_action = action.upper() in ("BUY", "LONG")
            realized_pnl = quantity * (exit_price - entry_price) if is_long_action else quantity * (entry_price - exit_price)
            realized_pnl_pct = ((exit_price - entry_price) / entry_price * 100.0) if is_long_action else ((entry_price - exit_price) / entry_price * 100.0)

        cur.execute(f"""
            UPDATE {schema}.mimir_paper_trade_log
            SET ticker = %s, action = %s, entry_price = %s, exit_price = %s, quantity = %s,
                exit_reason = %s, realized_pnl = %s, realized_pnl_pct = %s, notes = %s
            WHERE id = %s
        """, (ticker.upper(), action.upper(), entry_price, exit_price, quantity, exit_reason, realized_pnl, realized_pnl_pct, notes, log_id))
        conn.commit()
        return {"success": True, "message": f"Updated paper trade order #{log_id} successfully."}
    except Exception as e:
        conn.rollback()
        return {"success": False, "message": f"Error updating paper order: {str(e)}"}
    finally:
        cur.close()
        conn.close()


def delete_paper_order_history(log_id: int) -> Dict[str, Any]:
    """Deletes an audit paper trade order history entry from PostgreSQL."""
    if not log_id:
        return {"success": False, "message": "Order Log ID is required."}
    conn = get_db_connection_dict()
    cur = conn.cursor()
    try:
        schema = settings.mimir_schema
        cur.execute(f"DELETE FROM {schema}.mimir_paper_trade_log WHERE id = %s", (log_id,))
        conn.commit()
        return {"success": True, "message": f"Deleted paper trade order #{log_id} successfully."}
    except Exception as e:
        conn.rollback()
        return {"success": False, "message": f"Error deleting paper order: {str(e)}"}
    finally:
        cur.close()
        conn.close()
