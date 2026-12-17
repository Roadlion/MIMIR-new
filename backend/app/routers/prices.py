from fastapi import APIRouter, Query, HTTPException, Request
from typing import List, Optional
from datetime import datetime, timedelta, timezone
from ..utils.lazy_import import LazyModule


def _disable_yf_cookie_cache(yf_mod):
    try:
        yf_mod.cache.get_cookie_cache().dummy = True
        print("[YFINANCE] cookie disk cache disabled (dummy=True)")
    except Exception as e:
        print(f"[YFINANCE] failed to disable cookie cache: {e}")


yf = LazyModule("yfinance", on_load=_disable_yf_cookie_cache)
pd = LazyModule("pandas")
np = LazyModule("numpy")
import psycopg2
import time
import warnings
warnings.filterwarnings("ignore", message="Unverified HTTPS request")
from concurrent.futures import ThreadPoolExecutor
from psycopg2.extras import execute_values, RealDictCursor
from ..database import get_db_connection_dict, get_db_connection
from ..config import get_settings
from ..utils.logo_downloader import ensure_local_logo
import asyncio
import time

router = APIRouter()
settings = get_settings()

_ticker_changes_cache = {}
CACHE_TTL_SECONDS = 15


# Thread-local curl_cffi sessions — one per thread, reused across fetches
import threading as _thr
_tls = _thr.local()


def _get_tls_session():
    if not hasattr(_tls, 'session'):
        from curl_cffi.requests import Session
        sess = Session(impersonate="chrome")
        sess.verify = False
        sess.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9"
        })
        _tls.session = sess
    return _tls.session

SECTOR_PEER_MAP = {
    "technology": ["AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMD", "INTC", "CRM", "ADBE", "ORCL"],
    "healthcare": ["JNJ", "UNH", "PFE", "ABBV", "MRK", "LLY", "TMO", "ABT", "AMGN", "BMY"],
    "financial-services": ["JPM", "BAC", "GS", "MS", "WFC", "C", "BLK", "SCHW", "AXP", "USB"],
    "consumer-cyclical": ["AMZN", "TSLA", "HD", "NKE", "MCD", "SBUX", "TGT", "LOW", "BKNG", "MAR"],
    "consumer-defensive": ["PG", "KO", "PEP", "WMT", "COST", "CL", "MDLZ", "GIS", "KHC", "SJM"],
    "energy": ["XOM", "CVX", "COP", "SLB", "EOG", "MPC", "PSX", "VLO", "OXY", "HAL"],
    "industrials": ["CAT", "UNP", "BA", "HON", "GE", "RTX", "DE", "LMT", "MMM", "UPS"],
    "communication-services": ["GOOGL", "META", "DIS", "NFLX", "CMCSA", "T", "VZ", "TMUS", "CHTR", "EA"],
    "utilities": ["NEE", "DUK", "SO", "D", "AEP", "EXC", "SRE", "XEL", "ED", "WEC"],
    "real-estate": ["AMT", "PLD", "CCI", "EQIX", "SPG", "PSA", "O", "WELL", "DLR", "AVB"],
    "basic-materials": ["LIN", "APD", "SHW", "ECL", "DD", "NEM", "FCX", "NUE", "DOW", "PPG"]
}

def get_country_flag(country_name: str) -> str:
    """Convert country name to emoji flag."""
    COUNTRY_FLAGS = {
        "United States": "🇺🇸", "China": "🇨🇳", "Japan": "🇯🇵", "United Kingdom": "🇬🇧",
        "Germany": "🇩🇪", "France": "🇫🇷", "Canada": "🇨🇦", "Australia": "🇦🇺",
        "South Korea": "🇰🇷", "India": "🇮🇳", "Brazil": "🇧🇷", "Taiwan": "🇹🇼",
        "Switzerland": "🇨🇭", "Netherlands": "🇳🇱", "Sweden": "🇸🇪", "Ireland": "🇮🇪",
        "Israel": "🇮🇱", "Singapore": "🇸🇬", "Hong Kong": "🇭🇰", "Thailand": "🇹🇭",
        "Norway": "🇳🇴", "Denmark": "🇩🇰", "Finland": "🇫🇮", "Spain": "🇪🇸",
        "Italy": "🇮🇹", "Mexico": "🇲🇽", "Indonesia": "🇮🇩", "Malaysia": "🇲🇾",
        "Philippines": "🇵🇭", "New Zealand": "🇳🇿"
    }
    return COUNTRY_FLAGS.get(country_name, "🌐")

DEFAULT_TICKERS = [
    # Stock Indices
    "SPY", "QQQ", "^DJI", "^VIX", "^N225", "000300.SS", "^KS11", "^SET50.BK", 
    "^FTSE", "^GDAXI", "^FCHI", "FTSEMIB.MI", "^IBEX", "^STOXX50E", "^NSEI", 
    "^GSPTSE", "^AXJO", "^BVSP",
    # Currencies (FX)
    "DX-Y.NYB", "EURUSD=X", "USDJPY=X", "GBPUSD=X", "USDCHF=X", "USDCNY=X", 
    "USDTHB=X", "USDKRW=X", "USDINR=X", "USDCAD=X", "AUDUSD=X", "USDBRL=X",
    # Commodities
    "GC=F", "CL=F",
    # Cryptos
    "BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "BNB-USD", "ADA-USD",
    # Sectors (US GICS)
    "XLF", "XLB", "XLC", "XLRE", "XLU", "XLE", "XLI", "XLP", "XLK", "XLY", "XLV",
    # Bond Yields
    "^TNX", "^FVX", "^TYX",
    # Benchmark Equities & High-Beta Niche Equities
    "AAPL", "MSFT", "NVDA", "TSLA",
    "KTOS", "POWW", "UUUU", "SMR", "BDRY", "WEAT", "ASTS", "VRT", "PLTR"
]

def fetch_and_cache_ticker(ticker_symbol: str, conn=None):
    """
    Fetches 7 days of hourly price history (OHLCV) for the ticker using yfinance
    and inserts/caches it into the SQL database.
    """
    ticker_symbol = ticker_symbol.strip().lstrip('$').upper()
    print(f"[YFINANCE] Starting fetch for {ticker_symbol}...")
    try:
        session = _get_tls_session()
        ticker = yf.Ticker(ticker_symbol, session=session)
        # Fetch 7d hourly data
        df = ticker.history(period="7d", interval="1h")
        # Pause briefly to avoid hammering
        time.sleep(0.5)
        
        if df.empty:
            print(f"[YFINANCE] Received empty DataFrame for {ticker_symbol}")
            return False
        
        # Prepare data for bulk insert (Open, High, Low, Close, Volume)
        records = []
        for index, row in df.iterrows():
            ts = index.to_pydatetime()
            open_val = float(row["Open"])
            high_val = float(row["High"])
            low_val = float(row["Low"])
            close_val = float(row["Close"])
            try:
                raw_vol = int(row["Volume"]) if "Volume" in row and not pd.isna(row["Volume"]) else 0
                volume_val = max(0, min(raw_vol, 9223372036854775807))
            except Exception:
                volume_val = 0
            records.append((ticker_symbol, ts, open_val, high_val, low_val, close_val, volume_val))
            
        if not records:
            print(f"[YFINANCE] No records parsed for {ticker_symbol}")
            return False
            
        # Deduplicate and sort records by (ticker, timestamp) to enforce deterministic lock ordering
        seen = set()
        deduped = []
        for r in records:
            key = (r[0], r[1])
            if key not in seen:
                seen.add(key)
                deduped.append(r)
        sorted_records = sorted(deduped, key=lambda x: (x[0], x[1]))

        max_retries = 3
        for attempt in range(max_retries):
            close_conn = False
            cur_conn = conn
            if cur_conn is None:
                cur_conn = get_db_connection()
                close_conn = True
            try:
                cur = cur_conn.cursor()
                sql = f"""
                INSERT INTO {settings.mimir_schema}.mimir_hourly_ohlcv (ticker, timestamp, open, high, low, close, volume)
                VALUES %s
                ON CONFLICT (ticker, timestamp) DO UPDATE 
                SET open = EXCLUDED.open,
                    high = EXCLUDED.high,
                    low = EXCLUDED.low,
                    close = EXCLUDED.close,
                    volume = EXCLUDED.volume,
                    scraped_at = NOW();
                """
                execute_values(cur, sql, sorted_records)
                
                # Also upsert latest price into mimir_latest_prices for O(1) lookups
                if sorted_records:
                    latest_rec = sorted_records[-1]
                    target_prev_ts = latest_rec[1] - timedelta(hours=24)
                    prev_candidates = [r for r in sorted_records if r[1] <= target_prev_ts]
                    prev_close = prev_candidates[-1][5] if prev_candidates else sorted_records[0][5]
                    chg_pct = round(((latest_rec[5] - prev_close) / prev_close * 100), 2) if prev_close > 0 else 0.0
                    
                    latest_sql = f"""
                    INSERT INTO {settings.mimir_schema}.mimir_latest_prices
                        (ticker, latest_price, prev_close_24h, change_percent, volume, open, high, low, timestamp, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
                    ON CONFLICT (ticker) DO UPDATE SET
                        latest_price = EXCLUDED.latest_price,
                        prev_close_24h = EXCLUDED.prev_close_24h,
                        change_percent = EXCLUDED.change_percent,
                        volume = EXCLUDED.volume,
                        open = EXCLUDED.open,
                        high = EXCLUDED.high,
                        low = EXCLUDED.low,
                        timestamp = EXCLUDED.timestamp,
                        updated_at = NOW();
                    """
                    cur.execute(latest_sql, (
                        latest_rec[0], latest_rec[5], prev_close, chg_pct, latest_rec[6],
                        latest_rec[2], latest_rec[3], latest_rec[4], latest_rec[1]
                    ))
                    _ticker_changes_cache.clear()

                cur_conn.commit()
                cur.close()
                if close_conn:
                    cur_conn.close()
                print(f"[YFINANCE] Successfully cached {len(sorted_records)} OHLCV records for {ticker_symbol}")
                return True
            except Exception as ex:
                if close_conn and cur_conn:
                    try:
                        cur_conn.rollback()
                        cur_conn.close()
                    except Exception:
                        pass
                if "deadlock" in str(ex).lower() and attempt < max_retries - 1:
                    time.sleep(0.2 * (attempt + 1))
                else:
                    raise ex
    except Exception as e:
        print(f"[YFINANCE] Error fetching/caching {ticker_symbol}: {e}")
        return False

def fetch_and_cache_daily_ticker(ticker_symbol: str, conn=None):
    """
    Fetches 1 year of daily price history for the ticker using yfinance
    and caches it into the hourly table (as daily rows at market-close timestamps).
    """
    ticker_symbol = ticker_symbol.strip().lstrip('$').upper()
    print(f"[YFINANCE] Starting daily fetch for {ticker_symbol} (1y)...")
    try:
        session = _get_tls_session()
        ticker = yf.Ticker(ticker_symbol, session=session)
        df = ticker.history(period="1y", interval="1d")
        time.sleep(0.5)

        if df.empty:
            print(f"[YFINANCE] Empty daily DataFrame for {ticker_symbol}")
            return False

        records = []
        for index, row in df.iterrows():
            ts = index.to_pydatetime()
            try:
                raw_vol = int(row["Volume"]) if "Volume" in row and not pd.isna(row["Volume"]) else 0
                volume_val = max(0, min(raw_vol, 9223372036854775807))
            except Exception:
                volume_val = 0
            records.append((
                ticker_symbol, ts,
                float(row["Open"]), float(row["High"]),
                float(row["Low"]), float(row["Close"]),
                volume_val
            ))

        if not records:
            return False

        # Deduplicate and sort records by (ticker, timestamp)
        seen = set()
        deduped = []
        for r in records:
            key = (r[0], r[1])
            if key not in seen:
                seen.add(key)
                deduped.append(r)
        sorted_records = sorted(deduped, key=lambda x: (x[0], x[1]))

        max_retries = 3
        for attempt in range(max_retries):
            close_conn = False
            cur_conn = conn
            if cur_conn is None:
                cur_conn = get_db_connection()
                close_conn = True
            try:
                cur = cur_conn.cursor()
                sql = f"""
                INSERT INTO {settings.mimir_schema}.mimir_hourly_ohlcv (ticker, timestamp, open, high, low, close, volume)
                VALUES %s
                ON CONFLICT (ticker, timestamp) DO UPDATE
                SET open = EXCLUDED.open,
                    high = EXCLUDED.high,
                    low = EXCLUDED.low,
                    close = EXCLUDED.close,
                    volume = EXCLUDED.volume,
                    scraped_at = NOW();
                """
                execute_values(cur, sql, sorted_records)
                cur_conn.commit()
                cur.close()
                if close_conn:
                    cur_conn.close()
                print(f"[YFINANCE] Cached {len(sorted_records)} daily records for {ticker_symbol}")
                return True
            except Exception as ex:
                if close_conn and cur_conn:
                    try:
                        cur_conn.rollback()
                        cur_conn.close()
                    except Exception:
                        pass
                if "deadlock" in str(ex).lower() and attempt < max_retries - 1:
                    time.sleep(0.2 * (attempt + 1))
                else:
                    raise ex
    except Exception as e:
        print(f"[YFINANCE] Error fetching daily cache for {ticker_symbol}: {e}")
        return False

def fetch_and_cache_tickers_concurrently(tickers: List[str]):
    """
    Fetches and caches prices for multiple tickers concurrently using a thread pool.
    Each thread uses its own database connection.
    """
    if not tickers:
        return
    print(f"[YFINANCE] Concurrently fetching {len(tickers)} tickers...")
    max_workers = min(len(tickers), 5)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        executor.map(lambda t: fetch_and_cache_ticker(t, None), tickers)

def get_ticker_price_data(ticker_symbol: str, conn):
    """
    Gets latest close price and close price ~24h ago from database.
    If database data is missing, fetches new data from yfinance.
    """
    cur = conn.cursor(cursor_factory=RealDictCursor)
    
    # 1. Check when it was last scraped
    cur.execute(f"""
        SELECT MAX(scraped_at) as last_scraped FROM {settings.mimir_schema}.mimir_hourly_ohlcv 
        WHERE ticker = %s
    """, (ticker_symbol,))
    row = cur.fetchone()
    last_scraped = row["last_scraped"] if row else None
    
    is_stale = False
    if not last_scraped:
        is_stale = True
    else:
        now_ts = datetime.now(timezone.utc)
        if now_ts - last_scraped > timedelta(minutes=2):
            is_stale = True
            
    if is_stale:
        reason = "No data found" if not last_scraped else f"stale data (last scraped {last_scraped})"
        print(f"[DATABASE] Cache miss/stale for {ticker_symbol} ({reason}). Fetching from yfinance...")
        fetch_and_cache_ticker(ticker_symbol, conn)
    else:
        print(f"[DATABASE] Cache hit: Found recent cached price data for {ticker_symbol} (last scraped {last_scraped}). Skipping yfinance API call.")
        
    # 2. Get latest close price
    cur.execute(f"""
        SELECT close, timestamp
        FROM {settings.mimir_schema}.mimir_hourly_ohlcv
        WHERE ticker = %s
        ORDER BY timestamp DESC
        LIMIT 1
    """, (ticker_symbol,))
    latest = cur.fetchone()
    
    if not latest:
        cur.close()
        return None
        
    latest_price = float(latest["close"])
    latest_ts = latest["timestamp"]
    
    # 3. Get close price closest to 24h before the latest timestamp
    target_ts = latest_ts - timedelta(hours=24)
    cur.execute(f"""
        SELECT close, timestamp
        FROM {settings.mimir_schema}.mimir_hourly_ohlcv
        WHERE ticker = %s AND timestamp <= %s
        ORDER BY timestamp DESC
        LIMIT 1
    """, (ticker_symbol, target_ts))
    prev = cur.fetchone()
    
    # If no price before 24h ago (e.g. data start), get the oldest available price
    if not prev:
        cur.execute(f"""
            SELECT close, timestamp
            FROM {settings.mimir_schema}.mimir_hourly_ohlcv
            WHERE ticker = %s
            ORDER BY timestamp ASC
            LIMIT 1
        """, (ticker_symbol,))
        prev = cur.fetchone()
        
    cur.close()
    
    if not prev:
        return {
            "ticker": ticker_symbol,
            "current_price": latest_price,
            "price_24h_ago": latest_price,
            "change_percent": 0.0
        }
        
    prev_price = float(prev["close"])
    change_percent = 0.0
    if prev_price > 0:
        change_percent = ((latest_price - prev_price) / prev_price) * 100
        
    return {
        "ticker": ticker_symbol,
        "current_price": latest_price,
        "price_24h_ago": prev_price,
        "change_percent": round(change_percent, 2)
    }

class PriceBroadcaster:
    def __init__(self):
        self.subscribers: set = set()
        self._listener_started = False
        self._lock = _thr.Lock()

    def subscribe(self) -> asyncio.Queue:
        q = asyncio.Queue(maxsize=100)
        self.subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue):
        self.subscribers.discard(q)

    def broadcast(self, data: dict):
        for q in list(self.subscribers):
            try:
                q.put_nowait(data)
            except Exception:
                pass

    def ensure_listener(self):
        with self._lock:
            if not self._listener_started:
                self._listener_started = True
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    loop = asyncio.get_event_loop()
                t = _thr.Thread(target=self._run_listener, args=(loop,), daemon=True)
                t.start()

    def _run_listener(self, main_loop: asyncio.AbstractEventLoop):
        import select
        import psycopg2
        import psycopg2.extensions
        print("[SSE BROADCASTER] Initializing dedicated PostgreSQL price listener thread...")
        while True:
            conn = None
            try:
                conn = psycopg2.connect(
                    host=settings.db_host,
                    port=settings.db_port,
                    dbname=settings.db_name,
                    user=settings.db_user,
                    password=settings.db_password,
                )
                conn.set_isolation_level(psycopg2.extensions.ISOLATION_LEVEL_AUTOCOMMIT)
                cur = conn.cursor()
                cur.execute("LISTEN price_updates;")
                print("[SSE BROADCASTER] Shared PostgreSQL LISTEN price_updates active.")

                while True:
                    if select.select([conn], [], [], 5.0) == ([], [], []):
                        if not main_loop.is_closed():
                            main_loop.call_soon_threadsafe(self.broadcast, {"type": "ping"})
                    else:
                        conn.poll()
                        got_update = False
                        while conn.notifies:
                            notify = conn.notifies.pop(0)
                            got_update = True

                        if got_update:
                            _ticker_changes_cache.clear()
                            try:
                                fconn = get_db_connection_dict()
                                fcur = fconn.cursor()
                                fcur.execute(f"""
                                    SELECT ticker, latest_price, prev_close_24h, change_percent, updated_at
                                    FROM {settings.mimir_schema}.mimir_latest_prices
                                    WHERE updated_at >= NOW() - INTERVAL '30 seconds'
                                    ORDER BY updated_at DESC
                                    LIMIT 100
                                """)
                                rows = fcur.fetchall()
                                fcur.close()
                                fconn.close()

                                ticks = []
                                for r in rows:
                                    lp = float(r["latest_price"])
                                    pp = float(r["prev_close_24h"]) if r["prev_close_24h"] is not None else lp
                                    chg = float(r["change_percent"]) if r["change_percent"] is not None else 0.0
                                    ticks.append({
                                        "ticker": r["ticker"],
                                        "price": lp,
                                        "prev_close": pp,
                                        "change_percent": chg
                                    })

                                payload = {
                                    "type": "price_ticks",
                                    "ticks": ticks
                                }
                                if not main_loop.is_closed():
                                    main_loop.call_soon_threadsafe(self.broadcast, payload)
                            except Exception as fetch_err:
                                print(f"[SSE BROADCASTER TICK ERROR] {fetch_err}")
                                if not main_loop.is_closed():
                                    main_loop.call_soon_threadsafe(
                                        self.broadcast, {"type": "price_update", "payload": "new_prices"}
                                    )
            except Exception as e:
                print(f"[SSE BROADCASTER RECONNECT] {e}")
                time.sleep(3)
            finally:
                if conn:
                    try:
                        conn.close()
                    except Exception:
                        pass

price_broadcaster = PriceBroadcaster()

@router.get("/prices/stream")
async def stream_prices(request: Request):
    from fastapi.responses import StreamingResponse
    import json

    price_broadcaster.ensure_listener()
    queue = price_broadcaster.subscribe()

    async def event_generator():
        try:
            yield "data: {\"type\": \"connected\"}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    data = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {json.dumps(data)}\n\n"
                except asyncio.TimeoutError:
                    yield "data: {\"type\": \"ping\"}\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            price_broadcaster.unsubscribe(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

@router.get("/prices/ticker-changes")
def get_ticker_changes(tickers: Optional[str] = Query(None)):
    """
    Get current price and 24h change percentage for specified tickers.
    If no tickers are provided, returns default list.
    Uses bulk queries to prevent database roundtrip overhead and keeps logs clean.
    """
    ticker_list = DEFAULT_TICKERS
    if tickers:
        ticker_list = [t.strip().upper() for t in tickers.split(",") if t.strip()]
        
    cache_key = tuple(ticker_list)
    now = time.time()
    if cache_key in _ticker_changes_cache:
        ts, cached_data = _ticker_changes_cache[cache_key]
        if now - ts < CACHE_TTL_SECONDS:
            return cached_data

    conn = get_db_connection_dict()
    cur = conn.cursor()
    try:
        # 1. Ultra-fast lookup from mimir_latest_prices (<4ms)
        cur.execute(f"""
            SELECT ticker, latest_price, prev_close_24h, change_percent, updated_at
            FROM {settings.mimir_schema}.mimir_latest_prices
            WHERE ticker = ANY(%s)
        """, (ticker_list,))
        price_rows = cur.fetchall()
        price_map = {r["ticker"]: r for r in price_rows}
        
        # 2. Check if any tickers are missing from mimir_latest_prices
        missing_tickers = [t for t in ticker_list if t not in price_map]
        if missing_tickers:
            # Fast fallback check in mimir_hourly_ohlcv for missing tickers only
            cur.execute(f"""
                SELECT DISTINCT ON (ticker) ticker, close AS latest_price, timestamp
                FROM {settings.mimir_schema}.mimir_hourly_ohlcv
                WHERE ticker = ANY(%s)
                ORDER BY ticker, timestamp DESC
            """, (missing_tickers,))
            fallback_rows = cur.fetchall()
            for fr in fallback_rows:
                t_sym = fr["ticker"]
                lp = float(fr["latest_price"])
                price_map[t_sym] = {
                    "ticker": t_sym,
                    "latest_price": lp,
                    "prev_close_24h": lp,
                    "change_percent": 0.0,
                    "updated_at": fr["timestamp"]
                }
                try:
                    cur.execute(f"""
                        INSERT INTO {settings.mimir_schema}.mimir_latest_prices
                        (ticker, latest_price, prev_close_24h, change_percent, timestamp, updated_at)
                        VALUES (%s, %s, %s, 0.0, %s, NOW())
                        ON CONFLICT (ticker) DO NOTHING
                    """, (t_sym, lp, lp, fr["timestamp"]))
                    conn.commit()
                except Exception:
                    pass

            # For any completely unknown tickers, trigger async background fetch (NEVER block HTTP request)
            unseen_tickers = [t for t in missing_tickers if t not in price_map]
            if unseen_tickers:
                import threading
                threading.Thread(target=fetch_and_cache_tickers_concurrently, args=(unseen_tickers,), daemon=True).start()
    finally:
        cur.close()
        conn.close()

    # Map rows preserving requested ticker list order
    results = []
    for ticker in ticker_list:
        r = price_map.get(ticker)
        if r:
            latest_price = float(r["latest_price"])
            prev_price = float(r["prev_close_24h"]) if r.get("prev_close_24h") is not None else latest_price
            chg = float(r["change_percent"]) if r.get("change_percent") is not None else 0.0
            if chg == 0.0 and prev_price > 0 and latest_price != prev_price:
                chg = round(((latest_price - prev_price) / prev_price) * 100, 2)
            results.append({
                "ticker": ticker,
                "current_price": latest_price,
                "price_24h_ago": prev_price,
                "change_percent": round(chg, 2)
            })
            
    response_data = {"tickers": results}
    _ticker_changes_cache[cache_key] = (now, response_data)
    return response_data

@router.get("/prices/candles")
def get_candles(
    ticker: str,
    interval: str = Query("1h", pattern="^(1m|5m|15m|30m|1h|4h|1d)$"),
    days: int = Query(7, ge=1, le=365)
):
    """
    Get aggregated candlestick (OHLCV) data for a given ticker and time interval.
    Supported intervals: '1m', '5m', '15m', '30m', '1h', '4h', '1d'.
    """
    conn = get_db_connection()
    cur = conn.cursor(cursor_factory=RealDictCursor)
    
    # Decide source table based on interval
    is_minute = interval in ["1m", "5m", "15m", "30m"]
    table_name = "mimir_minute_ohlcv" if is_minute else "mimir_hourly_ohlcv"
    
    # Ensure some data exists in cache for the ticker
    cur.execute(f"""
        SELECT EXISTS(
            SELECT 1 FROM {settings.mimir_schema}.{table_name} 
            WHERE ticker = %s
        )
    """, (ticker,))
    has_data = cur.fetchone()["exists"]
    
    if not has_data:
        # If minute table is empty, we can fetch dynamic ticker or cache ticker
        if is_minute:
            from scripts.run_price_fetch import fetch_and_cache_minute_ticker
            fetch_and_cache_minute_ticker(ticker, conn)
        else:
            fetch_and_cache_ticker(ticker, conn)

    # For 1d interval with >7 days, the 7d hourly cache won't cover it — fetch daily data if stale
    if interval == "1d" and days > 7:
        cur.execute(f"""
            SELECT MAX(scraped_at) as last_scraped
            FROM {settings.mimir_schema}.mimir_hourly_ohlcv
            WHERE ticker = %s AND timestamp >= NOW() - INTERVAL '{days} days'
        """, (ticker,))
        row = cur.fetchone()
        last_scraped = row["last_scraped"] if row else None
        is_stale = not last_scraped or (datetime.now(timezone.utc) - last_scraped > timedelta(hours=6))
        if is_stale:
            fetch_and_cache_daily_ticker(ticker, conn)

    start_time = datetime.now(timezone.utc) - timedelta(days=days)
    
    # Select aggregation query based on requested interval
    if interval == "1m":
        sql = f"""
            SELECT 
                timestamp AS time,
                open, high, low, close, volume
            FROM {settings.mimir_schema}.mimir_minute_ohlcv
            WHERE ticker = %s AND timestamp >= %s
            ORDER BY timestamp ASC
        """
        params = (ticker, start_time)
    elif interval in ["5m", "15m", "30m"]:
        minutes_group = int(interval[:-1])
        sql = f"""
            SELECT 
                date_trunc('hour', timestamp) + (extract(minute from timestamp)::int / {minutes_group}) * interval '{minutes_group} minutes' AS time,
                (array_agg(open ORDER BY timestamp ASC))[1] AS open,
                MAX(high) AS high,
                MIN(low) AS low,
                (array_agg(close ORDER BY timestamp DESC))[1] AS close,
                SUM(volume) AS volume
            FROM {settings.mimir_schema}.mimir_minute_ohlcv
            WHERE ticker = %s AND timestamp >= %s
            GROUP BY 1
            ORDER BY time ASC
        """
        params = (ticker, start_time)
    elif interval == "1h":
        sql = f"""
            SELECT 
                timestamp AS time,
                open, high, low, close, volume
            FROM {settings.mimir_schema}.mimir_hourly_ohlcv
            WHERE ticker = %s AND timestamp >= %s
            ORDER BY timestamp ASC
        """
        params = (ticker, start_time)
    elif interval == "4h":
        sql = f"""
            SELECT 
                date_trunc('hour', timestamp) - (extract(hour from timestamp)::int %% 4) * interval '1 hour' AS time,
                (array_agg(open ORDER BY timestamp ASC))[1] AS open,
                MAX(high) AS high,
                MIN(low) AS low,
                (array_agg(close ORDER BY timestamp DESC))[1] AS close,
                SUM(volume) AS volume
            FROM {settings.mimir_schema}.mimir_hourly_ohlcv
            WHERE ticker = %s AND timestamp >= %s
            GROUP BY 1
            ORDER BY time ASC
        """
        params = (ticker, start_time)
    else: # 1d
        sql = f"""
            SELECT 
                date_trunc('day', timestamp) AS time,
                (array_agg(open ORDER BY timestamp ASC))[1] AS open,
                MAX(high) AS high,
                MIN(low) AS low,
                (array_agg(close ORDER BY timestamp DESC))[1] AS close,
                SUM(volume) AS volume
            FROM {settings.mimir_schema}.mimir_hourly_ohlcv
            WHERE ticker = %s AND timestamp >= %s
            GROUP BY 1
            ORDER BY time ASC
        """
        params = (ticker, start_time)
        
    try:
        cur.execute(sql, params)
        candles = cur.fetchall()
        
        # Fallback: if minute table returned 0 candles for short intervals, try hourly
        if not candles and is_minute:
            cur.execute(f"""
                SELECT 
                    timestamp AS time,
                    open, high, low, close, volume
                FROM {settings.mimir_schema}.mimir_hourly_ohlcv
                WHERE ticker = %s AND timestamp >= %s
                ORDER BY timestamp ASC
            """, (ticker, start_time))
            candles = cur.fetchall()
        
        # Fetch historical sentiments
        sent_rows = []
        try:
            cur.execute(f"""
                SELECT 
                    COALESCE(a.published_ts, a.scraped_at) AS time,
                    si.sentiment_score,
                    si.confidence,
                    1.0 AS engagement_weight
                FROM {settings.mimir_schema}.mimir_raw_articles a
                JOIN {settings.mimir_schema}.mimir_sentiment_impacts si ON a.id = si.article_id
                WHERE si.ticker = %s AND COALESCE(a.published_ts, a.scraped_at) >= %s
                
                UNION ALL
                
                SELECT 
                    bucket_ts AS time,
                    sentiment_score,
                    confidence,
                    (engagement_score / 10.0) AS engagement_weight
                FROM {settings.mimir_schema}.mimir_social_chatter
                WHERE ticker = %s AND bucket_ts >= %s
                
                ORDER BY time ASC
            """, (ticker, start_time - timedelta(days=1), ticker, start_time - timedelta(days=1)))
            sent_rows = cur.fetchall()
        except Exception as sent_err:
            print(f"[CANDLES] Sentiment fetch error: {sent_err}")
            
    except Exception as e:
        cur.close()
        conn.close()
        raise HTTPException(status_code=500, detail=f"Database aggregation failed: {e}")
        
    cur.close()
    conn.close()
    
    # helper for tz-naive datetimes
    def make_naive(dt):
        if dt is None:
            return None
        if dt.tzinfo is not None:
            return dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt
 
    # Aggregate rolling sentiment for each candle
    candles_list = []
    current_sentiment = 0.0
    
    # Convert sentiment times to naive datetimes once
    parsed_sent = []
    for s in sent_rows:
        s_time = make_naive(s["time"])
        if s_time and s["sentiment_score"] is not None:
            parsed_sent.append({
                "time": s_time,
                "score": float(s["sentiment_score"]),
                "confidence": float(s["confidence"]) if s["confidence"] is not None else 0.8,
                "engagement_weight": float(s["engagement_weight"]) if s["engagement_weight"] is not None else 1.0
            })
            
    for c in candles:
        c_time = make_naive(c["time"])
        
        # Consider all sentiments up to this candle
        prior_sent = [s for s in parsed_sent if s["time"] <= c_time]
        
        if prior_sent:
            # Only consider news within the last 72 hours for decay relevance and performance
            recent_sent = [s for s in prior_sent if (c_time - s["time"]) <= timedelta(hours=72)]
            
            if recent_sent:
                weighted_sum = 0.0
                weight_total = 0.0
                max_weight = 0.0
                half_life_hours = 24.0
                
                for s in recent_sent:
                    dt_hours = (c_time - s["time"]).total_seconds() / 3600.0
                    weight = 2 ** (-dt_hours / half_life_hours)
                    
                    combined_weight = weight * s["confidence"] * s["engagement_weight"]
                    weighted_sum += s["score"] * combined_weight
                    weight_total += combined_weight
                    if combined_weight > max_weight:
                        max_weight = combined_weight
                
                if weight_total > 0:
                    weighted_avg = weighted_sum / weight_total
                    decayed_sentiment = weighted_avg * max_weight
                    
                    # Sentiment Density Factor: count active items in the last 24h
                    recent_24h_count = len([s for s in recent_sent if (c_time - s["time"]) <= timedelta(hours=24)])
                    density_multiplier = 1.0
                    if recent_24h_count > 1:
                        # Log-scale multiplier up to a cap of 2.0
                        density_multiplier = min(2.0, 1.0 + np.log1p(recent_24h_count - 1) * 0.25)
                        
                    current_sentiment = decayed_sentiment * density_multiplier
                else:
                    current_sentiment = 0.0
            else:
                current_sentiment = 0.0
        else:
            current_sentiment = 0.0
            
        candles_list.append({
            "time": c["time"],
            "open": float(c["open"]) if c["open"] is not None else 0.0,
            "high": float(c["high"]) if c["high"] is not None else 0.0,
            "low": float(c["low"]) if c["low"] is not None else 0.0,
            "close": float(c["close"]) if c["close"] is not None else 0.0,
            "volume": int(c["volume"]) if c["volume"] else 0,
            "sentiment": round(current_sentiment, 4)
        })

    # Calculate Technical Analysis indicators on the candles list
    import pandas as pd
    df_ta = pd.DataFrame(candles_list)
    if not df_ta.empty:
        df_ta['ma_fast'] = df_ta['close'].rolling(window=10, min_periods=1).mean()
        df_ta['ma_slow'] = df_ta['close'].rolling(window=30, min_periods=1).mean()
        
        # RSI calculation
        delta = df_ta['close'].diff()
        gain = delta.clip(lower=0)
        loss = -1 * delta.clip(upper=0)
        avg_gain = gain.rolling(window=14, min_periods=1).mean()
        avg_loss = loss.rolling(window=14, min_periods=1).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        df_ta['rsi'] = rsi.fillna(50.0)
        
        # Support/Resistance over rolling 20 period window
        df_ta['support'] = df_ta['low'].rolling(window=20, min_periods=1).min()
        df_ta['resistance'] = df_ta['high'].rolling(window=20, min_periods=1).max()
        
        # Hydrate back to dicts
        for idx, row in df_ta.iterrows():
            candles_list[idx]['ma_fast'] = float(row['ma_fast']) if not np.isnan(row['ma_fast']) else float(row['close'])
            candles_list[idx]['ma_slow'] = float(row['ma_slow']) if not np.isnan(row['ma_slow']) else float(row['close'])
            candles_list[idx]['rsi'] = float(row['rsi']) if not np.isnan(row['rsi']) else 50.0
            
            support_val = float(row['support']) if not np.isnan(row['support']) else float(row['close'])
            resistance_val = float(row['resistance']) if not np.isnan(row['resistance']) else float(row['close'])
            
            candles_list[idx]['support'] = support_val
            candles_list[idx]['support_upper'] = support_val * 1.015
            candles_list[idx]['support_lower'] = support_val * 0.985
            
            candles_list[idx]['resistance'] = resistance_val
            candles_list[idx]['resistance_upper'] = resistance_val * 1.015
            candles_list[idx]['resistance_lower'] = resistance_val * 0.985

    return {
        "ticker": ticker,
        "interval": interval,
        "days": days,
        "candles": candles_list
    }

# In-memory cache for ticker info (logo URL + short name)
_ticker_info_cache = {}

@router.get("/prices/logos")
def get_ticker_logos(tickers: str = Query(...)):
    """
    Get logo URLs and short names for the given comma-separated tickers.
    Uses local logo cache/storage to eliminate yfinance delays and external network calls.
    """
    ticker_list = [t.strip().upper() for t in tickers.split(",") if t.strip()]
    result = {}

    def resolve_ticker(t_sym):
        if t_sym in _ticker_info_cache and _ticker_info_cache[t_sym].get("logo_url"):
            return t_sym, _ticker_info_cache[t_sym]
        logo_url = ensure_local_logo(t_sym)
        entry = {"logo_url": logo_url, "long_name": t_sym}
        return t_sym, entry

    workers = min(10, max(1, len(ticker_list)))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for t_sym, entry in executor.map(resolve_ticker, ticker_list):
            _ticker_info_cache[t_sym] = entry
            result[t_sym] = entry

    return {"tickers": result}


# ===================== HEATMAP DATA =====================

# Index constituent definitions: {display_name: {ticker: {name, sector, weight}}}
# Weights approximate market cap weights (used for treemap sizing)
HEATMAP_INDICES = {
    "sp500": {
        "label": "S&P 500",
        "constituents": [
            # Technology
            {"ticker": "NVDA",  "name": "NVIDIA",           "sector": "Technology", "weight": 3100},
            {"ticker": "AAPL",  "name": "Apple",            "sector": "Technology", "weight": 3300},
            {"ticker": "MSFT",  "name": "Microsoft",        "sector": "Technology", "weight": 3100},
            {"ticker": "AVGO",  "name": "Broadcom",         "sector": "Technology", "weight": 800},
            {"ticker": "ORCL",  "name": "Oracle",           "sector": "Technology", "weight": 380},
            {"ticker": "CRM",   "name": "Salesforce",       "sector": "Technology", "weight": 300},
            {"ticker": "AMD",   "name": "AMD",              "sector": "Technology", "weight": 250},
            {"ticker": "QCOM",  "name": "Qualcomm",         "sector": "Technology", "weight": 180},
            {"ticker": "INTC",  "name": "Intel",            "sector": "Technology", "weight": 100},
            {"ticker": "TXN",   "name": "Texas Instruments","sector": "Technology", "weight": 180},
            {"ticker": "MU",    "name": "Micron",           "sector": "Technology", "weight": 120},
            {"ticker": "AMAT",  "name": "Applied Materials","sector": "Technology", "weight": 150},
            {"ticker": "ADI",   "name": "Analog Devices",   "sector": "Technology", "weight": 110},
            {"ticker": "KLAC",  "name": "KLA Corp",         "sector": "Technology", "weight": 110},
            # Communication Services
            {"ticker": "META",  "name": "Meta",             "sector": "Comm. Services", "weight": 1400},
            {"ticker": "GOOGL", "name": "Alphabet",         "sector": "Comm. Services", "weight": 2000},
            {"ticker": "NFLX",  "name": "Netflix",          "sector": "Comm. Services", "weight": 280},
            {"ticker": "DIS",   "name": "Disney",           "sector": "Comm. Services", "weight": 200},
            {"ticker": "T",     "name": "AT&T",             "sector": "Comm. Services", "weight": 130},
            {"ticker": "VZ",    "name": "Verizon",          "sector": "Comm. Services", "weight": 170},
            # Consumer Cyclical
            {"ticker": "AMZN",  "name": "Amazon",           "sector": "Consumer Cycl.", "weight": 2100},
            {"ticker": "TSLA",  "name": "Tesla",            "sector": "Consumer Cycl.", "weight": 700},
            {"ticker": "HD",    "name": "Home Depot",       "sector": "Consumer Cycl.", "weight": 370},
            {"ticker": "MCD",   "name": "McDonald's",       "sector": "Consumer Cycl.", "weight": 210},
            {"ticker": "NKE",   "name": "Nike",             "sector": "Consumer Cycl.", "weight": 120},
            {"ticker": "TJX",   "name": "TJX Companies",   "sector": "Consumer Cycl.", "weight": 130},
            {"ticker": "LOW",   "name": "Lowe's",           "sector": "Consumer Cycl.", "weight": 140},
            # Financial Services
            {"ticker": "BRK-B", "name": "Berkshire",        "sector": "Financials", "weight": 900},
            {"ticker": "JPM",   "name": "JPMorgan",         "sector": "Financials", "weight": 600},
            {"ticker": "V",     "name": "Visa",             "sector": "Financials", "weight": 580},
            {"ticker": "MA",    "name": "Mastercard",       "sector": "Financials", "weight": 460},
            {"ticker": "BAC",   "name": "Bank of America",  "sector": "Financials", "weight": 300},
            {"ticker": "WFC",   "name": "Wells Fargo",      "sector": "Financials", "weight": 220},
            {"ticker": "GS",    "name": "Goldman Sachs",    "sector": "Financials", "weight": 170},
            {"ticker": "MS",    "name": "Morgan Stanley",   "sector": "Financials", "weight": 160},
            # Healthcare
            {"ticker": "LLY",   "name": "Eli Lilly",        "sector": "Healthcare", "weight": 800},
            {"ticker": "UNH",   "name": "UnitedHealth",     "sector": "Healthcare", "weight": 520},
            {"ticker": "JNJ",   "name": "J&J",              "sector": "Healthcare", "weight": 380},
            {"ticker": "ABBV",  "name": "AbbVie",           "sector": "Healthcare", "weight": 320},
            {"ticker": "MRK",   "name": "Merck",            "sector": "Healthcare", "weight": 300},
            {"ticker": "TMO",   "name": "Thermo Fisher",    "sector": "Healthcare", "weight": 210},
            {"ticker": "ISRG",  "name": "Intuitive Surgical","sector": "Healthcare", "weight": 180},
            {"ticker": "GILD",  "name": "Gilead",           "sector": "Healthcare", "weight": 110},
            # Consumer Defensive
            {"ticker": "WMT",   "name": "Walmart",          "sector": "Consumer Def.", "weight": 600},
            {"ticker": "COST",  "name": "Costco",           "sector": "Consumer Def.", "weight": 380},
            {"ticker": "KO",    "name": "Coca-Cola",        "sector": "Consumer Def.", "weight": 280},
            {"ticker": "PEP",   "name": "PepsiCo",          "sector": "Consumer Def.", "weight": 210},
            {"ticker": "PG",    "name": "Procter & Gamble", "sector": "Consumer Def.", "weight": 380},
            {"ticker": "PM",    "name": "Philip Morris",    "sector": "Consumer Def.", "weight": 160},
            # Energy
            {"ticker": "XOM",   "name": "ExxonMobil",       "sector": "Energy", "weight": 500},
            {"ticker": "CVX",   "name": "Chevron",          "sector": "Energy", "weight": 280},
            {"ticker": "COP",   "name": "ConocoPhillips",   "sector": "Energy", "weight": 130},
            {"ticker": "SLB",   "name": "SLB",              "sector": "Energy", "weight": 60},
            # Industrials
            {"ticker": "CAT",   "name": "Caterpillar",      "sector": "Industrials", "weight": 180},
            {"ticker": "GE",    "name": "GE Aerospace",     "sector": "Industrials", "weight": 200},
            {"ticker": "UNP",   "name": "Union Pacific",    "sector": "Industrials", "weight": 140},
            {"ticker": "BA",    "name": "Boeing",           "sector": "Industrials", "weight": 130},
            {"ticker": "HON",   "name": "Honeywell",        "sector": "Industrials", "weight": 130},
            {"ticker": "LIN",   "name": "Linde",            "sector": "Industrials", "weight": 220},
            # Utilities
            {"ticker": "NEE",   "name": "NextEra Energy",   "sector": "Utilities", "weight": 150},
            {"ticker": "SO",    "name": "Southern Company",  "sector": "Utilities", "weight": 90},
            {"ticker": "DUK",   "name": "Duke Energy",      "sector": "Utilities", "weight": 80},
        ]
    },
    "set50": {
        "label": "SET 50",
        "constituents": [
            {"ticker": "PTT.BK",    "name": "PTT",              "sector": "Energy"},
            {"ticker": "PTTEP.BK",  "name": "PTTEP",            "sector": "Energy"},
            {"ticker": "GULF.BK",   "name": "Gulf Energy",      "sector": "Energy"},
            {"ticker": "GPSC.BK",   "name": "GPSC",             "sector": "Energy"},
            {"ticker": "RATCH.BK",  "name": "Ratch Group",      "sector": "Energy"},
            {"ticker": "CPALL.BK",  "name": "CP All",           "sector": "Consumer Def."},
            {"ticker": "HMPRO.BK",  "name": "HomePro",          "sector": "Consumer Cycl."},
            {"ticker": "BJC.BK",    "name": "BJC",              "sector": "Consumer Cycl."},
            {"ticker": "MINT.BK",   "name": "MINT",             "sector": "Consumer Cycl."},
            {"ticker": "AOT.BK",    "name": "Airports of Thailand","sector": "Industrials"},
            {"ticker": "BTS.BK",    "name": "BTS Group",        "sector": "Industrials"},
            {"ticker": "WHA.BK",    "name": "WHA Corp",         "sector": "Industrials"},
            {"ticker": "SCB.BK",    "name": "SCB",              "sector": "Financials"},
            {"ticker": "KBANK.BK",  "name": "Kasikornbank",     "sector": "Financials"},
            {"ticker": "BBL.BK",    "name": "Bangkok Bank",     "sector": "Financials"},
            {"ticker": "KTB.BK",    "name": "Krungthai Bank",   "sector": "Financials"},
            {"ticker": "BAY.BK",    "name": "Bank of Ayudhya",  "sector": "Financials"},
            {"ticker": "MBK.BK",    "name": "MBK",              "sector": "Financials"},
            {"ticker": "ADVANC.BK", "name": "AIS",              "sector": "Comm. Services"},
            {"ticker": "TRUE.BK",   "name": "True Corporation", "sector": "Comm. Services"},
            {"ticker": "INTUCH.BK", "name": "Intouch",          "sector": "Comm. Services"},
            {"ticker": "SCC.BK",    "name": "SCG",              "sector": "Materials"},
            {"ticker": "PTTGC.BK",  "name": "PTT GC",          "sector": "Materials"},
            {"ticker": "IVL.BK",    "name": "Indorama Ventures","sector": "Materials"},
            {"ticker": "BDMS.BK",   "name": "BDMS",             "sector": "Healthcare"},
            {"ticker": "BH.BK",     "name": "Bumrungrad",       "sector": "Healthcare"},
            {"ticker": "DELTA.BK",  "name": "Delta Electronics","sector": "Technology"},
            {"ticker": "HANA.BK",   "name": "Hana Microelectronics","sector": "Technology"},
            {"ticker": "CRC.BK",    "name": "Central Retail",   "sector": "Consumer Cycl."},
            {"ticker": "CPN.BK",    "name": "CPN",              "sector": "Real Estate"},
        ]
    },
    "kospi200": {
        "label": "KOSPI 200",
        "constituents": [
            {"ticker": "005930.KS", "name": "Samsung Electronics","sector": "Technology"},
            {"ticker": "000660.KS", "name": "SK Hynix",         "sector": "Technology"},
            {"ticker": "035420.KS", "name": "NAVER",            "sector": "Technology"},
            {"ticker": "035720.KS", "name": "Kakao",            "sector": "Technology"},
            {"ticker": "066570.KS", "name": "LG Electronics",   "sector": "Technology"},
            {"ticker": "207940.KS", "name": "Samsung Biologics","sector": "Healthcare"},
            {"ticker": "068270.KS", "name": "Celltrion",        "sector": "Healthcare"},
            {"ticker": "128940.KS", "name": "Hanmi Pharm",      "sector": "Healthcare"},
            {"ticker": "373220.KS", "name": "LG Energy Solution","sector": "Industrials"},
            {"ticker": "051910.KS", "name": "LG Chem",          "sector": "Materials"},
            {"ticker": "005490.KS", "name": "POSCO Holdings",   "sector": "Materials"},
            {"ticker": "000270.KS", "name": "Kia",              "sector": "Consumer Cycl."},
            {"ticker": "005380.KS", "name": "Hyundai Motor",    "sector": "Consumer Cycl."},
            {"ticker": "009540.KS", "name": "HD Hyundai",       "sector": "Industrials"},
            {"ticker": "105560.KS", "name": "KB Financial",     "sector": "Financials"},
            {"ticker": "055550.KS", "name": "Shinhan Financial","sector": "Financials"},
            {"ticker": "086790.KS", "name": "Hana Financial",   "sector": "Financials"},
            {"ticker": "018260.KS", "name": "Samsung SDS",      "sector": "Technology"},
            {"ticker": "028260.KS", "name": "Samsung C&T",      "sector": "Industrials"},
            {"ticker": "034020.KS", "name": "Doosan Enerbility","sector": "Industrials"},
            {"ticker": "032830.KS", "name": "Samsung Life",     "sector": "Financials"},
            {"ticker": "017670.KS", "name": "SK Telecom",       "sector": "Comm. Services"},
            {"ticker": "030200.KS", "name": "KT Corp",          "sector": "Comm. Services"},
            {"ticker": "003550.KS", "name": "LG Corp",          "sector": "Industrials"},
            {"ticker": "011200.KS", "name": "HMM",              "sector": "Industrials"},
        ]
    },
    "nifty50": {
        "label": "NIFTY 50",
        "constituents": [
            {"ticker": "RELIANCE.NS",  "name": "Reliance Industries","sector": "Energy"},
            {"ticker": "TCS.NS",       "name": "TCS",               "sector": "Technology"},
            {"ticker": "HDFCBANK.NS",  "name": "HDFC Bank",         "sector": "Financials"},
            {"ticker": "INFY.NS",      "name": "Infosys",           "sector": "Technology"},
            {"ticker": "ICICIBANK.NS", "name": "ICICI Bank",        "sector": "Financials"},
            {"ticker": "BHARTIARTL.NS","name": "Bharti Airtel",     "sector": "Comm. Services"},
            {"ticker": "KOTAKBANK.NS", "name": "Kotak Mahindra",    "sector": "Financials"},
            {"ticker": "HINDUNILVR.NS","name": "Hindustan Unilever","sector": "Consumer Def."},
            {"ticker": "ITC.NS",       "name": "ITC",               "sector": "Consumer Def."},
            {"ticker": "SBIN.NS",      "name": "State Bank of India","sector": "Financials"},
            {"ticker": "LT.NS",        "name": "Larsen & Toubro",   "sector": "Industrials"},
            {"ticker": "BAJFINANCE.NS","name": "Bajaj Finance",     "sector": "Financials"},
            {"ticker": "AXISBANK.NS",  "name": "Axis Bank",         "sector": "Financials"},
            {"ticker": "MARUTI.NS",    "name": "Maruti Suzuki",     "sector": "Consumer Cycl."},
            {"ticker": "SUNPHARMA.NS", "name": "Sun Pharma",        "sector": "Healthcare"},
            {"ticker": "WIPRO.NS",     "name": "Wipro",             "sector": "Technology"},
            {"ticker": "TITAN.NS",     "name": "Titan Company",     "sector": "Consumer Cycl."},
            {"ticker": "HCLTECH.NS",   "name": "HCL Technologies",  "sector": "Technology"},
            {"ticker": "ULTRACEMCO.NS","name": "UltraTech Cement",  "sector": "Materials"},
            {"ticker": "ADANIENT.NS",  "name": "Adani Enterprises", "sector": "Industrials"},
            {"ticker": "NTPC.NS",      "name": "NTPC",              "sector": "Utilities"},
            {"ticker": "POWERGRID.NS", "name": "Power Grid",        "sector": "Utilities"},
            {"ticker": "TATASTEEL.NS", "name": "Tata Steel",        "sector": "Materials"},
            {"ticker": "ONGC.NS",      "name": "ONGC",              "sector": "Energy"},
            {"ticker": "COALINDIA.NS", "name": "Coal India",        "sector": "Energy"},
        ]
    },
    "nikkei225": {
        "label": "Nikkei 225",
        "constituents": [
            {"ticker": "7203.T",  "name": "Toyota Motor",      "sector": "Consumer Cycl."},
            {"ticker": "6758.T",  "name": "Sony Group",        "sector": "Technology"},
            {"ticker": "8306.T",  "name": "Mitsubishi UFJ",    "sector": "Financials"},
            {"ticker": "9432.T",  "name": "NTT",               "sector": "Comm. Services"},
            {"ticker": "6861.T",  "name": "Keyence",           "sector": "Technology"},
            {"ticker": "8035.T",  "name": "Tokyo Electron",    "sector": "Technology"},
            {"ticker": "7267.T",  "name": "Honda Motor",       "sector": "Consumer Cycl."},
            {"ticker": "6501.T",  "name": "Hitachi",           "sector": "Industrials"},
            {"ticker": "9984.T",  "name": "SoftBank Group",    "sector": "Technology"},
            {"ticker": "6702.T",  "name": "Fujitsu",           "sector": "Technology"},
            {"ticker": "7974.T",  "name": "Nintendo",          "sector": "Technology"},
            {"ticker": "6954.T",  "name": "Fanuc",             "sector": "Industrials"},
            {"ticker": "8316.T",  "name": "Sumitomo Mitsui",   "sector": "Financials"},
            {"ticker": "8411.T",  "name": "Mizuho Financial",  "sector": "Financials"},
            {"ticker": "4063.T",  "name": "Shin-Etsu Chemical","sector": "Materials"},
            {"ticker": "4568.T",  "name": "Daiichi Sankyo",    "sector": "Healthcare"},
            {"ticker": "4502.T",  "name": "Takeda Pharma",     "sector": "Healthcare"},
            {"ticker": "7733.T",  "name": "Olympus",           "sector": "Healthcare"},
            {"ticker": "9433.T",  "name": "KDDI",              "sector": "Comm. Services"},
            {"ticker": "6098.T",  "name": "Recruit Holdings",  "sector": "Industrials"},
            {"ticker": "2802.T",  "name": "Ajinomoto",         "sector": "Consumer Def."},
            {"ticker": "4452.T",  "name": "Kao",               "sector": "Consumer Def."},
            {"ticker": "9020.T",  "name": "East Japan Railway","sector": "Industrials"},
            {"ticker": "8591.T",  "name": "ORIX",              "sector": "Financials"},
        ]
    },
    "ftse100": {
        "label": "FTSE 100",
        "constituents": [
            {"ticker": "SHEL.L",  "name": "Shell",             "sector": "Energy"},
            {"ticker": "AZN.L",   "name": "AstraZeneca",       "sector": "Healthcare"},
            {"ticker": "HSBA.L",  "name": "HSBC Holdings",     "sector": "Financials"},
            {"ticker": "ULVR.L",  "name": "Unilever",          "sector": "Consumer Def."},
            {"ticker": "BP.L",    "name": "BP",                "sector": "Energy"},
            {"ticker": "LSEG.L",  "name": "London Stock Exch.","sector": "Financials"},
            {"ticker": "GSK.L",   "name": "GSK",               "sector": "Healthcare"},
            {"ticker": "RIO.L",   "name": "Rio Tinto",         "sector": "Materials"},
            {"ticker": "DGE.L",   "name": "Diageo",            "sector": "Consumer Def."},
            {"ticker": "BATS.L",  "name": "British American Tobacco","sector": "Consumer Def."},
            {"ticker": "REL.L",   "name": "Relx",              "sector": "Industrials"},
            {"ticker": "NG.L",    "name": "National Grid",     "sector": "Utilities"},
            {"ticker": "AAL.L",   "name": "Anglo American",    "sector": "Materials"},
            {"ticker": "LLOY.L",  "name": "Lloyds Banking",    "sector": "Financials"},
            {"ticker": "BARC.L",  "name": "Barclays",          "sector": "Financials"},
            {"ticker": "BA.L",    "name": "BAE Systems",       "sector": "Industrials"},
            {"ticker": "RKT.L",   "name": "Reckitt",           "sector": "Consumer Def."},
            {"ticker": "VOD.L",   "name": "Vodafone",          "sector": "Comm. Services"},
            {"ticker": "TSCO.L",  "name": "Tesco",             "sector": "Consumer Def."},
            {"ticker": "IMB.L",   "name": "Imperial Brands",   "sector": "Consumer Def."},
            {"ticker": "EXPN.L",  "name": "Experian",          "sector": "Industrials"},
            {"ticker": "CRH.L",   "name": "CRH",               "sector": "Materials"},
            {"ticker": "PRU.L",   "name": "Prudential",        "sector": "Financials"},
            {"ticker": "NWG.L",   "name": "NatWest Group",     "sector": "Financials"},
        ]
    },
    "dax": {
        "label": "DAX",
        "constituents": [
            {"ticker": "SAP.DE",  "name": "SAP",               "sector": "Technology"},
            {"ticker": "SIE.DE",  "name": "Siemens",           "sector": "Industrials"},
            {"ticker": "ALV.DE",  "name": "Allianz",           "sector": "Financials"},
            {"ticker": "DTE.DE",  "name": "Deutsche Telekom",  "sector": "Comm. Services"},
            {"ticker": "MBG.DE",  "name": "Mercedes-Benz",     "sector": "Consumer Cycl."},
            {"ticker": "BAYN.DE", "name": "Bayer",             "sector": "Healthcare"},
            {"ticker": "BMW.DE",  "name": "BMW",               "sector": "Consumer Cycl."},
            {"ticker": "MRK.DE",  "name": "Merck KGaA",        "sector": "Healthcare"},
            {"ticker": "DBK.DE",  "name": "Deutsche Bank",     "sector": "Financials"},
            {"ticker": "EOAN.DE", "name": "E.ON",              "sector": "Utilities"},
            {"ticker": "ADS.DE",  "name": "Adidas",            "sector": "Consumer Cycl."},
            {"ticker": "BAS.DE",  "name": "BASF",              "sector": "Materials"},
            {"ticker": "VOW3.DE", "name": "Volkswagen",        "sector": "Consumer Cycl."},
            {"ticker": "MUV2.DE", "name": "Munich Re",         "sector": "Financials"},
            {"ticker": "HEN3.DE", "name": "Henkel",            "sector": "Consumer Def."},
            {"ticker": "SHL.DE",  "name": "Siemens Healthineers","sector": "Healthcare"},
            {"ticker": "IFX.DE",  "name": "Infineon",          "sector": "Technology"},
            {"ticker": "RWE.DE",  "name": "RWE",               "sector": "Utilities"},
            {"ticker": "ZAL.DE",  "name": "Zalando",           "sector": "Consumer Cycl."},
            {"ticker": "P911.DE", "name": "Porsche AG",        "sector": "Consumer Cycl."},
        ]
    },
    "cac40": {
        "label": "CAC 40",
        "constituents": [
            {"ticker": "MC.PA",   "name": "LVMH",              "sector": "Consumer Cycl."},
            {"ticker": "TTE.PA",  "name": "TotalEnergies",     "sector": "Energy"},
            {"ticker": "SAN.PA",  "name": "Sanofi",            "sector": "Healthcare"},
            {"ticker": "AI.PA",   "name": "Air Liquide",       "sector": "Materials"},
            {"ticker": "OR.PA",   "name": "L'Oréal",           "sector": "Consumer Def."},
            {"ticker": "RMS.PA",  "name": "Hermès",            "sector": "Consumer Cycl."},
            {"ticker": "BNP.PA",  "name": "BNP Paribas",       "sector": "Financials"},
            {"ticker": "DG.PA",   "name": "Vinci",             "sector": "Industrials"},
            {"ticker": "ACA.PA",  "name": "Crédit Agricole",   "sector": "Financials"},
            {"ticker": "CS.PA",   "name": "AXA",               "sector": "Financials"},
            {"ticker": "AIR.PA",  "name": "Airbus",            "sector": "Industrials"},
            {"ticker": "CAP.PA",  "name": "Capgemini",         "sector": "Technology"},
            {"ticker": "SU.PA",   "name": "Schneider Electric","sector": "Industrials"},
            {"ticker": "DSY.PA",  "name": "Dassault Systèmes", "sector": "Technology"},
            {"ticker": "EL.PA",   "name": "EssilorLuxottica",  "sector": "Healthcare"},
            {"ticker": "KER.PA",  "name": "Kering",            "sector": "Consumer Cycl."},
            {"ticker": "GLE.PA",  "name": "Société Générale",  "sector": "Financials"},
            {"ticker": "STM.PA",  "name": "STMicroelectronics","sector": "Technology"},
            {"ticker": "EN.PA",   "name": "Bouygues",          "sector": "Industrials"},
            {"ticker": "FR.PA",   "name": "Valeo",             "sector": "Consumer Cycl."},
        ]
    },
    "stoxx600": {
        "label": "STOXX 600",
        "constituents": [
            # A broad pan-European selection
            {"ticker": "NESN.SW", "name": "Nestlé",            "sector": "Consumer Def."},
            {"ticker": "NOVO-B.CO","name": "Novo Nordisk",     "sector": "Healthcare"},
            {"ticker": "ROG.SW",  "name": "Roche",             "sector": "Healthcare"},
            {"ticker": "ASML.AS", "name": "ASML",              "sector": "Technology"},
            {"ticker": "AZN.L",   "name": "AstraZeneca",       "sector": "Healthcare"},
            {"ticker": "MC.PA",   "name": "LVMH",              "sector": "Consumer Cycl."},
            {"ticker": "SHEL.L",  "name": "Shell",             "sector": "Energy"},
            {"ticker": "SAP.DE",  "name": "SAP",               "sector": "Technology"},
            {"ticker": "HSBA.L",  "name": "HSBC",              "sector": "Financials"},
            {"ticker": "NOVN.SW", "name": "Novartis",          "sector": "Healthcare"},
            {"ticker": "TTE.PA",  "name": "TotalEnergies",     "sector": "Energy"},
            {"ticker": "SIE.DE",  "name": "Siemens",           "sector": "Industrials"},
            {"ticker": "ULVR.L",  "name": "Unilever",          "sector": "Consumer Def."},
            {"ticker": "SAN.PA",  "name": "Sanofi",            "sector": "Healthcare"},
            {"ticker": "BP.L",    "name": "BP",                "sector": "Energy"},
            {"ticker": "BNP.PA",  "name": "BNP Paribas",       "sector": "Financials"},
            {"ticker": "RIO.L",   "name": "Rio Tinto",         "sector": "Materials"},
            {"ticker": "GSK.L",   "name": "GSK",               "sector": "Healthcare"},
            {"ticker": "AIR.PA",  "name": "Airbus",            "sector": "Industrials"},
            {"ticker": "ALV.DE",  "name": "Allianz",           "sector": "Financials"},
            {"ticker": "MUV2.DE", "name": "Munich Re",         "sector": "Financials"},
            {"ticker": "OR.PA",   "name": "L'Oréal",           "sector": "Consumer Def."},
            {"ticker": "BAYN.DE", "name": "Bayer",             "sector": "Healthcare"},
            {"ticker": "DTE.DE",  "name": "Deutsche Telekom",  "sector": "Comm. Services"},
            {"ticker": "EOAN.DE", "name": "E.ON",              "sector": "Utilities"},
            {"ticker": "AI.PA",   "name": "Air Liquide",       "sector": "Materials"},
            {"ticker": "RMS.PA",  "name": "Hermès",            "sector": "Consumer Cycl."},
            {"ticker": "SU.PA",   "name": "Schneider Electric","sector": "Industrials"},
            {"ticker": "BAS.DE",  "name": "BASF",              "sector": "Materials"},
            {"ticker": "NG.L",    "name": "National Grid",     "sector": "Utilities"},
        ]
    },
    "spchina500": {
        "label": "S&P China 500",
        "constituents": [
            # Technology & Internet
            {"ticker": "0700.HK",   "name": "Tencent Holdings",      "sector": "Technology"},
            {"ticker": "9988.HK",   "name": "Alibaba Group",         "sector": "Technology"},
            {"ticker": "9618.HK",   "name": "JD.com",                "sector": "Consumer Cycl."},
            {"ticker": "9999.HK",   "name": "NetEase",               "sector": "Technology"},
            {"ticker": "BIDU",      "name": "Baidu",                 "sector": "Technology"},
            {"ticker": "9626.HK",   "name": "Bilibili",              "sector": "Technology"},
            {"ticker": "1024.HK",   "name": "Kuaishou Technology",   "sector": "Technology"},
            {"ticker": "3690.HK",   "name": "Meituan",               "sector": "Technology"},
            {"ticker": "9961.HK",   "name": "Trip.com Group",        "sector": "Consumer Cycl."},
            {"ticker": "6618.HK",   "name": "JD Health",             "sector": "Healthcare"},
            # Financials
            {"ticker": "0939.HK",   "name": "China Construction Bank","sector": "Financials"},
            {"ticker": "1398.HK",   "name": "ICBC",                  "sector": "Financials"},
            {"ticker": "3988.HK",   "name": "Bank of China",         "sector": "Financials"},
            {"ticker": "3328.HK",   "name": "Bank of Communications","sector": "Financials"},
            {"ticker": "2318.HK",   "name": "Ping An Insurance",     "sector": "Financials"},
            {"ticker": "2628.HK",   "name": "China Life Insurance",  "sector": "Financials"},
            {"ticker": "6030.HK",   "name": "CITIC Securities",      "sector": "Financials"},
            {"ticker": "0388.HK",   "name": "Hong Kong Exchanges",   "sector": "Financials"},
            # Consumer & Retail
            {"ticker": "9869.HK",   "name": "Miniso Group",          "sector": "Consumer Cycl."},
            {"ticker": "6862.HK",   "name": "Haidilao",              "sector": "Consumer Cycl."},
            {"ticker": "1929.HK",   "name": "Chow Tai Fook",         "sector": "Consumer Cycl."},
            {"ticker": "2331.HK",   "name": "Li Ning",               "sector": "Consumer Cycl."},
            {"ticker": "0960.HK",   "name": "Longfor Group",         "sector": "Real Estate"},
            # Energy & Utilities
            {"ticker": "0857.HK",   "name": "PetroChina",            "sector": "Energy"},
            {"ticker": "0386.HK",   "name": "China Petroleum (Sinopec)","sector": "Energy"},
            {"ticker": "0883.HK",   "name": "CNOOC",                 "sector": "Energy"},
            {"ticker": "0002.HK",   "name": "CLP Holdings",          "sector": "Utilities"},
            {"ticker": "0006.HK",   "name": "Power Assets",          "sector": "Utilities"},
            # Industrials
            {"ticker": "1211.HK",   "name": "BYD Company",           "sector": "Consumer Cycl."},
            {"ticker": "2238.HK",   "name": "GAC Group",             "sector": "Consumer Cycl."},
            {"ticker": "1088.HK",   "name": "China Shenhua Energy",  "sector": "Energy"},
            {"ticker": "1816.HK",   "name": "CGN Power",             "sector": "Utilities"},
            {"ticker": "1919.HK",   "name": "COSCO Shipping",        "sector": "Industrials"},
            {"ticker": "0291.HK",   "name": "China Resources Beer",  "sector": "Consumer Def."},
            # Healthcare & Biotech
            {"ticker": "1177.HK",   "name": "Sino Biopharmaceutical","sector": "Healthcare"},
            {"ticker": "2269.HK",   "name": "WuXi Biologics",        "sector": "Healthcare"},
            {"ticker": "2359.HK",   "name": "WuXi AppTec",           "sector": "Healthcare"},
            {"ticker": "6160.HK",   "name": "BeiGene",               "sector": "Healthcare"},
            # Telecom
            {"ticker": "0941.HK",   "name": "China Mobile",          "sector": "Comm. Services"},
            {"ticker": "0762.HK",   "name": "China Unicom",          "sector": "Comm. Services"},
            {"ticker": "0728.HK",   "name": "China Telecom",         "sector": "Comm. Services"},
        ]
    }
}

# In-memory cache for heatmap data to avoid hammering yfinance
_heatmap_cache = {}  # {index_key: {"data": [...], "fetched_at": datetime}}
HEATMAP_CACHE_TTL_MINUTES = 15

@router.get("/prices/heatmap")
def get_heatmap(index: str = Query("sp500"), refresh: bool = Query(False)):
    """
    Returns constituent stock data for the specified index for heatmap rendering.
    Data is cached for 15 minutes to avoid excessive yfinance calls.
    Includes: ticker, name, sector, current_price, change_percent, market_cap (proxy weight).
    """
    index_key = index.lower()
    if index_key not in HEATMAP_INDICES:
        raise HTTPException(status_code=400, detail=f"Unknown index '{index}'. Valid: {list(HEATMAP_INDICES.keys())}")

    # Check cache unless refresh requested
    now = datetime.now(timezone.utc)
    cached = _heatmap_cache.get(index_key)
    if not refresh and cached and (now - cached["fetched_at"]) < timedelta(minutes=HEATMAP_CACHE_TTL_MINUTES):
        print(f"[HEATMAP] Cache hit for {index_key}")
        return {"index": index_key, "label": HEATMAP_INDICES[index_key]["label"], "constituents": cached["data"], "cached": True}

    print(f"[HEATMAP] Fetching live data for {index_key}...")
    constituents = HEATMAP_INDICES[index_key]["constituents"]
    tickers = [c["ticker"] for c in constituents]

    # Build a lookup map
    ticker_meta = {c["ticker"]: c for c in constituents}

    # Fetch sentiment data for these tickers
    sentiment_map = {}
    try:
        conn = get_db_connection_dict()
        cur = conn.cursor()
        cur.execute(f"""
            WITH current_sentiment AS (
                SELECT
                    si.ticker,
                    AVG(si.sentiment_score) AS current_sentiment
                FROM (
                    SELECT si_sub.ticker, si_sub.sentiment_score, a_sub.published_ts
                    FROM {settings.mimir_schema}.mimir_sentiment_impacts si_sub
                    JOIN {settings.mimir_schema}.mimir_raw_articles a_sub ON a_sub.id = si_sub.article_id
                    
                    UNION ALL
                    
                    SELECT sc.ticker, sc.sentiment_score, sc.bucket_ts AS published_ts
                    FROM {settings.mimir_schema}.mimir_social_chatter sc
                ) si
                WHERE si.ticker = ANY(%s)
                  AND si.published_ts > NOW() - INTERVAL '24 hours'
                GROUP BY si.ticker
            ),
            prev_sentiment AS (
                SELECT
                    si.ticker,
                    AVG(si.sentiment_score) AS prev_sentiment
                FROM (
                    SELECT si_sub.ticker, si_sub.sentiment_score, a_sub.published_ts
                    FROM {settings.mimir_schema}.mimir_sentiment_impacts si_sub
                    JOIN {settings.mimir_schema}.mimir_raw_articles a_sub ON a_sub.id = si_sub.article_id
                    
                    UNION ALL
                    
                    SELECT sc.ticker, sc.sentiment_score, sc.bucket_ts AS published_ts
                    FROM {settings.mimir_schema}.mimir_social_chatter sc
                ) si
                WHERE si.ticker = ANY(%s)
                  AND si.published_ts > NOW() - INTERVAL '48 hours'
                  AND si.published_ts <= NOW() - INTERVAL '24 hours'
                GROUP BY si.ticker
            )
            SELECT
                cs.ticker,
                cs.current_sentiment,
                ps.prev_sentiment,
                CASE
                    WHEN ps.prev_sentiment IS NULL OR ABS(ps.prev_sentiment) < 0.0001
                        THEN (cs.current_sentiment - COALESCE(ps.prev_sentiment, 0)) * 100
                    ELSE ((cs.current_sentiment - ps.prev_sentiment) / ABS(ps.prev_sentiment)) * 100
                END AS sentiment_change_percent
            FROM current_sentiment cs
            LEFT JOIN prev_sentiment ps ON cs.ticker = ps.ticker
        """, (tickers, tickers))
        sentiment_rows = cur.fetchall()
        for r in sentiment_rows:
            sentiment_map[r["ticker"]] = {
                "current_sentiment": float(r["current_sentiment"]) if r["current_sentiment"] is not None else None,
                "sentiment_change_percent": float(r["sentiment_change_percent"]) if r["sentiment_change_percent"] is not None else None
            }
        cur.close()
        conn.close()
    except Exception as db_err:
        print(f"[HEATMAP] Database sentiment fetch error: {db_err}")

    # Fetch prices from mimir_latest_prices (<4ms lookup)
    results = []
    try:
        conn = get_db_connection_dict()
        cur = conn.cursor()

        cur.execute(f"""
            SELECT ticker, latest_price, prev_close_24h, change_percent, volume
            FROM {settings.mimir_schema}.mimir_latest_prices
            WHERE ticker = ANY(%s)
        """, (tickers,))
        price_rows = cur.fetchall()
        price_map = {r["ticker"]: r for r in price_rows}

        # Check for any constituents missing from mimir_latest_prices
        missing_heat = [t for t in tickers if t not in price_map]
        if missing_heat:
            cur.execute(f"""
                SELECT DISTINCT ON (ticker) ticker, close AS latest_price, volume
                FROM {settings.mimir_schema}.mimir_hourly_ohlcv
                WHERE ticker = ANY(%s)
                ORDER BY ticker, timestamp DESC
            """, (missing_heat,))
            for fr in cur.fetchall():
                t_sym = fr["ticker"]
                lp = float(fr["latest_price"])
                vol = int(fr["volume"]) if fr.get("volume") else 0
                price_map[t_sym] = {
                    "ticker": t_sym,
                    "latest_price": lp,
                    "prev_close_24h": lp,
                    "change_percent": 0.0,
                    "volume": vol
                }
            unseen = [t for t in missing_heat if t not in price_map]
            if unseen:
                import threading
                threading.Thread(target=fetch_and_cache_tickers_concurrently, args=(unseen,), daemon=True).start()

        cur.close()
        conn.close()

        # Build results from DB data
        for ticker_symbol in tickers:
            meta = ticker_meta[ticker_symbol]
            pr = price_map.get(ticker_symbol)
            if not pr:
                continue

            current_price = float(pr["latest_price"])
            prev_price = float(pr["prev_close_24h"]) if pr.get("prev_close_24h") is not None else current_price
            volume = int(pr["volume"]) if pr.get("volume") else 0

            change_percent = float(pr["change_percent"]) if pr.get("change_percent") is not None else 0.0
            if change_percent == 0.0 and prev_price > 0 and current_price != prev_price:
                change_percent = round(((current_price - prev_price) / prev_price) * 100, 2)

            weight = float(meta.get("weight") or meta.get("market_cap") or 50.0)

            sent_info = sentiment_map.get(ticker_symbol, {"current_sentiment": None, "sentiment_change_percent": None})
            results.append({
                "ticker": ticker_symbol,
                "name": meta["name"],
                "sector": meta["sector"],
                "current_price": round(current_price, 4),
                "prev_price": round(prev_price, 4),
                "change_percent": change_percent,
                "volume": volume,
                "weight": weight,
                "current_sentiment": sent_info["current_sentiment"],
                "sentiment_change_percent": sent_info["sentiment_change_percent"],
            })

    except Exception as e:
        print(f"[HEATMAP] DB price fetch error for {index_key}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch heatmap data: {e}")

    if not results:
        raise HTTPException(status_code=503, detail="No data available for this index at the moment.")

    # Cache and return
    _heatmap_cache[index_key] = {"data": results, "fetched_at": now}
    return {
        "index": index_key,
        "label": HEATMAP_INDICES[index_key]["label"],
        "constituents": results,
        "cached": False
    }

@router.get("/prices/search")
def search_tickers(q: str = Query(..., min_length=1)):
    """
    Search for tickers by name or symbol using yfinance.
    Returns up to 8 matching results with ticker, logo_url, and long_name.
    """
    try:
        from yfinance import Search
        search = Search(q, max_results=8)
        quotes = search.quotes or []
        results = []
        seen = set()
        for quote in quotes:
            ticker = quote.get('symbol', '')
            if not ticker or ticker in seen:
                continue
            seen.add(ticker)
            logo_url = ensure_local_logo(ticker)
            results.append({
                "ticker": ticker,
                "long_name": quote.get('longname') or quote.get('shortname') or ticker,
                "logo_url": logo_url
            })
        return {"results": results, "query": q}
    except Exception as e:
        print(f"[SEARCH] Error searching for '{q}': {e}")
        return {"results": [], "query": q}

# In-memory cache for detailed ticker info to avoid hammering yfinance
_ticker_details_cache = {}  # {ticker_symbol: {"data": ..., "fetched_at": datetime}}
DETAILS_CACHE_TTL_MINUTES = 10

@router.get("/prices/ticker-details/{ticker}")
def get_ticker_details(ticker: str, nocache: bool = False):
    ticker_symbol = ticker.strip().upper().lstrip('$')
    now = datetime.now(timezone.utc)
    
    # Check cache
    cached = _ticker_details_cache.get(ticker_symbol)
    if cached and not nocache and (now - cached["fetched_at"]) < timedelta(minutes=DETAILS_CACHE_TTL_MINUTES):
        cached_data = cached["data"]
        # If cache has partial/failed details (CEO N/A or description missing), bypass to retry fetching
        if cached_data.get("ceo") != "N/A" and cached_data.get("summary") != "Description not found.":
            print(f"[DETAILS] Cache hit for {ticker_symbol}")
            return cached_data
        
    print(f"[DETAILS] Fetching details from yfinance for {ticker_symbol}...")
    try:
        session = Session(impersonate="chrome", verify=False)
        session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept-Language": "en-US,en;q=0.9"
        })
        ticker_obj = yf.Ticker(ticker_symbol, session=session)
        info = ticker_obj.info
        if not isinstance(info, dict):
            info = {}
    except Exception as e:
        print(f"[DETAILS] yfinance error for {ticker_symbol}: {e}")
        info = {}

    # Look up in HEATMAP_INDICES if sector or name is missing
    lookup_name = None
    lookup_sector = None
    for idx_key, idx_val in HEATMAP_INDICES.items():
        for const in idx_val.get("constituents", []):
            if const["ticker"].upper() == ticker_symbol:
                lookup_name = const["name"]
                lookup_sector = const["sector"]
                break
        if lookup_name:
            break

    # Extract company info
    long_name = info.get("longName") or info.get("shortName") or lookup_name or ticker_symbol
    sector = info.get("sector") or lookup_sector or "N/A"
    industry = info.get("industry") or "N/A"
    country = info.get("country") or "N/A"
    exchange = info.get("exchange") or "N/A"
    summary = info.get("longBusinessSummary") or info.get("description") or "Description not found."

    officers = info.get("companyOfficers", [])
    ceo = "N/A"
    if officers and isinstance(officers, list):
        for officer in officers:
            if "chief executive officer" in officer.get("title", "").lower():
                ceo = officer.get("name", "N/A")
                break
        if ceo == "N/A" and len(officers) > 0:
            ceo = officers[0].get("name", "N/A")
    elif info.get("ceo"):
        ceo = info.get("ceo")

    employees = info.get("fullTimeEmployees") or "N/A"

    # Price data — DB first, yfinance only as fallback
    price = 0.0
    prev_close = 0.0
    open_val = 0.0
    high_val = 0.0
    low_val = 0.0
    volume = 0
    market_cap = info.get("marketCap") or 0  # yfinance metadata, no DB alternative

    # 1. Try mimir_latest_prices (<1ms)
    try:
        conn = get_db_connection_dict()
        cur = conn.cursor()
        cur.execute(f"""
            SELECT latest_price, open, high, low, volume, prev_close_24h
            FROM {settings.mimir_schema}.mimir_latest_prices
            WHERE ticker = %s
        """, (ticker_symbol,))
        row = cur.fetchone()
        cur.close()
        conn.close()

        if row and row.get('latest_price'):
            price = float(row['latest_price'])
            open_val = float(row['open']) if row.get('open') is not None else price
            high_val = float(row['high']) if row.get('high') is not None else price
            low_val = float(row['low']) if row.get('low') is not None else price
            volume = int(row['volume']) if row.get('volume') is not None else 0
            prev_close = float(row['prev_close_24h']) if row.get('prev_close_24h') is not None else price
            print(f"[DETAILS] Using mimir_latest_prices for {ticker_symbol}: {price}")
    except Exception as db_err:
        print(f"[DETAILS] DB price fetch error for {ticker_symbol}: {db_err}")

    # 2. Fall back to yfinance info if DB empty
    if not price or price == 0.0:
        price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("regularMarketPreviousClose") or 0.0
        prev_close = info.get("regularMarketPreviousClose") or price or 0.0
        open_val = info.get("open") or 0.0
        high_val = info.get("dayHigh") or 0.0
        low_val = info.get("dayLow") or 0.0
        volume = info.get("volume") or 0

    # 3. yfinance history fallback
    if not price or price == 0.0:
        try:
            print(f"[DETAILS] Info returned empty price for {ticker_symbol}. Fetching history fallback...")
            hist = ticker_obj.history(period="5d")
            if not hist.empty:
                    latest_row = hist.iloc[-1]
                    price = float(latest_row["Close"])
                    open_val = float(latest_row["Open"]) if open_val == 0.0 else open_val
                    high_val = float(latest_row["High"]) if high_val == 0.0 else high_val
                    low_val = float(latest_row["Low"]) if low_val == 0.0 else low_val
                    volume = int(latest_row["Volume"]) if volume == 0 else volume
                    if len(hist) >= 2:
                        prev_close = float(hist.iloc[-2]["Close"])
                    else:
                        prev_close = price
        except Exception as hist_err:
            print(f"[DETAILS] yfinance history fallback error for {ticker_symbol}: {hist_err}")

    # Calculate change metrics
    if not prev_close or prev_close == 0.0:
        prev_close = price
    change = price - prev_close
    change_percent = (change / prev_close * 100) if prev_close > 0 else 0.0
    
    if open_val == 0.0: open_val = price
    if high_val == 0.0: high_val = price
    if low_val == 0.0: low_val = price
    
    # Calculate market cap if empty and we have shares outstanding
    if not market_cap or market_cap == 0:
        shares = info.get("sharesOutstanding") or info.get("impliedSharesOutstanding")
        if shares and price:
            market_cap = shares * price
            
    pe_ratio = info.get("trailingPE") or info.get("forwardPE")
    div_yield = info.get("dividendYield")
    div_yield_pct = f"{round(div_yield * 100, 2)}%" if div_yield else "N/A"
    
    low_52w = info.get("fiftyTwoWeekLow") or low_val
    high_52w = info.get("fiftyTwoWeekHigh") or high_val
    eps = info.get("trailingEps") or "N/A"
    
    if (not pe_ratio or pe_ratio == "N/A") and isinstance(eps, (int, float)) and eps > 0:
        pe_ratio = round(price / eps, 2)
    if not pe_ratio:
        pe_ratio = "N/A"
        
    # Analyst metrics
    target_low = info.get("targetLowPrice")
    target_mean = info.get("targetMeanPrice")
    target_high = info.get("targetHighPrice")
    
    try:
        targets_dict = ticker_obj.analyst_price_targets
        if targets_dict and isinstance(targets_dict, dict):
            target_low = target_low or targets_dict.get("low")
            target_mean = target_mean or targets_dict.get("mean") or targets_dict.get("median")
            target_high = target_high or targets_dict.get("high")
    except Exception as target_err:
        print(f"[DETAILS] analyst_price_targets error: {target_err}")
        
    target_low = target_low or price
    target_mean = target_mean or price
    target_high = target_high or price
    
    rec_mean = info.get("recommendationMean")
    
    # Recommendations counts fallback
    strong_buy_cnt = 0
    buy_cnt = 0
    hold_cnt = 0
    sell_cnt = 0
    
    try:
        recs_df = ticker_obj.recommendations
        if recs_df is not None and not recs_df.empty:
            latest_row = recs_df.iloc[0]
            strong_buy_cnt = int(latest_row.get("strongBuy") or 0)
            buy_cnt = int(latest_row.get("buy") or 0)
            hold_cnt = int(latest_row.get("hold") or 0)
            sell_cnt = int(latest_row.get("sell") or 0) + int(latest_row.get("strongSell") or 0)
    except Exception as rec_err:
        print(f"[DETAILS] recommendations fetch error: {rec_err}")
        
    analyst_rec = "Hold"
    if rec_mean:
        if rec_mean <= 1.5:
            analyst_rec = "Strong Buy"
        elif rec_mean <= 2.5:
            analyst_rec = "Buy"
        elif rec_mean <= 3.5:
            analyst_rec = "Hold"
        else:
            analyst_rec = "Sell"
    else:
        # Determine from df
        total_bullish = strong_buy_cnt + buy_cnt
        if total_bullish > (hold_cnt + sell_cnt):
            if strong_buy_cnt > buy_cnt:
                analyst_rec = "Strong Buy"
            else:
                analyst_rec = "Buy"
        elif hold_cnt > sell_cnt:
            analyst_rec = "Hold"
        else:
            analyst_rec = "Sell"
            
    analyst_count = info.get("numberOfAnalystOpinions") or (strong_buy_cnt + buy_cnt + hold_cnt + sell_cnt) or 0

    # Fetch recent news/sentiment from database
    db_articles = []
    bullish_view = "No consensus sentiment analysis available at the moment."
    bearish_view = "No consensus sentiment analysis available at the moment."
    sentiment_score = 0.0
    
    try:
        conn = get_db_connection_dict()
        cur = conn.cursor()
        
        # Latest news for this ticker
        cur.execute(f"""
            SELECT DISTINCT a.title, a.link, a.published_ts, a.source_name, si.sentiment_score, a.summary
            FROM {settings.mimir_schema}.mimir_raw_articles a
            JOIN {settings.mimir_schema}.mimir_sentiment_impacts si ON a.id = si.article_id
            WHERE si.ticker = %s
            ORDER BY a.published_ts DESC
            LIMIT 5
        """, (ticker_symbol,))
        rows = cur.fetchall()
        for r in rows:
            db_articles.append({
                "title": r["title"],
                "url": r["link"],
                "published_ts": r["published_ts"].strftime("%b %d, %Y") if r["published_ts"] else "",
                "source": r["source_name"] or "News",
                "sentiment": float(r["sentiment_score"]) if r["sentiment_score"] is not None else 0.0,
                "summary": r["summary"] or ""
            })
            
        # Get overall sentiment (unifying news and social chatter)
        cur.execute("""
            SELECT weighted_score 
            FROM yggdrasil.mimir_weighted_sentiment(p_ticker := %s::TEXT)
        """, (ticker_symbol,))
        avg_row = cur.fetchone()
        if avg_row and avg_row["weighted_score"] is not None:
            sentiment_score = float(avg_row["weighted_score"])
            
        # Select one positive article summary for Bullish view and one negative for Bearish view
        cur.execute(f"""
            SELECT summary FROM {settings.mimir_schema}.mimir_raw_articles a
            JOIN {settings.mimir_schema}.mimir_sentiment_impacts si ON a.id = si.article_id
            WHERE si.ticker = %s AND si.sentiment_score > 0.1 AND a.summary IS NOT NULL AND a.summary != ''
            ORDER BY si.sentiment_score DESC LIMIT 1
        """, (ticker_symbol,))
        b_row = cur.fetchone()
        if b_row:
            bullish_view = b_row["summary"]
            
        cur.execute(f"""
            SELECT summary FROM {settings.mimir_schema}.mimir_raw_articles a
            JOIN {settings.mimir_schema}.mimir_sentiment_impacts si ON a.id = si.article_id
            WHERE si.ticker = %s AND si.sentiment_score < -0.1 AND a.summary IS NOT NULL AND a.summary != ''
            ORDER BY si.sentiment_score ASC LIMIT 1
        """, (ticker_symbol,))
        bear_row = cur.fetchone()
        if bear_row:
            bearish_view = bear_row["summary"]
            
        cur.close()
        conn.close()
    except Exception as db_err:
        print(f"[DETAILS] Database fetch error for {ticker_symbol}: {db_err}")

    # Fetch peers from the database
    peers_list = []
    try:
        # Dynamic sector-aware peer selection
        sector_key = info.get('sectorKey', '').lower() if info else ''
        peers_candidates = SECTOR_PEER_MAP.get(sector_key, ["AAPL", "MSFT", "NVDA", "TSLA", "AMD", "QCOM", "INTC"])
        peers_candidates = [p for p in peers_candidates if p != ticker_symbol]
        peers_candidates = peers_candidates[:6]  # Take top 6 sector peers
            
        conn = get_db_connection_dict()
        cur = conn.cursor()
        cur.execute(f"""
            WITH latest_prices AS (
                SELECT DISTINCT ON (ticker)
                    ticker,
                    close AS latest_price,
                    timestamp AS latest_ts
                FROM {settings.mimir_schema}.mimir_hourly_ohlcv
                WHERE ticker = ANY(%s)
                ORDER BY ticker, timestamp DESC
            ),
            prev_prices AS (
                SELECT DISTINCT ON (l.ticker)
                    l.ticker,
                    h.close AS prev_price
                FROM latest_prices l
                JOIN {settings.mimir_schema}.mimir_hourly_ohlcv h ON l.ticker = h.ticker
                WHERE h.timestamp <= l.latest_ts - INTERVAL '24 hours'
                ORDER BY l.ticker, h.timestamp DESC
            )
            SELECT 
                l.ticker,
                l.latest_price,
                COALESCE(p.prev_price, l.latest_price) as prev_price
            FROM latest_prices l
            LEFT JOIN prev_prices p ON l.ticker = p.ticker
        """, (peers_candidates,))
        peer_rows = cur.fetchall()
        cur.close()
        conn.close()
        
        for pr in peer_rows:
            lp = float(pr["latest_price"])
            pp = float(pr["prev_price"])
            pch = ((lp - pp) / pp * 100) if pp > 0 else 0.0
            peers_list.append({
                "ticker": pr["ticker"],
                "price": round(lp, 2),
                "change_percent": round(pch, 2)
            })
        
        # If no peers found in DB, still return the candidates with placeholder data
        if not peers_list:
            for pc in peers_candidates[:4]:
                peers_list.append({"ticker": pc, "price": 0.0, "change_percent": 0.0})
    except Exception as peer_err:
        print(f"[DETAILS] Peers fetch error: {peer_err}")

    # Financial statements parsing
    financials_data = {"years": [], "revenue": [], "gross_profit": [], "ebitda": [], "net_income": [], "eps": [], "operating_cash_flow": [], "capex": [], "free_cash_flow": []}
    try:
        fin = ticker_obj.income_stmt
        cf = ticker_obj.cash_flow
        
        if fin is not None and not fin.empty:
            years = [col.strftime('%Y-%m-%d') if hasattr(col, 'strftime') else str(col) for col in fin.columns]
            financials_data["years"] = years
            
            def get_row(df, keys):
                for k in keys:
                    # Case insensitive lookup
                    for index_val in df.index:
                        if str(index_val).strip().lower() == k.strip().lower():
                            return df.loc[index_val]
                return None
                
            rev_row = get_row(fin, ['Total Revenue', 'Revenue'])
            financials_data["revenue"] = [float(v) if pd.notna(v) else 0.0 for v in rev_row] if rev_row is not None else [0.0]*len(years)
            
            gp_row = get_row(fin, ['Gross Profit'])
            financials_data["gross_profit"] = [float(v) if pd.notna(v) else 0.0 for v in gp_row] if gp_row is not None else [0.0]*len(years)
            
            ebitda_row = get_row(fin, ['EBITDA'])
            financials_data["ebitda"] = [float(v) if pd.notna(v) else 0.0 for v in ebitda_row] if ebitda_row is not None else [0.0]*len(years)
            
            ni_row = get_row(fin, ['Net Income', 'Net Income Common Stockholders'])
            financials_data["net_income"] = [float(v) if pd.notna(v) else 0.0 for v in ni_row] if ni_row is not None else [0.0]*len(years)
            
            eps_row = get_row(fin, ['Diluted EPS', 'Basic EPS'])
            financials_data["eps"] = [float(v) if pd.notna(v) else 0.0 for v in eps_row] if eps_row is not None else [0.0]*len(years)

        if cf is not None and not cf.empty:
            ocf_row = get_row(cf, ['Operating Cash Flow', 'Cash Flow From Operating Activities'])
            financials_data["operating_cash_flow"] = [float(v) if pd.notna(v) else 0.0 for v in ocf_row] if ocf_row is not None else [0.0]*len(financials_data["years"])
            
            capex_row = get_row(cf, ['Capital Expenditure', 'Capital Expenditures'])
            financials_data["capex"] = [float(v) if pd.notna(v) else 0.0 for v in capex_row] if capex_row is not None else [0.0]*len(financials_data["years"])
            
            fcf_row = get_row(cf, ['Free Cash Flow'])
            financials_data["free_cash_flow"] = [float(v) if pd.notna(v) else 0.0 for v in fcf_row] if fcf_row is not None else [0.0]*len(financials_data["years"])
    except Exception as fin_err:
        print(f"[DETAILS] Financial parsing error: {fin_err}")

    # Quarterly financial statements
    quarterly_financials = {"years": [], "revenue": [], "gross_profit": [], "ebitda": [], "net_income": [], "eps": [], "operating_cash_flow": [], "capex": [], "free_cash_flow": []}
    try:
        q_fin = ticker_obj.quarterly_income_stmt
        q_cf = ticker_obj.quarterly_cash_flow
        
        def get_row(df, keys):
            for k in keys:
                for index_val in df.index:
                    if str(index_val).strip().lower() == k.strip().lower():
                        return df.loc[index_val]
            return None

        if q_fin is not None and not q_fin.empty:
            q_years = [col.strftime('%Y-%m-%d') if hasattr(col, 'strftime') else str(col) for col in q_fin.columns]
            quarterly_financials["years"] = q_years
            
            q_rev = get_row(q_fin, ['Total Revenue', 'Revenue'])
            quarterly_financials["revenue"] = [float(v) if pd.notna(v) else 0.0 for v in q_rev] if q_rev is not None else [0.0]*len(q_years)
            q_gp = get_row(q_fin, ['Gross Profit'])
            quarterly_financials["gross_profit"] = [float(v) if pd.notna(v) else 0.0 for v in q_gp] if q_gp is not None else [0.0]*len(q_years)
            q_ebitda = get_row(q_fin, ['EBITDA'])
            quarterly_financials["ebitda"] = [float(v) if pd.notna(v) else 0.0 for v in q_ebitda] if q_ebitda is not None else [0.0]*len(q_years)
            q_ni = get_row(q_fin, ['Net Income', 'Net Income Common Stockholders'])
            quarterly_financials["net_income"] = [float(v) if pd.notna(v) else 0.0 for v in q_ni] if q_ni is not None else [0.0]*len(q_years)
            q_eps = get_row(q_fin, ['Diluted EPS', 'Basic EPS'])
            quarterly_financials["eps"] = [float(v) if pd.notna(v) else 0.0 for v in q_eps] if q_eps is not None else [0.0]*len(q_years)
            
            if q_cf is not None and not q_cf.empty:
                q_ocf = get_row(q_cf, ['Operating Cash Flow', 'Total Cash From Operating Activities'])
                quarterly_financials["operating_cash_flow"] = [float(v) if pd.notna(v) else 0.0 for v in q_ocf] if q_ocf is not None else [0.0]*len(q_years)
                q_capex = get_row(q_cf, ['Capital Expenditure', 'Capital Expenditures'])
                quarterly_financials["capex"] = [float(v) if pd.notna(v) else 0.0 for v in q_capex] if q_capex is not None else [0.0]*len(q_years)
                q_fcf_ocf = quarterly_financials["operating_cash_flow"]
                q_fcf_capex = quarterly_financials["capex"]
                quarterly_financials["free_cash_flow"] = [round(q_fcf_ocf[i] + q_fcf_capex[i], 2) if i < len(q_fcf_capex) else 0.0 for i in range(len(q_fcf_ocf))]
    except Exception as q_fin_err:
        print(f"[DETAILS] Quarterly financials error: {q_fin_err}")

    # Balance sheet data
    balance_sheet_data = {"years": [], "total_assets": [], "total_liabilities": [], "total_equity": [], "current_assets": [], "current_liabilities": [], "long_term_debt": [], "cash_and_equivalents": []}
    try:
        bs = ticker_obj.balance_sheet
        if bs is not None and not bs.empty:
            bs_years = [col.strftime('%Y-%m-%d') if hasattr(col, 'strftime') else str(col) for col in bs.columns]
            balance_sheet_data["years"] = bs_years
            
            ta = get_row(bs, ['Total Assets'])
            balance_sheet_data["total_assets"] = [float(v) if pd.notna(v) else 0.0 for v in ta] if ta is not None else [0.0]*len(bs_years)
            tl = get_row(bs, ['Total Liabilities Net Minority Interest', 'Total Liab'])
            balance_sheet_data["total_liabilities"] = [float(v) if pd.notna(v) else 0.0 for v in tl] if tl is not None else [0.0]*len(bs_years)
            te = get_row(bs, ['Total Equity Gross Minority Interest', 'Stockholders Equity', 'Total Stockholders Equity'])
            balance_sheet_data["total_equity"] = [float(v) if pd.notna(v) else 0.0 for v in te] if te is not None else [0.0]*len(bs_years)
            ca = get_row(bs, ['Current Assets'])
            balance_sheet_data["current_assets"] = [float(v) if pd.notna(v) else 0.0 for v in ca] if ca is not None else [0.0]*len(bs_years)
            cl = get_row(bs, ['Current Liabilities'])
            balance_sheet_data["current_liabilities"] = [float(v) if pd.notna(v) else 0.0 for v in cl] if cl is not None else [0.0]*len(bs_years)
            ltd = get_row(bs, ['Long Term Debt'])
            balance_sheet_data["long_term_debt"] = [float(v) if pd.notna(v) else 0.0 for v in ltd] if ltd is not None else [0.0]*len(bs_years)
            cash = get_row(bs, ['Cash And Cash Equivalents', 'Cash'])
            balance_sheet_data["cash_and_equivalents"] = [float(v) if pd.notna(v) else 0.0 for v in cash] if cash is not None else [0.0]*len(bs_years)
    except Exception as bs_err:
        print(f"[DETAILS] Balance sheet error: {bs_err}")

    # Cash flow statement data  
    cash_flow_data = {"years": [], "operating_cash_flow": [], "investing_cash_flow": [], "financing_cash_flow": [], "free_cash_flow": [], "capex": [], "dividends_paid": [], "share_buyback": []}
    try:
        cf_stmt = ticker_obj.cash_flow
        if cf_stmt is not None and not cf_stmt.empty:
            cf_years = [col.strftime('%Y-%m-%d') if hasattr(col, 'strftime') else str(col) for col in cf_stmt.columns]
            cash_flow_data["years"] = cf_years
            
            ocf = get_row(cf_stmt, ['Operating Cash Flow', 'Total Cash From Operating Activities'])
            cash_flow_data["operating_cash_flow"] = [float(v) if pd.notna(v) else 0.0 for v in ocf] if ocf is not None else [0.0]*len(cf_years)
            icf = get_row(cf_stmt, ['Investing Cash Flow', 'Total Cashflows From Investing Activities'])
            cash_flow_data["investing_cash_flow"] = [float(v) if pd.notna(v) else 0.0 for v in icf] if icf is not None else [0.0]*len(cf_years)
            fcf_stmt = get_row(cf_stmt, ['Financing Cash Flow', 'Total Cash From Financing Activities'])
            cash_flow_data["financing_cash_flow"] = [float(v) if pd.notna(v) else 0.0 for v in fcf_stmt] if fcf_stmt is not None else [0.0]*len(cf_years)
            capex = get_row(cf_stmt, ['Capital Expenditure', 'Capital Expenditures'])
            cash_flow_data["capex"] = [float(v) if pd.notna(v) else 0.0 for v in capex] if capex is not None else [0.0]*len(cf_years)
            div = get_row(cf_stmt, ['Common Stock Dividend Paid', 'Payment Of Dividends', 'Dividends Paid'])
            cash_flow_data["dividends_paid"] = [float(v) if pd.notna(v) else 0.0 for v in div] if div is not None else [0.0]*len(cf_years)
            buyback = get_row(cf_stmt, ['Repurchase Of Capital Stock', 'Common Stock Payments'])
            cash_flow_data["share_buyback"] = [float(v) if pd.notna(v) else 0.0 for v in buyback] if buyback is not None else [0.0]*len(cf_years)
            # Calculate FCF from OCF + CapEx
            ocf_vals = cash_flow_data["operating_cash_flow"]
            capex_vals = cash_flow_data["capex"]
            cash_flow_data["free_cash_flow"] = [round(ocf_vals[i] + capex_vals[i], 2) if i < len(capex_vals) else 0.0 for i in range(len(ocf_vals))]
    except Exception as cf_err:
        print(f"[DETAILS] Cash flow error: {cf_err}")

    # Final payload
    details_payload = {
        "ticker": ticker_symbol,
        "long_name": long_name,
        "sector": sector,
        "industry": info.get("industry", industry) if info else industry,
        "country": country,
        "country_flag": get_country_flag(info.get("country", country) if info else country),
        "exchange": exchange,
        "website": info.get("website", "") if info else "",
        "summary": summary,
        "ceo": ceo,
        "employees": employees,
        "price": round(price, 2),
        "change": round(change, 2),
        "change_percent": round(change_percent, 2),
        "prev_close": round(prev_close, 2),
        "open": round(open_val, 2),
        "high": round(high_val, 2),
        "low": round(low_val, 2),
        "volume": volume,
        "market_cap": market_cap,
        "pe_ratio": pe_ratio,
        "forward_pe": info.get("forwardPE", "N/A") if info else "N/A",
        "peg_ratio": info.get("pegRatio", "N/A") if info else "N/A",
        "beta": info.get("beta", 0.0) if info else 0.0,
        "profit_margin": round(info.get("profitMargins", 0.0) * 100, 2) if info and info.get("profitMargins") else "N/A",
        "return_on_equity": round(info.get("returnOnEquity", 0.0) * 100, 2) if info and info.get("returnOnEquity") else "N/A",
        "debt_to_equity": info.get("debtToEquity", "N/A") if info else "N/A",
        "revenue_per_share": info.get("revenuePerShare", "N/A") if info else "N/A",
        "free_cash_flow": info.get("freeCashflow", 0) if info else 0,
        "earnings_growth": round(info.get("earningsGrowth", 0.0) * 100, 2) if info and info.get("earningsGrowth") else "N/A",
        "revenue_growth": round(info.get("revenueGrowth", 0.0) * 100, 2) if info and info.get("revenueGrowth") else "N/A",
        "dividend_yield": div_yield_pct,
        "fifty_two_week_low": round(low_52w, 2),
        "fifty_two_week_high": round(high_52w, 2),
        "eps": eps,
        "analyst_recommendation": analyst_rec,
        "analyst_count": analyst_count,
        "analyst_bearish": sell_cnt,
        "analyst_neutral": hold_cnt,
        "analyst_bullish": strong_buy_cnt + buy_cnt,
        "target_low": round(target_low, 2),
        "target_mean": round(target_mean, 2),
        "target_high": round(target_high, 2),
        "sentiment_score": round(sentiment_score, 2),
        "bullish_view": bullish_view,
        "bearish_view": bearish_view,
        "recent_articles": db_articles,
        "peers": peers_list,
        "financials": financials_data,
        "quarterly_financials": quarterly_financials,
        "balance_sheet": balance_sheet_data,
        "cash_flow_statement": cash_flow_data
    }
    
    # Store in cache only if successfully fetched positive price
    if details_payload["price"] > 0.0:
        _ticker_details_cache[ticker_symbol] = {"data": details_payload, "fetched_at": now}
    return details_payload

@router.get("/prices/price-movements/{ticker}")
def get_price_movements(ticker: str, days: int = Query(30, ge=1, le=90)):
    """
    Detect significant daily price movements and correlate with news articles.
    Returns a timeline of notable price events with associated news.
    """
    movements = []
    try:
        conn = get_db_connection_dict()
        cur = conn.cursor()
        
        # Get daily price changes over the period
        cur.execute(f"""
            WITH daily_prices AS (
                SELECT 
                    date_trunc('day', timestamp) AS trade_date,
                    (array_agg(open ORDER BY timestamp ASC))[1] AS day_open,
                    MAX(high) AS day_high,
                    MIN(low) AS day_low,
                    (array_agg(close ORDER BY timestamp DESC))[1] AS day_close,
                    SUM(volume) AS day_volume
                FROM {settings.mimir_schema}.mimir_hourly_ohlcv
                WHERE ticker = %s AND timestamp >= NOW() - INTERVAL '{days} days'
                GROUP BY 1
                ORDER BY trade_date ASC
            ),
            daily_changes AS (
                SELECT 
                    trade_date,
                    day_open,
                    day_close,
                    day_high,
                    day_low,
                    day_volume,
                    LAG(day_close) OVER (ORDER BY trade_date) AS prev_close,
                    CASE 
                        WHEN LAG(day_close) OVER (ORDER BY trade_date) > 0 
                        THEN ((day_close - LAG(day_close) OVER (ORDER BY trade_date)) / LAG(day_close) OVER (ORDER BY trade_date)) * 100
                        ELSE 0 
                    END AS change_pct
                FROM daily_prices
            )
            SELECT * FROM daily_changes
            WHERE ABS(change_pct) >= 1.5
            ORDER BY trade_date DESC
            LIMIT 10
        """, (ticker,))
        
        significant_days = cur.fetchall()
        
        for day in significant_days:
            trade_date = day["trade_date"]
            change_pct = float(day["change_pct"])
            
            # Find correlated news articles within ±36 hours of this day
            cur.execute(f"""
                SELECT DISTINCT ON (a.title)
                    a.title,
                    a.source_name AS source,
                    a.link AS url,
                    a.published_ts,
                    COALESCE(s.sentiment_score, 0) AS sentiment,
                    s.direction,
                    s.magnitude
                FROM {settings.mimir_schema}.mimir_raw_articles a
                LEFT JOIN {settings.mimir_schema}.mimir_sentiment_impacts s 
                    ON a.id = s.article_id AND (s.ticker = %s OR s.asset_name ILIKE %s)
                WHERE a.published_ts BETWEEN %s - INTERVAL '36 hours' AND %s + INTERVAL '12 hours'
                    AND (s.ticker = %s OR s.asset_name ILIKE %s OR a.title ILIKE %s)
                ORDER BY a.title, ABS(COALESCE(s.sentiment_score, 0)) DESC
                LIMIT 3
            """, (ticker, f"%{ticker}%", trade_date, trade_date, ticker, f"%{ticker}%", f"%{ticker}%"))
            
            articles = cur.fetchall()
            
            movement = {
                "date": trade_date.strftime("%Y-%m-%d") if hasattr(trade_date, 'strftime') else str(trade_date),
                "open": round(float(day["day_open"]), 2),
                "close": round(float(day["day_close"]), 2),
                "high": round(float(day["day_high"]), 2),
                "low": round(float(day["day_low"]), 2),
                "change_pct": round(change_pct, 2),
                "direction": "bullish" if change_pct > 0 else "bearish",
                "volume": int(day["day_volume"]) if day["day_volume"] else 0,
                "articles": [{
                    "title": art["title"],
                    "source": art["source"] or "Unknown",
                    "url": art["url"] or "#",
                    "sentiment": round(float(art["sentiment"]), 3) if art["sentiment"] else 0,
                    "direction": art["direction"] or ("bullish" if float(art["sentiment"] or 0) > 0 else "bearish"),
                    "published": art["published_ts"].strftime("%Y-%m-%d %H:%M") if hasattr(art["published_ts"], 'strftime') else str(art["published_ts"])
                } for art in articles]
            }
            movements.append(movement)
        
        cur.close()
        conn.close()
    except Exception as e:
        print(f"[PRICE-MOVEMENTS] Error for {ticker}: {e}")
    
    return {"ticker": ticker, "movements": movements}

@router.get("/prices/earnings-history/{ticker}")
def get_earnings_history(ticker: str):
    """
    Return structured quarterly earnings history with EPS and revenue estimates vs actuals.
    """
    quarters = []
    try:
        session = _get_yf_session()
        ticker_obj = yf.Ticker(ticker, session=session)
        
        # Try to get earnings dates and history
        try:
            earnings_dates = ticker_obj.earnings_dates
            if earnings_dates is not None and not earnings_dates.empty:
                for idx, row in earnings_dates.head(8).iterrows():
                    date_str = idx.strftime("%Y-%m-%d") if hasattr(idx, 'strftime') else str(idx)
                    est_eps = float(row.get('EPS Estimate', 0)) if pd.notna(row.get('EPS Estimate')) else None
                    act_eps = float(row.get('Reported EPS', 0)) if pd.notna(row.get('Reported EPS')) else None
                    surprise_pct = float(row.get('Surprise(%)', 0)) if pd.notna(row.get('Surprise(%)')) else None
                    
                    quarters.append({
                        "date": date_str,
                        "estimated_eps": est_eps,
                        "actual_eps": act_eps,
                        "surprise_pct": surprise_pct,
                        "is_future": act_eps is None,
                        "beat": act_eps > est_eps if (act_eps is not None and est_eps is not None) else None
                    })
        except Exception as ed_err:
            print(f"[EARNINGS] earnings_dates error: {ed_err}")
        
        # Also try quarterly earnings for revenue data
        try:
            q_earnings = ticker_obj.quarterly_earnings
            if q_earnings is not None and not q_earnings.empty:
                for i, (idx, row) in enumerate(q_earnings.head(8).iterrows()):
                    revenue = float(row.get('Revenue', 0)) if pd.notna(row.get('Revenue')) else None
                    earnings = float(row.get('Earnings', 0)) if pd.notna(row.get('Earnings')) else None
                    if i < len(quarters):
                        quarters[i]["revenue"] = revenue
                        quarters[i]["earnings"] = earnings
                    else:
                        quarters.append({
                            "date": str(idx),
                            "revenue": revenue,
                            "earnings": earnings,
                            "estimated_eps": None,
                            "actual_eps": None,
                            "surprise_pct": None,
                            "is_future": False,
                            "beat": None
                        })
        except Exception as qe_err:
            print(f"[EARNINGS] quarterly_earnings error: {qe_err}")
            
    except Exception as e:
        print(f"[EARNINGS] Error for {ticker}: {e}")
    
    return {"ticker": ticker, "quarters": quarters}

from backend.app.analytics import financial_skills

@router.get("/fundamentals/{ticker}")
def get_ticker_fundamentals(ticker: str):
    """Retrieve full cached fundamental metrics and DCF intrinsic valuation status for an asset."""
    ticker_clean = ticker.strip().upper()
    fund = financial_skills.get_cached_asset_fundamentals(ticker_clean)
    if not fund:
        # Run local fallback fetch
        dcf = financial_skills.run_dcf_valuation(ticker_clean)
        comps = financial_skills.run_comps_analysis(ticker_clean)
        return {"ticker": ticker_clean, "fundamentals": None, "dcf_valuation": dcf, "comps": comps}
    return {"ticker": ticker_clean, "fundamentals": fund}

@router.get("/valuation/{ticker}")
def get_ticker_valuation(ticker: str):
    """Trigger or retrieve real-time DCF, Comps, and LBO evaluation metrics for individual ticker pages."""
    ticker_clean = ticker.strip().upper()
    dcf = financial_skills.run_dcf_valuation(ticker_clean)
    comps = financial_skills.run_comps_analysis(ticker_clean)
    lbo = financial_skills.run_lbo_analysis(ticker_clean)
    earnings = financial_skills.review_earnings(ticker_clean)
    return {
        "ticker": ticker_clean,
        "dcf": dcf,
        "comps": comps,
        "lbo": lbo,
        "earnings": earnings
    }


