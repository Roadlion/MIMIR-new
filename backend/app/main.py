# backend/app/main.py
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, RedirectResponse, FileResponse
from fastapi.templating import Jinja2Templates
import os

from .routers import (
    articles, sentiment, prices, refresh, taxonomy, niche, 
    portfolio, backtest, trade_alerts, research, casino, 
    paper_trading, voice, earnings, auth_router, sitrep, system,
    mt5_trading,
    copilot,
    ultimatrix,
    polymarket,
    sensors,
    edge_lab
)
from .config import get_settings
from .auth import get_optional_current_user

settings = get_settings()

app = FastAPI(
    title="MIMIR",
    version="1.0.0",
    description="Market Intelligence & Macroeconomic Indicator Reactor"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    from .pipeline.background_worker import start_background_worker
    from .utils.logo_downloader import preseed_portfolio_logos
    from .services.process_manager import record_pid, apply_low_process_priority
    from .services.db_integrity import ensure_database_integrity
    import threading
    record_pid("server", os.getpid())
    apply_low_process_priority()
    # Defer DB integrity preflight check by 30s so it doesn't compete with initial page load
    t_db_check = threading.Timer(30.0, ensure_database_integrity)
    t_db_check.daemon = True
    t_db_check.start()
    try:
        from .analytics.ultimatrix.schema import ensure_ultimatrix_schema
        threading.Thread(target=ensure_ultimatrix_schema, daemon=True).start()
    except Exception:
        pass
    start_background_worker()
    threading.Thread(target=preseed_portfolio_logos, daemon=True).start()
    if (getattr(settings, "discord_bot_token", "") or "").strip():
        try:
            from .services.discord_bot import start_discord_bot
            start_discord_bot()
        except ImportError as exc:
            print(f"[DISCORD_BOT] discord.py is not installed ({exc}); skipping Discord bot startup.")

@app.on_event("shutdown")
async def shutdown_event():
    from .services.process_manager import stop_all_processes
    from .services.db_integrity import sync_database_buffers
    if (getattr(settings, "discord_bot_token", "") or "").strip():
        try:
            from .services.discord_bot import stop_discord_bot
            await stop_discord_bot()
        except ImportError:
            pass
    try:
        sync_database_buffers()
    except Exception:
        pass
    stop_all_processes(skip_current=True)

# --- API Routes ---
app.include_router(auth_router.router, prefix="/api/v1", tags=["auth"])
app.include_router(articles.router, prefix="/api/v1", tags=["articles"])
app.include_router(sentiment.router, prefix="/api/v1", tags=["sentiment"])
app.include_router(prices.router, prefix="/api/v1", tags=["prices"])
app.include_router(refresh.router, prefix="/api/v1", tags=["refresh"])
app.include_router(taxonomy.router, prefix="/api/v1", tags=["taxonomy"])
app.include_router(niche.router, prefix="/api/v1", tags=["niche"])
app.include_router(portfolio.router, prefix="/api/v1", tags=["portfolio"])
app.include_router(trade_alerts.router, prefix="/api/v1", tags=["alerts"])
app.include_router(paper_trading.router, prefix="/api/v1/paper-trading", tags=["paper-trading"])
app.include_router(research.router, prefix="/api/v1/research", tags=["research"])
app.include_router(backtest.router)
app.include_router(casino.router, prefix="/api/v1/casino", tags=["casino"])
app.include_router(voice.router)
app.include_router(earnings.router)
app.include_router(sitrep.router, prefix="/api/v1/sitrep", tags=["sitrep"])
app.include_router(system.router, prefix="/api/v1", tags=["system"])
app.include_router(mt5_trading.router)
app.include_router(copilot.router, prefix="/api/v1", tags=["copilot"])
app.include_router(ultimatrix.router)
app.include_router(polymarket.router, prefix="/api/v1/polymarket", tags=["polymarket"])
app.include_router(sensors.router, prefix="/api/v1/sensors", tags=["sensors"])
app.include_router(edge_lab.router)

# --- Static files (for CSS, JS, images) ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATIC_DIR = os.path.join(BASE_DIR, "frontend", "static")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# --- Templates ---
TEMPLATES_DIR = os.path.join(BASE_DIR, "frontend", "templates")
templates = Jinja2Templates(directory=TEMPLATES_DIR)

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return FileResponse(os.path.join(STATIC_DIR, "img", "mimir_logo.png"))

# --- Authentication & Web Pages ---
@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    return templates.TemplateResponse(request, "login.html")

@app.get("/admin", response_class=HTMLResponse)
async def admin_page(request: Request):
    return templates.TemplateResponse(request, "admin.html")

# --- HTML Pages (served from templates) ---
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")

@app.get("/articles", response_class=HTMLResponse)
async def articles_page(request: Request):
    return templates.TemplateResponse(request, "articles.html")

@app.get("/social")
async def social_page(request: Request):
    return RedirectResponse(url="/articles")

@app.get("/asset/{ticker}", response_class=HTMLResponse)
async def finance_page(request: Request, ticker: str):
    return templates.TemplateResponse(request, "finance.html", {"ticker": ticker.upper()})

@app.get("/watchlist", response_class=HTMLResponse)
async def watchlist_page(request: Request):
    return templates.TemplateResponse(request, "watchlist.html")

@app.get("/portfolio", response_class=HTMLResponse)
async def portfolio_page(request: Request):
    return templates.TemplateResponse(request, "portfolio.html")

@app.get("/alerts", response_class=HTMLResponse)
async def alerts_page(request: Request):
    return templates.TemplateResponse(request, "alerts.html")

@app.get("/taxonomy", response_class=HTMLResponse)
async def taxonomy_page(request: Request):
    return templates.TemplateResponse(request, "taxonomy.html")

@app.get("/polymarket", response_class=HTMLResponse)
async def polymarket_page(request: Request):
    return templates.TemplateResponse(request, "polymarket.html")

@app.get("/relationships", response_class=HTMLResponse)
async def relationships_page(request: Request):
    return templates.TemplateResponse(request, "relationships.html")

@app.get("/stat-arb", response_class=HTMLResponse)
@app.get("/guerilla", response_class=HTMLResponse)
async def stat_arb_page(request: Request):
    return templates.TemplateResponse(request, "guerilla.html")

@app.get("/map", response_class=HTMLResponse)
async def map_page(request: Request):
    return templates.TemplateResponse(request, "map.html")

@app.get("/backtest", response_class=HTMLResponse)
async def backtest_page(request: Request):
    return templates.TemplateResponse(request, "backtest.html")

@app.get("/edge-lab", response_class=HTMLResponse)
async def edge_lab_page(request: Request):
    return templates.TemplateResponse(request, "edge_lab.html")

@app.get("/alphas", response_class=HTMLResponse)
async def alphas_page(request: Request):
    return templates.TemplateResponse(request, "alphas.html")

@app.get("/oracle", response_class=HTMLResponse)
async def oracle_page(request: Request):
    return templates.TemplateResponse(request, "research_chat.html")

@app.get("/casino", response_class=HTMLResponse)
async def casino_page(request: Request):
    return templates.TemplateResponse(request, "casino.html")

@app.get("/live-trader", response_class=HTMLResponse)
async def live_trader_page(request: Request):
    return templates.TemplateResponse(request, "live_trader.html")

@app.get("/throttle", response_class=HTMLResponse)
async def throttle_page(request: Request):
    return templates.TemplateResponse(request, "throttle.html")

@app.get("/health")
async def health():
    return {"status": "MIMIR is awake", "mode": settings.mode}

@app.get("/ping")
async def ping():
    return {"ping": "pong"}