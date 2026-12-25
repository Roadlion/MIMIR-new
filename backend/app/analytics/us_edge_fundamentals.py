# backend/app/analytics/us_edge_fundamentals.py
"""
MIMIR Qualitative Dependency & Financial Statement Analyzer
===========================================================
Provides:
1. Qualitative supply-chain / ecosystem dependency profiles between Leaders
   and Followers (relationship type, polarity, revenue exposure %, dependency
   score, and economic rationale) — enriched with MIMIR's PostgreSQL
   RelationshipGraph when available.
2. Live & cached Financial Statement analysis (Income Statement, Margins,
   Balance Sheet leverage, Free Cash Flow, Quarterly Revenue/Operating Income
   comparison, Financial Health Grade, and Leader-vs-Follower fundamental coupling).
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "outputs" / "us_edge_research"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
FUNDAMENTALS_CACHE_FILE = CACHE_DIR / "fundamentals_cache.json"
CACHE_TTL_HOURS = 24

# Curated institutional supply-chain & ecosystem dependency knowledge base
# (revenue_exposure_pct = estimated direct/indirect revenue coupling to leader or shared driver)
QUALITATIVE_DEPENDENCIES: Dict[Tuple[str, str], Dict[str, Any]] = {
    # AI & Semiconductors (NVDA)
    ("NVDA", "TSM"): {
        "relationship_type": "TIER-1 FOUNDRY SUPPLIER",
        "polarity": 1.0,
        "revenue_exposure_pct": 14.0,
        "dependency_score": 92,
        "rationale": "Sole advanced-node (4nm/3nm) & CoWoS packaging foundry for Nvidia's Hopper/Blackwell GPUs. AI wafer & packaging demand directly drives TSM's highest-margin growth segment.",
    },
    ("NVDA", "AVGO"): {
        "relationship_type": "AI NETWORKING & CO-ECOSYSTEM",
        "polarity": 1.0,
        "revenue_exposure_pct": 18.0,
        "dependency_score": 76,
        "rationale": "Supplies Ethernet switching/optical interconnects for AI clusters while also building custom ASICs (TPUs/XPUs). Shares the exact same hyperscaler AI CapEx cycle.",
    },
    ("NVDA", "AMD"): {
        "relationship_type": "DIRECT COMPETITOR",
        "polarity": -1.0,
        "revenue_exposure_pct": 25.0,
        "dependency_score": 78,
        "rationale": "Primary merchant GPU rival (MI300/MI325). Shares AI TAM tailwinds (+), but extreme Nvidia dominance or product leaps can squeeze AMD market share (-).",
    },
    ("NVDA", "MU"): {
        "relationship_type": "TIER-1 HBM MEMORY SUPPLIER",
        "polarity": 1.0,
        "revenue_exposure_pct": 22.0,
        "dependency_score": 88,
        "rationale": "Key supplier of HBM3E high-bandwidth memory stacks embedded directly onto Nvidia AI accelerators. Nvidia shipment volume directly sets HBM pricing & margin expansion.",
    },
    ("NVDA", "MRVL"): {
        "relationship_type": "AI OPTICAL & INTERCONNECT SUPPLIER",
        "polarity": 1.0,
        "revenue_exposure_pct": 20.0,
        "dependency_score": 80,
        "rationale": "Supplies optical DSPs and electro-optics required to link Nvidia GPU racks inside AI data centers; demand scales almost linearly with GPU cluster deployments.",
    },
    ("NVDA", "SMCI"): {
        "relationship_type": "AI SERVER INTEGRATOR",
        "polarity": 1.0,
        "revenue_exposure_pct": 55.0,
        "dependency_score": 90,
        "rationale": "Builds liquid-cooled rack-scale AI servers directly around Nvidia GPUs. Heavily dependent on Nvidia GPU allocation and product transition cadence.",
    },
    ("NVDA", "VRT"): {
        "relationship_type": "DATA CENTER POWER & COOLING",
        "polarity": 1.0,
        "revenue_exposure_pct": 32.0,
        "dependency_score": 86,
        "rationale": "Premier thermal management & power infrastructure partner for high-density Nvidia Blackwell racks (100kW+ per rack requires liquid cooling).",
    },
    ("NVDA", "ANET"): {
        "relationship_type": "AI CLUSTER NETWORKING",
        "polarity": 1.0,
        "revenue_exposure_pct": 25.0,
        "dependency_score": 74,
        "rationale": "High-speed 400G/800G Ethernet switches connecting AI GPU clusters at hyperscalers (Meta/MSFT). Benefits from backend AI networking buildouts.",
    },
    ("NVDA", "ASML"): {
        "relationship_type": "TIER-2 LITHOGRAPHY MONOPOLY",
        "polarity": 1.0,
        "revenue_exposure_pct": 12.0,
        "dependency_score": 72,
        "rationale": "2-hop upstream monopoly (NVDA -> TSM -> ASML). Sole supplier of EUV lithography machines needed by foundries to manufacture leading-edge AI chips.",
    },
    ("NVDA", "LRCX"): {
        "relationship_type": "TIER-2 WAFER FAB EQUIPMENT",
        "polarity": 1.0,
        "revenue_exposure_pct": 15.0,
        "dependency_score": 70,
        "rationale": "2-hop upstream etch/deposition equipment supplier to TSM, SK Hynix, and Micron for HBM stacking and advanced logic nodes.",
    },

    # Apple Supply Chain (AAPL)
    ("AAPL", "CRUS"): {
        "relationship_type": "TIER-1 AUDIO/HAPTIC SUPPLIER",
        "polarity": 1.0,
        "revenue_exposure_pct": 82.0,
        "dependency_score": 96,
        "rationale": "Extreme customer concentration (~80%+ of total revenue from Apple iPhone/iPad/Mac audio codecs and haptic drivers). iPhone build revisions directly dictate revenue.",
    },
    ("AAPL", "SWKS"): {
        "relationship_type": "TIER-1 RF FRONT-END SUPPLIER",
        "polarity": 1.0,
        "revenue_exposure_pct": 66.0,
        "dependency_score": 91,
        "rationale": "Generates roughly two-thirds of total revenue supplying RF power amplifiers and filters into iPhones. Highly sensitive to Apple unit volumes and socket wins.",
    },
    ("AAPL", "QRVO"): {
        "relationship_type": "TIER-1 RF MODULE SUPPLIER",
        "polarity": 1.0,
        "revenue_exposure_pct": 46.0,
        "dependency_score": 85,
        "rationale": "Nearly half of revenue comes from Apple RF modules. Suffers sharp operating leverage swings when iPhone build forecasts rise or fall.",
    },
    ("AAPL", "QCOM"): {
        "relationship_type": "TIER-1 MODEM SUPPLIER",
        "polarity": 1.0,
        "revenue_exposure_pct": 21.0,
        "dependency_score": 68,
        "rationale": "Supplies 5G baseband modems for iPhones (~20% revenue), though facing long-term insourcing risk as Apple ramps its own internal modem.",
    },
    ("AAPL", "AVGO"): {
        "relationship_type": "TIER-1 WIRELESS/RF SUPPLIER",
        "polarity": 1.0,
        "revenue_exposure_pct": 20.0,
        "dependency_score": 72,
        "rationale": "Multi-billion dollar Wi-Fi/Bluetooth combo and FBAR filter supplier to Apple (~20% of revenue), cushioned by growing AI networking business.",
    },
    ("AAPL", "TSM"): {
        "relationship_type": "TIER-1 SILICON FOUNDRY",
        "polarity": 1.0,
        "revenue_exposure_pct": 24.0,
        "dependency_score": 84,
        "rationale": "Apple is TSM's #1 historical customer (~24% of revenue), anchoring initial leading-edge 3nm/2nm node ramps for A-series and M-series chips.",
    },

    # Cloud & AI Power (MSFT)
    ("MSFT", "ORCL"): {
        "relationship_type": "CLOUD & ENTERPRISE PEER",
        "polarity": 1.0,
        "revenue_exposure_pct": 15.0,
        "dependency_score": 62,
        "rationale": "Partner (Oracle Database@Azure) and co-beneficiary of enterprise cloud/AI infrastructure demand. Azure CapEx acceleration validates OCI growth.",
    },
    ("MSFT", "SNOW"): {
        "relationship_type": "CLOUD DATA ECOSYSTEM",
        "polarity": 1.0,
        "revenue_exposure_pct": 22.0,
        "dependency_score": 66,
        "rationale": "Runs heavily on Azure/AWS; enterprise cloud consumption trends reported by Microsoft Azure serve as a direct leading barometer for Snowflake usage.",
    },
    ("MSFT", "NET"): {
        "relationship_type": "CLOUD EDGE & SECURITY",
        "polarity": 1.0,
        "revenue_exposure_pct": 14.0,
        "dependency_score": 58,
        "rationale": "Enterprise cloud traffic, Zero Trust, and AI inference at the edge move with hyperscaler IT budget expansion led by Microsoft.",
    },
    ("MSFT", "VST"): {
        "relationship_type": "AI DATA CENTER POWER SUPPLIER",
        "polarity": 1.0,
        "revenue_exposure_pct": 30.0,
        "dependency_score": 82,
        "rationale": "Independent nuclear & gas power generator directly leveraged to hyperscaler AI data center baseload electricity demand and PPA contracts.",
    },
    ("MSFT", "CEG"): {
        "relationship_type": "NUCLEAR POWER PARTNER",
        "polarity": 1.0,
        "revenue_exposure_pct": 35.0,
        "dependency_score": 88,
        "rationale": "Signed landmark 20-year nuclear power purchase agreement (Three Mile Island restart) directly with Microsoft to power AI data centers.",
    },
    ("MSFT", "VRT"): {
        "relationship_type": "DATA CENTER INFRASTRUCTURE",
        "polarity": 1.0,
        "revenue_exposure_pct": 28.0,
        "dependency_score": 80,
        "rationale": "Microsoft's $80B+ annual cloud/AI CapEx directly flows into Vertiv's cooling, UPS, and electrical switchgear order backlog.",
    },

    # US Banking Bellwether (JPM)
    ("JPM", "BAC"): {
        "relationship_type": "MONEY-CENTER BANK PEER",
        "polarity": 1.0,
        "revenue_exposure_pct": 70.0,
        "dependency_score": 85,
        "rationale": "Shares identical macro drivers (Net Interest Income, yield curve, credit loss provisions, consumer card delinquency). JPM earnings set the tone for BAC.",
    },
    ("JPM", "WFC"): {
        "relationship_type": "US RETAIL/COMMERCIAL BANK PEER",
        "polarity": 1.0,
        "revenue_exposure_pct": 65.0,
        "dependency_score": 80,
        "rationale": "Heavy US deposit & commercial lending overlap; reacts directly to JPM's commentary on US loan growth, deposit betas, and Fed rate trajectory.",
    },
    ("JPM", "GS"): {
        "relationship_type": "INVESTMENT BANKING PEER",
        "polarity": 1.0,
        "revenue_exposure_pct": 60.0,
        "dependency_score": 78,
        "rationale": "JPM's Corporate & Investment Bank (M&A advisory, ECM/DCM, FICC/Equities trading) is a direct read-through for Goldman Sachs' core revenue engine.",
    },
    ("JPM", "C"): {
        "relationship_type": "GLOBAL MONEY-CENTER PEER",
        "polarity": 1.0,
        "revenue_exposure_pct": 60.0,
        "dependency_score": 76,
        "rationale": "Global treasury services, trading desks, and US credit card portfolios move in tandem with JPM's institutional and consumer credit trends.",
    },
    ("JPM", "MS"): {
        "relationship_type": "IB & WEALTH MANAGEMENT PEER",
        "polarity": 1.0,
        "revenue_exposure_pct": 58.0,
        "dependency_score": 76,
        "rationale": "Capital markets activity and wealth management asset flows closely mirror JPM's institutional and private bank commentary.",
    },

    # Energy & Oilfield Services (XOM)
    ("XOM", "CVX"): {
        "relationship_type": "INTEGRATED SUPERMAJOR PEER",
        "polarity": 1.0,
        "revenue_exposure_pct": 75.0,
        "dependency_score": 88,
        "rationale": "Twin US integrated oil & gas supermajor sharing Permian Basin, LNG, and refining margin cycles with ExxonMobil.",
    },
    ("XOM", "SLB"): {
        "relationship_type": "TIER-1 OILFIELD SERVICES SUPPLIER",
        "polarity": 1.0,
        "revenue_exposure_pct": 30.0,
        "dependency_score": 84,
        "rationale": "Primary offshore/deepwater (Guyana) and international drilling services contractor for ExxonMobil. XOM upstream CapEx directly feeds SLB backlog.",
    },
    ("XOM", "HAL"): {
        "relationship_type": "NORTH AMERICA SHALE CONTRACTOR",
        "polarity": 1.0,
        "revenue_exposure_pct": 28.0,
        "dependency_score": 82,
        "rationale": "Leading pressure pumping & completion services provider in the Permian Basin where ExxonMobil (post-Pioneer) is the dominant producer.",
    },
    ("XOM", "OXY"): {
        "relationship_type": "PERMIAN UPSTREAM PEER",
        "polarity": 1.0,
        "revenue_exposure_pct": 65.0,
        "dependency_score": 80,
        "rationale": "Higher-beta Permian Basin E&P and carbon-capture peer; amplifies crude oil and Permian production sentiment led by XOM.",
    },
    ("XOM", "COP"): {
        "relationship_type": "PURE-PLAY UPSTREAM E&P PEER",
        "polarity": 1.0,
        "revenue_exposure_pct": 68.0,
        "dependency_score": 82,
        "rationale": "Large-cap upstream oil & gas producer closely coupled to global crude benchmarks and XOM's upstream production outlook.",
    },

    # US Retail Bellwether (WMT)
    ("WMT", "COST"): {
        "relationship_type": "WAREHOUSE & CONSUMER STAPLES PEER",
        "polarity": 1.0,
        "revenue_exposure_pct": 60.0,
        "dependency_score": 78,
        "rationale": "Bellwether read-through on US household grocery inflation, trade-down behavior, and discretionary traffic.",
    },
    ("WMT", "TGT"): {
        "relationship_type": "DIRECT BIG-BOX COMPETITOR",
        "polarity": 1.0,
        "revenue_exposure_pct": 55.0,
        "dependency_score": 75,
        "rationale": "Shares US mass-merchandise consumer demand, though Walmart's grocery scale often takes share from Target during inflationary squeezes.",
    },
    ("WMT", "HD"): {
        "relationship_type": "US CONSUMER SPENDING PEER",
        "polarity": 1.0,
        "revenue_exposure_pct": 40.0,
        "dependency_score": 64,
        "rationale": "Captures broader US household wallet health and big-ticket discretionary spending trends signaled by Walmart's consumer commentary.",
    },
    ("WMT", "LOW"): {
        "relationship_type": "HOME IMPROVEMENT CONSUMER PEER",
        "polarity": 1.0,
        "revenue_exposure_pct": 40.0,
        "dependency_score": 64,
        "rationale": "DIY consumer demand moves with US middle-income retail resilience and wage/inflation trends reported by Walmart.",
    },
}


def get_pair_dependency(leader: str, follower: str) -> Dict[str, Any]:
    """
    Returns qualitative dependency metadata for (leader, follower).
    Checks curated institutional metadata first, and enriches from MIMIR's
    PostgreSQL RelationshipGraph if available.
    """
    key = (leader.upper(), follower.upper())
    base = QUALITATIVE_DEPENDENCIES.get(key, {
        "relationship_type": "ECOSYSTEM PEER",
        "polarity": 1.0,
        "revenue_exposure_pct": 15.0,
        "dependency_score": 55,
        "rationale": f"{follower.upper()} operates within {leader.upper()}'s broader industry value chain and shares sector demand drivers.",
    }).copy()
    base["source"] = "curated_institutional"

    # Optional enrichment from MIMIR's in-memory RelationshipGraph (non-blocking:
    # only reads already-loaded edges so offline runs never hang on DB timeouts)
    try:
        from ..sentiment import relationship_graph as rg_mod
        inst = getattr(rg_mod, "_graph_instance", None)
        if inst is not None and getattr(inst, "_edges", None):
            edges = inst._edges.get(leader.upper(), [])
            for e in edges:
                if e.target_key.upper() == follower.upper():
                    if e.economic_rationale:
                        base["rationale"] = e.economic_rationale
                    if e.revenue_exposure_pct and e.revenue_exposure_pct > 0:
                        base["revenue_exposure_pct"] = round(float(e.revenue_exposure_pct), 1)
                    if e.relationship_type:
                        base["relationship_type"] = str(e.relationship_type)
                    base["polarity"] = float(e.polarity)
                    base["source"] = "mimir_relationship_graph"
                    break
    except Exception:
        pass

    return base


def _safe_num(v: Any, default: Optional[float] = None) -> Optional[float]:
    if v is None:
        return default
    try:
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except Exception:
        return default


def _load_fundamentals_cache() -> Dict[str, Any]:
    if FUNDAMENTALS_CACHE_FILE.exists():
        try:
            with open(FUNDAMENTALS_CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_fundamentals_cache(cache: Dict[str, Any]) -> None:
    try:
        with open(FUNDAMENTALS_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2)
    except Exception:
        pass


def _score_financial_health(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """
    Computes a transparent 0-100 Financial Health Score & Letter Grade (A-D)
    from growth, margins, return on equity, cash flow, and leverage.
    """
    score = 50.0
    notes: List[str] = []

    rev_g = metrics.get("revenue_growth_pct")
    if rev_g is not None:
        if rev_g >= 20:
            score += 15
            notes.append(f"Strong top-line growth ({rev_g:+.1f}% YoY)")
        elif rev_g >= 5:
            score += 8
            notes.append(f"Healthy revenue growth ({rev_g:+.1f}% YoY)")
        elif rev_g < -5:
            score -= 14
            notes.append(f"Contracting revenue ({rev_g:+.1f}% YoY)")

    op_m = metrics.get("operating_margin_pct")
    if op_m is not None:
        if op_m >= 25:
            score += 14
            notes.append(f"High operating margin ({op_m:.1f}%)")
        elif op_m >= 12:
            score += 7
        elif op_m < 5:
            score -= 12
            notes.append(f"Thin/negative operating margin ({op_m:.1f}%)")

    roe = metrics.get("roe_pct")
    if roe is not None:
        if roe >= 20:
            score += 10
        elif roe >= 10:
            score += 5
        elif roe < 0:
            score -= 10

    fcf_m = metrics.get("fcf_margin_pct")
    if fcf_m is not None:
        if fcf_m >= 15:
            score += 10
            notes.append(f"Strong cash generation (FCF margin {fcf_m:.1f}%)")
        elif fcf_m > 0:
            score += 4
        else:
            score -= 10
            notes.append(f"Negative Free Cash Flow ({fcf_m:.1f}% margin)")

    dte = metrics.get("debt_to_equity")
    if dte is not None:
        if dte > 200:
            score -= 10
            notes.append(f"Elevated leverage (D/E {dte:.0f}%)")
        elif dte < 60:
            score += 5

    score = max(5.0, min(98.0, score))
    if score >= 80:
        grade, color = "A", "emerald"
    elif score >= 65:
        grade, color = "B", "cyan"
    elif score >= 48:
        grade, color = "C", "amber"
    else:
        grade, color = "D", "rose"

    return {
        "score": round(score, 1),
        "grade": grade,
        "color": color,
        "highlights": notes[:3],
    }


def fetch_ticker_financials(ticker: str, force_refresh: bool = False) -> Dict[str, Any]:
    """
    Fetches & caches key financial statement metrics and last 5 quarters of
    Revenue, Operating Income, Net Income, and Operating Margin via yfinance.
    """
    import yfinance as yf

    tk = ticker.upper().strip()
    cache = _load_fundamentals_cache()
    cached = cache.get(tk)
    if cached and not force_refresh:
        try:
            fetched_at = datetime.fromisoformat(cached.get("fetched_at", "2000-01-01"))
            if datetime.now() - fetched_at < timedelta(hours=CACHE_TTL_HOURS):
                return cached
        except Exception:
            pass

    t = yf.Ticker(tk)
    info = {}
    try:
        info = t.info or {}
    except Exception:
        info = {}

    rev_ttm = _safe_num(info.get("totalRevenue"))
    fcf = _safe_num(info.get("freeCashflow"))
    fcf_margin_pct = round((fcf / rev_ttm) * 100.0, 1) if (fcf is not None and rev_ttm and rev_ttm > 0) else None

    rev_g = _safe_num(info.get("revenueGrowth"))
    earn_g = _safe_num(info.get("earningsGrowth"))
    gross_m = _safe_num(info.get("grossMargins"))
    op_m = _safe_num(info.get("operatingMargins"))
    net_m = _safe_num(info.get("profitMargins"))
    roe = _safe_num(info.get("returnOnEquity"))

    metrics = {
        "ticker": tk,
        "name": info.get("shortName") or info.get("longName") or tk,
        "sector": info.get("sector") or "N/A",
        "industry": info.get("industry") or "N/A",
        "market_cap_b": round(_safe_num(info.get("marketCap"), 0.0) / 1e9, 2),
        "revenue_ttm_b": round(rev_ttm / 1e9, 2) if rev_ttm else None,
        "revenue_growth_pct": round(rev_g * 100.0, 1) if rev_g is not None else None,
        "earnings_growth_pct": round(earn_g * 100.0, 1) if earn_g is not None else None,
        "gross_margin_pct": round(gross_m * 100.0, 1) if gross_m is not None else None,
        "operating_margin_pct": round(op_m * 100.0, 1) if op_m is not None else None,
        "net_margin_pct": round(net_m * 100.0, 1) if net_m is not None else None,
        "roe_pct": round(roe * 100.0, 1) if roe is not None else None,
        "debt_to_equity": round(_safe_num(info.get("debtToEquity")), 1) if _safe_num(info.get("debtToEquity")) is not None else None,
        "fcf_b": round(fcf / 1e9, 2) if fcf is not None else None,
        "fcf_margin_pct": fcf_margin_pct,
        "forward_pe": round(_safe_num(info.get("forwardPE")), 1) if _safe_num(info.get("forwardPE")) is not None else None,
    }

    # Parse Quarterly Income Statement (oldest -> newest, up to 5 quarters)
    quarters: List[Dict[str, Any]] = []
    try:
        q_inc = t.quarterly_income_stmt
        if q_inc is not None and not q_inc.empty:
            cols = sorted(list(q_inc.columns))[-5:]
            for col in cols:
                def _pick(names: List[str]) -> Optional[float]:
                    for nm in names:
                        if nm in q_inc.index:
                            val = _safe_num(q_inc.loc[nm, col])
                            if val is not None:
                                return val
                    return None

                q_rev = _pick(["Total Revenue", "Operating Revenue"])
                q_op = _pick(["Operating Income", "EBIT"])
                q_net = _pick(["Net Income", "Net Income Common Stockholders"])
                q_op_m = round((q_op / q_rev) * 100.0, 1) if (q_op is not None and q_rev and q_rev != 0) else None
                quarters.append({
                    "quarter": pd.Timestamp(col).strftime("%Y-%m"),
                    "revenue_b": round(q_rev / 1e9, 3) if q_rev is not None else None,
                    "operating_income_b": round(q_op / 1e9, 3) if q_op is not None else None,
                    "net_income_b": round(q_net / 1e9, 3) if q_net is not None else None,
                    "operating_margin_pct": q_op_m,
                })
    except Exception:
        quarters = []

    # Compute QoQ revenue growth series
    for idx in range(len(quarters)):
        if idx > 0 and quarters[idx]["revenue_b"] and quarters[idx - 1]["revenue_b"]:
            prev_r = quarters[idx - 1]["revenue_b"]
            quarters[idx]["qoq_rev_growth_pct"] = round(((quarters[idx]["revenue_b"] / prev_r) - 1.0) * 100.0, 1)
        else:
            quarters[idx]["qoq_rev_growth_pct"] = None

    health = _score_financial_health(metrics)
    payload = {
        "fetched_at": datetime.now().isoformat(),
        "metrics": metrics,
        "health": health,
        "quarters": quarters,
    }

    cache[tk] = payload
    _save_fundamentals_cache(cache)
    return payload


def analyze_pair_fundamentals(leader: str, follower: str) -> Dict[str, Any]:
    """
    Combines qualitative supply-chain dependency + side-by-side financial
    statements for (leader, follower) and generates a fundamental verdict.
    """
    dep = get_pair_dependency(leader, follower)
    l_fin = fetch_ticker_financials(leader)
    f_fin = fetch_ticker_financials(follower)

    # Compare recent quarterly revenue trends (QoQ alignment)
    l_q = [q["qoq_rev_growth_pct"] for q in l_fin["quarters"] if q.get("qoq_rev_growth_pct") is not None]
    f_q = [q["qoq_rev_growth_pct"] for q in f_fin["quarters"] if q.get("qoq_rev_growth_pct") is not None]
    rev_corr: Optional[float] = None
    min_len = min(len(l_q), len(f_q))
    if min_len >= 3:
        a = np.array(l_q[-min_len:], dtype=float)
        b = np.array(f_q[-min_len:], dtype=float)
        if np.std(a) > 1e-9 and np.std(b) > 1e-9:
            rev_corr = round(float(np.corrcoef(a, b)[0, 1]), 2)

    l_g = l_fin["metrics"].get("revenue_growth_pct")
    f_g = f_fin["metrics"].get("revenue_growth_pct")
    f_health = f_fin["health"]["score"]
    dep_score = dep["dependency_score"]

    if dep["polarity"] < 0:
        verdict = {
            "label": "RIVAL / MIXED POLARITY",
            "color": "amber",
            "summary": f"{follower.upper()} competes directly with {leader.upper()}. A strong {leader.upper()} rally can signal sector demand OR market-share pressure on {follower.upper()} — verify margin trends before trading.",
        }
    elif dep_score >= 75 and f_health >= 65 and (f_g is None or f_g >= 0):
        verdict = {
            "label": "HIGH-CONVICTION FUNDAMENTAL COUPLING",
            "color": "emerald",
            "summary": f"Strong structural dependency ({dep['revenue_exposure_pct']:.0f}% est. exposure, score {dep_score}/100) backed by solid {follower.upper()} fundamentals (Grade {f_fin['health']['grade']}, {f_g if f_g is not None else 'N/A'}% YoY rev growth). Ideal candidate when {follower.upper()} lags a {leader.upper()} surge.",
        }
    elif f_health < 50 or (f_g is not None and f_g < -5):
        verdict = {
            "label": "FUNDAMENTAL DIVERGENCE / VALUE TRAP RISK",
            "color": "rose",
            "summary": f"Even though {follower.upper()} links to {leader.upper()} ({dep['revenue_exposure_pct']:.0f}% exposure), {follower.upper()}'s financial statements show weakness (Grade {f_fin['health']['grade']}, YoY rev {f_g if f_g is not None else 'N/A'}%). Lagging price may reflect company-specific deterioration rather than a catch-up edge.",
        }
    else:
        verdict = {
            "label": "MODERATE ECOSYSTEM LINK",
            "color": "cyan",
            "summary": f"{follower.upper()} has moderate structural linkage ({dep['revenue_exposure_pct']:.0f}% est. exposure) and Grade {f_fin['health']['grade']} financials. Best traded when confirmed by catalyst news or relative volume.",
        }

    return {
        "leader": leader.upper(),
        "follower": follower.upper(),
        "dependency": dep,
        "leader_financials": l_fin,
        "follower_financials": f_fin,
        "quarterly_rev_growth_corr": rev_corr,
        "fundamental_verdict": verdict,
    }
