# backend/app/analytics/portfolio_optimizer.py
"""
MIMIR Book 2 — Company Assets Fundamental Analysis & Portfolio Optimizer
========================================================================
Provides institutional-grade portfolio construction and financial-statement
analysis for corporate equities (Book 2), separating long-term fundamental
investing from Book 1's active high-volatility trading.

Data Sources:
  1. Historical Daily Returns (1Y OHLCV) : Yahoo Finance (`yfinance`)
  2. Financial Statements (Income, Balance Sheet, Cash Flow) : Yahoo Finance (`yfinance`)
  3. Cached Fundamental Metrics & DCF Valuation : PostgreSQL (`mimir_asset_fundamentals`) + `financial_skills.py`
  4. News Sentiment Scores : DeepSeek LLM Sentiment Cache (`live_deepseek_sentiment_cache.json`) / PostgreSQL

Optimization Methods (scipy SLSQP + Ledoit-Wolf shrinkage covariance):
  - `fundamental_tilted_rp` : Risk Parity tilted by Fundamental Quality Score (0-100) & News Sentiment
  - `risk_parity`           : Equal Risk Contribution (ERC) across all eligible holdings
  - `max_sharpe`            : Constrained Mean-Variance Max Sharpe (with shrunk expected returns)
  - `min_variance`          : Global Minimum Variance (defensive capital preservation)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from backend.app.analytics.financial_skills import evaluate_fundamental_quality

_SHEETS_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_PRICES_CACHE: Dict[str, Tuple[float, pd.DataFrame]] = {}

DEFAULT_BOOK2_EQUITIES = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META",
    "JPM", "LLY", "PG", "COST", "WMT", "UNH",
]

DATA_SOURCES_SUMMARY = {
    "book_1_high_vol_trading": {
        "market_data": "MetaTrader 5 live broker OHLCV & tick_volume (M30/H1/H4/D1)",
        "execution": "MetaTrader 5 local terminal API (volatility-targeted lot/share sizing)",
        "engines": [
            "VolumeExhaustionReversalStrategy (H1 climax volume + tall candle + pin-bar/2-bar + OU Calibrator)",
            "OUMeanReversionStrategy (Ornstein-Uhlenbeck Z-score + half-life + multi-horizon regime)",
            "RSITrendNewsStrategy (RSI + EMA200 + cascade guard)",
        ],
    },
    "book_2_company_assets": {
        "price_history": "Yahoo Finance (yfinance) 1Y daily adjusted close prices for covariance & volatility",
        "financial_statements": "Yahoo Finance (yfinance) multi-year Income Statement, Balance Sheet & Cash Flow Statement",
        "fundamentals_cache": "PostgreSQL mimir_asset_fundamentals + in-memory TTL cache (yfinance fallback if DB offline)",
        "sentiment_and_news": "DeepSeek LLM news sentiment analyzer (DB + live_deepseek_sentiment_cache.json)",
        "sector_rotation": "SPDR Sector ETF relative-strength tracker (XLK, XLV, XLP, XLU, XLF, XLE, XLI, XLY)",
        "engines": [
            "Financial-Sheet & Cash-Flow Fundamental Quality Scorer (0-100, Grades A-D)",
            "Ledoit-Wolf Shrinkage Covariance Portfolio Optimizer (Fundamental-Tilted Risk Parity, ERC, Max-Sharpe, Min-Var)",
            "War Rig 3-Cylinder Convergence (D1) & News Sentiment Momentum (D1)",
        ],
    },
}


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _pick_row_series(df: Optional[pd.DataFrame], candidates: List[str]) -> Optional[pd.Series]:
    if df is None or df.empty:
        return None
    for name in candidates:
        if name in df.index:
            return df.loc[name]
    lower_map = {str(idx).strip().lower(): idx for idx in df.index}
    for name in candidates:
        k = name.strip().lower()
        if k in lower_map:
            return df.loc[lower_map[k]]
    return None


def _load_cached_news_sentiment_map() -> Dict[str, float]:
    """Read local DeepSeek sentiment cache safely (non-blocking, works even when DB is offline)."""
    cache_path = Path(__file__).resolve().parent.parent / "data" / "live_deepseek_sentiment_cache.json"
    if not cache_path.exists():
        return {}
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}
        out: Dict[str, float] = {}
        for k, v in raw.items():
            sym = str(k).strip().upper()
            if isinstance(v, dict):
                sc = _safe_float(v.get("score") if "score" in v else v.get("news_score"))
                if sc is not None:
                    out[sym] = float(np.clip(sc, -1.0, 1.0))
            elif isinstance(v, (int, float)):
                out[sym] = float(np.clip(float(v), -1.0, 1.0))
        return out
    except Exception:
        return {}


def analyze_financial_sheets(ticker: str, cache_ttl: float = 3600.0) -> Dict[str, Any]:
    """
    Pulls multi-year Income Statement, Cash Flow Statement, and Balance Sheet via `yfinance`
    and combines them with MIMIR's 0-100 Fundamental Quality Scorer (`financial_skills.py`).
    """
    clean = str(ticker or "").strip().upper().replace(".US", "").replace("#", "")
    cached = _SHEETS_CACHE.get(clean)
    if cached and (time.monotonic() - cached[0]) < cache_ttl:
        return dict(cached[1])

    quality = evaluate_fundamental_quality(clean)
    if quality.get("is_etf"):
        res = {
            "ticker": clean,
            "is_etf": True,
            "quality": quality,
            "latest_metrics": {},
            "annual_history": [],
            "data_source": "Yahoo Finance (yfinance) + MIMIR Fundamental Quality Engine",
        }
        _SHEETS_CACHE[clean] = (time.monotonic(), res)
        return res

    annual_history: List[Dict[str, Any]] = []
    latest_metrics: Dict[str, Any] = {}

    try:
        import yfinance as yf
        yt = yf.Ticker(clean)
        inc = yt.income_stmt
        cf = yt.cashflow
        bs = yt.balance_sheet

        rev_s = _pick_row_series(inc, ["Total Revenue", "Operating Revenue"])
        opinc_s = _pick_row_series(inc, ["Operating Income", "Total Operating Income As Reported"])
        ni_s = _pick_row_series(inc, ["Net Income", "Net Income Common Stockholders"])
        ebitda_s = _pick_row_series(inc, ["EBITDA", "Normalized EBITDA"])

        ocf_s = _pick_row_series(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
        capex_s = _pick_row_series(cf, ["Capital Expenditure", "Purchase Of PPE"])
        fcf_s = _pick_row_series(cf, ["Free Cash Flow"])

        cash_s = _pick_row_series(bs, ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"])
        debt_s = _pick_row_series(bs, ["Total Debt", "Long Term Debt"])
        eq_s = _pick_row_series(bs, ["Stockholders Equity", "Total Equity Gross Minority Interest"])
        ca_s = _pick_row_series(bs, ["Current Assets"])
        cl_s = _pick_row_series(bs, ["Current Liabilities"])

        # Collect common fiscal years (newest first, up to 4 years)
        cols: List[Any] = []
        for frame in (inc, cf, bs):
            if frame is not None and not frame.empty:
                cols = list(frame.columns)[:4]
                break

        for col in cols:
            yr_label = str(col.year) if hasattr(col, "year") else str(col)[:10]
            rev = _safe_float(rev_s.get(col)) if rev_s is not None else None
            opinc = _safe_float(opinc_s.get(col)) if opinc_s is not None else None
            ni = _safe_float(ni_s.get(col)) if ni_s is not None else None
            ebitda = _safe_float(ebitda_s.get(col)) if ebitda_s is not None else None
            ocf = _safe_float(ocf_s.get(col)) if ocf_s is not None else None
            capex = _safe_float(capex_s.get(col)) if capex_s is not None else None
            fcf = _safe_float(fcf_s.get(col)) if fcf_s is not None else None
            if fcf is None and ocf is not None and capex is not None:
                fcf = ocf + capex if capex < 0 else ocf - capex
            cash = _safe_float(cash_s.get(col)) if cash_s is not None else None
            debt = _safe_float(debt_s.get(col)) if debt_s is not None else None
            equity = _safe_float(eq_s.get(col)) if eq_s is not None else None
            ca = _safe_float(ca_s.get(col)) if ca_s is not None else None
            cl = _safe_float(cl_s.get(col)) if cl_s is not None else None

            op_margin = (opinc / rev * 100.0) if (opinc is not None and rev and rev > 0) else None
            net_margin = (ni / rev * 100.0) if (ni is not None and rev and rev > 0) else None
            fcf_margin = (fcf / rev * 100.0) if (fcf is not None and rev and rev > 0) else None
            cash_conv = (ocf / ni) if (ocf is not None and ni and ni > 0) else None
            curr_ratio = (ca / cl) if (ca is not None and cl and cl > 0) else None
            net_debt = (debt - cash) if (debt is not None and cash is not None) else None
            nd_ebitda = (net_debt / ebitda) if (net_debt is not None and ebitda and ebitda > 0) else None
            dte = (debt / equity) if (debt is not None and equity and equity > 0) else None

            annual_history.append({
                "year": yr_label,
                "revenue_b": round(rev / 1e9, 2) if rev is not None else None,
                "operating_income_b": round(opinc / 1e9, 2) if opinc is not None else None,
                "net_income_b": round(ni / 1e9, 2) if ni is not None else None,
                "ebitda_b": round(ebitda / 1e9, 2) if ebitda is not None else None,
                "operating_cash_flow_b": round(ocf / 1e9, 2) if ocf is not None else None,
                "capex_b": round(capex / 1e9, 2) if capex is not None else None,
                "free_cash_flow_b": round(fcf / 1e9, 2) if fcf is not None else None,
                "cash_b": round(cash / 1e9, 2) if cash is not None else None,
                "total_debt_b": round(debt / 1e9, 2) if debt is not None else None,
                "net_debt_b": round(net_debt / 1e9, 2) if net_debt is not None else None,
                "equity_b": round(equity / 1e9, 2) if equity is not None else None,
                "operating_margin_pct": round(op_margin, 1) if op_margin is not None else None,
                "net_margin_pct": round(net_margin, 1) if net_margin is not None else None,
                "fcf_margin_pct": round(fcf_margin, 1) if fcf_margin is not None else None,
                "cash_conversion_x": round(cash_conv, 2) if cash_conv is not None else None,
                "current_ratio_x": round(curr_ratio, 2) if curr_ratio is not None else None,
                "debt_to_equity_x": round(dte, 2) if dte is not None else None,
                "net_debt_to_ebitda_x": round(nd_ebitda, 2) if nd_ebitda is not None else None,
            })

        if annual_history:
            latest_metrics = dict(annual_history[0])
            # Revenue & FCF YoY growth from 2 most recent fiscal years
            if len(annual_history) >= 2:
                r0, r1 = annual_history[0].get("revenue_b"), annual_history[1].get("revenue_b")
                if r0 is not None and r1 and r1 > 0:
                    latest_metrics["revenue_yoy_pct"] = round((r0 - r1) / r1 * 100.0, 1)
                f0, f1 = annual_history[0].get("free_cash_flow_b"), annual_history[1].get("free_cash_flow_b")
                if f0 is not None and f1 and abs(f1) > 0.01:
                    latest_metrics["fcf_yoy_pct"] = round((f0 - f1) / abs(f1) * 100.0, 1)
    except Exception:
        pass

    res = {
        "ticker": clean,
        "is_etf": False,
        "quality": quality,
        "latest_metrics": latest_metrics,
        "annual_history": annual_history,
        "data_source": "Yahoo Finance (yfinance) Income/Balance/CashFlow + MIMIR Fundamental Quality Engine",
    }
    _SHEETS_CACHE[clean] = (time.monotonic(), res)
    return res


def _fetch_daily_close_matrix(tickers: List[str], lookback_days: int = 252) -> pd.DataFrame:
    """Downloads aligned daily close prices via yfinance with short in-memory cache."""
    clean_list = sorted({str(t).strip().upper() for t in tickers if str(t).strip()})
    cache_key = f"{','.join(clean_list)}:{lookback_days}"
    cached = _PRICES_CACHE.get(cache_key)
    if cached and (time.monotonic() - cached[0]) < 600.0:
        return cached[1].copy()

    import yfinance as yf
    period = "1y" if lookback_days <= 260 else "2y"
    raw = yf.download(clean_list, period=period, interval="1d", progress=False, auto_adjust=True)
    if raw is None or raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        closes = raw["Close"].copy()
    else:
        closes = raw[["Close"]].copy()
        closes.columns = [clean_list[0]]

    closes = closes.dropna(axis=1, how="all").ffill().dropna(how="any")
    if len(closes) > lookback_days:
        closes = closes.iloc[-lookback_days:]
    _PRICES_CACHE[cache_key] = (time.monotonic(), closes)
    return closes.copy()


def _shrink_covariance(cov: np.ndarray, shrinkage: float = 0.20) -> np.ndarray:
    """Diagonal Ledoit-Wolf-style shrinkage to stabilize correlation estimation noise."""
    diag_target = np.diag(np.diag(cov))
    shrunk = (1.0 - shrinkage) * cov + shrinkage * diag_target
    # Tiny ridge guarantees positive-definiteness
    return shrunk + np.eye(cov.shape[0]) * 1e-8


def _solve_risk_parity(
    cov: np.ndarray,
    risk_budgets: np.ndarray,
    min_w: float = 0.01,
    max_w: float = 0.25,
) -> np.ndarray:
    """Solve tilted Equal Risk Contribution (ERC): w_i * (Sigma w)_i / (w^T Sigma w) = b_i."""
    n = cov.shape[0]
    b = np.asarray(risk_budgets, dtype=float)
    b = np.maximum(b, 1e-6)
    b = b / b.sum()

    # Start from inverse-volatility weighted by budget
    inv_vol = b / np.sqrt(np.maximum(np.diag(cov), 1e-10))
    w0 = inv_vol / inv_vol.sum()

    eff_min = min(min_w, 0.9 / n)
    eff_max = max(max_w, 1.1 / n)
    bounds = [(eff_min, eff_max)] * n

    def objective(w: np.ndarray) -> float:
        port_var = float(w @ cov @ w)
        if port_var <= 1e-14:
            return 1e6
        mrc = cov @ w
        rc_pct = (w * mrc) / port_var
        return float(np.sum((rc_pct - b) ** 2))

    res = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = res.x if (res.success and np.all(np.isfinite(res.x))) else w0
    w = np.clip(w, eff_min, eff_max)
    return w / w.sum()


def _solve_min_variance(cov: np.ndarray, min_w: float = 0.01, max_w: float = 0.25) -> np.ndarray:
    n = cov.shape[0]
    w0 = np.full(n, 1.0 / n)
    eff_min = min(min_w, 0.9 / n)
    eff_max = max(max_w, 1.1 / n)
    res = minimize(
        lambda w: float(w @ cov @ w),
        w0,
        method="SLSQP",
        bounds=[(eff_min, eff_max)] * n,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-12, "maxiter": 400},
    )
    w = res.x if (res.success and np.all(np.isfinite(res.x))) else w0
    w = np.clip(w, eff_min, eff_max)
    return w / w.sum()


def _solve_max_sharpe(
    mu: np.ndarray,
    cov: np.ndarray,
    risk_free_rate: float = 0.04,
    min_w: float = 0.01,
    max_w: float = 0.25,
) -> np.ndarray:
    n = cov.shape[0]
    w0 = np.full(n, 1.0 / n)
    eff_min = min(min_w, 0.9 / n)
    eff_max = max(max_w, 1.1 / n)

    def neg_sharpe(w: np.ndarray) -> float:
        vol = math.sqrt(max(float(w @ cov @ w), 1e-12))
        ret = float(w @ mu)
        return -((ret - risk_free_rate) / vol)

    res = minimize(
        neg_sharpe,
        w0,
        method="SLSQP",
        bounds=[(eff_min, eff_max)] * n,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-12, "maxiter": 400},
    )
    w = res.x if (res.success and np.all(np.isfinite(res.x))) else w0
    w = np.clip(w, eff_min, eff_max)
    return w / w.sum()


def optimize_equity_portfolio(
    tickers: Optional[List[str]] = None,
    method: str = "fundamental_tilted_rp",
    total_budget_usd: float = 10000.0,
    current_holdings_usd: Optional[Dict[str, float]] = None,
    max_weight: float = 0.20,
    min_weight: float = 0.02,
    risk_free_rate: float = 0.04,
    rebalance_band_pct: float = 2.0,
    exclude_low_quality: bool = True,
    price_df_override: Optional[pd.DataFrame] = None,
    fundamentals_override: Optional[Dict[str, Dict[str, Any]]] = None,
    sentiment_override: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Optimizes a Book 2 Company Assets portfolio using shrinkage covariance,
    financial-sheet quality scores, and news sentiment tilts, returning exact
    target weights, risk contributions, and USD/share rebalancing actions.
    """
    raw_tickers = tickers if (tickers and len(tickers) >= 2) else list(DEFAULT_BOOK2_EQUITIES)
    clean_tickers = []
    for t in raw_tickers:
        s = str(t).strip().upper().replace(".US", "")
        if s and s not in clean_tickers:
            clean_tickers.append(s)

    if len(clean_tickers) < 2:
        raise ValueError("Portfolio optimization requires at least 2 distinct tickers.")

    closes = price_df_override.copy() if price_df_override is not None else _fetch_daily_close_matrix(clean_tickers)
    if closes.empty or len(closes) < 20:
        raise ValueError("Insufficient historical daily price data to compute covariance matrix.")

    available_tickers = [t for t in clean_tickers if t in closes.columns]
    if len(available_tickers) < 2:
        raise ValueError("Fewer than 2 requested tickers have valid historical price series.")

    sent_map = sentiment_override if sentiment_override is not None else _load_cached_news_sentiment_map()

    # Evaluate fundamental quality for every candidate ticker
    fund_map: Dict[str, Dict[str, Any]] = {}
    excluded: List[Dict[str, Any]] = []
    eligible: List[str] = []

    for sym in available_tickers:
        fq = (
            fundamentals_override[sym]
            if (fundamentals_override is not None and sym in fundamentals_override)
            else evaluate_fundamental_quality(sym)
        )
        fund_map[sym] = fq
        if exclude_low_quality and (not fq.get("long_allowed", True)):
            excluded.append({
                "ticker": sym,
                "grade": fq.get("grade", "D"),
                "quality_score": fq.get("quality_score", 0.0),
                "flags": fq.get("flags", []),
                "reason": fq.get("summary", "Failed Fundamental Quality Gate"),
            })
        else:
            eligible.append(sym)

    # Safety fallback if strict quality filter removed too many names
    if len(eligible) < 2:
        eligible = list(available_tickers)
        excluded = []

    sub_closes = closes[eligible].dropna(how="any")
    rets = sub_closes.pct_change().dropna()
    if len(rets) < 15:
        raise ValueError("Insufficient overlapping daily returns for covariance estimation.")

    ann_factor = 252.0
    sample_cov = rets.cov().values * ann_factor
    cov = _shrink_covariance(sample_cov, shrinkage=0.20)
    hist_mu = rets.mean().values * ann_factor

    # Shrink expected returns toward a fundamental-quality anchor (prevents chasing past 1Y bubbles)
    fund_scores = np.array([float(fund_map[s].get("quality_score", 60.0)) for s in eligible], dtype=float)
    sent_scores = np.array([float(sent_map.get(s, 0.0)) for s in eligible], dtype=float)
    fund_mu_anchor = 0.05 + 0.08 * (fund_scores / 100.0) + 0.02 * sent_scores
    shrunk_mu = 0.50 * np.clip(hist_mu, -0.25, 0.45) + 0.50 * fund_mu_anchor

    method_norm = str(method or "fundamental_tilted_rp").strip().lower()
    if method_norm == "risk_parity":
        weights = _solve_risk_parity(cov, np.ones(len(eligible)), min_w=min_weight, max_w=max_weight)
    elif method_norm == "min_variance":
        weights = _solve_min_variance(cov, min_w=min_weight, max_w=max_weight)
    elif method_norm == "max_sharpe":
        weights = _solve_max_sharpe(shrunk_mu, cov, risk_free_rate=risk_free_rate, min_w=min_weight, max_w=max_weight)
    else:
        method_norm = "fundamental_tilted_rp"
        # Tilt risk budgets by Fundamental Quality (0-100) + DeepSeek Sentiment (-1..+1)
        budgets = (0.50 + 0.50 * (fund_scores / 100.0)) * (1.0 + 0.25 * sent_scores)
        budgets = np.clip(budgets, 0.25, 2.0)
        weights = _solve_risk_parity(cov, budgets, min_w=min_weight, max_w=max_weight)

    port_var = float(weights @ cov @ weights)
    port_vol = math.sqrt(max(port_var, 1e-12))
    port_ret = float(weights @ shrunk_mu)
    port_sharpe = (port_ret - risk_free_rate) / port_vol if port_vol > 1e-9 else 0.0
    asset_vols = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    diversification_ratio = float((weights @ asset_vols) / port_vol) if port_vol > 1e-9 else 1.0
    mrc = cov @ weights
    risk_contrib_pct = (weights * mrc) / max(port_var, 1e-12) * 100.0

    holdings_in = {str(k).strip().upper(): float(v) for k, v in (current_holdings_usd or {}).items()}
    total_current_val = sum(v for v in holdings_in.values() if v > 0)
    budget = float(total_budget_usd) if total_budget_usd and total_budget_usd > 0 else max(total_current_val, 10000.0)

    allocations: List[Dict[str, Any]] = []
    for idx, sym in enumerate(eligible):
        w = float(weights[idx])
        cur_price = float(sub_closes[sym].iloc[-1])
        target_usd = w * budget
        cur_usd = holdings_in.get(sym, 0.0)
        cur_w_pct = (cur_usd / budget * 100.0) if budget > 0 else 0.0
        target_w_pct = w * 100.0
        drift_pct = target_w_pct - cur_w_pct
        delta_usd = target_usd - cur_usd
        target_shares = target_usd / cur_price if cur_price > 0 else 0.0
        delta_shares = delta_usd / cur_price if cur_price > 0 else 0.0

        if abs(drift_pct) < rebalance_band_pct and total_current_val > 0:
            action = "HOLD"
        elif delta_usd > 0:
            action = "BUY"
        else:
            action = "TRIM"

        fq = fund_map[sym]
        allocations.append({
            "ticker": sym,
            "price": round(cur_price, 2),
            "target_weight_pct": round(target_w_pct, 2),
            "current_weight_pct": round(cur_w_pct, 2),
            "drift_pct": round(drift_pct, 2),
            "risk_contribution_pct": round(float(risk_contrib_pct[idx]), 2),
            "annual_vol_pct": round(float(asset_vols[idx]) * 100.0, 1),
            "target_usd": round(target_usd, 2),
            "current_usd": round(cur_usd, 2),
            "delta_usd": round(delta_usd, 2),
            "target_shares": round(target_shares, 3),
            "delta_shares": round(delta_shares, 3),
            "action": action,
            "fund_grade": fq.get("grade", "UNKNOWN"),
            "fund_score": float(fq.get("quality_score", 60.0)),
            "valuation_status": fq.get("valuation_status", "UNKNOWN"),
            "fcf_yield_pct": fq.get("fcf_yield_pct"),
            "operating_margin_pct": fq.get("operating_margin_pct"),
            "debt_to_equity_x": fq.get("debt_to_equity_x"),
            "news_sentiment": round(float(sent_scores[idx]), 3),
        })

    allocations.sort(key=lambda x: x["target_weight_pct"], reverse=True)

    # Average pairwise correlation for diversification diagnostics
    corr_mat = rets.corr().values
    tri = corr_mat[np.triu_indices(len(eligible), k=1)]
    avg_corr = float(np.nanmean(tri)) if len(tri) else 0.0

    return {
        "method": method_norm,
        "budget_usd": round(budget, 2),
        "lookback_trading_days": int(len(rets)),
        "portfolio_metrics": {
            "expected_annual_return_pct": round(port_ret * 100.0, 2),
            "annual_volatility_pct": round(port_vol * 100.0, 2),
            "sharpe_ratio": round(port_sharpe, 2),
            "diversification_ratio": round(diversification_ratio, 2),
            "avg_pairwise_correlation": round(avg_corr, 3),
            "weighted_fund_score": round(float(weights @ fund_scores), 1),
            "eligible_count": len(eligible),
            "excluded_count": len(excluded),
        },
        "allocations": allocations,
        "excluded_low_quality": excluded,
        "data_sources": DATA_SOURCES_SUMMARY,
    }
