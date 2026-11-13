# bong_strats/strategies/momentum/order_flow_scalper.py
"""
Order-Flow Momentum Sweep Strategy (`order_flow_scalper`)
=========================================================
Standalone microstructure & volume-flow strategy designed for both OHLCV
backtesting (via Bulk Volume Classification) and live MT5 tick execution.

Key features:
1. Bulk Volume Classification (BVC): Approximates buy/sell volume split from
   OHLCV bars using volatility-normalized price changes via the Gaussian CDF.
2. Live MT5 Tick Confirmation: Uses `mt5.copy_ticks_from` to verify real
   trade delta (if exchange-traded) or quote-midpoint tick pressure (for CFDs)
   and blocks execution during abnormal spread spikes.
3. Dedicated Magic & Per-Trade Unique ID: Isolated from other MIMIR strategies
   via `ORDER_FLOW_MAGIC = 202611` and tagged with a unique trade UID in the
   MT5 order comment.
"""

from __future__ import annotations

import math
import uuid
from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from bong_strats.base_strategy import StaticStrategy

ORDER_FLOW_MAGIC = 202611


def generate_trade_uid(prefix: str = "OF") -> str:
    """Generate a short, unique per-trade ID fitting within MT5's 31-char comment limit."""
    stamp = datetime.now().strftime("%m%d_%H%M")
    short_hex = uuid.uuid4().hex[:4].upper()
    return f"{prefix}_{stamp}_{short_hex}"[:31]


def _normal_cdf(x: np.ndarray) -> np.ndarray:
    """Vectorized standard normal CDF using math.erf (no scipy dependency)."""
    vec_erf = np.vectorize(math.erf, otypes=[float])
    return 0.5 * (1.0 + vec_erf(x / math.sqrt(2.0)))


class OrderFlowScalperStrategy(StaticStrategy):
    name = "order_flow_scalper"
    description = (
        "Order-Flow Momentum Sweep (Bulk Volume Classification CVD + Volume Surge "
        "in backtests, with live MT5 tick-imbalance & spread-guard confirmation)"
    )

    param_space = {
        "vol_window": (10, 40),
        "delta_window": (3, 12),
        "breakout_window": (5, 20),
        "vol_surge_mult": (1.2, 2.5),
        "imbalance_thresh": (0.20, 0.65),
    }

    def __init__(
        self,
        vol_window: int = 20,
        delta_window: int = 5,
        breakout_window: int = 10,
        vol_surge_mult: float = 1.4,
        imbalance_thresh: float = 0.30,
        max_spread_mult: float = 2.0,
        live_tick_imbalance_thresh: float = 0.15,
    ):
        self.vol_window = int(vol_window)
        self.delta_window = int(delta_window)
        self.breakout_window = int(breakout_window)
        self.vol_surge_mult = float(vol_surge_mult)
        self.imbalance_thresh = float(imbalance_thresh)
        self.max_spread_mult = float(max_spread_mult)
        self.live_tick_imbalance_thresh = float(live_tick_imbalance_thresh)

    def _resolve_volume_series(self, df: pd.DataFrame) -> pd.Series:
        for col in ("volume", "tick_volume", "real_volume"):
            if col in df.columns:
                s = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
                if (s > 0).any():
                    return s
        return pd.Series(1.0, index=df.index, dtype=float)

    def compute_bvc_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute Bulk Volume Classification (BVC) delta, imbalance, and volume surge."""
        close = pd.to_numeric(df["close"], errors="coerce")
        high = pd.to_numeric(df["high"], errors="coerce")
        low = pd.to_numeric(df["low"], errors="coerce")
        vol = self._resolve_volume_series(df)

        ret = close.pct_change().fillna(0.0)
        sigma = ret.rolling(self.vol_window, min_periods=5).std().replace(0.0, np.nan).ffill().fillna(1e-4)
        z = np.clip((ret / sigma).to_numpy(dtype=float), -5.0, 5.0)
        buy_frac = _normal_cdf(z)

        buy_vol = vol * buy_frac
        sell_vol = vol * (1.0 - buy_frac)
        delta = buy_vol - sell_vol

        roll_delta = delta.rolling(self.delta_window, min_periods=1).sum()
        roll_vol = vol.rolling(self.delta_window, min_periods=1).sum().replace(0.0, np.nan)
        imbalance = (roll_delta / roll_vol).fillna(0.0)

        avg_vol = vol.rolling(self.vol_window, min_periods=5).mean().replace(0.0, np.nan)
        vol_ratio = (vol / avg_vol).fillna(1.0)

        prev_high = high.rolling(self.breakout_window, min_periods=3).max().shift(1)
        prev_low = low.rolling(self.breakout_window, min_periods=3).min().shift(1)

        out = pd.DataFrame(index=df.index)
        out["bvc_buy_frac"] = buy_frac
        out["bvc_delta"] = delta
        out["imbalance"] = imbalance
        out["vol_ratio"] = vol_ratio
        out["prev_high"] = prev_high
        out["prev_low"] = prev_low
        return out

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate bar-level Order-Flow Momentum Sweep signals (+1 Buy, -1 Sell, 0 Hold).
        """
        if df is None or len(df) < max(self.vol_window, self.breakout_window) + 2:
            return pd.DataFrame({"signal": pd.Series(0, index=df.index if df is not None else [])})

        close = pd.to_numeric(df["close"], errors="coerce")
        feats = self.compute_bvc_features(df)

        long_cond = (
            (feats["vol_ratio"] >= self.vol_surge_mult)
            & (feats["imbalance"] >= self.imbalance_thresh)
            & (close > feats["prev_high"])
        )
        short_cond = (
            (feats["vol_ratio"] >= self.vol_surge_mult)
            & (feats["imbalance"] <= -self.imbalance_thresh)
            & (close < feats["prev_low"])
        )

        signal = pd.Series(0, index=df.index, dtype=int)
        signal = signal.mask(long_cond, 1)
        signal = signal.mask(short_cond, -1)

        result = feats.copy()
        result["signal"] = signal
        return result

    def tick(self, price: float, features: dict) -> list:
        """Advance state by one bar/tick for StaticStrategy interface compatibility."""
        return []

    def evaluate_live_ticks(self, ticks: Any, intended_signal: int) -> Dict[str, Any]:
        """
        Evaluate real-time MT5 ticks (from `mt5.copy_ticks_from`) to confirm
        liquidity (spread guard) and directional tick pressure.

        Automatically uses exchange trade flags (`TICK_FLAG_BUY` / `TICK_FLAG_SELL`)
        when volume > 0, or falls back to quote-midpoint tick rule for spot CFDs.
        """
        if ticks is None or len(ticks) < 5:
            return {
                "passed": True,
                "mode": "NO_TICKS_FALLBACK",
                "imbalance": 0.0,
                "spread_ratio": 1.0,
                "reason": "Insufficient live ticks; using bar-level BVC signal",
            }

        tdf = pd.DataFrame(ticks)
        if "bid" not in tdf.columns or "ask" not in tdf.columns:
            return {
                "passed": True,
                "mode": "INVALID_TICK_SCHEMA",
                "imbalance": 0.0,
                "spread_ratio": 1.0,
                "reason": "Tick schema missing bid/ask",
            }

        spreads = (tdf["ask"] - tdf["bid"]).astype(float)
        spread_now = float(spreads.iloc[-1])
        spread_med = float(spreads.median())
        spread_ratio = spread_now / spread_med if spread_med > 0 else 1.0

        if spread_ratio > self.max_spread_mult:
            return {
                "passed": False,
                "mode": "SPREAD_GUARD",
                "imbalance": 0.0,
                "spread_ratio": round(spread_ratio, 2),
                "reason": f"Spread spike blocked ({spread_ratio:.2f}x > {self.max_spread_mult:.2f}x median)",
            }

        # Check if exchange trade flags + volume exist (MT5: BUY=32, SELL=64)
        has_trade_vol = "volume" in tdf.columns and (tdf["volume"] > 0).any()
        has_flags = "flags" in tdf.columns and (
            ((tdf["flags"] & 32) > 0).any() or ((tdf["flags"] & 64) > 0).any()
        )

        if has_trade_vol and has_flags:
            mode = "TRADE_TAPE"
            buy_vol = float(tdf.loc[(tdf["flags"] & 32) > 0, "volume"].sum())
            sell_vol = float(tdf.loc[(tdf["flags"] & 64) > 0, "volume"].sum())
            total = buy_vol + sell_vol
            imbalance = (buy_vol - sell_vol) / total if total > 0 else 0.0
        else:
            mode = "QUOTE_MID_TICK_RULE"
            mid = (tdf["bid"].astype(float) + tdf["ask"].astype(float)) / 2.0
            diff = mid.diff().fillna(0.0)
            upticks = int((diff > 0).sum())
            downticks = int((diff < 0).sum())
            total_ticks = upticks + downticks
            imbalance = (upticks - downticks) / total_ticks if total_ticks > 0 else 0.0

        # Confirm directional pressure aligns (does not strongly oppose)
        if intended_signal == 1 and imbalance < self.live_tick_imbalance_thresh:
            return {
                "passed": False,
                "mode": mode,
                "imbalance": round(imbalance, 3),
                "spread_ratio": round(spread_ratio, 2),
                "reason": f"Live tick flow ({imbalance:+.2f}) below Buy threshold ({self.live_tick_imbalance_thresh:+.2f})",
            }
        if intended_signal == -1 and imbalance > -self.live_tick_imbalance_thresh:
            return {
                "passed": False,
                "mode": mode,
                "imbalance": round(imbalance, 3),
                "spread_ratio": round(spread_ratio, 2),
                "reason": f"Live tick flow ({imbalance:+.2f}) above Sell threshold ({-self.live_tick_imbalance_thresh:+.2f})",
            }

        return {
            "passed": True,
            "mode": mode,
            "imbalance": round(imbalance, 3),
            "spread_ratio": round(spread_ratio, 2),
            "reason": f"Confirmed by {mode} (imbalance={imbalance:+.2f}, spread={spread_ratio:.2f}x)",
        }
