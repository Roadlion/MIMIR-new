# bong_strats/strategies/mean_reversion/rsi_trend_news.py
"""
RSI Trend & News Sentiment Reversion Strategy (`rsi_trend_news`)
================================================================
Unified multi-pillar strategy combining:
1. RSI Mean Reversion (oversold dip / overbought spike + reversal candle & RSI hook confirmation).
2. Multi-Timeframe Trend Detection (Price vs EMA 200 + EMA 20/50 slope + 1h/4h/1d cascade guard).
3. DeepSeek News Sentiment Alignment (never buys dips into bearish news or shorts rips into bullish catalysts).
4. Sector Rotation Tailwind/Headwind Awareness (for US Equities via live engine context).

Asset-agnostic: selectable for GOLD, US_STOCKS, or BOTH (never Forex).
"""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np
import pandas as pd

from bong_strats.quick_strategy import QuickStrategy, BarIndicators
from bong_strats.indicators import compute_multi_horizon_comparator


class RSITrendNewsStrategy(QuickStrategy):
    name = "rsi_trend_news"
    description = (
        "Unified RSI Reversion + Multi-Timeframe Trend Detection + DeepSeek News "
        "Sentiment & Sector Rotation Confirmation"
    )

    rsi_period: int = 14
    oversold_thresh: float = 34.0
    overbought_thresh: float = 66.0
    trend_ema_period: int = 200
    fast_trend_ema: int = 20
    slow_trend_ema: int = 50
    news_veto_thresh: float = 0.25
    require_reversal_confirm: bool = True

    stop_loss_pct: float = 1.8
    take_profit_pct: float = 4.0
    trailing_stop_pct: float = 1.5

    def on_bar(self, bar: pd.Series, ind: BarIndicators):
        close = float(bar["close"])
        open_p = float(bar.get("open", close))
        rsi_val = ind.rsi_n(self.rsi_period)
        trend_ema = ind.ema_n(self.trend_ema_period)
        fast_ema = ind.ema_n(self.fast_trend_ema)
        slow_ema = ind.ema_n(self.slow_trend_ema)
        news_score = float(bar.get("sentiment_score", 0.0) or 0.0)

        if rsi_val < self.oversold_thresh and close > trend_ema and fast_ema >= slow_ema * 0.995 and news_score > -self.news_veto_thresh:
            if not self.require_reversal_confirm or close > open_p:
                return "BUY"

        if rsi_val > self.overbought_thresh and close < trend_ema and fast_ema <= slow_ema * 1.005 and news_score < self.news_veto_thresh:
            if not self.require_reversal_confirm or close < open_p:
                return "SELL"

        if rsi_val >= 58.0 and self.net_position > 0:
            return "CLOSE"
        if rsi_val <= 42.0 and self.net_position < 0:
            return "CLOSE"

        return "HOLD"

    def generate_signals(
        self,
        df: pd.DataFrame,
        h1_df: Optional[pd.DataFrame] = None,
        mh_df: Optional[pd.DataFrame] = None,
        news_score: float = 0.0,
        sector_phase: str = "NEUTRAL",
    ) -> pd.Series:
        """
        Vectorized RSI + Trend + News Sentiment Reversion signals (+1 Long, -1 Short, 0 Hold):
          - Long (+1): Macro trend bullish/neutral (Close > EMA200 & not bear cascade & EMA20 >= EMA50*0.995),
            News not bearish (`news_score > -news_veto_thresh`), Sector not in DISTRIBUTION/OUTFLOW,
            RSI dipped below `oversold_thresh` within last 2 bars and turns up on a bullish/wick-rejection bar.
          - Short (-1): Macro trend bearish/neutral (Close < EMA200 & not bull cascade & EMA20 <= EMA50*1.005),
            News not bullish (`news_score < +news_veto_thresh`), Sector not in STEALTH_ACCUMULATION/MARKUP,
            RSI spiked above `overbought_thresh` within last 2 bars and turns down on a bearish/wick-rejection bar.
        """
        if df is None or len(df) < max(30, self.rsi_period + 5):
            return pd.Series(0, index=df.index if df is not None else [])

        close = pd.to_numeric(df["close"], errors="coerce")
        open_p = pd.to_numeric(df["open"], errors="coerce").fillna(close) if "open" in df.columns else close
        high = pd.to_numeric(df["high"], errors="coerce").fillna(close) if "high" in df.columns else close
        low = pd.to_numeric(df["low"], errors="coerce").fillna(close) if "low" in df.columns else close

        mh = mh_df if (mh_df is not None and len(mh_df) == len(df)) else compute_multi_horizon_comparator(df, h1_df=h1_df)
        bear_cascade = mh["bear_cascade"] if "bear_cascade" in mh.columns else pd.Series(False, index=df.index)
        bull_cascade = mh["bull_cascade"] if "bull_cascade" in mh.columns else pd.Series(False, index=df.index)
        ker_s = pd.to_numeric(mh["ker"], errors="coerce").fillna(0.35) if "ker" in mh.columns else pd.Series(0.35, index=df.index)
        mstate_s = mh["market_state"].astype(str) if "market_state" in mh.columns else pd.Series("CALM_RANGE", index=df.index)
        # Sideways range check uses KER < 0.25 / CALM_RANGE + no multi-TF cascade
        # (do not block on short-term horizon_score ±2, which naturally spikes during 2-bar RSI stretches)
        is_calm_range = (~bear_cascade) & (~bull_cascade) & ((ker_s < 0.25) | (mstate_s == "CALM_RANGE"))

        ema200 = close.ewm(span=self.trend_ema_period, adjust=False).mean()
        ema_fast = close.ewm(span=self.fast_trend_ema, adjust=False).mean()
        ema_slow = close.ewm(span=self.slow_trend_ema, adjust=False).mean()
        ema_fast_rising = ema_fast >= ema_fast.shift(3) * 0.999
        ema_fast_falling = ema_fast <= ema_fast.shift(3) * 1.001

        delta = close.diff()
        gain = delta.clip(lower=0).rolling(self.rsi_period, min_periods=1).mean()
        loss = (-delta.clip(upper=0)).rolling(self.rsi_period, min_periods=1).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

        prev_rsi1 = rsi.shift(1).fillna(50.0)
        prev_rsi2 = rsi.shift(2).fillna(50.0)
        prev_close = close.shift(1).fillna(close)
        prev_low = low.shift(1).fillna(low)
        prev_high = high.shift(1).fillna(high)

        sent_s = (
            pd.to_numeric(df["sentiment_score"], errors="coerce").fillna(news_score)
            if "sentiment_score" in df.columns
            else pd.Series(float(news_score), index=df.index)
        )

        # Adaptive RSI stretch thresholds boosted when News Sentiment strongly confirms direction
        eff_os = pd.Series(self.oversold_thresh, index=df.index).mask(sent_s >= 0.35, self.oversold_thresh + 5.0)
        eff_ob = pd.Series(self.overbought_thresh, index=df.index).mask(sent_s <= -0.35, self.overbought_thresh - 5.0)

        oversold_stretched = (rsi < eff_os) | (prev_rsi1 < eff_os) | (prev_rsi2 < eff_os)
        overbought_stretched = (rsi > eff_ob) | (prev_rsi1 > eff_ob) | (prev_rsi2 > eff_ob)

        # Sector rotation directional alignment (for equities; NEUTRAL for Gold)
        sec_upper = str(sector_phase or "NEUTRAL").upper()
        sector_long_ok = sec_upper not in ("DISTRIBUTION", "OUTFLOW")
        sector_short_ok = sec_upper not in ("STEALTH_ACCUMULATION", "MARKUP")

        # Trend + News filters
        # Enforce strict EMA200 + EMA20/50 alignment in trending regimes; allow symmetric RSI fades in CALM_RANGE
        bull_trend_ok = (~bear_cascade) & (
            is_calm_range | ((close > ema200) & (ema_fast >= ema_slow * 0.995) & ema_fast_rising)
        )
        bear_trend_ok = (~bull_cascade) & (
            is_calm_range | ((close < ema200) & (ema_fast <= ema_slow * 1.005) & ema_fast_falling)
        )
        bull_news_ok = sent_s > -self.news_veto_thresh
        bear_news_ok = sent_s < self.news_veto_thresh

        if self.require_reversal_confirm:
            lower_wick_reject = (close - low) >= 0.55 * (high - low).clip(lower=1e-9)
            upper_wick_reject = (high - close) >= 0.55 * (high - low).clip(lower=1e-9)

            bull_confirm = (
                oversold_stretched
                & bull_trend_ok
                & bull_news_ok
                & sector_long_ok
                & (rsi > prev_rsi1)
                & (rsi < 50.0)
                & ((close > open_p) | (close > prev_close))
                & ((close >= prev_close) | (low >= prev_low) | lower_wick_reject)
            )
            bear_confirm = (
                overbought_stretched
                & bear_trend_ok
                & bear_news_ok
                & sector_short_ok
                & (rsi < prev_rsi1)
                & (rsi > 50.0)
                & ((close < open_p) | (close < prev_close))
                & ((close <= prev_close) | (high <= prev_high) | upper_wick_reject)
            )
        else:
            bull_confirm = (rsi < eff_os) & bull_trend_ok & bull_news_ok & sector_long_ok
            bear_confirm = (rsi > eff_ob) & bear_trend_ok & bear_news_ok & sector_short_ok

        sigs = pd.Series(0, index=df.index, dtype=int)
        sigs[bull_confirm] = 1
        sigs[bear_confirm] = -1
        return sigs

    def evaluate_live_entry(
        self,
        df: pd.DataFrame,
        h1_df: Optional[pd.DataFrame] = None,
        news_score: float = 0.0,
        sector_phase: str = "NEUTRAL",
    ) -> Dict[str, Any]:
        if df is None or len(df) < max(30, self.rsi_period + 5):
            return {"signal": 0, "rsi": 50.0, "ema200": 0.0, "poll_status": "NEUTRAL_RANGE", "vol_regime": "NORMAL"}

        mh_live = compute_multi_horizon_comparator(df, h1_df=h1_df)
        sigs = self.generate_signals(df, h1_df=h1_df, mh_df=mh_live, news_score=news_score, sector_phase=sector_phase)
        sig = int(sigs.iloc[-1]) if not sigs.empty else 0

        close = pd.to_numeric(df["close"], errors="coerce")
        ema200 = float(close.ewm(span=self.trend_ema_period, adjust=False).mean().iloc[-1])
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(self.rsi_period, min_periods=1).mean()
        loss = (-delta.clip(upper=0)).rolling(self.rsi_period, min_periods=1).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi_s = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

        return {
            "signal": sig,
            "rsi": round(float(rsi_s.iloc[-1]), 2),
            "rsi_prev": round(float(rsi_s.iloc[-2]), 2) if len(rsi_s) >= 2 else round(float(rsi_s.iloc[-1]), 2),
            "ema200": round(ema200, 4),
            "news_score": round(float(news_score), 3),
            "sector_phase": sector_phase,
            "poll_status": str(mh_live["poll_status"].iloc[-1]) if not mh_live.empty else "NEUTRAL_RANGE",
            "vol_regime": str(mh_live["vol_regime_1h_1d"].iloc[-1]) if not mh_live.empty else "NORMAL",
        }


# Backward compatibility alias
RSIMeanReversionStrategy = RSITrendNewsStrategy

__all__ = ["RSITrendNewsStrategy", "RSIMeanReversionStrategy"]
