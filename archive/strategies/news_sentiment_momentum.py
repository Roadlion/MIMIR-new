# bong_strats/strategies/sentiment/news_sentiment_momentum.py
"""
News Sentiment Momentum Strategy (`news_sentiment_momentum`)
============================================================
Asset-agnostic macroeconomic & news sentiment momentum strategy selectable across
Gold (XAUUSD), US Stocks, or Both (never Forex).

Combines:
1. Exponentially time-decayed DeepSeek news & social sentiment accumulation.
2. 1h/4h/1d Multi-Horizon Comparator trend & cascade alignment.
3. Wide asymmetric ATR stops (2.2x ATR SL / 4.0x ATR TP) so macro catalysts
   survive normal intraday pullbacks and reach full targets.
4. Safety candle confirmation & extension guards to avoid chasing blow-off tops.
"""

from __future__ import annotations

import math
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

from bong_strats.base_strategy import StaticStrategy
from bong_strats.indicators import compute_multi_horizon_comparator


class NewsSentimentMomentumStrategy(StaticStrategy):
    name = "news_sentiment_momentum"
    description = (
        "Asset-agnostic Macro & News Sentiment Momentum (DeepSeek sentiment decay, "
        "1h/4h/1d trend alignment, VIX/sector guards, and wide 2.2x/4.0x ATR brackets)"
    )

    param_space = {
        "long_sentiment_threshold": (0.15, 0.50),
        "long_sl_atr_mult": (1.8, 3.5),
        "long_tp_atr_mult": (3.2, 6.5),
        "short_sentiment_threshold": (0.15, 0.50),
        "short_sl_atr_mult": (1.5, 3.0),
        "short_tp_atr_mult": (2.5, 5.5),
        "sentiment_decay_half_life": (5, 50),
        "rsi_overbought": (65.0, 85.0),
        "rsi_oversold": (15.0, 35.0),
        "exit_band": (0.02, 0.15),
    }

    def __init__(
        self,
        long_sentiment_threshold: float = 0.35,
        long_sl_atr_mult: float = 2.2,
        long_tp_atr_mult: float = 4.0,
        short_sentiment_threshold: float = 0.35,
        short_sl_atr_mult: float = 2.2,
        short_tp_atr_mult: float = 4.0,
        sentiment_decay_half_life: int = 15,
        rsi_overbought: float = 78.0,
        rsi_oversold: float = 22.0,
        exit_band: float = 0.05,
        profit_lock_ratio: float = 0.70,
        profit_lock_trigger_atr: float = 0.75,
        min_confidence: float = 0.70,
        require_safety_confirm: bool = True,
        cooldown_bars: int = 2,
        max_extension_atr: float = 2.0,
        mode: str = "adaptive",
        sentiment_threshold: Optional[float] = None,
        stop_loss_atr_mult: Optional[float] = None,
        take_profit_atr_mult: Optional[float] = None,
        **kwargs: Any,
    ):
        self.long_sentiment_threshold = float(sentiment_threshold if sentiment_threshold is not None else long_sentiment_threshold)
        self.short_sentiment_threshold = float(sentiment_threshold if sentiment_threshold is not None else short_sentiment_threshold)
        self.long_sl_atr_mult = float(stop_loss_atr_mult if stop_loss_atr_mult is not None else long_sl_atr_mult)
        self.short_sl_atr_mult = float(stop_loss_atr_mult if stop_loss_atr_mult is not None else short_sl_atr_mult)
        self.long_tp_atr_mult = float(take_profit_atr_mult if take_profit_atr_mult is not None else long_tp_atr_mult)
        self.short_tp_atr_mult = float(take_profit_atr_mult if take_profit_atr_mult is not None else short_tp_atr_mult)

        self.sentiment_decay_half_life = int(sentiment_decay_half_life)
        self.rsi_overbought = float(rsi_overbought)
        self.rsi_oversold = float(rsi_oversold)
        self.exit_band = float(exit_band)
        self.profit_lock_ratio = float(np.clip(profit_lock_ratio, 0.50, 0.90))
        self.profit_lock_trigger_atr = float(max(0.25, profit_lock_trigger_atr))
        self.min_confidence = float(np.clip(min_confidence, 0.40, 0.95))
        self.require_safety_confirm = bool(require_safety_confirm)
        self.cooldown_bars = max(0, int(cooldown_bars))
        self.max_extension_atr = float(max_extension_atr)
        self.mode = mode

        self._decay_lambda = math.log(2.0) / max(self.sentiment_decay_half_life, 1)

        self._state = "FLAT"
        self._pos = 0.0
        self._entry_price = 0.0
        self._stop_loss = 0.0
        self._take_profit = 0.0
        self._trailing_stop = 0.0
        self._accumulated_sentiment = 0.0
        self._bars_in_trade = 0
        self._last_news_event = "NONE"

    @property
    def state(self) -> str:
        return self._state

    @property
    def net_position(self) -> float:
        return self._pos

    def _parse_macro_event(self, features: Dict[str, Any]) -> float:
        score = float(features.get("sentiment_score", 0.0))
        macro_signal = str(features.get("macro_signal", features.get("policy_signal", ""))).lower().strip()
        if macro_signal in ("dovish", "rate_cut", "easing", "qe"):
            score = max(score, 0.60)
            self._last_news_event = f"MACRO_DOVISH_{macro_signal.upper()}"
        elif macro_signal in ("hawkish", "rate_hike", "tightening", "qt"):
            score = min(score, -0.60)
            self._last_news_event = f"MACRO_HAWKISH_{macro_signal.upper()}"
        elif macro_signal in ("safe_haven", "geopolitical_risk", "war", "crisis", "gold_reserve_buying"):
            score = max(score, 0.75)
            self._last_news_event = f"SAFE_HAVEN_{macro_signal.upper()}"
        elif macro_signal in ("peace_talks", "deescalation", "risk_on"):
            score = min(score, -0.50)
            self._last_news_event = f"RISK_ON_{macro_signal.upper()}"
        return float(np.clip(score, -1.0, 1.0))

    def tick(self, price: float, features: Dict[str, Any]) -> List[str]:
        actions: List[str] = []
        if price <= 0:
            return actions

        raw_sentiment = self._parse_macro_event(features)
        alpha = 0.35
        self._accumulated_sentiment = (
            self._accumulated_sentiment * math.exp(-self._decay_lambda) * (1.0 - alpha)
            + raw_sentiment * alpha
        )

        rsi = float(features.get("rsi_14", 50.0))
        atr = float(features.get("atr_14", price * 0.003))
        if atr <= 0:
            atr = price * 0.003

        if self._pos > 0.0:
            self._bars_in_trade += 1
            fav_move = price - self._entry_price
            if fav_move >= (self.profit_lock_trigger_atr * atr):
                dynamic_trail = self._entry_price + (self.profit_lock_ratio * fav_move)
                self._trailing_stop = max(self._trailing_stop, dynamic_trail)

            stop_level = max(self._stop_loss, self._trailing_stop)
            if price <= stop_level or price >= self._take_profit or self._accumulated_sentiment <= -self.short_sentiment_threshold:
                self._pos = 0.0
                self._state = "FLAT"
                self._bars_in_trade = 0
                actions.append("CLOSE_LONG")
                return actions

        elif self._pos < 0.0:
            self._bars_in_trade += 1
            fav_move = self._entry_price - price
            if fav_move >= (self.profit_lock_trigger_atr * atr):
                dynamic_trail = self._entry_price - (self.profit_lock_ratio * fav_move)
                self._trailing_stop = min(self._trailing_stop, dynamic_trail) if self._trailing_stop > 0 else dynamic_trail

            stop_level = min(self._stop_loss, self._trailing_stop) if self._trailing_stop > 0 else self._stop_loss
            if price >= stop_level or price <= self._take_profit or self._accumulated_sentiment >= self.long_sentiment_threshold:
                self._pos = 0.0
                self._state = "FLAT"
                self._bars_in_trade = 0
                actions.append("CLOSE_SHORT")
                return actions

        if self._pos == 0.0:
            if self._accumulated_sentiment >= self.long_sentiment_threshold and rsi < self.rsi_overbought:
                self._pos = 1.0
                self._state = "LONG"
                self._entry_price = price
                self._stop_loss = price - (self.long_sl_atr_mult * atr)
                self._take_profit = price + (self.long_tp_atr_mult * atr)
                self._trailing_stop = self._stop_loss
                self._bars_in_trade = 0
                actions.append("OPEN_LONG")
            elif self._accumulated_sentiment <= -self.short_sentiment_threshold and rsi > self.rsi_oversold:
                self._pos = -1.0
                self._state = "SHORT"
                self._entry_price = price
                self._stop_loss = price + (self.short_sl_atr_mult * atr)
                self._take_profit = price - (self.short_tp_atr_mult * atr)
                self._trailing_stop = self._stop_loss
                self._bars_in_trade = 0
                actions.append("OPEN_SHORT")

        return actions

    def status_line(self, price: float = 0.0) -> str:
        pos_str = "LONG" if self._pos > 0 else ("SHORT" if self._pos < 0 else "FLAT")
        pnl_pct = 0.0
        if self._pos > 0 and self._entry_price > 0:
            pnl_pct = (price - self._entry_price) / self._entry_price * 100
        elif self._pos < 0 and self._entry_price > 0:
            pnl_pct = (self._entry_price - price) / self._entry_price * 100
        return (
            f"NewsSentMom | Pos={pos_str} | Sent={self._accumulated_sentiment:+.3f} | "
            f"Event={self._last_news_event} | Entry={self._entry_price:.2f} | "
            f"SL={self._stop_loss:.2f} | TP={self._take_profit:.2f} | PnL={pnl_pct:+.2f}%"
        )

    def generate_signals(
        self,
        data: pd.DataFrame,
        live_entry_only: bool = False,
        h1_df: Optional[pd.DataFrame] = None,
        mh_df: Optional[pd.DataFrame] = None,
    ) -> pd.Series:
        n = len(data)
        signals = pd.Series(0.0, index=data.index)
        if n < 20:
            return signals

        close = pd.to_numeric(data["close"], errors="coerce")
        open_p = pd.to_numeric(data["open"], errors="coerce").fillna(close) if "open" in data.columns else close.shift(1).fillna(close)
        high = pd.to_numeric(data["high"], errors="coerce").fillna(close) if "high" in data.columns else close
        low = pd.to_numeric(data["low"], errors="coerce").fillna(close) if "low" in data.columns else close
        mh = mh_df if (mh_df is not None and len(mh_df) == n) else compute_multi_horizon_comparator(data, h1_df=h1_df)

        tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14, min_periods=1).mean().bfill().replace(0.0, np.nan).fillna(1e-4)

        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14, min_periods=1).mean()
        loss = (-delta.clip(upper=0)).rolling(14, min_periods=1).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = (100 - (100 / (1 + rs))).fillna(50.0)

        fast_ma = close.ewm(span=12, adjust=False).mean()
        slow_ma = close.ewm(span=48, adjust=False).mean()

        if "sentiment_score" in data.columns:
            raw_sent = pd.to_numeric(data["sentiment_score"], errors="coerce").fillna(0.0).values
        else:
            spread = (fast_ma - slow_ma) / atr
            raw_sent = np.tanh(spread.values)

        decay = math.exp(-self._decay_lambda)
        alpha = 0.35
        accum_arr = np.zeros(n, dtype=float)
        acc = 0.0
        for k in range(n):
            acc = acc * decay * (1.0 - alpha) + float(raw_sent[k]) * alpha
            accum_arr[k] = acc

        pos = 0.0
        entry_price = 0.0
        stop_loss = 0.0
        take_profit = 0.0
        trailing_stop = 0.0
        cooldown_remaining = 0
        last_stopped_dir = 0

        start_idx = (n - 1) if live_entry_only else 1
        for i in range(start_idx, n):
            p = float(close.iloc[i])
            cur_atr = float(atr.iloc[i])
            cur_rsi = float(rsi.iloc[i])
            sent_in = float(raw_sent[i])
            accum_sent = float(accum_arr[i])
            prev_accum = float(accum_arr[i - 1]) if i > 0 else accum_sent

            if pos > 0.0:
                fav_move = p - entry_price
                if fav_move >= self.profit_lock_trigger_atr * cur_atr:
                    trailing_stop = max(trailing_stop, entry_price + self.profit_lock_ratio * fav_move)
                stop_lvl = max(stop_loss, trailing_stop)
                hit_stop = p <= stop_lvl
                if hit_stop or p >= take_profit or accum_sent <= -self.short_sentiment_threshold:
                    if hit_stop:
                        cooldown_remaining = self.cooldown_bars
                        last_stopped_dir = 1
                    pos = 0.0
                    entry_price = 0.0

            elif pos < 0.0:
                fav_move = entry_price - p
                if fav_move >= self.profit_lock_trigger_atr * cur_atr:
                    dyn_trail = entry_price - self.profit_lock_ratio * fav_move
                    trailing_stop = min(trailing_stop, dyn_trail) if trailing_stop > 0 else dyn_trail
                stop_lvl = min(stop_loss, trailing_stop) if trailing_stop > 0 else stop_loss
                hit_stop = p >= stop_lvl
                if hit_stop or p <= take_profit or accum_sent >= self.long_sentiment_threshold:
                    if hit_stop:
                        cooldown_remaining = self.cooldown_bars
                        last_stopped_dir = -1
                    pos = 0.0
                    entry_price = 0.0

            if pos == 0.0 and cooldown_remaining > 0:
                cooldown_remaining -= 1

            if pos == 0.0:
                bear_cascade = bool(mh["bear_cascade"].iloc[i]) if "bear_cascade" in mh.columns else False
                bull_cascade = bool(mh["bull_cascade"].iloc[i]) if "bull_cascade" in mh.columns else False
                horizon_score = int(mh["horizon_score"].iloc[i]) if "horizon_score" in mh.columns else 0

                long_allowed = (not (cooldown_remaining > 0 and last_stopped_dir == 1)) and (not bear_cascade)
                short_allowed = (not (cooldown_remaining > 0 and last_stopped_dir == -1)) and (not bull_cascade)

                if self.require_safety_confirm:
                    o = float(open_p.iloc[i])
                    h = float(high.iloc[i])
                    l = float(low.iloc[i])
                    prev_p = float(close.iloc[i - 1])
                    bar_rng = max(h - l, 1e-9)
                    close_pos = (p - l) / bar_rng
                    cur_ema12 = float(fast_ma.iloc[i])

                    is_macro_bear = bear_cascade or horizon_score <= -2
                    is_macro_bull = bull_cascade or horizon_score >= 2
                    eff_long_thr = max(self.long_sentiment_threshold, 0.50) if is_macro_bear else self.long_sentiment_threshold
                    eff_short_thr = (
                        min(self.short_sentiment_threshold, 0.20)
                        if bear_cascade
                        else (max(self.short_sentiment_threshold, 0.50) if is_macro_bull else self.short_sentiment_threshold)
                    )

                    ext_mult_long = (self.max_extension_atr * 2.0) if bull_cascade else self.max_extension_atr
                    ext_mult_short = (self.max_extension_atr * 2.0) if bear_cascade else self.max_extension_atr
                    rsi_long_ok = True if is_macro_bull else (cur_rsi < self.rsi_overbought)
                    rsi_short_ok = True if is_macro_bear else (cur_rsi > self.rsi_oversold)

                    not_overextended_long = (p - cur_ema12) <= (ext_mult_long * cur_atr) and p >= cur_ema12 - 0.5 * cur_atr
                    not_overextended_short = (cur_ema12 - p) <= (ext_mult_short * cur_atr) and p <= cur_ema12 + 0.5 * cur_atr

                    long_confirm = (
                        accum_sent >= eff_long_thr
                        and accum_sent >= prev_accum - 0.005
                        and sent_in >= 0.15
                        and p > o
                        and p > prev_p
                        and close_pos >= 0.50
                        and not_overextended_long
                        and rsi_long_ok
                    )
                    short_confirm = (
                        accum_sent <= -eff_short_thr
                        and accum_sent <= prev_accum + 0.005
                        and sent_in <= -0.15
                        and p < o
                        and p < prev_p
                        and close_pos <= 0.50
                        and not_overextended_short
                        and rsi_short_ok
                    )
                else:
                    long_confirm = accum_sent >= self.long_sentiment_threshold and (bull_cascade or cur_rsi < self.rsi_overbought)
                    short_confirm = accum_sent <= -self.short_sentiment_threshold and (bear_cascade or cur_rsi > self.rsi_oversold)

                if long_allowed and long_confirm:
                    pos = 1.0
                    entry_price = p
                    stop_loss = p - self.long_sl_atr_mult * cur_atr
                    take_profit = p + self.long_tp_atr_mult * cur_atr
                    trailing_stop = stop_loss
                elif short_allowed and short_confirm:
                    pos = -1.0
                    entry_price = p
                    stop_loss = p + self.short_sl_atr_mult * cur_atr
                    eff_short_tp = max(self.short_tp_atr_mult, 3.5) if bear_cascade else self.short_tp_atr_mult
                    take_profit = p - eff_short_tp * cur_atr
                    trailing_stop = stop_loss

            signals.iloc[i] = pos

        return signals

    def evaluate_live_sentiment(
        self,
        data: pd.DataFrame,
        h1_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        n = len(data)
        if n < 20:
            return {
                "signal": 0,
                "accum_sent": 0.0,
                "sent_delta": 0.0,
                "source": "INSUFFICIENT_BARS",
                "poll_status": "NEUTRAL_RANGE",
                "vol_regime": "NORMAL",
            }

        mh_live = compute_multi_horizon_comparator(data, h1_df=h1_df)
        poll_status = str(mh_live["poll_status"].iloc[-1]) if not mh_live.empty else "NEUTRAL_RANGE"
        vol_regime = str(mh_live["vol_regime_1h_1d"].iloc[-1]) if not mh_live.empty else "NORMAL"
        horizon_score = int(mh_live["horizon_score"].iloc[-1]) if not mh_live.empty else 0

        sigs = self.generate_signals(data, live_entry_only=True, h1_df=h1_df, mh_df=mh_live)
        sig = int(sigs.iloc[-1]) if not sigs.empty else 0

        if "sentiment_score" in data.columns:
            raw_sent = pd.to_numeric(data["sentiment_score"], errors="coerce").fillna(0.0).values
            source = "DB_DEEPSEEK"
        else:
            close = pd.to_numeric(data["close"], errors="coerce")
            high = pd.to_numeric(data["high"], errors="coerce").fillna(close) if "high" in data.columns else close
            low = pd.to_numeric(data["low"], errors="coerce").fillna(close) if "low" in data.columns else close
            tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
            atr = tr.rolling(14, min_periods=1).mean().bfill().replace(0.0, np.nan).fillna(1e-4)
            spread = (close.ewm(span=12, adjust=False).mean() - close.ewm(span=48, adjust=False).mean()) / atr
            raw_sent = np.tanh(spread.values)
            source = "TA_PROXY"

        decay = math.exp(-self._decay_lambda)
        alpha = 0.35
        acc = 0.0
        prev_acc = 0.0
        for k in range(n):
            prev_acc = acc
            acc = acc * decay * (1.0 - alpha) + float(raw_sent[k]) * alpha

        return {
            "signal": sig,
            "accum_sent": round(acc, 3),
            "sent_delta": round(acc - prev_acc, 3),
            "source": source,
            "poll_status": poll_status,
            "vol_regime": vol_regime,
            "horizon_score": horizon_score,
        }
