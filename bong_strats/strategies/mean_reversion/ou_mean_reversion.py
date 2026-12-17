# bong_strats/strategies/mean_reversion/ou_mean_reversion.py
"""
Ornstein-Uhlenbeck (OU) Mean Reversion Strategy (`ou_mean_reversion`)
=====================================================================
Unified, asset-agnostic statistical mean-reversion engine replacing both
legacy `gold_math_scalper` and unfiltered `mean_reversion`.

Audit-Driven Upgrades:
1. Wider ATR Stop Loss (1.8x ATR Long / 1.5x ATR Short) & wider TP (3.2x / 2.8x ATR)
   so normal intraday noise doesn't clip trades before mean reversion completes.
2. Longer OU Half-Life Holding Window (min 15m / 3+ bars before early mean-reversion
   exit; max hold up to 3.0x estimated half-life) to fix <1m micro-profit strangling.
3. Multi-Horizon Trend Detection (1h/4h/1d EMA & cascade guard) + DeepSeek News
   Sentiment filter (never fades against strong opposing news flow).
4. Anti-Falling-Knife Reversal Candle Confirmation before entry.
"""

from __future__ import annotations

import math
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

from bong_strats.base_strategy import StaticStrategy
from bong_strats.indicators import (
    OUCalibrator,
    compute_atr,
    compute_multi_horizon_comparator,
)


class OUMeanReversionStrategy(StaticStrategy):
    name = "ou_mean_reversion"
    description = (
        "Ornstein-Uhlenbeck Mean Reversion with Multi-Horizon Trend Detection, "
        "News Sentiment Filter, Reversal Confirmation, and Wide ATR Brackets"
    )

    param_space = {
        "long_zscore_entry": (1.5, 2.8),
        "short_zscore_entry": (1.5, 2.8),
        "long_stop_atr_mult": (1.5, 2.5),
        "long_tp_atr_mult": (2.5, 4.5),
        "short_stop_atr_mult": (1.2, 2.2),
        "short_tp_atr_mult": (2.2, 4.0),
        "zscore_exit": (0.05, 0.40),
        "max_half_life_mult": (2.0, 4.0),
        "news_veto_thresh": (0.20, 0.50),
    }

    def __init__(
        self,
        long_zscore_entry: float = 1.75,
        short_zscore_entry: float = 1.75,
        long_stop_atr_mult: float = 1.80,
        long_tp_atr_mult: float = 3.20,
        short_stop_atr_mult: float = 1.60,
        short_tp_atr_mult: float = 2.80,
        zscore_exit: float = 0.15,
        min_hold_bars_for_mean_exit: int = 2,
        min_profit_atr_for_mean_exit: float = 0.75,
        max_half_life_mult: float = 3.0,
        trailing_activation_atr: float = 1.25,
        news_veto_thresh: float = 0.30,
        cooldown_bars: int = 2,
        mode: str = "adaptive",
        # Backward compatibility aliases
        zscore_entry: Optional[float] = None,
        stop_atr_mult: Optional[float] = None,
        tp_atr_mult: Optional[float] = None,
        **kwargs: Any,
    ):
        self.long_zscore_entry = float(zscore_entry if zscore_entry is not None else long_zscore_entry)
        self.short_zscore_entry = float(zscore_entry if zscore_entry is not None else short_zscore_entry)
        self.long_stop_atr_mult = float(stop_atr_mult if stop_atr_mult is not None else long_stop_atr_mult)
        self.short_stop_atr_mult = float(stop_atr_mult if stop_atr_mult is not None else short_stop_atr_mult)
        self.long_tp_atr_mult = float(tp_atr_mult if tp_atr_mult is not None else long_tp_atr_mult)
        self.short_tp_atr_mult = float(tp_atr_mult if tp_atr_mult is not None else short_tp_atr_mult)

        self.zscore_exit = float(zscore_exit)
        self.min_hold_bars_for_mean_exit = max(1, int(min_hold_bars_for_mean_exit))
        self.min_profit_atr_for_mean_exit = float(min_profit_atr_for_mean_exit)
        self.max_half_life_mult = float(max_half_life_mult)
        self.trailing_activation_atr = float(trailing_activation_atr)
        self.news_veto_thresh = float(news_veto_thresh)
        self.cooldown_bars = max(1, int(cooldown_bars))
        self.mode = mode

        self._state = "FLAT"
        self._pos = 0.0
        self._entry_price = 0.0
        self._stop_loss = 0.0
        self._take_profit = 0.0
        self._trailing_stop = 0.0
        self._bars_in_trade = 0
        self._est_half_life = 15.0
        self._cooldown_remaining = 0
        self._last_stopped_dir = 0
        self._exit_reason = "NONE"

    @property
    def state(self) -> str:
        return self._state

    @property
    def net_position(self) -> float:
        return self._pos

    def tick(self, price: float, features: Dict[str, Any]) -> List[str]:
        actions: List[str] = []
        if price <= 0:
            return actions

        zscore = float(features.get("ou_zscore", 0.0))
        theta = max(float(features.get("ou_theta", 0.05)), 1e-6)
        rsi = float(features.get("rsi_14", 50.0))
        atr = float(features.get("atr_14", price * 0.004))
        if atr <= 0:
            atr = price * 0.004
        news_score = float(features.get("news_score", features.get("sentiment_score", 0.0)) or 0.0)
        trend_regime = str(features.get("trend_regime", "NEUTRAL")).upper()

        self._est_half_life = float(np.clip(math.log(2.0) / theta, 6.0, 100.0))

        if self._pos > 0.0:
            self._bars_in_trade += 1
            if price >= self._entry_price + (self.trailing_activation_atr * atr):
                be_level = self._entry_price + (0.25 * atr)
                dynamic_trail = price - (self.long_stop_atr_mult * atr)
                self._trailing_stop = max(self._trailing_stop, be_level, dynamic_trail)

            stop_lvl = max(self._stop_loss, self._trailing_stop)
            hit_stop = price <= stop_lvl
            hit_tp = price >= self._take_profit
            hit_mean = (
                self._bars_in_trade >= self.min_hold_bars_for_mean_exit
                and zscore >= -self.zscore_exit
                and (price - self._entry_price) >= (self.min_profit_atr_for_mean_exit * atr)
            )
            max_bars = int(self.max_half_life_mult * self._est_half_life)
            hit_time = (self._bars_in_trade >= max_bars) and (price <= self._entry_price + 0.35 * atr)

            if hit_stop or hit_tp or hit_mean or hit_time:
                if hit_stop:
                    self._exit_reason = "STOP_LOSS"
                    self._cooldown_remaining = self.cooldown_bars
                    self._last_stopped_dir = 1
                elif hit_tp:
                    self._exit_reason = "TAKE_PROFIT"
                elif hit_mean:
                    self._exit_reason = "MEAN_REVERTED"
                else:
                    self._exit_reason = "TIME_DECAY"
                self._pos = 0.0
                self._state = "FLAT"
                self._bars_in_trade = 0
                actions.append("CLOSE_LONG")
                return actions

        elif self._pos < 0.0:
            self._bars_in_trade += 1
            if price <= self._entry_price - (self.trailing_activation_atr * atr):
                be_level = self._entry_price - (0.25 * atr)
                dynamic_trail = price + (self.short_stop_atr_mult * atr)
                self._trailing_stop = min(self._trailing_stop, be_level, dynamic_trail) if self._trailing_stop > 0 else dynamic_trail

            stop_lvl = min(self._stop_loss, self._trailing_stop) if self._trailing_stop > 0 else self._stop_loss
            hit_stop = price >= stop_lvl
            hit_tp = price <= self._take_profit
            hit_mean = (
                self._bars_in_trade >= self.min_hold_bars_for_mean_exit
                and zscore <= self.zscore_exit
                and (self._entry_price - price) >= (self.min_profit_atr_for_mean_exit * atr)
            )
            max_bars = int(self.max_half_life_mult * self._est_half_life)
            hit_time = (self._bars_in_trade >= max_bars) and (price >= self._entry_price - 0.35 * atr)

            if hit_stop or hit_tp or hit_mean or hit_time:
                if hit_stop:
                    self._exit_reason = "STOP_LOSS"
                    self._cooldown_remaining = self.cooldown_bars
                    self._last_stopped_dir = -1
                elif hit_tp:
                    self._exit_reason = "TAKE_PROFIT"
                elif hit_mean:
                    self._exit_reason = "MEAN_REVERTED"
                else:
                    self._exit_reason = "TIME_DECAY"
                self._pos = 0.0
                self._state = "FLAT"
                self._bars_in_trade = 0
                actions.append("CLOSE_SHORT")
                return actions

        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1

        if self._pos == 0.0:
            long_allowed = (
                not (self._cooldown_remaining > 0 and self._last_stopped_dir == 1)
                and trend_regime != "BEAR"
                and news_score > -self.news_veto_thresh
            )
            short_allowed = (
                not (self._cooldown_remaining > 0 and self._last_stopped_dir == -1)
                and trend_regime != "BULL"
                and news_score < self.news_veto_thresh
            )

            eff_long_z = max(1.35, self.long_zscore_entry * 0.85) if trend_regime == "BULL" else self.long_zscore_entry
            eff_short_z = max(1.35, self.short_zscore_entry * 0.85) if trend_regime == "BEAR" else self.short_zscore_entry

            if long_allowed and zscore <= -eff_long_z and rsi < 45.0:
                self._pos = 1.0
                self._state = "LONG"
                self._entry_price = price
                self._stop_loss = price - (self.long_stop_atr_mult * atr)
                self._take_profit = price + (self.long_tp_atr_mult * atr)
                self._trailing_stop = self._stop_loss
                self._bars_in_trade = 0
                self._exit_reason = "OPEN"
                actions.append("OPEN_LONG")
            elif short_allowed and zscore >= eff_short_z and rsi > 55.0:
                self._pos = -1.0
                self._state = "SHORT"
                self._entry_price = price
                self._stop_loss = price + (self.short_stop_atr_mult * atr)
                self._take_profit = price - (self.short_tp_atr_mult * atr)
                self._trailing_stop = self._stop_loss
                self._bars_in_trade = 0
                self._exit_reason = "OPEN"
                actions.append("OPEN_SHORT")

        return actions

    def generate_signals(
        self,
        data: pd.DataFrame,
        live_entry_only: bool = False,
        h1_df: Optional[pd.DataFrame] = None,
        mh_df: Optional[pd.DataFrame] = None,
        news_score: float = 0.0,
    ) -> pd.Series:
        n = len(data)
        signals = pd.Series(0.0, index=data.index)
        if n < 50:
            return signals

        close = pd.to_numeric(data["close"], errors="coerce")
        open_p = pd.to_numeric(data["open"], errors="coerce").fillna(close) if "open" in data.columns else close.shift(1).fillna(close)
        atr = compute_atr(data, period=14).bfill()
        mh = mh_df if (mh_df is not None and len(mh_df) == n) else compute_multi_horizon_comparator(data, h1_df=h1_df)

        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14, min_periods=1).mean()
        loss = (-delta.clip(upper=0)).rolling(14, min_periods=1).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

        ema200 = close.ewm(span=min(200, max(50, n // 2)), adjust=False).mean()

        if "ou_zscore" in data.columns and "ou_theta" in data.columns:
            zscores = data["ou_zscore"].fillna(0.0).values
            thetas = data["ou_theta"].fillna(0.05).values
        else:
            log_close = np.log(close.where(close > 0, np.nan)).values
            calibrator = OUCalibrator()
            zscores = np.zeros(n)
            thetas = np.full(n, 0.05)
            lookback = 40
            cal_start = max(lookback, n - 3) if live_entry_only else lookback
            for i in range(cal_start, n):
                win = log_close[i - lookback : i + 1]
                th, mu, sg = calibrator.calibrate(win)
                thetas[i] = th
                zscores[i] = calibrator.zscore(log_close[i], mu, sg, th, sample_std=np.std(win))

        sent_series = (
            pd.to_numeric(data["sentiment_score"], errors="coerce").fillna(news_score).values
            if "sentiment_score" in data.columns
            else np.full(n, float(news_score))
        )

        pos = 0.0
        entry_price = 0.0
        stop_loss = 0.0
        take_profit = 0.0
        trailing_stop = 0.0
        bars_in_trade = 0
        cooldown_remaining = 0
        last_stopped_dir = 0

        start_idx = (n - 1) if live_entry_only else 1
        for i in range(start_idx, n):
            p = float(close.iloc[i])
            o = float(open_p.iloc[i])
            prev_p = float(close.iloc[i - 1]) if i > 0 else o
            cur_atr = max(float(atr.iloc[i]), 1e-4)
            cur_rsi = float(rsi.iloc[i])
            prev_rsi = float(rsi.iloc[i - 1]) if i > 0 else cur_rsi
            z = float(zscores[i])
            prev_z = float(zscores[i - 1]) if i > 0 else z
            th = max(float(thetas[i]), 1e-6)
            est_half_life = float(np.clip(math.log(2.0) / th, 6.0, 100.0))
            max_bars = int(self.max_half_life_mult * est_half_life)
            cur_news = float(sent_series[i])
            cur_ema200 = float(ema200.iloc[i])

            bear_cascade = bool(mh["bear_cascade"].iloc[i]) if "bear_cascade" in mh.columns else False
            bull_cascade = bool(mh["bull_cascade"].iloc[i]) if "bull_cascade" in mh.columns else False
            horizon_score = int(mh["horizon_score"].iloc[i]) if "horizon_score" in mh.columns else 0
            cur_ker = float(mh["ker"].iloc[i]) if "ker" in mh.columns else 0.35
            cur_mstate = str(mh["market_state"].iloc[i]) if "market_state" in mh.columns else "CALM_RANGE"

            if bear_cascade or horizon_score <= -2:
                trend_regime = "BEAR"
            elif bull_cascade or horizon_score >= 2:
                trend_regime = "BULL"
            else:
                trend_regime = "NEUTRAL"

            # Sideways range check uses KER < 0.25 / CALM_RANGE + no multi-TF cascade
            # (do not block on short-term horizon_score ±2, which naturally spikes during 2-bar Z extremes)
            is_calm_range = (
                (not bear_cascade)
                and (not bull_cascade)
                and (cur_ker < 0.25 or cur_mstate == "CALM_RANGE")
            )

            if pos > 0.0:
                bars_in_trade += 1
                if p >= entry_price + (self.trailing_activation_atr * cur_atr):
                    be_level = entry_price + (0.25 * cur_atr)
                    trailing_stop = max(trailing_stop, be_level, p - self.long_stop_atr_mult * cur_atr)
                stop_lvl = max(stop_loss, trailing_stop)
                hit_stop = p <= stop_lvl
                hit_tp = p >= take_profit
                hit_mean = (
                    (not bull_cascade)
                    and bars_in_trade >= self.min_hold_bars_for_mean_exit
                    and z >= -self.zscore_exit
                    and (p - entry_price) >= (self.min_profit_atr_for_mean_exit * cur_atr)
                )
                hit_time = (bars_in_trade >= max_bars) and (p <= entry_price + 0.35 * cur_atr)
                if hit_stop or hit_tp or hit_mean or hit_time:
                    if hit_stop:
                        cooldown_remaining = self.cooldown_bars
                        last_stopped_dir = 1
                    pos = 0.0
                    entry_price = 0.0
                    bars_in_trade = 0

            elif pos < 0.0:
                bars_in_trade += 1
                if p <= entry_price - (self.trailing_activation_atr * cur_atr):
                    be_level = entry_price - (0.25 * cur_atr)
                    dyn_trail = p + self.short_stop_atr_mult * cur_atr
                    trailing_stop = min(trailing_stop, be_level, dyn_trail) if trailing_stop > 0 else dyn_trail
                stop_lvl = min(stop_loss, trailing_stop) if trailing_stop > 0 else stop_loss
                hit_stop = p >= stop_lvl
                hit_tp = p <= take_profit
                hit_mean = (
                    (not bear_cascade)
                    and bars_in_trade >= self.min_hold_bars_for_mean_exit
                    and z <= self.zscore_exit
                    and (entry_price - p) >= (self.min_profit_atr_for_mean_exit * cur_atr)
                )
                hit_time = (bars_in_trade >= max_bars) and (p >= entry_price - 0.35 * cur_atr)
                if hit_stop or hit_tp or hit_mean or hit_time:
                    if hit_stop:
                        cooldown_remaining = self.cooldown_bars
                        last_stopped_dir = -1
                    pos = 0.0
                    entry_price = 0.0
                    bars_in_trade = 0

            if pos == 0.0 and cooldown_remaining > 0:
                cooldown_remaining -= 1

            if pos == 0.0:
                # Combined Trend + News Sentiment + Cascade Gate
                # In confirmed sideways CALM_RANGE (KER < 0.25, no cascade), allow symmetric fades without strict EMA200 gating;
                # in trending regimes (BULL/BEAR), enforce strict EMA200 + trend alignment.
                long_news_ok = cur_news > -self.news_veto_thresh
                short_news_ok = cur_news < self.news_veto_thresh
                long_trend_ok = (not bear_cascade) and (
                    is_calm_range or ((trend_regime != "BEAR") and (p >= cur_ema200 * 0.992 or cur_news >= 0.35))
                )
                short_trend_ok = (not bull_cascade) and (
                    is_calm_range or ((trend_regime != "BULL") and (p <= cur_ema200 * 1.008 or cur_news <= -0.35))
                )

                long_allowed = (not (cooldown_remaining > 0 and last_stopped_dir == 1)) and long_trend_ok and long_news_ok
                short_allowed = (not (cooldown_remaining > 0 and last_stopped_dir == -1)) and short_trend_ok and short_news_ok

                eff_long_z = max(1.35, self.long_zscore_entry * 0.85) if (trend_regime == "BULL" or cur_news >= 0.30) else self.long_zscore_entry
                eff_short_z = max(1.35, self.short_zscore_entry * 0.85) if (trend_regime == "BEAR" or cur_news <= -0.30) else self.short_zscore_entry

                # Anti-falling-knife confirmation + post-bounce Z floor (0.35 keeps safe gap above 0.15 exit target)
                prev_o = float(open_p.iloc[i - 1]) if i > 0 else o
                prev_was_red = (prev_p <= prev_o) or (i > 1 and prev_p < float(close.iloc[i - 2]))
                prev_was_green = (prev_p >= prev_o) or (i > 1 and prev_p > float(close.iloc[i - 2]))

                long_reversal_confirmed = prev_was_red and (p >= o + 0.12 * cur_atr) and (p > prev_p)
                short_reversal_confirmed = prev_was_green and (p <= o - 0.12 * cur_atr) and (p < prev_p)

                min_z_2b = min(z, prev_z)
                max_z_2b = max(z, prev_z)
                min_rsi_2b = min(cur_rsi, prev_rsi)
                max_rsi_2b = max(cur_rsi, prev_rsi)
                min_post_bounce_z = max(0.35, self.zscore_exit + 0.20)

                if (
                    long_allowed
                    and min_z_2b <= -eff_long_z
                    and z <= -min_post_bounce_z
                    and min_rsi_2b < 46.0
                    and long_reversal_confirmed
                ):
                    pos = 1.0
                    entry_price = p
                    stop_loss = p - self.long_stop_atr_mult * cur_atr
                    take_profit = p + self.long_tp_atr_mult * cur_atr
                    trailing_stop = stop_loss
                    bars_in_trade = 0
                elif (
                    short_allowed
                    and max_z_2b >= eff_short_z
                    and z >= min_post_bounce_z
                    and max_rsi_2b > 54.0
                    and short_reversal_confirmed
                ):
                    pos = -1.0
                    entry_price = p
                    stop_loss = p + self.short_stop_atr_mult * cur_atr
                    take_profit = p - self.short_tp_atr_mult * cur_atr
                    trailing_stop = stop_loss
                    bars_in_trade = 0

            signals.iloc[i] = pos

        return signals

    def evaluate_live_entry(
        self,
        data: pd.DataFrame,
        h1_df: Optional[pd.DataFrame] = None,
        news_score: float = 0.0,
        closed_bars_only: bool = False,
    ) -> Dict[str, Any]:
        n = len(data)
        if n < 50:
            return {"signal": 0, "ou_z": 0.0, "poll_status": "NEUTRAL_RANGE", "vol_regime": "NORMAL", "horizon_score": 0}

        tail = data.iloc[-min(n, 120):]
        mh_live = compute_multi_horizon_comparator(tail, h1_df=h1_df)
        poll_status = str(mh_live["poll_status"].iloc[-1]) if not mh_live.empty else "NEUTRAL_RANGE"
        vol_regime = str(mh_live["vol_regime_1h_1d"].iloc[-1]) if not mh_live.empty else "NORMAL"
        horizon_score = int(mh_live["horizon_score"].iloc[-1]) if not mh_live.empty else 0

        sigs = self.generate_signals(tail, live_entry_only=True, h1_df=h1_df, mh_df=mh_live, news_score=news_score)
        sig = int(sigs.iloc[-1]) if not sigs.empty else 0

        if (not closed_bars_only) and sig == 0 and len(tail) > 55:
            closed_tail = tail.iloc[:-1]
            closed_mh = mh_live.iloc[:-1] if len(mh_live) == len(tail) else None
            closed_sigs = self.generate_signals(closed_tail, live_entry_only=True, h1_df=h1_df, mh_df=closed_mh, news_score=news_score)
            closed_sig = int(closed_sigs.iloc[-1]) if not closed_sigs.empty else 0
            cur_p = float(tail["close"].iloc[-1])
            prev_c = float(closed_tail["close"].iloc[-1])
            prev_o = float(closed_tail["open"].iloc[-1]) if "open" in closed_tail.columns else prev_c
            if closed_sig == 1 and cur_p >= min(prev_c, (prev_o + prev_c) / 2.0):
                sig = 1
            elif closed_sig == -1 and cur_p <= max(prev_c, (prev_o + prev_c) / 2.0):
                sig = -1

        log_close = np.log(pd.to_numeric(tail["close"], errors="coerce").where(lambda s: s > 0, np.nan)).values
        calibrator = OUCalibrator()
        win = log_close[-min(40, len(log_close) - 1):]
        th, mu, sg = calibrator.calibrate(win)
        cur_z = calibrator.zscore(log_close[-1], mu, sg, th, sample_std=np.std(win))
        return {
            "signal": sig,
            "ou_z": round(float(cur_z), 3),
            "poll_status": poll_status,
            "vol_regime": vol_regime,
            "horizon_score": horizon_score,
        }


# Backward-compatible export alias
MeanReversionStrategy = OUMeanReversionStrategy

__all__ = ["OUMeanReversionStrategy", "MeanReversionStrategy"]
