# backend/app/analytics/user_strategies/static_strategies.py
"""
Rule-based static strategies with declared parameter spaces and state machines.
Includes:
  - DualHedgeStrategy
  - MeanReversionStrategy
  - BollingerBandStrategy
"""

import json
import math
import os
import numpy as np
import pandas as pd

from .base_strategy import StaticStrategy
from .indicators import (
    OUCalibrator,
    VolatilityModel,
    compute_adf_stat,
    compute_atr,
    compute_bollinger_features,
    compute_multi_horizon_comparator,
    compute_ou_features,
    compute_volatility_regime,
    KalmanPairEstimator,
)


class DualHedgeStrategy(StaticStrategy):
    """Dual-leg statistical hedging strategy with state-machine tracking.

    States:
      - FLAT: Standing by for entry z-score.
      - INITIAL: Single position open (e.g. LONG @ 100).
      - HEDGED: Adverse move opened dynamic hedge (LONG @ 100 + SHORT @ 99).
      - SOLO: Survivor position after cutting losing leg at loss threshold.
    """

    name = "dual_hedge"
    param_space = {
        "zscore_entry": (1.2, 2.5),
        "hedge_trigger_pct": (0.003, 0.015),
        "cut_losing_pct": (0.005, 0.025),
        "win_profit_pct": (0.003, 0.015),
        "take_profit_pct": (0.008, 0.035),
    }

    def __init__(
        self,
        zscore_entry: float = 1.8,
        hedge_trigger_pct: float = 0.008,
        cut_losing_pct: float = 0.012,
        win_profit_pct: float = 0.005,
        take_profit_pct: float = 0.015,
        mode: str = "adaptive",
    ):
        self.zscore_entry = zscore_entry
        self.hedge_trigger_pct = hedge_trigger_pct
        self.cut_losing_pct = cut_losing_pct
        self.win_profit_pct = win_profit_pct
        self.take_profit_pct = take_profit_pct
        self.mode = mode

        self._state = "FLAT"
        self.long_active = False
        self.short_active = False
        self.long_entry = 0.0
        self.short_entry = 0.0

        self.initial_direction = None
        self.initial_entry = 0.0
        self.survivor_peak = 0.0

        self._active_params = None

    @property
    def state(self) -> str:
        return self._state

    @property
    def net_position(self) -> float:
        pos = 0.0
        if self.long_active:
            pos += 1.0
        if self.short_active:
            pos -= 1.0
        return pos

    def _snapshot_params(self):
        self._active_params = {
            "zscore_entry": self.zscore_entry,
            "hedge_trigger_pct": self.hedge_trigger_pct,
            "cut_losing_pct": self.cut_losing_pct,
            "win_profit_pct": self.win_profit_pct,
            "take_profit_pct": self.take_profit_pct,
        }

    def _p(self, key: str) -> float:
        if self._active_params and key in self._active_params:
            return self._active_params[key]
        return getattr(self, key)

    def save_state(self, filepath: str):
        data = {
            "state": self._state,
            "long_active": self.long_active,
            "short_active": self.short_active,
            "long_entry": self.long_entry,
            "short_entry": self.short_entry,
            "initial_direction": self.initial_direction,
            "initial_entry": self.initial_entry,
            "survivor_peak": self.survivor_peak,
            "active_params": self._active_params,
        }
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

    def load_state(self, filepath: str) -> bool:
        if not os.path.exists(filepath):
            return False
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
            self._state = data.get("state", "FLAT")
            self.long_active = data.get("long_active", False)
            self.short_active = data.get("short_active", False)
            self.long_entry = data.get("long_entry", 0.0)
            self.short_entry = data.get("short_entry", 0.0)
            self.initial_direction = data.get("initial_direction", None)
            self.initial_entry = data.get("initial_entry", 0.0)
            self.survivor_peak = data.get("survivor_peak", 0.0)
            self._active_params = data.get("active_params", None)
            return True
        except Exception as e:
            print(f"[DualHedgeStrategy] Error loading state from {filepath}: {e}")
            return False

    def sync_from_broker(
        self,
        has_long: bool,
        long_entry: float,
        has_short: bool,
        short_entry: float,
    ):
        self.long_active = has_long
        self.long_entry = long_entry if has_long else 0.0
        self.short_active = has_short
        self.short_entry = short_entry if has_short else 0.0

        if has_long and has_short:
            self._state = "HEDGED"
            self._snapshot_params()
        elif has_long:
            if self._state in ["HEDGED", "SOLO"] or self.initial_direction == "SHORT":
                self._state = "SOLO"
            else:
                self._state = "INITIAL"
                self.initial_direction = "LONG"
                self.initial_entry = long_entry
            self._snapshot_params()
        elif has_short:
            if self._state in ["HEDGED", "SOLO"] or self.initial_direction == "LONG":
                self._state = "SOLO"
            else:
                self._state = "INITIAL"
                self.initial_direction = "SHORT"
                self.initial_entry = short_entry
            self._snapshot_params()
        else:
            self._state = "FLAT"
            self.initial_direction = None
            self.initial_entry = 0.0
            self.survivor_peak = 0.0
            self._active_params = None

    def tick(self, price: float, features: dict) -> list:
        actions = []
        if price <= 0:
            return actions

        z = features.get("ou_zscore", 0.0)
        vol = features.get("ewma_vol", 0.01)

        z_entry = self._p("zscore_entry")
        trig = self._p("hedge_trigger_pct")
        cut = self._p("cut_losing_pct")
        win = self._p("win_profit_pct")
        tp = self._p("take_profit_pct")

        if self.mode == "adaptive":
            trig = max(trig, 0.5 * vol)
            cut = max(cut, 0.8 * vol)
            win = max(win, 0.4 * vol)
            tp = max(tp, 1.2 * vol)

        if self._state == "FLAT":
            if z <= -z_entry:
                self.long_active, self.long_entry = True, price
                self.initial_direction, self.initial_entry = "LONG", price
                self._state = "INITIAL"
                self._snapshot_params()
                actions.append("OPEN_LONG")
            elif z >= z_entry:
                self.short_active, self.short_entry = True, price
                self.initial_direction, self.initial_entry = "SHORT", price
                self._state = "INITIAL"
                self._snapshot_params()
                actions.append("OPEN_SHORT")

        elif self._state == "INITIAL":
            if self.long_active:
                pnl = (price - self.long_entry) / self.long_entry
                if pnl >= tp:
                    self.long_active = False
                    self._state, self._active_params = "FLAT", None
                    actions.append("CLOSE_LONG")
                elif pnl <= -trig:
                    self.short_active, self.short_entry = True, price
                    self._state = "HEDGED"
                    actions.append("OPEN_SHORT")
            elif self.short_active:
                pnl = (self.short_entry - price) / self.short_entry
                if pnl >= tp:
                    self.short_active = False
                    self._state, self._active_params = "FLAT", None
                    actions.append("CLOSE_SHORT")
                elif pnl <= -trig:
                    self.long_active, self.long_entry = True, price
                    self._state = "HEDGED"
                    actions.append("OPEN_LONG")

        elif self._state == "HEDGED":
            long_pnl = (price - self.long_entry) / self.long_entry
            short_pnl = (self.short_entry - price) / self.short_entry

            # Rule A: Long is winning, Short is losing -> CUT SHORT, KEEP LONG!
            if long_pnl >= win and short_pnl <= -cut:
                self.short_active = False
                self._state = "SOLO"
                self.survivor_peak = price
                actions.append("CLOSE_SHORT")
            # Rule B: Short is winning, Long is losing -> CUT LONG, KEEP SHORT!
            elif short_pnl >= win and long_pnl <= -cut:
                self.long_active = False
                self._state = "SOLO"
                self.survivor_peak = price
                actions.append("CLOSE_LONG")
            # Safety Guard: If total hedge loss exceeds threshold, close both
            elif (long_pnl + short_pnl) < -2 * cut:
                self.long_active = False
                self.short_active = False
                self._state, self._active_params = "FLAT", None
                actions.append("CLOSE_LONG")
                actions.append("CLOSE_SHORT")

        elif self._state == "SOLO":
            if self.long_active:
                self.survivor_peak = max(self.survivor_peak, price)
                pnl = (price - self.long_entry) / self.long_entry
                dd_from_peak = (
                    (self.survivor_peak - price) / self.survivor_peak
                    if self.survivor_peak > 0
                    else 0.0
                )

                if pnl >= tp or z >= 0.0 or dd_from_peak >= win or pnl <= -cut:
                    self.long_active = False
                    self._state, self._active_params = "FLAT", None
                    actions.append("CLOSE_LONG")
            elif self.short_active:
                if self.survivor_peak == 0.0:
                    self.survivor_peak = price
                else:
                    self.survivor_peak = min(self.survivor_peak, price)
                pnl = (self.short_entry - price) / self.short_entry
                dd_from_peak = (
                    (price - self.survivor_peak) / self.survivor_peak
                    if self.survivor_peak > 0
                    else 0.0
                )

                if pnl >= tp or z <= 0.0 or dd_from_peak >= win or pnl <= -cut:
                    self.short_active = False
                    self._state, self._active_params = "FLAT", None
                    actions.append("CLOSE_SHORT")

        return actions

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        df = compute_ou_features(data.copy())

        if "ewma_vol" not in df.columns:
            df["ewma_vol"] = VolatilityModel.ewma(
                df["close"].pct_change(), span=20
            )

        signals = pd.Series(0.0, index=df.index)

        for i in range(len(df)):
            price = df["close"].iloc[i]
            features = {
                "ou_zscore": (
                    df["ou_zscore"].iloc[i]
                    if not pd.isna(df["ou_zscore"].iloc[i])
                    else 0.0
                ),
                "ewma_vol": (
                    df["ewma_vol"].iloc[i]
                    if not pd.isna(df["ewma_vol"].iloc[i])
                    else 0.01
                ),
            }
            self.tick(price, features)
            signals.iloc[i] = self.net_position

        return signals


class MeanReversionStrategy(StaticStrategy):
    """Pure Ornstein-Uhlenbeck z-score mean reversion strategy."""

    name = "mean_reversion"
    param_space = {
        "zscore_entry": (1.5, 2.5),
        "zscore_exit": (0.0, 0.5),
        "stop_loss_mult": (1.5, 3.5),
    }

    def __init__(
        self,
        zscore_entry: float = 2.0,
        zscore_exit: float = 0.0,
        stop_loss_mult: float = 2.5,
        mode: str = "adaptive",
    ):
        self.zscore_entry = zscore_entry
        self.zscore_exit = zscore_exit
        self.stop_loss_mult = stop_loss_mult
        self.mode = mode

        self._state = "FLAT"
        self.position = 0.0
        self.entry_price = 0.0
        self._active = None

    @property
    def state(self) -> str:
        return self._state

    @property
    def net_position(self) -> float:
        return self.position

    def _snapshot(self):
        self._active = {
            "zscore_entry": self.zscore_entry,
            "zscore_exit": self.zscore_exit,
            "stop_loss_mult": self.stop_loss_mult,
        }

    def _p(self, key: str) -> float:
        return self._active[key] if self._active else getattr(self, key)

    def tick(self, price: float, features: dict) -> list:
        actions = []
        if price <= 0:
            return actions

        z = features.get("ou_zscore", 0.0)
        vol = features.get("ewma_vol", 0.01)

        z_entry = self._p("zscore_entry")
        z_exit = self._p("zscore_exit")
        stop_mult = self._p("stop_loss_mult")

        if self._state == "FLAT":
            if z <= -z_entry:
                self.position, self.entry_price = 1.0, price
                self._state = "IN_POSITION"
                self._snapshot()
                actions.append("OPEN_LONG")
            elif z >= z_entry:
                self.position, self.entry_price = -1.0, price
                self._state = "IN_POSITION"
                self._snapshot()
                actions.append("OPEN_SHORT")

        elif self._state == "IN_POSITION":
            pnl = (price - self.entry_price) / self.entry_price * self.position
            stop_dist = stop_mult * vol

            if self.position > 0:
                if z >= z_exit or pnl < -stop_dist:
                    self.position, self._state, self._active = 0.0, "FLAT", None
                    actions.append("CLOSE_LONG")
            elif self.position < 0:
                if z <= -z_exit or pnl < -stop_dist:
                    self.position, self._state, self._active = 0.0, "FLAT", None
                    actions.append("CLOSE_SHORT")

        return actions

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        df = compute_ou_features(data.copy())
        if "ewma_vol" not in df.columns:
            df["ewma_vol"] = VolatilityModel.ewma(
                df["close"].pct_change(), span=20
            )

        signals = pd.Series(0.0, index=df.index)
        for i in range(len(df)):
            feats = {
                "ou_zscore": df["ou_zscore"].iloc[i],
                "ewma_vol": df["ewma_vol"].iloc[i],
            }
            self.tick(df["close"].iloc[i], feats)
            signals.iloc[i] = self.net_position

        return signals


class BollingerBandStrategy(StaticStrategy):
    """Bollinger Bands + RSI strategy with volatility regime adaptation."""

    name = "bollinger_bands"
    param_space = {
        "bb_std_mult": (1.5, 2.5),
        "rsi_oversold": (25.0, 40.0),
        "rsi_overbought": (60.0, 75.0),
        "vol_stop_mult": (1.5, 3.5),
    }

    def __init__(
        self,
        bb_std_mult: float = 2.0,
        rsi_oversold: float = 35.0,
        rsi_overbought: float = 65.0,
        vol_stop_mult: float = 2.5,
        mode: str = "adaptive",
    ):
        self.bb_std_mult = bb_std_mult
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.vol_stop_mult = vol_stop_mult
        self.mode = mode

        self._state = "FLAT"
        self.position = 0.0
        self.entry_price = 0.0
        self._active = None
        self._vol = VolatilityModel()

    @property
    def state(self) -> str:
        return self._state

    @property
    def net_position(self) -> float:
        return self.position

    def _snapshot(self):
        self._active = {
            "bb_std_mult": self.bb_std_mult,
            "rsi_oversold": self.rsi_oversold,
            "rsi_overbought": self.rsi_overbought,
            "vol_stop_mult": self.vol_stop_mult,
        }

    def _p(self, key: str) -> float:
        return self._active[key] if self._active else getattr(self, key)

    def tick(self, price: float, features: dict) -> list:
        actions = []
        if price <= 0:
            return actions

        bb_upper = features.get(
            "bb_upper", features.get("bb_upper_20_2", float("nan"))
        )
        bb_lower = features.get(
            "bb_lower", features.get("bb_lower_20_2", float("nan"))
        )
        bb_middle = features.get("bb_middle", price)
        rsi = features.get("rsi_14", 50.0)
        vol_regime = features.get("volatility_regime", "STABLE")
        vol = features.get("ewma_vol", 0.01)

        rsi_oversold = self._p("rsi_oversold")
        rsi_overbought = self._p("rsi_overbought")
        stop_mult = self._p("vol_stop_mult")

        if self._state == "FLAT":
            if vol_regime == "SQUEEZE" and self.mode != "breakout":
                return actions

            is_breakout = (self.mode == "breakout") or (
                self.mode == "adaptive" and vol_regime == "EXPANDING"
            )
            is_mean_reversion = (self.mode == "mean_reversion") or (
                self.mode == "adaptive"
                and vol_regime in ["STABLE", "EXHAUSTION"]
            )

            if is_breakout:
                if bb_upper == bb_upper and price > bb_upper:
                    self.position, self.entry_price = 1.0, price
                    self._state = "IN_POSITION"
                    self._snapshot()
                    actions.append("OPEN_LONG")
                elif bb_lower == bb_lower and price < bb_lower:
                    self.position, self.entry_price = -1.0, price
                    self._state = "IN_POSITION"
                    self._snapshot()
                    actions.append("OPEN_SHORT")

            elif is_mean_reversion:
                if (
                    bb_lower == bb_lower
                    and price <= bb_lower
                    and rsi <= rsi_oversold
                ):
                    self.position, self.entry_price = 1.0, price
                    self._state = "IN_POSITION"
                    self._snapshot()
                    actions.append("OPEN_LONG")
                elif (
                    bb_upper == bb_upper
                    and price >= bb_upper
                    and rsi >= rsi_overbought
                ):
                    self.position, self.entry_price = -1.0, price
                    self._state = "IN_POSITION"
                    self._snapshot()
                    actions.append("OPEN_SHORT")

        elif self._state == "IN_POSITION":
            pnl = (price - self.entry_price) / self.entry_price * self.position
            stop_dist = stop_mult * vol

            hit_tp = (self.position > 0 and price >= bb_middle) or (
                self.position < 0 and price <= bb_middle
            )
            hit_sl = pnl < -stop_dist

            if hit_tp or hit_sl:
                closing = "CLOSE_LONG" if self.position > 0 else "CLOSE_SHORT"
                self.position, self._state, self._active = 0.0, "FLAT", None
                actions.append(closing)

        return actions

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        df = data.copy()
        if "bb_upper" not in df.columns:
            df = compute_bollinger_features(df, std_mult=self.bb_std_mult)
        if "atr_14" not in df.columns:
            df["atr_14"] = compute_atr(df)
        if "ewma_vol" not in df.columns:
            df["ewma_vol"] = self._vol.ewma(df["close"].pct_change(), span=20)
        if "volatility_regime" not in df.columns:
            df["volatility_regime"] = compute_volatility_regime(df)

        signals = pd.Series(0.0, index=df.index)
        for i in range(len(df)):
            feats = {
                "bb_upper": df["bb_upper"].iloc[i],
                "bb_lower": df["bb_lower"].iloc[i],
                "bb_middle": df["bb_middle"].iloc[i],
                "rsi_14": (
                    df["rsi_14"].iloc[i] if "rsi_14" in df.columns else 50.0
                ),
                "volatility_regime": df["volatility_regime"].iloc[i],
                "ewma_vol": df["ewma_vol"].iloc[i],
            }
            self.tick(df["close"].iloc[i], feats)
            signals.iloc[i] = self.net_position

        return signals


class VolumeExhaustionReversalStrategy(StaticStrategy):
    """High-Volume Climax Candle + Ornstein-Uhlenbeck (OU) Mean-Reversion Strategy.

    Symmetric reversion engine for Gold (XAUUSD H1) and US Stocks (H1):
      1. Climax Volume Surge: bar volume >= volume_multiple * prior rolling average
         volume (default 24-bar lookback on H1 = full 24h session cycle).
      2. Oversized Candle Filter: bar range (high - low) >= candle_atr_mult * prior ATR
         so ordinary small candles with noisy tick bursts are ignored.
      3. Two Exhaustion Confirmation Paths (symmetric LONG & SHORT):
         - Path A (1-bar rejection wick): climax candle itself prints >= wick_rejection_ratio
           (default 30%) rejection wick in the fade direction and closes off its extreme.
         - Path B (2-bar exhaustion): directional climax candle followed by a confirmation
           bar that fails to extend the extreme and closes opposite.
      4. Ornstein-Uhlenbeck (OU) Calibrator Detection:
         - Calibrates (theta, mu, sigma) on the pre-climax log-price window so the spike
           itself does not distort equilibrium or variance.
         - Confirms statistical overextension |ou_extreme_z| >= ou_zscore_entry, remaining
           reversion distance |ou_z| >= ou_min_remaining_z, and stationary reversion speed
           theta >= min_ou_theta (rejecting runaway trend breakouts).
      5. Smart Risk & OU Equilibrium Exits:
         - SL anchored outside the climax extreme (+ ATR buffer, capped at max_stop_atr_mult).
         - TP via ATR target, OU equilibrium exit (|ou_z| <= ou_zscore_exit once profitable),
           or half-life / max_holding_bars time stop.
    """

    name = "volume_exhaustion_reversal"
    description = (
        "High-Volume Tall Candle Climax Reversal with Ornstein-Uhlenbeck (OU) "
        "Calibrator Stretch/Stationarity Detection and Equilibrium Exits"
    )
    param_space = {
        "volume_lookback": (12, 48),
        "volume_multiple": (1.5, 4.0),
        "candle_atr_mult": (1.1, 3.0),
        "wick_rejection_ratio": (0.20, 0.50),
        "ou_lookback": (24, 72),
        "ou_zscore_entry": (1.3, 3.0),
        "ou_zscore_exit": (0.05, 0.45),
        "stop_atr_mult": (1.0, 2.8),
        "target_atr_mult": (1.8, 5.0),
        "max_holding_bars": (4, 30),
    }

    def __init__(
        self,
        volume_lookback: int = 24,
        volume_multiple: float = 1.70,
        candle_atr_mult: float = 1.45,
        wick_rejection_ratio: float = 0.35,
        ou_lookback: int = 48,
        ou_zscore_entry: float = 1.75,
        ou_min_remaining_z: float = 0.15,
        ou_zscore_exit: float = 0.15,
        min_ou_theta: float = 0.010,
        stop_atr_mult: float = 1.6,
        max_stop_atr_mult: float = 2.6,
        target_atr_mult: float = 3.0,
        min_hold_bars_for_ou_exit: int = 2,
        min_profit_atr_ou_exit: float = 0.70,
        max_holding_bars: int = 12,
        news_veto_thresh: float = 0.40,
        cooldown_bars: int = 2,
        use_ou_filter: bool = True,
        block_on_cascade: bool = True,
        mode: str = "ou_climax",
        **kwargs,
    ):
        self.volume_lookback = max(5, int(volume_lookback))
        self.volume_multiple = float(volume_multiple)
        self.candle_atr_mult = float(candle_atr_mult)
        self.wick_rejection_ratio = float(np.clip(wick_rejection_ratio, 0.05, 0.80))
        self.ou_lookback = max(15, int(ou_lookback))
        self.ou_zscore_entry = float(ou_zscore_entry)
        self.ou_min_remaining_z = float(ou_min_remaining_z)
        self.ou_zscore_exit = float(ou_zscore_exit)
        self.min_ou_theta = float(min_ou_theta)
        self.stop_atr_mult = float(stop_atr_mult)
        self.max_stop_atr_mult = float(max(stop_atr_mult, max_stop_atr_mult))
        self.target_atr_mult = float(target_atr_mult)
        self.min_hold_bars_for_ou_exit = max(1, int(min_hold_bars_for_ou_exit))
        self.min_profit_atr_ou_exit = float(min_profit_atr_ou_exit)
        self.max_holding_bars = max(2, int(max_holding_bars))
        self.news_veto_thresh = float(news_veto_thresh)
        self.cooldown_bars = max(0, int(cooldown_bars))
        self.use_ou_filter = bool(use_ou_filter)
        self.block_on_cascade = bool(block_on_cascade)
        self.mode = mode

    @property
    def state(self) -> str:
        return "STATELESS_BAR_ENGINE"

    @property
    def net_position(self) -> float:
        return 0.0

    def tick(self, price: float, features: dict) -> list:
        raise NotImplementedError(
            "VolumeExhaustionReversalStrategy operates on OHLCV bars; use generate_signals() or evaluate_live_entry()."
        )

    @staticmethod
    def _normalise_ohlcv(data: pd.DataFrame) -> pd.DataFrame:
        df = data.copy()
        df.columns = [str(column).lower() for column in df.columns]
        if "volume" not in df.columns and "tick_volume" in df.columns:
            df["volume"] = df["tick_volume"]
        if "close" not in df.columns or "volume" not in df.columns:
            raise ValueError("Volume exhaustion requires 'close' and 'volume' (or 'tick_volume') columns.")
        for column in ("open", "high", "low"):
            if column not in df.columns:
                df[column] = df["close"]
            else:
                df[column] = pd.to_numeric(df[column], errors="coerce").fillna(
                    pd.to_numeric(df["close"], errors="coerce")
                )
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
        return df

    def _detect_climax_setup(
        self,
        i: int,
        opens: np.ndarray,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        vols: np.ndarray,
        prior_avg_vol: np.ndarray,
        prior_atr: np.ndarray,
        log_close: np.ndarray,
        log_high: np.ndarray,
        log_low: np.ndarray,
        calibrator: OUCalibrator,
    ) -> dict:
        """Inspect bar `i` for either 1-bar wick climax or 2-bar exhaustion, then apply OU Calibrator."""
        empty = {
            "candidate": 0,
            "setup_type": "NONE",
            "surge_mult": 0.0,
            "candle_atr_ratio": 0.0,
            "wick_ratio": 0.0,
            "ou_z": 0.0,
            "ou_extreme_z": 0.0,
            "ou_theta": 0.0,
            "ou_half_life": float("nan"),
            "ou_mu": 0.0,
            "climax_extreme": 0.0,
        }
        if i < 2:
            return empty

        cur_o, cur_h, cur_l, cur_c, cur_v = opens[i], highs[i], lows[i], closes[i], vols[i]
        prev_o, prev_h, prev_l, prev_c, prev_v = opens[i - 1], highs[i - 1], lows[i - 1], closes[i - 1], vols[i - 1]
        cur_rng = max(cur_h - cur_l, 0.0)
        prev_rng = max(prev_h - prev_l, 0.0)

        candidate = 0
        setup_type = "NONE"
        climax_idx = i
        surge_mult = 0.0
        candle_atr_ratio = 0.0
        wick_ratio = 0.0
        climax_extreme = cur_c

        # Path A: 1-Bar High-Volume Tall Candle with Rejection Wick (bar `i` itself)
        avg_v_cur = prior_avg_vol[i]
        atr_ref_cur = prior_atr[i]
        if (
            np.isfinite(avg_v_cur)
            and avg_v_cur > 0.0
            and np.isfinite(atr_ref_cur)
            and atr_ref_cur > 0.0
            and cur_rng > 1e-12
        ):
            v_mult_cur = cur_v / avg_v_cur
            c_atr_cur = cur_rng / atr_ref_cur
            if v_mult_cur >= self.volume_multiple and c_atr_cur >= self.candle_atr_mult:
                upper_wick = (cur_h - max(cur_o, cur_c)) / cur_rng
                lower_wick = (min(cur_o, cur_c) - cur_l) / cur_rng
                close_pos = (cur_c - cur_l) / cur_rng
                # Upside blow-off spike rejected off the high (pin-bar closes bearish) -> SHORT reversion
                if (
                    upper_wick >= self.wick_rejection_ratio
                    and upper_wick > lower_wick
                    and cur_h > prev_h
                    and close_pos <= 0.35
                    and cur_c <= cur_o
                ):
                    candidate = -1
                    setup_type = "WICK_CLIMAX_SHORT"
                    climax_idx = i
                    surge_mult = float(v_mult_cur)
                    candle_atr_ratio = float(c_atr_cur)
                    wick_ratio = float(upper_wick)
                    climax_extreme = float(cur_h)
                # Downside capitulation flush rejected off the low (pin-bar closes bullish) -> LONG reversion
                elif (
                    lower_wick >= self.wick_rejection_ratio
                    and lower_wick > upper_wick
                    and cur_l < prev_l
                    and close_pos >= 0.65
                    and cur_c >= cur_o
                ):
                    candidate = 1
                    setup_type = "WICK_CLIMAX_LONG"
                    climax_idx = i
                    surge_mult = float(v_mult_cur)
                    candle_atr_ratio = float(c_atr_cur)
                    wick_ratio = float(lower_wick)
                    climax_extreme = float(cur_l)

        # Path B: 2-Bar Climax Exhaustion (bar `i-1` was tall high-vol directional bar; bar `i` fails & reverses)
        if candidate == 0:
            avg_v_prev = prior_avg_vol[i - 1]
            atr_ref_prev = prior_atr[i - 1]
            if (
                np.isfinite(avg_v_prev)
                and avg_v_prev > 0.0
                and np.isfinite(atr_ref_prev)
                and atr_ref_prev > 0.0
                and prev_rng > 1e-12
            ):
                v_mult_prev = prev_v / avg_v_prev
                c_atr_prev = prev_rng / atr_ref_prev
                if v_mult_prev >= self.volume_multiple and c_atr_prev >= self.candle_atr_mult:
                    # Buyer climax on bar `i-1`, exhaustion confirmation on bar `i` -> SHORT
                    if prev_c > prev_o and cur_h <= prev_h and cur_c < cur_o:
                        candidate = -1
                        setup_type = "2BAR_EXHAUSTION_SHORT"
                        climax_idx = i - 1
                        surge_mult = float(v_mult_prev)
                        candle_atr_ratio = float(c_atr_prev)
                        wick_ratio = float((prev_h - max(prev_o, prev_c)) / prev_rng)
                        climax_extreme = float(prev_h)
                    # Seller climax on bar `i-1`, exhaustion confirmation on bar `i` -> LONG
                    elif prev_c < prev_o and cur_l >= prev_l and cur_c > cur_o:
                        candidate = 1
                        setup_type = "2BAR_EXHAUSTION_LONG"
                        climax_idx = i - 1
                        surge_mult = float(v_mult_prev)
                        candle_atr_ratio = float(c_atr_prev)
                        wick_ratio = float((min(prev_o, prev_c) - prev_l) / prev_rng)
                        climax_extreme = float(prev_l)

        if candidate == 0:
            return empty

        # OU Calibrator Stretch & Stationarity Confirmation on pre-climax log-price window
        win_start = max(0, climax_idx - self.ou_lookback)
        pre_win = log_close[win_start:climax_idx]
        pre_win = pre_win[np.isfinite(pre_win)]
        if len(pre_win) < 15 or not np.isfinite(log_close[i]):
            if self.use_ou_filter:
                return empty
            return {
                **empty,
                "candidate": candidate,
                "setup_type": setup_type,
                "surge_mult": surge_mult,
                "candle_atr_ratio": candle_atr_ratio,
                "wick_ratio": wick_ratio,
                "climax_extreme": climax_extreme,
            }

        theta, mu, sigma = calibrator.calibrate(pre_win)
        sample_mean = float(np.mean(pre_win))
        sample_std = float(np.std(pre_win))
        # Clamp OLS mu within 1.5 sigma of window mean to prevent small-theta a/theta extrapolation skew
        mu = float(np.clip(mu, sample_mean - 1.5 * sample_std, sample_mean + 1.5 * sample_std))
        z_cur = float(calibrator.zscore(log_close[i], mu, sigma, theta, sample_std=sample_std))
        z_climax_c = float(calibrator.zscore(log_close[climax_idx], mu, sigma, theta, sample_std=sample_std))
        if candidate == -1:
            z_climax_ext = float(calibrator.zscore(log_high[climax_idx], mu, sigma, theta, sample_std=sample_std))
            extreme_z = max(z_climax_c, z_climax_ext)
            ou_pass = (
                theta >= self.min_ou_theta
                and extreme_z >= self.ou_zscore_entry
                and z_cur >= self.ou_min_remaining_z
            )
        else:
            z_climax_ext = float(calibrator.zscore(log_low[climax_idx], mu, sigma, theta, sample_std=sample_std))
            extreme_z = min(z_climax_c, z_climax_ext)
            ou_pass = (
                theta >= self.min_ou_theta
                and extreme_z <= -self.ou_zscore_entry
                and z_cur <= -self.ou_min_remaining_z
            )

        half_life = float(math.log(2.0) / theta) if theta > 1e-6 else float("nan")
        if self.use_ou_filter and not ou_pass:
            return {
                "candidate": 0,
                "setup_type": f"OU_FILTERED_{setup_type}",
                "surge_mult": surge_mult,
                "candle_atr_ratio": candle_atr_ratio,
                "wick_ratio": wick_ratio,
                "ou_z": z_cur,
                "ou_extreme_z": extreme_z,
                "ou_theta": float(theta),
                "ou_half_life": half_life,
                "ou_mu": float(mu),
                "climax_extreme": climax_extreme,
            }

        return {
            "candidate": candidate,
            "setup_type": setup_type,
            "surge_mult": surge_mult,
            "candle_atr_ratio": candle_atr_ratio,
            "wick_ratio": wick_ratio,
            "ou_z": z_cur,
            "ou_extreme_z": extreme_z,
            "ou_theta": float(theta),
            "ou_half_life": half_life,
            "ou_mu": float(mu),
            "climax_extreme": climax_extreme,
        }

    def generate_signals(
        self,
        data: pd.DataFrame,
        h1_df: pd.DataFrame = None,
        mh_df: pd.DataFrame = None,
        news_score: float = 0.0,
        live_entry_only: bool = False,
    ) -> pd.Series:
        df = self._normalise_ohlcv(data)
        n = len(df)
        signals = pd.Series(0.0, index=df.index)
        if n <= self.volume_lookback + 1:
            return signals

        atr = compute_atr(df, period=14).bfill()
        prior_atr = atr.shift(1).bfill().values
        # Strictly prior volume rolling baseline (no look-ahead)
        prior_avg_vol = (
            df["volume"].shift(1).rolling(self.volume_lookback, min_periods=self.volume_lookback).mean().values
        )

        opens = df["open"].values.astype(float)
        highs = df["high"].values.astype(float)
        lows = df["low"].values.astype(float)
        closes = df["close"].values.astype(float)
        vols = df["volume"].values.astype(float)

        log_close = np.log(np.where(closes > 0, closes, np.nan))
        log_high = np.log(np.where(highs > 0, highs, np.nan))
        log_low = np.log(np.where(lows > 0, lows, np.nan))

        if self.block_on_cascade and n >= 50:
            mh = mh_df if (mh_df is not None and len(mh_df) == n) else compute_multi_horizon_comparator(df, h1_df=h1_df)
            bull_casc = mh["bull_cascade"].values if "bull_cascade" in mh.columns else np.zeros(n, dtype=bool)
            bear_casc = mh["bear_cascade"].values if "bear_cascade" in mh.columns else np.zeros(n, dtype=bool)
        else:
            bull_casc = np.zeros(n, dtype=bool)
            bear_casc = np.zeros(n, dtype=bool)

        sent_series = (
            pd.to_numeric(df["sentiment_score"], errors="coerce").fillna(news_score).values
            if "sentiment_score" in df.columns
            else np.full(n, float(news_score))
        )

        calibrator = OUCalibrator()
        position = 0.0
        entry_price = stop_price = target_price = 0.0
        bars_held = 0
        trade_max_bars = self.max_holding_bars
        cooldown_remaining = 0
        last_stopped_dir = 0

        start_idx = (n - 1) if live_entry_only else 2
        for i in range(start_idx, n):
            price = closes[i]
            cur_atr = float(atr.iloc[i]) if pd.notna(atr.iloc[i]) else 0.0

            if position != 0.0:
                bars_held += 1
                # Current rolling OU Z-score for equilibrium exit
                win_start = max(0, i - self.ou_lookback)
                cur_win = log_close[win_start : i + 1]
                cur_win = cur_win[np.isfinite(cur_win)]
                if len(cur_win) >= 15 and np.isfinite(log_close[i]):
                    th_c, mu_c, sg_c = calibrator.calibrate(cur_win)
                    cw_mean = float(np.mean(cur_win))
                    cw_std = float(np.std(cur_win))
                    mu_c = float(np.clip(mu_c, cw_mean - 1.5 * cw_std, cw_mean + 1.5 * cw_std))
                    z_now = float(calibrator.zscore(log_close[i], mu_c, sg_c, th_c, sample_std=cw_std))
                else:
                    z_now = 0.0

                if position > 0.0:
                    hit_stop = lows[i] <= stop_price
                    hit_tp = highs[i] >= target_price
                    hit_ou_eq = (
                        self.use_ou_filter
                        and bars_held >= self.min_hold_bars_for_ou_exit
                        and cur_atr > 0
                        and (price - entry_price) >= (self.min_profit_atr_ou_exit * cur_atr)
                        and z_now >= -self.ou_zscore_exit
                    )
                    hit_time = bars_held >= trade_max_bars
                else:
                    hit_stop = highs[i] >= stop_price
                    hit_tp = lows[i] <= target_price
                    hit_ou_eq = (
                        self.use_ou_filter
                        and bars_held >= self.min_hold_bars_for_ou_exit
                        and cur_atr > 0
                        and (entry_price - price) >= (self.min_profit_atr_ou_exit * cur_atr)
                        and z_now <= self.ou_zscore_exit
                    )
                    hit_time = bars_held >= trade_max_bars

                if hit_stop or hit_tp or hit_ou_eq or hit_time:
                    if hit_stop:
                        cooldown_remaining = self.cooldown_bars
                        last_stopped_dir = 1 if position > 0.0 else -1
                    position = 0.0
                    entry_price = stop_price = target_price = 0.0
                    bars_held = 0

            if position == 0.0 and cooldown_remaining > 0:
                cooldown_remaining -= 1

            if position == 0.0 and cur_atr > 0.0:
                det = self._detect_climax_setup(
                    i=i,
                    opens=opens,
                    highs=highs,
                    lows=lows,
                    closes=closes,
                    vols=vols,
                    prior_avg_vol=prior_avg_vol,
                    prior_atr=prior_atr,
                    log_close=log_close,
                    log_high=log_high,
                    log_low=log_low,
                    calibrator=calibrator,
                )
                cand = int(det["candidate"])
                cur_news = float(sent_series[i])
                if cand == 1:
                    allowed = (
                        not (cooldown_remaining > 0 and last_stopped_dir == 1)
                        and (not bear_casc[i])
                        and (cur_news > -self.news_veto_thresh)
                    )
                    if allowed:
                        position = 1.0
                        entry_price = price
                        climax_sl_dist = abs(entry_price - det["climax_extreme"]) + (0.35 * cur_atr)
                        sl_dist = float(np.clip(
                            max(self.stop_atr_mult * cur_atr, climax_sl_dist),
                            self.stop_atr_mult * cur_atr,
                            self.max_stop_atr_mult * cur_atr,
                        ))
                        stop_price = entry_price - sl_dist
                        target_price = entry_price + (self.target_atr_mult * cur_atr)
                        bars_held = 0
                        hl = det["ou_half_life"]
                        trade_max_bars = (
                            int(np.clip(2.0 * hl, 4, self.max_holding_bars))
                            if np.isfinite(hl)
                            else self.max_holding_bars
                        )
                elif cand == -1:
                    allowed = (
                        not (cooldown_remaining > 0 and last_stopped_dir == -1)
                        and (not bull_casc[i])
                        and (cur_news < self.news_veto_thresh)
                    )
                    if allowed:
                        position = -1.0
                        entry_price = price
                        climax_sl_dist = abs(det["climax_extreme"] - entry_price) + (0.35 * cur_atr)
                        sl_dist = float(np.clip(
                            max(self.stop_atr_mult * cur_atr, climax_sl_dist),
                            self.stop_atr_mult * cur_atr,
                            self.max_stop_atr_mult * cur_atr,
                        ))
                        stop_price = entry_price + sl_dist
                        target_price = entry_price - (self.target_atr_mult * cur_atr)
                        bars_held = 0
                        hl = det["ou_half_life"]
                        trade_max_bars = (
                            int(np.clip(2.0 * hl, 4, self.max_holding_bars))
                            if np.isfinite(hl)
                            else self.max_holding_bars
                        )

            signals.iloc[i] = position

        return signals

    def evaluate_live_entry(
        self,
        data: pd.DataFrame,
        h1_df: pd.DataFrame = None,
        news_score: float = 0.0,
    ) -> dict:
        """Evaluate the most recent closed bar for live MT5 execution with full OU & climax telemetry."""
        df = self._normalise_ohlcv(data)
        n = len(df)
        default_res = {
            "signal": 0,
            "setup_type": "NONE",
            "surge_mult": 0.0,
            "candle_atr_ratio": 0.0,
            "wick_ratio": 0.0,
            "ou_z": 0.0,
            "ou_extreme_z": 0.0,
            "ou_theta": 0.0,
            "ou_half_life": 0.0,
            "ou_mu_price": 0.0,
            "climax_extreme": 0.0,
            "poll_status": "NEUTRAL_RANGE",
            "vol_regime": "NORMAL",
            "horizon_score": 0,
        }
        if n <= self.volume_lookback + 2:
            return default_res

        tail = df.iloc[-min(n, max(120, self.ou_lookback + self.volume_lookback + 20)):]
        m = len(tail)
        mh_live = compute_multi_horizon_comparator(tail, h1_df=h1_df) if m >= 50 else pd.DataFrame()
        poll_status = str(mh_live["poll_status"].iloc[-1]) if not mh_live.empty else "NEUTRAL_RANGE"
        vol_regime = str(mh_live["vol_regime_1h_1d"].iloc[-1]) if not mh_live.empty else "NORMAL"
        horizon_score = int(mh_live["horizon_score"].iloc[-1]) if not mh_live.empty else 0
        bull_casc = bool(mh_live["bull_cascade"].iloc[-1]) if (not mh_live.empty and "bull_cascade" in mh_live.columns) else False
        bear_casc = bool(mh_live["bear_cascade"].iloc[-1]) if (not mh_live.empty and "bear_cascade" in mh_live.columns) else False

        atr = compute_atr(tail, period=14).bfill()
        prior_atr = atr.shift(1).bfill().values
        prior_avg_vol = (
            tail["volume"].shift(1).rolling(self.volume_lookback, min_periods=self.volume_lookback).mean().values
        )

        opens = tail["open"].values.astype(float)
        highs = tail["high"].values.astype(float)
        lows = tail["low"].values.astype(float)
        closes = tail["close"].values.astype(float)
        vols = tail["volume"].values.astype(float)
        log_close = np.log(np.where(closes > 0, closes, np.nan))
        log_high = np.log(np.where(highs > 0, highs, np.nan))
        log_low = np.log(np.where(lows > 0, lows, np.nan))

        calibrator = OUCalibrator()
        det = self._detect_climax_setup(
            i=m - 1,
            opens=opens,
            highs=highs,
            lows=lows,
            closes=closes,
            vols=vols,
            prior_avg_vol=prior_avg_vol,
            prior_atr=prior_atr,
            log_close=log_close,
            log_high=log_high,
            log_low=log_low,
            calibrator=calibrator,
        )

        sig = int(det["candidate"])
        if sig == 1 and ((self.block_on_cascade and bear_casc) or news_score <= -self.news_veto_thresh):
            sig = 0
        elif sig == -1 and ((self.block_on_cascade and bull_casc) or news_score >= self.news_veto_thresh):
            sig = 0

        # Always report latest bar's volume surge, candle height ratio, and OU Z-score for dashboard telemetry
        cur_vol_ratio = (
            float(vols[-1] / prior_avg_vol[-1])
            if (np.isfinite(prior_avg_vol[-1]) and prior_avg_vol[-1] > 0)
            else 0.0
        )
        cur_candle_atr = (
            float((highs[-1] - lows[-1]) / prior_atr[-1])
            if (np.isfinite(prior_atr[-1]) and prior_atr[-1] > 0)
            else 0.0
        )
        cur_ou_z = float(det["ou_z"])
        cur_ou_theta = float(det["ou_theta"])
        cur_ou_mu = float(det["ou_mu"])
        cur_ou_hl = float(det["ou_half_life"]) if np.isfinite(det["ou_half_life"]) else 0.0
        if det["setup_type"] == "NONE":
            win = log_close[max(0, m - 1 - self.ou_lookback) : m]
            win = win[np.isfinite(win)]
            if len(win) >= 15 and np.isfinite(log_close[-1]):
                th, mu, sg = calibrator.calibrate(win)
                wm, ws = float(np.mean(win)), float(np.std(win))
                mu = float(np.clip(mu, wm - 1.5 * ws, wm + 1.5 * ws))
                cur_ou_z = float(calibrator.zscore(log_close[-1], mu, sg, th, sample_std=ws))
                cur_ou_theta = float(th)
                cur_ou_mu = float(mu)
                cur_ou_hl = float(math.log(2.0) / th) if th > 1e-6 else 0.0

        return {
            "signal": sig,
            "setup_type": det["setup_type"],
            "surge_mult": round(det["surge_mult"] if det["surge_mult"] > 0 else cur_vol_ratio, 2),
            "candle_atr_ratio": round(det["candle_atr_ratio"] if det["candle_atr_ratio"] > 0 else cur_candle_atr, 2),
            "wick_ratio": round(det["wick_ratio"], 3),
            "ou_z": round(cur_ou_z, 3),
            "ou_extreme_z": round(float(det["ou_extreme_z"]), 3),
            "ou_theta": round(cur_ou_theta, 4),
            "ou_half_life": round(cur_ou_hl, 2),
            "ou_mu_price": round(math.exp(cur_ou_mu), 4) if cur_ou_mu > 0 else 0.0,
            "climax_extreme": round(float(det["climax_extreme"]), 4),
            "poll_status": poll_status,
            "vol_regime": vol_regime,
            "horizon_score": horizon_score,
        }


class PairStatArbitrageStrategy(StaticStrategy):
    """Market-neutral, rolling hedge-ratio pairs strategy for backtesting.

    ``data`` must contain ``close`` for the traded (primary) leg and
    ``hedge_close`` for the hedge leg.  A rolling OLS fit on log prices builds
    a residual spread.  The strategy enters when that spread is unusually far
    from its own recent mean and exits on convergence, a wider stop, or a
    maximum holding period.  It returns dollar-neutral-ish *leg positions*,
    not a single-instrument signal, and is therefore deliberately excluded
    from the live strategy registry.
    """

    name = "pair_stat_arbitrage"
    param_space = {
        "lookback": (40, 252),
        "entry_zscore": (1.5, 3.5),
        "exit_zscore": (0.0, 1.0),
        "stop_zscore": (2.5, 5.0),
        "max_holding_bars": (5, 150),
        "min_correlation": (0.5, 0.95),
        "orderflow_lookback": (5, 100),
        "orderflow_threshold": (0.0, 0.75),
        "rebalance_on_drift": (0.0, 0.2),
        "max_adf_stat": (-4.0, -1.8),
    }

    def __init__(
        self,
        lookback: int = 60,
        entry_zscore: float = 2.0,
        exit_zscore: float = 0.5,
        stop_zscore: float = 3.5,
        max_holding_bars: int = 30,
        min_correlation: float = 0.7,
        orderflow_lookback: int = 20,
        orderflow_threshold: float = 0.05,
        rebalance_on_drift: float = 0.0,
        max_adf_stat: float = -2.2,
        use_dynamic_half_life: bool = True,
        scale_in: bool = True,
        estimator: str = "ols",
        mode: str = "backtest",
    ):
        self.lookback = int(lookback)
        self.entry_zscore = float(entry_zscore)
        self.exit_zscore = float(exit_zscore)
        self.stop_zscore = float(stop_zscore)
        self.max_holding_bars = int(max_holding_bars)
        self.min_correlation = float(min_correlation)
        self.orderflow_lookback = int(orderflow_lookback)
        self.orderflow_threshold = float(orderflow_threshold)
        self.rebalance_on_drift = float(rebalance_on_drift)
        self.max_adf_stat = float(max_adf_stat)
        self.use_dynamic_half_life = bool(use_dynamic_half_life)
        self.scale_in = bool(scale_in)
        self.estimator = str(estimator).lower()
        self.mode = mode

    @property
    def state(self) -> str:
        return "BACKTEST_ONLY"

    @property
    def net_position(self) -> float:
        return 0.0

    def tick(self, price: float, features: dict) -> list:
        raise NotImplementedError(
            "PairStatArbitrageStrategy needs two aligned price series; use generate_pair_positions()."
        )

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """Compatibility view: primary-leg positions only.

        Backtests must call :meth:`generate_pair_positions` to account for
        both legs and their transaction costs.
        """
        return self.generate_pair_positions(data)["primary_position"]

    def generate_pair_positions(self, data: pd.DataFrame) -> pd.DataFrame:
        required = {"close", "hedge_close", "volume", "hedge_volume"}
        missing = required.difference(data.columns)
        if missing:
            raise ValueError(
                "Pair stat-arbitrage requires aligned 'close' and 'hedge_close' columns "
                f"(missing: {', '.join(sorted(missing))})."
            )
        if self.lookback < 20:
            raise ValueError("lookback must be at least 20 bars.")
        if not 0 <= self.exit_zscore < self.entry_zscore < self.stop_zscore:
            raise ValueError("Require 0 <= exit_zscore < entry_zscore < stop_zscore.")
        if self.orderflow_lookback < 2:
            raise ValueError("orderflow_lookback must be at least 2 bars.")

        prices = data[["close", "hedge_close"]].astype(float).replace([np.inf, -np.inf], np.nan)
        valid = (prices["close"] > 0) & (prices["hedge_close"] > 0)
        primary_log = np.log(prices["close"].where(valid))
        hedge_log = np.log(prices["hedge_close"].where(valid))

        if "macro_beta" in data.columns and "macro_alpha" in data.columns:
            beta = data["macro_beta"].astype(float)
            alpha = data["macro_alpha"].astype(float)
            spread_mean = data.get("macro_spread_mean", pd.Series(0.0, index=data.index)).astype(float)
            spread_std = data.get("macro_spread_std", pd.Series(1.0, index=data.index)).astype(float).replace(0, np.nan)
            correlation = data.get("macro_correlation", pd.Series(1.0, index=data.index)).astype(float)
            spread = primary_log - alpha - beta * hedge_log
            zscore = (spread - spread_mean).div(spread_std)
        elif self.estimator == "kalman":
            k_alpha, k_beta, k_spread, k_std, k_z = KalmanPairEstimator().fit_series(
                primary_log.values, hedge_log.values
            )
            beta = pd.Series(k_beta, index=data.index)
            alpha = pd.Series(k_alpha, index=data.index)
            spread = pd.Series(k_spread, index=data.index)
            spread_std = pd.Series(k_std, index=data.index)
            zscore = pd.Series(k_z, index=data.index)
            correlation = primary_log.rolling(self.lookback, min_periods=self.lookback).corr(hedge_log)
        else:
            # beta is the rolling OLS slope of primary log-price on hedge log-price.
            hedge_var = hedge_log.rolling(self.lookback, min_periods=self.lookback).var()
            beta = primary_log.rolling(self.lookback, min_periods=self.lookback).cov(hedge_log).div(hedge_var)
            alpha = primary_log.rolling(self.lookback, min_periods=self.lookback).mean() - beta * hedge_log.rolling(self.lookback, min_periods=self.lookback).mean()
            spread = primary_log - alpha - beta * hedge_log
            spread_mean = spread.rolling(self.lookback, min_periods=self.lookback).mean()
            spread_std = spread.rolling(self.lookback, min_periods=self.lookback).std().replace(0, np.nan)
            zscore = (spread - spread_mean).div(spread_std)
            correlation = primary_log.rolling(self.lookback, min_periods=self.lookback).corr(hedge_log)

        # Microstructure signed volume imbalance proxy
        def signed_volume_imbalance(close_col: str, volume_col: str, prefix: str) -> pd.Series:
            close = data[close_col].astype(float)
            volume = data[volume_col].astype(float).clip(lower=0).fillna(0.0)
            high = data.get(f"{prefix}high", close).astype(float)
            low = data.get(f"{prefix}low", close).astype(float)
            bar_range = (high - low).replace(0, np.nan)
            close_location = ((2.0 * close - high - low) / bar_range).clip(-1.0, 1.0)
            fallback_direction = np.sign(close.diff()).fillna(0.0)
            signed_volume = volume * close_location.fillna(fallback_direction)
            return signed_volume.rolling(
                self.orderflow_lookback, min_periods=self.orderflow_lookback
            ).sum().div(
                volume.rolling(self.orderflow_lookback, min_periods=self.orderflow_lookback)
                .sum().replace(0, np.nan)
            )

        primary_orderflow = signed_volume_imbalance("close", "volume", "")
        hedge_orderflow = signed_volume_imbalance("hedge_close", "hedge_volume", "hedge_")
        relative_orderflow = primary_orderflow - hedge_orderflow

        macro_adf = data.get("macro_adf_stat", pd.Series(np.nan, index=data.index))
        macro_hl = data.get("macro_half_life", pd.Series(np.nan, index=data.index))

        primary_position = pd.Series(0.0, index=data.index)
        hedge_position = pd.Series(0.0, index=data.index)
        active_hedge_ratios = pd.Series(0.0, index=data.index)
        signal_reasons = pd.Series("", index=data.index)
        position = 0.0
        active_beta = 0.0
        bars_held = 0
        trade_max_bars = self.max_holding_bars

        scale_step = 0.6  # additional zscore required to scale into full size

        for i in range(len(data)):
            z = zscore.iloc[i]
            hedge_ratio = beta.iloc[i]
            corr = correlation.iloc[i]
            flow = relative_orderflow.iloc[i]
            ready = pd.notna(z) and pd.notna(hedge_ratio) and pd.notna(corr) and hedge_ratio > 0

            # ADF stationarity check: reject entry if spread is non-stationary
            adf_val = macro_adf.iloc[i] if i < len(macro_adf) else np.nan
            is_stationary = (adf_val <= self.max_adf_stat) if pd.notna(adf_val) else True

            # Dynamic half-life max holding duration
            hl_val = macro_hl.iloc[i] if i < len(macro_hl) else np.nan

            if abs(position) > 1e-6:
                bars_held += 1
                exit_trigger = None

                if not ready:
                    exit_trigger = "REGIME_INVALID"
                elif abs(z) >= self.stop_zscore:
                    exit_trigger = "STOP_LOSS"
                elif bars_held >= trade_max_bars:
                    exit_trigger = "HALF_LIFE_EXPIRED" if trade_max_bars != self.max_holding_bars else "MAX_HOLDING"
                # Full target reversion: cross 0.0 line
                elif (position > 0 and z >= 0.0) or (position < 0 and z <= 0.0):
                    exit_trigger = "TARGET_REVERSION"

                if exit_trigger is not None:
                    position = 0.0
                    bars_held = 0
                    signal_reasons.iloc[i] = exit_trigger
                    active_beta = 0.0
                else:
                    # Partial take-profit when reaching exit_zscore (e.g. 0.5)
                    if self.scale_in and abs(position) > 0.55 and abs(z) <= self.exit_zscore:
                        position = np.sign(position) * 0.5
                        signal_reasons.iloc[i] = "PARTIAL_TP_50%"

                    # Scale-in: add remaining 50% if divergence extends further
                    elif self.scale_in and abs(position) <= 0.55:
                        if position < 0 and z >= (self.entry_zscore + scale_step) and flow <= -self.orderflow_threshold:
                            position = -1.0
                            signal_reasons.iloc[i] = "SCALE_IN_SHORT_L2"
                        elif position > 0 and z <= -(self.entry_zscore + scale_step) and flow >= self.orderflow_threshold:
                            position = 1.0
                            signal_reasons.iloc[i] = "SCALE_IN_LONG_L2"

                    # Hedge ratio drift rebalancing
                    if self.rebalance_on_drift > 0 and ready and active_beta > 0:
                        drift = abs(hedge_ratio - active_beta) / active_beta
                        if drift >= self.rebalance_on_drift:
                            active_beta = hedge_ratio
                            signal_reasons.iloc[i] = f"DRIFT_REBALANCE({drift:.1%})"

            elif ready and corr >= self.min_correlation and pd.notna(flow) and is_stationary:
                # Calculate trade max bars from half-life if available
                if self.use_dynamic_half_life and pd.notna(hl_val) and hl_val > 1:
                    trade_max_bars = int(np.clip(2.5 * hl_val, 12, self.max_holding_bars))
                else:
                    trade_max_bars = self.max_holding_bars

                # Level 1 Entry
                init_size = 0.5 if self.scale_in else 1.0
                if z >= self.entry_zscore and flow <= -self.orderflow_threshold:
                    position = -init_size  # short rich primary, long hedge
                    active_beta = hedge_ratio
                    bars_held = 0
                    signal_reasons.iloc[i] = "ENTRY_SHORT_L1" if self.scale_in else "ENTRY_SHORT_SPREAD"
                elif z <= -self.entry_zscore and flow >= self.orderflow_threshold:
                    position = init_size   # long cheap primary, short hedge
                    active_beta = hedge_ratio
                    bars_held = 0
                    signal_reasons.iloc[i] = "ENTRY_LONG_L1" if self.scale_in else "ENTRY_LONG_SPREAD"

            primary_position.iloc[i] = position
            hedge_position.iloc[i] = -position * active_beta if abs(position) > 1e-6 and ready else 0.0
            active_hedge_ratios.iloc[i] = active_beta

        return pd.DataFrame(
            {
                "primary_position": primary_position,
                "hedge_position": hedge_position,
                "hedge_ratio": beta,
                "active_hedge_ratio": active_hedge_ratios,
                "spread_zscore": zscore,
                "rolling_correlation": correlation,
                "primary_orderflow_proxy": primary_orderflow,
                "hedge_orderflow_proxy": hedge_orderflow,
                "relative_orderflow_proxy": relative_orderflow,
                "signal_reason": signal_reasons,
            },
            index=data.index,
        )


USER_STRATEGY_REGISTRY = {
    "dual_hedge": DualHedgeStrategy,
    "mean_reversion": MeanReversionStrategy,
    "bollinger_bands": BollingerBandStrategy,
}

# Backtest-only strategies must be explicitly added here, so creating one
# cannot accidentally activate direct MT5 order execution.
BACKTEST_STRATEGY_REGISTRY = {
    "volume_exhaustion_reversal": VolumeExhaustionReversalStrategy,
    "pair_stat_arbitrage": PairStatArbitrageStrategy,
}
