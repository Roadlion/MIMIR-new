# bong_strats/strategies/mean_reversion/climax_m5_snapback.py
"""
MTF H1-Climax -> M5 Top-of-Hour Liquidity Snapback Strategy (`climax_m5_snapback`)
==================================================================================
Codifies the high-probability Book 1 (High-Volatility) snapback edge observed on
Gold (XAUUSD) and high-vol commodities/proxies:

1. H1 Climax Setup (completed prior H1 bar):
   - Tall candle: H1 range >= h1_range_atr_mult * prior H1 ATR(14)  (default 1.40x)
   - High volume: H1 volume >= h1_volume_mult * prior 24h avg vol   (default 1.30x)
   - Extreme stretch:
       * SHORT setup: H1 closed bullish AND (H1 RSI >= 70 OR H1 OU Z >= +1.8)
       * LONG setup : H1 closed bearish AND (H1 RSI <= 30 OR H1 OU Z <= -1.8)

2. M5 Top-of-Hour Rejection Trigger (first 5-minute candle HH:00 -> HH:05):
   - Waits 5 minutes for the HH:00 M5 bar to prove exhaustion by closing opposite
     to the H1 climax bar (red for SHORT, green for LONG), cutting runaway
     stop-outs dramatically vs blind :00 entries.

3. Triple-Barrier Fast Exits:
   - Take Profit : tp_retrace_frac * H1 climax range (default 25% retracement)
   - Hard SL     : Beyond H1 climax high/low + sl_m5_atr_buffer * M5 ATR(14)
   - Time Stop   : Strict 30-minute cap (6 M5 bars) to exit before hourly trend resumes
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from bong_strats.base_strategy import StaticStrategy
from bong_strats.indicators import OUCalibrator, compute_atr, compute_rsi


class ClimaxM5SnapbackStrategy(StaticStrategy):
    name = "climax_m5_snapback"
    description = (
        "MTF H1 High-Volume Climax -> M5 Top-of-Hour (:00 Rejection -> :05 Entry) "
        "Snapback Scalper with OU/RSI Stretch, Climax-Anchored SL, and 30m Time Stop"
    )

    param_space = {
        "h1_range_atr_mult": (1.1, 2.2),
        "h1_volume_mult": (1.1, 2.2),
        "ou_zscore_entry": (1.4, 2.6),
        "rsi_overbought": (65.0, 80.0),
        "rsi_oversold": (20.0, 35.0),
        "tp_retrace_frac": (0.15, 0.40),
        "sl_m5_atr_buffer": (0.5, 2.0),
        "max_holding_m5_bars": (3, 10),
    }

    def __init__(
        self,
        h1_range_atr_mult: float = 1.40,
        h1_volume_mult: float = 1.30,
        h1_volume_lookback: int = 24,
        ou_lookback: int = 48,
        ou_zscore_entry: float = 1.80,
        rsi_period: int = 14,
        rsi_overbought: float = 70.0,
        rsi_oversold: float = 30.0,
        tp_retrace_frac: float = 0.25,
        sl_m5_atr_buffer: float = 1.0,
        max_sl_h1_range_frac: float = 0.65,
        max_holding_m5_bars: int = 6,
        news_veto_thresh: float = 0.50,
        mode: str = "m5_reject",
        **kwargs: Any,
    ):
        self.h1_range_atr_mult = float(h1_range_atr_mult)
        self.h1_volume_mult = float(h1_volume_mult)
        self.h1_volume_lookback = max(8, int(h1_volume_lookback))
        self.ou_lookback = max(20, int(ou_lookback))
        self.ou_zscore_entry = float(ou_zscore_entry)
        self.rsi_period = max(5, int(rsi_period))
        self.rsi_overbought = float(rsi_overbought)
        self.rsi_oversold = float(rsi_oversold)
        self.tp_retrace_frac = float(np.clip(tp_retrace_frac, 0.10, 0.60))
        self.sl_m5_atr_buffer = float(max(0.25, sl_m5_atr_buffer))
        self.max_sl_h1_range_frac = float(np.clip(max_sl_h1_range_frac, 0.25, 1.50))
        self.max_holding_m5_bars = max(2, int(max_holding_m5_bars))
        self.news_veto_thresh = float(news_veto_thresh)
        self.mode = mode

    @property
    def state(self) -> str:
        return "STATELESS_MTF_ENGINE"

    @property
    def net_position(self) -> float:
        return 0.0

    def tick(self, price: float, features: Dict[str, Any]) -> List[str]:
        raise NotImplementedError(
            "ClimaxM5SnapbackStrategy operates on M5+H1 OHLCV bars; use generate_signals() or evaluate_live_entry()."
        )

    @staticmethod
    def _normalise_ohlcv(data: pd.DataFrame) -> pd.DataFrame:
        df = data.copy()
        df.columns = [str(c).lower() for c in df.columns]
        if "volume" not in df.columns and "tick_volume" in df.columns:
            df["volume"] = df["tick_volume"]
        if "close" not in df.columns:
            raise ValueError("ClimaxM5SnapbackStrategy requires 'close' column.")
        if "volume" not in df.columns:
            df["volume"] = 1.0
        for col in ("open", "high", "low"):
            if col not in df.columns:
                df[col] = df["close"]
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(
                    pd.to_numeric(df["close"], errors="coerce")
                )
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
        if not isinstance(df.index, pd.DatetimeIndex):
            if "datetime" in df.columns:
                df.index = pd.to_datetime(df["datetime"], utc=True)
            elif "time" in df.columns:
                df.index = pd.to_datetime(df["time"], unit="s", utc=True)
            else:
                df.index = pd.to_datetime(df.index, utc=True, errors="coerce")
        elif df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        return df

    @classmethod
    def _resample_m5_to_h1(cls, m5_df: pd.DataFrame) -> pd.DataFrame:
        h1 = (
            m5_df[["open", "high", "low", "close", "volume"]]
            .resample("1h", label="left", closed="left")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            .dropna(subset=["open", "close"])
        )
        return h1

    def _compute_h1_climax_table(self, h1_df: pd.DataFrame) -> pd.DataFrame:
        h1 = self._normalise_ohlcv(h1_df)
        n = len(h1)
        h1["prior_atr"] = compute_atr(h1, period=14).shift(1)
        h1["rsi"] = compute_rsi(h1["close"], period=self.rsi_period).fillna(50.0)
        h1["prior_avg_vol"] = (
            h1["volume"].shift(1).rolling(self.h1_volume_lookback, min_periods=self.h1_volume_lookback).mean()
        )
        h1["rng"] = (h1["high"] - h1["low"]).clip(lower=0.0)

        log_close = np.log(h1["close"].where(h1["close"] > 0, np.nan).values)
        ou_z = np.zeros(n, dtype=float)
        cal = OUCalibrator()
        for i in range(max(20, self.ou_lookback), n):
            win = log_close[max(0, i - self.ou_lookback) : i]
            win = win[np.isfinite(win)]
            if len(win) < 15 or not np.isfinite(log_close[i]):
                continue
            th, mu, sg = cal.calibrate(win)
            wm, ws = float(np.mean(win)), float(np.std(win))
            mu = float(np.clip(mu, wm - 1.5 * ws, wm + 1.5 * ws))
            ou_z[i] = float(cal.zscore(log_close[i], mu, sg, th, sample_std=ws))
        h1["ou_z"] = ou_z

        climax_dir = np.zeros(n, dtype=int)
        for i in range(max(self.h1_volume_lookback + 1, 20), n):
            p_atr = float(h1["prior_atr"].iloc[i]) if pd.notna(h1["prior_atr"].iloc[i]) else 0.0
            p_vol = float(h1["prior_avg_vol"].iloc[i]) if pd.notna(h1["prior_avg_vol"].iloc[i]) else 0.0
            if p_atr <= 0.0 or p_vol <= 0.0:
                continue
            rng_r = float(h1["rng"].iloc[i]) / p_atr
            vol_r = float(h1["volume"].iloc[i]) / p_vol
            if rng_r < self.h1_range_atr_mult or vol_r < self.h1_volume_mult:
                continue
            o_val = float(h1["open"].iloc[i])
            c_val = float(h1["close"].iloc[i])
            rsi_val = float(h1["rsi"].iloc[i])
            z_val = float(h1["ou_z"].iloc[i])
            if c_val > o_val and (rsi_val >= self.rsi_overbought or z_val >= self.ou_zscore_entry):
                climax_dir[i] = -1  # Upside blow-off -> SHORT snapback bias
            elif c_val < o_val and (rsi_val <= self.rsi_oversold or z_val <= -self.ou_zscore_entry):
                climax_dir[i] = 1   # Downside flush -> LONG snapback bias
        h1["climax_dir"] = climax_dir
        return h1

    def generate_signals(
        self,
        data: pd.DataFrame,
        h1_df: Optional[pd.DataFrame] = None,
        news_score: float = 0.0,
    ) -> pd.Series:
        """
        Generate M5 position series (1.0 / -1.0 / 0.0) for backtesting.
        `data` should be M5 OHLCV bars. If `h1_df` is omitted, H1 bars are
        resampled cleanly from `data` with zero look-ahead (uses strictly completed prior hour).
        """
        m5 = self._normalise_ohlcv(data)
        n = len(m5)
        signals = pd.Series(0.0, index=m5.index)
        if n < 120:
            return signals

        h1_src = h1_df if (h1_df is not None and len(h1_df) >= 50) else self._resample_m5_to_h1(m5)
        if len(h1_src) < 30:
            return signals
        h1 = self._compute_h1_climax_table(h1_src)

        m5_atr = compute_atr(m5, period=14).shift(1).bfill().values
        opens = m5["open"].values.astype(float)
        highs = m5["high"].values.astype(float)
        lows = m5["low"].values.astype(float)
        closes = m5["close"].values.astype(float)
        idx = m5.index

        # Index completed H1 bars by their hour timestamp for O(1) lookup
        h1_lookup: Dict[pd.Timestamp, Any] = {}
        for ts, row in h1.iterrows():
            h1_lookup[ts.floor("h")] = row

        pos = 0.0
        sl_price = 0.0
        tp_price = 0.0
        bars_held = 0

        for i in range(1, n):
            if pos != 0.0:
                bars_held += 1
                if pos > 0.0:
                    hit_exit = lows[i] <= sl_price or highs[i] >= tp_price or bars_held >= self.max_holding_m5_bars
                else:
                    hit_exit = highs[i] >= sl_price or lows[i] <= tp_price or bars_held >= self.max_holding_m5_bars
                if hit_exit:
                    pos = 0.0
                    sl_price = tp_price = 0.0
                    bars_held = 0

            if pos == 0.0:
                ts_i = idx[i]
                # Trigger strictly on the closed HH:00 M5 bar (first 5 minutes of the new hour)
                if ts_i.minute == 0:
                    prev_hour_ts = ts_i.floor("h") - pd.Timedelta(hours=1)
                    h1_row = h1_lookup.get(prev_hour_ts)
                    if h1_row is not None:
                        c_dir = int(h1_row["climax_dir"])
                        if c_dir == -1 and news_score < self.news_veto_thresh and closes[i] < opens[i]:
                            pos = -1.0
                            entry_p = closes[i]
                            atr5 = max(float(m5_atr[i]), 1e-6)
                            h1_rng = max(float(h1_row["rng"]), atr5)
                            raw_sl = max(float(h1_row["high"]), entry_p) + (self.sl_m5_atr_buffer * atr5)
                            max_sl_dist = max(self.max_sl_h1_range_frac * h1_rng, 2.0 * atr5)
                            sl_price = min(raw_sl, entry_p + max_sl_dist)
                            tp_price = entry_p - (self.tp_retrace_frac * h1_rng)
                            bars_held = 0
                        elif c_dir == 1 and news_score > -self.news_veto_thresh and closes[i] > opens[i]:
                            pos = 1.0
                            entry_p = closes[i]
                            atr5 = max(float(m5_atr[i]), 1e-6)
                            h1_rng = max(float(h1_row["rng"]), atr5)
                            raw_sl = min(float(h1_row["low"]), entry_p) - (self.sl_m5_atr_buffer * atr5)
                            max_sl_dist = max(self.max_sl_h1_range_frac * h1_rng, 2.0 * atr5)
                            sl_price = max(raw_sl, entry_p - max_sl_dist)
                            tp_price = entry_p + (self.tp_retrace_frac * h1_rng)
                            bars_held = 0

            signals.iloc[i] = pos

        return signals

    def evaluate_live_entry(
        self,
        m5_closed_df: pd.DataFrame,
        h1_df: Optional[pd.DataFrame] = None,
        news_score: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Evaluate the most recent CLOSED M5 bar against the prior completed H1 climax bar.
        Returns exact signal, SL/TP prices (and % distances), and full H1+M5 telemetry.
        """
        default_res = {
            "signal": 0,
            "setup_type": "NONE",
            "h1_climax_dir": 0,
            "h1_range_atr_ratio": 0.0,
            "h1_vol_ratio": 0.0,
            "h1_rsi": 50.0,
            "h1_ou_z": 0.0,
            "h1_range": 0.0,
            "climax_extreme": 0.0,
            "m5_bar_minute": -1,
            "sl_price": 0.0,
            "tp_price": 0.0,
            "sl_pct": 0.0,
            "tp_pct": 0.0,
            "max_holding_minutes": float(self.max_holding_m5_bars * 5),
        }
        m5 = self._normalise_ohlcv(m5_closed_df)
        if len(m5) < 20:
            return default_res

        h1_src = h1_df if (h1_df is not None and len(h1_df) >= 35) else self._resample_m5_to_h1(m5)
        if len(h1_src) < 30:
            return default_res

        h1 = self._compute_h1_climax_table(h1_src)
        last_m5 = m5.iloc[-1]
        last_m5_ts = m5.index[-1]
        m5_min = int(last_m5_ts.minute)

        # Look up the strictly completed H1 bar immediately preceding last_m5's hour
        prev_hour_ts = last_m5_ts.floor("h") - pd.Timedelta(hours=1)
        h1_match = h1[h1.index.floor("h") == prev_hour_ts]
        if h1_match.empty:
            # Fallback to last strictly completed H1 bar (before current hour)
            completed_h1 = h1[h1.index.floor("h") < last_m5_ts.floor("h")]
            if completed_h1.empty:
                return default_res
            h1_row = completed_h1.iloc[-1]
            h1_is_adjacent = (last_m5_ts.floor("h") - h1_row.name.floor("h")) == pd.Timedelta(hours=1)
        else:
            h1_row = h1_match.iloc[-1]
            h1_is_adjacent = True

        p_atr = float(h1_row["prior_atr"]) if pd.notna(h1_row["prior_atr"]) else 0.0
        p_vol = float(h1_row["prior_avg_vol"]) if pd.notna(h1_row["prior_avg_vol"]) else 0.0
        h1_rng = float(h1_row["rng"])
        h1_rng_ratio = (h1_rng / p_atr) if p_atr > 0 else 0.0
        h1_vol_ratio = (float(h1_row["volume"]) / p_vol) if p_vol > 0 else 0.0
        h1_rsi = float(h1_row["rsi"])
        h1_ou_z = float(h1_row["ou_z"])
        c_dir = int(h1_row["climax_dir"])

        m5_atr_series = compute_atr(m5, period=14)
        atr5 = float(m5_atr_series.iloc[-1]) if pd.notna(m5_atr_series.iloc[-1]) and m5_atr_series.iloc[-1] > 0 else max(h1_rng * 0.25, 1e-4)
        cur_p = float(last_m5["close"])
        m5_o = float(last_m5["open"])

        sig = 0
        setup_type = "WAITING_H1_CLIMAX" if c_dir == 0 else ("H1_CLIMAX_WAIT_M5_00" if m5_min != 0 else "M5_00_NO_REJECTION")
        climax_ext = float(h1_row["high"]) if c_dir == -1 else (float(h1_row["low"]) if c_dir == 1 else 0.0)
        sl_price = 0.0
        tp_price = 0.0
        sl_pct = 0.0
        tp_pct = 0.0

        if h1_is_adjacent and m5_min == 0 and c_dir != 0 and cur_p > 0:
            if c_dir == -1 and cur_p < m5_o:
                if news_score >= self.news_veto_thresh:
                    setup_type = "NEWS_VETO_SHORT"
                else:
                    sig = -1
                    setup_type = "H1_CLIMAX_M5_REJECT_SHORT"
                    raw_sl = max(climax_ext, cur_p) + (self.sl_m5_atr_buffer * atr5)
                    max_sl_dist = max(self.max_sl_h1_range_frac * h1_rng, 2.0 * atr5)
                    sl_price = min(raw_sl, cur_p + max_sl_dist)
                    tp_price = cur_p - (self.tp_retrace_frac * h1_rng)
                    sl_pct = abs(sl_price - cur_p) / cur_p * 100.0
                    tp_pct = abs(cur_p - tp_price) / cur_p * 100.0
            elif c_dir == 1 and cur_p > m5_o:
                if news_score <= -self.news_veto_thresh:
                    setup_type = "NEWS_VETO_LONG"
                else:
                    sig = 1
                    setup_type = "H1_CLIMAX_M5_REJECT_LONG"
                    raw_sl = min(climax_ext, cur_p) - (self.sl_m5_atr_buffer * atr5)
                    max_sl_dist = max(self.max_sl_h1_range_frac * h1_rng, 2.0 * atr5)
                    sl_price = max(raw_sl, cur_p - max_sl_dist)
                    tp_price = cur_p + (self.tp_retrace_frac * h1_rng)
                    sl_pct = abs(cur_p - sl_price) / cur_p * 100.0
                    tp_pct = abs(tp_price - cur_p) / cur_p * 100.0

        return {
            "signal": sig,
            "setup_type": setup_type,
            "h1_climax_dir": c_dir,
            "h1_range_atr_ratio": round(h1_rng_ratio, 2),
            "h1_vol_ratio": round(h1_vol_ratio, 2),
            "h1_rsi": round(h1_rsi, 1),
            "h1_ou_z": round(h1_ou_z, 3),
            "h1_range": round(h1_rng, 4),
            "climax_extreme": round(climax_ext, 4),
            "m5_bar_minute": m5_min,
            "sl_price": round(sl_price, 4),
            "tp_price": round(tp_price, 4),
            "sl_pct": round(sl_pct, 4),
            "tp_pct": round(tp_pct, 4),
            "max_holding_minutes": float(self.max_holding_m5_bars * 5),
        }


__all__ = ["ClimaxM5SnapbackStrategy"]
