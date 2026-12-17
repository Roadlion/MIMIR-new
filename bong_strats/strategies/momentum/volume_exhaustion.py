# bong_strats/strategies/momentum/volume_exhaustion.py
"""
Volume Exhaustion + OU Climax Reversal Strategy (`volume_exhaustion_reversal`)
==============================================================================
Symmetric H1 mean-reversion strategy for Gold (XAUUSD) and US Stocks:
  - Detects high-volume climax candles with oversized ATR-normalized height.
  - Confirms exhaustion via either a >=30% rejection wick on the climax candle
    OR 2-bar follow-through failure.
  - Uses Ornstein-Uhlenbeck (OU) calibration (OUCalibrator) on pre-climax log-prices
    to verify statistical overextension (|Z| >= entry), stationary mean-reversion
    speed (theta >= min_ou_theta), and OU equilibrium exits.
"""
from backend.app.analytics.user_strategies.static_strategies import VolumeExhaustionReversalStrategy

__all__ = ["VolumeExhaustionReversalStrategy"]
