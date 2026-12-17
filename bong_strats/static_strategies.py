# bong_strats/static_strategies.py
"""
Re-exports static strategy implementations from MIMIR core user_strategies so
there is a single source of truth across backtesting and live execution.
"""
from backend.app.analytics.user_strategies.static_strategies import (
    DualHedgeStrategy,
    MeanReversionStrategy,
    BollingerBandStrategy,
    VolumeExhaustionReversalStrategy,
    PairStatArbitrageStrategy,
    USER_STRATEGY_REGISTRY,
    BACKTEST_STRATEGY_REGISTRY,
)

__all__ = [
    "DualHedgeStrategy",
    "MeanReversionStrategy",
    "BollingerBandStrategy",
    "VolumeExhaustionReversalStrategy",
    "PairStatArbitrageStrategy",
    "USER_STRATEGY_REGISTRY",
    "BACKTEST_STRATEGY_REGISTRY",
]
