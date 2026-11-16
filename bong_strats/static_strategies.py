# bong_strats/static_strategies.py
"""
Re-exports static strategy classes from backend.app.analytics.user_strategies.static_strategies
so bong_strats and backend share identical class objects.
"""
from backend.app.analytics.user_strategies.static_strategies import (
    DualHedgeStrategy,
    MeanReversionStrategy,
    BollingerBandStrategy,
    VolumeExhaustionReversalStrategy,
    PairStatArbitrageStrategy,
)

__all__ = [
    "DualHedgeStrategy",
    "MeanReversionStrategy",
    "BollingerBandStrategy",
    "VolumeExhaustionReversalStrategy",
    "PairStatArbitrageStrategy",
]
