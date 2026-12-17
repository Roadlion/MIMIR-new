# bong_strats/strategies/__init__.py
"""
MIMIR Strategy Hub: Clean Math-Named, Asset-Agnostic Quantitative Strategies
"""
from .flagship import WarRigStrategy
from .sentiment import NewsSentimentMomentumStrategy
from .mean_reversion import OUMeanReversionStrategy, RSITrendNewsStrategy, ClimaxM5SnapbackStrategy
from .momentum import VolumeExhaustionReversalStrategy
from .arbitrage import PairStatArbitrageStrategy

__all__ = [
    "WarRigStrategy",
    "NewsSentimentMomentumStrategy",
    "OUMeanReversionStrategy",
    "RSITrendNewsStrategy",
    "ClimaxM5SnapbackStrategy",
    "VolumeExhaustionReversalStrategy",
    "PairStatArbitrageStrategy",
]
