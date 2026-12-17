# bong_strats/strategies/__init__.py
"""
MIMIR Strategy Hub: Streamlined High-Potential Quantitative Strategies
======================================================================
- WarRigStrategy: Flagship US Equities 3-Cylinder Crankshaft
- OUMeanReversionStrategy: Book 1 Non-Equity / High-Vol (Gold, Commodities, Crypto)
- PairStatArbitrageStrategy: Market-Neutral Kalman/OU Pairs (Backtest / APU)

Retired strategies live in `archive/strategies/`.
"""
from .flagship import WarRigStrategy
from .mean_reversion import OUMeanReversionStrategy
from .arbitrage import PairStatArbitrageStrategy

__all__ = [
    "WarRigStrategy",
    "OUMeanReversionStrategy",
    "PairStatArbitrageStrategy",
]
