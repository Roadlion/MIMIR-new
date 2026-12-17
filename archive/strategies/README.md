# Archived Strategies

Strategies in this folder were retired from active MIMIR live execution and registry auto-discovery after comparative evaluation against the **War Rig Convergence Engine** (`origin/master` unified 3-cylinder crankshaft + IHMR + Risk Sentinel + ATR Chandelier Ratchet + 1-11 Risk Throttle + Nitrous options).

## Archived Files & Rationale

| File | Why Archived |
|---|---|
| `news_sentiment_momentum.py` | Single-factor news decay scalar with lower R/R (~1.82:1) and early profit lock; superseded on US equities by War Rig + Spillover v2 + IHMR. |
| `rsi_trend_news.py` | Coarse RSI/EMA bounce without institutional sector flow, valuation, or volatility-pricing confluence. |
| `volume_exhaustion.py` | Counter-trend fading on noisy MT5 tick-volume spikes; often steps in front of initiation breakouts without a dynamic profit ratchet. |
| `climax_m5_snapback.py` | Inverted R/R (~0.5:1: 25% retrace TP vs climax-anchored SL) vulnerable to intraday top-of-hour spread widening. |
| `gold_math_scalper.py` | Legacy gold scalper replaced by `ou_mean_reversion` + V2 Yang-Zhang/KER regime routing. |
| `bong_scalper.py` | Legacy scalper retired from active lineup. |
| `pepperstone_paper_top_mover.py` | Naive intraday top-mover chaser script without War Rig multi-cylinder confluence or Risk Sentinel controls. |

## Active Lineup Kept

- **Book 2 (US Equities Flagship):** `war_rig` (`WarRigEngine` + Polymarket Edge 4 BUY veto + Nitrous options + 1-11 Risk Throttle + Chandelier Ratchet + Risk Sentinel) & `stat_arb` (`StatArbAPU` dollar-beta neutral pairs) + `portfolio_optimizer.py` (Ledoit-Wolf / Fundamental-Tilted Risk Parity).
- **Book 1 (Non-Equity High-Vol: Gold, Commodities, Crypto):** `ou_mean_reversion` (`bong_strats/strategies/mean_reversion/ou_mean_reversion.py`) paired with Yang-Zhang + KER V2 regime detection.
- **Prediction Market Alpha:** `polymarket_edge_engine.py` (Edge 3 Crypto Buy-NO & Edge 4 Equity Bearish Veto/Short).
