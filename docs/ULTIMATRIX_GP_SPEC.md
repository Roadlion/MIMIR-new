# The Ultimatrix: Multi-Island Co-Evolutionary GP Alpha Factory Specification

## 1. Reference Implementation (Cross-Repo Directory)
A complete, working prototype of **The Ultimatrix** lives in the sibling repository:

```text
E:\lion_stuff\Da Projects\KMITL-BART\research\
```

AI agents implementing Ultimatrix inside **MIMIR** should inspect these reference files directly:

| Reference File | Purpose & Reusable Patterns |
|---|---|
| `E:\lion_stuff\Da Projects\KMITL-BART\research\features.py` | Strictly causal base OHLCV transforms (`_ts_rank_df`, `_decay_linear_df`, `_group_demean_df`, `_group_zscore_df`), rolling AR(1) **Ornstein-Uhlenbeck** s-score & half-life (`_compute_ou_sscore`), Connors RSI, 52W high, intermediate momentum, overnight/intraday split, Amihud illiquidity. |
| `E:\lion_stuff\Da Projects\KMITL-BART\research\features_v3.py` | Multi-horizon risk-adjusted momentum, Sortino ratios, Clenow trend quality (`slope * R^2`), Kaufman Efficiency Ratio, idiosyncratic momentum (`beta`-adjusted), sector momentum, Donchian breakouts, MACD/ATR, volume-weighted momentum, tail skew/worst drop. |
| `E:\lion_stuff\Da Projects\KMITL-BART\research\breed_mimir_gp5.py` | MIMIR-derived OHLCV features (`mimir_ver_10d` Volume Exhaustion Reversal, `mimir_bb_rsi`, `mimir_wyckoff`) and cross-breeding loop. |
| `E:\lion_stuff\Da Projects\KMITL-BART\research\features_v4.py` | Full **69-feature causal zoo** adding Garman-Klass volatility, Ulcer Index, Martin Ratio, Chaikin Money Flow (`cmf_20`), Williams `%R`, and retail candlestick/chart patterns (Hammer, Bullish Engulfing, NR7 breakout, EMA crosses, Floor Pivot distance, Bollinger width squeeze, 20d support bounce). |
| `E:\lion_stuff\Da Projects\KMITL-BART\research\evaluator_v3.py` | Faithful execution simulator modeling rank-buffer hysteresis, bounded inverse-volatility slot sizing, desired-price vs. adverse fills, slippage + commission, and two-phase exits. |
| `E:\lion_stuff\Da Projects\KMITL-BART\research\gp_v3.py` | Core `MultiIslandGP` AST engine (`Node`, typed unary/binary ops, `PARAM_GRID` co-evolution, subtree crossover, mutation, semantic deduplication cache, ring migration). |
| `E:\lion_stuff\Da Projects\KMITL-BART\research\ultimatrix.py` | Full **Ultimatrix Warzone + Crucible** engine: 6 specialized islands, Epoch Cataclysms every 12 gens, 4-fold adversarial warzone (`UltimatrixEvaluator`), and the Crucible stress test (`2x` friction, 35% ticker dropout bagging, parameter jitter). |

---

## 2. How Ultimatrix Integrates Into MIMIR's Architecture

MIMIR already provides the aligned data ingestion, formula evaluator, static strategies, and live authorization gates. Ultimatrix plugs into four existing MIMIR modules:

```text
PostgreSQL (yggdrasil) + BacktestEngine.dfs
        │
        ▼
[Ultimatrix Offline Worker]  ──► 1.5x Spread + Ticker Dropouts + Parameter Jitter + Untouched Holdout
        │
        ├──► Formula String ──► backend/app/analytics/expression_parser.py (FormulaParser /backtest & /alphas)
        ├──► War Rig Weights ─► backend/app/analytics/war_rig_engine.py & war_rig_nitrous.py
        ├──► Bot Params ──────► bong_strats / user_strategies (DualHedge, VolExhaustion, MeanReversion)
        │
        ▼
[Safety Airlock] ──► Paper Trading (is_live_ready=False, 2-4 weeks) ──► strategy_orchestrator.py (Live MT5)
```

### Target MIMIR Integration Points
1. **Data Layer (`backend/app/analytics/backtester.py` — `BacktestEngine`):**
   - Replace CSV loading with `BacktestEngine.dfs` (`Dates × Tickers` pivoted DataFrames) across MIMIR's multi-market / US equity universe.
   - Combine the 69 causal OHLCV features with MIMIR's native signals: LLM sentiment scores, macro yield regimes (`macro_tracker.py`), sector rotation (`sector_rotation_service.py`), SEC 8-K/Form 4 catalyst flags, supply-chain spillover scores, and `iv_rank` (`options_pricing.py`).
2. **Factor Factory (`backend/app/analytics/expression_parser.py` — `FormulaParser`):**
   - Emit winning alpha ASTs directly in `FormulaParser` syntax (`rank`, `ts_delay`, `ts_mean`, `ts_std`, `ts_rank`, `ts_zscore`, `ts_decay_linear`, `ts_decay_exp`, `ts_corr`, `ts_regression_residual`, `min`, `max`, `clamp`) so every evolved alpha can be inspected and re-tested in `/backtest` and `/alphas`.
3. **War Rig & Casino Optimization (`war_rig_engine.py`, `war_rig_nitrous.py`):**
   - Evolve non-linear fusion rules across Cylinder 1 (Macro/Sector), Cylinder 2 (Catalyst Twin-Turbo), and Cylinder 3 (Microstructure) using historical alert logs (`yggdrasil` / `scratch_updated_alerts_backtest.csv`) to filter out `-5%` stop-loss alerts while preserving `+8–15%` runners.
   - Co-evolve **The Casino** options routing thresholds (`iv_rank`, `stop_atr_mult`, `target_atr_mult`) optimizing realized `PnL / max_risk`.
4. **Strategy Parameter Co-Evolution (`user_strategies/rl_tuner.py`, `static_strategies.py`):**
   - Replace or warm-start PPO in `rl_tuner.py` with Ultimatrix co-evolution for `DualHedgeStrategy`, `VolumeExhaustionReversalStrategy`, `MeanReversionStrategy`, and `PairStatArbitrageStrategy` (taking advantage of MT5 shorting & low US equity spreads).

---

## 3. Core Specifications of the Ultimatrix GP Engine

### A. Precomputed Matrix Engine (Speed Spec)
- Compute all base `(T × N)` feature matrices **once** at startup (not inside each GP individual).
- Cache intermediate tree evaluations `str(tree) -> np.ndarray` and `(str(tree), param_tuple) -> fitness` so multi-island evolution evaluates 10,000+ unique combinations in minutes on CPU.
- Enforce bounded cross-sectional z-scoring (`clip((x - mean) / std, -4, +4)`) at binary nodes so features of different scales remain numerically balanced.

### B. Multi-Island Co-Evolutionary Topology
Each individual is a joint genotype `(ast_tree, execution_params)`:
- **Tree Depth Cap:** `max_depth = 4` (prevents unreadable bloat).
- **Grammar Operators:**
  - *Unary:* `neg`, `cs_rank`, `decay_3`, `decay_5`, `decay_10`, `decay_20`, `decay_30`, `group_demean`, `group_zscore`.
  - *Binary:* `add`, `sub`, `mul`, `max2`, `min2`, `blend_70_30`, `blend_80_20`, `if_bull` (regime switch).
- **6 Specialized Islands** (e.g., `55–70` individuals each, `30–50` generations):
  - **Island 0:** Momentum & Trend Quality (`rm*`, `sortino*`, `clenow*`, `idio_mom*`, `sec_mom*`, `ema_cross*`).
  - **Island 1:** Quant Risk & Stat-Arb (`gk_vol*`, `ulcer*`, `martin*`, `cmf_20`, `ou_sec_60`, `ou_mkt_60`, `ou_hl_sec`).
  - **Island 2:** Microstructure, Candlestick & MIMIR Signals (`mimir_ver_10d`, `mimir_bb_rsi`, `mimir_wyckoff`, `hammer_5d`, `engulf_5d`, `nr7_bo`, `bb_width_inv`, `crsi_rev`).
  - **Island 3:** Regime-Adaptive Hybrids (`if_bull(...)` / `if_high_iv(...)`).
  - **Island 4:** MIMIR Catalyst / Sentiment / Supply-Chain Fusion (when running on `yggdrasil` DB).
  - **Island 5:** Full-Zoo Exploration & Free-for-All.
- **Migration & Epoch Cataclysms:**
  - Ring-migrate top 4 elites every `6–8` generations.
  - Every `12` generations, trigger an **Epoch Cataclysm**: cull the bottom 35% of each island and inject fresh cross-island hybrids + random trees to break local optima.

### C. Semantic Deduplication & Parsimony
- Before scoring a tree, flatten its signal matrix over the training window into a unit vector and check dot-product similarity against the last `120–150` seen vectors per `max_pos` bucket.
- Reject/penalize semantic clones (`|corr| > 0.94`) immediately so `A + B` and `B + A` do not waste evaluation budget.
- Apply a complexity penalty (`-0.025 * tree_nodes`) to break ties in favor of simple, interpretable formulas.

### D. Warzone Calibration & The Crucible (Anti-Overfitting Spec)
**Important Calibration Lesson:** Do *not* set friction unrealistically high (`3x+`) or GP will hide in zero-turnover defensive "rocks" (`atr_inv`). Calibrate the MIMIR Warzone to **`1.25x–1.5x` realistic live friction**:

1. **4–6 Chronological Walk-Forward Folds:**
   - Strictly causal (`signal[t-1]` traded at `t`, or `T+1 Open`).
   - Reserve the most recent **60–90 trading days as an untouched holdout** (evaluated *once* on final survivors).
   - Fold fitness balances **worst-fold survival** and **mean performance** (`0.60 * min(fold_scores) + 0.40 * mean(fold_scores)`), using Information Ratio, Calmar Ratio, and cross-sectional Rank ICIR.
2. **The Ultimate Crucible (Finalists Only):**
   - **2× Spread/Slippage Torture:** Verify excess return remains positive at double expected MT5/broker friction.
   - **Adverse Ticker Dropout Bagging:** Re-evaluate on 6 random sub-universes (dropping 30–35% of tickers) to guarantee no single stock (e.g., `NVDA`/`TSLA`) carries the alpha.
   - **Parameter Jitter Stability:** Perturb stop/target/holding parameters (`±15–20%`) and verify performance degrades gracefully rather than collapsing off a cliff.

---

## 4. Mandatory Safety Guardrails for MIMIR Live Execution

1. **Strict Point-in-Time (PIT) Discipline:**
   - News, social sentiment, and SEC 8-K features **must** be timestamped at the exact moment MIMIR finished LLM ingestion/scoring—never backdated to article publication date if scored after market open.
2. **No Auto-Deployment to Live MT5:**
   - Ultimatrix must output candidates into **Paper Trading / Shadow Mode** (`is_live_ready = False`) first.
   - Only promote to `strategy_orchestrator.py` live MT5 (or `war_rig_nitrous.py` options spreads) after 2–4 weeks of forward Paper Trading confirms realized win rate, drawdown, and fill quality match Crucible expectations.
