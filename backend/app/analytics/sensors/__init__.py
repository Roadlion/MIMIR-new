# backend/app/analytics/sensors/__init__.py
"""
MIMIR Sensor Array
==================
Point-in-time (strictly causal) snapshot store and fusion layer for every
non-price sensor MIMIR owns:

  - polymarket_snapshots : FOMC / recession odds + per-asset strike dislocations
  - options_snapshots    : ATM IV, put/call volume & OI ratios, 25d-ish skew
  - narrative_engine     : multi-day narrative physics, catalyst-anchored story
                           arcs, spillover narrative impulse, expectation gaps
  - physical_sensors     : USGS M>=6 earthquakes near critical hubs + maritime
                           chokepoint pressure (news-derived, optional AIS)
  - sensor_context       : cheap per-ticker context for War Rig / Discord /
                           Risk Sentinel (reads snapshots only, never live APIs)
  - panels               : causal (T x N) panels for Ultimatrix / BacktestEngine

Design rule: every sensor emits (1) human-readable context and (2) timestamped
numeric features. No new hard gates — Ultimatrix decides what matters.
"""
