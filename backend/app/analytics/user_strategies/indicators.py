# backend/app/analytics/user_strategies/indicators.py
"""
Shared indicator utilities for user strategies: OU mean-reversion
calibration and volatility estimation.
"""

import numpy as np
import pandas as pd


class OUCalibrator:
    """Calibrate Ornstein-Uhlenbeck parameters from a price series.

    The OU process models mean reversion:
        dX_t = theta * (mu - X_t) * dt  +  sigma * dW_t
    """

    @staticmethod
    def calibrate(log_prices: np.ndarray, dt: float = 1.0):
        n = len(log_prices)
        if n < 5:
            return 0.0, log_prices[-1] if n else 0.0, 0.01

        dx = np.diff(log_prices)
        x_lag = log_prices[:-1]

        # Fast closed-form 1D OLS (avoids 2D column_stack allocation & LAPACK SVD in lstsq)
        x_mean = float(np.mean(x_lag))
        dx_mean = float(np.mean(dx))
        x_cent = x_lag - x_mean
        dx_cent = dx - dx_mean
        denom = float(np.dot(x_cent, x_cent))
        if denom <= 1e-18 or np.isnan(denom):
            return 0.0, x_mean, 0.01

        b = float(np.dot(x_cent, dx_cent)) / denom
        a = dx_mean - b * x_mean
        theta = max(-b / dt, 1e-8)
        mu = a / (theta * dt) if theta > 1e-8 else float(np.mean(log_prices))
        rss = max(0.0, float(np.dot(dx_cent, dx_cent)) - b * b * denom)
        residual_std = float(np.sqrt(rss / len(x_lag)))
        sigma = residual_std / np.sqrt(dt) if dt > 0 else residual_std

        return theta, mu, sigma

    @staticmethod
    def zscore(
        log_price: float,
        mu: float,
        sigma: float,
        theta: float,
        sample_std: float = None,
    ):
        if sample_std is not None and sample_std > 1e-8:
            if theta > 0.05:
                eq_std = sigma / np.sqrt(2 * theta)
                eq_std = np.clip(eq_std, 0.3 * sample_std, 3.0 * sample_std)
            else:
                eq_std = sample_std
        else:
            eq_std = sigma / np.sqrt(2 * theta) if theta > 1e-8 else sigma

        if eq_std < 1e-10:
            return 0.0
        return (log_price - mu) / eq_std

    @staticmethod
    def half_life(series: np.ndarray, dt: float = 1.0) -> float:
        """Estimate mean-reversion half-life (in bars) from an Ornstein-Uhlenbeck fit.

        tau = ln(2) / theta
        Returns np.nan if series is non-stationary or exploding (theta <= 0).
        """
        arr = np.asarray(series, dtype=float)
        arr = arr[~np.isnan(arr)]
        if len(arr) < 10:
            return np.nan
        dx = np.diff(arr)
        x_lag = arr[:-1]
        X = np.column_stack([np.ones(len(x_lag)), x_lag])
        try:
            coeffs, _, _, _ = np.linalg.lstsq(X, dx, rcond=None)
            theta = -coeffs[1] / dt
            if theta > 1e-6:
                return float(np.log(2.0) / theta)
            return np.nan
        except Exception:
            return np.nan


def compute_adf_stat(series: np.ndarray, lags: int = 1) -> float:
    """Calculate Augmented Dickey-Fuller (ADF) t-statistic.

    Tests null hypothesis H0: series has a unit root (non-stationary).
    A more negative t-statistic indicates stronger rejection of unit root
    (e.g., t < -2.86 implies stationary at 5% significance level).
    """
    arr = np.asarray(series, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n < lags + 12:
        return 0.0

    dy = np.diff(arr)
    Y = dy[lags:]
    k = len(Y)

    X_cols = [np.ones(k), arr[lags : lags + k]]
    for lag in range(1, lags + 1):
        X_cols.append(dy[lags - lag : lags - lag + k])

    X = np.column_stack(X_cols)
    try:
        beta, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
        residuals = Y - X @ beta
        dof = max(k - X.shape[1], 1)
        sigma2 = np.sum(residuals**2) / dof
        cov = sigma2 * np.linalg.inv(X.T @ X)
        se_gamma = np.sqrt(max(cov[1, 1], 1e-12))
        return float(beta[1] / se_gamma)
    except Exception:
        return 0.0


class KalmanPairEstimator:
    """Online 2-state Kalman Filter for cointegrated pair tracking.

    Estimates dynamic alpha_t (intercept) and beta_t (hedge ratio):
        y_t = alpha_t + beta_t * x_t + epsilon_t
    Smoothly updates each bar without fixed lookback window cutoff lag.
    """

    def __init__(self, delta: float = 1e-4, R: float = 1e-3):
        self.delta = float(delta)  # process noise variance
        self.R = float(R)          # measurement noise variance

    def fit_series(
        self, y: np.ndarray, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Process price histories and return (alpha, beta, spread, spread_std, zscore)."""
        y_arr = np.asarray(y, dtype=float)
        x_arr = np.asarray(x, dtype=float)
        n = len(y_arr)
        if n == 0:
            empty = np.array([], dtype=float)
            return empty, empty, empty, empty, empty

        alpha = np.zeros(n)
        beta = np.zeros(n)
        spread = np.zeros(n)
        spread_std = np.zeros(n)

        # Warm-start state vector [alpha, beta] via OLS on initial valid window to avoid t=0 burn-in spike
        valid_mask = ~(np.isnan(y_arr) | np.isnan(x_arr))
        valid_idx = np.where(valid_mask)[0]
        theta = np.zeros(2)
        if len(valid_idx) >= 4:
            warmup = min(20, max(4, len(valid_idx) // 4))
            w_idx = valid_idx[:warmup]
            X_w = np.column_stack([np.ones(len(w_idx)), x_arr[w_idx]])
            try:
                theta, _, _, _ = np.linalg.lstsq(X_w, y_arr[w_idx], rcond=None)
            except Exception:
                theta = np.array([float(y_arr[valid_idx[0]]), 0.0])
        elif len(valid_idx) >= 1:
            theta = np.array([float(y_arr[valid_idx[0]]), 0.0])

        P = np.eye(2) * 1e-4
        Q = np.eye(2) * self.delta

        for t in range(n):
            if np.isnan(y_arr[t]) or np.isnan(x_arr[t]):
                alpha[t] = theta[0]
                beta[t] = theta[1]
                continue

            H = np.array([1.0, x_arr[t]])
            y_hat = H @ theta
            error = y_arr[t] - y_hat
            F = H @ P @ H.T + self.R

            K = (P @ H.T) / F
            theta = theta + K * error
            P = (np.eye(2) - np.outer(K, H)) @ P + Q

            alpha[t] = theta[0]
            beta[t] = theta[1]
            spread[t] = y_arr[t] - (theta[0] + theta[1] * x_arr[t])
            spread_std[t] = np.sqrt(max(F, 1e-8))

        # Compute z-score on rolling structural equilibrium spread (fallback to innovation std during initial bars)
        win_len = min(30, max(5, n // 2))
        s_series = pd.Series(spread)
        roll_mean = s_series.rolling(win_len, min_periods=min(5, win_len)).mean().to_numpy()
        roll_std = s_series.rolling(win_len, min_periods=min(5, win_len)).std(ddof=0).to_numpy()
        eff_std = np.where(np.isfinite(roll_std) & (roll_std > 1e-8), roll_std, spread_std)
        eff_mean = np.where(np.isfinite(roll_mean), roll_mean, 0.0)
        zscore = np.where(eff_std > 1e-8, (spread - eff_mean) / eff_std, 0.0)
        return alpha, beta, spread, spread_std, zscore


class VolatilityModel:
    """EWMA and simplified GARCH(1,1) volatility estimation."""

    @staticmethod
    def ewma(returns: pd.Series, span: int = 20) -> pd.Series:
        return returns.ewm(span=span, min_periods=max(span // 2, 2)).std()

    @staticmethod
    def garch_forecast(
        returns: np.ndarray, alpha: float = 0.10, beta: float = 0.85
    ) -> float:
        if len(returns) < 5:
            return float(np.std(returns)) if len(returns) > 0 else 0.01

        var_unc = float(np.var(returns))
        omega = var_unc * max(1.0 - alpha - beta, 0.01)

        sigma2 = var_unc
        for r in returns:
            sigma2 = omega + alpha * r * r + beta * sigma2

        return np.sqrt(sigma2)


def compute_ou_features(df: pd.DataFrame | pd.Series, lookback: int = 100, window: int | None = None) -> pd.DataFrame:
    """Add ou_zscore / ou_theta columns to df if not already present (supports DataFrame or Series)."""
    if window is not None:
        lookback = int(window)
    if isinstance(df, pd.Series):
        df = pd.DataFrame({"close": df}, index=df.index)
    if "ou_zscore" in df.columns:
        return df

    calibrator = OUCalibrator()
    close = df["close"]
    log_close = np.log(close.where(close > 0, np.nan))
    log_vals = log_close.to_numpy(dtype=float)
    n = len(log_vals)
    zscores = np.full(n, np.nan)
    thetas = np.full(n, np.nan)

    for i in range(lookback, n):
        win = log_vals[i - lookback : i + 1]
        win = win[~np.isnan(win)]
        if len(win) < 20:
            continue
        theta, mu, sigma = calibrator.calibrate(win)
        zscores[i] = calibrator.zscore(
            log_vals[i], mu, sigma, theta, sample_std=float(np.std(win))
        )
        thetas[i] = theta

    df["ou_zscore"] = zscores
    df["ou_theta"] = thetas
    return df


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gains = delta.clip(lower=0).rolling(period).mean()
    losses = (-delta.clip(upper=0)).rolling(period).mean()
    relative_strength = gains / losses.where(losses != 0)
    return 100 - (100 / (1 + relative_strength))


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"] if "high" in df.columns else df["close"]
    low = df["low"] if "low" in df.columns else df["close"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=1).mean()


def compute_bollinger_features(
    df: pd.DataFrame, period: int = 20, std_mult: float = 2.0
) -> pd.DataFrame:
    df = df.copy()
    close = df["close"]
    middle = close.rolling(period, min_periods=1).mean()
    std = close.rolling(period, min_periods=1).std().fillna(0.0)
    upper = middle + std_mult * std
    lower = middle - std_mult * std
    band_range = (upper - lower).replace(0, np.nan)
    percent_b = (close - lower) / band_range
    bandwidth = band_range / middle.replace(0, np.nan)

    bw_mean = bandwidth.rolling(100, min_periods=20).mean()
    bw_std = bandwidth.rolling(100, min_periods=20).std().replace(0, np.nan)
    bandwidth_zscore = (bandwidth - bw_mean) / bw_std

    df["bb_middle"] = middle
    df["bb_upper"] = upper
    df["bb_lower"] = lower
    df["bb_percent_b"] = percent_b.fillna(0.5)
    df["bb_bandwidth"] = bandwidth.fillna(0.0)
    df["bb_bandwidth_zscore"] = bandwidth_zscore.fillna(0.0)
    return df


def compute_volatility_regime(df: pd.DataFrame) -> pd.Series:
    """
    Classify market volatility regimes:
    - SQUEEZE: Low volatility (bandwidth zscore < -1.0)
    - EXPANDING: Volatility expanding rapidly (ATR / ATR_ma > 1.15)
    - EXHAUSTION: EWMA Volatility spike (> 2.2x MA)
    - STABLE: Normal ranging conditions
    """
    if "bb_bandwidth_zscore" not in df.columns:
        df = compute_bollinger_features(df)
    if "atr_14" not in df.columns:
        df["atr_14"] = compute_atr(df)
    if "ewma_vol" not in df.columns:
        df["ewma_vol"] = VolatilityModel.ewma(df["close"].pct_change(), span=20)

    bw_z = df.get("bb_bandwidth_zscore", pd.Series(0.0, index=df.index))
    atr = df.get("atr_14", pd.Series(0.0, index=df.index))
    atr_ma = atr.rolling(20, min_periods=5).mean().replace(0, np.nan)
    atr_ratio = (atr / atr_ma).fillna(1.0)

    ewma_vol = df.get("ewma_vol", pd.Series(0.0, index=df.index))
    ewma_vol_ma = ewma_vol.rolling(50, min_periods=10).mean().replace(0, np.nan)
    vol_spike_ratio = (ewma_vol / ewma_vol_ma).fillna(1.0)

    regime = pd.Series("STABLE", index=df.index)
    regime[bw_z < -1.0] = "SQUEEZE"
    regime[atr_ratio > 1.15] = "EXPANDING"
    regime[vol_spike_ratio > 2.2] = "EXHAUSTION"
    return regime


def _infer_bar_seconds(df: pd.DataFrame) -> float:
    """Infer median bar spacing in seconds from DataFrame 'time' column or DatetimeIndex."""
    if df is None or len(df) < 3:
        return 0.0
    if "time" in df.columns:
        t_vals = pd.to_numeric(df["time"], errors="coerce").dropna().values
        if len(t_vals) >= 3:
            diffs = np.diff(t_vals[-min(30, len(t_vals)):])
            pos_diffs = diffs[diffs > 0]
            if len(pos_diffs) > 0:
                return float(np.median(pos_diffs))
    elif isinstance(df.index, pd.DatetimeIndex):
        diffs = np.diff(df.index[-min(30, len(df.index)):].asi8) / 1e9
        pos_diffs = diffs[diffs > 0]
        if len(pos_diffs) > 0:
            return float(np.median(pos_diffs))
    return 0.0


def _infer_horizon_bar_windows(df: pd.DataFrame) -> tuple[int, int, int]:
    """
    Infer bar counts corresponding to (1h, 4h, 1d) from DataFrame timestamps or index.
    Falls back to adaptive bar windows (6, 24, 72) if no timestamps are available.
    """
    bar_sec = _infer_bar_seconds(df)
    if bar_sec > 0:
        w_1h = max(2, int(round(3600.0 / bar_sec)))
        w_4h = max(w_1h + 2, int(round(14400.0 / bar_sec)))
        w_1d = max(w_4h + 4, int(round(86400.0 / bar_sec)))
        return w_1h, w_4h, w_1d

    # Fallback when synthetic/no-timestamp DataFrame is passed
    return 6, 24, 72


def compute_yang_zhang_volatility(
    df: pd.DataFrame,
    window: int = 14,
    annualize: bool = False,
    periods_per_year: float | None = None,
) -> pd.Series:
    """
    Yang-Zhang (2000) OHLC Log-Volatility estimator.

    Combines overnight jump variance (open vs prev close), open-to-close variance,
    and Rogers-Satchell intraday range variance:
        sigma_YZ^2 = sigma_open^2 + k * sigma_close^2 + (1 - k) * sigma_RS^2
        where k = 0.34 / (1.34 + (N + 1) / (N - 1))

    Drift-unbiased, scale-invariant, and ~7-8x more statistically efficient than close-to-close/ATR.
    """
    n = len(df)
    if n == 0:
        return pd.Series(dtype=float)

    close = pd.to_numeric(df["close"], errors="coerce").ffill().bfill().clip(lower=1e-9)
    open_p = (
        pd.to_numeric(df["open"], errors="coerce").fillna(close).clip(lower=1e-9)
        if "open" in df.columns
        else close.shift(1).fillna(close).clip(lower=1e-9)
    )
    high = (
        pd.to_numeric(df["high"], errors="coerce").fillna(close).clip(lower=1e-9)
        if "high" in df.columns
        else close
    )
    low = (
        pd.to_numeric(df["low"], errors="coerce").fillna(close).clip(lower=1e-9)
        if "low" in df.columns
        else close
    )
    # Ensure OHLC ordering sanity for log ratios
    high = np.maximum(high, np.maximum(open_p, close))
    low = np.minimum(low, np.minimum(open_p, close)).clip(lower=1e-9)

    prev_c = close.shift(1).fillna(open_p).clip(lower=1e-9)
    log_o = np.log(open_p / prev_c)
    log_c = np.log(close / open_p)
    log_u = np.log(high / open_p)
    log_d = np.log(low / open_p)
    rs_term = (log_u * (log_u - log_c) + log_d * (log_d - log_c)).clip(lower=0.0)

    w = max(2, int(window))
    k = 0.34 / (1.34 + (w + 1.0) / max(1.0, float(w - 1)))

    var_o = log_o.rolling(w, min_periods=2).var(ddof=1).fillna(0.0).clip(lower=0.0)
    var_c = log_c.rolling(w, min_periods=2).var(ddof=1).fillna(0.0).clip(lower=0.0)
    var_rs = rs_term.rolling(w, min_periods=1).mean().fillna(0.0).clip(lower=0.0)

    yz_var = (var_o + k * var_c + (1.0 - k) * var_rs).clip(lower=0.0)
    yz_vol = np.sqrt(yz_var)

    # Guard against flat/zero bars so downstream ratios stay finite
    yz_vol = yz_vol.replace(0.0, np.nan).bfill().ffill().fillna(1e-5)

    if annualize:
        if periods_per_year is None:
            bar_sec = _infer_bar_seconds(df)
            if bar_sec > 0 and bar_sec < 86400.0:
                periods_per_year = 252.0 * (86400.0 / bar_sec)
            else:
                periods_per_year = 252.0
        yz_vol = yz_vol * float(np.sqrt(max(1.0, periods_per_year)))

    return yz_vol


def compute_kaufman_efficiency_ratio(close: pd.Series, window: int = 10) -> pd.Series:
    """
    Kaufman Efficiency Ratio (KER):
        KER_t = |Close_t - Close_{t-N}| / sum_{i=t-N+1..t} |Close_i - Close_{i-1}|

    Returns a value in [0.0, 1.0]:
      - >= 0.45: Clean, directional 1-way trend/cascade
      - <  0.25: Noisy 2-way chop / whipsaw
    """
    n = len(close)
    if n == 0:
        return pd.Series(dtype=float)

    c = pd.to_numeric(close, errors="coerce").ffill().bfill().fillna(0.0)
    w = max(2, min(int(window), max(2, n - 1)))
    net_move = (c - c.shift(w)).abs()
    step_abs = c.diff().abs().fillna(0.0)
    path_len = step_abs.rolling(w, min_periods=1).sum()

    # Warmup for the first w bars using cumulative move from bar 0
    if n > 1:
        warmup_net = (c - c.iloc[0]).abs()
        net_move = net_move.fillna(warmup_net)

    ker = (net_move / path_len.replace(0.0, np.nan)).fillna(0.0).clip(0.0, 1.0)
    return ker


def compute_vol_percentile_rank(
    series: pd.Series,
    baseline_values: np.ndarray | pd.Series | None = None,
    window: int = 252,
) -> pd.Series:
    """
    Compute empirical historical percentile rank in [0.0, 1.0].

    If `baseline_values` (>= 30 finite values, e.g. 1-year historical distribution) is provided,
    scores every bar against that full 1Y empirical distribution in O(N log M).
    Otherwise falls back to a strictly causal rolling empirical percentile over up to `window` bars.
    """
    n = len(series)
    if n == 0:
        return pd.Series(dtype=float)

    vals = pd.to_numeric(series, errors="coerce").ffill().bfill().fillna(1.0)
    if baseline_values is not None:
        base_arr = np.asarray(baseline_values, dtype=float)
        base_arr = base_arr[np.isfinite(base_arr)]
        if len(base_arr) >= 30:
            base_sorted = np.sort(base_arr)
            ranks = np.searchsorted(base_sorted, vals.values, side="right") / float(len(base_sorted))
            return pd.Series(np.clip(ranks, 0.0, 1.0), index=series.index, dtype=float)

    win = max(20, min(int(window), n))
    min_p = min(10, n)
    pct = vals.rolling(win, min_periods=min_p).rank(pct=True).fillna(0.5).clip(0.0, 1.0)
    return pct


def build_1y_yz_baseline(hist_df: pd.DataFrame) -> dict:
    """
    Precompute a 1-year Yang-Zhang volatility distribution from a historical OHLCV DataFrame.
    Returns sorted numpy arrays of `yz_ratio_1h_1d` and `yz_level_1h` plus metadata so
    short live/chart windows (e.g. 7-14 days) can score against a true 1-year empirical baseline.
    """
    if hist_df is None or len(hist_df) < 30:
        return {}

    n = len(hist_df)
    bar_sec = _infer_bar_seconds(hist_df)
    w_1h, w_4h, w_1d = _infer_horizon_bar_windows(hist_df)
    w_1h = min(max(2, w_1h), max(2, n // 3))
    w_4h = min(max(w_1h + 2, w_4h), max(4, n // 2))
    w_1d = min(max(w_4h + 2, w_1d), max(6, n))

    yz_1h = compute_yang_zhang_volatility(hist_df, window=w_1h)
    yz_1d = compute_yang_zhang_volatility(hist_df, window=w_1d)
    ratio = (yz_1h / yz_1d).replace([np.inf, -np.inf], np.nan).dropna()
    level = yz_1h.replace([np.inf, -np.inf], np.nan).dropna()

    # Drop initial warmup bars so early partial windows don't skew the 1Y baseline
    warm = min(w_1d, max(0, len(ratio) // 5))
    ratio_vals = np.sort(ratio.iloc[warm:].values.astype(float))
    level_vals = np.sort(level.iloc[warm:].values.astype(float))

    span_days = 0.0
    if isinstance(hist_df.index, pd.DatetimeIndex) and len(hist_df.index) >= 2:
        span_days = float((hist_df.index.max() - hist_df.index.min()).total_seconds() / 86400.0)
    elif bar_sec > 0:
        span_days = float(n * bar_sec / 86400.0)

    return {
        "yz_ratio_1h_1d": ratio_vals,
        "yz_level_1h": level_vals,
        "bar_sec": bar_sec,
        "bars": int(len(ratio_vals)),
        "span_days": round(span_days, 1),
    }


def compute_multi_horizon_comparator(
    df: pd.DataFrame,
    h1_df: pd.DataFrame | None = None,
    vol_baseline: dict | pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    V2 Multi-Horizon (1h / 4h / 1d) Volatility Detector & Live-Poll Comparator.

    Layer 1 (V2 Non-Directional Volatility + Efficiency Engine):
      - Yang-Zhang Log-Volatility across 1h / 4h / 1d windows (drift-unbiased, 7-8x more efficient than ATR).
      - Rolling 1-Year Historical Percentile Rank (`vol_pct_1y`) replacing hardcoded ratios:
          * <= 20th pct -> SQUEEZE
          * 20th-75th   -> NORMAL
          * 75th-90th   -> EXPANDING
          * >= 90th pct -> EXTREME
      - Kaufman Efficiency Ratio (`ker`) separating clean 1-way trends (`>= 0.45`) from
        violent 2-way chop (`< 0.25`) into `market_state`:
          * SQUEEZE | CALM_RANGE | CLEAN_TREND | HIGH_VOL_TRANSITION | TREND_CASCADE | HIGH_VOL_CHOP

    Layer 2 (Directional Poll Comparator - Live Price & Vol vs. 1h / 4h / 1d):
      - Compares every polled bar's price, true range, and signed volume against 1h, 4h, and 1d VWAP/ATR
        benchmarks to detect directional cascades (`bear_cascade`, `bull_cascade`, `poll_status`).
    """
    n = len(df)
    out = pd.DataFrame(index=df.index)
    if n == 0:
        return out

    close = pd.to_numeric(df["close"], errors="coerce").ffill().fillna(0.0)
    open_p = pd.to_numeric(df["open"], errors="coerce").fillna(close) if "open" in df.columns else close.shift(1).fillna(close)
    high = pd.to_numeric(df["high"], errors="coerce").fillna(close) if "high" in df.columns else close
    low = pd.to_numeric(df["low"], errors="coerce").fillna(close) if "low" in df.columns else close

    vol = pd.Series(1.0, index=df.index, dtype=float)
    for vcol in ("volume", "tick_volume", "real_volume"):
        if vcol in df.columns:
            cand = pd.to_numeric(df[vcol], errors="coerce").fillna(0.0)
            if (cand > 0).any():
                vol = cand.replace(0.0, np.nan).ffill().fillna(1.0)
                break

    bar_sec = _infer_bar_seconds(df)
    w_1h, w_4h, w_1d = _infer_horizon_bar_windows(df)
    w_1h = min(max(2, w_1h), max(2, n // 3))
    w_4h = min(max(w_1h + 2, w_4h), max(4, n // 2))
    w_1d = min(max(w_4h + 2, w_1d), max(6, n))

    # True range per bar (kept for Layer 2 price-distance normalization & single-bar shock check)
    prev_c = close.shift(1).fillna(open_p)
    tr = pd.concat([high - low, (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    tr_safe = tr.replace(0.0, np.nan).bfill().fillna(1e-4)

    # 1h, 4h, 1d ATR baselines (reference + price-distance scaling)
    atr_1h = tr_safe.rolling(w_1h, min_periods=1).mean().replace(0.0, np.nan).bfill().fillna(1e-4)
    atr_4h = tr_safe.rolling(w_4h, min_periods=2).mean().replace(0.0, np.nan).bfill().fillna(1e-4)
    atr_1d = tr_safe.rolling(w_1d, min_periods=3).mean().replace(0.0, np.nan).bfill().fillna(1e-4)

    # V2 Upgrade #1: Yang-Zhang Log-Volatility across 1h, 4h, and 1d horizons
    yz_vol_1h = compute_yang_zhang_volatility(df, window=w_1h)
    yz_vol_4h = compute_yang_zhang_volatility(df, window=w_4h)
    yz_vol_1d = compute_yang_zhang_volatility(df, window=w_1d)
    periods_per_year = (252.0 * (86400.0 / bar_sec)) if (bar_sec > 0 and bar_sec < 86400.0) else 252.0
    yz_vol_ann_pct = (yz_vol_1h * float(np.sqrt(max(1.0, periods_per_year))) * 100.0).clip(lower=0.0)

    # 1h, 4h, 1d Volume baselines & VWAP (volume-weighted average price)
    pv = close * vol
    vol_1h_sum = vol.rolling(w_1h, min_periods=1).sum().replace(0.0, np.nan)
    vol_4h_sum = vol.rolling(w_4h, min_periods=2).sum().replace(0.0, np.nan)
    vol_1d_sum = vol.rolling(w_1d, min_periods=3).sum().replace(0.0, np.nan)

    vwap_1h = (pv.rolling(w_1h, min_periods=1).sum() / vol_1h_sum).fillna(close)
    vwap_4h = (pv.rolling(w_4h, min_periods=2).sum() / vol_4h_sum).fillna(close)
    vwap_1d = (pv.rolling(w_1d, min_periods=3).sum() / vol_1d_sum).fillna(close)

    vol_rate_1h = vol.rolling(w_1h, min_periods=1).mean().replace(0.0, np.nan).bfill().fillna(1.0)
    vol_rate_4h = vol.rolling(w_4h, min_periods=2).mean().replace(0.0, np.nan).bfill().fillna(1.0)
    vol_rate_1d = vol.rolling(w_1d, min_periods=3).mean().replace(0.0, np.nan).bfill().fillna(1.0)

    # If an explicit H1 dataframe (with >= 6 bars) is provided (e.g. live MT5 engine),
    # override the latest baseline anchors with true H1 (2 bars ~ 1h, 4 bars = 4h, 24 bars = 1d) values
    if h1_df is not None and len(h1_df) >= 6:
        h1_c = pd.to_numeric(h1_df["close"], errors="coerce").ffill().fillna(0.0)
        h1_h = pd.to_numeric(h1_df["high"], errors="coerce").fillna(h1_c) if "high" in h1_df.columns else h1_c
        h1_l = pd.to_numeric(h1_df["low"], errors="coerce").fillna(h1_c) if "low" in h1_df.columns else h1_c
        h1_prev = h1_c.shift(1).fillna(h1_c)
        h1_tr = pd.concat([h1_h - h1_l, (h1_h - h1_prev).abs(), (h1_l - h1_prev).abs()], axis=1).max(axis=1)

        h1_vol = pd.Series(1.0, index=h1_df.index, dtype=float)
        for vcol in ("volume", "tick_volume", "real_volume"):
            if vcol in h1_df.columns:
                cand = pd.to_numeric(h1_df[vcol], errors="coerce").fillna(0.0)
                if (cand > 0).any():
                    h1_vol = cand.replace(0.0, np.nan).ffill().fillna(1.0)
                    break

        k_1h = min(2, len(h1_df))
        k_4h = min(4, len(h1_df))
        k_1d = min(24, len(h1_df))

        vwap_1h.iloc[-1] = float((h1_c.iloc[-k_1h:] * h1_vol.iloc[-k_1h:]).sum() / max(h1_vol.iloc[-k_1h:].sum(), 1e-9))
        vwap_4h.iloc[-1] = float((h1_c.iloc[-k_4h:] * h1_vol.iloc[-k_4h:]).sum() / max(h1_vol.iloc[-k_4h:].sum(), 1e-9))
        vwap_1d.iloc[-1] = float((h1_c.iloc[-k_1d:] * h1_vol.iloc[-k_1d:]).sum() / max(h1_vol.iloc[-k_1d:].sum(), 1e-9))

        h1_atr_1h = max(float(h1_tr.iloc[-k_1h:].mean()), 1e-4)
        h1_atr_4h = max(float(h1_tr.iloc[-k_4h:].mean()), 1e-4)
        h1_atr_1d = max(float(h1_tr.iloc[-k_1d:].mean()), 1e-4)
        local_base_atr = float(atr_1d.iloc[-1])
        atr_1h.iloc[-1] = local_base_atr * (h1_atr_1h / h1_atr_1d)
        atr_4h.iloc[-1] = local_base_atr * (h1_atr_4h / h1_atr_1d)

        # Anchor latest Yang-Zhang 1h/4h/1d ratio from H1 bars
        h1_yz_1h = float(compute_yang_zhang_volatility(h1_df, window=k_1h).iloc[-1])
        h1_yz_4h = float(compute_yang_zhang_volatility(h1_df, window=k_4h).iloc[-1])
        h1_yz_1d = max(float(compute_yang_zhang_volatility(h1_df, window=k_1d).iloc[-1]), 1e-6)
        local_base_yz = float(yz_vol_1d.iloc[-1])
        yz_vol_1h.iloc[-1] = local_base_yz * (h1_yz_1h / h1_yz_1d)
        yz_vol_4h.iloc[-1] = local_base_yz * (h1_yz_4h / h1_yz_1d)

    # -------------------------------------------------------------------------
    # V2 Layer 1: Yang-Zhang Log-Vol Ratios + 1Y Empirical Percentile + KER
    # -------------------------------------------------------------------------
    atr_ratio_1h_1d = (atr_1h / atr_1d).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    vol_ratio_1h_4h = (yz_vol_1h / yz_vol_4h).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    vol_ratio_4h_1d = (yz_vol_4h / yz_vol_1d).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    vol_ratio_1h_1d = (yz_vol_1h / yz_vol_1d).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    vol_surge_1h_1d = (vol_rate_1h / vol_rate_1d).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    poll_vol_vs_1d = (vol / vol_rate_1d).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    poll_tr_vs_1d = (tr_safe / atr_1d).replace([np.inf, -np.inf], np.nan).fillna(1.0)

    # V2 Upgrade #2: Rolling 1-Year Historical Percentile Rank
    base_dict: dict = {}
    if isinstance(vol_baseline, pd.DataFrame):
        base_dict = build_1y_yz_baseline(vol_baseline)
    elif isinstance(vol_baseline, dict):
        base_dict = vol_baseline

    # Approximate 1-year lookback bar count when falling back to in-series causal rolling rank
    bars_1y = int(round(252.0 * (86400.0 / bar_sec))) if (bar_sec > 0 and bar_sec < 86400.0) else 252
    bars_1y = max(60, min(bars_1y, 12000))

    base_ratios = base_dict.get("yz_ratio_1h_1d") if base_dict else None
    base_levels = base_dict.get("yz_level_1h") if base_dict else None
    base_bar_sec = float(base_dict.get("bar_sec", 0.0)) if base_dict else 0.0

    yz_ratio_pct_1y = compute_vol_percentile_rank(vol_ratio_1h_1d, baseline_values=base_ratios, window=bars_1y)

    # Compare absolute Yang-Zhang vol level against 1Y baseline only when timeframes match
    # (or when using in-series causal rolling rank) to avoid M5-vs-H1 microstructure scale drift
    same_tf_level = (
        base_levels is None
        or (bar_sec > 0 and base_bar_sec > 0 and abs(base_bar_sec - bar_sec) / max(bar_sec, 1.0) < 0.5)
    )
    if same_tf_level:
        yz_level_pct_1y = compute_vol_percentile_rank(yz_vol_1h, baseline_values=base_levels, window=bars_1y)
        # If sustained macro volatility is already in the top 10% of the past year,
        # keep vol_pct_1y elevated even if the short 1h/1d ratio temporarily normalizes on Day 2+
        vol_pct_1y = pd.Series(
            np.where(yz_level_pct_1y >= 0.90, np.maximum(yz_ratio_pct_1y, yz_level_pct_1y), yz_ratio_pct_1y),
            index=df.index,
            dtype=float,
        )
    else:
        yz_level_pct_1y = yz_ratio_pct_1y.copy()
        vol_pct_1y = yz_ratio_pct_1y.copy()

    # Dynamic V2 Volatility Regime driven by 1Y Percentile Rank (auto-calibrated per asset/TF)
    vol_regime = pd.Series("NORMAL", index=df.index, dtype=object)
    vol_regime = vol_regime.mask((vol_pct_1y <= 0.20) & (vol_ratio_1h_1d < 0.98), "SQUEEZE")
    vol_regime = vol_regime.mask(vol_pct_1y >= 0.75, "EXPANDING")
    vol_regime = vol_regime.mask(
        (vol_pct_1y >= 0.90) | ((poll_tr_vs_1d >= 2.0) & (vol_pct_1y >= 0.75)),
        "EXTREME",
    )

    # V2 Upgrade #3: Kaufman Efficiency Ratio (KER) to separate Clean Trend from High-Vol Chop
    w_ker = max(10, min(20, w_4h))
    ker = compute_kaufman_efficiency_ratio(close, window=w_ker)
    ker_state = pd.Series("MIXED", index=df.index, dtype=object)
    ker_state = ker_state.mask(ker >= 0.45, "TRENDING")
    ker_state = ker_state.mask(ker < 0.25, "CHOPPY")

    # Unified 2D V2 Market State (Vol Percentile x Path Efficiency)
    is_elevated_vol = vol_regime.isin(["EXPANDING", "EXTREME"])
    market_state = pd.Series("CALM_RANGE", index=df.index, dtype=object)
    market_state = market_state.mask(vol_regime == "SQUEEZE", "SQUEEZE")
    market_state = market_state.mask((vol_regime == "NORMAL") & (ker >= 0.45), "CLEAN_TREND")
    market_state = market_state.mask(is_elevated_vol & (ker >= 0.45), "TREND_CASCADE")
    market_state = market_state.mask(is_elevated_vol & (ker < 0.25), "HIGH_VOL_CHOP")
    market_state = market_state.mask(is_elevated_vol & (ker >= 0.25) & (ker < 0.45), "HIGH_VOL_TRANSITION")

    # Signed Volume Flow Delta across 1h and 4h (close position within bar + direction vs prior close)
    bar_rng = (high - low).replace(0.0, np.nan)
    close_loc = (((close - low) / bar_rng) - 0.5) * 2.0  # [-1, +1]
    ret_sign = np.sign(close - prev_c)
    bar_dir = (0.6 * ret_sign + 0.4 * close_loc.fillna(0.0)).clip(-1.0, 1.0)
    signed_vol = vol * bar_dir

    flow_delta_1h = (signed_vol.rolling(w_1h, min_periods=1).sum() / vol_1h_sum).fillna(0.0)
    flow_delta_4h = (signed_vol.rolling(w_4h, min_periods=2).sum() / vol_4h_sum).fillna(0.0)

    # Layer 2: Live Polled Price vs 1h / 4h / 1d Baselines (normalized by 1d local ATR)
    price_vs_1h_atr = ((close - vwap_1h) / atr_1d).fillna(0.0)
    price_vs_4h_atr = ((close - vwap_4h) / atr_1d).fillna(0.0)
    price_vs_1d_atr = ((close - vwap_1d) / atr_1d).fillna(0.0)

    # Term-structure directional score (-3 to +3)
    # -1 each for: Live < 1h, Live < 4h (or 1h < 4h), and 4h < 1d
    worse_1h = close < (vwap_1h - 0.10 * atr_1d)
    worse_4h = (close < (vwap_4h - 0.15 * atr_1d)) & (vwap_1h <= vwap_4h + 0.05 * atr_1d)
    worse_1d = (close < (vwap_1d - 0.20 * atr_1d)) & (vwap_4h <= vwap_1d + 0.05 * atr_1d)

    better_1h = close > (vwap_1h + 0.10 * atr_1d)
    better_4h = (close > (vwap_4h + 0.15 * atr_1d)) & (vwap_1h >= vwap_4h - 0.05 * atr_1d)
    better_1d = (close > (vwap_1d + 0.20 * atr_1d)) & (vwap_4h >= vwap_1d - 0.05 * atr_1d)

    horizon_score = (
        better_1h.astype(int)
        + better_4h.astype(int)
        + better_1d.astype(int)
        - worse_1h.astype(int)
        - worse_4h.astype(int)
        - worse_1d.astype(int)
    )

    is_high_vol = vol_regime.isin(["EXPANDING", "EXTREME"]) | (vol_surge_1h_1d >= 1.20) | (poll_vol_vs_1d >= 1.30)

    # Require path efficiency (KER >= 0.25) or extreme displacement so 2-way whipsaw doesn't trigger false cascades
    bear_cascade = (
        (horizon_score <= -2)
        & is_high_vol
        & ((ker >= 0.25) | (price_vs_4h_atr <= -1.5))
        & ((flow_delta_1h <= -0.15) | (flow_delta_4h <= -0.12) | (price_vs_4h_atr <= -1.2))
    )
    bull_cascade = (
        (horizon_score >= 2)
        & is_high_vol
        & ((ker >= 0.25) | (price_vs_4h_atr >= 1.5))
        & ((flow_delta_1h >= 0.15) | (flow_delta_4h >= 0.12) | (price_vs_4h_atr >= 1.2))
    )

    poll_status = pd.Series("NEUTRAL_RANGE", index=df.index, dtype=object)
    poll_status = poll_status.mask((horizon_score <= -2) & (~bear_cascade), "WORSE_TREND")
    poll_status = poll_status.mask((horizon_score >= 2) & (~bull_cascade), "BETTER_TREND")
    poll_status = poll_status.mask(bear_cascade, "WORSE_EXTREME")
    poll_status = poll_status.mask(bull_cascade, "BETTER_EXTREME")

    # Longs are blocked during a confirmed bear cascade unless 1h has already turned better
    allow_long = ~bear_cascade
    allow_short = ~bull_cascade

    out["vol_regime_1h_1d"] = vol_regime
    out["vol_ratio_1h_4h"] = vol_ratio_1h_4h.round(3)
    out["vol_ratio_4h_1d"] = vol_ratio_4h_1d.round(3)
    out["vol_ratio_1h_1d"] = vol_ratio_1h_1d.round(3)
    out["atr_ratio_1h_1d"] = atr_ratio_1h_1d.round(3)
    out["yz_vol_1h"] = yz_vol_1h.round(6)
    out["yz_vol_1d"] = yz_vol_1d.round(6)
    out["yz_vol_ann_pct"] = yz_vol_ann_pct.round(2)
    out["vol_pct_1y"] = vol_pct_1y.round(4)
    out["yz_ratio_pct_1y"] = yz_ratio_pct_1y.round(4)
    out["yz_level_pct_1y"] = yz_level_pct_1y.round(4)
    out["ker"] = ker.round(3)
    out["ker_state"] = ker_state
    out["market_state"] = market_state
    out["vol_surge_vs_1d"] = vol_surge_1h_1d.round(3)
    out["poll_vol_vs_1d"] = poll_vol_vs_1d.round(3)
    out["price_vs_1h_atr"] = price_vs_1h_atr.round(3)
    out["price_vs_4h_atr"] = price_vs_4h_atr.round(3)
    out["price_vs_1d_atr"] = price_vs_1d_atr.round(3)
    out["flow_delta_1h"] = flow_delta_1h.round(3)
    out["flow_delta_4h"] = flow_delta_4h.round(3)
    out["horizon_score"] = horizon_score
    out["poll_status"] = poll_status
    out["allow_long"] = allow_long
    out["allow_short"] = allow_short
    out["bear_cascade"] = bear_cascade
    out["bull_cascade"] = bull_cascade
    return out


def _wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Compute Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 1.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def analyze_regime_with_confidence(
    df: pd.DataFrame,
    symbol: str = "XAUUSD",
    timeframe: str = "H1",
    h1_df: pd.DataFrame | None = None,
    timeline_bars: int = 120,
    vol_baseline: dict | pd.DataFrame | None = None,
) -> dict:
    """
    V2 Pure-math Regime Detection Analyzer (no news dependency).
    Uses Yang-Zhang Log-Volatility, Rolling 1Y Percentile Rank, and Kaufman Efficiency Ratio (KER)
    to compute past regime distributions, current bar classification, persistence probability, and 95% CIs.
    """
    if df is None or len(df) < 10:
        return {
            "status": "INSUFFICIENT_DATA",
            "symbol": symbol,
            "timeframe": timeframe,
            "bars_analyzed": len(df) if df is not None else 0,
        }

    base_meta = vol_baseline if isinstance(vol_baseline, dict) else (
        build_1y_yz_baseline(vol_baseline) if isinstance(vol_baseline, pd.DataFrame) else {}
    )
    mh = compute_multi_horizon_comparator(df, h1_df=h1_df, vol_baseline=base_meta or None)
    close = pd.to_numeric(df["close"], errors="coerce").ffill().fillna(0.0)
    n = len(mh)

    vol_regimes = ["SQUEEZE", "NORMAL", "EXPANDING", "EXTREME"]
    market_states = [
        "SQUEEZE",
        "CALM_RANGE",
        "CLEAN_TREND",
        "HIGH_VOL_TRANSITION",
        "TREND_CASCADE",
        "HIGH_VOL_CHOP",
    ]
    poll_statuses = [
        "WORSE_EXTREME",
        "WORSE_TREND",
        "NEUTRAL_RANGE",
        "BETTER_TREND",
        "BETTER_EXTREME",
    ]

    vol_series = mh["vol_regime_1h_1d"].astype(str)
    state_series = mh["market_state"].astype(str)
    poll_series = mh["poll_status"].astype(str)

    past_vol_dist = {}
    for r in vol_regimes:
        cnt = int((vol_series == r).sum())
        past_vol_dist[r] = {"count": cnt, "pct": round(100.0 * cnt / n, 1)}

    past_state_dist = {}
    for st in market_states:
        cnt = int((state_series == st).sum())
        past_state_dist[st] = {"count": cnt, "pct": round(100.0 * cnt / n, 1)}

    past_poll_dist = {}
    for ps in poll_statuses:
        cnt = int((poll_series == ps).sum())
        past_poll_dist[ps] = {"count": cnt, "pct": round(100.0 * cnt / n, 1)}

    cur_vol_regime = str(vol_series.iloc[-1])
    cur_market_state = str(state_series.iloc[-1])
    cur_poll_status = str(poll_series.iloc[-1])
    cur_vol_ratio = float(mh["vol_ratio_1h_1d"].iloc[-1])
    cur_atr_ratio = float(mh["atr_ratio_1h_1d"].iloc[-1])
    cur_vol_pct_1y = float(mh["vol_pct_1y"].iloc[-1])
    cur_yz_ann_pct = float(mh["yz_vol_ann_pct"].iloc[-1])
    cur_ker = float(mh["ker"].iloc[-1])
    cur_ker_state = str(mh["ker_state"].iloc[-1])
    cur_horizon_score = int(mh["horizon_score"].iloc[-1])
    cur_flow_1h = float(mh["flow_delta_1h"].iloc[-1])
    cur_price = float(close.iloc[-1])

    # Empirical persistence of current vol regime & poll status (next-bar same regime)
    vol_arr = vol_series.values
    vol_matches = [i for i in range(n - 1) if vol_arr[i] == cur_vol_regime]
    vol_persisted = sum(1 for i in vol_matches if vol_arr[i + 1] == cur_vol_regime)
    if len(vol_matches) >= 3:
        vol_prob = vol_persisted / len(vol_matches)
        vol_ci_low, vol_ci_high = _wilson_ci(vol_persisted, len(vol_matches))
    else:
        vol_prob = 0.65
        vol_ci_low, vol_ci_high = _wilson_ci(2, 3)

    poll_arr = poll_series.values
    poll_matches = [i for i in range(n - 1) if poll_arr[i] == cur_poll_status]
    poll_persisted = sum(1 for i in poll_matches if poll_arr[i + 1] == cur_poll_status)
    if len(poll_matches) >= 3:
        poll_prob = poll_persisted / len(poll_matches)
        poll_ci_low, poll_ci_high = _wilson_ci(poll_persisted, len(poll_matches))
    else:
        poll_prob = 0.60
        poll_ci_low, poll_ci_high = _wilson_ci(2, 3)

    # Margin-based classification confidence: distance from nearest 1Y percentile boundary (0.20, 0.75, 0.90)
    dist_to_edge = min(
        abs(cur_vol_pct_1y - 0.20),
        abs(cur_vol_pct_1y - 0.75),
        abs(cur_vol_pct_1y - 0.90),
    )
    margin_conf = float(np.clip(0.55 + dist_to_edge * 2.5, 0.55, 0.98))
    combined_conf = float(np.clip(0.5 * margin_conf + 0.5 * vol_prob, 0.40, 0.99))

    # 95% CIs from recent 20-bar window
    win = min(20, n)
    vr_tail = mh["vol_ratio_1h_1d"].iloc[-win:].astype(float).values
    vr_se = float(np.std(vr_tail, ddof=1) / np.sqrt(win)) if win > 1 else 0.05
    vr_ci = [round(max(0.0, cur_vol_ratio - 1.96 * vr_se), 3), round(cur_vol_ratio + 1.96 * vr_se, 3)]

    pct_tail = mh["vol_pct_1y"].iloc[-win:].astype(float).values
    pct_se = float(np.std(pct_tail, ddof=1) / np.sqrt(win)) if win > 1 else 0.05
    pct_ci = [
        round(float(np.clip((cur_vol_pct_1y - 1.96 * pct_se) * 100.0, 0.0, 100.0)), 1),
        round(float(np.clip((cur_vol_pct_1y + 1.96 * pct_se) * 100.0, 0.0, 100.0)), 1),
    ]

    ker_tail = mh["ker"].iloc[-win:].astype(float).values
    ker_se = float(np.std(ker_tail, ddof=1) / np.sqrt(win)) if win > 1 else 0.06
    ker_ci = [
        round(float(np.clip(cur_ker - 1.96 * ker_se, 0.0, 1.0)), 3),
        round(float(np.clip(cur_ker + 1.96 * ker_se, 0.0, 1.0)), 3),
    ]

    fl_tail = mh["flow_delta_1h"].iloc[-win:].astype(float).values
    fl_se = float(np.std(fl_tail, ddof=1) / np.sqrt(win)) if win > 1 else 0.10
    flow_ci = [
        round(float(np.clip(cur_flow_1h - 1.96 * fl_se, -1.0, 1.0)), 3),
        round(float(np.clip(cur_flow_1h + 1.96 * fl_se, -1.0, 1.0)), 3),
    ]

    # V2 Recommended strategy routing using Volatility Percentile x Kaufman Efficiency Ratio
    routing_map = {
        "TREND_CASCADE": "TREND_CASCADE (High Vol + High KER >=0.45 -> Pause Mean-Reversion; Run News/Momentum)",
        "HIGH_VOL_CHOP": "HIGH_VOL_CHOP (High Vol + Low KER <0.25 -> Violent Whipsaw; Block Trend Chasing / Stay Flat)",
        "HIGH_VOL_TRANSITION": "HIGH_VOL_TRANSITION (Expanding Vol, Mixed KER -> Tighten Mean-Reversion; Wait for Direction)",
        "CLEAN_TREND": "CLEAN_TREND (Normal Vol + High KER >=0.45 -> Favor Trend Entries; Avoid Counter-Trend Fades)",
        "SQUEEZE": "VOL_SQUEEZE (Bottom 20% 1Y Vol -> Coil/Breakout Watch & Tight Mean-Reversion)",
        "CALM_RANGE": "CALM_RANGE (Normal Vol + Low KER -> Ideal for BB + Math Scalper + OU Mean-Reversion)",
    }
    routing_hint = routing_map.get(
        cur_market_state,
        "CALM_MEAN_REVERSION (Run BB + Math Scalper + OrderFlow)",
    )

    # Build timeline for charting
    k = min(timeline_bars, n)
    tl_df = mh.iloc[-k:]
    tl_close = close.iloc[-k:]
    if isinstance(df.index, pd.DatetimeIndex):
        ts_list = [idx.strftime("%Y-%m-%d %H:%M") for idx in tl_df.index]
    elif "time" in df.columns:
        ts_list = pd.to_datetime(df["time"].iloc[-k:], unit="s", errors="coerce").dt.strftime("%Y-%m-%d %H:%M").fillna("").tolist()
    else:
        ts_list = [str(i) for i in range(k)]

    timeline = [
        {
            "t": ts_list[j],
            "close": round(float(tl_close.iloc[j]), 2),
            "vol_ratio": round(float(tl_df["vol_ratio_1h_1d"].iloc[j]), 3),
            "vol_pct_1y": round(float(tl_df["vol_pct_1y"].iloc[j]) * 100.0, 1),
            "ker": round(float(tl_df["ker"].iloc[j]), 3),
            "yz_vol_ann_pct": round(float(tl_df["yz_vol_ann_pct"].iloc[j]), 1),
            "horizon_score": int(tl_df["horizon_score"].iloc[j]),
            "vol_regime": str(tl_df["vol_regime_1h_1d"].iloc[j]),
            "market_state": str(tl_df["market_state"].iloc[j]),
            "poll_status": str(tl_df["poll_status"].iloc[j]),
        }
        for j in range(k)
    ]

    baseline_bars = int(base_meta.get("bars", 0)) if base_meta else 0
    baseline_days = float(base_meta.get("span_days", 0.0)) if base_meta else 0.0
    baseline_label = (
        f"1Y Empirical Baseline ({baseline_bars} bars, {int(round(baseline_days))}d)"
        if baseline_bars >= 30
        else f"Causal Rolling Baseline ({n} bars)"
    )

    return {
        "status": "OK",
        "model_version": "V2_YANG_ZHANG_1Y_PCT_KER",
        "symbol": symbol,
        "timeframe": timeframe,
        "bars_analyzed": n,
        "current_price": round(cur_price, 2),
        "baseline_info": {
            "mode": "1Y_EXTERNAL" if baseline_bars >= 30 else "ROLLING_IN_SAMPLE",
            "bars": baseline_bars if baseline_bars >= 30 else n,
            "span_days": baseline_days,
            "label": baseline_label,
        },
        "current_bar": {
            "vol_regime": cur_vol_regime,
            "market_state": cur_market_state,
            "poll_status": cur_poll_status,
            "horizon_score": cur_horizon_score,
            "vol_ratio_1h_1d": round(cur_vol_ratio, 3),
            "atr_ratio_1h_1d": round(cur_atr_ratio, 3),
            "vol_ratio_ci_95": vr_ci,
            "vol_pct_1y": round(cur_vol_pct_1y * 100.0, 1),
            "vol_pct_1y_ci_95": pct_ci,
            "yz_vol_ann_pct": round(cur_yz_ann_pct, 1),
            "ker": round(cur_ker, 3),
            "ker_state": cur_ker_state,
            "ker_ci_95": ker_ci,
            "flow_delta_1h": round(cur_flow_1h, 3),
            "flow_delta_ci_95": flow_ci,
            "regime_confidence_pct": round(combined_conf * 100.0, 1),
            "persistence_prob_pct": round(vol_prob * 100.0, 1),
            "persistence_ci_95_pct": [round(vol_ci_low * 100.0, 1), round(vol_ci_high * 100.0, 1)],
            "direction_persistence_pct": round(poll_prob * 100.0, 1),
            "direction_ci_95_pct": [round(poll_ci_low * 100.0, 1), round(poll_ci_high * 100.0, 1)],
            "sample_matches": len(vol_matches),
            "routing_hint": routing_hint,
        },
        "past_vol_distribution": past_vol_dist,
        "past_state_distribution": past_state_dist,
        "past_poll_distribution": past_poll_dist,
        "timeline": timeline,
        "v2_upgrade_note": f"V2 Active: Yang-Zhang Log-Vol + {baseline_label} + Kaufman Efficiency Ratio (KER).",
    }


