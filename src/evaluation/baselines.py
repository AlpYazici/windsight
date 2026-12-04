"""
Naive reference forecasts for hourly wind power.

All three are point forecasts for the hours 1..H after a forecast origin and
use no information from the forecast period:

- persistence: the last observed hourly power before the origin, repeated.
- climatology: one fixed number per turbine, its mean hourly power over a
  reference period that ends before every evaluated forecast origin. The
  median of the same period is also reported, because a constant forecast
  has its lowest absolute error at the median, not the mean. As a
  probabilistic reference, the whole empirical distribution of that period is
  scored with the CRPS (climatology_crps).
- blend: the reference model of Nielsen et al. (1998), "A new reference for
  wind power forecasting", Wind Energy 1(1):29-34:
      p(t+k) = clim + rho(k) * (p(t) - clim)
  where rho(k) is the lag-k autocorrelation of the turbine's hourly power in
  the same reference period. It moves from persistence (rho near 1) towards
  climatology (rho near 0) as the lead time grows.
"""

import numpy as np
import pandas as pd


def persistence_forecast(context_power: np.ndarray, horizon: int) -> np.ndarray:
    """Repeat the last value of *context_power* for *horizon* steps."""
    return np.full(horizon, float(context_power[-1]))


def climatology_forecast(climatology_mean: float, horizon: int) -> np.ndarray:
    """Repeat a fixed climatological mean for *horizon* steps."""
    return np.full(horizon, float(climatology_mean))


def blend_forecast(last_power: float, climatology_mean: float, rho: np.ndarray) -> np.ndarray:
    """clim + rho[k-1] * (last_power - clim) for lead times k = 1..len(rho)."""
    rho = np.asarray(rho, dtype=np.float64)
    return climatology_mean + rho * (last_power - climatology_mean)


def climatology_crps(sorted_ref: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """CRPS of the empirical distribution of *sorted_ref* (ascending) for each
    observation in *y_true*: E|X - y| - 0.5 * E|X - X'|.

    Gives the same values as metrics.crps with *sorted_ref* as the samples of
    every time step, without building an (n_timesteps, n_ref) array.
    """
    x = np.asarray(sorted_ref, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    n = len(x)
    csum = np.concatenate([[0.0], np.cumsum(x)])
    k = np.searchsorted(x, y, side="right")  # number of reference values <= y
    e_abs = (k * y - csum[k] + (csum[n] - csum[k]) - (n - k) * y) / n
    e_pair = 2.0 * np.sum((2.0 * np.arange(n) + 1.0 - n) * x) / n ** 2
    return e_abs - 0.5 * e_pair


def lag_autocorrelation(power: pd.Series, max_lag: int) -> np.ndarray:
    """Autocorrelation at lags 1..max_lag of an hourly series indexed by time.

    Missing hours are left out pair by pair. Uses the series' own mean and
    variance, so rho(k) = mean((x_t - m)(x_{t+k} - m)) / var.
    """
    s = power.sort_index().asfreq("1h")
    x = s.to_numpy(dtype=np.float64)
    x = x - np.nanmean(x)
    var = np.nanmean(x ** 2)
    return np.array([np.nanmean(x[:-k] * x[k:]) / var for k in range(1, max_lag + 1)])


def reference_statistics(ref_df: pd.DataFrame, max_lag: int) -> dict:
    """Per-turbine reference-period statistics of hourly power (MW):
    mean, median, sorted values and lag autocorrelation rho(1..max_lag).

    *ref_df* needs the columns time, TurbID and power, one row per turbine-hour.
    """
    stats = {}
    for turb_id, g in ref_df.groupby("TurbID"):
        s = g.set_index("time")["power"]
        stats[turb_id] = {
            "mean": float(s.mean()),
            "median": float(s.median()),
            "values": np.sort(s.to_numpy(dtype=np.float64)),
            "rho": lag_autocorrelation(s, max_lag),
            "n_hours": int(len(s)),
        }
    return stats
