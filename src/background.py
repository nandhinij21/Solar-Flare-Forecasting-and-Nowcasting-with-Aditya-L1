"""Background and noise estimation for count-rate light curves (Phase 3, task 1).

The idea: a flare is a rise ABOVE the quiet level, so first we need a quiet level
that follows the data (it changes from day to day and within a day) but is not
pulled up by the flares themselves. We use a rolling LOW percentile of the
recent past: flares are rare and high, so the low percentile ignores them.

Everything here is CAUSAL: the value at time t uses only data up to t, so the
same code could run on a live data stream.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def bin_series(x: pd.Series, bin_s: int, min_valid_frac: float = 0.5) -> pd.Series:
    """Average a 1-second series into bins of bin_s seconds.

    A bin is missing (NaN) if fewer than min_valid_frac of its seconds are valid,
    so gaps stay gaps.
    """
    r = x.resample(f"{bin_s}s")
    return r.mean().where(r.count() >= min_valid_frac * bin_s)


def rolling_background(b: pd.Series, bin_s: int, window_min: int = 90,
                       quantile: float = 0.1) -> pd.Series:
    """Quiet level: the `quantile` of the binned series over the previous
    `window_min` minutes (needs at least a quarter of the window filled)."""
    w = int(window_min * 60 / bin_s)
    return b.rolling(w, min_periods=max(10, w // 4)).quantile(quantile)


def rolling_noise(b: pd.Series, bin_s: int, bg: pd.Series,
                  window_min: int = 60, rate_floor: float = 0.0) -> pd.Series:
    """Typical bin-to-bin scatter (counts/s), estimated from the previous hour.

    Two estimates, and we take the larger:
      empirical  1.4826 * median(|difference of neighbouring bins|) / sqrt(2)
                 (robust: flares barely change a median)
      Poisson    sqrt(background rate / bin length): the unavoidable photon
                 noise, which matters for sparse bands where the empirical
                 estimate is 0 because most bins are 0.
    """
    w = int(window_min * 60 / bin_s)
    d = b.diff().abs()
    mad = d.rolling(w, min_periods=max(10, w // 4)).median()
    empirical = 1.4826 * mad / np.sqrt(2)
    # rate_floor (counts/s): for very sparse bands the low-percentile background can be 0,
    # which would make the Poisson noise 0. Using at least this quiet rate keeps it realistic.
    poisson = np.sqrt(np.clip(bg, rate_floor, None) / bin_s)
    return np.maximum(empirical, poisson).clip(lower=1e-3)