"""Flare detection and matching (Phase 3, tasks 2, 3, 5, 6).

How the detector works, in plain steps
  1. Average the light curve into bins and smooth it a little.
  2. Subtract the rolling quiet level (src/background.py) -> the EXCESS.
  3. Divide by the local noise -> z, the excess in "noise units".
  4. A flare is a PEAK in z that stands out: its prominence (how far it rises
     above the surrounding valleys) must be at least k noise units, and at least
     a fraction rel_prom of its own height (so small wiggles on the decay of a
     huge flare are not counted as new flares).
  5. START  = last time before the peak where the excess was still <= start_frac
              of the peak excess (the rise has not begun yet).
     END    = first time after the peak where the excess has fallen to
              end_frac (default 50%) of the peak excess, the same idea as the
              GOES end definition.
  6. Reject events that are too short or sit in missing data.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from src.background import bin_series, rolling_background, rolling_noise  # noqa: F401


@dataclass
class DetectParams:
    bin_s: int = 10                # bin length in seconds
    smooth_bins: int = 3           # smoothing window, in bins
    bg_window_min: int = 90        # background: look back this many minutes
    bg_quantile: float = 0.1       # ... and take this low percentile
    k: float = 6.0                 # minimum prominence, in noise units
    rel_prom: float = 0.2          # minimum prominence as a fraction of the peak height
    start_frac: float = 0.1
    end_frac: float = 0.5
    min_duration_s: int = 60
    min_valid_before_min: int = 10  # need this much valid data before the peak
    max_decay_h: float = 4.0
    noise_rate_floor: float = 0.0   # counts/s; used for sparse (photon-starved) bands only

    def as_dict(self):
        return asdict(self)


def prepare(b: pd.Series, p: DetectParams) -> pd.DataFrame:
    """Smoothed series, background, noise, excess and z for a binned series."""
    sm = b.rolling(p.smooth_bins, center=True, min_periods=1).mean().where(b.notna())
    bg = rolling_background(b, p.bin_s, p.bg_window_min, p.bg_quantile)
    sigma = rolling_noise(b, p.bin_s, bg, rate_floor=p.noise_rate_floor)
    e = sm - bg
    return pd.DataFrame({"smooth": sm, "bg": bg, "sigma": sigma, "e": e, "z": e / sigma})



def peak_table(z: np.ndarray, min_prominence: float = 1.0) -> dict:
    """All local maxima of z with their PROMINENCE and the two base positions.

    Prominence of a peak = its height minus the higher of the two valleys you must
    cross to reach a taller peak (or the end of the series). This is the same
    definition as scipy.signal.find_peaks, written with numpy and plain Python so
    that no compiled scipy libraries are needed (some Windows security policies
    block them). One pass from the left and one from the right, O(n) each.
    """
    n = len(z)
    empty = {"peaks": np.array([], dtype=int), "prominences": np.array([]),
             "left_bases": np.array([], dtype=int), "right_bases": np.array([], dtype=int)}
    if n < 3:
        return empty
    zl = z.tolist()

    def one_side(order):
        mn_out, arg_out = [0.0] * n, [0] * n
        st_idx, st_mn, st_arg = [], [], []
        for i in order:
            v = zl[i]
            cur_mn, cur_arg = v, i
            while st_idx and zl[st_idx[-1]] <= v:      # pop everything not taller than v
                st_idx.pop()
                m, a = st_mn.pop(), st_arg.pop()
                if m < cur_mn:
                    cur_mn, cur_arg = m, a
            mn_out[i], arg_out[i] = cur_mn, cur_arg
            st_idx.append(i)
            st_mn.append(cur_mn)
            st_arg.append(cur_arg)
        return np.array(mn_out), np.array(arg_out)

    left_min, left_arg = one_side(range(n))
    right_min, right_arg = one_side(range(n - 1, -1, -1))
    peaks = np.flatnonzero((z[1:-1] > z[:-2]) & (z[1:-1] >= z[2:])) + 1
    prom = z[peaks] - np.maximum(left_min[peaks], right_min[peaks])
    keep = prom >= min_prominence
    peaks = peaks[keep]
    return {"peaks": peaks, "prominences": prom[keep],
            "left_bases": left_arg[peaks], "right_bases": right_arg[peaks]}


def z_filled(prep: pd.DataFrame) -> np.ndarray:
    """z with missing values replaced by 0 ("no evidence of a flare")."""
    z = prep["z"].to_numpy()
    return np.where(np.isfinite(z), z, 0.0)


def make_table(prep: pd.DataFrame) -> dict:
    """Peak table for a prepared series (compute once, reuse for many settings)."""
    return peak_table(z_filled(prep))


def detect(prep: pd.DataFrame, p: DetectParams, table: dict | None = None) -> pd.DataFrame:
    """Find flares in a prepared series. Returns one row per detection.
    Pass a precomputed `table` (make_table) to speed up tuning loops."""
    e = prep["e"].to_numpy()
    z = prep["z"].to_numpy()
    valid = np.isfinite(z)
    zf = np.where(valid, z, 0.0)                  # missing -> "no evidence"
    idx = prep.index
    if table is None:
        table = peak_table(zf)
    sel = table["prominences"] >= p.k
    peaks = table["peaks"][sel]
    props = {"prominences": table["prominences"][sel],
             "left_bases": table["left_bases"][sel],
             "right_bases": table["right_bases"][sel]}
    nb = int(p.min_valid_before_min * 60 / p.bin_s)
    max_decay = int(p.max_decay_h * 3600 / p.bin_s)
    rows = []
    for j, i in enumerate(peaks):
        pe = e[i]
        if not np.isfinite(pe) or pe <= 0:
            continue
        prom = props["prominences"][j]
        if prom < p.rel_prom * zf[i]:
            continue
        lb, rb = props["left_bases"][j], props["right_bases"][j]
        seg = e[lb:i + 1]
        below = np.flatnonzero(seg <= p.start_frac * pe)
        s = lb + below[-1] if len(below) else lb
        limit = min(rb, i + max_decay, len(e) - 1)
        seg = e[i:limit + 1]
        below = np.flatnonzero(seg <= p.end_frac * pe)
        en = i + below[0] if len(below) else limit
        if (en - s) * p.bin_s < p.min_duration_s:
            continue
        if valid[max(0, i - nb):i + 1].mean() < 0.9 or valid[s:en + 1].mean() < 0.8:
            continue
        rows.append({"start": idx[s], "peak": idx[i], "end": idx[en],
                     "peak_excess": pe, "peak_z": zf[i], "prominence_z": prom,
                     "background": prep["bg"].iloc[i], "sigma": prep["sigma"].iloc[i]})
    return pd.DataFrame(rows, columns=["start", "peak", "end", "peak_excess", "peak_z",
                                       "prominence_z", "background", "sigma"])


def match_events(det_peaks, ref_peaks, tol_s: float = 300.0,
                 det_start=None, det_end=None, ref_start=None, ref_end=None):
    """One-to-one matching of detections to reference flares.

    A detection and a reference flare CAN be paired if
      (a) their peaks are within tol_s seconds, or
      (b) the reference (GOES) peak lies inside the detected start-end interval, or
      (c) the detected peak lies inside the reference start-end interval.
    Rules (b) and (c) matter for long, flat-topped flares, where two instruments can
    pick peaks tens of minutes apart. Missing reference start/end times are replaced
    by peak -10 min / peak +10 min. Among allowed pairs, the closest peaks are taken
    first, and each flare and each detection is used at most once.

    Returns (pairs, missed_ref_positions, false_detection_positions); pairs is a list
    of (ref_position, det_position, dt_seconds), dt = detected peak minus reference peak.
    """
    d = pd.DatetimeIndex(det_peaks)
    r = pd.DatetimeIndex(ref_peaks)
    if len(d) == 0 or len(r) == 0:
        return [], list(range(len(r))), list(range(len(d)))
    dt = (d.values[None, :] - r.values[:, None]) / np.timedelta64(1, "s")   # ref x det
    allowed = np.abs(dt) <= tol_s
    if det_start is not None and det_end is not None:
        ds, de = pd.DatetimeIndex(det_start).values, pd.DatetimeIndex(det_end).values
        allowed |= (r.values[:, None] >= ds[None, :]) & (r.values[:, None] <= de[None, :])
    if ref_start is not None and ref_end is not None:
        ten = pd.Timedelta(minutes=10)
        rs = pd.DatetimeIndex(pd.Series(ref_start).reset_index(drop=True).fillna(pd.Series(r - ten))).values
        re = pd.DatetimeIndex(pd.Series(ref_end).reset_index(drop=True).fillna(pd.Series(r + ten))).values
        allowed |= (d.values[None, :] >= rs[:, None]) & (d.values[None, :] <= re[:, None])
    ri_all, di_all = np.nonzero(allowed)
    order = np.argsort(np.abs(dt[ri_all, di_all]), kind="stable")
    used_r, used_d, pairs = set(), set(), []
    for o in order:
        ri, di = int(ri_all[o]), int(di_all[o])
        if ri in used_r or di in used_d:
            continue
        used_r.add(ri)
        used_d.add(di)
        pairs.append((ri, di, float(dt[ri, di])))
    missed = [i for i in range(len(r)) if i not in used_r]
    false = [i for i in range(len(d)) if i not in used_d]
    return pairs, missed, false


BUCKET_EDGES = [0, 1e-6, 3e-6, 1e-5, np.inf]
BUCKET_LABELS = ["A-B", "C1-C2.9", "C3-C9.9", "M and above"]


def flux_bucket(flux) -> pd.Series:
    return pd.cut(pd.Series(flux), BUCKET_EDGES, labels=BUCKET_LABELS)


def flux_to_class(flux: float) -> str:
    """GOES-style class label from a flux in W/m2, e.g. 3.4e-6 -> 'C3.4'."""
    if not np.isfinite(flux) or flux <= 0:
        return "?"
    for letter, base in (("X", 1e-4), ("M", 1e-5), ("C", 1e-6), ("B", 1e-7), ("A", 1e-8)):
        if flux >= base or letter == "A":
            return f"{letter}{flux / base:.1f}"