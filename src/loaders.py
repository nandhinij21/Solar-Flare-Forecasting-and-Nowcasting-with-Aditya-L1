"""Step 1 loader: SoLEXS, HEL1OS and GOES-19 -> clean tables on one UTC clock.

Every function returns a pandas DataFrame indexed by UTC time, ONE ROW PER
SECOND, covering exactly one day (86,400 rows, 00:00:00 to 23:59:59).
A value is NaN (missing) when the instrument was not in a good time interval
(GTI) or when GOES flagged the second as bad. Nothing is ever filled with
made-up numbers, with the two documented exceptions marked ASSUMPTION below.

Main functions
    load_solexs(day)        soft X-ray counts/s from SoLEXS (SDD1, SDD2)
    load_hel1os(day)        hard X-ray counts/s from HEL1OS (20 band columns)
    load_goes(day)          GOES-19 X-ray flux (W/m^2), XRS-A and XRS-B
    load_day(day)           all three side by side in ONE table
    load_goes_flares()      the official flare list (one row per flare)
    study_days()            list of study days from config.yaml (minus dropped)
    coverage(df)            % of valid seconds in each column

`day` can be "2026-05-01", a datetime.date, or a pandas Timestamp.
"""
from __future__ import annotations

import re
import warnings
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml
from astropy.io import fits

# ---------------------------------------------------------------- paths ----
ROOT = Path(__file__).resolve().parents[1]          # the project folder
INTERIM = ROOT / "data" / "interim"                 # made by extract_needed.py
GOES_FLUX_DIR = ROOT / "data" / "raw" / "goes" / "flux"
GOES_FLARE_DIR = ROOT / "data" / "raw" / "goes" / "flares"
CONFIG = ROOT / "config.yaml"

SECONDS_PER_DAY = 86_400
MJD_AT_UNIX_EPOCH = 40_587.0     # HEL1OS times are MJD; Unix epoch = MJD 40587

# Fixed list of HEL1OS columns, so every day has the same columns even if a
# day has no HEL1OS data at all.
HEL1OS_COLUMNS = (
    [f"cdte{n}_{b}keV" for n in (1, 2)
     for b in ("5_20", "20_30", "30_40", "40_60", "1p8_90")]
    + [f"czt{n}_{b}keV" for n in (1, 2)
       for b in ("20_40", "40_60", "60_80", "80_150", "18_160")]
)
SOLEXS_COLUMNS = ["solexs_sdd1", "solexs_sdd2"]
GOES_COLUMNS = ["goes_xrsa", "goes_xrsb"]


# -------------------------------------------------------- small helpers ----
def _as_date(day) -> date:
    """Accept '2026-05-01', date, datetime or Timestamp -> datetime.date."""
    if isinstance(day, datetime):
        return day.date()
    if isinstance(day, date):
        return day
    return pd.Timestamp(day).date()


def _day_grid(day: date) -> pd.DatetimeIndex:
    """The 86,400 one-second timestamps of a day (UTC, no timezone attached)."""
    return pd.date_range(pd.Timestamp(day), periods=SECONDS_PER_DAY,
                         freq="s", name="time_utc")


def _unix_to_index(unix_seconds) -> pd.DatetimeIndex:
    """Unix seconds -> timestamps snapped to the NEAREST whole second.

    Snapping moves a sample by at most 0.5 s. A flare lasts minutes, so this
    does not matter, and it lets all instruments share one 1-second grid.
    """
    whole = np.rint(np.asarray(unix_seconds, dtype="float64")).astype("int64")
    return pd.to_datetime(whole, unit="s")


def _mjd_to_unix(mjd) -> np.ndarray:
    return (np.asarray(mjd, dtype="float64") - MJD_AT_UNIX_EPOCH) * 86_400.0


def _gti_mask(day: date, starts_unix, stops_unix) -> np.ndarray:
    """Boolean array (86,400 long): True for seconds inside a good interval."""
    day_start = (pd.Timestamp(day) - pd.Timestamp("1970-01-01")).total_seconds()
    mask = np.zeros(SECONDS_PER_DAY, dtype=bool)
    for s, e in zip(np.atleast_1d(starts_unix), np.atleast_1d(stops_unix)):
        lo = max(0, int(np.ceil(s - day_start)))
        hi = min(SECONDS_PER_DAY - 1, int(np.floor(e - day_start)))
        if hi >= lo:
            mask[lo:hi + 1] = True
    return mask


def _series_on_grid(values, index: pd.DatetimeIndex,
                    grid: pd.DatetimeIndex) -> pd.Series:
    """Put samples on the day grid; if two samples land on one second, average."""
    s = pd.Series(np.asarray(values, dtype="float64"), index=index)
    s = s.groupby(level=0).mean()
    return s.reindex(grid)


def _open_netcdf(path: Path) -> xr.Dataset:
    """Open a NetCDF file, trying the available readers in turn.

    'netcdf4' is the usual one. On some Windows computers a security policy
    (Smart App Control / Application Control) blocks the netCDF4 library, so
    we fall back to 'h5netcdf', which reads the same files.
    """
    problems = []
    for engine in ("netcdf4", "h5netcdf"):
        try:
            return xr.open_dataset(path, engine=engine)
        except Exception as exc:               # ImportError, OSError, ValueError
            problems.append(f"  - {engine}: {type(exc).__name__}: {exc}")
    raise RuntimeError(f"Could not open {path.name} with any NetCDF reader:\n"
                       + "\n".join(problems))


# --------------------------------------------------------------- SoLEXS ----
def load_solexs(day) -> pd.DataFrame:
    """SoLEXS soft X-ray count rate (counts/s). Columns: solexs_sdd1/sdd2.

    SDD1 normally has no light curve (only an empty GTI file), so its column
    is all NaN. SDD2 is the working detector so far.
    """
    day = _as_date(day)
    grid = _day_grid(day)
    out = pd.DataFrame(np.nan, index=grid, columns=SOLEXS_COLUMNS)
    ymd = day.strftime("%Y%m%d")
    folder = INTERIM / "solexs" / ymd
    if not folder.exists():
        warnings.warn(f"SoLEXS: no extracted folder for {day} ({folder})")
        return out

    for sdd in (1, 2):
        lc = folder / f"AL1_SOLEXS_{ymd}_SDD{sdd}_L1.lc"
        gti = folder / f"AL1_SOLEXS_{ymd}_SDD{sdd}_L1.gti"
        if not lc.exists():
            continue                                   # e.g. SDD1: stays NaN
        with fits.open(lc) as h:
            data = h[1].data
            s = _series_on_grid(data["COUNTS"], _unix_to_index(data["TIME"]), grid)
        if gti.exists():
            with fits.open(gti) as h:
                g = h[1].data
                mask = _gti_mask(day, g["START"], g["STOP"])
            s[~mask] = np.nan                          # outside GTI -> missing
        else:
            warnings.warn(f"SoLEXS SDD{sdd}: no GTI file for {day}; not masked")
        out[f"solexs_sdd{sdd}"] = s
    return out


# --------------------------------------------------------------- HEL1OS ----
_BAND_RE = re.compile(r"(CDTE|CZT)(\d)_LC_BAND_([\d.]+)KEV_TO_([\d.]+)KEV",
                      re.IGNORECASE)


def _band_column(extname: str):
    """'CDTE1_LC_BAND_5.00KEV_TO_20.00KEV' -> ('cdte1_5_20keV', 'cdte1')."""
    m = _BAND_RE.search(extname or "")
    if not m:
        return None, None
    kind, n, lo, hi = m.groups()
    fmt = lambda x: f"{float(x):g}".replace(".", "p")
    det = f"{kind.lower()}{n}"
    return f"{det}_{fmt(lo)}_{fmt(hi)}keV", det


def _hel1os_chunk_dirs(day: date):
    """HEL1OS files are ~12 h chunks named by START time, so look at chunks
    that started on this day or the day before (a chunk can cross midnight)."""
    base = INTERIM / "hel1os"
    found = []
    for d in (day - timedelta(days=1), day):
        found += sorted(base.glob(d.strftime("%Y%m%d") + "_*"))
    return [p for p in found if p.is_dir()]


def load_hel1os(day) -> pd.DataFrame:
    """HEL1OS hard X-ray count rate (counts/s), 20 band columns.

    Names look like cdte1_5_20keV or czt2_80_150keV (detector, then energy
    band in keV; '1p8' means 1.8).

    ASSUMPTION (check it!): each band table in a file is trimmed to start at
    its first non-zero second. So a second that is INSIDE the good time
    interval but has no row is treated as 0 counts. Seconds OUTSIDE the good
    time intervals (e.g. the ~10 minute gap between chunks) stay NaN.
    """
    day = _as_date(day)
    grid = _day_grid(day)
    out = pd.DataFrame(np.nan, index=grid, columns=HEL1OS_COLUMNS)

    series = {}                                   # column -> Series
    detector_of = {}                              # column -> 'cdte1', ...
    gti = {d: np.zeros(SECONDS_PER_DAY, dtype=bool)
           for d in ("cdte1", "cdte2", "czt1", "czt2")}
    used_chunks = 0

    for chunk in _hel1os_chunk_dirs(day):
        # 1) good time intervals of this chunk, per detector
        chunk_gti = {}
        for det in gti:
            f = chunk / "aux" / f"gti{det}.fits"
            if f.exists():
                with fits.open(f) as h:
                    g = h[1].data
                    chunk_gti[det] = _gti_mask(day, _mjd_to_unix(g["tstart"]),
                                               _mjd_to_unix(g["tstop"]))
        if not any(m.any() for m in chunk_gti.values()):
            continue                              # chunk does not touch this day
        used_chunks += 1
        for det, m in chunk_gti.items():
            gti[det] |= m

        # 2) the light curves of this chunk
        for kind in ("cdte", "czt"):
            for n in (1, 2):
                f = chunk / kind / f"lightcurve_{kind}{n}.fits"
                if not f.exists():
                    continue
                with fits.open(f) as h:
                    for hdu in h[1:]:
                        col, det = _band_column(hdu.name)
                        if col is None:
                            continue
                        idx = _unix_to_index(_mjd_to_unix(hdu.data["MJD"]))
                        s = _series_on_grid(hdu.data["CTR"], idx, grid)
                        series[col] = (s if col not in series
                                       else series[col].combine_first(s))
                        detector_of[col] = det

    if used_chunks == 0:
        warnings.warn(f"HEL1OS: no data chunk covers {day}")
        return out

    # 3) apply good-time-intervals and the zero-fill assumption
    for col, s in series.items():
        m = gti[detector_of[col]]
        s = s.copy()
        s[m & s.isna()] = 0.0                     # inside GTI, no row -> 0 counts
        s[~m] = np.nan                            # outside GTI -> missing
        out[col] = s
    return out


# ----------------------------------------------------------------- GOES ----
def load_goes(day) -> pd.DataFrame:
    """GOES-19 1-second X-ray flux in W/m^2. Columns: goes_xrsa, goes_xrsb.

    XRS-B (0.1-0.8 nm) is the channel that defines flare class (C, M, X).
    Seconds with any quality flag set (flag != 0) become NaN.
    """
    day = _as_date(day)
    grid = _day_grid(day)
    out = pd.DataFrame(np.nan, index=grid, columns=GOES_COLUMNS)
    files = sorted(GOES_FLUX_DIR.glob(f"*flx1s_g19_d{day:%Y%m%d}_*.nc"))
    if not files:
        warnings.warn(f"GOES: no flux file for {day} in {GOES_FLUX_DIR}")
        return out

    with _open_netcdf(files[-1]) as ds:           # newest version if several
        index = pd.DatetimeIndex(ds["time"].values).round("s")
        for name in ("xrsa", "xrsb"):
            flux = ds[f"{name}_flux"].values.astype("float64")
            flags = ds[f"{name}_flags"].values.astype("float64")
            bad = (flags != 0) | np.isnan(flags) | np.isnan(flux)

            s = _series_on_grid(flux, index, grid)
            # GOES timestamps drift slightly against the whole second, so
            # rounding can leave a one-second hole: fill ONLY single-second holes.
            s = s.interpolate(limit=1, limit_area="inside")
            bad_s = _series_on_grid(bad.astype(float), index, grid).fillna(0) > 0
            out[f"goes_{name}"] = s.where(~bad_s)
    return out


# ------------------------------------------------------------ all three ----
def load_day(day) -> pd.DataFrame:
    """SoLEXS + HEL1OS + GOES for one day, side by side on one UTC grid."""
    return pd.concat([load_solexs(day), load_hel1os(day), load_goes(day)], axis=1)


def coverage(df: pd.DataFrame) -> pd.Series:
    """Percent of seconds with a valid (non-missing) value, per column."""
    return (df.notna().mean() * 100).round(2)


# ---------------------------------------------------- flares and settings ----
def load_goes_flares() -> pd.DataFrame:
    """Official GOES-19 flare list: one row per flare.

    Columns: flare_id, start, peak, end (may be NaT), flare_class (e.g. 'C7.5'),
    class_letter, peak_flux (W/m^2), background (W/m^2). Times are UTC.
    The raw file stores each flare as up to four rows (START, PEAK, END,
    POST_EVENT); this puts them back into one row. Flares without a peak row
    are dropped; flares without an end row keep end = NaT.
    """
    files = sorted(GOES_FLARE_DIR.glob("*flsum_g19_s*_e*.nc"))
    if not files:
        raise FileNotFoundError(f"No long GOES-19 flare summary in {GOES_FLARE_DIR}")
    with _open_netcdf(files[-1]) as ds:
        df = ds.to_dataframe().reset_index()
    df = df[df["flare_id"].notna()]

    def pick(status):
        part = df[df["status"] == status]
        return part[~part["flare_id"].duplicated()].set_index("flare_id")

    start, peak, end = pick("EVENT_START"), pick("EVENT_PEAK"), pick("EVENT_END")
    flares = pd.DataFrame({
        "start": start["time"],
        "peak": peak["time"],
        "end": end["time"],
        "flare_class": peak["flare_class"],
        "peak_flux": peak["xrsb_flux"].astype("float64"),
        "background": peak["background_flux"].astype("float64"),
    })
    flares = flares.dropna(subset=["peak"]).reset_index()
    flares["flare_id"] = flares["flare_id"].astype("int64")
    flares["class_letter"] = flares["flare_class"].str[0]
    return flares.sort_values("peak").reset_index(drop=True)


def study_days() -> list[date]:
    """Every day from config.yaml study_period, minus dropped_days."""
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    start = _as_date(cfg["study_period"]["start"])
    end = _as_date(cfg["study_period"]["end"])
    dropped = {_as_date(d) for d in cfg.get("dropped_days", [])}
    days, d = [], start
    while d <= end:
        if d not in dropped:
            days.append(d)
        d += timedelta(days=1)
    return days