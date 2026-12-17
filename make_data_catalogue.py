"""Phase 1 deliverable: the data catalogue, with coverage, background and noise.

Run from the project root:
    python make_data_catalogue.py                                  # all study days
    python make_data_catalogue.py --days 2026-05-01 2026-05-02     # quick test

What it measures, per day and per column (1-second data):
    valid %       share of the day's 86,400 seconds that hold a usable value
    background    typical QUIET level: the 20th percentile of the 1-minute
                  averages (flares sit above this, so they do not inflate it)
    noise         second-to-second scatter: 1.4826 * MAD of the 1-second
                  differences / sqrt(2). Robust, so flares barely affect it.
                  For photon-counting columns the expected Poisson scatter,
                  sqrt(quiet mean rate), is used if it is larger (sparse bands
                  are mostly zeros, which would make the MAD estimate 0).
    zero %        share of valid seconds with exactly 0 counts (high = the band
                  is photon-starved and mostly shows Poisson noise)

Outputs
    reports/data_catalogue.md        tables ready to paste into the report
    reports/data_catalogue.csv       one row per column
    reports/daily_stats.csv          one row per day and column
    reports/figures/coverage_background.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.loaders import load_day, study_days

DEFAULT_HEL1OS = [
    "cdte1_5_20keV", "cdte2_5_20keV", "cdte1_20_30keV", "cdte2_20_30keV",
    "cdte1_30_40keV", "cdte2_30_40keV", "cdte1_40_60keV",
    "czt1_20_40keV", "czt2_20_40keV",
]
REPORTS = Path("reports")


def selected_columns():
    """SoLEXS, GOES and the HEL1OS columns (from config.yaml if listed there)."""
    try:
        with open("config.yaml") as fh:
            hel = yaml.safe_load(fh).get("hel1os_features", DEFAULT_HEL1OS)
    except FileNotFoundError:
        hel = DEFAULT_HEL1OS
    return ["solexs_sdd2", "goes_xrsb", "goes_xrsa"] + list(hel)


def day_stats(x: pd.Series, counts: bool = True):
    """valid %, quiet background, second-to-second noise, zero % for one day.
    counts=True for photon-count columns (SoLEXS, HEL1OS); False for GOES flux."""
    valid = x.notna().mean() * 100
    minute = x.resample("1min").mean()
    background = minute.quantile(0.2) if minute.notna().sum() >= 60 else np.nan
    d = x.diff().dropna()
    if len(d) > 600:
        noise = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
    else:
        noise = np.nan
    v = x.dropna()
    if counts and len(v) > 600:
        quiet_mean = v[v <= v.quantile(0.99)].mean()      # ignore the flare tail
        noise = max(noise, np.sqrt(quiet_mean)) if not np.isnan(noise) else np.sqrt(quiet_mean)
    zero = (v == 0).mean() * 100 if len(v) else np.nan
    return valid, background, noise, zero


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def fmt(v, digits=3):
    if pd.isna(v):
        return "n/a"
    return f"{v:.{digits}g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", nargs="*", help="dates like 2026-05-01 (default: study days)")
    args = ap.parse_args()
    days = ([pd.Timestamp(d).date() for d in args.days] if args.days else study_days())
    cols = selected_columns()

    rows = []
    for i, day in enumerate(days, 1):
        df = load_day(day)
        for col in cols:
            valid, bg, noise, zero = day_stats(df[col], counts=not col.startswith("goes"))
            rows.append({"day": pd.Timestamp(day), "column": col, "valid_pct": valid,
                         "background": bg, "noise": noise, "zero_pct": zero})
        if i % 10 == 0:
            print(f"  ...{i}/{len(days)} days done")

    daily = pd.DataFrame(rows)
    REPORTS.mkdir(exist_ok=True)
    daily.to_csv(REPORTS / "daily_stats.csv", index=False)

    # ----------------------------------------------- per-column summary
    summ = []
    for col in cols:
        d = daily[daily["column"] == col]
        has = d[d["valid_pct"] > 0]
        summ.append({
            "column": col,
            "days_with_data": f"{len(has)}/{len(d)}",
            "coverage_pct": round(d["valid_pct"].mean(), 2),
            "background_median": d["background"].median(),
            "background_5pct": d["background"].quantile(0.05),
            "background_95pct": d["background"].quantile(0.95),
            "noise_median": d["noise"].median(),
            "zero_pct_median": d["zero_pct"].median(),
        })
    summary = pd.DataFrame(summ)
    summary.to_csv(REPORTS / "data_catalogue.csv", index=False)

    # ------------------------------------------------- quality issues
    def days_where(col, cond):
        d = daily[daily["column"] == col]
        return [str(x.date()) for x in d.loc[cond(d["valid_pct"]), "day"]]

    def lists(col):
        """(days with no data, days partly covered <90%) for one column."""
        none = days_where(col, lambda v: v == 0)
        part = days_where(col, lambda v: (v > 0) & (v < 90))
        return none, part

    slx_missing, slx_partial = lists("solexs_sdd2")
    hxr_missing, hxr_partial = lists("cdte1_5_20keV")
    goes_missing, goes_partial = lists("goes_xrsb")
    goes = daily[(daily["column"] == "goes_xrsb") & (daily["valid_pct"] > 0)]
    goes_flagged = 100 - goes["valid_pct"].mean() if len(goes) else np.nan

    def day_text(none, part):
        bits = []
        if none:
            bits.append("no data on " + ", ".join(none))
        if part:
            bits.append("partly covered (<90%) on " + ", ".join(part))
        return "; ".join(bits) if bits else "complete on every day"

    # ----------------------------------------------- write the markdown
    n_days = daily["day"].nunique()
    first, last = daily["day"].min().date(), daily["day"].max().date()
    instruments = pd.DataFrame([
        ["SoLEXS (soft X-ray), Aditya-L1", "Level-1 (FITS)", "about 2-22 keV, one broad band (per instrument paper)",
         "1 s light curve", "SDD2 (SDD1 has no light curve in the files seen)", "Unix seconds"],
        ["HEL1OS (hard X-ray), Aditya-L1", "Level-1 (FITS), ~12 h chunks",
         "CdTe: 5-20, 20-30, 30-40, 40-60 keV (+1.8-90 broad). CZT: 20-40, 40-60, 60-80, 80-150 keV (+18-160 broad)",
         "1 s light curve (photon events exist, not used)", "CdTe1, CdTe2, CZT1, CZT2", "MJD (fractional-second offsets differ per band)"],
        ["GOES-19 XRS (reference)", "Level-2 science quality (NetCDF)",
         "XRS-B 0.1-0.8 nm (about 1.5-12.4 keV); XRS-A 0.05-0.4 nm (about 3.1-24.8 keV)",
         "1 s flux + official flare list", "XRS-A, XRS-B", "UTC datetimes with sub-second drift"],
    ], columns=["Instrument", "Level / format", "Energy range", "Resolution", "Detectors", "Time stamps"])

    table = summary.copy()
    for c in ["background_median", "background_5pct", "background_95pct", "noise_median"]:
        table[c] = table[c].map(fmt)
    table["zero_pct_median"] = table["zero_pct_median"].map(lambda v: fmt(v, 3))

    text = f"""# Data catalogue

Study period: {first} to {last} ({n_days} days analysed; days dropped in config.yaml are excluded).
Units: SoLEXS and HEL1OS in counts per second; GOES in W/m2. All series on a 1-second UTC grid (see `src/loaders.py`).

## 1. Instruments and products

{md_table(instruments)}

## 2. Coverage, background and noise per column

- coverage_pct: average share of seconds with a usable value over the analysed days.
- background: quiet level (20th percentile of 1-minute means); the 5-95% range is across days.
- noise: second-to-second scatter (robust). zero_pct: share of seconds with exactly 0 counts.

{md_table(table)}

## 3. Quality issues found

- SoLEXS: {day_text(slx_missing, slx_partial)}. SDD1 holds no light curve in the files seen, so only SDD2 is used.
- HEL1OS (judged by CdTe1 5-20 keV): {day_text(hxr_missing, hxr_partial)}. Files are ~12 h chunks with a gap of about 10 minutes between them on most days, treated as missing.
- GOES-19 XRS-B: {day_text(goes_missing, goes_partial)}; about {fmt(goes_flagged, 2)}% of seconds are flagged (particle spikes, eclipse, invalid mode, missing) and set to missing.
- HEL1OS band tables start at the first photon, so seconds inside the good time interval with no row are treated as 0 counts (assumption, see loaders.py).
- Timestamps are rounded to the nearest whole second (at most 0.5 s error).
- SAA passages and Earth eclipses are not relevant for Aditya-L1 at L1, as far as I know; GOES-19 (geostationary) is affected by eclipses and particle events, handled through its quality flags.
"""
    (REPORTS / "data_catalogue.md").write_text(text, encoding="utf-8")

    # -------------------------------------------------------------- figure
    pv = daily.pivot(index="day", columns="column", values="valid_pct")
    bg = daily.pivot(index="day", columns="column", values="background")
    fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    for col in ["solexs_sdd2", "cdte1_5_20keV", "czt1_20_40keV", "goes_xrsb"]:
        if col in pv:
            ax[0].plot(pv.index, pv[col], marker=".", lw=0.8, label=col)
    ax[0].set_ylabel("valid seconds (%)")
    ax[0].legend(fontsize=7, ncol=4)
    for a, col, lab in [(ax[1], "solexs_sdd2", "SoLEXS background\n(counts/s)"),
                        (ax[2], "cdte1_5_20keV", "CdTe1 5-20 keV background\n(counts/s)"),
                        (ax[3], "goes_xrsb", "GOES XRS-B background\n(W/m2)")]:
        if col in bg:
            a.plot(bg.index, bg[col], marker=".", lw=0.8)
        a.set_ylabel(lab, fontsize=8)
    ax[0].set_title("Daily coverage and quiet-level background")
    fig.autofmt_xdate()
    fig.tight_layout()
    (REPORTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORTS / "figures" / "coverage_background.png", dpi=90)

    print(summary.to_string(index=False))
    print("\nWrote reports/data_catalogue.md, data_catalogue.csv, daily_stats.csv "
          "and figures/coverage_background.png")


if __name__ == "__main__":
    main()