"""Phase 2 deliverables: annotated flare gallery, Neupert test, and the link
between SoLEXS size and GOES class (which also shows the detection limit).

Run from the project root:
    python step2_flare_analysis.py
    python step2_flare_analysis.py --also 2026-06-06T14:01 2026-05-02T12:11
    python step2_flare_analysis.py --days 2026-05-01 2026-05-02        # quick test

--also adds flares to the gallery by their GOES peak time (matched within 2 min).

Three parts
  1. NEUPERT TEST   Hard X-rays should look like the RATE OF CHANGE (derivative)
                    of soft X-rays. For each flare of class C3+ we correlate the
                    HEL1OS rate with the positive derivative of SoLEXS, for
                    several time shifts ("lag scan"). If the effect is real, the
                    correlation should be highest near a shift of 0 s.
  2. AMPLITUDE      For every flare in the GOES list: how far does SoLEXS rise
                    above its background, compared with the GOES peak flux? This
                    shows how well SoLEXS size predicts class, and which small
                    flares are lost in the noise (the detection limit).
  3. GALLERY        Annotated pictures: GOES start (green), peak (red), end
                    (blue), with all instruments and the Neupert comparison.

Outputs
    reports/step2_neupert.csv, step2_solexs_vs_goes.csv
    reports/figures/neupert_lag_scan.png, solexs_vs_goes_amplitude.png
    reports/figures/gallery_annotated/*.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.loaders import load_day, load_goes_flares, study_days

SOFT = "solexs_sdd2"
HARD_5_20 = ["cdte1_5_20keV", "cdte2_5_20keV"]
HARD_20_30 = ["cdte1_20_30keV", "cdte2_20_30keV"]
HARD_CZT = ["czt1_20_40keV", "czt2_20_40keV"]
MIN_FLUX_NEUPERT = 3e-6          # C3 and above
MIN_VALID = 0.8
LAGS = np.arange(-240, 241, 20)  # seconds
MIN = pd.Timedelta(minutes=1)

REPORTS = Path("reports")
FIG = REPORTS / "figures"
GALLERY = FIG / "gallery_annotated"


# ------------------------------------------------------------- helpers ----
def roll(s: pd.Series, n: int) -> pd.Series:
    """Centered moving average over n seconds (ignores missing seconds)."""
    return s.rolling(n, center=True, min_periods=n // 2).mean()


def hsum(df: pd.DataFrame, cols) -> pd.Series:
    """Sum of detectors; missing if any detector is missing."""
    return df[cols].sum(axis=1, min_count=len(cols))


def soft_derivative(df: pd.DataFrame) -> pd.Series:
    """Positive rate of change of SoLEXS: central difference over 30 s of the
    30 s-smoothed curve (counts/s per second). Only rises count (decay -> 0)."""
    soft = roll(df[SOFT], 30)
    return ((soft.shift(-15) - soft.shift(15)) / 30.0).clip(lower=0)


def flare_start(f):
    """GOES start time, or 10 minutes before the peak if the list has none."""
    return f["start"] if pd.notna(f["start"]) else f["peak"] - 10 * MIN


# ------------------------------------------------------ 1. Neupert test ----
def neupert_for_flare(df: pd.DataFrame, f, deriv: pd.Series):
    t0, t1 = flare_start(f) - 5 * MIN, f["peak"] + 5 * MIN
    need = MIN_VALID * (t1 - t0).total_seconds()
    out = {"flare_id": f["flare_id"], "class": f["flare_class"],
           "class_letter": f["class_letter"], "peak": f["peak"]}
    scans = {}
    for name, cols in (("hxr_5_20", HARD_5_20), ("hxr_20_30", HARD_20_30)):
        hard = roll(hsum(df, cols), 30)
        both = pd.DataFrame({"h": hard, "d": deriv}).loc[t0:t1]
        if both.notna().all(axis=1).sum() < need:
            out[f"{name}_r0"] = np.nan
            continue
        corr = []
        for lag in LAGS:                     # compare hard(t) with deriv(t + lag)
            w = pd.DataFrame({"h": hard, "d": deriv.shift(-lag)}).loc[t0:t1].dropna()
            corr.append(w["h"].corr(w["d"]) if len(w) > 60 else np.nan)
        scans[name] = np.array(corr)
        out[f"{name}_r0"] = corr[list(LAGS).index(0)]
    return out, scans


# -------------------------------------------------------- 2. Amplitude ----
def amplitude_for_flare(sm: pd.Series, f):
    pk = f["peak"]
    base = sm.loc[pk - 90 * MIN: pk - 30 * MIN]
    win = sm.loc[pk - 5 * MIN: pk + 5 * MIN]
    if base.notna().sum() < 600 or win.notna().mean() < MIN_VALID:
        return None
    quiet = base[base <= base.quantile(0.99)]
    noise = max(quiet.std(), 0.1)
    bg = base.median()
    return {"flare_id": f["flare_id"], "class": f["flare_class"],
            "class_letter": f["class_letter"], "peak": pk,
            "goes_peak_flux": f["peak_flux"], "solexs_background": bg,
            "solexs_noise": noise, "solexs_peak_excess": win.max() - bg}


# ---------------------------------------------------------- 3. Gallery ----
def draw_annotated(f, w: pd.DataFrame):
    deriv = soft_derivative(w)
    # 20-30 keV is mostly non-thermal, so it is the cleanest band for the
    # Neupert comparison (5-20 keV also contains hot thermal plasma)
    hard = roll(hsum(w, HARD_20_30), 30)
    panels = [
        ("goes_xrsb", None, "GOES-19 XRS-B\n(W/m2)"),
        (SOFT, None, "SoLEXS SDD2\n(counts/s)"),
        (None, HARD_5_20, "HEL1OS CdTe1+2\n5-20 keV"),
        (None, HARD_20_30, "HEL1OS CdTe1+2\n20-30 keV"),
        (None, HARD_CZT, "HEL1OS CZT1+2\n20-40 keV"),
    ]
    fig, axes = plt.subplots(len(panels) + 1, 1, figsize=(10, 12), sharex=True)
    for ax, (col, cols, label) in zip(axes, panels):
        y = w[col] if col else hsum(w, cols)
        ax.plot(w.index, y, lw=0.4, color="0.65")
        ax.plot(w.index, roll(y, 10), lw=1.2)
        ax.set_ylabel(label, fontsize=8)
    # Neupert panel: both curves scaled to their own maximum
    ax = axes[-1]
    hmax, dmax = hard.max(), deriv.max()
    if pd.notna(hmax) and hmax > 0:
        ax.plot(w.index, hard / hmax, label="hard X-ray 20-30 keV (30 s avg)")
    if pd.notna(dmax) and dmax > 0:
        ax.plot(w.index, deriv / dmax, label="rise rate of SoLEXS (30 s)")
    ax.set_ylabel("Neupert check\n(each scaled to its max)", fontsize=8)
    ax.legend(fontsize=7, loc="upper right")
    for a in axes:
        if pd.notna(f["start"]):
            a.axvline(f["start"], color="green", ls="--", lw=1)
        a.axvline(f["peak"], color="red", lw=1)
        if pd.notna(f["end"]):
            a.axvline(f["end"], color="blue", ls="--", lw=1)
    end_txt = f"{f['end']:%H:%M}" if pd.notna(f["end"]) else "not listed"
    start_txt = f"{f['start']:%H:%M}" if pd.notna(f["start"]) else "not listed"
    axes[0].set_title(f"{f['flare_class']} flare, {f['peak']:%Y-%m-%d} UTC - GOES start {start_txt} "
                      f"(green), peak {f['peak']:%H:%M} (red), end {end_txt} (blue)", fontsize=9)
    fig.tight_layout()
    GALLERY.mkdir(parents=True, exist_ok=True)
    path = GALLERY / f"{f['peak']:%Y%m%d_%H%M}_{f['flare_class']}.png"
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", nargs="*", help="dates like 2026-05-01 (default: study days)")
    ap.add_argument("--also", nargs="*", default=[],
                    help="extra gallery flares by GOES peak time, e.g. 2026-06-06T14:01")
    args = ap.parse_args()
    days = ([pd.Timestamp(d).date() for d in args.days] if args.days else study_days())
    try:
        with open("config.yaml") as fh:
            seed = int(yaml.safe_load(fh).get("random_seed", 42))
    except FileNotFoundError:
        seed = 42

    flares = load_goes_flares()
    flares = flares[flares["peak"].dt.date.isin(days)]
    print(f"{len(days)} days, {len(flares)} flares in the GOES list "
          f"({(flares['peak_flux'] >= MIN_FLUX_NEUPERT).sum()} of class C3+)\n")

    neu, scans_all, amp, candidates = [], {"hxr_5_20": [], "hxr_20_30": []}, [], []
    for i, day in enumerate(days, 1):
        todays = flares[flares["peak"].dt.date == day]
        if todays.empty:
            continue
        df = load_day(day)
        if df[SOFT].notna().sum() == 0:
            continue                                    # no SoLEXS that day
        deriv = soft_derivative(df)
        sm = roll(df[SOFT], 10)
        for _, f in todays.iterrows():
            a = amplitude_for_flare(sm, f)
            if a:
                amp.append(a)
            if f["peak_flux"] >= MIN_FLUX_NEUPERT:
                res, scans = neupert_for_flare(df, f, deriv)
                neu.append(res)
                for k, v in scans.items():
                    scans_all[k].append(v)
                end = f["end"] if pd.notna(f["end"]) else f["peak"] + 30 * MIN
                lo = flare_start(f) - 15 * MIN
                hi = min(end, f["peak"] + 120 * MIN) + 15 * MIN
                candidates.append((f, df.loc[lo:hi].copy()))
        if i % 10 == 0:
            print(f"  ...{i}/{len(days)} days done")

    REPORTS.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------- 1. Neupert
    n = pd.DataFrame(neu)
    n.to_csv(REPORTS / "step2_neupert.csv", index=False)
    print("\n1. NEUPERT TEST (hard X-ray rate vs rise rate of SoLEXS, flares C3+)")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, label in (("hxr_5_20", "CdTe 5-20 keV"), ("hxr_20_30", "CdTe 20-30 keV")):
        arr = np.array(scans_all[name])
        r0 = n[f"{name}_r0"].dropna() if f"{name}_r0" in n else pd.Series(dtype=float)
        if len(arr) == 0:
            print(f"  {label}: no flares with enough valid data")
            continue
        med = np.nanmedian(arr, axis=0)
        q1, q3 = np.nanpercentile(arr, 25, axis=0), np.nanpercentile(arr, 75, axis=0)
        ax.plot(LAGS, med, label=f"{label} (n={len(arr)})")
        ax.fill_between(LAGS, q1, q3, alpha=0.15)
        print(f"  {label}: n = {len(arr)} flares, median correlation at lag 0 = "
              f"{r0.median():.2f}, share above 0.5 = {(r0 > 0.5).mean() * 100:.0f}%, "
              f"median curve peaks at lag {LAGS[np.nanargmax(med)]:+d} s")
        by = n.assign(big=n["class_letter"].isin(["M", "X"])).groupby("big")[f"{name}_r0"].median()
        print("     median r by group:",
              ", ".join(f"{'M/X' if k else 'C'}: {v:.2f}" for k, v in by.items()))
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("shift of the SoLEXS rise rate relative to the hard X-ray rate (s)")
    ax.set_ylabel("correlation (median, shaded = middle half)")
    ax.set_title("Neupert lag scan: a peak near 0 s supports the effect")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "neupert_lag_scan.png", dpi=90)
    plt.close(fig)

    # -------------------------------------------------------- 2. Amplitude
    a = pd.DataFrame(amp)
    a["detected_5sigma"] = a["solexs_peak_excess"] > 5 * a["solexs_noise"]
    a.to_csv(REPORTS / "step2_solexs_vs_goes.csv", index=False)
    print("\n2. SOLEXS SIZE vs GOES CLASS (all flares in the list with valid SoLEXS)")
    a["bucket"] = pd.cut(a["goes_peak_flux"], [0, 1e-6, 3e-6, 1e-5, np.inf],
                         labels=["A-B", "C1-C2.9", "C3-C9.9", "M and above"])
    tab = a.groupby("bucket", observed=True).agg(
        flares=("flare_id", "count"),
        share_clearly_seen_pct=("detected_5sigma", lambda x: round(x.mean() * 100)))
    print(tab.to_string())
    pos = a[a["solexs_peak_excess"] > 0]
    if len(pos) > 5:
        slope, icpt = np.polyfit(np.log10(pos["goes_peak_flux"]),
                                 np.log10(pos["solexs_peak_excess"]), 1)
        print(f"  fit: log10(SoLEXS excess) = {icpt:.2f} + {slope:.2f} * log10(GOES flux)  "
              f"(n = {len(pos)})")
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.loglog(pos["goes_peak_flux"], pos["solexs_peak_excess"], ".", alpha=0.5, ms=4)
        xs = np.logspace(np.log10(pos["goes_peak_flux"].min()),
                         np.log10(pos["goes_peak_flux"].max()), 50)
        ax.plot(xs, 10 ** (icpt + slope * np.log10(xs)), "r-", lw=1)
        ax.axhline(5 * a["solexs_noise"].median(), color="k", ls=":", lw=1,
                   label="5 x typical noise")
        ax.set_xlabel("GOES peak flux (W/m2)")
        ax.set_ylabel("SoLEXS peak above background (counts/s)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "solexs_vs_goes_amplitude.png", dpi=90)
        plt.close(fig)

    # ---------------------------------------------------------- 3. Gallery
    usable = [(f, w) for f, w in candidates
              if w[[SOFT, HARD_5_20[0]]].notna().mean().min() >= MIN_VALID]
    chosen, seen = [], set()

    def add(item):
        if item[0]["flare_id"] not in seen:
            chosen.append(item)
            seen.add(item[0]["flare_id"])

    usable.sort(key=lambda it: it[0]["peak_flux"], reverse=True)
    for item in usable[:3]:                                   # the three biggest
        add(item)
    for stamp in args.also:                                   # your own picks
        t = pd.Timestamp(stamp)
        hit = [it for it in usable if abs(it[0]["peak"] - t) <= 2 * MIN]
        if hit:
            add(hit[0])
        else:
            print(f"  (--also {stamp}: no flare with enough valid data found)")
    rest = [it for it in usable if it[0]["flare_id"] not in seen]
    if rest:
        rng = np.random.default_rng(seed)
        for j in rng.choice(len(rest), size=min(3, len(rest)), replace=False):
            add(rest[j])
    print("\n3. GALLERY (annotated)")
    for f, w in chosen:
        print("  saved", draw_annotated(f, w))
    if not chosen:
        print("  no flare had SoLEXS and HEL1OS both present")


if __name__ == "__main__":
    main()