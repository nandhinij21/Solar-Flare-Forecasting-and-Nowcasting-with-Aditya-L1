"""Step 2: do the instruments agree on time, and which HEL1OS bands are useful?

Three jobs, all for flares of class C3 and above (peak flux >= 3e-6 W/m2):

  A. TIMING   When does each flare peak in GOES, SoLEXS and HEL1OS (CdTe 5-20 keV)?
              Prints the typical lag between instruments.
  B. BANDS    How clearly does each of the 20 HEL1OS columns show the flares
              above its own quiet-time noise? (helps decide which to keep)
  C. GALLERY  Saves a few flare pictures with all instruments side by side.

Run from the project root:
    python step2_check.py                       # all study days (takes a few minutes)
    python step2_check.py --days 2026-05-01 2026-05-02   # quick test on some days
    python step2_check.py --train-only          # ONLY training days (see below)

Why --train-only? Choosing which HEL1OS bands to keep by looking at ALL days
would let the test period influence your choice (a mild form of data leakage).
For the final decision, use the --train-only results (days up to split.train_end
in config.yaml).

Outputs (with --train-only the file names end in _train and no gallery is made)
    reports/step2_timing.csv
    reports/step2_band_visibility.csv
    reports/figures/gallery/*.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.loaders import HEL1OS_COLUMNS, load_day, load_goes_flares, study_days

MIN_FLUX = 3e-6          # C3 and above
SMOOTH_S = 10            # smoothing window in seconds (tames photon noise)
MIN_VALID = 0.8          # a window needs >= 80% valid seconds to be used
GALLERY_PAD = pd.Timedelta(minutes=20)

REPORTS = Path("reports")
GALLERY = REPORTS / "figures" / "gallery"


def smooth(s: pd.Series) -> pd.Series:
    """Centered moving average; ignores missing seconds."""
    return s.rolling(SMOOTH_S, center=True, min_periods=SMOOTH_S // 2).mean()


def peak_time(s: pd.Series, t0, t1):
    """Time of the maximum of a (smoothed) series between t0 and t1.
    Returns NaT if too much of that window is missing."""
    w = s.loc[t0:t1]
    if len(w) == 0 or w.notna().mean() < MIN_VALID:
        return pd.NaT
    return w.idxmax()


def seconds_between(a, b):
    """b - a in seconds, or NaN if either is missing."""
    if pd.isna(a) or pd.isna(b):
        return np.nan
    return (b - a).total_seconds()


def band_excess(s: pd.Series, peak):
    """How far above its quiet noise does a band rise during a flare?

    quiet level  = median of the smoothed band 90 to 30 minutes BEFORE the peak
    noise        = std of that quiet stretch (top 1% removed, so that another
                   flare in the stretch does not inflate it), at least 0.02
    excess       = (highest value from 10 min before to 5 min after the GOES
                    peak, minus the quiet level) / noise
    About 5 or more means the flare is clearly visible in this band.
    """
    base = s.loc[peak - pd.Timedelta(minutes=90): peak - pd.Timedelta(minutes=30)]
    flare = s.loc[peak - pd.Timedelta(minutes=10): peak + pd.Timedelta(minutes=5)]
    if base.notna().sum() < 600 or flare.notna().mean() < MIN_VALID:
        return np.nan
    quiet = base[base <= base.quantile(0.99)]
    noise = max(quiet.std(), 0.02)
    return (flare.max() - base.median()) / noise


def draw_gallery_figure(flare, win: pd.DataFrame):
    panels = [
        ("goes_xrsb", "GOES-19 XRS-B\n(W/m2)"),
        ("solexs_sdd2", "SoLEXS SDD2\n(counts/s)"),
        ("cdte1_5_20keV", "HEL1OS CdTe1\n5-20 keV"),
        ("cdte1_20_30keV", "HEL1OS CdTe1\n20-30 keV"),
        ("czt1_20_40keV", "HEL1OS CZT1\n20-40 keV"),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 10), sharex=True)
    for ax, (col, label) in zip(axes, panels):
        ax.plot(win.index, win[col], lw=0.4, color="0.65")        # raw
        ax.plot(win.index, smooth(win[col]), lw=1.2)               # smoothed
        ax.axvline(flare["peak"], color="red", alpha=0.4, lw=1)
        ax.set_ylabel(label, fontsize=8)
    axes[0].set_title(f"{flare['flare_class']} flare, GOES peak "
                      f"{flare['peak']:%Y-%m-%d %H:%M} UTC  "
                      "(grey = raw, blue = 10 s average, red = GOES peak)",
                      fontsize=9)
    fig.tight_layout()
    GALLERY.mkdir(parents=True, exist_ok=True)
    path = GALLERY / f"{flare['peak']:%Y%m%d_%H%M}_{flare['flare_class']}.png"
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", nargs="*", help="dates like 2026-05-01 (default: study days)")
    ap.add_argument("--train-only", action="store_true",
                    help="use only days up to split.train_end from config.yaml")
    args = ap.parse_args()
    if args.days:
        days = [pd.Timestamp(d).date() for d in args.days]
    else:
        days = study_days()
        if args.train_only:
            with open("config.yaml") as fh:
                cfg = yaml.safe_load(fh)
            train_end = pd.Timestamp(cfg["split"]["train_end"]).date()
            days = [d for d in days if d <= train_end]
            print(f"Training days only (up to {train_end})")
    suffix = "_train" if args.train_only else ""

    flares = load_goes_flares()
    flares = flares[flares["peak_flux"] >= MIN_FLUX]
    print(f"{len(days)} days, flares of C3+ in the list: "
          f"{flares['peak'].dt.date.isin(days).sum()}\n")

    timing, visibility, candidates = [], [], []
    ten_min = pd.Timedelta(minutes=10)

    for i, day in enumerate(days, 1):
        todays = flares[flares["peak"].dt.date == day]
        if todays.empty:
            continue
        df = load_day(day)
        sm = df[["goes_xrsb", "solexs_sdd2"] + HEL1OS_COLUMNS].apply(smooth)

        for _, f in todays.iterrows():
            pk = f["peak"]
            t_goes = peak_time(sm["goes_xrsb"], pk - ten_min, pk + ten_min)
            t_slx = peak_time(sm["solexs_sdd2"], pk - ten_min, pk + ten_min)
            t_hxr = peak_time(sm["cdte1_5_20keV"], pk - ten_min, pk + ten_min)
            timing.append({
                "flare_id": f["flare_id"], "class": f["flare_class"], "peak_goes_list": pk,
                "t_goes": t_goes, "t_solexs": t_slx, "t_cdte1_5_20": t_hxr,
                "solexs_minus_goes_s": seconds_between(t_goes, t_slx),
                "cdte_minus_solexs_s": seconds_between(t_slx, t_hxr),
            })
            for col in HEL1OS_COLUMNS:
                visibility.append({"flare_id": f["flare_id"], "column": col,
                                   "excess": band_excess(sm[col], pk)})
            candidates.append((f, df.loc[pk - GALLERY_PAD: pk + GALLERY_PAD].copy()))
        if i % 10 == 0:
            print(f"  ...{i}/{len(days)} days done")

    REPORTS.mkdir(exist_ok=True)

    # ---------------------------------------------------------- A. timing
    t = pd.DataFrame(timing)
    t.to_csv(REPORTS / f"step2_timing{suffix}.csv", index=False)
    print("\nA. TIMING (positive = the first-named instrument peaks LATER)")
    for col, label in [("solexs_minus_goes_s", "SoLEXS peak minus GOES peak"),
                       ("cdte_minus_solexs_s", "HEL1OS CdTe 5-20 keV peak minus SoLEXS peak")]:
        x = t[col].dropna() if col in t else pd.Series(dtype=float)
        if len(x):
            q1, q2, q3 = x.quantile([0.25, 0.5, 0.75])
            print(f"  {label}: median {q2:+.0f} s  (middle half {q1:+.0f} to {q3:+.0f} s), "
                  f"n = {len(x)} flares; first-named peaks earlier in "
                  f"{(x < 0).mean() * 100:.0f}% of them")
        else:
            print(f"  {label}: no flares with enough valid data")

    # ----------------------------------------------------------- B. bands
    v = pd.DataFrame(visibility)
    if len(v):
        summary = (v.dropna(subset=["excess"]).groupby("column")["excess"]
                   .agg(n_flares="count", median_excess="median",
                        share_above_5=lambda x: (x > 5).mean() * 100)
                   .reindex(HEL1OS_COLUMNS).round(1))
        summary.to_csv(REPORTS / f"step2_band_visibility{suffix}.csv")
        print("\nB. HOW CLEARLY EACH HEL1OS COLUMN SEES THE FLARES "
              "(share_above_5 = % of flares with excess > 5)")
        print(summary.sort_values("share_above_5", ascending=False).to_string())

    # --------------------------------------------------------- C. gallery
    if args.train_only:
        print("\nC. GALLERY skipped in --train-only mode")
        return
    usable = [(f, w) for f, w in candidates
              if w[["goes_xrsb", "solexs_sdd2", "cdte1_5_20keV"]].notna().mean().min() >= MIN_VALID]
    if usable:
        usable.sort(key=lambda item: item[0]["peak_flux"], reverse=True)
        chosen = usable[:2]                                   # the two biggest
        rest = usable[2:]
        rng = np.random.default_rng(42)
        picks = rng.choice(len(rest), size=min(4, len(rest)), replace=False) if rest else []
        chosen += [rest[i] for i in picks]
        print("\nC. GALLERY")
        for f, w in chosen:
            print("  saved", draw_gallery_figure(f, w))
    else:
        print("\nC. GALLERY: no flare had all three instruments present")


if __name__ == "__main__":
    main()