"""Phase 3b: hard X-ray (HEL1OS) flare detection, tuning, accuracy, and comparison with
the soft X-ray (SoLEXS) catalogue.

Run from the project root, AFTER phase3_soft.py has produced data/catalogues/soft_flares.csv:
    python phase3_hard.py                 # CdTe 1+2, 5-20 keV (default), tune on training days
    python phase3_hard.py --band 20_40    # CdTe 1+2, 20-40 keV (mostly non-thermal)
    python phase3_hard.py --rebuild       # re-read the raw files instead of the cache
    python phase3_hard.py --final         # ALSO use the test period (once, at the very end)

How it differs from the soft detector
  * The two CdTe detectors are added together, and counts are binned over 30 or 60 seconds,
    because HEL1OS is photon-starved (most seconds hold 0 counts).
  * The noise floor uses the quiet count rate measured on training days (a sparse band can have
    a background of exactly 0, which would otherwise give 0 noise).
  * Tuning is again on the training days only. The tuning score uses recall on C3-and-above
    flares (HEL1OS cannot see most smaller flares) and precision against any listed flare.
  * Then the hard catalogue is compared with the soft catalogue: flares seen by both,
    by soft only, and by hard only (task 3c).

Outputs
    data/catalogues/hard_flares.csv
    reports/phase3_hard_tuning.csv / _accuracy.csv / _comparison.csv / _hard_only.csv / _soft_only.csv / _params.json
    reports/figures/phase3_hard_example.png
"""
import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from phase3_soft import DAY, TOL_S, evaluate, split_periods
from src.background import bin_series
from src.detect import (BUCKET_LABELS, DetectParams, detect, flux_bucket, make_table,
                        match_events, prepare)
from src.loaders import load_goes_flares, load_hel1os, study_days

BANDS = {
    "5_20": ["cdte1_5_20keV", "cdte2_5_20keV"],
    "20_40": ["cdte1_20_30keV", "cdte2_20_30keV", "cdte1_30_40keV", "cdte2_30_40keV"],
}
BIN_GRID = (30, 60)                 # seconds per bin
SMOOTH_GRID = (1, 3)                # smoothing, in bins
WINDOW_GRID = (120, 240)            # minutes of past data for the background
QUANTILE_GRID = (0.1, 0.3, 0.5)     # which percentile counts as 'quiet'
K_GRID = (4, 6, 8, 12, 16, 24)
REL_GRID = (0.2, 0.4, 0.6)
TUNE_MIN_FLUX = 3e-6                # recall in the tuning score is measured on C3 and above
REPORTS = Path("reports")
FIG = REPORTS / "figures"
CATALOGUES = Path("data/catalogues")


# ------------------------------------------------------------- the data ----
def build_series(days, band, rebuild=False) -> pd.Series:
    """One continuous 1-second series: the chosen HEL1OS columns added together."""
    cache = Path(f"data/interim/hel1os_{band}_1s.pkl")
    key = [str(d) for d in days]
    if cache.exists() and not rebuild:
        cached = pd.read_pickle(cache)
        if cached["days"] == key:
            print(f"Using cached series ({cache}); use --rebuild to re-read raw files")
            return cached["series"]
    cols = BANDS[band]
    first, last = min(days), max(days)
    have, parts, d, n = set(days), [], first, 0
    while d <= last:
        if d in have:
            df = load_hel1os(d)[cols]
            parts.append(df.sum(axis=1, min_count=len(cols)))
            n += 1
            if n % 10 == 0:
                print(f"  ...{n}/{len(days)} days read")
        else:
            idx = pd.date_range(pd.Timestamp(d), periods=86400, freq="s")
            parts.append(pd.Series(np.nan, index=idx))
        d += pd.Timedelta(days=1).to_pytimedelta()
    series = pd.concat(parts)
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle({"days": key, "series": series}, cache)
    return series


def quiet_rate(s1: pd.Series, lo, hi) -> float:
    """Typical quiet count rate on the given days: per day, the mean of the values below the
    99th percentile (so flares are left out), then the median over days."""
    seg = s1.loc[lo:hi - pd.Timedelta(seconds=1)]
    rates = []
    for _, v in seg.groupby(seg.index.normalize()):
        v = v.dropna()
        if len(v) > 0.5 * 86400:
            rates.append(v[v <= v.quantile(0.99)].mean())
    return max(float(np.median(rates)), 0.01) if rates else 0.05


# ------------------------------------------------------------ evaluation ----
def score_hard(det, ref, lo, hi):
    r, d, matched, _, _ = evaluate(det, ref, lo, hi)
    hit = set(matched["ref_pos"]) if len(matched) else set()
    big = r["peak_flux"] >= TUNE_MIN_FLUX
    recall = np.mean([i in hit for i in r.index[big]]) if big.any() else np.nan
    precision = len(matched) / len(d) if len(d) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall > 0 and not np.isnan(recall) else 0.0)
    return precision, recall, f1


def accuracy_hard(det, ref, valid_bins, bin_s, lo, hi, name):
    r, d, matched, missed, false = evaluate(det, ref, lo, hi)
    hit = set(matched["ref_pos"]) if len(matched) else set()
    r = r.assign(detected=[i in hit for i in r.index], bucket=flux_bucket(r["peak_flux"]).values)
    rows = []
    for b in BUCKET_LABELS:
        sub = r[r["bucket"] == b]
        rows.append({"split": name, "group": b, "flares": len(sub), "detected": int(sub["detected"].sum()),
                     "detection_rate_pct": round(sub["detected"].mean() * 100) if len(sub) else np.nan})
    rows.append({"split": name, "group": "ALL flares", "flares": len(r), "detected": int(r["detected"].sum()),
                 "detection_rate_pct": round(r["detected"].mean() * 100) if len(r) else np.nan})
    days_valid = valid_bins.loc[lo:hi].sum() * bin_s / 86400
    summ = {"split": name, "detections": len(d), "matched": len(matched),
            "precision_pct": round(len(matched) / len(d) * 100) if len(d) else np.nan,
            "false_alarms": len(false),
            "false_alarms_per_valid_day": round(len(false) / days_valid, 2) if days_valid else np.nan}
    return pd.DataFrame(rows), summ


def valid_fraction(valid60: pd.Series, t, before=10, after=5):
    return valid60.loc[t - pd.Timedelta(minutes=before): t + pd.Timedelta(minutes=after)].mean()


# ----------------------------------------------------------------- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", choices=list(BANDS), default="5_20")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    with open("config.yaml") as fh:
        cfg = yaml.safe_load(fh)
    days = study_days()
    periods = split_periods(cfg, days)
    s1 = build_series(days, args.band, args.rebuild)
    t_end = s1.index[-1] + pd.Timedelta(seconds=1)
    tr_lo, tr_hi = periods["train"]
    floor = quiet_rate(s1, tr_lo, tr_hi)
    print(f"\nBand: CdTe 1+2, {args.band.replace('_', '-')} keV. Quiet count rate on training days: "
          f"{floor:.3f} counts/s (used as the noise floor)")

    valid60 = s1.notna().resample("60s").mean()
    ref = load_goes_flares()
    ref = ref[(ref["peak"] >= s1.index[0]) & (ref["peak"] < t_end)].reset_index(drop=True)
    ref["observable"] = [valid_fraction(valid60, p) >= 0.8 for p in ref["peak"]]
    print(f"{len(ref)} GOES flares in the period, {int(ref['observable'].sum())} with HEL1OS data around the peak")

    # ------------------------------------------------ tuning (training only)
    print(f"\nTUNING on training days only ({tr_lo.date()} to {(tr_hi - DAY).date()})")
    rows, grid = [], {}
    for bin_s in BIN_GRID:
        b = bin_series(s1, bin_s)
        for smooth, window, quant in itertools.product(SMOOTH_GRID, WINDOW_GRID, QUANTILE_GRID):
            p0 = DetectParams(bin_s=bin_s, smooth_bins=smooth, bg_window_min=window,
                              bg_quantile=quant, noise_rate_floor=floor)
            prep_train = prepare(b, p0).loc[:tr_hi - pd.Timedelta(seconds=1)]
            table = make_table(prep_train)
            for k, rel in itertools.product(K_GRID, REL_GRID):
                p = DetectParams(bin_s=bin_s, smooth_bins=smooth, bg_window_min=window, bg_quantile=quant,
                                 k=k, rel_prom=rel, noise_rate_floor=floor)
                det = detect(prep_train, p, table)
                prec, rec, f1 = score_hard(det, ref, tr_lo, tr_hi)
                rows.append({"bin_s": bin_s, "smooth_bins": smooth, "bg_window_min": window,
                             "bg_quantile": quant, "k": k, "rel_prom": rel, "detections": len(det),
                             "precision": round(prec, 3), "recall_C3plus": round(rec, 3), "F1": round(f1, 3)})
                grid[(bin_s, smooth, window, quant, k, rel)] = p
        print(f"  ...bin {bin_s} s done")
    tuning = pd.DataFrame(rows).sort_values(["F1", "precision"], ascending=False, kind="stable")
    REPORTS.mkdir(exist_ok=True)
    tuning.to_csv(REPORTS / "phase3_hard_tuning.csv", index=False)
    print(tuning.head(8).to_string(index=False))
    best = tuning.iloc[0]
    params = grid[(int(best["bin_s"]), int(best["smooth_bins"]), int(best["bg_window_min"]),
                   best["bg_quantile"], best["k"], best["rel_prom"])]
    print(f"\nChosen settings: {params.as_dict()}")
    for name, val, vals in (("bin length", best["bin_s"], BIN_GRID), ("smoothing", best["smooth_bins"], SMOOTH_GRID),
                            ("background window", best["bg_window_min"], WINDOW_GRID),
                            ("background percentile", best["bg_quantile"], QUANTILE_GRID),
                            ("k", best["k"], K_GRID), ("relative prominence", best["rel_prom"], REL_GRID)):
        if val in (min(vals), max(vals)):
            print(f"WARNING: the best {name} is at the edge of its grid, so a better value may lie outside it.")

    # ------------------------------------------ the chosen detector, all days
    b = bin_series(s1, params.bin_s)
    valid_bins = b.notna()
    prep = prepare(b, params)
    table_all = make_table(prep)
    det = detect(prep, params, table_all)
    print(f"{len(det)} detections over the whole period")

    names = ["train", "validation"] + (["test"] if args.final else [])
    tabs, sums = [], []
    for name in names:
        lo, hi = periods[name]
        t, s = accuracy_hard(det, ref, valid_bins, params.bin_s, lo, hi, name)
        tabs.append(t)
        sums.append(s)
    acc = pd.concat(tabs, ignore_index=True)
    acc.to_csv(REPORTS / "phase3_hard_accuracy.csv", index=False)
    print("\nDETECTION RATE OF GOES FLARES BY CLASS (flares with HEL1OS data around the peak)")
    print(acc.to_string(index=False))
    print("\nPRECISION AND FALSE ALARMS (against the GOES list)")
    print(pd.DataFrame(sums).to_string(index=False))
    if not args.final:
        print("\n(The test period was not touched. Use --final once, at the very end.)")

    # ------------------- comparison with the soft catalogue (task 3c)
    soft_path = CATALOGUES / "soft_flares.csv"
    an_hi = t_end if args.final else periods["validation"][1]
    an_lo = periods["train"][0]
    if not soft_path.exists():
        print("\nNo soft catalogue found. Run phase3_soft.py first, then rerun this script.")
        soft_cmp = None
    else:
        soft = pd.read_csv(soft_path, parse_dates=["start", "peak", "end"])
        soft = soft[(soft["peak"] >= an_lo) & (soft["peak"] < an_hi)].copy()
        hard = det[(det["peak"] >= an_lo) & (det["peak"] < an_hi)].copy()
        # keep only the times where both instruments have data
        soft = soft[[valid_fraction(valid60, p) >= 0.8 for p in soft["peak"]]].reset_index(drop=True)
        slx_cache = Path("data/interim/solexs_10s.pkl")
        if slx_cache.exists():
            slx_valid = pd.read_pickle(slx_cache)["series"].notna().astype(float).resample("60s").mean()
            hard = hard[[valid_fraction(slx_valid, p) >= 0.8 for p in hard["peak"]]]
        hard = hard.reset_index(drop=True)
        pairs, soft_only_pos, hard_only_pos = match_events(
            hard["peak"], soft["peak"], TOL_S, hard["start"], hard["end"], soft["start"], soft["end"])
        seen = {a for a, _, _ in pairs}
        flux_col = "pred_flux" if "pred_flux" in soft else "peak_excess"
        edges = [0, 1e-6, 3e-6, 1e-5, np.inf] if flux_col == "pred_flux" else [0, 30, 100, 500, np.inf]
        soft["bucket"] = pd.cut(soft[flux_col], edges, labels=BUCKET_LABELS)
        soft["seen_by_hard"] = [i in seen for i in soft.index]
        comp = soft.groupby("bucket", observed=True).agg(
            soft_flares=("peak", "count"), also_in_hard=("seen_by_hard", "sum")).reset_index()
        comp["share_pct"] = (comp["also_in_hard"] / comp["soft_flares"] * 100).round()
        tot = {"bucket": "ALL", "soft_flares": len(soft), "also_in_hard": len(pairs),
               "share_pct": round(len(pairs) / len(soft) * 100) if len(soft) else np.nan}
        comp = pd.concat([comp, pd.DataFrame([tot])], ignore_index=True)
        comp.to_csv(REPORTS / "phase3_hard_comparison.csv", index=False)
        where = "train + validation" if not args.final else "train + validation + test"
        print(f"\nSOFT vs HARD CATALOGUES ({where}; only times when both instruments have data)")
        print(comp.to_string(index=False))
        print(f"Seen by both: {len(pairs)}; soft only: {len(soft_only_pos)}; hard only: {len(hard_only_pos)}")
        if pairs:
            delay = np.array([(soft.loc[a, "peak"] - hard.loc[c, "peak"]).total_seconds() for a, c, _ in pairs])
            q1, q2, q3 = np.percentile(delay, [25, 50, 75])
            print(f"Soft peak minus hard peak for the {len(pairs)} shared flares: median {q2:.0f} s "
                  f"(middle half {q1:.0f} to {q3:.0f} s); positive = hard comes first")
        ref_t = pd.DatetimeIndex(ref["peak"])
        ho = hard.loc[hard_only_pos, ["start", "peak", "end", "peak_excess", "peak_z"]].copy()
        ho["minutes_to_nearest_GOES_flare"] = [round(float(np.min(np.abs((ref_t - p) / pd.Timedelta(minutes=1)))), 1)
                                               for p in ho["peak"]]
        ho.sort_values("peak_z", ascending=False).to_csv(REPORTS / "phase3_hard_only.csv", index=False)
        so = soft.loc[soft_only_pos, ["start", "peak", "end", "peak_excess", "matched_goes_class"]].copy()
        so.to_csv(REPORTS / "phase3_soft_only.csv", index=False)
        if len(ho):
            near = (ho["minutes_to_nearest_GOES_flare"] <= 30).mean() * 100
            print(f"Hard-only detections: {len(ho)}; {near:.0f}% lie within 30 min of a listed GOES flare "
                  f"(files: phase3_hard_only.csv, phase3_soft_only.csv)")
        soft_cmp = (soft, hard, pairs)

    # ----------------------------------------------------- the catalogue
    CATALOGUES.mkdir(parents=True, exist_ok=True)
    out = det.copy()
    pairs_g, _, _ = match_events(det["peak"], ref["peak"], TOL_S, det["start"], det["end"], ref["start"], ref["end"])
    gmap = {di: (ref.loc[ri, "flare_id"], ref.loc[ri, "flare_class"]) for ri, di, _ in pairs_g}
    out["matched_goes_id"] = [gmap.get(i, (np.nan, None))[0] for i in range(len(out))]
    out["matched_goes_class"] = [gmap.get(i, (np.nan, None))[1] for i in range(len(out))]
    out.to_csv(CATALOGUES / "hard_flares.csv", index=False)
    with open(REPORTS / "phase3_hard_params.json", "w") as fh:
        json.dump({"band": args.band, "detector": params.as_dict(), "noise_rate_floor_counts_per_s": floor,
                   "tuning_recall_min_flux": TUNE_MIN_FLUX}, fh, indent=2)
    print("\nSaved: data/catalogues/hard_flares.csv and the reports/phase3_hard_*.csv/json files")

    # -------------------------------------------------------- the figure
    obs = ref[ref["observable"] & (ref["peak"] >= tr_lo) & (ref["peak"] < tr_hi)]
    busiest = obs.groupby(obs["peak"].dt.normalize()).size()
    day = busiest.idxmax() if len(busiest) else s1.index[0].normalize()
    lo, hi = day, day + DAY
    seg = prep.loc[lo:hi]
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    lg = lambda x: np.clip(x, 0.01, None)        # log axis cannot show zeros
    ax[0].plot(seg.index, lg(seg["smooth"]), lw=0.7, label=f"HEL1OS CdTe1+2 {args.band.replace('_', '-')} keV")
    ax[0].plot(seg.index, lg(seg["bg"]), color="orange", lw=1.2, label="rolling background")
    ax[0].plot(seg.index, lg(seg["bg"] + params.k * seg["sigma"]), color="gray", ls=":", lw=0.8,
               label=f"background + {params.k:g} x noise")
    for p in ref.loc[(ref["peak"] >= lo) & (ref["peak"] < hi), "peak"]:
        ax[0].axvline(p, color="red", alpha=0.25, lw=0.9)
    for _, f in det[(det["peak"] >= lo) & (det["peak"] < hi)].iterrows():
        ax[0].plot([f["start"], f["peak"], f["end"]],
                   [lg(seg["smooth"].asof(f["start"])), lg(seg["smooth"].asof(f["peak"])),
                    lg(seg["smooth"].asof(f["end"]))], "g^-", ms=4, lw=0.8)
    if soft_cmp is not None:
        for p in soft_cmp[0].loc[(soft_cmp[0]["peak"] >= lo) & (soft_cmp[0]["peak"] < hi), "peak"]:
            ax[0].axvline(p, color="purple", alpha=0.35, lw=1.2, ls="--")
    ax[0].set_yscale("log")
    ax[0].set_ylabel("counts/s (log scale)")
    ax[0].set_title(f"{day.date()}: green = hard X-ray detections, red = GOES peaks, purple dashed = soft X-ray detections")
    ax[0].legend(fontsize=7, loc="upper right")
    ax[1].plot(seg.index, seg["z"], lw=0.6)
    ax[1].axhline(params.k, color="gray", ls=":")
    ax[1].set_yscale("symlog", linthresh=10)
    ax[1].set_ylabel("excess / noise (z)")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "phase3_hard_example.png", dpi=90)
    print(f"Saved example figure for {day.date()}: reports/figures/phase3_hard_example.png")


if __name__ == "__main__":
    main()