"""Phase 3a: soft X-ray (SoLEXS) flare detection, tuning, accuracy and class calibration.

Run from the project root:
    python phase3_soft.py                    # tune on training days, report train + validation
    python phase3_soft.py --final            # ALSO report the test period (do this once, at the end)
    python phase3_soft.py --rebuild          # re-read the raw files instead of using the cache
    python phase3_soft.py --example 2026-05-17   # day to draw (default: busiest training day)

What it does
  1. Builds one continuous SoLEXS SDD2 series (10-second bins) over the study period.
  2. Background and noise: rolling low percentile of the past (src/background.py).
  3. Detector: src/detect.py. Its settings (threshold k, minimum relative prominence,
     background window) are TUNED ON THE TRAINING DAYS ONLY, scoring against the GOES flare list.
  4. Matching: a detection matches a GOES flare if their peaks are within 5 minutes, or one
     peak lies inside the other's start-end interval (long flat-topped flares); one-to-one,
     closest pairs first.
  5. Accuracy table: detection rate by flare class, precision, false alarms per day.
  6. Class calibration: GOES flux predicted from the SoLEXS peak excess (fit on training).
  7. Saves the catalogue, missed and false events for the analysis in task 6.

Outputs
    data/catalogues/soft_flares.csv                  the SoLEXS flare catalogue (all days)
    reports/phase3_soft_tuning.csv / _accuracy.csv / _classification.csv
    reports/phase3_soft_missed.csv / _false_alarms.csv / _params.json
    reports/figures/phase3_soft_example.png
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

from src.background import bin_series
from src.detect import (BUCKET_LABELS, DetectParams, detect, flux_bucket,
                        flux_to_class, make_table, match_events, prepare, z_filled)
from src.loaders import load_goes_flares, load_solexs, study_days

CACHE = Path("data/interim/solexs_10s.pkl")
REPORTS = Path("reports")
CATALOGUES = Path("data/catalogues")
FIG = REPORTS / "figures"
TOL_S = 300            # peak-time tolerance for matching (5 minutes)
BIN_S = 10
K_GRID = (6, 8, 10, 12, 14, 16, 20, 30)  # thresholds tried during tuning
BG_WINDOWS = (60, 120, 240)             # minutes of past data used for the background
BG_QUANTILES = (0.01, 0.02, 0.05, 0.1, 0.2)   # which low percentile counts as 'quiet'
REL_GRID = (0.2, 0.4, 0.6, 0.8)         # minimum prominence relative to the peak height
DAY = pd.Timedelta(days=1)


# ------------------------------------------------------------- the data ----
def build_series(days, rebuild=False) -> pd.Series:
    """One continuous 10-second SoLEXS series from the first to the last day.
    Days that are dropped or missing are filled with NaN."""
    key = [str(d) for d in days]
    if CACHE.exists() and not rebuild:
        cached = pd.read_pickle(CACHE)
        if cached["days"] == key:
            print(f"Using cached series ({CACHE}); use --rebuild to re-read raw files")
            return cached["series"]
    first, last = min(days), max(days)
    have, parts, d = set(days), [], first
    n = 0
    while d <= last:
        if d in have:
            s = load_solexs(d)["solexs_sdd2"]
            parts.append(bin_series(s, BIN_S))
            n += 1
            if n % 10 == 0:
                print(f"  ...{n}/{len(days)} days read")
        else:
            idx = pd.date_range(pd.Timestamp(d), periods=86400 // BIN_S, freq=f"{BIN_S}s")
            parts.append(pd.Series(np.nan, index=idx))
        d += pd.Timedelta(days=1).to_pytimedelta()
    series = pd.concat(parts)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle({"days": key, "series": series}, CACHE)
    return series


def split_periods(cfg, days):
    train_end = pd.Timestamp(cfg["split"]["train_end"]) + DAY
    val_end = pd.Timestamp(cfg["split"]["val_end"]) + DAY
    start = pd.Timestamp(min(days))
    end = pd.Timestamp(max(days)) + DAY
    return {"train": (start, train_end), "validation": (train_end, val_end),
            "test": (val_end, end)}


# ------------------------------------------------------------ evaluation ----
def evaluate(det, ref, lo, hi):
    """Match detections to the reference flares inside [lo, hi)."""
    r = ref[(ref["peak"] >= lo) & (ref["peak"] < hi) & ref["observable"]].reset_index(drop=True)
    d = det[(det["peak"] >= lo) & (det["peak"] < hi)].reset_index(drop=True)
    pairs, missed, false = match_events(d["peak"], r["peak"], TOL_S, d["start"], d["end"],
                                        r["start"], r["end"])
    matched = pd.DataFrame([{"ref_pos": a, "det_pos": b, "dt_s": dt} for a, b, dt in pairs])
    return r, d, matched, missed, false


def score(det, ref, lo, hi):
    """Precision, recall on C1+ flares, and their F1 (used for tuning)."""
    r, d, matched, _, _ = evaluate(det, ref, lo, hi)
    hit = set(matched["ref_pos"]) if len(matched) else set()
    big = r["peak_flux"] >= 1e-6
    recall = np.mean([i in hit for i in r.index[big]]) if big.any() else np.nan
    precision = len(matched) / len(d) if len(d) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall > 0 and not np.isnan(recall) else 0.0)
    return precision, recall, f1


def accuracy_table(det, ref, valid, lo, hi, name):
    r, d, matched, missed, false = evaluate(det, ref, lo, hi)
    hit = set(matched["ref_pos"]) if len(matched) else set()
    r = r.assign(detected=[i in hit for i in r.index], bucket=flux_bucket(r["peak_flux"]).values)
    rows = []
    for b in BUCKET_LABELS:
        sub = r[r["bucket"] == b]
        rows.append({"split": name, "group": b, "flares": len(sub),
                     "detected": int(sub["detected"].sum()),
                     "detection_rate_pct": round(sub["detected"].mean() * 100) if len(sub) else np.nan})
    days_valid = valid.loc[lo:hi].sum() * BIN_S / 86400
    rows.append({"split": name, "group": "ALL flares", "flares": len(r),
                 "detected": int(r["detected"].sum()),
                 "detection_rate_pct": round(r["detected"].mean() * 100) if len(r) else np.nan})
    summary = {"split": name, "detections": len(d), "matched": len(matched),
               "precision_pct": round(len(matched) / len(d) * 100) if len(d) else np.nan,
               "false_alarms": len(false),
               "false_alarms_per_valid_day": round(len(false) / days_valid, 2) if days_valid else np.nan}
    return pd.DataFrame(rows), summary


# ----------------------------------------------------------------- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="also evaluate the test period")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--example", default=None,
                    help="day for the example figure (default: busiest training day)")
    args = ap.parse_args()

    with open("config.yaml") as fh:
        cfg = yaml.safe_load(fh)
    days = study_days()
    periods = split_periods(cfg, days)
    series = build_series(days, args.rebuild)
    valid = series.notna()
    t_all_end = series.index[-1] + pd.Timedelta(seconds=BIN_S)

    # ------------------------------------------------ the reference flares
    ref = load_goes_flares()
    ref = ref[(ref["peak"] >= series.index[0]) & (ref["peak"] < t_all_end)].reset_index(drop=True)
    ref["observable"] = [valid.loc[p - pd.Timedelta(minutes=10): p + pd.Timedelta(minutes=5)].mean() >= 0.8
                         for p in ref["peak"]]
    print(f"\n{len(ref)} GOES flares in the period, {int(ref['observable'].sum())} with SoLEXS data "
          f"around the peak")

    # --------------------------------------------- tuning (training only)
    tr_lo, tr_hi = periods["train"]
    print(f"\nTUNING on training days only ({tr_lo.date()} to {(tr_hi - DAY).date()})")
    grid, rows = {}, []
    for window, quant in itertools.product(BG_WINDOWS, BG_QUANTILES):
        p0 = DetectParams(bg_window_min=window, bg_quantile=quant)
        prep_full = prepare(series, p0)
        prep_train = prep_full.loc[:tr_hi - pd.Timedelta(seconds=1)]     # no peeking past training
        table_train = make_table(prep_train)          # peaks and prominences, computed once
        for k, rel in itertools.product(K_GRID, REL_GRID):
            p = DetectParams(bg_window_min=window, bg_quantile=quant, k=k, rel_prom=rel)
            det = detect(prep_train, p, table_train)
            prec, rec, f1 = score(det, ref, tr_lo, tr_hi)
            rows.append({"bg_window_min": window, "bg_quantile": quant, "k": k, "rel_prom": rel,
                         "detections": len(det), "precision": round(prec, 3),
                         "recall_C1plus": round(rec, 3), "F1": round(f1, 3)})
            grid[(window, quant, k, rel)] = p
        print(f"  ...background window {window} min, percentile {quant:g} done")
    tuning = pd.DataFrame(rows).sort_values(["F1", "precision"], ascending=False, kind="stable")
    REPORTS.mkdir(exist_ok=True)
    tuning.to_csv(REPORTS / "phase3_soft_tuning.csv", index=False)
    print(tuning.head(8).to_string(index=False))
    best = tuning.iloc[0]
    params = grid[(int(best["bg_window_min"]), best["bg_quantile"], best["k"], best["rel_prom"])]
    print(f"\nChosen settings: {params.as_dict()}")
    for name, val, grid_vals in (("k", best["k"], K_GRID), ("background window", best["bg_window_min"], BG_WINDOWS),
                                 ("background percentile", best["bg_quantile"], BG_QUANTILES),
                                 ("relative prominence", best["rel_prom"], REL_GRID)):
        if val in (min(grid_vals), max(grid_vals)):
            print(f"WARNING: the best {name} is at the edge of its grid, so a better value may lie outside it.")

    # ------------------------------ run the chosen detector on everything
    prep = prepare(series, params)
    table_all = make_table(prep)
    det = detect(prep, params, table_all)
    print(f"{len(det)} detections over the whole period")

    # ---------------------------------------------------- accuracy tables
    names = ["train", "validation"] + (["test"] if args.final else [])
    tables, summaries = [], []
    for name in names:
        lo, hi = periods[name]
        t, s = accuracy_table(det, ref, valid, lo, hi, name)
        tables.append(t)
        summaries.append(s)
    acc = pd.concat(tables, ignore_index=True)
    acc.to_csv(REPORTS / "phase3_soft_accuracy.csv", index=False)
    print("\nDETECTION RATE BY CLASS (flares with SoLEXS data around the peak)")
    print(acc.to_string(index=False))
    print("\nPRECISION AND FALSE ALARMS")
    print(pd.DataFrame(summaries).to_string(index=False))
    if not args.final:
        print("\n(The test period was not touched. Use --final once, at the very end.)")

    # ------------------------------------------- class calibration (train)
    r_tr, d_tr, m_tr, _, _ = evaluate(det, ref, tr_lo, tr_hi)
    cal = None
    if len(m_tr) >= 10:
        x = np.log10(d_tr.loc[m_tr["det_pos"], "peak_excess"].to_numpy())
        y = np.log10(r_tr.loc[m_tr["ref_pos"], "peak_flux"].to_numpy())
        slope, icpt = np.polyfit(x, y, 1)
        cal = {"intercept": float(icpt), "slope": float(slope), "n_fit": int(len(m_tr)),
               "formula": "log10(GOES flux) = intercept + slope * log10(SoLEXS peak excess)"}
        print(f"\nCLASS CALIBRATION (fit on {len(m_tr)} matched training flares): "
              f"log10(flux) = {icpt:.2f} + {slope:.2f} * log10(excess)")
        det["pred_flux"] = 10 ** (icpt + slope * np.log10(det["peak_excess"]))
        det["pred_class"] = det["pred_flux"].map(flux_to_class)
        crow = []
        for name in names:
            lo, hi = periods[name]
            r, d, m, _, _ = evaluate(det, ref, lo, hi)
            if not len(m):
                continue
            pred = d.loc[m["det_pos"], "pred_flux"].to_numpy()
            true = r.loc[m["ref_pos"], "peak_flux"].to_numpy()
            letter = np.mean([flux_to_class(a)[0] == flux_to_class(b)[0] for a, b in zip(pred, true)])
            err = np.abs(np.log10(pred) - np.log10(true))
            crow.append({"split": name, "matched": len(m),
                         "same_class_letter_pct": round(letter * 100),
                         "within_0.3_dex_pct": round((err <= 0.3).mean() * 100),
                         "median_abs_error_dex": round(float(np.median(err)), 2)})
        cls = pd.DataFrame(crow)
        cls.to_csv(REPORTS / "phase3_soft_classification.csv", index=False)
        print(cls.to_string(index=False))
        print("(0.3 dex = a factor of 2 in flux)")
    else:
        print("\nToo few matched training flares to calibrate classes.")

    # ----------------------------- missed events and false alarms (task 6)
    # Only up to the end of validation, so the test days stay unseen until --final.
    an_hi = t_all_end if args.final else periods["validation"][1]
    r_all, d_all, m_all, missed, false = evaluate(det, ref, periods["train"][0], an_hi)
    where = "train + validation + test" if args.final else "train + validation (test not looked at)"
    print(f"\nMISSED AND FALSE EVENTS ({where})")

    # --- missed flares: why were they not detected?
    peak_times = prep.index[table_all["peaks"]]
    prom_all = table_all["prominences"]
    zf_all = z_filled(prep)
    det_t = pd.DatetimeIndex(det["peak"])
    unmatched_t = pd.DatetimeIndex(d_all.loc[false, "peak"])      # detections with no GOES partner
    five = pd.Timedelta(minutes=5)
    rows = []
    for _, f in r_all.loc[missed].iterrows():
        p = f["peak"]
        near_det = float(np.min(np.abs((det_t - p) / pd.Timedelta(minutes=1)))) if len(det_t) else np.inf
        near_free = (float(np.min(np.abs((unmatched_t - p) / pd.Timedelta(minutes=1))))
                     if len(unmatched_t) else np.inf)
        lo_i, hi_i = peak_times.searchsorted(p - five), peak_times.searchsorted(p + five, side="right")
        if hi_i > lo_i:
            j = lo_i + int(np.argmax(prom_all[lo_i:hi_i]))
            cand_prom = float(prom_all[j])
            cand_rel = cand_prom / max(zf_all[table_all["peaks"][j]], 1e-9)
        else:
            cand_prom, cand_rel = np.nan, np.nan
        if near_det <= TOL_S / 60:
            cause = "detection shared with a neighbouring flare"
        elif near_free <= 30:
            cause = "detected, but peak more than 5 min away (timing)"
        elif np.isnan(cand_prom):
            cause = "no peak at all in SoLEXS"
        elif cand_prom < params.k:
            cause = "too faint relative to its neighbours (prominence < k)"
        elif cand_rel < params.rel_prom:
            cause = "rejected by the relative-prominence rule"
        else:
            cause = "rejected by another rule (duration or missing data)"
        rows.append({"peak": p, "flare_class": f["flare_class"], "peak_flux": f["peak_flux"],
                     "background": prep["bg"].asof(p), "best_candidate_prominence_z": round(cand_prom, 1),
                     "nearest_detection_min": round(near_det, 1), "likely_cause": cause})
    miss = pd.DataFrame(rows)
    miss.to_csv(REPORTS / "phase3_soft_missed.csv", index=False)
    print(f"\n{len(miss)} missed flares. Likely cause:")
    if len(miss):
        print(miss["likely_cause"].value_counts().to_string())
        big = miss[miss["peak_flux"] >= 1e-5]
        if len(big):
            print("\nMissed M and X flares:")
            print(big[["peak", "flare_class", "likely_cause"]].to_string(index=False))

    # --- false alarms: detections with no matching GOES flare
    fa = d_all.loc[false, ["start", "peak", "end", "peak_excess", "peak_z"]].copy()
    ref_t = pd.DatetimeIndex(ref["peak"])
    fa["minutes_to_nearest_GOES_flare"] = [
        round(float(np.min(np.abs((ref_t - p) / pd.Timedelta(minutes=1)))), 1) if len(ref_t) else np.nan
        for p in fa["peak"]]
    if cal is not None:
        fa["estimated_class"] = [flux_to_class(10 ** (cal["intercept"] + cal["slope"] * np.log10(x)))
                                 for x in fa["peak_excess"]]
    fa = fa.sort_values("peak_z", ascending=False)
    fa.to_csv(REPORTS / "phase3_soft_false_alarms.csv", index=False)
    if len(fa):
        near = fa["minutes_to_nearest_GOES_flare"] <= 30
        print(f"\n{len(fa)} false alarms: {int(near.sum())} lie within 30 min of a listed flare "
              f"(extra peaks or timing offsets); {int((~near).sum())} have no listed flare nearby.")
        lone = fa[~near]
        if len(lone):
            print("Of those with no listed flare nearby, by strength (z = excess in noise units):")
            print(pd.cut(lone["peak_z"], [0, 20, 50, 200, np.inf],
                         labels=["z < 20 (weak)", "z 20-50", "z 50-200", "z > 200 (strong)"])
                  .value_counts().sort_index().to_string())
            if "estimated_class" in lone:
                print("Estimated class of the 8 strongest:",
                      ", ".join(lone["estimated_class"].head(8)))
    print("Files: reports/phase3_soft_missed.csv and phase3_soft_false_alarms.csv "
          "(false alarms sorted strongest first)")

    # -------------------------------------------------------- save results
    CATALOGUES.mkdir(parents=True, exist_ok=True)
    out = det.copy()
    pos_ref = {}
    pairs, _, _ = match_events(det["peak"], ref["peak"], TOL_S, det["start"], det["end"],
                               ref["start"], ref["end"])
    for ri, di, dt in pairs:
        pos_ref[di] = (ref.loc[ri, "flare_id"], ref.loc[ri, "flare_class"], dt)
    out["matched_goes_id"] = [pos_ref.get(i, (np.nan,))[0] for i in range(len(out))]
    out["matched_goes_class"] = [pos_ref.get(i, (None, None))[1] for i in range(len(out))]
    out["peak_minus_goes_s"] = [pos_ref.get(i, (None, None, np.nan))[2] for i in range(len(out))]
    out.to_csv(CATALOGUES / "soft_flares.csv", index=False)
    with open(REPORTS / "phase3_soft_params.json", "w") as fh:
        json.dump({"detector": params.as_dict(), "match_tolerance_s": TOL_S,
                   "class_calibration": cal}, fh, indent=2)
    print("\nSaved: data/catalogues/soft_flares.csv and the reports/phase3_soft_*.csv/json files")

    # ----------------------------------------------------- example figure
    obs = ref[ref["observable"] & (ref["peak"] >= periods["train"][0]) & (ref["peak"] < periods["train"][1])]
    busiest = obs.groupby(obs["peak"].dt.normalize()).size()
    day = (pd.Timestamp(args.example) if args.example
           else (busiest.idxmax() if len(busiest) else series.index[0].normalize()))
    day_valid = valid.loc[day:day + DAY - pd.Timedelta(seconds=1)].mean() if (
        series.index[0] <= day < t_all_end) else 0.0
    if not day_valid >= 0.5:                       # asked-for day missing: use the busiest training day
        day = busiest.idxmax() if len(busiest) else series.index[0].normalize()
    lo, hi = day, day + DAY
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1]})
    seg = prep.loc[lo:hi]
    ax[0].plot(seg.index, seg["smooth"], lw=0.7, label="SoLEXS SDD2 (10 s bins, smoothed)")
    ax[0].plot(seg.index, seg["bg"], lw=1.2, color="orange", label="rolling background")
    ax[0].plot(seg.index, seg["bg"] + params.k * seg["sigma"], lw=0.8, color="gray", ls=":",
               label=f"background + {params.k:g} x noise")
    for p in ref.loc[(ref["peak"] >= lo) & (ref["peak"] < hi), "peak"]:
        ax[0].axvline(p, color="red", alpha=0.25, lw=0.9)
    d_day = det[(det["peak"] >= lo) & (det["peak"] < hi)]
    for _, f in d_day.iterrows():
        ax[0].plot([f["start"], f["peak"], f["end"]],
                   [seg["smooth"].asof(f["start"]), seg["smooth"].asof(f["peak"]),
                    seg["smooth"].asof(f["end"])], "g^-", ms=4, lw=0.8)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("counts/s")
    ax[0].set_title(f"{day.date()}: green = detected start/peak/end, red lines = GOES flare peaks")
    ax[0].legend(fontsize=7, loc="upper right")
    ax[1].plot(seg.index, seg["z"], lw=0.6)
    ax[1].axhline(params.k, color="gray", ls=":")
    ax[1].set_yscale("symlog", linthresh=10)
    ax[1].set_ylabel("excess / noise (z)")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "phase3_soft_example.png", dpi=90)
    print(f"Saved example figure for {day.date()}: reports/figures/phase3_soft_example.png")


if __name__ == "__main__":
    main()