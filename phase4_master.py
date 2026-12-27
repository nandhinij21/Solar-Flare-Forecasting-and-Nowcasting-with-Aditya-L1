"""Phase 4: the master flare catalogue (soft + hard X-ray detections merged).

Run from the project root, after phase3_soft.py and phase3_hard.py:
    python phase4_master.py            # statistics on train + validation days only
    python phase4_master.py --final    # also the test period (once, at the very end)

How the merge works
  * The SOFT X-ray flares (SoLEXS) are the backbone: they are the most sensitive and give start,
    peak and end. Each HARD X-ray detection (HEL1OS) is attached to the soft flare it belongs to:
    its peak is within 5 minutes of the soft peak, or inside the soft flare's start-end interval
    (starting 2 minutes before the soft start, because hard bursts come first), or the soft peak
    is inside the hard detection's interval. A hard detection that fits several soft flares goes
    to the one with the closest peak.
  * Several hard bursts can belong to one soft flare (a multi-peak flare): it stays ONE flare, with
    n_hard_bursts counting them and hard_peak giving the strongest one.
  * Hard detections that belong to no soft flare become hard-only rows; soft flares with no hard
    detection are soft-only rows. Rows from times when the OTHER instrument had no data are labelled
    as such, so a missing observation is never counted as a miss.
  * The class comes from the SoLEXS calibration (class_est); the GOES match comes from the
    phase 3 catalogues.

Outputs
    data/catalogues/master_flares.csv
    docs/catalogue_schema.md                 (what every column means)
    reports/phase4_summary.csv, phase4_completeness.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from phase3_soft import split_periods
from src.detect import BUCKET_LABELS, flux_bucket
from src.loaders import load_goes_flares, study_days

CAT = Path("data/catalogues")
REPORTS = Path("reports")
DOCS = Path("docs")
TOL_S = 300
PRE = np.timedelta64(120, "s")

SCHEMA = [
    ("flare_id", "-", "Unique number (F0001, F0002, ...) in time order"),
    ("detected_by", "-", "both, soft_only, hard_only, or the same with _no_hard_data / _no_soft_data when the other instrument was not observing"),
    ("soft_start, soft_peak, soft_end", "UTC", "Start, peak and end from the SoLEXS detector (empty for hard-only rows)"),
    ("soft_peak_excess", "counts/s", "SoLEXS rise above background at the peak"),
    ("soft_background", "counts/s", "SoLEXS background at the peak"),
    ("class_est", "-", "GOES-style class estimated from soft_peak_excess with the calibration (e.g. C3.6)"),
    ("pred_flux", "W/m2", "Flux estimated from the calibration"),
    ("goes_id, goes_class", "-", "Matched GOES-19 flare, if any (the match rule of phase 3)"),
    ("hard_detected", "bool", "True if at least one HEL1OS detection belongs to the flare"),
    ("hard_first_peak", "UTC", "Peak time of the earliest attached hard X-ray burst"),
    ("hard_peak", "UTC", "Peak time of the strongest attached hard X-ray burst"),
    ("hard_peak_excess", "counts/s", "HEL1OS (CdTe 1+2) rise above background at that peak"),
    ("hard_background", "counts/s", "HEL1OS background at that peak"),
    ("n_hard_bursts", "-", "Number of hard X-ray detections attached to the flare (multi-peak flares have more than 1)"),
    ("rise_time_s", "s", "soft_peak minus soft_start"),
    ("duration_s", "s", "soft_end minus soft_start"),
    ("delay_s", "s", "soft_peak minus hard_peak; positive when the hard peak comes first"),
    ("hard_to_soft_ratio", "-", "hard_peak_excess divided by soft_peak_excess (counts/s of two different instruments, so only compare like with like)"),
    ("soft_data_ok, hard_data_ok", "bool", "Whether SoLEXS / HEL1OS had at least 80% valid data from 10 minutes before to 5 minutes after the event"),
]


def read_cat(name):
    return pd.read_csv(CAT / name, parse_dates=["start", "peak", "end"])


def valid_series(path, bin_label):
    """Fraction of valid data per minute, from a cached series (None if no cache)."""
    p = Path(path)
    if not p.exists():
        return None
    s = pd.read_pickle(p)["series"]
    return s.notna().astype(float).resample("60s").mean()


def ok(valid, t):
    if valid is None:
        return True
    return bool(valid.loc[t - pd.Timedelta(minutes=10): t + pd.Timedelta(minutes=5)].mean() >= 0.8)


def attach_hard_to_soft(soft, hard):
    """For each hard detection: index of the soft flare it belongs to, or -1."""
    if len(soft) == 0 or len(hard) == 0:
        return np.full(len(hard), -1)
    sp, ss, se = soft["peak"].values, soft["start"].values, soft["end"].values
    hp, hs, he = hard["peak"].values, hard["start"].values, hard["end"].values
    dt = (hp[None, :] - sp[:, None]) / np.timedelta64(1, "s")
    allowed = ((np.abs(dt) <= TOL_S)
               | ((hp[None, :] >= ss[:, None] - PRE) & (hp[None, :] <= se[:, None]))
               | ((sp[:, None] >= hs[None, :]) & (sp[:, None] <= he[None, :])))
    cost = np.where(allowed, np.abs(dt), np.inf)
    best = cost.argmin(axis=0)
    return np.where(np.isfinite(cost.min(axis=0)), best, -1)


def build_master(soft, hard, v_soft, v_hard):
    assign = attach_hard_to_soft(soft, hard)
    rows = []
    for i, s in soft.iterrows():
        att = hard[assign == i]
        r = {"soft_start": s["start"], "soft_peak": s["peak"], "soft_end": s["end"],
             "soft_peak_excess": s["peak_excess"], "soft_background": s["background"],
             "class_est": s.get("pred_class", np.nan), "pred_flux": s.get("pred_flux", np.nan),
             "goes_id": s.get("matched_goes_id", np.nan), "goes_class": s.get("matched_goes_class", np.nan),
             "soft_data_ok": ok(v_soft, s["peak"]), "hard_data_ok": ok(v_hard, s["peak"]),
             "hard_detected": len(att) > 0, "n_hard_bursts": len(att)}
        if len(att):
            main = att.loc[att["peak_excess"].idxmax()]
            r.update(hard_first_peak=att["peak"].min(), hard_peak=main["peak"],
                     hard_peak_excess=main["peak_excess"], hard_background=main["background"])
            r["detected_by"] = "both"
        else:
            r["detected_by"] = "soft_only" if r["hard_data_ok"] else "soft_only_no_hard_data"
        rows.append(r)
    for j in np.flatnonzero(assign == -1):
        h = hard.iloc[j]
        rows.append({"hard_first_peak": h["peak"], "hard_peak": h["peak"], "hard_peak_excess": h["peak_excess"],
                     "hard_background": h["background"], "hard_detected": True, "n_hard_bursts": 1,
                     "goes_id": h.get("matched_goes_id", np.nan), "goes_class": h.get("matched_goes_class", np.nan),
                     "soft_data_ok": ok(v_soft, h["peak"]), "hard_data_ok": True,
                     "detected_by": "hard_only" if ok(v_soft, h["peak"]) else "hard_only_no_soft_data"})
    m = pd.DataFrame(rows)
    key = m["soft_peak"].fillna(m["hard_peak"])
    m = m.assign(_t=key).sort_values("_t").drop(columns="_t").reset_index(drop=True)
    m.insert(0, "flare_id", [f"F{i + 1:04d}" for i in range(len(m))])
    m["rise_time_s"] = (m["soft_peak"] - m["soft_start"]).dt.total_seconds()
    m["duration_s"] = (m["soft_end"] - m["soft_start"]).dt.total_seconds()
    m["delay_s"] = (m["soft_peak"] - m["hard_peak"]).dt.total_seconds()
    m["hard_to_soft_ratio"] = m["hard_peak_excess"] / m["soft_peak_excess"]
    m["goes_id"] = pd.to_numeric(m["goes_id"], errors="coerce").astype("Int64")
    cols = ["flare_id", "detected_by", "soft_start", "soft_peak", "soft_end", "soft_peak_excess",
            "soft_background", "class_est", "pred_flux", "goes_id", "goes_class", "hard_detected",
            "hard_first_peak", "hard_peak", "hard_peak_excess", "hard_background", "n_hard_bursts",
            "rise_time_s", "duration_s", "delay_s", "hard_to_soft_ratio", "soft_data_ok", "hard_data_ok"]
    for c in cols:
        if c not in m:
            m[c] = np.nan
    return m[cols]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--band", default="5_20")
    args = ap.parse_args()
    with open("config.yaml") as fh:
        cfg = yaml.safe_load(fh)
    periods = split_periods(cfg, study_days())

    soft, hard = read_cat("soft_flares.csv"), read_cat("hard_flares.csv")
    v_soft = valid_series("data/interim/solexs_10s.pkl", "soft")
    v_hard = valid_series(f"data/interim/hel1os_{args.band}_1s.pkl", "hard")
    if v_soft is None or v_hard is None:
        print("Note: a cached series is missing, so data availability is assumed. "
              "Run phase3_soft.py and phase3_hard.py first for exact labels.")
    master = build_master(soft, hard, v_soft, v_hard)
    CAT.mkdir(parents=True, exist_ok=True)
    master.to_csv(CAT / "master_flares.csv", index=False)

    DOCS.mkdir(exist_ok=True)
    lines = ["# Master flare catalogue: schema", "",
             "File: data/catalogues/master_flares.csv. One row per flare (a flare seen in several detections is still one row).",
             "Times are UTC. Missing values are empty. Created by phase4_master.py.", "",
             "| Column | Unit | Meaning |", "| --- | --- | --- |"]
    lines += [f"| {a} | {b} | {c} |" for a, b, c in SCHEMA]
    (DOCS / "catalogue_schema.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --------------------------- statistics (test days stay unseen unless --final)
    t0 = periods["train"][0]
    t1 = (periods["test"][1] if args.final else periods["validation"][1])
    tkey = master["soft_peak"].fillna(master["hard_peak"])
    m = master[(tkey >= t0) & (tkey < t1)].copy()
    where = "train + validation + test" if args.final else "train + validation (test not looked at)"
    print(f"\nMASTER CATALOGUE: {len(master)} flares in total; statistics below use {where}: {len(m)} flares")
    print(m["detected_by"].value_counts().to_string())

    m["bucket"] = flux_bucket(m["pred_flux"]).values if m["pred_flux"].notna().any() else np.nan
    both_data = m[m["detected_by"].isin(["both", "soft_only", "hard_only"])]
    tab = pd.crosstab(both_data["bucket"], both_data["detected_by"]).reindex(BUCKET_LABELS).fillna(0).astype(int)
    tab["total"] = tab.sum(axis=1)
    if "both" in tab:
        tab["share_seen_by_both_pct"] = (tab["both"] / tab["total"] * 100).round()
    print("\nWHICH INSTRUMENT SEES WHICH FLARES (only times when both instruments had data; hard-only rows have no class)")
    print(tab.to_string())
    tab.to_csv(REPORTS / "phase4_summary.csv")

    both = m[m["detected_by"] == "both"]
    if len(both):
        d = both["delay_s"].dropna()
        q = np.percentile(d, [5, 25, 50, 75, 95])
        print(f"\nDelay (soft peak minus strongest hard peak), {len(d)} flares: 5% {q[0]:.0f} s, 25% {q[1]:.0f} s, "
              f"median {q[2]:.0f} s, 75% {q[3]:.0f} s, 95% {q[4]:.0f} s (positive = hard first)")
        f = (both["soft_peak"] - both["hard_first_peak"]).dt.total_seconds()
        print(f"Soft peak minus FIRST hard burst: median {f.median():.0f} s, 95th percentile {np.percentile(f, 95):.0f} s")
        multi = (both["n_hard_bursts"] > 1).mean() * 100
        print(f"Multi-burst flares (more than one attached hard detection): {multi:.0f}% of flares seen in both")

    # completeness and reliability against GOES
    ref = load_goes_flares()
    ref = ref[(ref["peak"] >= t0) & (ref["peak"] < t1)].copy()
    ref["observable"] = [ok(v_soft, p) or ok(v_hard, p) for p in ref["peak"]]
    ref = ref[ref["observable"]]
    found = set(master["goes_id"].dropna())
    ref["in_master"] = ref["flare_id"].isin(found)
    ref["bucket"] = flux_bucket(ref["peak_flux"]).values
    comp = ref.groupby("bucket", observed=True).agg(goes_flares=("flare_id", "count"),
                                                     in_master=("in_master", "sum")).reindex(BUCKET_LABELS)
    comp["completeness_pct"] = (comp["in_master"] / comp["goes_flares"] * 100).round()
    rel = m[m["detected_by"].isin(["both", "soft_only"])]
    rel_tab = rel.groupby("bucket", observed=True).agg(master_flares=("flare_id", "count"),
                                                        matched_to_goes=("goes_id", lambda x: x.notna().sum()))
    rel_tab["reliability_pct"] = (rel_tab["matched_to_goes"] / rel_tab["master_flares"] * 100).round()
    print("\nCOMPLETENESS (share of GOES flares that appear in the master catalogue)")
    print(comp.to_string())
    print("\nRELIABILITY (share of master flares, by estimated class, that match a GOES flare)")
    print(rel_tab.to_string())
    comp.join(rel_tab, how="outer").to_csv(REPORTS / "phase4_completeness.csv")
    cm = m[m["goes_class"].notna() & m["class_est"].notna()]
    if len(cm):
        same = (cm["class_est"].astype(str).str[0] == cm["goes_class"].astype(str).str[0]).mean() * 100
        print(f"\nEstimated class letter equals the GOES letter for {same:.0f}% of {len(cm)} matched flares")
    print("\nSaved: data/catalogues/master_flares.csv and docs/catalogue_schema.md")


if __name__ == "__main__":
    main()