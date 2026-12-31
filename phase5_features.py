"""Phase 5a: build the forecasting table (samples, features, labels). Only pandas and numpy needed.

Run from the project root, after phases 3 and 4:
    python phase5_features.py

What it makes: one row every 5 minutes. Each row holds
  * features computed ONLY from data up to that moment (past 10 s / 60 s bins that have already ended),
  * labels: 1 if a flare of estimated class C1 or above STARTS in the next N minutes (N = 15, 30, 60),
    where flare starts come from the master catalogue (SoLEXS start times).
Rows are left out when
  * a flare is already in progress (that would be nowcasting, not forecasting),
  * there is no SoLEXS data in the last 60 minutes, or too little in the next 60 (a flare could go unseen),
  * the first 2 hours of the series (the background needs history),
  * they lie within 60 minutes either side of a split boundary (labels and feature windows would
    overlap two periods; this prevents leakage).
HEL1OS-based features exist only where HEL1OS had data (hard_ok); for the fair comparison of soft-only,
hard-only and combined models use the rows with use_common = True.

Outputs
    data/features/forecast_features.csv        (small; commit it, Colab will need it)
    docs/features_schema.md
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from phase3_hard import BANDS, build_series as build_hard
from phase3_soft import DAY, split_periods
from src.background import bin_series, rolling_background, rolling_noise
from src.detect import DetectParams
from src.loaders import study_days

OUT = Path("data/features")
STEP = pd.Timedelta(minutes=5)
HORIZONS = (15, 30, 60)
MIN_FLARE_FLUX = 1e-6          # class C1 and above
BUFFER = pd.Timedelta(minutes=60)
FEATURES = [
    ("s_now", "SoLEXS excess over background, mean of the last minute (counts/s)"),
    ("s_max_10", "highest 10-s excess in the last 10 minutes"),
    ("s_max_30", "highest excess in the last 30 minutes"),
    ("s_max_60", "highest excess in the last 60 minutes"),
    ("s_mean_10", "mean excess over the last 10 minutes"),
    ("s_mean_60", "mean excess over the last 60 minutes"),
    ("s_std_10", "standard deviation of the excess over the last 10 minutes"),
    ("s_slope_5", "change in mean excess between the last 5 min and the 5 min before, per minute (rise rate)"),
    ("s_slope_15", "same over 15-minute blocks"),
    ("s_accel", "s_slope_5 minus its value 5 minutes earlier (is the rise speeding up?)"),
    ("s_z_now", "excess in noise units (z), mean of the last minute"),
    ("s_z_max_30", "highest z in the last 30 minutes"),
    ("s_bg", "SoLEXS background level (counts/s): quiet or active state"),
    ("h_now", "HEL1OS CdTe 5-20 keV excess, mean of the last 3 minutes (counts/s)"),
    ("h_max_10", "highest 1-minute excess in the last 10 minutes"),
    ("h_mean_10", "mean excess over the last 10 minutes"),
    ("h_bins_z3_30", "number of 1-minute bins with z above 3 in the last 30 minutes (burst activity)"),
    ("g_mean_10", "HEL1OS CdTe 20-40 keV mean rate over the last 10 minutes (counts/s)"),
    ("g_max_10", "highest 1-minute rate in 20-40 keV over the last 10 minutes"),
    ("g_nonzero_10", "number of 1-minute bins with any 20-40 keV counts in the last 10 minutes"),
    ("hardness", "h_mean_10 divided by max(s_mean_10, 1): how hard the emission is"),
    ("min_since_last_flare", "minutes since the last master-catalogue flare ended (any class)"),
    ("last_flare_log10_flux", "log10 of the estimated flux of the last flare (missing flares: -9)"),
    ("n_flares_6h", "number of C1+ flares that started in the last 6 hours"),
    ("soft_valid_60", "share of valid SoLEXS data in the last 60 minutes"),
    ("hard_valid_60", "share of valid HEL1OS data in the last 60 minutes"),
]


def causal_excess(b: pd.Series, p: DetectParams):
    """Bins labelled by their END time; causal smoothing; background, noise, excess and z."""
    b = b.copy()
    b.index = b.index + pd.Timedelta(seconds=p.bin_s)          # a bin is known only when it has ended
    sm = b.rolling(p.smooth_bins, min_periods=1).mean().where(b.notna())
    bg = rolling_background(b, p.bin_s, p.bg_window_min, p.bg_quantile)
    sigma = rolling_noise(b, p.bin_s, bg, rate_floor=p.noise_rate_floor)
    e = sm - bg
    return b, e, e / sigma, bg


def load_params(path, default=None):
    with open(path) as fh:
        return DetectParams(**json.load(fh)["detector"])


def main():
    with open("config.yaml") as fh:
        cfg = yaml.safe_load(fh)
    days = study_days()
    periods = split_periods(cfg, days)
    OUT.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- inputs
    ps = load_params("reports/phase3_soft_params.json")
    ph = load_params("reports/phase3_hard_params.json")
    slx_cache = Path("data/interim/solexs_10s.pkl")
    soft10 = pd.read_pickle(slx_cache)["series"]
    h1 = build_hard(days, "5_20")                       # cached 1-second series (CdTe 1+2, 5-20 keV)
    g1 = build_hard(days, "20_40")                      # CdTe 1+2, 20-40 keV
    master = pd.read_csv("data/catalogues/master_flares.csv", parse_dates=["soft_start", "soft_peak", "soft_end"])
    soft_flares = master[master["soft_start"].notna()].sort_values("soft_start")

    # -------------------------------------------------------------- features
    bs, e, z, bg = causal_excess(soft10 if ps.bin_s == 10 else bin_series(soft10, ps.bin_s), ps)
    bh, eh, zh, _ = causal_excess(bin_series(h1, ph.bin_s), ph)
    bg_, _, _, _ = causal_excess(bin_series(g1, ph.bin_s), ph)         # 20-40 keV, binned like hard 5-20
    feat = pd.DataFrame(index=pd.date_range(bs.index[0].ceil("5min"), bs.index[-1], freq=STEP))
    T = feat.index

    def at(series):                       # value of a trailing series at the sample times
        return series.reindex(T)

    per_min = 60 // ps.bin_s
    feat["s_now"] = at(e.rolling(per_min, min_periods=per_min // 2).mean())
    for m in (10, 30, 60):
        feat[f"s_max_{m}"] = at(e.rolling(m * per_min, min_periods=per_min).max())
    feat["s_mean_10"] = at(e.rolling(10 * per_min, min_periods=per_min).mean())
    feat["s_mean_60"] = at(e.rolling(60 * per_min, min_periods=per_min).mean())
    feat["s_std_10"] = at(e.rolling(10 * per_min, min_periods=per_min).std())
    m5 = e.rolling(5 * per_min, min_periods=per_min).mean()
    m15 = e.rolling(15 * per_min, min_periods=3 * per_min).mean()
    slope5 = (m5 - m5.shift(5 * per_min)) / 5
    feat["s_slope_5"] = at(slope5)
    feat["s_slope_15"] = at((m15 - m15.shift(15 * per_min)) / 15)
    feat["s_accel"] = at(slope5 - slope5.shift(5 * per_min))
    feat["s_z_now"] = at(z.rolling(per_min, min_periods=per_min // 2).mean())
    feat["s_z_max_30"] = at(z.rolling(30 * per_min, min_periods=per_min).max())
    feat["s_bg"] = at(bg)

    hm = 60 // ph.bin_s                      # hard bins per minute (1 if 60-second bins)
    feat["h_now"] = at(eh.rolling(3 * hm, min_periods=hm).mean())
    feat["h_max_10"] = at(eh.rolling(10 * hm, min_periods=hm).max())
    feat["h_mean_10"] = at(eh.rolling(10 * hm, min_periods=hm).mean())
    feat["h_bins_z3_30"] = at((zh > 3).astype(float).where(zh.notna()).rolling(30 * hm, min_periods=5).sum())
    feat["g_mean_10"] = at(bg_.rolling(10 * hm, min_periods=hm).mean())
    feat["g_max_10"] = at(bg_.rolling(10 * hm, min_periods=hm).max())
    feat["g_nonzero_10"] = at((bg_ > 0).astype(float).where(bg_.notna()).rolling(10 * hm, min_periods=hm).sum())
    feat["hardness"] = feat["h_mean_10"] / feat["s_mean_10"].clip(lower=1.0)
    feat["soft_valid_60"] = at(bs.notna().astype(float).rolling(60 * per_min, min_periods=1).mean())
    feat["hard_valid_60"] = at(bh.notna().astype(float).rolling(60 * hm, min_periods=1).mean())

    # ---------------------------------------- flare history and labels (master)
    big = soft_flares[soft_flares["pred_flux"] >= MIN_FLARE_FLUX]
    starts_big = big["soft_start"].values
    ends_all = soft_flares["soft_end"].values                      # sorted by start
    order = np.argsort(ends_all)
    ends_sorted = ends_all[order]
    flux_by_end = soft_flares["pred_flux"].values[order]
    Tv = T.values
    idx_end = np.searchsorted(ends_sorted, Tv, side="right") - 1    # last flare that ended at or before T
    last_end = np.where(idx_end >= 0, ends_sorted[np.clip(idx_end, 0, None)], np.datetime64("NaT", "ns"))
    since = (Tv - last_end) / np.timedelta64(1, "m")
    feat["min_since_last_flare"] = np.where(idx_end >= 0, since, np.nan)
    lf = np.where(idx_end >= 0, flux_by_end[np.clip(idx_end, 0, None)], np.nan)
    feat["last_flare_log10_flux"] = np.where(np.isfinite(lf) & (lf > 0), np.log10(np.where(lf > 0, lf, 1)), -9.0)
    c_hi = np.searchsorted(starts_big, Tv, side="right")
    c_lo = np.searchsorted(starts_big, Tv - np.timedelta64(6, "h"), side="right")
    feat["n_flares_6h"] = c_hi - c_lo
    for n in HORIZONS:
        c_n = np.searchsorted(starts_big, Tv + np.timedelta64(n, "m"), side="right")
        feat[f"label_{n}"] = ((c_n - c_hi) > 0).astype(int)

    # in progress: some flare has start <= T < end
    st_all, en_all = soft_flares["soft_start"].values, soft_flares["soft_end"].values
    in_prog = np.zeros(len(T), dtype=bool)
    for s0, e0 in zip(st_all, en_all):
        i0, i1 = np.searchsorted(Tv, s0, side="left"), np.searchsorted(Tv, e0, side="left")
        in_prog[i0:i1] = True
    feat["in_progress"] = in_prog
    fwd = bs.notna().astype(float).rolling(60 * per_min, min_periods=1).mean().shift(-60 * per_min).reindex(T)
    feat["next60_valid"] = fwd

    # -------------------------------------------------------------- filtering
    drop = {}
    keep = pd.Series(True, index=T)
    for name, cond in [
        ("first 2 hours", T < bs.index[0] + pd.Timedelta(hours=2)),
        ("flare in progress", feat["in_progress"]),
        ("little SoLEXS data in the last 60 min", feat["soft_valid_60"] < 0.8),
        ("little SoLEXS data in the next 60 min", feat["next60_valid"] < 0.8),
    ]:
        c = pd.Series(np.asarray(cond), index=T) & keep
        drop[name] = int(c.sum())
        keep &= ~c
    split = pd.Series("none", index=T)
    for name, (lo, hi) in periods.items():
        split[(T >= lo) & (T < hi)] = name
    b1, b2 = periods["train"][1], periods["validation"][1]
    near = pd.Series(False, index=T)
    for b in (b1, b2):
        near |= (T >= b - BUFFER) & (T < b + BUFFER)
    drop["within 60 min of a split boundary"] = int((near & keep).sum())
    keep &= ~near
    out = feat[keep].copy()
    out.insert(0, "split", split[keep])
    out["soft_ok"] = out["soft_valid_60"] >= 0.8
    out["hard_ok"] = out["hard_valid_60"] >= 0.8
    out["use_common"] = out["soft_ok"] & out["hard_ok"]
    cols = (["split"] + [f for f, _ in FEATURES] + [f"label_{n}" for n in HORIZONS]
            + ["soft_ok", "hard_ok", "use_common"])
    out = out[cols]
    out.index.name = "time"
    out.to_csv(OUT / "forecast_features.csv")

    docs = Path("docs")
    docs.mkdir(exist_ok=True)
    lines = ["# Forecasting table: schema", "",
             "File: data/features/forecast_features.csv; one row every 5 minutes, built by phase5_features.py.",
             "All features use only data up to the row's time. Labels: 1 if a flare of estimated class C1 or above "
             "starts within the next N minutes (label_15, label_30, label_60).", "",
             "| Column | Meaning |", "| --- | --- |"]
    lines += [f"| {a} | {b} |" for a, b in FEATURES]
    lines += ["| split | train, validation or test (time based) |",
              "| label_15, label_30, label_60 | flare start within the next 15, 30, 60 minutes |",
              "| soft_ok, hard_ok, use_common | enough SoLEXS / HEL1OS data; use_common = both (for fair model comparison) |"]
    (docs / "features_schema.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------------------------------------------------------- summary
    print(f"\n{len(feat)} possible sample times; excluded in turn:")
    for k, v in drop.items():
        print(f"  {k}: {v}")
    print(f"{len(out)} samples kept")
    rows = []
    for name in ("train", "validation", "test"):
        s = out[out["split"] == name]
        row = {"split": name, "samples": len(s), "with_hard_data": int(s["use_common"].sum())}
        for n in HORIZONS:
            # the test period's label rates are deliberately NOT shown
            row[f"flare_in_next_{n}min_pct"] = (round(s[f"label_{n}"].mean() * 100, 1)
                                                if len(s) and name != "test" else "hidden")
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nSaved: data/features/forecast_features.csv and docs/features_schema.md")
    print("(For the test split only sample counts are shown; its labels stay unseen until the final evaluation.)")


if __name__ == "__main__":
    main()