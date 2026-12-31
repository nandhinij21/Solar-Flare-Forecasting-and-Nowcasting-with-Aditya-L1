"""Phase 5b: train the forecasting models, choose their settings on VALIDATION, report skill scores.

Run from the project root (or in Google Colab with the two CSV files uploaded):
    python phase5_models.py                 # train on training days, evaluate on validation days
    python phase5_models.py --final         # ALSO evaluate on the test days. Do this ONCE, at the very end.

Without --final the test rows are removed from memory right after the file is read, so nothing about the
test period can influence any choice.

What it does
  * Question answered: will a flare of estimated class C1 or above START within the next N minutes (15, 30, 60)?
  * Feature sets: soft only, hard only, and combined (the comparison the brief asks for), all on the SAME
    samples (use_common) so the comparison is fair.
  * Models: climatology and persistence baselines, logistic regression, gradient boosting.
  * Settings (regularisation, tree depth, learning rate) are chosen by log-loss on validation. The scores are then
    calibrated with a logistic curve (Platt scaling) fitted on validation, and the alert threshold is the one that
    maximises the True Skill Statistic on validation.
  * Scores: TSS (with a 95% interval from a bootstrap over whole days), HSS, precision, recall, false alarm rate,
    Brier skill score against climatology, AUC. Lead time for the headline model.
  * Plots: reliability diagram, precision-recall curve, lead-time histogram. Model card in models/.

Outputs: reports/phase5_results.csv, phase5_feature_importance.csv, phase5_hard_benefit.csv, phase5_operating_points.csv,
         phase5_predictions.csv, phase5_thresholds.json, reports/figures/phase5_*.png,
         models/*.joblib, models/model_card.md
"""
import argparse
import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, log_loss, precision_recall_curve, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
except Exception as exc:                                   # noqa: BLE001
    raise SystemExit(f"scikit-learn could not be loaded ({type(exc).__name__}: {exc}).\n"
                     "Run this script in Google Colab instead (see the handbook, Chapter 8).")

HORIZONS = (15, 30, 60)
HEADLINE = 30
STEP_MIN = 5
SOFT = ["s_now", "s_max_10", "s_max_30", "s_max_60", "s_mean_10", "s_mean_60", "s_std_10", "s_slope_5",
        "s_slope_15", "s_accel", "s_z_now", "s_z_max_30", "s_bg", "min_since_last_flare",
        "last_flare_log10_flux", "n_flares_6h"]
HARD = ["h_now", "h_max_10", "h_mean_10", "h_bins_z3_30", "g_mean_10", "g_max_10", "g_nonzero_10"]
FEATURE_SETS = {"soft_only": SOFT, "hard_only": HARD, "combined": SOFT + HARD + ["hardness"]}
REPORTS, FIG, MODELS = Path("reports"), Path("reports/figures"), Path("models")


# ---------------------------------------------------------------- scores ----
def counts(y, pred):
    y, pred = np.asarray(y) == 1, np.asarray(pred)
    return (int((pred & y).sum()), int((~pred & y).sum()), int((pred & ~y).sum()), int((~pred & ~y).sum()))


def skill(tp, fn, fp, tn):
    tpr = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    prec = tp / max(tp + fp, 1)
    den = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    hss = 2 * (tp * tn - fn * fp) / den if den else 0.0
    return {"TPR": tpr, "FPR": fpr, "precision": prec, "TSS": tpr - fpr, "HSS": hss}


def best_threshold(y, p):
    best_tss, best_t = -2.0, 0.5
    for t in np.unique(np.quantile(p, np.linspace(0.02, 0.995, 120))):
        s = skill(*counts(y, p >= t))
        if s["TSS"] >= best_tss:                         # ties go to the higher threshold
            best_tss, best_t = s["TSS"], float(t)
    return best_t


def day_bootstrap_tss(idx, y, pred, rng, n_boot=500):
    """95% interval for TSS from resampling whole days (flares within a day are not independent)."""
    days = pd.Series(idx.normalize())
    yy, pp = np.asarray(y) == 1, np.asarray(pred)
    tab = pd.DataFrame({"d": days.values, "tp": pp & yy, "fn": ~pp & yy, "fp": pp & ~yy, "tn": ~pp & ~yy})
    c = tab.groupby("d")[["tp", "fn", "fp", "tn"]].sum().to_numpy().astype(float)
    if len(c) < 3:
        return np.nan, np.nan
    sel = rng.integers(0, len(c), (n_boot, len(c)))
    s = c[sel].sum(axis=1)
    tss = s[:, 0] / np.maximum(s[:, 0] + s[:, 1], 1) - s[:, 2] / np.maximum(s[:, 2] + s[:, 3], 1)
    return float(np.percentile(tss, 2.5)), float(np.percentile(tss, 97.5))



def paired_bootstrap_diff(idx, y, pred_a, pred_b, rng, n_boot=1000):
    """TSS(a) - TSS(b) with a 95% interval, resampling whole days (same days for both models)."""
    days = pd.Series(idx.normalize())
    yy = np.asarray(y) == 1
    def tab(pred):
        pp = np.asarray(pred)
        t = pd.DataFrame({"d": days.values, "tp": pp & yy, "fn": ~pp & yy, "fp": pp & ~yy, "tn": ~pp & ~yy})
        return t.groupby("d")[["tp", "fn", "fp", "tn"]].sum().to_numpy().astype(float)
    ca, cb = tab(pred_a), tab(pred_b)
    if len(ca) < 3:
        return np.nan, np.nan, np.nan
    def tss(c):
        return c[:, 0] / np.maximum(c[:, 0] + c[:, 1], 1) - c[:, 2] / np.maximum(c[:, 2] + c[:, 3], 1)
    sel = rng.integers(0, len(ca), (n_boot, len(ca)))
    diff = tss(ca[sel].sum(axis=1)) - tss(cb[sel].sum(axis=1))
    point = tss(ca.sum(axis=0, keepdims=True))[0] - tss(cb.sum(axis=0, keepdims=True))[0]
    return float(point), float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))

def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


# ---------------------------------------------------------------- models ----
def fit_logistic(Xtr, ytr, Xva, yva):
    best = None
    for C in (0.01, 0.1, 1.0, 10.0):
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=C, max_iter=3000))
        m.fit(Xtr, ytr)
        ll = log_loss(yva, np.clip(m.predict_proba(Xva)[:, 1], 1e-6, 1 - 1e-6))
        if best is None or ll < best[0]:
            best = (ll, m, {"C": C})
    return best[1], best[2]


def fit_boosting(Xtr, ytr, Xva, yva, seed):
    best = None
    for depth, lr in itertools.product((3, 5), (0.05, 0.1)):
        m = HistGradientBoostingClassifier(max_depth=depth, learning_rate=lr, max_iter=200,
                                           l2_regularization=1.0, random_state=seed)
        m.fit(Xtr, ytr)
        ll = log_loss(yva, np.clip(m.predict_proba(Xva)[:, 1], 1e-6, 1 - 1e-6))
        if best is None or ll < best[0]:
            best = (ll, m, {"max_depth": depth, "learning_rate": lr})
    return best[1], best[2]


def platt(p_val, y_val):
    """Fit a logistic curve mapping raw scores to calibrated probabilities (on validation)."""
    z = np.log(np.clip(p_val, 1e-6, 1 - 1e-6) / (1 - np.clip(p_val, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, y_val)
    def apply(p):
        q = np.clip(p, 1e-6, 1 - 1e-6)
        return lr.predict_proba(np.log(q / (1 - q)).reshape(-1, 1))[:, 1]
    return apply


# ------------------------------------------------------------- lead time ----
def lead_times(times, p, thr, starts, peaks, horizon):
    """Minutes of warning before each flare START and before its PEAK.
    A flare is warned if some sample in [start - horizon, start - 5 min] is an alert; the lead time is
    counted from the first alert of that unbroken run of alerts (looking back at most 3 hours)."""
    alert = pd.Series(np.asarray(p) >= thr, index=times)
    out = []
    for s, pk in zip(starts, peaks):
        window = alert.loc[s - pd.Timedelta(minutes=horizon): s - pd.Timedelta(minutes=STEP_MIN)]
        if not window.any():
            out.append((np.nan, np.nan))
            continue
        t = window[window].index[-1]
        while (t - pd.Timedelta(minutes=STEP_MIN)) in alert.index and alert[t - pd.Timedelta(minutes=STEP_MIN)] \
                and (s - t) < pd.Timedelta(hours=3):
            t -= pd.Timedelta(minutes=STEP_MIN)
        lead = (s - t).total_seconds() / 60
        out.append((lead, lead + (pk - s).total_seconds() / 60))
    return pd.DataFrame(out, columns=["lead_to_start_min", "lead_to_peak_min"])


# ------------------------------------------------------------------ main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features/forecast_features.csv")
    ap.add_argument("--master", default="data/catalogues/master_flares.csv")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(args.seed)

    df = pd.read_csv(args.features, index_col="time", parse_dates=True)
    df = df[df["use_common"]]
    if not args.final:
        df = df[df["split"] != "test"]                      # the test rows are never loaded further
        print("Test period excluded (use --final once, at the very end).")
    splits = {s: df[df["split"] == s] for s in ("train", "validation", "test") if (df["split"] == s).any()}
    evalsplits = ["validation"] + (["test"] if args.final else [])
    print({k: len(v) for k, v in splits.items()})

    flares = None
    if Path(args.master).exists():
        m = pd.read_csv(args.master, parse_dates=["soft_start", "soft_peak", "soft_end"])
        flares = m[m["soft_start"].notna() & (m["pred_flux"] >= 1e-6)].sort_values("soft_start")

    rows, store, PRED = [], {}, {}
    for N in HORIZONS:
        lab = f"label_{N}"
        tr, va = splits["train"], splits["validation"]
        base = tr[lab].mean()
        persist_cut = 60.0
        recent = tr["min_since_last_flare"] <= persist_cut
        p_recent, p_other = tr.loc[recent, lab].mean(), tr.loc[~recent, lab].mean()

        def persistence(d):
            return np.where(d["min_since_last_flare"] <= persist_cut, p_recent, p_other)

        scored = {("baseline", "climatology"): lambda d, b=base: np.full(len(d), b),
                  ("baseline", "persistence"): persistence}
        info = {}
        for fs_name, cols in FEATURE_SETS.items():
            lr_m, lr_i = fit_logistic(tr[cols], tr[lab], va[cols], va[lab])
            gb_m, gb_i = fit_boosting(tr[cols], tr[lab], va[cols], va[lab], args.seed)
            for name, model, hp in (("logistic", lr_m, lr_i), ("boosting", gb_m, gb_i)):
                cal = platt(model.predict_proba(va[cols])[:, 1], va[lab].to_numpy())
                scored[(fs_name, name)] = (lambda d, mo=model, c=cols, ca=cal: ca(mo.predict_proba(d[c])[:, 1]))
                info[(fs_name, name)] = hp
                store[(N, fs_name, name)] = (model, cal, cols)

        for (fs_name, name), fn in scored.items():
            thr = best_threshold(va[lab].to_numpy(), fn(va))
            for split in evalsplits:
                d = splits[split]
                p = fn(d)
                y = d[lab].to_numpy()
                pred = p >= thr
                PRED[(N, fs_name, name, split)] = (pred, y, d.index)
                s = skill(*counts(y, pred))
                lo, hi = day_bootstrap_tss(d.index, y, pred, rng)
                ref = brier(y, np.full(len(y), base))
                row = {"horizon_min": N, "feature_set": fs_name, "model": name, "split": split,
                       "threshold": round(thr, 4), "samples": len(d), "positives": int(y.sum()),
                       **{k: round(v, 3) for k, v in s.items()},
                       "TSS_low95": round(lo, 3), "TSS_high95": round(hi, 3),
                       "brier": round(brier(y, p), 4),
                       "brier_skill_vs_climatology": round(1 - brier(y, p) / ref, 3) if ref else np.nan,
                       "AUC": round(roc_auc_score(y, p), 3) if 0 < y.sum() < len(y) and np.ptp(p) > 0 else np.nan,
                       "avg_precision": round(average_precision_score(y, p), 3) if y.sum() else np.nan,
                       "settings": str(info.get((fs_name, name), ""))}
                rows.append(row)
    res = pd.DataFrame(rows)
    REPORTS.mkdir(exist_ok=True)
    res.to_csv(REPORTS / "phase5_results.csv", index=False)

    show = ["feature_set", "model", "threshold", "TPR", "FPR", "precision", "TSS", "TSS_low95", "TSS_high95",
            "HSS", "brier_skill_vs_climatology", "AUC"]
    for split in evalsplits:
        for N in HORIZONS:
            t = res[(res["horizon_min"] == N) & (res["split"] == split)]
            pos = int(t["positives"].iloc[0])
            note = " (settings and threshold were chosen on these days, so this is optimistic)" if split == "validation" else ""
            print(f"\n=== {split.upper()}: flare starting within {N} min; {int(t['samples'].iloc[0])} samples, "
                  f"{pos} positive{note} ===")
            print(t[show].to_string(index=False))

    # ------------------------------------ does hard X-ray information help?
    print("\nBENEFIT OF HARD X-RAYS: TSS of combined boosting minus TSS of soft-only boosting "
          "(95% interval from resampling whole days; an interval containing 0 means no clear difference)")
    ben = []
    for split in evalsplits:
        for N in HORIZONS:
            pa, y, idx = PRED[(N, "combined", "boosting", split)]
            pb = PRED[(N, "soft_only", "boosting", split)][0]
            dpt, lo, hi = paired_bootstrap_diff(idx, y, pa, pb, rng)
            ben.append({"split": split, "horizon_min": N, "TSS_difference": round(dpt, 3),
                        "low95": round(lo, 3), "high95": round(hi, 3)})
    ben = pd.DataFrame(ben)
    ben.to_csv(REPORTS / "phase5_hard_benefit.csv", index=False)
    print(ben.to_string(index=False))

    # ------------------------------------ importance, plots, lead time, models
    FIG.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    key = (HEADLINE, "combined", "boosting")
    model, cal, cols = store[key]
    va = splits["validation"]
    pi = permutation_importance(model, va[cols], va[f"label_{HEADLINE}"], scoring="average_precision",
                                n_repeats=5, random_state=args.seed)
    imp = pd.DataFrame({"feature": cols, "importance": pi.importances_mean,
                        "std": pi.importances_std}).sort_values("importance", ascending=False)
    imp.to_csv(REPORTS / "phase5_feature_importance.csv", index=False)
    print(f"\nFEATURE IMPORTANCE (permutation, validation, combined boosting, N = {HEADLINE}; "
          "drop in average precision when the feature is shuffled)")
    print(imp.head(10).round(4).to_string(index=False))

    plot_split = evalsplits[-1]
    d = splits[plot_split]
    lab = f"label_{HEADLINE}"
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    edges = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    for fs_name, style in (("soft_only", "--"), ("combined", "-")):
        mo, ca, cl = store[(HEADLINE, fs_name, "boosting")]
        p = ca(mo.predict_proba(d[cl])[:, 1])
        b = pd.cut(p, edges, include_lowest=True)
        g = pd.DataFrame({"p": p, "y": d[lab].to_numpy(), "b": b}).groupby("b", observed=True).agg(
            p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        ax[0].plot(g["p"], g["y"], "o" + style, label=f"{fs_name} boosting")
        pr, rc, _ = precision_recall_curve(d[lab], p)
        ax[1].plot(rc, pr, label=f"{fs_name} boosting")
    ax[0].plot([0, 1], [0, 1], "k:", lw=1)
    ax[0].set(xlabel="forecast probability", ylabel="observed frequency",
              title=f"Reliability, {plot_split} (N = {HEADLINE} min)")
    ax[1].axhline(d[lab].mean(), color="k", ls=":", lw=1, label="base rate")
    ax[1].set(xlabel="recall", ylabel="precision", title="Precision-recall")
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"phase5_reliability_pr_N{HEADLINE}.png", dpi=90)
    plt.close(fig)

    if flares is not None:
        lo, hi = d.index.min(), d.index.max()
        fl = flares[(flares["soft_start"] > lo) & (flares["soft_start"] < hi)]
        fig, ax = plt.subplots(figsize=(7, 4))
        for fs_name in ("soft_only", "combined"):
            mo, ca, cl = store[(HEADLINE, fs_name, "boosting")]
            p = ca(mo.predict_proba(d[cl])[:, 1])
            thr = float(res[(res["horizon_min"] == HEADLINE) & (res["feature_set"] == fs_name) &
                            (res["model"] == "boosting") & (res["split"] == "validation")]["threshold"].iloc[0])
            lt = lead_times(d.index, p, thr, fl["soft_start"], fl["soft_peak"], HEADLINE)
            got = lt["lead_to_start_min"].dropna()
            print(f"\nLEAD TIME, {fs_name} boosting, {plot_split}: {len(got)} of {len(fl)} flares warned; "
                  + (f"before the start: median {got.median():.0f} min (middle half {got.quantile(.25):.0f} to "
                     f"{got.quantile(.75):.0f}); before the peak: median {lt['lead_to_peak_min'].median():.0f} min"
                     if len(got) else "no warnings"))
            ax.hist(got, bins=range(0, 190, 10), alpha=0.5, label=f"{fs_name} ({len(got)}/{len(fl)} warned)")
        ax.set(xlabel="minutes of warning before the flare start", ylabel="flares",
               title=f"Lead time, {plot_split} (N = {HEADLINE} min)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / f"phase5_lead_time_N{HEADLINE}.png", dpi=90)
        plt.close(fig)

    # ------------------------------------ operating points: choose the false-alarm rate you can accept
    print(f"\nOPERATING POINTS (N = {HEADLINE} min): threshold set on validation so that the false alarm rate there is about "
          "5%, 10%, 20% or 30%; then applied to each evaluation split")
    op_rows = []
    for fs_name in ("soft_only", "combined"):
        mo, ca, cl = store[(HEADLINE, fs_name, "boosting")]
        pv = ca(mo.predict_proba(splits["validation"][cl])[:, 1])
        yv = splits["validation"][f"label_{HEADLINE}"].to_numpy()
        for target in (0.05, 0.10, 0.20, 0.30):
            thr = float(np.quantile(pv[yv == 0], 1 - target))
            for split in evalsplits:
                dd = splits[split]
                p = ca(mo.predict_proba(dd[cl])[:, 1])
                y = dd[f"label_{HEADLINE}"].to_numpy()
                sk = skill(*counts(y, p >= thr))
                row = {"feature_set": fs_name, "target_FPR": target, "split": split, "threshold": round(thr, 4),
                       "TPR": round(sk["TPR"], 3), "FPR": round(sk["FPR"], 3), "precision": round(sk["precision"], 3),
                       "share_of_time_in_alert": round(float((p >= thr).mean()), 3)}
                if flares is not None:
                    fl2 = flares[(flares["soft_start"] > dd.index.min()) & (flares["soft_start"] < dd.index.max())]
                    lt = lead_times(dd.index, p, thr, fl2["soft_start"], fl2["soft_peak"], HEADLINE)
                    got = lt["lead_to_start_min"].dropna()
                    row.update({"flares": len(fl2), "warned": len(got),
                                "median_lead_min": round(float(got.median()), 0) if len(got) else np.nan})
                op_rows.append(row)
    ops = pd.DataFrame(op_rows)
    ops.to_csv(REPORTS / "phase5_operating_points.csv", index=False)
    print(ops.to_string(index=False))

    # ------------------------------------ export the headline forecasts (used by the replay page)
    import json
    pred_rows, thr_info = [], {}
    for fs_name in ("soft_only", "combined"):
        mo, ca, cl = store[(HEADLINE, fs_name, "boosting")]
        pv = ca(mo.predict_proba(splits["validation"][cl])[:, 1])
        yv = splits["validation"][f"label_{HEADLINE}"].to_numpy()
        tss_thr = float(res[(res["horizon_min"] == HEADLINE) & (res["feature_set"] == fs_name) &
                            (res["model"] == "boosting") & (res["split"] == "validation")]["threshold"].iloc[0])
        thr_info[fs_name] = {"tss_optimal": tss_thr,
                             "fpr_10pct": float(np.quantile(pv[yv == 0], 0.90)),
                             "fpr_30pct": float(np.quantile(pv[yv == 0], 0.70))}
    for split in evalsplits:
        dd = splits[split]
        frame = pd.DataFrame({"time": dd.index, "split": split, f"label_{HEADLINE}": dd[f"label_{HEADLINE}"].to_numpy()})
        for fs_name in ("soft_only", "combined"):
            mo, ca, cl = store[(HEADLINE, fs_name, "boosting")]
            frame[f"p_{fs_name}"] = np.round(ca(mo.predict_proba(dd[cl])[:, 1]), 4)
        pred_rows.append(frame)
    pd.concat(pred_rows).to_csv(REPORTS / "phase5_predictions.csv", index=False)
    with open(REPORTS / "phase5_thresholds.json", "w") as fh:
        json.dump({"horizon_min": HEADLINE, "thresholds": thr_info}, fh, indent=2)

    joblib.dump({"model": model, "calibration_points": "Platt scaling fitted on validation", "features": cols},
                MODELS / f"boosting_combined_N{HEADLINE}.joblib")
    card = ["# Model card: flare start forecast", "",
            f"- Question: probability that a flare of estimated class C1 or above starts within the next {HEADLINE} minutes "
            "(models also trained for 15 and 60 minutes).",
            "- Data: SoLEXS and HEL1OS (Aditya-L1) features every 5 minutes, labels from the master flare catalogue.",
            "- Split: chronological, training 1 May - 5 June 2026, validation 6 - 19 June, test 20 - 30 June; "
            "samples within 60 minutes of a boundary dropped; samples during a flare in progress excluded.",
            f"- Features ({len(cols)}): " + ", ".join(cols),
            "- Model: gradient boosting (scikit-learn HistGradientBoosting), settings chosen by log-loss on validation, "
            "probabilities calibrated with Platt scaling on validation, alert threshold chosen to maximise TSS on validation.",
            f"- Seed: {args.seed}.",
            "- Limits: few M and X flares; one three-month period; flare starts defined by our own detector; the test period "
            "had a higher flare rate than the training period (seen when the table was first summarised, before any model "
            "was fitted), so probabilities may be too low there.",
            "- Not intended for operational use."]
    (MODELS / "model_card.md").write_text("\n".join(card) + "\n", encoding="utf-8")
    print("\nSaved: reports/phase5_results.csv, phase5_feature_importance.csv, figures, models/ and the model card")


if __name__ == "__main__":
    main()