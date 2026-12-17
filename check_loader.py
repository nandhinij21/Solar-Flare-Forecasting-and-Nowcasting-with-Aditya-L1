"""Sanity check for the loader: prints coverage and saves a 4-panel plot.

Run from the project root:
    python check_loader.py 2026-05-01
(with no date it uses the first study day from config.yaml)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # draw to a file, no window needed
import matplotlib.pyplot as plt

from src.loaders import coverage, load_day, load_goes_flares, study_days

day = sys.argv[1] if len(sys.argv) > 1 else str(study_days()[0])
df = load_day(day)

print(f"Loaded {day}: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"Time axis: {df.index[0]}  ->  {df.index[-1]}  (UTC)\n")
print("Percent of seconds with valid data:")
print(coverage(df).to_string())

# Flares from the official list that peak on this day
flares = load_goes_flares()
today = flares[flares["peak"].dt.strftime("%Y-%m-%d") == day]
print(f"\nGOES-19 flares peaking on {day}: {len(today)}")
if len(today):
    print(today[["start", "peak", "end", "flare_class"]].to_string(index=False))

panels = [
    ("solexs_sdd2", "SoLEXS SDD2 (counts/s)", False),
    ("cdte1_5_20keV", "HEL1OS CdTe1 5-20 keV (counts/s)", False),
    ("czt1_20_40keV", "HEL1OS CZT1 20-40 keV (counts/s)", False),
    ("goes_xrsb", "GOES-19 XRS-B (W/m2)", True),
]
fig, axes = plt.subplots(len(panels), 1, figsize=(11, 9), sharex=True)
for ax, (col, label, log) in zip(axes, panels):
    ax.plot(df.index, df[col], lw=0.5)
    ax.set_ylabel(label, fontsize=8)
    if log and df[col].notna().any():
        ax.set_yscale("log")
    for t in today["peak"]:
        ax.axvline(t, color="red", alpha=0.25, lw=0.8)
axes[0].set_title(f"{day} (UTC); red lines = GOES flare peaks")
fig.tight_layout()

out = Path("reports/figures")
out.mkdir(parents=True, exist_ok=True)
path = out / f"loader_check_{day}.png"
fig.savefig(path, dpi=100)
print(f"\nSaved plot: {path}")