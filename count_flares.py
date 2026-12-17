import pandas as pd

d = pd.read_csv(
    "data/raw/goes/sci_xrsf-l2-flrpt_geo_y2026_v1-0-1.csv",
    parse_dates=["time", "start_time", "end_time"],
)
d["cls"] = d["flare_class"].str[0]
d["month"] = d["time"].dt.to_period("M")

print(pd.crosstab(d["month"], d["cls"]))

start, end = "2026-07-01", "2026-09-01"   # change to test other periods
sub = d[(d["time"] >= start) & (d["time"] < end)]
print("\nTotals in period:\n", sub["cls"].value_counts())
print("\nM/X flares by day:\n", sub[sub["cls"].isin(["M", "X"])]
      .groupby(sub["time"].dt.date).size())