# Forecasting table: schema

File: data/features/forecast_features.csv; one row every 5 minutes, built by phase5_features.py.
All features use only data up to the row's time. Labels: 1 if a flare of estimated class C1 or above starts within the next N minutes (label_15, label_30, label_60).

| Column | Meaning |
| --- | --- |
| s_now | SoLEXS excess over background, mean of the last minute (counts/s) |
| s_max_10 | highest 10-s excess in the last 10 minutes |
| s_max_30 | highest excess in the last 30 minutes |
| s_max_60 | highest excess in the last 60 minutes |
| s_mean_10 | mean excess over the last 10 minutes |
| s_mean_60 | mean excess over the last 60 minutes |
| s_std_10 | standard deviation of the excess over the last 10 minutes |
| s_slope_5 | change in mean excess between the last 5 min and the 5 min before, per minute (rise rate) |
| s_slope_15 | same over 15-minute blocks |
| s_accel | s_slope_5 minus its value 5 minutes earlier (is the rise speeding up?) |
| s_z_now | excess in noise units (z), mean of the last minute |
| s_z_max_30 | highest z in the last 30 minutes |
| s_bg | SoLEXS background level (counts/s): quiet or active state |
| h_now | HEL1OS CdTe 5-20 keV excess, mean of the last 3 minutes (counts/s) |
| h_max_10 | highest 1-minute excess in the last 10 minutes |
| h_mean_10 | mean excess over the last 10 minutes |
| h_bins_z3_30 | number of 1-minute bins with z above 3 in the last 30 minutes (burst activity) |
| g_mean_10 | HEL1OS CdTe 20-40 keV mean rate over the last 10 minutes (counts/s) |
| g_max_10 | highest 1-minute rate in 20-40 keV over the last 10 minutes |
| g_nonzero_10 | number of 1-minute bins with any 20-40 keV counts in the last 10 minutes |
| hardness | h_mean_10 divided by max(s_mean_10, 1): how hard the emission is |
| min_since_last_flare | minutes since the last master-catalogue flare ended (any class) |
| last_flare_log10_flux | log10 of the estimated flux of the last flare (missing flares: -9) |
| n_flares_6h | number of C1+ flares that started in the last 6 hours |
| soft_valid_60 | share of valid SoLEXS data in the last 60 minutes |
| hard_valid_60 | share of valid HEL1OS data in the last 60 minutes |
| split | train, validation or test (time based) |
| label_15, label_30, label_60 | flare start within the next 15, 30, 60 minutes |
| soft_ok, hard_ok, use_common | enough SoLEXS / HEL1OS data; use_common = both (for fair model comparison) |
