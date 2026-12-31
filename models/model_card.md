# Model card: flare start forecast

- Question: probability that a flare of estimated class C1 or above starts within the next 30 minutes (models also trained for 15 and 60 minutes).
- Data: SoLEXS and HEL1OS (Aditya-L1) features every 5 minutes, labels from the master flare catalogue.
- Split: chronological, training 1 May - 5 June 2026, validation 6 - 19 June, test 20 - 30 June; samples within 60 minutes of a boundary dropped; samples during a flare in progress excluded.
- Features (24): s_now, s_max_10, s_max_30, s_max_60, s_mean_10, s_mean_60, s_std_10, s_slope_5, s_slope_15, s_accel, s_z_now, s_z_max_30, s_bg, min_since_last_flare, last_flare_log10_flux, n_flares_6h, h_now, h_max_10, h_mean_10, h_bins_z3_30, g_mean_10, g_max_10, g_nonzero_10, hardness
- Model: gradient boosting (scikit-learn HistGradientBoosting), settings chosen by log-loss on validation, probabilities calibrated with Platt scaling on validation, alert threshold chosen to maximise TSS on validation.
- Seed: 42.
- Limits: few M and X flares; one three-month period; flare starts defined by our own detector; the test period had a higher flare rate than the training period (seen when the table was first summarised, before any model was fitted), so probabilities may be too low there.
- Not intended for operational use.
