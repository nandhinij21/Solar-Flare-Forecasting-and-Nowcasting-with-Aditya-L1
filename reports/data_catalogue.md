# Data catalogue

Study period: 2026-05-01 to 2026-06-30 (59 days analysed; days dropped in config.yaml are excluded).
Units: SoLEXS and HEL1OS in counts per second; GOES in W/m2. All series on a 1-second UTC grid (see `src/loaders.py`).

## 1. Instruments and products

| Instrument | Level / format | Energy range | Resolution | Detectors | Time stamps |
|---|---|---|---|---|---|
| SoLEXS (soft X-ray), Aditya-L1 | Level-1 (FITS) | about 2-22 keV, one broad band (per instrument paper) | 1 s light curve | SDD2 (SDD1 has no light curve in the files seen) | Unix seconds |
| HEL1OS (hard X-ray), Aditya-L1 | Level-1 (FITS), ~12 h chunks | CdTe: 5-20, 20-30, 30-40, 40-60 keV (+1.8-90 broad). CZT: 20-40, 40-60, 60-80, 80-150 keV (+18-160 broad) | 1 s light curve (photon events exist, not used) | CdTe1, CdTe2, CZT1, CZT2 | MJD (fractional-second offsets differ per band) |
| GOES-19 XRS (reference) | Level-2 science quality (NetCDF) | XRS-B 0.1-0.8 nm (about 1.5-12.4 keV); XRS-A 0.05-0.4 nm (about 3.1-24.8 keV) | 1 s flux + official flare list | XRS-A, XRS-B | UTC datetimes with sub-second drift |

## 2. Coverage, background and noise per column

- coverage_pct: average share of seconds with a usable value over the analysed days.
- background: quiet level (20th percentile of 1-minute means); the 5-95% range is across days.
- noise: second-to-second scatter (robust). zero_pct: share of seconds with exactly 0 counts.

| column | days_with_data | coverage_pct | background_median | background_5pct | background_95pct | noise_median | zero_pct_median |
|---|---|---|---|---|---|---|---|
| solexs_sdd2 | 59/59 | 93.63 | 6.77 | 2.78 | 21.1 | 3.68 | 0.0603 |
| goes_xrsb | 59/59 | 99.68 | 7.38e-07 | 3.96e-07 | 1.52e-06 | 7.15e-09 | 0 |
| goes_xrsa | 59/59 | 99.6 | 1.92e-08 | 1.11e-08 | 6.41e-08 | 7.93e-09 | 0 |
| cdte1_5_20keV | 59/59 | 98.97 | 0.0167 | 0 | 0.035 | 0.264 | 94.8 |
| cdte2_5_20keV | 59/59 | 98.97 | 0.0833 | 0.0667 | 0.135 | 0.414 | 90.5 |
| cdte1_20_30keV | 59/59 | 98.97 | 0 | 0 | 0 | 0.113 | 98.6 |
| cdte2_20_30keV | 59/59 | 98.97 | 0.0167 | 0.0167 | 0.0167 | 0.156 | 97.3 |
| cdte1_30_40keV | 59/59 | 98.97 | 0 | 0 | 0 | 0.117 | 98.6 |
| cdte2_30_40keV | 59/59 | 98.97 | 0 | 0 | 0 | 0.143 | 97.8 |
| cdte1_40_60keV | 59/59 | 98.97 | 0.0333 | 0.0333 | 0.05 | 0.247 | 94.7 |
| czt1_20_40keV | 59/59 | 98.97 | 11.1 | 10.4 | 11.7 | 3.4 | 83.4 |
| czt2_20_40keV | 59/59 | 98.97 | 10.2 | 9.45 | 10.7 | 3.26 | 83.5 |

## 3. Quality issues found

- SoLEXS: partly covered (<90%) on 2026-05-08, 2026-05-17, 2026-05-28, 2026-05-31, 2026-06-12, 2026-06-17. SDD1 holds no light curve in the files seen, so only SDD2 is used.
- HEL1OS (judged by CdTe1 5-20 keV): partly covered (<90%) on 2026-06-25. Files are ~12 h chunks with a gap of about 10 minutes between them on most days, treated as missing.
- GOES-19 XRS-B: partly covered (<90%) on 2026-05-06; about 0.32% of seconds are flagged (particle spikes, eclipse, invalid mode, missing) and set to missing.
- HEL1OS band tables start at the first photon, so seconds inside the good time interval with no row are treated as 0 counts (assumption, see loaders.py).
- Timestamps are rounded to the nearest whole second (at most 0.5 s error).
- SAA passages and Earth eclipses are not relevant for Aditya-L1 at L1, as far as I know; GOES-19 (geostationary) is affected by eclipses and particle events, handled through its quality flags.
