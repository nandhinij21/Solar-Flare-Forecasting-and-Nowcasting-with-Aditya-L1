# Solar flare nowcasting and forecasting with Aditya-L1 SoLEXS and HEL1OS

NPTEL internship project (exercise T15), supervised by a professor at IIT (ISM) Dhanbad.
Goal: detect solar flares in soft X-rays (SoLEXS) and hard X-rays (HEL1OS), merge the
detections into one catalogue, and forecast flares a short time ahead, using GOES-19 as
the reference.

**Status:** Phase 1 (data access) and Phase 2 (flare light curves) done. Phases 3-7
(nowcasting, master catalogue, forecasting, evaluation, interface) in progress.

## 1. Setup

Python 3.10 or newer is recommended.

```
python -m venv .venv
# Windows:   .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

If Windows blocks the `netCDF4` library (an "Application Control policy" error), install
`h5netcdf` and `h5py`; `src/loaders.py` falls back to them automatically.

## 2. Data

Data are **not** stored in this repository. Download them yourself:

| Data | Where | What to take |
| --- | --- | --- |
| SoLEXS Level-1 | ISRO ISSDC, `data.issdc.gov.in/al1/data/solexs/level1/YYYY/MM/N00_0000/` | one zip per day, `AL1_SLX_L1_YYYYMMDD_v1.0.zip` |
| HEL1OS Level-1 | ISRO ISSDC, HEL1OS folder of the same portal | all zips per day, `HLS_YYYYMMDD_HHMMSS_..._V111.zip` (about 12 h chunks) |
| GOES-19 XRS Level-2 | NOAA NCEI, `ncei.noaa.gov/products/goes-r-extreme-ultraviolet-xray-irradiance` | daily `xrsf-l2-flx1s_g19` files, and the long `xrsf-l2-flsum_g19_s20240920_e20261210` flare summary |

Place them like this (flat folders, one per source):

```
data/raw/solexs/   AL1_SLX_L1_20260501_v1.0.zip ...
data/raw/hel1os/   HLS_20260501_000009_43176sec_lev1_V111.zip ...
data/raw/goes/flux/    sci_xrsf-l2-flx1s_g19_d20260501_v2-2-2.nc ...
data/raw/goes/flares/  sci_xrsf-l2-flsum_g19_s20240920_e20261210_v2-2-2.nc
                       sci_xrsf-l2-flrpt_geo_y2026_v1-0-1.csv   (cross-check only)
```

**Terms of use:** the Aditya-L1 data are free for non-profit scientific use. ISRO retains
ownership, and prior permission is needed for other uses (including commercial). Check the
portal terms. Please acknowledge ISRO/ISSDC and the SoLEXS and HEL1OS teams, using the
acknowledgement text given on the portal, and NOAA NCEI for GOES.

## 3. Configuration

`config.yaml` holds the study period, the chronological split, days to drop, the HEL1OS
columns used as features, and the random seed (42). Change settings there, not in code.

| Item | Value |
| --- | --- |
| Study period | 2026-05-01 to 2026-06-30 |
| Train / validation / test | to 2026-06-05 / 2026-06-06 to 06-19 / 2026-06-20 to 06-30 |
| Dropped days | 2026-05-22 (no SoLEXS or HEL1OS), 2026-06-09 (no SoLEXS) |
| Partly covered | HEL1OS on 2026-06-25 (about 12 h) |

## 4. How to run, in order

```
python check_downloads.py            # which days are missing, per source
python extract_needed.py             # unzip only the files used (light curves, good times)
python check_loader.py 2026-05-01    # load one day, print coverage, save a plot
python make_data_catalogue.py        # data catalogue -> reports/data_catalogue.md
python step2_check.py                # timing and HEL1OS band visibility, gallery
python step2_check.py --train-only   # same, training days only (used to choose bands)
python step2_flare_analysis.py       # annotated gallery, Neupert test, SoLEXS vs GOES
```

## 5. Layout

```
src/loaders.py        reads SoLEXS, HEL1OS, GOES -> one UTC table, 1 row per second
config.yaml           settings
reports/              catalogue, tables and figures written by the scripts
docs/design_choices.md  study period, flare definition, forecast definition, split
data/                 raw and extracted data (git-ignored)
```

## 6. Method notes (so results can be reproduced and challenged)

- Every instrument is put on a 1-second UTC grid; timestamps are rounded to the nearest second.
- Seconds outside the instrument's good time intervals, and GOES seconds with any quality flag, are missing (NaN).
- Assumption: HEL1OS band tables start at the first photon, so a second inside the good time with no row counts as 0.
- HEL1OS feature columns were chosen using training days only.
- The split is chronological and fixed before any model results were seen.

## 7. Known limitations

- Only 23 M and X flares in the study period, clustered on few days, so skill for large flares is uncertain.
- SoLEXS SDD1 has no light curve in the files seen; only SDD2 is used.
- Some GOES flares have no end time in the official list.

## 8. Results

To be filled in as the phases are completed (catalogues, detection accuracy, model comparison, skill scores).