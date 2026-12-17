# Design choices (about half a page)

Items marked **TO DECIDE** are settled in the named phase and must be filled in before submission.

## Study period

1 May to 30 June 2026 (61 days; 59 remain after the two dropped days below, several of them only partly covered).
Both instruments have Level-1 data for almost every day, and the period contains quiet days and active days
(for example X-class flares on 3 June and 30 June, in the GOES-19 list). GOES-19 lists about 441 C-class, 22 M-class and
2 X-class flares in these two months; because of the small number of M and X flares the main target is
**C-class and above**, and M/X results are reported with wide uncertainty.

Days removed or limited (all confirmed missing on the portal, not download errors):
- 2026-05-22: no SoLEXS and no HEL1OS data (dropped; one M-class flare is lost).
- 2026-06-09: no SoLEXS data (dropped).
- SoLEXS partly covered (from `reports/daily_stats.csv`): 2026-05-17 (17%), 2026-06-17 (17%), 2026-05-08 (50%), 2026-05-28 (50%), 2026-05-31 (50%), 2026-06-12 (58%). Windows that fall in the missing hours are excluded.
- 2026-06-25: HEL1OS covers only about 12 hours; windows that need HEL1OS outside that are excluded.
- A gap of about 10 minutes between HEL1OS file chunks on most days is treated as missing.

## Flare definition and classes

**TO DECIDE in Phase 3.** Reference: the GOES convention (start = first of four consecutive minutes of rising flux with the
final value at least 1.4 times the first; end = flux has decayed halfway between peak and pre-flare background).
Class scheme: GOES A, B, C, M, X from the peak flux, with SoLEXS counts calibrated to GOES flux using the relation
from `step2_flare_analysis.py`.

## Forecast definition

**TO DECIDE in Phase 5.** A forecast is the probability that a flare of at least a chosen class starts within the next N minutes.
N and the class threshold will be fixed before training; alerts counted only if issued before the flare start.

## Chronological split

| Set | Dates | Purpose |
| --- | --- | --- |
| Training | 2026-05-01 to 2026-06-05 | fit models, choose features |
| Validation | 2026-06-06 to 2026-06-19 | tune thresholds and settings (about 1 M/X flare, so tune on C and above) |
| Test | 2026-06-20 to 2026-06-30 | judged once at the end |

Rules: no random splitting; windows that cross a boundary between sets are dropped; feature selection (HEL1OS columns)
uses training days only; the split dates are fixed in `config.yaml` before any model results are seen.