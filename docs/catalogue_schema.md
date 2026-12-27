# Master flare catalogue: schema

File: data/catalogues/master_flares.csv. One row per flare (a flare seen in several detections is still one row).
Times are UTC. Missing values are empty. Created by phase4_master.py.

| Column | Unit | Meaning |
| --- | --- | --- |
| flare_id | - | Unique number (F0001, F0002, ...) in time order |
| detected_by | - | both, soft_only, hard_only, or the same with _no_hard_data / _no_soft_data when the other instrument was not observing |
| soft_start, soft_peak, soft_end | UTC | Start, peak and end from the SoLEXS detector (empty for hard-only rows) |
| soft_peak_excess | counts/s | SoLEXS rise above background at the peak |
| soft_background | counts/s | SoLEXS background at the peak |
| class_est | - | GOES-style class estimated from soft_peak_excess with the calibration (e.g. C3.6) |
| pred_flux | W/m2 | Flux estimated from the calibration |
| goes_id, goes_class | - | Matched GOES-19 flare, if any (the match rule of phase 3) |
| hard_detected | bool | True if at least one HEL1OS detection belongs to the flare |
| hard_first_peak | UTC | Peak time of the earliest attached hard X-ray burst |
| hard_peak | UTC | Peak time of the strongest attached hard X-ray burst |
| hard_peak_excess | counts/s | HEL1OS (CdTe 1+2) rise above background at that peak |
| hard_background | counts/s | HEL1OS background at that peak |
| n_hard_bursts | - | Number of hard X-ray detections attached to the flare (multi-peak flares have more than 1) |
| rise_time_s | s | soft_peak minus soft_start |
| duration_s | s | soft_end minus soft_start |
| delay_s | s | soft_peak minus hard_peak; positive when the hard peak comes first |
| hard_to_soft_ratio | - | hard_peak_excess divided by soft_peak_excess (counts/s of two different instruments, so only compare like with like) |
| soft_data_ok, hard_data_ok | bool | Whether SoLEXS / HEL1OS had at least 80% valid data from 10 minutes before to 5 minutes after the event |
