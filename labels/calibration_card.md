# CALIBRATION CARD v0.1

**Real profile:** `restricted real anchor (not redistributed)`  
**SHA-256:** `not published`  
**Real-like series:** 100

| Check | Real | Synthetic | Distance | Pass | Note |
|---|---:|---:|---:|:---:|---|
| mean_c | -15.1249 | -14.9989 | +0.1261 | yes | Report only; corpus is stratified, so exact match is not required. |
| sd_c | 3.7529 | 4.1069 | +0.3540 | yes | Report only; tolerance is a sanity band. |
| pct_in_user_band | 23.0938 | 23.9596 | +0.8658 | yes | Target +/-5 percentage points. |
| pct_above_user_band | 75.8937 | 75.5506 | -0.3432 | yes | Target +/-5 percentage points. |
| pct_below_user_band | 1.0125 | 0.4899 | -0.5226 | yes | Target +/-5 percentage points. |
| outside_band_runs_per_30d | 146.6192 | 156.6139 | +9.9947 | yes | Target +/-20%. |
| acf_stable_lag_1 | 0.9070 | 0.8810 | -0.0260 | yes | AR(2)+cycle approximation; failures are reported, not hidden. |
| acf_stable_lag_6 | 0.0131 | 0.2142 | +0.2010 | NO | AR(2)+cycle approximation; failures are reported, not hidden. |
| acf_stable_lag_36 | 0.0844 | 0.2258 | +0.1414 | NO | AR(2)+cycle approximation; failures are reported, not hidden. |
| acf_stable_lag_144 | 0.1197 | 0.1722 | +0.0525 | NO | AR(2)+cycle approximation; failures are reported, not hidden. |
| quantisation_step_c | 0.1000 | 0.1000 | +0.0000 | yes | Exact 0.1 C grid by construction. |

**Checks passed:** 8 / 11

**Reading the card.** A failed check is a finding. The real-like stratum is a calibration analogue, not a reconstruction of the real shipment. The synthetic corpus is a controlled test space, not a prevalence estimate.