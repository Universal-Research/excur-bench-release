# CALIBRATION CARD v0.2 — real-like stratum

**Generated:** 2026-12-06T19:02:03.936819+00:00  
**Real CSV:** `restricted real anchor (not redistributed)`  
**SHA-256:** `not published`  
**Corpus:** `corpus_v0.1`  
**Real-like series:** 100 (1,584,557 readings)

## 1. Marginal distribution

| Comparison | KS statistic | Wasserstein (C) | Verdict |
|---|---:|---:|---|
| Full series | 0.1153 | 0.4811 | FAIL |
| Stable segment | 0.1996 | 0.5570 | FAIL |

| Quantile | Real (C) | Synthetic (C) | Delta |
|---:|---:|---:|---:|
| q001 | -20.30 | -20.50 | -0.20 |
| q010 | -20.10 | -19.80 | +0.30 |
| q050 | -19.80 | -19.10 | +0.70 |
| q100 | -19.30 | -18.70 | +0.60 |
| q250 | -17.90 | -17.90 | +0.00 |
| q500 | -16.00 | -16.50 | -0.50 |
| q750 | -13.00 | -12.70 | +0.30 |
| q900 | -10.60 | -10.00 | +0.60 |
| q950 | -7.60 | -6.90 | +0.70 |
| q990 | -3.20 | -1.80 | +1.40 |
| q999 | 1.60 | 12.70 | +11.10 |

## 2. Autocorrelation on the stable segment

| Lag (readings) | Lag (min) | Real | Synthetic mean | 5th | 95th | Delta |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 0.9070 | 0.8810 | 0.8545 | 0.9022 | -0.0260 |
| 2 | 20 | 0.7217 | 0.7105 | 0.6605 | 0.7527 | -0.0113 |
| 3 | 30 | 0.4762 | 0.5261 | 0.4536 | 0.5880 | +0.0498 |
| 4 | 40 | 0.2469 | 0.3664 | 0.2784 | 0.4495 | +0.1195 |
| 6 | 60 | 0.0131 | 0.2142 | 0.1213 | 0.3105 | +0.2010 |
| 12 | 120 | 0.3433 | 0.2479 | 0.1247 | 0.3442 | -0.0954 |
| 36 | 360 | 0.0844 | 0.2258 | 0.0889 | 0.3761 | +0.1414 |
| 144 | 1440 | 0.1197 | 0.1722 | 0.0296 | 0.2944 | +0.0525 |

## 3. Runs and daily range

| Metric | Real | Synthetic mean | Synthetic 5th | Synthetic 95th |
|---|---:|---:|---:|---:|
| Outside-band runs / 30 d | 146.61 | 156.61 | 141.31 | 174.20 |
| Median outside run (readings) | 6.00 | 5.12 | 4.00 | 6.00 |
| Median within-day range (C) | 4.50 | 3.75 | 3.70 | 3.80 |
| 95th percentile within-day range (C) | 7.75 | 6.56 | 5.03 | 8.20 |

Outside-band run survival (`P(run >= k)`):

| k readings | Real | Synthetic mean | Synthetic 5th | Synthetic 95th |
|---:|---:|---:|---:|---:|
| 6 | 0.6262 | 0.4614 | 0.3734 | 0.5363 |
| 36 | 0.0092 | 0.0306 | 0.0144 | 0.0482 |
| 144 | 0.0037 | 0.0064 | 0.0033 | 0.0100 |

## 4. Warm tail and pull-down

| Metric | Real | Synthetic mean | Synthetic 5th | Synthetic 95th |
|---|---:|---:|---:|---:|
| Tail duration (days) | 60.05 | 60.09 | 53.69 | 66.08 |
| Tail start (C) | -17.90 | -17.97 | -19.30 | -16.50 |
| Tail end (C) | -3.10 | -1.09 | -2.60 | 0.60 |
| Tail SD (C) | 3.27 | 3.75 | 3.40 | 4.12 |
| Tail slope (C/day) | 0.16 | 0.20 | 0.17 | 0.23 |

Pull-down duration: real 15.5 h; synthetic mean 23.3 h (5th 15.8, 95th 30.8).

## 5. Checks

| Check | Real | Synthetic | Distance | Pass | Note |
|---|---:|---:|---:|:---:|---|
| KS statistic, full series | — | 0.1153 | +0.1153 | NO | Two-sample KS; with 6M synthetic readings the p-value is not informative, so only the distance is used. |
| Wasserstein distance, full series (C) | — | 0.4811 | +0.4811 | yes | Target <= 0.5 C. |
| KS statistic, stable segment | — | 0.1996 | +0.1996 | NO | Stable segment uses the same rule for real and synthetic: first to last reading <= -18 C. |
| Wasserstein distance, stable segment (C) | — | 0.5570 | +0.5570 | NO | Target <= 0.5 C. |
| Stable mean (C) | -17.9101 | -17.9584 | -0.0483 | yes | Target +/-0.25 C. |
| Stable SD (C) | 1.5908 | 0.9213 | -0.4208 | NO | Target ratio (synthetic / real) 0.80-1.25; distance is the ratio minus 1. |
| Stable ACF, lag 1 readings (10 min) | 0.9070 | 0.8810 | -0.0260 | yes | Target +/-0.10. A failure is reported as a texture mismatch, not tuned away. |
| Stable ACF, lag 2 readings (20 min) | 0.7217 | 0.7105 | -0.0113 | yes | Target +/-0.20. A failure is reported as a texture mismatch, not tuned away. |
| Stable ACF, lag 3 readings (30 min) | 0.4762 | 0.5261 | +0.0498 | yes | Target +/-0.20. A failure is reported as a texture mismatch, not tuned away. |
| Stable ACF, lag 4 readings (40 min) | 0.2469 | 0.3664 | +0.1195 | yes | Target +/-0.20. A failure is reported as a texture mismatch, not tuned away. |
| Stable ACF, lag 6 readings (60 min) | 0.0131 | 0.2142 | +0.2010 | NO | Target +/-0.20. A failure is reported as a texture mismatch, not tuned away. |
| Stable ACF, lag 12 readings (120 min) | 0.3433 | 0.2479 | -0.0954 | yes | Target +/-0.15. A failure is reported as a texture mismatch, not tuned away. |
| Stable ACF, lag 36 readings (360 min) | 0.0844 | 0.2258 | +0.1414 | yes | Target +/-0.20. A failure is reported as a texture mismatch, not tuned away. |
| Stable ACF, lag 144 readings (1440 min) | 0.1197 | 0.1722 | +0.0525 | yes | Target +/-0.20. A failure is reported as a texture mismatch, not tuned away. |
| Outside-band runs per 30 days | 146.6100 | 156.6139 | +10.0039 | yes | Target +/-20%. |
| Median outside-band run (readings) | 6.0000 | 5.1150 | -0.8850 | yes | Target +/-3 readings. |
| Median within-day range (C) | 4.5000 | 3.7505 | -0.7495 | yes | Target +/-1.0 C. |
| Warm-tail duration (days) | 60.0486 | 60.0867 | +0.0381 | yes | Target +/-20%. |
| Warm-tail final reading (C) | -3.1000 | -1.0950 | +2.0050 | yes | Target +/-3.0 C. |
| Pull-down duration (h) | 15.5000 | 23.2717 | +0.5014 | yes | Target within a factor of 2; distance is the ratio minus 1. Real pull-down is short, so this is a loose check. |

**Checks passed:** 15 / 20

**Reading the card.** A failed check is a finding. The real-like stratum is a calibration analogue, not a reconstruction of the real shipment. The synthetic corpus is a controlled test space, not a prevalence estimate. Distances compare pooled readings; because the corpus is stratified, pooled synthetic readings are not a field sample.
