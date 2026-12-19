# EXCUR-Bench ablations v0.1

**Generated:** 2026-12-19 02:19 UTC  
**Corpus:** `corpus_v0.1` (synthetic only)  
**Status:** internal appendix analysis; not a field evaluation.

All conditions are controlled transformations of the generated corpus.
T1 event matching uses temporal IoU throughout; under uniform
downsampling the row and temporal definitions coincide. T1 point scores
are mean per-series macro F1, not a pooled confusion matrix.

## Key observations

1. **Band choice changes the burden, not the ranking.** Across the four bands, threshold event F1 stays 0.895–0.905 and hysteresis 0.855–0.868; the false-alarm rate varies more (threshold 16.4–21.8 per 30 series-days; hysteresis 4.5–6.9). A shifted band can change the apparent event count without changing which method is better.
2. **Sampling cadence is part of the task definition.** Downsampling 10-min series to 20/30 min removes 11%/21% of true events (6,067/5,432 vs 6,843) and inflates threshold event F1 from 0.895 to 0.930/0.936 while false alarms fall from 23.2 to 11.8/9.4. The five-reading median filter collapses (0.756 → 0.438 → 0.269) because its window expands from 50 min to 150 min. Coarser data is not a neutral preprocessing step.
3. **Moderate missingness is not the dominant failure.** Random or block missingness up to 10% leaves threshold event F1 at 0.894–0.896 and hysteresis at 0.868–0.872; median5 declines modestly (0.756 → 0.718–0.751). The binding error remains false alarms, not missing readings. This is a null result and is reported as such.
4. **Custody boundaries remain hard at every tolerance.** Boundary F1 is 0.104–0.125 at 1 h, 0.142–0.166 at 2 h and 0.175–0.199 at 3 h. Even a three-hour tolerance leaves more than seven in ten boundaries unmatched. Cold-store-only series are near zero (0.007–0.008); sea-dominant and port-heavy profiles are 0.15–0.19. The gap is thermal invisibility, not tolerance choice.
5. **Selective prediction is stable across coverage targets.** At 70/80/90% targets, actual coverage is 68/78/89% and selective accuracy is 0.996/0.996/0.972; ECE stays 0.026–0.029. The evidence policy abstains on all 203 non-full-evidence events (186 device-only, 12 device-plus-custody, 5 device-plus-power) and answers only the 153 full-evidence events (0.915 accuracy). Door opening remains the weak class (9 test events, 0.556 forced accuracy).
6. **The fuzzy-plus-second linkage rule has a wide stable plateau.** Link F1 is 1.0 from 0.80 to 0.90 and falls to 0.667 at 0.92; false-link rate is zero throughout this range. The result is insensitive to the exact threshold inside the plateau, but not beyond it. Cost-weighted error is flat across false-link weights of 1–20 because this baseline makes no false links; the cost is driven by abstention on no-link and orphan cases.
7. **Setpoint and duration change the event burden, not the method ranking.** Across setpoints, threshold event F1 is 0.894–1.000 and hysteresis 0.746–0.952; the 1.000 is the small −25 °C stratum (11 events), and every other setpoint sits at 0.894–0.927. The −21 °C stratum dominates the pooled count. Duration quartiles are similar (threshold 0.899–0.908; hysteresis 0.860–0.876), with the longest quartile slightly lower for hysteresis.
8. **The closed-set T3 model is overconfident on unseen faults.** When a fault type is held out entirely, forced accuracy is 0 by construction, but mean confidence remains 0.73–0.98; the 80%-coverage selective policy still answers 99.6% of held-out defrost events and 100% of held-out door events, all incorrectly. Confidence thresholds do not solve open-set fault detection. T3 needs an explicit `unknown` class and open-set calibration in v0.2; until then, T3 is a closed-set classification task.

## A1 — T1 band sensitivity

| band_id | baseline | event_f1 | false_alarms_per_30d |
|---|---|---|---|
| BAND-CONTRACTUAL | threshold | 0.905 | 21.371 |
| BAND-SHIFT-HIGH | threshold | 0.895 | 16.384 |
| BAND-SHIFT-LOW | threshold | 0.902 | 20.903 |
| BAND-USER | threshold | 0.902 | 21.831 |
| BAND-CONTRACTUAL | hysteresis | 0.868 | 6.888 |
| BAND-SHIFT-HIGH | hysteresis | 0.855 | 4.510 |
| BAND-SHIFT-LOW | hysteresis | 0.862 | 6.640 |
| BAND-USER | hysteresis | 0.866 | 5.902 |
| BAND-CONTRACTUAL | runlength | 0.801 | 6.766 |
| BAND-SHIFT-HIGH | runlength | 0.802 | 7.037 |
| BAND-SHIFT-LOW | runlength | 0.789 | 7.197 |
| BAND-USER | runlength | 0.825 | 9.283 |
| BAND-CONTRACTUAL | median5 | 0.729 | 5.780 |
| BAND-SHIFT-HIGH | median5 | 0.692 | 4.146 |
| BAND-SHIFT-LOW | median5 | 0.715 | 5.378 |
| BAND-USER | median5 | 0.727 | 5.990 |

See `a1_band_sensitivity.csv` and `a1_band_spread.csv`.

## A2 — T1 sampling interval (63 clean Suite A test series)

| target_interval_min | baseline | event_f1 | false_alarms_per_30d | point_macro_f1_mean |
|---|---|---|---|---|
| 10 | hysteresis | 0.872 | 5.827 | 0.901 |
| 10 | median5 | 0.756 | 4.984 | 0.847 |
| 10 | threshold | 0.895 | 23.234 | 0.926 |
| 20 | hysteresis | 0.887 | 3.732 | 0.901 |
| 20 | median5 | 0.438 | 12.400 | 0.724 |
| 20 | threshold | 0.930 | 11.846 | 0.928 |
| 30 | hysteresis | 0.883 | 2.986 | 0.921 |
| 30 | median5 | 0.269 | 18.828 | 0.694 |
| 30 | threshold | 0.936 | 9.438 | 0.950 |

See `a2_interval_summary.csv`.

## A3 — T1 missingness (63 clean Suite A test series)

| missing_mode | missing_target | baseline | event_f1 | false_alarms_per_30d |
|---|---|---|---|---|
| block | 0.02 | hysteresis | 0.870 | 5.995 |
| block | 0.02 | median5 | 0.752 | 5.297 |
| block | 0.02 | threshold | 0.894 | 23.066 |
| block | 0.05 | hysteresis | 0.871 | 5.754 |
| block | 0.05 | median5 | 0.751 | 5.225 |
| block | 0.05 | threshold | 0.894 | 22.512 |
| block | 0.1 | hysteresis | 0.872 | 5.321 |
| block | 0.1 | median5 | 0.751 | 4.767 |
| block | 0.1 | threshold | 0.895 | 21.019 |
| none | 0.0 | hysteresis | 0.872 | 5.827 |
| none | 0.0 | median5 | 0.756 | 4.984 |
| none | 0.0 | threshold | 0.895 | 23.234 |
| random | 0.02 | hysteresis | 0.871 | 6.019 |
| random | 0.02 | median5 | 0.749 | 5.249 |
| random | 0.02 | threshold | 0.896 | 22.681 |
| random | 0.05 | hysteresis | 0.870 | 6.043 |
| random | 0.05 | median5 | 0.739 | 5.562 |
| random | 0.05 | threshold | 0.895 | 22.681 |
| random | 0.1 | hysteresis | 0.868 | 6.404 |
| random | 0.1 | median5 | 0.718 | 6.404 |
| random | 0.1 | threshold | 0.895 | 21.838 |

See `a3_missingness_summary.csv`.

## A4 — T2 boundary tolerance

| baseline | tolerance_min | boundary_f1 | boundary_recall_informative | boundary_recall_subtle |
|---|---|---|---|---|
| binseg_mean | 60 | 0.125 | 0.288 | 0.117 |
| binseg_mean | 120 | 0.166 | 0.390 | 0.152 |
| binseg_mean | 180 | 0.199 | 0.447 | 0.195 |
| binseg_rf | 60 | 0.104 | 0.201 | 0.090 |
| binseg_rf | 120 | 0.142 | 0.276 | 0.122 |
| binseg_rf | 180 | 0.175 | 0.324 | 0.160 |

See `a4_t2_tolerance.csv` and `a4_t2_by_custody.csv`.

## A5 — T3 selective coverage

| coverage_target | coverage | selective_accuracy | forced_macro_f1 | ece |
|---|---|---|---|---|
| 0.700 | 0.680 | 0.996 | 0.952 | 0.026 |
| 0.800 | 0.781 | 0.996 | 0.952 | 0.029 |
| 0.900 | 0.888 | 0.972 | 0.897 | 0.026 |

See `a5_t3_coverage.csv`, `a5_t3_by_class.csv`, `a5_t3_by_evidence.csv`.

## A6 — T4 threshold and cost sensitivity

| fuzzy_threshold | link_f1 | false_link_rate | orphan_recall |
|---|---|---|---|
| 0.800 | 1.000 | 0.000 | 1.000 |
| 0.820 | 1.000 | 0.000 | 1.000 |
| 0.840 | 1.000 | 0.000 | 1.000 |
| 0.860 | 1.000 | 0.000 | 1.000 |
| 0.880 | 1.000 | 0.000 | 1.000 |
| 0.900 | 1.000 | 0.000 | 1.000 |
| 0.920 | 0.667 | 0.000 | 1.000 |
| 0.940 | 0.667 | 0.000 | 1.000 |
| 0.960 | 0.667 | 0.000 | 1.000 |
| 0.980 | 0.667 | 0.000 | 1.000 |

See `a6_t4_threshold.csv`, `a6_t4_cost.csv`, `a6_t4_by_status.csv`.

## A7a — T1 by setpoint and duration (test split)

| setpoint_c | baseline | event_f1 | false_alarms_per_30d |
|---|---|---|---|
| -25.0 | hysteresis | 0.952 | 0.000 |
| -25.0 | median5 | 0.952 | 0.000 |
| -25.0 | threshold | 1.000 | 0.000 |
| -22.0 | hysteresis | 0.868 | 2.228 |
| -22.0 | median5 | 0.661 | 4.938 |
| -22.0 | threshold | 0.894 | 16.262 |
| -21.0 | hysteresis | 0.869 | 6.761 |
| -21.0 | median5 | 0.744 | 6.741 |
| -21.0 | threshold | 0.901 | 26.814 |
| -20.0 | hysteresis | 0.858 | 11.954 |
| -20.0 | median5 | 0.686 | 8.530 |
| -20.0 | threshold | 0.903 | 29.362 |
| -18.0 | hysteresis | 0.872 | 7.673 |
| -18.0 | median5 | 0.721 | 8.459 |
| -18.0 | threshold | 0.905 | 29.769 |
| -15.0 | hysteresis | 0.746 | 0.104 |
| -15.0 | median5 | 0.526 | 0.104 |
| -15.0 | threshold | 0.927 | 0.209 |

See `a7_t1_by_setpoint.csv`, `a7_t1_by_duration.csv`, `a7_t1_by_suite.csv`.

## A7b — T3 leave-one-fault-out

| held_out_fault | n_events | forced_accuracy | mean_confidence | selective_coverage | selective_accuracy |
|---|---|---|---|---|---|
| calibration_offset | 20 | 0.000 | 0.825 | 0.100 | 0.000 |
| defrost_cycle | 260 | 0.000 | 0.931 | 0.996 | 0.000 |
| door_opening | 9 | 0.000 | 0.979 | 1.000 | 0.000 |
| logger_removal | 9 | 0.000 | 0.800 | 0.111 | 0.000 |
| power_loss | 29 | 0.000 | 0.733 | 0.069 | 0.000 |
| seal_failure | 11 | 0.000 | 0.869 | 0.273 | 0.000 |
| sensor_drift | 18 | 0.000 | 0.937 | 0.556 | 0.000 |

See `a7_t3_leave_one_fault_out.csv` and `a4_t2_by_custody.csv`.
