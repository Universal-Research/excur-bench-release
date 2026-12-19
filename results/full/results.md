# EXCUR-Bench evaluation results v0.1.1

**Corpus:** `corpus_v0.1`  
**Series:** 1420  
**Readings:** 6263693  
**Tasks:** T1, T2, T3, T4

## T1 — band-relative excursion segmentation

| Band | Baseline | Point macro F1 | Outside F1 | Event F1 | False alarms / 30d |
|---|---|---:|---:|---:|---:|
| BAND-CONTRACTUAL | threshold | 0.960 | 0.985 | 0.905 | 21.37 |
| BAND-CONTRACTUAL | median5 | 0.926 | 0.973 | 0.729 | 5.78 |
| BAND-CONTRACTUAL | hysteresis | 0.938 | 0.978 | 0.868 | 6.89 |
| BAND-CONTRACTUAL | runlength | 0.933 | 0.975 | 0.801 | 6.77 |
| BAND-CONTRACTUAL | binseg | 0.690 | 0.884 | 0.007 | 1.92 |
| BAND-USER | threshold | 0.974 | 0.984 | 0.902 | 21.83 |
| BAND-USER | median5 | 0.955 | 0.973 | 0.727 | 5.99 |
| BAND-USER | hysteresis | 0.962 | 0.977 | 0.866 | 5.90 |
| BAND-USER | runlength | 0.961 | 0.975 | 0.825 | 9.28 |
| BAND-USER | binseg | 0.763 | 0.869 | 0.006 | 1.88 |
| BAND-SHIFT-LOW | threshold | 0.974 | 0.983 | 0.902 | 20.90 |
| BAND-SHIFT-LOW | median5 | 0.952 | 0.969 | 0.715 | 5.38 |
| BAND-SHIFT-LOW | hysteresis | 0.961 | 0.975 | 0.862 | 6.64 |
| BAND-SHIFT-LOW | runlength | 0.956 | 0.971 | 0.789 | 7.20 |
| BAND-SHIFT-LOW | binseg | 0.776 | 0.852 | 0.008 | 1.54 |
| BAND-SHIFT-HIGH | threshold | 0.979 | 0.989 | 0.895 | 16.38 |
| BAND-SHIFT-HIGH | median5 | 0.962 | 0.980 | 0.692 | 4.15 |
| BAND-SHIFT-HIGH | hysteresis | 0.969 | 0.984 | 0.855 | 4.51 |
| BAND-SHIFT-HIGH | runlength | 0.967 | 0.983 | 0.802 | 7.04 |
| BAND-SHIFT-HIGH | binseg | 0.844 | 0.921 | 0.008 | 1.29 |

## T2 — custody-phase segmentation

| Baseline | Point accuracy | Macro F1 | Boundary F1 | Recall, ≥1 °C transition | Recall, <1 °C transition |
|---|---:|---:|---:|---:|---:|
| majority | 0.140 | 0.035 | 0.000 | 0.000 | 0.000 |
| binseg_mean | 0.224 | 0.137 | 0.166 | 0.390 | 0.152 |
| binseg_rf | 0.543 | 0.358 | 0.142 | 0.276 | 0.122 |

## T3 — event classification with abstention

| Baseline | n events | Forced accuracy | Forced macro F1 | Coverage | Selective accuracy | ECE |
|---|---:|---:|---:|---:|---:|---:|
| majority | 356 | 0.730 | 0.121 | 1.000 | 0.730 | 0.270 |
| rf_evidence | 356 | 0.915 | 0.846 | 0.430 | 0.915 | 0.045 |
| rf_forced | 356 | 0.933 | 0.845 | 1.000 | 0.933 | 0.035 |
| rf_selective | 356 | 0.996 | 0.952 | 0.781 | 0.996 | 0.029 |
| rule | 356 | 0.258 | 0.144 | 1.000 | 0.258 | 0.742 |

## T4 — linkage / orphan stress test

| Baseline | Link precision | Link recall | Link F1 | False-link rate | Orphan recall | Cost |
|---|---:|---:|---:|---:|---:|---:|
| always_insufficient | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 40.0 |
| exact_bl | 0.600 | 0.500 | 0.545 | 0.143 | 0.000 | 155.0 |
| fuzzy_bl | 0.500 | 1.000 | 0.667 | 0.429 | 0.000 | 330.0 |
| fuzzy_plus_second | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 8.0 |
| rule_second_identifier | 1.000 | 0.500 | 0.667 | 0.000 | 1.000 | 23.0 |
| two_key | 1.000 | 0.500 | 0.667 | 0.000 | 0.000 | 65.0 |

## Reading the results

These are baseline results on a synthetic corpus. They are not estimates of field performance. The corpus is stratified, so class counts reflect the design, not field prevalence. Report them as benchmark baselines, not findings.