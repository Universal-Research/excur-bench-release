# Code

| File | Purpose |
|---|---|
| `generator_v0.1.py` | Deterministic corpus generator (`--pilot` or `--full`). |
| `eval_v0.1.py` | T1–T4 baselines; writes metrics and predictions. |
| `ablation_v0.1.py` | A1–A7 controlled ablations. |
| `calibration_v0.2.py` | Calibration card; requires the restricted real CSV and is not runnable from this package alone. |
| `paper_figures_v0.1.py` | Regenerates Figures 2–8 from `results/`; Figures 1 and 9 require restricted data and are skipped when it is absent. |
| `rebuild_manifest.py` | Rebuilds a corpus manifest from completed tables. |

Run commands from the release root. Defaults resolve relative to this package.
