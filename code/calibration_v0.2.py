"""Calibration card v0.2 for the EXCUR-Bench real-like stratum.

Compares the restricted real anchor with the 100 `real_like` synthetic series
on distributional and temporal targets that the v0.1 generator card did not
cover:

- Kolmogorov-Smirnov statistic and Wasserstein distance (full series and
  stable segment);
- quantile deltas;
- autocorrelation at eight lags on the stable segment;
- outside-band run rate, median length and survival probabilities;
- within-day temperature range;
- warm-tail duration, endpoints and slope;
- pull-down duration.

A failed check is a finding, not a reason to tune the generator until the
number looks right. The real-like stratum is a calibration analogue, not a
reconstruction of the shipment.

Usage:
    python calibration_v0.2.py --corpus <corpus_dir> --out <out_dir>
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

VERSION = "0.2.0"
BAND_LOW = -20.0
BAND_HIGH = -18.0
LAGS = [1, 2, 3, 4, 6, 12, 36, 144]
RUN_SURVIVAL = [6, 36, 144]
INTERVAL_MIN = 10
READINGS_PER_DAY = 1440 // INTERVAL_MIN


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_real(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    header = next(
        i for i, line in enumerate(lines)
        if line.strip().lower().startswith("date;time;temperature")
    )
    values = []
    for line in lines[header + 1:]:
        parts = [p.strip() for p in line.split(";")]
        if len(parts) >= 3 and parts[0]:
            values.append(float(parts[2]))
    if not values:
        raise ValueError("no readings parsed")
    return np.asarray(values, dtype=float)


def state_array(values: np.ndarray, low: float = BAND_LOW,
                high: float = BAND_HIGH) -> np.ndarray:
    return np.where(values < low, "below",
                    np.where(values > high, "above", "in")).astype(object)


def runs_from_states(states: np.ndarray) -> list[tuple[int, int, str]]:
    runs = []
    start = 0
    for i in range(1, len(states)):
        if states[i] != states[start]:
            runs.append((start, i - 1, str(states[start])))
            start = i
    runs.append((start, len(states) - 1, str(states[start])))
    return runs


def stable_segment(values: np.ndarray, cut: float = -18.0) -> np.ndarray:
    """First reading <= cut through the last reading <= cut (profile rule)."""
    inside = np.flatnonzero(values <= cut)
    if inside.size < 2:
        return values
    return values[int(inside[0]): int(inside[-1]) + 1]


def acf_pearson(values: np.ndarray, lags: list[int]) -> dict[int, float]:
    x = np.asarray(values, dtype=float)
    x = x - x.mean()
    out = {}
    for k in lags:
        if len(x) <= k + 2:
            out[k] = float("nan")
            continue
        a, b = x[:-k], x[k:]
        sa, sb = a.std(), b.std()
        out[k] = float(np.dot(a, b) / (len(a) * sa * sb)) if sa > 0 and sb > 0 else float("nan")
    return out


def quantiles(values: np.ndarray) -> dict[str, float]:
    qs = [0.001, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999]
    arr = np.quantile(values, qs)
    return {f"q{int(q * 1000):03d}": float(v) for q, v in zip(qs, arr)}


# ---------------------------------------------------------------------------
# Per-series metrics
# ---------------------------------------------------------------------------

def series_metrics(values: np.ndarray, stable_bounds: tuple[int, int] | None = None,
                   tail_start: int | None = None) -> dict:
    n = len(values)
    if stable_bounds is not None:
        a, b = stable_bounds
        stable = values[int(a): int(b) + 1]
    else:
        stable = stable_segment(values)
    states = state_array(values)
    runs = runs_from_states(states)
    outside = [(e - s + 1) for s, e, lab in runs if lab != "in"]
    days = n * INTERVAL_MIN / 1440.0

    # Daily range, complete days only.
    n_days = n // READINGS_PER_DAY
    if n_days >= 1:
        blocks = values[: n_days * READINGS_PER_DAY].reshape(n_days, READINGS_PER_DAY)
        ranges = blocks.max(axis=1) - blocks.min(axis=1)
        daily_median = float(np.median(ranges))
        daily_p95 = float(np.quantile(ranges, 0.95))
    else:
        daily_median = daily_p95 = float("nan")

    # Pull-down: first reading at or below -15 C.
    below = np.flatnonzero(values <= -15.0)
    pull_n = int(below[0]) if below.size else n

    # Warm tail: use the known regime boundary when supplied, otherwise the
    # final non-in run if it reaches the last reading.
    tail = None
    if tail_start is not None and int(tail_start) < n:
        start = int(tail_start)
        tail_vals = values[start:]
        t_days = np.arange(len(tail_vals)) * INTERVAL_MIN / 1440.0
        slope = float(np.polyfit(t_days, tail_vals, 1)[0]) if len(tail_vals) > 2 else float("nan")
        tail = {
            "start_idx": int(start),
            "duration_days": float(len(tail_vals) * INTERVAL_MIN / 1440.0),
            "start_c": float(tail_vals[0]),
            "end_c": float(tail_vals[-1]),
            "sd_c": float(np.std(tail_vals, ddof=1)) if len(tail_vals) > 1 else float("nan"),
            "slope_c_per_day": slope,
        }
    elif runs and runs[-1][2] != "in" and runs[-1][1] == n - 1:
        start = runs[-1][0]
        tail_vals = values[start:]
        t_days = np.arange(len(tail_vals)) * INTERVAL_MIN / 1440.0
        slope = float(np.polyfit(t_days, tail_vals, 1)[0]) if len(tail_vals) > 2 else float("nan")
        tail = {
            "start_idx": int(start),
            "duration_days": float(len(tail_vals) * INTERVAL_MIN / 1440.0),
            "start_c": float(tail_vals[0]),
            "end_c": float(tail_vals[-1]),
            "sd_c": float(np.std(tail_vals, ddof=1)) if len(tail_vals) > 1 else float("nan"),
            "slope_c_per_day": slope,
        }

    acf = acf_pearson(stable, LAGS)
    return {
        "n": n,
        "days": days,
        "mean_c": float(values.mean()),
        "sd_c": float(values.std(ddof=1)),
        "stable_n": int(len(stable)),
        "stable_mean_c": float(stable.mean()),
        "stable_sd_c": float(stable.std(ddof=1)),
        "acf": acf,
        "outside_runs": len(outside),
        "outside_runs_per_30d": len(outside) / days * 30.0 if days > 0 else float("nan"),
        "median_outside_run": float(np.median(outside)) if outside else 0.0,
        "outside_run_survival": {
            f"ge{k}": float(np.mean(np.asarray(outside) >= k)) if outside else 0.0
            for k in RUN_SURVIVAL
        },
        "daily_range_median_c": daily_median,
        "daily_range_p95_c": daily_p95,
        "pull_down_hours": pull_n * INTERVAL_MIN / 60.0,
        "tail": tail,
    }


def summarize_metric(rows: list[dict], key: str) -> dict:
    vals = np.asarray([r[key] for r in rows if r.get(key) is not None], dtype=float)
    vals = vals[np.isfinite(vals)]
    return {
        "mean": float(vals.mean()),
        "p05": float(np.quantile(vals, 0.05)),
        "p50": float(np.quantile(vals, 0.50)),
        "p95": float(np.quantile(vals, 0.95)),
        "min": float(vals.min()),
        "max": float(vals.max()),
    }


# ---------------------------------------------------------------------------
# Checks and output
# ---------------------------------------------------------------------------

def check(name: str, real: float, synth: float, distance: float,
          passed: bool, note: str) -> dict:
    return {
        "check": name,
        "real": float(real),
        "synthetic": float(synth),
        "distance": float(distance),
        "pass": bool(passed),
        "note": note,
    }


def build_card(real: np.ndarray, real_like: list[dict], corpus: Path,
               real_path: Path, real_stable_bounds: tuple[int, int] | None = None,
               real_tail_start: int | None = None) -> dict:
    real_metrics = series_metrics(real, real_stable_bounds, real_tail_start)
    synth_values = np.concatenate([s["values"] for s in real_like])
    synth_stable = np.concatenate([s["stable"] for s in real_like])
    if real_stable_bounds is not None:
        a, b = real_stable_bounds
        real_stable = real[int(a): int(b) + 1]
    else:
        real_stable = stable_segment(real)

    ks_full = float(ks_2samp(real, synth_values).statistic)
    w_full = float(wasserstein_distance(real, synth_values))
    ks_stable = float(ks_2samp(real_stable, synth_stable).statistic)
    w_stable = float(wasserstein_distance(real_stable, synth_stable))

    rows = [m["metrics"] for m in real_like]
    tgt = {
        "outside_runs_per_30d": summarize_metric(rows, "outside_runs_per_30d"),
        "median_outside_run": summarize_metric(rows, "median_outside_run"),
        "daily_range_median_c": summarize_metric(rows, "daily_range_median_c"),
        "daily_range_p95_c": summarize_metric(rows, "daily_range_p95_c"),
        "pull_down_hours": summarize_metric(rows, "pull_down_hours"),
        "stable_mean_c": summarize_metric(rows, "stable_mean_c"),
        "stable_sd_c": summarize_metric(rows, "stable_sd_c"),
    }

    acf_rows = []
    for lag in LAGS:
        vals = np.asarray([r["acf"][lag] for r in rows], dtype=float)
        vals = vals[np.isfinite(vals)]
        acf_rows.append({
            "lag_readings": lag,
            "lag_minutes": lag * INTERVAL_MIN,
            "real": real_metrics["acf"][lag],
            "synthetic_mean": float(vals.mean()),
            "synthetic_p05": float(np.quantile(vals, 0.05)),
            "synthetic_p95": float(np.quantile(vals, 0.95)),
            "delta": float(vals.mean() - real_metrics["acf"][lag]),
        })

    tails = [r["tail"] for r in rows if r["tail"]]
    tail_summary = {
        "n_with_tail": len(tails),
        "duration_days": summarize_metric(tails, "duration_days") if tails else None,
        "start_c": summarize_metric(tails, "start_c") if tails else None,
        "end_c": summarize_metric(tails, "end_c") if tails else None,
        "sd_c": summarize_metric(tails, "sd_c") if tails else None,
        "slope_c_per_day": summarize_metric(tails, "slope_c_per_day") if tails else None,
    }

    real_q = quantiles(real)
    synth_q = quantiles(synth_values)
    q_rows = [{
        "quantile": q,
        "real": real_q[q],
        "synthetic": synth_q[q],
        "delta": synth_q[q] - real_q[q],
    } for q in real_q]

    checks = []
    checks.append(check("KS statistic, full series", np.nan, ks_full, ks_full,
                        ks_full <= 0.10,
                        "Two-sample KS; with 6M synthetic readings the p-value is not informative, so only the distance is used."))
    checks.append(check("Wasserstein distance, full series (C)", np.nan, w_full, w_full,
                        w_full <= 0.50,
                        "Target <= 0.5 C."))
    checks.append(check("KS statistic, stable segment", np.nan, ks_stable, ks_stable,
                        ks_stable <= 0.10,
                        "Stable segment uses the same rule for real and synthetic: first to last reading <= -18 C."))
    checks.append(check("Wasserstein distance, stable segment (C)", np.nan, w_stable, w_stable,
                        w_stable <= 0.50,
                        "Target <= 0.5 C."))
    checks.append(check("Stable mean (C)", real_metrics["stable_mean_c"],
                        tgt["stable_mean_c"]["mean"],
                        tgt["stable_mean_c"]["mean"] - real_metrics["stable_mean_c"],
                        abs(tgt["stable_mean_c"]["mean"] - real_metrics["stable_mean_c"]) <= 0.25,
                        "Target +/-0.25 C."))
    ratio = tgt["stable_sd_c"]["mean"] / real_metrics["stable_sd_c"] if real_metrics["stable_sd_c"] else np.nan
    checks.append(check("Stable SD (C)", real_metrics["stable_sd_c"],
                        tgt["stable_sd_c"]["mean"], ratio - 1.0,
                        0.80 <= ratio <= 1.25,
                        "Target ratio (synthetic / real) 0.80-1.25; distance is the ratio minus 1."))
    for row in acf_rows:
        lag = row["lag_readings"]
        tol = 0.10 if lag == 1 else (0.15 if lag == 12 else 0.20)
        checks.append(check(f"Stable ACF, lag {lag} readings ({lag * INTERVAL_MIN} min)",
                            row["real"], row["synthetic_mean"], row["delta"],
                            abs(row["delta"]) <= tol,
                            f"Target +/-{tol:.2f}. A failure is reported as a texture mismatch, not tuned away."))
    rate = tgt["outside_runs_per_30d"]["mean"]
    checks.append(check("Outside-band runs per 30 days",
                        real_metrics["outside_runs_per_30d"], rate,
                        rate - real_metrics["outside_runs_per_30d"],
                        abs(rate - real_metrics["outside_runs_per_30d"]) <= 0.20 * real_metrics["outside_runs_per_30d"],
                        "Target +/-20%."))
    checks.append(check("Median outside-band run (readings)",
                        real_metrics["median_outside_run"],
                        tgt["median_outside_run"]["mean"],
                        tgt["median_outside_run"]["mean"] - real_metrics["median_outside_run"],
                        abs(tgt["median_outside_run"]["mean"] - real_metrics["median_outside_run"]) <= 3.0,
                        "Target +/-3 readings."))
    checks.append(check("Median within-day range (C)",
                        real_metrics["daily_range_median_c"],
                        tgt["daily_range_median_c"]["mean"],
                        tgt["daily_range_median_c"]["mean"] - real_metrics["daily_range_median_c"],
                        abs(tgt["daily_range_median_c"]["mean"] - real_metrics["daily_range_median_c"]) <= 1.0,
                        "Target +/-1.0 C."))
    if real_metrics["tail"] and tails:
        checks.append(check("Warm-tail duration (days)",
                            real_metrics["tail"]["duration_days"],
                            tail_summary["duration_days"]["mean"],
                            tail_summary["duration_days"]["mean"] - real_metrics["tail"]["duration_days"],
                            abs(tail_summary["duration_days"]["mean"] - real_metrics["tail"]["duration_days"]) <= 0.20 * real_metrics["tail"]["duration_days"],
                            "Target +/-20%."))
        checks.append(check("Warm-tail final reading (C)",
                            real_metrics["tail"]["end_c"],
                            tail_summary["end_c"]["mean"],
                            tail_summary["end_c"]["mean"] - real_metrics["tail"]["end_c"],
                            abs(tail_summary["end_c"]["mean"] - real_metrics["tail"]["end_c"]) <= 3.0,
                            "Target +/-3.0 C."))
    ratio_pull = tgt["pull_down_hours"]["mean"] / real_metrics["pull_down_hours"]
    checks.append(check("Pull-down duration (h)", real_metrics["pull_down_hours"],
                        tgt["pull_down_hours"]["mean"], ratio_pull - 1.0,
                        0.5 <= ratio_pull <= 2.0,
                        "Target within a factor of 2; distance is the ratio minus 1. Real pull-down is short, so this is a loose check."))

    manifest = {}
    manifest_path = corpus / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    return {
        "version": VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "corpus": str(corpus),
        "corpus_manifest_created_utc": manifest.get("created_utc"),
        "real_csv": str(real_path),
        "real_sha256": file_sha256(real_path),
        "n_real_readings": int(len(real)),
        "n_synth_series": len(real_like),
        "n_synth_readings": int(len(synth_values)),
        "marginal_full": {
            "ks": ks_full,
            "wasserstein_c": w_full,
            "real": {**{k: real_metrics[k] for k in ("n", "mean_c", "sd_c")},
                     **quantiles(real)},
            "synthetic": {"n": int(len(synth_values)),
                          "mean_c": float(synth_values.mean()),
                          "sd_c": float(synth_values.std(ddof=1)),
                          **synth_q},
        },
        "marginal_stable": {
            "ks": ks_stable,
            "wasserstein_c": w_stable,
            "stable_definition": {
                "real": {
                    "source": "real_series_profile.json stable_segment",
                    "start_idx": None if real_stable_bounds is None else int(real_stable_bounds[0]),
                    "end_idx": None if real_stable_bounds is None else int(real_stable_bounds[1]),
                    "n": int(len(real_stable)),
                },
                "synthetic": {
                    "source": "series.csv stable_start_idx through stable_end_idx",
                    "note": "Per-series bounds exported by the generator, so the comparison does not depend on a threshold proxy.",
                    "n_total": int(len(synth_stable)),
                },
            },
            "real": {"n": int(len(real_stable)),
                     "mean_c": float(real_stable.mean()),
                     "sd_c": float(real_stable.std(ddof=1))},
            "synthetic": {"n": int(len(synth_stable)),
                          "mean_c": float(synth_stable.mean()),
                          "sd_c": float(synth_stable.std(ddof=1))},
        },
        "quantiles": q_rows,
        "acf": acf_rows,
        "runs": {
            "real": {k: real_metrics[k] for k in
                     ("outside_runs", "outside_runs_per_30d", "median_outside_run",
                      "outside_run_survival")},
            "synthetic": tgt["outside_runs_per_30d"],
            "synthetic_median_run": tgt["median_outside_run"],
            "synthetic_survival": {
                f"ge{k}": summarize_metric(
                    [{"v": r["outside_run_survival"][f"ge{k}"]} for r in rows], "v")
                for k in RUN_SURVIVAL
            },
        },
        "daily_range": {
            "real_median_c": real_metrics["daily_range_median_c"],
            "real_p95_c": real_metrics["daily_range_p95_c"],
            "synthetic_median_c": tgt["daily_range_median_c"],
            "synthetic_p95_c": tgt["daily_range_p95_c"],
        },
        "pull_down": {
            "real_hours": real_metrics["pull_down_hours"],
            "synthetic_hours": tgt["pull_down_hours"],
        },
        "tail": {
            "real": real_metrics["tail"],
            "synthetic": tail_summary,
        },
        "checks": checks,
        "checks_passed": int(sum(c["pass"] for c in checks)),
        "checks_total": int(len(checks)),
    }


def write_markdown(card: dict, path: Path) -> None:
    lines = []
    lines.append("# CALIBRATION CARD v0.2 — real-like stratum\n")
    lines.append(f"**Generated:** {card['generated_utc']}  ")
    lines.append(f"**Real CSV:** `{card['real_csv']}`  ")
    lines.append(f"**SHA-256:** `{card['real_sha256']}`  ")
    lines.append(f"**Corpus:** `{card['corpus']}`  ")
    lines.append(f"**Real-like series:** {card['n_synth_series']} "
                 f"({card['n_synth_readings']:,} readings)\n")

    lines.append("## 1. Marginal distribution\n")
    lines.append("| Comparison | KS statistic | Wasserstein (C) | Verdict |")
    lines.append("|---|---:|---:|---|")
    for label, key in [("Full series", "marginal_full"), ("Stable segment", "marginal_stable")]:
        m = card[key]
        verdict = "pass" if m["ks"] <= 0.10 and m["wasserstein_c"] <= 0.50 else "FAIL"
        lines.append(f"| {label} | {m['ks']:.4f} | {m['wasserstein_c']:.4f} | {verdict} |")
    lines.append("")
    lines.append("| Quantile | Real (C) | Synthetic (C) | Delta |")
    lines.append("|---:|---:|---:|---:|")
    for q in card["quantiles"]:
        lines.append(f"| {q['quantile']} | {q['real']:.2f} | {q['synthetic']:.2f} | "
                     f"{q['delta']:+.2f} |")
    lines.append("")

    lines.append("## 2. Autocorrelation on the stable segment\n")
    lines.append("| Lag (readings) | Lag (min) | Real | Synthetic mean | 5th | 95th | Delta |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for row in card["acf"]:
        lines.append(f"| {row['lag_readings']} | {row['lag_minutes']} | {row['real']:.4f} | "
                     f"{row['synthetic_mean']:.4f} | {row['synthetic_p05']:.4f} | "
                     f"{row['synthetic_p95']:.4f} | {row['delta']:+.4f} |")
    lines.append("")

    lines.append("## 3. Runs and daily range\n")
    runs = card["runs"]
    lines.append("| Metric | Real | Synthetic mean | Synthetic 5th | Synthetic 95th |")
    lines.append("|---|---:|---:|---:|---:|")
    for label, key in [("Outside-band runs / 30 d", "outside_runs_per_30d"),
                       ("Median outside run (readings)", "median_outside_run")]:
        s = runs["synthetic"] if key == "outside_runs_per_30d" else runs["synthetic_median_run"]
        lines.append(f"| {label} | {runs['real'][key]:.2f} | {s['mean']:.2f} | "
                     f"{s['p05']:.2f} | {s['p95']:.2f} |")
    dr = card["daily_range"]
    lines.append(f"| Median within-day range (C) | {dr['real_median_c']:.2f} | "
                 f"{dr['synthetic_median_c']['mean']:.2f} | "
                 f"{dr['synthetic_median_c']['p05']:.2f} | "
                 f"{dr['synthetic_median_c']['p95']:.2f} |")
    lines.append(f"| 95th percentile within-day range (C) | {dr['real_p95_c']:.2f} | "
                 f"{dr['synthetic_p95_c']['mean']:.2f} | "
                 f"{dr['synthetic_p95_c']['p05']:.2f} | "
                 f"{dr['synthetic_p95_c']['p95']:.2f} |")
    lines.append("")
    lines.append("Outside-band run survival (`P(run >= k)`):\n")
    lines.append("| k readings | Real | Synthetic mean | Synthetic 5th | Synthetic 95th |")
    lines.append("|---:|---:|---:|---:|---:|")
    for k in RUN_SURVIVAL:
        s = runs["synthetic_survival"][f"ge{k}"]
        lines.append(f"| {k} | {runs['real']['outside_run_survival'][f'ge{k}']:.4f} | "
                     f"{s['mean']:.4f} | {s['p05']:.4f} | {s['p95']:.4f} |")
    lines.append("")

    lines.append("## 4. Warm tail and pull-down\n")
    tail = card["tail"]
    if tail["real"]:
        real_tail = tail["real"]
        syn = tail["synthetic"]
        lines.append("| Metric | Real | Synthetic mean | Synthetic 5th | Synthetic 95th |")
        lines.append("|---|---:|---:|---:|---:|")
        for label, key in [("Tail duration (days)", "duration_days"),
                           ("Tail start (C)", "start_c"),
                           ("Tail end (C)", "end_c"),
                           ("Tail SD (C)", "sd_c"),
                           ("Tail slope (C/day)", "slope_c_per_day")]:
            s = syn[key]
            rv = real_tail[key]
            lines.append(f"| {label} | {rv:.2f} | {s['mean']:.2f} | {s['p05']:.2f} | {s['p95']:.2f} |")
        lines.append("")
    pd_ = card["pull_down"]
    lines.append(f"Pull-down duration: real {pd_['real_hours']:.1f} h; "
                 f"synthetic mean {pd_['synthetic_hours']['mean']:.1f} h "
                 f"(5th {pd_['synthetic_hours']['p05']:.1f}, "
                 f"95th {pd_['synthetic_hours']['p95']:.1f}).\n")

    lines.append("## 5. Checks\n")
    lines.append("| Check | Real | Synthetic | Distance | Pass | Note |")
    lines.append("|---|---:|---:|---:|:---:|---|")
    for c in card["checks"]:
        real = "—" if not np.isfinite(c["real"]) else f"{c['real']:.4f}"
        synth = "—" if not np.isfinite(c["synthetic"]) else f"{c['synthetic']:.4f}"
        lines.append(f"| {c['check']} | {real} | {synth} | {c['distance']:+.4f} | "
                     f"{'yes' if c['pass'] else 'NO'} | {c['note']} |")
    lines.append("")
    lines.append(f"**Checks passed:** {card['checks_passed']} / {card['checks_total']}\n")
    lines.append("**Reading the card.** A failed check is a finding. The real-like stratum "
                 "is a calibration analogue, not a reconstruction of the real shipment. "
                 "The synthetic corpus is a controlled test space, not a prevalence "
                 "estimate. Distances compare pooled readings; because the corpus is "
                 "stratified, pooled synthetic readings are not a field sample.\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    here = Path(__file__).resolve()
    root = here.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path,
                    default=root / "generated" / "corpus_v0.1")
    ap.add_argument("--out", type=Path,
                    default=root / "calibration_v0.2_out")
    ap.add_argument("--real-csv", type=Path,
                    default=root / "restricted" / "real_anchor.csv")
    ap.add_argument("--real-profile", type=Path,
                    default=root / "config" / "real_series_profile_public.json")
    args = ap.parse_args()

    real = parse_real(args.real_csv)
    profile = json.loads(args.real_profile.read_text(encoding="utf-8"))
    real_bounds = None
    real_tail_start = None
    if "stable_segment" in profile:
        real_bounds = (int(profile["stable_segment"]["start_idx"]),
                       int(profile["stable_segment"]["end_idx"]))
    if "regimes" in profile and "R2_warm_tail" in profile["regimes"]:
        real_tail_start = int(profile["regimes"]["R2_warm_tail"]["start_idx"])

    readings = pd.read_csv(args.corpus / "readings.csv",
                           usecols=["series_id", "temp_c"],
                           dtype={"series_id": "str", "temp_c": "float32"})
    series = pd.read_csv(args.corpus / "series.csv")
    real_like_meta = series[series["suite"] == "real_like"].set_index("series_id")
    real_like_ids = set(real_like_meta.index.astype(str))

    real_like = []
    for sid, g in readings.groupby("series_id", sort=False):
        sid = str(sid)
        if sid not in real_like_ids:
            continue
        vals = g["temp_c"].to_numpy(dtype=float)
        row = real_like_meta.loc[sid]
        a, b = int(row["stable_start_idx"]), int(row["stable_end_idx"])
        real_like.append({
            "series_id": sid,
            "values": vals,
            "stable": vals[a: b + 1],
            "metrics": series_metrics(vals, (a, b), b + 1),
        })
    if not real_like:
        raise SystemExit("no real_like series found in corpus")

    card = build_card(real, real_like, args.corpus, args.real_csv,
                      real_stable_bounds=real_bounds,
                      real_tail_start=real_tail_start)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "calibration_v0.2.json").write_text(
        json.dumps(card, indent=2), encoding="utf-8")
    write_markdown(card, args.out / "calibration_v0.2.md")

    # Figures: Q-Q, ACF comparison, run survival.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    qs = np.linspace(0.001, 0.999, 400)
    ax.plot(np.quantile(real, qs), np.quantile(np.concatenate(
        [s["values"] for s in real_like]), qs), lw=1.2)
    lo = min(float(np.quantile(real, 0.001)), -20)
    hi = float(np.quantile(real, 0.999))
    ax.plot([lo, hi], [lo, hi], ls="--", lw=0.8, color="grey")
    ax.set_xlabel("Real quantile (C)")
    ax.set_ylabel("Synthetic quantile (C)")
    ax.set_title("Q-Q: real anchor vs real-like stratum")
    fig.tight_layout()
    fig.savefig(args.out / "qq_real_vs_synthetic.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    x = np.arange(len(card["acf"]))
    ax.bar(x - 0.2, [r["real"] for r in card["acf"]], width=0.4, label="real")
    ax.bar(x + 0.2, [r["synthetic_mean"] for r in card["acf"]], width=0.4,
           label="synthetic mean")
    ax.set_xticks(x)
    ax.set_xticklabels([str(r["lag_readings"]) for r in card["acf"]])
    ax.set_xlabel("Lag (readings, 10 min each)")
    ax.set_ylabel("ACF (stable segment)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.out / "acf_stable.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ks = np.arange(1, 200)
    real_runs = np.asarray(
        [e - s + 1 for s, e, lab in runs_from_states(state_array(real)) if lab != "in"],
        dtype=float)

    def survival(vals: np.ndarray, grid: np.ndarray) -> np.ndarray:
        rr = np.asarray(
            [e - s + 1 for s, e, lab in runs_from_states(state_array(vals)) if lab != "in"],
            dtype=float)
        return np.array([float(np.mean(rr >= k)) if rr.size else 0.0 for k in grid])

    real_surv = np.array([float(np.mean(real_runs >= k)) if real_runs.size else 0.0
                          for k in ks])
    synth = np.vstack([survival(m["values"], ks) for m in real_like])
    med = np.median(synth, axis=0)
    lo95 = np.quantile(synth, 0.05, axis=0)
    hi95 = np.quantile(synth, 0.95, axis=0)
    ax.plot(ks, real_surv, label="real", lw=1.4)
    ax.plot(ks, med, label="synthetic median", lw=1.4)
    ax.fill_between(ks, lo95, hi95, alpha=0.2, label="synthetic 5-95%")
    ax.set_yscale("log")
    ax.set_xlabel("Run length (readings)")
    ax.set_ylabel("P(run >= k)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.out / "outside_run_survival.png", dpi=180)
    plt.close(fig)

    print(json.dumps({
        "out": str(args.out),
        "series": len(real_like),
        "readings": int(card["n_synth_readings"]),
        "ks_full": card["marginal_full"]["ks"],
        "wasserstein_full": card["marginal_full"]["wasserstein_c"],
        "checks": f"{card['checks_passed']}/{card['checks_total']}",
    }, indent=2))


if __name__ == "__main__":
    main()
