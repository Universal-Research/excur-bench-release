#!/usr/bin/env python
"""EXCUR-Bench evaluation harness v0.1.

Loads a generated corpus, runs the T1-T4 baselines, and writes machine-readable
and human-readable results. The harness is deliberately transparent: every
baseline is a simple, reproducible rule or a scikit-learn model with fixed
hyperparameters. It is a floor for the benchmark, not a leaderboard.

Usage:
    python code/eval_v0.1.py --corpus generated/corpus_v0.1
    python eval_v0.1.py --corpus ... --tasks T1,T2,T3,T4 --out .../eval_v0.1

The harness does not read the real CSV and does not use the real anchor for
training. The real anchor is evaluation-only and is handled by a separate
qualitative script.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import re
import warnings
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import binary_closing, label as nd_label, median_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder

VERSION = "0.1.1"
WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = WORKSPACE / "corpus_v0.1_sample"
DEFAULT_OUT = WORKSPACE / "eval_v0.1"

BAND_FALLBACK = [
    {"band_id": "BAND-USER", "band_type": "user", "low_c": -20.0, "high_c": -18.0},
    {"band_id": "BAND-CONTRACTUAL", "band_type": "contractual", "low_c": -21.5, "high_c": -20.5},
]

STATE_LABELS = ["in", "above", "below"]


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def norm_key(value: Any) -> str:
    """Canonical identifier normalisation used by the linkage baseline.

    Uppercase, strip a trailing parenthetical marker, remove every
    non-alphanumeric character. This is the rule already used in the real
    entity-linkage audit; it is repeated here so the benchmark does not depend
    on the workspace's private crosswalk code.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    s = str(value).strip().upper()
    s = re.sub(r"\([^)]*\)\s*$", "", s)
    s = re.sub(r"[^A-Z0-9]", "", s)
    return s


def fuzzy_ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return float(SequenceMatcher(None, a, b).ratio())


def state_array(values: np.ndarray, low: float, high: float) -> np.ndarray:
    out = np.full(values.shape, "in", dtype=object)
    out[values > high] = "above"
    out[values < low] = "below"
    return out


def runs_from_states(states: np.ndarray, min_len: int = 1) -> list[tuple[int, int, str]]:
    """Contiguous runs of non-in states. Returns (start_row, end_row, label)."""
    n = len(states)
    if n == 0:
        return []
    change = np.flatnonzero(states[1:] != states[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change - 1, [n - 1]))
    out = []
    for s, e in zip(starts, ends):
        if states[s] != "in" and (e - s + 1) >= min_len:
            out.append((int(s), int(e), str(states[s])))
    return out


def state_codes(states: np.ndarray) -> np.ndarray:
    """Map in/above/below to 0/1/2 without a Python loop."""
    codes = np.zeros(len(states), dtype=np.int8)
    codes[states == "above"] = 1
    codes[states == "below"] = 2
    return codes


def state_confusion(true_state: np.ndarray, pred_state: np.ndarray) -> np.ndarray:
    t = state_codes(true_state)
    p = state_codes(pred_state)
    return np.bincount(t.astype(np.int64) * 3 + p.astype(np.int64),
                       minlength=9).reshape(3, 3)


def run_iou(a: tuple[int, int, str], b: tuple[int, int, str]) -> float:
    if a[2] != b[2]:
        return 0.0
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
    union = max(a[1], b[1]) - min(a[0], b[0]) + 1
    return safe_div(inter, union)


def match_runs(
    true_runs: list[tuple[int, int, str]],
    pred_runs: list[tuple[int, int, str]],
    min_iou: float = 0.5,
) -> dict:
    """Greedy one-to-one matching by IoU, same direction only.

    Runs are disjoint and sorted, so only predicted runs that overlap a true
    run can reach IoU >= 0.5. Binary search on the sorted starts/ends avoids
    the O(true x predicted) scan that dominates the long series.
    """
    if not true_runs or not pred_runs:
        tp = 0
        return {
            "tp": 0, "fp": len(pred_runs), "fn": len(true_runs),
            "precision": 0.0, "recall": 0.0, "f1": 0.0, "matched": [],
        }
    pred_starts = np.fromiter((p[0] for p in pred_runs), dtype=np.int64)
    pred_ends = np.fromiter((p[1] for p in pred_runs), dtype=np.int64)
    pred_labels = [p[2] for p in pred_runs]
    candidates = []
    for ti, (t_start, t_end, t_label) in enumerate(true_runs):
        # Predicted runs that end at/after the true start and start at/before
        # the true end. `pred_ends` is sorted because runs are disjoint.
        j0 = int(np.searchsorted(pred_ends, t_start, side="left"))
        j1 = int(np.searchsorted(pred_starts, t_end, side="right"))
        for j in range(j0, j1):
            if pred_labels[j] != t_label:
                continue
            p_start, p_end = int(pred_starts[j]), int(pred_ends[j])
            inter = min(t_end, p_end) - max(t_start, p_start) + 1
            if inter <= 0:
                continue
            union = max(t_end, p_end) - min(t_start, p_start) + 1
            iou = inter / union
            if iou >= min_iou:
                candidates.append((iou, ti, j))
    candidates.sort(reverse=True)
    used_t, used_p = set(), set()
    matched = []
    for iou, ti, pi in candidates:
        if ti in used_t or pi in used_p:
            continue
        used_t.add(ti)
        used_p.add(pi)
        matched.append((ti, pi, iou))
    tp = len(matched)
    fp = len(pred_runs) - tp
    fn = len(true_runs) - tp
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": safe_div(tp, tp + fp),
        "recall": safe_div(tp, tp + fn),
        "f1": safe_div(2 * tp, 2 * tp + fp + fn),
        "matched": matched,
    }


def match_runs_time(
    true_runs: list[tuple[int, int, str]],
    pred_runs: list[tuple[int, int, str]],
    times: np.ndarray,
    min_iou: float = 0.5,
) -> dict:
    """Greedy one-to-one matching by temporal IoU, same direction only.

    Missingness makes the observed rows irregular, so row-index IoU would
    understate event duration. A run is the half-open interval
    [start_time, end_time + one observed cadence). Runs are disjoint and
    sorted, so only predicted runs that overlap a true run can reach
    IoU >= 0.5; binary search avoids the full quadratic scan.
    """
    if not true_runs or not pred_runs:
        return {
            "tp": 0, "fp": len(pred_runs), "fn": len(true_runs),
            "precision": 0.0, "recall": 0.0, "f1": 0.0, "matched": [],
        }
    times = np.asarray(times, dtype=float)
    diffs = np.diff(times) if len(times) > 1 else np.array([])
    positive = diffs[diffs > 0]
    dt = float(np.median(positive)) if len(positive) else 1.0
    dt = max(dt, 1e-9)
    true_int = [(float(times[s]), float(times[e]) + dt, lab)
                for s, e, lab in true_runs]
    pred_int = [(float(times[s]), float(times[e]) + dt, lab)
                for s, e, lab in pred_runs]
    pred_starts = np.fromiter((p[0] for p in pred_int), dtype=float)
    pred_ends = np.fromiter((p[1] for p in pred_int), dtype=float)
    candidates = []
    for ti, (t_start, t_end, t_label) in enumerate(true_int):
        j0 = int(np.searchsorted(pred_ends, t_start, side="left"))
        j1 = int(np.searchsorted(pred_starts, t_end, side="right"))
        for j in range(j0, j1):
            p_start, p_end, p_label = pred_int[j]
            if p_label != t_label:
                continue
            inter = min(t_end, p_end) - max(t_start, p_start)
            if inter <= 0:
                continue
            union = max(t_end, p_end) - min(t_start, p_start)
            iou = inter / union if union > 0 else 0.0
            if iou >= min_iou:
                candidates.append((iou, ti, j))
    candidates.sort(reverse=True)
    used_t, used_p = set(), set()
    matched = []
    for iou, ti, pi in candidates:
        if ti in used_t or pi in used_p:
            continue
        used_t.add(ti)
        used_p.add(pi)
        matched.append((ti, pi, iou))
    tp = len(matched)
    fp = len(pred_runs) - tp
    fn = len(true_runs) - tp
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": safe_div(tp, tp + fp),
        "recall": safe_div(tp, tp + fn),
        "f1": safe_div(2 * tp, 2 * tp + fp + fn),
        "matched": matched,
    }


def boundary_positions(labels: np.ndarray) -> list[int]:
    if len(labels) < 2:
        return []
    return (np.flatnonzero(labels[1:] != labels[:-1]) + 1).astype(int).tolist()


def match_boundaries(
    true_b: list[int],
    pred_b: list[int],
    tolerance: int,
) -> dict:
    """One-to-one greedy boundary matching within a tolerance in rows."""
    candidates = []
    for ti, t in enumerate(true_b):
        for pi, p in enumerate(pred_b):
            d = abs(t - p)
            if d <= tolerance:
                candidates.append((d, ti, pi))
    candidates.sort()
    used_t, used_p = set(), set()
    matched = []
    for d, ti, pi in candidates:
        if ti in used_t or pi in used_p:
            continue
        used_t.add(ti)
        used_p.add(pi)
        matched.append((ti, pi, d))
    tp = len(matched)
    fp = len(pred_b) - tp
    fn = len(true_b) - tp
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": safe_div(tp, tp + fp),
        "recall": safe_div(tp, tp + fn),
        "f1": safe_div(2 * tp, 2 * tp + fp + fn),
        "matched": matched,
    }


def rolling_past_features(values: np.ndarray, window: int) -> pd.DataFrame:
    """Causal rolling features; no future information."""
    s = pd.Series(values)
    mean = s.rolling(window, min_periods=1).mean()
    std = s.rolling(window, min_periods=2).std().fillna(0.0)
    mn = s.rolling(window, min_periods=1).min()
    mx = s.rolling(window, min_periods=1).max()
    # Slope over the window, computed from the last `window` points. A vectorised
    # approximation is the difference between the current mean and the previous
    # window mean, divided by the window length.
    prev_mean = mean.shift(1).fillna(mean)
    slope = (mean - prev_mean) / max(1, window)
    return pd.DataFrame({
        "mean": mean,
        "std": std,
        "min": mn,
        "max": mx,
        "range": mx - mn,
        "slope": slope,
        "value": s,
    })


def segment_features(
    values: np.ndarray,
    start: int,
    end: int,
    interval_min: int,
    setpoint: float,
    series_median: float,
    series_sd: float,
    series_len: int,
) -> dict:
    seg = values[start:end + 1]
    t = np.arange(seg.size, dtype=float) * interval_min
    if seg.size >= 2 and np.ptp(t) > 0:
        slope = float(np.polyfit(t, seg, 1)[0])
    else:
        slope = 0.0
    return {
        "duration_min": float(seg.size * interval_min),
        "n_readings": int(seg.size),
        "mean": float(seg.mean()),
        "sd": float(seg.std(ddof=1)) if seg.size > 1 else 0.0,
        "min": float(seg.min()),
        "max": float(seg.max()),
        "range": float(seg.max() - seg.min()),
        "start_value": float(seg[0]),
        "end_value": float(seg[-1]),
        "delta": float(seg[-1] - seg[0]),
        "slope_per_hour": slope * 60.0,
        "mean_rel_setpoint": float(seg.mean() - setpoint),
        "mean_rel_median": float(seg.mean() - series_median),
        "rel_sd": float(seg.std(ddof=1) / series_sd) if seg.size > 1 and series_sd else 0.0,
        "position_frac": float(start / max(1, series_len - 1)),
    }


def risk_coverage(confidence: np.ndarray, correct: np.ndarray,
                  abstain: np.ndarray | None = None) -> list[dict]:
    """Risk-coverage curve. Abstained points are removed before sorting."""
    if abstain is None:
        abstain = np.zeros_like(correct, dtype=bool)
    conf = np.asarray(confidence, dtype=float)[~abstain]
    corr = np.asarray(correct, dtype=bool)[~abstain]
    if conf.size == 0:
        return []
    order = np.argsort(-conf)
    corr = corr[order]
    out = []
    for frac in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        k = max(1, int(round(frac * corr.size)))
        out.append({"coverage": float(k / corr.size),
                    "selective_accuracy": float(corr[:k].mean())})
    return out


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------

@dataclass
class Corpus:
    root: Path
    series: pd.DataFrame
    readings: pd.DataFrame
    phases: pd.DataFrame
    events: pd.DataFrame
    runs: pd.DataFrame
    links: pd.DataFrame
    bands: pd.DataFrame

    @classmethod
    def load(cls, root: Path, load_runs: bool = False) -> "Corpus":
        root = root.resolve()
        series = pd.read_csv(root / "series.csv")
        readings = pd.read_csv(root / "readings.csv")
        phases = pd.read_csv(root / "phases.csv")
        events = pd.read_csv(root / "events.csv")
        # The run table is large and is not needed by the four tasks; T1
        # recomputes latent runs from the readings. Load it only on request.
        runs = pd.read_csv(root / "runs.csv") if load_runs else pd.DataFrame()
        links = pd.read_csv(root / "links.csv")
        bands_path = root / "bands.csv"
        bands = pd.read_csv(bands_path) if bands_path.exists() else pd.DataFrame(BAND_FALLBACK)
        # Keep the reading table lean.
        for col in ["synthetic", "generator_version"]:
            if col in readings.columns:
                readings = readings.drop(columns=[col])
        readings["series_id"] = readings["series_id"].astype("category")
        corpus = cls(root, series, readings, phases, events, runs, links, bands)
        # Row positions per series. Without this every per-series lookup scans
        # the whole table, which is O(n_series * n_readings) over a 6M-row
        # corpus and dominates total runtime.
        corpus._positions = readings.groupby("series_id", observed=True).indices
        corpus._series_index = series.set_index("series_id")
        return corpus

    def series_readings(self, series_id: str) -> pd.DataFrame:
        positions = getattr(self, "_positions", None)
        if positions is None:
            df = self.readings[self.readings["series_id"] == series_id]
        else:
            pos = positions.get(series_id)
            if pos is None or len(pos) == 0:
                return self.readings.iloc[0:0].copy()
            df = self.readings.iloc[pos]
        return df.sort_values("reading_index", kind="stable").reset_index(drop=True)

    def series_row(self, series_id: str) -> pd.Series:
        index = getattr(self, "_series_index", None)
        if index is None:
            return self.series.loc[self.series["series_id"] == series_id].iloc[0]
        return index.loc[series_id]


# ---------------------------------------------------------------------------
# T1 — band-relative excursion segmentation
# ---------------------------------------------------------------------------

def t1_predict_threshold(values: np.ndarray, low: float, high: float) -> np.ndarray:
    return state_array(values, low, high)


def t1_predict_median(values: np.ndarray, low: float, high: float,
                      window: int = 5) -> np.ndarray:
    sm = median_filter(values, size=window, mode="nearest")
    return state_array(sm, low, high)


def t1_predict_hysteresis(values: np.ndarray, low: float, high: float,
                          margin: float = 0.15) -> np.ndarray:
    states = np.full(values.shape, "in", dtype=object)
    state = "in"
    for i, v in enumerate(values):
        if state == "in":
            if v > high + margin:
                state = "above"
            elif v < low - margin:
                state = "below"
        elif state == "above":
            if v < high - margin:
                state = "in"
                if v < low - margin:
                    state = "below"
        elif state == "below":
            if v > low + margin:
                state = "in"
                if v > high + margin:
                    state = "above"
        states[i] = state
    return states


def _segment_sse(prefix: np.ndarray, prefix2: np.ndarray, a: int, b: int) -> float:
    """Residual sum of squares for the half-open segment [a, b)."""
    count = b - a
    if count <= 0:
        return 0.0
    s = float(prefix[b] - prefix[a])
    s2 = float(prefix2[b] - prefix2[a])
    return max(0.0, s2 - s * s / count)


def _best_split(prefix: np.ndarray, prefix2: np.ndarray, a: int, b: int,
                min_size: int) -> tuple[float, int]:
    """Best l2 split of [a, b) evaluated for every candidate in one pass."""
    count = b - a
    if count < 2 * min_size:
        return 0.0, -1
    ks = np.arange(a + min_size, b - min_size + 1)
    n_left = ks - a
    n_right = b - ks
    s_left = prefix[ks] - prefix[a]
    s_right = prefix[b] - prefix[ks]
    s_total = prefix[b] - prefix[a]
    gain = (s_left * s_left / n_left + s_right * s_right / n_right
            - s_total * s_total / count)
    j = int(np.argmax(gain))
    return float(gain[j]), int(ks[j])


def binseg_segments(values: np.ndarray, penalty_mult: float = 2.0,
                    min_size: int = 3, max_segments: int = 80
                    ) -> list[tuple[int, int]]:
    """Binary segmentation with an l2 cost, vectorised split search.

    Each candidate split is scored with cumulative sums, so a scan is one
    array operation rather than a Python loop. This is a change-point
    baseline, not PELT; it is used because exact PELT is quadratic on the
    long (17k-reading) series and would take hours over the full corpus.
    """
    n = len(values)
    if n < 2 * min_size or max_segments <= 1:
        return [(0, n - 1)]
    x = np.asarray(values, dtype=float)
    prefix = np.concatenate(([0.0], np.cumsum(x)))
    prefix2 = np.concatenate(([0.0], np.cumsum(x * x)))
    scale = _segment_sse(prefix, prefix2, 0, n) / n
    penalty = penalty_mult * math.log(max(2, n)) * max(scale, 1e-12)

    segments = [(0, n)]  # half-open [a, b)
    heap: list[tuple[float, int, int, int, int]] = []
    counter = 0

    def schedule(a: int, b: int) -> None:
        nonlocal counter
        gain, k = _best_split(prefix, prefix2, a, b, min_size)
        if k > a and gain > penalty:
            heapq.heappush(heap, (-gain, counter, a, b, k))
            counter += 1

    schedule(0, n)
    while heap and len(segments) < max_segments:
        _, _, a, b, k = heapq.heappop(heap)
        idx = None
        for i, (sa, sb) in enumerate(segments):
            if sa == a and sb == b:
                idx = i
                break
        if idx is None:
            continue
        segments[idx:idx + 1] = [(a, k), (k, b)]
        schedule(a, k)
        schedule(k, b)
    return [(a, b - 1) for a, b in segments]


def t1_predict_runlength(values: np.ndarray, low: float, high: float,
                         min_len: int = 3) -> np.ndarray:
    """Threshold, then discard outside-band runs shorter than `min_len`."""
    states = state_array(values, low, high)
    for start, end, _ in runs_from_states(states):
        if end - start + 1 < min_len:
            states[start:end + 1] = "in"
    return states


def t1_binseg_segments(values: np.ndarray) -> list[tuple[int, int, float]]:
    """Segment the series and return (start, end, mean) with inclusive ends."""
    n = len(values)
    if n < 4:
        return [(0, n - 1, float(values.mean()))]
    segments = binseg_segments(values, penalty_mult=2.0, min_size=3,
                               max_segments=80)
    return [(a, b, float(values[a:b + 1].mean())) for a, b in segments]


def t1_states_from_segments(segments: list[tuple[int, int, float]], n: int,
                            low: float, high: float) -> np.ndarray:
    states = np.empty(n, dtype=object)
    for start, end, mean in segments:
        label = "in" if low <= mean <= high else ("above" if mean > high else "below")
        states[start:end + 1] = label
    return states


def macro_f1_from_conf(conf: np.ndarray) -> float:
    f1s = []
    for i in range(conf.shape[0]):
        tp = float(conf[i, i])
        fp = float(conf[:, i].sum() - conf[i, i])
        fn = float(conf[i, :].sum() - conf[i, i])
        if tp + fp + fn == 0:
            continue
        f1s.append(safe_div(2 * tp, 2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else 0.0


def outside_f1_from_conf(conf: np.ndarray) -> float:
    # Rows/cols: 0=in, 1=above, 2=below. Binary outside ignores direction.
    tp = float(conf[1, 1] + conf[1, 2] + conf[2, 1] + conf[2, 2])
    fp = float(conf[0, 1] + conf[0, 2])
    fn = float(conf[1, 0] + conf[2, 0])
    return safe_div(2 * tp, 2 * tp + fp + fn)


def evaluate_t1(corpus: Corpus) -> tuple[pd.DataFrame, dict]:
    bands = corpus.bands.copy()
    bands = bands[bands["band_id"].isin(
        ["BAND-USER", "BAND-CONTRACTUAL", "BAND-SHIFT-LOW", "BAND-SHIFT-HIGH"]
    )]
    baselines = ["threshold", "median5", "hysteresis", "runlength", "binseg"]
    stats: dict[tuple[str, str], dict] = {}
    for _, band in bands.iterrows():
        for baseline in baselines:
            stats[(band["band_id"], baseline)] = {
                "band": band,
                "conf": np.zeros((3, 3), dtype=np.int64),
                "event_tp": 0, "event_fp": 0, "event_fn": 0,
                "ttd": [], "days": 0.0,
                "suite_correct": {}, "suite_n": {},
            }

    for sid, g in corpus.readings.groupby("series_id", observed=True):
        g = g.sort_values("reading_index")
        if g.empty:
            continue
        vals = g["temp_c"].to_numpy(dtype=float)
        latent = g["latent_temp_c"].to_numpy(dtype=float) \
            if "latent_temp_c" in g.columns else vals
        times = g["timestamp_rel_min"].to_numpy(dtype=float) \
            if "timestamp_rel_min" in g.columns else np.arange(len(g), dtype=float)
        n = len(vals)
        binseg_parts = t1_binseg_segments(vals)
        srow = corpus.series_row(str(sid))
        days = float(n * srow["interval_min"] / 1440.0)
        suite = str(srow["suite"])
        interval = float(srow["interval_min"])

        for _, band in bands.iterrows():
            low, high = float(band["low_c"]), float(band["high_c"])
            true_state = state_array(latent, low, high)
            true_runs = runs_from_states(true_state)
            for baseline in baselines:
                if baseline == "threshold":
                    pred_state = t1_predict_threshold(vals, low, high)
                elif baseline == "median5":
                    pred_state = t1_predict_median(vals, low, high, 5)
                elif baseline == "hysteresis":
                    pred_state = t1_predict_hysteresis(vals, low, high)
                elif baseline == "runlength":
                    pred_state = t1_predict_runlength(vals, low, high, min_len=3)
                else:
                    pred_state = t1_states_from_segments(binseg_parts, n, low, high)

                st = stats[(band["band_id"], baseline)]
                cm = state_confusion(true_state, pred_state)
                st["conf"] += cm
                st["suite_correct"][suite] = st["suite_correct"].get(suite, 0) + int(
                    np.trace(cm)
                )
                st["suite_n"][suite] = st["suite_n"].get(suite, 0) + n
                st["days"] += days

                pred_runs = runs_from_states(pred_state)
                m = match_runs_time(true_runs, pred_runs, times, min_iou=0.5)
                st["event_tp"] += m["tp"]
                st["event_fp"] += m["fp"]
                st["event_fn"] += m["fn"]
                for ti, pi, _ in m["matched"]:
                    st["ttd"].append(
                        float(times[pred_runs[pi][0]] - times[true_runs[ti][0]])
                    )

    rows = []
    for (band_id, baseline), st in stats.items():
        conf = st["conf"]
        n_tp, n_fp, n_fn = st["event_tp"], st["event_fp"], st["event_fn"]
        ttd = st["ttd"]
        band = st["band"]
        by_suite = {
            k: safe_div(st["suite_correct"][k], st["suite_n"][k])
            for k in sorted(st["suite_correct"])
        }
        rows.append({
            "band_id": band_id,
            "band_low_c": float(band["low_c"]),
            "band_high_c": float(band["high_c"]),
            "baseline": baseline,
            "point_macro_f1": macro_f1_from_conf(conf),
            "outside_point_f1": outside_f1_from_conf(conf),
            "event_tp": n_tp,
            "event_fp": n_fp,
            "event_fn": n_fn,
            "event_precision": safe_div(n_tp, n_tp + n_fp),
            "event_recall": safe_div(n_tp, n_tp + n_fn),
            "event_f1": safe_div(2 * n_tp, 2 * n_tp + n_fp + n_fn),
            "false_alarms_per_30d": safe_div(n_fp, st["days"] / 30.0),
            "ttd_median_min": float(np.median(ttd)) if ttd else float("nan"),
            "ttd_iqr_min": float(np.percentile(ttd, 75) - np.percentile(ttd, 25))
            if ttd else float("nan"),
            "n_series": int(corpus.series.shape[0]),
            "by_suite_accuracy": json.dumps(by_suite),
        })
    detail = {
        "note": ("T1 ground truth is the latent band state; the observed "
                 "series is the only input. The threshold baseline is "
                 "therefore not tautological. Binary segmentation is used as a "
                 "change-point smoother, not as a supervised model."),
        "metric_note": ("Macro F1 and outside F1 are computed from a 3x3 "
                        "confusion matrix accumulated over all readings; no "
                        "per-reading prediction arrays are retained. Event "
                        "matching uses temporal IoU >= 0.5 on the observed "
                        "timestamp axis, with each run half-open at one "
                        "observed cadence."),
    }
    return pd.DataFrame(rows), detail


# ---------------------------------------------------------------------------
# T2 — custody-phase segmentation
# ---------------------------------------------------------------------------

PHASE_ORDER = [
    "pre_shipment_cold_store", "drayage", "sea_transit", "discharge",
    "port_storage", "inland_transport", "final_storage", "unknown",
]


def phase_labels_for_readings(g: pd.DataFrame, phases: pd.DataFrame) -> np.ndarray:
    p = phases.sort_values("start_idx")
    starts = p["start_idx"].to_numpy()
    ends = p["end_idx"].to_numpy()
    labels = p["phase_type"].to_numpy()
    idx = g["reading_index"].to_numpy()
    out = np.full(idx.shape, "unknown", dtype=object)
    if len(starts) == 0:
        return out
    pos = np.searchsorted(starts, idx, side="right") - 1
    valid = pos >= 0
    pos_clipped = np.clip(pos, 0, len(starts) - 1)
    valid &= (idx >= starts[pos_clipped]) & (idx <= ends[pos_clipped])
    out[valid] = labels[pos_clipped[valid]]
    return out


def t2_segments(values: np.ndarray) -> list[tuple[int, int]]:
    """Binary-segmentation change points for T2.

    Uses the vectorised binary segmentation in `binseg_segments`; exact PELT
    is too slow on the 17k-reading series. The penalty and the 6-reading
    (1 h at the 10-min cadence) minimum were chosen on the validation split.
    """
    n = len(values)
    if n < 6:
        return [(0, n - 1)]
    return binseg_segments(values, penalty_mult=2.0, min_size=6,
                           max_segments=40)


def t2_train_frame(corpus: Corpus) -> pd.DataFrame:
    rows = []
    for sid, srow in corpus.series.set_index("series_id").iterrows():
        if srow["suite"] == "real_like":
            continue
        g = corpus.series_readings(str(sid))
        if g.empty:
            continue
        ph = corpus.phases[corpus.phases["series_id"] == sid]
        if ph.empty:
            continue
        labels = phase_labels_for_readings(g, ph)
        vals = g["temp_c"].to_numpy(dtype=float)
        med = float(np.median(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        for _, p in ph.sort_values("start_idx").iterrows():
            mask = (g["reading_index"] >= p["start_idx"]) & (g["reading_index"] <= p["end_idx"])
            idx = np.where(mask.to_numpy())[0]
            if idx.size == 0:
                continue
            start, end = int(idx[0]), int(idx[-1])
            feat = segment_features(vals, start, end, int(srow["interval_min"]),
                                    float(srow["setpoint_c"]), med, sd, len(vals))
            feat.update({
                "series_id": str(sid),
                "split": srow["split"],
                "suite": srow["suite"],
                "phase_type": str(p["phase_type"]),
                "is_true_segment": True,
            })
            rows.append(feat)
    return pd.DataFrame(rows)


T2_FEATURE_COLS = [
    "duration_min", "n_readings", "mean", "sd", "min", "max", "range",
    "start_value", "end_value", "delta", "slope_per_hour",
    "mean_rel_setpoint", "mean_rel_median", "rel_sd", "position_frac",
]


def t2_fit(train: pd.DataFrame, baseline: str) -> dict:
    train = train.dropna(subset=["phase_type"]).copy()
    if baseline == "majority":
        return {"majority": train["phase_type"].value_counts().idxmax()}
    if baseline == "binseg_mean":
        phase_means = train.groupby("phase_type")["mean_rel_setpoint"].mean()
        return {"phase_means": phase_means}
    label_enc = LabelEncoder().fit(train["phase_type"])
    model = RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=2,
        random_state=20261206, n_jobs=-1, class_weight="balanced_subsample",
    )
    model.fit(train[T2_FEATURE_COLS].to_numpy(dtype=float),
              label_enc.transform(train["phase_type"]))
    model.set_params(n_jobs=1)
    return {"model": model, "label_enc": label_enc}


def t2_predict_one(vals: np.ndarray, srow: pd.Series, baseline: str,
                   fitted: dict) -> np.ndarray:
    n = len(vals)
    if baseline == "majority":
        segs = [(0, n - 1)]
        labels = [fitted["majority"]]
    else:
        segs = t2_segments(vals)
        med = float(np.median(vals))
        sd = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        feats = [
            segment_features(vals, a, b, int(srow["interval_min"]),
                             float(srow["setpoint_c"]), med, sd, n)
            for a, b in segs
        ]
        if baseline == "binseg_mean":
            phase_means = fitted["phase_means"]
            means = phase_means.to_numpy(dtype=float)
            labels = []
            for f in feats:
                j = int(np.argmin(np.abs(means - f["mean_rel_setpoint"])))
                labels.append(phase_means.index[j])
        else:
            X = pd.DataFrame(feats)[T2_FEATURE_COLS].to_numpy(dtype=float)
            proba = fitted["model"].predict_proba(X)
            labels = fitted["label_enc"].inverse_transform(
                np.argmax(proba, axis=1)
            ).tolist()
    pred = np.empty(n, dtype=object)
    for (a, b), lab in zip(segs, labels):
        pred[a:b + 1] = lab
    return pred


def evaluate_t2(corpus: Corpus) -> tuple[pd.DataFrame, dict]:
    train = t2_train_frame(corpus)
    train_split = train[train["split"] == "train"]
    if train_split.empty:
        train_split = train
    test_ids = corpus.series.loc[corpus.series["split"] == "test", "series_id"].tolist()
    if not test_ids:
        test_ids = corpus.series["series_id"].tolist()

    rows = []
    details = {}
    for baseline in ["majority", "binseg_mean", "binseg_rf"]:
        fitted = t2_fit(train_split, baseline)
        conf = np.zeros((len(PHASE_ORDER), len(PHASE_ORDER)), dtype=np.int64)
        b_tp = b_fp = b_fn = 0
        info_tp = info_total = subtle_tp = subtle_total = 0
        suite_b = {}
        n_readings = 0
        n_series = 0

        for sid in test_ids:
            sid = str(sid)
            srow = corpus.series_row(sid)
            if srow["suite"] == "real_like":
                continue
            g = corpus.series_readings(sid)
            if g.empty:
                continue
            vals = g["temp_c"].to_numpy(dtype=float)
            ph = corpus.phases[corpus.phases["series_id"] == sid]
            if ph.empty:
                continue
            true = phase_labels_for_readings(g, ph)
            pred = t2_predict_one(vals, srow, baseline, fitted)
            conf += confusion_matrix(true, pred, labels=PHASE_ORDER)
            n_readings += len(vals)
            n_series += 1

            tb = boundary_positions(true)
            pb = boundary_positions(pred)
            interval = float(srow["interval_min"])
            tol = max(int(round(120.0 / interval)), 3)
            m = match_boundaries(tb, pb, tol)
            b_tp += m["tp"]
            b_fp += m["fp"]
            b_fn += m["fn"]

            # Thermal visibility of each true transition: the absolute change
            # in the phase offset. A transition between two phases with almost
            # the same offset cannot be recovered from temperature alone.
            ph_sorted = ph.sort_values("start_idx")
            offsets = ph_sorted["temp_offset_c"].to_numpy(dtype=float)
            jumps = np.abs(np.diff(offsets)) if len(offsets) > 1 else np.array([])
            matched_true = {ti for ti, _, _ in m["matched"]}
            for ti in range(len(tb)):
                jump = float(jumps[ti]) if ti < len(jumps) else 0.0
                if jump >= 1.0:
                    info_total += 1
                    info_tp += int(ti in matched_true)
                else:
                    subtle_total += 1
                    subtle_tp += int(ti in matched_true)

            suite = str(srow["suite"])
            st = suite_b.setdefault(suite, {"tp": 0, "fp": 0, "fn": 0})
            st["tp"] += m["tp"]
            st["fp"] += m["fp"]
            st["fn"] += m["fn"]

        total = int(conf.sum())
        acc = safe_div(float(np.trace(conf)), total)
        macro = macro_f1_from_conf(conf)
        b_p = safe_div(b_tp, b_tp + b_fp)
        b_r = safe_div(b_tp, b_tp + b_fn)
        b_f1 = safe_div(2 * b_tp, 2 * b_tp + b_fp + b_fn)
        per_phase = {}
        for i, lab in enumerate(PHASE_ORDER):
            row_sum = int(conf[i, :].sum())
            per_phase[lab] = safe_div(float(conf[i, i]), row_sum) if row_sum else float("nan")
        by_suite = {
            k: safe_div(2 * v["tp"], 2 * v["tp"] + v["fp"] + v["fn"])
            for k, v in sorted(suite_b.items())
        }
        rows.append({
            "baseline": baseline,
            "n_readings": n_readings,
            "n_series": n_series,
            "point_accuracy": acc,
            "point_macro_f1": macro,
            "boundary_tp": b_tp,
            "boundary_fp": b_fp,
            "boundary_fn": b_fn,
            "boundary_precision": b_p,
            "boundary_recall": b_r,
            "boundary_f1": b_f1,
            "boundary_recall_informative": safe_div(info_tp, info_total),
            "boundary_recall_subtle": safe_div(subtle_tp, subtle_total),
            "n_informative_boundaries": int(info_total),
            "n_subtle_boundaries": int(subtle_total),
            "per_phase_recall": json.dumps(per_phase),
            "by_suite_boundary_f1": json.dumps(by_suite),
        })
        details[baseline] = {
            "note": "T2 uses offline binary segmentation and segment-level features; no future-window leakage in the features.",
            "train_segments": int(len(train_split)),
        }
    return pd.DataFrame(rows), details


# ---------------------------------------------------------------------------
# T3 — event classification with abstention
# ---------------------------------------------------------------------------

EVIDENCE_REQUIRED = {
    "door_opening": "door_log",
    "defrost_cycle": "door_log",
    "power_loss": "power_log",
    "sensor_drift": "calibration_record",
    "calibration_offset": "calibration_record",
    "logger_removal": "custody_log",
    "seal_failure": "door_log",
    "mixed": "multiple",
}

EVIDENCE_CAPS = {
    "device_only": set(),
    "device_plus_custody": {"custody_log"},
    "device_plus_power": {"power_log"},
    "full": {"custody_log", "power_log", "door_log", "calibration_record"},
}


def event_candidates(values: np.ndarray, interval_min: int) -> list[tuple[int, int]]:
    """Detect candidate event windows from a rolling-median residual."""
    n = len(values)
    if n < 4:
        return [(0, n - 1)]
    window = max(3, int(round(120.0 / interval_min)))  # 2 h
    if window % 2 == 0:
        window += 1
    baseline = median_filter(values, size=window, mode="nearest")
    residual = values - baseline
    # Two thresholds: a strong residual or a sustained moderate residual.
    thr = max(1.0, 0.6 * float(np.std(residual)))
    mask = np.abs(residual) > thr
    # Close short gaps.
    gap = max(1, int(round(30.0 / interval_min)))
    if gap > 1:
        mask = binary_closing(mask, structure=np.ones(2 * gap + 1, dtype=bool))
    labelled, n_lab = nd_label(mask)
    segs = []
    for i in range(1, n_lab + 1):
        idx = np.flatnonzero(labelled == i)
        if idx.size >= 2:
            segs.append((int(idx[0]), int(idx[-1])))
    if not segs:
        segs = [(0, n - 1)]
    return segs


def event_features(values: np.ndarray, start: int, end: int, interval_min: int,
                   series_sd: float) -> dict:
    seg = values[start:end + 1]
    n = len(values)
    t = np.arange(seg.size, dtype=float) * interval_min
    slope = float(np.polyfit(t, seg, 1)[0]) if seg.size >= 2 else 0.0
    med = float(np.median(values))
    return {
        "duration_min": float(seg.size * interval_min),
        "n_readings": int(seg.size),
        "peak_abs": float(np.max(np.abs(seg - med))),
        "mean_abs": float(np.mean(np.abs(seg - med))),
        "range": float(seg.max() - seg.min()),
        "sd": float(seg.std(ddof=1)) if seg.size > 1 else 0.0,
        "slope_per_hour": slope * 60.0,
        "start_rel": float(seg[0] - med),
        "end_rel": float(seg[-1] - med),
        "delta": float(seg[-1] - seg[0]),
        "position_frac": float(start / max(1, n - 1)),
        "rel_sd": float(seg.std(ddof=1) / series_sd) if seg.size > 1 and series_sd else 0.0,
    }


def event_training_frame(corpus: Corpus) -> pd.DataFrame:
    rows = []
    for sid, srow in corpus.series.set_index("series_id").iterrows():
        if srow["suite"] == "real_like":
            continue
        ev = corpus.events[corpus.events["series_id"] == sid]
        if ev.empty:
            continue
        g = corpus.series_readings(str(sid))
        if g.empty:
            continue
        vals = g["temp_c"].to_numpy(dtype=float)
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        for _, e in ev.iterrows():
            # Map event reading indices to row positions.
            idx = np.where((g["reading_index"] >= e["start_idx"]) &
                           (g["reading_index"] <= e["end_idx"]))[0]
            if idx.size == 0:
                continue
            start, end = int(idx[0]), int(idx[-1])
            f = event_features(vals, start, end, int(srow["interval_min"]), sd)
            f.update({
                "event_id": str(e["event_id"]),
                "series_id": str(sid),
                "split": srow["split"],
                "suite": srow["suite"],
                "event_type": str(e["event_type"]),
                "severity": str(e["severity"]),
                "phase_id": str(e.get("phase_id", "")),
                "evidence_profile": str(srow["evidence_profile"]),
                "difficulty": str(srow["difficulty"]),
            })
            rows.append(f)
    return pd.DataFrame(rows)


def t3_rule(f: dict) -> str:
    dur = f["duration_min"]
    peak = f["peak_abs"]
    slope = f["slope_per_hour"]
    if dur >= 6 * 60 and abs(slope) < 0.4 and peak >= 3:
        return "power_loss"
    if dur >= 12 * 60 and abs(slope) > 0.02:
        return "sensor_drift"
    if dur <= 60 and peak >= 2:
        return "door_opening"
    if dur <= 6 * 60 and peak >= 1:
        return "defrost_cycle"
    if dur >= 12 * 60:
        return "calibration_offset"
    return "door_opening"


T3_FEATURE_COLS = [
    "duration_min", "n_readings", "peak_abs", "mean_abs", "range", "sd",
    "slope_per_hour", "start_rel", "end_rel", "delta", "position_frac", "rel_sd",
]


def t3_fit(train: pd.DataFrame, val: pd.DataFrame) -> dict:
    """Fit the event classifier and calibrate its probabilities on validation."""
    train = train.dropna(subset=["event_type"]).copy()
    label_enc = LabelEncoder().fit(train["event_type"])
    base = RandomForestClassifier(
        n_estimators=400, max_depth=10, min_samples_leaf=2,
        random_state=20261206, n_jobs=-1, class_weight="balanced_subsample",
    )
    base.fit(train[T3_FEATURE_COLS].to_numpy(dtype=float),
             label_enc.transform(train["event_type"]))
    base.set_params(n_jobs=1)
    model = base
    calibrated = False
    val = val.dropna(subset=["event_type"]) if not val.empty else val
    if not val.empty and val["event_type"].nunique() > 1:
        try:
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.frozen import FrozenEstimator

            cal = CalibratedClassifierCV(FrozenEstimator(base),
                                         method="sigmoid")
            cal.fit(val[T3_FEATURE_COLS].to_numpy(dtype=float),
                    label_enc.transform(val["event_type"]))
            model = cal
            calibrated = True
        except Exception:
            model = base
    return {
        "model": model,
        "label_enc": label_enc,
        "majority": train["event_type"].value_counts().idxmax(),
        "calibrated": calibrated,
    }


def t3_predict_frame(frame: pd.DataFrame, baseline: str, fitted: dict,
                     threshold: float = 0.0) -> pd.DataFrame:
    X = frame[T3_FEATURE_COLS].to_numpy(dtype=float)
    if baseline == "majority":
        pred = np.full(len(frame), fitted["majority"], dtype=object)
        conf = np.ones(len(frame))
    elif baseline == "rule":
        feats = frame[T3_FEATURE_COLS].to_dict("records")
        pred = np.array([t3_rule(f) for f in feats], dtype=object)
        conf = np.ones(len(frame))
    else:
        proba = fitted["model"].predict_proba(X)
        classes = np.asarray(fitted["model"].classes_)
        idx = np.argmax(proba, axis=1)
        pred = np.asarray(
            fitted["label_enc"].inverse_transform(classes[idx]), dtype=object
        )
        conf = proba[np.arange(len(frame)), idx]

    abstain = np.zeros(len(frame), dtype=bool)
    if baseline == "rf_selective":
        abstain = conf < threshold
    elif baseline == "rf_evidence":
        caps = [EVIDENCE_CAPS.get(str(p), set())
                for p in frame["evidence_profile"]]
        for i, p in enumerate(pred):
            required = EVIDENCE_REQUIRED.get(str(p), "multiple")
            if required == "multiple":
                if not {"power_log", "door_log"} <= caps[i]:
                    abstain[i] = True
            elif required not in caps[i]:
                abstain[i] = True

    out = frame[["event_id", "series_id", "split", "suite", "event_type",
                 "severity", "evidence_profile", "phase_id"]].copy()
    out["baseline"] = baseline
    out["pred_event"] = np.where(abstain, "abstain", pred)
    out["confidence"] = conf
    out["abstain"] = abstain
    return out


def _ece(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n = max(1, len(conf))
    for i in range(bins):
        if i < bins - 1:
            mask = (conf >= edges[i]) & (conf < edges[i + 1])
        else:
            mask = (conf >= edges[i]) & (conf <= edges[i + 1])
        if not mask.any():
            continue
        ece += mask.sum() / n * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def _threshold_for_coverage(conf: np.ndarray, coverage: float) -> float:
    if len(conf) == 0:
        return 0.0
    return float(np.quantile(conf, 1.0 - coverage))


def evaluate_t3(corpus: Corpus) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    frame = event_training_frame(corpus)
    train = frame[frame["split"] == "train"]
    val = frame[frame["split"] == "val"]
    test = frame[frame["split"] == "test"]
    if train.empty:
        train = frame
    if val.empty:
        val = train
    if test.empty:
        test = frame

    fitted = t3_fit(train, val)
    # The selective threshold is chosen on validation to retain 80% coverage.
    val_forced = t3_predict_frame(val, "rf_forced", fitted)
    threshold = _threshold_for_coverage(
        val_forced["confidence"].to_numpy(dtype=float), coverage=0.80
    )

    baselines = ["majority", "rule", "rf_forced", "rf_selective", "rf_evidence"]
    preds = [t3_predict_frame(test, b, fitted, threshold=threshold)
             for b in baselines]
    pred = pd.concat(preds, ignore_index=True)

    rows = []
    for baseline, g in pred.groupby("baseline"):
        y_true = g["event_type"].to_numpy(dtype=object)
        y_pred = g["pred_event"].to_numpy(dtype=object)
        correct = (y_pred != "abstain") & (y_pred == y_true)
        abstain = g["abstain"].to_numpy(dtype=bool)
        conf = g["confidence"].to_numpy(dtype=float)
        forced = ~abstain
        labels = [x for x in sorted(set(y_true) | set(y_pred)) if x != "abstain"]
        macro = f1_score(y_true[forced], y_pred[forced], labels=labels,
                         average="macro", zero_division=0) if forced.any() else 0.0
        acc = float(correct[forced].mean()) if forced.any() else 0.0
        coverage = float(forced.mean())
        ece = _ece(conf[forced], correct[forced]) if forced.any() else float("nan")
        rc = risk_coverage(conf, correct, abstain)
        rows.append({
            "baseline": baseline,
            "n_events_eval": int(len(g)),
            "forced_accuracy": acc,
            "forced_macro_f1": macro,
            "coverage": coverage,
            "selective_accuracy": acc,
            "abstention_rate": 1.0 - coverage,
            "ece": ece,
            "selective_threshold": threshold if baseline == "rf_selective" else float("nan"),
            "risk_coverage": json.dumps(rc),
        })
    details = {
        "note": ("T3 is event-level: labelled event windows are the model input, "
                 "so detection error is isolated in T1. Accuracy uses exact event "
                 "labels. The selective threshold is chosen on validation at 80% "
                 "coverage; evidence-based abstention uses the record required by "
                 "the predicted event."),
        "train_events": int(len(train)),
        "val_events": int(len(val)),
        "test_events": int(len(test)),
        "calibrated": bool(fitted.get("calibrated", False)),
        "selective_threshold": threshold,
    }
    return pd.DataFrame(rows), details, pred


# ---------------------------------------------------------------------------
# T4 — linkage / orphan stress test
# ---------------------------------------------------------------------------

def t4_predict(r: pd.Series, baseline: str) -> str:
    bl_a, bl_b = norm_key(r["record_a_bl"]), norm_key(r["record_b_bl"])
    c_a, c_b = norm_key(r["record_a_container"]), norm_key(r["record_b_container"])
    i_a, i_b = norm_key(r["record_a_invoice"]), norm_key(r["record_b_invoice"])
    s_a, s_b = norm_key(r["record_a_supplier"]), norm_key(r["record_b_supplier"])
    bl_exact = bool(bl_a) and bl_a == bl_b
    bl_fuzzy = fuzzy_ratio(bl_a, bl_b)
    second = (bool(c_a) and c_a == c_b) or (bool(i_a) and i_a == i_b)
    supplier = bool(s_a) and s_a == s_b

    if baseline == "always_insufficient":
        return "insufficient"
    if baseline == "exact_bl":
        return "linked" if bl_exact else "no_link"
    if baseline == "fuzzy_bl":
        return "linked" if bl_fuzzy >= 0.9 else "no_link"
    if baseline == "two_key":
        return "linked" if (bl_exact and second) else "no_link"
    if baseline == "fuzzy_plus_second":
        # Link only when a near-match or exact B/L is corroborated by a second
        # identifier. 0.90 is the conventional SequenceMatcher threshold and
        # tolerates the one-character B/L typo in the hard positive cases.
        if bl_fuzzy >= 0.90 and second:
            return "linked"
        if bl_fuzzy >= 0.90 or bl_exact or supplier:
            return "insufficient"
        return "no_link"
    # rule_second_identifier: link only on two independent keys; abstain when
    # one key matches or the supplier agrees, so an orphan is not forced into
    # a no-link answer.
    if bl_exact and second:
        return "linked"
    if bl_exact or bl_fuzzy >= 0.9 or supplier:
        return "insufficient"
    return "no_link"


def evaluate_t4(corpus: Corpus) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    rows = []
    preds = []
    for baseline in ["always_insufficient", "exact_bl", "fuzzy_bl", "two_key",
                     "fuzzy_plus_second", "rule_second_identifier"]:
        for _, r in corpus.links.iterrows():
            pred = t4_predict(r, baseline)
            preds.append({
                "pair_id": r["pair_id"],
                "baseline": baseline,
                "true_link": bool(r["true_link"]),
                "true_status": r["link_status"],
                "pred_status": pred,
            })
            rows.append({
                "baseline": baseline,
                "true_link": bool(r["true_link"]),
                "true_status": r["link_status"],
                "pred_status": pred,
            })
    pred_df = pd.DataFrame(preds)
    df = pd.DataFrame(rows)
    out = []
    for baseline, g in df.groupby("baseline"):
        tp = int(((g["pred_status"] == "linked") & g["true_link"]).sum())
        fp = int(((g["pred_status"] == "linked") & ~g["true_link"]).sum())
        fn = int(((g["pred_status"] != "linked") & g["true_link"]).sum())
        tn = int(((g["pred_status"] != "linked") & ~g["true_link"]).sum())
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * tp, 2 * tp + fp + fn)
        false_link_rate = safe_div(fp, fp + tn)
        orphan_mask = g["true_status"] == "orphan"
        orphan_recall = float(g.loc[orphan_mask, "pred_status"].isin(
            ["orphan", "insufficient"]).mean()) if orphan_mask.any() else float("nan")
        insufficient_rate = float((g["pred_status"] == "insufficient").mean())
        accuracy = float((g["pred_status"] == g["true_status"]).mean())
        # Cost-weighted error: false link 10, missed link 1, unnecessary
        # abstention 0.2, wrong no_link 1.
        cost = 0.0
        for _, r in g.iterrows():
            if r["pred_status"] == "linked" and not r["true_link"]:
                cost += 10.0
            elif r["pred_status"] != "linked" and r["true_link"]:
                cost += 1.0
            elif r["pred_status"] == "insufficient" and r["true_status"] != "insufficient":
                cost += 0.2
            elif r["pred_status"] != r["true_status"]:
                cost += 1.0
        out.append({
            "baseline": baseline,
            "n_pairs": int(len(g)),
            "link_precision": precision,
            "link_recall": recall,
            "link_f1": f1,
            "false_link_rate": false_link_rate,
            "orphan_recall": orphan_recall,
            "insufficient_rate": insufficient_rate,
            "accuracy": accuracy,
            "cost_weighted_error": cost,
        })
    return pd.DataFrame(out), {"note": "T4 uses canonical key normalisation; near-match cases are the prefix traps."}, pred_df


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def write_markdown(results: dict, out_dir: Path) -> None:
    lines = [f"# EXCUR-Bench evaluation results v{VERSION}", ""]
    lines.append(f"**Corpus:** `{results['corpus']}`  ")
    lines.append(f"**Series:** {results['counts']['series']}  ")
    lines.append(f"**Readings:** {results['counts']['readings']}  ")
    lines.append(f"**Tasks:** {', '.join(results['tasks_run'])}\n")

    if "T1" in results:
        lines.append("## T1 — band-relative excursion segmentation\n")
        df = pd.DataFrame(results["T1"]["metrics"])
        lines.append("| Band | Baseline | Point macro F1 | Outside F1 | Event F1 | False alarms / 30d |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for _, r in df.iterrows():
            lines.append(
                f"| {r['band_id']} | {r['baseline']} | {r['point_macro_f1']:.3f} | "
                f"{r['outside_point_f1']:.3f} | {r['event_f1']:.3f} | "
                f"{r['false_alarms_per_30d']:.2f} |"
            )
        lines.append("")

    if "T2" in results:
        lines.append("## T2 — custody-phase segmentation\n")
        df = pd.DataFrame(results["T2"]["metrics"])
        lines.append("| Baseline | Point accuracy | Macro F1 | Boundary F1 | Recall, ≥1 °C transition | Recall, <1 °C transition |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for _, r in df.iterrows():
            lines.append(
                f"| {r['baseline']} | {r['point_accuracy']:.3f} | "
                f"{r['point_macro_f1']:.3f} | {r['boundary_f1']:.3f} | "
                f"{r.get('boundary_recall_informative', float('nan')):.3f} | "
                f"{r.get('boundary_recall_subtle', float('nan')):.3f} |"
            )
        lines.append("")

    if "T3" in results:
        lines.append("## T3 — event classification with abstention\n")
        df = pd.DataFrame(results["T3"]["metrics"])
        lines.append("| Baseline | n events | Forced accuracy | Forced macro F1 | Coverage | Selective accuracy | ECE |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for _, r in df.iterrows():
            lines.append(
                f"| {r['baseline']} | {r['n_events_eval']} | {r['forced_accuracy']:.3f} | "
                f"{r['forced_macro_f1']:.3f} | {r['coverage']:.3f} | "
                f"{r['selective_accuracy']:.3f} | {r.get('ece', float('nan')):.3f} |"
            )
        lines.append("")

    if "T4" in results:
        lines.append("## T4 — linkage / orphan stress test\n")
        df = pd.DataFrame(results["T4"]["metrics"])
        lines.append("| Baseline | Link precision | Link recall | Link F1 | False-link rate | Orphan recall | Cost |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for _, r in df.iterrows():
            lines.append(
                f"| {r['baseline']} | {r['link_precision']:.3f} | {r['link_recall']:.3f} | "
                f"{r['link_f1']:.3f} | {r['false_link_rate']:.3f} | "
                f"{r['orphan_recall']:.3f} | {r['cost_weighted_error']:.1f} |"
            )
        lines.append("")

    lines.append("## Reading the results\n")
    lines.append("These are baseline results on a synthetic corpus. They are not "
                 "estimates of field performance. The corpus is stratified, so "
                 "class counts reflect the design, not field prevalence. Report "
                 "them as benchmark baselines, not findings.")
    (out_dir / "results.md").write_text("\n".join(lines), encoding="utf-8")


def make_figures(results: dict, out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    if "T1" in results:
        df = pd.DataFrame(results["T1"]["metrics"])
        fig, ax = plt.subplots(figsize=(7, 3.5))
        for baseline, g in df.groupby("baseline"):
            ax.plot(range(len(g)), g["event_f1"], marker="o", label=baseline)
        ax.set_xticks(range(len(df["band_id"].unique())))
        ax.set_xticklabels(df["band_id"].unique(), rotation=15, ha="right", fontsize=7)
        ax.set_ylabel("Event F1")
        ax.set_title("T1 event-level F1 by band (SYNTHETIC)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(fig_dir / "t1_event_f1.png", dpi=180)
        plt.close(fig)

    if "T2" in results:
        df = pd.DataFrame(results["T2"]["metrics"])
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar(df["baseline"], df["boundary_f1"], color="#1f4e79")
        ax.set_ylabel("Boundary F1")
        ax.set_title("T2 boundary F1 (SYNTHETIC)")
        ax.tick_params(axis="x", rotation=15, labelsize=7)
        fig.tight_layout()
        fig.savefig(fig_dir / "t2_boundary_f1.png", dpi=180)
        plt.close(fig)

    if "T3" in results:
        df = pd.DataFrame(results["T3"]["metrics"])
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.scatter(df["coverage"], df["selective_accuracy"], s=40, color="#1f4e79")
        for _, r in df.iterrows():
            ax.annotate(r["baseline"], (r["coverage"], r["selective_accuracy"]),
                        fontsize=6, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("Coverage")
        ax.set_ylabel("Selective accuracy")
        ax.set_title("T3 risk-coverage summary (SYNTHETIC)")
        fig.tight_layout()
        fig.savefig(fig_dir / "t3_coverage_accuracy.png", dpi=180)
        plt.close(fig)

    if "T4" in results:
        df = pd.DataFrame(results["T4"]["metrics"])
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.scatter(df["false_link_rate"], df["link_recall"], s=40, color="#1f4e79")
        for _, r in df.iterrows():
            ax.annotate(r["baseline"], (r["false_link_rate"], r["link_recall"]),
                        fontsize=6, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("False-link rate")
        ax.set_ylabel("Link recall")
        ax.set_title("T4 false-link vs recall (SYNTHETIC)")
        fig.tight_layout()
        fig.savefig(fig_dir / "t4_false_link_recall.png", dpi=180)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--tasks", type=str, default="T1,T2,T3,T4")
    args = parser.parse_args()

    tasks = [t.strip().upper() for t in args.tasks.split(",") if t.strip()]
    corpus = Corpus.load(args.corpus)
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "harness_version": VERSION,
        "corpus": str(corpus.root),
        "tasks_run": tasks,
        "counts": {
            "series": int(len(corpus.series)),
            "readings": int(len(corpus.readings)),
            "events": int(len(corpus.events)),
            "phases": int(len(corpus.phases)),
            "links": int(len(corpus.links)),
        },
        "splits": corpus.series["split"].value_counts().to_dict(),
        "suites": corpus.series["suite"].value_counts().to_dict(),
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if "T1" in tasks:
            metrics, detail = evaluate_t1(corpus)
            metrics.to_csv(out_dir / "t1_metrics.csv", index=False)
            results["T1"] = {"metrics": metrics.to_dict(orient="records"), "detail": detail}
        if "T2" in tasks:
            metrics, detail = evaluate_t2(corpus)
            metrics.to_csv(out_dir / "t2_metrics.csv", index=False)
            results["T2"] = {"metrics": metrics.to_dict(orient="records"), "detail": detail}
        if "T3" in tasks:
            metrics, detail, pred = evaluate_t3(corpus)
            metrics.to_csv(out_dir / "t3_metrics.csv", index=False)
            pred.to_csv(out_dir / "t3_predictions.csv", index=False)
            results["T3"] = {"metrics": metrics.to_dict(orient="records"), "detail": detail}
        if "T4" in tasks:
            metrics, detail, pred = evaluate_t4(corpus)
            metrics.to_csv(out_dir / "t4_metrics.csv", index=False)
            pred.to_csv(out_dir / "t4_predictions.csv", index=False)
            results["T4"] = {"metrics": metrics.to_dict(orient="records"), "detail": detail}

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_markdown(results, out_dir)
    make_figures(results, out_dir)
    print(json.dumps({
        "out": str(out_dir),
        "tasks": tasks,
        "counts": results["counts"],
        "files": sorted(p.name for p in out_dir.iterdir() if p.is_file()),
    }, indent=2))


if __name__ == "__main__":
    main()
