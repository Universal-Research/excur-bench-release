#!/usr/bin/env python
"""EXCUR-Bench ablation and robustness harness v0.1.

This script is deliberately separate from ``eval_v0.1.py``. It imports the
baseline harness as a module, runs controlled ablations on the generated
corpus, and writes results to ``eval_v0.1/ablations``. It does not modify the
corpus or the main evaluation outputs.

Experiments
-----------
A1  T1 band sensitivity (tabulated from the full run)
A2  T1 sampling-interval sensitivity (10/20/30 min, paired series)
A3  T1 missingness sensitivity (random and block, 0-10%)
A4  T2 boundary-tolerance sensitivity (1/2/3 h) and custody-profile breakdown
A5  T3 selective-coverage sensitivity (70/80/90%) and per-class calibration
A6  T4 fuzzy-threshold and cost-weight sensitivity
A7  OOD views: T1 by setpoint/duration, T2 by custody profile,
    T3 leave-one-fault-out

Usage:
    python code/ablation_v0.1.py --experiments A1,A2,A3
    python code/ablation_v0.1.py --experiments all
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

CODE_DIR = Path(__file__).resolve().parent
WORKSPACE = CODE_DIR.parent
DLI_DIR = CODE_DIR.parent
DEFAULT_CORPUS = DLI_DIR / "generated" / "corpus_v0.1"
DEFAULT_EVAL = DLI_DIR / "eval_v0.1" / "full"
DEFAULT_OUT = DLI_DIR / "eval_v0.1" / "ablations"
EVAL_PATH = CODE_DIR / "eval_v0.1.py"

VERSION = "0.1.1"
BAND_USER = {"band_id": "BAND-USER", "low_c": -20.0, "high_c": -18.0}


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("excur_eval_v01", EVAL_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {EVAL_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ev = _load_eval_module()


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def stable_seed(*parts: Any) -> int:
    h = hashlib.sha256(":".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return int(h[:16], 16) % (2**32 - 1)


def band_dicts(corpus: ev.Corpus) -> list[dict]:
    bands = corpus.bands.copy()
    keep = ["BAND-USER", "BAND-CONTRACTUAL", "BAND-SHIFT-LOW", "BAND-SHIFT-HIGH"]
    return bands[bands["band_id"].isin(keep)].to_dict("records")


def predict_t1(values: np.ndarray, low: float, high: float, baseline: str,
               binseg_parts: list[tuple[int, int, float]] | None = None) -> np.ndarray:
    if baseline == "threshold":
        return ev.t1_predict_threshold(values, low, high)
    if baseline == "median5":
        return ev.t1_predict_median(values, low, high, 5)
    if baseline == "hysteresis":
        return ev.t1_predict_hysteresis(values, low, high)
    if baseline == "runlength":
        return ev.t1_predict_runlength(values, low, high, min_len=3)
    if baseline == "binseg":
        parts = binseg_parts if binseg_parts is not None else ev.t1_binseg_segments(values)
        return ev.t1_states_from_segments(parts, len(values), low, high)
    raise ValueError(f"unknown T1 baseline: {baseline}")


def match_runs_time(
    true_runs: list[tuple[int, int, str]],
    pred_runs: list[tuple[int, int, str]],
    times: np.ndarray,
    base_interval_min: float,
    min_iou: float = 0.5,
) -> dict:
    """Match runs by time overlap rather than row overlap.

    Missingness makes the retained rows irregular; row-index IoU would
    understate event duration. A run is half-open [start, end + one cadence).
    """
    if len(true_runs) == 0 and len(pred_runs) == 0:
        return {"tp": 0, "fp": 0, "fn": 0, "matched": []}
    dt = float(np.median(np.diff(times))) if len(times) > 1 else base_interval_min
    dt = max(dt, 1e-9)

    def interval(run: tuple[int, int, str]) -> tuple[float, float, str]:
        s, e, lab = run
        return float(times[s]), float(times[e]) + dt, lab

    ti = [interval(r) for r in true_runs]
    pi = [interval(r) for r in pred_runs]
    candidates = []
    for a, (sa, ea, la) in enumerate(ti):
        for b, (sb, eb, lb) in enumerate(pi):
            if la != lb:
                continue
            inter = max(0.0, min(ea, eb) - max(sa, sb))
            union = max(ea, eb) - min(sa, sb)
            if union <= 0:
                continue
            iou = inter / union
            if iou >= min_iou:
                candidates.append((iou, a, b))
    candidates.sort(reverse=True)
    used_t, used_p, matched = set(), set(), []
    for iou, a, b in candidates:
        if a in used_t or b in used_p:
            continue
        used_t.add(a)
        used_p.add(b)
        matched.append((a, b, iou))
    tp = len(matched)
    return {
        "tp": tp,
        "fp": len(pred_runs) - tp,
        "fn": len(true_runs) - tp,
        "matched": matched,
    }


def summarize_t1(rows: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    out = []
    for keys, g in rows.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        tp = int(g["event_tp"].sum())
        fp = int(g["event_fp"].sum())
        fn = int(g["event_fn"].sum())
        days = float(g["days"].sum())
        rec = {c: v for c, v in zip(group_cols, keys)}
        rec.update({
            "n_series": int(g["series_id"].nunique()),
            "event_tp": tp,
            "event_fp": fp,
            "event_fn": fn,
            "event_precision": ev.safe_div(tp, tp + fp),
            "event_recall": ev.safe_div(tp, tp + fn),
            "event_f1": ev.safe_div(2 * tp, 2 * tp + fp + fn),
            "n_true_events": int(g["n_true_events"].sum()),
            "n_pred_events": int(g["n_pred_events"].sum()),
            "false_alarms_per_30d": ev.safe_div(fp, days / 30.0),
            "point_macro_f1_mean": float(g["point_macro_f1"].mean()),
            "outside_point_f1_mean": float(g["outside_point_f1"].mean()),
        })
        out.append(rec)
    return pd.DataFrame(out)


def evaluate_t1_series(
    corpus: ev.Corpus,
    series_ids: list[str],
    bands: list[dict],
    baselines: list[str],
    transform: Callable[[str, pd.DataFrame], pd.DataFrame] | None = None,
    time_iou: bool = False,
) -> pd.DataFrame:
    rows: list[dict] = []
    for sid in series_ids:
        srow = corpus.series_row(sid)
        g = corpus.series_readings(sid)
        if g.empty:
            continue
        if transform is not None:
            g = transform(sid, g)
            if g.empty or len(g) < 4:
                continue
        vals = g["temp_c"].to_numpy(dtype=float)
        latent = (g["latent_temp_c"].to_numpy(dtype=float)
                  if "latent_temp_c" in g.columns else vals)
        times = g["timestamp_rel_min"].to_numpy(dtype=float)
        interval = float(srow["interval_min"])
        if len(times) > 1:
            interval = float(np.median(np.diff(times)))
        days = float(srow["duration_days"])
        binseg_parts = ev.t1_binseg_segments(vals) if "binseg" in baselines else None
        for band in bands:
            low, high = float(band["low_c"]), float(band["high_c"])
            true_state = ev.state_array(latent, low, high)
            true_runs = ev.runs_from_states(true_state)
            for baseline in baselines:
                pred_state = predict_t1(vals, low, high, baseline, binseg_parts)
                conf = ev.state_confusion(true_state, pred_state)
                pred_runs = ev.runs_from_states(pred_state)
                if time_iou:
                    m = match_runs_time(true_runs, pred_runs, times, interval)
                else:
                    m = ev.match_runs(true_runs, pred_runs, min_iou=0.5)
                tp, fp, fn = m["tp"], m["fp"], m["fn"]
                rows.append({
                    "series_id": sid,
                    "suite": str(srow["suite"]),
                    "setpoint_c": float(srow["setpoint_c"]),
                    "custody_profile": str(srow["custody_profile"]),
                    "duration_days": days,
                    "interval_min": interval,
                    "missing_pct": float(srow["missing_pct"]),
                    "n_readings": int(len(vals)),
                    "band_id": str(band["band_id"]),
                    "baseline": baseline,
                    "point_macro_f1": ev.macro_f1_from_conf(conf),
                    "outside_point_f1": ev.outside_f1_from_conf(conf),
                    "event_tp": int(tp),
                    "event_fp": int(fp),
                    "event_fn": int(fn),
                    "event_f1": ev.safe_div(2 * tp, 2 * tp + fp + fn),
                    "n_true_events": int(len(true_runs)),
                    "n_pred_events": int(len(pred_runs)),
                    "days": days,
                })
    return pd.DataFrame(rows)


def table_markdown(df: pd.DataFrame, cols: list[str], float_cols: list[str] | None = None) -> list[str]:
    float_cols = float_cols or []
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in float_cols and isinstance(v, (float, np.floating)):
                cells.append(f"{v:.3f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


# ---------------------------------------------------------------------------
# A1 - band sensitivity
# ---------------------------------------------------------------------------

def run_a1(eval_dir: Path, out_dir: Path) -> pd.DataFrame:
    src = eval_dir / "t1_metrics.csv"
    df = pd.read_csv(src)
    keep = ["BAND-USER", "BAND-CONTRACTUAL", "BAND-SHIFT-LOW", "BAND-SHIFT-HIGH"]
    df = df[df["band_id"].isin(keep)].copy()
    order = ["threshold", "hysteresis", "runlength", "median5", "binseg"]
    df["baseline"] = pd.Categorical(df["baseline"], categories=order, ordered=True)
    df = df.sort_values(["baseline", "band_id"])
    out = df[["band_id", "band_low_c", "band_high_c", "baseline",
              "point_macro_f1", "outside_point_f1", "event_f1",
              "false_alarms_per_30d", "event_precision", "event_recall"]].copy()
    out.to_csv(out_dir / "a1_band_sensitivity.csv", index=False)
    spread = (df.groupby("baseline", observed=True)["event_f1"]
              .agg(["min", "max", "mean"]).reset_index())
    spread["range"] = spread["max"] - spread["min"]
    spread.to_csv(out_dir / "a1_band_spread.csv", index=False)
    return out


# ---------------------------------------------------------------------------
# A2 - sampling interval
# ---------------------------------------------------------------------------

def run_a2(corpus: ev.Corpus, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = corpus.series[(corpus.series["split"] == "test")
                         & (corpus.series["suite"] == "A")
                         & (corpus.series["interval_min"] == 10)
                         & (corpus.series["missing_pct"] == 0)]["series_id"].tolist()
    bands = [BAND_USER]
    baselines = ["threshold", "median5", "hysteresis"]
    all_rows = []
    for factor, label in [(1, 10), (2, 20), (3, 30)]:
        def transform(sid: str, g: pd.DataFrame, k: int = factor) -> pd.DataFrame:
            return g.iloc[::k].reset_index(drop=True)
        df = evaluate_t1_series(corpus, base, bands, baselines,
                                transform=transform, time_iou=True)
        df["condition"] = f"{label} min"
        df["target_interval_min"] = label
        all_rows.append(df)
    rows = pd.concat(all_rows, ignore_index=True)
    rows.to_csv(out_dir / "a2_interval_series.csv", index=False)
    summary = summarize_t1(rows, ["target_interval_min", "baseline"])
    summary.to_csv(out_dir / "a2_interval_summary.csv", index=False)
    return rows, summary


# ---------------------------------------------------------------------------
# A3 - missingness
# ---------------------------------------------------------------------------

def _drop_random(g: pd.DataFrame, rate: float, seed: int) -> pd.DataFrame:
    n = len(g)
    if rate <= 0:
        return g.reset_index(drop=True)
    k = int(round(rate * n))
    if k <= 0:
        return g.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    keep = np.ones(n, dtype=bool)
    drop = rng.choice(n, size=k, replace=False)
    keep[drop] = False
    return g.iloc[np.flatnonzero(keep)].reset_index(drop=True)


def _drop_blocks(g: pd.DataFrame, rate: float, seed: int, n_blocks: int = 10) -> pd.DataFrame:
    n = len(g)
    if rate <= 0:
        return g.reset_index(drop=True)
    k = int(round(rate * n))
    if k <= 0:
        return g.reset_index(drop=True)
    block_len = max(1, int(round(k / n_blocks)))
    rng = np.random.default_rng(seed)
    keep = np.ones(n, dtype=bool)
    # Evenly spaced blocks with jitter, avoiding overlap.
    stride = max(block_len + 1, n // n_blocks)
    for b in range(n_blocks):
        start = b * stride + int(rng.integers(0, max(1, stride - block_len)))
        end = min(n, start + block_len)
        keep[start:end] = False
    # If we removed too few, top up randomly; if too many, restore randomly.
    removed = int((~keep).sum())
    if removed < k:
        candidates = np.flatnonzero(keep)
        extra = rng.choice(candidates, size=min(k - removed, len(candidates)), replace=False)
        keep[extra] = False
    elif removed > k:
        candidates = np.flatnonzero(~keep)
        restore = rng.choice(candidates, size=min(removed - k, len(candidates)), replace=False)
        keep[restore] = True
    return g.iloc[np.flatnonzero(keep)].reset_index(drop=True)


def run_a3(corpus: ev.Corpus, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = corpus.series[(corpus.series["split"] == "test")
                         & (corpus.series["suite"] == "A")
                         & (corpus.series["interval_min"] == 10)
                         & (corpus.series["missing_pct"] == 0)]["series_id"].tolist()
    bands = [BAND_USER]
    baselines = ["threshold", "median5", "hysteresis"]
    all_rows = []
    conditions = [("none", 0.0)]
    for mode in ["random", "block"]:
        for rate in [0.02, 0.05, 0.10]:
            conditions.append((mode, rate))
    for mode, rate in conditions:
        def transform(sid: str, g: pd.DataFrame, mode: str = mode, rate: float = rate) -> pd.DataFrame:
            if rate <= 0:
                return g.reset_index(drop=True)
            seed = stable_seed("A3", sid, mode, rate)
            if mode == "random":
                return _drop_random(g, rate, seed)
            return _drop_blocks(g, rate, seed)
        df = evaluate_t1_series(corpus, base, bands, baselines,
                                transform=transform, time_iou=True)
        df["missing_mode"] = mode
        df["missing_target"] = rate
        all_rows.append(df)
    rows = pd.concat(all_rows, ignore_index=True)
    rows.to_csv(out_dir / "a3_missingness_series.csv", index=False)
    summary = summarize_t1(rows, ["missing_mode", "missing_target", "baseline"])
    summary.to_csv(out_dir / "a3_missingness_summary.csv", index=False)
    return rows, summary


# ---------------------------------------------------------------------------
# A6 - T4 threshold and cost sensitivity
# ---------------------------------------------------------------------------

def t4_predict_threshold(r: pd.Series, baseline: str, fuzzy_thr: float = 0.90) -> str:
    bl_a, bl_b = ev.norm_key(r["record_a_bl"]), ev.norm_key(r["record_b_bl"])
    c_a, c_b = ev.norm_key(r["record_a_container"]), ev.norm_key(r["record_b_container"])
    i_a, i_b = ev.norm_key(r["record_a_invoice"]), ev.norm_key(r["record_b_invoice"])
    s_a, s_b = ev.norm_key(r["record_a_supplier"]), ev.norm_key(r["record_b_supplier"])
    bl_exact = bool(bl_a) and bl_a == bl_b
    bl_fuzzy = ev.fuzzy_ratio(bl_a, bl_b)
    second = (bool(c_a) and c_a == c_b) or (bool(i_a) and i_a == i_b)
    supplier = bool(s_a) and s_a == s_b

    if baseline == "fuzzy_bl":
        return "linked" if bl_fuzzy >= fuzzy_thr else "no_link"
    if baseline == "fuzzy_plus_second":
        if bl_fuzzy >= fuzzy_thr and second:
            return "linked"
        if bl_fuzzy >= fuzzy_thr or bl_exact or supplier:
            return "insufficient"
        return "no_link"
    if baseline == "rule_second_identifier":
        if bl_exact and second:
            return "linked"
        if bl_exact or bl_fuzzy >= fuzzy_thr or supplier:
            return "insufficient"
        return "no_link"
    raise ValueError(f"unknown T4 baseline: {baseline}")


def t4_metrics(df: pd.DataFrame, false_link_weight: float = 10.0,
               missed_link_weight: float = 1.0,
               abstention_weight: float = 0.2,
               wrong_nonlink_weight: float = 1.0) -> dict:
    tp = int(((df["pred_status"] == "linked") & df["true_link"]).sum())
    fp = int(((df["pred_status"] == "linked") & ~df["true_link"]).sum())
    fn = int(((df["pred_status"] != "linked") & df["true_link"]).sum())
    tn = int(((df["pred_status"] != "linked") & ~df["true_link"]).sum())
    orphan_mask = df["true_status"] == "orphan"
    orphan_recall = (float(df.loc[orphan_mask, "pred_status"].isin(
        ["orphan", "insufficient"]).mean()) if orphan_mask.any() else float("nan"))
    cost = 0.0
    for _, r in df.iterrows():
        if r["pred_status"] == "linked" and not r["true_link"]:
            cost += false_link_weight
        elif r["pred_status"] != "linked" and r["true_link"]:
            cost += missed_link_weight
        elif r["pred_status"] == "insufficient" and r["true_status"] != "insufficient":
            cost += abstention_weight
        elif r["pred_status"] != r["true_status"]:
            cost += wrong_nonlink_weight
    return {
        "n_pairs": int(len(df)),
        "link_precision": ev.safe_div(tp, tp + fp),
        "link_recall": ev.safe_div(tp, tp + fn),
        "link_f1": ev.safe_div(2 * tp, 2 * tp + fp + fn),
        "false_link_rate": ev.safe_div(fp, fp + tn),
        "orphan_recall": orphan_recall,
        "insufficient_rate": float((df["pred_status"] == "insufficient").mean()),
        "accuracy": float((df["pred_status"] == df["true_status"]).mean()),
        "cost_weighted_error": cost,
    }


def run_a6(corpus: ev.Corpus, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    thresholds = [round(x, 2) for x in np.arange(0.80, 0.991, 0.01)]
    rows = []
    for thr in thresholds:
        for baseline in ["fuzzy_bl", "fuzzy_plus_second", "rule_second_identifier"]:
            pred = []
            for _, r in corpus.links.iterrows():
                pred.append({
                    "true_link": bool(r["true_link"]),
                    "true_status": r["link_status"],
                    "pred_status": t4_predict_threshold(r, baseline, thr),
                })
            m = t4_metrics(pd.DataFrame(pred))
            m.update({"baseline": baseline, "fuzzy_threshold": thr})
            rows.append(m)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "a6_t4_threshold.csv", index=False)

    # Cost sensitivity for the default best baseline.
    cost_rows = []
    for weight in [1.0, 2.0, 5.0, 10.0, 20.0]:
        pred = []
        for _, r in corpus.links.iterrows():
            pred.append({
                "true_link": bool(r["true_link"]),
                "true_status": r["link_status"],
                "pred_status": t4_predict_threshold(r, "fuzzy_plus_second", 0.90),
            })
        m = t4_metrics(pd.DataFrame(pred), false_link_weight=weight)
        m["false_link_weight"] = weight
        cost_rows.append(m)
    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(out_dir / "a6_t4_cost.csv", index=False)

    # Breakdown at the default threshold.
    detail_rows = []
    for status, g in corpus.links.groupby("link_status"):
        pred = []
        for _, r in g.iterrows():
            pred.append({
                "true_link": bool(r["true_link"]),
                "true_status": r["link_status"],
                "pred_status": t4_predict_threshold(r, "fuzzy_plus_second", 0.90),
            })
        m = t4_metrics(pd.DataFrame(pred))
        m["true_status"] = status
        detail_rows.append(m)
    detail_df = pd.DataFrame(detail_rows)
    detail_df.to_csv(out_dir / "a6_t4_by_status.csv", index=False)
    return df, cost_df, detail_df


# ---------------------------------------------------------------------------
# A4 - T2 boundary tolerance and custody-profile breakdown
# ---------------------------------------------------------------------------

def run_a4(corpus: ev.Corpus, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = ev.t2_train_frame(corpus)
    train_split = train[train["split"] == "train"]
    if train_split.empty:
        train_split = train
    test_ids = corpus.series.loc[
        (corpus.series["split"] == "test")
        & (corpus.series["suite"] != "real_like"), "series_id"
    ].tolist()

    rows = []
    custody_rows = []
    for baseline in ["binseg_mean", "binseg_rf"]:
        fitted = ev.t2_fit(train_split, baseline)
        per_series = []
        for sid in test_ids:
            sid = str(sid)
            srow = corpus.series_row(sid)
            g = corpus.series_readings(sid)
            ph = corpus.phases[corpus.phases["series_id"] == sid]
            if g.empty or ph.empty:
                continue
            vals = g["temp_c"].to_numpy(dtype=float)
            true = ev.phase_labels_for_readings(g, ph)
            pred = ev.t2_predict_one(vals, srow, baseline, fitted)
            tb = ev.boundary_positions(true)
            pb = ev.boundary_positions(pred)
            ph_sorted = ph.sort_values("start_idx")
            offsets = ph_sorted["temp_offset_c"].to_numpy(dtype=float)
            jumps = np.abs(np.diff(offsets)) if len(offsets) > 1 else np.array([])
            per_series.append({
                "series_id": sid,
                "interval_min": float(srow["interval_min"]),
                "custody_profile": str(srow["custody_profile"]),
                "suite": str(srow["suite"]),
                "true": tb,
                "pred": pb,
                "jumps": jumps,
            })

        for tol_min in [60, 120, 180]:
            tp = fp = fn = 0
            info_tp = info_total = subtle_tp = subtle_total = 0
            custody = {}
            for rec in per_series:
                tolerance = max(int(round(tol_min / rec["interval_min"])), 3)
                m = ev.match_boundaries(rec["true"], rec["pred"], tolerance)
                tp += m["tp"]
                fp += m["fp"]
                fn += m["fn"]
                matched_true = {ti for ti, _, _ in m["matched"]}
                jumps = rec["jumps"]
                for ti in range(len(rec["true"])):
                    jump = float(jumps[ti]) if ti < len(jumps) else 0.0
                    if jump >= 1.0:
                        info_total += 1
                        info_tp += int(ti in matched_true)
                    else:
                        subtle_total += 1
                        subtle_tp += int(ti in matched_true)
                st = custody.setdefault(rec["custody_profile"], {"tp": 0, "fp": 0, "fn": 0})
                st["tp"] += m["tp"]
                st["fp"] += m["fp"]
                st["fn"] += m["fn"]
            rows.append({
                "baseline": baseline,
                "tolerance_min": tol_min,
                "n_series": len(per_series),
                "boundary_tp": tp,
                "boundary_fp": fp,
                "boundary_fn": fn,
                "boundary_precision": ev.safe_div(tp, tp + fp),
                "boundary_recall": ev.safe_div(tp, tp + fn),
                "boundary_f1": ev.safe_div(2 * tp, 2 * tp + fp + fn),
                "boundary_recall_informative": ev.safe_div(info_tp, info_total),
                "boundary_recall_subtle": ev.safe_div(subtle_tp, subtle_total),
                "n_informative_boundaries": int(info_total),
                "n_subtle_boundaries": int(subtle_total),
            })
            if tol_min == 120:
                for profile, st in sorted(custody.items()):
                    custody_rows.append({
                        "baseline": baseline,
                        "custody_profile": profile,
                        "tolerance_min": tol_min,
                        "n_series": sum(1 for r in per_series if r["custody_profile"] == profile),
                        "boundary_f1": ev.safe_div(2 * st["tp"], 2 * st["tp"] + st["fp"] + st["fn"]),
                        "boundary_precision": ev.safe_div(st["tp"], st["tp"] + st["fp"]),
                        "boundary_recall": ev.safe_div(st["tp"], st["tp"] + st["fn"]),
                    })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "a4_t2_tolerance.csv", index=False)
    cust = pd.DataFrame(custody_rows)
    cust.to_csv(out_dir / "a4_t2_by_custody.csv", index=False)
    return df, cust


# ---------------------------------------------------------------------------
# A5 - T3 selective coverage and calibration
# ---------------------------------------------------------------------------

def _t3_metrics(g: pd.DataFrame) -> dict:
    y_true = g["event_type"].to_numpy(dtype=object)
    y_pred = g["pred_event"].to_numpy(dtype=object)
    abstain = g["abstain"].to_numpy(dtype=bool)
    correct = (y_pred != "abstain") & (y_pred == y_true)
    forced = ~abstain
    conf = g["confidence"].to_numpy(dtype=float)
    labels = [x for x in sorted(set(y_true) | set(y_pred)) if x != "abstain"]
    macro = (f1_score(y_true[forced], y_pred[forced], labels=labels,
                       average="macro", zero_division=0) if forced.any() else 0.0)
    return {
        "n_events": int(len(g)),
        "coverage": float(forced.mean()),
        "selective_accuracy": float(correct[forced].mean()) if forced.any() else float("nan"),
        "forced_macro_f1": macro,
        "ece": ev._ece(conf[forced], correct[forced]) if forced.any() else float("nan"),
        "mean_confidence": float(conf[forced].mean()) if forced.any() else float("nan"),
    }


def run_a5(corpus: ev.Corpus, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = ev.event_training_frame(corpus)
    train = frame[frame["split"] == "train"]
    val = frame[frame["split"] == "val"]
    test = frame[frame["split"] == "test"]
    if train.empty:
        train = frame
    if val.empty:
        val = train
    if test.empty:
        test = frame
    fitted = ev.t3_fit(train, val)

    val_forced = ev.t3_predict_frame(val, "rf_forced", fitted)
    rows = []
    for target in [0.70, 0.80, 0.90]:
        thr = ev._threshold_for_coverage(
            val_forced["confidence"].to_numpy(dtype=float), target
        )
        pred = ev.t3_predict_frame(test, "rf_selective", fitted, threshold=thr)
        m = _t3_metrics(pred)
        m.update({"coverage_target": target, "selective_threshold": thr})
        rows.append(m)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "a5_t3_coverage.csv", index=False)

    # Per-class behaviour: forced accuracy and selective coverage/accuracy.
    forced = ev.t3_predict_frame(test, "rf_forced", fitted)
    thr80 = ev._threshold_for_coverage(
        val_forced["confidence"].to_numpy(dtype=float), 0.80
    )
    selective = ev.t3_predict_frame(test, "rf_selective", fitted, threshold=thr80)
    class_rows = []
    for cls in sorted(test["event_type"].unique()):
        f = forced[forced["event_type"] == cls]
        s = selective[selective["event_type"] == cls]
        class_rows.append({
            "event_type": cls,
            "n_events": int(len(f)),
            "rf_forced_accuracy": float((f["pred_event"] == f["event_type"]).mean()),
            "rf_forced_mean_confidence": float(f["confidence"].mean()),
            "rf_selective_coverage": float((~s["abstain"]).mean()),
            "rf_selective_accuracy": (float((s.loc[~s["abstain"], "pred_event"]
                                             == s.loc[~s["abstain"], "event_type"]).mean())
                                       if (~s["abstain"]).any() else float("nan")),
        })
    class_df = pd.DataFrame(class_rows)
    class_df.to_csv(out_dir / "a5_t3_by_class.csv", index=False)

    # Evidence-profile behaviour: the evidence policy and the 80% selective policy.
    evidence = ev.t3_predict_frame(test, "rf_evidence", fitted)
    ev_rows = []
    for baseline, g in [("rf_evidence", evidence), ("rf_selective_80", selective)]:
        for profile, sub in g.groupby("evidence_profile"):
            m = _t3_metrics(sub)
            m.update({"baseline": baseline, "evidence_profile": profile})
            ev_rows.append(m)
    ev_df = pd.DataFrame(ev_rows)
    ev_df.to_csv(out_dir / "a5_t3_by_evidence.csv", index=False)
    return df, class_df, ev_df


# ---------------------------------------------------------------------------
# A7 - OOD views
# ---------------------------------------------------------------------------

def run_a7a(corpus: ev.Corpus, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    test_ids = corpus.series.loc[corpus.series["split"] == "test", "series_id"].tolist()
    rows = evaluate_t1_series(
        corpus, [str(x) for x in test_ids], [BAND_USER],
        ["threshold", "median5", "hysteresis"], time_iou=True,
    )
    rows.to_csv(out_dir / "a7_t1_test_series.csv", index=False)
    unique = rows.drop_duplicates("series_id")[["series_id", "duration_days"]].copy()
    unique["duration_quartile"] = pd.qcut(
        unique["duration_days"], 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop"
    )
    qmap = dict(zip(unique["series_id"], unique["duration_quartile"].astype(str)))
    rows["duration_quartile"] = rows["series_id"].map(qmap)
    rows["missing_bin"] = pd.cut(
        rows["missing_pct"], [-0.01, 0.0, 2.0, 5.0],
        labels=["0%", "0-2%", "2-5%"], include_lowest=True,
    ).astype(str)
    by_setpoint = summarize_t1(rows, ["setpoint_c", "baseline"])
    by_duration = summarize_t1(rows, ["duration_quartile", "baseline"])
    by_suite = summarize_t1(rows, ["suite", "baseline"])
    by_setpoint.to_csv(out_dir / "a7_t1_by_setpoint.csv", index=False)
    by_duration.to_csv(out_dir / "a7_t1_by_duration.csv", index=False)
    by_suite.to_csv(out_dir / "a7_t1_by_suite.csv", index=False)
    return by_setpoint, by_duration, by_suite


def run_a7b(corpus: ev.Corpus, out_dir: Path) -> pd.DataFrame:
    frame = ev.event_training_frame(corpus)
    train = frame[frame["split"] == "train"]
    val = frame[frame["split"] == "val"]
    test = frame[frame["split"] == "test"]
    if train.empty:
        train = frame
    if val.empty:
        val = train
    if test.empty:
        test = frame

    rows = []
    faults = sorted(frame["event_type"].dropna().unique())
    for fault in faults:
        tr = train[train["event_type"] != fault]
        va = val[val["event_type"] != fault]
        te = test[test["event_type"] == fault]
        if te.empty or tr["event_type"].nunique() < 2:
            continue
        fitted = ev.t3_fit(tr, va if not va.empty else tr)
        val_forced = ev.t3_predict_frame(va if not va.empty else tr, "rf_forced", fitted)
        thr = ev._threshold_for_coverage(
            val_forced["confidence"].to_numpy(dtype=float), 0.80
        )
        forced = ev.t3_predict_frame(te, "rf_forced", fitted)
        selective = ev.t3_predict_frame(te, "rf_selective", fitted, threshold=thr)

        X = te[ev.T3_FEATURE_COLS].to_numpy(dtype=float)
        proba = fitted["model"].predict_proba(X)
        classes = np.asarray(fitted["model"].classes_)
        labels = np.asarray(fitted["label_enc"].inverse_transform(classes), dtype=object)
        top1 = labels[np.argmax(proba, axis=1)]
        true = te["event_type"].to_numpy(dtype=object)
        # The held-out class is absent from the training label set, so forced
        # accuracy is zero by construction. The informative signals are the
        # confidence the closed-set model assigns to the unseen class and
        # whether the selective policy answers anyway.
        rows.append({
            "held_out_fault": fault,
            "n_events": int(len(te)),
            "n_train_classes": int(tr["event_type"].nunique()),
            "forced_accuracy": float((top1 == true).mean()),
            "mean_confidence": float(proba.max(axis=1).mean()),
            "selective_threshold": thr,
            "selective_coverage": float((~selective["abstain"]).mean()),
            "abstention_rate": float(selective["abstain"].mean()),
            "selective_accuracy": (float((selective.loc[~selective["abstain"], "pred_event"]
                                          == selective.loc[~selective["abstain"], "event_type"]).mean())
                                   if (~selective["abstain"]).any() else float("nan")),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "a7_t3_leave_one_fault_out.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

KEY_OBSERVATIONS = [
    "## Key observations",
    "",
    "1. **Band choice changes the burden, not the ranking.** Across the four "
    "bands, threshold event F1 stays 0.895–0.905 and hysteresis 0.855–0.868; "
    "the false-alarm rate varies more (threshold 16.4–21.8 per 30 series-days; "
    "hysteresis 4.5–6.9). A shifted band can change the apparent event count "
    "without changing which method is better.",
    "2. **Sampling cadence is part of the task definition.** Downsampling "
    "10-min series to 20/30 min removes 11%/21% of true events (6,067/5,432 "
    "vs 6,843) and inflates threshold event F1 from 0.895 to 0.930/0.936 while "
    "false alarms fall from 23.2 to 11.8/9.4. The five-reading median filter "
    "collapses (0.756 → 0.438 → 0.269) because its window expands from 50 min "
    "to 150 min. Coarser data is not a neutral preprocessing step.",
    "3. **Moderate missingness is not the dominant failure.** Random or block "
    "missingness up to 10% leaves threshold event F1 at 0.894–0.896 and "
    "hysteresis at 0.868–0.872; median5 declines modestly (0.756 → 0.718–0.751). "
    "The binding error remains false alarms, not missing readings. This is a "
    "null result and is reported as such.",
    "4. **Custody boundaries remain hard at every tolerance.** Boundary F1 is "
    "0.104–0.125 at 1 h, 0.142–0.166 at 2 h and 0.175–0.199 at 3 h. Even a "
    "three-hour tolerance leaves more than seven in ten boundaries unmatched. "
    "Cold-store-only series are near zero (0.007–0.008); sea-dominant and "
    "port-heavy profiles are 0.15–0.19. The gap is thermal invisibility, not "
    "tolerance choice.",
    "5. **Selective prediction is stable across coverage targets.** At 70/80/90% "
    "targets, actual coverage is 68/78/89% and selective accuracy is "
    "0.996/0.996/0.972; ECE stays 0.026–0.029. The evidence policy abstains on "
    "all 203 non-full-evidence events (186 device-only, 12 device-plus-custody, "
    "5 device-plus-power) and answers only the 153 full-evidence events "
    "(0.915 accuracy). Door opening remains the weak class (9 test events, "
    "0.556 forced accuracy).",
    "6. **The fuzzy-plus-second linkage rule has a wide stable plateau.** Link "
    "F1 is 1.0 from 0.80 to 0.90 and falls to 0.667 at 0.92; false-link rate is "
    "zero throughout this range. The result is insensitive to the exact "
    "threshold inside the plateau, but not beyond it. Cost-weighted error is "
    "flat across false-link weights of 1–20 because this baseline makes no "
    "false links; the cost is driven by abstention on no-link and orphan cases.",
    "7. **Setpoint and duration change the event burden, not the method "
    "ranking.** Across setpoints, threshold event F1 is 0.894–1.000 and "
    "hysteresis 0.746–0.952; the 1.000 is the small −25 °C stratum (11 events), "
    "and every other setpoint sits at 0.894–0.927. The −21 °C stratum "
    "dominates the pooled count. Duration quartiles are similar (threshold "
    "0.899–0.908; hysteresis 0.860–0.876), with the longest quartile slightly "
    "lower for hysteresis.",
    "8. **The closed-set T3 model is overconfident on unseen faults.** When a "
    "fault type is held out entirely, forced accuracy is 0 by construction, "
    "but mean confidence remains 0.73–0.98; the 80%-coverage selective policy "
    "still answers 99.6% of held-out defrost events and 100% of held-out door "
    "events, all incorrectly. Confidence thresholds do not solve open-set "
    "fault detection. T3 needs an explicit `unknown` class and open-set "
    "calibration in v0.2; until then, T3 is a closed-set classification task.",
    "",
]


def write_report(out_dir: Path, sections: list[str]) -> None:
    lines = [
        "# EXCUR-Bench ablations v0.1",
        "",
        f"**Generated:** {pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d %H:%M UTC')}  ",
        "**Corpus:** `corpus_v0.1` (synthetic only)  ",
        "**Status:** internal appendix analysis; not a field evaluation.",
        "",
        "All conditions are controlled transformations of the generated corpus.",
        "T1 event matching uses temporal IoU throughout; under uniform",
        "downsampling the row and temporal definitions coincide. T1 point scores",
        "are mean per-series macro F1, not a pooled confusion matrix.",
        "",
    ]
    lines.extend(KEY_OBSERVATIONS)
    lines.extend(sections)
    (out_dir / "ABLATIONS_v0.1.md").write_text("\n".join(lines), encoding="utf-8")


def sections_from_existing(out_dir: Path, wanted: set[str]) -> list[str]:
    """Rebuild the report tables from saved CSVs without rerunning models."""
    sections: list[str] = []
    if "A1" in wanted:
        a1 = pd.read_csv(out_dir / "a1_band_sensitivity.csv")
        sections += ["## A1 — T1 band sensitivity", ""]
        sections += table_markdown(
            a1[a1["baseline"].isin(["threshold", "hysteresis", "median5", "runlength"])],
            ["band_id", "baseline", "event_f1", "false_alarms_per_30d"],
            ["event_f1", "false_alarms_per_30d"],
        )
        sections += ["", "See `a1_band_sensitivity.csv` and `a1_band_spread.csv`.", ""]
    if "A2" in wanted:
        a2 = pd.read_csv(out_dir / "a2_interval_summary.csv")
        sections += ["## A2 — T1 sampling interval (63 clean Suite A test series)", ""]
        sections += table_markdown(
            a2, ["target_interval_min", "baseline", "event_f1",
                 "false_alarms_per_30d", "point_macro_f1_mean"],
            ["event_f1", "false_alarms_per_30d", "point_macro_f1_mean"],
        )
        sections += ["", "See `a2_interval_summary.csv`.", ""]
    if "A3" in wanted:
        a3 = pd.read_csv(out_dir / "a3_missingness_summary.csv")
        sections += ["## A3 — T1 missingness (63 clean Suite A test series)", ""]
        sections += table_markdown(
            a3, ["missing_mode", "missing_target", "baseline", "event_f1",
                 "false_alarms_per_30d"],
            ["event_f1", "false_alarms_per_30d"],
        )
        sections += ["", "See `a3_missingness_summary.csv`.", ""]
    if "A4" in wanted:
        a4 = pd.read_csv(out_dir / "a4_t2_tolerance.csv")
        sections += ["## A4 — T2 boundary tolerance", ""]
        sections += table_markdown(
            a4, ["baseline", "tolerance_min", "boundary_f1",
                 "boundary_recall_informative", "boundary_recall_subtle"],
            ["boundary_f1", "boundary_recall_informative", "boundary_recall_subtle"],
        )
        sections += ["", "See `a4_t2_tolerance.csv` and `a4_t2_by_custody.csv`.", ""]
    if "A5" in wanted:
        a5 = pd.read_csv(out_dir / "a5_t3_coverage.csv")
        sections += ["## A5 — T3 selective coverage", ""]
        sections += table_markdown(
            a5, ["coverage_target", "coverage", "selective_accuracy",
                 "forced_macro_f1", "ece"],
            ["coverage_target", "coverage", "selective_accuracy", "forced_macro_f1", "ece"],
        )
        sections += ["", "See `a5_t3_coverage.csv`, `a5_t3_by_class.csv`, `a5_t3_by_evidence.csv`.", ""]
    if "A6" in wanted:
        a6 = pd.read_csv(out_dir / "a6_t4_threshold.csv")
        sections += ["## A6 — T4 threshold and cost sensitivity", ""]
        pivot = a6[a6["baseline"] == "fuzzy_plus_second"][
            ["fuzzy_threshold", "link_f1", "false_link_rate", "orphan_recall"]
        ].copy()
        sections += table_markdown(
            pivot.iloc[::2], ["fuzzy_threshold", "link_f1", "false_link_rate", "orphan_recall"],
            ["fuzzy_threshold", "link_f1", "false_link_rate", "orphan_recall"],
        )
        sections += ["", "See `a6_t4_threshold.csv`, `a6_t4_cost.csv`, `a6_t4_by_status.csv`.", ""]
    if "A7" in wanted:
        by_set = pd.read_csv(out_dir / "a7_t1_by_setpoint.csv")
        sections += ["## A7a — T1 by setpoint and duration (test split)", ""]
        sections += table_markdown(
            by_set, ["setpoint_c", "baseline", "event_f1", "false_alarms_per_30d"],
            ["event_f1", "false_alarms_per_30d"],
        )
        sections += ["", "See `a7_t1_by_setpoint.csv`, `a7_t1_by_duration.csv`, `a7_t1_by_suite.csv`.", ""]
        loo = pd.read_csv(out_dir / "a7_t3_leave_one_fault_out.csv")
        sections += ["## A7b — T3 leave-one-fault-out", ""]
        sections += table_markdown(
            loo, ["held_out_fault", "n_events", "forced_accuracy",
                  "mean_confidence", "selective_coverage", "selective_accuracy"],
            ["forced_accuracy", "mean_confidence", "selective_coverage", "selective_accuracy"],
        )
        sections += ["", "See `a7_t3_leave_one_fault_out.csv` and `a4_t2_by_custody.csv`.", ""]
    return sections


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--experiments", type=str, default="A1,A2,A3,A4,A5,A6,A7")
    ap.add_argument("--report-only", action="store_true",
                    help="rebuild ABLATIONS_v0.1.md from existing CSVs")
    args = ap.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = {x.strip().upper() for x in args.experiments.split(",") if x.strip()}
    if "ALL" in wanted:
        wanted = {"A1", "A2", "A3", "A4", "A5", "A6", "A7"}

    if args.report_only:
        write_report(out_dir, sections_from_existing(out_dir, wanted))
        print(json.dumps({"out": str(out_dir), "report_only": True,
                          "experiments": sorted(wanted)}, indent=2))
        return

    corpus = ev.Corpus.load(args.corpus)
    sections: list[str] = []

    if "A1" in wanted:
        a1 = run_a1(args.eval, out_dir)
        sections += ["## A1 — T1 band sensitivity", ""]
        sections += table_markdown(
            a1[a1["baseline"].isin(["threshold", "hysteresis", "median5", "runlength"])],
            ["band_id", "baseline", "event_f1", "false_alarms_per_30d"],
            ["event_f1", "false_alarms_per_30d"],
        )
        sections += ["", "See `a1_band_sensitivity.csv` and `a1_band_spread.csv`.", ""]
        print("[A1] done")

    if "A2" in wanted:
        _, a2 = run_a2(corpus, out_dir)
        sections += ["## A2 — T1 sampling interval (63 clean Suite A test series)", ""]
        sections += table_markdown(
            a2, ["target_interval_min", "baseline", "event_f1",
                 "false_alarms_per_30d", "point_macro_f1_mean"],
            ["event_f1", "false_alarms_per_30d", "point_macro_f1_mean"],
        )
        sections += ["", "See `a2_interval_summary.csv`.", ""]
        print("[A2] done")

    if "A3" in wanted:
        _, a3 = run_a3(corpus, out_dir)
        sections += ["## A3 — T1 missingness (63 clean Suite A test series)", ""]
        sections += table_markdown(
            a3, ["missing_mode", "missing_target", "baseline", "event_f1",
                 "false_alarms_per_30d"],
            ["event_f1", "false_alarms_per_30d"],
        )
        sections += ["", "See `a3_missingness_summary.csv`.", ""]
        print("[A3] done")

    if "A4" in wanted:
        a4, cust = run_a4(corpus, out_dir)
        sections += ["## A4 — T2 boundary tolerance", ""]
        sections += table_markdown(
            a4, ["baseline", "tolerance_min", "boundary_f1",
                 "boundary_recall_informative", "boundary_recall_subtle"],
            ["boundary_f1", "boundary_recall_informative", "boundary_recall_subtle"],
        )
        sections += ["", "See `a4_t2_tolerance.csv` and `a4_t2_by_custody.csv`.", ""]
        print("[A4] done")

    if "A5" in wanted:
        a5, a5c, a5e = run_a5(corpus, out_dir)
        sections += ["## A5 — T3 selective coverage", ""]
        sections += table_markdown(
            a5, ["coverage_target", "coverage", "selective_accuracy",
                 "forced_macro_f1", "ece"],
            ["coverage_target", "coverage", "selective_accuracy", "forced_macro_f1", "ece"],
        )
        sections += ["", "See `a5_t3_coverage.csv`, `a5_t3_by_class.csv`, `a5_t3_by_evidence.csv`.", ""]
        print("[A5] done")

    if "A6" in wanted:
        a6, cost, detail = run_a6(corpus, out_dir)
        sections += ["## A6 — T4 threshold and cost sensitivity", ""]
        pivot = a6[a6["baseline"] == "fuzzy_plus_second"][
            ["fuzzy_threshold", "link_f1", "false_link_rate", "orphan_recall"]
        ].copy()
        sections += table_markdown(
            pivot.iloc[::2], ["fuzzy_threshold", "link_f1", "false_link_rate", "orphan_recall"],
            ["fuzzy_threshold", "link_f1", "false_link_rate", "orphan_recall"],
        )
        sections += ["", "See `a6_t4_threshold.csv`, `a6_t4_cost.csv`, `a6_t4_by_status.csv`.", ""]
        print("[A6] done")

    if "A7" in wanted:
        by_set, by_dur, by_suite = run_a7a(corpus, out_dir)
        sections += ["## A7a — T1 by setpoint and duration (test split)", ""]
        sections += table_markdown(
            by_set, ["setpoint_c", "baseline", "event_f1", "false_alarms_per_30d"],
            ["event_f1", "false_alarms_per_30d"],
        )
        sections += ["", "See `a7_t1_by_setpoint.csv`, `a7_t1_by_duration.csv`, `a7_t1_by_suite.csv`.", ""]
        loo = run_a7b(corpus, out_dir)
        sections += ["## A7b — T3 leave-one-fault-out", ""]
        sections += table_markdown(
            loo, ["held_out_fault", "n_events", "forced_accuracy",
                  "mean_confidence", "selective_coverage", "selective_accuracy"],
            ["forced_accuracy", "mean_confidence", "selective_coverage", "selective_accuracy"],
        )
        sections += ["", "See `a7_t3_leave_one_fault_out.csv` and `a4_t2_by_custody.csv`.", ""]
        print("[A7] done")

    write_report(out_dir, sections)
    print(json.dumps({"out": str(out_dir), "experiments": sorted(wanted)}, indent=2))


if __name__ == "__main__":
    main()
