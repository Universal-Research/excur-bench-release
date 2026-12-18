"""Paper figures for the EXCUR-Bench DLI 2027 draft.

The script reads the real logger export, the real-series profile and the
full-corpus evaluation outputs. It writes camera-ready-style PNGs to
05_ARTEFACTS/figures/dli2027/. It does not modify any evidence or result.

Usage:
    python paper_figures_v0.1.py \
      --eval results/full \
      --out figures
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_REAL_CSV = WORKSPACE / "restricted" / "real_anchor.csv"
DEFAULT_PROFILE = WORKSPACE / "config" / "real_series_profile_public.json"
DEFAULT_EVAL = WORKSPACE / "results" / "full"
DEFAULT_ABL = WORKSPACE / "results" / "ablations"
DEFAULT_E7 = WORKSPACE / "results" / "e7_real_anchor"
DEFAULT_OUT = WORKSPACE / "figures"

INK = "#1f2d3d"
BLUE = "#1f4e79"
ORANGE = "#c55a11"
GREEN = "#548235"
RED = "#a61c00"
GREY = "#7f7f7f"
LIGHT = "#dbe5f1"

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def parse_export(path: Path) -> pd.DataFrame:
    """Minimal parser for the real logger export, matching the profile script."""
    raw_lines = path.read_text(encoding="utf-8-sig").splitlines()
    header_idx = next(
        i for i, line in enumerate(raw_lines)
        if line.strip().lower().startswith("date;time;temperature")
    )
    records = []
    for line in raw_lines[header_idx + 1:]:
        parts = [p.strip() for p in line.split(";")]
        if len(parts) < 3 or not parts[0]:
            continue
        ts = datetime.strptime(parts[0] + " " + parts[1], "%d-%b-%y %H:%M:%S")
        records.append((ts, float(parts[2])))
    df = pd.DataFrame(records, columns=["timestamp_utc", "temp_c"])
    if df.empty:
        raise ValueError("no readings parsed")
    return df


def fig_real_anchor(real_csv: Path, profile: dict, out: Path) -> None:
    df = parse_export(real_csv)
    days = (df["timestamp_utc"] - df["timestamp_utc"].iloc[0]).dt.total_seconds() / 86400.0
    stable = profile["stable_segment"]
    regimes = profile["regimes"]
    tail_start = regimes["split_index"]

    fig, ax = plt.subplots(figsize=(7.0, 2.45))
    ax.axvspan(days.iloc[tail_start], days.iloc[-1], color="#fdf1d6", zorder=0)
    ax.axvspan(days.iloc[stable["start_idx"]], days.iloc[stable["end_idx"]],
               color="#edf3e8", zorder=0)
    ax.plot(days, df["temp_c"], color=BLUE, lw=0.45, zorder=2)
    ax.axhspan(-20.0, -18.0, color="#e8eef6", zorder=1)
    ax.axhline(-20.5, color=ORANGE, lw=0.8, ls="--", zorder=3)
    ax.axhline(-21.5, color=ORANGE, lw=0.8, ls="--", zorder=3)
    ax.axhline(-21.0, color=RED, lw=0.8, ls=":", zorder=3)
    ax.set_xlim(0, days.iloc[-1])
    ax.set_ylim(-22.5, 26.0)
    ax.set_xlabel("Days since logger start")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Real logger anchor: 16,000 readings over 111 days")
    ax.text(0.01, 0.97, "user band −20 to −18 °C", transform=ax.transAxes,
            va="top", color=BLUE, fontsize=7)
    ax.text(0.01, 0.91, "contractual band −21.5 to −20.5 °C", transform=ax.transAxes,
            va="top", color=ORANGE, fontsize=7)
    ax.text(days.iloc[tail_start] + 2, -7.0,
            "warm tail, 60.05 d\ncause unattributed", color=ORANGE, fontsize=7)
    ax.text(days.iloc[stable["start_idx"]] + 1.0, -13.2,
            "stable segment\n7,138 readings", color=GREEN, fontsize=7)
    ax.annotate("summary says 11 d;\ntimestamps span 111 d",
                xy=(days.iloc[-1], -2.0), xytext=(days.iloc[-1] - 38, 17.0),
                fontsize=6.5, color=GREY,
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6))
    fig.tight_layout()
    fig.savefig(out / "fig1_real_anchor.png")
    plt.close(fig)


def fig_point_vs_event(eval_dir: Path, out: Path) -> None:
    df = pd.read_csv(eval_dir / "t1_metrics.csv")
    df = df[df["band_id"] == "BAND-CONTRACTUAL"].copy()
    order = ["threshold", "hysteresis", "runlength", "median5", "binseg"]
    df["baseline"] = pd.Categorical(df["baseline"], categories=order, ordered=True)
    df = df.sort_values("baseline")
    x = np.arange(len(df))
    w = 0.36
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    ax.bar(x - w / 2, df["point_macro_f1"], width=w, color=BLUE, label="point macro F1")
    ax.bar(x + w / 2, df["event_f1"], width=w, color=ORANGE, label="event F1")
    ax.set_xticks(x)
    ax.set_xticklabels(["threshold", "hysteresis", "runlength", "median5", "binseg"],
                       rotation=20, ha="right")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("F1")
    ax.set_title("Point vs event F1, contractual band")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig2_point_vs_event.png")
    plt.close(fig)


def fig_risk_coverage(eval_dir: Path, out: Path) -> None:
    df = pd.read_csv(eval_dir / "t3_metrics.csv")
    keep = ["rf_forced", "rf_selective", "rf_evidence", "majority", "rule"]
    colors = {"rf_forced": BLUE, "rf_selective": ORANGE,
              "rf_evidence": GREEN, "majority": GREY, "rule": RED}
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    for _, r in df[df["baseline"].isin(keep)].iterrows():
        curve = json.loads(r["risk_coverage"])
        cov = [p["coverage"] for p in curve]
        risk = [1.0 - p["selective_accuracy"] for p in curve]
        ax.plot(cov, risk, marker="o", ms=2.2, lw=1.0,
                color=colors.get(r["baseline"], GREY), label=r["baseline"])
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective error (1 − accuracy)")
    ax.set_title("Risk–coverage, T3 test events")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(-0.02, 0.78)
    ax.legend(frameon=False, fontsize=6.2, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig3_risk_coverage.png")
    plt.close(fig)


def fig_t4_tradeoff(eval_dir: Path, out: Path) -> None:
    df = pd.read_csv(eval_dir / "t4_metrics.csv")
    df = df[df["baseline"] != "always_insufficient"].copy()
    offsets = {
        "fuzzy_plus_second": (-8, 10),
        "fuzzy_bl": (-6, 10),
        "exact_bl": (6, -14),
        "two_key": (-12, 20),
        "rule_second_identifier": (4, -22),
    }
    short = {"fuzzy_plus_second": "fuzzy + second", "fuzzy_bl": "fuzzy B/L",
             "exact_bl": "exact B/L", "two_key": "exact + second",
             "rule_second_identifier": "rule + second"}
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    for _, r in df.iterrows():
        ax.scatter(r["false_link_rate"], r["link_recall"],
                   s=28 + 0.10 * r["cost_weighted_error"],
                   color=GREEN if r["baseline"] == "fuzzy_plus_second" else BLUE,
                   edgecolor="white", zorder=3)
        dx, dy = offsets.get(r["baseline"], (4, 4))
        ax.annotate(short.get(r["baseline"], r["baseline"].replace("_", " ")),
                    (r["false_link_rate"], r["link_recall"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=6.0,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=GREY,
                                    shrinkA=0, shrinkB=3))
    ax.set_xlim(-0.02, 0.52)
    ax.set_ylim(0.35, 1.16)
    ax.set_xlabel("False-link rate")
    ax.set_ylabel("Link recall")
    ax.set_title("Linkage trade-off, 100 pairs")
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(out / "fig4_t4_tradeoff.png")
    plt.close(fig)


def fig_t3_confusion(eval_dir: Path, out: Path) -> None:
    df = pd.read_csv(eval_dir / "t3_predictions.csv")
    df = df[(df["split"] == "test") & (df["baseline"] == "rf_forced")]
    labels = ["door_opening", "defrost_cycle", "power_loss", "sensor_drift",
              "calibration_offset", "logger_removal", "seal_failure"]
    labels = [lab for lab in labels if lab in set(df["event_type"]) | set(df["pred_event"])]
    conf = pd.crosstab(df["event_type"], df["pred_event"]).reindex(index=labels, columns=labels, fill_value=0)
    norm = conf.to_numpy(dtype=float)
    norm = norm / np.maximum(norm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([lab.replace("_", " ") for lab in labels],
                       rotation=40, ha="right", fontsize=5.6)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([lab.replace("_", " ") for lab in labels], fontsize=5.8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(len(labels)):
        for j in range(len(labels)):
            if norm[i, j] > 0.01:
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                        fontsize=5.2, color="white" if norm[i, j] > 0.55 else INK)
    ax.set_title("T3 confusion, calibrated RF (row-normalised)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    fig.savefig(out / "fig5_t3_confusion.png")
    plt.close(fig)


def fig_t2_phase(eval_dir: Path, out: Path) -> None:
    df = pd.read_csv(eval_dir / "t2_metrics.csv")
    df = df[df["baseline"].isin(["binseg_mean", "binseg_rf"])]
    rec = {}
    for _, r in df.iterrows():
        vals = json.loads(r["per_phase_recall"])
        rec[r["baseline"]] = vals
    phases = [p for p in rec["binseg_rf"] if not pd.isna(rec["binseg_rf"][p])]
    phases = sorted(phases, key=lambda p: rec["binseg_rf"].get(p, 0), reverse=True)
    x = np.arange(len(phases))
    w = 0.38
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    ax.bar(x - w / 2, [rec["binseg_mean"].get(p, 0) for p in phases], width=w,
           color=BLUE, label="binseg + mean")
    ax.bar(x + w / 2, [rec["binseg_rf"].get(p, 0) for p in phases], width=w,
           color=ORANGE, label="binseg + RF")
    ax.set_xticks(x)
    ax.set_xticklabels([p.replace("_", "\n") for p in phases], rotation=30, ha="right", fontsize=5.8)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Per-phase recall")
    ax.set_title("Phase recall, T2 test series")
    ax.legend(frameon=False, fontsize=6.2)
    fig.tight_layout()
    fig.savefig(out / "fig6_t2_phase_recall.png")
    plt.close(fig)


def fig_reliability(eval_dir: Path, out: Path) -> None:
    df = pd.read_csv(eval_dir / "t3_predictions.csv")
    df = df[(df["split"] == "test") & (df["baseline"] == "rf_forced")].copy()
    conf = df["confidence"].to_numpy(dtype=float)
    correct = (df["pred_event"] == df["event_type"]).to_numpy(dtype=float)
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(conf, bins) - 1, 0, 9)
    xs, ys = [], []
    for b in range(10):
        mask = idx == b
        if mask.sum() < 5:
            continue
        xs.append(conf[mask].mean())
        ys.append(correct[mask].mean())
    fig, ax = plt.subplots(figsize=(3.0, 2.3))
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls="--", label="perfect")
    ax.plot(xs, ys, marker="o", ms=3, color=BLUE, lw=1.0, label="RF")
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("Reliability, T3 test events")
    ax.legend(frameon=False, fontsize=6.2, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig7_reliability.png")
    plt.close(fig)


def fig_ablation(abl_dir: Path, out: Path) -> None:
    a2 = pd.read_csv(abl_dir / "a2_interval_summary.csv")
    a3 = pd.read_csv(abl_dir / "a3_missingness_summary.csv")
    methods = ["threshold", "hysteresis", "median5"]
    colors = {"threshold": BLUE, "hysteresis": ORANGE, "median5": GREEN}
    labels = {"threshold": "threshold", "hysteresis": "hysteresis",
              "median5": "median 5"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55))

    ax = axes[0]
    for m in methods:
        g = a2[a2["baseline"] == m].sort_values("target_interval_min")
        ax.plot(g["target_interval_min"], g["event_f1"], marker="o", ms=3,
                lw=1.1, color=colors[m], label=labels[m])
    ax.set_xlabel("Sampling interval (min)")
    ax.set_ylabel("Event F1")
    ax.set_xticks([10, 20, 30])
    ax.set_ylim(0.20, 0.98)
    ax.set_title("(a) Cadence changes the task")
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=6.4, loc="lower left")

    ax = axes[1]
    for m in methods:
        block = a3[(a3["baseline"] == m) & (a3["missing_mode"] == "block")].sort_values("missing_target")
        rand = a3[(a3["baseline"] == m) & (a3["missing_mode"] == "random")].sort_values("missing_target")
        x = block["missing_target"].to_numpy() * 100
        lo = np.minimum(block["event_f1"].to_numpy(), rand["event_f1"].to_numpy())
        hi = np.maximum(block["event_f1"].to_numpy(), rand["event_f1"].to_numpy())
        mid = (lo + hi) / 2.0
        ax.plot(x, mid, marker="o", ms=2.8, lw=1.1, color=colors[m], label=labels[m])
        ax.fill_between(x, lo, hi, color=colors[m], alpha=0.16, lw=0)
    ax.set_xlabel("Missing readings (%)")
    ax.set_ylabel("Event F1")
    ax.set_xticks([0, 2, 5, 10])
    ax.set_ylim(0.68, 0.92)
    ax.set_title("(b) Missingness is not the binding error")
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=6.2, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "fig8_ablation_cadence_missingness.png")
    plt.close(fig)


def fig_e7(real_csv: Path, profile: dict, e7_dir: Path, out: Path) -> None:
    df = parse_export(real_csv)
    days = (df["timestamp_utc"] - df["timestamp_utc"].iloc[0]).dt.total_seconds() / 86400.0
    split_day = days.iloc[profile["regimes"]["split_index"]]
    phases = pd.read_csv(e7_dir / "e7_t2_phases.csv")
    phases = phases[phases["baseline"] == "binseg_rf"]
    phase_colors = {
        "pre_shipment_cold_store": "#d9e2f3",
        "drayage": "#fbe5d6",
        "sea_transit": "#c6d9f0",
        "discharge": "#fff2cc",
        "port_storage": "#e2efda",
        "inland_transport": "#f8cbad",
        "final_storage": "#d9d2e9",
        "unknown": "#ededed",
    }

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.35), sharex=True,
                             gridspec_kw={"height_ratios": [2.4, 1.0]})
    ax = axes[0]
    ax.axvspan(split_day, days.iloc[-1], color="#fdf1d6", zorder=0)
    ax.plot(days, df["temp_c"], color=BLUE, lw=0.45, zorder=2)
    ax.axhspan(-20.0, -18.0, color="#e8eef6", zorder=1)
    ax.set_ylabel("Temperature (°C)")
    ax.set_ylim(-22.0, 25.5)
    ax.set_title("Real anchor and synthetic-trained custody phases")
    ax.text(split_day + 2, -6.5, "warm tail", color=ORANGE, fontsize=7)
    for _, r in phases.iterrows():
        ax.axvline(r["start_day"], color=GREY, lw=0.5, ls=":", zorder=1)
    ax.grid(alpha=0.18, lw=0.4)

    ax = axes[1]
    for _, r in phases.iterrows():
        ax.barh(0, r["duration_days"], left=r["start_day"],
                height=0.7, color=phase_colors.get(r["phase_type"], "#ededed"),
                edgecolor="white", lw=0.4)
        if r["duration_days"] > 4:
            ax.text(r["start_day"] + r["duration_days"] / 2, -0.48,
                    r["phase_type"].replace("_", " "), ha="center", va="top",
                    fontsize=5.4, rotation=0)
    ax.set_yticks([])
    ax.set_xlabel("Days since logger start")
    ax.set_xlim(0, days.iloc[-1])
    ax.set_ylim(-1.0, 0.5)
    ax.set_title("Predicted phases (no real custody labels)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig9_e7_real_anchor_phases.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-csv", type=Path, default=DEFAULT_REAL_CSV)
    ap.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    ap.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    ap.add_argument("--ablations", type=Path, default=DEFAULT_ABL)
    ap.add_argument("--e7", type=Path, default=DEFAULT_E7)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    profile = json.loads(args.profile.read_text(encoding="utf-8"))

    if args.real_csv.exists():
        fig_real_anchor(args.real_csv, profile, args.out)
    else:
        print("skipping fig1: restricted real CSV not present")
    fig_point_vs_event(args.eval, args.out)
    fig_risk_coverage(args.eval, args.out)
    fig_t4_tradeoff(args.eval, args.out)
    fig_t3_confusion(args.eval, args.out)
    fig_t2_phase(args.eval, args.out)
    fig_reliability(args.eval, args.out)
    fig_ablation(args.ablations, args.out)
    if args.real_csv.exists() and (args.e7 / "e7_t2_phases.csv").exists():
        fig_e7(args.real_csv, profile, args.e7, args.out)
    else:
        print("skipping fig9: restricted real CSV or E7 outputs not present")
    print(json.dumps({"out": str(args.out), "figures": sorted(p.name for p in args.out.glob("*.png"))}, indent=2))


if __name__ == "__main__":
    main()
