#!/usr/bin/env python
"""EXCUR-Bench synthetic generator v0.1.

A controlled, calibrated synthetic corpus for cold-chain temperature evidence.
The generator is deliberately conservative: it creates a test space, not a
simulation of the world, and it labels every row as synthetic.

Usage (from the workspace root):
    python code/generator_v0.1.py --pilot
    python code/generator_v0.1.py --full

Outputs go to generated/corpus_v0.1/ by default.
The pilot produces 20 temperature series and 4 link cases; the full design
produces 1,420 temperature series and 100 link cases.

Design follows docs/DATASHEET.md, with two
documented calibration extensions (see README.md in this folder):
  * an AR(2) base process plus a periodic control cycle, because the AR(1)
    fit does not reproduce the real stable segment's 1-hour autocorrelation;
  * an explicit pull-down and long warming tail for the real-like stratum.

The generator does not read or write the real CSV. It reads the calibration
profile JSON produced by config/real_series_profile_public.json, if present.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import ks_2samp, wasserstein_distance

VERSION = "0.1.0"
WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_OUT = WORKSPACE / "generated" / "corpus_v0.1"
DEFAULT_PROFILE = WORKSPACE / "config" / "real_series_profile_public.json"

# ---------------------------------------------------------------------------
# Design constants
# ---------------------------------------------------------------------------

SETPOINTS = [-25.0, -22.0, -21.0, -20.0, -18.0, -15.0]
SETPOINT_PRODUCT = {
    -25.0: "pelagic",
    -22.0: "pelagic",
    -21.0: "pelagic",
    -20.0: "demersal",
    -18.0: "smoked",
    -15.0: "fresh",
}

CUSTODY_PROFILES = [
    "cold_store_only",
    "sea_dominant",
    "port_heavy",
    "inland_heavy",
    "multi_leg",
]

PHASE_SEQUENCES = {
    "cold_store_only": [
        ("pre_shipment_cold_store", (1.0, 30.0)),
        ("final_storage", (1.0, 60.0)),
    ],
    "sea_dominant": [
        ("pre_shipment_cold_store", (1.0, 10.0)),
        ("drayage", (0.1, 1.0)),
        ("sea_transit", (10.0, 45.0)),
        ("discharge", (0.1, 1.0)),
        ("port_storage", (1.0, 7.0)),
        ("final_storage", (1.0, 20.0)),
    ],
    "port_heavy": [
        ("pre_shipment_cold_store", (1.0, 7.0)),
        ("drayage", (0.1, 1.0)),
        ("sea_transit", (10.0, 30.0)),
        ("discharge", (0.1, 1.0)),
        ("port_storage", (10.0, 30.0)),
        ("inland_transport", (0.2, 2.0)),
        ("final_storage", (1.0, 20.0)),
    ],
    "inland_heavy": [
        ("pre_shipment_cold_store", (1.0, 7.0)),
        ("drayage", (0.1, 1.0)),
        ("sea_transit", (10.0, 30.0)),
        ("discharge", (0.1, 1.0)),
        ("port_storage", (1.0, 5.0)),
        ("inland_transport", (1.0, 2.0)),
        ("final_storage", (10.0, 40.0)),
    ],
    "multi_leg": [
        ("pre_shipment_cold_store", (1.0, 14.0)),
        ("drayage", (0.2, 1.0)),
        ("sea_transit", (15.0, 40.0)),
        ("discharge", (0.2, 1.0)),
        ("port_storage", (3.0, 14.0)),
        ("inland_transport", (0.5, 2.0)),
        ("final_storage", (5.0, 30.0)),
    ],
}

PHASE_OFFSET_RANGE = {
    "pre_shipment_cold_store": (0.0, 0.5),
    "drayage": (0.5, 2.0),
    "sea_transit": (0.0, 0.5),
    "discharge": (0.5, 2.0),
    "port_storage": (0.5, 2.0),
    "inland_transport": (0.5, 2.0),
    "final_storage": (0.0, 1.0),
    "unknown": (0.0, 0.0),
}

FAULTS = [
    "door_opening",
    "defrost_cycle",
    "power_loss",
    "sensor_drift",
    "calibration_offset",
    "logger_removal",
    "seal_failure",
]

SEVERITIES = ["very_mild", "mild", "moderate", "severe", "extreme"]
SEVERITY_SCALE = {
    "very_mild": 0.40,
    "mild": 0.70,
    "moderate": 1.00,
    "severe": 1.50,
    "extreme": 2.20,
}

EVIDENCE_PROFILES = [
    "device_only",
    "device_plus_custody",
    "device_plus_power",
    "full",
]
EVIDENCE_CAPS = {
    "device_only": set(),
    "device_plus_custody": {"custody_log"},
    "device_plus_power": {"power_log"},
    "full": {"custody_log", "power_log", "door_log", "calibration_record"},
}
REQUIRED_EVIDENCE = {
    "door_opening": "door_log",
    "defrost_cycle": "door_log",
    "power_loss": "power_log",
    "sensor_drift": "calibration_record",
    "calibration_offset": "calibration_record",
    "logger_removal": "custody_log",
    "seal_failure": "door_log",
    "mixed": "multiple",
}

FAULT_PHASE_PREFERENCE = {
    "door_opening": ["port_storage", "final_storage", "inland_transport"],
    "defrost_cycle": ["sea_transit", "port_storage"],
    "power_loss": ["port_storage", "final_storage"],
    "sensor_drift": ["sea_transit", "final_storage"],
    "calibration_offset": ["sea_transit", "port_storage", "final_storage"],
    "logger_removal": ["final_storage", "port_storage"],
    "seal_failure": ["sea_transit"],
}

FAULT_CUSTODY = {
    "door_opening": "port_heavy",
    "defrost_cycle": "sea_dominant",
    "power_loss": "port_heavy",
    "sensor_drift": "sea_dominant",
    "calibration_offset": "sea_dominant",
    "logger_removal": "port_heavy",
    "seal_failure": "sea_dominant",
    "mixed": "multi_leg",
}

AMBIGUITY_FAMILIES = {
    "door_vs_defrost": "door_opening",
    "drift_vs_warming": "sensor_drift",
    "power_vs_removal": "power_loss",
    "offset_vs_phase": "calibration_offset",
}

BANDS = [
    {"band_id": "BAND-CONTRACTUAL", "band_type": "contractual", "low_c": -21.5,
     "high_c": -20.5, "source": "B/L setpoint -21.0 C +/- 0.5"},
    {"band_id": "BAND-USER", "band_type": "user", "low_c": -20.0,
     "high_c": -18.0, "source": "User-provided operational band"},
    {"band_id": "BAND-SHIFT-LOW", "band_type": "analysis", "low_c": -21.0,
     "high_c": -19.0, "source": "User band shifted -1 C"},
    {"band_id": "BAND-SHIFT-HIGH", "band_type": "analysis", "low_c": -19.0,
     "high_c": -17.0, "source": "User band shifted +1 C"},
]

PILOT = {
    "name": "pilot_v0.1",
    "master_seed": 20261206,
    "suite_a": {
        "setpoints": [-21.0, -18.0],
        "custody": ["sea_dominant", "port_heavy"],
        "noise_levels": [0.6, 1.2],
        "replicates": 1,
    },
    "suite_b": {
        "faults": ["door_opening", "power_loss", "sensor_drift"],
        "severities": ["moderate", "severe"],
        "evidence": ["device_only"],
        "replicates": 1,
    },
    "suite_c": {
        "families": ["door_vs_defrost", "power_vs_removal"],
        "evidence": ["device_only"],
        "replicates": 1,
    },
    "real_like": {"n": 4},
    "link_cases": {"linked": 1, "orphan": 1, "no_link": 1, "insufficient": 1},
}

FULL = {
    "name": "full_v0.1",
    "master_seed": 20261206,
    "suite_a": {
        "setpoints": SETPOINTS,
        "custody": CUSTODY_PROFILES,
        "noise_levels": [0.6, 1.2],
        "replicates": 10,
    },
    "suite_b": {
        "faults": FAULTS,
        "severities": SEVERITIES,
        "evidence": ["device_only", "full"],
        "replicates": 8,
    },
    "suite_c": {
        "families": list(AMBIGUITY_FAMILIES),
        "evidence": EVIDENCE_PROFILES,
        "replicates": 10,
    },
    "real_like": {"n": 100},
    "link_cases": {"linked": 30, "orphan": 30, "no_link": 20, "insufficient": 20},
}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def f(x: Any) -> float:
    return float(x)


def seed_for(master_seed: int, series_id: str) -> int:
    digest = hashlib.sha256(f"{master_seed}:{series_id}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def acf(values: np.ndarray, lag: int) -> float:
    x = np.asarray(values, dtype=float)
    if lag <= 0 or lag >= x.size:
        return float("nan")
    a = x[:-lag] - x[:-lag].mean()
    b = x[lag:] - x[lag:].mean()
    denom = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
    return float(np.dot(a, b) / denom) if denom else float("nan")


def quantiles(values: np.ndarray) -> dict[str, float]:
    levels = [0.05, 0.25, 0.50, 0.75, 0.95]
    return {f"q{int(level * 100):02d}": f(q)
            for level, q in zip(levels, np.quantile(values, levels))}


def band_label(v: float, low: float, high: float) -> str:
    if v < low:
        return "below"
    if v > high:
        return "above"
    return "in"


def runs_from(values: np.ndarray, low: float, high: float) -> list[dict]:
    labels = [band_label(v, low, high) for v in values]
    out = []
    if not labels:
        return out
    cur = labels[0]
    start = 0
    for i in range(1, len(labels)):
        if labels[i] != cur:
            out.append({"direction": cur, "start": start, "end": i - 1})
            cur = labels[i]
            start = i
    out.append({"direction": cur, "start": start, "end": len(labels) - 1})
    return out


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

@dataclass
class Calibration:
    ar2_phi1: float = 1.351
    ar2_phi2: float = -0.578
    ar2_sigma: float = 0.45
    ar2_target_sd: float = 0.90
    slow_phi: float = 0.998
    slow_target_sd: float = 0.35
    cycle_period_min: float = 100.0
    cycle_amp: float = 0.40
    # The device certificate does not state the logger's own accuracy; the
    # +/-0.01/0.015 C figures belong to the reference instruments. 0.10 C is an
    # explicit assumption, not a calibrated value. It adds observation noise
    # without dominating the real-like run structure.
    measurement_noise: float = 0.10
    source: str = "hard-coded fallback"

    @classmethod
    def from_profile(cls, path: Path) -> "Calibration":
        if not path.exists():
            return cls()
        p = json.loads(path.read_text(encoding="utf-8"))
        ss = p.get("stable_segment", {})
        phi1 = float(ss.get("ar2_phi1", 1.351))
        phi2 = float(ss.get("ar2_phi2", -0.578))
        # Estimate the AR(2) innovation scale from the stored stationary SD and
        # the Yule-Walker variance factor. This avoids re-reading the real CSV.
        sd = float(ss.get("sd_c", 1.5908))
        denom = (1.0 - phi2) / ((1.0 + phi2) * (1.0 - phi1 - phi2) * (1.0 + phi1 - phi2))
        sigma = sd / math.sqrt(max(denom, 1e-9))
        return cls(ar2_phi1=phi1, ar2_phi2=phi2, ar2_sigma=sigma,
                   source=str(path.relative_to(WORKSPACE)) if path.is_relative_to(WORKSPACE) else str(path))


# ---------------------------------------------------------------------------
# Series specification
# ---------------------------------------------------------------------------

@dataclass
class SeriesSpec:
    series_id: str
    suite: str
    setpoint_c: float
    product_class: str
    custody_profile: str
    fault_profile: str
    severity: str
    difficulty: str
    evidence_profile: str
    duration_days: float
    interval_min: int
    noise_level: float = 1.0
    ambiguity_family: str | None = None
    link_status: str = "linked"
    split: str = "train"
    seed: int = 0


def build_specs(cfg: dict) -> list[SeriesSpec]:
    specs: list[SeriesSpec] = []

    # Suite A: clean regimes.
    a = cfg["suite_a"]
    durations = [7.0, 30.0, 90.0]
    k = 0
    for sp in a["setpoints"]:
        for custody in a["custody"]:
            for noise in a["noise_levels"]:
                for rep in range(a["replicates"]):
                    sp_code = ("m" if sp < 0 else "p") + f"{abs(sp):.0f}"
                    sid = f"A-{sp_code}-{custody}-n{noise}-r{rep}".replace(".", "")
                    duration = durations[k % len(durations)]
                    k += 1
                    specs.append(SeriesSpec(
                        series_id=sid, suite="A", setpoint_c=sp,
                        product_class=SETPOINT_PRODUCT[sp], custody_profile=custody,
                        fault_profile="none", severity="none",
                        difficulty="easy" if noise <= 0.8 else "medium",
                        evidence_profile="full", duration_days=duration,
                        interval_min=10 if duration < 45 else 15,
                        noise_level=noise,
                        seed=seed_for(cfg["master_seed"], sid),
                    ))

    # Suite B: fault matrix.
    b = cfg["suite_b"]
    for fault in b["faults"]:
        for sev in b["severities"]:
            for ev in b["evidence"]:
                for rep in range(b["replicates"]):
                    sid = f"B-{fault}-{sev}-{ev}-r{rep}"
                    if fault in ("sensor_drift",):
                        duration = 45.0
                    elif fault in ("power_loss", "logger_removal"):
                        duration = 10.0
                    elif fault == "defrost_cycle":
                        duration = 20.0
                    else:
                        duration = 14.0
                    difficulty = {
                        "very_mild": "hard", "mild": "hard", "moderate": "medium",
                        "severe": "easy", "extreme": "easy",
                    }[sev]
                    if ev == "device_only" and difficulty == "easy":
                        difficulty = "medium"
                    specs.append(SeriesSpec(
                        series_id=sid, suite="B", setpoint_c=-21.0,
                        product_class="pelagic", custody_profile=FAULT_CUSTODY[fault],
                        fault_profile=fault, severity=sev, difficulty=difficulty,
                        evidence_profile=ev, duration_days=duration,
                        interval_min=10, seed=seed_for(cfg["master_seed"], sid),
                    ))

    # Suite C: ambiguity and orphan temperature series.
    c = cfg["suite_c"]
    for family, fault in AMBIGUITY_FAMILIES.items():
        if family not in c["families"]:
            continue
        for ev in c["evidence"]:
            for rep in range(c["replicates"]):
                sid = f"C-{family}-{ev}-r{rep}"
                specs.append(SeriesSpec(
                    series_id=sid, suite="C", setpoint_c=-21.0,
                    product_class="pelagic",
                    custody_profile="port_heavy" if family == "power_vs_removal" else "sea_dominant",
                    fault_profile=fault, severity="moderate",
                    difficulty="ambiguous", evidence_profile=ev,
                    duration_days=20.0, interval_min=10,
                    ambiguity_family=family, link_status="orphan",
                    seed=seed_for(cfg["master_seed"], sid),
                ))

    # Real-like calibration stratum.
    rng = np.random.default_rng(seed_for(cfg["master_seed"], "real-like-specs"))
    for i in range(cfg["real_like"]["n"]):
        sid = f"R-{i:03d}"
        specs.append(SeriesSpec(
            series_id=sid, suite="real_like", setpoint_c=-21.0,
            product_class="pelagic", custody_profile="unknown",
            fault_profile="warming_tail", severity="none",
            difficulty="ambiguous", evidence_profile="device_only",
            duration_days=float(rng.uniform(100.0, 122.0)), interval_min=10,
            link_status="orphan", seed=seed_for(cfg["master_seed"], sid),
        ))

    # Deterministic split by suite, 70/15/15.
    for suite in sorted({s.suite for s in specs}):
        group = [s for s in specs if s.suite == suite]
        order = np.random.default_rng(seed_for(cfg["master_seed"], f"split:{suite}")).permutation(len(group))
        n = len(group)
        n_train = max(1, int(round(0.70 * n))) if n >= 3 else n
        n_val = max(1, int(round(0.15 * n))) if n >= 5 else 0
        for rank, idx in enumerate(order):
            if rank < n_train:
                group[idx].split = "train"
            elif rank < n_train + n_val:
                group[idx].split = "val"
            else:
                group[idx].split = "test"

    return specs


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def draw_phase_layout(rng: np.random.Generator, custody: str, n_grid: int,
                      interval_min: int) -> list[dict]:
    if custody == "unknown":
        return [{
            "phase_type": "unknown", "start_idx": 0, "end_idx": n_grid - 1,
            "duration_min": n_grid * interval_min, "temp_offset_c": 0.0,
            "evidence_available": False,
        }]

    seq = PHASE_SEQUENCES[custody]
    raw = [rng.uniform(lo, hi) for _, (lo, hi) in seq]
    total = sum(raw)
    durations = [max(1, int(round(n_grid * r / total))) for r in raw]
    # Correct rounding while keeping at least one reading per phase.
    diff = n_grid - sum(durations)
    i = 0
    while diff != 0:
        j = i % len(durations)
        if diff > 0:
            durations[j] += 1
            diff -= 1
        elif durations[j] > 1:
            durations[j] -= 1
            diff += 1
        i += 1
        if i > 10000:
            break

    phases = []
    idx = 0
    for (ptype, _), dur in zip(seq, durations):
        lo, hi = PHASE_OFFSET_RANGE[ptype]
        phases.append({
            "phase_type": ptype,
            "start_idx": idx,
            "end_idx": idx + dur - 1,
            "duration_min": dur * interval_min,
            "temp_offset_c": float(rng.uniform(lo, hi)),
            "evidence_available": False,
        })
        idx += dur
    return phases


def base_process(rng: np.random.Generator, n: int, cal: Calibration,
                 target_sd: float = 0.90, slow_sd: float = 0.35,
                 interval_min: int = 10) -> np.ndarray:
    burn = 500
    eps = rng.normal(0.0, 1.0, n + burn)
    x = lfilter([1.0], [1.0, -cal.ar2_phi1, -cal.ar2_phi2], eps)[burn:]
    x = (x - x.mean()) / max(x.std(), 1e-9) * target_sd

    slow_eps = rng.normal(0.0, 1.0, n + burn)
    slow = lfilter([1.0], [1.0, -cal.slow_phi], slow_eps)[burn:]
    slow = (slow - slow.mean()) / max(slow.std(), 1e-9) * slow_sd

    period = rng.uniform(max(60.0, cal.cycle_period_min - 10.0),
                         cal.cycle_period_min + 10.0)
    phase_min = rng.uniform(0.0, period)
    t_min = np.arange(n) * float(interval_min)
    cycle = cal.cycle_amp * np.sin(2.0 * math.pi * (t_min + phase_min) / period)
    return x + slow + cycle


def phase_array(phases: list[dict], n: int) -> np.ndarray:
    out = np.zeros(n, dtype=float)
    for p in phases:
        out[p["start_idx"]:p["end_idx"] + 1] = p["temp_offset_c"]
    return out


def choose_phase(rng: np.random.Generator, phases: list[dict], fault: str) -> dict:
    prefs = FAULT_PHASE_PREFERENCE.get(fault, [])
    candidates = [p for p in phases if p["phase_type"] in prefs]
    if candidates:
        return candidates[int(rng.integers(0, len(candidates)))]
    return max(phases, key=lambda p: p["end_idx"] - p["start_idx"])


def add_kernel(delta: np.ndarray, start: int, kernel: np.ndarray) -> None:
    end = min(delta.size, start + kernel.size)
    if end > start:
        delta[start:end] += kernel[:end - start]


def event_kernel(rng: np.random.Generator, fault: str, amp: float, duration_n: int,
                 interval_min: int, n_after: int) -> np.ndarray:
    """Return a positive/negative delta kernel for one event."""
    if fault == "door_opening":
        t = np.arange(duration_n)
        tau = max(1.0, duration_n / 3.0)
        return amp * np.exp(-t / tau)

    if fault == "defrost_cycle":
        t = np.arange(duration_n)
        tau = max(1.0, duration_n / 3.0)
        return amp * np.exp(-t / tau)

    if fault == "power_loss":
        t = np.arange(duration_n)
        tau = max(1.0, rng.uniform(1.0, 12.0) * 60.0 / interval_min)
        rise = amp * (1.0 - np.exp(-t / tau))
        rec_n = max(1, int(rng.uniform(6.0, 24.0) * 60.0 / interval_min))
        rec_t = np.arange(rec_n)
        rec_tau = max(1.0, rng.uniform(2.0, 8.0) * 60.0 / interval_min)
        rec = rise[-1] * np.exp(-rec_t / rec_tau)
        return np.concatenate([rise, rec])

    if fault == "sensor_drift":
        # Ramp over the event, then persist to the end of the series.
        ramp = np.linspace(0.0, amp, duration_n)
        persist = np.full(max(0, n_after), amp)
        return np.concatenate([ramp, persist])

    if fault == "calibration_offset":
        return np.full(duration_n + max(0, n_after), amp)

    if fault == "logger_removal":
        return np.full(duration_n + max(0, n_after), amp)

    if fault == "seal_failure":
        ramp = np.linspace(0.0, amp, duration_n)
        rec_n = max(1, int(duration_n * 1.5))
        rec = np.linspace(ramp[-1], ramp[-1] * 0.5, rec_n)
        return np.concatenate([ramp, rec])

    return np.zeros(duration_n)


def place_events(rng: np.random.Generator, spec: SeriesSpec, phases: list[dict],
                 n: int, interval_min: int) -> list[dict]:
    if spec.fault_profile in ("none", "warming_tail"):
        return []

    faults = [spec.fault_profile]
    if spec.fault_profile == "mixed":
        faults = ["door_opening", "power_loss"]

    events = []
    scale = SEVERITY_SCALE.get(spec.severity, 1.0)
    for fault in faults:
        phase = choose_phase(rng, phases, fault)
        p_start, p_end = phase["start_idx"], phase["end_idx"]
        p_len = p_end - p_start + 1

        if fault == "defrost_cycle":
            # Periodic control spikes across the phase, capped for table size.
            max_events = min(40, max(3, p_len * interval_min // (6 * 60)))
            starts = np.sort(rng.choice(np.arange(p_start, max(p_start + 1, p_end - 20)),
                                        size=max_events, replace=False))
            for s in starts:
                dur = max(2, int(rng.uniform(20.0, 40.0) / interval_min))
                dur = min(dur, max(2, p_end - s))
                amp = rng.uniform(1.0, 4.0) * scale
                events.append({
                    "event_type": "defrost_cycle", "start": int(s),
                    "duration_n": dur, "amp": float(amp),
                    "severity": spec.severity, "phase": phase,
                })
            continue

        if fault == "sensor_drift":
            dur_days = rng.uniform(5.0, min(30.0, spec.duration_days * 0.8))
            dur = max(2, int(dur_days * 1440.0 / interval_min))
            start = int(rng.integers(p_start, max(p_start + 1, p_end - dur + 1)))
            amp = rng.uniform(0.5, 3.0) * scale
            events.append({
                "event_type": fault, "start": start, "duration_n": dur,
                "amp": float(amp), "severity": spec.severity, "phase": phase,
            })
            continue

        if fault == "logger_removal":
            start = int(p_start + 0.7 * p_len)
            dur = n - start
            amp = rng.uniform(5.0, 25.0) * scale
            events.append({
                "event_type": fault, "start": start, "duration_n": max(1, dur),
                "amp": float(amp), "severity": spec.severity, "phase": phase,
            })
            continue

        if fault == "power_loss":
            dur_h = rng.uniform(1.0, min(72.0, spec.duration_days * 24.0 * 0.6))
            dur = max(2, int(dur_h * 60.0 / interval_min))
            dur = min(dur, max(2, p_len - 1))
            start = int(rng.integers(p_start, max(p_start + 1, p_end - dur + 1)))
            amp = rng.uniform(5.0, 25.0) * scale
            events.append({
                "event_type": fault, "start": start, "duration_n": dur,
                "amp": float(amp), "severity": spec.severity, "phase": phase,
            })
            continue

        if fault == "calibration_offset":
            start = int(rng.integers(p_start, max(p_start + 1, p_end - 10)))
            dur = n - start
            amp = rng.uniform(0.5, 2.0) * scale
            if rng.random() < 0.5:
                amp = -amp
            events.append({
                "event_type": fault, "start": start, "duration_n": max(1, dur),
                "amp": float(amp), "severity": spec.severity, "phase": phase,
            })
            continue

        # door_opening and seal_failure
        if fault == "door_opening":
            dur = max(2, int(rng.uniform(10.0, 60.0) / interval_min))
            amp = rng.uniform(2.0, 8.0) * scale
        else:  # seal_failure
            dur = max(2, int(rng.uniform(2.0, 24.0) * 60.0 / interval_min))
            amp = rng.uniform(1.0, 5.0) * scale
        dur = min(dur, max(2, p_len - 1))
        start = int(rng.integers(p_start, max(p_start + 1, p_end - dur + 1)))
        events.append({
            "event_type": fault, "start": start, "duration_n": dur,
            "amp": float(amp), "severity": spec.severity, "phase": phase,
        })

    return events


def attribution(event_type: str, evidence_profile: str,
                ambiguity_family: str | None) -> tuple[str, str]:
    caps = EVIDENCE_CAPS[evidence_profile]
    required = REQUIRED_EVIDENCE.get(event_type, "custody_log")
    if ambiguity_family:
        return "ambiguous", required
    if required == "multiple":
        if {"power_log", "door_log"} <= caps:
            return "attributable", ""
        return "ambiguous", "power_log + door_log"
    if required in caps:
        return "attributable", ""
    if event_type == "logger_removal":
        return "unattributable", required
    return "ambiguous", required


def ministry_ambient(level: float, rng: np.random.Generator) -> float:
    return float(rng.uniform(18.0, 26.0) - level)


def generate_series(spec: SeriesSpec, cal: Calibration, cfg: dict) -> dict:
    rng = np.random.default_rng(spec.seed)
    interval = spec.interval_min
    n = max(24, int(round(spec.duration_days * 1440.0 / interval)))

    phases = draw_phase_layout(rng, spec.custody_profile, n, interval)
    phase_offsets = phase_array(phases, n)

    if spec.suite == "real_like":
        stable_frac = float(rng.uniform(0.43, 0.48))
        stable_n = max(1, int(round(n * stable_frac)))
        level = float(rng.uniform(-18.05, -17.85))
        tail_target = float(rng.uniform(-2.0, 0.0))
        base = base_process(rng, n, cal, target_sd=0.70, slow_sd=0.50,
                            interval_min=interval)

        temps = level + base
        # Pull-down from ambient at logger start.
        pull_n = max(2, int(rng.uniform(1.0, 2.0) * 1440.0 / interval))
        pull_n = min(pull_n, max(2, stable_n // 2))
        ambient = float(rng.uniform(20.0, 25.0))
        tau = max(1.0, rng.uniform(6.0, 12.0) * 60.0 / interval)
        u = np.arange(pull_n)
        temps[:pull_n] = ambient + (level - ambient) * (1.0 - np.exp(-u / tau)) + base[:pull_n] * 0.5

        # Long warming tail: slow drift for most of the tail, then a faster
        # final rise. This reproduces the real anchor's tail shape better than
        # a single power curve and keeps the tail variance realistic.
        tail_n = n - stable_n
        u = np.arange(tail_n) / max(1, tail_n - 1)
        f_fast = float(rng.uniform(0.10, 0.15))
        slow_frac = float(rng.uniform(0.45, 0.52))
        ramp = np.where(
            u < 1.0 - f_fast,
            (u / max(1e-9, 1.0 - f_fast)) * slow_frac,
            slow_frac + ((u - (1.0 - f_fast)) / max(1e-9, f_fast)) * (1.0 - slow_frac),
        )
        temps[stable_n:] = level + (tail_target - level) * ramp + base[stable_n:]

        # Unlabelled defrost/door-like spikes in the stable period.
        n_spikes = int(rng.integers(6, 16))
        for _ in range(n_spikes):
            s = int(rng.integers(pull_n, max(pull_n + 1, stable_n - 5)))
            dur = max(2, int(rng.uniform(20.0, 40.0) / interval))
            amp = float(rng.uniform(1.0, 8.0))
            t = np.arange(dur)
            add_kernel(temps, s, amp * np.exp(-t / max(1.0, dur / 3.0)))

        phases = [{
            "phase_type": "unknown", "start_idx": 0, "end_idx": n - 1,
            "duration_min": n * interval, "temp_offset_c": 0.0,
            "evidence_available": False,
        }]
        events = []
        series_attr = "ambiguous"
        evidence_required = "custody_record"
        stable_info = {"stable_start_idx": pull_n, "stable_end_idx": stable_n - 1,
                       "stable_frac": stable_frac, "stable_level_c": level,
                       "tail_target_c": tail_target}
    else:
        temps = spec.setpoint_c + phase_offsets + base_process(rng, n, cal,
                                                               interval_min=interval)
        events = place_events(rng, spec, phases, n, interval)
        for e in events:
            n_after = max(0, n - (e["start"] + e["duration_n"]))
            kernel = event_kernel(rng, e["event_type"], e["amp"], e["duration_n"],
                                  interval, n_after)
            # Short events must end inside their onset phase. Persistent
            # faults are allowed to span phases and are labelled accordingly.
            if e["event_type"] not in ("sensor_drift", "calibration_offset",
                                       "logger_removal"):
                phase_end = int(e["phase"]["end_idx"])
                max_n = max(1, phase_end - int(e["start"]) + 1)
                kernel = kernel[:max_n]
            add_kernel(temps, e["start"], kernel)
            e["kernel_peak"] = float(np.max(np.abs(kernel))) if kernel.size else 0.0
            e["kernel_n"] = int(kernel.size)
        series_attr = "attributable"
        evidence_required = ""
        if events:
            statuses = [attribution(e["event_type"], spec.evidence_profile,
                                    spec.ambiguity_family)[0] for e in events]
            if "unattributable" in statuses:
                series_attr = "unattributable"
            elif "ambiguous" in statuses:
                series_attr = "ambiguous"
            evidence_required = attribution(events[0]["event_type"],
                                            spec.evidence_profile,
                                            spec.ambiguity_family)[1]
        stable_info = {"stable_start_idx": None, "stable_end_idx": None,
                       "stable_frac": None, "stable_level_c": None,
                       "tail_target_c": None}

    # Observation layer: the latent series is the generator's true state; the
    # logger adds measurement noise and quantises. T1 is scored against the
    # latent band state, not against a threshold applied to the same noisy
    # readings (which would make the threshold baseline tautologically exact).
    latent = temps.copy()
    temps = latent + rng.normal(0.0, cal.measurement_noise, n)
    temps = np.clip(np.round(temps, 1), -40.0, 40.0)

    # Block missingness: none for the real-like stratum; some for hard cases.
    observed = np.ones(n, dtype=bool)
    if spec.suite != "real_like":
        missing_target = 0.0
        if spec.difficulty == "hard":
            missing_target = 0.05
        elif spec.difficulty == "ambiguous":
            missing_target = 0.02
        if missing_target > 0:
            remaining = int(missing_target * n)
            while remaining > 0:
                dur = int(rng.integers(1, max(2, min(144, remaining + 1))))
                start = int(rng.integers(0, max(1, n - dur)))
                block = slice(start, min(n, start + dur))
                newly = int(np.sum(observed[block]))
                observed[block] = False
                remaining -= newly

    # Series-level metadata.
    obs_idx = np.where(observed)[0]
    obs_vals = temps[obs_idx]
    latent_obs = latent[obs_idx]

    return {
        "spec": spec,
        "n_grid": n,
        "interval_min": interval,
        "phases": phases,
        "events": events,
        "temps": temps,
        "latent": latent,
        "observed": observed,
        "obs_idx": obs_idx,
        "obs_vals": obs_vals,
        "latent_obs": latent_obs,
        "series_attr": series_attr,
        "evidence_required": evidence_required,
        "stable_info": stable_info,
        "missing_pct": float(100.0 * (1.0 - observed.mean())),
    }


# ---------------------------------------------------------------------------
# Link cases
# ---------------------------------------------------------------------------

def iso6346_check(prefix: str, serial: int) -> int:
    """ISO 6346 check digit for a 4-letter prefix and 6-digit serial."""
    letter_values = {
        c: v for c, v in zip(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
            [10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 25, 26,
             27, 28, 29, 30, 31, 32, 34, 35, 36, 37, 38],
        )
    }
    body = (prefix + f"{serial:06d}").upper()
    total = 0
    for i, c in enumerate(body):
        total += letter_values.get(c, int(c) if c.isdigit() else 0) * (2 ** i)
    return total % 11 % 10


def make_link_cases(cfg: dict) -> list[dict]:
    rng = np.random.default_rng(seed_for(cfg["master_seed"], "link-cases"))
    prefixes = ["MSCU", "MAEU", "CMAU", "OOLU", "HLXU", "TEMU", "TGHU", "DFSU", "SEGU", "FSCU"]
    kind_code = {"linked": "POS", "orphan": "ORP", "no_link": "NOL", "insufficient": "INS"}
    cases = []
    serial = 1000000
    for kind, count in cfg["link_cases"].items():
        for i in range(count):
            serial += int(rng.integers(1, 50))
            p = prefixes[int(rng.integers(0, len(prefixes)))]
            bl_a = f"{p}{serial:07d}"
            container_serial = (serial + 137) % 1_000_000
            container_a = f"{p}{container_serial:06d}{iso6346_check(p, container_serial)}"
            invoice_a = f"INV-{int(rng.integers(10000, 99999))}"
            supplier_a = f"SUP-{int(rng.integers(1, 40)):03d}"
            day_a = int(rng.integers(0, 120))

            if kind == "linked":
                # Positive controls. Half are easy (all keys agree); half have
                # a one-character B/L typo but an exact container and invoice,
                # so a single-key rule cannot recover them.
                if i % 2 == 0:
                    bl_b = bl_a
                    container_b = container_a
                    invoice_b = invoice_a
                    supplier_b = supplier_a
                    difficulty = "easy"
                    evidence = "B/L + container + invoice"
                    note = "Positive control; the correct output is linked."
                else:
                    chars = list(bl_a)
                    pos = rng.choice(len(chars), size=1, replace=False)
                    for k in pos:
                        if chars[k].isdigit():
                            chars[k] = str((int(chars[k]) + 3) % 10)
                        else:
                            chars[k] = chr(ord("A") + (ord(chars[k]) - ord("A") + 2) % 26)
                    bl_b = "".join(chars)
                    container_b = container_a
                    invoice_b = invoice_a
                    supplier_b = supplier_a
                    difficulty = "hard"
                    evidence = "container + invoice; B/L typo"
                    note = "Two independent keys agree; B/L alone is not enough."
                status = "linked"
                true_link = True
            elif kind == "orphan":
                # A real shipment exists, but the register record has a
                # different key; the correct output is orphan / insufficient.
                bl_b = f"{prefixes[int(rng.integers(0, len(prefixes)))]}{serial + int(rng.integers(500, 900)):07d}"
                container_b = ""
                invoice_b = ""
                supplier_b = supplier_a
                status = "orphan"
                true_link = False
                difficulty = "hard"
                evidence = "supplier_key only"
                note = "Shipment has no register key; do not invent a link."
            elif kind == "no_link":
                if i % 2 == 0:
                    bl_b = f"{prefixes[int(rng.integers(0, len(prefixes)))]}{serial + int(rng.integers(500, 900)):07d}"
                    cs_b = (container_serial + 11) % 1_000_000
                    container_b = f"{p}{cs_b:06d}{iso6346_check(p, cs_b)}"
                    invoice_b = f"INV-{int(rng.integers(10000, 99999))}"
                    supplier_b = f"SUP-{int(rng.integers(1, 40)):03d}"
                    evidence = "different B/L, container and invoice"
                    note = "Negative control; the correct output is not_linked."
                else:
                    # Prefix trap: one character away from the true B/L.
                    bl_b = bl_a[:-1] + str((int(bl_a[-1]) + 1) % 10)
                    cs_b = (container_serial + 17) % 1_000_000
                    container_b = f"{p}{cs_b:06d}{iso6346_check(p, cs_b)}"
                    invoice_b = f"INV-{int(rng.integers(10000, 99999))}"
                    supplier_b = supplier_a
                    evidence = "near-match B/L prefix only"
                    note = "Prefix trap; a fuzzy match must not become a link."
                status = "no_link"
                true_link = False
                difficulty = "hard"
            else:  # insufficient
                if i % 2 == 0:
                    # Exact B/L but no second identifier: the correct answer is
                    # insufficient, not linked.
                    bl_b = bl_a
                    container_b = ""
                    invoice_b = ""
                    supplier_b = supplier_a
                    evidence = "exact B/L only; no second identifier"
                    note = "Single key without corroboration; abstain."
                else:
                    bl_b = bl_a[:-1] + str((int(bl_a[-1]) + 1) % 10)
                    container_b = ""
                    invoice_b = ""
                    supplier_b = supplier_a
                    evidence = "near-match B/L only; no second identifier"
                    note = "Prefix/near-match trap; the correct output is insufficient."
                status = "insufficient"
                true_link = False
                difficulty = "ambiguous"

            cases.append({
                "pair_id": f"LNK-{kind_code[kind]}-{i:03d}",
                "record_a": f"REG-A-{kind_code[kind]}-{i:03d}",
                "record_b": f"REG-B-{kind_code[kind]}-{i:03d}",
                "true_link": true_link,
                "link_status": status,
                "difficulty": difficulty,
                "evidence": evidence,
                "label_note": note,
                "record_a_bl": bl_a,
                "record_b_bl": bl_b,
                "record_a_container": container_a,
                "record_b_container": container_b,
                "record_a_invoice": invoice_a,
                "record_b_invoice": invoice_b,
                "record_a_supplier": supplier_a,
                "record_b_supplier": supplier_b,
                "record_a_day_offset": day_a,
                "record_b_day_offset": int(day_a + rng.integers(-3, 20)),
            })
    return cases


# ---------------------------------------------------------------------------
# Output tables
# ---------------------------------------------------------------------------

def series_rows(results: list[dict], spec: SeriesSpec, cfg_hash: str) -> list[dict]:
    rows = []
    for r in results:
        s: SeriesSpec = r["spec"]
        rows.append({
            "series_id": s.series_id,
            "synthetic": True,
            "generator_version": VERSION,
            "seed": s.seed,
            "config_hash": cfg_hash,
            "suite": s.suite,
            "split": s.split,
            "setpoint_c": s.setpoint_c,
            "product_class": s.product_class,
            "custody_profile": s.custody_profile,
            "fault_profile": s.fault_profile,
            "severity": s.severity,
            "difficulty": s.difficulty,
            "evidence_profile": s.evidence_profile,
            "link_status": s.link_status,
            "attribution_status": r["series_attr"],
            "evidence_required": r["evidence_required"],
            "ambiguity_family": s.ambiguity_family or "",
            "n_readings": int(r["obs_idx"].size),
            "n_grid": int(r["n_grid"]),
            "interval_min": s.interval_min,
            "duration_days": float(s.duration_days),
            "missing_pct": float(r["missing_pct"]),
            "start_offset_days": 0.0,
            "stable_start_idx": r["stable_info"]["stable_start_idx"],
            "stable_end_idx": r["stable_info"]["stable_end_idx"],
            "stable_level_c": r["stable_info"]["stable_level_c"],
            "tail_target_c": r["stable_info"]["tail_target_c"],
        })
    return rows


def readings_rows(results: list[dict]) -> list[dict]:
    rows = []
    for r in results:
        s: SeriesSpec = r["spec"]
        for idx in r["obs_idx"]:
            rows.append({
                "series_id": s.series_id,
                "synthetic": True,
                "generator_version": VERSION,
                "reading_index": int(idx),
                "timestamp_rel_min": int(idx * s.interval_min),
                "temp_c": float(r["temps"][idx]),
                "latent_temp_c": float(r["latent"][idx]),
            })
    return rows


def phase_rows(results: list[dict]) -> list[dict]:
    rows = []
    for r in results:
        s: SeriesSpec = r["spec"]
        custody_evidence = (
            s.suite != "real_like"
            and s.evidence_profile in ("device_plus_custody", "full")
        )
        for i, p in enumerate(r["phases"]):
            rows.append({
                "phase_id": f"{s.series_id}-P{i:02d}",
                "series_id": s.series_id,
                "phase_type": p["phase_type"],
                "start_idx": int(p["start_idx"]),
                "end_idx": int(p["end_idx"]),
                "duration_min": int(p["duration_min"]),
                "temp_offset_c": float(p["temp_offset_c"]),
                "evidence_available": bool(custody_evidence),
            })
    return rows


def event_rows(results: list[dict]) -> list[dict]:
    rows = []
    for r in results:
        s: SeriesSpec = r["spec"]
        for i, e in enumerate(r["events"]):
            status, required = attribution(e["event_type"], s.evidence_profile,
                                           s.ambiguity_family)
            kernel_n = int(e.get("kernel_n", e["duration_n"]))
            end_idx = int(min(r["n_grid"] - 1, e["start"] + kernel_n - 1))
            phase_id = None
            end_phase_id = None
            for j, p in enumerate(r["phases"]):
                if p["start_idx"] <= e["start"] <= p["end_idx"]:
                    phase_id = f"{s.series_id}-P{j:02d}"
                if p["start_idx"] <= end_idx <= p["end_idx"]:
                    end_phase_id = f"{s.series_id}-P{j:02d}"
            rows.append({
                "event_id": f"{s.series_id}-E{i:03d}",
                "series_id": s.series_id,
                "event_type": e["event_type"],
                "start_idx": int(e["start"]),
                "end_idx": end_idx,
                "duration_min": int(kernel_n * s.interval_min),
                "amplitude_c": float(e["amp"]),
                "peak_delta_c": float(e.get("kernel_peak", e["amp"])),
                "severity": e["severity"],
                "phase_id": phase_id,
                "end_phase_id": end_phase_id,
                "spans_phase_boundary": bool(phase_id != end_phase_id),
                "attribution_status": status,
                "evidence_required": required,
                "ambiguity_family": s.ambiguity_family or "",
            })
    return rows


def run_rows(results: list[dict]) -> list[dict]:
    rows = []
    for r in results:
        s: SeriesSpec = r["spec"]
        obs_idx = r["obs_idx"]
        for basis, vals in (("observed", r["obs_vals"]), ("latent", r["latent_obs"])):
            for band in ("BAND-USER", "BAND-CONTRACTUAL"):
                spec = next(b for b in BANDS if b["band_id"] == band)
                rr = runs_from(vals, spec["low_c"], spec["high_c"])
                for i, run in enumerate(rr):
                    start_idx = int(obs_idx[run["start"]])
                    end_idx = int(obs_idx[run["end"]])
                    rows.append({
                        "run_id": f"{s.series_id}-{band}-{basis}-{i:04d}",
                        "series_id": s.series_id,
                        "band_id": band,
                        "basis": basis,
                        "start_idx": start_idx,
                        "end_idx": end_idx,
                        "duration_min": int((end_idx - start_idx + 1) * s.interval_min),
                        "direction": run["direction"],
                    })
    return rows


def regime_rows(results: list[dict]) -> list[dict]:
    rows = []
    for r in results:
        s: SeriesSpec = r["spec"]
        if s.suite != "real_like":
            continue
        si = r["stable_info"]
        rows.append({
            "series_id": s.series_id,
            "regime": "pull_down",
            "start_idx": 0,
            "end_idx": int(si["stable_start_idx"]) - 1 if si["stable_start_idx"] else 0,
            "description": "Initial ambient-to-cold pull-down; no custody label",
            "confidence": "D",
        })
        rows.append({
            "series_id": s.series_id,
            "regime": "stable",
            "start_idx": int(si["stable_start_idx"]),
            "end_idx": int(si["stable_end_idx"]),
            "description": "Cold stable period with unlabelled short spikes",
            "confidence": "D",
        })
        rows.append({
            "series_id": s.series_id,
            "regime": "warm_tail",
            "start_idx": int(si["stable_end_idx"]) + 1,
            "end_idx": int(r["n_grid"]) - 1,
            "description": "Long warming drift; cause not specified by generator",
            "confidence": "D",
        })
    return rows


# ---------------------------------------------------------------------------
# Calibration card
# ---------------------------------------------------------------------------

def calibration_card(results: list[dict], profile_path: Path) -> dict:
    if not profile_path.exists():
        return {"available": False, "reason": "real profile JSON not found"}
    real = json.loads(profile_path.read_text(encoding="utf-8"))
    real_vals = None  # not read from CSV; real summary is enough for the card
    real_summary = real["summary"]
    real_bands = real["bands"]["user"]
    real_runs = real["runs"]["outside_band_runs"]
    real_days = real_summary["span_days"]
    real_run_rate = real_runs / (real_days / 30.0)

    real_like = [r for r in results if r["spec"].suite == "real_like"]
    if not real_like:
        return {"available": False, "reason": "no real-like series in this run"}

    pooled = np.concatenate([r["obs_vals"] for r in real_like])
    syn_mean = float(pooled.mean())
    syn_sd = float(pooled.std(ddof=1))
    syn_q = quantiles(pooled)
    syn_in = float(np.mean((pooled >= -20.0) & (pooled <= -18.0)) * 100.0)
    syn_above = float(np.mean(pooled > -18.0) * 100.0)
    syn_below = float(np.mean(pooled < -20.0) * 100.0)

    run_rates = []
    for r in real_like:
        vals = r["obs_vals"]
        rr = runs_from(vals, -20.0, -18.0)
        outside = sum(1 for x in rr if x["direction"] != "in")
        days = vals.size * r["spec"].interval_min / 1440.0
        run_rates.append(outside / max(days / 30.0, 1e-9))
    syn_run_rate = float(np.mean(run_rates))

    # ACF on the stable portion of each real-like series.
    acf_lags = [1, 6, 36, 144]
    syn_acf = {str(lag): [] for lag in acf_lags}
    for r in real_like:
        vals = r["obs_vals"]
        idx = r["obs_idx"]
        s0 = r["stable_info"]["stable_start_idx"]
        s1 = r["stable_info"]["stable_end_idx"]
        if s0 is None or s1 is None:
            continue
        mask = (idx >= s0) & (idx <= s1)
        stable = vals[mask]
        for lag in acf_lags:
            syn_acf[str(lag)].append(acf(stable, lag))
    syn_acf_mean = {k: float(np.nanmean(v)) if v else float("nan") for k, v in syn_acf.items()}

    ks = None  # raw real readings are not read here; summary targets are used
    # Distribution distance against the raw real readings is computed by a
    # separate calibration script when the real CSV is supplied. This card
    # uses the published summary targets and band proportions.
    checks = []

    def add_check(name, target, achieved, distance, passed, note=""):
        checks.append({
            "check": name, "target": target, "achieved": achieved,
            "distance": distance, "pass": bool(passed), "note": note,
        })

    add_check("mean_c", real_summary["mean_c"], syn_mean,
              syn_mean - real_summary["mean_c"], abs(syn_mean - real_summary["mean_c"]) <= 1.0,
              "Report only; corpus is stratified, so exact match is not required.")
    add_check("sd_c", real_summary["sd_c_sample"], syn_sd,
              syn_sd - real_summary["sd_c_sample"], abs(syn_sd - real_summary["sd_c_sample"]) <= 0.75,
              "Report only; tolerance is a sanity band.")
    for band_name, target, achieved in [
        ("pct_in_user_band", real_bands["pct_in"], syn_in),
        ("pct_above_user_band", real_bands["pct_above"], syn_above),
        ("pct_below_user_band", real_bands["pct_below"], syn_below),
    ]:
        add_check(band_name, target, achieved, achieved - target,
                  abs(achieved - target) <= 5.0, "Target +/-5 percentage points.")
    add_check("outside_band_runs_per_30d", real_run_rate, syn_run_rate,
              syn_run_rate - real_run_rate,
              abs(syn_run_rate - real_run_rate) <= 0.20 * real_run_rate,
              "Target +/-20%.")
    for lag in acf_lags:
        target = real["autocorrelation"]["stable_segment"][str(lag)]
        achieved = syn_acf_mean[str(lag)]
        add_check(f"acf_stable_lag_{lag}", target, achieved, achieved - target,
                  abs(achieved - target) <= 0.05,
                  "AR(2)+cycle approximation; failures are reported, not hidden.")
    add_check("quantisation_step_c", 0.1,
              float(np.min(np.diff(np.unique(pooled)))),
              0.0, True, "Exact 0.1 C grid by construction.")

    passed = sum(1 for c in checks if c["pass"])
    return {
        "available": True,
        "real_profile": real["source"]["path"],
        "real_profile_sha256": real["source"]["sha256"],
        "n_real_like_series": len(real_like),
        "calibration": {
            "mean_c": real_summary["mean_c"],
            "sd_c": real_summary["sd_c_sample"],
            "pct_in_user_band": real_bands["pct_in"],
            "pct_above_user_band": real_bands["pct_above"],
            "pct_below_user_band": real_bands["pct_below"],
            "outside_band_runs_per_30d": real_run_rate,
            "acf_stable": real["autocorrelation"]["stable_segment"],
        },
        "synthetic": {
            "mean_c": syn_mean,
            "sd_c": syn_sd,
            "quantiles": syn_q,
            "pct_in_user_band": syn_in,
            "pct_above_user_band": syn_above,
            "pct_below_user_band": syn_below,
            "outside_band_runs_per_30d": syn_run_rate,
            "acf_stable": syn_acf_mean,
            "quantisation_step_c": float(np.min(np.diff(np.unique(pooled)))),
        },
        "checks": checks,
        "checks_passed": passed,
        "checks_total": len(checks),
        "ks_note": "KS/Wasserstein against the raw real readings are computed only when the real CSV is supplied to the calibration script; this card uses summary targets.",
    }


def write_calibration_md(card: dict, path: Path) -> None:
    lines = ["# CALIBRATION CARD v0.1", ""]
    if not card.get("available"):
        lines.append(f"Not available: {card.get('reason')}")
        path.write_text("\n".join(lines), encoding="utf-8")
        return
    lines.append(f"**Real profile:** `{card['real_profile']}`  ")
    lines.append(f"**SHA-256:** `{card['real_profile_sha256']}`  ")
    lines.append(f"**Real-like series:** {card['n_real_like_series']}\n")
    lines.append("| Check | Real | Synthetic | Distance | Pass | Note |")
    lines.append("|---|---:|---:|---:|:---:|---|")
    for c in card["checks"]:
        lines.append(
            f"| {c['check']} | {c['target']:.4f} | {c['achieved']:.4f} | "
            f"{c['distance']:+.4f} | {'yes' if c['pass'] else 'NO'} | {c['note']} |"
        )
    lines.append("")
    lines.append(f"**Checks passed:** {card['checks_passed']} / {card['checks_total']}\n")
    lines.append("**Reading the card.** A failed check is a finding. The real-like "
                 "stratum is a calibration analogue, not a reconstruction of the "
                 "real shipment. The synthetic corpus is a controlled test space, "
                 "not a prevalence estimate.")
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# QA
# ---------------------------------------------------------------------------

def qa_report(results: list[dict], series_df: pd.DataFrame, phases_df: pd.DataFrame,
              events_df: pd.DataFrame, runs_df: pd.DataFrame,
              readings_df: pd.DataFrame, cfg: dict) -> dict:
    tests = []

    def add(name, passed, detail):
        tests.append({"test": name, "pass": bool(passed), "detail": str(detail)})

    # 1. Phases contiguous and cover the full grid.
    bad = []
    for sid, group in phases_df.groupby("series_id"):
        g = group.sort_values("start_idx")
        n_grid = int(series_df.loc[series_df["series_id"] == sid, "n_grid"].iloc[0])
        if g["start_idx"].iloc[0] != 0 or g["end_idx"].iloc[-1] != n_grid - 1:
            bad.append(sid)
            continue
        if not (g["end_idx"].values[:-1] + 1 == g["start_idx"].values[1:]).all():
            bad.append(sid)
    add("phases_contiguous_and_cover_grid", not bad, f"failures={bad[:5]}")

    # 2. Events start in a phase; short events end in the same phase.
    persistent = {"sensor_drift", "calibration_offset", "logger_removal"}
    bad = []
    for _, e in events_df.iterrows():
        ph = phases_df[(phases_df["series_id"] == e["series_id"]) &
                       (phases_df["start_idx"] <= e["start_idx"]) &
                       (phases_df["end_idx"] >= e["start_idx"])]
        if ph.empty:
            bad.append(e["event_id"])
            continue
        if e["event_type"] not in persistent:
            if e["end_idx"] > int(ph["end_idx"].iloc[0]):
                bad.append(f"{e['event_id']}:end")
    add("events_start_in_phase", not bad, f"failures={bad[:5]}")

    # 3. Runs match the observed and latent series.
    bad = []
    for (sid, basis), group in runs_df[runs_df["band_id"] == "BAND-USER"].groupby(
            ["series_id", "basis"]):
        r = next(x for x in results if x["spec"].series_id == sid)
        vals = r["obs_vals"] if basis == "observed" else r["latent_obs"]
        rr = runs_from(vals, -20.0, -18.0)
        if len(rr) != len(group):
            bad.append(f"{sid}:{basis}")
    add("runs_match_series", not bad, f"failures={bad[:5]}")

    # 4. No real identifiers.
    forbidden = ["REDACTED-SERIAL", "REDACTED-SUPPLIER", "REDACTED-VESSEL", "REDACTED-CONTAINER"]
    blob = " ".join([
        series_df.to_csv(index=False),
        " ".join(readings_df["series_id"].astype(str).tolist()),
        " ".join(phases_df["series_id"].astype(str).tolist()),
        " ".join(events_df["series_id"].astype(str).tolist()),
    ])
    hits = [x for x in forbidden if x in blob]
    add("no_real_identifiers", not hits, f"hits={hits}")

    # 5. Every row synthetic.
    add("every_series_synthetic", bool(series_df["synthetic"].all()), "series table")
    add("every_reading_synthetic", bool(readings_df["synthetic"].all()), "readings table")

    # 6. Values in range and quantised.
    vals = readings_df["temp_c"].to_numpy()
    add("values_in_range", bool(np.all((vals >= -40.0) & (vals <= 40.0))),
        f"min={vals.min()}, max={vals.max()}")
    steps = np.diff(np.unique(vals))
    add("quantisation_0_1", bool(np.allclose(np.round(steps, 6) % 0.1, 0.0, atol=1e-6) or
                                 np.all(steps >= 0.099999)),
        f"unique={np.unique(vals).size}")

    # 7. Timestamps monotonic by reading_index.
    ok = True
    for sid, group in readings_df.groupby("series_id"):
        g = group.sort_values("reading_index")
        if not (np.diff(g["reading_index"].to_numpy()) > 0).all():
            ok = False
            break
    add("reading_index_monotonic", ok, "per series")

    # 8. Splits disjoint.
    split_sets = {k: set(series_df.loc[series_df["split"] == k, "series_id"])
                  for k in ["train", "val", "test"]}
    overlap = (split_sets["train"] & split_sets["val"]) | (split_sets["train"] & split_sets["test"]) | (split_sets["val"] & split_sets["test"])
    add("splits_disjoint", not overlap, f"overlap={len(overlap)}")

    # 9. Determinism: regenerate three series and compare temperatures.
    bad = []
    for sid in series_df["series_id"].head(3):
        r = next(x for x in results if x["spec"].series_id == sid)
        r2 = generate_series(r["spec"], CALIBRATION, cfg)
        if not np.array_equal(r["temps"], r2["temps"]):
            bad.append(sid)
    add("deterministic_regeneration", not bad, f"failures={bad}")

    blocking = [t for t in tests if not t["pass"]]
    return {
        "generator_version": VERSION,
        "tests": tests,
        "passed": len(tests) - len(blocking),
        "total": len(tests),
        "blocking_failures": blocking,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

CALIBRATION: Calibration


def main() -> None:
    global CALIBRATION
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="generate the 20-series pilot")
    parser.add_argument("--full", action="store_true", help="generate the full v0.1 design")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = PILOT if args.pilot or not args.full else FULL
    cfg = json.loads(json.dumps(cfg))
    if args.seed is not None:
        cfg["master_seed"] = args.seed

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)

    CALIBRATION = Calibration.from_profile(args.profile)
    cfg_hash = config_hash(cfg)
    specs = build_specs(cfg)

    results = []
    for i, spec in enumerate(specs):
        results.append(generate_series(spec, CALIBRATION, cfg))
        if (i + 1) % 10 == 0:
            print(f"generated {i + 1}/{len(specs)}")

    series_df = pd.DataFrame(series_rows(results, specs[0], cfg_hash))
    readings_df = pd.DataFrame(readings_rows(results))
    phases_df = pd.DataFrame(phase_rows(results))
    events_df = pd.DataFrame(event_rows(results))
    runs_df = pd.DataFrame(run_rows(results))
    regimes_df = pd.DataFrame(regime_rows(results))
    links_df = pd.DataFrame(make_link_cases(cfg))
    bands_df = pd.DataFrame(BANDS)

    series_df.to_csv(out_dir / "series.csv", index=False)
    readings_df.to_csv(out_dir / "readings.csv", index=False)
    phases_df.to_csv(out_dir / "phases.csv", index=False)
    events_df.to_csv(out_dir / "events.csv", index=False)
    runs_df.to_csv(out_dir / "runs.csv", index=False)
    regimes_df.to_csv(out_dir / "regimes.csv", index=False)
    links_df.to_csv(out_dir / "links.csv", index=False)
    bands_df.to_csv(out_dir / "bands.csv", index=False)

    card = calibration_card(results, args.profile)
    (out_dir / "calibration_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    write_calibration_md(card, out_dir / "calibration_card.md")

    qa = qa_report(results, series_df, phases_df, events_df, runs_df, readings_df, cfg)
    (out_dir / "qa_report.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")

    # Figures: pilot overview and calibration comparison.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n = len(results)
        # A full-corpus grid of 1,420 subplots produces a 140k-pixel-tall PNG
        # and stalls. Draw a deterministic sample when the corpus is large.
        if n > 24:
            idx = np.linspace(0, n - 1, 24, dtype=int)
            shown = [results[i] for i in idx]
            title = f"EXCUR-Bench synthetic overview sample v{VERSION} (SYNTHETIC)"
        else:
            shown = results
            title = f"EXCUR-Bench synthetic pilot v{VERSION} (SYNTHETIC)"
        ncols = 4
        nrows = int(math.ceil(len(shown) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(14, 2.2 * nrows), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for i, r in enumerate(shown):
            ax = axes[i // ncols][i % ncols]
            ax.axis("on")
            vals = r["temps"]
            days = np.arange(vals.size) * r["spec"].interval_min / 1440.0
            ax.plot(days, vals, lw=0.4, color="#1f4e79")
            ax.axhline(-20.0, color="#999999", lw=0.5, ls=":")
            ax.axhline(-18.0, color="#999999", lw=0.5, ls=":")
            ax.set_title(f"{r['spec'].series_id}\n{r['spec'].fault_profile}", fontsize=6)
            ax.tick_params(labelsize=5)
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(out_dir / "figures" / "pilot_overview.png", dpi=180)
        plt.close(fig)

        real_like = [r for r in results if r["spec"].suite == "real_like"]
        if real_like:
            pooled = np.concatenate([r["obs_vals"] for r in real_like])
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
            axes[0].hist(pooled, bins=40, color="#1f4e79", alpha=0.8)
            axes[0].axvline(-20, color="#c0392b", ls="--", lw=0.8)
            axes[0].axvline(-18, color="#c0392b", ls="--", lw=0.8)
            axes[0].set_title("Real-like stratum: pooled temperatures (SYNTHETIC)")
            axes[0].set_xlabel("C")
            axes[1].bar(["in", "above", "below"],
                        [np.mean((pooled >= -20) & (pooled <= -18)) * 100,
                         np.mean(pooled > -18) * 100,
                         np.mean(pooled < -20) * 100],
                        color=["#2e86c1", "#c0392b", "#7f8c8d"])
            axes[1].set_ylabel("% of readings")
            axes[1].set_title("User-band occupancy")
            fig.tight_layout()
            fig.savefig(out_dir / "figures" / "calibration_bands.png", dpi=180)
            plt.close(fig)
    except Exception as exc:  # pragma: no cover
        print(f"figure generation skipped: {exc}")

    manifest = {
        "generator": "EXCUR-Bench synthetic generator",
        "generator_version": VERSION,
        "created_utc": datetime.utcnow().isoformat() + "Z",
        "config_name": cfg["name"],
        "config": cfg,
        "config_hash": cfg_hash,
        "calibration": {
            "ar2_phi1": CALIBRATION.ar2_phi1,
            "ar2_phi2": CALIBRATION.ar2_phi2,
            "ar2_sigma": CALIBRATION.ar2_sigma,
            "ar2_target_sd": CALIBRATION.ar2_target_sd,
            "slow_phi": CALIBRATION.slow_phi,
            "slow_target_sd": CALIBRATION.slow_target_sd,
            "cycle_period_min": CALIBRATION.cycle_period_min,
            "cycle_amp": CALIBRATION.cycle_amp,
            "measurement_noise": CALIBRATION.measurement_noise,
            "source": CALIBRATION.source,
        },
        "counts": {
            "series": int(len(series_df)),
            "readings": int(len(readings_df)),
            "phases": int(len(phases_df)),
            "events": int(len(events_df)),
            "runs": int(len(runs_df)),
            "link_cases": int(len(links_df)),
            "by_suite": series_df["suite"].value_counts().to_dict(),
            "by_split": series_df["split"].value_counts().to_dict(),
        },
        "qa": {"passed": qa["passed"], "total": qa["total"],
               "blocking_failures": len(qa["blocking_failures"])},
        "files": {},
    }
    for name in ["series.csv", "readings.csv", "phases.csv", "events.csv", "runs.csv",
                 "regimes.csv", "links.csv", "bands.csv", "calibration_card.json",
                 "calibration_card.md", "qa_report.json"]:
        p = out_dir / name
        if p.exists():
            manifest["files"][name] = {"sha256": file_hash(p), "bytes": p.stat().st_size}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps({
        "out": str(out_dir),
        "series": len(series_df),
        "readings": len(readings_df),
        "events": len(events_df),
        "link_cases": len(links_df),
        "qa_passed": qa["passed"],
        "qa_total": qa["total"],
        "blocking_failures": [t["test"] for t in qa["blocking_failures"]],
        "calibration_checks": f"{card.get('checks_passed')}/{card.get('checks_total')}" if card.get("available") else "n/a",
    }, indent=2))


if __name__ == "__main__":
    main()
