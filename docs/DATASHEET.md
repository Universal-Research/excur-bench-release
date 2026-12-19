# Datasheet — EXCUR-Bench v0.1.1 (corpus v0.1)

## Motivation

Cold-chain evidence is split across device exports, custody handoffs and
commercial registers. Point-wise anomaly benchmarks collapse observation,
custody and attribution into one label. EXCUR-Bench separates the three and
scores event-level detection, custody boundaries, selective prediction and
record linkage.

## Composition

- 1,420 synthetic temperature series; 6,263,693 readings.
- 8,180 custody-phase rows; 2,454 event rows; 100 synthetic link pairs.
- Suites: A (clean regimes, 600), B (fault matrix, 560), C (ambiguity, 160),
  R (real-like calibration analogue, 100); plus 100 synthetic link pairs in
  `links.csv`.
- Splits: 994 train / 213 validation / 213 test.
- One restricted real anchor (16,000 readings) is described by aggregate
  statistics only and is not included.

## Collection

The real anchor is a device export from a frozen-seafood import. The available
export has no container crosswalk and no linked custody or power record.
Synthetic series are generated, not collected. Every synthetic row is marked
`synthetic = true`.

## Preprocessing

Canonical identifier normalisation for T4; 0.1 °C quantisation; 10- and
15-minute sampling; 0–5% missingness; no clock drift or duplicate timestamps in
v0.1. Latent temperatures are evaluation-only and are never model inputs.

## Uses

Detection of band-relative excursions; custody-phase segmentation; event
classification with abstention; linkage/orphan stress testing; calibration
research; teaching and methods comparison.

## Non-uses

Causal attribution of the real warm tail; cargo-damage or food-safety
determination; insurance or liability adjudication; prevalence estimation;
operational deployment without field validation.

## Limitations

One real series; generator-authored labels; the stable segment is
under-dispersed and over-persistent at one hour; the full-series KS target
fails; event shapes are not engineer-validated; T3 is closed-set and gives the
event window; T4 is a designed case mix. See the paper and
`calibration/calibration_v0.2.md`.

## Maintenance

Versioned corpus, manifest hashes, deterministic seeds and an issue tracker at
the anonymous release location. Changes that alter the corpus must increment
the version and record new hashes.
