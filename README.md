# EXCUR-Bench v0.1.1 — anonymized release (corpus v0.1)

**Anonymous submission for the DLI 2027 datasets-and-benchmarks track.**
This package contains the generator, configuration, labels, baseline code,
documentation and a reproducible sample for EXCUR-Bench. It does **not**
contain the restricted real logger series, the 450 MB full readings table, or
any author, institution or shipment identifier.

## Quick start

```bash
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements_v0.1.txt

# 1. Smoke-test the harness on the included 40-series sample
python code/eval_v0.1.py --corpus corpus_v0.1_sample --out eval_v0.1/sample

# 2. Regenerate the full synthetic corpus (deterministic)
python code/generator_v0.1.py --full
# writes generated/corpus_v0.1/ (about 750 MB uncompressed)

# 3. Reproduce the paper's baselines and ablations
python code/eval_v0.1.py --corpus generated/corpus_v0.1 --out eval_v0.1/full
python code/ablation_v0.1.py --experiments all

# 4. Regenerate the synthetic-result figures
python code/paper_figures_v0.1.py --eval eval_v0.1/full \
  --ablations eval_v0.1/ablations --out figures
```

The full run took 672 seconds for T1–T4 on the reference machine; T1 dominates.
The generator is deterministic given `master_seed = 20261206`; per-series
seeds are `SHA-256(master_seed:series_id)`.

## What is included

| Path | Content |
|---|---|
| `code/` | Generator, T1–T4 evaluation harness, ablation harness, manifest rebuilder, figure code. |
| `config/` | Full v0.1 configuration, public calibration profile, SHA-256 of the compiled paper. |
| `labels/` | Full series, phase, event, run, link and band labels, gzip-compressed; QA report; corpus manifest; calibration card. |
| `corpus_v0.1_sample/` | 40-series smoke-test corpus with readings, phases, events, links and bands. |
| `results/` | Baseline metrics and ablation tables used in the paper (paths sanitized). |
| `calibration/` | Calibration card v0.2 (aggregate statistics only). |
| `figures/` | Paper figures 2–8, regenerated from the released results. |
| `docs/` | Datasheet, provenance, compliance and acceptable-use notes. |
| `hashes/SHA256SUMS.txt` | SHA-256 of every released file. |

## What is not included

- The raw real logger CSV. It is restricted and is not redistributed.
- `readings.csv` for the full corpus (450 MB). Regenerate it from the seed.
- Figures 1 and 9, which display the restricted real anchor.
- Any container, vessel, bill-of-lading, supplier or claim identifier from real
  operations. The link cases are synthetic.

## Verify the release

```bash
sha256sum -c hashes/SHA256SUMS.txt
```

On Windows PowerShell:

```powershell
Get-Content hashes/SHA256SUMS.txt | ForEach-Object {
  $h, $p = $_ -split '  ', 2
  if ((Get-FileHash $p -Algorithm SHA256).Hash.ToLower() -ne $h) { Write-Error $p }
}
```

## Licence and acceptable use

Code is released under the MIT licence (`LICENSE-CODE`). Synthetic data and
aggregate labels are released under CC BY 4.0 (`LICENSE-DATA`). The aggregate
real-anchor profile is provided for calibration and reproducibility only; do
not attempt to re-identify the device, shipment, supplier or individual, and do
not use the material for compliance, liability or insurance adjudication. See
`docs/COMPLIANCE_AND_ACCESS.md` and `TERMS.md`.

## Release notes

v0.1.1 corrects T1 event matching in code and results to temporal IoU,
updates `labels/calibration_card.*` to calibration card v0.2 (15/20 checks),
fixes the datasheet suite list (the 100 link pairs are in `links.csv`, not a
series suite), and records the corrected paper hash. Corpus v0.1 is unchanged
from v0.1.0.

## Known limits

One real anchor; generator-authored event and phase labels; partially calibrated
synthetic process; designed T4 case mix; no field prevalence estimates. Read
`docs/DATASHEET.md` before using the benchmark.
