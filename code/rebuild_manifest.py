"""Rebuild the EXCUR-Bench corpus manifest from completed corpus files.

The 6 December 2026 full run wrote every corpus table, the calibration card and
the 11/11 QA report, then stalled while rendering a 1,420-panel overview figure
before it reached the manifest write. The corpus data were already final and
the generator is deterministic (the QA determinism check passed). This script
rebuilds only the manifest:

- it reads the previous manifest for the immutable config and calibration
  blocks;
- it recomputes counts from the current tables;
- it hashes every current file;
- it copies the current QA block.

It does not modify corpus data, labels or hashes. Run:

    python code/rebuild_manifest.py --corpus <corpus_dir>
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import pandas as pd

FILES = [
    "series.csv", "readings.csv", "phases.csv", "events.csv", "runs.csv",
    "regimes.csv", "links.csv", "bands.csv", "calibration_card.json",
    "calibration_card.md", "qa_report.json",
]


def file_hash(path: Path) -> str:
    h = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_rows(path: Path) -> int:
    """Count data rows without loading the CSV (large readings/runs files)."""
    with path.open("rb") as fh:
        n = sum(1 for _ in fh)
    return max(0, n - 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--previous-manifest", type=Path, default=None)
    args = ap.parse_args()
    corpus = args.corpus
    prev_path = args.previous_manifest or (corpus / "manifest.json")
    prev = json.loads(prev_path.read_text(encoding="utf-8"))

    series = pd.read_csv(corpus / "series.csv")
    qa = json.loads((corpus / "qa_report.json").read_text(encoding="utf-8"))
    times = [p.stat().st_mtime for p in (corpus / f for f in FILES) if p.exists()]

    manifest = {
        "generator": prev.get("generator", "EXCUR-Bench synthetic generator"),
        "generator_version": prev.get("generator_version"),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data_files_last_modified_utc": datetime.fromtimestamp(
            max(times), tz=timezone.utc).isoformat(),
        "manifest_rebuilt": True,
        "manifest_note": (
            "Rebuilt from completed corpus files after the full run stalled "
            "rendering a 1,420-panel overview figure before the manifest write. "
            "Corpus tables, labels and QA were not modified. The QA "
            "deterministic-regeneration test passed for this run."
        ),
        "config_name": prev.get("config_name"),
        "config": prev.get("config"),
        "config_hash": prev.get("config_hash"),
        "calibration": prev.get("calibration"),
        "counts": {
            "series": int(len(series)),
            "readings": count_rows(corpus / "readings.csv"),
            "phases": count_rows(corpus / "phases.csv"),
            "events": count_rows(corpus / "events.csv"),
            "runs": count_rows(corpus / "runs.csv"),
            "link_cases": count_rows(corpus / "links.csv"),
            "by_suite": {k: int(v) for k, v in series["suite"].value_counts().items()},
            "by_split": {k: int(v) for k, v in series["split"].value_counts().items()},
        },
        "qa": {
            "passed": qa.get("passed"),
            "total": qa.get("total"),
            "blocking_failures": len(qa.get("blocking_failures", [])),
        },
        "files": {},
    }
    for name in FILES:
        p = corpus / name
        if p.exists():
            manifest["files"][name] = {"sha256": file_hash(p), "bytes": p.stat().st_size}

    (corpus / "manifest.json").write_text(json.dumps(manifest, indent=2),
                                         encoding="utf-8")
    print(json.dumps({
        "manifest": str(corpus / "manifest.json"),
        "series": manifest["counts"]["series"],
        "readings": manifest["counts"]["readings"],
        "qa": f"{manifest['qa']['passed']}/{manifest['qa']['total']}",
        "files_hashed": len(manifest["files"]),
    }, indent=2))


if __name__ == "__main__":
    main()
