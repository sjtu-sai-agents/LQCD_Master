from __future__ import annotations

"""Locate, read and normalize Measurement workflow JSON metadata.

The root Measurement workflow writes JSON metadata describing the measured
observables (file type, format, shape, output naming). The Analysis workflow's
Data Intake is supposed to read this metadata to avoid re-guessing facts the
Measurement side already recorded.

This module is a lightweight, read-only loader: it locates a metadata JSON,
normalizes it into a flat dict, and returns a summary suitable for inclusion
in the data profile. It never writes and never mutates Measurement artifacts.
"""

from pathlib import Path
from typing import Any

from utils.io_utils import load_json

# Common keys the Measurement workflow metadata is expected to carry.
_NORMALIZED_KEYS = (
    "observable",
    "file_type",
    "format",
    "shape",
    "dtype",
    "output_naming",
    "ensemble",
)


def locate_metadata(run_dir: Path) -> Path | None:
    """Find a Measurement metadata JSON under a run/measurement directory.

    Search order: run_dir's own metadata.json, then any `*metadata*.json`,
    then a `measurement/` subdirectory. Returns the first existing file or None.
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return None

    candidates = [
        run_dir / "metadata.json",
        run_dir / "measurement_metadata.json",
    ]
    for c in candidates:
        if c.is_file():
            return c

    for pattern in ("*metadata*.json", "measurement/*.json"):
        hits = sorted(run_dir.glob(pattern))
        if hits:
            return hits[0]

    return None


def load_metadata(path: Path) -> dict[str, Any]:
    """Load a Measurement metadata JSON, returning {} if unreadable."""
    path = Path(path)
    if not path.is_file():
        return {}
    try:
        data = load_json(path)
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def normalize_metadata(raw: dict[str, Any]) -> dict[str, Any]:
    """Flatten a Measurement metadata dict into a normalized summary.

    Keeps only known/useful keys (plus any extra top-level scalars), and always
    returns a dict with the standard keys present (None when missing).
    """
    if not isinstance(raw, dict):
        raw = {}
    summary: dict[str, Any] = {k: raw.get(k) for k in _NORMALIZED_KEYS}
    # Preserve a few non-standard but clearly-structured blocks.
    for block in ("ensemble", "configs", "lattice"):
        if isinstance(raw.get(block), dict):
            summary[block] = raw[block]
    return summary


def extract_measurement_summary(run_dir: Path) -> dict[str, Any]:
    """One-shot helper: locate + load + normalize Measurement metadata.

    Returns {"found": bool, "path": str|None, "summary": {...}}.
    """
    meta_path = locate_metadata(run_dir)
    if meta_path is None:
        return {"found": False, "path": None, "summary": {}}
    return {
        "found": True,
        "path": str(meta_path),
        "summary": normalize_metadata(load_metadata(meta_path)),
    }
