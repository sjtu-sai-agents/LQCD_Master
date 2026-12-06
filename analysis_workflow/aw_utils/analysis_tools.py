from __future__ import annotations

"""Controlled data-inspection and result-reading tools for the LLM.

The `BuiltinToolClient.execute` tool gives the LLM arbitrary Python execution,
which is powerful but prone to the "re-read 201 files every round" pathology
already diagnosed. This module exposes narrow, read-only, deterministic helpers
that answer the common questions the LLM actually needs (listing data files,
reading a bounded slice, reading results.json) without re-implementing full
data-loading pipelines.

These are plain functions (not a Feishu/MCP tool schema): they are meant to be
called from `execute` snippets or wired into a future tool schema, and they are
all read-only and bounded.
"""

from pathlib import Path
from typing import Any

from utils.io_utils import load_json


def list_data_files(data_location: str | Path, max_files: int = 500) -> dict[str, Any]:
    """List recognized data files under a location (bounded)."""
    loc = Path(data_location).expanduser()
    supported = {".npy", ".npz", ".h5", ".hdf5", ".csv", ".txt", ".dat"}
    if loc.is_file():
        files = [str(loc)] if loc.suffix.lower() in supported else []
        return {"location": str(loc), "n_files": len(files), "files": files}
    if not loc.is_dir():
        return {"location": str(loc), "exists": False, "n_files": 0, "files": []}

    files: list[str] = []
    for p in sorted(loc.rglob("*")):
        if p.is_file() and p.suffix.lower() in supported:
            files.append(str(p))
            if len(files) >= max_files:
                break
    return {"location": str(loc), "exists": True, "n_files": len(files), "files": files}


def read_bounded_text(path: str | Path, max_lines: int = 20, max_bytes: int = 8192) -> dict[str, Any]:
    """Read a bounded prefix of a (text) data file — safe for large inputs."""
    p = Path(path)
    if not p.is_file():
        return {"path": str(p), "exists": False}
    if p.suffix.lower() not in {".txt", ".dat", ".csv"}:
        return {"path": str(p), "exists": True, "warning": "not a text data file; use read_results for json"}

    lines: list[str] = []
    total_bytes = 0
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if i >= max_lines or total_bytes >= max_bytes:
                    break
                lines.append(line.rstrip("\n"))
                total_bytes += len(line)
    except Exception as exc:  # noqa: BLE001
        return {"path": str(p), "exists": True, "error": str(exc)}

    return {"path": str(p), "exists": True, "n_lines": len(lines), "lines": lines, "truncated": total_bytes >= max_bytes}


def read_results(results_path: str | Path) -> dict[str, Any]:
    """Read results.json, returning {} if missing/unreadable (never raises)."""
    p = Path(results_path)
    if not p.is_file():
        return {"exists": False, "path": str(p)}
    try:
        data = load_json(p)
        return {"exists": True, "path": str(p), "results": data}
    except Exception as exc:  # noqa: BLE001
        return {"exists": True, "path": str(p), "error": str(exc)}
