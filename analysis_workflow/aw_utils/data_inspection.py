from __future__ import annotations

"""Controlled, read-only inspection of raw analysis data files.

Supports `.npy`, `.npz`, `.h5`/`.hdf5` and `.csv` inputs. This module NEVER
performs destructive operations: it only reads headers, shapes, dtypes and
bounded sample statistics. It is safe to call on user-provided data where the
full dataset may be large.
"""

import json
from pathlib import Path
from typing import Any

MAX_SAMPLE_ROWS = 200
MAX_SAMPLE_ELEMENTS = 10_000


def inspect_data_file(path: Path) -> dict[str, Any]:
    """Inspect a single data file and return a normalized profile fragment."""
    path = Path(path)
    if not path.exists() or not path.is_file():
        return {"path": str(path), "exists": False, "error": "file_not_found"}

    suffix = path.suffix.lower()
    result: dict[str, Any] = {"path": str(path), "exists": True, "suffix": suffix}

    try:
        if suffix == ".npy":
            _inspect_npy(path, result)
        elif suffix == ".npz":
            _inspect_npz(path, result)
        elif suffix in {".h5", ".hdf5"}:
            _inspect_h5(path, result)
        elif suffix == ".csv":
            _inspect_csv(path, result)
        elif suffix in {".txt", ".dat"}:
            _inspect_txt(path, result)
        else:
            result["error"] = f"unsupported_suffix:{suffix}"
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"

    return result


SUPPORTED_SUFFIXES = {".npy", ".npz", ".h5", ".hdf5", ".csv", ".txt", ".dat"}


def discover_data_files(directory: Path) -> list[str]:
    """Discover data files in a directory using a single, deterministic rule.

    This is the **only** place in the analysis workflow that enumerates data
    files. Downstream stages (planner, executor) must consume this list and must
    NOT re-glob / re-regex the directory on their own.

    The rule is deterministic — ``sorted(rglob("*"))`` filtered by supported
    suffix — but the *result* is NOT fixed: it depends entirely on the user's
    ``--data`` input. Switching to a different dataset (different files,
    suffixes, or cfg range) simply re-runs this discovery at intake time and the
    downstream manifest updates automatically. Nothing here is hardcoded to a
    specific dataset.
    """
    directory = Path(directory)
    if not directory.exists() or not directory.is_dir():
        return []
    return [
        str(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    ]


def inspect_data_directory(directory: Path) -> dict[str, Any]:
    """Inspect a directory of data files, capped to a bounded sample."""
    directory = Path(directory)
    if not directory.exists() or not directory.is_dir():
        return {"path": str(directory), "exists": False, "error": "directory_not_found"}

    entries: list[dict[str, Any]] = []
    # Delegate discovery to the single, deterministic enumeration entrypoint.
    # Its result is dataset-adaptive: a new ``--data`` input re-runs discovery
    # and produces a fresh list here — no filenames are hardcoded.
    file_paths = discover_data_files(directory)
    count = len(file_paths)
    for raw_path in file_paths[:50]:
        entries.append(inspect_data_file(Path(raw_path)))

    return {
        "path": str(directory),
        "exists": True,
        "supported_file_count": count,
        "files": file_paths,
        "sampled_files": entries,
    }


# Sidecar files that carry authoritative metadata about how the data files
# were produced (column semantics, lattice geometry, ensemble, projection,
# boundary conditions). These live next to the data and should be read only,
# never modified.
#
# `metadata.json` is the producer-written self-describing contract and is the
# highest-priority source; the others are fallbacks for directories that do not
# (yet) carry an explicit metadata.json.
SIDECAR_FILENAMES: tuple[str, ...] = (
    "metadata.json",
    "main.py",
    "generation.json",
    "critique.json",
)


def inspect_sidecar_files(directory: Path) -> dict[str, Any]:
    """Read sidecar metadata files next to the raw data (read-only).

    Extracts the physics metadata that plain numeric data files cannot carry:
    lattice geometry, ensemble/beta/quark masses, column semantics
    (t / real / imaginary), momentum projection, source position, and temporal
    boundary conditions. This is then woven into the data profile so downstream
    agents do not have to guess column meaning from data features alone.
    """
    directory = Path(directory)
    result: dict[str, Any] = {
        "path": str(directory),
        "found_files": [],
        "metadata": {},
    }
    if not directory.exists() or not directory.is_dir():
        result["exists"] = False
        result["error"] = "directory_not_found"
        return result
    result["exists"] = True

    for name in SIDECAR_FILENAMES:
        candidate = directory / name
        if not candidate.is_file():
            continue
        result["found_files"].append(name)
        try:
            text = candidate.read_text(encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            result["metadata"][name] = {"error": f"{type(exc).__name__}: {exc}"}
            continue

        if name.endswith(".json"):
            try:
                loaded = json.loads(text)
            except Exception as exc:  # noqa: BLE001
                result["metadata"][name] = {
                    "raw": text[:2000],
                    "error": f"invalid_json:{exc}",
                }
                continue
            result["metadata"][name] = _extract_json_metadata(loaded, filename=name)
        else:  # .py source
            result["metadata"][name] = _extract_py_metadata(text)

    return result


def _extract_py_metadata(source: str) -> dict[str, Any]:
    """Extract physics metadata from a producer .py script (best-effort)."""
    import re

    meta: dict[str, Any] = {}
    stripped = source.strip()
    if not stripped:
        return {"empty": True}

    # Lattice sizes: latt_size = [24, 24, 24, 72]
    m = re.search(r"latt_size\s*=\s*\[\s*([0-9]+)\s*,\s*([0-9]+)\s*,\s*([0-9]+)\s*,\s*([0-9]+)\s*\]", source)
    if m:
        meta["latt_size"] = [int(x) for x in m.groups()]

    # Grid size (MPI decomposition)
    m = re.search(r"grid_size\s*=\s*\[\s*([0-9]+)\s*,\s*([0-9]+)\s*,\s*([0-9]+)\s*,\s*([0-9]+)\s*\]", source)
    if m:
        meta["grid_size"] = [int(x) for x in m.groups()]

    # Anisotropy / xi_0 / masses / csw / beta hints
    for key in ("anisotropy", "xi_0", "mass_l", "csw", "tol", "maxiter",
                "stout_nstep", "stout_rho", "stout_ndim"):
        match = re.search(rf"{key}\s*=\s*([+-]?[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)", source)
        if match:
            meta[key] = match.group(1)

    # Source position
    m = re.search(r"x_src\s*=\s*\[([^\]]+)\]", source)
    if m:
        meta["x_src"] = [s.strip() for s in m.group(1).split(",")]

    # Temporal boundary condition flag
    m = re.search(r"t_boundary\s*=\s*(-?[0-9]+)", source)
    if m:
        t_boundary = int(m.group(1))
        meta["t_boundary"] = t_boundary
        meta["temporal_boundary_condition"] = (
            "periodic" if t_boundary == 1 else
            "antiperiodic" if t_boundary == -1 else
            f"t_boundary={t_boundary}"
        )

    # Column semantics: np.column_stack((t, C2_t.real, C2_t.imag)) -> t, real, imag
    meta["column_semantics_hint"] = None
    if re.search(r"column_stack\s*\(\s*\(\s*t\s*,\s*[A-Za-z0-9_.]+\.real\s*,\s*[A-Za-z0-9_.]+\.imag", source):
        meta["column_semantics_hint"] = ["t", "real", "imag"]

    # Save format (fmt) shows the column dtype layout
    m = re.search(r"fmt\s*=\s*\[([^\]]+)\]", source)
    if m:
        meta["savetxt_fmt"] = [s.strip().strip('\'"') for s in m.group(1).split(",")]

    # Meson operator / projection hints from comments and variable names
    if "ubar" in source and "g5" in source.lower() or "gamma5" in source.lower():
        meta["meson_operator"] = "ubar gamma5 d"
    m = re.search(r"source(\d+)\s*\(", source)
    if m:
        meta["source_type"] = f"source{m.group(1)}"
    if "point" in source:
        meta["source_position"] = "point"

    # cfg template / ensemble hints in strings (beta / masses)
    for token in re.findall(r"[/'\"]([^'\"]*beta[^'\"]*)[/'\"]", source):
        meta.setdefault("cfg_path_template", token)

    return meta


def _extract_json_metadata(loaded: Any, filename: str = "") -> dict[str, Any]:
    """Extract a bounded, physics-relevant subset of a sidecar JSON file."""
    meta: dict[str, Any] = {}
    if not isinstance(loaded, dict):
        return {"note": "non_dict_json"}

    # A producer-written metadata.json is the authoritative self-describing
    # contract. Pass through its physics fields verbatim (bounded) and mark it
    # as authoritative so downstream distillation prefers it over inference.
    if filename == "metadata.json":
        for key in (
            "schema_version",
            "data_type",
            "meson_operator",
            "particle",
            "columns",
            "column_formats",
            "time_slices",
            "latt_size",
            "t_boundary",
            "temporal_boundary_condition",
            "source_position",
            "source_type",
            "momentum_projection",
            "ensemble",
            "gauge_action",
            "file_pattern",
            "configuration_count",
            "missing_configurations",
        ):
            if key in loaded:
                meta[key] = loaded[key]
        meta["authoritative"] = True
        return meta

    # A generation.json from the Measurement workflow carries input_facts with
    # ensemble preset, cfg template, and a gauge_header_probe with geometry.
    for fact_key in ("input_facts", "final_submit_specs", "submit_config_path"):
        if fact_key in loaded:
            meta[fact_key] = _trim(loaded[fact_key])

    # Gauge header probe holds lattice geometry + container/format.
    if isinstance(loaded.get("input_facts"), dict):
        inf = loaded["input_facts"]
        probe = inf.get("gauge_header_probe")
        if isinstance(probe, dict):
            meta["geometry"] = probe.get("geometry")
            meta["gauge_format"] = probe.get("format")
            meta["gauge_container"] = probe.get("container")
        for k in ("preset", "cfg_path_template", "discovered_cfg_count"):
            if k in inf:
                meta[k] = inf[k]

    # Critique carries human/tool warnings relevant to physics interpretation.
    if isinstance(loaded.get("summary"), str):
        meta["critique_summary"] = loaded["summary"]
    if isinstance(loaded.get("warnings"), list):
        meta["critique_warnings"] = loaded["warnings"]
    if isinstance(loaded.get("errors"), list):
        meta["critique_errors"] = loaded["errors"]

    return meta


def _trim(value: Any, max_items: int = 20, max_chars: int = 4000) -> Any:
    """Bound large nested structures so sidecar JSON does not bloat the profile."""
    if isinstance(value, dict):
        trimmed = {}
        for k, v in list(value.items())[:max_items]:
            trimmed[k] = _trim(v, max_items, max_chars)
        return trimmed
    if isinstance(value, list):
        return [_trim(v, max_items, max_chars) for v in value[:max_items]]
    if isinstance(value, str) and len(value) > max_chars:
        return value[:max_chars] + "…[truncated]"
    return value


def _inspect_npy(path: Path, result: dict[str, Any]) -> None:
    import numpy as np

    arr = np.load(str(path), allow_pickle=False)
    result.update(
        {
            "format": "npy",
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "ndim": arr.ndim,
            "sample_stats": _sample_stats(arr),
        }
    )


def _inspect_npz(path: Path, result: dict[str, Any]) -> None:
    import numpy as np

    with np.load(str(path), allow_pickle=False) as data:
        keys = list(data.files)
        result["format"] = "npz"
        result["keys"] = keys
        result["arrays"] = {}
        for key in keys[:16]:
            arr = data[key]
            result["arrays"][key] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "sample_stats": _sample_stats(arr),
            }


def _inspect_h5(path: Path, result: dict[str, Any]) -> None:
    import h5py

    result["format"] = "h5"
    result["datasets"] = {}

    def _walk(name: str, obj: Any) -> None:
        if isinstance(obj, h5py.Dataset):
            if len(result["datasets"]) >= 32:
                return
            arr = obj[()] if obj.size <= MAX_SAMPLE_ELEMENTS else obj[0]
            result["datasets"][name] = {
                "shape": list(obj.shape),
                "dtype": str(obj.dtype),
                "sample_stats": _sample_stats(arr) if obj.size <= MAX_SAMPLE_ELEMENTS else {"note": "sampled_first_row"},
            }

    with h5py.File(str(path), "r") as f:
        f.visititems(_walk)


def _inspect_csv(path: Path, result: dict[str, Any]) -> None:
    import csv

    result["format"] = "csv"
    rows: list[list[str]] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            if i >= MAX_SAMPLE_ROWS:
                break
            rows.append(row)
    if rows:
        result["n_rows_sampled"] = len(rows)
        result["n_columns"] = len(rows[0])
        result["header"] = rows[0]
    else:
        result["n_rows_sampled"] = 0
        result["n_columns"] = 0


def _inspect_txt(path: Path, result: dict[str, Any]) -> None:
    """Inspect a whitespace-delimited `t 实部 虚部` correlator text file.

    Reads up to MAX_SAMPLE_ROWS lines; each line is parsed as three
    whitespace-separated columns (t index, real part, imaginary part).
    Malformed lines are recorded and skipped without raising.
    """
    result["format"] = "txt"
    t_values: list[int] = []
    real_values: list[float] = []
    imag_values: list[float] = []
    bad_lines: list[int] = []

    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= MAX_SAMPLE_ROWS:
                break
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) != 3:
                bad_lines.append(i)
                continue
            try:
                t = int(parts[0])
                real = float(parts[1])
                imag = float(parts[2])
            except ValueError:
                bad_lines.append(i)
                continue
            t_values.append(t)
            real_values.append(real)
            imag_values.append(imag)

    result["n_rows_sampled"] = len(t_values)
    result["n_columns"] = 3
    if bad_lines:
        result["n_bad_lines"] = len(bad_lines)
        result["bad_line_indices"] = bad_lines[:16]

    if real_values:
        import numpy as np

        real_arr = np.asarray(real_values, dtype=np.float64)
        imag_arr = np.asarray(imag_values, dtype=np.float64)
        stats: dict[str, Any] = {
            "n": int(real_arr.size),
            "n_finite": int((np.isfinite(real_arr) & np.isfinite(imag_arr)).sum()),
            "n_nan": int(np.isnan(real_arr).sum() + np.isnan(imag_arr).sum()),
            "n_inf": int(np.isinf(real_arr).sum() + np.isinf(imag_arr).sum()),
            "real": _real_stats(real_arr),
            "imag": _real_stats(imag_arr),
        }
        result["sample_stats"] = stats


def _sample_stats(arr: Any) -> dict[str, Any]:
    """Bounded finite/NaN/Inf checks and basic statistics.

    Falls back to a flat 1-D view for arbitrary-dimension numeric arrays.
    """
    import numpy as np

    flat = np.asarray(arr).reshape(-1)
    if flat.dtype.kind in {"c", "f", "i", "u"}:
        sample = flat[:MAX_SAMPLE_ELEMENTS]
        finite = np.isfinite(sample)
        stats: dict[str, Any] = {
            "n": int(sample.size),
            "n_finite": int(finite.sum()),
            "n_nan": int(np.isnan(sample).sum()),
            "n_inf": int(np.isinf(sample).sum()),
        }
        # Only compute real-valued statistics for non-complex numeric data.
        if np.issubdtype(flat.dtype, np.complexfloating):
            real = np.real(sample)
            imag = np.imag(sample)
            stats["real"] = _real_stats(real)
            stats["imag"] = _real_stats(imag)
        else:
            stats.update(_real_stats(sample))
        return stats
    return {"n": int(sample.size), "note": f"non_numeric_dtype:{flat.dtype}"}


def _real_stats(arr: Any) -> dict[str, Any]:
    import numpy as np

    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"min": None, "max": None, "mean": None, "std": None}
    return {
        "min": float(finite.min()),
        "max": float(finite.max()),
        "mean": float(finite.mean()),
        "std": float(finite.std()),
    }
