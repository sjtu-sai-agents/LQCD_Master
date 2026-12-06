from __future__ import annotations

"""Static inspection of the Measurement workflow's Python measurement script.

The Measurement workflow writes a Python script that produced the raw
correlator data. The Analysis workflow's Data Intake can parse that script to
recover the output path, file naming pattern, expected shape and write logic —
facts that corroborate (or correct) what raw-data inspection alone reveals.

This module performs a conservative static scan: it extracts string literals
that look like output paths/naming templates and print/write-to-file calls.
It never executes the script and never writes.
"""

import ast
import re
from pathlib import Path
from typing import Any

# Path-like string literal patterns to disambiguate output spec strings from
# unrelated literals.
_PATH_HINT_RE = re.compile(r"(output|out|save|write|dump|\.npy|\.h5|\.txt|\.csv|results|data)", re.IGNORECASE)


def inspect_measurement_script(script_path: Path) -> dict[str, Any]:
    """Static-scan a measurement script for output-path/naming/shape hints."""
    script_path = Path(script_path)
    result: dict[str, Any] = {
        "path": str(script_path),
        "exists": script_path.is_file(),
        "parse_error": None,
        "output_path_hints": [],
        "output_naming_hints": [],
        "write_calls": [],
    }
    if not script_path.is_file():
        result["error"] = "script_not_found"
        return result

    try:
        source = script_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(script_path))
    except Exception as exc:  # noqa: BLE001
        result["parse_error"] = f"{type(exc).__name__}: {exc}"
        return result

    # Collect string literals that look like output specs.
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            s = node.value
            if _PATH_HINT_RE.search(s):
                if _looks_like_path(s):
                    result["output_path_hints"].append(s)
                elif "{" in s or "%" in s or s.endswith((".npy", ".h5", ".txt", ".dat", ".csv")):
                    result["output_naming_hints"].append(s)

        if isinstance(node, ast.Call):
            name = _call_name(node.func)
            if name and ("write" in name or "save" in name or "dump" in name or "tofile" in name or "to_csv" in name):
                result["write_calls"].append(name)

    # Dedup while preserving order.
    for key in ("output_path_hints", "output_naming_hints", "write_calls"):
        seen: set[str] = set()
        deduped: list[str] = []
        for item in result[key]:
            if item not in seen:
                seen.add(item)
                deduped.append(item)
        result[key] = deduped

    return result


def _looks_like_path(s: str) -> bool:
    return "/" in s or "\\" in s or s.endswith((".npy", ".h5", ".txt", ".dat", ".csv", ".json"))


def _call_name(func: ast.AST) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None
