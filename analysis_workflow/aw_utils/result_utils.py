from __future__ import annotations

"""Validate `results.json` and build the output index summary.

Used after analyze.py executes to confirm the output contract is satisfied and
to provide Paper Writer with a structured index of results/report/figures.
"""

from pathlib import Path
from typing import Any

from utils.io_utils import load_json

def validate_results_json(results: Any) -> dict[str, Any]:
    """Check the minimal handoff: status and a usable estimate with uncertainty.

    Detailed diagnostics follow the supplied template and are reviewed by the
    agents. This function does not enforce fit models, priors, scores or windows.
    A valid failed record stays failed and never advances to manuscript writing.
    """
    import math

    errors, warnings = [], []
    if not isinstance(results, dict) or not results:
        return {"ok": False, "errors": ["results.json must contain a nonempty object"],
                "warnings": [], "analysis_status": None}
    status = results.get("status")
    if status not in ("success", "failed"):
        errors.append("status must be success or failed")
    if status == "success":
        for key in ("value", "error"):
            value = results.get(key)
            try:
                finite = (not isinstance(value, bool) and isinstance(value, (int, float))
                          and math.isfinite(value))
            except OverflowError:
                finite = False
            if not finite:
                errors.append(f"{key} must be a finite number")
            elif key == "error" and value < 0:
                errors.append("error must be nonnegative")
        missing = [key for key in ("observable", "units", "data", "settings", "fit", "window_selection")
                   if not results.get(key)]
        if missing:
            warnings.append("Incomplete result context: " + ", ".join(missing))
    elif status == "failed":
        if not results.get("failure_reason"):
            warnings.append("Failed result has no recorded failure_reason; consult execution logs")
        if results.get("value") is not None or results.get("error") is not None:
            warnings.append("Failed result contains partial estimates; do not present them as a successful result")
    return {"ok": not errors, "errors": errors, "warnings": warnings, "analysis_status": status}


def build_output_index(output_dir: Path, *, include_manifest: bool = True) -> dict[str, Any]:
    """Build a structured index of the analysis output directory contents."""
    output_dir = Path(output_dir)
    index: dict[str, Any] = {
        "output_dir": str(output_dir),
        "results": None,
        "report": None,
        "figures": [],
        "logs": {},
        "manifest": None,
    }

    results_path = output_dir / "results.json"
    if results_path.is_file():
        index["results"] = str(results_path)
        try:
            index["results_data"] = load_json(results_path)
        except (OSError, UnicodeError, ValueError) as exc:
            index["results_data"] = None
            index["results_read_error"] = str(exc)

    report_path = output_dir / "report.md"
    if report_path.is_file():
        index["report"] = str(report_path)
        try:
            index["report_content"] = report_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            index["report_content"] = ""
            index["report_read_error"] = str(exc)

    figures_dir = output_dir / "figures"
    if figures_dir.exists() and figures_dir.is_dir():
        # Only image files are citable as figures in the manuscript.
        _IMG_SUFFIXES = {".png", ".jpg", ".jpeg", ".pdf", ".svg", ".eps"}
        figures = []
        for p in sorted(figures_dir.rglob("*")):
            if p.is_file() and p.stat().st_size > 0 and p.suffix.lower() in _IMG_SUFFIXES:
                figures.append({
                    "path": str(p),
                    "name": p.name,
                    "rel": str(p.relative_to(figures_dir)),
                })
        index["figures"] = figures

    for log_name in ("stdout.log", "stderr.log"):
        log_path = output_dir / log_name
        if log_path.exists():
            index["logs"][log_name] = str(log_path)

    manifest_path = output_dir / "run_manifest.json"
    if include_manifest and manifest_path.exists():
        index["manifest"] = str(manifest_path)
        index["manifest_data"] = load_json(manifest_path)

    return index


def contract_satisfied(index: dict[str, Any]) -> tuple[bool, list[str]]:
    """Require a result file and nonempty report for the Writer handoff."""
    missing = []
    if not index.get("results"):
        missing.append("results.json")
    if not index.get("report") or not str(index.get("report_content", "")).strip():
        missing.append("report.md")
    return not missing, missing
