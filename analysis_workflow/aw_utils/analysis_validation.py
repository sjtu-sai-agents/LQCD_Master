"""Compatibility entry points for basic result and output checks.

No fit-quality threshold, significance proxy, cross-check fit or error
inflation policy is introduced here. Scientific policy belongs to the Skill.
"""
from __future__ import annotations   # dict[str, Any] hints must not be evaluated on Python 3.8

from pathlib import Path
from typing import Any

from .result_utils import build_output_index, contract_satisfied, validate_results_json


def validate_results_json_full(results: Any) -> dict[str, Any]:
    return validate_results_json(results)


def validate_output_directory(output_dir: Path) -> dict[str, Any]:
    index = build_output_index(output_dir)
    validation = validate_results_json(index.get("results_data"))
    errors = list(validation["errors"])
    warnings = list(validation["warnings"])
    if validation["ok"] and validation["analysis_status"] == "success":
        _, missing = contract_satisfied(index)
        errors.extend(f"Missing output: {item}" for item in missing)
        if not index.get("figures"):
            warnings.append("No figure files found; report this evidence gap")
    return {"ok": not errors, "errors": errors, "warnings": warnings,
            "analysis_status": validation["analysis_status"], "output_index": index,
            "results_validation": validation}
