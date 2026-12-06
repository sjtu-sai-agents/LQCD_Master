from __future__ import annotations

"""Define, merge and validate the content of `data_profile.yaml`.

The data profile is the verified input contract shared across the Data Intake,
Planner, Executor and Paper Writer stages. It records the data location, file
formats, shapes, dtypes, ensemble facts and anomaly checks.
"""

from typing import Any

from utils.io_utils import extract_json_from_text, load_json


class DataProfile:
    """A validated, normalized data profile.

    The profile is a plain dict, but this class centralizes the normalization
    and validation rules so they stay consistent across stages.
    """

    REQUIRED_TOP_LEVEL = {"task", "data_sources", "ensemble", "anomalies"}

    def __init__(self, raw: dict[str, Any] | None = None):
        self.data: dict[str, Any] = dict(raw) if raw else {}

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "DataProfile":
        """Build a DataProfile from an LLM-produced dict, tolerating `raw_text`."""
        if "raw_text" in payload and isinstance(payload.get("raw_text"), str):
            payload = extract_json_from_text(payload["raw_text"])
        return cls(payload)

    def normalize(self) -> dict[str, Any]:
        data = dict(self.data)
        data.setdefault("task", "")
        data.setdefault("data_sources", [])
        data.setdefault("ensemble", {})
        data.setdefault("anomalies", {})
        if not isinstance(data.get("data_sources"), list):
            data["data_sources"] = []
        if not isinstance(data.get("ensemble"), dict):
            data["ensemble"] = {}
        if not isinstance(data.get("anomalies"), (dict, list)):
            data["anomalies"] = {}
        self.data = data
        return data

    def validate(self) -> dict[str, Any]:
        """Return {"ok": bool, "errors": [...], "warnings": [...]}."""
        errors: list[str] = []
        warnings: list[str] = []
        data = self.data

        if not data.get("task"):
            errors.append("data_profile missing 'task'")
        if not data.get("data_sources"):
            warnings.append("data_profile has no 'data_sources'; expected at least one")
        if not data.get("ensemble"):
            warnings.append("data_profile has empty 'ensemble'; ensemble facts may be needed for fitting")

        # Ensure every data source has a resolvable path.
        for i, source in enumerate(data.get("data_sources", [])):
            if not isinstance(source, dict):
                errors.append(f"data_sources[{i}] is not a mapping")
                continue
            if not source.get("path") and not (data.get("data_manifest") or {}).get("files"):
                errors.append(f"data_sources[{i}] missing 'path'")

        return {"ok": not errors, "errors": errors, "warnings": warnings}

    def to_dict(self) -> dict[str, Any]:
        return dict(self.data)


def merge_data_profiles(*profiles: dict[str, Any]) -> dict[str, Any]:
    """Merge inspection raw facts into a single profile dict (first wins)."""
    merged: dict[str, Any] = {}
    for profile in profiles:
        if not isinstance(profile, dict):
            continue
        for key, value in profile.items():
            if key not in merged:
                merged[key] = value
    return merged


def load_data_profile(path: Any) -> dict[str, Any]:
    """Load a data_profile from JSON or YAML file, falling back to JSON dict."""
    from pathlib import Path

    p = Path(str(path))
    if not p.exists():
        return {}
    if p.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        try:
            raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            return raw if isinstance(raw, dict) else {}
        except Exception:  # noqa: BLE001
            return {}
    return load_json(p)
