from __future__ import annotations

"""Data Intake: read the task + raw data location and produce a data_profile.

Consumes:
- the natural-language task description,
- the user-provided data location(s),
- (optionally) ensemble presets from analysis_resources/ensemble_presets.yaml.

Produces a validated `data_intake/data_profile.yaml` written under the run dir.
"""

import json
from pathlib import Path
from typing import Any

import yaml

from utils.io_utils import write_json, write_text

from .base import AnalysisAgentBase

INTAKE_SYSTEM_PROMPT = "intake_system.md"
INTAKE_USER_PROMPT = "intake_user.md"


class DataIntakeAgent(AnalysisAgentBase):
    OWNER = "DataIntake"

    def __init__(
        self,
        llm_client: Any,
        tool_client: Any,
        run_dir: Path,
        ensemble_presets_path: Path,
    ):
        super().__init__(llm_client, tool_client, run_dir)
        self.intake_dir = run_dir / "data_intake"
        self.intake_dir.mkdir(parents=True, exist_ok=True)
        self.ensemble_presets_path = ensemble_presets_path
        self.ensemble_presets = self._load_ensemble_presets()

    def run(self, task: str, data_location: str) -> dict[str, Any]:
        """Inspect data, call the intake LLM stage, and persist data_profile.yaml."""
        inspection = self._inspect_raw_data(data_location)
        sidecar = self._inspect_sidecar(data_location)
        inspection["sidecar"] = sidecar
        write_json(self.intake_dir / "data_inspection.json", inspection)
        write_json(self.intake_dir / "sidecar_metadata.json", sidecar)

        payload, trace = self._run_stage(
            stage="intake",
            build_messages=lambda: self._build_user_message(task, data_location, inspection),
            task=task,
        )
        write_json(self.intake_dir / "intake_payload.json", payload)
        write_json(self.intake_dir / "intake_trace.json", {"trace": trace})

        profile = self._normalize_profile(task, data_location, payload, inspection)
        self._persist_profile(profile)
        self._print_stage_done("intake", len(trace))
        return profile

    # -- prompt routing -----------------------------------------------------
    def _load_system_prompt(self, stage: str) -> str:
        return self.prompt_loader.load(INTAKE_SYSTEM_PROMPT)

    def _fallback_tools(self, stage: str) -> list[str]:
        # Data intake is a deterministic read of the local data directory;
        # it does not need arbitrary code execution or web search. Exposing
        # `execute` here leaks it into the intake LLM stage (the same
        # interactive-REPL stall diagnosed in the executor/planner stages),
        # and `web_search`/`web_parse` can hang the run on upstream 400s
        # (e.g. Serper returning HTTP 400) with no graceful fallback.
        return []

    # -- helpers ------------------------------------------------------------
    def _inspect_raw_data(self, data_location: str) -> dict[str, Any]:
        from analysis_workflow.aw_utils.data_inspection import (
            inspect_data_directory,
            inspect_data_file,
        )

        location = Path(data_location).expanduser()
        if location.is_dir():
            return {"location": str(location), **inspect_data_directory(location)}
        if location.is_file():
            return {"location": str(location), "file": inspect_data_file(location)}
        return {"location": str(location), "exists": False, "error": "location_not_found"}

    def _inspect_sidecar(self, data_location: str) -> dict[str, Any]:
        """Force-read sidecar metadata files (main.py / generation.json / critique.json).

        These may carry declared physics metadata (column semantics, lattice
        geometry, ensemble, projection, boundary conditions) that plain numeric
        data files cannot express. This is mandatory: downstream agents must not
        guess column meaning from data features alone.
        """
        from analysis_workflow.aw_utils.data_inspection import inspect_sidecar_files

        location = Path(data_location).expanduser()
        # If the location is a single file, look next to the file.
        directory = location if location.is_dir() else location.parent
        return inspect_sidecar_files(directory)

    def _load_ensemble_presets(self) -> dict[str, Any]:
        if not self.ensemble_presets_path.exists():
            return {}
        try:
            raw = yaml.safe_load(self.ensemble_presets_path.read_text(encoding="utf-8")) or {}
            return raw if isinstance(raw, dict) else {}
        except Exception:  # noqa: BLE001
            return {}

    def _build_user_message(
        self, task: str, data_location: str, inspection: dict[str, Any]
    ) -> str:
        template = self.prompt_loader.load(INTAKE_USER_PROMPT)
        return (
            f"{template}\n\n"
            f"Natural-language task:\n{task}\n\n"
            f"Data location provided by the user:\n{data_location}\n\n"
            "Raw data inspection results:\n"
            f"{self._json_dump(inspection)}\n\n"
            "Known ensemble presets (use if relevant):\n"
            f"{self._json_dump(self.ensemble_presets)}\n"
        )

    def _normalize_profile(
        self,
        task: str,
        data_location: str,
        payload: dict[str, Any],
        inspection: dict[str, Any],
    ) -> dict[str, Any]:
        # Prefer the LLM-produced profile, fall back to a synthesized one.
        profile = dict(payload) if payload else {}
        profile.setdefault("task", task)
        profile.setdefault("data_location", data_location)
        profile.setdefault("data_sources", [inspection])
        profile.setdefault("ensemble", {})
        profile.setdefault("anomalies", self._extract_anomalies(payload))

        # Deterministic input facts the downstream executor MUST consume
        # directly instead of re-discovering. Inject the absolute data
        # directory and the complete, sorted list of data file paths here so
        # the executor never writes its own glob/regex (a source of silent
        # `\\.` escape bugs and 0-file matches).
        profile["data_manifest"] = self._build_data_manifest(data_location, inspection)

        # Preserve metadata provenance: declarations and heuristic extraction
        # are distinct evidence, neither is independent physical verification.
        sidecar_facts = self._distill_sidecar_facts(inspection)
        if sidecar_facts:
            profile["sidecar_facts"] = sidecar_facts
        if sidecar_facts.get("metadata_json"):
            # Back-fill the ensemble section with hard facts so the planner does
            # not leave lattice/boundary as `unknown` when the producer states them.
            ensemble = profile.get("ensemble") or {}
            if sidecar_facts.get("latt_size") and ensemble.get("L") in (None, "unknown"):
                ensemble["L"] = sidecar_facts["latt_size"]
            if sidecar_facts.get("temporal_boundary_condition") and ensemble.get("boundary") in (None, "unknown"):
                ensemble["boundary"] = sidecar_facts["temporal_boundary_condition"]
            if sidecar_facts.get("ensemble"):
                ensemble.setdefault("name", sidecar_facts["ensemble"])
            profile["ensemble"] = ensemble
        return profile

    def _distill_sidecar_facts(self, inspection: dict[str, Any]) -> dict[str, Any]:
        """Distill declared or inferred metadata with its provenance.

        Priority order:
        1. `metadata.json` — the producer-written self-describing contract;
           preserved as producer declarations, not certified ground truth.
        2. `main.py` / `generation.json` — fallback inference for directories
           that do not yet carry an explicit metadata.json.

        Only records facts stated unambiguously; anything ambiguous or absent
        is omitted so downstream agents keep it `unknown` rather than inheriting
        a guess.
        """
        sidecar = inspection.get("sidecar") if isinstance(inspection, dict) else None
        if not isinstance(sidecar, dict):
            return {}
        metadata = sidecar.get("metadata") or {}
        facts: dict[str, Any] = {}

        md = metadata.get("metadata.json")
        if isinstance(md, dict) and md.get("authoritative"):
            return self._facts_from_metadata_json(md)

        py_meta = metadata.get("main.py") if isinstance(metadata.get("main.py"), dict) else {}
        json_meta = metadata.get("generation.json") if isinstance(metadata.get("generation.json"), dict) else {}

        # Lattice geometry (producer latt_size wins; gauge header probe is a
        # strong fallback).
        latt = py_meta.get("latt_size") or json_meta.get("geometry")
        if isinstance(latt, list) and len(latt) == 4:
            facts["latt_size"] = [int(x) for x in latt]

        # Column semantics: t / real / imag, from the producer's column_stack.
        col_sem = py_meta.get("column_semantics_hint")
        if isinstance(col_sem, list):
            facts["column_semantics"] = [str(c) for c in col_sem]
        fmt = py_meta.get("savetxt_fmt")
        if isinstance(fmt, list):
            facts["column_formats"] = [str(f) for f in fmt]

        # Temporal boundary condition.
        if py_meta.get("temporal_boundary_condition"):
            facts["temporal_boundary_condition"] = py_meta["temporal_boundary_condition"]

        # Momentum projection / source.
        if py_meta.get("x_src") is not None:
            facts["x_src"] = py_meta["x_src"]
        if py_meta.get("source_position"):
            facts["source_position"] = py_meta["source_position"]
        if py_meta.get("meson_operator"):
            facts["meson_operator"] = py_meta["meson_operator"]

        # Ensemble identity from the producer config template / preset.
        preset = json_meta.get("preset")
        if preset:
            facts["ensemble"] = str(preset)
        if py_meta.get("latt_size") or json_meta.get("geometry"):
            facts["lattice_geometry_source"] = "producer_script" if py_meta.get("latt_size") else "gauge_header_probe"

        # Quark mass / beta / csw (producer hard-coded values).
        for key in ("mass_l", "csw", "anisotropy", "xi_0"):
            if py_meta.get(key) is not None:
                facts[key] = py_meta[key]

        facts["provenance"] = {"source": "main.py / generation.json", "evidence": "heuristic extraction; requires confirmation"}
        return facts

    def _facts_from_metadata_json(self, md: dict[str, Any]) -> dict[str, Any]:
        """Map a producer-written metadata.json into canonical sidecar facts."""
        facts: dict[str, Any] = {"metadata_json": True, "provenance": {"source": "metadata.json", "evidence": "producer-declared metadata; not independently verified"}}

        columns = md.get("columns")
        if isinstance(columns, list):
            facts["column_semantics"] = [str(c) for c in columns]
        fmt = md.get("column_formats")
        if isinstance(fmt, list):
            facts["column_formats"] = [str(f) for f in fmt]

        latt = md.get("latt_size")
        if isinstance(latt, list) and len(latt) == 4:
            facts["latt_size"] = [int(x) for x in latt]
        if md.get("time_slices") is not None:
            facts["time_slices"] = md["time_slices"]

        if md.get("temporal_boundary_condition"):
            facts["temporal_boundary_condition"] = md["temporal_boundary_condition"]
        elif md.get("t_boundary") is not None:
            t_boundary = int(md["t_boundary"])
            facts["temporal_boundary_condition"] = (
                "periodic" if t_boundary == 1 else
                "antiperiodic" if t_boundary == -1 else
                f"t_boundary={t_boundary}"
            )

        if md.get("source_position") is not None:
            facts["source_position"] = md["source_position"]
        if md.get("source_type"):
            facts["source_type"] = md["source_type"]
        if md.get("momentum_projection"):
            facts["momentum_projection"] = md["momentum_projection"]
        if md.get("meson_operator"):
            facts["meson_operator"] = md["meson_operator"]
        if md.get("particle"):
            facts["particle"] = md["particle"]
        if md.get("data_type"):
            facts["data_type"] = md["data_type"]

        ensemble = md.get("ensemble")
        if isinstance(ensemble, dict):
            facts["ensemble"] = ensemble.get("name") if ensemble.get("name") else None
            for key in ("beta", "mass_l", "mass_s", "mass_c", "csw", "anisotropy", "xi_0"):
                if ensemble.get(key) is not None:
                    facts[key] = ensemble[key]
        if md.get("gauge_action"):
            facts["gauge_action"] = md["gauge_action"]

        if md.get("file_pattern"):
            facts["file_pattern"] = md["file_pattern"]
        if md.get("configuration_count") is not None:
            facts["configuration_count"] = md["configuration_count"]
        if md.get("missing_configurations"):
            facts["missing_configurations"] = md["missing_configurations"]

        facts["lattice_geometry_source"] = "metadata_json"
        return facts

    def _extract_anomalies(self, payload: dict[str, Any]) -> dict[str, Any]:
        anomalies = payload.get("anomalies")
        if isinstance(anomalies, dict):
            return anomalies
        return {}

    def _build_data_manifest(
        self, data_location: str, inspection: dict[str, Any]
    ) -> dict[str, Any]:
        """Build the data manifest injected into the profile.

        Only the **output** location is deterministic (it is derived from the
        run dir by the workflow, independent of the input). The **input** file
        list is NOT deterministic — it is the result of the single discovery
        step in `discover_data_files`, re-run at intake time and therefore
        adaptive: switching to a different ``--data`` dataset re-enumerates and
        produces a fresh manifest automatically. No filenames are hardcoded.

        The manifest exists so the executor consumes the discovered list instead
        of re-globbing / re-regexing the directory on its own.
        """
        location = Path(data_location).expanduser()
        manifest: dict[str, Any] = {
            "data_location_abs": str(location.resolve()),
            "input_kind": "directory" if location.is_dir() else "file",
        }

        # Directory case: use the discovered `files` list (already deterministic
        # in order, but adaptive in content), resolved to absolute paths so the
        # subprocess can find them regardless of its cwd. File case: singleton.
        if location.is_dir():
            files = inspection.get("files")
            raw_files = list(files) if isinstance(files, list) else []
            manifest["files"] = [str(Path(f).resolve()) for f in raw_files]
            manifest["file_count"] = int(
                inspection.get("supported_file_count", len(manifest["files"]))
            )
        else:
            manifest["files"] = [str(location.resolve())]
            manifest["file_count"] = 1

        # Inject the producer-written manifest.json (column semantics, cfg_list,
        # data_format, etc.). It lives inside each observable subdirectory
        # (e.g. {root}/pion/manifest.json), not at the root, so sidecar reading
        # at the root misses it. We find it next to the discovered data files.
        manifest_content = self._read_manifest_next_to_data(data_location, inspection)
        manifest["manifest"] = manifest_content

        return manifest

    def _read_manifest_next_to_data(
        self, data_location: str, inspection: dict[str, Any]
    ) -> dict[str, Any]:
        """Read manifest.json from the observable subdirectory holding the data.

        A producer may place a `manifest.json` next to the `{observable}_cfg{cfg}.txt`
        files. Current LQCDMaster runs do not write one (the bridge in
        `measure_to_analysis.py` reads hadron and momentum from planner/plan.yaml),
        so this is optional. We locate it by scanning the parent directories of the
        discovered data files, preferring the first manifest.json found.
        Returns {} when absent.
        """
        location = Path(data_location).expanduser()
        candidates: set[Path] = set()

        files = inspection.get("files") if isinstance(inspection, dict) else None
        if isinstance(files, list):
            for f in files:
                p = Path(f)
                # manifest.json sits in the same directory as the data files.
                candidates.add(p.parent / "manifest.json")
        # Fallback: manifest.json directly under the data root (root-level).
        candidates.add((location if location.is_dir() else location.parent) / "manifest.json")

        for cand in sorted(candidates):
            if cand.exists() and cand.is_file():
                try:
                    loaded = json.loads(cand.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        return loaded
                except (json.JSONDecodeError, OSError):
                    continue
        return {}

    def _persist_profile(self, profile: dict[str, Any]) -> None:
        write_text(
            self.intake_dir / "data_profile.yaml",
            yaml.safe_dump(profile, allow_unicode=True, sort_keys=False) or "",
        )
