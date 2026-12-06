from __future__ import annotations

"""Analysis Executor: generate analyze.py -> static check -> critique -> rewrite,
then (after confirmation #2) execute it and produce output/.

Produces: analyze.py, analysis_settings.yaml, static_analysis.json, critique.json.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from analysis_workflow.aw_utils.analysis_static_check import analyze_script_static
from analysis_workflow.aw_utils.analysis_execution import run_analysis_script
from analysis_workflow.aw_utils.result_utils import build_output_index, validate_results_json
from utils.io_utils import ensure_dir, load_json, read_text, write_json, write_text

from .base import AnalysisAgentBase


class AnalysisExecutorAgent(AnalysisAgentBase):
    OWNER = "Executor"

    def __init__(
        self,
        llm_client: Any,
        tool_client: Any,
        run_dir: Path,
        execution_timeout_seconds: int = 1800,
        code_max_tokens: int = 65536,
        generation_response_retries: int = 3,
    ):
        super().__init__(llm_client, tool_client, run_dir)
        self.analysis_dir = run_dir / "analysis"
        self.analysis_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir = self.analysis_dir / "output"
        self.execution_timeout_seconds = execution_timeout_seconds
        self.code_max_tokens = code_max_tokens
        self.generation_response_retries = generation_response_retries

        self.generate_payload: dict[str, Any] = {}
        self.current_payload: dict[str, Any] = {}
        self.attempt = 0
        self.critique_payload: dict[str, Any] = {}
        self.rewrite_payload: dict[str, Any] = {}
        self.static_report: dict[str, Any] = {}
        self.stage_traces: dict[str, list[dict[str, Any]]] = {}

    # -- generation ---------------------------------------------------------
    def generate(
        self, task: str, data_profile: dict[str, Any], plan_output: dict[str, Any]
    ) -> str:
        payload, trace = self._run_stage(
            stage="generate",
            require_code=True,
            max_tokens=self.code_max_tokens,
            response_retries=self.generation_response_retries,
            build_messages=lambda: self._build_user_message(
                "generate",
                task=task,
                data_profile=data_profile,
                plan=plan_output,
            ),
            task=task,
        )
        self.generate_payload = payload
        self.current_payload = payload
        self.stage_traces["generate"] = trace
        return self._extract_script(payload)

    def run_static_check(self, script: str) -> dict[str, Any]:
        self._print_stage_start("static_check")
        self.static_report = analyze_script_static(script)
        self._print_stage_done("static_check", len(self.static_report.get("errors", [])))
        return self.static_report

    def critique(
        self,
        task: str,
        data_profile: dict[str, Any],
        plan_output: dict[str, Any],
        script: str,
        static_report: dict[str, Any],
    ) -> dict[str, Any]:
        payload, trace = self._run_stage(
            stage="critique",
            build_messages=lambda: self._build_user_message(
                "critique",
                task=task,
                data_profile=data_profile,
                plan=plan_output,
                script=script,
                static_report=static_report,
            ),
            task=task,
        )
        self.critique_payload = self._normalize_critique(payload)
        self.stage_traces["critique"] = trace
        return self.critique_payload

    def rewrite(
        self,
        task: str,
        data_profile: dict[str, Any],
        plan_output: dict[str, Any],
        script: str,
        critique: dict[str, Any],
        static_report: dict[str, Any],
        feedback: str = "",
    ) -> str:
        payload, trace = self._run_stage(
            stage="rewrite",
            require_code=True,
            max_tokens=self.code_max_tokens,
            response_retries=self.generation_response_retries,
            build_messages=lambda: self._build_user_message(
                "rewrite",
                task=task,
                data_profile=data_profile,
                plan=plan_output,
                script=script,
                critique=critique,
                static_report=static_report,
                feedback=feedback,
            ),
            task=task,
        )
        self.rewrite_payload = payload
        self.current_payload = payload
        self.stage_traces["rewrite"] = trace
        return self._extract_script(payload)

    def persist_generation(
        self,
        script: str,
        settings: dict[str, Any],
        data_profile: dict[str, Any],
        static_report: dict[str, Any],
        critique: dict[str, Any],
    ) -> None:
        write_text(self.analysis_dir / "analyze.py", script)
        write_text(
            self.analysis_dir / "analysis_settings.yaml",
            yaml.safe_dump(settings, allow_unicode=True, sort_keys=False) or "",
        )
        write_text(
            self.analysis_dir / "data_profile.yaml",
            yaml.safe_dump(data_profile, allow_unicode=True, sort_keys=False) or "",
        )
        write_json(self.analysis_dir / "static_analysis.json", static_report)
        write_json(self.analysis_dir / "critique.json", critique)
        write_json(
            self.analysis_dir / "generation.json",
            {
                "generate_payload": self.generate_payload,
                "critique_payload": self.critique_payload,
                "rewrite_payload": self.rewrite_payload,
                "stage_traces": self.stage_traces,
                "settings": settings,
                "updated_at": datetime.now().isoformat(),
            },
        )

    # Output-result keys that must never leak into analysis_settings.yaml.
    # These are produced at run time and belong only in results.json.
    _OUTPUT_FIELDS = {
        "value", "error", "observable", "units", "chi2_dof", "chi2_per_dof",
        "Q", "q", "chi2/dof", "chi2", "n_configs", "n_cfg",
    }

    def extract_settings(self, script: str, payload: dict[str, Any]) -> dict[str, Any]:
        settings = payload.get("analysis_settings") or payload.get("settings")
        if isinstance(settings, dict):
            # Strip output-result fields so the settings file stays a pure
            # deterministic-input record (fix: LLM tends to stuff value/error/
            # observable into analysis_settings).
            cleaned = {
                k: v
                for k, v in settings.items()
                if k not in self._OUTPUT_FIELDS
            }
            if cleaned:
                return cleaned
        return {
            "complete": False,
            "note": "final code response has no settings; configuration record is incomplete",
            "script_length": len(script),
        }

    # -- execution ----------------------------------------------------------
    def execute(self, script: str, data_profile: dict[str, Any] | None = None) -> dict[str, Any]:
        self._print_stage_start("execute")
        self._archive_previous_attempt()
        # Ensure analyze.py exists on disk in case we were handed a fresh string.
        script_path = self.analysis_dir / "analyze.py"
        write_text(script_path, script)
        ensure_dir(self.output_dir)

        # Pass the discovered data manifest (complete file list + abs paths)
        # into the subprocess so analyze.py consumes it directly instead of
        # re-globbing/re-regexing the data directory.
        data_manifest = (data_profile or {}).get("data_manifest")

        result = run_analysis_script(
            script_path=script_path,
            output_dir=self.output_dir,
            timeout_seconds=self.execution_timeout_seconds,
            data_manifest=data_manifest,
        )
        result["attempt"] = self.attempt
        write_json(self.analysis_dir / "execution_result.json", result)

        # Emit a run manifest regardless of execution outcome.
        self._write_run_manifest(result)
        self._snapshot_attempt(result)
        self._print_stage_done("execute", result.get("returncode") or 0)
        return result

    def build_output_index(self) -> dict[str, Any]:
        return build_output_index(self.output_dir)

    def validate_results(self) -> dict[str, Any]:
        from analysis_workflow.aw_utils.analysis_validation import validate_output_directory
        return validate_output_directory(self.output_dir)

    # -- prompt routing -----------------------------------------------------
    def _load_system_prompt(self, stage: str) -> str:
        mapping = {
            "generate": "executor/generate_system.md",
            "critique": "executor/critique_system.md",
            "rewrite": "executor/rewrite_system.md",
        }
        # Scientific methods are supplied once by the configured SkillRunner.
        # Share the runtime result contract with every Executor stage.
        return (
            self.prompt_loader.load(mapping[stage])
            + "\n\nResults template (runtime results.json):\n"
            + self.prompt_loader.load("results_template.json")
        )

    def _fallback_tools(self, stage: str) -> list[str]:
        # The LLM in the generate/critique/rewrite stages must only produce
        # analyze.py text + JSON. Running the script (and any environment
        # probing) is done by AnalysisExecutorAgent.execute() OUTSIDE the LLM
        # loop, so the LLM must not be given an arbitrary `execute` tool.
        # Exposing `execute` here taught the LLM to burn its tool budget on
        # interactive REPL-style environment probing (version checks, line
        # counting, self-inspection), which stalled a run for ~14 minutes
        # before it hit tool_budget_exceeded. Return no tools.
        return []

    def _build_user_message(
        self,
        stage: str,
        *,
        task: str,
        data_profile: dict[str, Any],
        plan: dict[str, Any],
        script: str = "",
        critique: dict[str, Any] | None = None,
        static_report: dict[str, Any] | None = None,
        feedback: str = "",
    ) -> str:
        if stage == "generate":
            return (
                f"{self.prompt_loader.load('executor/generate_user.md')}\n\n"
                f"Natural-language task:\n{task}\n\n"
                "Approved plan YAML:\n"
                f"{plan.get('plan_yaml', '')}\n\n"
                "Plan summary:\n"
                f"{plan.get('summary_md', '')}\n\n"
                "Verified data profile:\n"
                f"{self._json_dump(self._prompt_profile(data_profile))}\n"
            )
        if stage == "critique":
            return (
                f"{self.prompt_loader.load('executor/critique_user.md')}\n\n"
                f"Natural-language task:\n{task}\n\n"
                "Approved plan YAML:\n"
                f"{plan.get('plan_yaml', '')}\n\n"
                "Verified data profile:\n"
                f"{self._json_dump(self._prompt_profile(data_profile))}\n\n"
                "Current analyze.py:\n"
                f"{script}\n\n"
                "Static analysis report:\n"
                f"{self._json_dump(static_report or {})}\n"
            )
        if stage == "rewrite":
            feedback_block = f"\nUser feedback:\n{feedback}\n" if feedback else ""
            return (
                f"{self.prompt_loader.load('executor/rewrite_user.md')}\n\n"
                f"Natural-language task:\n{task}\n\n"
                "Approved plan YAML:\n"
                f"{plan.get('plan_yaml', '')}\n\n"
                "Verified data profile:\n"
                f"{self._json_dump(self._prompt_profile(data_profile))}\n\n"
                "Current analyze.py:\n"
                f"{script}\n\n"
                "Critique:\n"
                f"{self._json_dump(critique or {})}\n\n"
                "Static analysis report:\n"
                f"{self._json_dump(static_report or {})}\n"
                f"{feedback_block}"
            )
        raise ValueError(f"unknown executor stage: {stage}")

    # -- helpers ------------------------------------------------------------
    def _extract_script(self, payload: dict[str, Any], fallback: str = "") -> str:
        script = payload.get("analyze_py") or payload.get("code") or payload.get("script")
        if isinstance(script, str) and script.strip():
            return script.strip()
        if fallback:
            return fallback
        return ""

    def _normalize_critique(self, payload: dict[str, Any]) -> dict[str, Any]:
        errors = payload.get("errors", [])
        if "errors" not in payload or not isinstance(errors, list):
            errors = ["Critique response must contain an errors array"]
        warnings = payload.get("warnings", [])
        if not isinstance(errors, list):
            errors = [errors] if errors else []
        if not isinstance(warnings, list):
            warnings = [warnings] if warnings else []
        return {
            "summary": str(payload.get("summary", "")).strip(),
            "errors": [str(e) for e in errors if e],
            "warnings": [str(w) for w in warnings if w],
        }

    def _write_run_manifest(self, result: dict[str, Any]) -> None:
        manifest = {
            "script": str((self.analysis_dir / "attempts" / f"{self.attempt:03d}" / "analyze.py").resolve()),
            "settings": self._load_settings(),
            "started_at": datetime.now().isoformat(),
            "returncode": result.get("returncode"),
            "ok": result.get("ok"),
            "timeout": result.get("timeout"),
            "duration_seconds": result.get("duration_seconds"),
            "stdout_log": "stdout.log",
            "stderr_log": "stderr.log",
            "attempt": self.attempt,
            "artifacts": {
                "results": "results.json",
                "report": "report.md",
                "figures": "figures/",
            },
        }
        write_json(self.output_dir / "run_manifest.json", manifest)

    def _load_settings(self) -> dict[str, Any]:
        settings_path = self.analysis_dir / "analysis_settings.yaml"
        if not settings_path.exists():
            return {}
        try:
            raw = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
            return raw if isinstance(raw, dict) else {}
        except Exception:  # noqa: BLE001
            return {}

    def _archive_previous_attempt(self) -> None:
        """Move prior artifacts out of the active directory before execution."""
        import shutil
        attempts = self.analysis_dir / "attempts"
        attempts.mkdir(exist_ok=True)
        existing = [int(p.name) for p in attempts.iterdir() if p.is_dir() and p.name.isdigit()]
        self.attempt = max(existing, default=0) + 1
        if self.output_dir.exists() and any(self.output_dir.iterdir()):
            previous = attempts / (f"{self.attempt - 1:03d}" if existing else "preexisting")
            archive = previous / "output"
            if archive.exists():
                # Preserve rather than overwrite any earlier archive on resume.
                suffix = 1
                while (previous / f"output-{suffix}").exists():
                    suffix += 1
                archive = previous / f"output-{suffix}"
            previous.mkdir(parents=True, exist_ok=True)
            shutil.move(str(self.output_dir), str(archive))
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _snapshot_attempt(self, result: dict[str, Any]) -> None:
        """Keep code, pre-run settings and execution evidence for every attempt."""
        import shutil
        target = self.analysis_dir / "attempts" / f"{self.attempt:03d}"
        target.mkdir(parents=True, exist_ok=True)
        for name in ("analyze.py", "analysis_settings.yaml", "static_analysis.json", "critique.json"):
            source = self.analysis_dir / name
            if source.exists():
                shutil.copy2(source, target / name)
        write_json(target / "execution_result.json", result)
