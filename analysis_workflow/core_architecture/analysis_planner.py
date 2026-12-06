from __future__ import annotations

"""Analysis Planner: solve -> critique -> rewrite, producing plan.yaml + summary.md.

Produces the statistical/fitting plan that is subject to confirmation #1.
"""

import json
import yaml
from datetime import datetime
from pathlib import Path
from typing import Any

from utils.io_utils import write_json, write_text

from .base import AnalysisAgentBase



class AnalysisPlannerAgent(AnalysisAgentBase):
    OWNER = "Planner"

    def __init__(self, llm_client: Any, tool_client: Any, run_dir: Path):
        super().__init__(llm_client, tool_client, run_dir)
        self.planner_dir = run_dir / "planner"
        self.planner_dir.mkdir(parents=True, exist_ok=True)

        self.solve_payload: dict[str, Any] = {}
        self.critique_payload: dict[str, Any] = {}
        self.rewrite_payload: dict[str, Any] = {}
        self.stage_traces: dict[str, list[dict[str, Any]]] = {}

    def solve(self, task: str, data_profile: dict[str, Any]) -> dict[str, Any]:
        payload, trace = self._run_stage(
            stage="solve",
            build_messages=lambda: self._build_user_message(
                "solve", task=task, data_profile=data_profile
            ),
            task=task,
        )
        self.solve_payload = payload
        self.stage_traces["solve"] = trace
        return self._to_output(payload)

    def critique(
        self, task: str, data_profile: dict[str, Any], plan_output: dict[str, Any]
    ) -> dict[str, Any]:
        payload, trace = self._run_stage(
            stage="critique",
            build_messages=lambda: self._build_user_message(
                "critique", task=task, data_profile=data_profile, plan=plan_output,
                critique=self.critique_payload,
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
        critique: dict[str, Any],
        feedback: str = "",
    ) -> dict[str, Any]:
        payload, trace = self._run_stage(
            stage="rewrite",
            build_messages=lambda: self._build_user_message(
                "rewrite",
                task=task,
                data_profile=data_profile,
                plan=plan_output,
                critique=critique,
                feedback=feedback,
            ),
            task=task,
        )
        self.rewrite_payload = payload
        self.stage_traces["rewrite"] = trace
        return self._to_output(payload, fallback=plan_output)

    def persist(self, plan_output: dict[str, Any]) -> None:
        write_text(self.planner_dir / "plan.yaml", str(plan_output.get("plan_yaml", "")))
        write_text(self.planner_dir / "summary.md", str(plan_output.get("summary_md", "")))
        write_json(
            self.planner_dir / "trajectory.json",
            {
                "solve": self.solve_payload,
                "critique": self.critique_payload,
                "rewrite": self.rewrite_payload,
                "stage_traces": self.stage_traces,
                "final_output": plan_output,
                "updated_at": datetime.now().isoformat(),
            },
        )

    def validate_coverage(self, plan_yaml: str) -> dict[str, Any]:
        """Check only that a usable YAML plan was returned.

        The template guides the model; scientific sufficiency and unresolved
        prerequisites belong to critique, not a second field-by-field policy.
        """
        try:
            plan = yaml.safe_load(plan_yaml)
        except yaml.YAMLError as exc:
            return {"ok": False, "errors": [f"Invalid plan YAML: {exc}"]}
        errors = [] if isinstance(plan, dict) and plan else ["Plan must be a nonempty YAML mapping"]
        return {"ok": not errors, "errors": errors}

    @staticmethod
    def has_blocking_critique(critique: dict[str, Any]) -> bool:
        errors = critique.get("errors", [])
        return bool(errors)

    # -- prompt routing -----------------------------------------------------
    def _load_system_prompt(self, stage: str) -> str:
        mapping = {
            "solve": "planner/solve_system.md",
            "critique": "planner/critique_system.md",
            "rewrite": "planner/rewrite_system.md",
        }
        return (self.prompt_loader.load(mapping[stage])
                + "\n\nPlan template:\n"
                + self.prompt_loader.load("planner/plan_template.yaml"))

    def _build_user_message(
        self,
        stage: str,
        *,
        task: str,
        data_profile: dict[str, Any],
        plan: dict[str, Any] | None = None,
        critique: dict[str, Any] | None = None,
        feedback: str = "",
    ) -> str:
        if stage == "solve":
            return (
                f"{self.prompt_loader.load('planner/solve_user.md')}\n\n"
                f"Natural-language task:\n{task}\n\n"
                "Verified data profile:\n"
                f"{self._json_dump(self._prompt_profile(data_profile))}\n"
            )
        if stage == "critique":
            return (
                f"{self.prompt_loader.load('planner/critique_user.md')}\n\n"
                f"Natural-language task:\n{task}\n\n"
                "Verified data profile:\n"
                f"{self._json_dump(self._prompt_profile(data_profile))}\n\n"
                "Current plan:\n"
                f"{self._json_dump(plan or {})}\n"
            )
        if stage == "rewrite":
            feedback_block = f"\nUser feedback:\n{feedback}\n" if feedback else ""
            return (
                f"{self.prompt_loader.load('planner/rewrite_user.md')}\n\n"
                f"Natural-language task:\n{task}\n\n"
                "Verified data profile:\n"
                f"{self._json_dump(self._prompt_profile(data_profile))}\n\n"
                "Current plan:\n"
                f"{self._json_dump(plan or {})}\n\n"
                "Critique:\n"
                f"{self._json_dump(critique or {})}\n"
                f"{feedback_block}"
            )

    # -- helpers ------------------------------------------------------------
    def _to_output(self, payload: dict[str, Any], fallback: dict[str, Any] | None = None) -> dict[str, Any]:
        fallback = fallback or {}
        return {
            "plan_yaml": str(payload.get("plan_yaml") or payload.get("plan") or fallback.get("plan_yaml") or "").strip(),
            "summary_md": str(payload.get("summary_md") or payload.get("summary") or fallback.get("summary_md") or "").strip(),
        }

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
            "revision_instructions": payload.get("revision_instructions", []),
        }
