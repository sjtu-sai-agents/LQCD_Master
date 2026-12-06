from __future__ import annotations

"""Shared plumbing for Analysis workflow agents.

Centralizes SkillRunner wiring (skill registry from repo-root `skills/`,
skill routing from repo-root `configs/skills.yaml`, prompt loading from
`analysis_workflow/prompts/`) so each agent only defines its stages and
user-message builders.
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from utils.io_utils import extract_json_from_text, write_json
from analysis_workflow.aw_utils.skill_runner import AnalysisSkillRunner, GenerationResponseError
from utils.prompt_loader import PromptLoader
from utils.skill_utils import (
    SkillContext,
    LLMAPIError,
    SkillMessageAssembler,
    SkillRegistry,
    SkillRouter,
    ToolRegistry,
)

# The Analysis workflow lives at <repo>/analysis_workflow/. Resolve the repo
# root (which hosts `skills/`, `configs/skills.yaml`).
REPO_ROOT = Path(__file__).resolve().parents[2]
SKILLS_ROOT = REPO_ROOT / "skills"
SKILLS_CONFIG = Path(__file__).resolve().parents[1] / "analysis_resources" / "skill_routing.yaml"
PROMPTS_ROOT = Path(__file__).resolve().parents[1] / "prompts"

# Default output budget for stages without a separate limit.
DEFAULT_STAGE_MAX_TOKENS = 393216


class AnalysisAgentBase:
    """Base class providing SkillRunner-based LLM calls for analysis agents."""

    # Owner label used in print prefixes (e.g. "Planner", "Executor").
    OWNER = "Analysis"

    def __init__(self, llm_client: Any, tool_client: Any, run_dir: Path):
        self.llm = llm_client
        self.tools = tool_client
        self.run_dir = run_dir
        self._stage_start_ts: dict[str, float] = {}
        self.analysis_input = None

        self.skill_registry = SkillRegistry(SKILLS_ROOT)
        self.skill_registry.load()
        self.prompt_loader = PromptLoader(PROMPTS_ROOT)
        self.skill_router = SkillRouter(self.skill_registry, SKILLS_CONFIG)
        self.skill_runner = AnalysisSkillRunner(
            llm_client=self.llm,
            registry=self.skill_registry,
            router=self.skill_router,
            assembler=SkillMessageAssembler(),
            tool_registry=ToolRegistry(self.tools),
        )

    def enable_analysis_input(self, settings: dict[str, Any]) -> None:
        """Supply task-specific settings alongside configured skills and stage prompts."""
        self.analysis_input = dict(settings)

    def _stage_system_prompt(self, stage: str) -> str:
        if self.analysis_input is None:
            return self._load_system_prompt(stage)
        return (
            self._load_system_prompt(stage)
            + f"\n\nCurrent owner: {self.OWNER}; stage: {stage}\n"
            + "Explicit run settings:\n" + self._json_dump(self.analysis_input)
        )

    def _run_stage(
        self,
        *,
        stage: str,
        build_messages: Any,
        task: str,
        tool_budget: dict[str, int] | None = None,
        max_tokens: int | None = None,
        require_code: bool = False,
        response_retries: int = 0,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        self._print_stage_start(stage)
        user_message = build_messages()
        context = SkillContext(stage=stage, task=task, payload={})
        response_dir = self.run_dir / "llm_responses" / self.OWNER.lower() / stage
        max_attempts = 1 + max(0, response_retries) if require_code else 1
        for generation_attempt in range(1, max_attempts + 1):
            response_paths: list[str] = []

            def record_response(record):
                path = response_dir / f"response_{uuid4().hex}.json"
                write_json(path, {**record, "stage": stage, "owner": self.OWNER,
                                 "generation_attempt": generation_attempt,
                                 "recorded_at": datetime.now(timezone.utc).isoformat()})
                response_paths.append(str(path))

            try:
                payload, trace, _ = self.skill_runner.run(
                    context,
                    self._stage_system_prompt(stage),
                    user_message,
                    fallback_tools=self._fallback_tools(stage),
                    tool_budget=tool_budget,
                    max_tokens=max_tokens or DEFAULT_STAGE_MAX_TOKENS,
                    require_code=require_code,
                    response_observer=record_response,
                )
                break
            except (GenerationResponseError, LLMAPIError) as exc:
                if not require_code:
                    raise
                error = exc if isinstance(exc, GenerationResponseError) else GenerationResponseError("transport", str(exc))
                error.stage = stage
                self.last_generation_failure = {
                    "stage": stage, "kind": error.kind, "message": str(error),
                    "generation_attempt": generation_attempt, "response_records": response_paths,
                }
                write_json(response_dir / f"failure_{uuid4().hex}.json", self.last_generation_failure)
                if generation_attempt == max_attempts or error.kind in ("transport", "client_unavailable"):
                    self._stage_start_ts.pop(stage, None)
                    raise error
                print(f"[{self.OWNER}] [{stage}] generation response failed: {error}; "
                      f"retrying ({generation_attempt}/{max_attempts - 1})")
        if not isinstance(payload, dict):
            payload = {}
        if not require_code and "raw_text" in payload:
            payload = extract_json_from_text(str(payload.get("raw_text", "")))
        self._print_stage_done(stage, len(trace))
        return payload, trace

    def _load_system_prompt(self, stage: str) -> str:
        """Load the system prompt for a stage; override in subclasses."""
        raise NotImplementedError

    def _fallback_tools(self, stage: str) -> list[str]:
        """Default fallback tools; override in subclasses.

        Analysis stages (planner/executor/paper_writer/intake) are
        deterministic physics computation + report writing grounded in the
        local data profile. They do not need web search/parse, and exposing
        those tools can hang the run on upstream failures (e.g. Serper 400)
        with no graceful fallback. Return no tools by default.
        """
        return []

    def _print_stage_start(self, stage: str) -> None:
        self._stage_start_ts[stage] = time.monotonic()
        print(f"[{self.OWNER}] [{stage}] stage start! 🚀")

    def _print_stage_done(self, stage: str, tool_calls: int) -> None:
        start = self._stage_start_ts.pop(stage, None)
        elapsed = f"{time.monotonic() - start:.2f}s" if start is not None else "?"
        print(f"[{self.OWNER}] [{stage}] stage done! ✅ | tool_calls={tool_calls} | elapsed={elapsed}")

    def _print_critique(self, stage: str, critique: dict[str, Any]) -> None:
        """Log a critique result with explicit error/warning counts."""
        errors = critique.get("errors", []) if isinstance(critique, dict) else []
        warnings = critique.get("warnings", []) if isinstance(critique, dict) else []
        n_errors = len(errors) if isinstance(errors, (list, tuple)) else (1 if errors else 0)
        n_warnings = len(warnings) if isinstance(warnings, (list, tuple)) else (1 if warnings else 0)
        flag = "🔴 BLOCKING" if n_errors else "🟢 OK"
        print(f"[{self.OWNER}] [{stage}] critique: errors={n_errors}, warnings={n_warnings} {flag}")
        for e in (errors if isinstance(errors, (list, tuple)) else [errors]):
            if e:
                print(f"   - [error] {e}")
        for w in (warnings if isinstance(warnings, (list, tuple)) else [warnings]):
            if w:
                print(f"   - [warning] {w}")

    def _json_dump(self, obj: Any) -> str:
        return json.dumps(obj, ensure_ascii=False, indent=2, default=str)

    @staticmethod
    def _prompt_profile(data_profile: Any) -> Any:
        """Slim a data_profile for LLM prompt injection.

        The full profile carries the discovered data manifest (a 201-entry
        per-file path list, ~18 KB) and per-source `sampled_files` that the
        executor already injects via the INPUT_FILES environment variable and
        that the planner never needs. Repeating them in every LLM round-trip
        bloats the system/user prompt and dominates planner latency.

        Return a shallow-ish copy with those bulky, prompt-irrelevant keys
        dropped, leaving only the physical facts the LLM actually consumes
        (ensemble params, sidecar facts, shapes, boundary condition, etc.).
        The ORIGINAL profile is left untouched — executor.execute() still
        reads the full `data_manifest` for INPUT_FILES.
        """
        if not isinstance(data_profile, dict):
            return data_profile
        slim = dict(data_profile)
        slim.pop("data_manifest", None)
        # Drop per-source sampled_files (absolute-path lists) but keep the
        # structural fields (shape, dtype, file_count, file_pattern).
        sources = slim.get("data_sources")
        if isinstance(sources, list):
            slim["data_sources"] = [
                {k: v for k, v in (s if isinstance(s, dict) else {}).items() if k != "sampled_files"}
                for s in sources
            ]
        return slim
