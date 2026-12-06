from __future__ import annotations

"""Analysis Orchestrator: schedule Intake -> Planner -> Executor -> Paper Writer,
with four human checkpoints, and write trajectory_full.json.
"""

import copy
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from utils.io_utils import read_text, write_json, write_text
from analysis_workflow.aw_utils.skill_runner import GenerationResponseError

from .assessment import run_assessment
from .analysis_executor import AnalysisExecutorAgent
from .analysis_planner import AnalysisPlannerAgent
from .data_intake import DataIntakeAgent
from .paper_writer import PaperWriterAgent

class WorkflowBlocked(RuntimeError):
    """A recorded gate failure; no later stage may run."""


RESOURCES_DIR = Path(__file__).resolve().parents[1] / "analysis_resources"


def _load_workflow_policy() -> dict[str, Any]:
    policy_path = RESOURCES_DIR / "workflow_policy.yaml"
    if not policy_path.exists():
        return {}
    try:
        raw = yaml.safe_load(policy_path.read_text(encoding="utf-8")) or {}
        return raw if isinstance(raw, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


class AnalysisOrchestrator:
    """Top-level scheduler for the Analysis workflow."""

    def __init__(
        self,
        *,
        task: str,
        data_location: str,
        run_dir: Path,
        llm_client: Any,
        tool_client: Any,
        non_interactive: bool = False,
        test_mode: bool = False,
        max_rewrite_rounds: int | None = None,
        analysis_input: dict[str, Any] | None = None,
        research_question: str | None = None,
    ):
        self.task = task
        self.llm_client = llm_client
        self.research_question = research_question   # read only by the final assessment
        self.analysis_input = analysis_input
        # Normalize to an absolute path so analyze.py (run from deep inside the
        # run dir) can still resolve a relative user-supplied data location.
        self.data_location = str(Path(data_location).expanduser().resolve())
        run_dir = Path(run_dir).expanduser().resolve()
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.non_interactive = non_interactive
        self.test_mode = test_mode

        self.policy = _load_workflow_policy()
        self.max_rewrite_rounds = max_rewrite_rounds or self._resolve_max_rounds()
        self._explicit_max_rewrite_rounds = max_rewrite_rounds

        self.data_profile: dict[str, Any] = {}
        self.plan_output: dict[str, Any] = {}
        self.script: str = ""
        self.manuscript: dict[str, Any] = {}
        # Remember the last executor static screen + critique so a post-
        # execution failure can fall back to a targeted rewrite (which needs a
        # prior critique/static report) instead of a full regenerate.
        self._last_critique: dict[str, Any] = {}
        self._last_static_report: dict[str, Any] = {}

        self.state: dict[str, Any] = {
            "workflow": "analysis",
            "task": task,
            "data_location": data_location,
            "run_dir": str(run_dir.resolve()),
            "started_at": datetime.now().isoformat(),
            "mode": "test" if test_mode else "normal",
            "stages": {},
            "checkpoints": {},
            "status": "running",
        }
        self._save_state()

        # Instantiate agents.
        self.intake_agent = DataIntakeAgent(
            llm_client=llm_client,
            tool_client=tool_client,
            run_dir=run_dir,
            ensemble_presets_path=RESOURCES_DIR / "ensemble_presets.yaml",
        )
        self.planner_agent = AnalysisPlannerAgent(self._client_for_role("planner"), tool_client, run_dir)

        exec_policy = self.policy.get("executor", {}) or {}
        exec_timeout = int(exec_policy.get("execution_timeout_seconds", 1800))
        self.executor_agent = AnalysisExecutorAgent(
            llm_client, tool_client, run_dir, execution_timeout_seconds=exec_timeout,
            code_max_tokens=int(exec_policy.get("code_max_tokens", 65536)),
            generation_response_retries=int(exec_policy.get("generation_response_retries", 3)),
        )
        self.writer_agent = PaperWriterAgent(llm_client, tool_client, run_dir)
        if analysis_input is not None:
            for agent in (self.intake_agent, self.planner_agent, self.executor_agent, self.writer_agent):
                agent.enable_analysis_input(analysis_input)
            write_json(self.run_dir / "analysis_input_settings.json", analysis_input)

    # -- main entry ---------------------------------------------------------
    def run(self) -> dict[str, Any]:
        try:
            self._run_data_intake()
            self._run_planner()
            self._run_executor_generation()
            self._run_executor_execution()
            if self.test_mode:
                self.state["status"] = "test_completed"
            else:
                execution = self.state["stages"].get("executor_execution", {})
                if self._execution_failed(execution.get("execution_result", {}),
                                          execution.get("output_index", {}),
                                          execution.get("results_validation", {})):
                    self._block("executor_execution", "Analysis did not pass execution and result checks", status="failed")
                self._run_paper_writer()
                self.state["status"] = "completed"
        except WorkflowBlocked:
            pass
        except GenerationResponseError as exc:
            self.state["stages"]["executor_generation"] = {
                "failure_category": "generation_response",
                "failure": self.executor_agent.last_generation_failure,
            }
            self.state.update(status="needs_review", stopped_at="executor_generation",
                              failure_reason=f"Code generation failed ({exc.kind}): {exc}")
        except Exception as exc:
            self.state["status"] = "failed"
            self.state["failure_reason"] = f"{type(exc).__name__}: {exc}"
            self.state["finished_at"] = datetime.now().isoformat()
            self._save_state()
            raise
        if not self.test_mode:
            self._run_assessment()
        self.state["finished_at"] = datetime.now().isoformat()
        self._save_state()
        return self.state

    def _client_for_role(self, role: str) -> Any:
        """The LLM client for one role, with that role's reasoning_effort if the policy sets one.

        The copy shares the connection; only the request parameters differ. Used
        only for DeepSeek, where reasoning_effort switches thinking on or off.
        """
        effort = (self.policy.get("reasoning_effort") or {}).get(role)
        llm = self.llm_client
        if effort is None or llm is None or "deepseek.com" not in (getattr(llm, "base_url", "") or ""):
            return llm
        if effort not in ("none", "low", "high", "max"):
            raise ValueError(f"workflow_policy reasoning_effort.{role} must be none/low/high/max, got {effort!r}")
        role_llm = copy.copy(llm)
        role_llm.extra_body = {**(llm.extra_body or {}), "reasoning_effort": effort}
        role_llm.reasoning_effort = effort
        return role_llm

    def _run_assessment(self) -> None:
        """Write assessment.json for the brain, after success or failure alike.

        An assessment problem is recorded but never changes the analysis status.
        """
        if self.llm_client is None:                  # offline tests run without a model
            self.state["assessment"] = {"skipped": "no LLM client"}
            return
        print("==================== [ Assessment ] ====================")
        try:
            assessment = run_assessment(self._client_for_role("assessment"), self.run_dir, self.task,
                                        self.research_question, self.state)
            self.state["assessment"] = {"path": str(self.run_dir / "assessment.json"),
                                        "trust": assessment["trust"],
                                        "errors": assessment["assessment_errors"]}
            print(f"[Assessment] trust={assessment['trust']} errors={len(assessment['assessment_errors'])}")
        except Exception as exc:  # noqa: BLE001 - must not break a finished analysis
            self.state["assessment"] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"[Assessment] failed: {type(exc).__name__}: {exc}")

    def _block(self, stage: str, reason: str, *, status: str = "needs_review") -> None:
        self.state.update(status=status, stopped_at=stage, failure_reason=reason)
        self._save_state()
        raise WorkflowBlocked(reason)

    def _review_plan(self) -> dict[str, Any]:
        critique = self.planner_agent.critique(self.task, self.data_profile, self.plan_output)
        validation = self.planner_agent.validate_coverage(self.plan_output.get("plan_yaml", ""))
        critique = dict(critique)
        critique["errors"] = list(critique.get("errors") or []) + validation["errors"]
        critique["plan_validation"] = validation
        return critique

    def _check_generation_gate(self, static_report, critique) -> None:
        if not self.script.strip() or self._static_is_blocking(static_report) or critique.get("errors"):
            self.state["stages"]["executor_generation"] = {
                "static_report": static_report, "critique": critique,
            }
            self._block("executor_generation", "Code still has blocking errors")

    def _check_writer_gate(self, critique) -> None:
        if critique.get("errors") or any(not self.manuscript.get(key, "").strip()
                                         for key in ("manuscript_md", "manuscript_tex")):
            self.state["stages"]["paper_writer"] = {"critique": critique}
            self._block("paper_writer", "Manuscript is incomplete or still has blocking errors")

    # -- stages -------------------------------------------------------------
    def _run_data_intake(self) -> None:
        print("==================== [ Data Intake ] ====================")
        from analysis_workflow.aw_utils.analysis_input import normalize_run_input, selected_profile
        if self.analysis_input is None:
            self.data_profile = self.intake_agent.run(self.task, self.data_location)
        try:
            self.analysis_input = normalize_run_input(
                self.data_location, self.task, self.analysis_input, self.data_profile
            )
            self.data_profile = selected_profile(self.data_location, self.task, self.analysis_input)
        except (ValueError, OSError, KeyError) as exc:
            self.state["stages"]["data_intake"] = {"data_profile": self.data_profile}
            self._block("data_intake", str(exc))
        for agent in (self.intake_agent, self.planner_agent, self.executor_agent, self.writer_agent):
            agent.enable_analysis_input(self.analysis_input)
        write_json(self.run_dir / "analysis_input_settings.json", self.analysis_input)
        self.intake_agent._persist_profile(self.data_profile)
        self.state["stages"]["data_intake"] = {
            "data_profile": self.data_profile,
        }
        self._save_state()

    def _run_planner(self) -> None:
        print("==================== [ Analysis Planner ] ====================")
        self.plan_output = self.planner_agent.solve(self.task, self.data_profile)
        version = 1
        critique = self._review_plan()
        self.planner_agent._print_critique("critique", critique)

        round_count = 0
        while self.planner_agent.has_blocking_critique(critique):
            if round_count >= self._max_rewrite_rounds_for("planner"):
                print("[Planner] rewrite rounds exhausted; stopping for review")
                break
            round_count += 1
            self.plan_output = self.planner_agent.rewrite(
                self.task, self.data_profile, self.plan_output, critique
            )
            critique = self._review_plan()
            self.planner_agent._print_critique("critique", critique)

        self.planner_agent.persist(self.plan_output)

        if critique.get("errors"):
            self.state["stages"]["planner"] = {"plan": self.plan_output, "critique": critique}
            self._block("planner", "Plan still has blocking errors")

        # Confirmation #1
        approved, feedback = self._checkpoint_planner(version)
        self.state["checkpoints"]["1_planner"] = {"approved": approved, "feedback": feedback}
        self._save_state()

        rev = 0
        while not approved:
            rev += 1
            if rev > self._max_rewrite_rounds_for("planner"):
                self._block("planner", "Planner revision limit reached")
            version += 1
            self.plan_output = self.planner_agent.rewrite(
                self.task, self.data_profile, self.plan_output, critique, feedback=feedback
            )
            critique = self._review_plan()
            self.planner_agent.persist(self.plan_output)
            if critique.get("errors"):
                self.state["stages"]["planner"] = {"plan": self.plan_output, "critique": critique}
                self._block("planner", "Revised plan still has blocking errors")
            approved, feedback = self._checkpoint_planner(version)
            self.state["checkpoints"]["1_planner"] = {"approved": approved, "feedback": feedback, "version": version}
            self._save_state()

        self.state["stages"]["planner"] = {
            "plan": self.plan_output,
            "critique": critique,
            "version": version,
        }
        self._save_state()

    def _run_executor_generation(self) -> None:
        print("==================== [ Analysis Executor: Generate ] ====================")
        self.script = self.executor_agent.generate(self.task, self.data_profile, self.plan_output)
        static_report = self.executor_agent.run_static_check(self.script)
        self._print_static_summary(static_report)
        critique = self.executor_agent.critique(
            self.task, self.data_profile, self.plan_output, self.script, static_report
        )
        self.executor_agent._print_critique("critique", critique)
        self._last_static_report = static_report
        self._last_critique = critique

        round_count = 0
        # Rewrite blocking critique and syntax errors.
        # Input/output behavior is checked through execution, not source heuristics.
        prev_signature = self._error_signature(static_report, critique)
        while critique.get("errors") or self._static_is_blocking(static_report):
            if round_count >= self._max_rewrite_rounds_for("executor"):
                print("[Executor] rewrite rounds exhausted; stopping for review")
                break
            round_count += 1
            self.script = self.executor_agent.rewrite(
                self.task, self.data_profile, self.plan_output, self.script, critique, static_report
            )
            static_report = self.executor_agent.run_static_check(self.script)
            self._print_static_summary(static_report)
            critique = self.executor_agent.critique(
                self.task, self.data_profile, self.plan_output, self.script, static_report
            )
            self.executor_agent._print_critique("critique", critique)
            self._last_static_report = static_report
            self._last_critique = critique
            # Non-convergence breaker: if the blocking errors are byte-for-byte
            # identical to the previous round, further LLM rewrites are not
            # fixing anything — stop for review rather than executing invalid code.
            sig = self._error_signature(static_report, critique)
            if sig and sig == prev_signature:
                print("[Executor] blocking error signature unchanged after rewrite; "
                      "stopping early to avoid non-converging rewrite loop")
                break
            prev_signature = sig

        settings = self.executor_agent.extract_settings(self.script, self.executor_agent.current_payload)
        self.executor_agent.persist_generation(
            self.script, settings, self.data_profile, static_report, critique
        )

        self._check_generation_gate(static_report, critique)

        # Confirmation #2
        version = 1
        approved, feedback = self._checkpoint_executor(version)
        self.state["checkpoints"]["2_executor"] = {"approved": approved, "feedback": feedback}
        self._save_state()

        rev = 0
        while not approved:
            rev += 1
            if rev > self._max_rewrite_rounds_for("executor"):
                self._block("executor_generation", "Executor revision limit reached")
            version += 1
            self.script = self.executor_agent.rewrite(
                self.task, self.data_profile, self.plan_output, self.script, critique, static_report, feedback=feedback
            )
            static_report = self.executor_agent.run_static_check(self.script)
            critique = self.executor_agent.critique(
                self.task, self.data_profile, self.plan_output, self.script, static_report
            )
            self._last_static_report = static_report
            self._last_critique = critique
            settings = self.executor_agent.extract_settings(self.script, self.executor_agent.current_payload)
            self.executor_agent.persist_generation(
                self.script, settings, self.data_profile, static_report, critique
            )
            self._check_generation_gate(static_report, critique)
            approved, feedback = self._checkpoint_executor(version)
            self.state["checkpoints"]["2_executor"] = {"approved": approved, "feedback": feedback, "version": version}
            self._save_state()

        self.state["stages"]["executor_generation"] = {
            "script_path": str((self.run_dir / "analysis" / "analyze.py").resolve()),
            "static_report": static_report,
            "critique": critique,
            "version": version,
        }
        self._save_state()

    def _run_executor_execution(self) -> None:
        print("==================== [ Analysis Executor: Execute ] ====================")
        if self.test_mode:
            print("[Executor] test mode: skipping actual analyze.py execution")
            self.state["stages"]["executor_execution"] = {
                "skipped": True,
                "reason": "test_mode",
            }
            self.state["checkpoints"]["3_results"] = {
                "approved": False,
                "feedback": "No numerical results in test mode",
                "skipped": True,
            }
            self._save_state()
            return

        # Gate 2: iterate until analyze.py produces a valid result, or we hit
        # the retry cap. Retrying means re-running executor generation (to fix
        # a runtime bug the static screen did not catch) and then re-executing.
        max_attempts = self._max_rewrite_rounds_for("executor")
        attempt = 0
        prev_runtime_sig = ""
        while True:
            attempt += 1
            execution_result = self.executor_agent.execute(self.script, self.data_profile)
            output_index = self.executor_agent.build_output_index()
            results_validation = self.executor_agent.validate_results()
            output_index["validation_warnings"] = results_validation.get("warnings", [])

            self.state["stages"]["executor_execution"] = {
                "execution_result": execution_result,
                "output_index": output_index,
                "results_validation": results_validation,
                "attempt": attempt,
            }
            self.state["output_index"] = output_index
            self._save_state()

            if self._execution_failed(execution_result, output_index, results_validation):
                category = self._classify_failure(execution_result, output_index, results_validation)
                self.state["stages"]["executor_execution"]["failure_category"] = category
                if category != "implementation":
                    self._block("executor_execution", f"Analysis stopped: {category}",
                                status="failed" if category == "scientific" else "needs_review")
                if attempt >= max_attempts:
                    self._block("executor_execution", "Implementation retry limit reached", status="failed")
                rt_sig = self._runtime_error_signature(execution_result) or self._json(results_validation)
                if rt_sig == prev_runtime_sig:
                    self._block("executor_execution", "Same implementation failure after retry", status="failed")
                prev_runtime_sig = rt_sig
                self._regenerate_after_failure(execution_result, output_index, results_validation)
                continue

            # Success: break out and land on confirmation #3.
            break

        # Confirmation #3
        approved, feedback = self._checkpoint_results(output_index, results_validation)
        self.state["checkpoints"]["3_results"] = {"approved": approved, "feedback": feedback}
        self._save_state()
        if not approved:
            self._block("results_review", feedback or "Results were not accepted")

    def _run_paper_writer(self) -> None:
        print("==================== [ Paper Writer ] ====================")
        output_index = dict(self.state.get("output_index", {}))
        # Inject the data source information so the manuscript can state where
        # the raw correlator data came from (the --data location).
        output_index.setdefault("data_location", self.data_location)
        if self.data_profile:
            output_index.setdefault("data_sources", self.data_profile.get("data_sources", []))
        approved_plan = yaml.safe_load(self.plan_output.get("plan_yaml", "")) or {}
        output_requirements = approved_plan.get("output")
        output_index["report_requirements"] = (
            output_requirements.get("report", {}) if isinstance(output_requirements, dict) else {}
        )
        self.manuscript = self.writer_agent.write(self.task, output_index)
        critique = self.writer_agent.critique(self.task, output_index, self.manuscript)
        self.writer_agent._print_critique("critique", critique)

        round_count = 0
        while self.writer_agent.has_blocking_critique(critique):
            if round_count >= self._max_rewrite_rounds_for("paper_writer"):
                print("[PaperWriter] rewrite rounds exhausted; stopping for review")
                break
            round_count += 1
            self.manuscript = self.writer_agent.rewrite(
                self.task, output_index, self.manuscript, critique
            )
            critique = self.writer_agent.critique(self.task, output_index, self.manuscript)
            self.writer_agent._print_critique("critique", critique)

        manuscript_md = self.manuscript.get("manuscript_md", "")
        manuscript_tex = self.manuscript.get("manuscript_tex", "")
        self.writer_agent.persist(manuscript_md, manuscript_tex, critique)

        self._check_writer_gate(critique)

        # Confirmation #4
        version = 1
        approved, feedback = self._checkpoint_manuscript(manuscript_md, version)
        self.state["checkpoints"]["4_paper"] = {"approved": approved, "feedback": feedback}
        self._save_state()

        rev = 0
        while not approved:
            rev += 1
            if rev > self._max_rewrite_rounds_for("paper_writer"):
                self._block("paper_writer", "Manuscript revision limit reached")
            version += 1
            self.manuscript = self.writer_agent.rewrite(
                self.task, output_index, self.manuscript, critique, feedback=feedback
            )
            critique = self.writer_agent.critique(self.task, output_index, self.manuscript)
            manuscript_md = self.manuscript.get("manuscript_md", "")
            manuscript_tex = self.manuscript.get("manuscript_tex", "")
            self.writer_agent.persist(manuscript_md, manuscript_tex, critique)
            self._check_writer_gate(critique)
            approved, feedback = self._checkpoint_manuscript(manuscript_md, version)
            self.state["checkpoints"]["4_paper"] = {"approved": approved, "feedback": feedback, "version": version}
            self._save_state()

        self.state["stages"]["paper_writer"] = {
            "manuscript_path": str((self.run_dir / "analysis" / "output" / "paper_writer" / "manuscript.md").resolve()),
            "manuscript_tex_path": str((self.run_dir / "analysis" / "output" / "paper_writer" / "manuscript.tex").resolve()),
            "critique": critique,
            "version": version,
        }
        self._save_state()

    # -- checkpoints --------------------------------------------------------
    def _checkpoint_planner(self, version: int) -> tuple[bool, str]:
        plan_yaml = self.plan_output.get("plan_yaml", "")
        summary_md = self.plan_output.get("summary_md", "")
        print("\n" + "=" * 80)
        print(f"[Confirmation #1 - v{version}] Analysis plan")
        print("-" * 80)
        print(plan_yaml)
        print("-" * 80)
        print(summary_md)
        print("=" * 80)
        if self.non_interactive:
            return True, ""
        return self._prompt(
            "[Confirmation #1] Press Enter to accept the plan, or provide revision feedback: "
        )

    def _checkpoint_executor(self, version: int) -> tuple[bool, str]:
        static_report = self.executor_agent.static_report
        critique = self.executor_agent.critique_payload
        print("\n" + "=" * 80)
        print(f"[Confirmation #2 - v{version}] analyze.py + static analysis + critique")
        print("-" * 80)
        print("ANALYZE.PY")
        print(self.script)
        print("-" * 80)
        print("STATIC ANALYSIS")
        print(self._json(static_report))
        print("-" * 80)
        print("CRITIQUE")
        print(self._json(critique))
        print("=" * 80)
        if self.non_interactive:
            return True, ""
        return self._prompt(
            "[Confirmation #2] Press Enter to approve execution, or provide revision feedback: "
        )

    def _checkpoint_results(self, output_index: dict[str, Any], validation: dict[str, Any]) -> tuple[bool, str]:
        print("\n" + "=" * 80)
        print("[Confirmation #3] Results review")
        print("-" * 80)
        print("RESULTS (results.json)")
        print(self._json(output_index.get("results_data", {})))
        print("-" * 80)
        print("REPORT (report.md)")
        report_path = output_index.get("report")
        if report_path:
            print(read_text(Path(report_path)))
        else:
            print("(no report.md found)")
        print("-" * 80)
        print("FIGURES")
        figures = output_index.get("figures", [])
        if figures:
            for f in figures:
                if isinstance(f, dict):
                    print(f.get("rel") or f.get("name") or f.get("path") or str(f))
                else:
                    print(f)
        else:
            print("(none)")
        print("-" * 80)
        print("VALIDATION")
        print(self._json(validation))
        print("=" * 80)
        if self.non_interactive:
            return True, ""
        return self._prompt(
            "[Confirmation #3] Press Enter to accept the results, or provide feedback: "
        )

    def _checkpoint_manuscript(self, manuscript_md: str, version: int) -> tuple[bool, str]:
        print("\n" + "=" * 80)
        print(f"[Confirmation #4 - v{version}] Paper draft")
        print("-" * 80)
        print(manuscript_md)
        print("=" * 80)
        if self.non_interactive:
            return True, ""
        return self._prompt(
            "[Confirmation #4] Press Enter to accept the manuscript, or provide revision feedback: "
        )

    def _prompt(self, message: str) -> tuple[bool, str]:
        try:
            from prompt_toolkit import prompt

            raw = prompt(message)
        except ImportError:
            raw = input(message)
        feedback = raw.strip()
        if not feedback:
            return True, ""
        return False, feedback

    # -- helpers ------------------------------------------------------------
    def _print_static_summary(self, static_report: dict[str, Any]) -> None:
        """Log a static-analysis result with explicit error/warning counts."""
        if not static_report:
            return
        errors = static_report.get("errors") or []
        warnings = static_report.get("warnings") or []
        n_errors = len(errors) if isinstance(errors, (list, tuple)) else (1 if errors else 0)
        n_warnings = len(warnings) if isinstance(warnings, (list, tuple)) else (1 if warnings else 0)
        flag = "🔴 FAIL" if static_report.get("ok") is False else "🟢 OK"
        print(f"[Executor] [static_check] errors={n_errors}, warnings={n_warnings} {flag}")
        for e in (errors if isinstance(errors, (list, tuple)) else [errors]):
            if e:
                print(f"   - [error] {e}")

    def _runtime_error_signature(self, execution_result: dict[str, Any]) -> str:
        """Stable fingerprint of a *runtime* failure (not a static/critique error).

        Runtime bugs (e.g. `undefined key: E0`,
        `AttributeError: 'int' object has no attribute 'Q'`) never appear in the
        static report, so the Gate-2 rewrite loop reruns the LLM rewrite + execute
        cycle with no signal that progress is being made. We fingerprint the
        stderr tail (the actual traceback) so the outer retry loop can stop early
        when the SAME runtime failure keeps recurring.
        """
        stderr_log = (execution_result or {}).get("stderr_log")
        if not stderr_log:
            logs = (execution_result or {}).get("logs") or {}
            stderr_log = logs.get("stderr.log")
        if not stderr_log:
            return ""
        p = Path(stderr_log)
        if not p.is_absolute():
            p = self.run_dir / p
        try:
            tail = read_text(p).strip().splitlines()[-6:]
        except Exception:  # noqa: BLE001
            return ""
        norm: list[str] = []
        for line in tail:
            s = " ".join(line.split())
            s = s.replace(", in <module>", "")
            norm.append(s)
        return "\n".join(norm)

    @staticmethod
    def _error_signature(static_report: dict[str, Any], critique: dict[str, Any]) -> str:
        """A stable fingerprint of the *current* blocking errors, so the
        rewrite loop can detect when consecutive rounds produce the SAME
        defect (i.e. the LLM is not converging) and stop early instead of
        burning all 6 rounds on a non-improving rewrite.

        Uses sorted normalized error strings so reordering/whitespace noise
        does not defeat the comparison.
        """
        parts: list[str] = []
        for e in (static_report or {}).get("errors") or []:
            parts.append("s:" + " ".join(str(e).split()))
        for e in (critique or {}).get("errors") or []:
            parts.append("c:" + " ".join(str(e).split()))
        return "\n".join(sorted(parts))

    def _static_is_blocking(self, static_report: dict[str, Any]) -> bool:
        return static_report.get("ok") is not True

    def _execution_failed(
        self,
        execution_result: dict[str, Any],
        output_index: dict[str, Any],
        results_validation: dict[str, Any],
    ) -> bool:
        """A process exit is separate from a valid successful analysis."""
        results = output_index.get("results_data")
        return (execution_result.get("returncode") != 0
                or bool(execution_result.get("timeout"))
                or results_validation.get("ok") is not True
                or not isinstance(results, dict)
                or results.get("status") != "success")

    def _classify_failure(self, execution_result, output_index, validation) -> str:
        """Retry only concrete implementation defects; never chase a mass value."""
        results = output_index.get("results_data") or {}
        if not isinstance(results, dict):
            results = {}
        if validation.get("ok") is True and results.get("status") == "failed":
            return "scientific"
        detail = self._runtime_error_signature(execution_result)
        if "WindowSelectionError:" in detail:
            return "scientific"
        if execution_result.get("timeout") or execution_result.get("error") or any(
            label in detail for label in ("ModuleNotFoundError:", "ImportError:", "PermissionError:", "MemoryError:")
        ):
            return "environment"
        # Inputs are verified by data intake, so a FileNotFoundError inside
        # analyze.py is a script path bug (e.g. report.md/report.md): repair it.
        if any(label in detail for label in ("SyntaxError:", "NameError:", "UnboundLocalError:", "AttributeError:",
                                             "TypeError:", "IndexError:", "FileNotFoundError:")):
            return "implementation"
        if execution_result.get("returncode") == 0:
            # Invalid/missing serialized artifacts are a concrete interface defect.
            return "implementation"
        return "unknown"

    def _regenerate_after_failure(
        self,
        execution_result: dict[str, Any],
        output_index: dict[str, Any],
        results_validation: dict[str, Any],
    ) -> None:
        """Repair an implementation defect with its structured evidence, then gate it."""
        # Surface stderr tail (the actual traceback / error) as feedback.
        logs = (output_index or {}).get("logs") or {}
        stderr_log = logs.get("stderr.log")
        detail_lines: list[str] = []
        if stderr_log:
            try:
                tail = read_text(Path(stderr_log)).strip().splitlines()[-10:]
                detail_lines = tail
            except Exception:  # noqa: BLE001
                detail_lines = []
        rc = (execution_result or {}).get("returncode")
        feedback = (
            "Repair only the concrete implementation or output-contract defect below. "
            "Keep the approved scientific method, priors, selection rule and acceptance criteria. "
            "If the analysis cannot select a valid window, preserve a failed result and its diagnostics; "
            "do not manufacture an estimate.\n"
            + self._json({"returncode": rc, "stderr_tail": detail_lines,
                          "validation": results_validation,
                          "results": output_index.get("results_data"),
                          "artifacts": {key: output_index.get(key) for key in ("results", "report", "figures")}})
        )

        # Attempt 1: targeted rewrite of the current script, with the failure
        # traceback injected via the `feedback` argument.
        try:
            rewritten = self.executor_agent.rewrite(
                self.task,
                self.data_profile,
                self.plan_output,
                self.script,
                self._last_critique or {},
                self._last_static_report or {},
                feedback=feedback,
            )
        except Exception:  # noqa: BLE001
            rewritten = ""

        if rewritten and rewritten.strip():
            self.script = rewritten
            static_report = self.executor_agent.run_static_check(self.script)
            critique = self.executor_agent.critique(
                self.task, self.data_profile, self.plan_output, self.script, static_report
            )
            round_count = 0
            prev_signature = self._error_signature(static_report, critique)
            while self._static_is_blocking(static_report) or critique.get("errors"):
                if round_count >= self._max_rewrite_rounds_for("executor"):
                    print("[Executor] post-failure rewrite rounds exhausted")
                    break
                round_count += 1
                self.script = self.executor_agent.rewrite(
                    self.task, self.data_profile, self.plan_output, self.script,
                    critique, static_report, feedback=feedback,
                )
                static_report = self.executor_agent.run_static_check(self.script)
                critique = self.executor_agent.critique(
                    self.task, self.data_profile, self.plan_output, self.script, static_report
                )
                sig = self._error_signature(static_report, critique)
                if sig and sig == prev_signature:
                    print("[Executor] post-failure error signature unchanged; stopping early")
                    break
                prev_signature = sig
            self._finalize_regenerated(static_report, critique)
            return

        # Attempt 2 (fallback): full regenerate from scratch when the targeted
        # rewrite produced nothing usable.
        self.script = self.executor_agent.generate(
            self.task, self.data_profile, self.plan_output
        )
        static_report = self.executor_agent.run_static_check(self.script)
        critique = self.executor_agent.critique(
            self.task, self.data_profile, self.plan_output, self.script, static_report
        )

        round_count = 0
        prev_signature = self._error_signature(static_report, critique)
        while self._static_is_blocking(static_report) or critique.get("errors"):
            if round_count >= self._max_rewrite_rounds_for("executor"):
                print("[Executor] post-failure rewrite rounds exhausted")
                break
            round_count += 1
            self.script = self.executor_agent.rewrite(
                self.task, self.data_profile, self.plan_output, self.script,
                critique, static_report, feedback=feedback,
            )
            static_report = self.executor_agent.run_static_check(self.script)
            critique = self.executor_agent.critique(
                self.task, self.data_profile, self.plan_output, self.script, static_report
            )
            sig = self._error_signature(static_report, critique)
            if sig and sig == prev_signature:
                print("[Executor] post-failure error signature unchanged; stopping early")
                break
            prev_signature = sig

        self._finalize_regenerated(static_report, critique)

    def _finalize_regenerated(
        self, static_report: dict[str, Any], critique: dict[str, Any]
    ) -> None:
        """Persist the regenerated script and remember its screen results."""
        self._last_static_report = static_report
        self._last_critique = critique
        settings = self.executor_agent.extract_settings(
            self.script, self.executor_agent.current_payload
        )
        self.executor_agent.persist_generation(
            self.script, settings, self.data_profile, static_report, critique
        )

        self._check_generation_gate(static_report, critique)
        self.state["stages"]["executor_generation"] = {
            "script_path": str(self.executor_agent.analysis_dir / "analyze.py"),
            "static_report": static_report, "critique": critique,
            "origin": "runtime_repair",
        }
        self._save_state()

    def _max_rewrite_rounds_for(self, section: str) -> int:
        # Explicit constructor arg acts as a global override for all sections.
        if self._explicit_max_rewrite_rounds is not None:
            try:
                return max(1, int(self._explicit_max_rewrite_rounds))
            except (TypeError, ValueError):
                pass
        cfg = self.policy.get(section, {}) or {}
        raw = cfg.get("max_rewrite_rounds")
        if raw is not None:
            try:
                return max(1, int(raw))
            except (TypeError, ValueError):
                pass
        return max(1, self.max_rewrite_rounds)

    def _resolve_max_rounds(self) -> int:
        for section in ("planner", "executor", "paper_writer"):
            cfg = self.policy.get(section, {}) or {}
            raw = cfg.get("max_rewrite_rounds")
            if raw is not None:
                try:
                    return max(1, int(raw))
                except (TypeError, ValueError):
                    pass
        return 3

    def _save_state(self) -> None:
        write_json(self.run_dir / "trajectory_full.json", self.state)

    @staticmethod
    def _json(obj: Any) -> str:
        import json

        return json.dumps(obj, ensure_ascii=False, indent=2, default=str)
