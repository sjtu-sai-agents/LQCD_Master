from __future__ import annotations

"""Analysis workflow CLI entrypoint.

Independent of the root Measurement workflow. Must be run with cwd = LQCDMaster,
so we add the repo root to `sys.path` and import shared `utils` from there.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

# Make repo-root imports (`utils.llm_client`, etc.) resolve regardless of cwd.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.skill_utils import SkillRegistry  # noqa: E402


def _prompt(msg: str) -> str:
    try:
        from prompt_toolkit import prompt as pt_prompt

        return pt_prompt(msg)
    except ImportError:
        return input(msg)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LQCDMaster Analysis workflow")
    parser.add_argument(
        "--task",
        type=str,
        default="",
        help="Task description inline, or path to a .txt file.",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="",
        help="Path to raw data (directory or single file).",
    )
    parser.add_argument(
        "--analysis-config", type=str, default="",
        help="Demo-guided analysis YAML: H5 dataset, channel, columns and units.",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default="",
        help="Run directory; default analysis_workflow/runs/<timestamp>.",
    )
    parser.add_argument(
        "--dotenv-path",
        type=str,
        default=".env",
        help="Path to the .env file.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Generate and review plan/code; skip numerical execution and Writer.",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Skip human confirmations; blocking program checks still apply.",
    )
    parser.add_argument(
        "--list-skills",
        action="store_true",
        help="List locally available skills and exit.",
    )
    return parser


def resolve_run_dir(user_run_dir: str) -> Path:
    if user_run_dir:
        return Path(user_run_dir)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("analysis_workflow") / "runs" / ts


def prompt_task(prefilled: str) -> str:
    if prefilled.strip():
        return prefilled.strip()
    while True:
        try:
            task = _prompt("[Analysis] Enter task description: ").strip()
        except ImportError:
            task = input("[Analysis] Enter task description: ").strip()
        if task:
            return task
        print("[Analysis] Task description cannot be empty. Please retry.")


def list_skills() -> list[str]:
    registry = SkillRegistry(REPO_ROOT / "skills")
    registry.load()
    return registry.names()


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.list_skills:
        for name in list_skills():
            print(name)
        return

    from analysis_workflow.core_architecture.analysis_orchestrator import (
        AnalysisOrchestrator,
    )
    from analysis_workflow.aw_utils.llm_client import AnalysisLLMClient
    from utils.tool_client import BuiltinToolClient

    if args.task.endswith(".txt"):
        args.task = Path(args.task).read_text(encoding="utf-8").strip()

    analysis_input = None
    research_question = None
    if args.analysis_config:
        from analysis_workflow.aw_utils.analysis_input import load_analysis_input, analysis_task, selected_profile
        try:
            analysis_input = load_analysis_input(args.analysis_config)
            # Only the final assessment reads the research question; planner,
            # executor and writer get exactly the settings they had before.
            research_question = analysis_input.pop("research_question", None)
            if not args.task.strip():
                args.task = analysis_task(analysis_input)
            if not args.data:
                parser.error("--data is required with --analysis-config")
            selected_profile(args.data, args.task, analysis_input)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            parser.error(str(exc))

    # In non-interactive (or test) mode, never block on an interactive prompt:
    # require explicit --task/--data instead of falling back to prompt_toolkit.
    if args.non_interactive or args.test:
        if not args.task.strip():
            parser.error("--task is required in --non-interactive/--test mode")
        if not args.data:
            parser.error("--data is required in --non-interactive/--test mode")
        task = args.task
    else:
        task = prompt_task(args.task)
        if not args.data:
            parser.error("--data is required (path to raw data directory or file)")

    run_dir = resolve_run_dir(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    llm = AnalysisLLMClient(dotenv_path=args.dotenv_path)
    tool_client = BuiltinToolClient(dotenv_path=args.dotenv_path)

    orchestrator = AnalysisOrchestrator(
        task=task,
        data_location=args.data,
        run_dir=run_dir,
        llm_client=llm,
        tool_client=tool_client,
        non_interactive=args.non_interactive,
        test_mode=args.test,
        analysis_input=analysis_input,
        research_question=research_question,
    )
    final_state = orchestrator.run()

    print()
    print(f"========== [ Analysis Workflow: {final_state.get('status')} ] ==========")
    print(f"[Run dir] {run_dir.resolve()}")
    print("[Trajectory] saved to:", (run_dir / "trajectory_full.json").resolve())
    print(json.dumps(
        {
            "stages": {k: ("done" if v else "skipped") for k, v in final_state.get("stages", {}).items()},
            "checkpoints": final_state.get("checkpoints", {}),
        },
        ensure_ascii=False,
        indent=2,
    ))
    if final_state.get("status") not in {"completed", "test_completed"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
