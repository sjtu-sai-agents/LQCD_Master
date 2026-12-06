"""Assessment: a short judgement of one finished analysis run, written for the brain.

It runs once at the end of every run, whether the analysis succeeded or not,
and writes `<run_dir>/assessment.json`.

Who writes what:
- code copies the facts and every number (task, research question, status,
  result, fit) from the run itself;
- the LLM writes only the judgement (trust, summary, evidence, problems,
  next_steps).
Code checks the judgement fields and records what is wrong; it never repairs them.

The research question comes from the analysis config (`research_question`).
Planner, executor and writer never see it; only this step reads it.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

from .base import DEFAULT_STAGE_MAX_TOKENS, PROMPTS_ROOT

TRUST_LEVELS = ("low", "medium", "high")
TEXT_LIST_FIELDS = ("evidence", "problems", "next_steps")


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def read_text(path):
    path = Path(path)
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def facts_from_run(task, research_question, state, results):
    """The facts, copied by code. The LLM never writes these."""
    facts = {
        "assessment_version": 1,
        "task": task,
        "research_question": research_question,
        "status": state.get("status"),
        "stopped_at": state.get("stopped_at"),
        "failure_reason": state.get("failure_reason"),
        "result": None,
        "fit": None,
    }
    if results and results.get("status") == "success":
        facts["result"] = {key: results.get(key) for key in ("observable", "value", "error", "units")}
        fit = results.get("fit") or {}
        facts["fit"] = {key: fit.get(key) for key in ("window", "chi2_dof", "Q")}
    return facts


def check_judgement(payload):
    """Keep the LLM's judgement fields that are valid; list what is wrong.

    Returns (judgement, errors). An invalid field is left empty (None or []),
    not guessed.
    """
    errors = []
    judgement = {}

    trust = payload.get("trust")
    if trust in TRUST_LEVELS:
        judgement["trust"] = trust
    else:
        judgement["trust"] = None
        errors.append(f"trust must be one of {TRUST_LEVELS}, got {trust!r}")

    summary = payload.get("summary")
    if isinstance(summary, str) and summary.strip():
        judgement["summary"] = summary.strip()
    else:
        judgement["summary"] = None
        errors.append("summary must be a nonempty string")

    for field in TEXT_LIST_FIELDS:
        value = payload.get(field)
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            judgement[field] = value
        else:
            judgement[field] = []
            errors.append(f"{field} must be a list of strings")

    return judgement, errors


def build_user_message(facts, state, plan_yaml, results, report):
    """Everything the assessor reads, as one text message."""
    stages = state.get("stages", {})
    last_critiques = {
        "planner": (stages.get("planner") or {}).get("critique"),
        "executor": (stages.get("executor_generation") or {}).get("critique"),
        "paper_writer": (stages.get("paper_writer") or {}).get("critique"),
    }
    run_status = {key: facts[key] for key in ("status", "stopped_at", "failure_reason")}
    sections = [
        read_text(PROMPTS_ROOT / "assessor" / "assess_user.md"),
        "Research question:\n" + (facts["research_question"] or "(not given)"),
        "Analysis task:\n" + facts["task"],
        "Run status:\n" + json.dumps(run_status, ensure_ascii=False),
        "Approved plan (plan.yaml):\n" + (plan_yaml or "(no plan was approved)"),
        "results.json:\n" + (json.dumps(results, indent=1, ensure_ascii=False) if results else "(not written)"),
        "report.md:\n" + (report or "(not written)"),
        "Last critique of each stage:\n" + json.dumps(last_critiques, indent=1, ensure_ascii=False, default=str),
    ]
    return "\n\n".join(sections)


def run_assessment(llm, run_dir, task, research_question, state):
    """Write <run_dir>/assessment.json and return it."""
    run_dir = Path(run_dir)
    output_dir = run_dir / "analysis" / "output"

    results = read_json(output_dir / "results.json")
    facts = facts_from_run(task, research_question, state, results)
    user_message = build_user_message(
        facts, state,
        plan_yaml=read_text(run_dir / "planner" / "plan.yaml"),
        results=results,
        report=read_text(output_dir / "report.md"),
    )
    messages = [
        {"role": "system", "content": read_text(PROMPTS_ROOT / "assessor" / "assess_system.md")},
        {"role": "user", "content": user_message},
    ]

    # Streamed: with thinking on, a non-streamed reply can take longer than the
    # client timeout (120 s by default); a stream keeps the connection alive.
    payload = llm.chat_json(messages, stream=True, max_tokens=DEFAULT_STAGE_MAX_TOKENS)
    if not isinstance(payload, dict):
        payload = {}
    judgement, errors = check_judgement(payload)

    assessment = {**facts, **judgement, "assessment_errors": errors,
                  "written_at": datetime.now(timezone.utc).isoformat()}
    (run_dir / "assessment.json").write_text(
        json.dumps(assessment, indent=2, ensure_ascii=False), encoding="utf-8")
    # Keep what the LLM actually returned, for debugging a bad assessment.
    record = {"model": getattr(llm, "model", None), "extra_body": getattr(llm, "extra_body", None),
              "user_message_chars": len(user_message), "payload": payload}
    (run_dir / "assessment_response.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return assessment
