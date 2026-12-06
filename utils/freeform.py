"""Freeform task contract.

A freeform task is one that does not fit the standard hadron -> propagator ->
correlator chain. This module is the single source of truth for:

- the structure of `freeform_plan` in plan.yaml and its validation;
- the limited verification menu (check types) a freeform plan may choose from;
- the catalog of benchmark reference data usable by `reduce_to_known` checks;
- the checks-file contract between the generated main.py and the orchestrator;
- the text blocks injected into planner / executor prompts for freeform tasks.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

STEP_STATUSES = ("known", "new")
MAX_CHECKS = 4
MAX_PROBES = 3
PROBE_TIME_LIMIT = "00:10:00"
IN_RUN_PREFIX = "in_run:"

BENCHMARK_ROOT = Path("benchmark")
REFERENCE_ENSEMBLE = "C24P29"
REFERENCE_CFG = "10000"

# The verification menu. A freeform plan may only use these check types.
CHECK_MENU: dict[str, dict[str, str]] = {
    "sanity": {
        "title": "Basic sanity (always required)",
        "what": (
            "Result contains no NaN/Inf, is not identically zero, has the shape declared in "
            "`output`; for quantities that must be real, |Im| is small relative to |Re|."
        ),
        "implement": (
            "Compute on the final result array before saving. Record the observed shape, "
            "whether all values are finite, max|value|, and (if applicable) max|Im|/max|Re|."
        ),
        "cost": "negligible",
    },
    "reduce_to_known": {
        "title": "Reduce to a known result",
        "what": (
            "A special case of the new computation must reproduce an already-trusted number, "
            "e.g. a nonlocal operator at z=0 equals the local 2pt, or a new path-averaged "
            "shift with one path equals the plain covDev shift."
        ),
        "implement": (
            "Extract the special-case slice from the result and compare it with either a "
            "benchmark reference file (field `reference: <path from the catalog>`) or another "
            f"quantity computed in the same run (field `reference: {IN_RUN_PREFIX}<description>`). "
            "Record max relative difference against `tolerance`. A reference file is only "
            "comparable when every physics setting of the slice (ensemble, cfg, source, "
            "smearing, gamma structure, column layout) matches the reference task text."
        ),
        "cost": "low",
    },
    "symmetry": {
        "title": "Symmetry relation",
        "what": (
            "A relation the exact result must satisfy: C(t) vs C(T-t), equivalent directions "
            "or paths agreeing on average, +z vs -z related by a known phase, gamma5-hermiticity."
        ),
        "implement": (
            "Evaluate both sides of the relation from the result and record the max relative "
            "violation against `tolerance`. Use only relations that hold configuration by "
            "configuration, not only in the ensemble average, or set a loose tolerance and say so."
        ),
        "cost": "low",
    },
    "trivial_gauge": {
        "title": "Trivial-gauge limit",
        "what": (
            "Repeat the new step on a unit gauge field (all links = identity), where the answer "
            "is analytic: plaquette / Wilson loop / Polyakov loop = 1, covariant shift = plain "
            "shift, Wilson line = identity."
        ),
        "implement": (
            "Build a unit gauge field of the same lattice, rerun only the new step on it, and "
            "compare with the analytic value. Do not rerun expensive inversions for this check."
        ),
        "cost": "medium",
    },
}

CHECKS_FILE_SCHEMA = {
    "checks": [
        {
            "id": "<check id from the plan, e.g. c1>",
            "type": "<check type>",
            "passed": "<true|false>",
            "value": "<observed metric, number or short list>",
            "tolerance": "<number or null>",
            "message": "<one line: what was compared>",
        }
    ]
}

# Column layout and common setup of each benchmark category.
REFERENCE_CATEGORY_META: dict[str, dict[str, str]] = {
    "2pt_local": {"columns": "t re im", "setup": "point source [0,0,0,0], zero momentum, stout (1, 0.125, 4) for inversions"},
    "2pt_nonlocal": {"columns": "z t re im", "setup": "point source [0,0,0,0], zero momentum, stout (1, 0.125, 4) for inversions, covDev shift on original links"},
    "3pt_meson": {"columns": "t re im", "setup": "point source [0,0,0,0], zero momentum, sequential source, stout (1, 0.125, 4) for inversions"},
    "3pt_baryon": {"columns": "t re im", "setup": "point source [0,0,0,0], zero momentum, sequential source, stout (1, 0.125, 4) for inversions"},
    "wilson_loop": {"columns": "R T w_xt w_yt w_zt w_avg (one '#' header line)", "setup": "pure gauge, original links"},
}


# --------------------------------------------------------------------------- plan parsing


def load_plan(plan_yaml: str) -> dict[str, Any] | None:
    try:
        data = yaml.safe_load(plan_yaml or "")
    except yaml.YAMLError:
        return None
    return data if isinstance(data, dict) else None


def is_freeform(plan_yaml: str) -> bool:
    plan = load_plan(plan_yaml)
    if plan is None:
        return "task_mode: freeform" in (plan_yaml or "")
    task = plan.get("task")
    mode = str(task.get("task_mode", "")).strip().lower() if isinstance(task, dict) else ""
    return mode == "freeform"


def get_freeform_plan(plan_yaml: str) -> dict[str, Any] | None:
    plan = load_plan(plan_yaml)
    if plan is None:
        return None
    ff = plan.get("freeform_plan")
    return ff if isinstance(ff, dict) else None


def declared_checks(plan_yaml: str) -> list[dict[str, Any]]:
    ff = get_freeform_plan(plan_yaml) or {}
    checks = ff.get("checks")
    return [c for c in checks if isinstance(c, dict)] if isinstance(checks, list) else []


def declared_probes(plan_yaml: str) -> list[dict[str, Any]]:
    ff = get_freeform_plan(plan_yaml) or {}
    probes = ff.get("probes")
    return [p for p in probes if isinstance(p, dict)] if isinstance(probes, list) else []


def new_steps(plan_yaml: str) -> list[dict[str, Any]]:
    ff = get_freeform_plan(plan_yaml) or {}
    steps = ff.get("steps")
    if not isinstance(steps, list):
        return []
    return [s for s in steps if isinstance(s, dict) and str(s.get("status", "")).strip() == "new"]


def validate_freeform_plan(plan_yaml: str) -> dict[str, list[str]]:
    """Return {'errors': [...], 'warnings': [...]} for a freeform plan."""
    errors: list[str] = []
    warnings: list[str] = []

    plan = load_plan(plan_yaml)
    if plan is None:
        return {"errors": ["plan_yaml is not valid YAML mapping"], "warnings": []}

    ff = plan.get("freeform_plan")
    if not isinstance(ff, dict):
        return {
            "errors": ["task_mode is freeform but `freeform_plan` is missing or is not a mapping with the required fields"],
            "warnings": [],
        }

    if not str(ff.get("goal", "")).strip():
        errors.append("freeform_plan.goal is missing")

    steps = ff.get("steps")
    step_ids: set[str] = set()
    if not isinstance(steps, list) or not steps:
        errors.append("freeform_plan.steps must be a non-empty list")
        steps = []
    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            errors.append(f"freeform_plan.steps[{i}] must be a mapping")
            continue
        sid = str(step.get("id", "")).strip()
        if not sid:
            errors.append(f"freeform_plan.steps[{i}] has no id")
        elif sid in step_ids:
            errors.append(f"duplicate step id: {sid}")
        step_ids.add(sid)
        if not str(step.get("action", "")).strip():
            errors.append(f"step {sid or i} has no action")
        status = str(step.get("status", "")).strip()
        if status not in STEP_STATUSES:
            errors.append(f"step {sid or i} status must be one of {list(STEP_STATUSES)}, got {status!r}")

    output = ff.get("output")
    if not isinstance(output, dict):
        errors.append("freeform_plan.output must be a mapping with file_pattern and columns")
    else:
        pattern = str(output.get("file_pattern", "")).strip()
        if not pattern:
            errors.append("freeform_plan.output.file_pattern is missing")
        elif "{cfg}" not in pattern:
            errors.append("freeform_plan.output.file_pattern must contain the literal {cfg}")
        if not str(output.get("columns", "")).strip():
            errors.append("freeform_plan.output.columns is missing")

    checks = ff.get("checks")
    if not isinstance(checks, list) or not checks:
        errors.append("freeform_plan.checks must be a non-empty list (sanity is always required)")
        checks = []
    if len(checks) > MAX_CHECKS:
        errors.append(f"at most {MAX_CHECKS} checks are allowed, got {len(checks)}")
    check_ids: set[str] = set()
    covered: set[str] = set()
    types_seen: set[str] = set()
    for i, check in enumerate(checks):
        if not isinstance(check, dict):
            errors.append(f"freeform_plan.checks[{i}] must be a mapping")
            continue
        cid = str(check.get("id", "")).strip()
        if not cid:
            errors.append(f"freeform_plan.checks[{i}] has no id")
        elif cid in check_ids:
            errors.append(f"duplicate check id: {cid}")
        check_ids.add(cid)
        ctype = str(check.get("type", "")).strip()
        types_seen.add(ctype)
        if ctype not in CHECK_MENU:
            errors.append(f"check {cid or i} type {ctype!r} is not in the menu {list(CHECK_MENU)}")
        if not str(check.get("detail", "")).strip():
            errors.append(f"check {cid or i} has no detail")
        cov = check.get("covers")
        if isinstance(cov, list):
            for sid in cov:
                sid = str(sid).strip()
                if sid and sid not in step_ids:
                    errors.append(f"check {cid or i} covers unknown step {sid}")
                covered.add(sid)
        if ctype in ("reduce_to_known", "symmetry", "trivial_gauge"):
            tol = check.get("tolerance")
            if not isinstance(tol, (int, float)) or isinstance(tol, bool) or tol <= 0:
                errors.append(f"check {cid or i} ({ctype}) needs a positive numeric tolerance")
        if ctype == "reduce_to_known":
            ref = str(check.get("reference", "")).strip()
            if not ref:
                errors.append(f"check {cid or i} (reduce_to_known) needs `reference`")
            elif not ref.startswith(IN_RUN_PREFIX):
                if resolve_reference(ref) is None:
                    errors.append(
                        f"check {cid or i} reference {ref!r} is not a file in the reference catalog; "
                        f"use a catalog path or {IN_RUN_PREFIX}<description>"
                    )
    if checks and "sanity" not in types_seen:
        errors.append("checks must include one `sanity` check")

    for step in steps:
        if isinstance(step, dict) and str(step.get("status", "")).strip() == "new":
            sid = str(step.get("id", "")).strip()
            if sid and sid not in covered:
                warnings.append(f"new step {sid} is not covered by any check beyond what sanity catches")

    probes = ff.get("probes", [])
    if probes is None:
        probes = []
    if not isinstance(probes, list):
        errors.append("freeform_plan.probes must be a list (may be empty)")
        probes = []
    if len(probes) > MAX_PROBES:
        errors.append(f"at most {MAX_PROBES} probes are allowed, got {len(probes)}")
    for i, probe in enumerate(probes):
        if not isinstance(probe, dict) or not str(probe.get("question", "")).strip():
            errors.append(f"freeform_plan.probes[{i}] needs a question")
        elif not str(probe.get("method", "")).strip():
            errors.append(f"freeform_plan.probes[{i}] needs a method")

    if not isinstance(ff.get("assumptions", []), list):
        errors.append("freeform_plan.assumptions must be a list")

    return {"errors": errors, "warnings": warnings}


# --------------------------------------------------------------------------- reference catalog


def _task_text_for(category_dir: Path, data_file: Path) -> str:
    task_dir = category_dir / "task"
    match = re.match(r"task_(\d+)_", data_file.name)
    if match:
        candidate = task_dir / f"task_{int(match.group(1))}.txt"
    else:
        candidate = task_dir / "task_1.txt"
    if candidate.exists():
        return candidate.read_text(encoding="utf-8").strip()
    return ""


def build_reference_catalog(root: Path = BENCHMARK_ROOT) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if not root.exists():
        return entries
    for category_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        data_dir = category_dir / "standard" / "benchmark_data"
        if not data_dir.is_dir():
            continue
        meta = REFERENCE_CATEGORY_META.get(category_dir.name, {})
        for data_file in sorted(data_dir.glob("*.txt")):
            task_text = _task_text_for(category_dir, data_file)
            entries.append(
                {
                    "category": category_dir.name,
                    "path": data_file.as_posix(),
                    "columns": meta.get("columns", ""),
                    "setup": meta.get("setup", ""),
                    "task_text": task_text,
                    "summary": task_text.splitlines()[0] if task_text else data_file.stem,
                }
            )
    return entries


def resolve_reference(ref: str, root: Path = BENCHMARK_ROOT) -> dict[str, Any] | None:
    ref = str(ref).strip()
    if not ref:
        return None
    for entry in build_reference_catalog(root):
        if entry["path"] == ref or Path(entry["path"]).name == Path(ref).name:
            return entry
    return None


def render_reference_catalog(root: Path = BENCHMARK_ROOT) -> str:
    entries = build_reference_catalog(root)
    if not entries:
        return "(no reference data available)"
    lines = [
        f"All reference data were computed on ensemble {REFERENCE_ENSEMBLE}, cfg {REFERENCE_CFG}. "
        "They can only be used when the single-cfg verification run uses the same ensemble and cfg. "
        "Write `reference:` as <directory>/<file name>. The executor receives the full task text "
        "of the chosen file, so pick by file name here.",
    ]
    by_category: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        by_category.setdefault(entry["category"], []).append(entry)
    for category, items in by_category.items():
        first = items[0]
        directory = Path(first["path"]).parent.as_posix()
        lines.append(f"\n[{category}] {directory}/")
        lines.append(f"  columns: {first['columns']}; setup: {first['setup']}")
        lines.append("  files: " + ", ".join(Path(e["path"]).name for e in items))
    return "\n".join(lines)


# --------------------------------------------------------------------------- prompt blocks


def render_check_menu() -> str:
    lines = []
    for ctype, info in CHECK_MENU.items():
        lines.append(f"- `{ctype}` ({info['title']}, cost: {info['cost']}): {info['what']}")
    return "\n".join(lines)


def render_planner_guide(ensemble_preset: str = "", cfg: str = "") -> str:
    mismatch = ""
    if ensemble_preset and (ensemble_preset != REFERENCE_ENSEMBLE or (cfg and cfg != REFERENCE_CFG)):
        mismatch = (
            f"\nNOTE: the configured verification run uses ensemble {ensemble_preset}, cfg {cfg}; "
            "reference files are NOT comparable. Use `in_run:` references only.\n"
        )
    return (
        "## Freeform contract (only when task_mode: freeform)\n\n"
        "Fill `freeform_plan` with the structured fields shown in the template:\n"
        "- `steps`: ordered computation steps. Mark a step `known` only if the loaded skills or "
        "reference code already show how to do it in PyQUDA; otherwise mark it `new` and list "
        "its `open_questions`.\n"
        "- `output`: `file_pattern` (must contain the literal {cfg}) and `columns`.\n"
        f"- `checks`: 1 to {MAX_CHECKS} checks chosen ONLY from the menu below. One `sanity` check "
        "is always required. Every `new` step should be covered (`covers: [step ids]`) by at least "
        "one check other than sanity when the menu allows it. Do not invent other check types.\n"
        f"- `probes`: 0 to {MAX_PROBES} short questions to settle BEFORE the production code is "
        f"written, answered by one small probe job (single cfg, at most {PROBE_TIME_LIMIT}). Use them "
        "for API facts (signatures, return shapes, direction conventions), not for physics results. "
        "Leave empty when nothing is uncertain.\n"
        "- `assumptions`: every non-obvious choice you made.\n\n"
        "### Verification menu\n"
        f"{render_check_menu()}\n\n"
        "### Reference data catalog (for `reduce_to_known` with a file reference)\n"
        f"{mismatch}"
        f"{render_reference_catalog()}\n"
    )


def render_executor_block(
    plan_yaml: str,
    *,
    probe_results: dict[str, Any] | None = None,
    stage: str = "generate",
) -> str:
    """Extra instructions appended to executor messages for freeform tasks."""
    checks = declared_checks(plan_yaml)
    ff = get_freeform_plan(plan_yaml) or {}
    output = ff.get("output") if isinstance(ff.get("output"), dict) else {}

    lines = [
        "## Freeform task contract",
        "",
        "This is a freeform task. In addition to the universal skeleton, the main program MUST "
        "implement the verification checks declared in `freeform_plan.checks`, exactly as declared.",
        "",
        "### Checks file",
        "- After the result is saved, rank 0 writes `checks_cfg_{cfg}.json` in the working directory "
        "(the executor directory; use the bare filename, with the runtime cfg number substituted).",
        f"- Schema: {json.dumps(CHECKS_FILE_SCHEMA, ensure_ascii=False)}",
        "- One entry per declared check, using the declared `id` and `type`. `passed` must be a JSON boolean.",
        "- Checks only RECORD results. Never `assert`, `raise` or exit on a failed check; the "
        "framework reads the file and decides.",
        "- Never loosen a declared tolerance, change a reference, or drop a check to make it pass.",
        "- Use only data already computed (plus the cheap extra work the check type allows); do not "
        "add inversions for a check.",
        "",
        "### Declared checks",
    ]
    for check in checks:
        ctype = str(check.get("type", ""))
        info = CHECK_MENU.get(ctype, {})
        lines.append(
            f"- {check.get('id')} [{ctype}] covers={check.get('covers', [])} "
            f"tolerance={check.get('tolerance')} :: {check.get('detail', '')}"
        )
        if info:
            lines.append(f"  how: {info['implement']}")
        ref = str(check.get("reference", "")).strip()
        if ref and not ref.startswith(IN_RUN_PREFIX):
            entry = resolve_reference(ref)
            if entry is not None:
                abs_path = Path(entry["path"]).resolve()
                lines.append(f"  reference file (absolute path, read with np.loadtxt): {abs_path}")
                lines.append(f"  reference columns: {entry['columns']}")
                lines.append("  reference task text:")
                lines.extend(f"    | {line}" for line in entry["task_text"].splitlines())
        elif ref:
            lines.append(f"  reference: {ref}")

    if output:
        lines.extend(
            [
                "",
                "### Declared output",
                f"- file_pattern: {output.get('file_pattern')} (substitute the runtime cfg number for {{cfg}})",
                f"- columns: {output.get('columns')}",
            ]
        )
        if output.get("shape"):
            lines.append(f"- shape: {output.get('shape')}")

    news = new_steps(plan_yaml)
    if news:
        lines.extend(["", "### New steps (no precedent in the skills; implement carefully and comment them)"])
        for step in news:
            lines.append(f"- {step.get('id')}: {step.get('action')}")
            for q in step.get("open_questions") or []:
                lines.append(f"  open question: {q}")

    lines.extend(["", "### Probe results"])
    if probe_results is None:
        if declared_probes(plan_yaml):
            lines.append("(probes were declared but not run) Treat the open questions as unresolved: "
                         "choose the most conservative answer and state it in `notes`.")
        else:
            lines.append("(no probes declared)")
    elif probe_results.get("skipped"):
        lines.append(f"(probes skipped: {probe_results.get('reason', '')}) Treat the open questions as "
                     "unresolved: choose the most conservative answer and state it in `notes`.")
    else:
        lines.append(f"job_state={probe_results.get('job_state')} exit_code={probe_results.get('exit_code')}")
        lines.append("Probe stdout (tail):")
        lines.append(str(probe_results.get("stdout_excerpt") or "(empty)"))
        if probe_results.get("stderr_excerpt"):
            lines.append("Probe stderr (tail):")
            lines.append(str(probe_results.get("stderr_excerpt")))
        lines.append("Base API decisions on these observed facts rather than on assumptions.")

    if stage == "critique":
        lines.extend(
            [
                "",
                "### Freeform review items (add to errors when violated)",
                "- every step in `freeform_plan.steps` is implemented, in order;",
                "- every declared check is implemented with the declared id/type/tolerance/reference and "
                "the checks file is written by rank 0 with the bare filename `checks_cfg_<cfg>.json`;",
                "- checks never assert/raise/exit, and no tolerance was loosened;",
                "- the saved data file follows `output.file_pattern` and `output.columns`;",
                "Add to warnings (for the human reviewer): one line per `new` step naming the code lines "
                "that implement it, and any open question that the probe results did not settle.",
            ]
        )
    if stage == "rewrite":
        lines.extend(
            [
                "",
                "If the feedback reports failed checks: fix the computation, not the check. Only if you are "
                "sure the check itself is wrong, keep it unchanged and explain why in `notes`.",
            ]
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- checks evaluation


def checks_filename(cfg: str) -> str:
    return f"checks_cfg_{cfg}.json"


def evaluate_checks_file(path: Path, plan_yaml: str) -> dict[str, Any]:
    """Compare the checks file written by main.py with the checks the plan declared."""
    declared = declared_checks(plan_yaml)
    report: dict[str, Any] = {
        "path": str(path),
        "declared": [str(c.get("id", "")) for c in declared],
        "results": [],
        "failed": [],
        "missing": [],
        "ok": False,
    }
    if not path.exists():
        report["error"] = f"checks file not found: {path.name}"
        return report
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        report["error"] = f"checks file unreadable: {e}"
        return report
    entries = data.get("checks") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        report["error"] = "checks file has no `checks` list"
        return report

    by_id = {str(e.get("id", "")): e for e in entries if isinstance(e, dict)}
    report["results"] = list(by_id.values())
    for check in declared:
        cid = str(check.get("id", ""))
        entry = by_id.get(cid)
        if entry is None:
            report["missing"].append(cid)
        elif entry.get("passed") is not True:
            report["failed"].append(entry)
    report["ok"] = not report["missing"] and not report["failed"]
    return report


def format_checks_report(report: dict[str, Any]) -> str:
    lines = []
    if report.get("error"):
        lines.append(f"Checks error: {report['error']}")
    for entry in report.get("results", []):
        status = "PASS" if entry.get("passed") is True else "FAIL"
        lines.append(
            f"[{status}] {entry.get('id')} ({entry.get('type')}): value={entry.get('value')} "
            f"tolerance={entry.get('tolerance')} :: {entry.get('message', '')}"
        )
    for cid in report.get("missing", []):
        lines.append(f"[MISSING] {cid}: declared in the plan but absent from the checks file")
    return "\n".join(lines) if lines else "(no checks reported)"
