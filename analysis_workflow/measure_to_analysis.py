"""After an LQCDMaster production job: wait for it, then analyse what it wrote.

Run this on the login node (it has internet for the LLM calls), inside tmux or
with nohup. LQCDMaster itself submits executor_vN/submit.sh for a single
configuration; for production you uncomment the batch loop in submit.sh and
sbatch it yourself, then pass that job id:

    python -m analysis_workflow.measure_to_analysis --lqcd-run runs/<lqcd_run> \
        --job-id 123456 --question "What is E(p) of the pion at each measured momentum?"

Steps:
1. job id: --job-id, else the job LQCDMaster recorded in
   <lqcd_run>/executor_vN/submit_result.json (the single-configuration run);
2. wait until Slurm reports the job finished (sacct, every --poll seconds);
3. main.py writes its data next to itself, one file per configuration, named
   <observable>_cfg<n>.txt or <observable>_cfg_<n>.txt. Files are grouped by
   <observable>; each group is converted to the analysis input and analysed
   (the analysis ends with assessment.json). Hadron name, type and momentum
   come from physics.hadrons in <lqcd_run>/planner/plan.yaml;
4. write <lqcd_run>/analysis/summary.json: one line per observable.

Only local two-point functions ("t Re Im", 3 columns) can be analysed so far.
Other observables (nonlocal "z t Re Im", 3pt, ...), and observables with fewer
than 2 configurations, are listed in summary.json as skipped, with the reason.

Configurations that failed in the production job are simply missing; the
analysis uses the ones that exist.
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from analysis_workflow.aw_utils.lqcdmaster_input import (
    BARYONS, MESONS, convert, group_files, guess_channel_type, write_config,
)

REPO = Path(__file__).resolve().parents[1]
FINISHED_STATES = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
                   "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE"}


def latest_version_dir(lqcd_run):
    """The newest executor_vN directory of an LQCDMaster run."""
    versions = [p for p in Path(lqcd_run).glob("executor_v*") if p.name[len("executor_v"):].isdigit()]
    if not versions:
        raise ValueError(f"No executor_vN directory in {lqcd_run}")
    return max(versions, key=lambda p: int(p.name[len("executor_v"):]))


def recorded_job_id(version_dir):
    """Job id of the submit.sh run that LQCDMaster itself submitted."""
    record = version_dir / "submit_result.json"
    if not record.is_file():
        raise ValueError(f"{record} not found: was submit.sh submitted? Pass --job-id or --no-wait.")
    job_id = json.loads(record.read_text(encoding="utf-8")).get("job_id")
    if not job_id:
        raise ValueError(f"{record} has no job_id: pass --job-id or --no-wait.")
    return str(job_id)


def job_state(job_id):
    """Slurm state of the job, e.g. RUNNING or COMPLETED ('' if sacct shows nothing yet)."""
    out = subprocess.run(["sacct", "-j", job_id, "--format=JobIDRaw,State", "-P", "-n"],
                         capture_output=True, text=True, check=False).stdout
    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) >= 2 and parts[0] == job_id:
            return parts[1].split()[0]          # "CANCELLED by 123" -> "CANCELLED"
    return ""


def wait_for_job(job_id, poll_seconds):
    """Block until the job reaches a finished state; return that state."""
    while True:
        state = job_state(job_id)
        print(f"[wait] {time.strftime('%Y-%m-%d %H:%M:%S')} job {job_id}: {state or 'not visible yet'}", flush=True)
        if state in FINISHED_STATES:
            return state
        time.sleep(poll_seconds)


def plan_physics(lqcd_run):
    """Observable declarations and hadrons of the approved measurement plan."""
    plan_path = Path(lqcd_run) / "planner" / "plan.yaml"
    if not plan_path.is_file():
        return {}
    try:
        plan = yaml.safe_load(plan_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return {}
    physics = plan.get("physics") if isinstance(plan, dict) else None
    return physics if isinstance(physics, dict) else {}


def name_in(key, observable):
    """True if key appears in the observable name as whole '_'-separated words."""
    key = str(key or "").strip().lower()
    return bool(key) and f"_{key}_" in f"_{observable.lower()}_"


def match_hadron(observable, hadrons):
    """The plan hadron this observable belongs to, or None.

    One hadron in the plan: it is that one. Several: the hadron whose id or
    name appears in the file name (longest match wins).
    """
    if len(hadrons) == 1:
        return hadrons[0]
    best, best_len = None, 0
    for hadron in hadrons:
        for key in (hadron.get("id"), hadron.get("name")):
            if name_in(key, observable) and len(str(key)) > best_len:
                best, best_len = hadron, len(str(key))
    return best


def hadron_from_name(observable):
    """A known hadron name contained in the observable name, e.g. 'pion' in 'task_01_pion'."""
    known = sorted(MESONS | BARYONS, key=len, reverse=True)
    return next((name for name in known if name_in(name, observable)), None)


def is_local_two_point(observable, declarations, hadrons):
    """Require a matching meson/baryon 2pt declaration before inspecting columns."""
    if not isinstance(declarations, list):
        return False
    name = observable.lower()
    matches = [d for d in declarations if isinstance(d, dict)
               and name in (str(d.get("id", "")).lower(), str(d.get("name", "")).lower())]
    if not matches and len(declarations) == 1:
        # Older runs name their only output <hadron>_2pt or task_<n>_<hadron>.
        short_name = re.sub(r"^task_\d+_", "", name)
        if short_name.endswith("_2pt"):
            short_name = short_name[:-4]
        if any(short_name == str(h.get(k) or "").lower() for h in hadrons for k in ("name", "id")):
            matches = declarations
    if len(matches) != 1 or not isinstance(matches[0], dict):
        return False
    declared = matches[0]
    labels = " ".join(str(x) for x in (name, declared.get("id"), declared.get("name"))).lower()
    return (str(declared.get("type") or "").lower() in ("meson_2pt", "baryon_2pt")
            and not re.search(r"3pt|three[-_ ]?point|non[-_ ]?local", labels))


def count_columns(path):
    return np.loadtxt(path, ndmin=2).shape[1]


def analyse_observable(src_dir, observable, files, out_dir, question, physics, channel=None):
    """Convert one observable and run the analysis on it. Returns one summary line."""
    hadrons = physics.get("hadrons") or []
    hadrons = [h for h in hadrons if isinstance(h, dict)] if isinstance(hadrons, list) else []
    planned = match_hadron(observable, hadrons)
    hadron = (planned or {}).get("name") or hadron_from_name(observable) or observable
    momentum = (planned or {}).get("momentum") or [0, 0, 0]
    planned_type = str((planned or {}).get("type", "")).lower()
    channel = channel or (planned_type if planned_type in ("meson", "baryon") else guess_channel_type(hadron))
    line = {"observable": observable, "hadron": hadron, "momentum": momentum,
            "n_files": len(files), "run_dir": str(out_dir / "run")}

    if not is_local_two_point(observable, physics.get("observables"), hadrons):
        line["status"] = "skipped: approved plan does not identify this output as a local meson or baryon 2pt"
        return line
    if len(files) < 2:
        line["status"] = (f"skipped: only {len(files)} configuration; enable the batch loop "
                          f"in submit.sh to produce more")
        return line
    try:
        n_columns = count_columns(files[0][1])
    except ValueError as error:
        line["status"] = f"skipped: {files[0][1].name} is not a numeric table ({error})"
        return line
    if n_columns != 3:
        line["status"] = (f"skipped: {n_columns} columns; only local 2pt files "
                          f"('t Re Im', 3 columns) can be analysed so far")
        return line
    if channel is None:
        line["status"] = f"skipped: channel of hadron {hadron!r} unknown; pass --channel"
        return line

    (out_dir / "input").mkdir(parents=True, exist_ok=True)
    try:
        info = convert(src_dir, observable, out_dir / "input" / "data.h5")
    except ValueError as error:
        line["status"] = f"skipped: {error}"
        return line
    line["n_cfg"] = info["shape"][0]
    prompt = (f"Extract the ground-state energy from per-configuration {hadron} two-point "
              f"correlators at lattice momentum n = {momentum}.")
    write_config(out_dir / "input" / "analysis_config.yaml", observable, channel, prompt, question)

    command = [sys.executable, "-u", "analysis_workflow/run.py",   # -u: console.log live
               "--data", str(out_dir / "input" / "data.h5"),
               "--analysis-config", str(out_dir / "input" / "analysis_config.yaml"),
               "--run-dir", str(out_dir / "run"), "--non-interactive"]
    with open(out_dir / "console.log", "w") as log:
        subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=False)

    assessment_path = out_dir / "run" / "assessment.json"
    if assessment_path.is_file():
        assessment = json.loads(assessment_path.read_text(encoding="utf-8"))
        line.update(status=assessment["status"], result=assessment["result"], trust=assessment["trust"])
    else:
        line["status"] = "no assessment.json; see console.log"
    return line


def main():
    parser = argparse.ArgumentParser(description="Wait for an LQCDMaster production job, then analyse its output")
    parser.add_argument("--lqcd-run", required=True, help="LQCDMaster run directory (contains executor_vN/)")
    parser.add_argument("--question", default=None, help="Research question, read by each assessment")
    parser.add_argument("--channel", choices=["meson", "baryon"], default=None,
                        help="Override the channel taken from plan.yaml or guessed from the hadron name")
    parser.add_argument("--job-id", default=None,
                        help="Production job id: the batch submit.sh you submitted yourself "
                             "(default: the single-cfg job in submit_result.json)")
    parser.add_argument("--no-wait", action="store_true", help="Data already complete: analyse now")
    parser.add_argument("--poll", type=int, default=300, help="Seconds between Slurm checks (default 300)")
    args = parser.parse_args()

    lqcd_run = Path(args.lqcd_run).resolve()
    version_dir = latest_version_dir(lqcd_run)
    summary = {"lqcd_run": str(lqcd_run), "version_dir": str(version_dir), "question": args.question}

    if not args.no_wait:
        job_id = args.job_id
        if not job_id:
            job_id = recorded_job_id(version_dir)
            print(f"[wait] no --job-id: using job {job_id} from submit_result.json, the single-configuration "
                  f"run LQCDMaster submitted. If you resubmitted submit.sh with the batch loop, pass --job-id.",
                  flush=True)
        summary["job_id"] = job_id
        summary["job_state"] = wait_for_job(job_id, args.poll)

    physics = plan_physics(lqcd_run)
    summary["observables"] = []
    for observable, files in group_files(version_dir).items():
        print(f"[analyse] {observable} ({len(files)} files)", flush=True)
        line = analyse_observable(version_dir, observable, files, lqcd_run / "analysis" / observable,
                                  args.question, physics, args.channel)
        print(f"[analyse] {observable}: {line.get('status')} trust={line.get('trust')}", flush=True)
        summary["observables"].append(line)

    if not summary["observables"]:
        print(f"[analyse] no <observable>_cfg<n>.txt files in {version_dir}")
    out = lqcd_run / "analysis" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
