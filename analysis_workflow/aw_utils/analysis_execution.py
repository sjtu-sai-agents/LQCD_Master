from __future__ import annotations

"""Controlled subprocess execution of `analyze.py`.

Similar in spirit to `utils.tool_client.BuiltinToolClient.execute`, but it:
- writes stdout/stderr to persistent log files in the output directory,
- captures and returns exit code,
- enforces a hard timeout,
- never performs destructive filesystem operations beyond running the script.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

# Correlator data suffixes accepted as input files. Anything else is ignored.
SUPPORTED_SUFFIXES = {".npy", ".npz", ".h5", ".hdf5", ".csv", ".txt", ".dat"}

# Filenames that are NOT correlator data, even when they carry a supported
# suffix (e.g. `test_feedback.txt` is a workflow artifact, not a data file).
SIDECAR_NAMES = {
    "test_feedback.txt",
    "feedback.txt",
    "manifest.json",
    "analysis_settings.yaml",
}


def _is_sidecar_name(name: str) -> bool:
    """True if a filename is a workflow artifact, not a correlator data file."""
    return name in SIDECAR_NAMES


def run_analysis_script(
    *,
    script_path: Path,
    output_dir: Path,
    timeout_seconds: int = 1800,
    python: str | None = None,
    data_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run `analyze.py` with cwd=output_dir and persist logs.

    Deterministic facts are injected via environment variables so the generated
    script consumes them directly instead of re-discovering paths or creating
    directories on its own (the source of 0-file regex bugs and missing-dir
    crashes):

    - ``OUTPUT_DIR``: absolute output directory (already created, including
      ``figures/``).
    - ``INPUT_FILES``: a JSON array (serialized with ``json.dumps``) of
      deterministically sorted absolute data-file paths the script must read
      (no glob/regex). The generated ``analyze.py`` MUST parse it with
      ``json.loads(os.environ["INPUT_FILES"])`` — never ``splitlines()``.
    """
    script_path = Path(script_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Run analyze.py with the *current* interpreter (sys.executable) rather than
    # a hardcoded "python3". On clusters the bare `python3` on PATH often points
    # at a system Python without numpy/matplotlib, while `run.py` itself was
    # launched from the venv/conda env that has them. Reusing sys.executable
    # guarantees the subprocess sees the exact same environment as the workflow.
    if python is None:
        python = sys.executable

    # Create the figures subdirectory up front so the script never has to.
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    stdout_log = output_dir / "stdout.log"
    stderr_log = output_dir / "stderr.log"

    run_cwd = output_dir

    result: dict[str, Any] = {
        "ok": False,
        "script_path": str(script_path.resolve()),
        "output_dir": str(output_dir.resolve()),
        "stdout_log": str(stdout_log),
        "stderr_log": str(stderr_log),
        "returncode": None,
        "timeout": False,
        "duration_seconds": None,
    }

    # Inject deterministic input/output facts into the subprocess environment.
    env = os.environ.copy()
    env["OUTPUT_DIR"] = str(output_dir.resolve())
    env["FIGURES_DIR"] = str(figures_dir.resolve())
    data_manifest = data_manifest or {}
    env["INPUT_FILES"] = "[]"
    env["INPUT_MANIFEST"] = "{}"
    if data_manifest:
        # Only data files (not stray .txt sidecars like test_feedback.txt) are
        # injected as inputs. Data files carry the correlator suffix.
        files = data_manifest.get("files") or []
        files = [
            str(f) for f in files
            if Path(f).suffix.lower() in SUPPORTED_SUFFIXES
            and not _is_sidecar_name(Path(f).name)
        ]
        # INPUT_FILES is a JSON array, matching analyze.py's
        # `load_json_environment("INPUT_FILES", [])` contract (json.loads).
        env["INPUT_FILES"] = json.dumps(files)
        # INPUT_MANIFEST carries the producer-written manifest.json content
        # (column semantics, cfg_list, data_format, etc.) as a JSON object.
        manifest = data_manifest.get("manifest") or {}
        if isinstance(manifest, dict):
            env["INPUT_MANIFEST"] = json.dumps(manifest)

    import time

    start = time.time()
    try:
        with stdout_log.open("w", encoding="utf-8") as out_f, stderr_log.open("w", encoding="utf-8") as err_f:
            proc = subprocess.run(
                [python, str(script_path.resolve())],
                cwd=str(run_cwd),
                capture_output=False,
                text=True,
                stdout=out_f,
                stderr=err_f,
                timeout=timeout_seconds,
                env=env,
            )
        result["returncode"] = proc.returncode
        result["ok"] = proc.returncode == 0
    except subprocess.TimeoutExpired:
        result["timeout"] = True
        result["ok"] = False
        result["error"] = f"timeout_after_{timeout_seconds}s"
    except FileNotFoundError as exc:
        result["error"] = f"python_not_found: {exc}"
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["duration_seconds"] = round(time.time() - start, 3)

    return result
