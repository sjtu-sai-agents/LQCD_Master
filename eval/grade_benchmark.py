"""Scientifically rigorous 70-task LQCD benchmark grader & emulator reference generator.

Executes unmodified official benchmark scripts and candidate scripts side-by-side
on the deterministic 4-rank PyQUDA+CuPy CPU emulator (eval/mock_pyquda/) with:
- All-row absolute + relative verification (zero low-signal masking loopholes)
- Full time-domain enforcement (72 rows for 3pt by default; separate window diagnostics)
- Strict schema validation (exact integer indices, uniqueness, no comments on headerless
  tasks, full plane-column verification on Wilson tables, zero ambiguous deliverables)
- Strict rank-0-only file ownership via per-rank execution directories
- Staged read-only mock runtime, sanitized child environment, read-only shared solve
  cache lookup, process-group timeout kills, and bounded rank logs
- Cfg-aware task catalog and atomic provenance-manifested reference publishing
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = REPO_ROOT / "eval"
MOCK_PYQUDA_DIR = EVAL_DIR / "mock_pyquda"
DEFAULT_REF_DIR = EVAL_DIR / "mock_references"
DEFAULT_CACHE_DIR = Path(tempfile.gettempdir()) / "lqcd_mock_pyquda_cache_v4"
DEFAULT_SPATIAL_SHAPE = "6,6,6"
DEFAULT_MASS_SHIFT: float = 0.35  # Explicit C24P29 bare-negative-mass benchmark mode shift
MAX_RANK_LOG_BYTES = 262_144  # 256 KiB streaming cap per rank stdout/stderr

# Explicit documentation of macOS same-user confinement boundary (Round 2 P0 #1)
CANDIDATE_ISOLATION_MODEL = "same_user_private_home_cow_ro_cache_and_ro_runtime"
CANDIDATE_ISOLATION_NOTE = (
    "Candidate Python runs under the same OS user with private HOME/TMPDIR, a staged 0555/0444 "
    "mock runtime, and an APFS CoW read-only solve-cache snapshot; kernel-enforced cross-repo "
    "read denial against an adversarial same-user script requires a separate OS account, container, or VM."
)

CATEGORIES: Tuple[str, ...] = (
    "2pt_local",
    "2pt_nonlocal",
    "wilson_loop",
    "3pt_meson",
    "3pt_baryon",
)

# ---------------------------------------------------------------------------
# Complete 70-Task Catalog (Cfg-Aware)
# ---------------------------------------------------------------------------

_2PT_LOCAL_LABELS: Dict[int, str] = {
    1: "pion",
    2: "kaon",
    3: "eta_s",
    4: "eta_c",
    5: "rho",
    6: "D",
    7: "D_s",
    8: "Jpsi",
    9: "proton",
    10: "Lambda",
    11: "Xi_minus",
    12: "Sigma_plus",
    13: "Sigma_minus",
    14: "Lambda_c",
    15: "Xi_c_plus",
    16: "Xi_c_zero",
    17: "Omega_c_zero",
    18: "Sigma_c_plus",
    19: "Xi_cc",
    20: "Omega_cc",
}

_2PT_NONLOCAL_LABELS: Dict[int, str] = {
    1: "pion",
    2: "kaon",
    3: "eta_s",
    4: "eta_c",
    5: "rho",
    6: "D",
    7: "D_s",
    8: "Jpsi",
    9: "Dstar",
    10: "Dsstar",
}

_WILSON_LOOP_RT: Dict[int, List[Tuple[int, int]]] = {
    1: [(1, 1)],
    2: [(1, 2)],
    3: [(2, 1)],
    4: [(2, 2)],
    5: [(1, 3)],
    6: [(3, 1)],
    7: [(2, 3)],
    8: [(3, 2)],
    9: [(3, 3)],
    10: [(1, 4)],
    11: [(4, 1)],
    12: [(r, t) for r in (1, 2, 3, 4) for t in (1, 2, 3, 4)],
}

_3PT_MESON_LABELS: Dict[int, str] = {
    1: "D0_to_Kminus",
    2: "D0_to_piminus",
    3: "Bminus_to_D0",
    4: "Bminus_to_Kminus",
    5: "Bminus_to_piminus",
    6: "D0_to_Kstarminus",
    7: "Bminus_to_Kstarminus",
    8: "Dsplus_to_phi",
    9: "Dsplus_to_Dsplus_em",
    10: "antiBs0_to_Dsplus",
    11: "Kminus_to_piminus",
    12: "D0_to_etau",
    13: "Bcminus_to_Jpsi",
}

# Note on task 13: benchmark/3pt_baryon/task/task_13.txt specifies bar(s) gamma_x c
# and benchmark/3pt_baryon/standard/benchmark.py:157 uses sink_active="s", while
# benchmark.py:155 names the output file `...c_to_d_vector...`. We label task 13
# accurately as `c_to_s` and map upstream_ref_filename cleanly during ref generation.
_3PT_BARYON_LABELS: Dict[int, str] = {
    1: "proton_to_proton_u_to_u_vector",
    2: "proton_to_proton_u_to_u_axial",
    3: "lambda_to_lambda_s_to_s_vector",
    4: "lambda_to_lambda_s_to_s_axial",
    5: "lambda_to_proton_s_to_u_vector",
    6: "lambdac_to_lambda_c_to_s_vector",
    7: "xic_to_xi_c_to_s_vector",
    8: "lambdab_to_lambdac_b_to_c_vector",
    9: "lambdab_to_lambda_b_to_s_vector",
    10: "lambdab_to_proton_b_to_u_vector",
    11: "xi_to_lambda_s_to_u_vector",
    12: "lambda_to_proton_s_to_u_axial",
    13: "xicc_to_xic_c_to_s_vector",
    14: "lambdab_to_lambdac_b_to_c_axial",
    15: "xi_to_lambda_s_to_u_axial",
}


@dataclass(frozen=True)
class TaskSpec:
    category: str
    task_id: int
    label: str
    prompt_path: Path
    ref_filename: str
    cfg_num: str = "10000"
    extra: Dict[str, Any] = field(default_factory=dict)


def build_task_catalog(cfg_num: str = "10000") -> Dict[Tuple[str, int], TaskSpec]:
    cfg = str(cfg_num)
    catalog: Dict[Tuple[str, int], TaskSpec] = {}
    for tid, lbl in _2PT_LOCAL_LABELS.items():
        catalog[("2pt_local", tid)] = TaskSpec(
            category="2pt_local",
            task_id=tid,
            label=lbl,
            prompt_path=REPO_ROOT / "benchmark" / "2pt_local" / "task" / f"task_{tid}.txt",
            ref_filename=f"task_{tid:02d}_{lbl}_cfg{cfg}.txt",
            cfg_num=cfg,
            extra={
                "Lt": 72,
                "latt_size": [24, 24, 24, 72],
                "source_position": [0, 0, 0, 0],
                "allow_sign_flip": True,
                "allow_header_comments": False,
            },
        )
    for tid, lbl in _2PT_NONLOCAL_LABELS.items():
        catalog[("2pt_nonlocal", tid)] = TaskSpec(
            category="2pt_nonlocal",
            task_id=tid,
            label=lbl,
            prompt_path=REPO_ROOT / "benchmark" / "2pt_nonlocal" / "task" / f"task_{tid}.txt",
            ref_filename=f"task_{tid:02d}_{lbl}_cfg{cfg}.txt",
            cfg_num=cfg,
            extra={
                "Lt": 72,
                "z_max": 10,
                "latt_size": [24, 24, 24, 72],
                "source_position": [0, 0, 0, 0],
                "allow_sign_flip": True,
                "allow_header_comments": False,
            },
        )
    for tid, rt_list in _WILSON_LOOP_RT.items():
        lbl = f"W_R{rt_list[0][0]}_T{rt_list[0][1]}" if len(rt_list) == 1 else "W_grid_1to4"
        catalog[("wilson_loop", tid)] = TaskSpec(
            category="wilson_loop",
            task_id=tid,
            label=lbl,
            prompt_path=REPO_ROOT / "benchmark" / "wilson_loop" / "task" / f"task_{tid}.txt",
            ref_filename=f"wl_C24P29_cfg{cfg}.txt",
            cfg_num=cfg,
            extra={
                "rt_pairs": rt_list,
                "latt_size": [24, 24, 24, 72],
                "source_position": None,
                "allow_sign_flip": False,  # Pure-gauge Wilson loops NEVER permit sign flips!
                "allow_header_comments": False,
            },
        )
    for tid, lbl in _3PT_MESON_LABELS.items():
        catalog[("3pt_meson", tid)] = TaskSpec(
            category="3pt_meson",
            task_id=tid,
            label=lbl,
            prompt_path=REPO_ROOT / "benchmark" / "3pt_meson" / "task" / f"task_{tid}.txt",
            ref_filename=f"task_{tid:02d}_{lbl}_current_Gx_cfg{cfg}.txt",
            cfg_num=cfg,
            extra={
                "t_sink": 8,
                "Lt": 72,
                "current": "Gx",
                "latt_size": [24, 24, 24, 72],
                "source_position": [0, 0, 0, 0],
                "allow_sign_flip": True,
                "allow_header_comments": False,
            },
        )
    for tid, lbl in _3PT_BARYON_LABELS.items():
        upstream_name = (
            f"task_13_xicc_to_xic_c_to_d_vector_cfg{cfg}.txt"
            if tid == 13
            else f"task_{tid:02d}_{lbl}_cfg{cfg}.txt"
        )
        catalog[("3pt_baryon", tid)] = TaskSpec(
            category="3pt_baryon",
            task_id=tid,
            label=lbl,
            prompt_path=REPO_ROOT / "benchmark" / "3pt_baryon" / "task" / f"task_{tid}.txt",
            ref_filename=f"task_{tid:02d}_{lbl}_cfg{cfg}.txt",
            cfg_num=cfg,
            extra={
                "t_sink": 8,
                "Lt": 72,
                "latt_size": [24, 24, 24, 72],
                "source_position": [0, 0, 0, 0],
                "upstream_ref_filename": upstream_name,
                "allow_sign_flip": True,
                "allow_header_comments": False,
            },
        )
    return catalog


TASKS_CATALOG: Dict[Tuple[str, int], TaskSpec] = build_task_catalog("10000")


def get_task_spec(category: str, task_id: int, cfg_num: str = "10000") -> TaskSpec:
    """Return cfg-specific TaskSpec without silently defaulting non-10000 cfgs to 10000."""
    cfg = str(cfg_num)
    if cfg == "10000":
        return TASKS_CATALOG[(category, task_id)]
    return build_task_catalog(cfg)[(category, task_id)]


# ---------------------------------------------------------------------------
# Python Interpreter Discovery & Provenance Fingerprinting
# ---------------------------------------------------------------------------

_NUMPY_SITE_CACHE: Dict[str, Optional[str]] = {}


def _resolve_numpy_site(py_exe: str) -> Optional[str]:
    """Locate the site-packages directory containing numpy for `py_exe` so private HOME + PYTHONNOUSERSITE works."""
    if py_exe in _NUMPY_SITE_CACHE:
        return _NUMPY_SITE_CACHE[py_exe]
    if os.path.realpath(py_exe) == os.path.realpath(sys.executable):
        site_dir = str(Path(np.__file__).resolve().parent.parent)
        _NUMPY_SITE_CACHE[py_exe] = site_dir
        return site_dir
    try:
        res = subprocess.run(
            [py_exe, "-c", "import numpy, os; print(os.path.dirname(os.path.dirname(os.path.abspath(numpy.__file__))))"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        site_dir = res.stdout.strip() if res.returncode == 0 and res.stdout.strip() else None
    except Exception:
        site_dir = None
    _NUMPY_SITE_CACHE[py_exe] = site_dir
    return site_dir


def resolve_numpy_python() -> str:
    """Return a Python executable that has numpy installed."""
    candidates = [sys.executable, "/usr/bin/python3", "/opt/homebrew/bin/python3"]
    for exe in candidates:
        if not exe or not os.path.exists(exe):
            continue
        try:
            res = subprocess.run(
                [exe, "-c", "import numpy"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
            if res.returncode == 0:
                return exe
        except Exception:
            continue
    return sys.executable


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_mock_pyquda_fingerprint() -> str:
    """Deterministic SHA-256 over all source files in eval/mock_pyquda/."""
    h = hashlib.sha256()
    for p in sorted(MOCK_PYQUDA_DIR.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(MOCK_PYQUDA_DIR).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def compute_grader_fingerprint() -> str:
    """Deterministic SHA-256 over eval/grade_benchmark.py and eval/mock_pyquda/."""
    h = hashlib.sha256()
    h.update(Path(__file__).resolve().read_bytes())
    h.update(b"\0")
    h.update(compute_mock_pyquda_fingerprint().encode("utf-8"))
    return h.hexdigest()


def _stage_readonly_mock_runtime(staging_root: Path) -> Path:
    """Copy eval/mock_pyquda/ to a private read-only staging directory so candidate
    subprocesses never point PYTHONPATH directly into the repository checkout."""
    dst = staging_root / "mock_pyquda_ro"
    shutil.copytree(
        MOCK_PYQUDA_DIR,
        dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )
    for root, dirs, files in os.walk(dst, topdown=False):
        for fn in files:
            os.chmod(os.path.join(root, fn), stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        for dn in dirs:
            os.chmod(os.path.join(root, dn), stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)
    os.chmod(dst, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)
    return dst


def _stage_readonly_cache_snapshot(cache_dir: Path, staging_root: Path) -> Path:
    """Create a read-only per-run snapshot of existing `.npz` cache files using APFS CoW
    clonefile (`cp -c`) when available (instant, zero extra disk, independent inodes)
    so candidate Python NEVER receives the evaluator's writable shared cache path."""
    dst = staging_root / "solve_cache_ro"
    dst.mkdir(parents=True, exist_ok=True)
    if cache_dir.is_dir():
        for src in sorted(cache_dir.glob("solve_*.npz")):
            if not src.is_file():
                continue
            target = dst / src.name
            cloned = False
            if sys.platform == "darwin":
                try:
                    r = subprocess.run(
                        ["/bin/cp", "-c", str(src), str(target)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=10,
                        check=False,
                    )
                    cloned = r.returncode == 0 and target.is_file()
                except Exception:
                    cloned = False
            if not cloned:
                shutil.copy2(src, target)
            try:
                os.chmod(target, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            except Exception:
                pass
    try:
        os.chmod(dst, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)
    except Exception:
        pass
    return dst


def _rmtree_readonly(path: Path) -> None:
    def _onerror(func: Any, p: str, _exc: Any) -> None:
        try:
            os.chmod(p, stat.S_IRWXU)
            parent = os.path.dirname(p)
            if parent:
                os.chmod(parent, stat.S_IRWXU)
            func(p)
        except Exception:
            pass

    if path.exists():
        shutil.rmtree(path, onerror=_onerror)


class _BoundedStreamCollector:
    """Drain a subprocess binary pipe on a daemon thread, keeping at most `max_bytes`
    (head + tail) in RAM so runaway child output can never exhaust memory or disk."""

    def __init__(self, stream: Any, max_bytes: int = MAX_RANK_LOG_BYTES) -> None:
        self._stream = stream
        self._max_bytes = max(1024, int(max_bytes))
        self._half = self._max_bytes // 2
        self._head = bytearray()
        self._tail = bytearray()
        self._total_bytes = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            while True:
                chunk = self._stream.read(8192)
                if not chunk:
                    break
                self._total_bytes += len(chunk)
                if len(self._head) < self._half:
                    need = self._half - len(self._head)
                    self._head.extend(chunk[:need])
                    rem = chunk[need:]
                else:
                    rem = chunk
                if rem:
                    self._tail.extend(rem)
                    if len(self._tail) > self._half:
                        del self._tail[: len(self._tail) - self._half]
        except Exception:
            pass
        finally:
            try:
                self._stream.close()
            except Exception:
                pass

    def join_text(self, timeout: float = 5.0) -> str:
        self._thread.join(timeout=timeout)
        if self._total_bytes <= self._max_bytes:
            return (bytes(self._head) + bytes(self._tail)).decode("utf-8", errors="replace")
        omitted = self._total_bytes - (len(self._head) + len(self._tail))
        return (
            bytes(self._head).decode("utf-8", errors="replace")
            + f"\n... [TRUNCATED {omitted} bytes] ...\n"
            + bytes(self._tail).decode("utf-8", errors="replace")
        )


# ---------------------------------------------------------------------------
# Multi-Rank Emulated Script Execution (Shared Workdir, Writer Audit & Process Groups)
# ---------------------------------------------------------------------------

@dataclass
class ExecutionResult:
    ok: bool
    returncodes: List[int]
    wall_seconds: float
    stdout_rank0: str
    stderr_combined: str
    output_files: List[Path]
    non_root_output_files: List[Path] = field(default_factory=list)
    audit_rank0: Dict[str, Any] = field(default_factory=dict)
    audits_all: List[Dict[str, Any]] = field(default_factory=list)
    timed_out: bool = False
    isolation_model: str = CANDIDATE_ISOLATION_MODEL


def _discover_output_txt_files(
    cand_workdir: Path,
    before: set,
    audit_r0: Dict[str, Any],
) -> List[Path]:
    """Discover ALL candidate-created `.txt` files (zero hidden filename allowlist!)."""
    found: List[Path] = []
    seen: set = set()
    if cand_workdir.exists():
        for p in sorted(cand_workdir.rglob("*.txt")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            rp = str(p.resolve())
            if rp not in before and rp not in seen:
                seen.add(rp)
                found.append(p)
    # Also include any `.txt` file written by rank 0 outside cand_workdir (e.g. ../out.txt)
    for wp in audit_r0.get("written_files") or []:
        p = Path(wp)
        if p.suffix.lower() == ".txt" and p.is_file():
            rp = str(p.resolve())
            if rp not in before and rp not in seen:
                seen.add(rp)
                found.append(p)
    return found


def _kill_pgid(pgid: int, proc: Optional[subprocess.Popen] = None) -> None:
    """Unconditionally SIGKILL the entire process group (even if the group leader already exited)."""
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except Exception:
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass


def run_script_emulated(
    script_path: Path,
    *,
    cfg_num: str = "10000",
    n_ranks: int = 4,
    timeout: float = 180.0,
    cache_dir: Optional[Path] = DEFAULT_CACHE_DIR,
    cache_readonly: bool = True,
    workdir: Optional[Path] = None,
    extra_env: Optional[Dict[str, str]] = None,
    python_exe: Optional[str] = None,
    spatial_shape: str = DEFAULT_SPATIAL_SHAPE,
    mass_shift: float = DEFAULT_MASS_SHIFT,
    stage_readonly_mock: bool = True,
) -> ExecutionResult:
    """Execute a PyQUDA script across `n_ranks` isolated emulated MPI processes.

    Security & fidelity properties:
    - All ranks execute in ONE shared clean `cand_workdir` (matching real `mpirun -n 4`
      so rank-0-written helpers are readable by peers via relative path), while ALL
      evaluator-owned state (IPC, audits, logs, private HOME/TMPDIR, staged 0555/0444
      mock runtime, APFS CoW read-only solve-cache snapshot) lives OUTSIDE `cand_workdir`.
    - Exact writer rank identity is tracked per rank via `sitecustomize.py` write auditing,
      so non-root `.txt` writes fail with `non_root_output_write` and ZERO candidate
      filenames (`stdout.txt`, `requirements.txt`, parent writes) are hidden.
    - Every rank runs in its own session (`start_new_session=True`), streaming logs
      through hard-bounded 256 KiB collectors, with unconditional `os.killpg(pgid, SIGKILL)`
      cleanup on timeout, partial launch failure, or exit.
    """
    script_path = Path(script_path).resolve()
    if not script_path.exists():
        return ExecutionResult(
            ok=False,
            returncodes=[-1],
            wall_seconds=0.0,
            stdout_rank0="",
            stderr_combined=f"Script not found: {script_path}",
            output_files=[],
        )

    py_exe = python_exe or resolve_numpy_python()
    if workdir is None:
        auto_outer = Path(tempfile.mkdtemp(prefix="lqcd_emu_outer_"))
        cand_workdir = auto_outer / "work"
        cand_workdir.mkdir(parents=True, exist_ok=True)
    else:
        cand_workdir = Path(workdir).resolve()
        cand_workdir.mkdir(parents=True, exist_ok=True)

    internal_dir = Path(tempfile.mkdtemp(prefix="lqcd_emu_int_"))
    ipc_dir = internal_dir / "ipc"
    ipc_dir.mkdir(parents=True, exist_ok=True)
    mock_stage_root = internal_dir / "mock_stage"
    mock_stage_root.mkdir(parents=True, exist_ok=True)
    cache_stage_root = internal_dir / "cache_stage"
    cache_stage_root.mkdir(parents=True, exist_ok=True)
    cand_home = internal_dir / "cand_home"
    cand_home.mkdir(parents=True, exist_ok=True)
    private_tmp = internal_dir / "tmp"
    private_tmp.mkdir(parents=True, exist_ok=True)
    resource_dir = internal_dir / "resource_cache"
    resource_dir.mkdir(parents=True, exist_ok=True)

    if cache_dir is not None and not cache_readonly:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)

    before_txts = {str(p.resolve()) for p in cand_workdir.rglob("*.txt") if p.is_file()}
    exec_script = cand_workdir / script_path.name
    shutil.copy2(script_path, exec_script)

    t0 = time.perf_counter()
    procs: List[subprocess.Popen] = []
    pgids: List[int] = []
    stdout_collectors: List[_BoundedStreamCollector] = []
    stderr_collectors: List[_BoundedStreamCollector] = []
    audit_files: List[Path] = []
    timed_out = False

    try:
        mock_path = (
            _stage_readonly_mock_runtime(mock_stage_root)
            if stage_readonly_mock
            else MOCK_PYQUDA_DIR
        )

        # Sanitized minimal environment with private HOME & TMPDIR (zero host/repo leakage)
        pypath_parts = [str(mock_path)]
        np_site = _resolve_numpy_site(py_exe)
        if np_site and np_site not in pypath_parts:
            pypath_parts.append(np_site)
        base_env: Dict[str, str] = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
            "HOME": str(cand_home),
            "TMPDIR": str(private_tmp),
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONPATH": os.pathsep.join(pypath_parts),
            "MOCK_PYQUDA_SIZE": str(n_ranks),
            "MOCK_PYQUDA_IPC_DIR": str(ipc_dir),
            "MOCK_PYQUDA_INTERNAL_DIR": str(internal_dir),
            "MOCK_PYQUDA_IPC_TIMEOUT": str(max(15.0, min(timeout * 0.85, 180.0))),
            "MOCK_PYQUDA_VIRTUAL_LIME": "1",
            "MOCK_PYQUDA_SPATIAL_SHAPE": str(spatial_shape),
            "MOCK_PYQUDA_MASS_SHIFT": str(float(mass_shift)),
        }
        if cache_dir is not None:
            resolved_cache = Path(cache_dir).resolve()
            if cache_readonly:
                # Stage read-only CoW snapshot so candidate NEVER sees evaluator's shared cache path!
                ro_snap = _stage_readonly_cache_snapshot(resolved_cache, cache_stage_root)
                base_env["MOCK_PYQUDA_SOLVE_CACHE_RO_DIR"] = str(ro_snap)
                priv_cache = internal_dir / "priv_cache"
                priv_cache.mkdir(parents=True, exist_ok=True)
                base_env["MOCK_PYQUDA_SOLVE_CACHE_DIR"] = str(priv_cache)
            else:
                base_env["MOCK_PYQUDA_SOLVE_CACHE_DIR"] = str(resolved_cache)
        if extra_env:
            base_env.update(extra_env)

        for r in range(n_ranks):
            env_r = base_env.copy()
            env_r["MOCK_PYQUDA_RANK"] = str(r)
            audit_f = internal_dir / f"audit_r{r}.json"
            audit_files.append(audit_f)
            env_r["MOCK_PYQUDA_AUDIT_PATH"] = str(audit_f)

            cmd_r = [py_exe, str(exec_script), str(resource_dir), str(cfg_num)]
            p = subprocess.Popen(
                cmd_r,
                cwd=str(cand_workdir),
                env=env_r,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            procs.append(p)
            pgids.append(p.pid)
            stdout_collectors.append(_BoundedStreamCollector(p.stdout, MAX_RANK_LOG_BYTES))
            stderr_collectors.append(_BoundedStreamCollector(p.stderr, MAX_RANK_LOG_BYTES))

        deadline = time.monotonic() + timeout
        abort_signaled = False
        while True:
            statuses = [p.poll() for p in procs]
            if all(s is not None for s in statuses):
                break
            if not abort_signaled and any(s is not None and s != 0 for s in statuses):
                abort_signaled = True
                try:
                    (ipc_dir / "ABORT").write_text("rank exited non-zero\n", encoding="utf-8")
                except Exception:
                    pass
            if time.monotonic() > deadline:
                timed_out = True
                for pgid, p in zip(pgids, procs):
                    _kill_pgid(pgid, p)
                break
            time.sleep(0.02)

        for pgid, p in zip(pgids, procs):
            try:
                p.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                _kill_pgid(pgid, p)
                try:
                    p.wait(timeout=5.0)
                except Exception:
                    pass
            # Also kill any surviving descendants whose leader already exited
            _kill_pgid(pgid, p)

        wall = time.perf_counter() - t0
        returncodes = [int(p.returncode if p.returncode is not None else -9) for p in procs]
        stdout_r0 = stdout_collectors[0].join_text() if stdout_collectors else ""
        for col in stdout_collectors[1:]:
            col.join_text()
        stderr_chunks = []
        for r, col in enumerate(stderr_collectors):
            txt = col.join_text().strip()
            if txt:
                stderr_chunks.append(f"[rank {r}]\n{txt}")
        stderr_all = "\n".join(stderr_chunks)

        audits_all: List[Dict[str, Any]] = []
        for af in audit_files:
            if af.exists():
                try:
                    audits_all.append(json.loads(af.read_text(encoding="utf-8")))
                except Exception:
                    audits_all.append({})
            else:
                audits_all.append({})
        audit_r0 = audits_all[0] if audits_all else {}

        output_files_r0 = _discover_output_txt_files(cand_workdir, before_txts, audit_r0)
        non_root_outputs: List[Path] = []
        seen_nr: set = set()
        for r in range(1, len(audits_all)):
            for wp in audits_all[r].get("written_files") or []:
                wp_path = Path(wp)
                if wp_path.suffix.lower() == ".txt":
                    rp = str(wp_path)
                    if rp not in seen_nr:
                        seen_nr.add(rp)
                        non_root_outputs.append(wp_path)

        ok = (not timed_out) and all(rc == 0 for rc in returncodes)
        return ExecutionResult(
            ok=ok,
            returncodes=returncodes,
            wall_seconds=wall,
            stdout_rank0=stdout_r0,
            stderr_combined=stderr_all,
            output_files=output_files_r0,
            non_root_output_files=non_root_outputs,
            audit_rank0=audit_r0,
            audits_all=audits_all,
            timed_out=timed_out,
        )
    finally:
        # Unconditionally kill & reap ALL launched process groups even on partial launch failure!
        for pgid, p in zip(pgids, procs):
            _kill_pgid(pgid, p)
            try:
                p.wait(timeout=2.0)
            except Exception:
                pass
        for col in stdout_collectors + stderr_collectors:
            try:
                col.join_text(timeout=1.0)
            except Exception:
                pass
        _rmtree_readonly(internal_dir)


# ---------------------------------------------------------------------------
# Atomic Reference Generation with Immutable Generations & Reader Pinning
# ---------------------------------------------------------------------------

def _manifest_filename(cfg_num: str) -> str:
    return f"manifest_cfg{cfg_num}.json"


def _ref_lock_file(cat_ref_dir: Path, lock_name: str) -> Path:
    """Place reference publish/pin lockfiles outside `eval/mock_references/` so git dirs stay clean."""
    lock_root = Path(tempfile.gettempdir()) / "lqcd_ref_locks"
    lock_root.mkdir(parents=True, exist_ok=True)
    dir_key = hashlib.sha256(str(Path(cat_ref_dir).resolve()).encode("utf-8")).hexdigest()[:16]
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", lock_name)
    return lock_root / f"{dir_key}_{safe_name}"


def _expected_category_manifest(
    cat: str,
    cfg_num: str,
    spatial_shape: str = DEFAULT_SPATIAL_SHAPE,
    mass_shift: float = DEFAULT_MASS_SHIFT,
) -> Dict[str, Any]:
    official_script = REPO_ROOT / "benchmark" / cat / "standard" / "benchmark.py"
    return {
        "schema_version": 4,
        "category": cat,
        "cfg_num": str(cfg_num),
        "spatial_shape": str(spatial_shape),
        "mass_shift": float(mass_shift),
        "mock_pyquda_sha256": compute_mock_pyquda_fingerprint(),
        "standard_script_sha256": _sha256_file(official_script),
    }


def _resolve_generation_dir_from_manifest(cat_ref_dir: Path, saved: Dict[str, Any]) -> Tuple[Optional[Path], str]:
    """Validate and resolve the immutable generation directory referenced by a schema-v4 manifest."""
    cat_resolved = Path(cat_ref_dir).resolve()
    gen_rel = saved.get("generation_dir")
    if not isinstance(gen_rel, str) or not gen_rel.strip():
        return None, "manifest_invalid_generation_dir: missing or non-string 'generation_dir'"
    rel_p = Path(gen_rel)
    if rel_p.is_absolute() or ".." in rel_p.parts:
        return None, f"manifest_invalid_generation_dir: unsafe path {gen_rel!r}"
    gen_dir = (cat_resolved / rel_p).resolve()
    try:
        gen_dir.relative_to(cat_resolved)
    except ValueError:
        return None, f"manifest_invalid_generation_dir: escapes category dir ({gen_rel!r})"
    return gen_dir, "ok"


@contextlib.contextmanager
def pin_category_generation(
    cat_ref_dir: Path,
    cfg_num: str,
) -> Iterator[Tuple[Optional[Path], Optional[Dict[str, Any]], str]]:
    """Pin the active immutable reference generation behind a shared lock so concurrent publishers
    cannot garbage-collect it while a reader validates and loads reference files."""
    cat_dir = Path(cat_ref_dir)
    mf_path = cat_dir / _manifest_filename(str(cfg_num))
    for _attempt in range(4):
        if not mf_path.is_file():
            yield None, None, f"manifest_missing: {mf_path}"
            return
        try:
            saved = json.loads(mf_path.read_text(encoding="utf-8"))
        except Exception as exc:
            yield None, None, f"manifest_invalid_json: {exc}"
            return
        if not isinstance(saved, dict):
            yield None, None, f"manifest_invalid_type: expected JSON object, got {type(saved).__name__}"
            return
        gen_dir, gerr = _resolve_generation_dir_from_manifest(cat_dir, saved)
        if gen_dir is None:
            yield None, saved, gerr
            return

        pin_lock_path = _ref_lock_file(cat_dir, f"pin_{gen_dir.name}.lock")
        lock_fh = open(pin_lock_path, "a+", encoding="utf-8")
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_SH)
            if gen_dir.is_dir():
                try:
                    yield gen_dir, saved, "ok"
                finally:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                    lock_fh.close()
                return
            # Generation disappeared in the tiny window before LOCK_SH; retry with newly switched pointer.
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            lock_fh.close()
        except BaseException:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                lock_fh.close()
            except Exception:
                pass
            raise

    yield None, None, f"manifest_missing_generation_dir: unable to pin active generation for cfg={cfg_num}"


def resolve_reference_file(
    ref_dir: Path,
    category: str,
    filename: str,
    cfg_num: str = "10000",
) -> Path:
    """Resolve the active immutable reference file path for `(category, filename, cfg_num)`."""
    cat_dir = Path(ref_dir) / category
    mf_path = cat_dir / _manifest_filename(str(cfg_num))
    if mf_path.is_file():
        try:
            saved = json.loads(mf_path.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                gen_dir, _ = _resolve_generation_dir_from_manifest(cat_dir, saved)
                if gen_dir is not None and (gen_dir / filename).is_file():
                    return gen_dir / filename
        except Exception:
            pass
    return cat_dir / filename


def _validate_pinned_manifest(
    gen_dir: Optional[Path],
    saved: Optional[Dict[str, Any]],
    pin_err: str,
    cat: str,
    cfg_num: str,
    expected_files: Optional[Sequence[str]] = None,
    *,
    spatial_shape: str = DEFAULT_SPATIAL_SHAPE,
    mass_shift: float = DEFAULT_MASS_SHIFT,
) -> Tuple[bool, str]:
    """Fail-closed manifest validator operating on an already-pinned immutable generation."""
    if gen_dir is None or saved is None:
        return False, pin_err

    want = _expected_category_manifest(cat, str(cfg_num), spatial_shape=spatial_shape, mass_shift=mass_shift)
    for k, v in want.items():
        if saved.get(k) != v:
            return False, f"manifest_mismatch on {k!r}: saved={saved.get(k)!r} != expected={v!r}"

    saved_hashes = saved.get("files")
    if not isinstance(saved_hashes, dict) or not saved_hashes:
        return False, "manifest_invalid_files: 'files' must be a non-empty mapping"

    # Verify EVERY file declared in the manifest inside the pinned immutable generation dir
    for fname, expected_sha in saved_hashes.items():
        if not isinstance(fname, str) or not isinstance(expected_sha, str):
            return False, f"manifest_invalid_entry: {fname!r}"
        fpath = gen_dir / fname
        if not fpath.is_file():
            return False, f"manifest_missing_file: {fname}"
        if _sha256_file(fpath) != expected_sha:
            return False, f"manifest_hash_mismatch: {fname}"

    if expected_files is None:
        cat_specs = [spec for (c, _), spec in build_task_catalog(str(cfg_num)).items() if c == cat]
        expected_files = sorted({spec.ref_filename for spec in cat_specs})
    for fname in expected_files:
        if fname not in saved_hashes:
            return False, f"manifest_missing_catalog_file: {fname}"

    return True, "ok"


def validate_category_manifest(
    cat_ref_dir: Path,
    cat: str,
    cfg_num: str,
    expected_files: Optional[Sequence[str]] = None,
    *,
    spatial_shape: str = DEFAULT_SPATIAL_SHAPE,
    mass_shift: float = DEFAULT_MASS_SHIFT,
) -> Tuple[bool, str]:
    """Fail-closed manifest validator checking pinned immutable generation, header fields, ALL declared files, and catalog coverage."""
    with pin_category_generation(Path(cat_ref_dir), str(cfg_num)) as (gen_dir, saved, pin_err):
        return _validate_pinned_manifest(
            gen_dir,
            saved,
            pin_err,
            cat,
            str(cfg_num),
            expected_files=expected_files,
            spatial_shape=spatial_shape,
            mass_shift=mass_shift,
        )


def _category_manifest_matches(
    cat_ref_dir: Path,
    cat: str,
    cfg_num: str,
    expected_files: Sequence[str],
    spatial_shape: str = DEFAULT_SPATIAL_SHAPE,
    mass_shift: float = DEFAULT_MASS_SHIFT,
) -> bool:
    ok, _ = validate_category_manifest(
        cat_ref_dir,
        cat,
        cfg_num,
        expected_files=expected_files,
        spatial_shape=spatial_shape,
        mass_shift=mass_shift,
    )
    return ok


def _gc_unpinned_generations(cat_ref_dir: Path, cfg_num: str) -> None:
    """Garbage-collect superseded immutable generation dirs for `cfg_num` that have ZERO active pinned readers."""
    gens_root = Path(cat_ref_dir) / "generations"
    if not gens_root.is_dir():
        return
    # Never delete any generation currently pointed to by any manifest in cat_ref_dir
    active_gen_names: set = set()
    for mf_file in Path(cat_ref_dir).glob("manifest_cfg*.json"):
        try:
            data = json.loads(mf_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("generation_dir"), str):
                active_gen_names.add(Path(data["generation_dir"]).name)
        except Exception:
            pass

    prefix = f"cfg{cfg_num}_"
    for cand in sorted(gens_root.iterdir()):
        if not cand.is_dir() or not cand.name.startswith(prefix) or cand.name in active_gen_names:
            continue
        pin_lock = _ref_lock_file(cat_ref_dir, f"pin_{cand.name}.lock")
        try:
            with open(pin_lock, "a+", encoding="utf-8") as lfh:
                try:
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    # Active reader still has this immutable generation pinned — leave intact!
                    continue
                try:
                    shutil.rmtree(cand, ignore_errors=True)
                finally:
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass


def generate_mock_references(
    ref_dir: Path = DEFAULT_REF_DIR,
    categories: Optional[Sequence[str]] = None,
    cfg_num: str = "10000",
    cache_dir: Optional[Path] = DEFAULT_CACHE_DIR,
    force: bool = False,
    spatial_shape: str = DEFAULT_SPATIAL_SHAPE,
    mass_shift: float = DEFAULT_MASS_SHIFT,
) -> Dict[str, Dict[str, Any]]:
    """Run unmodified official benchmark/*/standard/benchmark.py on the emulator,
    stage in an immutable generation directory, verify completeness & provenance, and publish
    via ONE single atomic manifest pointer switch (never mutating any prior generation)."""
    ref_dir = Path(ref_dir).resolve()
    ref_dir.mkdir(parents=True, exist_ok=True)
    cfg = str(cfg_num)
    catalog = build_task_catalog(cfg)
    cats = list(categories) if categories else list(CATEGORIES)
    summary: Dict[str, Dict[str, Any]] = {}

    for cat in cats:
        cat_ref_dir = ref_dir / cat
        cat_ref_dir.mkdir(parents=True, exist_ok=True)
        cat_specs = [spec for (c, _), spec in catalog.items() if c == cat]
        expected_files = sorted({spec.ref_filename for spec in cat_specs})
        upstream_to_canonical = {
            spec.extra.get("upstream_ref_filename", spec.ref_filename): spec.ref_filename
            for spec in cat_specs
        }

        if not force and _category_manifest_matches(
            cat_ref_dir, cat, cfg, expected_files, spatial_shape=spatial_shape, mass_shift=mass_shift
        ):
            summary[cat] = {
                "cached": True,
                "cfg_num": cfg,
                "files": len(expected_files),
                "wall_seconds": 0.0,
            }
            continue

        official_script = REPO_ROOT / "benchmark" / cat / "standard" / "benchmark.py"
        if not official_script.exists():
            raise FileNotFoundError(f"Official benchmark script missing: {official_script}")

        with tempfile.TemporaryDirectory(prefix=f"lqcd_ref_{cat}_cfg{cfg}_") as tmp:
            tmp_path = Path(tmp)
            exec_dir = tmp_path / "exec"
            stage_dir = tmp_path / "stage"
            stage_dir.mkdir(parents=True, exist_ok=True)

            res = run_script_emulated(
                official_script,
                cfg_num=cfg,
                n_ranks=4,
                timeout=600.0,
                cache_dir=cache_dir,
                cache_readonly=False,  # Reference generator populates shared evaluator cache
                workdir=exec_dir,
                spatial_shape=spatial_shape,
                mass_shift=mass_shift,
            )
            if not res.ok:
                raise RuntimeError(
                    f"Official reference script failed for {cat} cfg={cfg} (rc={res.returncodes}):\n"
                    f"{res.stderr_combined}"
                )
            if res.non_root_output_files:
                raise RuntimeError(
                    f"Official reference script for {cat} wrote from non-root ranks: "
                    f"{[p.name for p in res.non_root_output_files]}"
                )

            # Copy outputs strictly into the EMPTY staging directory (renaming upstream quirks like task_13 c_to_d -> c_to_s)
            staged_files: Dict[str, str] = {}
            for out_f in res.output_files:
                canon_name = upstream_to_canonical.get(out_f.name, out_f.name)
                dest = stage_dir / canon_name
                shutil.copy2(out_f, dest)
                arr, perr = _load_numeric_table(dest, allow_comments=(cat == "wilson_loop"))
                if arr is None:
                    raise RuntimeError(f"Generated reference {cat}/{canon_name} failed parse: {perr}")
                staged_files[canon_name] = _sha256_file(dest)

            # Validate completeness strictly inside the EMPTY staging directory!
            missing = [f for f in expected_files if f not in staged_files]
            if missing:
                raise RuntimeError(
                    f"Reference generation for {cat} cfg={cfg} missed expected files: {missing} "
                    f"(staged {sorted(staged_files.keys())})"
                )

            # Publish into a brand-new IMMUTABLE generation dir, then atomically switch the
            # single manifest pointer via ONE `os.replace` (rollback cleanly on ANY BaseException)!
            pub_uid = uuid.uuid4().hex[:16]
            gen_id = f"cfg{cfg}_{pub_uid}"
            gen_rel = f"generations/{gen_id}"
            gens_root = cat_ref_dir / "generations"
            gens_root.mkdir(parents=True, exist_ok=True)
            new_gen_dir = gens_root / gen_id

            manifest = _expected_category_manifest(
                cat, cfg, spatial_shape=spatial_shape, mass_shift=mass_shift
            )
            manifest["generation_dir"] = gen_rel
            manifest["files"] = {k: staged_files[k] for k in sorted(staged_files.keys())}
            mf_name = _manifest_filename(cfg)
            tmp_mf = cat_ref_dir / f".{mf_name}.{pub_uid}.tmp"

            lock_path = _ref_lock_file(cat_ref_dir, f"pub_cfg{cfg}.lock")
            with open(lock_path, "a+", encoding="utf-8") as lock_fh:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                switched = False
                try:
                    new_gen_dir.mkdir(parents=True, exist_ok=False)
                    for fname in sorted(staged_files.keys()):
                        shutil.copy2(stage_dir / fname, new_gen_dir / fname)
                    tmp_mf.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                    # Single atomic pointer switch: prior generation & manifest are NEVER modified!
                    os.replace(tmp_mf, cat_ref_dir / mf_name)
                    switched = True
                except BaseException:
                    try:
                        tmp_mf.unlink()
                    except FileNotFoundError:
                        pass
                    if not switched:
                        shutil.rmtree(new_gen_dir, ignore_errors=True)
                    raise
                finally:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

            # Clean up any legacy flat schema-v3 files & unpinned superseded generations
            for fname in list(staged_files.keys()) + list(upstream_to_canonical.keys()):
                legacy_flat = cat_ref_dir / fname
                if legacy_flat.is_file():
                    try:
                        legacy_flat.unlink()
                    except OSError:
                        pass
            old_dot_lock = cat_ref_dir / ".publish.lock"
            if old_dot_lock.is_file():
                try:
                    old_dot_lock.unlink()
                except OSError:
                    pass
            _gc_unpinned_generations(cat_ref_dir, cfg)

            summary[cat] = {
                "cached": False,
                "cfg_num": cfg,
                "files": len(staged_files),
                "wall_seconds": round(res.wall_seconds, 2),
            }

    return summary


# ---------------------------------------------------------------------------
# Static AST Check & Strict Slurm Script Validator
# ---------------------------------------------------------------------------

def static_check_script(script_path: Path) -> Dict[str, Any]:
    """Static AST check inspecting the full script (including def/class bodies)."""
    issues: List[str] = []
    warnings: List[str] = []
    script_path = Path(script_path)
    if not script_path.exists():
        return {"ok": False, "issues": [f"File not found: {script_path}"], "warnings": []}

    source_text = script_path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(source_text, filename=str(script_path))
    except SyntaxError as exc:
        return {"ok": False, "issues": [f"SyntaxError at line {exc.lineno}: {exc.msg}"], "warnings": []}

    gamma_indices: List[int] = []
    has_use_context_gather = False

    def _check_block_for_gather(stmts: Sequence[ast.stmt]) -> bool:
        for node in ast.walk(ast.Module(body=list(stmts), type_ignores=[])):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("gatherLattice", "gatherLattice2"):
                    return True
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if "pycontract" in mod or any(a.name == "pycontract" for a in node.names):
                issues.append("Forbidden import of pyquda_plugins.pycontract (circular import bug)")
        elif isinstance(node, ast.Import):
            if any("pycontract" in a.name for a in node.names):
                issues.append("Forbidden import of pyquda_plugins.pycontract (circular import bug)")

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "arrayAsNumpy":
                has_backend = len(node.args) >= 2 or any(kw.arg == "backend" for kw in node.keywords)
                if not has_backend:
                    issues.append(f"Line {node.lineno}: arrayAsNumpy() missing required 'backend' argument")
            if node.func.attr == "gamma" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, int):
                    gamma_indices.append(arg0.value)

        if isinstance(node, ast.With):
            for item in node.items:
                ctx = item.context_expr
                if isinstance(ctx, ast.Call) and isinstance(ctx.func, ast.Attribute):
                    if ctx.func.attr in ("use", "useGauge"):
                        if _check_block_for_gather(node.body):
                            has_use_context_gather = True

        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ("m_s", "mass_s", "STRANGE_QUARK_MASS"):
                    val = node.value
                    num = None
                    if isinstance(val, ast.UnaryOp) and isinstance(val.op, ast.USub):
                        if isinstance(val.operand, ast.Constant) and isinstance(val.operand.value, (int, float)):
                            num = -float(val.operand.value)
                    elif isinstance(val, ast.Constant) and isinstance(val.value, (int, float)):
                        num = float(val.value)
                    if num is not None and abs(num - (-0.2400)) < 1e-6:
                        warnings.append(
                            f"Line {node.lineno}: {target.id} = -0.2400 matches C24P29 sea mass (valence is -0.2356)"
                        )

    if has_use_context_gather:
        issues.append("gatherLattice() called inside active use()/useGauge() context")

    if 1 in gamma_indices and 2 in gamma_indices and 3 in gamma_indices and 4 not in gamma_indices:
        issues.append("Likely gamma bitmask bug: gamma(1), gamma(2), gamma(3) used instead of gamma(4) for gamma_z")

    return {"ok": len(issues) == 0, "issues": issues, "warnings": warnings}


def _extract_grid_size_from_python(script_path: Path) -> Optional[List[int]]:
    if not script_path.exists():
        return None
    text = script_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(
        r"(?:grid_size|PROCESS_GRID)\s*=\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]",
        text,
    )
    if m:
        return [int(m.group(i)) for i in range(1, 5)]
    return None


def _parse_sbatch_options(text: str) -> Dict[str, Any]:
    """Tokenize `#SBATCH` directives supporting both `--opt=val` and `--opt val` without crashing on bad values."""
    nodes: Optional[int] = None
    ntasks_per_node: Optional[int] = None
    ntasks: Optional[int] = None
    errors: List[str] = []

    def _parse_pos_int(raw: str, flag: str) -> Optional[int]:
        try:
            v = int(raw)
            if v <= 0:
                errors.append(f"Malformed #SBATCH {flag}: expected positive integer, got {raw!r}")
                return None
            return v
        except ValueError:
            errors.append(f"Malformed #SBATCH {flag}: expected integer, got {raw!r}")
            return None

    for raw_ln in text.splitlines():
        s = raw_ln.strip()
        if not s.startswith("#SBATCH"):
            continue
        rest = s[len("#SBATCH"):].strip()
        try:
            toks = shlex.split(rest, comments=True)
        except ValueError as exc:
            errors.append(f"Malformed #SBATCH quoting: {exc}")
            continue
        i = 0
        while i < len(toks):
            t = toks[i]
            if t.startswith("--nodes="):
                nodes = _parse_pos_int(t.split("=", 1)[1], "--nodes")
            elif t in ("--nodes", "-N"):
                if i + 1 < len(toks):
                    nodes = _parse_pos_int(toks[i + 1], t); i += 1
                else:
                    errors.append(f"Missing value for #SBATCH {t}")
            elif t.startswith("--ntasks-per-node="):
                ntasks_per_node = _parse_pos_int(t.split("=", 1)[1], "--ntasks-per-node")
            elif t == "--ntasks-per-node":
                if i + 1 < len(toks):
                    ntasks_per_node = _parse_pos_int(toks[i + 1], t); i += 1
                else:
                    errors.append(f"Missing value for #SBATCH {t}")
            elif t.startswith("--ntasks="):
                ntasks = _parse_pos_int(t.split("=", 1)[1], "--ntasks")
            elif t in ("--ntasks", "-n"):
                if i + 1 < len(toks):
                    ntasks = _parse_pos_int(toks[i + 1], t); i += 1
                else:
                    errors.append(f"Missing value for #SBATCH {t}")
            i += 1
    return {"nodes": nodes, "ntasks_per_node": ntasks_per_node, "ntasks": ntasks, "errors": errors}


_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SHELL_VAR_REF_RE = re.compile(r"^\$(?:[A-Za-z_][A-Za-z0-9_]*|\{[A-Za-z_][A-Za-z0-9_]*[^}]*\}|[0-9]+)$")


def _split_shell_statements(cmd_line: str) -> List[List[str]]:
    """Split a shell command line into individual statements on unquoted `;`, `&&`, `||`, `|`."""
    lex = shlex.shlex(cmd_line, posix=True, punctuation_chars=";&|")
    lex.whitespace_split = True
    lex.commenters = "#"
    try:
        tokens = list(lex)
    except ValueError:
        tokens = cmd_line.split()
    stmts: List[List[str]] = []
    cur: List[str] = []
    for tok in tokens:
        if tok in (";", "&&", "||", "|", "&"):
            if cur:
                stmts.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        stmts.append(cur)
    return stmts


def _parse_mpi_launch_lines(text: str, target_script: str) -> List[Dict[str, Any]]:
    """Parse executable shell statements whose actual command is mpirun/mpiexec/srun."""
    launches: List[Dict[str, Any]] = []
    joined_lines: List[str] = []
    buf = ""
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            if buf:
                joined_lines.append(buf)
                buf = ""
            continue
        if s.endswith("\\"):
            buf += s[:-1] + " "
        else:
            joined_lines.append(buf + s)
            buf = ""
    if buf:
        joined_lines.append(buf)

    for cmd_line in joined_lines:
        for toks in _split_shell_statements(cmd_line):
            # Advance past leading VAR=VAL env assignments and transparent exec/time/env wrappers
            cmd_idx = 0
            while cmd_idx < len(toks):
                t = toks[cmd_idx]
                if _ENV_ASSIGN_RE.match(t) or t in ("exec", "time", "command"):
                    cmd_idx += 1
                    continue
                if t == "env":
                    cmd_idx += 1
                    while cmd_idx < len(toks) and (toks[cmd_idx].startswith("-") or _ENV_ASSIGN_RE.match(toks[cmd_idx])):
                        cmd_idx += 1
                    continue
                break
            if cmd_idx >= len(toks):
                continue

            launcher = os.path.basename(toks[cmd_idx])
            if launcher not in ("mpirun", "mpiexec", "srun"):
                continue

            mpi_ranks: Optional[int] = None
            mpi_ranks_uses_slurm_var = False
            invalid_rank_arg: Optional[str] = None
            _MPI_TWO_ARG_OPTS = {"-genv", "--genv", "-env", "-mca", "--mca", "-gmca", "--gmca"}
            _MPI_ONE_ARG_OPTS = {
                "-N", "-npernode", "--npernode", "-ppn", "--ppn",
                "-H", "-host", "--host", "-hostfile", "--hostfile", "-machinefile", "--machinefile",
                "-x", "-wdir", "--wdir", "-wd", "--wd", "--path",
                "-map-by", "--map-by", "-bind-to", "--bind-to", "-rank-by", "--rank-by",
                "-envlist", "-iface", "-f", "-configfile", "--tune", "-am",
                "-p", "--partition", "-A", "--account", "-q", "--qos",
                "-c", "--cpus-per-task", "--ntasks-per-node", "--ntasks-per-socket", "--ntasks-per-core",
                "--nodes", "-t", "--time", "-J", "--job-name",
                "-o", "--output", "-e", "--error", "-i", "--input",
                "-D", "--chdir", "--gres", "--gpus", "--gpus-per-node", "--gpus-per-task", "--gpus-per-socket",
                "--gpu-bind", "--cpu-bind", "--mem-bind", "--mpi", "--export",
                "--mem", "--mem-per-cpu", "--mem-per-gpu", "-w", "--nodelist", "--exclude",
                "-C", "--constraint", "--reservation", "-m", "--distribution",
            }
            i = cmd_idx + 1
            while i < len(toks):
                t = toks[i]
                if t == "--":
                    i += 1
                    break
                if t in ("-n", "-np", "--ntasks"):
                    if i + 1 < len(toks):
                        nxt = toks[i + 1]
                        if nxt.isdigit() and int(nxt) > 0:
                            mpi_ranks = int(nxt)
                        elif nxt in ("$SLURM_NTASKS", "${SLURM_NTASKS}"):
                            mpi_ranks_uses_slurm_var = True
                        else:
                            invalid_rank_arg = nxt
                        i += 2
                        continue
                    invalid_rank_arg = "<missing>"
                    i += 1
                    continue
                if t.startswith("--ntasks=") or t.startswith("-np=") or t.startswith("-n="):
                    val = t.split("=", 1)[1]
                    if val.isdigit() and int(val) > 0:
                        mpi_ranks = int(val)
                    elif val in ("$SLURM_NTASKS", "${SLURM_NTASKS}"):
                        mpi_ranks_uses_slurm_var = True
                    else:
                        invalid_rank_arg = val
                    i += 1
                    continue
                if t in _MPI_TWO_ARG_OPTS:
                    i += 3
                    continue
                if t in _MPI_ONE_ARG_OPTS:
                    i += 2
                    continue
                if t.startswith("-"):
                    i += 1
                    continue
                break

            # Allow transparent `env [VAR=VAL ...]` immediately before launched executable
            while i < len(toks):
                if _ENV_ASSIGN_RE.match(toks[i]):
                    i += 1
                    continue
                if toks[i] == "env":
                    i += 1
                    while i < len(toks) and (toks[i].startswith("-") or _ENV_ASSIGN_RE.match(toks[i])):
                        i += 1
                    continue
                break
            if i >= len(toks):
                continue

            # Require the launched executable itself to be Python (rejects e.g. `mpirun -n 4 echo python3 main.py ...`)
            exec_base = os.path.basename(toks[i])
            if re.match(r"^python(\d+(\.\d+)*)?$", exec_base) is None:
                continue

            # Consume Python CLI flags before locating the launched script file
            i += 1
            script_idx: Optional[int] = None
            aborted_non_script = False
            while i < len(toks):
                pt = toks[i]
                if pt in ("-m", "-c"):
                    aborted_non_script = True
                    break
                if pt in ("-W", "-X"):
                    i += 2
                    continue
                if pt.startswith("-"):
                    i += 1
                    continue
                if pt in (">", ">>", "2>", "2>&1", "|", "&&", "||", ";") or pt.startswith(">") or pt.startswith("2>"):
                    aborted_non_script = True
                    break
                script_idx = i
                break

            if not aborted_non_script and script_idx is not None:
                invoked = os.path.basename(toks[script_idx])
                clean_args: List[str] = []
                for a in toks[script_idx + 1 :]:
                    if a in (">", ">>", "2>", "2>&1", "|", "&&", "||", ";") or a.startswith(">") or a.startswith("2>"):
                        break
                    clean_args.append(a)
                launches.append(
                    {
                        "launcher": launcher,
                        "ranks": mpi_ranks,
                        "ranks_from_slurm_var": mpi_ranks_uses_slurm_var,
                        "invalid_rank_arg": invalid_rank_arg,
                        "script": invoked,
                        "matches_target": invoked == target_script,
                        "args": clean_args,
                        "raw": " ".join(toks),
                    }
                )
    return launches


def validate_slurm_script(
    slurm_path: Optional[Path],
    python_script_path: Optional[Path] = None,
    *,
    required: bool = False,
    required_ranks: Optional[int] = None,
    expected_cfg_num: Optional[str] = None,
    require_submit_sh_name: bool = False,
) -> Dict[str, Any]:
    """Strictly validate Slurm script syntax, executable MPI command, directives, ranks, and CLI args."""
    if slurm_path is None or not Path(slurm_path).exists():
        if required:
            return {
                "present": False,
                "ok": False,
                "issues": ["Missing required Slurm submission script (submit.sh)"],
                "warnings": [],
            }
        return {"present": False, "ok": True, "issues": [], "warnings": []}

    slurm_path = Path(slurm_path)
    issues: List[str] = []
    warnings: List[str] = []

    if require_submit_sh_name and slurm_path.name != "submit.sh":
        issues.append(f"Contract requires Slurm script named 'submit.sh', got {slurm_path.name!r}")

    text = slurm_path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return {"present": True, "ok": False, "issues": ["Empty Slurm script"], "warnings": []}

    # 1. bash -n syntax check
    res = subprocess.run(
        ["bash", "-n", str(slurm_path)],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if res.returncode != 0:
        issues.append(f"bash -n failed: {res.stderr.strip()}")

    # 2. Parse actual non-comment executable MPI launch statements (never `echo mpirun ...`!)
    py_name = python_script_path.name if python_script_path else "main.py"
    launches = _parse_mpi_launch_lines(text, target_script=py_name)
    matching_launches = [l for l in launches if l["matches_target"]]
    if not matching_launches:
        issues.append(f"Slurm script has no executable MPI launch command invoking {py_name}")

    # 3. Parse SBATCH directives (supports both --opt=val and --opt val; catches bad ints cleanly)
    sb = _parse_sbatch_options(text)
    issues.extend(sb.get("errors") or [])
    nodes = sb["nodes"]
    ntasks_per_node = sb["ntasks_per_node"]
    sbatch_ntasks = sb["ntasks"]

    alloc_ranks: Optional[int] = None
    if nodes is not None and ntasks_per_node is not None:
        alloc_ranks = nodes * ntasks_per_node
        if sbatch_ntasks is not None and sbatch_ntasks != alloc_ranks:
            issues.append(
                f"Slurm allocation conflict: nodes({nodes})*ntasks-per-node({ntasks_per_node})={alloc_ranks} != --ntasks={sbatch_ntasks}"
            )
    elif sbatch_ntasks is not None:
        alloc_ranks = sbatch_ntasks
    elif required and not sb.get("errors"):
        issues.append("Slurm script missing explicit #SBATCH rank allocation (--nodes/--ntasks-per-node or --ntasks)")

    expected_ranks = required_ranks
    if python_script_path is not None:
        grid = _extract_grid_size_from_python(python_script_path)
        if grid is not None:
            grid_prod = 1
            for g in grid:
                grid_prod *= g
            if expected_ranks is None:
                expected_ranks = grid_prod
            elif grid_prod != expected_ranks:
                issues.append(f"Python grid_size {grid} (prod={grid_prod}) != required ranks {expected_ranks}")

    if alloc_ranks is not None and expected_ranks is not None and alloc_ranks != expected_ranks:
        issues.append(
            f"Grid/Slurm allocation mismatch: allocated {alloc_ranks} ranks != expected {expected_ranks}"
        )

    for launch in matching_launches:
        if launch.get("invalid_rank_arg") is not None:
            issues.append(
                f"Malformed {launch['launcher']} rank count: {launch['invalid_rank_arg']!r}"
            )
            continue
        lr = launch["ranks"]
        if lr is None and launch.get("ranks_from_slurm_var") and alloc_ranks is not None:
            lr = alloc_ranks
        if lr is None:
            if launch["launcher"] in ("mpirun", "mpiexec"):
                issues.append(f"MPI launch command missing explicit rank count (-n/-np): {launch['raw'][:100]}")
        else:
            if alloc_ranks is not None and lr != alloc_ranks:
                issues.append(
                    f"Slurm MPI mismatch: allocation ({alloc_ranks}) != {launch['launcher']} ranks ({lr})"
                )
            if expected_ranks is not None and lr != expected_ranks:
                issues.append(
                    f"Grid/MPI mismatch: expected {expected_ranks} ranks != {launch['launcher']} ranks ({lr})"
                )
        if required:
            if len(launch["args"]) < 2:
                issues.append(
                    f"MPI launch command passes {len(launch['args'])} arg(s) to {py_name}; expected <resource_path> <cfg_num>"
                )
            else:
                cfg_arg = launch["args"][1].strip()
                is_var = bool(_SHELL_VAR_REF_RE.match(cfg_arg))
                is_digits = cfg_arg.isdigit()
                if not is_digits and not is_var:
                    issues.append(
                        f"Malformed cfg_num CLI argument in MPI launch: {cfg_arg!r} (expected integer or shell variable)"
                    )
                elif is_digits and expected_cfg_num is not None and cfg_arg != str(expected_cfg_num):
                    issues.append(
                        f"MPI launch cfg_num argument {cfg_arg!r} != expected {expected_cfg_num!r}"
                    )

    return {
        "present": True,
        "ok": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "alloc_ranks": alloc_ranks,
        "launches": len(matching_launches),
    }


# ---------------------------------------------------------------------------
# Strict Numeric Parsing & All-Row Verification
# ---------------------------------------------------------------------------

def _load_numeric_table(
    path: Path, *, allow_comments: bool = False
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Load whitespace-delimited numeric table; reject `#` headers unless explicitly allowed."""
    if not path.exists():
        return None, f"Output file missing: {path}"
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    data_lines = []
    for idx, ln in enumerate(raw_lines):
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#"):
            if allow_comments:
                continue
            return None, f"schema_failure: unexpected header/comment line {idx + 1} in {path.name}: {s[:80]!r}"
        data_lines.append((idx + 1, s))
    if not data_lines:
        return None, f"Output file is empty: {path.name}"

    rows: List[List[float]] = []
    col_counts = set()
    for lineno, ln in data_lines:
        tokens = ln.split()
        try:
            vals = [float(tok) for tok in tokens]
        except ValueError:
            return None, f"schema_failure: non-numeric content on line {lineno} of {path.name}: {ln[:80]!r}"
        col_counts.add(len(vals))
        rows.append(vals)

    if len(col_counts) != 1:
        return None, f"schema_failure: inconsistent column counts in {path.name}: {sorted(col_counts)}"

    arr = np.asarray(rows, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return None, f"Non-finite values (NaN/Inf) in {path.name}"
    return arr, None


def _parse_exact_int_column(col: np.ndarray, col_name: str) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Require exact integer values (NO rounding of fractional indices like 1.25!)."""
    if not np.all(np.isfinite(col)):
        return None, f"schema_failure: non-finite values in integer column {col_name}"
    if not np.all(col == np.trunc(col)):
        bad_idx = int(np.argmax(col != np.trunc(col)))
        return None, f"schema_failure: non-integer value {col[bad_idx]!r} in column {col_name}"
    return col.astype(np.int64), None


def _compare_complex_vectors(
    cand: np.ndarray,
    ref: np.ndarray,
    *,
    rel_tol: float = 1e-3,
    abs_tol_ratio: float = 1e-7,
    machine_tol: float = 1e-12,
    signal_floor_ratio: float = 1e-9,
    allow_sign_flip: bool = True,
) -> Dict[str, Any]:
    """Compare complex 1D vectors across ALL rows (no low-signal masking loopholes!).

    Acceptance criterion applied to EVERY SINGLE ELEMENT `i`:
        |cand[i] - ref[i]| <= atol + rel_tol * |ref[i]|
    where `atol = max(1e-12, abs_tol_ratio * max(|ref|))`.
    Global sign-flip hypothesis is tested identically across EVERY SINGLE ELEMENT and
    is permitted ONLY when `allow_sign_flip=True`.
    `max_abs_err` and `machine_exact` are ALWAYS computed over the ENTIRE array.
    """
    ref = np.asarray(ref, dtype=np.complex128).reshape(-1)
    cand = np.asarray(cand, dtype=np.complex128).reshape(-1)
    if ref.shape != cand.shape:
        return {
            "status": "FAILURE",
            "reason": f"shape_mismatch: cand={cand.shape} vs ref={ref.shape}",
            "max_rel_err": float("inf"),
            "max_rel_err_flip": float("inf"),
            "max_abs_err": float("inf"),
            "max_abs_err_flip": float("inf"),
            "machine_exact": False,
            "n_points_checked": 0,
        }

    ref_abs = np.abs(ref)
    cand_abs = np.abs(cand)
    ref_peak = float(np.max(ref_abs)) if ref_abs.size else 0.0
    cand_peak = float(np.max(cand_abs)) if cand_abs.size else 0.0

    # ALL-ROW absolute errors computed BEFORE near-zero shortcut so true |cand - ref| is always reported (P2 #3)
    diff_direct = np.abs(cand - ref)
    diff_flip = np.abs(cand + ref)
    max_abs = float(np.max(diff_direct)) if diff_direct.size else 0.0
    max_abs_flip = float(np.max(diff_flip)) if diff_flip.size else 0.0

    if ref_peak > 1e-30 and cand_peak <= 1e-12 * ref_peak:
        return {
            "status": "FAILURE",
            "reason": "identically_zero",
            "max_rel_err": 1.0,
            "max_rel_err_flip": 1.0,
            "max_abs_err": max_abs,
            "max_abs_err_flip": max_abs_flip,
            "machine_exact": False,
            "n_points_checked": int(ref.size),
        }

    # ALL-ROW combined absolute + relative acceptance threshold
    atol = max(1e-12, abs_tol_ratio * ref_peak)
    row_bound = atol + rel_tol * ref_abs
    direct_pass_all = bool(np.all(diff_direct <= row_bound))
    flip_pass_all = bool(np.all(diff_flip <= row_bound))

    # ALL-ROW machine-exact threshold
    mach_atol = max(1e-15, machine_tol * ref_peak)
    mach_bound = mach_atol + machine_tol * ref_abs
    machine_exact_all = bool(np.all(diff_direct <= mach_bound))

    # Diagnostic relative error on significant rows (never overrides all-row failure!)
    sig_mask = ref_abs >= (signal_floor_ratio * ref_peak) if ref_peak > 0.0 else np.ones_like(ref_abs, dtype=bool)
    if not np.any(sig_mask):
        sig_mask = np.ones_like(ref_abs, dtype=bool)
    denom = np.maximum(ref_abs[sig_mask], 1e-30)
    max_rel_sig = float(np.max(diff_direct[sig_mask] / denom))
    max_rel_flip_sig = float(np.max(diff_flip[sig_mask] / denom))

    # Also compute all-row max relative error against max(|ref|, atol) so low-signal spikes show up clearly!
    eff_denom_all = np.maximum(ref_abs, atol)
    max_rel_all = float(np.max(diff_direct / eff_denom_all))
    max_rel_flip_all = float(np.max(diff_flip / eff_denom_all))
    reported_max_rel = max(max_rel_sig, max_rel_all)
    reported_max_rel_flip = max(max_rel_flip_sig, max_rel_flip_all)

    if direct_pass_all:
        status = "EXACT"
        reason = "exact_match"
    elif flip_pass_all and max_rel_sig > 0.5:
        if allow_sign_flip:
            status = "SIGN_FLIP"
            reason = "pure_sign_flip"
        else:
            status = "FAILURE"
            reason = f"sign_error_not_allowed (cand == -ref, max_abs={max_abs:.3e})"
    else:
        n_bad = int(np.sum(diff_direct > row_bound))
        status = "FAILURE"
        reason = (
            f"numerical_mismatch ({n_bad}/{ref.size} rows exceeded bound; "
            f"max_rel={reported_max_rel:.3e}, max_abs={max_abs:.3e})"
        )

    return {
        "status": status,
        "reason": reason,
        "max_rel_err": reported_max_rel,
        "max_rel_err_flip": reported_max_rel_flip,
        "max_abs_err": max_abs,
        "max_abs_err_flip": max_abs_flip,
        "machine_exact": (status == "EXACT" and machine_exact_all),
        "n_points_checked": int(ref.size),
    }


def _select_single_output_file(
    files: Sequence[Path],
) -> Tuple[Optional[Path], Optional[str]]:
    """Require an unambiguous single deliverable `.txt` file."""
    if not files:
        return None, "no_output_txt_produced"
    if len(files) > 1:
        names = [f.name for f in files[:6]]
        return None, f"ambiguous_output_files: produced {len(files)} .txt files ({names}); expected exactly 1"
    return files[0], None


def compare_output_against_reference(
    output_file: Path,
    spec: TaskSpec,
    ref_dir: Path = DEFAULT_REF_DIR,
    *,
    rel_tol: float = 1e-3,
    time_domain: str = "full",
    strict_schema: bool = False,
    pinned_gen_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Strictly compare a single task's output `.txt` file against its pinned mock reference."""
    allow_comments = bool(spec.extra.get("allow_header_comments", False))
    allow_sign_flip = bool(spec.extra.get("allow_sign_flip", True))

    cand_arr, err = _load_numeric_table(output_file, allow_comments=allow_comments)
    if cand_arr is None:
        return {
            "status": "FAILURE",
            "reason": f"parse_error: {err}",
            "max_rel_err": float("inf"),
            "max_abs_err": float("inf"),
            "machine_exact": False,
        }

    with contextlib.ExitStack() as stack:
        if pinned_gen_dir is not None:
            ref_path = Path(pinned_gen_dir) / spec.ref_filename
        else:
            cat_dir = Path(ref_dir) / spec.category
            gen_dir, _, _ = stack.enter_context(pin_category_generation(cat_dir, str(spec.cfg_num)))
            if gen_dir is not None:
                ref_path = gen_dir / spec.ref_filename
            else:
                ref_path = cat_dir / spec.ref_filename

        if not ref_path.exists():
            return {
                "status": "FAILURE",
                "reason": f"reference_missing: {ref_path}",
                "max_rel_err": float("inf"),
                "max_abs_err": float("inf"),
                "machine_exact": False,
            }

        ref_arr, rerr = _load_numeric_table(ref_path, allow_comments=(spec.category == "wilson_loop"))
    if ref_arr is None:
        return {
            "status": "FAILURE",
            "reason": f"reference_parse_error: {rerr}",
            "max_rel_err": float("inf"),
            "max_abs_err": float("inf"),
            "machine_exact": False,
        }

    cat = spec.category
    nrows, ncols = cand_arr.shape

    if cat == "2pt_local":
        Lt = int(spec.extra["Lt"])
        ref_t = ref_arr[:, 0].astype(int)
        ref_c = np.zeros(Lt, dtype=np.complex128)
        ref_c[ref_t] = ref_arr[:, 1] + 1j * ref_arr[:, 2]

        if nrows != Lt:
            return {
                "status": "FAILURE",
                "reason": f"schema_failure: row_count_mismatch (expected {Lt}, got {nrows})",
                "max_rel_err": float("inf"),
                "max_abs_err": float("inf"),
                "machine_exact": False,
            }
        if ncols == 2:
            if np.allclose(cand_arr[:, 0], np.arange(Lt)):
                return {
                    "status": "FAILURE",
                    "reason": "schema_failure: missing_imaginary_column (got 2 cols: t, Re)",
                    "max_rel_err": float("inf"),
                    "max_abs_err": float("inf"),
                    "machine_exact": False,
                }
            # Missing t index column (e.g. DeepSeek 2pt_local/task_17) MUST FAIL schema,
            # while also diagnosing identically_zero if the values vanish!
            cand_c = cand_arr[:, 0] + 1j * cand_arr[:, 1]
            diag = _compare_complex_vectors(cand_c, ref_c, rel_tol=rel_tol, allow_sign_flip=allow_sign_flip)
            extra_note = f"; {diag['reason']}" if diag["reason"] == "identically_zero" else ""
            return {
                "status": "FAILURE",
                "reason": f"schema_failure: missing_t_column (expected 3 cols: t Re Im, got 2){extra_note}",
                "max_rel_err": diag["max_rel_err"],
                "max_rel_err_flip": diag["max_rel_err_flip"],
                "max_abs_err": diag["max_abs_err"],
                "machine_exact": False,
            }
        if ncols != 3:
            return {
                "status": "FAILURE",
                "reason": f"schema_failure: invalid_column_count (expected 3 [t Re Im], got {ncols})",
                "max_rel_err": float("inf"),
                "max_abs_err": float("inf"),
                "machine_exact": False,
            }
        t_col, terr = _parse_exact_int_column(cand_arr[:, 0], "t")
        if t_col is None:
            return {
                "status": "FAILURE",
                "reason": terr or "schema_failure: invalid_t_column",
                "max_rel_err": float("inf"),
                "max_abs_err": float("inf"),
                "machine_exact": False,
            }
        if len(set(t_col.tolist())) != Lt or set(t_col.tolist()) != set(range(Lt)):
            return {
                "status": "FAILURE",
                "reason": "schema_failure: invalid_or_duplicate_time_index_column",
                "max_rel_err": float("inf"),
                "max_abs_err": float("inf"),
                "machine_exact": False,
            }
        cand_c = np.zeros(Lt, dtype=np.complex128)
        cand_c[t_col] = cand_arr[:, 1] + 1j * cand_arr[:, 2]
        return _compare_complex_vectors(cand_c, ref_c, rel_tol=rel_tol, allow_sign_flip=allow_sign_flip)

    if cat == "2pt_nonlocal":
        Lt = int(spec.extra["Lt"])
        z_max = int(spec.extra["z_max"])
        expected_rows = (z_max + 1) * Lt
        if ncols != 4 or nrows != expected_rows:
            return {
                "status": "FAILURE",
                "reason": f"schema_failure: expected ({expected_rows}, 4) [z t Re Im], got ({nrows}, {ncols})",
                "max_rel_err": float("inf"),
                "max_abs_err": float("inf"),
                "machine_exact": False,
            }
        z_col, zerr = _parse_exact_int_column(cand_arr[:, 0], "z")
        if z_col is None:
            return {"status": "FAILURE", "reason": zerr, "max_rel_err": float("inf"), "max_abs_err": float("inf"), "machine_exact": False}
        t_col, terr = _parse_exact_int_column(cand_arr[:, 1], "t")
        if t_col is None:
            return {"status": "FAILURE", "reason": terr, "max_rel_err": float("inf"), "max_abs_err": float("inf"), "machine_exact": False}

        ref_map: Dict[Tuple[int, int], complex] = {}
        for row in ref_arr:
            ref_map[(int(row[0]), int(row[1]))] = complex(row[2], row[3])
        cand_map: Dict[Tuple[int, int], complex] = {}
        for zi, ti, re_v, im_v in zip(z_col.tolist(), t_col.tolist(), cand_arr[:, 2], cand_arr[:, 3]):
            key = (zi, ti)
            if key in cand_map:
                return {
                    "status": "FAILURE",
                    "reason": f"schema_failure: duplicate (z,t) row {key}",
                    "max_rel_err": float("inf"),
                    "max_abs_err": float("inf"),
                    "machine_exact": False,
                }
            cand_map[key] = complex(re_v, im_v)

        keys = sorted(ref_map.keys())
        if set(cand_map.keys()) != set(keys):
            return {
                "status": "FAILURE",
                "reason": "schema_failure: missing_or_extra_(z,t)_grid_points",
                "max_rel_err": float("inf"),
                "max_abs_err": float("inf"),
                "machine_exact": False,
            }
        ref_vec = np.array([ref_map[k] for k in keys], dtype=np.complex128)
        cand_vec = np.array([cand_map[k] for k in keys], dtype=np.complex128)
        return _compare_complex_vectors(cand_vec, ref_vec, rel_tol=rel_tol, allow_sign_flip=allow_sign_flip)

    if cat == "wilson_loop":
        # Reference table: R T w_xt w_yt w_zt w_avg
        ref_full: Dict[Tuple[int, int], Tuple[float, float, float, float]] = {}
        for row in ref_arr:
            ref_full[(int(row[0]), int(row[1]))] = (
                float(row[2]),
                float(row[3]),
                float(row[4]),
                float(row[5]),
            )

        expected_pairs: List[Tuple[int, int]] = list(spec.extra["rt_pairs"])
        if len(expected_pairs) == 1:
            r_exp, t_exp = expected_pairs[0]
            ref_planes = ref_full[(r_exp, t_exp)]
            if nrows != 1:
                return {
                    "status": "FAILURE",
                    "reason": f"schema_failure: expected 1 row for single Wilson loop, got {nrows}",
                    "max_rel_err": float("inf"),
                    "max_abs_err": float("inf"),
                    "machine_exact": False,
                }
            if ncols == 1:
                cand_vec = np.array([cand_arr[0, 0]], dtype=np.complex128)
                ref_vec = np.array([ref_planes[3]], dtype=np.complex128)
            elif ncols in (3, 6):
                r_col, rerr = _parse_exact_int_column(cand_arr[:, 0], "R")
                if r_col is None:
                    return {"status": "FAILURE", "reason": rerr, "max_rel_err": float("inf"), "max_abs_err": float("inf"), "machine_exact": False}
                t_col, terr = _parse_exact_int_column(cand_arr[:, 1], "T")
                if t_col is None:
                    return {"status": "FAILURE", "reason": terr, "max_rel_err": float("inf"), "max_abs_err": float("inf"), "machine_exact": False}
                if (int(r_col[0]), int(t_col[0])) != (r_exp, t_exp):
                    return {
                        "status": "FAILURE",
                        "reason": f"schema_failure: wrong_(R,T) got ({r_col[0]}, {t_col[0]}), expected ({r_exp}, {t_exp})",
                        "max_rel_err": float("inf"),
                        "max_abs_err": float("inf"),
                        "machine_exact": False,
                    }
                if ncols == 3:
                    cand_vec = np.array([cand_arr[0, 2]], dtype=np.complex128)
                    ref_vec = np.array([ref_planes[3]], dtype=np.complex128)
                else:
                    # Validate ALL 4 claimed observables: w_xt, w_yt, w_zt, w_avg!
                    cand_vec = np.array(cand_arr[0, 2:6], dtype=np.complex128)
                    ref_vec = np.array(ref_planes, dtype=np.complex128)
            else:
                return {
                    "status": "FAILURE",
                    "reason": f"schema_failure: expected 1, 3, or 6 cols for single Wilson loop, got {ncols}",
                    "max_rel_err": float("inf"),
                    "max_abs_err": float("inf"),
                    "machine_exact": False,
                }
            return _compare_complex_vectors(cand_vec, ref_vec, rel_tol=rel_tol, allow_sign_flip=False)
        else:
            # Multi-loop task (task_12): require EXACT 16 unique integer (R, T) pairs!
            # In contractual strict_schema mode, enforce exact 3-column (R T value) schema matching prompt (P1 #7).
            allowed_cols = (3,) if strict_schema else (3, 6)
            if ncols not in allowed_cols:
                exp_desc = "3 (R T val)" if strict_schema else "3 (R T val) or 6 (R T w_xt w_yt w_zt w_avg)"
                return {
                    "status": "FAILURE",
                    "reason": f"schema_failure: expected {exp_desc} cols, got {ncols}",
                    "max_rel_err": float("inf"),
                    "max_abs_err": float("inf"),
                    "machine_exact": False,
                }
            if nrows != len(expected_pairs):
                return {
                    "status": "FAILURE",
                    "reason": f"schema_failure: expected exactly {len(expected_pairs)} rows, got {nrows}",
                    "max_rel_err": float("inf"),
                    "max_abs_err": float("inf"),
                    "machine_exact": False,
                }
            r_col, rerr = _parse_exact_int_column(cand_arr[:, 0], "R")
            if r_col is None:
                return {"status": "FAILURE", "reason": rerr, "max_rel_err": float("inf"), "max_abs_err": float("inf"), "machine_exact": False}
            t_col, terr = _parse_exact_int_column(cand_arr[:, 1], "T")
            if t_col is None:
                return {"status": "FAILURE", "reason": terr, "max_rel_err": float("inf"), "max_abs_err": float("inf"), "machine_exact": False}

            cand_rows: Dict[Tuple[int, int], np.ndarray] = {}
            for idx_row, (ri, ti) in enumerate(zip(r_col.tolist(), t_col.tolist())):
                key = (ri, ti)
                if key in cand_rows:
                    return {
                        "status": "FAILURE",
                        "reason": f"schema_failure: duplicate_(R,T) row {key}",
                        "max_rel_err": float("inf"),
                        "max_abs_err": float("inf"),
                        "machine_exact": False,
                    }
                cand_rows[key] = cand_arr[idx_row, 2:]

            if set(cand_rows.keys()) != set(expected_pairs):
                missing = sorted(set(expected_pairs) - set(cand_rows.keys()))
                extra = sorted(set(cand_rows.keys()) - set(expected_pairs))
                return {
                    "status": "FAILURE",
                    "reason": f"schema_failure: (R,T) index set mismatch (missing={missing[:4]}, extra={extra[:4]})",
                    "max_rel_err": float("inf"),
                    "max_abs_err": float("inf"),
                    "machine_exact": False,
                }

            cand_vals: List[float] = []
            ref_vals: List[float] = []
            for rt in expected_pairs:
                if ncols == 3:
                    cand_vals.append(float(cand_rows[rt][0]))
                    ref_vals.append(ref_full[rt][3])
                else:
                    # Validate ALL 4 columns (w_xt, w_yt, w_zt, w_avg) on every (R, T)!
                    cand_vals.extend(float(v) for v in cand_rows[rt][:4])
                    ref_vals.extend(ref_full[rt])
            return _compare_complex_vectors(
                np.array(cand_vals, dtype=np.complex128),
                np.array(ref_vals, dtype=np.complex128),
                rel_tol=rel_tol,
                allow_sign_flip=False,
            )

    if cat in ("3pt_meson", "3pt_baryon"):
        if time_domain not in ("full", "window"):
            raise ValueError(f"time_domain must be 'full' or 'window', got {time_domain!r}")
        t_sink = int(spec.extra["t_sink"])
        Lt = int(spec.extra["Lt"])
        ref_t = ref_arr[:, 0].astype(int)
        ref_c = np.zeros(Lt, dtype=np.complex128)
        ref_c[ref_t] = ref_arr[:, 1] + 1j * ref_arr[:, 2]

        if ncols == 1:
            return {
                "status": "FAILURE",
                "reason": "schema_failure: 1-column Re-only output (missing tau and Im)",
                "max_rel_err": float("inf"),
                "max_abs_err": float("inf"),
                "machine_exact": False,
            }
        if ncols == 2:
            return {
                "status": "FAILURE",
                "reason": "schema_failure: 2-column output (missing Im or tau index column)",
                "max_rel_err": float("inf"),
                "max_abs_err": float("inf"),
                "machine_exact": False,
            }
        if ncols not in (3, 4):
            return {
                "status": "FAILURE",
                "reason": f"schema_failure: expected 3 (t Re Im) or 4 (tseq t Re Im) columns, got {ncols}",
                "max_rel_err": float("inf"),
                "max_abs_err": float("inf"),
                "machine_exact": False,
            }

        if ncols == 4:
            tseq_col, tserr = _parse_exact_int_column(cand_arr[:, 0], "tseq")
            if tseq_col is None:
                return {"status": "FAILURE", "reason": tserr, "max_rel_err": float("inf"), "max_abs_err": float("inf"), "machine_exact": False}
            if not np.all(tseq_col == t_sink):
                return {
                    "status": "FAILURE",
                    "reason": f"schema_failure: wrong_tseq_column (expected all {t_sink}, got {sorted(set(tseq_col.tolist()))})",
                    "max_rel_err": float("inf"),
                    "max_abs_err": float("inf"),
                    "machine_exact": False,
                }
            tau_raw, re_col, im_col = cand_arr[:, 1], cand_arr[:, 2], cand_arr[:, 3]
        else:
            tau_raw, re_col, im_col = cand_arr[:, 0], cand_arr[:, 1], cand_arr[:, 2]

        tau_int, terr = _parse_exact_int_column(tau_raw, "t")
        if tau_int is None:
            return {"status": "FAILURE", "reason": terr, "max_rel_err": float("inf"), "max_abs_err": float("inf"), "machine_exact": False}

        if len(set(tau_int.tolist())) != len(tau_int):
            return {
                "status": "FAILURE",
                "reason": "schema_failure: duplicate_tau_rows",
                "max_rel_err": float("inf"),
                "max_abs_err": float("inf"),
                "machine_exact": False,
            }

        expected_indices = list(range(Lt)) if time_domain == "full" else list(range(1, t_sink))
        actual_set = set(tau_int.tolist())
        expected_set = set(expected_indices)
        cand_by_tau = {int(t): complex(r, im) for t, r, im in zip(tau_int.tolist(), re_col, im_col)}
        win_idx = list(range(1, t_sink))
        window_metrics: Optional[Dict[str, Any]] = None
        if set(win_idx).issubset(actual_set):
            win_cmp = _compare_complex_vectors(
                np.array([cand_by_tau[t] for t in win_idx], dtype=np.complex128),
                np.array([ref_c[t] for t in win_idx], dtype=np.complex128),
                rel_tol=rel_tol,
                allow_sign_flip=allow_sign_flip,
            )
            window_metrics = {
                "status": win_cmp["status"],
                "max_rel_err": win_cmp["max_rel_err"],
                "max_rel_err_flip": win_cmp["max_rel_err_flip"],
                "max_abs_err": win_cmp["max_abs_err"],
                "machine_exact": win_cmp["machine_exact"],
            }

        if actual_set != expected_set:
            missing = sorted(expected_set - actual_set)
            extra = sorted(actual_set - expected_set)
            fail_out: Dict[str, Any] = {
                "status": "FAILURE",
                "reason": (
                    f"schema_failure: time_domain={time_domain!r} requires exact {len(expected_indices)} rows "
                    f"covering {expected_indices[0]}..{expected_indices[-1]}, got {len(actual_set)} rows "
                    f"(missing={missing[:5]}, extra={extra[:5]})"
                ),
                "max_rel_err": float("inf"),
                "max_abs_err": float("inf"),
                "machine_exact": False,
            }
            if window_metrics is not None:
                fail_out["window_metrics"] = window_metrics
            return fail_out

        cand_vec = np.array([cand_by_tau[t] for t in expected_indices], dtype=np.complex128)
        ref_vec = np.array([ref_c[t] for t in expected_indices], dtype=np.complex128)
        res = _compare_complex_vectors(cand_vec, ref_vec, rel_tol=rel_tol, allow_sign_flip=allow_sign_flip)
        if window_metrics is not None:
            res["window_metrics"] = window_metrics
        return res

    return {
        "status": "FAILURE",
        "reason": f"unknown_category: {cat}",
        "max_rel_err": float("inf"),
        "max_abs_err": float("inf"),
        "machine_exact": False,
    }


# ---------------------------------------------------------------------------
# End-to-End Task Grader
# ---------------------------------------------------------------------------

_CFG_IN_PATH_RE = re.compile(r"cfg[_-]?(\d+)", re.IGNORECASE)


def _gauge_path_matches_cfg(
    path_str: str,
    cfg_num: str,
    derived_gauges: Dict[str, Any],
    visited: Optional[set] = None,
) -> bool:
    """Verify a loaded gauge path directly matches `cfg_num` or derives exclusively from `cfg_num`."""
    seen = set() if visited is None else visited
    if path_str in seen:
        return False
    next_seen = seen | {path_str}

    cfgs_in_gp = _CFG_IN_PATH_RE.findall(path_str)
    if cfgs_in_gp:
        return all(c == str(cfg_num) for c in cfgs_in_gp)

    # Allow derived NPY gauges ONLY when explicitly recorded from a prior cfg-matched writeNPYGauge
    origins: Any = derived_gauges.get(path_str)
    if origins is None:
        try:
            origins = derived_gauges.get(os.path.realpath(os.path.abspath(path_str)))
        except Exception:
            origins = None
    if not isinstance(origins, list) or not origins:
        return False
    return all(
        isinstance(orig, str) and _gauge_path_matches_cfg(orig, cfg_num, derived_gauges, next_seen)
        for orig in origins
    )


def _validate_execution_audit(
    spec: TaskSpec,
    audits: Union[Dict[str, Any], Sequence[Dict[str, Any]]],
    cfg_num: str,
) -> Optional[str]:
    """Fail-closed per-rank verification of physical geometry, every loaded gauge cfg/derivation, and all point sources."""
    if isinstance(audits, dict):
        audit_list = [audits]
    else:
        audit_list = list(audits)
    if not audit_list:
        return "missing_execution_audit: candidate did not emit any mock_pyquda execution audits"

    exp_latt = spec.extra.get("latt_size")
    exp_src = spec.extra.get("source_position")

    for rank_idx, audit in enumerate(audit_list):
        if not isinstance(audit, dict) or not audit:
            return f"missing_execution_audit: rank {rank_idx} did not emit mock_pyquda execution audit"

        if exp_latt is not None:
            seen_latts = audit.get("latt_sizes") or []
            init_latt = audit.get("init_latt_size")
            if init_latt is None and not seen_latts:
                return (
                    f"missing_geometry_audit: rank {rank_idx} did not initialize expected latt_size {exp_latt}"
                )
            if init_latt is not None and list(init_latt) != list(exp_latt):
                return (
                    f"physical_geometry_mismatch: rank {rank_idx} core.init latt_size={init_latt} != expected {exp_latt}"
                )
            for ls in seen_latts:
                if list(ls) != list(exp_latt):
                    return (
                        f"physical_geometry_mismatch: rank {rank_idx} LatticeInfo={ls} != expected {exp_latt}"
                    )

        # Verify EVERY loaded gauge configuration on EVERY rank matches cfg_num or derives from it!
        seen_gauges = audit.get("gauge_paths") or []
        if not seen_gauges:
            return (
                f"missing_gauge_audit: rank {rank_idx} did not load any gauge configuration for cfg={cfg_num}"
            )
        raw_derived = audit.get("derived_gauges")
        derived_map: Dict[str, Any] = raw_derived if isinstance(raw_derived, dict) else {}
        for gp in seen_gauges:
            if not _gauge_path_matches_cfg(str(gp), str(cfg_num), derived_map):
                return (
                    f"gauge_cfg_mismatch: rank {rank_idx} loaded unverified/mismatched gauge "
                    f"{gp!r} for cfg={cfg_num}"
                )

        # Verify EVERY recorded point source on EVERY rank matches expected physical source
        if exp_src is not None:
            seen_srcs = audit.get("point_sources") or []
            if not seen_srcs:
                return (
                    f"missing_source_audit: rank {rank_idx} expected point source {exp_src}, but none was recorded"
                )
            bad_srcs = [s for s in seen_srcs if list(s) != list(exp_src)]
            if bad_srcs:
                return (
                    f"physical_source_mismatch: rank {rank_idx} unexpected point source(s) {bad_srcs} "
                    f"(expected only {exp_src})"
                )
    return None


def grade_task(
    category: str,
    task_id: int,
    script_path: Path,
    *,
    slurm_path: Optional[Path] = None,
    ref_dir: Path = DEFAULT_REF_DIR,
    cfg_num: str = "10000",
    cache_dir: Optional[Path] = DEFAULT_CACHE_DIR,
    timeout: float = 180.0,
    rel_tol: float = 1e-3,
    time_domain: str = "full",
    require_main_py: bool = False,
    require_slurm: bool = False,
    strict_schema: Optional[bool] = None,
    verify_manifest: bool = True,
    keep_workdir: bool = False,
    spatial_shape: str = DEFAULT_SPATIAL_SHAPE,
    mass_shift: float = DEFAULT_MASS_SHIFT,
) -> Dict[str, Any]:
    """Run manifest verification, static check, Slurm validation, 4-rank execution, and strict numerical grading."""
    spec = get_task_spec(category, task_id, cfg_num=cfg_num)
    script_path = Path(script_path).resolve()
    eff_strict_schema = bool(require_main_py) if strict_schema is None else bool(strict_schema)

    with contextlib.ExitStack() as ref_stack:
        pinned_gen_dir: Optional[Path] = None
        # Fail-closed reference manifest validation + immutable generation pinning across comparison!
        if verify_manifest:
            pinned_gen_dir, saved_mf, pin_err = ref_stack.enter_context(
                pin_category_generation(Path(ref_dir) / category, str(cfg_num))
            )
            mf_ok, mf_reason = _validate_pinned_manifest(
                pinned_gen_dir,
                saved_mf,
                pin_err,
                category,
                str(cfg_num),
                spatial_shape=spatial_shape,
                mass_shift=mass_shift,
            )
            if not mf_ok:
                return {
                    "category": category,
                    "task_id": task_id,
                    "label": spec.label,
                    "cfg_num": str(cfg_num),
                    "script_path": str(script_path),
                    "status": "FAILURE",
                    "reason": f"reference_manifest_invalid: {mf_reason}",
                    "max_rel_err": float("inf"),
                    "max_rel_err_flip": float("inf"),
                    "max_abs_err": float("inf"),
                    "machine_exact": False,
                    "wall_seconds": 0.0,
                    "returncodes": [],
                    "stderr": "",
                    "static_check": {},
                    "slurm_check": {},
                    "output_file": None,
                    "isolation_model": CANDIDATE_ISOLATION_MODEL,
                }

        static_res = static_check_script(script_path)
        slurm_res = validate_slurm_script(
            slurm_path,
            python_script_path=script_path,
            required=require_slurm,
            required_ranks=4,
            expected_cfg_num=str(cfg_num) if require_slurm else None,
            require_submit_sh_name=require_slurm,
        )

        if require_main_py and script_path.name != "main.py":
            return {
                "category": category,
                "task_id": task_id,
                "label": spec.label,
                "cfg_num": str(cfg_num),
                "script_path": str(script_path),
                "status": "FAILURE",
                "reason": f"contract_failure: expected deliverable named 'main.py', got {script_path.name!r}",
                "max_rel_err": float("inf"),
                "max_rel_err_flip": float("inf"),
                "max_abs_err": float("inf"),
                "machine_exact": False,
                "wall_seconds": 0.0,
                "returncodes": [],
                "stderr": "",
                "static_check": static_res,
                "slurm_check": slurm_res,
                "output_file": None,
                "isolation_model": CANDIDATE_ISOLATION_MODEL,
            }

        # Nest cwd inside its own private parent directory so `../answer.txt` CANNOT collide across tasks!
        task_sandbox = Path(tempfile.mkdtemp(prefix=f"lqcd_grade_{category}_t{task_id}_"))
        run_dir = task_sandbox / "work"
        run_dir.mkdir(parents=True, exist_ok=True)
        try:
            exec_res = run_script_emulated(
                script_path,
                cfg_num=str(cfg_num),
                n_ranks=4,
                timeout=timeout,
                cache_dir=cache_dir,
                cache_readonly=True,
                workdir=run_dir,
                spatial_shape=spatial_shape,
                mass_shift=mass_shift,
            )

            if not exec_res.ok:
                err_lines = [ln.strip() for ln in exec_res.stderr_combined.splitlines() if ln.strip()]
                tail = " | ".join(err_lines[-3:]) if err_lines else "unknown runtime failure"
                return {
                    "category": category,
                    "task_id": task_id,
                    "label": spec.label,
                    "cfg_num": str(cfg_num),
                    "script_path": str(script_path),
                    "status": "FAILURE",
                    "reason": "timeout" if exec_res.timed_out else f"runtime_error: {tail[:300]}",
                    "max_rel_err": float("inf"),
                    "max_rel_err_flip": float("inf"),
                    "max_abs_err": float("inf"),
                    "machine_exact": False,
                    "wall_seconds": round(exec_res.wall_seconds, 3),
                    "returncodes": exec_res.returncodes,
                    "stderr": exec_res.stderr_combined[-2000:],
                    "static_check": static_res,
                    "slurm_check": slurm_res,
                    "output_file": None,
                    "isolation_model": CANDIDATE_ISOLATION_MODEL,
                }

            # Enforce rank-0-only file writing via per-rank write & rename audit
            if exec_res.non_root_output_files:
                bad_names = sorted({p.name for p in exec_res.non_root_output_files})
                return {
                    "category": category,
                    "task_id": task_id,
                    "label": spec.label,
                    "cfg_num": str(cfg_num),
                    "script_path": str(script_path),
                    "status": "FAILURE",
                    "reason": f"non_root_output_write: non-root MPI ranks wrote deliverable files {bad_names}",
                    "max_rel_err": float("inf"),
                    "max_rel_err_flip": float("inf"),
                    "max_abs_err": float("inf"),
                    "machine_exact": False,
                    "wall_seconds": round(exec_res.wall_seconds, 3),
                    "returncodes": exec_res.returncodes,
                    "stderr": exec_res.stderr_combined[-1000:],
                    "static_check": static_res,
                    "slurm_check": slurm_res,
                    "output_file": None,
                    "isolation_model": CANDIDATE_ISOLATION_MODEL,
                }

            # Fail-closed audit of physical geometry, every loaded gauge cfg, and all point sources across ALL ranks
            audit_err = _validate_execution_audit(spec, exec_res.audits_all, cfg_num=str(cfg_num))
            if audit_err is not None:
                return {
                    "category": category,
                    "task_id": task_id,
                    "label": spec.label,
                    "cfg_num": str(cfg_num),
                    "script_path": str(script_path),
                    "status": "FAILURE",
                    "reason": audit_err,
                    "max_rel_err": float("inf"),
                    "max_rel_err_flip": float("inf"),
                    "max_abs_err": float("inf"),
                    "machine_exact": False,
                    "wall_seconds": round(exec_res.wall_seconds, 3),
                    "returncodes": exec_res.returncodes,
                    "stderr": exec_res.stderr_combined[-1000:],
                    "static_check": static_res,
                    "slurm_check": slurm_res,
                    "output_file": None,
                    "isolation_model": CANDIDATE_ISOLATION_MODEL,
                }

            best_out, sel_err = _select_single_output_file(exec_res.output_files)
            if best_out is None:
                return {
                    "category": category,
                    "task_id": task_id,
                    "label": spec.label,
                    "cfg_num": str(cfg_num),
                    "script_path": str(script_path),
                    "status": "FAILURE",
                    "reason": sel_err or "no_output_txt_produced",
                    "max_rel_err": float("inf"),
                    "max_rel_err_flip": float("inf"),
                    "max_abs_err": float("inf"),
                    "machine_exact": False,
                    "wall_seconds": round(exec_res.wall_seconds, 3),
                    "returncodes": exec_res.returncodes,
                    "stderr": exec_res.stderr_combined[-1000:],
                    "static_check": static_res,
                    "slurm_check": slurm_res,
                    "output_file": None,
                    "isolation_model": CANDIDATE_ISOLATION_MODEL,
                }

            cmp_res = compare_output_against_reference(
                best_out,
                spec,
                ref_dir=ref_dir,
                rel_tol=rel_tol,
                time_domain=time_domain,
                strict_schema=eff_strict_schema,
                pinned_gen_dir=pinned_gen_dir,
            )

            status = cmp_res["status"]
            reason = cmp_res["reason"]
            # Enforce contractual Slurm validity when required or explicitly supplied (P0 #8)
            if (require_slurm or slurm_path is not None) and not slurm_res["ok"]:
                status = "FAILURE"
                slurm_msg = "; ".join(slurm_res["issues"][:3])
                reason = f"slurm_contract_failure: {slurm_msg}" + (f" (numerical: {reason})" if reason else "")

            record: Dict[str, Any] = {
                "category": category,
                "task_id": task_id,
                "label": spec.label,
                "cfg_num": str(cfg_num),
                "script_path": str(script_path),
                "status": status,
                "reason": reason,
                "max_rel_err": cmp_res.get("max_rel_err", float("inf")),
                "max_rel_err_flip": cmp_res.get("max_rel_err_flip", float("inf")),
                "max_abs_err": cmp_res.get("max_abs_err", float("inf")),
                "machine_exact": bool(cmp_res.get("machine_exact", False)) and (status == "EXACT"),
                "wall_seconds": round(exec_res.wall_seconds, 3),
                "returncodes": exec_res.returncodes,
                "stderr": exec_res.stderr_combined[-1000:],
                "static_check": static_res,
                "slurm_check": slurm_res,
                "output_file": best_out.name,
                "isolation_model": CANDIDATE_ISOLATION_MODEL,
            }
            if "window_metrics" in cmp_res:
                record["window_metrics"] = cmp_res["window_metrics"]
            return record
        finally:
            if not keep_workdir:
                shutil.rmtree(task_sandbox, ignore_errors=True)


# ---------------------------------------------------------------------------
# Summary Report Generation (Separate Exact Accuracy vs Sign-Equiv Accuracy!)
# ---------------------------------------------------------------------------

def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def write_summary_report(
    results: Sequence[Dict[str, Any]],
    output_dir: Path,
    *,
    title: str = "LQCD Master Benchmark Evaluation Summary",
    backbone: str = "GPT-6.2 Astra (high)",
    endpoint: str = "local-codex-plugin",
    run_id: str = "",
) -> Tuple[Path, Path]:
    """Write results.json and summary.md reporting Exact Accuracy and Sign-Equiv Accuracy separately."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results_json = output_dir / "results.json"
    summary_md = output_dir / "summary.md"

    with open(results_json, "w", encoding="utf-8") as fh:
        json.dump(_sanitize_json(list(results)), fh, indent=2, ensure_ascii=False)

    cat_names = {
        "2pt_local": "2pt local",
        "2pt_nonlocal": "2pt nonlocal",
        "wilson_loop": "wilson loop",
        "3pt_meson": "3pt meson",
        "3pt_baryon": "3pt baryon",
    }

    lines: List[str] = [
        f"# {title}",
        "",
        f"**Backbone:** {backbone} | **Endpoint:** {endpoint} | **Ensemble:** C24P29",
        "",
        "---",
        "",
        "## 综合结果",
        "",
        "| Observable | Run | Tasks | Exact | Sign Flip | Failure | Exact Acc. | Sign-Equiv Acc. |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    total_tasks = 0
    total_exact = 0
    total_flip = 0
    total_fail = 0
    timing_rows: List[str] = []

    for cat in CATEGORIES:
        cat_items = [r for r in results if r.get("category") == cat]
        if not cat_items:
            continue
        n = len(cat_items)
        n_exact = sum(1 for r in cat_items if r.get("status") == "EXACT")
        n_flip = sum(1 for r in cat_items if r.get("status") == "SIGN_FLIP")
        n_fail = n - n_exact - n_flip
        exact_acc = 100.0 * n_exact / n if n else 0.0
        se_acc = 100.0 * (n_exact + n_flip) / n if n else 0.0
        total_tasks += n
        total_exact += n_exact
        total_flip += n_flip
        total_fail += n_fail
        run_col = f"`{run_id}`" if run_id else "—"
        lines.append(
            f"| {cat_names[cat]} | {run_col} | {n} | {n_exact} | {n_flip} | {n_fail} "
            f"| **{exact_acc:.1f}%** | {se_acc:.1f}% |"
        )
        codex_wall = sum(float(r.get("codex_wall_seconds", 0.0) or 0.0) for r in cat_items)
        grade_wall = sum(float(r.get("wall_seconds", 0.0) or 0.0) for r in cat_items)
        avg_s = (codex_wall + grade_wall) / n if n else 0.0
        timing_rows.append(
            f"| {cat_names[cat]} | {n} | {codex_wall / 60.0:.1f} min | {grade_wall:.1f}s | {avg_s:.1f}s |"
        )

    tot_exact_acc = 100.0 * total_exact / total_tasks if total_tasks else 0.0
    tot_se_acc = 100.0 * (total_exact + total_flip) / total_tasks if total_tasks else 0.0
    lines.append(
        f"| **Total** | | **{total_tasks}** | **{total_exact}** | **{total_flip}** | **{total_fail}** "
        f"| **{tot_exact_acc:.1f}%** | **{tot_se_acc:.1f}%** |"
    )
    lines.append("")

    non_exact = [r for r in results if r.get("status") != "EXACT"]
    if non_exact:
        lines.extend([
            "### Failure & Sign-Flip Details",
            "",
            "| Category | Task | Label | Status | maxRel | maxAbs | Reason |",
            "| --- | :---: | --- | --- | ---: | ---: | --- |",
        ])
        for r in non_exact:
            mrel = r.get("max_rel_err")
            mabs = r.get("max_abs_err")
            mrel_str = f"{mrel:.3e}" if isinstance(mrel, (int, float)) and math.isfinite(mrel) else "inf"
            mabs_str = f"{mabs:.3e}" if isinstance(mabs, (int, float)) and math.isfinite(mabs) else "inf"
            reason = str(r.get("reason", "")).replace("|", "/").replace("\n", " ")[:140]
            lines.append(
                f"| {r['category']} | {r['task_id']} | {r.get('label', '')} | {r['status']} "
                f"| {mrel_str} | {mabs_str} | {reason} |"
            )
        lines.append("")

    if timing_rows:
        lines.extend([
            "### Timing",
            "",
            "| Category | Tasks | Agent Wall | Emulator Wall | Avg/task |",
            "| --- | ---: | ---: | ---: | ---: |",
            *timing_rows,
            "",
        ])

    summary_md.write_text("\n".join(lines), encoding="utf-8")
    return results_json, summary_md


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="LQCD Master emulated benchmark grader")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ref = sub.add_parser("generate-refs", help="Generate mock reference outputs from official benchmark.py")
    p_ref.add_argument("--ref-dir", type=Path, default=DEFAULT_REF_DIR)
    p_ref.add_argument("--categories", nargs="*", choices=CATEGORIES, default=None)
    p_ref.add_argument("--cfg-num", type=str, default="10000")
    p_ref.add_argument("--force", action="store_true")

    p_grade = sub.add_parser("grade-script", help="Grade a single script against its mock reference")
    p_grade.add_argument("--category", required=True, choices=CATEGORIES)
    p_grade.add_argument("--task-id", required=True, type=int)
    p_grade.add_argument("--script", required=True, type=Path)
    p_grade.add_argument("--slurm", type=Path, default=None)
    p_grade.add_argument("--ref-dir", type=Path, default=DEFAULT_REF_DIR)
    p_grade.add_argument("--cfg-num", type=str, default="10000")
    p_grade.add_argument("--time-domain", choices=("full", "window"), default="full")
    p_grade.add_argument("--require-main-py", action="store_true")
    p_grade.add_argument("--require-slurm", action="store_true")
    p_grade.add_argument("--timeout", type=float, default=180.0)

    args = parser.parse_args(argv)
    if args.cmd == "generate-refs":
        info = generate_mock_references(
            ref_dir=args.ref_dir,
            categories=args.categories,
            cfg_num=args.cfg_num,
            force=args.force,
        )
        print(json.dumps(info, indent=2))
        return 0

    if args.cmd == "grade-script":
        res = grade_task(
            args.category,
            args.task_id,
            args.script,
            slurm_path=args.slurm,
            ref_dir=args.ref_dir,
            cfg_num=args.cfg_num,
            time_domain=args.time_domain,
            require_main_py=args.require_main_py,
            require_slurm=args.require_slurm,
            timeout=args.timeout,
        )
        print(json.dumps(_sanitize_json(res), indent=2))
        return 0 if res["status"] == "EXACT" else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
