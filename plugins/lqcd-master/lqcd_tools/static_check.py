"""Static analyzer & domain validator for PyQUDA LQCD scripts and Slurm jobs.

Checks performed:
  1. Full lexical-scope AST recursion into FunctionDef, AsyncFunctionDef, ClassDef,
     and Lambda bodies; signature-accurate builtin checks (honoring shadowing and kwargs).
  2. PyQUDA API & physics domain checks:
     - `pyquda_plugins.pycontract` circular import ban
     - `from pyquda_utils import X/Y/Z/T` wrong import path
     - `core.init(grid_size, latt_size)` argument-order role check
     - `gamma.gamma(mask)` range 0..15, unambiguous named masks (`G5=15`, `Gt=8`, `Gx=1`,
       `Gy=2`, `Gz=4`), and `gamma.gamma(3)` in spatial vector lists/loops
     - Operand-aware CuPy vs host `contract()` inference; CuPy `.get()` / `arrayAsNumpy(..., backend=...)`
       enforcement on `core.gatherLattice`, `np.einsum`, `np.asarray`, `np.array`
     - `inv_param.true_res` array truthiness & comparison checks (distinguishing scalar
       reductions `max`/`np.max`/`np.all`/integer indexing from raw arrays/slices, and
       catching bare `if p.true_res:`)
     - `latt_size[3]` vs local `latt_info.Lt` in GPU allocations when `grid_size[3] > 1`
     - Strict `ensemble_preset` validation (rejecting unknown explicit presets) + valence
       mass verification for `m_l, m_s, m_c, m_b` (with specific sea-mass diagnostic)
     - Recognized 3pt dagger operand checks (meson 3pt ONE dagger: NO dagger on `B`, MUST
       dagger `prop_seq` or `prop_fwd`; baryon 3pt TWO daggers: MUST dagger both `B` & `prop_seq`)
     - Multi-rank `core.gatherLattice` enforcement when `prod(grid_size) > 1`
     - Per-gauge, lexical-order `covDev` / `loadGauge` / `use()` tracking & `gatherLattice`
       outside `use()`/`useGauge()`
     - `gauge.loop()` 4-group & 4-weight requirement; pure-gauge `wilson_loop` constraints
     - Einsum subscript parsing: operand count, output-label membership & uniqueness,
       plus verbatim AST `expected_einsum_substrings` verification
     - AST-tracked `np.savetxt` output schema validation (Re + Im + index columns,
       unaffected by `.imag` appearing in comments!)
  3. Slurm shell validation: `bash -n`, tokenized `#SBATCH` options (both `--opt=val`
     and `--opt val`), multi-launch rank verification, and cross-file `prod(grid_size)` check.
"""

from __future__ import annotations

import ast
import builtins
import importlib
import inspect
import math
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .presets import extract_sea_strange_mass, load_all_presets, validate_workspace_root

_MISSING = object()

_PYQUDA_ALIAS_TO_MODULE = {
    "core": "pyquda_utils.core",
    "io": "pyquda_utils.io",
    "source": "pyquda_utils.source",
    "phase": "pyquda_utils.phase",
    "phase_v2": "pyquda_utils.phase_v2",
    "gamma": "pyquda_utils.gamma",
    "pyquda": "pyquda",
}

_PATH_PARAMETER_NAMES = frozenset(
    {
        "resource_path",
        "path",
        "cfg_path",
        "gauge_path",
        "output_path",
        "cache_path",
        "tunecache",
        "quda_resource_path",
    }
)

_CORRELATOR_TASK_TYPES = frozenset(
    {"2pt_local", "2pt_nonlocal", "3pt_meson", "3pt_baryon", "multi_hadron_2pt"}
)

_FLAVOR_MASS_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("light", re.compile(r"^(?:m_?[lud]|mass_?[lud]|light_?mass|m_light)$", re.IGNORECASE)),
    ("strange", re.compile(r"^(?:m_?s|mass_?s|strange_?mass|ms_val|m_strange)$", re.IGNORECASE)),
    ("charm", re.compile(r"^(?:m_?c|mass_?c|charm_?mass|m_charm)$", re.IGNORECASE)),
    ("bottom", re.compile(r"^(?:m_?b|mass_?b|bottom_?mass|m_bottom)$", re.IGNORECASE)),
]
_DIRAC_FLAVOR_RE = re.compile(r"^dirac_([ludscb])$", re.IGNORECASE)
_HEAVY_TOL_VAR_RE = re.compile(r"^(?:tol_?[cb]|charm_?tol|bottom_?tol)$", re.IGNORECASE)

# Unambiguous named gamma variables -> required DeGrand-Rossi bitmask
_NAMED_GAMMA_MASKS: list[tuple[re.Pattern[str], int, str]] = [
    (re.compile(r"^(?:g_?0|gamma_?0|i4)$", re.IGNORECASE), 0, "I4/gamma_0"),
    (re.compile(r"^(?:g_?x|g1|gamma_?x|gamma_?1)$", re.IGNORECASE), 1, "gamma_x"),
    (re.compile(r"^(?:g_?y|g2|gamma_?y|gamma_?2)$", re.IGNORECASE), 2, "gamma_y"),
    (re.compile(r"^(?:g_?z|g3|gamma_?z|gamma_?3)$", re.IGNORECASE), 4, "gamma_z"),
    (re.compile(r"^(?:g_?t|g4|gamma_?t|gamma_?4)$", re.IGNORECASE), 8, "gamma_t"),
    (re.compile(r"^(?:g_?5|gamma_?5)$", re.IGNORECASE), 15, "gamma_5"),
    (re.compile(r"^cmat$", re.IGNORECASE), 10, "Cmat (= gamma_y @ gamma_t)"),
    (re.compile(r"^cg5$", re.IGNORECASE), 5, "Cg5 (= C @ gamma_5)"),
    (re.compile(r"^cg1$", re.IGNORECASE), 11, "Cg1 (= C @ gamma_x)"),
    (re.compile(r"^(?:gxg5|g1g5)$", re.IGNORECASE), 14, "GxG5 (= gamma_x @ gamma_5)"),
]


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


_LATT_INFO_BAD_GRID_ATTRS: dict[str, tuple[str, int]] = {
    "gx": ("grid_coord", 0),
    "gy": ("grid_coord", 1),
    "gz": ("grid_coord", 2),
    "gt": ("grid_coord", 3),
    "Gx": ("grid_size", 0),
    "Gy": ("grid_size", 1),
    "Gz": ("grid_size", 2),
    "Gt": ("grid_size", 3),
}


def verify_lqcd_script(
    *,
    main_program: str | None = None,
    main_program_path: str | None = None,
    test_submit_script: str | None = None,
    test_submit_script_path: str | None = None,
    full_submit_script: str | None = None,
    full_submit_script_path: str | None = None,
    task_type: str | None = None,
    ensemble_preset: str | None = None,
    expected_einsum_substrings: list[str] | None = None,
    presets_path: str | None = None,
    workspace_root: str | None = None,
) -> dict[str, Any]:
    """Comprehensive static verification of LQCD Python and/or Slurm scripts."""
    if (
        main_program is None
        and not main_program_path
        and test_submit_script is None
        and not test_submit_script_path
        and full_submit_script is None
        and not full_submit_script_path
    ):
        return {
            "ok": False,
            "path": None,
            "errors": [
                "verify_lqcd_script requires at least one of main_program, main_program_path, "
                "test_submit_script, test_submit_script_path, full_submit_script, or full_submit_script_path."
            ],
            "main_errors": [
                "verify_lqcd_script requires at least one script input."
            ],
            "test_sh_errors": [],
            "full_sh_errors": [],
            "cross_errors": [],
            "warnings": [],
            "metadata": {},
        }

    for inline_val, path_val, inline_name, path_name, err_bucket in (
        (main_program, main_program_path, "main_program", "main_program_path", "main_errors"),
        (test_submit_script, test_submit_script_path, "test_submit_script", "test_submit_script_path", "test_sh_errors"),
        (full_submit_script, full_submit_script_path, "full_submit_script", "full_submit_script_path", "full_sh_errors"),
    ):
        if inline_val is not None and path_val:
            msg = f"Provide either {inline_name} or {path_name}, not both."
            res: dict[str, Any] = {
                "ok": False,
                "path": None,
                "errors": [msg],
                "main_errors": [],
                "test_sh_errors": [],
                "full_sh_errors": [],
                "cross_errors": [],
                "warnings": [],
                "metadata": {},
            }
            res[err_bucket] = [msg]
            return res

    try:
        ws_path = validate_workspace_root(workspace_root)
    except ValueError as exc:
        return {
            "ok": False,
            "path": None,
            "errors": [str(exc)],
            "main_errors": [str(exc)],
            "test_sh_errors": [],
            "full_sh_errors": [],
            "cross_errors": [],
            "warnings": [],
            "metadata": {},
        }

    def _resolve_and_read(raw_path: str, *, field_name: str, err_bucket: str) -> tuple[str | None, str | None, dict[str, Any] | None]:
        raw_p = Path(os.path.expanduser(str(raw_path).strip()))
        if not raw_p.is_absolute() and ws_path is not None:
            p = (ws_path / raw_p).resolve()
        else:
            p = raw_p.resolve()
        p_str = str(p)
        if not p.is_file():
            msg = f"{field_name} not found: {p}"
            err_res: dict[str, Any] = {
                "ok": False,
                "path": p_str if err_bucket == "main_errors" else None,
                "errors": [msg],
                "main_errors": [],
                "test_sh_errors": [],
                "full_sh_errors": [],
                "cross_errors": [],
                "warnings": [],
                "metadata": {},
            }
            err_res[err_bucket] = [msg]
            return None, p_str, err_res
        try:
            content = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            msg = f"Failed to read {field_name} ({p}): {exc}"
            err_res = {
                "ok": False,
                "path": p_str if err_bucket == "main_errors" else None,
                "errors": [msg],
                "main_errors": [],
                "test_sh_errors": [],
                "full_sh_errors": [],
                "cross_errors": [],
                "warnings": [],
                "metadata": {},
            }
            err_res[err_bucket] = [msg]
            return None, p_str, err_res
        return content, p_str, None

    source_code = main_program
    resolved_path: str | None = None
    if source_code is None and main_program_path:
        source_code, resolved_path, err_resp = _resolve_and_read(
            main_program_path, field_name="main_program_path", err_bucket="main_errors"
        )
        if err_resp is not None:
            return err_resp

    test_sh_source = test_submit_script
    resolved_test_sh_path: str | None = None
    if test_sh_source is None and test_submit_script_path:
        test_sh_source, resolved_test_sh_path, err_resp = _resolve_and_read(
            test_submit_script_path, field_name="test_submit_script_path", err_bucket="test_sh_errors"
        )
        if err_resp is not None:
            return err_resp

    full_sh_source = full_submit_script
    resolved_full_sh_path: str | None = None
    if full_sh_source is None and full_submit_script_path:
        full_sh_source, resolved_full_sh_path, err_resp = _resolve_and_read(
            full_submit_script_path, field_name="full_submit_script_path", err_bucket="full_sh_errors"
        )
        if err_resp is not None:
            return err_resp

    presets: dict[str, dict[str, Any]] = {}
    try:
        presets, _ = load_all_presets(presets_path, workspace_root=workspace_root)
    except Exception:
        presets = {}

    main_errors: list[str] = []
    test_sh_errors: list[str] = []
    full_sh_errors: list[str] = []
    cross_errors: list[str] = []
    warnings: list[str] = []
    extracted_info: dict[str, Any] = {}

    # Reject unknown explicitly requested ensemble_preset immediately
    resolved_explicit_preset: str | None = None
    if ensemble_preset is not None and str(ensemble_preset).strip():
        req_preset = str(ensemble_preset).strip()
        matched_key = next((k for k in presets if k.lower() == req_preset.lower()), None)
        if matched_key is None:
            cross_errors.append(
                f"Unknown ensemble_preset {req_preset!r}. Available presets: {list(presets.keys())}"
            )
        else:
            resolved_explicit_preset = matched_key

    if source_code is not None:
        py_rep = analyze_python_static(source_code)
        main_errors.extend(py_rep["errors"])

        dom_rep = analyze_pyquda_usage(
            source_code,
            task_type=task_type,
            ensemble_preset=resolved_explicit_preset,
            expected_einsum_substrings=expected_einsum_substrings,
            presets_path=presets_path,
            workspace_root=workspace_root,
            _strict_unknown_preset=False,  # already reported cleanly in cross_errors
        )
        main_errors.extend(dom_rep["errors"])
        warnings.extend(dom_rep["warnings"])
        extracted_info = dom_rep.get("metadata", {})

    test_meta: dict[str, Any] = {}
    full_meta: dict[str, Any] = {}

    if test_sh_source is not None:
        t_rep = analyze_shell_static(test_sh_source, script_name="submit_test.sh")
        test_sh_errors.extend(t_rep["errors"])
        warnings.extend(t_rep.get("warnings", []))
        test_meta = t_rep.get("metadata", {})
        if resolved_test_sh_path is not None:
            test_meta["path"] = resolved_test_sh_path

    if full_sh_source is not None:
        f_rep = analyze_shell_static(full_sh_source, script_name="submit_full.sh")
        full_sh_errors.extend(f_rep["errors"])
        warnings.extend(f_rep.get("warnings", []))
        full_meta = f_rep.get("metadata", {})
        if resolved_full_sh_path is not None:
            full_meta["path"] = resolved_full_sh_path

    # Cross-file MPI / grid_size / preset reconciliation
    grid_size = extracted_info.get("grid_size")
    latt_size = extracted_info.get("latt_size")
    grid_mpi = math.prod(grid_size) if isinstance(grid_size, list) and len(grid_size) == 4 else None

    # Validate grid_size divisibility & PyQUDA checkerboard even local Lx against known dimensions
    active_dims: list[int] | None = None
    if isinstance(latt_size, list) and len(latt_size) == 4:
        active_dims = [int(x) for x in latt_size]
    elif resolved_explicit_preset and resolved_explicit_preset in presets:
        pd = presets[resolved_explicit_preset].get("dimensions")
        if isinstance(pd, list) and len(pd) == 4:
            active_dims = [int(x) for x in pd]

    if isinstance(grid_size, list) and len(grid_size) == 4 and active_dims is not None:
        if any(g <= 0 for g in grid_size):
            main_errors.append(f"main.py grid_size={grid_size} must contain 4 positive integers.")
        else:
            for axis_name, l_dim, g_dim in zip(("Lx", "Ly", "Lz", "Lt"), active_dims, grid_size):
                if l_dim % g_dim != 0:
                    main_errors.append(
                        f"main.py grid_size={grid_size} does not evenly divide lattice dimensions={active_dims} "
                        f"along {axis_name} ({l_dim} % {g_dim} != 0)."
                    )
            if active_dims[0] % grid_size[0] == 0 and (active_dims[0] // grid_size[0]) % 2 != 0:
                main_errors.append(
                    f"main.py grid_size={grid_size} yields odd local Lx={active_dims[0] // grid_size[0]} "
                    f"for Lx={active_dims[0]}; PyQUDA even/odd checkerboard layout requires even local Lx."
                )

    for sname, smeta in (("submit_test.sh", test_meta), ("submit_full.sh", full_meta)):
        if not smeta:
            continue
        sh_mpi = smeta.get("effective_mpi")
        if grid_mpi is not None and sh_mpi is not None and grid_mpi != sh_mpi:
            cross_errors.append(
                f"{sname}: MPI rank count ({sh_mpi}) does not match main.py grid_size={grid_size} "
                f"(prod={grid_mpi}). Reconcile nodes/ntasks_per_node/-n/mpirun with process_grid."
            )

    if resolved_explicit_preset and resolved_explicit_preset in presets:
        matched = presets[resolved_explicit_preset]
        preset_dims = matched.get("dimensions")
        preset_mpi = matched.get("mpi_num")
        if isinstance(latt_size, list) and isinstance(preset_dims, list) and latt_size != [int(x) for x in preset_dims]:
            cross_errors.append(
                f"main.py latt_size={latt_size} does not match preset {resolved_explicit_preset} dimensions={preset_dims}."
            )
        cb_vol: int | None = None
        if isinstance(preset_dims, list) and len(preset_dims) == 4 and int(preset_dims[0]) % 2 == 0:
            cb_vol = (int(preset_dims[0]) // 2) * int(preset_dims[1]) * int(preset_dims[2]) * int(preset_dims[3])
        if grid_mpi is not None and preset_mpi is not None and grid_mpi != int(preset_mpi):
            # A valid custom grid override (dividing dims with even local Lx) is allowed with warning
            warnings.append(
                f"main.py grid_size={grid_size} (prod={grid_mpi}) overrides preset {resolved_explicit_preset} "
                f"default mpi_num={preset_mpi}; ensure Slurm scripts request {grid_mpi} ranks."
            )
        for sname, smeta in (("submit_test.sh", test_meta), ("submit_full.sh", full_meta)):
            sh_mpi = smeta.get("effective_mpi")
            if sh_mpi is not None and preset_mpi is not None:
                if cb_vol is not None and cb_vol % sh_mpi != 0:
                    cross_errors.append(
                        f"{sname}: MPI rank count ({sh_mpi}) cannot divide checkerboarded volume of "
                        f"{resolved_explicit_preset} dimensions={preset_dims} (requires even local Lx)."
                    )
                elif grid_mpi is None and sh_mpi != int(preset_mpi):
                    # Shell-only check against a valid custom process_grid override: warn rather than reject
                    warnings.append(
                        f"{sname}: MPI rank count ({sh_mpi}) overrides preset {resolved_explicit_preset} "
                        f"default mpi_num={preset_mpi}; verify main.py grid_size matches prod={sh_mpi}."
                    )

    main_errors = list(dict.fromkeys(main_errors))
    test_sh_errors = list(dict.fromkeys(test_sh_errors))
    full_sh_errors = list(dict.fromkeys(full_sh_errors))
    cross_errors = list(dict.fromkeys(cross_errors))
    warnings = list(dict.fromkeys(warnings))
    all_errors = main_errors + test_sh_errors + full_sh_errors + cross_errors

    return {
        "ok": len(all_errors) == 0,
        "path": resolved_path,
        "errors": all_errors,
        "main_errors": main_errors,
        "test_sh_errors": test_sh_errors,
        "full_sh_errors": full_sh_errors,
        "cross_errors": cross_errors,
        "warnings": warnings,
        "metadata": {
            "python": extracted_info,
            "submit_test": test_meta,
            "submit_full": full_meta,
        },
    }


def analyze_bundle_static(
    *,
    main_program: str,
    test_submit_script: str,
    full_submit_script: str,
) -> dict[str, Any]:
    """Backwards-compatible wrapper returning main/test_sh/full_sh error lists."""
    rep = verify_lqcd_script(
        main_program=main_program,
        test_submit_script=test_submit_script,
        full_submit_script=full_submit_script,
    )
    return {
        "main_errors": rep["main_errors"],
        "test_sh_errors": rep["test_sh_errors"],
        "full_sh_errors": rep["full_sh_errors"],
        "cross_errors": rep["cross_errors"],
        "warnings": rep["warnings"],
    }


def compile_python_source(source: str) -> str:
    try:
        compile(source, "main.py", "exec")
    except SyntaxError as exc:
        line = exc.lineno or 0
        col = exc.offset or 0
        message = exc.msg or "syntax error"
        return f"main.py:{line}:{col} syntax error during compile: {message}"
    return ""


def analyze_python_static(source: str) -> dict[str, Any]:
    """Parse, compile, and run full lexical-scope AST static checks (including functions & classes)."""
    errors: list[str] = []
    try:
        tree = ast.parse(source, filename="main.py")
    except SyntaxError as exc:
        line = exc.lineno or 0
        col = exc.offset or 0
        message = exc.msg or "syntax error"
        errors.append(f"main.py:{line}:{col} syntax error: {message}")
        return {"errors": errors}

    module_globals = _collect_module_bound_names(tree)
    visitor = _ModuleStaticAnalyzer(module_globals=module_globals)
    visitor.visit(tree)
    errors.extend(visitor.errors)

    compile_error = compile_python_source(source)
    if compile_error:
        errors.append(compile_error)

    return {"errors": list(dict.fromkeys(errors))}


def _parse_int_opt(val: str) -> int | None:
    s = val.strip().strip("'\"")
    return int(s) if s.isdigit() else None


def analyze_shell_static(source: str, *, script_name: str = "submit.sh") -> dict[str, Any]:
    """Validate Slurm shell script syntax (`bash -n`), target launch, and MPI consistency.

    Tokenizes `#SBATCH` options to handle BOTH `--option=value` and `--option value`,
    and cross-checks EVERY `mpirun`/`mpiexec`/`srun` launch line against the allocation.
    """
    errors: list[str] = []
    warnings: list[str] = []
    metadata: dict[str, Any] = {}

    stripped = (source or "").strip()
    if not stripped:
        errors.append(f"{script_name}: empty script")
        return {"errors": errors, "warnings": warnings, "metadata": metadata}

    has_py_target = False
    for raw_ln in source.splitlines():
        st = raw_ln.strip()
        if not st or st.startswith("#"):
            continue
        try:
            cmd_toks = shlex.split(st, comments=True)
        except ValueError:
            cmd_toks = st.split()
        if any(".py" in t for t in cmd_toks):
            has_py_target = True
            break
    if not has_py_target:
        errors.append(f"{script_name}: expected Python launch target (e.g. main.py) not found in executable commands")

    bash_bin = shutil.which("bash")
    if bash_bin:
        try:
            proc = subprocess.run(
                [bash_bin, "-n"],
                input=source,
                text=True,
                capture_output=True,
                timeout=5,
            )
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "syntax error").strip()
                errors.append(f"{script_name}: bash -n failed: {detail}")
        except Exception:
            pass

    nodes: int | None = None
    ntasks_per_node: int | None = None
    sbatch_n: int | None = None
    gres_count: int | None = None
    launch_ranks: list[int] = []

    for raw_line in source.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#SBATCH"):
            rest = line[len("#SBATCH") :].strip()
            try:
                toks = shlex.split(rest, comments=True)
            except ValueError:
                toks = rest.split()
            i = 0
            while i < len(toks):
                tok = toks[i]
                next_val = toks[i + 1] if i + 1 < len(toks) else ""
                if tok.startswith("--nodes="):
                    v = _parse_int_opt(tok.split("=", 1)[1])
                    if v is not None:
                        nodes = v
                elif tok in ("--nodes", "-N") and next_val:
                    v = _parse_int_opt(next_val)
                    if v is not None:
                        nodes = v
                    i += 1
                elif tok.startswith("--ntasks-per-node="):
                    v = _parse_int_opt(tok.split("=", 1)[1])
                    if v is not None:
                        ntasks_per_node = v
                elif tok == "--ntasks-per-node" and next_val:
                    v = _parse_int_opt(next_val)
                    if v is not None:
                        ntasks_per_node = v
                    i += 1
                elif tok.startswith("--ntasks="):
                    v = _parse_int_opt(tok.split("=", 1)[1])
                    if v is not None:
                        sbatch_n = v
                elif tok in ("--ntasks", "-n") and next_val:
                    v = _parse_int_opt(next_val)
                    if v is not None:
                        sbatch_n = v
                    i += 1
                elif tok.startswith("--gres="):
                    gval = tok.split("=", 1)[1]
                    m = re.search(r":(\d+)$", gval.strip("'\""))
                    if m:
                        gres_count = int(m.group(1))
                elif tok == "--gres" and next_val:
                    m = re.search(r":(\d+)$", next_val.strip("'\""))
                    if m:
                        gres_count = int(m.group(1))
                    i += 1
                i += 1
        elif not line.startswith("#"):
            # Strip trailing inline comments via shlex for launch commands
            try:
                toks = shlex.split(line, comments=True)
            except ValueError:
                toks = line.split()
            for idx_t, tok in enumerate(toks):
                if tok in ("mpirun", "mpiexec", "srun"):
                    # Scan flags following launcher
                    j = idx_t + 1
                    while j < len(toks):
                        ft = toks[j]
                        if ft in ("-n", "-np", "--ntasks") and j + 1 < len(toks):
                            v = _parse_int_opt(toks[j + 1])
                            if v is not None:
                                launch_ranks.append(v)
                            j += 2
                            continue
                        if ft.startswith("--ntasks="):
                            v = _parse_int_opt(ft.split("=", 1)[1])
                            if v is not None:
                                launch_ranks.append(v)
                        elif ft in ("&&", "||", ";", "|"):
                            break
                        j += 1

    mpirun_n = launch_ranks[-1] if launch_ranks else None
    metadata = {
        "nodes": nodes,
        "ntasks_per_node": ntasks_per_node,
        "sbatch_n": sbatch_n,
        "gres_count": gres_count,
        "mpirun_n": mpirun_n,
        "launch_ranks": launch_ranks,
    }

    node_product = (nodes * ntasks_per_node) if (nodes is not None and ntasks_per_node is not None) else None

    if node_product is not None and sbatch_n is not None and node_product != sbatch_n:
        errors.append(
            f"{script_name}: Slurm mismatch: nodes({nodes}) * ntasks_per_node({ntasks_per_node}) = {node_product} "
            f"!= #SBATCH -n/--ntasks {sbatch_n}."
        )
    for lr in launch_ranks:
        if sbatch_n is not None and sbatch_n != lr:
            errors.append(
                f"{script_name}: Slurm mismatch: #SBATCH -n/--ntasks {sbatch_n} != mpirun/srun -n {lr}."
            )
        if node_product is not None and node_product != lr:
            errors.append(
                f"{script_name}: Slurm mismatch: nodes({nodes}) * ntasks_per_node({ntasks_per_node}) = {node_product} "
                f"!= mpirun/srun -n {lr}."
            )
    if len(set(launch_ranks)) > 1:
        errors.append(
            f"{script_name}: conflicting MPI launch rank counts found across commands: {launch_ranks}."
        )
    if gres_count is not None and ntasks_per_node is not None and gres_count < ntasks_per_node:
        warnings.append(
            f"{script_name}: --gres count ({gres_count}) is smaller than --ntasks-per-node ({ntasks_per_node})."
        )

    effective_mpi = mpirun_n or sbatch_n or node_product
    metadata["effective_mpi"] = effective_mpi
    return {"errors": list(dict.fromkeys(errors)), "warnings": warnings, "metadata": metadata}


def analyze_pyquda_usage(
    source: str,
    *,
    task_type: str | None = None,
    ensemble_preset: str | None = None,
    expected_einsum_substrings: list[str] | None = None,
    presets_path: str | None = None,
    workspace_root: str | None = None,
    _strict_unknown_preset: bool = True,
) -> dict[str, Any]:
    """Run PyQUDA API, physics-domain, einsum, and output-schema static checks."""
    errors: list[str] = []
    warnings: list[str] = []
    try:
        tree = ast.parse(source, filename="main.py")
    except SyntaxError:
        return {"errors": errors, "warnings": warnings, "metadata": {}}

    presets: dict[str, dict[str, Any]] = {}
    try:
        presets, _ = load_all_presets(presets_path, workspace_root=workspace_root)
    except Exception:
        presets = {}

    if _strict_unknown_preset and ensemble_preset and str(ensemble_preset).strip():
        if not any(k.lower() == str(ensemble_preset).strip().lower() for k in presets):
            errors.append(
                f"Unknown ensemble_preset {ensemble_preset!r}. Available presets: {list(presets.keys())}"
            )
            ensemble_preset = None

    analyzer = _PyQUDADomainAnalyzer(
        source=source,
        task_type=task_type,
        ensemble_preset=ensemble_preset,
        expected_einsum_substrings=expected_einsum_substrings,
        presets=presets,
    )
    analyzer.visit(tree)
    analyzer.finalize()

    errors.extend(analyzer.errors)
    warnings.extend(analyzer.warnings)
    errors.extend(_check_pyquda_runtime_signatures(analyzer.calls))

    return {
        "errors": list(dict.fromkeys(errors)),
        "warnings": list(dict.fromkeys(warnings)),
        "metadata": analyzer.metadata(),
    }


# ---------------------------------------------------------------------------
# Runtime signature validation (when PyQUDA is installed)
# ---------------------------------------------------------------------------


def _check_pyquda_runtime_signatures(calls: list["_PyQUDACall"]) -> list[str]:
    errors: list[str] = []
    cache: dict[str, Any] = {}
    for call in calls:
        if not call.module_name:
            continue
        module = _import_module_cached(call.module_name, cache)
        if module is None:
            continue
        target = getattr(module, call.attr_name, _MISSING)
        if target is _MISSING:
            errors.append(
                f"main.py:{call.lineno} PyQUDA API missing: {call.module_name}.{call.attr_name}"
            )
            continue
        try:
            signature = inspect.signature(target)
        except (TypeError, ValueError):
            continue
        args = [object() for _ in range(call.positional_arg_count)]
        kwargs = {name: object() for name in call.keyword_arg_names}
        try:
            signature.bind(*args, **kwargs)
        except TypeError as exc:
            errors.append(
                f"main.py:{call.lineno} invalid call to {call.module_name}.{call.attr_name}: {exc}"
            )
    return errors


def _import_module_cached(module_name: str, cache: dict[str, Any]) -> Any | None:
    if module_name in cache:
        return cache[module_name]
    try:
        cache[module_name] = importlib.import_module(module_name)
    except Exception:
        cache[module_name] = None
    return cache[module_name]


class _PyQUDACall:
    def __init__(
        self,
        *,
        lineno: int,
        module_alias: str,
        module_name: str | None,
        attr_name: str,
        positional_arg_count: int,
        keyword_arg_names: list[str],
    ) -> None:
        self.lineno = lineno
        self.module_alias = module_alias
        self.module_name = module_name
        self.attr_name = attr_name
        self.positional_arg_count = positional_arg_count
        self.keyword_arg_names = keyword_arg_names


# ---------------------------------------------------------------------------
# Helpers for extracting constants from AST
# ---------------------------------------------------------------------------


def _const_int(node: ast.AST | None) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _const_int(node.operand)
        return -inner if inner is not None else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _const_int(node.operand)
    return None


def _const_float(node: ast.AST | None) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _const_float(node.operand)
        return -inner if inner is not None else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _const_float(node.operand)
    return None


def _const_int_list(node: ast.AST | None) -> list[int] | None:
    if not isinstance(node, (ast.List, ast.Tuple)):
        return None
    vals: list[int] = []
    for elt in node.elts:
        v = _const_int(elt)
        if v is None:
            return None
        vals.append(v)
    return vals


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def _gamma_call_index(
    node: ast.AST,
    gamma_aliases: set[str],
    gamma_func_names: set[str] | None = None,
) -> int | None:
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "gamma":
            if isinstance(func.value, ast.Name) and func.value.id in gamma_aliases:
                if node.args:
                    return _const_int(node.args[0])
        if gamma_func_names and isinstance(func, ast.Name) and func.id in gamma_func_names:
            if node.args:
                return _const_int(node.args[0])
        if isinstance(func, ast.Attribute) and func.attr in ("asarray", "array"):
            if node.args:
                return _gamma_call_index(node.args[0], gamma_aliases, gamma_func_names)
    return None


# ---------------------------------------------------------------------------
# Full Lexical-Scope Python Static Analyzer (recurses into def & class!)
# ---------------------------------------------------------------------------


def _collect_module_bound_names(tree: ast.Module) -> set[str]:
    names: set[str] = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__"}
    for stmt in tree.body:
        _collect_stmt_top_bindings(stmt, names)
    return names


def _collect_target_names(target: ast.AST, out: set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _collect_target_names(elt, out)
    elif isinstance(target, ast.Starred):
        _collect_target_names(target.value, out)


def _collect_stmt_top_bindings(stmt: ast.stmt, out: set[str]) -> None:
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        out.add(stmt.name)
    elif isinstance(stmt, ast.Import):
        for alias in stmt.names:
            out.add(alias.asname or alias.name.split(".", 1)[0])
    elif isinstance(stmt, ast.ImportFrom):
        for alias in stmt.names:
            if alias.name != "*":
                out.add(alias.asname or alias.name)
    elif isinstance(stmt, ast.Assign):
        for t in stmt.targets:
            _collect_target_names(t, out)
    elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
        _collect_target_names(stmt.target, out)
    elif isinstance(stmt, (ast.For, ast.AsyncFor)):
        _collect_target_names(stmt.target, out)
        for s in stmt.body + stmt.orelse:
            _collect_stmt_top_bindings(s, out)
    elif isinstance(stmt, (ast.With, ast.AsyncWith)):
        for item in stmt.items:
            if item.optional_vars is not None:
                _collect_target_names(item.optional_vars, out)
        for s in stmt.body:
            _collect_stmt_top_bindings(s, out)
    elif isinstance(stmt, (ast.If, ast.While)):
        for s in stmt.body + stmt.orelse:
            _collect_stmt_top_bindings(s, out)
    elif isinstance(stmt, ast.Try):
        for s in stmt.body + stmt.orelse + stmt.finalbody:
            _collect_stmt_top_bindings(s, out)
        for h in stmt.handlers:
            if h.name:
                out.add(h.name)
            for s in h.body:
                _collect_stmt_top_bindings(s, out)


_CHECKED_BUILTINS = {
    "len": builtins.len,
    "range": builtins.range,
    "print": builtins.print,
    "open": builtins.open,
}


class _ModuleStaticAnalyzer(ast.NodeVisitor):
    """AST static analyzer with full recursion into functions, lambdas, and classes."""

    def __init__(self, *, module_globals: set[str]) -> None:
        self.errors: list[str] = []
        self.module_globals = set(module_globals)
        self.has_star_import = False
        # Track explicitly bound user names to detect shadowed builtins
        self.shadowed_builtins: list[set[str]] = [set()]
        # Scope stack: (defined_names, none_names, is_function_scope)
        self.scopes: list[tuple[set[str], set[str], bool]] = [
            (set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__"}, set(), False)
        ]

    @property
    def _cur_defined(self) -> set[str]:
        return self.scopes[-1][0]

    @property
    def _cur_none(self) -> set[str]:
        return self.scopes[-1][1]

    def _in_function(self) -> bool:
        return any(is_fn for _, _, is_fn in self.scopes)

    def _is_defined(self, name: str) -> bool:
        for defined, _, _ in reversed(self.scopes):
            if name in defined:
                return True
        if self._in_function() and name in self.module_globals:
            return True
        return False

    def _is_shadowed_builtin(self, name: str) -> bool:
        return any(name in sh for sh in self.shadowed_builtins)

    def _is_known_none(self, name: str) -> bool:
        for defined, nones, _ in reversed(self.scopes):
            if name in nones:
                return True
            if name in defined:
                return False
        return False

    def _define(self, name: str, *, value_is_none: bool) -> None:
        self._cur_defined.add(name)
        if name in _CHECKED_BUILTINS:
            self.shadowed_builtins[-1].add(name)
        if value_is_none:
            self._cur_none.add(name)
        else:
            self._cur_none.discard(name)

    def visit_Module(self, node: ast.Module) -> None:
        self._visit_statements(node.body, reachable=True)

    def _visit_statements(self, statements: list[ast.stmt], *, reachable: bool) -> None:
        is_reachable = reachable
        for stmt in statements:
            if not is_reachable:
                continue
            self.visit(stmt)
            if isinstance(stmt, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
                is_reachable = False

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._define(alias.asname or alias.name.split(".", 1)[0], value_is_none=False)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name == "*":
                self.has_star_import = True
            else:
                self._define(alias.asname or alias.name, value_is_none=False)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        value_is_none = self._expr_is_none(node.value)
        for target in node.targets:
            self._register_target(target, value_is_none=value_is_none)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.annotation is not None:
            self.visit(node.annotation)
        if node.value is not None:
            self.visit(node.value)
        self._register_target(node.target, value_is_none=self._expr_is_none(node.value))

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self.visit(node.target)
        self.visit(node.value)
        self._register_target(node.target, value_is_none=False)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        self._register_target(node.target, value_is_none=self._expr_is_none(node.value))

    def visit_Global(self, node: ast.Global) -> None:
        for name in node.names:
            self._cur_defined.add(name)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        for name in node.names:
            self._cur_defined.add(name)

    def visit_For(self, node: ast.For) -> None:
        self.visit(node.iter)
        self._register_target(node.target, value_is_none=False)
        self._visit_statements(node.body, reachable=True)
        self._visit_statements(node.orelse, reachable=True)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.visit_For(node)  # type: ignore[arg-type]

    def visit_With(self, node: ast.With) -> None:
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars is not None:
                self._register_target(item.optional_vars, value_is_none=False)
        self._visit_statements(node.body, reachable=True)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self.visit_With(node)  # type: ignore[arg-type]

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        truth = self._constant_truth_value(node.test)
        if truth is True:
            self._visit_statements(node.body, reachable=True)
            self._visit_statements(node.orelse, reachable=False)
            return
        if truth is False:
            self._visit_statements(node.body, reachable=False)
            self._visit_statements(node.orelse, reachable=True)
            return
        before_none = set(self._cur_none)
        self._visit_statements(node.body, reachable=True)
        after_body_none = set(self._cur_none)
        self._cur_none.clear()
        self._cur_none.update(before_none)
        self._visit_statements(node.orelse, reachable=True)
        after_else_none = set(self._cur_none)
        self._cur_none.clear()
        self._cur_none.update(after_body_none & after_else_none)

    def visit_While(self, node: ast.While) -> None:
        self.visit(node.test)
        truth = self._constant_truth_value(node.test)
        if truth is False:
            self._visit_statements(node.body, reachable=False)
            self._visit_statements(node.orelse, reachable=True)
            return
        self._visit_statements(node.body, reachable=True)
        self._visit_statements(node.orelse, reachable=True)

    def visit_Try(self, node: ast.Try) -> None:
        self._visit_statements(node.body, reachable=True)
        for handler in node.handlers:
            if handler.type is not None:
                self.visit(handler.type)
            if handler.name:
                self._define(handler.name, value_is_none=False)
            self._visit_statements(handler.body, reachable=True)
        self._visit_statements(node.orelse, reachable=True)
        self._visit_statements(node.finalbody, reachable=True)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for default in node.args.defaults:
            self.visit(default)
        for kw_default in node.args.kw_defaults:
            if kw_default is not None:
                self.visit(kw_default)
        self._define(node.name, value_is_none=False)

        fn_defined: set[str] = set()
        fn_shadowed: set[str] = set()
        for arg in (
            list(node.args.posonlyargs)
            + list(node.args.args)
            + list(node.args.kwonlyargs)
        ):
            fn_defined.add(arg.arg)
            if arg.arg in _CHECKED_BUILTINS:
                fn_shadowed.add(arg.arg)
        if node.args.vararg is not None:
            fn_defined.add(node.args.vararg.arg)
        if node.args.kwarg is not None:
            fn_defined.add(node.args.kwarg.arg)

        self.scopes.append((fn_defined, set(), True))
        self.shadowed_builtins.append(fn_shadowed)
        try:
            self._visit_statements(node.body, reachable=True)
        finally:
            self.scopes.pop()
            self.shadowed_builtins.pop()

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in node.args.defaults:
            self.visit(default)
        for kw_default in node.args.kw_defaults:
            if kw_default is not None:
                self.visit(kw_default)
        fn_defined: set[str] = set()
        for arg in (
            list(node.args.posonlyargs)
            + list(node.args.args)
            + list(node.args.kwonlyargs)
        ):
            fn_defined.add(arg.arg)
        if node.args.vararg is not None:
            fn_defined.add(node.args.vararg.arg)
        if node.args.kwarg is not None:
            fn_defined.add(node.args.kwarg.arg)
        self.scopes.append((fn_defined, set(), True))
        self.shadowed_builtins.append({n for n in fn_defined if n in _CHECKED_BUILTINS})
        try:
            self.visit(node.body)
        finally:
            self.scopes.pop()
            self.shadowed_builtins.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for base in node.bases:
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw.value)
        self._define(node.name, value_is_none=False)

        self.scopes.append((set(), set(), False))
        self.shadowed_builtins.append(set())
        try:
            self._visit_statements(node.body, reachable=True)
        finally:
            self.scopes.pop()
            self.shadowed_builtins.pop()

    def visit_Call(self, node: ast.Call) -> None:
        self.visit(node.func)
        for arg in node.args:
            self.visit(arg)
        for keyword in node.keywords:
            self.visit(keyword.value)
        self._check_builtin_signature(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.visit(node.value)
        if isinstance(node.value, ast.Name) and self._is_known_none(node.value.id):
            self.errors.append(
                f"main.py:{node.lineno} attribute access on name {node.value.id!r} known to be None"
            )

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.visit(node.value)
        self.visit(node.slice)
        if isinstance(node.value, ast.Name) and self._is_known_none(node.value.id):
            self.errors.append(
                f"main.py:{node.lineno} subscript on name {node.value.id!r} known to be None"
            )

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and not self.has_star_import and not self._is_defined(node.id):
            self.errors.append(f"main.py:{node.lineno} undefined name: {node.id}")

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension(node.generators, [node.elt])

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comprehension(node.generators, [node.elt])

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comprehension(node.generators, [node.elt])

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension(node.generators, [node.key, node.value])

    def _visit_comprehension(
        self,
        generators: list[ast.comprehension],
        result_nodes: list[ast.expr],
    ) -> None:
        self.scopes.append((set(), set(), False))
        self.shadowed_builtins.append(set())
        try:
            for gen in generators:
                self.visit(gen.iter)
                self._register_target(gen.target, value_is_none=False)
                for if_clause in gen.ifs:
                    self.visit(if_clause)
            for result_node in result_nodes:
                self.visit(result_node)
        finally:
            self.scopes.pop()
            self.shadowed_builtins.pop()

    def _register_target(self, target: ast.expr, *, value_is_none: bool) -> None:
        if isinstance(target, ast.Name):
            self._define(target.id, value_is_none=value_is_none)
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._register_target(elt, value_is_none=False)
            return
        if isinstance(target, ast.Starred):
            self._register_target(target.value, value_is_none=False)
            return
        if isinstance(target, ast.Attribute):
            self.visit(target.value)
            return
        if isinstance(target, ast.Subscript):
            self.visit(target.value)
            self.visit(target.slice)

    def _expr_is_none(self, node: ast.AST | None) -> bool:
        return isinstance(node, ast.Constant) and node.value is None

    def _constant_truth_value(self, node: ast.AST) -> bool | None:
        if isinstance(node, ast.Constant):
            try:
                return bool(node.value)
            except Exception:
                return None
        if isinstance(node, ast.Name) and self._is_known_none(node.id):
            return False
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            left = node.left
            right = node.comparators[0]
            op = node.ops[0]
            if isinstance(op, ast.Is):
                if self._expr_is_none(left) and self._expr_is_none(right):
                    return True
                if isinstance(left, ast.Name) and self._is_known_none(left.id) and self._expr_is_none(right):
                    return True
                if isinstance(right, ast.Name) and self._is_known_none(right.id) and self._expr_is_none(left):
                    return True
            if isinstance(op, ast.IsNot):
                if self._expr_is_none(left) and self._expr_is_none(right):
                    return False
                if isinstance(left, ast.Name) and self._is_known_none(left.id) and self._expr_is_none(right):
                    return False
                if isinstance(right, ast.Name) and self._is_known_none(right.id) and self._expr_is_none(left):
                    return False
        return None

    def _check_builtin_signature(self, node: ast.Call) -> None:
        if not isinstance(node.func, ast.Name):
            return
        name = node.func.id
        if name not in _CHECKED_BUILTINS or self._is_shadowed_builtin(name):
            return
        # Skip when starred / double-starred dynamic expansion is present
        if any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords):
            return

        if name == "range":
            if node.keywords or len(node.args) not in {1, 2, 3}:
                self.errors.append(
                    f"main.py:{node.lineno} range() expects 1 to 3 positional arguments (no keywords)."
                )
            return

        target = _CHECKED_BUILTINS[name]
        try:
            sig = inspect.signature(target)
        except (TypeError, ValueError):
            return
        dummy_args = [object() for _ in node.args]
        dummy_kwargs = {kw.arg: object() for kw in node.keywords if kw.arg}
        try:
            sig.bind(*dummy_args, **dummy_kwargs)
        except TypeError as exc:
            self.errors.append(f"main.py:{node.lineno} invalid call to {name}(): {exc}")


# ---------------------------------------------------------------------------
# PyQUDA & Lattice QCD Physics Domain Analyzer
# ---------------------------------------------------------------------------


class _PyQUDADomainAnalyzer(ast.NodeVisitor):
    def __init__(
        self,
        *,
        source: str,
        task_type: str | None,
        ensemble_preset: str | None,
        expected_einsum_substrings: list[str] | None,
        presets: dict[str, dict[str, Any]],
    ) -> None:
        self.source = source
        self.task_type = (task_type or "").strip().lower() or None
        self.ensemble_preset = (ensemble_preset or "").strip() or None
        self.expected_einsum_substrings = expected_einsum_substrings
        self.presets = presets

        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.calls: list[_PyQUDACall] = []

        self.alias_to_module: dict[str, str] = {}
        self.gamma_aliases: set[str] = {"gamma"}
        self.gamma_func_names: set[str] = set()
        self.cupy_aliases: set[str] = {"cp", "cupy"}
        self.numpy_aliases: set[str] = {"np", "numpy"}
        self.array_aliases: set[str] = {"array"}
        self.core_aliases: set[str] = {"core"}
        self.source_aliases: set[str] = {"source"}
        self.contract_funcs: set[str] = {"contract"}

        self.none_names: set[str] = set()
        self.cupy_vars: set[str] = set()
        self.host_vars: set[str] = set()
        self.true_res_vars: set[str] = set()
        self.string_vars: dict[str, str] = {}
        self.int_list_vars: dict[str, list[int]] = {}
        self.gamma_var_indices: dict[str, int] = {}
        self.var_exprs: dict[str, ast.expr] = {}
        self.list_appends: dict[str, list[ast.expr]] = {}
        self.subscript_assign_exprs: dict[str, list[tuple[ast.AST, ast.expr]]] = {}
        self.stout_smeared_gauges: set[str] = set()
        self.latt_info_vars: set[str] = {"latt_info", "lattice_info", "lat_info"}

        # Per-lexical-scope loaded pure gauges (resets inside each def/class!)
        self._loaded_pure_gauge_scopes: list[set[str]] = [set()]

        self.has_epsilon_tensor: bool = False
        self.has_invert: bool = False
        self.has_gauge_loop: bool = False
        self.has_gather_or_reduce: bool = False
        self.has_stout_smear: bool = False
        self.has_gaussian_smear: bool = False
        self.has_sequential12: bool = False
        self.has_savetxt: bool = False
        self.has_file_write: bool = False

        # Context depth tracking
        self._gauge_use_depth: int = 0
        self._dirac_use_depth: int = 0
        self._in_z_loop: int = 0

        # Extracted parameters
        self.latt_size: list[int] | None = None
        self.grid_size: list[int] | None = None
        self.flavor_mass_assignments: list[tuple[int, str, str, float]] = []
        self.extracted_einsums: list[str] = []

        # 3pt & dataflow tracking
        self.b_daggered_vars: dict[str, int] = {}
        self.any_prop_daggered: set[str] = set()
        self.current_daggered_seq_vars: set[str] = set()
        self.current_daggered_fwd_vars: set[str] = set()
        self.current_seq_prop_vars: set[str] = set()
        self.ever_daggered_seq_vars: set[str] = set()
        self.ever_daggered_fwd_vars: set[str] = set()
        self.container_aliases: dict[str, str] = {}
        self.data_view_aliases: dict[str, str] = {}
        self.seq12_calls: list[tuple[int, str]] = []
        self.seq_src_vars: set[str] = set()
        self.seq_prop_vars: set[str] = set()
        self.antiquark_spec_sink_blocks: set[str] = set()
        self.gathered_vars: set[str] = set()
        self.contract_calls: list[tuple[int, ast.Call, str | None, bool]] = []
        self.contraction_3pt_snapshots: list[tuple[int, bool, bool, bool]] = []
        self.savetxt_calls: list[tuple[int, ast.Call]] = []
        self.savetxt_gather_checks: list[tuple[int, bool, bool]] = []
        self.file_write_checks: list[tuple[int, bool]] = []

        # Style flags
        self.has_argparse = False
        self.has_logging = False
        self.has_main_guard = False

    def metadata(self) -> dict[str, Any]:
        return {
            "latt_size": self.latt_size,
            "grid_size": self.grid_size,
            "inferred_preset": self._infer_preset_name(),
            "extracted_einsums": self.extracted_einsums,
            "has_invert": self.has_invert,
            "has_sequential12": self.has_sequential12,
            "has_gather_or_reduce": self.has_gather_or_reduce,
        }

    # --- Scope boundaries for per-gauge load tracking ---

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._loaded_pure_gauge_scopes.append(set())
        try:
            self.generic_visit(node)
        finally:
            self._loaded_pure_gauge_scopes.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._loaded_pure_gauge_scopes.append(set())
        try:
            self.generic_visit(node)
        finally:
            self._loaded_pure_gauge_scopes.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._loaded_pure_gauge_scopes.append(set())
        try:
            self.generic_visit(node)
        finally:
            self._loaded_pure_gauge_scopes.pop()

    # --- Imports ---

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            full = alias.name
            bound = alias.asname or full.split(".", 1)[0]
            if full == "pyquda_plugins.pycontract" or full.startswith("pyquda_plugins.pycontract."):
                self.errors.append(
                    f"main.py:{node.lineno} forbidden import '{full}': pyquda_plugins.pycontract crashes with a circular ImportError; use opt_einsum.contract instead."
                )
            if full in _PYQUDA_ALIAS_TO_MODULE.values():
                self.alias_to_module[bound] = full
                if full == "pyquda_utils.gamma":
                    self.gamma_aliases.add(bound)
                elif full == "pyquda_utils.core":
                    self.core_aliases.add(bound)
                elif full == "pyquda_utils.source":
                    self.source_aliases.add(bound)
            elif full == "pyquda_utils":
                self.alias_to_module[bound] = "pyquda_utils"
            elif full == "cupy":
                self.cupy_aliases.add(bound)
            elif full == "numpy":
                self.numpy_aliases.add(bound)
            elif full == "argparse":
                self.has_argparse = True
            elif full == "logging":
                self.has_logging = True
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        if mod == "pyquda_plugins" or mod.startswith("pyquda_plugins.pycontract"):
            for alias in node.names:
                if alias.name == "pycontract" or mod.startswith("pyquda_plugins.pycontract"):
                    self.errors.append(
                        f"main.py:{node.lineno} forbidden import from '{mod}': pyquda_plugins.pycontract crashes with a circular ImportError; use opt_einsum.contract instead."
                    )
        if mod == "pyquda_utils":
            for alias in node.names:
                if alias.name in {"X", "Y", "Z", "T"}:
                    self.errors.append(
                        f"main.py:{node.lineno} invalid import 'from pyquda_utils import {alias.name}': "
                        "X, Y, Z, T must be imported from pyquda_utils.core."
                    )
        if mod == "argparse":
            self.has_argparse = True
        if mod == "logging":
            self.has_logging = True

        for alias in node.names:
            bound = alias.asname or alias.name
            if mod == "pyquda_utils" and alias.name in _PYQUDA_ALIAS_TO_MODULE:
                real = _PYQUDA_ALIAS_TO_MODULE[alias.name]
                self.alias_to_module[bound] = real
                if alias.name == "gamma":
                    self.gamma_aliases.add(bound)
                elif alias.name == "core":
                    self.core_aliases.add(bound)
                elif alias.name == "source":
                    self.source_aliases.add(bound)
            elif mod == "pyquda_comm" and alias.name == "array":
                self.array_aliases.add(bound)
            elif mod == "opt_einsum" and alias.name == "contract":
                self.contract_funcs.add(bound)
            elif mod == "pyquda_utils.gamma" and alias.name == "gamma":
                self.gamma_func_names.add(bound)
                self.gamma_aliases.discard(bound)
                self.alias_to_module[bound] = mod
            elif mod in _PYQUDA_ALIAS_TO_MODULE.values() and alias.name != "*":
                self.alias_to_module[bound] = mod
        self.generic_visit(node)

    # --- Context managers & Control flow ---

    def visit_With(self, node: ast.With) -> None:
        entered_gauge = 0
        entered_dirac = 0
        for item in node.items:
            ctx = item.context_expr
            if isinstance(ctx, ast.Call) and isinstance(ctx.func, ast.Attribute):
                if ctx.func.attr == "use":
                    entered_gauge += 1
                    if isinstance(ctx.func.value, ast.Name) and ctx.func.value.id in self.stout_smeared_gauges:
                        if self.task_type == "2pt_nonlocal":
                            self.errors.append(
                                f"main.py:{node.lineno} nonlocal shift calls '{ctx.func.value.id}.use()' on a stout-smeared gauge; "
                                "covDev shift MUST use the original unsmeared gauge field!"
                            )
                elif ctx.func.attr == "useGauge":
                    entered_dirac += 1
        self._gauge_use_depth += entered_gauge
        self._dirac_use_depth += entered_dirac
        try:
            self.generic_visit(node)
        finally:
            self._gauge_use_depth -= entered_gauge
            self._dirac_use_depth -= entered_dirac

    def visit_For(self, node: ast.For) -> None:
        target_name = node.target.id.lower() if isinstance(node.target, ast.Name) else ""
        is_z_loop = target_name in {"z", "zsep", "z_sep", "dz", "step"}
        if is_z_loop:
            self._in_z_loop += 1
        before_loaded = set(self._loaded_pure_gauge_scopes[-1])
        try:
            iter_vals = _const_int_list(node.iter)
            if iter_vals == [1, 2, 3] and isinstance(node.target, ast.Name):
                loop_var = node.target.id
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        is_gamma_call = (
                            isinstance(sub.func, ast.Attribute)
                            and sub.func.attr == "gamma"
                            and isinstance(sub.func.value, ast.Name)
                            and sub.func.value.id in self.gamma_aliases
                        ) or (
                            isinstance(sub.func, ast.Name) and sub.func.id in self.gamma_func_names
                        )
                        if is_gamma_call and sub.args and isinstance(sub.args[0], ast.Name) and sub.args[0].id == loop_var:
                            self.errors.append(
                                f"main.py:{sub.lineno} spatial gamma loop iterates over (1, 2, 3): "
                                "gamma.gamma(3) is gamma_1@gamma_2, NOT gamma_z! Use (1, 2, 4)."
                            )
            self.visit(node.iter)
            self.visit(node.target)
            for stmt in node.body:
                self.visit(stmt)
            self._loaded_pure_gauge_scopes[-1] = set(before_loaded)
            for stmt in node.orelse:
                self.visit(stmt)
            self._loaded_pure_gauge_scopes[-1] = set(before_loaded)
        finally:
            if is_z_loop:
                self._in_z_loop -= 1

    @staticmethod
    def _block_terminates(stmts: list[ast.stmt]) -> bool:
        """True if control flow cannot fall through the end of `stmts` (return/raise/break/continue)."""
        for stmt in stmts:
            if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                return True
            if isinstance(stmt, ast.If) and stmt.orelse:
                if _PyQUDADomainAnalyzer._block_terminates(stmt.body) and _PyQUDADomainAnalyzer._block_terminates(stmt.orelse):
                    return True
        return False

    def visit_If(self, node: ast.If) -> None:
        if isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__":
            if node.test.comparators and isinstance(node.test.comparators[0], ast.Constant) and node.test.comparators[0].value == "__main__":
                self.has_main_guard = True
        self._check_true_res_bool_context(node.test, node.lineno)
        self.visit(node.test)
        # Control-flow join for pure_gauge.loadGauge and dagger provenance:
        # retain state guaranteed on EVERY non-terminating path!
        before_loaded = set(self._loaded_pure_gauge_scopes[-1])
        before_dag_seq = set(self.current_daggered_seq_vars)
        before_dag_fwd = set(self.current_daggered_fwd_vars)
        before_seq_props = set(self.current_seq_prop_vars)
        for stmt in node.body:
            self.visit(stmt)
        after_body = set(self._loaded_pure_gauge_scopes[-1])
        after_body_dag_seq = set(self.current_daggered_seq_vars)
        after_body_dag_fwd = set(self.current_daggered_fwd_vars)
        after_body_seq_props = set(self.current_seq_prop_vars)
        body_term = self._block_terminates(node.body)

        self._loaded_pure_gauge_scopes[-1] = set(before_loaded)
        self.current_daggered_seq_vars = set(before_dag_seq)
        self.current_daggered_fwd_vars = set(before_dag_fwd)
        self.current_seq_prop_vars = set(before_seq_props)
        if node.orelse:
            for stmt in node.orelse:
                self.visit(stmt)
            after_else = set(self._loaded_pure_gauge_scopes[-1])
            after_else_dag_seq = set(self.current_daggered_seq_vars)
            after_else_dag_fwd = set(self.current_daggered_fwd_vars)
            after_else_seq_props = set(self.current_seq_prop_vars)
            else_term = self._block_terminates(node.orelse)
            if body_term and not else_term:
                self._loaded_pure_gauge_scopes[-1] = after_else
                self.current_daggered_seq_vars = after_else_dag_seq
                self.current_daggered_fwd_vars = after_else_dag_fwd
                self.current_seq_prop_vars = after_else_seq_props
            elif else_term and not body_term:
                self._loaded_pure_gauge_scopes[-1] = after_body
                self.current_daggered_seq_vars = after_body_dag_seq
                self.current_daggered_fwd_vars = after_body_dag_fwd
                self.current_seq_prop_vars = after_body_seq_props
            else:
                self._loaded_pure_gauge_scopes[-1] = after_body & after_else
                self.current_daggered_seq_vars = after_body_dag_seq & after_else_dag_seq
                self.current_daggered_fwd_vars = after_body_dag_fwd & after_else_dag_fwd
                self.current_seq_prop_vars = after_body_seq_props | after_else_seq_props
        else:
            if body_term:
                self._loaded_pure_gauge_scopes[-1] = before_loaded
                self.current_daggered_seq_vars = before_dag_seq
                self.current_daggered_fwd_vars = before_dag_fwd
                self.current_seq_prop_vars = before_seq_props
            else:
                self._loaded_pure_gauge_scopes[-1] = before_loaded
                self.current_daggered_seq_vars = before_dag_seq & after_body_dag_seq
                self.current_daggered_fwd_vars = before_dag_fwd & after_body_dag_fwd
                self.current_seq_prop_vars = before_seq_props | after_body_seq_props

    def visit_While(self, node: ast.While) -> None:
        self._check_true_res_bool_context(node.test, node.lineno)
        self.visit(node.test)
        before_loaded = set(self._loaded_pure_gauge_scopes[-1])
        for stmt in node.body:
            self.visit(stmt)
        self._loaded_pure_gauge_scopes[-1] = set(before_loaded)
        for stmt in node.orelse:
            self.visit(stmt)
        self._loaded_pure_gauge_scopes[-1] = set(before_loaded)

    def visit_Assert(self, node: ast.Assert) -> None:
        self._check_true_res_bool_context(node.test, node.lineno)
        self.generic_visit(node)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self._check_true_res_bool_context(node.test, node.lineno)
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        for val in node.values:
            self._check_true_res_bool_context(val, node.lineno)
        self.generic_visit(node)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        if isinstance(node.op, ast.Not):
            self._check_true_res_bool_context(node.operand, node.lineno)
        self.generic_visit(node)

    def visit_Try(self, node: ast.Try) -> None:
        before_loaded = set(self._loaded_pure_gauge_scopes[-1])
        for stmt in node.body:
            self.visit(stmt)
        after_try = set(self._loaded_pure_gauge_scopes[-1])
        branch_sets = [after_try]
        for handler in node.handlers:
            self._loaded_pure_gauge_scopes[-1] = set(before_loaded)
            for stmt in handler.body:
                self.visit(stmt)
            branch_sets.append(set(self._loaded_pure_gauge_scopes[-1]))
        if node.orelse:
            self._loaded_pure_gauge_scopes[-1] = set(after_try)
            for stmt in node.orelse:
                self.visit(stmt)
            branch_sets[0] = set(self._loaded_pure_gauge_scopes[-1])
        joined = set.intersection(*branch_sets) if branch_sets else set(before_loaded)
        self._loaded_pure_gauge_scopes[-1] = joined
        for stmt in node.finalbody:
            self.visit(stmt)

    # --- Assignments ---

    def visit_Assign(self, node: ast.Assign) -> None:
        # Evaluate RHS BEFORE updating LHS bindings (matches Python runtime order so
        # contraction snapshots see pre-overwrite state and overwrites clear stale provenance).
        self.visit(node.value)
        self._handle_assignment(node.targets, node.value, node.lineno)
        for target in node.targets:
            self.visit(target)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)
            self._handle_assignment([node.target], node.value, node.lineno)
        self.visit(node.target)
        if node.annotation is not None:
            self.visit(node.annotation)

    def _set_prop_provenance(self, var_name: str, is_dag_seq: bool, is_dag_fwd: bool, is_raw_seq: bool) -> None:
        """Update flow-sensitive propagator provenance on `var_name`, clearing stale state on overwrite."""
        if var_name == "_":
            return
        self.current_daggered_seq_vars.discard(var_name)
        self.current_daggered_fwd_vars.discard(var_name)
        self.current_seq_prop_vars.discard(var_name)
        if is_dag_seq:
            self.current_daggered_seq_vars.add(var_name)
            self.ever_daggered_seq_vars.add(var_name)
        elif is_dag_fwd:
            self.current_daggered_fwd_vars.add(var_name)
            self.ever_daggered_fwd_vars.add(var_name)
        elif is_raw_seq:
            self.current_seq_prop_vars.add(var_name)
            self.seq_prop_vars.add(var_name)

    def _handle_assignment(self, targets: list[ast.expr], value: ast.expr, lineno: int) -> None:
        val_is_none = isinstance(value, ast.Constant) and value.value is None

        # Detect 3x3x3 Levi-Civita epsilon tensor definition
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == "zeros":
            if value.args and _const_int_list(value.args[0]) == [3, 3, 3]:
                self.has_epsilon_tensor = True

        is_dag_seq, is_dag_fwd, is_raw_seq = self._classify_prop_expr(value)

        # Detect G5-dagger on propagator `.data` assignments & subscript gather assignments
        for target in targets:
            if isinstance(target, ast.Attribute) and target.attr == "data" and isinstance(target.value, ast.Name):
                tname = target.value.id
                dvars = self._extract_daggered_vars(value)
                if tname in dvars:
                    self.b_daggered_vars[tname] = lineno
                for dvar in dvars:
                    self.any_prop_daggered.add(dvar)
                # Update provenance on `tname` AND any container aliases sharing the same LatticePropagator object!
                # Detach previously bound `.data` views since attribute rebinding does not mutate the old array object.
                root_container = self.container_aliases.get(tname, tname)
                for vname in [k for k, v in self.data_view_aliases.items() if v == root_container]:
                    self.data_view_aliases.pop(vname, None)
                affected = {tname, root_container} | {
                    k for k, v in self.container_aliases.items() if v == root_container
                }
                for aname in affected:
                    self._set_prop_provenance(aname, is_dag_seq, is_dag_fwd, is_raw_seq)
                # Track antiquark-spectator sink block (uses gamma_*_bar)
                for sub in ast.walk(value):
                    if isinstance(sub, ast.Name) and "bar" in sub.id.lower() and "gamma" in sub.id.lower():
                        self.antiquark_spec_sink_blocks.add(tname)
            elif isinstance(target, ast.Subscript):
                if isinstance(target.value, ast.Name):
                    arr_name = target.value.id
                    if arr_name != "_":
                        self.subscript_assign_exprs.setdefault(arr_name, []).append((target.slice, value))
                        if self._expr_uses_gather_or_reduce(value):
                            self.gathered_vars.add(arr_name)
                        # If `arr_name` is a `.data` view alias, in-place slice write mutates the shared buffer!
                        if arr_name in self.data_view_aliases:
                            root_container = self.data_view_aliases[arr_name]
                            affected = {arr_name, root_container} | {
                                k for k, v in self.container_aliases.items() if v == root_container
                            } | {
                                k for k, v in self.data_view_aliases.items() if v == root_container
                            }
                            for aname in affected:
                                self._set_prop_provenance(aname, is_dag_seq, is_dag_fwd, is_raw_seq)
                elif (
                    isinstance(target.value, ast.Attribute)
                    and target.value.attr == "data"
                    and isinstance(target.value.value, ast.Name)
                ):
                    tname = target.value.value.id
                    root_container = self.container_aliases.get(tname, tname)
                    # In-place `.data[:] = ...` mutates the shared array buffer for BOTH container and `.data` view aliases!
                    affected = {tname, root_container} | {
                        k for k, v in self.container_aliases.items() if v == root_container
                    } | {
                        k for k, v in self.data_view_aliases.items() if v == root_container
                    }
                    for aname in affected:
                        self._set_prop_provenance(aname, is_dag_seq, is_dag_fwd, is_raw_seq)

        # Detect `cp.zeros((..., latt_size[3], ...))` bug
        if self._is_cupy_alloc_with_global_lt(value):
            self.errors.append(
                f"main.py:{lineno} local GPU array allocates global latt_size[3] instead of local latt_info.Lt "
                "(causes broadcast shape mismatch across temporal MPI ranks)."
            )

        val_uses_gather = (
            self._savetxt_values_use_gather(value)
            if self._extract_table_column_groups(value)
            else self._expr_uses_gather_or_reduce(value)
        )

        for target in targets:
            if not isinstance(target, ast.Name):
                continue
            name = target.id
            if name != "_":
                self.list_appends.pop(name, None)
                self.subscript_assign_exprs.pop(name, None)
                if val_uses_gather:
                    self.gathered_vars.add(name)
                else:
                    self.gathered_vars.discard(name)
                if isinstance(value, ast.Name) and value.id != name:
                    self.container_aliases[name] = self.container_aliases.get(value.id, value.id)
                else:
                    self.container_aliases.pop(name, None)
                view_root = self._extract_data_view_root(value)
                if view_root is not None and view_root != name:
                    self.data_view_aliases[name] = view_root
                else:
                    self.data_view_aliases.pop(name, None)
                if self._is_latt_info_expr(value):
                    self.latt_info_vars.add(name)
                elif name not in ("latt_info", "lattice_info", "lat_info"):
                    self.latt_info_vars.discard(name)
            self.var_exprs[name] = value

            if val_is_none:
                self.none_names.add(name)
            else:
                self.none_names.discard(name)

            # Track flow-sensitive G5-dagger & sequential propagator provenance (including aliases & overwrites!)
            dvars_direct = self._extract_daggered_vars(value)
            for dvar in dvars_direct:
                self.any_prop_daggered.add(dvar)
            self._set_prop_provenance(name, is_dag_seq, is_dag_fwd, is_raw_seq)

            # Track sequential source & Dirac flavor mass assignments
            if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute):
                if value.func.attr == "sequential12":
                    self.seq_src_vars.add(name)
                elif value.func.attr in ("getDirac", "getClover"):
                    m_dir = _DIRAC_FLAVOR_RE.match(name)
                    if m_dir:
                        flav_ch = m_dir.group(1).lower()
                        flav_map = {"l": "light", "u": "light", "d": "light", "s": "strange", "c": "charm", "b": "bottom"}
                        mass_node = value.args[1] if len(value.args) >= 2 else None
                        for kw in value.keywords:
                            if kw.arg == "mass":
                                mass_node = kw.value
                        mval = _const_float(mass_node)
                        if mval is not None:
                            self.flavor_mass_assignments.append((lineno, f"{name}.mass", flav_map[flav_ch], mval))

            # Track string constants
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                self.string_vars[name] = value.value

            # Track 4-int lists (`latt_size`, `grid_size`, etc.)
            int_list = _const_int_list(value)
            if int_list is not None and len(int_list) == 4:
                self.int_list_vars[name] = int_list
                if name in ("latt_size", "lattice_size", "L"):
                    self.latt_size = int_list
                elif name in ("grid_size", "process_grid", "grid"):
                    self.grid_size = int_list

            # Track flavor mass & heavy tolerance assignments
            fval = _const_float(value)
            if fval is not None:
                for flav_name, pat in _FLAVOR_MASS_PATTERNS:
                    if pat.match(name):
                        self.flavor_mass_assignments.append((lineno, name, flav_name, fval))
                        break
                if _HEAVY_TOL_VAR_RE.match(name) and fval > 1.0e-12:
                    self.warnings.append(
                        f"main.py:{lineno} heavy-quark solver tolerance {name}={fval:.1e} is looser than 1e-14; "
                        "use 1e-14 for charm/bottom propagators to avoid noise-floor corruption."
                    )

            # Track `gamma.gamma(k)` and direct `gamma(k)` bindings and check unambiguous named masks
            g_idx = _gamma_call_index(value, self.gamma_aliases, self.gamma_func_names)
            if g_idx is not None:
                self.gamma_var_indices[name] = g_idx
                for pat, exp_mask, label in _NAMED_GAMMA_MASKS:
                    if pat.match(name) and g_idx != exp_mask:
                        extra = " (gamma(3) is gamma_1@gamma_2, NOT gamma_z!)" if g_idx == 3 and exp_mask == 4 else ""
                        self.errors.append(
                            f"main.py:{lineno} '{name}' is assigned gamma.gamma({g_idx}), expected bitmask {exp_mask} for {label}{extra}."
                        )
                        break

            # Track `true_res` array variables ONLY when NOT reduced to a scalar!
            if self._is_unreduced_true_res(value):
                self.true_res_vars.add(name)
            else:
                self.true_res_vars.discard(name)

            # Track CuPy vs Host origin
            if self._is_definitely_host(value):
                self.host_vars.add(name)
                self.cupy_vars.discard(name)
            elif self._is_definitely_cupy(value):
                self.cupy_vars.add(name)
                self.host_vars.discard(name)

            if name in ("eps", "epsilon"):
                self.has_epsilon_tensor = True

            if isinstance(value, (ast.List, ast.Tuple)):
                self._check_gamma_list(value, lineno)

    # --- Calls ---

    def visit_Call(self, node: ast.Call) -> None:
        # 1. PyQUDA module calls
        call = self._extract_pyquda_call(node)
        if call is not None:
            self.calls.append(call)
            self._check_pyquda_call_semantics(node, call)

        # 2. Check literal gamma.gamma(mask) AND direct `from pyquda_utils.gamma import gamma; gamma(mask)` range 0..15
        is_direct_gamma = isinstance(node.func, ast.Name) and node.func.id in self.gamma_func_names
        is_attr_gamma = (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "gamma"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in self.gamma_aliases
        )
        if (is_attr_gamma or is_direct_gamma) and node.args:
            g_val = _const_int(node.args[0])
            if g_val is not None and not (0 <= g_val <= 15):
                self.errors.append(
                    f"main.py:{node.lineno} gamma.gamma({g_val}) index out of valid DeGrand-Rossi range 0..15."
                )

        # 3. Check `array.arrayAsNumpy(...)` missing `backend=`
        if isinstance(node.func, ast.Attribute) and node.func.attr == "arrayAsNumpy":
            has_backend_kw = any(kw.arg == "backend" for kw in node.keywords)
            if not has_backend_kw and len(node.args) < 2:
                self.errors.append(
                    f"main.py:{node.lineno} array.arrayAsNumpy() requires backend='cupy' (or use .get() on CuPy arrays)."
                )

        # 4. Check `core.gatherLattice(...)` and MPI reductions
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("gatherLattice", "allreduce", "reduce", "gather"):
            self.has_gather_or_reduce = True
        if isinstance(node.func, ast.Attribute) and node.func.attr == "gatherLattice":
            if self._gauge_use_depth > 0 or self._dirac_use_depth > 0:
                self.errors.append(
                    f"main.py:{node.lineno} core.gatherLattice() called inside with gauge.use() / dirac.useGauge(); "
                    "gatherLattice MUST run outside gauge/dirac context blocks."
                )
            if node.args and self._is_definitely_cupy(node.args[0]) and not self._is_definitely_host(node.args[0]):
                self.errors.append(
                    f"main.py:{node.lineno} core.gatherLattice() received a CuPy GPU array without host conversion; "
                    "convert explicitly via `.get()` or `array.arrayAsNumpy(x, backend='cupy')` first."
                )

        # 5. Check `np.einsum` / `np.asarray` / `np.array` / `np.conjugate` receiving raw CuPy GPU array
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id in self.numpy_aliases:
            if node.func.attr == "einsum":
                for arg in node.args[1:]:
                    if self._is_definitely_cupy(arg) and not self._is_definitely_host(arg):
                        self.errors.append(
                            f"main.py:{node.lineno} np.einsum() received a CuPy GPU array without `.get()`; "
                            "use opt_einsum.contract() on GPU or convert via `.get()` first."
                        )
                        break
                self._check_einsum_call(node)
            elif node.func.attr in ("asarray", "array", "conjugate", "conj") and node.args:
                if self._is_definitely_cupy(node.args[0]) and not self._is_definitely_host(node.args[0]):
                    self.errors.append(
                        f"main.py:{node.lineno} np.{node.func.attr}() received a CuPy GPU array without `.get()`; "
                        "CuPy forbids implicit NumPy conversion — call `.get()` or `array.arrayAsNumpy(x, backend='cupy')` first."
                    )

        # 6. Check `contract(...)` (opt_einsum)
        if (
            (isinstance(node.func, ast.Name) and node.func.id in self.contract_funcs)
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "contract")
        ):
            self._check_einsum_call(node)

        # 7. Check `gauge.stoutSmear(...)`
        if isinstance(node.func, ast.Attribute) and node.func.attr == "stoutSmear":
            self.has_stout_smear = True
            if isinstance(node.func.value, ast.Name):
                self.stout_smeared_gauges.add(node.func.value.id)
            if self.task_type == "wilson_loop":
                self.errors.append(
                    f"main.py:{node.lineno} wilson_loop task must NOT apply stoutSmear; use unsmeared gauge links."
                )

        # 8. Per-gauge lexical `pure_gauge.loadGauge(...)` and `covDev(...)` checking
        if isinstance(node.func, ast.Attribute) and node.func.attr == "loadGauge":
            if isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "pure_gauge":
                gauge_name = _dotted_name(node.func.value.value)
                self._loaded_pure_gauge_scopes[-1].add(gauge_name)
                if isinstance(node.func.value.value, ast.Name) and node.func.value.value.id in self.stout_smeared_gauges:
                    if self.task_type == "2pt_nonlocal":
                        self.errors.append(
                            f"main.py:{node.lineno} pure_gauge.loadGauge called on stout-smeared gauge '{node.func.value.value.id}'; "
                            "nonlocal shift MUST use unsmeared original gauge!"
                        )
            elif isinstance(node.func.value, ast.Name) and node.func.value.id.startswith("dirac"):
                self.warnings.append(
                    f"main.py:{node.lineno} prefer `with {node.func.value.id}.useGauge(gauge_stout):` over deprecated `.loadGauge()`."
                )

        if isinstance(node.func, ast.Attribute) and node.func.attr == "covDev":
            is_loaded = False
            if self._gauge_use_depth > 0:
                is_loaded = True
            elif isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "pure_gauge":
                gauge_name = _dotted_name(node.func.value.value)
                if gauge_name in self._loaded_pure_gauge_scopes[-1]:
                    is_loaded = True
            if not is_loaded:
                self.errors.append(
                    f"main.py:{node.lineno} covDev() called before `pure_gauge.loadGauge()` or outside `with gauge.use():`."
                )
            if isinstance(node.func.value, ast.Attribute) and isinstance(node.func.value.value, ast.Name):
                if node.func.value.value.id in self.stout_smeared_gauges and self.task_type == "2pt_nonlocal":
                    self.errors.append(
                        f"main.py:{node.lineno} covDev called on stout-smeared gauge '{node.func.value.value.id}'; "
                        "nonlocal shift MUST use unsmeared original gauge!"
                    )

        # 9. Check `gauge.loop(paths, weights)` 4-group requirement
        if isinstance(node.func, ast.Attribute) and node.func.attr == "loop":
            self.has_gauge_loop = True
            if len(node.args) >= 1 and isinstance(node.args[0], (ast.List, ast.Tuple)):
                if len(node.args[0].elts) != 4:
                    self.errors.append(
                        f"main.py:{node.lineno} gauge.loop() requires exactly 4 path groups (got {len(node.args[0].elts)}); "
                        "pad unused slots with a dummy path and weight 0.0."
                    )
            if len(node.args) >= 2 and isinstance(node.args[1], (ast.List, ast.Tuple)):
                if len(node.args[1].elts) != 4:
                    self.errors.append(
                        f"main.py:{node.lineno} gauge.loop() requires exactly 4 weights (got {len(node.args[1].elts)})."
                    )

        # 10. Check `invertPropagator` / `invert` / `getDirac` / `getClover`
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("invertPropagator", "invert", "invertSequential"):
            self.has_invert = True
            if self.task_type == "wilson_loop":
                self.errors.append(
                    f"main.py:{node.lineno} pure-gauge wilson_loop task must NOT call {node.func.attr}()."
                )
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("getDirac", "getClover"):
            if self.task_type == "wilson_loop":
                self.errors.append(
                    f"main.py:{node.lineno} pure-gauge wilson_loop task must NOT construct Dirac operator via {node.func.attr}()."
                )

        # 11. Check `gaussianSmear`
        if isinstance(node.func, ast.Attribute) and node.func.attr == "gaussianSmear":
            self.has_gaussian_smear = True
            self.warnings.append(
                f"main.py:{node.lineno} source.gaussianSmear() detected — verify the task explicitly requests Gaussian smearing (do NOT apply to point-source tasks)."
            )

        # 12. Check `source.sequential12(B, t_sink)`
        if isinstance(node.func, ast.Attribute) and node.func.attr == "sequential12":
            self.has_sequential12 = True
            if node.args and isinstance(node.args[0], ast.Name):
                self.seq12_calls.append((node.lineno, node.args[0].id))

        # 13. Check `np.savetxt(...)`, `open(..., 'w')`, and list appends feeding savetxt
        if isinstance(node.func, ast.Attribute) and node.func.attr == "savetxt":
            self.has_savetxt = True
            self.savetxt_calls.append((node.lineno, node))
            arr_arg = self._savetxt_array_arg(node)
            if arr_arg is not None:
                uses_gather = self._savetxt_values_use_gather(arr_arg)
                is_corr_like = self._expr_looks_like_correlator_output(arr_arg)
                self.savetxt_gather_checks.append((node.lineno, uses_gather, is_corr_like))
        if isinstance(node.func, ast.Name) and node.func.id == "open":
            mode_arg = node.args[1] if len(node.args) >= 2 else next((kw.value for kw in node.keywords if kw.arg == "mode"), None)
            if isinstance(mode_arg, ast.Constant) and "w" in str(mode_arg.value):
                self.has_file_write = True
        if isinstance(node.func, ast.Attribute) and node.func.attr == "write" and node.args:
            if not isinstance(node.args[0], ast.Constant):
                self.file_write_checks.append((node.lineno, self._expr_uses_gather_or_reduce(node.args[0])))
        if isinstance(node.func, ast.Attribute) and node.func.attr == "append" and isinstance(node.func.value, ast.Name) and node.args:
            self.list_appends.setdefault(node.func.value.id, []).append(node.args[0])
            if self._savetxt_values_use_gather(node.args[0]):
                self.gathered_vars.add(node.func.value.id)
            if self._in_z_loop > 0 and isinstance(node.args[0], ast.Name) and "prop" in node.args[0].id.lower():
                self.warnings.append(
                    f"main.py:{node.lineno} storing shifted LatticePropagator objects in a list inside a z-loop risks GPU OOM; "
                    "stream one z separation at a time and free GPU blocks."
                )

        # 14. Check inline literal gamma lists
        for arg in node.args:
            if isinstance(arg, (ast.List, ast.Tuple)):
                self._check_gamma_list(arg, node.lineno)

        self.generic_visit(node)

    def _is_latt_info_expr(self, expr: ast.expr) -> bool:
        if isinstance(expr, ast.Name) and expr.id in self.latt_info_vars:
            return True
        if isinstance(expr, ast.Attribute) and expr.attr == "latt_info":
            return True
        if isinstance(expr, ast.Call):
            if isinstance(expr.func, ast.Attribute) and expr.func.attr == "LatticeInfo":
                return True
            if isinstance(expr.func, ast.Name) and expr.func.id == "LatticeInfo":
                return True
        return False

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in _LATT_INFO_BAD_GRID_ATTRS and self._is_latt_info_expr(node.value):
            target_attr, axis = _LATT_INFO_BAD_GRID_ATTRS[node.attr]
            recv = _dotted_name(node.value) or "latt_info"
            self.errors.append(
                f"main.py:{node.lineno} LatticeInfo has no attribute '.{node.attr}' (raises AttributeError in PyQUDA); "
                f"use '{recv}.{target_attr}[{axis}]' (or '{recv}.grid_coord[{axis}]' / '{recv}.grid_size[{axis}]' / "
                f"core.getGridCoord()[{axis}] / core.getGridSize()[{axis}])."
            )
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        # Only chained comparisons (e.g. `0 < p.true_res < 1`) inherently force boolean
        # evaluation on an array; single comparisons like `(p.true_res > 0).all()` are valid
        # array expressions and are checked when consumed in boolean contexts (if/while/and/or/not/assert).
        if len(node.ops) > 1:
            self._check_true_res_compare(node, node.lineno)
        self.generic_visit(node)

    def visit_List(self, node: ast.List) -> None:
        self._check_gamma_list(node, node.lineno)
        self.generic_visit(node)

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self._check_gamma_list(node, node.lineno)
        self.generic_visit(node)

    # --- Final cross-statement domain validations ---

    def finalize(self) -> None:
        # 1. Valence quark mass check (all flavors + specific sea-mass diagnostic)
        preset_name = self._infer_preset_name()
        if preset_name and preset_name in self.presets:
            pdata = self.presets[preset_name]
            cfg_path = str(pdata.get("cfg_path", ""))
            qmass = pdata.get("quark_mass") or {}
            sea_ms = extract_sea_strange_mass(cfg_path)
            if isinstance(qmass, dict):
                for ln, vname, flav_name, fval in self.flavor_mass_assignments:
                    if flav_name not in qmass:
                        continue
                    expected_mass = float(qmass[flav_name])
                    if (
                        flav_name == "strange"
                        and sea_ms is not None
                        and abs(float(sea_ms) - expected_mass) > 1e-9
                        and abs(fval - float(sea_ms)) < 1e-6
                    ):
                        self.errors.append(
                            f"main.py:{ln} {vname}={fval} uses the {preset_name} SEA strange mass from the .lime filename "
                            f"instead of the VALENCE strange mass {expected_mass:.4f}!"
                        )
                    elif abs(fval - expected_mass) > 1e-6:
                        self.errors.append(
                            f"main.py:{ln} {vname}={fval} disagrees with {preset_name} valence {flav_name} mass {expected_mass}!"
                        )

        # 2. 3pt dagger operand checks (meson 3pt ONE dagger vs baryon 3pt TWO daggers)
        is_meson_3pt = self.task_type == "3pt_meson" or (
            self.task_type is None and self.has_sequential12 and not self.has_epsilon_tensor
        )
        is_baryon_3pt = self.task_type == "3pt_baryon" or (
            self.task_type is None and self.has_sequential12 and self.has_epsilon_tensor
        )
        if is_meson_3pt and self.seq12_calls:
            for seq_ln, b_var in self.seq12_calls:
                dag_ln = self.b_daggered_vars.get(b_var)
                if dag_ln is not None and dag_ln < seq_ln:
                    self.errors.append(
                        f"main.py:{dag_ln} meson 3pt sink block '{b_var}' has an erroneous G5-dagger applied before "
                        f"source.sequential12({b_var}, ...) on line {seq_ln}. Meson 3pt uses ONE dagger only (on prop_seq, NOT on B)!"
                    )
            if self.seq_prop_vars:
                # For antiquark-spectator meson 3pt (uses Gamma_*_bar), prop_seq MUST be G5-daggered;
                # for general meson 3pt, at least ONE propagator must be G5-daggered!
                uses_antiquark_spec = any(b in self.antiquark_spec_sink_blocks for _, b in self.seq12_calls)
                if uses_antiquark_spec and not (self.seq_prop_vars & self.any_prop_daggered):
                    self.errors.append(
                        f"main.py: meson 3pt sequential propagator {sorted(self.seq_prop_vars)} is missing the required "
                        "G5-dagger (`G5 @ prop_seq.conj().T @ G5`) before current contraction."
                    )
                elif not self.any_prop_daggered:
                    self.errors.append(
                        "main.py: meson 3pt performs no G5-dagger conjugation on either prop_seq or the forward antiquark propagator."
                    )
                if uses_antiquark_spec:
                    self._check_3pt_dagger_dataflow(kind="meson 3pt", require_seq_dagger=True)
                else:
                    self._check_3pt_dagger_dataflow(kind="meson 3pt", require_seq_dagger=False)
        if is_baryon_3pt and self.seq12_calls:
            for seq_ln, b_var in self.seq12_calls:
                if b_var not in self.b_daggered_vars:
                    self.errors.append(
                        f"main.py:{seq_ln} baryon 3pt sink block '{b_var}' is missing the required first G5-dagger before source.sequential12()."
                    )
            if self.seq_prop_vars and not (self.seq_prop_vars & self.any_prop_daggered):
                self.errors.append(
                    f"main.py: baryon 3pt sequential propagator {sorted(self.seq_prop_vars)} is missing the required "
                    "second G5-dagger (`G5 @ prop_seq.conj().T @ G5`) before current contraction."
                )
            elif self.seq_prop_vars:
                self._check_3pt_dagger_dataflow(kind="baryon 3pt", require_seq_dagger=True)

        # 3. Multi-rank gatherLattice enforcement (per-write gathered provenance captured at call site!)
        if (
            isinstance(self.grid_size, list)
            and len(self.grid_size) == 4
            and math.prod(self.grid_size) > 1
            and self.has_invert
            and (self.has_savetxt or self.has_file_write)
        ):
            if not self.has_gather_or_reduce:
                self.errors.append(
                    f"main.py: multi-rank script with grid_size={self.grid_size} (prod={math.prod(self.grid_size)}) "
                    "saves output without calling core.gatherLattice() to combine MPI ranks."
                )
            else:
                # Check EVERY correlator savetxt write individually (one gathered save must NOT mask a rank-local save!)
                for ln, uses_gather, is_corr_like in self.savetxt_gather_checks:
                    if not uses_gather and is_corr_like:
                        self.errors.append(
                            f"main.py:{ln} np.savetxt writes a rank-local correlator on a multi-rank grid "
                            f"({self.grid_size}) without core.gatherLattice()/MPI reduction."
                        )
                all_checks = [(ln, ug) for ln, ug, _ in self.savetxt_gather_checks] + list(self.file_write_checks)
                if all_checks and not any(ug for _, ug in all_checks):
                    first_ln = all_checks[0][0]
                    self.errors.append(
                        f"main.py:{first_ln} multi-rank script calls gatherLattice/MPI reduction, "
                        "but no saved output depends on any gathered result (writes rank-local data only)."
                    )

        # 4. Expected einsum verification (NO blind watermark trust!)
        if self.expected_einsum_substrings:
            norm_extracted = [re.sub(r"\s+", "", s) for s in self.extracted_einsums]
            for expected in self.expected_einsum_substrings:
                norm_exp = re.sub(r"\s+", "", expected)
                if not any(norm_exp in got for got in norm_extracted):
                    self.errors.append(
                        f"main.py: expected einsum subscript {expected!r} not found in any AST contract()/einsum() call "
                        f"(extracted: {self.extracted_einsums[:8]})."
                    )
        elif "# FROM generate_einsum" in self.source and not self.extracted_einsums:
            self.warnings.append(
                "main.py: '# FROM generate_einsum' comment found but no literal contract() subscript could be verified."
            )

        # 5. AST-tracked correlator `.txt` output schema validation
        is_corr_task = (
            self.task_type in _CORRELATOR_TASK_TYPES
            or (self.task_type is None and self.has_invert and self.has_savetxt)
        )
        if is_corr_task and self.savetxt_calls:
            self._check_correlator_output_schema()

        # 6. Flat LQCD style warnings
        if self.has_argparse:
            self.warnings.append("Style: avoid argparse in flat PyQUDA production scripts; use sys.argv[1], sys.argv[2].")
        if self.has_logging:
            self.warnings.append("Style: avoid logging boilerplate in flat PyQUDA scripts; use simple rank-0 print().")
        if self.has_main_guard:
            self.warnings.append("Style: prefer flat top-to-bottom PyQUDA scripts without `if __name__ == '__main__':` wrappers.")

    # --- Internal helpers ---

    def _infer_preset_name(self) -> str | None:
        if self.ensemble_preset:
            for k in self.presets:
                if k.lower() == self.ensemble_preset.lower():
                    return k
        for name, data in self.presets.items():
            cfg = str(data.get("cfg_path", ""))
            m = re.search(r"beta[0-9.]+_mu-[0-9.]+_ms-[0-9.]+_L\d+x\d+", cfg)
            if m and m.group(0) in self.source:
                return name
        if self.latt_size == [24, 24, 24, 72] and "C24P29" in self.presets:
            return "C24P29"
        return None

    def _resolve_int_list(self, node: ast.AST | None) -> list[int] | None:
        direct = _const_int_list(node)
        if direct is not None:
            return direct
        if isinstance(node, ast.Name) and node.id in self.int_list_vars:
            return self.int_list_vars[node.id]
        return None

    def _extract_pyquda_call(self, node: ast.Call) -> _PyQUDACall | None:
        func = node.func
        if not isinstance(func, ast.Attribute) or not isinstance(func.value, ast.Name):
            return None
        alias = func.value.id
        mod = self.alias_to_module.get(alias)
        if mod is None and alias not in _PYQUDA_ALIAS_TO_MODULE:
            return None
        if mod is None:
            mod = _PYQUDA_ALIAS_TO_MODULE[alias]
        return _PyQUDACall(
            lineno=node.lineno,
            module_alias=alias,
            module_name=mod,
            attr_name=func.attr,
            positional_arg_count=len(node.args),
            keyword_arg_names=[kw.arg for kw in node.keywords if kw.arg],
        )

    def _check_pyquda_call_semantics(self, node: ast.Call, call: _PyQUDACall) -> None:
        for kw in node.keywords:
            if kw.arg in _PATH_PARAMETER_NAMES:
                if isinstance(kw.value, ast.Constant) and kw.value.value is None:
                    self.errors.append(
                        f"main.py:{node.lineno} {kw.arg} should be omitted or set to a valid path, not None"
                    )
                elif isinstance(kw.value, ast.Constant) and kw.value.value == "None":
                    self.errors.append(
                        f"main.py:{node.lineno} {kw.arg} should be omitted or set to a valid path, not string 'None'"
                    )
                elif isinstance(kw.value, ast.Name) and kw.value.id in self.none_names:
                    self.errors.append(
                        f"main.py:{node.lineno} {kw.arg} uses name {kw.value.id!r} known to be None"
                    )

        # Check `core.init(grid_size, latt_size, ...)` argument roles
        if call.module_name == "pyquda_utils.core" and call.attr_name == "init":
            grid_arg = node.args[0] if len(node.args) >= 1 else next((kw.value for kw in node.keywords if kw.arg == "grid_size"), None)
            latt_arg = node.args[1] if len(node.args) >= 2 else next((kw.value for kw in node.keywords if kw.arg == "latt_size"), None)
            if grid_arg is not None and latt_arg is not None:
                g_name = grid_arg.id if isinstance(grid_arg, ast.Name) else ""
                l_name = latt_arg.id if isinstance(latt_arg, ast.Name) else ""
                g_val = self._resolve_int_list(grid_arg)
                l_val = self._resolve_int_list(latt_arg)
                if g_name in ("latt_size", "lattice_size") or l_name in ("grid_size", "process_grid"):
                    self.errors.append(
                        f"main.py:{node.lineno} core.init() expects (grid_size, latt_size) order, "
                        f"got ({g_name or g_val}, {l_name or l_val})."
                    )
                elif (
                    g_val is not None
                    and l_val is not None
                    and len(g_val) == 4
                    and len(l_val) == 4
                    and math.prod(g_val) > math.prod(l_val)
                ):
                    self.errors.append(
                        f"main.py:{node.lineno} core.init() first arg {g_val} has larger volume than second arg {l_val}; "
                        "core.init(grid_size, latt_size) takes grid_size FIRST and latt_size SECOND."
                    )

        if call.module_name == "pyquda_utils.core" and call.attr_name == "invert":
            for kw in node.keywords:
                if kw.arg == "phase":
                    self.errors.append(
                        f"main.py:{node.lineno} core.invert should not receive keyword argument 'phase'"
                    )
        if call.module_name == "pyquda_utils.core" and call.attr_name == "getArrayModule":
            self.errors.append(
                f"main.py:{node.lineno} pyquda_utils.core.getArrayModule is not a supported API in PyQUDA."
            )
        if call.module_name == "pyquda_utils.core" and call.attr_name == "gatherLattice2":
            self.errors.append(
                f"main.py:{node.lineno} pyquda_utils.core.gatherLattice2 is non-standard; use core.gatherLattice(arr, axes)."
            )

    def _is_contract_call(self, node: ast.Call) -> bool:
        return (
            (isinstance(node.func, ast.Name) and node.func.id in self.contract_funcs)
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "contract")
        )

    def _is_definitely_host(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Call):
            if self._is_contract_call(node):
                ops = node.args[1:]
                if ops and all(self._is_definitely_host(op) for op in ops):
                    return True
                return False
            if isinstance(node.func, ast.Attribute):
                if node.func.attr in ("get", "getHost", "asnumpy", "arrayAsNumpy"):
                    return True
                if isinstance(node.func.value, ast.Name) and node.func.value.id in self.numpy_aliases:
                    return True
            if isinstance(node.func, ast.Name) and node.func.id in ("float", "int", "complex", "list", "tuple"):
                return True
        if isinstance(node, ast.Subscript):
            return self._is_definitely_host(node.value)
        if isinstance(node, ast.Attribute) and node.attr in ("real", "imag"):
            return self._is_definitely_host(node.value)
        if isinstance(node, ast.Name) and node.id in self.host_vars:
            return True
        return False

    def _is_definitely_cupy(self, node: ast.AST) -> bool:
        if self._is_definitely_host(node):
            return False
        if isinstance(node, ast.Attribute):
            if node.attr == "data":
                return True
            if node.attr in ("real", "imag", "T"):
                return self._is_definitely_cupy(node.value)
        if isinstance(node, ast.Call):
            if self._is_contract_call(node):
                ops = node.args[1:]
                # Infer backend from operands: CuPy if any operand is CuPy (or if non-host)
                if ops and all(self._is_definitely_host(op) for op in ops):
                    return False
                return any(self._is_definitely_cupy(op) for op in ops)
            if isinstance(node.func, ast.Attribute):
                if node.func.attr in ("conj", "conjugate", "lexico", "copy"):
                    return self._is_definitely_cupy(node.func.value) or node.func.attr == "lexico"
                if isinstance(node.func.value, ast.Name) and node.func.value.id in self.cupy_aliases:
                    return True
        if isinstance(node, ast.Subscript):
            return self._is_definitely_cupy(node.value)
        if isinstance(node, (ast.BinOp, ast.UnaryOp)):
            if isinstance(node, ast.UnaryOp):
                return self._is_definitely_cupy(node.operand)
            return self._is_definitely_cupy(node.left) or self._is_definitely_cupy(node.right)
        if isinstance(node, ast.Name) and node.id in self.cupy_vars:
            return True
        return False

    def _is_scalar_index_expr(self, idx_node: ast.AST) -> bool:
        """True if subscript index selects a single scalar element (NOT empty tuple, slice, or fancy index)."""
        if isinstance(idx_node, (ast.Slice, ast.List, ast.Set, ast.Dict, ast.Compare, ast.ListComp)):
            return False
        if isinstance(idx_node, ast.Tuple):
            # Empty tuple `arr[()]` returns the full 1D array in NumPy (NOT a scalar)!
            return bool(idx_node.elts) and all(self._is_scalar_index_expr(e) for e in idx_node.elts)
        if isinstance(idx_node, ast.Constant):
            return isinstance(idx_node.value, int) and not isinstance(idx_node.value, bool)
        if isinstance(idx_node, ast.UnaryOp) and isinstance(idx_node.op, (ast.UAdd, ast.USub)):
            return self._is_scalar_index_expr(idx_node.operand)
        if isinstance(idx_node, ast.BinOp):
            return self._is_scalar_index_expr(idx_node.left) and self._is_scalar_index_expr(idx_node.right)
        if isinstance(idx_node, ast.Call):
            if isinstance(idx_node.func, ast.Name) and idx_node.func.id in ("int", "len", "abs", "min", "max"):
                return True
            if isinstance(idx_node.func, ast.Attribute) and idx_node.func.attr == "item":
                return True
            return False
        if isinstance(idx_node, ast.Name):
            # Treat a variable holding a list/array literal as non-scalar fancy index
            bound = self.var_exprs.get(idx_node.id)
            if isinstance(bound, (ast.List, ast.Tuple, ast.Slice)):
                return False
            if isinstance(bound, ast.Call) and isinstance(bound.func, ast.Attribute) and bound.func.attr in ("array", "asarray", "arange", "nonzero", "where"):
                return False
            return True
        return False

    def _is_unreduced_true_res(self, node: ast.AST) -> bool:
        """Recursively check whether `node` evaluates to an UNREDUCED true_res array.

        Propagates scalar reductions through arithmetic (`2 * max(p.true_res)` -> False)
        and method reductions (`(p.true_res > 0).all()` -> False) while catching bare arrays,
        array-preserving methods (`p.true_res.astype(float)`), empty-tuple indexing (`p.true_res[()]`),
        slices (`p.true_res[:]`), and fancy indexing (`p.true_res[[0, 1]]`).
        """
        if isinstance(node, ast.Attribute) and node.attr in ("true_res", "true_res_hq"):
            return True
        if isinstance(node, ast.Name) and node.id in self.true_res_vars:
            return True
        if isinstance(node, ast.Compare):
            if all(isinstance(op, (ast.Is, ast.IsNot)) for op in node.ops):
                return False
            return self._is_unreduced_true_res(node.left) or any(
                self._is_unreduced_true_res(c) for c in node.comparators
            )
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value in ("true_res", "true_res_hq")
            ):
                return True
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("all", "any", "max", "min", "sum", "mean", "item"):
                return False
            if isinstance(node.func, ast.Name) and node.func.id in ("all", "any", "max", "min", "sum", "len", "float", "int"):
                return False
            # Array-preserving method call on receiver (e.g. `p.true_res.astype(float)`, `.copy()`, `.reshape(...)`)
            if isinstance(node.func, ast.Attribute) and self._is_unreduced_true_res(node.func.value):
                return True
            return any(self._is_unreduced_true_res(a) for a in node.args)
        if isinstance(node, ast.Subscript):
            if self._is_unreduced_true_res(node.value):
                return not self._is_scalar_index_expr(node.slice)
            return False
        if isinstance(node, ast.BinOp):
            return self._is_unreduced_true_res(node.left) or self._is_unreduced_true_res(node.right)
        if isinstance(node, ast.UnaryOp):
            return self._is_unreduced_true_res(node.operand)
        if isinstance(node, ast.IfExp):
            return self._is_unreduced_true_res(node.body) or self._is_unreduced_true_res(node.orelse)
        return False

    def _check_true_res_compare(self, node: ast.Compare, lineno: int) -> None:
        if all(isinstance(op, (ast.Is, ast.IsNot)) for op in node.ops):
            return
        if self._is_unreduced_true_res(node.left):
            self._emit_true_res_err(lineno)
            return
        for comp in node.comparators:
            if self._is_unreduced_true_res(comp):
                self._emit_true_res_err(lineno)
                return

    def _check_true_res_bool_context(self, node: ast.AST, lineno: int) -> None:
        """Check an `if`/`while` test expression for bare array truthiness on true_res."""
        if isinstance(node, ast.Compare):
            self._check_true_res_compare(node, lineno)
            return
        if isinstance(node, ast.BoolOp):
            for val in node.values:
                self._check_true_res_bool_context(val, lineno)
            return
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            self._check_true_res_bool_context(node.operand, lineno)
            return
        if self._is_unreduced_true_res(node):
            self._emit_true_res_err(lineno)

    def _emit_true_res_err(self, lineno: int) -> None:
        self.errors.append(
            f"main.py:{lineno} inv_param.true_res is a 12-element array (not a scalar); "
            "use np.all(np.isfinite(true_res)) / np.max(true_res) instead of bare truthiness or array comparison."
        )

    def _check_gamma_list(self, seq: ast.List | ast.Tuple, lineno: int) -> None:
        indices: list[int] = []
        for elt in seq.elts:
            idx = _gamma_call_index(elt, self.gamma_aliases, self.gamma_func_names)
            if idx is None and isinstance(elt, ast.Name) and elt.id in self.gamma_var_indices:
                idx = self.gamma_var_indices[elt.id]
            if idx is not None:
                indices.append(idx)
        if 1 in indices and 2 in indices and 3 in indices and 4 not in indices:
            self.errors.append(
                f"main.py:{lineno} spatial gamma list contains gamma(1), gamma(2), gamma(3): "
                "gamma.gamma(3) is gamma_1@gamma_2, NOT gamma_z! Use [gamma(1), gamma(2), gamma(4)]."
            )

    def _expr_uses_gather_or_reduce(self, expr: ast.AST, _seen: set[str] | None = None) -> bool:
        """True if `expr` evaluates to data derived from gatherLattice/MPI reduction.

        Excludes pure metadata/index queries (`.shape`, `.size`, `.ndim`, `.dtype`, `len()`,
        `range()`, `np.arange()`, and subscript indices) so an index column like
        `t = np.arange(c3_t.shape[0])` is never misclassified as gathered correlator data.
        """
        seen = set() if _seen is None else _seen
        if isinstance(expr, ast.Call):
            if isinstance(expr.func, ast.Attribute):
                if expr.func.attr in ("gatherLattice", "allreduce", "reduce", "gather"):
                    return True
                if expr.func.attr in ("arange", "linspace"):
                    return False
                if self._expr_uses_gather_or_reduce(expr.func.value, seen):
                    return True
            elif isinstance(expr.func, ast.Name):
                if expr.func.id in ("len", "range"):
                    return False
            return any(self._expr_uses_gather_or_reduce(a, seen) for a in expr.args) or any(
                self._expr_uses_gather_or_reduce(kw.value, seen) for kw in expr.keywords
            )
        if isinstance(expr, ast.Attribute):
            if expr.attr in ("shape", "size", "ndim", "dtype", "itemsize", "nbytes"):
                return False
            return self._expr_uses_gather_or_reduce(expr.value, seen)
        if isinstance(expr, ast.Subscript):
            # Gather provenance of `arr[idx]` comes from `arr`, NOT from the index expression `idx`.
            return self._expr_uses_gather_or_reduce(expr.value, seen)
        if isinstance(expr, ast.Name):
            if expr.id in self.gathered_vars:
                return True
            if expr.id not in seen:
                seen.add(expr.id)
                if expr.id in self.var_exprs and self._expr_uses_gather_or_reduce(self.var_exprs[expr.id], seen):
                    return True
                for app_ex in self.list_appends.get(expr.id, []):
                    if self._expr_uses_gather_or_reduce(app_ex, seen):
                        return True
            return False
        if isinstance(expr, ast.BinOp):
            return self._expr_uses_gather_or_reduce(expr.left, seen) or self._expr_uses_gather_or_reduce(expr.right, seen)
        if isinstance(expr, ast.UnaryOp):
            return self._expr_uses_gather_or_reduce(expr.operand, seen)
        if isinstance(expr, ast.BoolOp):
            return any(self._expr_uses_gather_or_reduce(v, seen) for v in expr.values)
        if isinstance(expr, ast.IfExp):
            return self._expr_uses_gather_or_reduce(expr.body, seen) or self._expr_uses_gather_or_reduce(expr.orelse, seen)
        if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
            return any(self._expr_uses_gather_or_reduce(e, seen) for e in expr.elts)
        if isinstance(expr, ast.Dict):
            return any(v is not None and self._expr_uses_gather_or_reduce(v, seen) for v in expr.values)
        if isinstance(expr, ast.JoinedStr):
            return any(self._expr_uses_gather_or_reduce(v, seen) for v in expr.values)
        if isinstance(expr, ast.FormattedValue):
            return self._expr_uses_gather_or_reduce(expr.value, seen)
        if isinstance(expr, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
            return self._expr_uses_gather_or_reduce(expr.elt, seen) or any(
                self._expr_uses_gather_or_reduce(gen.iter, seen) for gen in expr.generators
            )
        if isinstance(expr, ast.Starred):
            return self._expr_uses_gather_or_reduce(expr.value, seen)
        return False

    def _expr_has_real_or_imag(self, expr: ast.AST, _seen: set[str] | None = None) -> bool:
        """True if `expr` (or an assigned variable feeding it) extracts `.real` or `.imag`."""
        seen = set() if _seen is None else _seen
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Attribute) and sub.attr in ("real", "imag"):
                return True
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr in ("real", "imag"):
                return True
            if isinstance(sub, ast.Name) and sub.id not in seen and sub.id in self.var_exprs:
                seen.add(sub.id)
                if self._expr_has_real_or_imag(self.var_exprs[sub.id], seen):
                    return True
        return False

    def _extract_table_column_groups(
        self,
        expr: ast.AST,
        *,
        _seen: set[str] | None = None,
        depth: int = 0,
    ) -> list[list[ast.expr]]:
        """Extract column-expression lists from stacked correlator tables (column_stack, vstack, stack, c_, rows)."""
        if depth >= 6:
            return []
        seen = set() if _seen is None else _seen
        if isinstance(expr, ast.Name):
            if expr.id in seen:
                return []
            seen = set(seen)
            seen.add(expr.id)
            groups: list[list[ast.expr]] = []
            appends = self.list_appends.get(expr.id, [])
            if appends:
                for app_ex in appends:
                    sub_groups = self._extract_table_column_groups(app_ex, _seen=seen, depth=depth + 1)
                    if sub_groups:
                        groups.extend(sub_groups)
                    elif isinstance(app_ex, (ast.List, ast.Tuple)) and len(app_ex.elts) >= 2:
                        groups.append(list(app_ex.elts))
                if groups:
                    return groups
            sub_assigns = self.subscript_assign_exprs.get(expr.id, [])
            base_groups: list[list[ast.expr]] = []
            if expr.id in self.var_exprs:
                base_groups = self._extract_table_column_groups(self.var_exprs[expr.id], _seen=seen, depth=depth + 1)
            if sub_assigns:
                if base_groups:
                    merged_groups = [list(cols) for cols in base_groups]
                    for sl_node, val_node in sub_assigns:
                        col_idx: int | None = None
                        if isinstance(sl_node, ast.Tuple) and len(sl_node.elts) >= 2:
                            col_idx = _const_int(sl_node.elts[-1])
                        for cols in merged_groups:
                            if col_idx is not None and -len(cols) <= col_idx < len(cols):
                                cols[col_idx] = val_node
                            else:
                                cols.append(val_node)
                    return merged_groups
                if len(sub_assigns) >= 2:
                    return [[val for _, val in sub_assigns]]
                # Single subscript write onto an opaque base array: still validate that written value
                return [[sub_assigns[0][1]]]
            return base_groups
        if isinstance(expr, ast.Attribute) and expr.attr == "T":
            return self._extract_table_column_groups(expr.value, _seen=seen, depth=depth + 1)
        if isinstance(expr, ast.Subscript):
            if isinstance(expr.value, ast.Attribute) and expr.value.attr == "c_":
                if isinstance(expr.slice, ast.Tuple) and len(expr.slice.elts) >= 2:
                    return [list(expr.slice.elts)]
            return self._extract_table_column_groups(expr.value, _seen=seen, depth=depth + 1)
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
            attr = expr.func.attr
            if attr in ("transpose", "reshape", "astype", "copy"):
                return self._extract_table_column_groups(expr.func.value, _seen=seen, depth=depth + 1)
            if attr in ("asarray", "array") and expr.args:
                return self._extract_table_column_groups(expr.args[0], _seen=seen, depth=depth + 1)
            if attr in ("column_stack", "vstack", "hstack", "stack", "concatenate") and expr.args:
                arg0 = expr.args[0]
                if isinstance(arg0, ast.Name):
                    # e.g. np.vstack(rows) where rows holds column_stack chunks or row tuples
                    sub_groups = self._extract_table_column_groups(arg0, _seen=seen, depth=depth + 1)
                    if sub_groups:
                        return sub_groups
                elif isinstance(arg0, (ast.Tuple, ast.List)) and arg0.elts:
                    # Check if elements themselves are nested table builders (e.g. np.vstack([cs1, cs2]))
                    nested: list[list[ast.expr]] = []
                    for elt in arg0.elts:
                        nested.extend(self._extract_table_column_groups(elt, _seen=seen, depth=depth + 1))
                    if nested:
                        return nested
                    if len(arg0.elts) >= 2:
                        return [list(arg0.elts)]
        return []

    def _savetxt_values_use_gather(self, expr: ast.AST) -> bool:
        """Verify gather provenance on correlator value columns independently of index columns."""
        groups = self._extract_table_column_groups(expr)
        if groups:
            for cols in groups:
                real_imag_cols = [c for c in cols if self._expr_has_real_or_imag(c)]
                trailing_vals = cols[-2:] if len(cols) >= 3 else cols[-1:]
                # Check all explicit .real/.imag columns AND trailing value columns (catches `out[:, 2] = local_vals`)
                val_cols: list[ast.expr] = list(real_imag_cols)
                for tc in trailing_vals:
                    if tc not in val_cols:
                        val_cols.append(tc)
                if not all(self._expr_uses_gather_or_reduce(c) for c in val_cols):
                    return False
            return True
        return self._expr_uses_gather_or_reduce(expr)

    def _expr_looks_like_correlator_output(self, expr: ast.AST) -> bool:
        """True if `expr` (or variables feeding it) builds a correlator table/array (`.real`/`.imag`/`.get()`/contraction)."""
        related = self._collect_ast_exprs_for_output(expr)
        for rnode in related:
            for sub in ast.walk(rnode):
                if isinstance(sub, ast.Attribute) and sub.attr in ("real", "imag", "get"):
                    return True
                if isinstance(sub, ast.Call) and self._is_contract_call(sub):
                    return True
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr in ("column_stack", "vstack"):
                    return True
        return False

    @staticmethod
    def _strip_conj(expr: ast.expr) -> tuple[ast.expr, bool]:
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
            if expr.func.attr in ("conj", "conjugate"):
                if expr.args:
                    return expr.args[0], True
                return expr.func.value, True
        return expr, False

    def _canonical_operand_dump(self, expr: ast.expr) -> str:
        if isinstance(expr, ast.Name) and expr.id in self.var_exprs:
            return ast.dump(self.var_exprs[expr.id])
        return ast.dump(expr)

    @staticmethod
    def _implicit_einsum_rhs(lhs: str) -> str:
        """Compute NumPy/opt_einsum implicit output labels (letters appearing exactly once in lhs)."""
        letters = lhs.replace(",", "").replace("...", "")
        prefix = "..." if "..." in lhs else ""
        return prefix + "".join(sorted(ch for ch in set(letters) if letters.count(ch) == 1))

    def _extract_data_view_root(self, expr: ast.expr) -> str | None:
        """Return root container name if `expr` is a direct view of `prop.data` (without `.copy()`)."""
        if isinstance(expr, ast.Attribute) and expr.attr == "data" and isinstance(expr.value, ast.Name):
            return self.container_aliases.get(expr.value.id, expr.value.id)
        if isinstance(expr, ast.Subscript):
            return self._extract_data_view_root(expr.value)
        if isinstance(expr, ast.Name) and expr.id in self.data_view_aliases:
            return self.data_view_aliases[expr.id]
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
            if expr.func.attr in ("view", "reshape", "transpose"):
                return self._extract_data_view_root(expr.func.value)
        return None

    def _is_self_norm_diagnostic(self, call: ast.Call, subs: str | None) -> bool:
        """True for 2-operand diagnostic norms (scalar `->` or conjugate self-norm `X.conj(), X` with identical indices)."""
        ops = call.args[1:]
        if len(ops) != 2:
            return False
        if subs is None:
            return False
        compact = re.sub(r"\s+", "", subs)
        if "->" in compact:
            lhs, rhs = compact.split("->", 1)
        else:
            lhs = compact
            rhs = self._implicit_einsum_rhs(lhs)
        # Any 2-operand scalar norm/overlap (explicit `->` or implicit empty output) is a diagnostic
        if rhs == "":
            return True
        # Conjugate self-norm retaining time/site axes: identical subscripts on both operands,
        # exactly one operand conjugated, and identical base operand (e.g. `prop_seq.data.conj(), prop_seq.data`)
        groups = lhs.split(",")
        if len(groups) == 2 and groups[0] == groups[1]:
            base0, conj0 = self._strip_conj(ops[0])
            base1, conj1 = self._strip_conj(ops[1])
            if conj0 != conj1 and (
                ast.dump(base0) == ast.dump(base1)
                or self._canonical_operand_dump(base0) == self._canonical_operand_dump(base1)
            ):
                return True
        return False

    def _classify_prop_expr(self, expr: ast.expr) -> tuple[bool, bool, bool]:
        """Classify `expr` at the current AST position as `(is_dag_seq, is_dag_fwd, is_raw_seq)`."""
        # 1. Inline G5-dagger expression (e.g., `contract('AB,wtzyxCBab,CD->wtzyxADba', G5, prop.data.conj(), G5)`)
        dvars = self._extract_daggered_vars(expr)
        if dvars:
            is_high_rank = True
            if isinstance(expr, ast.Call) and self._is_contract_call(expr) and expr.args:
                sub_arg = expr.args[0]
                subs: str | None = None
                if isinstance(sub_arg, ast.Constant) and isinstance(sub_arg.value, str):
                    subs = sub_arg.value
                elif isinstance(sub_arg, ast.Name) and sub_arg.id in self.string_vars:
                    subs = self.string_vars[sub_arg.id]
                if subs is not None and "->" in subs:
                    rhs = re.sub(r"\s+", "", subs).split("->", 1)[1]
                    is_high_rank = len(rhs.replace("wtzyx", "").replace("...", "")) >= 2
            if is_high_rank:
                if dvars & (self.current_seq_prop_vars | self.seq_prop_vars):
                    return True, False, False
                return False, True, False

        # 2. Direct variable reference
        if isinstance(expr, ast.Name):
            return (
                expr.id in self.current_daggered_seq_vars,
                expr.id in self.current_daggered_fwd_vars,
                expr.id in self.current_seq_prop_vars,
            )

        # 3. `.data` attribute or slice preserving tensor provenance
        if isinstance(expr, ast.Attribute) and expr.attr == "data":
            return self._classify_prop_expr(expr.value)
        if isinstance(expr, ast.Subscript):
            return self._classify_prop_expr(expr.value)

        # 4. Sequential inversion call or array-copy/cast wrapper
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
            attr = expr.func.attr
            if attr in ("invertPropagator", "invert", "invertSequential"):
                if any(isinstance(a, ast.Name) and a.id in self.seq_src_vars for a in expr.args):
                    return False, False, True
            if attr in ("copy", "astype", "view", "reshape", "transpose", "get"):
                return self._classify_prop_expr(expr.func.value)
            if attr in ("conj", "conjugate"):
                # Bare `.conj()` without G5 is NOT a G5-dagger, but still references any raw seq prop inside.
                target_arg = expr.args[0] if expr.args else expr.func.value
                _, _, rs = self._classify_prop_expr(target_arg)
                return False, False, rs
            if attr in ("asarray", "array") and expr.args:
                return self._classify_prop_expr(expr.args[0])

        # 5. Sign flip or scalar scaling (`-prop_fwd_dag.data`, `phase * prop_fwd_dag.data`)
        if isinstance(expr, ast.UnaryOp):
            return self._classify_prop_expr(expr.operand)
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Mult, ast.Div)):
            ds1, df1, rs1 = self._classify_prop_expr(expr.left)
            ds2, df2, rs2 = self._classify_prop_expr(expr.right)
            return (ds1 or ds2), (df1 or df2), (rs1 or rs2)

        return False, False, False

    def _check_3pt_dagger_dataflow(self, *, kind: str, require_seq_dagger: bool) -> None:
        """Verify flow-sensitive G5-dagger operand provenance snapshotted at each 3pt contraction site.

        - Diagnostic scalar and conjugate self-norms (`prop_seq.data.conj(), prop_seq.data`) are excluded.
        - Overwrites (`prop_fwd_dag.data = prop_b.data`) clear dagger provenance before subsequent traces;
          aliases (`fwd_for_trace = prop_fwd_dag.data`) propagate it accurately.
        """
        consumed_daggered_seq = False
        consumed_daggered_fwd = False
        for ln, uses_dag_seq, uses_dag_fwd, uses_raw_seq in self.contraction_3pt_snapshots:
            if uses_dag_seq:
                consumed_daggered_seq = True
            if uses_dag_fwd:
                consumed_daggered_fwd = True

            if require_seq_dagger:
                if uses_raw_seq and not uses_dag_seq:
                    self.errors.append(
                        f"main.py:{ln} {kind} current contraction passes undaggered sequential propagator "
                        "instead of the G5-daggered sequential propagator."
                    )
            else:
                if not (uses_dag_seq or uses_dag_fwd):
                    self.errors.append(
                        f"main.py:{ln} {kind} current contraction uses neither a G5-daggered sequential "
                        "propagator nor a G5-daggered forward antiquark propagator."
                    )

        seq12_b_vars = {b for _, b in self.seq12_calls}
        if require_seq_dagger and self.ever_daggered_seq_vars and not consumed_daggered_seq:
            self.errors.append(
                f"main.py: {kind} computes G5-daggered sequential propagator {sorted(self.ever_daggered_seq_vars)} "
                "but never uses it in a subsequent current contraction."
            )
        fwd_only = self.ever_daggered_fwd_vars - seq12_b_vars
        if not require_seq_dagger and fwd_only and not (consumed_daggered_fwd or consumed_daggered_seq):
            self.errors.append(
                f"main.py: {kind} computes G5-daggered forward propagator {sorted(fwd_only)} "
                "but never uses it in a subsequent current contraction."
            )

    @staticmethod
    def _savetxt_array_arg(call: ast.Call) -> ast.AST | None:
        if len(call.args) >= 2:
            return call.args[1]
        for kw in call.keywords:
            if kw.arg == "X":
                return kw.value
        return None

    def _is_cupy_alloc_with_global_lt(self, node: ast.AST) -> bool:
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            return False
        if not (isinstance(node.func.value, ast.Name) and node.func.value.id in self.cupy_aliases):
            return False
        if node.func.attr not in ("zeros", "empty", "ones"):
            return False
        if not node.args:
            return False
        for sub in ast.walk(node.args[0]):
            if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
                if sub.value.id in ("latt_size", "lattice_size") and _const_int(sub.slice) == 3:
                    if self.grid_size is None or self.grid_size[3] > 1:
                        return True
        return False

    def _extract_daggered_vars(self, expr: ast.AST) -> set[str]:
        """Return base variable names `v` whose `v.data.conj()` or `v.conj()` appears with G5."""
        has_g5 = False
        conj_vars: set[str] = set()
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr in ("conj", "conjugate"):
                dotted = _dotted_name(sub.func.value)
                if dotted.endswith(".data"):
                    conj_vars.add(dotted[:-5])
                elif dotted:
                    conj_vars.add(dotted)
            if isinstance(sub, ast.Name) and sub.id in ("G5", "g5", "gamma5", "gamma_5"):
                has_g5 = True
            if _gamma_call_index(sub, self.gamma_aliases, self.gamma_func_names) == 15:
                has_g5 = True
        return conj_vars if has_g5 else set()

    def _expr_daggers_var(self, expr: ast.AST, var_name: str) -> bool:
        return var_name in self._extract_daggered_vars(expr)

    def _check_einsum_call(self, node: ast.Call) -> None:
        if not node.args:
            return
        sub_arg = node.args[0]
        subs: str | None = None
        if isinstance(sub_arg, ast.Constant) and isinstance(sub_arg.value, str):
            subs = sub_arg.value
        elif isinstance(sub_arg, ast.Name) and sub_arg.id in self.string_vars:
            subs = self.string_vars[sub_arg.id]
        rhs_for_dag: str | None = None
        if subs is not None and "->" in subs:
            rhs_for_dag = re.sub(r"\s+", "", subs).split("->", 1)[1]
        is_dag_def = bool(self._extract_daggered_vars(node)) and (
            rhs_for_dag is None or len(rhs_for_dag.replace("wtzyx", "").replace("...", "")) >= 2
        )
        self.contract_calls.append((node.lineno, node, subs, is_dag_def))
        if not is_dag_def and not self._is_self_norm_diagnostic(node, subs):
            uses_dag_seq = False
            uses_dag_fwd = False
            uses_raw_seq = False
            for op in node.args[1:]:
                ds, df, rs = self._classify_prop_expr(op)
                uses_dag_seq = uses_dag_seq or ds
                uses_dag_fwd = uses_dag_fwd or df
                uses_raw_seq = uses_raw_seq or rs
            if uses_dag_seq or uses_raw_seq:
                self.contraction_3pt_snapshots.append((node.lineno, uses_dag_seq, uses_dag_fwd, uses_raw_seq))
        if subs is None:
            return

        self.extracted_einsums.append(subs)
        compact = re.sub(r"\s+", "", subs)
        if "->" in compact:
            lhs, rhs = compact.split("->", 1)
        else:
            lhs, rhs = compact, None

        # Handle scalar operands cleanly: `lhs.split(",")` preserves empty-string scalar entries
        groups = lhs.split(",") if lhs != "" else [""]
        has_starred = any(isinstance(a, ast.Starred) for a in node.args[1:])
        n_ops = len(node.args) - 1
        if not has_starred and len(groups) != n_ops:
            self.errors.append(
                f"main.py:{node.lineno} einsum subscript {subs!r} expects {len(groups)} operand(s) but call passes {n_ops}."
            )

        # Validate output-label membership, uniqueness, and at-most-one '...' ellipsis per operand/output
        lhs_labels: set[str] = set()
        for grp in groups:
            if grp.count("...") > 1:
                self.errors.append(f"main.py:{node.lineno} repeated ellipsis in einsum input {subs!r}.")
                return
            stripped_grp = grp.replace("...", "")
            if "." in stripped_grp:
                self.errors.append(f"main.py:{node.lineno} malformed ellipsis in einsum input {subs!r}.")
                return
            for ch in stripped_grp:
                lhs_labels.add(ch)

        if rhs is not None:
            if rhs.count("...") > 1:
                self.errors.append(f"main.py:{node.lineno} repeated ellipsis in einsum output {subs!r}.")
                return
            rhs_clean = rhs.replace("...", "")
            if "." in rhs_clean:
                self.errors.append(f"main.py:{node.lineno} malformed ellipsis in einsum output {subs!r}.")
                return
            seen_out: set[str] = set()
            for ch in rhs_clean:
                if ch not in lhs_labels:
                    self.errors.append(
                        f"main.py:{node.lineno} invalid einsum {subs!r}: output label {ch!r} does not appear in any input operand."
                    )
                if ch in seen_out:
                    self.errors.append(
                        f"main.py:{node.lineno} invalid einsum {subs!r}: duplicate output label {ch!r}."
                    )
                seen_out.add(ch)

    def _collect_ast_exprs_for_output(self, expr: ast.AST, depth: int = 0) -> list[ast.AST]:
        """Follow variable assignments and list appends feeding np.savetxt (AST-only, ignores comments!)."""
        collected: list[ast.AST] = [expr]
        if depth >= 4:
            return collected
        if isinstance(expr, ast.Name):
            if expr.id in self.var_exprs:
                collected.extend(self._collect_ast_exprs_for_output(self.var_exprs[expr.id], depth + 1))
            for app_expr in self.list_appends.get(expr.id, []):
                collected.extend(self._collect_ast_exprs_for_output(app_expr, depth + 1))
            for _, sub_expr in self.subscript_assign_exprs.get(expr.id, []):
                collected.extend(self._collect_ast_exprs_for_output(sub_expr, depth + 1))
        elif isinstance(expr, ast.Call):
            for a in expr.args:
                collected.extend(self._collect_ast_exprs_for_output(a, depth + 1))
        elif isinstance(expr, (ast.Tuple, ast.List)):
            for e in expr.elts:
                collected.extend(self._collect_ast_exprs_for_output(e, depth + 1))
        return collected

    def _infer_output_col_count(self, expr: ast.AST, depth: int = 0) -> int | None:
        if depth >= 4:
            return None
        if isinstance(expr, ast.Name):
            if expr.id in self.var_exprs:
                c = self._infer_output_col_count(self.var_exprs[expr.id], depth + 1)
                if c is not None:
                    return c
            appends = self.list_appends.get(expr.id, [])
            for a in appends:
                c = self._infer_output_col_count(a, depth + 1)
                if c is not None:
                    return c
            return None
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
            if expr.func.attr == "column_stack" and expr.args and isinstance(expr.args[0], (ast.Tuple, ast.List)):
                return len(expr.args[0].elts)
            if expr.func.attr in ("vstack", "asarray", "array") and expr.args:
                return self._infer_output_col_count(expr.args[0], depth + 1)
        if isinstance(expr, (ast.List, ast.Tuple)) and expr.elts:
            # e.g. rows.append([zsep, t, ct[t].real, ct[t].imag])
            if all(not isinstance(e, (ast.List, ast.Tuple)) for e in expr.elts):
                return len(expr.elts)
        return None

    def _check_correlator_output_schema(self) -> None:
        """AST-tracked verification that each np.savetxt writes BOTH Re & Im and required index columns."""
        min_cols = 4 if self.task_type == "2pt_nonlocal" else 3
        expected_desc = "z t Re Im (4 cols)" if min_cols == 4 else "t Re Im (3 cols)"

        for ln, call in self.savetxt_calls:
            fmt_cols: int | None = None
            for kw in call.keywords:
                if kw.arg == "fmt" and isinstance(kw.value, (ast.List, ast.Tuple)):
                    fmt_cols = len(kw.value.elts)
            if fmt_cols is not None and fmt_cols < min_cols:
                self.errors.append(
                    f"main.py:{ln} np.savetxt fmt has only {fmt_cols} column(s); "
                    f"correlator output requires {expected_desc} including index + Re + Im columns."
                )

            arr_arg = self._savetxt_array_arg(call)
            if arr_arg is None:
                continue
            # Trace actual AST expressions feeding `arr_arg` (comments cannot spoof `.imag`!)
            related_nodes = self._collect_ast_exprs_for_output(arr_arg)
            has_real_attr = False
            has_imag_attr = False
            for rnode in related_nodes:
                for sub in ast.walk(rnode):
                    if isinstance(sub, ast.Attribute):
                        if sub.attr == "real":
                            has_real_attr = True
                        elif sub.attr == "imag":
                            has_imag_attr = True
                    elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        if sub.func.attr == "real":
                            has_real_attr = True
                        elif sub.func.attr == "imag":
                            has_imag_attr = True

            if has_real_attr and not has_imag_attr:
                self.errors.append(
                    f"main.py:{ln} np.savetxt output writes `.real` without `.imag`; "
                    f"correlator output requires BOTH Re and Im columns ({expected_desc})."
                )

            inferred_cols = self._infer_output_col_count(arr_arg)
            if inferred_cols is not None and inferred_cols < min_cols:
                self.errors.append(
                    f"main.py:{ln} np.savetxt output array has only {inferred_cols} column(s); "
                    f"expected at least {min_cols} ({expected_desc})."
                )
