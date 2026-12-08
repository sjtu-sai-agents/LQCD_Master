"""Deterministic Slurm script renderer with strict MPI / grid / GPU reconciliation.

Guarantees:
  - `process_grid` has 4 positive integers evenly dividing the ensemble's lattice dimensions.
  - `nodes * ntasks_per_node == #SBATCH -n == mpirun/srun -n == prod(process_grid) == mpi_num`.
  - `ntasks_per_node <= min(configured_ntasks_per_node, configured_gres_count)`.
  - Zero shell/directive injection: rejects CR/LF in all Slurm directives & runtime commands,
    and quotes `program` and literal `args` via `shlex.quote(...)` while keeping intentional
    `${SLURM_ARRAY_TASK_ID}` expansion clean.
"""

from __future__ import annotations

import math
import shlex
from pathlib import Path
from typing import Any

from .presets import get_ensemble_preset, load_cluster_config

_SLURM_ARRAY_VAR = "${SLURM_ARRAY_TASK_ID}"


def _require_single_line(value: Any, *, field_name: str, default: str = "") -> str:
    """Validate that a raw field contains NO CR/LF/NUL BEFORE stripping whitespace."""
    if value is None:
        return default
    raw = str(value)
    if any(ch in raw for ch in ("\r", "\n", "\x00")):
        raise ValueError(
            f"Slurm field {field_name!r} must not contain CR/LF or NUL characters: {raw!r}"
        )
    stripped = raw.strip()
    return stripped if stripped else default


def _quote_sbatch_value(val: str) -> str:
    """Shell-quote an #SBATCH option value when it contains spaces or shell metacharacters."""
    return shlex.quote(val)


def _require_strict_bool(value: Any, *, field_name: str, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    raise ValueError(
        f"Cluster config field {field_name!r} must be a boolean (true/false), got {value!r} ({type(value).__name__})."
    )


def _require_positive_int(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Slurm config field {field_name!r} must be a positive integer, got {value!r}.")
    return value


def _parse_gres(gres_raw: str) -> tuple[str, int] | None:
    """Parse Slurm --gres spec like 'dcu:4' or 'gpu:a100:4' -> (prefix, count)."""
    text = _require_single_line(gres_raw, field_name="gres", default="")
    if not text:
        return None
    if ":" not in text:
        return text, 1
    prefix, count_str = text.rsplit(":", 1)
    if not prefix or not count_str.isdigit() or int(count_str) <= 0:
        raise ValueError(f"Invalid Slurm gres specification {gres_raw!r}; expected e.g. 'dcu:4' or 'gpu:a100:4'.")
    return prefix, int(count_str)


def _quote_shell_arg(arg: str) -> str:
    """Quote a literal CLI argument safely, preserving intentional ${SLURM_ARRAY_TASK_ID} or leading ~/."""
    if any(ch in arg for ch in ("\r", "\n", "\x00")):
        raise ValueError(f"Slurm field 'args' must not contain CR/LF or NUL characters: {arg!r}")
    if arg == _SLURM_ARRAY_VAR:
        return '"${SLURM_ARRAY_TASK_ID}"'
    if arg == "~" or arg.startswith("~/"):
        # Preserve tilde expansion for standard ~/.cache resource_path while ALWAYS
        # shell-quoting any tail that contains spaces, backslashes, or shell metacharacters!
        tail = arg[2:]
        if not tail:
            return "$HOME"
        quoted_tail = shlex.quote(tail)
        return f"~/{tail}" if quoted_tail == tail else f'"$HOME/"{quoted_tail}'
    return shlex.quote(arg)


def reconcile_slurm_mpi(
    mpi_num: int,
    slurm_cfg: dict[str, Any],
) -> tuple[int, int, str | None, int | None, list[str]]:
    """Reconcile (nodes, ntasks_per_node, gres, ntasks_per_socket) to match mpi_num & GPU capacity."""
    if isinstance(mpi_num, bool) or not isinstance(mpi_num, int) or mpi_num <= 0:
        raise ValueError(f"mpi_num must be a positive integer, got {mpi_num!r}")

    warnings: list[str] = []
    cfg_nodes = _require_positive_int(slurm_cfg.get("nodes", 1), field_name="slurm.nodes")
    cfg_tpn = _require_positive_int(slurm_cfg.get("ntasks_per_node", 4), field_name="slurm.ntasks_per_node")
    gres_parsed = _parse_gres(str(slurm_cfg.get("gres", ""))) if slurm_cfg.get("gres") is not None else ("dcu", cfg_tpn)

    # Effective per-node task capacity MUST NOT exceed configured accelerator (GPU/DCU) count!
    if gres_parsed is not None:
        gres_prefix, cfg_gres_cnt = gres_parsed
        max_per_node = min(cfg_tpn, cfg_gres_cnt)
        if cfg_gres_cnt < cfg_tpn:
            warnings.append(
                f"Capped per-node tasks from ntasks_per_node={cfg_tpn} to {max_per_node} "
                f"to respect configured gres capacity ({gres_prefix}:{cfg_gres_cnt})."
            )
    else:
        gres_prefix, cfg_gres_cnt = "", 0
        max_per_node = cfg_tpn

    if cfg_nodes * cfg_tpn == mpi_num and cfg_tpn <= max_per_node:
        nodes = cfg_nodes
        ntasks_per_node = cfg_tpn
    elif mpi_num <= max_per_node:
        nodes = 1
        ntasks_per_node = mpi_num
        warnings.append(
            f"Reconciled Slurm allocation from nodes={cfg_nodes}, ntasks_per_node={cfg_tpn} "
            f"to nodes={nodes}, ntasks_per_node={ntasks_per_node} to match mpi_num={mpi_num}."
        )
    elif mpi_num % max_per_node == 0:
        nodes = mpi_num // max_per_node
        ntasks_per_node = max_per_node
        warnings.append(
            f"Reconciled Slurm allocation from nodes={cfg_nodes}, ntasks_per_node={cfg_tpn} "
            f"to nodes={nodes}, ntasks_per_node={ntasks_per_node} to match mpi_num={mpi_num}."
        )
    else:
        divisor = 1
        for d in range(max_per_node, 0, -1):
            if mpi_num % d == 0:
                divisor = d
                break
        ntasks_per_node = divisor
        nodes = mpi_num // divisor
        warnings.append(
            f"Reconciled Slurm allocation to nodes={nodes}, ntasks_per_node={ntasks_per_node} "
            f"(exact factorization of mpi_num={mpi_num}, max_per_node={max_per_node})."
        )

    gres: str | None = f"{gres_prefix}:{ntasks_per_node}" if gres_parsed is not None else None

    raw_tps = slurm_cfg.get("ntasks_per_socket")
    ntasks_per_socket: int | None = None
    if raw_tps is not None and str(raw_tps).strip() != "":
        tps = _require_positive_int(raw_tps, field_name="slurm.ntasks_per_socket")
        ntasks_per_socket = min(tps, ntasks_per_node)

    assert nodes * ntasks_per_node == mpi_num
    return nodes, ntasks_per_node, gres, ntasks_per_socket, warnings


def render_slurm_script(
    program: str = "main.py",
    args: list[str] | str | None = None,
    job_name: str = "lqcd_job",
    time_limit: str | None = None,
    preset: str | None = None,
    mode: str = "test",
    array: str | None = None,
    output_dir: str = ".",
    cluster_config_path: str | None = None,
    presets_path: str | None = None,
    process_grid: list[int] | None = None,
    workspace_root: str | None = None,
) -> dict[str, Any]:
    """Render a reconciled Slurm submission script (`submit_test.sh` or `submit_full.sh`).

    `output_dir` specifies the working and log directory for the job:
      - When `output_dir != "."`, Slurm requires the directory to exist BEFORE `sbatch`
        is invoked so `--output` and `--error` log files can be opened; `preflight_commands`
        returns `["mkdir -p <output_dir>"]` for submission-time setup.
      - The script captures `SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"` before `cd <output_dir>`,
        and resolves relative `program` paths against `${SUBMIT_DIR}/` so the job writes
        runtime outputs in `output_dir` while reliably locating `program` in the submission
        directory.
    """
    mode_norm = str(mode or "test").strip().lower()
    if mode_norm not in ("test", "full"):
        return {
            "ok": False,
            "error": f"Invalid mode {mode!r}; expected 'test' or 'full'.",
        }

    try:
        cluster_cfg, cluster_src = load_cluster_config(
            cluster_config_path, workspace_root=workspace_root
        )
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    script_cfg = dict(cluster_cfg.get("script") or {})
    slurm_cfg = dict(cluster_cfg.get("slurm") or {})
    runtime_cfg = dict(cluster_cfg.get("runtime") or {})
    ens_cfg = dict(cluster_cfg.get("ensemble") or {})

    preset_name = str(preset or ens_cfg.get("preset") or "C24P29").strip()
    preset_info = get_ensemble_preset(
        preset_name,
        presets_path=presets_path,
        cluster_config_path=cluster_config_path,
        workspace_root=workspace_root,
    )
    if not preset_info.get("ok"):
        return preset_info

    dims = preset_info["dimensions"]
    if process_grid is not None:
        if (
            not isinstance(process_grid, list)
            or len(process_grid) != 4
            or any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in process_grid)
        ):
            return {
                "ok": False,
                "error": f"process_grid must be a 4-element positive integer list, got {process_grid!r}",
            }
        grid = list(process_grid)
        for axis_name, l_dim, g_dim in zip(("Lx", "Ly", "Lz", "Lt"), dims, grid):
            if l_dim % g_dim != 0:
                return {
                    "ok": False,
                    "error": (
                        f"process_grid={grid} does not evenly divide {preset_info['preset']} "
                        f"dimensions={dims} along {axis_name} ({l_dim} % {g_dim} != 0)."
                    ),
                }
        local_lx = dims[0] // grid[0]
        if local_lx % 2 != 0:
            return {
                "ok": False,
                "error": (
                    f"process_grid={grid} gives odd local Lx={local_lx} ({dims[0]} // {grid[0]}) "
                    f"for {preset_info['preset']} dimensions={dims}; PyQUDA even/odd checkerboard "
                    "layout requires even local Lx."
                ),
            }
    else:
        grid = [int(x) for x in preset_info["process_grid"]]

    mpi_num = math.prod(grid)
    try:
        nodes, ntasks_per_node, gres, ntasks_per_socket, warnings = reconcile_slurm_mpi(
            mpi_num, slurm_cfg
        )
        shell = _require_single_line(
            script_cfg.get("shell"), field_name="script.shell", default="/bin/bash"
        )
        partition = _require_single_line(
            slurm_cfg.get("partition"), field_name="slurm.partition", default="kshdexclu16"
        )
        exclude = _require_single_line(
            slurm_cfg.get("exclude"), field_name="slurm.exclude", default=""
        )
        exclusive = _require_strict_bool(
            slurm_cfg.get("exclusive"), field_name="slurm.exclusive", default=False
        )
        module_purge = _require_strict_bool(
            runtime_cfg.get("module_purge"), field_name="runtime.module_purge", default=True
        )
        clean_job_name = _require_single_line(
            job_name, field_name="job_name", default="lqcd_job"
        )
        default_time = "00:30:00" if mode_norm == "test" else "04:00:00"
        resolved_time = _require_single_line(
            time_limit, field_name="time_limit", default=default_time
        )

        out_dir_str = _require_single_line(
            output_dir, field_name="output_dir", default="."
        )
        prog = _require_single_line(
            program, field_name="program", default="main.py"
        )

        if mode_norm == "full":
            raw_array = array if array is not None else slurm_cfg.get("array", "10000-10850:50")
            resolved_array = _require_single_line(raw_array, field_name="array", default="")
        else:
            resolved_array = _require_single_line(array, field_name="array", default="")

        modules = []
        for mod in runtime_cfg.get("modules") or []:
            mod_s = _require_single_line(mod, field_name="runtime.modules", default="")
            if mod_s:
                modules.append(mod_s)
        exports: list[tuple[str, str]] = []
        for k, v in (runtime_cfg.get("exports") or {}).items():
            ks = _require_single_line(k, field_name="runtime.exports.key", default="")
            vs = _require_single_line(v, field_name="runtime.exports.value", default="")
            if not ks.isidentifier():
                raise ValueError(f"Invalid shell export variable name: {ks!r}")
            exports.append((ks, vs))

        activate = _require_single_line(
            runtime_cfg.get("activate"), field_name="runtime.activate", default=""
        )
        source_cmds = []
        for cmd in runtime_cfg.get("source") or []:
            cmd_s = _require_single_line(cmd, field_name="runtime.source", default="")
            if cmd_s:
                source_cmds.append(cmd_s)
        resource_path = _require_single_line(
            runtime_cfg.get("resource_path"),
            field_name="runtime.resource_path",
            default="~/.cache",
        )
        launch_mpi = _require_single_line(
            runtime_cfg.get("launch_mpi"),
            field_name="runtime.launch_mpi",
            default="mpirun",
        )
        launch_python = _require_single_line(
            runtime_cfg.get("launch_python"),
            field_name="runtime.launch_python",
            default="python3",
        )
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    stem = "test" if mode_norm == "test" else "full"
    out_dir_path = Path(out_dir_str)
    if mode_norm == "full":
        stdout_path = str(out_dir_path / f"{stem}_%A_%a.out")
        stderr_path = str(out_dir_path / f"{stem}_%A_%a.err")
    else:
        stdout_path = str(out_dir_path / f"{stem}_%j.out")
        stderr_path = str(out_dir_path / f"{stem}_%j.err")

    preflight_commands: list[str] = []
    prog_is_abs = Path(prog).is_absolute()
    if out_dir_str != ".":
        preflight_commands.append(f"mkdir -p {shlex.quote(out_dir_str)}")
        warnings.append(
            f"Slurm opens --output/--error logs before the job script runs: execute "
            f"`mkdir -p {shlex.quote(out_dir_str)}` prior to `sbatch`. The job runs inside "
            f"{out_dir_str!r} while resolving relative `program` ({prog!r}) from $SLURM_SUBMIT_DIR."
        )

    lines: list[str] = [
        f"#!{shell}",
        f"#SBATCH -J {_quote_sbatch_value(clean_job_name)}",
        f"#SBATCH -p {_quote_sbatch_value(partition)}",
        f"#SBATCH --output={_quote_sbatch_value(stdout_path)}",
        f"#SBATCH --error={_quote_sbatch_value(stderr_path)}",
    ]
    if resolved_array:
        lines.append(f"#SBATCH --array={_quote_sbatch_value(resolved_array)}")
    lines.extend(
        [
            f"#SBATCH --nodes={nodes}",
            f"#SBATCH -n {mpi_num}",
        ]
    )
    if gres:
        lines.append(f"#SBATCH --gres={_quote_sbatch_value(gres)}")
    if exclude:
        lines.append(f"#SBATCH --exclude={_quote_sbatch_value(exclude)}")
    lines.append(f"#SBATCH --time={_quote_sbatch_value(resolved_time)}")
    lines.append(f"#SBATCH --ntasks-per-node={ntasks_per_node}")
    if ntasks_per_socket is not None:
        lines.append(f"#SBATCH --ntasks-per-socket={ntasks_per_socket}")
    if exclusive:
        lines.append("#SBATCH --exclusive")

    lines.extend(["", "set -euo pipefail", ""])

    if module_purge:
        lines.append("module purge")

    for mod_s in modules:
        lines.append(f"module load {shlex.quote(mod_s)}")

    for key, val in exports:
        lines.append(f"export {key}={shlex.quote(val)}")

    if activate:
        lines.append(activate)

    for cmd_s in source_cmds:
        lines.append(cmd_s)

    if out_dir_str != ".":
        if not prog_is_abs:
            lines.append('SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"')
        lines.append(f"cd {shlex.quote(out_dir_str)}")

    default_cfg = str(preset_info.get("default_cfg_num", "10000"))

    try:
        if args is None:
            if mode_norm == "full" and resolved_array:
                raw_arg_list = [resource_path, _SLURM_ARRAY_VAR]
            else:
                raw_arg_list = [resource_path, default_cfg]
        elif isinstance(args, list):
            raw_arg_list = [str(a) for a in args]
        else:
            s_arg = _require_single_line(args, field_name="args", default="")
            raw_arg_list = [s_arg] if s_arg else []

        quoted_args = [_quote_shell_arg(a) for a in raw_arg_list]
        if out_dir_str != "." and not prog_is_abs:
            quoted_prog = f'"${{SUBMIT_DIR}}/"{shlex.quote(prog)}'
        else:
            quoted_prog = shlex.quote(prog)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    cmd_parts = [launch_mpi, "-n", str(mpi_num), launch_python, quoted_prog] + quoted_args
    launch_cmd = " ".join(cmd_parts)

    lines.extend(["", launch_cmd, ""])
    script_text = "\n".join(lines)

    return {
        "ok": True,
        "mode": mode_norm,
        "preset": preset_info["preset"],
        "process_grid": grid,
        "mpi_num": mpi_num,
        "nodes": nodes,
        "ntasks_per_node": ntasks_per_node,
        "gres": gres,
        "ntasks_per_socket": ntasks_per_socket,
        "array": resolved_array or None,
        "output_dir": out_dir_str,
        "preflight_commands": preflight_commands,
        "launch_command": launch_cmd,
        "cluster_config_source": str(cluster_src),
        "warnings": warnings,
        "script": script_text,
    }
