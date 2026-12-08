"""Command-line interface for `python3 -m lqcd_tools` and `lqcd-tools`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .baryon_2pt import generate_baryon_2pt
from .baryon_3pt import generate_baryon_3pt
from .lime_probe import probe_gauge_header
from .meson_2pt import generate_meson_2pt
from .meson_3pt import generate_meson_3pt
from .multi_hadron import generate_multi_hadron_2pt
from .presets import get_ensemble_preset
from .slurm import render_slurm_script
from .static_check import verify_lqcd_script


def _emit(payload: dict[str, Any]) -> int:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return 0 if payload.get("ok", True) else 1


def _cmd_verify(args: argparse.Namespace) -> int:
    test_sh = Path(args.test_sh).read_text(encoding="utf-8") if args.test_sh else None
    full_sh = Path(args.full_sh).read_text(encoding="utf-8") if args.full_sh else None
    result = verify_lqcd_script(
        main_program_path=args.main_py,
        test_submit_script=test_sh,
        full_submit_script=full_sh,
        task_type=args.task_type,
        ensemble_preset=args.preset,
        expected_einsum_substrings=args.expect_einsum or None,
        workspace_root=args.workspace_root,
    )
    return _emit(result)


def _cmd_preset(args: argparse.Namespace) -> int:
    return _emit(
        get_ensemble_preset(
            args.preset,
            presets_path=args.presets_path,
            cluster_config_path=args.cluster_config,
            workspace_root=args.workspace_root,
        )
    )


def _cmd_slurm(args: argparse.Namespace) -> int:
    grid: list[int] | None = None
    if args.process_grid:
        try:
            grid = [int(x) for x in args.process_grid.split(",")]
        except ValueError:
            return _emit({"ok": False, "error": f"Invalid --process-grid {args.process_grid!r}; expected 4 comma-separated ints."})
    res = render_slurm_script(
        program=args.program,
        args=args.script_args or None,
        job_name=args.job_name,
        time_limit=args.time_limit,
        preset=args.preset,
        mode=args.mode,
        array=args.array,
        output_dir=args.output_dir,
        cluster_config_path=args.cluster_config,
        presets_path=args.presets_path,
        process_grid=grid,
        workspace_root=args.workspace_root,
    )
    return _emit(res)


def _cmd_probe_gauge(args: argparse.Namespace) -> int:
    return _emit(probe_gauge_header(args.path, workspace_root=args.workspace_root))


def _cmd_meson_2pt(args: argparse.Namespace) -> int:
    try:
        res = generate_meson_2pt(
            antiquark=args.antiquark,
            quark=args.quark,
            gamma_snk=args.gamma_snk,
            gamma_src=args.gamma_src,
            nonlocal_shift=args.nonlocal_shift,
            connected_only=not args.include_disconnected,
        )
    except ValueError as exc:
        res = {"ok": False, "error": str(exc)}
    return _emit(res)


def _cmd_baryon_2pt(args: argparse.Namespace) -> int:
    try:
        res = generate_baryon_2pt(
            quark_a=args.quark_a,
            quark_b=args.quark_b,
            quark_c=args.quark_c,
            diquark_gamma=args.diquark_gamma,
            diquark_gamma_src=args.diquark_gamma_src,
            c_gamma=args.c_gamma,
            c_gamma_src=args.c_gamma_src,
            projector=args.projector,
        )
    except ValueError as exc:
        res = {"ok": False, "error": str(exc)}
    return _emit(res)


def _cmd_meson_3pt(args: argparse.Namespace) -> int:
    try:
        res = generate_meson_3pt(
            src_antiquark=args.src_antiquark,
            src_quark=args.src_quark,
            snk_antiquark=args.snk_antiquark,
            snk_quark=args.snk_quark,
            current_antiquark=args.current_antiquark,
            current_quark=args.current_quark,
            gamma_snk=args.gamma_snk,
            gamma_src=args.gamma_src,
            gamma_cur=args.gamma_cur,
            tseq=args.tseq,
            connected_only=not args.include_disconnected,
        )
    except ValueError as exc:
        res = {"ok": False, "error": str(exc)}
    return _emit(res)


def _cmd_baryon_3pt(args: argparse.Namespace) -> int:
    try:
        res = generate_baryon_3pt(
            src_a=args.src_a,
            src_b=args.src_b,
            src_c=args.src_c,
            snk_a=args.snk_a,
            snk_b=args.snk_b,
            snk_c=args.snk_c,
            current_antiquark=args.current_antiquark,
            current_quark=args.current_quark,
            gamma_cur=args.gamma_cur,
            projector=args.projector,
            diquark_gamma_snk=args.diquark_gamma_snk,
            diquark_gamma_src=args.diquark_gamma_src,
            c_gamma_snk=args.c_gamma_snk,
            c_gamma_src=args.c_gamma_src,
            tseq=args.tseq,
            connected_only=not args.include_disconnected,
        )
    except ValueError as exc:
        res = {"ok": False, "error": str(exc)}
    return _emit(res)


def _cmd_multi_hadron(args: argparse.Namespace) -> int:
    try:
        specs = json.loads(args.specs_json)
        source_specs = json.loads(args.source_specs_json) if args.source_specs_json else None
        res = generate_multi_hadron_2pt(
            specs=specs,
            out_name=args.out_name,
            source_specs=source_specs,
            conj_source=not args.no_conj_source,
            connected_only=args.connected_only,
        )
    except Exception as exc:
        res = {"ok": False, "error": str(exc)}
    return _emit(res)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lqcd-tools", description="LQCD Master deterministic tooling CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ver = sub.add_parser("verify", help="Verify PyQUDA script and optional Slurm scripts")
    p_ver.add_argument("main_py", nargs="?", help="Path to main.py")
    p_ver.add_argument("--test-sh", help="Path to submit_test.sh")
    p_ver.add_argument("--full-sh", help="Path to submit_full.sh")
    p_ver.add_argument("--task-type", help="Task category (2pt_local, 2pt_nonlocal, wilson_loop, 3pt_meson, 3pt_baryon, multi_hadron_2pt, analysis)")
    p_ver.add_argument("--preset", help="Ensemble preset name (e.g. C24P29)")
    p_ver.add_argument("--expect-einsum", action="append", help="Expected einsum subscript string")
    p_ver.add_argument("--workspace-root", default=None, help="Workspace root for relative paths")
    p_ver.set_defaults(func=_cmd_verify)

    p_pre = sub.add_parser("preset", help="Inspect ensemble preset parameters")
    p_pre.add_argument("preset", nargs="?", default=None)
    p_pre.add_argument("--presets-path", default=None)
    p_pre.add_argument("--cluster-config", default=None)
    p_pre.add_argument("--workspace-root", default=None)
    p_pre.set_defaults(func=_cmd_preset)

    p_sl = sub.add_parser("slurm", help="Render reconciled Slurm submission script")
    p_sl.add_argument("--program", default="main.py")
    p_sl.add_argument("--job-name", default="lqcd_job")
    p_sl.add_argument("--time-limit", default=None)
    p_sl.add_argument("--preset", default=None)
    p_sl.add_argument("--mode", choices=("test", "full"), default="test")
    p_sl.add_argument("--array", default=None)
    p_sl.add_argument("--output-dir", default=".")
    p_sl.add_argument("--cluster-config", default=None)
    p_sl.add_argument("--presets-path", default=None)
    p_sl.add_argument("--process-grid", default=None, help="Comma-separated 4-element MPI grid (e.g. 1,1,1,4)")
    p_sl.add_argument("--workspace-root", default=None)
    p_sl.add_argument("--arg", dest="script_args", action="append")
    p_sl.set_defaults(func=_cmd_slurm)

    p_pr = sub.add_parser("probe-gauge", help="Probe a LIME gauge configuration header")
    p_pr.add_argument("path")
    p_pr.add_argument("--workspace-root", default=None)
    p_pr.set_defaults(func=_cmd_probe_gauge)

    p_m2 = sub.add_parser("meson-2pt", help="Generate meson 2pt contraction")
    p_m2.add_argument("--antiquark", required=True)
    p_m2.add_argument("--quark", required=True)
    p_m2.add_argument("--gamma-snk", default="gamma5")
    p_m2.add_argument("--gamma-src", default="gamma5")
    p_m2.add_argument("--nonlocal", dest="nonlocal_shift", action="store_true")
    p_m2.add_argument(
        "--include-disconnected",
        action="store_true",
        help="Require full observable including disconnected loops (returns an error when disconnected loops exist).",
    )
    p_m2.set_defaults(func=_cmd_meson_2pt)

    p_b2 = sub.add_parser("baryon-2pt", help="Generate baryon 2pt contraction")
    p_b2.add_argument("--quark-a", required=True)
    p_b2.add_argument("--quark-b", required=True)
    p_b2.add_argument("--quark-c", required=True)
    p_b2.add_argument("--diquark-gamma", default="Cg5")
    p_b2.add_argument("--diquark-gamma-src", default=None)
    p_b2.add_argument("--c-gamma", default="I4")
    p_b2.add_argument("--c-gamma-src", default=None)
    p_b2.add_argument("--projector", default="P_plus")
    p_b2.set_defaults(func=_cmd_baryon_2pt)

    p_m3 = sub.add_parser("meson-3pt", help="Generate meson 3pt sequential-source code")
    p_m3.add_argument("--src-antiquark", required=True)
    p_m3.add_argument("--src-quark", required=True)
    p_m3.add_argument("--snk-antiquark", required=True)
    p_m3.add_argument("--snk-quark", required=True)
    p_m3.add_argument("--current-antiquark", required=True)
    p_m3.add_argument("--current-quark", required=True)
    p_m3.add_argument("--gamma-snk", default="gamma5")
    p_m3.add_argument("--gamma-src", default="gamma5")
    p_m3.add_argument("--gamma-cur", default="gamma1")
    p_m3.add_argument("--tseq", default="8", help="Absolute global sink timeslice (int or identifier)")
    p_m3.add_argument(
        "--include-disconnected",
        action="store_true",
        help="Require full observable including disconnected loops (returns an error when disconnected loops exist).",
    )
    p_m3.set_defaults(func=_cmd_meson_3pt)

    p_b3 = sub.add_parser("baryon-3pt", help="Generate baryon 3pt sequential-source code")
    p_b3.add_argument("--src-a", required=True)
    p_b3.add_argument("--src-b", required=True)
    p_b3.add_argument("--src-c", required=True)
    p_b3.add_argument("--snk-a", required=True)
    p_b3.add_argument("--snk-b", required=True)
    p_b3.add_argument("--snk-c", required=True)
    p_b3.add_argument("--current-antiquark", required=True)
    p_b3.add_argument("--current-quark", required=True)
    p_b3.add_argument("--gamma-cur", default="gamma1")
    p_b3.add_argument("--projector", default="P_plus")
    p_b3.add_argument("--diquark-gamma-snk", default="Cg5")
    p_b3.add_argument("--diquark-gamma-src", default="Cg5")
    p_b3.add_argument("--c-gamma-snk", default="I4")
    p_b3.add_argument("--c-gamma-src", default="I4")
    p_b3.add_argument("--tseq", default="8", help="Absolute global sink timeslice (int or identifier)")
    p_b3.add_argument(
        "--include-disconnected",
        action="store_true",
        help="Require full observable including disconnected loops (returns an error when disconnected loops exist).",
    )
    p_b3.set_defaults(func=_cmd_baryon_3pt)

    p_mh = sub.add_parser("multi-hadron-2pt", help="Generate multi-hadron 2pt code")
    p_mh.add_argument("--specs-json", required=True)
    p_mh.add_argument("--source-specs-json", default=None)
    p_mh.add_argument("--out-name", default="multi_hadron")
    p_mh.add_argument("--no-conj-source", action="store_true")
    p_mh.add_argument("--connected-only", action="store_true")
    p_mh.set_defaults(func=_cmd_multi_hadron)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
