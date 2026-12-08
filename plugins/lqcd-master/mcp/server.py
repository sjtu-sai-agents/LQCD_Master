#!/usr/bin/env python3
"""Pure-stdlib JSON-RPC 2.0 stdio MCP server for LQCD Master (`lqcd_tools`).

Designed for OpenAI Codex CLI 0.174.0+ plugins:
  - Zero third-party runtime dependencies (runs on bare stdlib Python 3.9–3.14+).
  - Resolves `lqcd_tools` and bundled `lqcd_tools/data/` via `Path(__file__).resolve()`
    and `importlib.resources` (works in-repo, inside wheels, and in Codex plugin cache).
  - Annotates every tool with `readOnlyHint: true, destructiveHint: false,
    idempotentHint: true, openWorldHint: false` so Codex auto-executes all 9 tools
    under `approval_policy = "never"`.
  - Strict JSON-RPC 2.0 envelope validation, explicit MCP protocol version negotiation,
    distinct EOF sentinel (survives JSON `null` / malformed lines), per-request
    serialization exception boundary, strict JSON Schema validation before dispatch,
    and safe relative-path rejection unless `workspace_root` is provided.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

_PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from lqcd_tools.baryon_2pt import generate_baryon_2pt
from lqcd_tools.baryon_3pt import generate_baryon_3pt
from lqcd_tools.lime_probe import probe_gauge_header
from lqcd_tools.meson_2pt import generate_meson_2pt
from lqcd_tools.meson_3pt import generate_meson_3pt
from lqcd_tools.multi_hadron import generate_multi_hadron_2pt
from lqcd_tools.presets import get_ensemble_preset
from lqcd_tools.slurm import render_slurm_script
from lqcd_tools.static_check import verify_lqcd_script

SERVER_INFO = {
    "name": "lqcd_tools",
    "version": "1.0.0",
}

SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = (
    "2025-11-25",
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

READ_ONLY_ANNOTATIONS = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}

_EOF = object()

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "generate_meson_2pt",
        "description": (
            "Generate validated PyQUDA einsum contraction code for a local or nonlocal meson 2pt "
            "correlation function using exact DeGrand-Rossi gamma algebra: "
            "-Tr[S_a^dag (G5 @ G_snk) S_q (G_src^D @ G5)] = +Tr[S_a^dag (G5 @ G_snk) S_q (-G_src^D @ G5)] "
            "(evaluates to +Tr[S_a^dag S_q] for pseudoscalar gamma5, which is a non-negative squared norm "
            "+Tr[S^dag S] >= 0 for identical local contraction operands S_a == S_q). "
            "Supports single gammas, composite gammas (gtg5, g1g5..g4g5, gamma_x@gamma_5), and spatial "
            "vector polarization averaging ('vector' -> [gamma(1), gamma(2), gamma(4)], NEVER gamma(3)). "
            "Computes connected diagrams only by default; returns an error if connected_only=false requires "
            "unsupported disconnected loops. Raises an error on unknown gamma names."
        ),
        "annotations": dict(READ_ONLY_ANNOTATIONS),
        "inputSchema": {
            "type": "object",
            "properties": {
                "antiquark": {
                    "type": "string",
                    "description": "Barred antiquark flavor in bar(antiquark) Gamma quark (e.g. 'u', 'd', 's', 'c', 'b').",
                },
                "quark": {
                    "type": "string",
                    "description": "Unbarred quark flavor in bar(antiquark) Gamma quark (e.g. 'u', 'd', 's', 'c', 'b').",
                },
                "gamma_snk": {
                    "anyOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    ],
                    "description": "Sink Dirac matrix (default 'gamma5'), e.g. 'gamma5', 'g1', 'gtg5', 'gamma_x@gamma_5', 'vector' for spatial [Gx,Gy,Gz] average, or a non-empty list of gamma names.",
                    "default": "gamma5",
                },
                "gamma_src": {
                    "anyOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    ],
                    "description": "Source Dirac matrix (default 'gamma5'), e.g. 'gamma5', 'g1', 'gtg5', 'vector', or a non-empty list of gamma names.",
                    "default": "gamma5",
                },
                "nonlocal": {
                    "type": "boolean",
                    "description": "If true, emit nonlocal contraction using shifted quark propagator `prop_<q>_shift` (never shift antiquark).",
                    "default": False,
                },
                "connected_only": {
                    "type": "boolean",
                    "description": "If true (default), omit disconnected quark-loop diagrams for flavor-diagonal mesons (eta_s, eta_c, J/psi).",
                    "default": True,
                },
            },
            "required": ["antiquark", "quark"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_baryon_2pt",
        "description": (
            "Generate validated PyQUDA einsum contraction code for a baryon 2pt correlation function "
            "eps_{abc} (q_a^T Gamma_diq q_b) (Gamma_c q_c). Supports P_plus, P_minus, and I4 projectors, "
            "asymmetric sink/source diquark gammas (e.g. Cg1 / g1C), and non-trivial c_gamma/c_gamma_src. "
            "Detects identically-vanishing identical-flavor antisymmetric diquarks (e.g. uu/dd/ss with Cg5) "
            "and returns an error recommending Cg1."
        ),
        "annotations": dict(READ_ONLY_ANNOTATIONS),
        "inputSchema": {
            "type": "object",
            "properties": {
                "quark_a": {"type": "string", "description": "First diquark flavor (q_a)."},
                "quark_b": {"type": "string", "description": "Second diquark flavor (q_b)."},
                "quark_c": {"type": "string", "description": "Third/spectator quark flavor (q_c)."},
                "diquark_gamma": {
                    "type": "string",
                    "description": "Sink (and default source) diquark Dirac matrix (default 'Cg5'; use 'Cg1' for identical-flavor diquarks).",
                    "default": "Cg5",
                },
                "diquark_gamma_src": {
                    "type": "string",
                    "description": "Optional source diquark gamma if different from sink (e.g. 'g1C' = gamma_x@C).",
                },
                "c_gamma": {
                    "type": "string",
                    "description": "Dirac matrix acting on quark_c at sink (default 'I4').",
                    "default": "I4",
                },
                "c_gamma_src": {
                    "type": "string",
                    "description": "Optional source c_gamma if different from sink.",
                },
                "projector": {
                    "type": "string",
                    "enum": ["P_plus", "P_minus", "I4"],
                    "description": "Parity projector: 'P_plus' = (I4+Gt)/2, 'P_minus' = (I4-Gt)/2, or 'I4' (default 'P_plus').",
                    "default": "P_plus",
                },
            },
            "required": ["quark_a", "quark_b", "quark_c"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_meson_3pt",
        "description": (
            "Generate validated PyQUDA ONE-DAGGER sequential-source code for a meson 3pt correlation function "
            "<O_snk(x) J(z) O_src^dag(y)>. Handles both antiquark-spectator (dagger prop_seq, no dagger on B) "
            "and quark-spectator (forward prop_seq, dagger forward antiquark prop) topologies, uses exact "
            "Gamma_bar = G5 @ Gamma.conj().T @ G5, `with dirac.useGauge(gauge_stout):`, and `.get()` before "
            "`core.gatherLattice`. `tseq` is the ABSOLUTE global sink timeslice passed to `source.sequential12(B, tseq)`. "
            "Connected diagrams only by default."
        ),
        "annotations": dict(READ_ONLY_ANNOTATIONS),
        "inputSchema": {
            "type": "object",
            "properties": {
                "src_antiquark": {"type": "string", "description": "Source meson barred antiquark flavor."},
                "src_quark": {"type": "string", "description": "Source meson unbarred quark flavor."},
                "snk_antiquark": {"type": "string", "description": "Sink meson barred antiquark flavor (alias: sink_antiquark)."},
                "sink_antiquark": {"type": "string", "description": "Alias for snk_antiquark."},
                "snk_quark": {"type": "string", "description": "Sink meson unbarred quark flavor."},
                "current_antiquark": {
                    "type": "string",
                    "description": "Outgoing flavor CREATED by current J = bar(current_antiquark) Gamma_cur current_quark (e.g. 's' for c->s).",
                },
                "current_quark": {
                    "type": "string",
                    "description": "Incoming flavor ANNIHILATED by current J = bar(current_antiquark) Gamma_cur current_quark (e.g. 'c' for c->s).",
                },
                "gamma_snk": {"type": "string", "default": "gamma5", "description": "Sink meson Dirac matrix (default 'gamma5')."},
                "gamma_src": {"type": "string", "default": "gamma5", "description": "Source meson Dirac matrix (default 'gamma5')."},
                "gamma_cur": {"type": "string", "default": "gamma1", "description": "Current Dirac matrix (default 'gamma1', e.g. 'gamma_x', 'gamma_x@gamma_5')."},
                "current_gamma": {"type": "string", "description": "Alias for gamma_cur."},
                "tseq": {
                    "anyOf": [{"type": "integer"}, {"type": "string"}],
                    "description": "Absolute global sink timeslice t_sink passed to source.sequential12(B, tseq) (nonnegative int or single Python identifier; equals separation when t_source=0, default 8).",
                    "default": 8,
                },
                "connected_only": {"type": "boolean", "default": True, "description": "Omit disconnected quark loops (default true)."},
            },
            "required": ["src_antiquark", "src_quark", "snk_quark", "current_antiquark", "current_quark"],
            "anyOf": [
                {"required": ["snk_antiquark"]},
                {"required": ["sink_antiquark"]},
            ],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_baryon_3pt",
        "description": (
            "Generate validated PyQUDA TWO-DAGGER sequential-source code for a baryon 3pt correlation function "
            "<B_snk(x) J(z) B_src^dag(y)>. Uses exact DeGrand-Rossi bitmasks, honors P_plus/P_minus, Cg5/Cg1, "
            "c_gamma_snk/src, vector/axial/scalar currents, connected diagrams only by default. "
            "`tseq` is the ABSOLUTE global sink timeslice passed to `source.sequential12(B, tseq)`."
        ),
        "annotations": dict(READ_ONLY_ANNOTATIONS),
        "inputSchema": {
            "type": "object",
            "properties": {
                "src_a": {"type": "string", "description": "Source baryon first diquark quark flavor."},
                "src_b": {"type": "string", "description": "Source baryon second diquark quark flavor."},
                "src_c": {"type": "string", "description": "Source baryon third quark flavor."},
                "snk_a": {"type": "string", "description": "Sink baryon first diquark quark flavor."},
                "snk_b": {"type": "string", "description": "Sink baryon second diquark quark flavor."},
                "snk_c": {"type": "string", "description": "Sink baryon third quark flavor."},
                "current_antiquark": {
                    "type": "string",
                    "description": "Outgoing flavor in J = bar(current_antiquark) Gamma_cur current_quark (e.g. 'c' for b->c).",
                },
                "current_quark": {
                    "type": "string",
                    "description": "Incoming flavor in J = bar(current_antiquark) Gamma_cur current_quark (e.g. 'b' for b->c).",
                },
                "gamma_cur": {"type": "string", "default": "gamma1", "description": "Current Dirac matrix (e.g. 'gamma_x', 'gamma_x@gamma_5', 'g1g5')."},
                "current_gamma": {"type": "string", "description": "Alias for gamma_cur."},
                "projector": {
                    "type": "string",
                    "enum": ["P_plus", "P_minus"],
                    "default": "P_plus",
                    "description": "Parity projector ('P_plus' or 'P_minus').",
                },
                "diquark_gamma_snk": {"type": "string", "default": "Cg5", "description": "Sink diquark gamma (default 'Cg5')."},
                "diquark_gamma_src": {"type": "string", "default": "Cg5", "description": "Source diquark gamma (default 'Cg5')."},
                "c_gamma_snk": {"type": "string", "default": "I4", "description": "Sink c-quark gamma (default 'I4')."},
                "c_gamma_src": {"type": "string", "default": "I4", "description": "Source c-quark gamma (default 'I4')."},
                "tseq": {
                    "anyOf": [{"type": "integer"}, {"type": "string"}],
                    "description": "Absolute global sink timeslice t_sink passed to source.sequential12(B, tseq) (nonnegative int or single Python identifier; equals separation when t_source=0, default 8).",
                    "default": 8,
                },
                "connected_only": {"type": "boolean", "default": True, "description": "Omit disconnected quark loops (default true)."},
            },
            "required": ["src_a", "src_b", "src_c", "snk_a", "snk_b", "snk_c", "current_antiquark", "current_quark"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_multi_hadron_2pt",
        "description": (
            "Generate self-contained PyQUDA einsum code for multi-hadron 2pt correlation functions "
            "(mesons, baryons, antibaryons). Preserves exact multi-baryon Grassmann adjoint ordering "
            "((B1 B2)^dag = B2^dag B1^dag), uses collision-free color/lattice indices (falling back to "
            "interleaved integer labels for 4+ baryons), keeps fixed source loops off wtzyx axes, "
            "rejects unpaired baryon spin indices, retries optimize='dp' on OOM without skipping, "
            "and returns code directly with zero file writes."
        ),
        "annotations": dict(READ_ONLY_ANNOTATIONS),
        "inputSchema": {
            "type": "object",
            "properties": {
                "specs": {
                    "type": "array",
                    "minItems": 1,
                    "description": "Non-empty list of hadron spec objects: {type: 'meson'|'baryon'|'antibaryon', flavors: [...], gamma?, diquark_gamma?, c_gamma?, projector?}.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "enum": ["meson", "baryon", "antibaryon"]},
                            "flavors": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 3},
                            "gamma": {"type": "string"},
                            "diquark_gamma": {"type": "string"},
                            "c_gamma": {"type": "string"},
                            "projector": {"type": "string", "enum": ["P_plus", "P_minus"]},
                        },
                        "required": ["type", "flavors"],
                        "additionalProperties": False,
                    },
                },
                "out_name": {"type": "string", "default": "multi_hadron", "description": "Single-line label for the multi-hadron correlator."},
                "source_specs": {
                    "type": "array",
                    "minItems": 1,
                    "description": "Optional non-empty distinct source hadron specs (defaults to specs).",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "enum": ["meson", "baryon", "antibaryon"]},
                            "flavors": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 3},
                            "gamma": {"type": "string"},
                            "diquark_gamma": {"type": "string"},
                            "c_gamma": {"type": "string"},
                            "projector": {"type": "string", "enum": ["P_plus", "P_minus"]},
                        },
                        "required": ["type", "flavors"],
                        "additionalProperties": False,
                    },
                },
                "conj_source": {"type": "boolean", "default": True, "description": "Take adjoint of the full source operator product (default true)."},
                "connected_only": {"type": "boolean", "default": False, "description": "If true, omit same-point annihilation/loop diagrams (default false)."},
            },
            "required": ["specs"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_ensemble_preset",
        "description": (
            "Look up exact LQCD ensemble parameters (valence quark_mass.{light,strange,charm,bottom}, clover coeff, "
            "xi_0, multigrid, dimensions, process_grid, mpi_num, recommended per-flavor solver tolerances "
            "light/strange=1e-10, charm/bottom=1e-14, stout smearing defaults, and sea-vs-valence mass warnings). "
            "Omit 'preset' to list all available ensemble presets."
        ),
        "annotations": dict(READ_ONLY_ANNOTATIONS),
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {"type": "string", "description": "Ensemble preset name (e.g. 'C24P29', 'F32P30'). Omit to list all."},
                "presets_path": {"type": "string", "description": "Optional custom ensemble_presets.yaml path (absolute, or relative to workspace_root)."},
                "cluster_config_path": {"type": "string", "description": "Optional custom cluster YAML path (absolute, or relative to workspace_root)."},
                "workspace_root": {"type": "string", "description": "Optional client workspace root for resolving relative override paths and project-local .lqcd-master.yaml / .lqcd-ensembles.yaml."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "render_slurm_script",
        "description": (
            "Deterministically render a Slurm submission script (submit_test.sh or submit_full.sh) "
            "with strict MPI/GPU/grid reconciliation guaranteeing nodes * ntasks_per_node == -n == mpirun -n == prod(process_grid), "
            "lattice divisibility, and per-node accelerator capacity bounds. Safely quotes program & literal args."
        ),
        "annotations": dict(READ_ONLY_ANNOTATIONS),
        "inputSchema": {
            "type": "object",
            "properties": {
                "program": {"type": "string", "default": "main.py", "description": "Python script to execute (default 'main.py')."},
                "args": {
                    "anyOf": [
                        {"type": "array", "items": {"type": "string"}},
                        {"type": "string"},
                    ],
                    "description": "Command-line arguments passed to the Python script (omit for preset defaults; passing [] omits CLI args).",
                },
                "job_name": {"type": "string", "default": "lqcd_job", "description": "Slurm job name (#SBATCH -J)."},
                "time_limit": {"type": "string", "description": "Slurm walltime limit (default '00:30:00' test, '04:00:00' full)."},
                "preset": {"type": "string", "description": "Ensemble preset name (e.g. 'C24P29', 'F32P30')."},
                "mode": {"type": "string", "enum": ["test", "full"], "default": "test", "description": "'test' (single cfg) or 'full' (Slurm array job)."},
                "array": {"type": "string", "description": "Optional Slurm array spec (e.g. '10000-10850:50')."},
                "output_dir": {"type": "string", "default": ".", "description": "Working/log directory (must exist before sbatch if != '.')."},
                "cluster_config_path": {"type": "string", "description": "Optional custom cluster YAML path (absolute, or relative to workspace_root)."},
                "presets_path": {"type": "string", "description": "Optional custom ensemble_presets.yaml path (absolute, or relative to workspace_root)."},
                "workspace_root": {"type": "string", "description": "Optional client workspace root for resolving relative override paths."},
                "process_grid": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "Optional 4-element positive integer MPI process grid override dividing lattice dimensions.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "verify_lqcd_script",
        "description": (
            "Run comprehensive static, AST (including function/class bodies), PyQUDA API, physics-domain, "
            "Slurm (bash -n + MPI grid reconciliation), output-schema, and verbatim einsum verification on "
            "main.py and/or submit_test.sh / submit_full.sh scripts. Requires at least one script input. "
            "Always run before finalizing scripts."
        ),
        "annotations": dict(READ_ONLY_ANNOTATIONS),
        "inputSchema": {
            "type": "object",
            "properties": {
                "main_program": {"type": "string", "description": "Source code string of main.py."},
                "main_program_path": {"type": "string", "description": "Path to main.py on disk (absolute, or relative to workspace_root)."},
                "test_submit_script": {"type": "string", "description": "Optional contents of submit_test.sh / submit.sh."},
                "test_submit_script_path": {"type": "string", "description": "Optional path to submit_test.sh / submit.sh on disk (absolute, or relative to workspace_root)."},
                "full_submit_script": {"type": "string", "description": "Optional contents of submit_full.sh."},
                "full_submit_script_path": {"type": "string", "description": "Optional path to submit_full.sh on disk (absolute, or relative to workspace_root)."},
                "task_type": {
                    "type": "string",
                    "enum": [
                        "2pt_local",
                        "2pt_nonlocal",
                        "wilson_loop",
                        "3pt_meson",
                        "3pt_baryon",
                        "multi_hadron_2pt",
                        "analysis",
                    ],
                    "description": "Optional task category for targeted physics checks.",
                },
                "ensemble_preset": {"type": "string", "description": "Optional ensemble preset name (e.g. 'C24P29') for mass/dimension/MPI cross-checks."},
                "expected_einsum_substrings": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of expected einsum subscript strings to verify verbatim in AST contract() calls.",
                },
                "workspace_root": {"type": "string", "description": "Optional client workspace root for resolving relative main_program_path / test_submit_script_path / full_submit_script_path."},
            },
            "anyOf": [
                {"required": ["main_program"]},
                {"required": ["main_program_path"]},
                {"required": ["test_submit_script"]},
                {"required": ["test_submit_script_path"]},
                {"required": ["full_submit_script"]},
                {"required": ["full_submit_script_path"]},
            ],
            "additionalProperties": False,
        },
    },
    {
        "name": "probe_gauge_header",
        "description": (
            "Inspect a LIME binary gauge configuration header on disk without loading binary link data, "
            "validating record lengths against file size and returning container type, detected format "
            "('ildg' or 'chroma_qio'), recommended PyQUDA reader (or null if unknown), 4D geometry "
            "[Lx, Ly, Lz, Lt], and record previews."
        ),
        "annotations": dict(READ_ONLY_ANNOTATIONS),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to a `.lime` / SciDAC / ILDG gauge file (absolute, or relative to workspace_root)."},
                "workspace_root": {"type": "string", "description": "Optional client workspace root for resolving relative path."},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
]

_TOOL_MAP: dict[str, dict[str, Any]] = {t["name"]: t for t in TOOL_DEFINITIONS}


# ---------------------------------------------------------------------------
# Strict JSON Schema validation (pure stdlib)
# ---------------------------------------------------------------------------


def _matches_type(val: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(val, dict)
    if expected == "array":
        return isinstance(val, list)
    if expected == "string":
        return isinstance(val, str)
    if expected == "boolean":
        return isinstance(val, bool)
    if expected == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected == "null":
        return val is None
    return True


def _validate_schema(schema: dict[str, Any], value: Any, path: str = "$") -> str | None:
    if "type" in schema:
        t = schema["type"]
        if isinstance(t, list):
            if not any(_matches_type(value, one) for one in t):
                return f"{path}: expected one of types {t}, got {type(value).__name__} ({value!r})"
        elif not _matches_type(value, t):
            return f"{path}: expected type {t!r}, got {type(value).__name__} ({value!r})"

    if "enum" in schema and value not in schema["enum"]:
        return f"{path}: value {value!r} not in allowed enum {schema['enum']!r}"

    if "anyOf" in schema:
        sub_errs = [_validate_schema(sub, value, path) for sub in schema["anyOf"]]
        if all(err is not None for err in sub_errs):
            return f"{path}: value did not satisfy anyOf schema ({'; '.join(e for e in sub_errs if e)})"

    if isinstance(value, dict):
        for req in schema.get("required", []):
            if req not in value:
                return f"{path}: missing required property {req!r}"
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            unknown = [k for k in value if k not in props]
            if unknown:
                return f"{path}: unexpected property/properties {unknown!r} (additionalProperties=false)"
        for key, prop_val in value.items():
            if key in props:
                err = _validate_schema(props[key], prop_val, f"{path}.{key}")
                if err is not None:
                    return err

    if isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            return f"{path}: array must have at least {schema['minItems']} item(s), got {len(value)}"
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            return f"{path}: array must have at most {schema['maxItems']} item(s), got {len(value)}"
        if "items" in schema and isinstance(schema["items"], dict):
            for idx, elt in enumerate(value):
                err = _validate_schema(schema["items"], elt, f"{path}[{idx}]")
                if err is not None:
                    return err

    return None


def _validate_workspace_root(workspace_root: str | None) -> str | None:
    """Validate optional workspace_root unconditionally at dispatch (must be an absolute path)."""
    if workspace_root is None:
        return None
    s = workspace_root.strip()
    if not s:
        raise ValueError("workspace_root must be a non-empty absolute path.")
    ws = Path(os.path.expanduser(s))
    if not ws.is_absolute():
        raise ValueError(f"workspace_root must be an absolute path, got {workspace_root!r}.")
    return str(ws.resolve())


def _require_safe_path(raw_path: str | None, *, field_name: str, workspace_root: str | None) -> str | None:
    """Reject ambiguous relative paths when no workspace_root is supplied."""
    if raw_path is None:
        return None
    s = raw_path.strip()
    if not s:
        raise ValueError(f"{field_name} must be a non-empty path string.")
    expanded = Path(os.path.expanduser(s))
    if not expanded.is_absolute():
        if not workspace_root:
            raise ValueError(
                f"Relative path {raw_path!r} for {field_name!r} is ambiguous because the MCP server "
                "runs with cwd at the plugin root. Supply an absolute path or pass 'workspace_root'."
            )
    return s


# ---------------------------------------------------------------------------
# Tool Dispatch
# ---------------------------------------------------------------------------


def dispatch_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Validate arguments against schema and execute one of the 9 LQCD tools."""
    tool_def = _TOOL_MAP.get(name)
    if tool_def is None:
        return {"ok": False, "error": f"Unknown tool: {name}"}

    if not isinstance(arguments, dict):
        return {
            "ok": False,
            "error_code": "invalid_arguments",
            "error": f"Tool {name} arguments must be a JSON object, got {type(arguments).__name__}.",
        }

    schema_err = _validate_schema(tool_def["inputSchema"], arguments)
    if schema_err is not None:
        return {
            "ok": False,
            "error_code": "invalid_arguments",
            "error": f"Invalid arguments for {name}: {schema_err}",
        }

    args = arguments
    try:
        if name == "generate_meson_2pt":
            return generate_meson_2pt(
                antiquark=args["antiquark"],
                quark=args["quark"],
                gamma_snk=args.get("gamma_snk", "gamma5"),
                gamma_src=args.get("gamma_src", "gamma5"),
                nonlocal_shift=args.get("nonlocal", False),
                connected_only=args.get("connected_only", True),
            )

        if name == "generate_baryon_2pt":
            return generate_baryon_2pt(
                quark_a=args["quark_a"],
                quark_b=args["quark_b"],
                quark_c=args["quark_c"],
                diquark_gamma=args.get("diquark_gamma", "Cg5"),
                diquark_gamma_src=args.get("diquark_gamma_src"),
                c_gamma=args.get("c_gamma", "I4"),
                c_gamma_src=args.get("c_gamma_src"),
                projector=args.get("projector", "P_plus"),
            )

        if name == "generate_meson_3pt":
            snk_anti = args["snk_antiquark"] if "snk_antiquark" in args else args["sink_antiquark"]
            gamma_cur = args["gamma_cur"] if "gamma_cur" in args else args.get("current_gamma", "gamma1")
            return generate_meson_3pt(
                src_antiquark=args["src_antiquark"],
                src_quark=args["src_quark"],
                snk_antiquark=snk_anti,
                snk_quark=args["snk_quark"],
                current_antiquark=args["current_antiquark"],
                current_quark=args["current_quark"],
                gamma_snk=args.get("gamma_snk", "gamma5"),
                gamma_src=args.get("gamma_src", "gamma5"),
                gamma_cur=gamma_cur,
                tseq=args.get("tseq", 8),
                connected_only=args.get("connected_only", True),
            )

        if name == "generate_baryon_3pt":
            gamma_cur = args["gamma_cur"] if "gamma_cur" in args else args.get("current_gamma", "gamma1")
            return generate_baryon_3pt(
                src_a=args["src_a"],
                src_b=args["src_b"],
                src_c=args["src_c"],
                snk_a=args["snk_a"],
                snk_b=args["snk_b"],
                snk_c=args["snk_c"],
                current_antiquark=args["current_antiquark"],
                current_quark=args["current_quark"],
                gamma_cur=gamma_cur,
                projector=args.get("projector", "P_plus"),
                diquark_gamma_snk=args.get("diquark_gamma_snk", "Cg5"),
                diquark_gamma_src=args.get("diquark_gamma_src", "Cg5"),
                c_gamma_snk=args.get("c_gamma_snk", "I4"),
                c_gamma_src=args.get("c_gamma_src", "I4"),
                tseq=args.get("tseq", 8),
                connected_only=args.get("connected_only", True),
            )

        if name == "generate_multi_hadron_2pt":
            return generate_multi_hadron_2pt(
                specs=args["specs"],
                out_name=args.get("out_name", "multi_hadron"),
                source_specs=args.get("source_specs"),
                conj_source=args.get("conj_source", True),
                connected_only=args.get("connected_only", False),
            )

        if name == "get_ensemble_preset":
            ws = _validate_workspace_root(args.get("workspace_root"))
            p_path = _require_safe_path(args.get("presets_path"), field_name="presets_path", workspace_root=ws)
            c_path = _require_safe_path(args.get("cluster_config_path"), field_name="cluster_config_path", workspace_root=ws)
            return get_ensemble_preset(
                preset=args.get("preset"),
                presets_path=p_path,
                cluster_config_path=c_path,
                workspace_root=ws,
            )

        if name == "render_slurm_script":
            ws = _validate_workspace_root(args.get("workspace_root"))
            p_path = _require_safe_path(args.get("presets_path"), field_name="presets_path", workspace_root=ws)
            c_path = _require_safe_path(args.get("cluster_config_path"), field_name="cluster_config_path", workspace_root=ws)
            return render_slurm_script(
                program=args.get("program", "main.py"),
                args=args.get("args"),
                job_name=args.get("job_name", "lqcd_job"),
                time_limit=args.get("time_limit"),
                preset=args.get("preset"),
                mode=args.get("mode", "test"),
                array=args.get("array"),
                output_dir=args.get("output_dir", "."),
                cluster_config_path=c_path,
                presets_path=p_path,
                process_grid=args.get("process_grid"),
                workspace_root=ws,
            )

        if name == "verify_lqcd_script":
            ws = _validate_workspace_root(args.get("workspace_root"))
            mp_path = _require_safe_path(args.get("main_program_path"), field_name="main_program_path", workspace_root=ws)
            ts_path = _require_safe_path(args.get("test_submit_script_path"), field_name="test_submit_script_path", workspace_root=ws)
            fs_path = _require_safe_path(args.get("full_submit_script_path"), field_name="full_submit_script_path", workspace_root=ws)
            return verify_lqcd_script(
                main_program=args.get("main_program"),
                main_program_path=mp_path,
                test_submit_script=args.get("test_submit_script"),
                test_submit_script_path=ts_path,
                full_submit_script=args.get("full_submit_script"),
                full_submit_script_path=fs_path,
                task_type=args.get("task_type"),
                ensemble_preset=args.get("ensemble_preset"),
                expected_einsum_substrings=args.get("expected_einsum_substrings"),
                workspace_root=ws,
            )

        if name == "probe_gauge_header":
            ws = _validate_workspace_root(args.get("workspace_root"))
            g_path = _require_safe_path(args["path"], field_name="path", workspace_root=ws)
            assert g_path is not None
            return probe_gauge_header(g_path, workspace_root=ws)

        return {"ok": False, "error": f"Unknown tool: {name}"}
    except KeyError as exc:
        return {"ok": False, "error": f"Missing required parameter for {name}: {exc}"}
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:
        return {"ok": False, "error": f"Tool {name} failed: {type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# JSON-RPC 2.0 Envelope & Protocol Lifecycle
# ---------------------------------------------------------------------------


def _is_valid_request_id(val: Any) -> bool:
    """MCP base protocol: request IDs MUST be a string or integer (NEVER null or bool)."""
    return isinstance(val, str) or (isinstance(val, int) and not isinstance(val, bool))


def _rpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id if _is_valid_request_id(req_id) else None,
        "error": {"code": code, "message": message},
    }


def handle_jsonrpc_request(request: Any) -> dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 / MCP request or notification and return a response dict or None."""
    if not isinstance(request, dict):
        return _rpc_error(None, -32600, "Invalid Request: expected JSON object")

    has_id = "id" in request
    req_id = request.get("id")
    if has_id and not _is_valid_request_id(req_id):
        return _rpc_error(None, -32600, "Invalid Request: MCP request 'id' must be a string or integer, not null")

    if request.get("jsonrpc") != "2.0":
        return _rpc_error(req_id if has_id else None, -32600, "Invalid Request: 'jsonrpc' must be '2.0'")

    method = request.get("method")
    if not isinstance(method, str) or not method:
        return _rpc_error(req_id if has_id else None, -32600, "Invalid Request: missing or non-string 'method'")

    if "params" in request and request["params"] is not None:
        if not isinstance(request["params"], (dict, list)):
            if not has_id:
                return None
            return _rpc_error(req_id, -32602, "Invalid params: expected object or array")
    params = request.get("params")

    # JSON-RPC 2.0: NEVER emit a response for ANY notification (request without 'id')!
    if not has_id:
        return None

    if method == "initialize":
        if not isinstance(params, dict):
            return _rpc_error(
                req_id,
                -32602,
                "Invalid params for initialize: expected object with protocolVersion, capabilities, and clientInfo",
            )
        client_ver = params.get("protocolVersion")
        if not isinstance(client_ver, str) or not client_ver.strip():
            return _rpc_error(
                req_id,
                -32602,
                "Invalid params for initialize: required 'protocolVersion' must be a non-empty string",
            )
        capabilities = params.get("capabilities")
        if not isinstance(capabilities, dict):
            return _rpc_error(
                req_id,
                -32602,
                "Invalid params for initialize: required 'capabilities' must be a JSON object",
            )
        client_info = params.get("clientInfo")
        if (
            not isinstance(client_info, dict)
            or not isinstance(client_info.get("name"), str)
            or not client_info["name"].strip()
            or not isinstance(client_info.get("version"), str)
            or not client_info["version"].strip()
        ):
            return _rpc_error(
                req_id,
                -32602,
                "Invalid params for initialize: required 'clientInfo' must be an object with non-empty string 'name' and 'version'",
            )
        negotiated = client_ver if client_ver in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": negotiated,
                "capabilities": {
                    "tools": {"listChanged": False},
                },
                "serverInfo": SERVER_INFO,
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": TOOL_DEFINITIONS},
        }

    if method == "tools/call":
        if not isinstance(params, dict):
            return _rpc_error(req_id, -32602, "Invalid params for tools/call: expected object")
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or tool_name not in _TOOL_MAP:
            return _rpc_error(req_id, -32602, f"Unknown tool: {tool_name!r}")
        if "arguments" not in params:
            tool_args: dict[str, Any] = {}
        else:
            raw_args = params["arguments"]
            if not isinstance(raw_args, dict):
                return _rpc_error(
                    req_id,
                    -32602,
                    f"Invalid params for tools/call: 'arguments' must be a JSON object, got {type(raw_args).__name__}",
                )
            tool_args = raw_args

        result = dispatch_tool(tool_name, tool_args)
        is_err = not bool(result.get("ok", True))
        try:
            text_payload = json.dumps(result, ensure_ascii=False, indent=2)
        except Exception as exc:
            return _rpc_error(
                req_id,
                -32603,
                f"Internal error serializing result for tool {tool_name}: {type(exc).__name__}: {exc}",
            )
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [
                    {
                        "type": "text",
                        "text": text_payload,
                    }
                ],
                "isError": is_err,
            },
        }

    if method == "resources/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": []}}

    if method == "prompts/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": []}}

    return _rpc_error(req_id, -32601, f"Method not found: {method}")


# ---------------------------------------------------------------------------
# Stdio Transport Loop (NDJSON + optional Content-Length framing)
# ---------------------------------------------------------------------------


class _FramedParseError(ValueError):
    """Parse error carrying the framing mode ('jsonl' or 'content-length') for the error reply."""

    def __init__(self, message: str, *, mode: str) -> None:
        super().__init__(message)
        self.mode = mode


def _read_message(stream: Any) -> tuple[Any, str]:
    """Read one JSON-RPC message from stdio; returns `(_EOF, 'eof')` ONLY on actual EOF."""
    while True:
        raw_line = stream.readline()
        if not raw_line:
            return _EOF, "eof"
        line = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else raw_line
        stripped = line.strip()
        if not stripped:
            continue

        if stripped.lower().startswith("content-length:"):
            length_str = stripped.split(":", 1)[1].strip()
            try:
                length = int(length_str)
            except ValueError as exc:
                raise _FramedParseError(f"Invalid Content-Length header: {length_str!r}", mode="content-length") from exc
            while True:
                hdr = stream.readline()
                if not hdr:
                    return _EOF, "eof"
                hdr_s = hdr.decode("utf-8", errors="replace") if isinstance(hdr, bytes) else hdr
                if not hdr_s.strip():
                    break
            if length < 0:
                raise _FramedParseError(f"Negative Content-Length: {length}", mode="content-length")
            if length == 0:
                raise _FramedParseError("Empty Content-Length frame (length 0)", mode="content-length")
            body = stream.read(length)
            if len(body) < length:
                raise _FramedParseError(
                    f"Truncated Content-Length body: expected {length} bytes, got {len(body)}",
                    mode="content-length",
                )
            body_s = body.decode("utf-8", errors="replace") if isinstance(body, bytes) else body
            try:
                return json.loads(body_s), "content-length"
            except json.JSONDecodeError as exc:
                raise _FramedParseError(str(exc), mode="content-length") from exc

        try:
            return json.loads(stripped), "jsonl"
        except json.JSONDecodeError as exc:
            raise _FramedParseError(str(exc), mode="jsonl") from exc


def _write_message(stream: Any, payload: dict[str, Any], mode: str) -> None:
    encoded = json.dumps(payload, ensure_ascii=False)
    if mode == "content-length":
        body = encoded.encode("utf-8")
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        stream.write(header + body)
        stream.flush()
    else:
        stream.write((encoded + "\n").encode("utf-8"))
        stream.flush()


def serve_stdio() -> int:
    """Main stdio loop; preserves stream across malformed lines, empty frames, JSON null, and serialization faults."""
    in_stream = sys.stdin.buffer
    out_stream = sys.stdout.buffer
    while True:
        try:
            msg, mode = _read_message(in_stream)
        except _FramedParseError as exc:
            _write_message(out_stream, _rpc_error(None, -32700, f"Parse error: {exc}"), exc.mode)
            continue
        except (json.JSONDecodeError, ValueError) as exc:
            _write_message(out_stream, _rpc_error(None, -32700, f"Parse error: {exc}"), "jsonl")
            continue
        except Exception as exc:
            sys.stderr.write(f"[lqcd_tools mcp] fatal read error: {exc}\n")
            sys.stderr.flush()
            return 1

        if msg is _EOF:
            return 0

        try:
            resp = handle_jsonrpc_request(msg)
        except Exception as exc:
            req_id = msg.get("id") if isinstance(msg, dict) and "id" in msg else None
            resp = _rpc_error(req_id, -32603, f"Internal error: {type(exc).__name__}: {exc}")

        if resp is not None:
            try:
                _write_message(out_stream, resp, mode)
            except Exception as exc:
                req_id = msg.get("id") if isinstance(msg, dict) and "id" in msg else None
                fallback = _rpc_error(req_id, -32603, f"Serialization error: {type(exc).__name__}: {exc}")
                _write_message(out_stream, fallback, mode)


if __name__ == "__main__":
    raise SystemExit(serve_stdio())
