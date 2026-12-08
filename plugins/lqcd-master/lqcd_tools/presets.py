"""Ensemble preset and externalized cluster configuration loader.

Bundled default YAML files reside inside `lqcd_tools/data/` and are loaded via
`importlib.resources` (with `Path(__file__).resolve()` fallback) so both
installed Python wheels and Codex's cached plugin tree find them reliably.
"""

from __future__ import annotations

import importlib.resources as _ilr
import math
import os
import re
from pathlib import Path
from typing import Any

from .yaml_compat import load_yaml_file, safe_load

RECOMMENDED_TOLERANCES: dict[str, float] = {
    "light": 1.0e-10,
    "strange": 1.0e-10,
    "charm": 1.0e-14,
    "bottom": 1.0e-14,
}

DEFAULT_STOUT_SMEARING: dict[str, Any] = {
    "n_step": 1,
    "rho": 0.125,
    "n_dim": 4,
}

_SEA_MS_RE = re.compile(r"ms(-?\d+(?:\.\d+)?)")
_ANTI_PERIODIC_SPELLS = frozenset({"anti-periodic", "antiperiodic", "anti_periodic"})
_PERIODIC_SPELLS = frozenset({"periodic"})


def plugin_root_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def _bundled_data_dir() -> Path:
    return Path(__file__).resolve().parent / "data"


def _load_bundled_yaml(filename: str) -> tuple[dict[str, Any], str]:
    """Load a bundled YAML resource from `lqcd_tools.data` via importlib.resources."""
    try:
        res = _ilr.files("lqcd_tools.data").joinpath(filename)
        text = res.read_text(encoding="utf-8")
        data = safe_load(text) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Expected YAML mapping in bundled resource {filename}")
        return data, f"package:lqcd_tools.data/{filename}"
    except Exception:
        fallback = _bundled_data_dir() / filename
        if not fallback.is_file():
            raise FileNotFoundError(f"Bundled resource not found: {filename} ({fallback})")
        return load_yaml_file(fallback), str(fallback)


def default_presets_path() -> Path:
    return _bundled_data_dir() / "ensemble_presets.yaml"


def default_cluster_config_path() -> Path:
    return _bundled_data_dir() / "default_cluster.yaml"


def validate_workspace_root(workspace_root: str | None) -> Path | None:
    """Validate optional workspace_root consistently across Python, CLI, and MCP entrypoints."""
    if workspace_root is None:
        return None
    if not isinstance(workspace_root, str) or not workspace_root.strip():
        raise ValueError(f"workspace_root must be a non-empty absolute path, got {workspace_root!r}.")
    ws = Path(os.path.expanduser(workspace_root.strip()))
    if not ws.is_absolute():
        raise ValueError(f"workspace_root must be an absolute path, got {workspace_root!r}.")
    return ws.resolve()


def _resolve_user_path(raw: str, *, workspace_root: str | None = None) -> Path:
    ws_path = validate_workspace_root(workspace_root)
    p = Path(os.path.expanduser(raw.strip()))
    if p.is_absolute():
        return p.resolve()
    if ws_path is not None:
        return (ws_path / p).resolve()
    return p.resolve()


def _project_override_base(workspace_root: str | None = None) -> Path | None:
    ws_path = validate_workspace_root(workspace_root)
    if ws_path is not None:
        return ws_path
    cwd = Path.cwd().resolve()
    # Avoid reading project-local overrides from inside the plugin root itself
    # when running under Codex's `.mcp.json` (`cwd: "."`).
    if cwd == plugin_root_dir().resolve():
        return None
    return cwd


def resolve_presets_path(
    presets_path: str | None = None,
    *,
    workspace_root: str | None = None,
) -> Path | None:
    """Resolve explicit/env/workspace override path for ensemble_presets.yaml, or None for bundled."""
    if presets_path and str(presets_path).strip():
        return _resolve_user_path(str(presets_path), workspace_root=workspace_root)
    env_path = os.environ.get("LQCD_ENSEMBLE_PRESETS", "").strip()
    if env_path:
        p = _resolve_user_path(env_path, workspace_root=workspace_root)
        if p.exists():
            return p
    base = _project_override_base(workspace_root)
    if base is not None:
        local_override = base / ".lqcd-ensembles.yaml"
        if local_override.is_file():
            return local_override.resolve()
    return None


def resolve_cluster_config_path(
    cluster_config_path: str | None = None,
    *,
    workspace_root: str | None = None,
) -> Path | None:
    """Resolve explicit/env/workspace/user override path for cluster YAML, or None for bundled.

    Precedence:
      1. explicit `cluster_config_path`
      2. `LQCD_CLUSTER_CONFIG` environment variable
      3. `<workspace_root or cwd>/.lqcd-master.yaml` (skipped if cwd == plugin root)
      4. `~/.config/lqcd-master/cluster.yaml`
      5. bundled `lqcd_tools/data/default_cluster.yaml`
    """
    if cluster_config_path and str(cluster_config_path).strip():
        return _resolve_user_path(str(cluster_config_path), workspace_root=workspace_root)
    env_path = os.environ.get("LQCD_CLUSTER_CONFIG", "").strip()
    if env_path:
        p = _resolve_user_path(env_path, workspace_root=workspace_root)
        if p.exists():
            return p
    base = _project_override_base(workspace_root)
    if base is not None:
        local_override = base / ".lqcd-master.yaml"
        if local_override.is_file():
            return local_override.resolve()
    user_override = Path.home() / ".config" / "lqcd-master" / "cluster.yaml"
    if user_override.is_file():
        return user_override.resolve()
    return None


def load_all_presets(
    presets_path: str | None = None,
    *,
    workspace_root: str | None = None,
) -> tuple[dict[str, dict[str, Any]], str]:
    override = resolve_presets_path(presets_path, workspace_root=workspace_root)
    if override is not None:
        if not override.exists():
            raise FileNotFoundError(f"Ensemble presets file not found: {override}")
        raw = load_yaml_file(override)
        source_label = str(override)
    else:
        raw, source_label = _load_bundled_yaml("ensemble_presets.yaml")
    presets = {k: v for k, v in raw.items() if isinstance(v, dict)}
    return presets, source_label


def load_cluster_config(
    cluster_config_path: str | None = None,
    *,
    workspace_root: str | None = None,
) -> tuple[dict[str, Any], str]:
    override = resolve_cluster_config_path(cluster_config_path, workspace_root=workspace_root)
    if override is not None:
        if not override.exists():
            raise FileNotFoundError(f"Cluster config file not found: {override}")
        return load_yaml_file(override), str(override)
    return _load_bundled_yaml("default_cluster.yaml")


def extract_sea_strange_mass(cfg_path: str) -> float | None:
    """Extract sea strange mass from a `.lime` filename (e.g. `ms-0.2400` -> `-0.24`)."""
    m = _SEA_MS_RE.search(cfg_path or "")
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _validate_positive_4vec(raw: Any, *, field_name: str, preset_name: str) -> list[int]:
    if not isinstance(raw, list) or len(raw) != 4:
        raise ValueError(
            f"Preset {preset_name!r} has invalid {field_name}: expected 4-element integer list, got {raw!r}."
        )
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise ValueError(
                f"Preset {preset_name!r} has non-positive or non-integer entry in {field_name}: {raw!r}."
            )
        out.append(item)
    return out


def _parse_temporal_bc(bc: Any, *, preset_name: str) -> int:
    if bc is None:
        return -1
    if not isinstance(bc, dict):
        raise ValueError(f"Preset {preset_name!r} boundary_conditions must be a mapping, got {bc!r}.")
    if "temporal" not in bc or bc["temporal"] is None:
        return -1
    raw = str(bc["temporal"]).strip().lower()
    if raw in _ANTI_PERIODIC_SPELLS:
        return -1
    if raw in _PERIODIC_SPELLS:
        return 1
    raise ValueError(
        f"Preset {preset_name!r} has unrecognized temporal boundary condition {bc['temporal']!r}. "
        "Expected 'anti-periodic' (or 'antiperiodic') or 'periodic'."
    )


def _validate_preset_entry(name: str, data: dict[str, Any]) -> dict[str, Any]:
    """Validate preset fields strictly (catches date scalars, bad temporal BC, bad grid divisibility)."""
    dims = _validate_positive_4vec(data.get("dimensions"), field_name="dimensions", preset_name=name)
    grid = _validate_positive_4vec(
        data.get("process_grid", [1, 1, 1, 4]), field_name="process_grid", preset_name=name
    )
    for axis_name, l_dim, g_dim in zip(("Lx", "Ly", "Lz", "Lt"), dims, grid):
        if l_dim % g_dim != 0:
            raise ValueError(
                f"Preset {name!r}: process_grid={grid} does not evenly divide dimensions={dims} "
                f"along {axis_name} ({l_dim} % {g_dim} != 0)."
            )
    local_lx = dims[0] // grid[0]
    if local_lx % 2 != 0:
        raise ValueError(
            f"Preset {name!r}: process_grid={grid} gives odd local Lx={local_lx} ({dims[0]} // {grid[0]}); "
            "PyQUDA even/odd checkerboard layout requires even local Lx."
        )

    t_boundary = _parse_temporal_bc(data.get("boundary_conditions"), preset_name=name)

    raw_qmass = data.get("quark_mass")
    if not isinstance(raw_qmass, dict) or not raw_qmass:
        raise ValueError(f"Preset {name!r} missing valid quark_mass mapping.")
    qmass: dict[str, float] = {}
    for flav, mval in raw_qmass.items():
        if not isinstance(flav, str) or not _is_finite_number(mval):
            raise ValueError(
                f"Preset {name!r}: quark_mass[{flav!r}] must be a finite number, got {mval!r} ({type(mval).__name__})."
            )
        qmass[flav] = float(mval)

    anisotropy = data.get("anisotropy", 1.0)
    if not _is_finite_number(anisotropy):
        raise ValueError(f"Preset {name!r}: anisotropy must be numeric, got {anisotropy!r}.")
    xi_0 = data.get("xi_0", 1.0)
    if not _is_finite_number(xi_0):
        raise ValueError(f"Preset {name!r}: xi_0 must be numeric, got {xi_0!r}.")

    clover = data.get("clover")
    if clover is not None and not _is_finite_number(clover):
        raise ValueError(f"Preset {name!r}: clover must be numeric, got {clover!r}.")

    lat_a = data.get("lattice_spacing")
    if lat_a is not None and not _is_finite_number(lat_a):
        raise ValueError(f"Preset {name!r}: lattice_spacing must be numeric, got {lat_a!r}.")

    mpi_raw = data.get("mpi_num")
    grid_prod = math.prod(grid)
    if mpi_raw is not None:
        if isinstance(mpi_raw, bool) or not isinstance(mpi_raw, int) or mpi_raw <= 0:
            raise ValueError(f"Preset {name!r}: mpi_num must be a positive integer, got {mpi_raw!r}.")
        if mpi_raw != grid_prod:
            raise ValueError(
                f"Preset {name!r}: mpi_num ({mpi_raw}) != prod(process_grid) ({grid_prod})."
            )
    mpi_num = grid_prod

    bc_raw = data.get("boundary_conditions")
    bc_clean = (
        {str(k): str(v) for k, v in bc_raw.items()} if isinstance(bc_raw, dict) else {}
    )
    cfg_path = str(data["cfg_path"]) if data.get("cfg_path") is not None else None
    multigrid = data.get("multigrid")
    if multigrid is not None:
        if not isinstance(multigrid, list) or not all(
            isinstance(lvl, list) and len(lvl) == 4 and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in lvl)
            for lvl in multigrid
        ):
            raise ValueError(f"Preset {name!r}: multigrid must be a list of 4-int blocking vectors, got {multigrid!r}.")

    return {
        "cfg_path": cfg_path,
        "dimensions": dims,
        "boundary_conditions": bc_clean,
        "t_boundary": t_boundary,
        "lattice_spacing": float(lat_a) if lat_a is not None else None,
        "anisotropy": float(anisotropy),
        "quark_mass": qmass,
        "xi_0": float(xi_0),
        "clover": float(clover) if clover is not None else None,
        "multigrid": multigrid,
        "process_grid": grid,
        "mpi_num": mpi_num,
    }


def _build_preset_warnings(name: str, data: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    cfg_path = str(data.get("cfg_path") or "")
    qmass = data.get("quark_mass") or {}
    val_ms = qmass.get("strange") if isinstance(qmass, dict) else None
    sea_ms = extract_sea_strange_mass(cfg_path)
    if sea_ms is not None and val_ms is not None and abs(float(sea_ms) - float(val_ms)) > 1e-9:
        warnings.append(
            f"CRITICAL ({name}): cfg_path filename contains SEA strange mass ms={sea_ms:.4f}, "
            f"which differs from the VALENCE strange mass m_s={float(val_ms):.4f}! "
            f"ALWAYS use valence m_s={float(val_ms):.4f} for Dirac inversions; "
            "NEVER parse m_s from the .lime filename."
        )
    else:
        warnings.append(
            "Always use valence quark masses from quark_mass (never parse sea masses from .lime filenames)."
        )
    return warnings


def get_ensemble_preset(
    preset: str | None = None,
    *,
    presets_path: str | None = None,
    cluster_config_path: str | None = None,
    workspace_root: str | None = None,
) -> dict[str, Any]:
    """Return validated parameters for one ensemble preset, or list all available presets."""
    try:
        presets, resolved_presets = load_all_presets(
            presets_path, workspace_root=workspace_root
        )
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    cluster_cfg: dict[str, Any] = {}
    resolved_cluster: str | None = None
    try:
        cluster_cfg, resolved_cluster = load_cluster_config(
            cluster_config_path, workspace_root=workspace_root
        )
    except FileNotFoundError as exc:
        if cluster_config_path and str(cluster_config_path).strip():
            return {"ok": False, "error": str(exc)}
        cluster_cfg = {}
    except Exception as exc:
        return {"ok": False, "error": f"Failed to load cluster config: {exc}"}

    default_preset = (
        str((cluster_cfg.get("ensemble") or {}).get("preset", "C24P29")).strip() or "C24P29"
    )

    if preset is None or not str(preset).strip():
        summaries = {}
        for name, raw_data in presets.items():
            try:
                validated = _validate_preset_entry(name, raw_data)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            summaries[name] = {
                "dimensions": validated["dimensions"],
                "process_grid": validated["process_grid"],
                "mpi_num": validated["mpi_num"],
                "lattice_spacing": validated["lattice_spacing"],
                "quark_mass": validated["quark_mass"],
            }
        return {
            "ok": True,
            "presets": list(presets.keys()),
            "default_preset": default_preset,
            "preset_summaries": summaries,
            "presets_source": resolved_presets,
            "cluster_config_source": resolved_cluster,
            "recommended_tolerances": dict(RECOMMENDED_TOLERANCES),
            "stout_smearing_default": dict(DEFAULT_STOUT_SMEARING),
        }

    query = str(preset).strip()
    matched_name = None
    if query in presets:
        matched_name = query
    else:
        for name in presets:
            if name.lower() == query.lower():
                matched_name = name
                break

    if matched_name is None:
        return {
            "ok": False,
            "error": f"Unknown ensemble preset {query!r}. Available presets: {list(presets.keys())}",
            "available_presets": list(presets.keys()),
        }

    try:
        validated = _validate_preset_entry(matched_name, presets[matched_name])
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    default_cfgs = (cluster_cfg.get("ensemble") or {}).get("cfg_num", ["10000"])
    if isinstance(default_cfgs, list) and default_cfgs:
        default_cfg_num = str(default_cfgs[0])
    else:
        default_cfg_num = "10000"

    return {
        "ok": True,
        "preset": matched_name,
        "default_cfg_num": default_cfg_num,
        **validated,
        "recommended_tolerances": dict(RECOMMENDED_TOLERANCES),
        "maxiter": 10000,
        "stout_smearing_default": dict(DEFAULT_STOUT_SMEARING),
        "warnings": _build_preset_warnings(matched_name, validated),
        "presets_source": resolved_presets,
        "cluster_config_source": resolved_cluster,
    }
