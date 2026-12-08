"""Mock pyquda_utils.source (source, source12, source3, sequential*, multiFermion, gaussianSmear)."""
from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np

from _physics import eo_from_lexico, gaussian_smear_lexico, lexico_from_eo
from _state import STATE
from .core import (
    LatticeFermion,
    LatticeGauge,
    LatticeInfo,
    LatticePropagator,
    LatticeStaggeredFermion,
    LatticeStaggeredPropagator,
    MultiLatticeFermion,
    Nc,
    Ns,
    _gather_field_to_all,
    _slice_global_to_rank,
    _to_numpy_internal,
)


def _ensure_latt_info(latt_info: Union[LatticeInfo, Sequence[int]]) -> LatticeInfo:
    if isinstance(latt_info, LatticeInfo):
        return latt_info
    return LatticeInfo(latt_info)


def _require_exact_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an exact integer (not {type(val).__name__}: {val!r})")
    return int(val)


def _extract_phase_or_colorvec_lex(
    li: LatticeInfo, source_phase: Any, *, allow_colorvector: bool = False
) -> Tuple[np.ndarray, bool]:
    """Extract lexicographic phase array and indicate whether it carries a trailing Nc=3 color axis."""
    is_staggered = isinstance(source_phase, LatticeStaggeredFermion)
    ph = _to_numpy_internal(getattr(source_phase, "data", source_phase))
    local_lex_4d = (li.Lt, li.Lz, li.Ly, li.Lx)
    local_eo_5d = (2, li.Lt, li.Lz, li.Ly, li.Lx // 2)

    if allow_colorvector and (is_staggered or ph.shape == local_eo_5d + (Nc,) or ph.shape == local_lex_4d + (Nc,)):
        if ph.shape == local_eo_5d + (Nc,):
            return lexico_from_eo(ph, tzyx_start=0), True
        if ph.shape == local_lex_4d + (Nc,):
            return np.asarray(ph, dtype=np.complex128), True
        raise ValueError(
            f"colorvector source_phase has incompatible shape {ph.shape}; expected "
            f"{local_eo_5d + (Nc,)} or {local_lex_4d + (Nc,)}"
        )

    if ph.ndim == 5 and ph.shape == local_eo_5d:
        return lexico_from_eo(ph, tzyx_start=0), False
    if ph.ndim == 4 and ph.shape == local_lex_4d:
        return np.asarray(ph, dtype=np.complex128), False
    # Allow general broadcastable scalar phase
    if ph.ndim == 5:
        return lexico_from_eo(ph, tzyx_start=0), False
    return np.asarray(ph, dtype=np.complex128), False


def _build_mask_lex(
    li: LatticeInfo,
    source_type: str,
    t_srce: Any,
    source_phase: Any = None,
) -> Tuple[np.ndarray, bool]:
    """Build local lexicographic complex128 weight mask (Lt, Lz, Ly, Lx[, 3]) for any source type.

    Validates strict integer physical coordinates against `li.global_size` BEFORE spatial reduction
    and records physical point-source coordinates in STATE audit telemetry.
    Returns `(mask, has_color_axis)`.
    """
    stype = str(source_type).lower()
    mask = np.zeros((li.Lt, li.Lz, li.Ly, li.Lx), dtype=np.complex128)
    cx, cy, cz, ct = li.grid_coord
    t_start, t_end = ct * li.Lt, (ct + 1) * li.Lt
    z_start, z_end = cz * li.Lz, (cz + 1) * li.Lz
    y_start, y_end = cy * li.Ly, (cy + 1) * li.Ly
    x_start, x_end = cx * li.Lx, (cx + 1) * li.Lx

    if stype == "point":
        if t_srce is None or len(t_srce) != 4:
            raise ValueError(f"point source requires [x, y, z, t], got {t_srce!r}")
        phys_x = _require_exact_int(t_srce[0], "point source x")
        phys_y = _require_exact_int(t_srce[1], "point source y")
        phys_z = _require_exact_int(t_srce[2], "point source z")
        phys_t = _require_exact_int(t_srce[3], "point source t")
        for coord_val, lim, name in (
            (phys_x, li.GLx, "x"),
            (phys_y, li.GLy, "y"),
            (phys_z, li.GLz, "z"),
            (phys_t, li.GLt, "t"),
        ):
            if coord_val < 0 or coord_val >= lim:
                raise ValueError(
                    f"point source {name}={coord_val} out of physical bounds [0, {lim}) for {li.global_size}"
                )
        STATE.record_audit_point_source([phys_x, phys_y, phys_z, phys_t])
        gx_e, gy_e, gz_e, glt = li._emu_global_size
        px = phys_x % gx_e
        py = phys_y % gy_e
        pz = phys_z % gz_e
        pt = phys_t % glt
        if (
            t_start <= pt < t_end
            and z_start <= pz < z_end
            and y_start <= py < y_end
            and x_start <= px < x_end
        ):
            mask[pt - t_start, pz - z_start, py - y_start, px - x_start] = 1.0
    elif stype == "wall":
        if t_srce is None:
            raise ValueError("wall source requires integer time slice t_srce")
        pt = _require_exact_int(t_srce, "wall source t_srce")
        if pt < 0 or pt >= li.GLt:
            raise ValueError(f"wall source t_srce={pt} out of bounds [0, {li.GLt})")
        if t_start <= pt < t_end:
            mask[pt - t_start, :, :, :] = 1.0
    elif stype == "volume":
        mask[:, :, :, :] = 1.0
    elif stype in ("momentum", "colorvector"):
        if t_srce is None:
            mask[:, :, :, :] = 1.0
        else:
            pt = _require_exact_int(t_srce, f"{stype} source t_srce")
            if pt < 0 or pt >= li.GLt:
                raise ValueError(f"{stype} source t_srce={pt} out of bounds [0, {li.GLt})")
            if t_start <= pt < t_end:
                mask[pt - t_start, :, :, :] = 1.0
    else:
        raise ValueError(f"Unsupported source_type: {source_type!r}")

    has_color = False
    if source_phase is not None:
        ph_lex, has_color = _extract_phase_or_colorvec_lex(
            li, source_phase, allow_colorvector=(stype == "colorvector")
        )
        if has_color:
            mask = mask[..., None] * ph_lex
        else:
            mask = mask * ph_lex
    return mask, has_color


def source(
    latt_info: Union[LatticeInfo, Sequence[int]],
    source_type: str,
    t_srce: Any,
    spin: int = 0,
    color: int = 0,
    source_phase: Any = None,
) -> LatticeFermion:
    """Construct a single spin (and color or color-vector) LatticeFermion source."""
    li = _ensure_latt_info(latt_info)
    s_idx = _require_exact_int(spin, "spin")
    c_idx = _require_exact_int(color, "color")
    if not (0 <= s_idx < Ns) or not (0 <= c_idx < Nc):
        raise ValueError(f"spin ({s_idx}) must be in 0..3 and color ({c_idx}) in 0..2")
    mask, has_color = _build_mask_lex(li, source_type, t_srce, source_phase=source_phase)
    f_lex = np.zeros((li.Lt, li.Lz, li.Ly, li.Lx, Ns, Nc), dtype=np.complex128)
    if has_color:
        f_lex[..., s_idx, :] = mask
    else:
        f_lex[..., s_idx, c_idx] = mask
    return LatticeFermion(li, eo_from_lexico(f_lex, tzyx_start=0))


def source12(
    latt_info: Union[LatticeInfo, Sequence[int]],
    source_type: str,
    t_srce: Any,
    source_phase: Any = None,
) -> LatticePropagator:
    """Construct a 12-component (4x3) LatticePropagator source."""
    li = _ensure_latt_info(latt_info)
    mask, has_color = _build_mask_lex(li, source_type, t_srce, source_phase=source_phase)
    src_lex = np.zeros((li.Lt, li.Lz, li.Ly, li.Lx, Ns, Ns, Nc, Nc), dtype=np.complex128)
    if has_color:
        for s in range(Ns):
            for c in range(Nc):
                src_lex[..., s, s, c, c] = mask[..., c]
    else:
        for s in range(Ns):
            for c in range(Nc):
                src_lex[..., s, s, c, c] = mask
    return LatticePropagator(li, eo_from_lexico(src_lex, tzyx_start=0))


def source3(
    latt_info: Union[LatticeInfo, Sequence[int]],
    source_type: str,
    t_srce: Any,
    source_phase: Any = None,
) -> LatticeStaggeredPropagator:
    """Construct a 3-component staggered LatticeStaggeredPropagator source."""
    li = _ensure_latt_info(latt_info)
    mask, has_color = _build_mask_lex(li, source_type, t_srce, source_phase=source_phase)
    src_lex = np.zeros((li.Lt, li.Lz, li.Ly, li.Lx, Nc, Nc), dtype=np.complex128)
    if has_color:
        for c in range(Nc):
            src_lex[..., c, c] = mask[..., c]
    else:
        for c in range(Nc):
            src_lex[..., c, c] = mask
    return LatticeStaggeredPropagator(li, eo_from_lexico(src_lex, tzyx_start=0))


propagator = source12
staggeredPropagator = source3


def multiFermion(
    latt_info: Union[LatticeInfo, Sequence[int]],
    source_type: str,
    t_srce_list: Sequence[Any],
    spin: int = 0,
    color: int = 0,
    source_phase: Any = None,
) -> MultiLatticeFermion:
    li = _ensure_latt_info(latt_info)
    mf = MultiLatticeFermion(li, len(t_srce_list))
    for i, ts in enumerate(t_srce_list):
        mf[i] = source(li, source_type, ts, spin=spin, color=color, source_phase=source_phase)
    return mf


def _validate_sequential_t(t_srce: Any, glt: int) -> int:
    t_val = _require_exact_int(t_srce, "sequential t_srce")
    if t_val < 0 or t_val >= glt:
        raise ValueError(f"sequential t_srce={t_val} out of physical bounds [0, {glt})")
    return t_val


def sequential12(
    propag_field: LatticePropagator,
    t_srce: int,
) -> LatticePropagator:
    """Keep only global time slice `t_srce` (in [0, GLt)) of `propag_field` and zero all others."""
    li = propag_field.latt_info
    t_target = _validate_sequential_t(t_srce, li.GLt)
    ct = li.grid_coord[3]
    t_start, t_end = ct * li.Lt, (ct + 1) * li.Lt

    out = LatticePropagator(li)
    if t_start <= t_target < t_end:
        t_loc = t_target - t_start
        raw_in = _to_numpy_internal(propag_field.data)
        raw_out = _to_numpy_internal(out.data)
        raw_out[:, t_loc, :, :, :] = raw_in[:, t_loc, :, :, :]
    return out


def sequential(
    fermion_field: LatticeFermion,
    t_srce: int,
) -> LatticeFermion:
    li = fermion_field.latt_info
    t_target = _validate_sequential_t(t_srce, li.GLt)
    ct = li.grid_coord[3]
    t_start, t_end = ct * li.Lt, (ct + 1) * li.Lt

    out = LatticeFermion(li)
    if t_start <= t_target < t_end:
        t_loc = t_target - t_start
        raw_in = _to_numpy_internal(fermion_field.data)
        raw_out = _to_numpy_internal(out.data)
        raw_out[:, t_loc, :, :, :] = raw_in[:, t_loc, :, :, :]
    return out


def sequential3(
    propag_field: LatticeStaggeredPropagator,
    t_srce: int,
) -> LatticeStaggeredPropagator:
    li = propag_field.latt_info
    t_target = _validate_sequential_t(t_srce, li.GLt)
    ct = li.grid_coord[3]
    t_start, t_end = ct * li.Lt, (ct + 1) * li.Lt

    out = LatticeStaggeredPropagator(li)
    if t_start <= t_target < t_end:
        t_loc = t_target - t_start
        raw_in = _to_numpy_internal(propag_field.data)
        raw_out = _to_numpy_internal(out.data)
        raw_out[:, t_loc, :, :, :] = raw_in[:, t_loc, :, :, :]
    return out


def gaussianSmear(
    src: Union[LatticePropagator, LatticeFermion],
    gauge: LatticeGauge,
    rho: float,
    n_steps: int,
) -> Union[LatticePropagator, LatticeFermion]:
    """Apply genuine 3D gauge-covariant Wuppertal/Gaussian smearing with full multi-rank spatial halos."""
    li = src.latt_info
    u_canon = gauge._get_canonical_u_lexico()
    src_local_lex = lexico_from_eo(_to_numpy_internal(src.data), tzyx_start=0)
    if STATE.mpi_size > 1:
        src_global_lex = _gather_field_to_all(li, src_local_lex)
        smeared_global = gaussian_smear_lexico(u_canon, src_global_lex, float(rho), int(n_steps))
        smeared_local = _slice_global_to_rank(li, smeared_global)
    else:
        smeared_local = gaussian_smear_lexico(u_canon, src_local_lex, float(rho), int(n_steps))
    eo = eo_from_lexico(smeared_local, tzyx_start=0)
    if isinstance(src, LatticePropagator):
        return LatticePropagator(li, eo)
    return LatticeFermion(li, eo)
