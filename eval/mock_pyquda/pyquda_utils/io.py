"""Mock pyquda_utils.io gauge readers with strict format validation and readNPYGauge."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from _physics import (
    LIME_MAGIC,
    _real_isfile,
    eo_from_lexico,
    generate_su3_gauge_lexico,
    lexico_from_eo,
    parse_qio_gauge_seed,
)
from _state import STATE
from .core import LatticeGauge, LatticeInfo

_LATT_HINT_RE = re.compile(r"_L(\d+)x(\d+)")


def _infer_latt_size(filename: str) -> list:
    if STATE.latt_size is not None:
        return list(STATE.latt_size)
    m = _LATT_HINT_RE.search(filename)
    if m:
        ls = int(m.group(1))
        lt = int(m.group(2))
        return [ls, ls, ls, lt]
    return [24, 24, 24, 72]


def readChromaQIOGauge(
    filename: str,
    checksum: bool = True,
    reunitarize_sigma: float = 5e-7,
    latt_info: Optional[LatticeInfo] = None,
) -> LatticeGauge:
    """Read (emulate) a Chroma QIO / LIME gauge configuration with strict path & format validation."""
    STATE.record_audit_gauge_path(filename)
    seed = parse_qio_gauge_seed(filename)
    if latt_info is None:
        latt_info = LatticeInfo(_infer_latt_size(filename), t_boundary=-1, anisotropy=1.0)
    u_lex = generate_su3_gauge_lexico(latt_info._emu_global_size, seed=seed)
    return LatticeGauge(
        latt_info,
        _seed=seed,
        _u_lexico=u_lex,
        _origin_gauge_paths=(str(filename),),
    )


readQIOGauge = readChromaQIOGauge


def readNPYGauge(
    filename: str,
    latt_info: Optional[LatticeInfo] = None,
) -> LatticeGauge:
    """Read a real NumPy .npy gauge array of shape (4, Lt, Lz, Ly, Lx, 3, 3) or (4, 2, Lt, Lz, Ly, Lx//2, 3, 3)."""
    p = Path(filename)
    if not p.is_file():
        raise FileNotFoundError(f"NPY gauge file not found: {filename}")
    STATE.record_audit_gauge_path(str(p))
    try:
        resolved_p = os.path.realpath(os.path.abspath(str(p)))
    except Exception:
        resolved_p = str(p)
    origins = tuple(
        STATE.audit_derived_gauges.get(
            resolved_p,
            STATE.audit_derived_gauges.get(str(p), (str(p),)),
        )
    )
    arr = np.load(p, allow_pickle=False)
    if arr.ndim == 7 and arr.shape[0] == 4 and arr.shape[-2:] == (3, 3):
        _, lt, lz, ly, lx, _, _ = arr.shape
        if latt_info is None:
            latt_info = LatticeInfo([lx, ly, lz, lt], t_boundary=-1, anisotropy=1.0)
        return LatticeGauge(
            latt_info,
            _u_lexico=np.asarray(arr, dtype=np.complex128),
            _origin_gauge_paths=origins,
        )
    if arr.ndim == 8 and arr.shape[0] == 4 and arr.shape[1] == 2 and arr.shape[-2:] == (3, 3):
        _, _, lt, lz, ly, lxh, _, _ = arr.shape
        u_lex = lexico_from_eo(np.asarray(arr, dtype=np.complex128), tzyx_start=1)
        if latt_info is None:
            latt_info = LatticeInfo([lxh * 2, ly, lz, lt], t_boundary=-1, anisotropy=1.0)
        return LatticeGauge(
            latt_info,
            _u_lexico=u_lex,
            _origin_gauge_paths=origins,
        )
    raise ValueError(
        f"Invalid NPY gauge array shape {arr.shape}; expected (4, Lt, Lz, Ly, Lx, 3, 3) "
        "or (4, 2, Lt, Lz, Ly, Lx//2, 3, 3)"
    )


def writeNPYGauge(filename: str, gauge: LatticeGauge) -> None:
    """Collectively canonicalize a LatticeGauge across all ranks, then write .npy on rank 0."""
    u_lex = gauge._get_canonical_u_lexico()
    STATE.record_audit_derived_gauge(filename, getattr(gauge, "_origin_gauge_paths", ()))
    if STATE.mpi_rank == 0:
        np.save(filename, u_lex)


def _reject_format_mismatch(reader_name: str, filename: str, expected_desc: str) -> None:
    norm = os.path.normpath(os.fspath(filename))
    if not _real_isfile(norm):
        raise FileNotFoundError(f"{reader_name}: gauge file not found: {filename}")
    raw = Path(norm).read_bytes()
    if raw[:4] == LIME_MAGIC or norm.endswith(".lime"):
        raise ValueError(
            f"{reader_name} cannot read Chroma QIO / LIME file {filename!r} (expected {expected_desc}); "
            "use io.readChromaQIOGauge() instead."
        )
    raise NotImplementedError(
        f"{reader_name} is not supported for {filename!r} in the CPU mock (use readChromaQIOGauge or readNPYGauge)."
    )


def readMILCGauge(filename: str, **kwargs: object) -> LatticeGauge:
    _reject_format_mismatch("readMILCGauge", filename, "MILC binary format")
    raise AssertionError("unreachable")


def readNERSCGauge(filename: str, **kwargs: object) -> LatticeGauge:
    _reject_format_mismatch("readNERSCGauge", filename, "NERSC ASCII-header format")
    raise AssertionError("unreachable")


def readKYUGauge(filename: str, latt_size: Optional[Sequence[int]] = None, **kwargs: object) -> LatticeGauge:
    _reject_format_mismatch("readKYUGauge", filename, "KYU binary format")
    raise AssertionError("unreachable")
