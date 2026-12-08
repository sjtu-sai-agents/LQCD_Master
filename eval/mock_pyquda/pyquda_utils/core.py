"""Mock pyquda_utils.core with unified canonical gauge fields, exact Dirac solvers, and MPI gather."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import cupy as cp

from _physics import (
    ape_smear_lexico,
    compute_plaquette,
    compute_wilson_loop_lexico,
    cov_dev_fermion_lexico,
    eo_from_lexico,
    hyp_smear_lexico,
    lexico_from_eo,
    project_su3,
    solve_clover_dirac,
    stout_smear_lexico,
)
from _state import STATE
from pyquda import (
    getArrayBackend,
    getArrayBackendTarget,
    getArrayDevice,
    getGridCoord,
    getGridMap,
    getGridSize,
    getLogger,
    getMPIComm,
    getMPIRank,
    getMPISize,
    getSublatticeSize,
    init,
    initDevice,
    initGrid,
    isDeviceInitialized,
    isGridInitialized,
    isQUDAInitialized,
    setLoggerLevel,
)
from pyquda_comm.field import cb2, evenodd, lexico

# Standard Lattice QCD constants
Nd: int = 4
Ns: int = 4
Nc: int = 3


class Direction(int):
    """PyQUDA direction enum integer: X=0, Y=1, Z=2, T=3; -X=4, -Y=5, -Z=6, -T=7."""

    def __neg__(self) -> "Direction":
        v = int(self)
        if 0 <= v < 4:
            return Direction(v + 4)
        if 4 <= v < 8:
            return Direction(v - 4)
        return Direction(-v)

    def __pos__(self) -> "Direction":
        return self


X = Direction(0)
Y = Direction(1)
Z = Direction(2)
T = Direction(3)


def _to_backend(arr: np.ndarray, backend: Optional[str] = None) -> Any:
    b = STATE.backend if backend is None else backend
    if b == "cupy":
        return cp._from_numpy(np.array(arr, copy=True))
    return np.asarray(arr)


def _to_numpy_internal(arr: Any) -> np.ndarray:
    if isinstance(arr, cp.ndarray):
        return arr._data
    return np.asarray(arr)


class LatticeInfo:
    """Lattice geometry descriptor supporting exact temporal extent and unified spatial emulation."""

    def __init__(
        self,
        latt_size: Sequence[int],
        t_boundary: int = 1,
        anisotropy: float = 1.0,
        Ns: int = 4,
        Nc: int = 3,
    ) -> None:
        gsize = [int(v) for v in latt_size]
        if len(gsize) != 4:
            raise ValueError(f"latt_size must have length 4, got {gsize}")
        if any(v <= 0 for v in gsize):
            raise ValueError(f"latt_size entries must be positive, got {gsize}")

        self.global_size: List[int] = gsize
        self.GLx, self.GLy, self.GLz, self.GLt = gsize
        self.global_volume: int = self.GLx * self.GLy * self.GLz * self.GLt

        self.grid_size: List[int] = list(STATE.grid_size)
        self.grid_coord: List[int] = list(STATE.grid_coord)
        gx, gy, gz, gt = self.grid_size
        for d, (L, g) in enumerate(zip(gsize, self.grid_size)):
            if L % g != 0:
                raise ValueError(f"Lattice size {gsize} is not divisible by grid {self.grid_size} along axis {d}")
        if (gsize[0] // gx) % 2 != 0:
            raise ValueError(
                f"Local Lx={gsize[0] // gx} (latt_size={gsize}, grid_size={self.grid_size}) must be even "
                "for PyQUDA even-odd checkerboard layout."
            )

        STATE.record_audit_latt_size(gsize)

        # True local size for full-volume gauge expectations (e.g. wilson_loop reshape)
        self._true_local_size: List[int] = [
            self.GLx // gx,
            self.GLy // gy,
            self.GLz // gz,
            self.GLt // gt,
        ]

        # Unified canonical spatial dims (equals global_size[:3] when small/unreduced)
        lx_e, ly_e, lz_e = STATE.emulated_spatial_for(gsize)
        self._emu_global_size: List[int] = [lx_e, ly_e, lz_e, self.GLt]
        self.Lx: int = lx_e // gx
        self.Ly: int = ly_e // gy
        self.Lz: int = lz_e // gz
        self.Lt: int = self.GLt // gt
        self.size: List[int] = [self.Lx, self.Ly, self.Lz, self.Lt]
        self.volume: int = self.Lx * self.Ly * self.Lz * self.Lt

        self.t_boundary: int = int(t_boundary)
        self.anisotropy: float = float(anisotropy)
        self.Nd: int = 4
        self.Ns: int = int(Ns)
        self.Nc: int = int(Nc)

    def lexico(self, data: Any, multi: bool = False, backend: str = "numpy") -> Any:
        raw = _to_numpy_internal(data)
        start = 1 if multi else 0
        out = lexico_from_eo(raw, tzyx_start=start)
        return _to_backend(out, backend=backend)

    def evenodd(self, data: Any, multi: bool = False, backend: str = "numpy") -> Any:
        raw = _to_numpy_internal(data)
        start = 1 if multi else 0
        out = eo_from_lexico(raw, tzyx_start=start)
        return _to_backend(out, backend=backend)


LaplaceLatticeInfo = LatticeInfo


# ---------------------------------------------------------------------------
# Base Field Classes
# ---------------------------------------------------------------------------

class _BaseField:
    _TZYX_START: int = 0

    def __init__(self, latt_info: LatticeInfo, data: np.ndarray, location: str = "cupy") -> None:
        self.latt_info = latt_info
        self.location = location if STATE.backend == "cupy" else "numpy"
        self._data: Any = _to_backend(data, backend=self.location)

    @property
    def data(self) -> Any:
        return self._data

    @data.setter
    def data(self, value: Any) -> None:
        if self.location == "cupy":
            self._data = cp.asarray(value)
        else:
            self._data = np.array(_to_numpy_internal(value), copy=True)

    @property
    def even(self) -> Any:
        return self._data[0] if self._TZYX_START == 0 else self._data[:, 0]

    @property
    def odd(self) -> Any:
        return self._data[1] if self._TZYX_START == 0 else self._data[:, 1]

    def toDevice(self) -> None:
        if STATE.backend == "cupy":
            self.location = "cupy"
            self._data = cp.asarray(self._data)

    def toHost(self) -> None:
        self.location = "numpy"
        self._data = _to_numpy_internal(self._data).copy()

    def getHost(self) -> np.ndarray:
        return _to_numpy_internal(self._data).copy()

    def lexico(self, force_numpy: bool = False) -> Any:
        raw = _to_numpy_internal(self._data)
        lex = lexico_from_eo(raw, tzyx_start=self._TZYX_START)
        if force_numpy or self.location == "numpy":
            return lex
        return cp._from_numpy(lex)

    def copy(self) -> Any:
        cls = type(self)
        obj = cls.__new__(cls)
        obj.latt_info = self.latt_info
        obj.location = self.location
        obj._data = self._data.copy()
        return obj

    def shift(self, n: int, mu: int) -> Any:
        """Shift field by `n` sites along direction `mu` (0..3 for +x,+y,+z,+t; 4..7 for -x..-t).

        Matches PyQUDA convention: `field.shift(n, mu)(x) = field(x + n * hat{mu})` (multi-rank MPI safe).
        """
        d = int(mu)
        step = int(n)
        if 4 <= d < 8:
            axis_mu = d - 4
            step = -step
        elif 0 <= d < 4:
            axis_mu = d
        else:
            raise ValueError(f"Invalid shift direction {mu!r}; expected 0..7")

        local_lex = lexico_from_eo(_to_numpy_internal(self._data), tzyx_start=self._TZYX_START)
        lex_axis = self._TZYX_START + (3 - axis_mu)

        if self.latt_info.grid_size[axis_mu] > 1 and STATE.mpi_size > 1:
            if self._TZYX_START == 0:
                glob = _gather_field_to_all(self.latt_info, local_lex)
                shifted_glob = np.roll(glob, -step, axis=lex_axis)
                shifted_local = _slice_global_to_rank(self.latt_info, shifted_glob)
            else:
                glob = _gather_multi_field_to_all(self.latt_info, local_lex)
                shifted_glob = np.roll(glob, -step, axis=lex_axis)
                shifted_local = _slice_global_multi_to_rank(self.latt_info, shifted_glob)
        else:
            shifted_local = np.roll(local_lex, -step, axis=lex_axis)

        eo = eo_from_lexico(shifted_local, tzyx_start=self._TZYX_START)
        out = self.copy()
        out._data = _to_backend(eo, backend=self.location)
        return out

    def norm2(self, all_reduce: bool = True) -> float:
        raw = _to_numpy_internal(self._data)
        local_n2 = float(np.sum(np.abs(raw) ** 2))
        if all_reduce and STATE.mpi_size > 1:
            parts = STATE.allgather_arrays({"n2": np.array([local_n2], dtype=np.float64)})
            return float(sum(float(p["n2"][0]) for p in parts))
        return local_n2

    def _binary_op(self, other: Any, op: Any) -> Any:
        rhs = other._data if isinstance(other, _BaseField) else other
        out = self.copy()
        out._data = op(self._data, rhs)
        return out

    def __add__(self, other: Any) -> Any:
        return self._binary_op(other, lambda a, b: a + b)

    def __sub__(self, other: Any) -> Any:
        return self._binary_op(other, lambda a, b: a - b)

    def __mul__(self, other: Any) -> Any:
        return self._binary_op(other, lambda a, b: a * b)

    def __rmul__(self, other: Any) -> Any:
        out = self.copy()
        out._data = other * self._data
        return out

    def __truediv__(self, other: Any) -> Any:
        return self._binary_op(other, lambda a, b: a / b)

    def __neg__(self) -> Any:
        out = self.copy()
        out._data = -self._data
        return out


class LatticeComplex(_BaseField):
    def __init__(self, latt_info: LatticeInfo, value: Optional[Any] = None) -> None:
        shape = (2, latt_info.Lt, latt_info.Lz, latt_info.Ly, latt_info.Lx // 2)
        arr = np.zeros(shape, dtype=np.complex128) if value is None else _to_numpy_internal(value).astype(np.complex128)
        super().__init__(latt_info, arr, location=STATE.backend)


class LatticeReal(_BaseField):
    def __init__(self, latt_info: LatticeInfo, value: Optional[Any] = None) -> None:
        shape = (2, latt_info.Lt, latt_info.Lz, latt_info.Ly, latt_info.Lx // 2)
        arr = np.zeros(shape, dtype=np.float64) if value is None else _to_numpy_internal(value).astype(np.float64)
        super().__init__(latt_info, arr, location=STATE.backend)


class LatticeInt(_BaseField):
    def __init__(self, latt_info: LatticeInfo, value: Optional[Any] = None) -> None:
        shape = (2, latt_info.Lt, latt_info.Lz, latt_info.Ly, latt_info.Lx // 2)
        arr = np.zeros(shape, dtype=np.int32) if value is None else _to_numpy_internal(value).astype(np.int32)
        super().__init__(latt_info, arr, location=STATE.backend)


class LatticeLink(_BaseField):
    """Single SU(3) link field of shape (2, Lt, Lz, Ly, Lx//2, 3, 3)."""

    def __init__(self, latt_info: LatticeInfo, value: Optional[Any] = None) -> None:
        if value is None:
            shape = (2, latt_info.Lt, latt_info.Lz, latt_info.Ly, latt_info.Lx // 2, Nc, Nc)
            arr = np.broadcast_to(np.eye(Nc, dtype=np.complex128), shape).copy()
        else:
            arr = _to_numpy_internal(value).astype(np.complex128, copy=False)
        super().__init__(latt_info, arr, location=STATE.backend)


class LatticeFermion(_BaseField):
    """Spin-color fermion field of shape (2, Lt, Lz, Ly, Lx//2, Ns, Nc)."""

    def __init__(self, latt_info: LatticeInfo, value: Optional[Any] = None) -> None:
        shape = (2, latt_info.Lt, latt_info.Lz, latt_info.Ly, latt_info.Lx // 2, Ns, Nc)
        arr = np.zeros(shape, dtype=np.complex128) if value is None else _to_numpy_internal(value).astype(np.complex128)
        super().__init__(latt_info, arr, location=STATE.backend)


class LatticeStaggeredFermion(_BaseField):
    """Color-only staggered fermion field of shape (2, Lt, Lz, Ly, Lx//2, Nc)."""

    def __init__(self, latt_info: LatticeInfo, value: Optional[Any] = None) -> None:
        shape = (2, latt_info.Lt, latt_info.Lz, latt_info.Ly, latt_info.Lx // 2, Nc)
        arr = np.zeros(shape, dtype=np.complex128) if value is None else _to_numpy_internal(value).astype(np.complex128)
        super().__init__(latt_info, arr, location=STATE.backend)


class MultiLatticeFermion:
    def __init__(self, latt_info: LatticeInfo, L5: int) -> None:
        self.latt_info = latt_info
        self.L5 = int(L5)
        self._items = [LatticeFermion(latt_info) for _ in range(self.L5)]

    def __getitem__(self, idx: int) -> LatticeFermion:
        return self._items[idx]

    def __setitem__(self, idx: int, val: LatticeFermion) -> None:
        self._items[idx] = val

    def __len__(self) -> int:
        return self.L5


class LatticePropagator(_BaseField):
    """12x12 spin-color propagator of shape (2, Lt, Lz, Ly, Lx//2, Ns, Ns, Nc, Nc)."""

    def __init__(self, latt_info: LatticeInfo, value: Optional[Any] = None) -> None:
        shape = (2, latt_info.Lt, latt_info.Lz, latt_info.Ly, latt_info.Lx // 2, Ns, Ns, Nc, Nc)
        if value is None:
            arr = np.zeros(shape, dtype=np.complex128)
        else:
            arr = _to_numpy_internal(value).astype(np.complex128, copy=False)
        super().__init__(latt_info, arr, location=STATE.backend)

    def getFermion(self, spin: int, color: int) -> LatticeFermion:
        raw = _to_numpy_internal(self._data)
        f_arr = raw[:, :, :, :, :, :, int(spin), :, int(color)].copy()
        return LatticeFermion(self.latt_info, f_arr)

    def setFermion(self, fermion: LatticeFermion, spin: int, color: int) -> None:
        f_raw = _to_numpy_internal(fermion.data)
        raw = _to_numpy_internal(self._data)
        raw[:, :, :, :, :, :, int(spin), :, int(color)] = f_raw


class LatticeStaggeredPropagator(_BaseField):
    """3x3 color staggered propagator of shape (2, Lt, Lz, Ly, Lx//2, Nc, Nc)."""

    def __init__(self, latt_info: LatticeInfo, value: Optional[Any] = None) -> None:
        shape = (2, latt_info.Lt, latt_info.Lz, latt_info.Ly, latt_info.Lx // 2, Nc, Nc)
        if value is None:
            arr = np.zeros(shape, dtype=np.complex128)
        else:
            arr = _to_numpy_internal(value).astype(np.complex128, copy=False)
        super().__init__(latt_info, arr, location=STATE.backend)

    def getFermion(self, color: int) -> LatticeStaggeredFermion:
        raw = _to_numpy_internal(self._data)
        f_arr = raw[:, :, :, :, :, :, int(color)].copy()
        return LatticeStaggeredFermion(self.latt_info, f_arr)

    def setFermion(self, fermion: LatticeStaggeredFermion, color: int) -> None:
        f_raw = _to_numpy_internal(fermion.data)
        raw = _to_numpy_internal(self._data)
        raw[:, :, :, :, :, :, int(color)] = f_raw


# ---------------------------------------------------------------------------
# PureGauge Handle (for gauge.use() and gauge.pure_gauge.covDev)
# ---------------------------------------------------------------------------

class _PureGaugeHandle:
    """Loaded pure-gauge context exposing covDev(fermion, direction)."""

    def __init__(self, gauge: Optional["LatticeGauge"] = None) -> None:
        self._gauge: Optional["LatticeGauge"] = gauge

    def loadGauge(self, gauge: "LatticeGauge") -> None:
        self._gauge = gauge

    def freeGauge(self) -> None:
        self._gauge = None

    def covDev(self, fermion: LatticeFermion, covdev_mu: int) -> LatticeFermion:
        if self._gauge is None:
            raise RuntimeError("No gauge field loaded into pure_gauge before covDev()")
        return self._gauge._cov_dev_impl(fermion, covdev_mu)


# ---------------------------------------------------------------------------
# LatticeGauge — Single Unified Canonical Link Field (Synced with gauge.data)
# ---------------------------------------------------------------------------

class LatticeGauge(_BaseField):
    """4D SU(3) gauge field where Wilson loops, plaquettes, covDev, and Dirac solves
    ALL read from the single canonical link field synchronized with `gauge.data`."""

    _TZYX_START: int = 1

    def __init__(
        self,
        latt_info: LatticeInfo,
        value: Optional[Any] = None,
        *,
        _seed: Optional[int] = None,
        _u_lexico: Optional[np.ndarray] = None,
        _origin_gauge_paths: Optional[Sequence[str]] = None,
    ) -> None:
        self._seed: Optional[int] = _seed
        self._origin_gauge_paths: Tuple[str, ...] = tuple(str(p) for p in (_origin_gauge_paths or ()))
        self.pure_gauge: Optional[_PureGaugeHandle] = None

        lx_e, ly_e, lz_e, glt = latt_info._emu_global_size
        if _u_lexico is not None:
            u_lex = np.asarray(_u_lexico, dtype=np.complex128).copy()
            if u_lex.shape != (4, glt, lz_e, ly_e, lx_e, Nc, Nc):
                # Allow exact full physical shape when unreduced or explicit array supplied
                expected_local = (4, latt_info.Lt, latt_info.Lz, latt_info.Ly, latt_info.Lx, Nc, Nc)
                if u_lex.shape == expected_local and STATE.mpi_size == 1:
                    pass
                else:
                    raise ValueError(
                        f"Gauge lexicographic array shape {u_lex.shape} incompatible with {(4, glt, lz_e, ly_e, lx_e, Nc, Nc)}"
                    )
            self._u_lexico: Optional[np.ndarray] = u_lex
            local_eo = self._extract_local_eo(latt_info, u_lex)
        elif value is not None:
            raw = _to_numpy_internal(value).astype(np.complex128, copy=True)
            local_eo = raw
            if STATE.mpi_size <= 1:
                self._u_lexico = lexico_from_eo(raw, tzyx_start=1)
            else:
                self._u_lexico = None
        else:
            I3 = np.eye(Nc, dtype=np.complex128)
            self._u_lexico = np.broadcast_to(I3, (4, glt, lz_e, ly_e, lx_e, Nc, Nc)).copy()
            local_eo = self._extract_local_eo(latt_info, self._u_lexico)

        self._synced_local_eo: np.ndarray = local_eo.copy()
        # Starts on host when constructed/read from disk; scripts typically call .toDevice().
        super().__init__(latt_info, local_eo, location="numpy")

    @property
    def data(self) -> Any:
        return self._data

    @data.setter
    def data(self, value: Any) -> None:
        if self.location == "cupy":
            self._data = cp.asarray(value)
        else:
            self._data = np.array(_to_numpy_internal(value), copy=True)
        # Invalidate cached global view so next observable/solve reads the updated public data
        self._u_lexico = None

    @staticmethod
    def _extract_local_eo(latt_info: LatticeInfo, u_lexico: np.ndarray) -> np.ndarray:
        cx, cy, cz, ct = latt_info.grid_coord
        t0, t1 = ct * latt_info.Lt, (ct + 1) * latt_info.Lt
        z0, z1 = cz * latt_info.Lz, (cz + 1) * latt_info.Lz
        y0, y1 = cy * latt_info.Ly, (cy + 1) * latt_info.Ly
        x0, x1 = cx * latt_info.Lx, (cx + 1) * latt_info.Lx
        sub = u_lexico[:, t0:t1, z0:z1, y0:y1, x0:x1]
        return eo_from_lexico(sub, tzyx_start=1)

    def _sync_local_data_from_global(self, u_lexico: np.ndarray) -> None:
        self._u_lexico = u_lexico
        local_eo = self._extract_local_eo(self.latt_info, u_lexico)
        self._synced_local_eo = local_eo.copy()
        self._data = _to_backend(local_eo, backend=self.location)

    def _get_canonical_u_lexico(self) -> np.ndarray:
        """Return the canonical global (4, GLt, Lz_e, Ly_e, Lx_e, 3, 3) link field,
        automatically reflecting any writes or in-place mutations to `gauge.data`."""
        cur_local_eo = _to_numpy_internal(self._data)
        if STATE.mpi_size <= 1:
            u_lex = lexico_from_eo(cur_local_eo, tzyx_start=1)
            self._u_lexico = u_lex
            self._synced_local_eo = cur_local_eo.copy()
            return u_lex

        # Multi-rank collective dirty-flag agreement: NEVER let ranks diverge into asymmetric allgather!
        local_dirty = (
            self._u_lexico is None
            or not np.array_equal(cur_local_eo, self._synced_local_eo)
        )
        dirty_flags = STATE.allgather_objects(local_dirty)
        if not any(dirty_flags) and self._u_lexico is not None:
            return self._u_lexico

        # At least one rank modified its local slice (or gauge was constructed from local value):
        # ALL ranks collectively allgather the canonical global field.
        local_lex = lexico_from_eo(cur_local_eo, tzyx_start=1)
        u_lex = _gather_multi_field_to_all(self.latt_info, local_lex)
        self._u_lexico = u_lex
        self._synced_local_eo = cur_local_eo.copy()
        return u_lex

    def copy(self) -> "LatticeGauge":
        obj = LatticeGauge.__new__(LatticeGauge)
        obj.latt_info = self.latt_info
        obj.location = self.location
        obj._data = self._data.copy()
        obj._seed = self._seed
        obj._origin_gauge_paths = tuple(getattr(self, "_origin_gauge_paths", ()))
        obj._u_lexico = None if self._u_lexico is None else self._u_lexico.copy()
        obj._synced_local_eo = self._synced_local_eo.copy()
        obj.pure_gauge = None
        return obj

    def stoutSmear(
        self,
        n_steps: int,
        rho: float,
        dir_ignore: int = 4,
        compute_plaquette: bool = False,
        compute_qcharge: bool = False,
    ) -> None:
        """In-place Morningstar-Peardon SU(3) stout smearing on canonical links."""
        u_cur = self._get_canonical_u_lexico()
        u_new = stout_smear_lexico(u_cur, int(n_steps), float(rho), int(dir_ignore))
        self._sync_local_data_from_global(u_new)

    def apeSmear(
        self,
        n_steps: int,
        alpha: float,
        dir_ignore: int = 4,
        compute_plaquette: bool = False,
        compute_qcharge: bool = False,
    ) -> None:
        """In-place SU(3)-projected APE smearing (distinct from stout)."""
        u_cur = self._get_canonical_u_lexico()
        u_new = ape_smear_lexico(u_cur, int(n_steps), float(alpha), int(dir_ignore))
        self._sync_local_data_from_global(u_new)

    def hypSmear(
        self,
        n_steps: int,
        alpha1: float,
        alpha2: float,
        alpha3: float,
        dir_ignore: int = 4,
        compute_plaquette: bool = False,
        compute_qcharge: bool = False,
    ) -> None:
        """In-place genuine 3-level HYP smearing honoring (alpha1, alpha2, alpha3)."""
        u_cur = self._get_canonical_u_lexico()
        u_new = hyp_smear_lexico(
            u_cur,
            int(n_steps),
            float(alpha1),
            float(alpha2),
            float(alpha3),
            int(dir_ignore),
        )
        self._sync_local_data_from_global(u_new)

    def projectSU3(self, tol: float = 1e-14) -> None:
        u_cur = self._get_canonical_u_lexico()
        self._sync_local_data_from_global(project_su3(u_cur))

    def plaquette(self) -> Tuple[float, float, float]:
        return compute_plaquette(self._get_canonical_u_lexico())

    def loop(
        self,
        paths: Sequence[Sequence[Sequence[int]]],
        coeff: Sequence[float],
    ) -> List[LatticeLink]:
        """Compute 4 groups of closed Wilson loops directly from the canonical link field.

        Enforces PyQUDA's exact 4-group requirement (`len(paths) == 4` and `len(coeff) == 4`).
        Returns LatticeLink objects matching full local shape `(2, Lt_loc, GLz//gz, GLy//gy, GLx//gx//2, 3, 3)`.
        """
        if len(paths) != 4:
            raise IndexError(
                f"gauge.loop() requires exactly 4 outer path groups, got {len(paths)}"
            )
        if len(coeff) != 4:
            raise IndexError(
                f"gauge.loop() requires exactly 4 weights matching the 4 path groups, got {len(coeff)}"
            )

        u_canon = self._get_canonical_u_lexico()
        _, glt, tz, ty, tx, _, _ = u_canon.shape
        cx, cy, cz, ct = self.latt_info.grid_coord
        lx_loc, ly_loc, lz_loc, lt_loc = self.latt_info._true_local_size
        t0, t1 = ct * lt_loc, (ct + 1) * lt_loc
        z0_e, z1_e = cz * self.latt_info.Lz, (cz + 1) * self.latt_info.Lz
        y0_e, y1_e = cy * self.latt_info.Ly, (cy + 1) * self.latt_info.Ly
        x0_e, x1_e = cx * self.latt_info.Lx, (cx + 1) * self.latt_info.Lx

        rep_z = lz_loc // self.latt_info.Lz
        rep_y = ly_loc // self.latt_info.Ly
        rep_x = lx_loc // self.latt_info.Lx
        if (
            rep_z * self.latt_info.Lz != lz_loc
            or rep_y * self.latt_info.Ly != ly_loc
            or rep_x * self.latt_info.Lx != lx_loc
        ):
            raise RuntimeError(
                f"Canonical spatial block ({self.latt_info.Lx},{self.latt_info.Ly},{self.latt_info.Lz}) "
                f"does not divide local size ({lx_loc},{ly_loc},{lz_loc})"
            )

        eo_shape = (2, lt_loc, lz_loc, ly_loc, lx_loc // 2, Nc, Nc)
        results: List[LatticeLink] = []
        for group_paths, weight in zip(paths, coeff):
            w_val = float(weight)
            if w_val == 0.0 or len(group_paths) == 0:
                results.append(LatticeLink(self.latt_info, np.zeros(eo_shape, dtype=np.complex128)))
                continue
            acc_glob: Optional[np.ndarray] = None
            for p in group_paths:
                W_p = compute_wilson_loop_lexico(u_canon, p)
                acc_glob = W_p if acc_glob is None else (acc_glob + W_p)
            assert acc_glob is not None
            acc_rank = (w_val * acc_glob[t0:t1, z0_e:z1_e, y0_e:y1_e, x0_e:x1_e]).copy()
            if rep_z == 1 and rep_y == 1 and rep_x == 1:
                full_rank = acc_rank
            else:
                full_rank = np.tile(acc_rank, (1, rep_z, rep_y, rep_x, 1, 1))
            eo = eo_from_lexico(full_rank, tzyx_start=0)
            results.append(LatticeLink(self.latt_info, eo))
        return results

    def loopTrace(self, loops: Sequence[Sequence[int]]) -> np.ndarray:
        """Return complex128 array of volume-summed traces sum_x Tr W(x) per PyQUDA Documentation."""
        u_canon = self._get_canonical_u_lexico()
        _, glt, lz_e, ly_e, lx_e, _, _ = u_canon.shape
        vol_scale = float(self.latt_info.global_volume) / float(glt * lz_e * ly_e * lx_e)
        out = []
        for p in loops:
            W = compute_wilson_loop_lexico(u_canon, p)
            out.append(complex(np.sum(np.trace(W, axis1=-2, axis2=-1))) * vol_scale)
        return np.asarray(out, dtype=np.complex128)

    def ensurePureGauge(self) -> None:
        if self.pure_gauge is None:
            self.pure_gauge = _PureGaugeHandle(self)

    @contextmanager
    def use(self) -> Iterator[_PureGaugeHandle]:
        """Context manager for covDev operations. Mutually exclusive with dirac.useGauge()."""
        STATE.enter_gauge_context("gauge.use()")
        handle = _PureGaugeHandle(self)
        try:
            yield handle
        finally:
            handle.freeGauge()
            STATE.exit_gauge_context("gauge.use()")

    def _cov_dev_impl(self, fermion: LatticeFermion, covdev_mu: int) -> LatticeFermion:
        d = int(covdev_mu)
        mu = d if d < 4 else d - 4
        if not (0 <= mu < 4):
            raise ValueError(f"Invalid covDev direction: {covdev_mu!r}")

        u_canon = self._get_canonical_u_lexico()
        f_local_lex = lexico_from_eo(_to_numpy_internal(fermion.data), tzyx_start=0)
        if self.latt_info.grid_size[mu] > 1 and STATE.mpi_size > 1:
            f_glob = _gather_field_to_all(self.latt_info, f_local_lex)
            shifted_glob = cov_dev_fermion_lexico(u_canon, f_glob, d)
            shifted_local = _slice_global_to_rank(self.latt_info, shifted_glob)
        else:
            cx, cy, cz, ct = self.latt_info.grid_coord
            t0, t1 = ct * self.latt_info.Lt, (ct + 1) * self.latt_info.Lt
            z0, z1 = cz * self.latt_info.Lz, (cz + 1) * self.latt_info.Lz
            y0, y1 = cy * self.latt_info.Ly, (cy + 1) * self.latt_info.Ly
            x0, x1 = cx * self.latt_info.Lx, (cx + 1) * self.latt_info.Lx
            u_local = u_canon[:, t0:t1, z0:z1, y0:y1, x0:x1]
            shifted_local = cov_dev_fermion_lexico(u_local, f_local_lex, d)

        eo = eo_from_lexico(shifted_local, tzyx_start=0)
        return LatticeFermion(self.latt_info, eo)

    def covDev(self, fermion: LatticeFermion, covdev_mu: int) -> LatticeFermion:
        return self._cov_dev_impl(fermion, covdev_mu)


# ---------------------------------------------------------------------------
# Internal Global Field Gather / Slice Helpers for Multi-Rank Operations
# ---------------------------------------------------------------------------

def _assemble_global_field(
    latt_info: LatticeInfo,
    rank_payloads: List[Dict[str, np.ndarray]],
    key: str,
) -> np.ndarray:
    sample = rank_payloads[0][key]
    trail = sample.shape[4:]
    lx_e, ly_e, lz_e, glt = latt_info._emu_global_size
    out = np.empty((glt, lz_e, ly_e, lx_e) + trail, dtype=sample.dtype)
    for item in rank_payloads:
        cx, cy, cz, ct = [int(v) for v in item["coord"]]
        t0, t1 = ct * latt_info.Lt, (ct + 1) * latt_info.Lt
        z0, z1 = cz * latt_info.Lz, (cz + 1) * latt_info.Lz
        y0, y1 = cy * latt_info.Ly, (cy + 1) * latt_info.Ly
        x0, x1 = cx * latt_info.Lx, (cx + 1) * latt_info.Lx
        out[t0:t1, z0:z1, y0:y1, x0:x1] = item[key]
    return out


def _assemble_global_multi_field(
    latt_info: LatticeInfo,
    rank_payloads: List[Dict[str, np.ndarray]],
    key: str,
) -> np.ndarray:
    sample = rank_payloads[0][key]
    lead = sample.shape[0]
    trail = sample.shape[5:]
    lx_e, ly_e, lz_e, glt = latt_info._emu_global_size
    out = np.empty((lead, glt, lz_e, ly_e, lx_e) + trail, dtype=sample.dtype)
    for item in rank_payloads:
        cx, cy, cz, ct = [int(v) for v in item["coord"]]
        t0, t1 = ct * latt_info.Lt, (ct + 1) * latt_info.Lt
        z0, z1 = cz * latt_info.Lz, (cz + 1) * latt_info.Lz
        y0, y1 = cy * latt_info.Ly, (cy + 1) * latt_info.Ly
        x0, x1 = cx * latt_info.Lx, (cx + 1) * latt_info.Lx
        out[:, t0:t1, z0:z1, y0:y1, x0:x1] = item[key]
    return out


def _gather_field_to_all(latt_info: LatticeInfo, local_lex: np.ndarray) -> np.ndarray:
    if STATE.mpi_size <= 1:
        return local_lex
    payloads = STATE.allgather_arrays(
        {"field": local_lex, "coord": np.array(latt_info.grid_coord, dtype=np.int32)}
    )
    return _assemble_global_field(latt_info, payloads, "field")


def _gather_multi_field_to_all(latt_info: LatticeInfo, local_lex: np.ndarray) -> np.ndarray:
    if STATE.mpi_size <= 1:
        return local_lex
    payloads = STATE.allgather_arrays(
        {"field": local_lex, "coord": np.array(latt_info.grid_coord, dtype=np.int32)}
    )
    return _assemble_global_multi_field(latt_info, payloads, "field")


def _slice_global_to_rank(latt_info: LatticeInfo, global_lex: np.ndarray) -> np.ndarray:
    cx, cy, cz, ct = latt_info.grid_coord
    t0, t1 = ct * latt_info.Lt, (ct + 1) * latt_info.Lt
    z0, z1 = cz * latt_info.Lz, (cz + 1) * latt_info.Lz
    y0, y1 = cy * latt_info.Ly, (cy + 1) * latt_info.Ly
    x0, x1 = cx * latt_info.Lx, (cx + 1) * latt_info.Lx
    return global_lex[t0:t1, z0:z1, y0:y1, x0:x1].copy()


def _slice_global_multi_to_rank(latt_info: LatticeInfo, global_lex: np.ndarray) -> np.ndarray:
    cx, cy, cz, ct = latt_info.grid_coord
    t0, t1 = ct * latt_info.Lt, (ct + 1) * latt_info.Lt
    z0, z1 = cz * latt_info.Lz, (cz + 1) * latt_info.Lz
    y0, y1 = cy * latt_info.Ly, (cy + 1) * latt_info.Ly
    x0, x1 = cx * latt_info.Lx, (cx + 1) * latt_info.Lx
    return global_lex[:, t0:t1, z0:z1, y0:y1, x0:x1].copy()


# ---------------------------------------------------------------------------
# Dirac Operator & Inversion (Strict Explicit Signatures — No Silent **kwargs)
# ---------------------------------------------------------------------------

class _InvertParam:
    """QUDA invert_param replica where true_res is a 12-element NumPy array (NOT scalar!)."""

    def __init__(self, tol: float, maxiter: int) -> None:
        self.tol: float = float(tol)
        self.maxiter: int = int(maxiter)
        self.iter: int = 0
        self.true_res: np.ndarray = np.zeros(12, dtype=np.float64)
        self.true_res_hq: np.ndarray = np.zeros(12, dtype=np.float64)


class CloverDirac:
    def __init__(
        self,
        latt_info: LatticeInfo,
        mass: float,
        tol: float,
        maxiter: int,
        xi_0: float = 1.0,
        clover_coeff_t: float = 0.0,
        clover_coeff_r: float = 0.0,
        multigrid: Any = None,
    ) -> None:
        self.latt_info = latt_info
        self.mass = float(mass)
        self.tol = float(tol)
        self.maxiter = int(maxiter)
        self.xi_0 = float(xi_0)
        self.clover_coeff_t = float(clover_coeff_t)
        self.clover_coeff_r = float(clover_coeff_r)
        self.clover_csw_t = self.clover_coeff_t
        self.clover_csw_r = self.clover_coeff_r
        self.multigrid = multigrid
        self._gauge: Optional[LatticeGauge] = None
        self.invert_param = _InvertParam(tol, maxiter)
        self.inv_param = self.invert_param

    def loadGauge(self, gauge: LatticeGauge) -> None:
        self._gauge = gauge

    def freeGauge(self) -> None:
        self._gauge = None

    def destroy(self) -> None:
        self._gauge = None

    @contextmanager
    def useGauge(self, gauge: LatticeGauge) -> Iterator["CloverDirac"]:
        STATE.enter_gauge_context("dirac.useGauge()")
        self.loadGauge(gauge)
        try:
            yield self
        finally:
            self.freeGauge()
            STATE.exit_gauge_context("dirac.useGauge()")


WilsonDirac = CloverDirac


def _resolve_clover_coeffs(
    *,
    clover_coeff_t: Optional[float],
    clover_coeff_r: Optional[float],
    clover_csw_t: Optional[float],
    clover_csw_r: Optional[float],
    clover_csw: Optional[float],
    default_t: float,
    default_r: float,
) -> Tuple[float, float]:
    if clover_coeff_t is not None and clover_csw_t is not None:
        raise TypeError("Specify only one of 'clover_coeff_t' or 'clover_csw_t'")
    if clover_coeff_r is not None and clover_csw_r is not None:
        raise TypeError("Specify only one of 'clover_coeff_r' or 'clover_csw_r'")
    c_t = clover_csw_t if clover_csw_t is not None else clover_coeff_t
    c_r = clover_csw_r if clover_csw_r is not None else clover_coeff_r
    if clover_csw is not None:
        if c_t is None:
            c_t = float(clover_csw)
        if c_r is None:
            c_r = float(clover_csw)
    if c_t is None:
        c_t = default_t
    if c_r is None:
        c_r = default_r
    return float(c_t), float(c_r)


def getDirac(
    latt_info: LatticeInfo,
    mass: float,
    tol: float,
    maxiter: int,
    xi_0: float = 1.0,
    clover_coeff_t: Optional[float] = None,
    clover_coeff_r: Optional[float] = None,
    multigrid: Any = None,
    *,
    clover_csw_t: Optional[float] = None,
    clover_csw_r: Optional[float] = None,
    clover_csw: Optional[float] = None,
) -> CloverDirac:
    c_t, c_r = _resolve_clover_coeffs(
        clover_coeff_t=clover_coeff_t,
        clover_coeff_r=clover_coeff_r,
        clover_csw_t=clover_csw_t,
        clover_csw_r=clover_csw_r,
        clover_csw=clover_csw,
        default_t=0.0,
        default_r=1.0,
    )
    return CloverDirac(
        latt_info=latt_info,
        mass=mass,
        tol=tol,
        maxiter=maxiter,
        xi_0=xi_0,
        clover_coeff_t=c_t,
        clover_coeff_r=c_r,
        multigrid=multigrid,
    )


def getClover(
    latt_info: LatticeInfo,
    mass: float,
    tol: float,
    maxiter: int,
    xi_0: float = 1.0,
    clover_csw_t: Optional[float] = None,
    clover_csw_r: Optional[float] = None,
    multigrid: Any = None,
    *,
    clover_coeff_t: Optional[float] = None,
    clover_coeff_r: Optional[float] = None,
    clover_csw: Optional[float] = None,
) -> CloverDirac:
    c_t, c_r = _resolve_clover_coeffs(
        clover_coeff_t=clover_coeff_t,
        clover_coeff_r=clover_coeff_r,
        clover_csw_t=clover_csw_t,
        clover_csw_r=clover_csw_r,
        clover_csw=clover_csw,
        default_t=0.0,
        default_r=1.0,
    )
    return CloverDirac(
        latt_info=latt_info,
        mass=mass,
        tol=tol,
        maxiter=maxiter,
        xi_0=xi_0,
        clover_coeff_t=c_t,
        clover_coeff_r=c_r,
        multigrid=multigrid,
    )


def getWilson(
    latt_info: LatticeInfo,
    mass: float,
    tol: float,
    maxiter: int,
    multigrid: Any = None,
    *,
    xi_0: float = 1.0,
) -> WilsonDirac:
    return CloverDirac(
        latt_info=latt_info,
        mass=mass,
        tol=tol,
        maxiter=maxiter,
        xi_0=xi_0,
        clover_coeff_t=0.0,
        clover_coeff_r=0.0,
        multigrid=multigrid,
    )


getDslash = getDirac


def invertPropagator(
    dirac: CloverDirac,
    source_propag: LatticePropagator,
    mrhs: int = 1,
    restart: int = 0,
) -> LatticePropagator:
    if dirac._gauge is None:
        raise RuntimeError(
            "No gauge field loaded into Dirac operator. Wrap inversion in `with dirac.useGauge(gauge):`."
        )
    latt_info = dirac.latt_info
    u_canon = dirac._gauge._get_canonical_u_lexico()
    src_local_lex = lexico_from_eo(_to_numpy_internal(source_propag.data), tzyx_start=0)

    if STATE.mpi_size > 1:
        gathered = STATE.gather_arrays(
            {"src": src_local_lex, "coord": np.array(latt_info.grid_coord, dtype=np.int32)},
            root=0,
        )
        if STATE.mpi_rank == 0:
            assert gathered is not None
            src_global_lex = _assemble_global_field(latt_info, gathered, "src")
            prop_global_lex, true_res, iters = solve_clover_dirac(
                U_lexico=u_canon,
                source_lexico=src_global_lex,
                mass=dirac.mass,
                tol=dirac.tol,
                maxiter=dirac.maxiter,
                xi_0=dirac.xi_0,
                csw_t=dirac.clover_coeff_t,
                csw_r=dirac.clover_coeff_r,
                t_boundary=latt_info.t_boundary,
                anisotropy=latt_info.anisotropy,
                cache_dir=STATE.solve_cache_dir,
                cache_ro_dir=STATE.solve_cache_ro_dir,
            )
            bcast_payload = {
                "prop": prop_global_lex,
                "true_res": true_res,
                "iters": np.array([iters], dtype=np.int64),
            }
        else:
            bcast_payload = None
        res_dict = STATE.bcast_arrays(bcast_payload, root=0)
        prop_global_lex = res_dict["prop"]
        true_res = res_dict["true_res"]
        iters = int(res_dict["iters"][0])
        prop_local_lex = _slice_global_to_rank(latt_info, prop_global_lex)
    else:
        prop_local_lex, true_res, iters = solve_clover_dirac(
            U_lexico=u_canon,
            source_lexico=src_local_lex,
            mass=dirac.mass,
            tol=dirac.tol,
            maxiter=dirac.maxiter,
            xi_0=dirac.xi_0,
            csw_t=dirac.clover_coeff_t,
            csw_r=dirac.clover_coeff_r,
            t_boundary=latt_info.t_boundary,
            anisotropy=latt_info.anisotropy,
            cache_dir=STATE.solve_cache_dir,
            cache_ro_dir=STATE.solve_cache_ro_dir,
        )

    dirac.invert_param.true_res = true_res.astype(np.float64, copy=True)
    dirac.invert_param.true_res_hq = true_res.astype(np.float64, copy=True)
    dirac.invert_param.iter = int(iters)

    eo = eo_from_lexico(prop_local_lex, tzyx_start=0)
    return LatticePropagator(latt_info, eo)


def invert(
    dirac: CloverDirac,
    source_type: str,
    t_srce: Any,
    source_phase: Any = None,
    mrhs: int = 1,
    restart: int = 0,
) -> LatticePropagator:
    from . import source as _source

    src = _source.source12(dirac.latt_info, source_type, t_srce, source_phase=source_phase)
    return invertPropagator(dirac, src, mrhs=mrhs, restart=restart)


def invertSequential(
    dirac: CloverDirac,
    source_propag: LatticePropagator,
    t_srce: int,
    mrhs: int = 1,
    restart: int = 0,
) -> LatticePropagator:
    from . import source as _source

    src_seq = _source.sequential12(source_propag, t_srce)
    return invertPropagator(dirac, src_seq, mrhs=mrhs, restart=restart)


invert12 = invert


# ---------------------------------------------------------------------------
# MPI Lattice Gather / Reduce
# ---------------------------------------------------------------------------

def _reduce_array_list(items: List[np.ndarray], op: str) -> np.ndarray:
    stacked = np.stack(items, axis=0)
    if op == "sum":
        return np.sum(stacked, axis=0)
    if op == "mean":
        return np.mean(stacked, axis=0)
    if op == "prod":
        return np.prod(stacked, axis=0)
    if op == "max":
        return np.max(stacked, axis=0)
    if op == "min":
        return np.min(stacked, axis=0)
    raise ValueError(f"Unsupported reduce_op: {op!r}")


def gatherLattice(
    data: Any,
    axes: Sequence[int],
    reduce_op: str = "sum",
    root: int = 0,
) -> Optional[np.ndarray]:
    """Gather/reduce a host NumPy array across MPI ranks along [t, z, y, x] axes."""
    STATE.assert_outside_gauge_context("core.gatherLattice")
    if isinstance(data, cp.ndarray):
        raise TypeError(
            "core.gatherLattice() requires a NumPy array on host, not a CuPy array. "
            "Use '.get()', 'cp.asnumpy(...)', or 'array.arrayAsNumpy(..., backend=\"cupy\")'."
        )
    arr = np.asarray(data)
    ax_list = [int(a) for a in axes]
    if len(ax_list) != 4:
        raise ValueError(f"axes must have length 4 ([t, z, y, x]), got {axes}")

    if STATE.mpi_size <= 1:
        return arr.copy() if STATE.mpi_rank == root else None

    gathered = STATE.gather_arrays(
        {"data": arr, "coord": np.array(STATE.grid_coord, dtype=np.int32)},
        root=root,
    )
    if STATE.mpi_rank != root:
        return None
    assert gathered is not None

    gx, gy, gz, gt = STATE.grid_size
    grid_map: Dict[Tuple[int, int, int, int], np.ndarray] = {}
    for item in gathered:
        cx, cy, cz, ct = [int(v) for v in item["coord"]]
        grid_map[(ct, cz, cy, cx)] = item["data"]

    extents = [gt, gz, gy, gx]

    def combine_dim(
        mapping: Dict[Tuple[int, ...], np.ndarray], dim: int
    ) -> Dict[Tuple[int, ...], np.ndarray]:
        ext = extents[dim]
        axis_idx = ax_list[dim]
        grouped: Dict[Tuple[int, ...], List[Tuple[int, np.ndarray]]] = {}
        for key, val in mapping.items():
            rem = key[:dim] + key[dim + 1 :]
            grouped.setdefault(rem, []).append((key[dim], val))
        new_map: Dict[Tuple[int, ...], np.ndarray] = {}
        for rem, pairs in grouped.items():
            pairs.sort(key=lambda kv: kv[0])
            ordered = [v for _, v in pairs]
            if ext == 1:
                new_map[rem] = ordered[0]
            elif axis_idx < 0:
                new_map[rem] = _reduce_array_list(ordered, reduce_op)
            else:
                new_map[rem] = np.concatenate(ordered, axis=axis_idx)
        return new_map

    cur: Dict[Tuple[int, ...], np.ndarray] = grid_map
    for dim in (3, 2, 1, 0):
        cur = combine_dim(cur, dim)
    return cur[()]


def gatherLattice2(
    data: Any,
    tzyx: Sequence[int],
    reduce_op: str = "sum",
    root: int = 0,
) -> Optional[np.ndarray]:
    return gatherLattice(data, tzyx, reduce_op=reduce_op, root=root)
