"""Mock pyquda_utils.phase MomentumPhase (periodic on stored torus) and GridPhase."""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from _physics import eo_from_lexico
from .core import LatticeComplex, LatticeInfo


class MomentumPhase:
    def __init__(self, latt_info: LatticeInfo) -> None:
        self.latt_info = latt_info

    def getPhase(
        self,
        mom: Sequence[int],
        x0: Optional[Sequence[int]] = None,
    ) -> LatticeComplex:
        li = self.latt_info
        px, py, pz = [int(v) for v in mom[:3]]
        if x0 is None:
            ox, oy, oz = 0, 0, 0
        else:
            ox, oy, oz = int(x0[0]), int(x0[1]), int(x0[2])

        # Use the stored global spatial extents so the Fourier mode closes identically
        # after one periodic wrap on the stored torus (and equals GLx,GLy,GLz when unreduced).
        Lx_eff, Ly_eff, Lz_eff, _ = li._emu_global_size
        cx, cy, cz, _ct = li.grid_coord
        xs = np.arange(li.Lx) + cx * li.Lx
        ys = np.arange(li.Ly) + cy * li.Ly
        zs = np.arange(li.Lz) + cz * li.Lz

        if px == 0 and py == 0 and pz == 0:
            ph_lex = np.ones((li.Lt, li.Lz, li.Ly, li.Lx), dtype=np.complex128)
        else:
            arg = (
                2.0
                * np.pi
                * (
                    (px * (xs - ox) / float(Lx_eff))[None, None, None, :]
                    + (py * (ys - oy) / float(Ly_eff))[None, None, :, None]
                    + (pz * (zs - oz) / float(Lz_eff))[None, :, None, None]
                )
            )
            ph_lex = np.broadcast_to(np.exp(-1j * arg), (li.Lt, li.Lz, li.Ly, li.Lx)).copy()
        eo = eo_from_lexico(ph_lex, tzyx_start=0)
        return LatticeComplex(li, eo)

    def getPhases(
        self,
        mom_list: Sequence[Sequence[int]],
        x0: Optional[Sequence[int]] = None,
    ) -> List[LatticeComplex]:
        return [self.getPhase(m, x0=x0) for m in mom_list]


class GridPhase:
    """Sparse-grid source phase selecting sites matching `(x % sx == ox) & ...`."""

    def __init__(self, latt_info: LatticeInfo, stride: Sequence[int] = (1, 1, 1, 1)) -> None:
        if len(stride) != 4:
            raise ValueError(f"GridPhase stride must have length 4, got {stride!r}")
        self.latt_info = latt_info
        self.stride = [int(s) for s in stride]
        if any(s <= 0 for s in self.stride):
            raise ValueError(f"GridPhase stride entries must be positive, got {self.stride}")

    def getPhase(self, offset: Sequence[int] = (0, 0, 0, 0)) -> LatticeComplex:
        if len(offset) != 4:
            raise ValueError(f"GridPhase offset must have length 4, got {offset!r}")
        li = self.latt_info
        sx, sy, sz, st = self.stride
        ox, oy, oz, ot = [int(v) for v in offset]
        cx, cy, cz, ct = li.grid_coord

        xs = (np.arange(li.Lx) + cx * li.Lx) % sx == (ox % sx)
        ys = (np.arange(li.Ly) + cy * li.Ly) % sy == (oy % sy)
        zs = (np.arange(li.Lz) + cz * li.Lz) % sz == (oz % sz)
        ts = (np.arange(li.Lt) + ct * li.Lt) % st == (ot % st)

        mask = (
            ts[:, None, None, None]
            & zs[None, :, None, None]
            & ys[None, None, :, None]
            & xs[None, None, None, :]
        )
        ph_lex = mask.astype(np.complex128)
        eo = eo_from_lexico(ph_lex, tzyx_start=0)
        return LatticeComplex(li, eo)

    def getPhases(self, offset_list: Sequence[Sequence[int]]) -> List[LatticeComplex]:
        return [self.getPhase(off) for off in offset_list]
