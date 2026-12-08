# Run: mpirun -n 4 python3 main.py ~/.cache 10000
import gc
import sys

import cupy as cp
import numpy as np
from opt_einsum import contract
from pyquda_utils import core, io, source
from pyquda_utils.core import Z

resource_path = sys.argv[1]
cfg_num = int(sys.argv[2]) if len(sys.argv) > 2 else 10000

latt_size = [24, 24, 24, 72]
grid_size = [1, 1, 1, 4]
t_boundary = -1
anisotropy = 1.0
m_l = -0.2770
tol_l = 1.0e-10
maxiter = 10000
xi_0 = 1.0
csw = 1.160920226
multigrid = [[6, 6, 6, 3], [4, 4, 4, 6]]
source_position = [0, 0, 0, 0]
z_max = 10
cfg_path = (
    "/public/share/weiwang/clqcd/beta6.20_mu-0.2770_ms-0.2400_L24x72/"
    f"Configurations/Original/beta6.20_mu-0.2770_ms-0.2400_L24x72_cfg_{cfg_num}.lime"
)

core.init(grid_size, latt_size, backend="cupy", resource_path=resource_path)
latt_info = core.LatticeInfo(latt_size, t_boundary=t_boundary, anisotropy=anisotropy)
gauge_raw = io.readChromaQIOGauge(cfg_path)
gauge_raw.toDevice()
gauge_stout = gauge_raw.copy()
gauge_stout.stoutSmear(1, 0.125, 4)

# A single point-source light propagator supplies both degenerate pion legs.
dirac_l = core.getDirac(latt_info, m_l, tol_l, maxiter, xi_0, csw, csw, multigrid)
pt_src = source.source12(latt_info, "point", source_position)
with dirac_l.useGauge(gauge_stout):
    prop_l = core.invertPropagator(dirac_l, pt_src)
del pt_src, gauge_stout, dirac_l

C_loc = cp.empty((z_max + 1, latt_info.Lt), dtype=cp.complex128)
prop_l_shift = prop_l.copy()
with gauge_raw.use() as dirac_shift:
    for z in range(z_max + 1):
        if z > 0:
            # Extend the straight Wilson line by one link for every source column.
            for spin in range(4):
                for color in range(3):
                    column = prop_l_shift.getFermion(spin, color)
                    prop_l_shift.setFermion(dirac_shift.covDev(column, Z), spin, color)
        c2_local = contract('wtzyxABab, wtzyxABab -> t', prop_l.data.conj(), prop_l_shift.data)
        C_loc[z] = c2_local

C_full = core.gatherLattice(C_loc.get(), [1, -1, -1, -1])
if core.getMPIRank() == 0:
    z_index, t_index = np.indices((z_max + 1, latt_size[3]))
    rows = np.column_stack((
        z_index.ravel(), t_index.ravel(), C_full.real.ravel(), C_full.imag.ravel()
    ))
    np.savetxt(f"pion_nonlocal_{cfg_num}.txt", rows, fmt=["%d", "%d", "%.16e", "%.16e"])

del prop_l, prop_l_shift, column, gauge_raw, C_loc, c2_local
gc.collect()
cp.get_default_memory_pool().free_all_blocks()
