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
m_c = 0.4159
tol_c = 1e-14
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

dirac_c = core.getDirac(latt_info, m_c, tol_c, maxiter, xi_0, csw, csw, multigrid)
pt_src = source.source12(latt_info, "point", source_position)
with dirac_c.useGauge(gauge_stout):
    prop_c = core.invertPropagator(dirac_c, pt_src)
del pt_src, gauge_stout, dirac_c

# Reuse the charm solution for both legs of the connected pseudoscalar.
prop_c_shift = prop_c.copy()
C_loc = cp.empty((z_max + 1, latt_info.Lt), dtype=cp.complex128)
with gauge_raw.use() as dirac_shift:
    for z in range(z_max + 1):
        if z > 0:
            for spin in range(4):
                for color in range(3):
                    column = prop_c_shift.getFermion(spin, color)
                    prop_c_shift.setFermion(dirac_shift.covDev(column, Z), spin, color)
        c2_local = contract('wtzyxABab, wtzyxABab -> t', prop_c.data.conj(), prop_c_shift.data)
        C_loc[z] = c2_local

# Time is axis 1. Each of the four ranks contributes 18 time slices.
C_full = core.gatherLattice(C_loc.get(), [1, -1, -1, -1])
if core.getMPIRank() == 0:
    z_index, t_index = np.indices((z_max + 1, latt_size[3]))
    rows = np.column_stack((z_index.ravel(), t_index.ravel(), C_full.real.ravel(), C_full.imag.ravel()))
    np.savetxt(f"eta_c_nonlocal_{cfg_num}.txt", rows, fmt=["%d", "%d", "%.16e", "%.16e"])

del prop_c_shift, prop_c, column, gauge_raw
gc.collect()
cp.get_default_memory_pool().free_all_blocks()
