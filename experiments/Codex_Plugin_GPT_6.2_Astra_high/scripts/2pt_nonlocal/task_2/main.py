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
source_position = [0, 0, 0, 0]
z_max = 10
m_l, m_s = -0.2770, -0.2356
tol = 1.0e-10
maxiter = 10000
xi_0 = 1.0
csw = 1.160920226
multigrid = [[6, 6, 6, 3], [4, 4, 4, 6]]
cfg_path = (
    "/public/share/weiwang/clqcd/beta6.20_mu-0.2770_ms-0.2400_L24x72/"
    f"Configurations/Original/beta6.20_mu-0.2770_ms-0.2400_L24x72_cfg_{cfg_num}.lime"
)
out_path = f"kaon_nonlocal_{cfg_num}.txt"

core.init(grid_size, latt_size, backend="cupy", resource_path=resource_path)
latt_info = core.LatticeInfo(latt_size, t_boundary=-1, anisotropy=1.0)
gauge_raw = io.readChromaQIOGauge(cfg_path)
gauge_raw.toDevice()
gauge_stout = gauge_raw.copy()
gauge_stout.stoutSmear(1, 0.125, 4)

pt_src = source.source12(latt_info, "point", source_position)
dirac_l = core.getDirac(latt_info, m_l, tol, maxiter, xi_0, csw, csw, multigrid)
with dirac_l.useGauge(gauge_stout):
    prop_l_shift = core.invertPropagator(dirac_l, pt_src)
del dirac_l
dirac_s = core.getDirac(latt_info, m_s, tol, maxiter, xi_0, csw, csw, multigrid)
with dirac_s.useGauge(gauge_stout):
    prop_s = core.invertPropagator(dirac_s, pt_src)
del dirac_s, gauge_stout, pt_src

C_loc = cp.empty((z_max + 1, latt_info.Lt), dtype=cp.complex128)
with gauge_raw.use() as dirac_shift:
    for z in range(z_max + 1):
        if z > 0:
            # Extend the straight Wilson line by one link for each source column.
            for spin in range(4):
                for color in range(3):
                    column = prop_l_shift.getFermion(spin, color)
                    shifted = dirac_shift.covDev(column, Z)
                    prop_l_shift.setFermion(shifted, spin, color)

        # The pseudoscalar gamma factors cancel, leaving Tr[S_s^dag W S_u].
        c2_local = contract('wtzyxABab, wtzyxABab -> t', prop_s.data.conj(), prop_l_shift.data)
        C_loc[z] = c2_local

C_full = core.gatherLattice(C_loc.get(), [1, -1, -1, -1])
if core.getMPIRank() == 0:
    z, t = np.indices((z_max + 1, latt_size[3]))
    rows = np.column_stack((z.ravel(), t.ravel(), C_full.real.ravel(), C_full.imag.ravel()))
    np.savetxt(out_path, rows, fmt=["%d", "%d", "%.16e", "%.16e"])

del column, shifted, prop_l_shift, prop_s, gauge_raw, c2_local, C_loc
gc.collect()
cp.get_default_memory_pool().free_all_blocks()
