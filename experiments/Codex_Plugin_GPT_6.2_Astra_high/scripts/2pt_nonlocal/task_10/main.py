# Run: mpirun -n 4 python3 main.py ~/.cache 10000
import gc
import os
import sys

import cupy as cp
import numpy as np
from opt_einsum import contract
from pyquda_utils import core, gamma, io, source
from pyquda_utils.core import Z

resource_path = os.path.expanduser(sys.argv[1])
cfg_num = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
latt_size = [24, 24, 24, 72]
grid_size = [1, 1, 1, 4]
cfg_path = (
    "/public/share/weiwang/clqcd/beta6.20_mu-0.2770_ms-0.2400_L24x72/"
    f"Configurations/Original/beta6.20_mu-0.2770_ms-0.2400_L24x72_cfg_{cfg_num}.lime"
)
m_s, m_c = -0.2356, 0.4159
tol_s, tol_c = 1.0e-10, 1.0e-14
maxiter = 10000
xi_0 = 1.0
csw = 1.160920226
multigrid = [[6, 6, 6, 3], [4, 4, 4, 6]]
source_position = [0, 0, 0, 0]
z_max = 10

core.init(grid_size, latt_size, backend="cupy", resource_path=resource_path)
latt_info = core.LatticeInfo(latt_size, t_boundary=-1, anisotropy=1.0)
gauge_raw = io.readChromaQIOGauge(cfg_path)
gauge_raw.toDevice()
gauge_stout = gauge_raw.copy()
gauge_stout.stoutSmear(1, 0.125, 4)

pt_src = source.source12(latt_info, "point", source_position)
dirac_s = core.getDirac(latt_info, m_s, tol_s, maxiter, xi_0, csw, csw, multigrid)
with dirac_s.useGauge(gauge_stout):
    prop_s = core.invertPropagator(dirac_s, pt_src)
del dirac_s

dirac_c = core.getDirac(latt_info, m_c, tol_c, maxiter, xi_0, csw, csw, multigrid)
with dirac_c.useGauge(gauge_stout):
    prop_c_shift = core.invertPropagator(dirac_c, pt_src)
del dirac_c, pt_src, gauge_stout

G5 = cp.asarray(gamma.gamma(15), dtype=cp.complex128)
Gx = cp.asarray(gamma.gamma(1), dtype=cp.complex128)
Gy = cp.asarray(gamma.gamma(2), dtype=cp.complex128)
Gz = cp.asarray(gamma.gamma(4), dtype=cp.complex128)
vector_gamma_list = [Gx, Gy, Gz]

C_loc = cp.empty((z_max + 1, latt_info.Lt), dtype=cp.complex128)
with gauge_raw.use() as dirac_shift:
    for z in range(z_max + 1):
        # Each step extends the straight charm Wilson line by one original link.
        if z > 0:
            for spin in range(4):
                for color in range(3):
                    column = prop_c_shift.getFermion(spin, color)
                    prop_c_shift.setFermion(dirac_shift.covDev(column, Z), spin, color)

        c2_local = 0
        for gamma_i in vector_gamma_list:
            c2_local += contract(
                'wtzyxBAba, BC, wtzyxCDba, DA -> t',
                prop_s.data.conj(),
                G5 @ gamma_i,
                prop_c_shift.data,
                gamma_i.conj().T @ G5,
            )
        c2_local /= len(vector_gamma_list)
        C_loc[z] = c2_local

C_full = core.gatherLattice(C_loc.get(), [1, -1, -1, -1])
if core.getMPIRank() == 0:
    z_index, t_index = np.indices((z_max + 1, latt_size[3]))
    values = C_full.ravel()
    rows = np.column_stack((z_index.ravel(), t_index.ravel(), values.real, values.imag))
    np.savetxt(f"dsstar_2pt_cfg{cfg_num}.txt", rows, fmt=["%d", "%d", "%.16e", "%.16e"])

del prop_c_shift, prop_s, gauge_raw
gc.collect()
cp.get_default_memory_pool().free_all_blocks()
