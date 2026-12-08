# Run: mpirun -n 4 python3 main.py ~/.cache 10000
import gc
import sys

import cupy as cp
import numpy as np
from opt_einsum import contract
from pyquda_utils import core, gamma, io, source
from pyquda_utils.core import Z

resource_path = sys.argv[1]
cfg_num = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
cfg_path = (
    "/public/share/weiwang/clqcd/beta6.20_mu-0.2770_ms-0.2400_L24x72/"
    f"Configurations/Original/beta6.20_mu-0.2770_ms-0.2400_L24x72_cfg_{cfg_num}.lime"
)
latt_size = [24, 24, 24, 72]
grid_size = [1, 1, 1, 4]
t_boundary = -1
anisotropy = 1.0
xi_0 = 1.0
m_l = -0.2770
csw = 1.160920226
tol_l = 1e-10
maxiter = 10000
multigrid = [[6, 6, 6, 3], [4, 4, 4, 6]]
source_position = [0, 0, 0, 0]
z_max = 10

core.init(grid_size, latt_size, backend="cupy", resource_path=resource_path)
latt_info = core.LatticeInfo(latt_size, t_boundary=t_boundary, anisotropy=anisotropy)
gauge_raw = io.readChromaQIOGauge(cfg_path)
gauge_raw.toDevice()
gauge_stout = gauge_raw.copy()
gauge_stout.stoutSmear(1, 0.125, 4)

# The charged rho uses the same light-quark point inversion for u and d.
dirac_l = core.getDirac(latt_info, m_l, tol_l, maxiter, xi_0, csw, csw, multigrid)
pt_src = source.source12(latt_info, "point", source_position)
with dirac_l.useGauge(gauge_stout):
    prop_l = core.invertPropagator(dirac_l, pt_src)
del pt_src, gauge_stout, dirac_l

G5 = cp.asarray(gamma.gamma(15), dtype=cp.complex128)
Gx = cp.asarray(gamma.gamma(1), dtype=cp.complex128)
Gy = cp.asarray(gamma.gamma(2), dtype=cp.complex128)
Gz = cp.asarray(gamma.gamma(4), dtype=cp.complex128)
vector_gamma_list = [Gx, Gy, Gz]

C_loc = cp.empty((z_max + 1, latt_info.Lt), dtype=cp.complex128)
prop_l_shift = prop_l.copy()
with gauge_raw.use() as dirac_shift:
    for z in range(z_max + 1):
        # Each step extends the straight Wilson line on the u leg by one link.
        if z > 0:
            for spin in range(4):
                for color in range(3):
                    column = prop_l_shift.getFermion(spin, color)
                    prop_l_shift.setFermion(dirac_shift.covDev(column, Z), spin, color)

        c2_local = 0
        for gamma_i in vector_gamma_list:
            c2_local += contract(
                'wtzyxBAba, BC, wtzyxCDba, DA -> t',
                prop_l.data.conj(),
                G5 @ gamma_i,
                prop_l_shift.data,
                gamma_i.conj().T @ G5,
            )
        c2_local /= len(vector_gamma_list)
        C_loc[z] = c2_local

C_full = core.gatherLattice(C_loc.get(), [1, -1, -1, -1])
if core.getMPIRank() == 0:
    z_index, t_index = np.indices((z_max + 1, latt_size[3]))
    rows = np.column_stack((
        z_index.ravel(), t_index.ravel(), C_full.real.ravel(), C_full.imag.ravel()
    ))
    np.savetxt(f"rho_nonlocal_{cfg_num}.txt", rows, fmt=["%d", "%d", "%.16e", "%.16e"])

del prop_l_shift, prop_l
gc.collect()
cp.get_default_memory_pool().free_all_blocks()
