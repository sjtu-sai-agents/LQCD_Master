# Run: mpirun -n 4 python3 main.py <resource_path> [cfg_num]
import gc
import sys

import cupy as cp
import numpy as np
from opt_einsum import contract
from pyquda_utils import core, gamma, io, source

resource_path = sys.argv[1]
cfg_num = int(sys.argv[2]) if len(sys.argv) > 2 else 10000

latt_size = [24, 24, 24, 72]
grid_size = [1, 1, 1, 4]
t_boundary = -1
anisotropy = 1.0
m_c = 0.4159
tol_c = 1.0e-14
maxiter = 10000
xi_0 = 1.0
csw = 1.160920226
multigrid = [[6, 6, 6, 3], [4, 4, 4, 6]]
source_position = [0, 0, 0, 0]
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
del gauge_raw

dirac_c = core.getDirac(latt_info, m_c, tol_c, maxiter, xi_0, csw, csw, multigrid)
pt_src = source.source12(latt_info, "point", source_position)
with dirac_c.useGauge(gauge_stout):
    prop_c = core.invertPropagator(dirac_c, pt_src)
del pt_src, gauge_stout

# Meson 2pt (local) spatial-vector average: bar(c) gamma_i c, i in {x, y, z}
# CRITICAL: gamma_z is gamma.gamma(4), NEVER gamma.gamma(3) (= g1 @ g2)!
# Connected diagram only (disconnected c-loop omitted by default).

G5 = cp.asarray(gamma.gamma(15), dtype=cp.complex128)
Gx = cp.asarray(gamma.gamma(1), dtype=cp.complex128)
Gy = cp.asarray(gamma.gamma(2), dtype=cp.complex128)
Gz = cp.asarray(gamma.gamma(4), dtype=cp.complex128)
vector_gamma_list = [Gx, Gy, Gz]

c2_local = 0
for gamma_i in vector_gamma_list:
    c2_local += contract(
        'wtzyxBAba, BC, wtzyxCDba, DA -> t',
        prop_c.data.conj(),
        G5 @ gamma_i,
        prop_c.data,
        gamma_i.conj().T @ G5,
    )
c2_local /= len(vector_gamma_list)

C_t = core.gatherLattice(c2_local.get(), [0, -1, -1, -1])
if core.getMPIRank() == 0:
    t = np.arange(latt_size[3])
    rows = np.column_stack((t, C_t.real, C_t.imag))
    np.savetxt(f"jpsi_2pt_{cfg_num}.txt", rows, fmt=["%d", "%.16e", "%.16e"])

del prop_c, dirac_c
gc.collect()
cp.get_default_memory_pool().free_all_blocks()
