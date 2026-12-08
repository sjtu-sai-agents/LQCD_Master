# Run: mpirun -n 4 python3 main.py ~/.cache 10000
import gc
import os
import sys

import cupy as cp
import numpy as np
from opt_einsum import contract
from pyquda_utils import core, gamma, io, source

resource_path = os.path.expanduser(sys.argv[1])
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

core.init(grid_size, latt_size, backend="cupy", resource_path=resource_path)
latt_info = core.LatticeInfo(latt_size, t_boundary=t_boundary, anisotropy=anisotropy)
gauge_raw = io.readChromaQIOGauge(cfg_path)
gauge_raw.toDevice()
gauge_stout = gauge_raw.copy()
del gauge_raw
gauge_stout.stoutSmear(1, 0.125, 4)

# The up and down quarks have the same mass and point source.
dirac_l = core.getDirac(latt_info, m_l, tol_l, maxiter, xi_0, csw, csw, multigrid)
pt_src = source.source12(latt_info, "point", source_position)
with dirac_l.useGauge(gauge_stout):
    prop_l = core.invertPropagator(dirac_l, pt_src)
del pt_src, gauge_stout

# Meson 2pt (local) spatial-vector average: bar(d) gamma_i u, i in {x, y, z}
# CRITICAL: gamma_z is gamma.gamma(4), NEVER gamma.gamma(3) (= g1 @ g2)!

G5 = cp.asarray(gamma.gamma(15), dtype=cp.complex128)
Gx = cp.asarray(gamma.gamma(1), dtype=cp.complex128)
Gy = cp.asarray(gamma.gamma(2), dtype=cp.complex128)
Gz = cp.asarray(gamma.gamma(4), dtype=cp.complex128)
vector_gamma_list = [Gx, Gy, Gz]

c2_local = 0
for gamma_i in vector_gamma_list:
    c2_local += contract(
        'wtzyxBAba, BC, wtzyxCDba, DA -> t',
        prop_l.data.conj(),
        G5 @ gamma_i,
        prop_l.data,
        gamma_i.conj().T @ G5,
    )
c2_local /= len(vector_gamma_list)

C_t = core.gatherLattice(c2_local.get(), [0, -1, -1, -1])
if core.getMPIRank() == 0:
    t = np.arange(latt_size[3])
    out = np.column_stack((t, C_t.real, C_t.imag))
    np.savetxt(f"rho_2pt_{cfg_num}.txt", out, fmt=["%d", "%.16e", "%.16e"])

del prop_l, c2_local
gc.collect()
cp.get_default_memory_pool().free_all_blocks()
