# Run: mpirun -np 4 python main.py <resource_path> <cfg_num>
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
source_position = [0, 0, 0, 0]
t_boundary = -1
anisotropy = xi_0 = 1.0
csw = 1.160920226
multigrid = [[6, 6, 6, 3], [4, 4, 4, 6]]
maxiter = 10000
m_s, tol_s = -0.2356, 1.0e-10
m_c, tol_c = 0.4159, 1.0e-14
cfg_path = (
    "/public/share/weiwang/clqcd/beta6.20_mu-0.2770_ms-0.2400_L24x72/"
    f"Configurations/Original/beta6.20_mu-0.2770_ms-0.2400_L24x72_cfg_{cfg_num}.lime"
)

core.init(grid_size, latt_size, backend="cupy", resource_path=resource_path)
latt_info = core.LatticeInfo(latt_size, t_boundary=t_boundary, anisotropy=anisotropy)
gauge_raw = io.readChromaQIOGauge(cfg_path)
gauge_raw.toDevice()
gauge_stout = gauge_raw.copy()
del gauge_raw
gauge_stout.stoutSmear(1, 0.125, 4)

pt_src = source.source12(latt_info, "point", source_position)
dirac_s = core.getDirac(latt_info, m_s, tol_s, maxiter, xi_0, csw, csw, multigrid)
with dirac_s.useGauge(gauge_stout):
    prop_s = core.invertPropagator(dirac_s, pt_src)
del dirac_s

dirac_c = core.getDirac(latt_info, m_c, tol_c, maxiter, xi_0, csw, csw, multigrid)
with dirac_c.useGauge(gauge_stout):
    prop_c = core.invertPropagator(dirac_c, pt_src)
del dirac_c, pt_src, gauge_stout

# Baryon 2pt: eps_{abc} (s^T Cg5 c) (I4 c), projector=P_plus

epsilon = cp.zeros((3, 3, 3), dtype=cp.complex128)
epsilon[0, 1, 2] = epsilon[1, 2, 0] = epsilon[2, 0, 1] = 1.0
epsilon[2, 1, 0] = epsilon[1, 0, 2] = epsilon[0, 2, 1] = -1.0

I4 = cp.eye(4, dtype=cp.complex128)
Gt = cp.asarray(gamma.gamma(8), dtype=cp.complex128)
Tmat = 0.5 * (I4 + Gt)  # P_plus
Cg5 = cp.asarray(gamma.gamma(5), dtype=cp.complex128)  # = C @ G5

# Contract one local time slice at a time to bound GPU workspace.
c2_local = cp.empty(latt_info.Lt, dtype=cp.complex128)
for it in range(latt_info.Lt):
    time_slice = slice(it, it + 1)
    charm_slice = prop_c.data[:, time_slice]
    strange_slice = prop_s.data[:, time_slice]
    c2_local[time_slice] = (
        - contract('AB, abc, CD, def, EF, wtzyxFAfa, wtzyxDEec, wtzyxCBdb -> t', Cg5, epsilon, Cg5, epsilon, Tmat, charm_slice, charm_slice, strange_slice)
        + contract('AB, abc, CD, def, EF, wtzyxFEfc, wtzyxDAea, wtzyxCBdb -> t', Cg5, epsilon, Cg5, epsilon, Tmat, charm_slice, charm_slice, strange_slice)
    )

C_t = core.gatherLattice(c2_local.get(), [0, -1, -1, -1])
if core.getMPIRank() == 0:
    t = np.arange(latt_size[3])
    rows = np.column_stack((t, C_t.real, C_t.imag))
    np.savetxt(f"omega_cc_2pt_{cfg_num}.txt", rows, fmt=["%d", "%.16e", "%.16e"])

del charm_slice, strange_slice, prop_c, prop_s, c2_local
gc.collect()
cp.get_default_memory_pool().free_all_blocks()
