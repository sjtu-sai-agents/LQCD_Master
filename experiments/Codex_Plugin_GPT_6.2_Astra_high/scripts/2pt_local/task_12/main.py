# Run: mpirun -n 4 python3 main.py ~/.cache 10000
import gc
import sys

import cupy as cp
import numpy as np
from opt_einsum import contract
from pyquda_utils import core, gamma, io, source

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
csw = 1.160920226
multigrid = [[6, 6, 6, 3], [4, 4, 4, 6]]
m_l, m_s = -0.2770, -0.2356
tol_l, tol_s = 1.0e-10, 1.0e-10
maxiter = 10000
source_position = [0, 0, 0, 0]

core.init(grid_size, latt_size, backend="cupy", resource_path=resource_path)
latt_info = core.LatticeInfo(latt_size, t_boundary=t_boundary, anisotropy=anisotropy)
gauge_raw = io.readChromaQIOGauge(cfg_path)
gauge_raw.toDevice()
gauge_stout = gauge_raw.copy()
gauge_stout.stoutSmear(1, 0.125, 4)
del gauge_raw

pt_src = source.source12(latt_info, "point", source_position)
dirac_l = core.getDirac(latt_info, m_l, tol_l, maxiter, xi_0, csw, csw, multigrid)
with dirac_l.useGauge(gauge_stout):
    prop_l = core.invertPropagator(dirac_l, pt_src)
del dirac_l

dirac_s = core.getDirac(latt_info, m_s, tol_s, maxiter, xi_0, csw, csw, multigrid)
with dirac_s.useGauge(gauge_stout):
    prop_s = core.invertPropagator(dirac_s, pt_src)
del dirac_s, pt_src, gauge_stout

# Baryon 2pt: eps_{abc} (u^T Cg1 u) (I4 s), projector=P_plus

epsilon = cp.zeros((3, 3, 3), dtype=cp.complex128)
epsilon[0, 1, 2] = epsilon[1, 2, 0] = epsilon[2, 0, 1] = 1.0
epsilon[2, 1, 0] = epsilon[1, 0, 2] = epsilon[0, 2, 1] = -1.0

I4 = cp.eye(4, dtype=cp.complex128)
Gt = cp.asarray(gamma.gamma(8), dtype=cp.complex128)
Tmat = 0.5 * (I4 + Gt)  # P_plus
Cg1 = cp.asarray(gamma.gamma(11), dtype=cp.complex128)  # = C @ Gx = Gx @ C

c2_local = (
    - contract('AB, abc, CD, def, EF, wtzyxFEfc, wtzyxDBeb, wtzyxCAda -> t', Cg1, epsilon, Cg1, epsilon, Tmat, prop_s.data, prop_l.data, prop_l.data)
    + contract('AB, abc, CD, def, EF, wtzyxFEfc, wtzyxDAea, wtzyxCBdb -> t', Cg1, epsilon, Cg1, epsilon, Tmat, prop_s.data, prop_l.data, prop_l.data)
)

C_t = core.gatherLattice(c2_local.get(), [0, -1, -1, -1])
if core.getMPIRank() == 0:
    correlator = np.asarray(C_t).reshape(latt_size[3])
    t = np.arange(latt_size[3])
    out = np.column_stack((t, correlator.real, correlator.imag))
    np.savetxt(f"sigma_plus_2pt_{cfg_num}.txt", out, fmt=["%d", "%.16e", "%.16e"])

del prop_l, prop_s, c2_local
gc.collect()
cp.get_default_memory_pool().free_all_blocks()
