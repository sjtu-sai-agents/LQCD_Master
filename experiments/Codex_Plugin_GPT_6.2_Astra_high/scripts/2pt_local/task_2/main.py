# Run: mpirun -n 4 python3 main.py ~/.cache 10000
import gc
import sys

import cupy as cp
import numpy as np
from opt_einsum import contract
from pyquda_utils import core, io, source

resource_path = sys.argv[1]
cfg_num = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
cfg_path = (
    "/public/share/weiwang/clqcd/beta6.20_mu-0.2770_ms-0.2400_L24x72/"
    f"Configurations/Original/beta6.20_mu-0.2770_ms-0.2400_L24x72_cfg_{cfg_num}.lime"
)
latt_size = [24, 24, 24, 72]
grid_size = [1, 1, 1, 4]
source_position = [0, 0, 0, 0]
m_l = -0.2770
m_s = -0.2356
tol = 1.0e-10
maxiter = 10000
xi_0 = 1.0
csw = 1.160920226
multigrid = [[6, 6, 6, 3], [4, 4, 4, 6]]

core.init(grid_size, latt_size, backend="cupy", resource_path=resource_path)
latt_info = core.LatticeInfo(latt_size, t_boundary=-1, anisotropy=1.0)
gauge_raw = io.readChromaQIOGauge(cfg_path)
gauge_raw.toDevice()
gauge_stout = gauge_raw.copy()
del gauge_raw
gauge_stout.stoutSmear(1, 0.125, 4)

pt_src = source.source12(latt_info, "point", source_position)
dirac_l = core.getDirac(latt_info, m_l, tol, maxiter, xi_0, csw, csw, multigrid)
with dirac_l.useGauge(gauge_stout):
    prop_l = core.invertPropagator(dirac_l, pt_src)

dirac_s = core.getDirac(latt_info, m_s, tol, maxiter, xi_0, csw, csw, multigrid)
with dirac_s.useGauge(gauge_stout):
    prop_s = core.invertPropagator(dirac_s, pt_src)
del pt_src, gauge_stout

# Meson 2pt (local): <(bar(s) gamma5 u) (bar(s) gamma5 u)^dag>
# Convention: -Tr[S_s^dag (G5 @ Gamma_snk) S_u (Gamma_src^D @ G5)] = +Tr[S_anti^dag (G5 @ Gamma_snk) S_q (-Gamma_src^D @ G5)]

c2_local = contract('wtzyxABab, wtzyxABab -> t', prop_s.data.conj(), prop_l.data)

C_t = core.gatherLattice(c2_local.get(), [0, -1, -1, -1])
if core.getMPIRank() == 0:
    t = np.arange(latt_size[3])
    rows = np.column_stack((t, C_t.real, C_t.imag))
    np.savetxt(f"kaon_2pt_{cfg_num}.txt", rows, fmt=["%d", "%.16e", "%.16e"])

del prop_l, prop_s, c2_local
gc.collect()
cp.get_default_memory_pool().free_all_blocks()
