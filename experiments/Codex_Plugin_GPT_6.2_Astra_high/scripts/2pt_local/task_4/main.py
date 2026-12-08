# Run: mpirun -n 4 python3 main.py ~/.cache 10000
import gc
import os
import sys

import cupy as cp
import numpy as np
from opt_einsum import contract
from pyquda_utils import core, io, source

resource_path = os.path.expanduser(sys.argv[1])
cfg_num = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
cfg_path = (
    "/public/share/weiwang/clqcd/beta6.20_mu-0.2770_ms-0.2400_L24x72/"
    f"Configurations/Original/beta6.20_mu-0.2770_ms-0.2400_L24x72_cfg_{cfg_num}.lime"
)
latt_size = [24, 24, 24, 72]
grid_size = [1, 1, 1, 4]
source_position = [0, 0, 0, 0]
m_c = 0.4159
tol_c = 1e-14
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

dirac_c = core.getDirac(latt_info, m_c, tol_c, maxiter, xi_0, csw, csw, multigrid)
pt_src = source.source12(latt_info, "point", source_position)
with dirac_c.useGauge(gauge_stout):
    prop_c = core.invertPropagator(dirac_c, pt_src)
del pt_src, gauge_stout

# Meson 2pt (local): <(bar(c) gamma5 c) (bar(c) gamma5 c)^dag>
# Convention: -Tr[S_c^dag (G5 @ Gamma_snk) S_c (Gamma_src^D @ G5)] = +Tr[S_anti^dag (G5 @ Gamma_snk) S_q (-Gamma_src^D @ G5)]
# Connected diagram only (disconnected c-loop omitted by default).

c2_local = contract('wtzyxABab, wtzyxABab -> t', prop_c.data.conj(), prop_c.data)

C_t = core.gatherLattice(c2_local.get(), [0, -1, -1, -1])
if core.getMPIRank() == 0:
    correlator = np.asarray(C_t).reshape(latt_size[3])
    t = np.arange(latt_size[3])
    rows = np.column_stack((t, correlator.real, correlator.imag))
    np.savetxt(f"eta_c_2pt_{cfg_num}.txt", rows, fmt=["%d", "%.16e", "%.16e"])

del prop_c, c2_local, dirac_c
gc.collect()
cp.get_default_memory_pool().free_all_blocks()
