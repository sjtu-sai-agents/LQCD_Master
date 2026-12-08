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
latt_size = [24, 24, 24, 72]
grid_size = [1, 1, 1, 4]
t_boundary = -1
anisotropy = 1.0
xi_0 = 1.0
csw = 1.160920226
multigrid = [[6, 6, 6, 3], [4, 4, 4, 6]]
m_l, m_b = -0.2770, 1.5
tol_l, tol_b = 1.0e-10, 1.0e-14
maxiter = 10000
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
del gauge_raw
gauge_stout.stoutSmear(1, 0.125, 4)

point_src = source.source12(latt_info, "point", source_position)
dirac_b = core.getDirac(latt_info, m_b, tol_b, maxiter, xi_0, csw, csw, multigrid)
with dirac_b.useGauge(gauge_stout):
    prop_b = core.invertPropagator(dirac_b, point_src)

# Isospin symmetry gives one point propagator for both light spectators.
dirac_l = core.getDirac(latt_info, m_l, tol_l, maxiter, xi_0, csw, csw, multigrid)
with dirac_l.useGauge(gauge_stout):
    prop_l = core.invertPropagator(dirac_l, point_src)
del point_src

# ═══════════════════════════════════════════════════════
# Baryon 3pt (TWO-DAGGER sequential source): (u,d,b) -> (u,d,u) via bar(u) gamma_x b
#   Projector: P_plus  |  Absolute global sink timeslice t_sink = 8  |  Connected topologies: 2
#   CRITICAL: Baryon 3pt uses TWO daggers (first on sink block B, second on prop_seq).
# ═══════════════════════════════════════════════════════

I4 = cp.eye(4, dtype=cp.complex128)
G5 = cp.asarray(gamma.gamma(15), dtype=cp.complex128)
Gt = cp.asarray(gamma.gamma(8), dtype=cp.complex128)
Gamma_cur = cp.asarray(gamma.gamma(1), dtype=cp.complex128)  # gamma_x
Tmat = 0.5 * (I4 + Gt)  # P_plus
Cg5 = cp.asarray(gamma.gamma(5), dtype=cp.complex128)  # = C @ G5

# Epsilon tensor (GPU)
eps = cp.zeros((3, 3, 3), dtype=cp.complex128)
eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0
eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0

# Step 1: Sink block B (sum over 2 connected Wick topologies)
B = core.LatticePropagator(latt_info)
# The spectator products are site-local. Bound intermediates to one local
# timeslice per contraction, retaining the parity and time axes.
for it in range(latt_info.Lt):
    slab = slice(it, it + 1)
    spectator = prop_l.data[:, slab]
    B.data[:, slab] = (
        - contract("AB,abi,KF,jef,JH,wtzyxHBfb,wtzyxFAea->wtzyxJKij", Cg5, eps, Cg5, eps, Tmat, spectator, spectator)  # topo 0
        + contract("AB,abi,EF,dej,JK,wtzyxFAea,wtzyxEBdb->wtzyxJKij", Cg5, eps, Cg5, eps, Tmat, spectator, spectator)  # topo 1
    )
del spectator, prop_l

# Step 2: First G5-dagger on sink block B
B.data = contract(
    "AB, wtzyxCBji, CD -> wtzyxADij",
    G5, B.data.conj(), G5,
)

# Step 3: Sequential source and inversion
src_seq = source.sequential12(B, 8)
del B
cp.get_default_memory_pool().free_all_blocks()
with dirac_l.useGauge(gauge_stout):
    prop_seq = core.invertPropagator(dirac_l, src_seq)

del src_seq

# Step 4: Second G5-dagger on sequential propagator
prop_seq_dag = core.LatticePropagator(latt_info)
prop_seq_dag.data = contract(
    "AB, wtzyxCBji, CD -> wtzyxADij",
    G5, prop_seq.data.conj(), G5,
)

# Step 5: Current insertion trace Tr[ prop_seq_dag @ Gamma_cur @ prop_b ]
three_pt_local = contract(
    "wtzyxijba, jk, wtzyxkiab -> t",
    prop_seq_dag.data, Gamma_cur, prop_b.data,
)

# Step 6: MPI gather (convert CuPy -> NumPy with .get() first!)
C3_t = core.gatherLattice(three_pt_local.get(), [0, -1, -1, -1])

if core.getMPIRank() == 0:
    correlator = np.asarray(C3_t).reshape(latt_size[3])
    t = np.arange(latt_size[3], dtype=np.int32)
    rows = np.column_stack((t, correlator.real, correlator.imag))
    np.savetxt(f"Lambda_b_to_proton_Vx_cfg_{cfg_num}.txt", rows,
               fmt=["%d", "%.16e", "%.16e"])

gc.collect()
cp.get_default_memory_pool().free_all_blocks()
