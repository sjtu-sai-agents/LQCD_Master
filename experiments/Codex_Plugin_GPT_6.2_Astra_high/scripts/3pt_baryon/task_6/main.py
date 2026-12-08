# Run: mpirun -n 4 python3 main.py ~/.cache 10000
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
xi_0 = 1.0
csw = 1.160920226
multigrid = [[6, 6, 6, 3], [4, 4, 4, 6]]
m_l, m_s, m_c = -0.2770, -0.2356, 0.4159
tol_l, tol_s, tol_c = 1.0e-10, 1.0e-10, 1.0e-14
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

# Both spectator flavors have the same mass and point source.
pt_src = source.source12(latt_info, "point", source_position)
dirac_l = core.getDirac(latt_info, m_l, tol_l, maxiter, xi_0, csw, csw, multigrid)
with dirac_l.useGauge(gauge_stout):
    prop_l = core.invertPropagator(dirac_l, pt_src)
del dirac_l

dirac_c = core.getDirac(latt_info, m_c, tol_c, maxiter, xi_0, csw, csw, multigrid)
with dirac_c.useGauge(gauge_stout):
    prop_c = core.invertPropagator(dirac_c, pt_src)
del dirac_c, pt_src

dirac_s = core.getDirac(latt_info, m_s, tol_s, maxiter, xi_0, csw, csw, multigrid)

# ═══════════════════════════════════════════════════════
# Baryon 3pt (TWO-DAGGER sequential source): (u,d,c) -> (u,d,s) via bar(s) gamma_x c
#   Projector: P_plus  |  Absolute global sink timeslice t_sink = 8  |  Connected topologies: 1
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

# Step 1: Sink block B (sum over 1 connected Wick topologies)
B = core.LatticePropagator(latt_info)
B.data = (
      contract("AB,abi,EF,dej,JK,wtzyxFAea,wtzyxEBdb->wtzyxJKij", Cg5, eps, Cg5, eps, Tmat, prop_l.data, prop_l.data)  # topo 0
)

del prop_l

# Step 2: First G5-dagger on sink block B
B.data = contract(
    "AB, wtzyxCBji, CD -> wtzyxADij",
    G5, B.data.conj(), G5,
)

# Step 3: Sequential source and inversion
src_seq = source.sequential12(B, 8)
del B
cp.get_default_memory_pool().free_all_blocks()
with dirac_s.useGauge(gauge_stout):
    prop_seq = core.invertPropagator(dirac_s, src_seq)

del src_seq, dirac_s

# Step 4: Second G5-dagger on sequential propagator
prop_seq_dag = core.LatticePropagator(latt_info)
prop_seq_dag.data = contract(
    "AB, wtzyxCBji, CD -> wtzyxADij",
    G5, prop_seq.data.conj(), G5,
)

# Step 5: Current insertion trace Tr[ prop_seq_dag @ Gamma_cur @ prop_c ]
three_pt_local = contract(
    "wtzyxijba, jk, wtzyxkiab -> t",
    prop_seq_dag.data, Gamma_cur, prop_c.data,
)

# Step 6: MPI gather (convert CuPy -> NumPy with .get() first!)
C3_t = core.gatherLattice(three_pt_local.get(), [0, -1, -1, -1])

if core.getMPIRank() == 0:
    correlator = np.asarray(C3_t).reshape(latt_size[3])
    times = np.arange(latt_size[3])
    np.savetxt(
        f"LambdaC_to_Lambda_Vx_cfg{cfg_num}.txt",
        np.column_stack((times, correlator.real, correlator.imag)),
        fmt=["%d", "%.16e", "%.16e"],
    )

del prop_seq, prop_seq_dag, prop_c, gauge_stout
gc.collect()
cp.get_default_memory_pool().free_all_blocks()
